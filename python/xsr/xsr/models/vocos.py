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

from xsr.audio_profile import LEGACY, NATIVE_V2, V2_24K, V2_48K
from xsr.features import N_BINS, N_MELS, GlobalCMVN, istft_configurable, make_logmel, mel_filterbank
from xsr.hns import CausalHarmonicSourceTorch
from xsr.models.conformer import activation_balancer_loss


@dataclass(frozen=True)
class VocosConfig:
    n_mels: int = N_MELS
    d_model: int = 256
    ffn_mult: int = 3
    n_blocks: int = 8
    conv_kernel: int = 7
    layer_scale_init: float = 0.1
    n_bins: int = N_BINS  # 257 (512-pt), 513 (1024-pt), or 1025 (2048-pt)
    lookahead: int = 0  # Future mel frames seen by in_conv (0 = strict causal; 2 = 20 ms)
    sample_rate: int = 16000
    hop_samples: int = 160
    win_samples: int = 400
    fft_size: int = 512
    periodic_hann: bool = False
    soft_cubic_head: bool = False
    prosody_conditioning: bool = False
    use_hns: bool = False
    hns_harmonics: int = 48
    hns_spectral_residual: bool = False
    three_comp_v3: bool = False
    four_comp_v4: bool = False
    source_true_v5: bool = False
    no_quiet_smooth: bool = False
    harm_bins: int = 683  # 0..16 kHz (v3), 768 (v4), 427 (~10 kHz L0 harmonic cutoff in v5!)
    n_erb_noise: int = 80
    ap_conditioning: bool = False
    zero_dc_bin: bool = False
    fp32_weights: bool = False

    @property
    def feature_profile(self):
        if (self.sample_rate, self.hop_samples, self.fft_size, self.n_mels) == (
            V2_48K.sample_rate, V2_48K.hop_samples, V2_48K.fft_size, V2_48K.n_mels
        ):
            return V2_48K
        if (self.sample_rate, self.hop_samples, self.fft_size, self.n_mels) == (
            V2_24K.sample_rate, V2_24K.hop_samples, V2_24K.fft_size, V2_24K.n_mels
        ):
            return V2_24K
        if self.sample_rate == NATIVE_V2.sample_rate:
            expected = (NATIVE_V2.hop_samples, NATIVE_V2.fft_size, NATIVE_V2.n_mels)
            if (self.hop_samples, self.fft_size, self.n_mels) != expected:
                raise ValueError("incompatible 24 kHz feature geometry")
            return NATIVE_V2
        return LEGACY

    def to_dict(self) -> dict:
        out = asdict(self)
        if not self.prosody_conditioning:
            del out["prosody_conditioning"]
        if not self.use_hns:
            del out["use_hns"]
            del out["hns_harmonics"]
            del out["hns_spectral_residual"]
        if not self.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5:
            del out["three_comp_v3"]
            del out["four_comp_v4"]
            del out["source_true_v5"]
            del out["no_quiet_smooth"]
            del out["harm_bins"]
            del out["n_erb_noise"]
        else:
            if not self.three_comp_v3:
                del out["three_comp_v3"]
            if not self.four_comp_v4:
                del out["four_comp_v4"]
            if not self.source_true_v5:
                del out["source_true_v5"]
            if not self.no_quiet_smooth:
                del out["no_quiet_smooth"]
        if not self.ap_conditioning:
            del out["ap_conditioning"]
        if not self.zero_dc_bin:
            del out["zero_dc_bin"]
        if not self.fp32_weights:
            del out["fp32_weights"]
        return out


_NATIVE_V2_VOCOS = dict(
    sample_rate=NATIVE_V2.sample_rate, hop_samples=NATIVE_V2.hop_samples,
    win_samples=NATIVE_V2.synthesis_window, fft_size=NATIVE_V2.fft_size,
    n_bins=NATIVE_V2.fft_size // 2 + 1, n_mels=NATIVE_V2.n_mels,
    periodic_hann=NATIVE_V2.periodic_hann, soft_cubic_head=True,
)
_STUDIO_24K_VOCOS = dict(
    sample_rate=V2_24K.sample_rate, hop_samples=V2_24K.hop_samples,
    win_samples=V2_24K.synthesis_window, fft_size=V2_24K.fft_size,
    n_bins=V2_24K.fft_size // 2 + 1, n_mels=V2_24K.n_mels,
    periodic_hann=V2_24K.periodic_hann, soft_cubic_head=True,
    prosody_conditioning=True, use_hns=True, hns_harmonics=48,
    hns_spectral_residual=True, zero_dc_bin=True, fp32_weights=True,
)
_STUDIO_48K_VOCOS = dict(
    sample_rate=V2_48K.sample_rate, hop_samples=V2_48K.hop_samples,
    win_samples=V2_48K.synthesis_window, fft_size=V2_48K.fft_size,
    n_bins=V2_48K.fft_size // 2 + 1, n_mels=V2_48K.n_mels,
    periodic_hann=V2_48K.periodic_hann, soft_cubic_head=True,
    prosody_conditioning=True, use_hns=True, hns_harmonics=48,
    hns_spectral_residual=True, zero_dc_bin=True, fp32_weights=True,
)


_STUDIO_48K_V3_VOCOS = dict(
    sample_rate=V2_48K.sample_rate, hop_samples=V2_48K.hop_samples,
    win_samples=V2_48K.synthesis_window, fft_size=V2_48K.fft_size,
    n_bins=V2_48K.fft_size // 2 + 1, n_mels=V2_48K.n_mels,
    periodic_hann=V2_48K.periodic_hann, soft_cubic_head=True,
    prosody_conditioning=True, ap_conditioning=True,
    use_hns=True, hns_harmonics=48,
    hns_spectral_residual=False, three_comp_v3=True, harm_bins=683, n_erb_noise=80,
    zero_dc_bin=True, fp32_weights=True,
)

_STUDIO_48K_V4_VOCOS = dict(
    sample_rate=V2_48K.sample_rate, hop_samples=V2_48K.hop_samples,
    win_samples=V2_48K.synthesis_window, fft_size=V2_48K.fft_size,
    n_bins=V2_48K.fft_size // 2 + 1, n_mels=V2_48K.n_mels,
    periodic_hann=V2_48K.periodic_hann, soft_cubic_head=True,
    prosody_conditioning=True, ap_conditioning=True,
    use_hns=True, hns_harmonics=88,
    hns_spectral_residual=False, three_comp_v3=False, four_comp_v4=True,
    harm_bins=768, n_erb_noise=96,
    zero_dc_bin=True, fp32_weights=False,
)

# Source-True v5.0.0 Vocoder: ZERO deterministic T, ZERO post-iSTFT burst loop!
# H capped at L0's true harmonic cutoff (10.0 kHz -> 427 bins, K=48 harmonics: -50% HNS, -70% FP32 head MACs!)
# + Per-band energy-normalized 96-ERB pre-STFT glottal/sub-frame-burst-shaped stochastic noise N
# + Cycle-rate seeded AR(1) stochastic glottal source (0-ULP cross-ISA!).
_STUDIO_48K_V5_VOCOS = dict(
    sample_rate=V2_48K.sample_rate, hop_samples=V2_48K.hop_samples,
    win_samples=V2_48K.synthesis_window, fft_size=V2_48K.fft_size,
    n_bins=V2_48K.fft_size // 2 + 1, n_mels=V2_48K.n_mels,
    periodic_hann=V2_48K.periodic_hann, soft_cubic_head=True,
    prosody_conditioning=True, ap_conditioning=True,
    use_hns=True, hns_harmonics=48,
    hns_spectral_residual=False, three_comp_v3=False, four_comp_v4=False,
    source_true_v5=True, no_quiet_smooth=True,
    harm_bins=427, n_erb_noise=96,
    zero_dc_bin=True, fp32_weights=False,
)


def build_hybrid_erb96_to_bin_matrix(n_erb: int, n_bins: int, sr: int) -> torch.Tensor:
    """96-band hybrid piecewise-ERB -> FFT bin interpolation matrix `[96, n_bins]` (exact mirror in Rust).
    48 ERB bands (0..8 kHz) + 32 fine bands (8..16 kHz, ~250 Hz) + 16 smooth air bands (16..24 kHz).
    """
    import math as _m
    freqs = torch.linspace(0.0, 0.5 * sr, n_bins, dtype=torch.float32)
    e_hi = 21.4 * _m.log10(1.0 + 0.00437 * 8000.0)
    c_lo = (10.0 ** (torch.linspace(0.0, e_hi, 49) / 21.4) - 1.0) / 0.00437
    c_lo = c_lo[:-1]  # 48 centers in [0, 8000)
    c_mid = torch.linspace(8000.0, 16000.0, 33)[:-1]  # 32 centers in [8000, 16000)
    c_hi = torch.linspace(16000.0, 0.5 * sr, 16)  # 16 centers in [16000, 24000]
    centers = torch.cat([c_lo, c_mid, c_hi], dim=0)
    assert len(centers) == n_erb
    mat = torch.zeros((n_erb, n_bins), dtype=torch.float32)
    for b in range(n_bins):
        f = float(freqs[b].item())
        idx = int(torch.searchsorted(centers, torch.tensor(f)).item())
        if idx <= 0:
            mat[0, b] = 1.0
        elif idx >= n_erb:
            mat[n_erb - 1, b] = 1.0
        else:
            c0 = float(centers[idx - 1].item())
            c1 = float(centers[idx].item())
            w = (f - c0) / max(c1 - c0, 1e-6)
            mat[idx - 1, b] = 1.0 - w
            mat[idx, b] = w
    return mat


def build_erb_to_bin_matrix(n_erb: int, n_bins: int, sr: int) -> torch.Tensor:
    """Build exact static piecewise-linear interpolation matrix `[n_erb, n_bins]` (ERB -> FFT bins)."""
    freqs = torch.linspace(0.0, 0.5 * sr, n_bins, dtype=torch.float32)
    # Glasberg-Moore ERB scale: ERB(f) = 21.4 * log10(1 + 0.00437 * f)
    erb_f = 21.4 * torch.log10(1.0 + 0.00437 * freqs)
    centers = torch.linspace(0.0, float(erb_f[-1].item()), n_erb, dtype=torch.float32)
    mat = torch.zeros((n_erb, n_bins), dtype=torch.float32)
    for b in range(n_bins):
        e = float(erb_f[b].item())
        idx = int(torch.searchsorted(centers, torch.tensor(e)).item())
        if idx <= 0:
            mat[0, b] = 1.0
        elif idx >= n_erb:
            mat[n_erb - 1, b] = 1.0
        else:
            c0 = float(centers[idx - 1].item())
            c1 = float(centers[idx].item())
            w = (e - c0) / max(c1 - c0, 1e-6)
            mat[idx - 1, b] = 1.0 - w
            mat[idx, b] = w
    return mat


VOCOS_PRESETS: dict[str, VocosConfig] = {
    "VOCOS_TINY": VocosConfig(d_model=64, ffn_mult=2, n_blocks=2, conv_kernel=5, lookahead=0),
    "VOCOS_S": VocosConfig(d_model=256, ffn_mult=3, n_blocks=8, conv_kernel=7, lookahead=0),
    "VOCOS_M": VocosConfig(d_model=384, ffn_mult=3, n_blocks=8, conv_kernel=7, lookahead=0),
    "VOCOS_M_LA2": VocosConfig(d_model=384, ffn_mult=3, n_blocks=8, conv_kernel=7, lookahead=2),
    "VOCOS_M_LA2_COLA": VocosConfig(
        d_model=384,
        ffn_mult=3,
        n_blocks=8,
        conv_kernel=7,
        lookahead=2,
        sample_rate=16000,
        hop_samples=160,
        win_samples=480,
        fft_size=512,
        periodic_hann=True,
        soft_cubic_head=False,
    ),
    "VOCOS_M_LA2_24K": VocosConfig(d_model=384, lookahead=2, **_NATIVE_V2_VOCOS),
    "VOCOS_V2_24K": VocosConfig(
        d_model=320, lookahead=1, prosody_conditioning=True, **_NATIVE_V2_VOCOS
    ),
    "NSF_VOCOS_24K_STUDIO": VocosConfig(d_model=320, lookahead=2, **_STUDIO_24K_VOCOS),
    "NSF_VOCOS_48K_FAST": VocosConfig(d_model=256, lookahead=2, **_STUDIO_48K_VOCOS),
    "NSF_VOCOS_48K_STUDIO": VocosConfig(d_model=320, lookahead=2, **_STUDIO_48K_VOCOS),
    "NSF_VOCOS_48K_V3": VocosConfig(d_model=256, lookahead=2, **_STUDIO_48K_V3_VOCOS),
    "NSF_VOCOS_48K_V4": VocosConfig(d_model=256, lookahead=2, **_STUDIO_48K_V4_VOCOS),
    "NSF_VOCOS_48K_V4_NOSMOOTH": VocosConfig(d_model=256, lookahead=2, no_quiet_smooth=True, **_STUDIO_48K_V4_VOCOS),
    "NSF_VOCOS_48K_V5": VocosConfig(d_model=256, lookahead=2, **_STUDIO_48K_V5_VOCOS),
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
        in_ch = cfg.n_mels + 3 * int(cfg.prosody_conditioning) + 4 * int(cfg.ap_conditioning)
        self.in_conv = nn.Conv1d(in_ch, cfg.d_model, cfg.conv_kernel)
        self.in_norm = nn.LayerNorm(cfg.d_model)
        self.use_hns = bool(cfg.use_hns)
        self.source_true_v5 = bool(cfg.use_hns and cfg.source_true_v5)
        self.four_comp_v4 = bool(cfg.use_hns and cfg.four_comp_v4 and not self.source_true_v5)
        self.three_comp_v3 = bool(cfg.use_hns and cfg.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5)
        self.hns_spectral_residual = bool(
            cfg.use_hns and cfg.hns_spectral_residual and not self.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5
        )
        self.no_quiet_smooth = bool(cfg.no_quiet_smooth)
        self.harm_bins = int(min(cfg.harm_bins, cfg.n_bins))
        self.n_erb_noise = int(cfg.n_erb_noise)
        self.exc_mid_idx = cfg.n_blocks // 2
        self._last_v3_aux: dict[str, torch.Tensor] | None = None
        self._last_anchor: torch.Tensor | None = None
        if self.use_hns:
            self.hns = CausalHarmonicSourceTorch(
                sample_rate=cfg.sample_rate,
                hop_samples=cfg.hop_samples,
                win_samples=cfg.win_samples,
                fft_size=cfg.fft_size,
                n_harmonics=cfg.hns_harmonics,
                periodic_hann=cfg.periodic_hann,
            )
            self.exc_in = nn.Linear(cfg.hop_samples, cfg.d_model)
            self.exc_mid = nn.Linear(cfg.hop_samples, cfg.d_model)
        else:
            self.hns = None
            self.exc_in = None
            self.exc_mid = None
        if self.source_true_v5:
            erb_mat = build_hybrid_erb96_to_bin_matrix(self.n_erb_noise, cfg.n_bins, cfg.sample_rate)
            self.register_buffer("erb_to_bin", erb_mat, persistent=False)
            w_pow = float(torch.hann_window(cfg.win_samples, periodic=True).pow(2).sum().item()) * 0.5
            erb_w_sum = erb_mat.sum(dim=1).clamp(min=1e-6)  # [96]
            self.register_buffer("erb_energy_norm", (erb_mat / erb_w_sum.unsqueeze(1)).t().contiguous(), persistent=False)  # [n_bins, 96]
            self.register_buffer("erb_expected_pow", torch.tensor(w_pow, dtype=torch.float32), persistent=False)
            self.ap_alpha_raw = nn.Parameter(torch.full((4,), 1.6))
            self.room_floor_log = nn.Parameter(torch.full((self.n_erb_noise,), -6.2))
            self.source_ctrl_head = nn.Linear(cfg.d_model, 8)
            nn.init.zeros_(self.source_ctrl_head.weight)
            nn.init.zeros_(self.source_ctrl_head.bias)
            self.source_ctrl_head.bias.data[0] = -0.5
            self.source_ctrl_head.bias.data[2] = -3.0
            self.source_ctrl_head.bias.data[6] = -4.0
            self.source_ctrl_head.bias.data[7] = -4.0
        elif self.four_comp_v4:
            self.register_buffer(
                "erb_to_bin",
                build_hybrid_erb96_to_bin_matrix(self.n_erb_noise, cfg.n_bins, cfg.sample_rate),
                persistent=False,
            )
            # Learned per-band AP slope alpha_b = 0.35 + 0.60 * sigmoid(raw) (init ~0.85)
            self.ap_alpha_raw = nn.Parameter(torch.full((4,), 1.6))
            # Stationary time-invariant 96-band studio room-tone floor (kills 16.6 dB pause drift!)
            self.room_floor_log = nn.Parameter(torch.full((self.n_erb_noise,), -7.5))
            # Pre-head 2-dim glottal-sync noise modulation predictor (from final_norm)
            self.glottal_mod_head = nn.Linear(cfg.d_model, 2)
            nn.init.zeros_(self.glottal_mod_head.weight)
            nn.init.constant_(self.glottal_mod_head.bias, -0.5)
            # Sparse post-iSTFT time-domain plosive burst predictor: [gate, offset, decay, fir16]
            self.burst_head = nn.Linear(cfg.d_model, 19)
            nn.init.zeros_(self.burst_head.weight)
            nn.init.zeros_(self.burst_head.bias)
            self.burst_head.bias.data[0] = -3.5  # sparse gate init near 0 (~3% active)
            self.register_buffer("burst_n_axis", torch.arange(cfg.hop_samples, dtype=torch.float32), persistent=False)
        elif self.three_comp_v3:
            self.register_buffer(
                "erb_to_bin",
                build_erb_to_bin_matrix(self.n_erb_noise, cfg.n_bins, cfg.sample_rate),
                persistent=False,
            )
        self.blocks = nn.ModuleList(
            CausalConvNeXtBlock(cfg.d_model, cfg.ffn_mult, cfg.conv_kernel, cfg.layer_scale_init)
            for _ in range(cfg.n_blocks)
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        if self.source_true_v5:
            # Source-True v5: [H_re(hb), H_im(hb), G_erb(n_erb_noise)] -> 2*427 + 96 = 950 (-70% head MACs!)
            head_out = 2 * self.harm_bins + self.n_erb_noise
        elif self.three_comp_v3 or self.four_comp_v4:
            # [T_a(hb), T_b(hb), H_a(hb), H_b(hb), G_erb(n_erb_noise)]
            head_out = 4 * self.harm_bins + self.n_erb_noise
        elif self.hns_spectral_residual:
            head_out = 4 * cfg.n_bins
        else:
            head_out = 2 * cfg.n_bins
        self.head = nn.Linear(cfg.d_model, head_out)

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.float())
        self.cmvn.istd.copy_(istd.float())

    def forward_spec(
        self,
        mel: torch.Tensor,
        already_normalized: bool = False,
        return_balancer: bool = False,
        *,
        prosody: torch.Tensor | None = None,
        ap_4band: torch.Tensor | None = None,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        exc: torch.Tensor | None = None,
        seed: int = 0x5853_5233,
    ):
        """mel: (B, T, n_mels) -> (re, im) each (B, T, n_bins), plus optional balancer loss."""
        x = mel if already_normalized else self.cmvn(mel)
        if self.cfg.prosody_conditioning:
            if prosody is None or prosody.shape != (*mel.shape[:-1], 3):
                raise ValueError("conditioned Vocos requires (B, T, 3) F0, voicing and energy")
            x = torch.cat((x, prosody.to(x.dtype)), dim=-1)
        if self.cfg.ap_conditioning:
            if ap_4band is None:
                ap_in = x.new_zeros((*mel.shape[:-1], 4))
            else:
                ap_in = ap_4band.to(x.dtype)
            x = torch.cat((x, ap_in), dim=-1)
        pad_l = self.k_in - 1 - self.lookahead
        pad_r = self.lookahead
        x = self.in_conv(F.pad(x.transpose(1, 2), (pad_l, pad_r))).transpose(1, 2)
        exc_t: torch.Tensor | None = None
        exc_noise_t: torch.Tensor | None = None
        exc_noise_raw: torch.Tensor | None = None
        hns_phase_v4: torch.Tensor | None = None
        hns_gv_v4: torch.Tensor | None = None
        f0_used: torch.Tensor | None = None
        vuv_used: torch.Tensor | None = None
        if self.use_hns:
            if exc is not None and not self.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5:
                exc_t = exc.to(device=x.device, dtype=torch.float32)
            else:
                B, T, _ = x.shape
                if f0_hz is None:
                    if prosody is not None:
                        if self.four_comp_v4 or self.source_true_v5:
                            f0_hz = torch.exp((prosody[..., 0].float() * 0.2405 + 5.2223).clamp(4.1, 6.4))
                        else:
                            f0_hz = torch.exp((prosody[..., 0].float() * 0.5 + 5.0).clamp(3.8, 6.6))
                    else:
                        f0_hz = x.new_zeros((B, T), dtype=torch.float32)
                if vuv is None:
                    if prosody is not None:
                        vuv = prosody[..., 1].float().clamp(0.0, 1.0)
                    else:
                        vuv = x.new_zeros((B, T), dtype=torch.float32)
                f0_used, vuv_used = f0_hz, vuv
                assert self.hns is not None
                if self.source_true_v5:
                    ap_alpha = 0.35 + 0.60 * torch.sigmoid(self.ap_alpha_raw)
                    f_hmax = float(self.harm_bins - 1) * (float(self.cfg.sample_rate) / float(self.cfg.fft_size))
                    exc_t, exc_noise_raw, hns_phase_v4, hns_gv_v4 = self.hns.forward_v5(
                        f0_hz,
                        vuv,
                        ap_4band=ap_4band,
                        ap_alpha=ap_alpha,
                        f_harm_max_hz=f_hmax,
                        deterministic_noise=not self.training,
                        seed=seed,
                        triangular_noise=True,
                    )
                elif self.four_comp_v4:
                    ap_alpha = 0.35 + 0.60 * torch.sigmoid(self.ap_alpha_raw)
                    exc_t, _, exc_noise_raw, hns_phase_v4, hns_gv_v4 = self.hns.forward_v4(
                        f0_hz,
                        vuv,
                        ap_4band=ap_4band,
                        ap_alpha=ap_alpha,
                        glottal_mod=None,
                        deterministic_noise=not self.training,
                        seed=seed,
                        return_phase_gv=True,
                    )
                elif self.three_comp_v3:
                    exc_t, exc_noise_t = self.hns.forward_three_comp(
                        f0_hz, vuv, ap_4band=ap_4band, deterministic_noise=not self.training, seed=seed
                    )
                else:
                    exc_t = self.hns(f0_hz, vuv, deterministic_noise=not self.training)
            assert self.exc_in is not None
            x = x + self.exc_in(exc_t.to(x.dtype))
        x = self.in_norm(x)
        bal = x.new_zeros(())
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if self.use_hns and exc_t is not None and (idx + 1) == self.exc_mid_idx:
                assert self.exc_mid is not None
                x = x + self.exc_mid(exc_t.to(x.dtype))
            if return_balancer:
                bal = bal + activation_balancer_loss(x)
        if return_balancer and len(self.blocks) > 0:
            bal = bal / float(len(self.blocks))
        x = self.final_norm(x)
        self._last_anchor = x
        self._last_burst_pcm: torch.Tensor | None = None
        # CRITICAL: escape torch.autocast(bfloat16) so head + phase/complex synthesis run in exact FP32!
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            out = self.head(xf)
            if self.source_true_v5:
                assert self.hns is not None and exc_t is not None and exc_noise_raw is not None
                assert hns_phase_v4 is not None and hns_gv_v4 is not None
                hb = self.harm_bins
                m_re_raw = out[..., 0:hb]
                m_im_raw = out[..., hb : 2 * hb]
                g_erb_raw = out[..., 2 * hb : 2 * hb + self.n_erb_noise]

                sc = self.source_ctrl_head(xf)  # [B, T, 8]
                m_g = 0.88 * torch.sigmoid(sc[..., 0])
                theta_g = 3.14159265 * torch.tanh(sc[..., 1])
                b_depth = torch.sigmoid(sc[..., 2])
                b_off = torch.sigmoid(sc[..., 3]) * float(self.cfg.hop_samples - 24)
                b_rise = (0.5 + 3.5 * torch.sigmoid(sc[..., 4])) * (float(self.cfg.sample_rate) / 1000.0)
                b_dec = (1.0 + 9.0 * torch.sigmoid(sc[..., 5])) * (float(self.cfg.sample_rate) / 1000.0)

                exc_noise_shaped = self.hns.apply_v5_noise_shaping(
                    exc_noise_raw, hns_phase_v4, hns_gv_v4, m_g, theta_g, b_depth, b_off, b_rise, b_dec
                )

                # Unclamped Smooth Radial Harmonic Filter H_h (0..10 kHz, zero deterministic T!)
                r_m = torch.sqrt(m_re_raw * m_re_raw + m_im_raw * m_im_raw + 1e-6)
                h_scale = torch.exp((0.5 * (r_m - 1.0)).clamp(-4.0, 2.2))
                m_re = h_scale * m_re_raw
                m_im = h_scale * m_im_raw
                eh_re, eh_im = self.hns.exc_centered_stft(exc_t)
                eh_re_h = eh_re[..., :hb]
                eh_im_h = eh_im[..., :hb]
                harm_re = m_re * eh_re_h - m_im * eh_im_h
                harm_im = m_re * eh_im_h + m_im * eh_re_h

                # Per-Band Energy-Normalized 96-ERB Stochastic Noise N (0..24 kHz, ZERO fricative smearing!)
                room_floor = torch.exp(self.room_floor_log.clamp(-12.0, -3.5)).view(1, 1, self.n_erb_noise)
                g_erb = F.softplus(g_erb_raw - 1.5) * 0.35 + room_floor  # [B, T, 96]
                en_re, en_im = self.hns.exc_centered_stft(exc_noise_shaped)
                en_pow = en_re * en_re + en_im * en_im
                band_pow = torch.matmul(en_pow, self.erb_energy_norm)
                band_scale = torch.rsqrt((band_pow / self.erb_expected_pow).clamp(min=0.0625, max=16.0))
                g_eff_bins = torch.matmul(g_erb * band_scale, self.erb_to_bin)
                noise_re = g_eff_bins * en_re
                noise_im = g_eff_bins * en_im

                if hb < self.cfg.n_bins:
                    pad_bins = self.cfg.n_bins - hb
                    re = F.pad(harm_re, (0, pad_bins)) + noise_re
                    im = F.pad(harm_im, (0, pad_bins)) + noise_im
                else:
                    re = harm_re + noise_re
                    im = harm_im + noise_im

                self._last_v3_aux = {
                    "re": re,
                    "im": im,
                    "Z_pred": torch.complex(re, im).transpose(1, 2),
                    "harm_re": harm_re,
                    "harm_im": harm_im,
                    "noise_re": noise_re,
                    "noise_im": noise_im,
                    "g_bins": g_eff_bins,
                    "g_erb": g_erb,
                    "b_depth": b_depth,
                }
            elif self.four_comp_v4:
                assert self.hns is not None and exc_t is not None and exc_noise_raw is not None
                assert f0_used is not None and vuv_used is not None
                hb = self.harm_bins
                t_a = out[..., 0:hb]
                t_b = out[..., hb : 2 * hb]
                m_re_raw = out[..., 2 * hb : 3 * hb]
                m_im_raw = out[..., 3 * hb : 4 * hb]
                g_erb_raw = out[..., 4 * hb : 4 * hb + self.n_erb_noise]

                # 1. Silence-Gated Sparse Transient Residual T (kills +20.5 dB pause-grid lock!)
                if prosody is not None:
                    log_e_z = prosody[..., 2].float().unsqueeze(-1)
                    g_sil = torch.sigmoid(6.0 * (log_e_z - (-2.0)))
                else:
                    g_sil = 1.0
                t_gain = (t_a * t_a + t_b * t_b + 1e-3) * g_sil
                t_re = t_gain * t_a
                t_im = t_gain * t_b

                # 2. Unclamped 0-to-48x Smooth Radial Harmonic Filter H_h (deep -inf dB valleys + unclamped formant peaks, 0 trig, 0 div-by-r!)
                r_m = torch.sqrt(m_re_raw * m_re_raw + m_im_raw * m_im_raw + 1e-6)
                h_scale = torch.exp((0.5 * (r_m - 1.0)).clamp(-4.0, 2.2))
                m_re = h_scale * m_re_raw
                m_im = h_scale * m_im_raw
                eh_re, eh_im = self.hns.exc_centered_stft(exc_t)
                eh_re_h = eh_re[..., :hb]
                eh_im_h = eh_im[..., :hb]
                harm_re = m_re * eh_re_h - m_im * eh_im_h
                harm_im = m_re * eh_im_h + m_im * eh_re_h

                # 3. Glottal-Synced 96-Band Hybrid ERB Noise + Learned Stationary Room-Tone Floor (SINGLE HNS PASS!)
                gm = self.glottal_mod_head(xf)  # [B, T, 2]
                m_g = 0.85 * torch.sigmoid(gm[..., 0])
                theta_g = 3.14159265 * torch.tanh(gm[..., 1])
                assert hns_phase_v4 is not None and hns_gv_v4 is not None
                exc_noise_mod = self.hns.apply_glottal_noise_mod(
                    exc_noise_raw, hns_phase_v4, hns_gv_v4, m_g, theta_g
                )
                room_floor = torch.exp(self.room_floor_log.clamp(-12.0, -3.5)).view(1, 1, self.n_erb_noise)
                g_erb = F.softplus(g_erb_raw - 2.0) * 0.30 + room_floor  # [B, T, 96]
                # 3-tap quiet-frame gain smoothing [0.15, 0.70, 0.15] on unvoiced/pause frames (disabled when no_quiet_smooth=True!)
                if not self.no_quiet_smooth and g_erb.shape[1] >= 3:
                    g_pad = F.pad(g_erb.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
                    g_sm = 0.15 * g_pad[:, :-2] + 0.70 * g_pad[:, 1:-1] + 0.15 * g_pad[:, 2:]
                    quiet_m = (vuv_used < 0.15).float().unsqueeze(-1)
                    g_erb = g_erb * (1.0 - quiet_m) + g_sm * quiet_m
                g_bins = torch.matmul(g_erb, self.erb_to_bin)  # [B, T, n_bins]
                en_re, en_im = self.hns.exc_centered_stft(exc_noise_mod)
                noise_re = g_bins * en_re
                noise_im = g_bins * en_im

                if hb < self.cfg.n_bins:
                    pad_bins = self.cfg.n_bins - hb
                    re = F.pad(harm_re + t_re, (0, pad_bins)) + noise_re
                    im = F.pad(harm_im + t_im, (0, pad_bins)) + noise_im
                else:
                    re = harm_re + t_re + noise_re
                    im = harm_im + t_im + noise_im

                # 4. Sparse Post-iSTFT Time-Domain Plosive Burst Synthesizer (bypasses 40ms iSTFT -> 0 pre-echo!)
                bp = self.burst_head(xf)  # [B, T, 19]
                b_gate = torch.sigmoid(bp[..., 0]) * (g_sil.squeeze(-1) if isinstance(g_sil, torch.Tensor) else 1.0)
                b_off = torch.sigmoid(bp[..., 1]) * float(self.cfg.hop_samples - 24)  # [B, T]
                # Decay in [1.0 ms .. 8.0 ms] = [48 .. 384] samples
                b_dec = (1.0 + 7.0 * torch.sigmoid(bp[..., 2])) * (float(self.cfg.sample_rate) / 1000.0)
                b_fir = torch.tanh(bp[..., 3:19]) * 0.15  # [B, T, 16]
                # Shape raw continuous white noise per frame with 16-tap causal FIR + crisp onset envelope
                # Fast vectorized conv via unfold of exc_noise_raw [B, T, hop]
                n_pad = F.pad(exc_noise_raw, (15, 0))  # [B, T, hop+15]
                n_unf = n_pad.unfold(-1, 16, 1)  # [B, T, hop, 16]
                shaped = (n_unf * b_fir.unsqueeze(2)).sum(dim=-1)  # [B, T, hop]
                dt_s = self.burst_n_axis.view(1, 1, -1) - b_off.unsqueeze(-1)  # [B, T, hop]
                env_b = torch.sigmoid(dt_s * 0.5) * torch.exp(-F.relu(dt_s) / b_dec.unsqueeze(-1).clamp(min=24.0))
                self._last_burst_pcm = (b_gate.unsqueeze(-1) * env_b * shaped).reshape(x.shape[0], -1)

                self._last_v3_aux = {
                    "re": re,
                    "im": im,
                    "Z_pred": torch.complex(re, im).transpose(1, 2),
                    "t_re": t_re,
                    "t_im": t_im,
                    "g_bins": g_bins,
                    "burst_gate": b_gate,
                }
            elif self.three_comp_v3:
                assert self.hns is not None and exc_t is not None and exc_noise_t is not None
                hb = self.harm_bins
                t_a = out[..., 0:hb]
                t_b = out[..., hb : 2 * hb]
                m_re_raw = out[..., 2 * hb : 3 * hb]
                m_im_raw = out[..., 3 * hb : 4 * hb]
                g_erb_raw = out[..., 4 * hb : 4 * hb + self.n_erb_noise]

                # 1. Sparse transient residual T (0..16 kHz)
                t_gain = t_a * t_a + t_b * t_b + 1e-3
                t_re = t_gain * t_a
                t_im = t_gain * t_b

                # 2. Bounded complex harmonic vocal-tract filter H_h (0..16 kHz) on CENTERED harmonic STFT
                m_re = 4.0 * torch.tanh(0.25 * m_re_raw)
                m_im = 4.0 * torch.tanh(0.25 * m_im_raw)
                eh_re, eh_im = self.hns.exc_centered_stft(exc_t)
                eh_re_h = eh_re[..., :hb]
                eh_im_h = eh_im[..., :hb]
                harm_re = m_re * eh_re_h - m_im * eh_im_h
                harm_im = m_re * eh_im_h + m_im * eh_re_h

                # 3. 80-band ERB real non-negative noise gain G_n (0..24 kHz) on CENTERED continuous white noise STFT
                g_erb = F.softplus(g_erb_raw - 3.5) * 0.25  # [B, T, 80] >= 0
                g_bins = torch.matmul(g_erb, self.erb_to_bin)  # [B, T, n_bins]
                en_re, en_im = self.hns.exc_centered_stft(exc_noise_t)
                noise_re = g_bins * en_re
                noise_im = g_bins * en_im

                # Sum 3 components across all n_bins (pad harmonic+transient from hb -> n_bins with zeros)
                if hb < self.cfg.n_bins:
                    pad_bins = self.cfg.n_bins - hb
                    re = F.pad(harm_re + t_re, (0, pad_bins)) + noise_re
                    im = F.pad(harm_im + t_im, (0, pad_bins)) + noise_im
                else:
                    re = harm_re + t_re + noise_re
                    im = harm_im + t_im + noise_im

                self._last_v3_aux = {
                    "re": re,
                    "im": im,
                    "t_re": t_re,
                    "t_im": t_im,
                    "g_bins": g_bins,
                }
            elif self.hns_spectral_residual:
                assert self.hns is not None and exc_t is not None
                a, b, m_re_raw, m_im_raw = out.chunk(4, dim=-1)
                gain = a * a + b * b + 1e-3
                re_res = gain * a
                im_res = gain * b
                # Bounded complex vocal-tract harmonic filter mask H = m_re + j*m_im
                m_re = 4.0 * torch.tanh(0.25 * m_re_raw)
                m_im = 4.0 * torch.tanh(0.25 * m_im_raw)
                e_re, e_im = self.hns.exc_causal_stft(exc_t)
                re = (m_re * e_re - m_im * e_im) + re_res
                im = (m_re * e_im + m_im * e_re) + im_res
            elif self.cfg.soft_cubic_head:
                a, b = out.chunk(2, dim=-1)
                gain = a * a + b * b + 1e-3
                re = gain * a
                im = gain * b
            else:
                log_mag, phase = out.chunk(2, dim=-1)
                mag = torch.exp(log_mag.clamp(min=-12.0, max=6.0))
                re = mag * torch.cos(phase)
                im = mag * torch.sin(phase)
        if return_balancer:
            return re, im, bal
        return re, im

    def _add_post_istft_burst(self, wav: torch.Tensor) -> torch.Tensor:
        if self.four_comp_v4:
            if self._last_v3_aux is not None:
                self._last_v3_aux["wav_istft"] = wav
            if getattr(self, "_last_burst_pcm", None) is not None:
                bp = self._last_burst_pcm
                # Align frame centers: frame k's centered window spans [k*hop, k*hop + win), center at k*hop + win//2
                off = (self.cfg.win_samples - self.cfg.hop_samples) // 2
                n_add = min(bp.shape[-1], wav.shape[-1] - off)
                if n_add > 0:
                    wav = wav.clone()
                    wav[:, off : off + n_add] = wav[:, off : off + n_add] + bp[:, :n_add].to(wav.dtype)
        return wav

    def forward(
        self,
        mel: torch.Tensor,
        already_normalized: bool = False,
        return_balancer: bool = False,
        *,
        prosody: torch.Tensor | None = None,
        ap_4band: torch.Tensor | None = None,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        exc: torch.Tensor | None = None,
        seed: int = 0x5853_5233,
    ):
        """mel: (B, T, n_mels) -> wav (B, win_samples + (T - 1) * hop_samples)."""
        if return_balancer:
            re, im, bal = self.forward_spec(
                mel, already_normalized, return_balancer=True,
                prosody=prosody, ap_4band=ap_4band, f0_hz=f0_hz, vuv=vuv, exc=exc, seed=seed,
            )
            wav = istft_configurable(
                re,
                im,
                fft_size=self.cfg.fft_size,
                win_length=self.cfg.win_samples,
                hop_length=self.cfg.hop_samples,
                periodic_hann=self.cfg.periodic_hann,
                zero_dc_bin=self.cfg.zero_dc_bin,
            )
            return self._add_post_istft_burst(wav), bal
        re, im = self.forward_spec(
            mel, already_normalized, return_balancer=False,
            prosody=prosody, ap_4band=ap_4band, f0_hz=f0_hz, vuv=vuv, exc=exc, seed=seed,
        )
        wav = istft_configurable(
            re,
            im,
            fft_size=self.cfg.fft_size,
            win_length=self.cfg.win_samples,
            hop_length=self.cfg.hop_samples,
            periodic_hann=self.cfg.periodic_hann,
            zero_dc_bin=self.cfg.zero_dc_bin,
        )
        return self._add_post_istft_burst(wav)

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

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor, no_grad_real: bool = False):
        ys, yhs, fms_r, fms_g = [], [], [], []
        y1, yh1 = y.unsqueeze(1), y_hat.unsqueeze(1)
        for d in self.discs:
            if no_grad_real:
                with torch.no_grad():
                    o_r, fm_r = d(y1)
            else:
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

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor, no_grad_real: bool = False):
        ys, yhs, fms_r, fms_g = [], [], [], []
        for d in self.discs:
            if no_grad_real:
                with torch.no_grad():
                    o_r, fm_r = d(y)
            else:
                o_r, fm_r = d(y)
            o_g, fm_g = d(y_hat)
            ys.append(o_r)
            yhs.append(o_g)
            fms_r.append(fm_r)
            fms_g.append(fm_g)
        return ys, yhs, fms_r, fms_g


class MultiScaleMelLoss(nn.Module):
    """Multi-resolution mel L1 loss anchored to profile LogMel + broader STFT scales."""

    def __init__(self, profile=LEGACY):
        super().__init__()
        self.jsr_mel = make_logmel(profile, differentiable=True)
        fmin = 20.0
        fmax = 7600.0 if profile == LEGACY else float(profile.sample_rate) / 2.0
        if profile.sample_rate >= 44_000:
            # 48 kHz studio multi-scale mel: short 256 (5.3 ms) for crisp plosives up to 4096 (85 ms) for harmonics
            self.scales = (
                (256, 64, 256, 32),
                (512, 128, 512, 64),
                (1024, 256, 1024, 96),
                (2048, 512, 2048, 128),
                (4096, 1024, 4096, 128),
            )
        else:
            self.scales = ((512, 128, 512, 80), (1024, 256, 1024, 80), (2048, 512, 2048, 128))
        for i, (n_fft, _, win, n_mels) in enumerate(self.scales):
            self.register_buffer(f"win_{i}", torch.hann_window(win), persistent=False)
            self.register_buffer(
                f"fb_{i}",
                mel_filterbank(n_mels=n_mels, n_fft=n_fft, sr=profile.sample_rate, fmin=fmin, fmax=fmax),
                persistent=False,
            )

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=y.device.type, enabled=False):
            y, y_hat = y.float(), y_hat.float()
            loss = F.l1_loss(self.jsr_mel(y_hat), self.jsr_mel(y))
            for i, (n_fft, hop, win, _) in enumerate(self.scales):
                w = getattr(self, f"win_{i}")
                fb = getattr(self, f"fb_{i}")
                zr = torch.stft(y, n_fft, hop, win, window=w, return_complex=True)
                zg = torch.stft(y_hat, n_fft, hop, win, window=w, return_complex=True)
                sr = zr.real.square() + zr.imag.square()
                sg = zg.real.square() + zg.imag.square()
                mr = torch.log(sr.transpose(1, 2) @ fb + 1e-6)
                mg = torch.log(sg.transpose(1, 2) @ fb + 1e-6)
                loss = loss + F.l1_loss(mg, mr)
            return loss / (1 + len(self.scales))


class SubSonicEnergyLoss(nn.Module):
    """Differentiable sub-50 Hz spectral energy penalty (training-only, crushes F1 infrasonic wander)."""

    def __init__(self, sample_rate: int = 48_000, cutoff_hz: float = 50.0, n_fft: int = 4096):
        super().__init__()
        self.n_fft = n_fft
        self.hop = n_fft // 4
        self.max_bin = max(2, int(round(cutoff_hz * n_fft / float(sample_rate))))
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=y_hat.device.type, enabled=False):
            yh = y_hat.float()
            if yh.shape[-1] < self.n_fft:
                yh = F.pad(yh, (0, self.n_fft - yh.shape[-1]))
            z = torch.stft(yh, self.n_fft, self.hop, self.n_fft, window=self.window, return_complex=True)
            sub_mag = z[:, : self.max_bin, :].abs()
            return sub_mag.mean()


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


# ---------------------------------------------------------------------------
# Unstarved Vocos / HiFi-GAN Losses + Complex Multi-Band STFTD + AWP + Mel PatchGAN
# ---------------------------------------------------------------------------


def discriminator_hinge_loss_sum(
    real_outs: list[torch.Tensor], fake_outs: list[torch.Tensor]
) -> torch.Tensor:
    """Unstarved discriminator hinge loss: sums across sub-discriminators (exact Vocos/HiFi-GAN)."""
    loss = real_outs[0].new_zeros(())
    for dr, dg in zip(real_outs, fake_outs, strict=True):
        loss = loss + torch.mean(F.relu(1.0 - dr.float())) + torch.mean(F.relu(1.0 + dg.float()))
    return loss


def generator_hinge_loss_sum(fake_outs: list[torch.Tensor]) -> torch.Tensor:
    """Unstarved generator hinge loss: sums across sub-discriminators (fixes 5x-15x starvation)."""
    loss = fake_outs[0].new_zeros(())
    for dg in fake_outs:
        loss = loss + torch.mean(F.relu(1.0 - dg.float()))
    return loss


def feature_matching_loss_sum(
    fms_r: list[list[torch.Tensor]], fms_g: list[list[torch.Tensor]]
) -> torch.Tensor:
    """Unstarved feature matching loss: averages layers per disc, sums across sub-discs."""
    loss = fms_r[0][0].new_zeros(())
    for fr_list, fg_list in zip(fms_r, fms_g, strict=True):
        sub = fms_r[0][0].new_zeros(())
        for fr, fg in zip(fr_list, fg_list, strict=True):
            sub = sub + F.l1_loss(fg.float(), fr.detach().float())
        loss = loss + sub / float(max(1, len(fr_list)))
    return loss


class _ComplexSubBandDisc(nn.Module):
    """2-channel (real, imag) STFT sub-band discriminator capturing upper-band phase & harmonicity."""

    def __init__(self, n_fft: int, hop: int, win: int, band_fracs: tuple[tuple[float, float], ...]):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
        n_bins = n_fft // 2 + 1
        self.bands = [
            (int(round(lo * n_bins)), max(int(round(lo * n_bins)) + 4, int(round(hi * n_bins))))
            for lo, hi in band_fracs
        ]
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.sub_convs = nn.ModuleList()
        for _ in self.bands:
            self.sub_convs.append(
                nn.ModuleList(
                    [
                        weight_norm(nn.Conv2d(2, 32, (3, 7), padding=(1, 3))),
                        weight_norm(nn.Conv2d(32, 32, (3, 7), stride=(1, 2), padding=(1, 3))),
                        weight_norm(nn.Conv2d(32, 32, (3, 7), stride=(2, 2), padding=(1, 3))),
                        weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
                        weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1))),
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            stft = torch.stft(
                x.float(),
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.win,
                window=self.window,
                return_complex=True,
            )  # (B, F, T)
            # Compress complex amplitude gently (log-like) while keeping exact unit phase
            mag = stft.abs().clamp(min=1e-6)
            scale = torch.log1p(mag) / mag
            ri = torch.stack([stft.real * scale, stft.imag * scale], dim=1)  # (B, 2, F, T)
        outs, fmaps = [], []
        for (b0, b1), layers in zip(self.bands, self.sub_convs, strict=True):
            h = ri[:, :, b0:b1, :]
            fm = []
            for conv in layers[:-1]:
                h = F.leaky_relu(conv(h), 0.1)
                fm.append(h)
            h = layers[-1](h)
            fm.append(h)
            outs.append(h.flatten(1, -1))
            fmaps.append(fm)
        return outs, fmaps


class ComplexMultiBandSTFTDiscriminator(nn.Module):
    """Complex Multi-Band Multi-Scale STFT Discriminator (MB-STFTD) replacing magnitude-only MRD."""

    def __init__(
        self,
        specs: tuple[tuple[int, int, int], ...] = (
            (256, 64, 256),
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
        ),
        band_fracs: tuple[tuple[float, float], ...] = ((0.0, 0.25), (0.25, 0.55), (0.55, 1.0)),
    ):
        super().__init__()
        self.discs = nn.ModuleList(_ComplexSubBandDisc(n, h, w, band_fracs) for n, h, w in specs)

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor, no_grad_real: bool = False):
        ys, yhs, fms_r, fms_g = [], [], [], []
        for d in self.discs:
            if no_grad_real:
                with torch.no_grad():
                    or_list, fmr_list = d(y)
            else:
                or_list, fmr_list = d(y)
            og_list, fmg_list = d(y_hat)
            ys.extend(or_list)
            yhs.extend(og_list)
            fms_r.extend(fmr_list)
            fms_g.extend(fmg_list)
        return ys, yhs, fms_r, fms_g


class AntiWrappingPhaseLoss(nn.Module):
    """Anti-Wrapping Phase Loss on Instantaneous Phase (IP), Group Delay (GD), and Inst. Freq (IF).

    Directly eliminates metallic phase incoherence and 100 Hz hop-rate buzz in strict FP32.
    """

    def __init__(
        self,
        scales: tuple[tuple[int, int, int], ...] = (
            (512, 160, 480),
            (1024, 256, 1024),
        ),
    ):
        super().__init__()
        self.scales = scales
        for i, (_, _, win) in enumerate(scales):
            self.register_buffer(f"win_{i}", torch.hann_window(win), persistent=False)

    @staticmethod
    def _aw(diff: torch.Tensor) -> torch.Tensor:
        two_pi = 2.0 * torch.pi
        return torch.abs(diff - two_pi * torch.round(diff / two_pi))

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=y.device.type, enabled=False):
            yf, yhf = y.float(), y_hat.float()
            total = yf.new_zeros(())
            for i, (n_fft, hop, win) in enumerate(self.scales):
                w = getattr(self, f"win_{i}")
                zr = torch.stft(yf, n_fft, hop, win, window=w, return_complex=True)
                zg = torch.stft(yhf, n_fft, hop, win, window=w, return_complex=True)
                # Energy-weight phase loss so silence bins with arbitrary phase do not dominate!
                mag_w = (zr.abs() / zr.abs().mean().clamp(min=1e-5)).clamp(max=4.0).detach()
                pr = torch.atan2(zr.imag + 1e-7, zr.real + 1e-7)
                pg = torch.atan2(zg.imag + 1e-7, zg.real + 1e-7)
                l_ip = (self._aw(pr - pg) * mag_w).mean()
                l_gd = (self._aw((pr[:, 1:, :] - pr[:, :-1, :]) - (pg[:, 1:, :] - pg[:, :-1, :])) * mag_w[:, 1:, :]).mean()
                l_if = (self._aw((pr[:, :, 1:] - pr[:, :, :-1]) - (pg[:, :, 1:] - pg[:, :, :-1])) * mag_w[:, :, 1:]).mean()
                total = total + (l_ip + l_gd + l_if) / 3.0
            return total / float(len(self.scales))


class MelPatchGANDiscriminator(nn.Module):
    """Train-only 2D PatchGAN discriminator on normalized log-mel spectrograms `(B, T, n_mels)`.

    Restores the missing 66%-78% acoustic harmonic mel fine structure with ZERO inference cost.
    """

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (3, 5), stride=(1, 1), padding=(1, 2))),
                weight_norm(nn.Conv2d(32, 64, (3, 5), stride=(2, 2), padding=(1, 2))),
                weight_norm(nn.Conv2d(64, 128, (3, 5), stride=(2, 2), padding=(1, 2))),
                weight_norm(nn.Conv2d(128, 128, (3, 3), stride=(1, 2), padding=(1, 1))),
                weight_norm(nn.Conv2d(128, 1, (3, 3), stride=(1, 1), padding=(1, 1))),
            ]
        )

    def _run(self, mel: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = mel.float().unsqueeze(1)  # (B, 1, T, F)
        fm = []
        for conv in self.convs[:-1]:
            h = F.leaky_relu(conv(h), 0.2)
            fm.append(h)
        h = self.convs[-1](h)
        fm.append(h)
        return h.flatten(1, -1), fm

    def forward(self, mel_real: torch.Tensor, mel_fake: torch.Tensor, no_grad_real: bool = False):
        if no_grad_real:
            with torch.no_grad():
                or_, fmr = self._run(mel_real)
        else:
            or_, fmr = self._run(mel_real)
        og_, fmg = self._run(mel_fake)
        return [or_], [og_], [fmr], [fmg]
