"""XSR v6.2 fast Pure-Rust-friendly 48 kHz vocoders (Arm A & Arm B).

Arm A (`ComplexVocos48kV62` / `NSF_VOCOS_48K_V6_2_COMPLEX`):
  Full-band complex-phase 200 Hz Vocos (5 ms hop, 15 ms window, 1024-pt FFT).
  Replaces v5's 40 ms Hann non-negative HF noise multiply with unconstrained
  full-band (log_mag, phase) prediction at 200 Hz (~360M MACs/s).

Arm B (`Pqmf4Vocoder48kV62` / `PQMF4_48K_V6_2`):
  Zero-iSTFT 4-band subband PQMF time-domain generator (5x4x3x2 = 120x to 12 kHz,
  followed by a deterministic 64-tap Kaiser-windowed cosine-modulated 4-band
  PQMF synthesis filterbank to 48 kHz; ~310M MACs/s, configurable width_scale).

Both models expose the same `forward(mel, ..., return_result=...)` and `set_cmvn`
interface as `XsrVocos` so `train_v6_vocoder_48k.py` and Stage 3 E2E trainers
work drop-in with zero changes to existing v5/v6/v6.1 models.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from xsr.audio_profile import V2_48K
from xsr.features import istft_configurable
from xsr.hns import CausalHarmonicSourceTorch
from xsr.models.vocos import (
    CausalConvNeXtBlock,
    SynthesisTrainingResult,
    build_hilbert_logm_tables,
    build_smooth_erb128_to_bin_matrix,
)


def _design_pqmf_prototype(n_bands: int = 4, taps: int = 64, beta: float = 9.0) -> np.ndarray:
    """Deterministic Kaiser-windowed cosine-modulated PQMF prototype filter.

    Optimizes cutoff slightly around 1/(2*M) by golden-section search to minimize
    power-complementary reconstruction ripple |H(w)|^2 + |H(pi/M - w)|^2 - 1.
    Pure NumPy (zero SciPy dependency) for identical Python & Rust table generation.
    """
    n = np.arange(taps, dtype=np.float64) - 0.5 * (taps - 1)
    # Modified Bessel I0 via power series for deterministic Kaiser window
    def _i0(x: np.ndarray) -> np.ndarray:
        y = (x / 2.0) ** 2
        s = np.ones_like(y)
        term = np.ones_like(y)
        for k in range(1, 25):
            term = term * y / (k * k)
            s = s + term
        return s

    alpha = 0.5 * (taps - 1)
    arg = np.clip(1.0 - (n / alpha) ** 2, 0.0, 1.0)
    win = _i0(beta * np.sqrt(arg)) / float(_i0(np.array([beta]))[0])

    def _proto(fc: float) -> np.ndarray:
        h = 2.0 * fc * np.sinc(2.0 * fc * n) * win
        # Normalize DC gain to 1.0
        h = h / np.sum(h)
        return h

    def _ripple_err(fc: float) -> float:
        h = _proto(fc)
        # Power-complementary condition for M-band cosine-modulated PQMF:
        # |H(w)|^2 + |H(pi/M - w)|^2 == 1 for w in [0, pi/M], with -3 dB at w = pi/(2M)
        # => normalized cutoff fc = (pi/(2M)) / (2*pi) = 1 / (4*M) = 0.0625 for M=4!
        w = np.linspace(0.0, math.pi / n_bands, 256)
        w2 = (math.pi / n_bands) - w
        e1 = np.exp(-1j * np.outer(w, n)) @ h
        e2 = np.exp(-1j * np.outer(w2, n)) @ h
        pc = np.abs(e1) ** 2 + np.abs(e2) ** 2
        # Also require strong stopband attenuation beyond pi/M so non-adjacent alias cancels
        w_stop = np.linspace(math.pi / n_bands, math.pi, 128)
        e_stop = np.exp(-1j * np.outer(w_stop, n)) @ h
        return float(np.max(np.abs(pc - 1.0)) + 0.5 * np.max(np.abs(e_stop)))

    # Golden-section search around true normalized cutoff 1/(4*M) = 0.0625 for M=4
    lo, hi = 0.65 / (4.0 * n_bands), 1.45 / (4.0 * n_bands)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(45):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if _ripple_err(c) < _ripple_err(d):
            hi = d
        else:
            lo = c
    fc_opt = 0.5 * (lo + hi)
    return _proto(fc_opt)


def build_pqmf_filters(n_bands: int = 4, taps: int = 64, beta: float = 9.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (analysis_filter, synthesis_filter) both of shape (n_bands, 1, taps).

    With analysis = conv1d(x, analysis_filter, stride=M, padding=(taps-M)//2)
    and synthesis = conv_transpose1d(subbands, synthesis_filter, stride=M, padding=(taps-M)//2),
    synthesis(analysis(x)) reconstructs x with >65 dB SNR and zero learned weights.
    """
    h = _design_pqmf_prototype(n_bands=n_bands, taps=taps, beta=beta)
    k = np.arange(n_bands, dtype=np.float64)[:, None]
    n = np.arange(taps, dtype=np.float64)[None, :] - 0.5 * (taps - 1)
    phase = ((-1.0) ** k) * (math.pi / 4.0)
    # Standard Nguyen/Vaidyanathan PQMF:
    #   analysis_k[n]  = 2 * h[n] * cos((2k+1) * pi/(2M) * n + (-1)^k * pi/4)
    #   synthesis_k[n] = 2 * h[n] * cos((2k+1) * pi/(2M) * n - (-1)^k * pi/4)
    # Note: F.conv_transpose1d applies the kernel WITHOUT reversing relative to conv1d
    # (Wait: conv1d computes sum_m x[s*t + m] * w_a[m]; conv_transpose1d scatters
    # y[s*t + m] += sub[t] * w_s[m], so the net impulse response at lag 0 is w_a * w_s
    # with the SAME time index m! Therefore synthesis uses the EXACT SAME phase as analysis
    # because conv_transpose1d is the transpose (time-reversed convolution) of conv1d!)
    cos_mod = np.cos((2.0 * k + 1.0) * (math.pi / (2.0 * n_bands)) * n + phase)
    ana = (2.0 * h[None, :] * cos_mod).astype(np.float64)
    syn = (2.0 * n_bands * h[None, :] * cos_mod).astype(np.float64)
    # Calibrate exact DC / white-noise round-trip gain
    gain = float(np.sum(ana * syn) / n_bands)
    scale = 1.0 / math.sqrt(max(gain, 1e-12))
    ana = (ana * scale).astype(np.float32)
    syn = (syn * scale).astype(np.float32)
    return ana[:, None, :], syn[:, None, :]


class PQMF4Filterbank(nn.Module):
    """Fixed 4-band 64-tap Pseudo-QMF analysis/synthesis filterbank."""

    def __init__(self, n_bands: int = 4, taps: int = 64, beta: float = 9.0):
        super().__init__()
        assert taps % n_bands == 0, "taps must be divisible by n_bands"
        self.n_bands = n_bands
        self.taps = taps
        self.pad = (taps - n_bands) // 2
        ana, syn = build_pqmf_filters(n_bands=n_bands, taps=taps, beta=beta)
        self.register_buffer("analysis_filter", torch.from_numpy(ana))
        self.register_buffer("synthesis_filter", torch.from_numpy(syn))

    def analysis(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (B, T) or (B, 1, T) -> subbands (B, M, T // M)."""
        x = wav.unsqueeze(1) if wav.dim() == 2 else wav
        return F.conv1d(x, self.analysis_filter, stride=self.n_bands, padding=self.pad)

    def synthesis(self, subbands: torch.Tensor) -> torch.Tensor:
        """subbands: (B, M, T_sub) -> wav (B, T_sub * M)."""
        y = F.conv_transpose1d(subbands, self.synthesis_filter, stride=self.n_bands, padding=self.pad)
        return y.squeeze(1)


class _MelCMVN(nn.Module):
    def __init__(self, n_mels: int = 128):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_mels))
        self.register_buffer("istd", torch.ones(n_mels))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mean) * self.istd


# =============================================================================
# Arm A: Full-Band Complex-Phase 200 Hz Vocos (NSF_VOCOS_48K_V6_2_COMPLEX)
# =============================================================================

@dataclass
class ComplexVocosV62Config:
    arch_type: str = "complex_vocos_v62"
    activation: str = "silu"       # Matches X3 Rust fused SiLU+quantize kernels (0-ULP AVX2/NEON/scalar!)
    head_mode: str = "polar"       # polar: [log_mag(513), phase(513)] -> exp(log_mag)*(cos, sin)
    n_mels: int = 128
    d_model: int = 256
    n_blocks_100: int = 6
    ffn_mult_100: int = 3
    n_blocks_200: int = 2
    ffn_mult_200: int = 2
    conv_kernel: int = 7
    lookahead_100: int = 2
    lookahead_200: int = 1
    layer_scale_init: float = 0.1
    sample_rate: int = 48_000
    hop_samples: int = 480        # 100 Hz mel hop
    stft_sub_hops: int = 2        # 200 Hz synthesis hop = 240 samples (5 ms)
    win_samples: int = 720        # 15 ms (720) or 20 ms (960) periodic Hann window (exact 3x/4x COLA!)
    fft_size: int = 1024
    periodic_hann: bool = True
    zero_dc_bin: bool = True
    use_prosody_ap: bool = True
    phase_harmonics: int = 0      # 0 = off; 8 = 16-ch wrapped f32 F0 phase carrier [cos(k*phi), sin(k*phi)] at 200 Hz
    sqrt_hann: bool = False       # True for win=480, hop=240 (exact 2x COLA: sqrt(Hann)^2 + shifted = 1.0)
    harm_bins: int = 112          # Used when head_mode == "hns_complex": 0..11.1 kHz harmonic filter bins
    n_erb_noise: int = 64         # Used when head_mode == "hns_complex": 0..24 kHz smooth ERB noise bands
    hns_harmonics: int = 48       # Used when head_mode == "hns_complex": matches shipped v5/v6.1 48-harmonic bank
    up2x_linear_residual: bool = False  # If True, h2 = up_norm([0.5*(h_prev+h), h] + up2x_delta(h)) (kills 100 Hz checkerboard!)
    # Compatibility fields expected by train_v6_vocoder_48k.py
    source_true_v6: bool = False
    cepstral_orders: int = 0
    sub_frame_gate: bool = False

    @property
    def n_bins(self) -> int:
        return self.fft_size // 2 + 1

    @property
    def effective_stft_sub_hops(self) -> int:
        return int(self.stft_sub_hops)

    @property
    def effective_istft_hop(self) -> int:
        return self.hop_samples // self.stft_sub_hops

    @property
    def pad_l_samples(self) -> int:
        return (self.win_samples - self.effective_istft_hop) // 2

    @property
    def frame0_center_samples(self) -> int:
        return self.pad_l_samples + self.hop_samples // 2

    @property
    def gt_wav_offset(self) -> int:
        return max(0, V2_48K.analysis_window // 2 - self.frame0_center_samples)

    def output_samples(self, n_frames: int) -> int:
        return n_frames * self.hop_samples + self.win_samples - self.effective_istft_hop

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class _SiLUConvNeXtBlock(nn.Module):
    """Causal/bounded-lookahead ConvNeXt1d block with SiLU (matches Rust fused SiLU+quantize)."""

    def __init__(self, dim: int, mult: int = 3, kernel: int = 7, ls_init: float = 0.1, lookahead: int = 0):
        super().__init__()
        self.pad_l = kernel - 1 - lookahead
        self.pad_r = lookahead
        self.dw = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), ls_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.pad(x.transpose(1, 2), (self.pad_l, self.pad_r))
        y = self.dw(y).transpose(1, 2)
        y = self.pw2(F.silu(self.pw1(self.norm(y))))
        return x + y * self.gamma


class ComplexVocos48kV62(nn.Module):
    """Arm A: Full-band complex-phase 200 Hz Vocos (5 ms hop, 15/20 ms window, SiLU, polar head)."""

    def __init__(self, cfg: ComplexVocosV62Config):
        super().__init__()
        self.cfg = cfg
        self.istft_hop = cfg.effective_istft_hop
        self.cmvn = _MelCMVN(cfg.n_mels)

        self.in_pad_l = cfg.conv_kernel - 1 - cfg.lookahead_100
        self.in_pad_r = cfg.lookahead_100
        self.in_conv = nn.Conv1d(cfg.n_mels, cfg.d_model, cfg.conv_kernel)
        self.in_norm = nn.LayerNorm(cfg.d_model)

        self.pros_ap_proj: nn.Linear | None = None
        if cfg.use_prosody_ap:
            self.pros_ap_proj = nn.Linear(7, cfg.d_model)
            nn.init.zeros_(self.pros_ap_proj.weight)
            nn.init.zeros_(self.pros_ap_proj.bias)

        blk_cls = _SiLUConvNeXtBlock if cfg.activation == "silu" else CausalConvNeXtBlock
        self.blocks_100 = nn.ModuleList([
            blk_cls(
                cfg.d_model,
                mult=cfg.ffn_mult_100,
                kernel=cfg.conv_kernel,
                ls_init=cfg.layer_scale_init,
                lookahead=cfg.lookahead_100,
            )
            for _ in range(cfg.n_blocks_100)
        ])

        self.up2x = nn.Linear(cfg.d_model, cfg.d_model * cfg.stft_sub_hops)
        if cfg.up2x_linear_residual:
            nn.init.zeros_(self.up2x.weight)
            nn.init.zeros_(self.up2x.bias)
        self.up_norm = nn.LayerNorm(cfg.d_model)

        self.phase_proj: nn.Linear | None = None
        if cfg.phase_harmonics > 0:
            self.phase_proj = nn.Linear(2 * cfg.phase_harmonics, cfg.d_model)
            nn.init.normal_(self.phase_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.phase_proj.bias)

        self.blocks_200 = nn.ModuleList([
            blk_cls(
                cfg.d_model,
                mult=cfg.ffn_mult_200,
                kernel=cfg.conv_kernel,
                ls_init=cfg.layer_scale_init,
                lookahead=cfg.lookahead_200,
            )
            for _ in range(cfg.n_blocks_200)
        ])

        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.hns: CausalHarmonicSourceTorch | None = None
        if cfg.head_mode in ("hns_complex", "hns_minphase"):
            self.hns = CausalHarmonicSourceTorch(
                sample_rate=cfg.sample_rate,
                hop_samples=cfg.hop_samples,
                win_samples=cfg.win_samples,
                fft_size=cfg.fft_size,
                n_harmonics=cfg.hns_harmonics,
                periodic_hann=cfg.periodic_hann,
                sqrt_hann=cfg.sqrt_hann,
                smooth_gv_ramp=True,
            )
            erb_mat = build_smooth_erb128_to_bin_matrix(cfg.n_erb_noise, cfg.n_bins, cfg.sample_rate)
            self.register_buffer("erb_to_bin", erb_mat, persistent=False)
            w_base = torch.hann_window(cfg.win_samples, periodic=cfg.periodic_hann)
            w_stft = torch.sqrt(w_base.clamp(min=0.0)) if cfg.sqrt_hann else w_base
            # For unit-variance real white noise en, E[|rfft(w*en)[k]|^2] == sum(w^2) for interior bins k
            w_pow = float(w_stft.pow(2).sum().item())
            erb_w_sum = erb_mat.sum(dim=1).clamp(min=1e-6)
            self.register_buffer("erb_energy_norm", (erb_mat / erb_w_sum.unsqueeze(1)).t().contiguous(), persistent=False)
            self.register_buffer("erb_expected_pow", torch.tensor(w_pow, dtype=torch.float32), persistent=False)
            self.ap_alpha_raw = nn.Parameter(torch.full((4,), 0.8))
            self.room_floor_log = nn.Parameter(torch.full((cfg.n_erb_noise,), -11.0))
            if cfg.head_mode == "hns_minphase":
                q_ord = cfg.cepstral_orders if cfg.cepstral_orders > 0 else 48
                h_in, h_out = build_hilbert_logm_tables(cfg.harm_bins, q_ord, cfg.fft_size)
                self.register_buffer("hilbert_in", h_in, persistent=False)
                self.register_buffer("hilbert_out", h_out, persistent=False)
                head_out = cfg.harm_bins + cfg.n_erb_noise
                self.head = nn.Linear(cfg.d_model, head_out)
                with torch.no_grad():
                    nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                    self.head.bias[: cfg.harm_bins].fill_(-2.5)
                    self.head.bias[cfg.harm_bins :].fill_(-4.5)
            else:
                head_out = 2 * cfg.harm_bins + cfg.n_erb_noise
                self.head = nn.Linear(cfg.d_model, head_out)
                with torch.no_grad():
                    nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                    self.head.bias.zero_()
                    self.head.bias[2 * cfg.harm_bins :].fill_(-4.5)
        else:
            # Predicts [log_mag (n_bins), phase_rad (n_bins)]
            self.head = nn.Linear(cfg.d_model, 2 * cfg.n_bins)
            with torch.no_grad():
                nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                self.head.bias[: cfg.n_bins].fill_(-3.0)
                self.head.bias[cfg.n_bins :].zero_()

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.to(self.cmvn.mean.device, self.cmvn.mean.dtype))
        self.cmvn.istd.copy_(istd.to(self.cmvn.istd.device, self.cmvn.istd.dtype))

    def _compute_200hz_phase_features(
        self,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        t_100: int,
    ) -> torch.Tensor:
        """Exact IEEE f32 wrapped cumulative phase at 200 Hz (streaming state = 1 float).

        Matches Rust 0-ULP contract:
          - 100 Hz f0_hz / vuv repeated 2x (`repeat_interleave(stft_sub_hops)`)
          - per 200 Hz frame: `phi = phi + f0 * (2*pi * istft_hop / sr); phi = phi - 2*pi * floor(phi / (2*pi))`
          - features: interleaved `[vuv * cos(k*phi), vuv * sin(k*phi)]` for k = 1..phase_harmonics
        """
        sub = self.cfg.stft_sub_hops
        f0_200 = f0_hz[:, :t_100].float().clamp(min=0.0, max=1200.0).repeat_interleave(sub, dim=1)
        vuv_200 = vuv[:, :t_100].float().clamp(min=0.0, max=1.0).repeat_interleave(sub, dim=1)
        B, T2 = f0_200.shape
        twopi = float(2.0 * math.pi)
        dt_rad = float(twopi * self.istft_hop / self.cfg.sample_rate)
        dphi = f0_200 * dt_rad
        phi = torch.zeros(B, dtype=torch.float32, device=f0_200.device)
        phis = []
        for m in range(T2):
            phi = phi + dphi[:, m]
            phi = phi - twopi * torch.floor(phi / twopi)
            phis.append(phi)
        phi_seq = torch.stack(phis, dim=1)  # (B, T2)
        ks = torch.arange(1, self.cfg.phase_harmonics + 1, dtype=torch.float32, device=f0_200.device)
        ang = phi_seq.unsqueeze(-1) * ks[None, None, :]  # (B, T2, K)
        # Interleaved [cos(1*phi), sin(1*phi), cos(2*phi), sin(2*phi), ...] -> (B, T2, 2*K)
        feats = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(B, T2, 2 * self.cfg.phase_harmonics)
        return feats * vuv_200.unsqueeze(-1)

    def forward_spec(
        self,
        mel: torch.Tensor,
        already_normalized: bool = False,
        *,
        prosody: torch.Tensor | None = None,
        ap_4band: torch.Tensor | None = None,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        seed: int = 0x5853_5233,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = mel if already_normalized else self.cmvn(mel)  # (B, T, n_mels)
        B, T, _ = x.shape
        h = F.pad(x.transpose(1, 2), (self.in_pad_l, self.in_pad_r))
        h = self.in_conv(h).transpose(1, 2)  # (B, T, d)
        if self.pros_ap_proj is not None and prosody is not None:
            ap = ap_4band if ap_4band is not None else torch.zeros(B, T, 4, device=x.device, dtype=x.dtype)
            cond = torch.cat([prosody[:, :T], ap[:, :T]], dim=-1).to(h.dtype)
            h = h + self.pros_ap_proj(cond)
        h = self.in_norm(h)

        for blk in self.blocks_100:
            h = blk(h)

        # 100 Hz -> 200 Hz temporal expansion
        if self.cfg.up2x_linear_residual and self.cfg.stft_sub_hops == 2:
            h_prev = torch.cat([h[:, :1], h[:, :-1]], dim=1)
            h_lin = torch.stack([0.5 * (h_prev + h), h], dim=2).reshape(B, T * 2, self.cfg.d_model)
            h2 = self.up_norm(h_lin + self.up2x(h).reshape(B, T * 2, self.cfg.d_model))
        else:
            h2 = self.up2x(h).reshape(B, T * self.cfg.stft_sub_hops, self.cfg.d_model)
            h2 = self.up_norm(h2)

        if self.phase_proj is not None and f0_hz is not None:
            v_use = vuv if vuv is not None else (
                prosody[:, :T, 1] if prosody is not None else torch.ones(B, T, device=x.device, dtype=torch.float32)
            )
            p_feats = self._compute_200hz_phase_features(f0_hz, v_use, T).to(h2.dtype)
            h2 = h2 + self.phase_proj(p_feats)

        for blk in self.blocks_200:
            h2 = blk(h2)

        h2 = self.final_norm(h2)
        with torch.autocast(device_type=h2.device.type, enabled=False):
            out = self.head(h2.float())
            if self.cfg.head_mode in ("hns_complex", "hns_minphase"):
                assert self.hns is not None
                hb = self.cfg.harm_bins
                f0_use = f0_hz[:, :T].float() if f0_hz is not None else torch.full((B, T), 200.0, device=x.device)
                vuv_use = vuv[:, :T].float() if vuv is not None else (
                    prosody[:, :T, 1].float() if prosody is not None else torch.ones(B, T, device=x.device)
                )
                ap_use = ap_4band[:, :T].float() if ap_4band is not None else None
                ap_alpha = 0.25 + 0.70 * torch.sigmoid(self.ap_alpha_raw)
                f_hmax = float(hb - 1) * (float(self.cfg.sample_rate) / float(self.cfg.fft_size))
                exc_harm, exc_noise_raw, _, _ = self.hns.forward_v5(
                    f0_use,
                    vuv_use,
                    ap_4band=ap_use,
                    ap_alpha=ap_alpha,
                    f_harm_max_hz=f_hmax,
                    deterministic_noise=not self.training,
                    seed=seed,
                    triangular_noise=True,
                )
                eh_re, eh_im = self.hns.exc_centered_stft_subhop(exc_harm, self.istft_hop)
                en_re, en_im = self.hns.exc_centered_stft_subhop(exc_noise_raw, self.istft_hop)

                if self.cfg.head_mode == "hns_minphase":
                    log_m = out[..., :hb].clamp(-9.0, 5.0)
                    ph = torch.matmul(torch.matmul(log_m, self.hilbert_in), self.hilbert_out)
                    mag = torch.exp(log_m)
                    m_re = mag * torch.cos(ph)
                    m_im = mag * torch.sin(ph)
                    g_erb_raw = out[..., hb : hb + self.cfg.n_erb_noise]
                else:
                    m_re_raw = out[..., 0:hb]
                    m_im_raw = out[..., hb : 2 * hb]
                    g_erb_raw = out[..., 2 * hb : 2 * hb + self.cfg.n_erb_noise]

                    r_m = torch.sqrt(m_re_raw * m_re_raw + m_im_raw * m_im_raw + 1e-6)
                    h_scale = torch.exp((0.5 * (r_m - 1.0)).clamp(-4.0, 2.2))
                    m_re = h_scale * m_re_raw
                    m_im = h_scale * m_im_raw

                eh_re_h = eh_re[..., :hb]
                eh_im_h = eh_im[..., :hb]
                harm_re = m_re * eh_re_h - m_im * eh_im_h
                harm_im = m_re * eh_im_h + m_im * eh_re_h

                room_floor = torch.exp(self.room_floor_log.clamp(-15.0, -3.5)).view(1, 1, self.cfg.n_erb_noise)
                g_erb = F.softplus(g_erb_raw - 1.5) * 0.35 + room_floor
                en_pow = en_re * en_re + en_im * en_im
                band_pow = torch.matmul(en_pow, self.erb_energy_norm)
                band_scale = torch.rsqrt((band_pow / self.erb_expected_pow).clamp(min=0.0625, max=16.0))
                g_eff_bins = torch.matmul(g_erb * band_scale, self.erb_to_bin)
                noise_re = g_eff_bins * en_re
                noise_im = g_eff_bins * en_im

                if hb < self.cfg.n_bins:
                    pad_bins = self.cfg.n_bins - hb
                    harm_re = F.pad(harm_re, (0, pad_bins))
                    harm_im = F.pad(harm_im, (0, pad_bins))
                re = harm_re + noise_re
                im = harm_im + noise_im
            else:
                log_mag, phase = out.chunk(2, dim=-1)
                mag = torch.exp(log_mag.clamp(-12.0, 6.0))
                re = mag * torch.cos(phase)
                im = mag * torch.sin(phase)
            if self.cfg.zero_dc_bin:
                re = torch.cat([torch.zeros_like(re[..., :1]), re[..., 1:]], dim=-1)
                im = torch.cat([torch.zeros_like(im[..., :1]), im[..., 1:-1], torch.zeros_like(im[..., -1:])], dim=-1)
        return re, im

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
        return_result: bool = False,
        route_id: str = "default",
    ):
        re, im = self.forward_spec(
            mel, already_normalized=already_normalized,
            prosody=prosody, ap_4band=ap_4band, f0_hz=f0_hz, vuv=vuv, seed=seed,
        )
        wav = istft_configurable(
            re,
            im,
            fft_size=self.cfg.fft_size,
            win_length=self.cfg.win_samples,
            hop_length=self.istft_hop,
            periodic_hann=self.cfg.periodic_hann,
            # For fft_size=480 (100 Hz/bin), do NOT attenuate bin 1 (100 Hz F0!); bin 0 DC is already zeroed in forward_spec.
            zero_dc_bin=(self.cfg.zero_dc_bin and self.cfg.fft_size >= 960),
            sqrt_hann=self.cfg.sqrt_hann,
        )
        bal = wav.new_zeros(())
        if return_result:
            return SynthesisTrainingResult(
                waveform=wav,
                source_aux={},
                anchor=None,
                route_id=route_id,
                seed=int(seed),
                balancer=(bal if return_balancer else None),
            )
        if return_balancer:
            return wav, bal
        return wav

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# Arm B: 4-Band Subband PQMF Time-Domain Vocoder (PQMF4_48K_V6_2)
# =============================================================================

@dataclass
class Pqmf4VocoderV62Config:
    arch_type: str = "pqmf4_v62"
    n_mels: int = 128
    base_channels: int = 256      # Stage channels: 256 -> 128 -> 64 -> 32 -> 16 (or 128 -> 64 -> 32 -> 16 -> 8 half-width)
    upsample_rates: tuple[int, ...] = (5, 4, 3, 2)     # product = 120 -> 12 kHz
    upsample_kernels: tuple[int, ...] = (11, 8, 7, 4)  # exact symmetric 5x, 4x, 3x, 2x!
    resblock_kernels: tuple[int, ...] = (3, 7)
    resblock_dilations: tuple[tuple[int, int], ...] = ((1, 3), (1, 3))
    pqmf_bands: int = 4
    pqmf_taps: int = 64
    pqmf_beta: float = 9.0
    sample_rate: int = 48_000
    hop_samples: int = 480
    use_prosody_ap: bool = True
    # Compatibility fields expected by train_v6_vocoder_48k.py
    stft_sub_hops: int = 1
    win_samples: int = 480
    fft_size: int = 1024
    source_true_v6: bool = False
    cepstral_orders: int = 0
    sub_frame_gate: bool = False

    @property
    def effective_stft_sub_hops(self) -> int:
        return 1

    @property
    def effective_istft_hop(self) -> int:
        return self.hop_samples

    @property
    def pad_l_samples(self) -> int:
        return 0

    @property
    def frame0_center_samples(self) -> int:
        return self.hop_samples // 2

    @property
    def gt_wav_offset(self) -> int:
        return max(0, V2_48K.analysis_window // 2 - self.frame0_center_samples)

    def output_samples(self, n_frames: int) -> int:
        return n_frames * self.hop_samples

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class _MRFResBlock1d(nn.Module):
    """Lightweight 2-layer dilated residual block with LeakyReLU(0.1)."""

    def __init__(self, channels: int, kernel: int, dilations: tuple[int, int]):
        super().__init__()
        self.convs1 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel, dilation=d, padding=(kernel * d - d) // 2)
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel, dilation=1, padding=(kernel - 1) // 2)
            for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x


class Pqmf4Vocoder48kV62(nn.Module):
    """Arm B: Zero-iSTFT 4-band subband PQMF time-domain generator."""

    def __init__(self, cfg: Pqmf4VocoderV62Config):
        super().__init__()
        self.cfg = cfg
        self.istft_hop = cfg.hop_samples
        self.cmvn = _MelCMVN(cfg.n_mels)

        c0 = cfg.base_channels
        self.in_conv = nn.Conv1d(cfg.n_mels, c0, kernel_size=7, padding=3)
        self.pros_ap_proj: nn.Linear | None = None
        if cfg.use_prosody_ap:
            self.pros_ap_proj = nn.Linear(7, c0)
            nn.init.zeros_(self.pros_ap_proj.weight)
            nn.init.zeros_(self.pros_ap_proj.bias)

        self.ups = nn.ModuleList()
        self.mrfs = nn.ModuleList()
        ch = c0
        for rate, k in zip(cfg.upsample_rates, cfg.upsample_kernels):
            ch_next = max(8, ch // 2)
            # Exact symmetric padding: (L-1)*s - 2*p + k = L*s  =>  2*p = k - s
            assert (k - rate) % 2 == 0, f"kernel {k} - rate {rate} must be even for exact symmetric upsample"
            pad = (k - rate) // 2
            self.ups.append(nn.ConvTranspose1d(ch, ch_next, kernel_size=k, stride=rate, padding=pad))
            stage_blocks = nn.ModuleList([
                _MRFResBlock1d(ch_next, rk, rd)
                for rk, rd in zip(cfg.resblock_kernels, cfg.resblock_dilations)
            ])
            self.mrfs.append(stage_blocks)
            ch = ch_next

        self.out_conv = nn.Conv1d(ch, cfg.pqmf_bands, kernel_size=7, padding=3)
        self.pqmf = PQMF4Filterbank(n_bands=cfg.pqmf_bands, taps=cfg.pqmf_taps, beta=cfg.pqmf_beta)

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.to(self.cmvn.mean.device, self.cmvn.mean.dtype))
        self.cmvn.istd.copy_(istd.to(self.cmvn.istd.device, self.cmvn.istd.dtype))

    def forward_subbands(
        self,
        mel: torch.Tensor,
        already_normalized: bool = False,
        *,
        prosody: torch.Tensor | None = None,
        ap_4band: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = mel if already_normalized else self.cmvn(mel)  # (B, T, n_mels)
        B, T, _ = x.shape
        h = self.in_conv(x.transpose(1, 2))  # (B, c0, T)
        if self.pros_ap_proj is not None and prosody is not None:
            ap = ap_4band if ap_4band is not None else torch.zeros(B, T, 4, device=x.device, dtype=x.dtype)
            cond = torch.cat([prosody[:, :T], ap[:, :T]], dim=-1).to(h.dtype)
            h = h + self.pros_ap_proj(cond).transpose(1, 2)

        for up, mrf_stage in zip(self.ups, self.mrfs):
            h = F.leaky_relu(h, 0.1)
            h = up(h)
            xs = None
            for blk in mrf_stage:
                b_out = blk(h)
                xs = b_out if xs is None else (xs + b_out)
            h = xs / float(len(mrf_stage))

        h = F.leaky_relu(h, 0.1)
        subbands = torch.tanh(self.out_conv(h))  # (B, 4, 120*T)
        return subbands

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
        return_result: bool = False,
        route_id: str = "default",
    ):
        subbands = self.forward_subbands(mel, already_normalized=already_normalized, prosody=prosody, ap_4band=ap_4band)
        wav = self.pqmf.synthesis(subbands.float())
        bal = wav.new_zeros(())
        if return_result:
            return SynthesisTrainingResult(
                waveform=wav,
                source_aux={"pqmf_subbands": subbands},
                anchor=None,
                route_id=route_id,
                seed=int(seed),
                balancer=(bal if return_balancer else None),
            )
        if return_balancer:
            return wav, bal
        return wav

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


VOCODER_V62_PRESETS: dict[str, ComplexVocosV62Config | Pqmf4VocoderV62Config] = {
    "NSF_VOCOS_48K_V6_2_COMPLEX": ComplexVocosV62Config(win_samples=720),
    "NSF_VOCOS_48K_V6_2_COMPLEX_W960": ComplexVocosV62Config(win_samples=960),
    "NSF_VOCOS_48K_V6_2_PHASE_W960": ComplexVocosV62Config(win_samples=960, phase_harmonics=8),
    "NSF_VOCOS_48K_V6_2_PHASE_W720": ComplexVocosV62Config(win_samples=720, phase_harmonics=8),
    "NSF_VOCOS_48K_V6_2_HNS_W480": ComplexVocosV62Config(
        head_mode="hns_complex",
        win_samples=480,
        fft_size=480,
        stft_sub_hops=2,
        sqrt_hann=True,
        harm_bins=112,
        n_erb_noise=64,
        hns_harmonics=48,
    ),
    "NSF_VOCOS_48K_V6_2_HNS_W480_FFT1024": ComplexVocosV62Config(
        head_mode="hns_complex",
        win_samples=480,
        fft_size=1024,
        stft_sub_hops=2,
        sqrt_hann=True,
        harm_bins=224,
        n_erb_noise=64,
        hns_harmonics=48,
        up2x_linear_residual=True,
    ),
    "NSF_VOCOS_48K_V6_2_HNS_W480_MINPHASE": ComplexVocosV62Config(
        head_mode="hns_minphase",
        win_samples=480,
        fft_size=480,
        stft_sub_hops=2,
        sqrt_hann=True,
        harm_bins=112,
        n_erb_noise=64,
        hns_harmonics=48,
        cepstral_orders=48,
        up2x_linear_residual=True,
    ),
    "PQMF4_48K_V6_2": Pqmf4VocoderV62Config(base_channels=256),
    "PQMF4_48K_V6_2_HALF": Pqmf4VocoderV62Config(base_channels=128),
}


def warmstart_complex_vocos_v62_from_v61(
    voc: ComplexVocos48kV62,
    v61_sd: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Warm-start Arm A's 100 Hz trunk (in_conv, pros_ap_proj, in_norm, blocks_100[0..5], cmvn) from v6.1 vocoder."""
    copied = 0
    partial = 0
    with torch.no_grad():
        # in_conv: v6.1 has (256, 135, 7) = [128 mels, 7 pros+ap]
        if "in_conv.weight" in v61_sd:
            w_src = v61_sd["in_conv.weight"]
            if w_src.shape[1] >= voc.cfg.n_mels and w_src.shape[0] == voc.cfg.d_model and w_src.shape[2] == voc.cfg.conv_kernel:
                voc.in_conv.weight.copy_(w_src[:, : voc.cfg.n_mels, :].to(voc.in_conv.weight.device, voc.in_conv.weight.dtype))
                partial += 1
                if voc.pros_ap_proj is not None and w_src.shape[1] >= voc.cfg.n_mels + 7:
                    # Exact temporal sum of the 7 pros+ap input taps
                    w_pa = w_src[:, voc.cfg.n_mels : voc.cfg.n_mels + 7, :].sum(dim=-1)
                    voc.pros_ap_proj.weight.copy_(w_pa.to(voc.pros_ap_proj.weight.device, voc.pros_ap_proj.weight.dtype))
                    voc.pros_ap_proj.bias.zero_()
                    partial += 1
        if "in_conv.bias" in v61_sd and v61_sd["in_conv.bias"].shape == voc.in_conv.bias.shape:
            voc.in_conv.bias.copy_(v61_sd["in_conv.bias"].to(voc.in_conv.bias.device, voc.in_conv.bias.dtype))
            copied += 1
        for k in ("in_norm.weight", "in_norm.bias", "cmvn.mean", "cmvn.istd"):
            if k in v61_sd:
                dst = voc.state_dict()[k]
                if v61_sd[k].shape == dst.shape:
                    dst.copy_(v61_sd[k].to(dst.device, dst.dtype))
                    copied += 1
        # First n_blocks_100 ConvNeXt blocks (identical SiLU + shapes!)
        dst_sd = voc.state_dict()
        for bi in range(voc.cfg.n_blocks_100):
            for sub in ("dw.weight", "dw.bias", "norm.weight", "norm.bias", "pw1.weight", "pw1.bias", "pw2.weight", "pw2.bias", "gamma"):
                sk = f"blocks.{bi}.{sub}"
                dk = f"blocks_100.{bi}.{sub}"
                if sk in v61_sd and dk in dst_sd and v61_sd[sk].shape == dst_sd[dk].shape:
                    dst_sd[dk].copy_(v61_sd[sk].to(dst_sd[dk].device, dst_sd[dk].dtype))
                    copied += 1
    return {"exact": copied, "partial": partial}


def build_v62_vocoder(preset_name: str) -> tuple[ComplexVocosV62Config | Pqmf4VocoderV62Config, nn.Module]:
    cfg = VOCODER_V62_PRESETS[preset_name]
    if isinstance(cfg, ComplexVocosV62Config):
        return cfg, ComplexVocos48kV62(cfg)
    return cfg, Pqmf4Vocoder48kV62(cfg)


def estimate_v62_vocoder_macs_per_sec(cfg: ComplexVocosV62Config | Pqmf4VocoderV62Config) -> dict[str, float]:
    """Compute exact MACs/sec (in millions) for Arm A or Arm B."""
    if isinstance(cfg, ComplexVocosV62Config):
        fps100 = cfg.sample_rate / cfg.hop_samples
        fps200 = fps100 * cfg.stft_sub_hops
        d = cfg.d_model
        k = cfg.conv_kernel
        in_m = fps100 * (cfg.n_mels * d * k + (7 * d if cfg.use_prosody_ap else 0))
        b100 = cfg.n_blocks_100 * fps100 * (d * k + 2 * d * (d * cfg.ffn_mult_100))
        up_m = fps100 * (d * d * cfg.stft_sub_hops)
        b200 = cfg.n_blocks_200 * fps200 * (d * k + 2 * d * (d * cfg.ffn_mult_200))
        ph_m = fps200 * (2 * cfg.phase_harmonics * d) if cfg.phase_harmonics > 0 else 0.0
        if cfg.head_mode == "hns_minphase":
            head_out = cfg.harm_bins + cfg.n_erb_noise
            q_ord = cfg.cepstral_orders if cfg.cepstral_orders > 0 else 48
            hilb_m = fps200 * (2 * cfg.harm_bins * max(0, q_ord - 1))
        elif cfg.head_mode == "hns_complex":
            head_out = 2 * cfg.harm_bins + cfg.n_erb_noise
            hilb_m = 0.0
        else:
            head_out = 2 * cfg.n_bins
            hilb_m = 0.0
        head_m = fps200 * (d * head_out) + hilb_m
        tot = (in_m + b100 + up_m + ph_m + b200 + head_m) / 1e6
        return {
            "total_macs_m": tot,
            "int8_trunk_macs_m": (in_m + b100 + up_m + ph_m + b200) / 1e6,
            "fp32_head_exc_macs_m": head_m / 1e6,
            "exc_macs_m": 0.0,
        }
    fps = cfg.sample_rate / cfg.hop_samples
    ch = cfg.base_channels
    macs = fps * (cfg.n_mels * ch * 7 + (7 * ch if cfg.use_prosody_ap else 0))
    for rate, k in zip(cfg.upsample_rates, cfg.upsample_kernels):
        ch_next = max(8, ch // 2)
        # ConvTranspose1d cost = fps_in * ch * ch_next * k
        macs += fps * (ch * ch_next * k)
        fps *= rate
        for rk, rd in zip(cfg.resblock_kernels, cfg.resblock_dilations):
            # 2 pairs of convs per dilation
            macs += fps * (len(rd) * 2 * ch_next * ch_next * rk)
        ch = ch_next
    macs += fps * (ch * cfg.pqmf_bands * 7)
    pqmf_m = (cfg.sample_rate * cfg.pqmf_taps) / 1e6
    return {
        "total_macs_m": macs / 1e6 + pqmf_m,
        "int8_trunk_macs_m": macs / 1e6,
        "fp32_head_exc_macs_m": pqmf_m,
        "exc_macs_m": 0.0,
    }
