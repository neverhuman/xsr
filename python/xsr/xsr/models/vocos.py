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
class SynthesisTrainingResult:
    """Immutable per-call synthesis result preventing two-draw / multi-route state races."""

    waveform: torch.Tensor
    source_aux: dict[str, torch.Tensor] | None
    anchor: torch.Tensor | None
    route_id: str = "default"
    seed: int = 0x5853_5233
    balancer: torch.Tensor | None = None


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
    source_true_v6: bool = False
    no_quiet_smooth: bool = False
    harm_bins: int = 683  # 0..16 kHz (v3), 768 (v4), 427 (~10 kHz L0 harmonic cutoff in v5/v6!)
    n_erb_noise: int = 80
    lookahead_blocks: int = 0  # v6: ConvNeXt blocks 0..lookahead_blocks-1 get 1-frame DW lookahead within budget
    exc_stride: int = 1  # v6: strided exc_in/exc_mid projection (4 -> 480->120) for speed-positive d=320
    ap_conditioning: bool = False
    zero_dc_bin: bool = False
    fp32_weights: bool = False
    sub_frame_gate: bool = False  # v6.1: 4-subframe (2.5 ms) continuous post-iSTFT amplitude gate
    use_burst_head: bool = False  # v6.1: sparse post-iSTFT 16-tap plosive burst synthesizer on source_true_v6
    sqrt_hann: bool = False  # v6.1: periodic sqrt(Hann)=sin(pi*n/W) window for 0.000 dB 100Hz ripple at 50% overlap (win=960, hop=480)
    smooth_gv_ramp: bool = False  # v6.1: sample-level linear voicing/shimmer ramp across hop (kills 10ms lpc_kurt~flux step!)
    cepstral_orders: int = 0  # v6.1: causal min-phase cepstral/Hilbert order Q (e.g. 64; 0 = legacy 2*hb)
    stft_sub_hops: int = 1  # v6.1: iSTFT sub-hops per 100 Hz frame (2 -> 200 Hz hop=240 K=4 exact COLA with win=960!)
    harm_filter_mode: str = ""  # v6.1: explicit fail-closed filter mode ("hilbert_logm_v1" or "cepstral_flat_v1"; "" for legacy)

    @property
    def effective_stft_sub_hops(self) -> int:
        return max(1, int(self.stft_sub_hops)) if (self.source_true_v5 or self.source_true_v6) else 1

    @property
    def effective_istft_hop(self) -> int:
        sub = self.effective_stft_sub_hops
        if self.hop_samples % sub != 0:
            raise ValueError(f"hop_samples ({self.hop_samples}) must be divisible by stft_sub_hops ({sub})")
        return self.hop_samples // sub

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
        return int(n_frames) * self.hop_samples + self.win_samples - self.effective_istft_hop

    @property
    def feature_profile(self):
        if (self.sample_rate, self.hop_samples, self.n_mels) == (
            V2_48K.sample_rate, V2_48K.hop_samples, V2_48K.n_mels
        ) and self.fft_size in (V2_48K.fft_size, 1024, 512, 480):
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
        if not self.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5 and not self.source_true_v6:
            del out["three_comp_v3"]
            del out["four_comp_v4"]
            del out["source_true_v5"]
            del out["source_true_v6"]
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
            if not self.source_true_v6:
                del out["source_true_v6"]
            if not self.no_quiet_smooth:
                del out["no_quiet_smooth"]
        if self.lookahead_blocks == 0:
            del out["lookahead_blocks"]
        if self.exc_stride == 1:
            del out["exc_stride"]
        if not self.ap_conditioning:
            del out["ap_conditioning"]
        if not self.zero_dc_bin:
            del out["zero_dc_bin"]
        if not self.fp32_weights:
            del out["fp32_weights"]
        if not self.sub_frame_gate:
            del out["sub_frame_gate"]
        if not self.use_burst_head:
            del out["use_burst_head"]
        if not self.sqrt_hann:
            del out["sqrt_hann"]
        if not self.smooth_gv_ramp:
            del out["smooth_gv_ramp"]
        if self.cepstral_orders == 0:
            del out["cepstral_orders"]
        if self.stft_sub_hops <= 1:
            del out["stft_sub_hops"]
        if not self.harm_filter_mode:
            del out["harm_filter_mode"]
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

# Source-True v6.0.0 Vocoder (Track B):
# - d_model=320, ffn_mult=3 (960), n_blocks=8, lookahead_blocks=2 (within 2-frame budget = 0 ms extra TTFA!)
# - 128 smooth analytic ERB bands (ZERO piecewise kinks -> eliminates 12 kHz ridge structurally!)
# - 10-ch source_ctrl_head: wires AR(1) cycle jitter/shimmer [6..7] + 2-ch pitch-period 4-16 kHz HF noise gate [8..9]
# - Strided exc_in/exc_mid (exc_stride=4: 480->120) so d_model=320 stays speed-positive in Pure Rust!
_STUDIO_48K_V6_VOCOS = dict(
    sample_rate=V2_48K.sample_rate, hop_samples=V2_48K.hop_samples,
    win_samples=V2_48K.synthesis_window, fft_size=V2_48K.fft_size,
    n_bins=V2_48K.fft_size // 2 + 1, n_mels=V2_48K.n_mels,
    periodic_hann=V2_48K.periodic_hann, soft_cubic_head=True,
    prosody_conditioning=True, ap_conditioning=True,
    use_hns=True, hns_harmonics=48,
    hns_spectral_residual=False, three_comp_v3=False, four_comp_v4=False,
    source_true_v5=True, source_true_v6=True, no_quiet_smooth=True,
    harm_bins=427, n_erb_noise=128,
    lookahead_blocks=2, exc_stride=4,
    zero_dc_bin=True, fp32_weights=False,
)

# Source-True v6.1.0 Vocoder (200 Hz K=4 Causal Cepstral Minimum-Phase Breakthrough):
# - 20 ms K=4 exact-COLA periodic Hann synthesis (win=960, hop_istft=240, fft=1024, stft_sub_hops=2):
#   gives ~2.97 ms natural plosive onsets (vs 5.71 ms at win=1920) AND +0.70 dB zero-ripple OLA!
# - Causal C=64 real-cepstrum minimum-phase harmonic vocal tract (`log|H| = C*c`, `arg(H) = -S*c`)
#   structurally locks LPC phase variance into human [0.356, 0.398] and kills linear-phase pre-ringing!
# - 100 Hz d=256 ConvNeXt trunk + exc_stride=4 + 384-out head (-60% head MACs vs v6.0's 950, -9.4% FFT ops,
#   ZERO burst_head, ZERO 4th hf_gate FFT) -> strictly FASTER than v6.0.0 on 3995WX & M3 Ultra!
# - Post-iSTFT 4-subframe (2.5 ms) continuous amplitude gate (`sub_env_head`) + live AR(1) jitter/shimmer.
_STUDIO_48K_V6_1_VOCOS = dict(
    sample_rate=V2_48K.sample_rate, hop_samples=V2_48K.hop_samples,
    win_samples=960, fft_size=1024,
    n_bins=513, n_mels=V2_48K.n_mels,
    periodic_hann=True, sqrt_hann=False, smooth_gv_ramp=True, soft_cubic_head=True,
    prosody_conditioning=True, ap_conditioning=True,
    use_hns=True, hns_harmonics=48,
    hns_spectral_residual=False, three_comp_v3=False, four_comp_v4=False,
    source_true_v5=True, source_true_v6=True, no_quiet_smooth=True,
    harm_bins=214, n_erb_noise=128,
    lookahead_blocks=2, exc_stride=4,
    zero_dc_bin=True, fp32_weights=False,
    sub_frame_gate=True, use_burst_head=False,
    cepstral_orders=64, stft_sub_hops=2, harm_filter_mode="hilbert_logm_v1",
)


def build_hilbert_logm_tables(
    harm_bins: int, cep_orders: int, fft_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact FP32 factored discrete Hilbert tables (`[harm_bins, Q-1]`, `[Q-1, harm_bins]`).

    Exact mirror of `crates/xsr-audio/src/istft.rs::PortableIstft::build_hilbert_logm_tables`:
      `ph = (log_m @ h_in) @ h_out` equals `Im(RFFT_N(IRFFT_N(replicate_pad(log_m)) * lifter_{1..Q-1}))[:harm_bins]`
      to `< 1e-6`, runs at 100 Hz (`0.001 ms/frame`), and commutes linearly with 100->200 Hz interpolation!
    """
    import math as _m
    nb = fft_size // 2 + 1
    hb = min(harm_bins, nb)
    qc = max(0, min(cep_orders - 1, fft_size // 2 - 1))
    qs = torch.arange(1, qc + 1, dtype=torch.float64)
    ks = torch.arange(0, nb, dtype=torch.float64)
    wk = torch.full((nb,), 2.0 / float(fft_size), dtype=torch.float64)
    wk[0] = 1.0 / float(fft_size)
    wk[-1] = 1.0 / float(fft_size)
    tau_over_n = (2.0 * _m.pi) / float(fft_size)
    cos_full = torch.cos(tau_over_n * ks[:, None] * qs[None, :]) * wk[:, None]  # [nb, qc]
    h_in = cos_full[:hb].clone()
    if hb > 0:
        h_in[hb - 1] = cos_full[hb - 1 :].sum(dim=0)
    ks_h = torch.arange(0, hb, dtype=torch.float64)
    h_out = -2.0 * torch.sin(tau_over_n * qs[:, None] * ks_h[None, :])  # [qc, hb]
    return h_in.float().contiguous(), h_out.float().contiguous()


def build_cepstral_mp_tables(harm_bins: int, cep_orders: int, fft_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact FP32 causal Hilbert cepstral minimum-phase basis `[harm_bins, cep_orders]` (exact Rust mirror).

    Matches `crates/xsr-audio/src/istft.rs::PortableIstft::build_cepstral_lifter` + `rfft_real_f32_n2`:
      `q == 0 -> (1.0, 0.0)`, `q >= 1 -> scale = 2.0`,
      `cos_tbl[k, q] = scale * cos(2*pi*k*q/N)`, `sin_tbl[k, q] = -scale * sin(2*pi*k*q/N)`.
    """
    import math as _m
    cos_tbl = torch.zeros((harm_bins, cep_orders), dtype=torch.float32)
    sin_tbl = torch.zeros((harm_bins, cep_orders), dtype=torch.float32)
    tau_over_n = (2.0 * _m.pi) / float(fft_size)
    k = torch.arange(harm_bins, dtype=torch.float64).unsqueeze(1)
    q = torch.arange(cep_orders, dtype=torch.float64).unsqueeze(0)
    angles = tau_over_n * k * q
    scale = torch.where(q == 0, torch.ones_like(q), torch.full_like(q, 2.0))
    cos_tbl.copy_((scale * torch.cos(angles)).float())
    sin_tbl.copy_((-scale * torch.sin(angles)).float())
    if cep_orders > 0:
        cos_tbl[:, 0] = 1.0
        sin_tbl[:, 0] = 0.0
    return cos_tbl, sin_tbl


def _hybrid_erb96_centers(sr: int) -> torch.Tensor:
    import math as _m
    e_hi = 21.4 * _m.log10(1.0 + 0.00437 * 8000.0)
    c_lo = (10.0 ** (torch.linspace(0.0, e_hi, 49) / 21.4) - 1.0) / 0.00437
    c_lo = c_lo[:-1]
    c_mid = torch.linspace(8000.0, 16000.0, 33)[:-1]
    c_hi = torch.linspace(16000.0, 0.5 * sr, 16)
    return torch.cat([c_lo, c_mid, c_hi], dim=0)


def _smooth_erb128_centers(n_erb: int, sr: int, f_knee: float = 2800.0) -> torch.Tensor:
    """C^infinity smooth tempered-ERB band centers across [0, sr/2] (zero kinks at 8/12/16 kHz!)."""
    import math as _m
    w_max = _m.log1p((0.5 * sr) / f_knee)
    w_grid = torch.linspace(0.0, w_max, n_erb, dtype=torch.float32)
    return f_knee * torch.expm1(w_grid)


def build_smooth_erb128_to_bin_matrix(n_erb: int, n_bins: int, sr: int, f_knee: float = 2800.0) -> torch.Tensor:
    """v6 Smooth 128-band tempered-ERB -> FFT bin interpolation matrix `[n_erb, n_bins]` (exact Rust mirror).

    Covers 0..24 kHz smoothly with ~78 bands across 4..24 kHz and ZERO piecewise spacing kinks
    (structurally eliminating v5's 12 kHz ridge!). Every FFT bin column sums identically to 1.0.
    """
    freqs = torch.linspace(0.0, 0.5 * sr, n_bins, dtype=torch.float32)
    centers = _smooth_erb128_centers(n_erb, sr, f_knee=f_knee)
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


def build_hf_band_mask(n_bins: int, sr: int, f_lo: float = 4000.0, f_hi: float = 16000.0, trans_hz: float = 500.0) -> torch.Tensor:
    """Smooth C^1 cosine-tapered 4-16 kHz frequency mask `[1, 1, n_bins]` for v6 HF pitch-period noise gate."""
    import math as _m
    freqs = torch.linspace(0.0, 0.5 * sr, n_bins, dtype=torch.float32)
    mask = torch.zeros(n_bins, dtype=torch.float32)
    lo0 = f_lo - trans_hz
    hi1 = f_hi + trans_hz
    for b in range(n_bins):
        f = float(freqs[b].item())
        if f <= lo0 or f >= hi1:
            mask[b] = 0.0
        elif f < f_lo:
            mask[b] = 0.5 * (1.0 - _m.cos(_m.pi * (f - lo0) / max(trans_hz, 1.0)))
        elif f <= f_hi:
            mask[b] = 1.0
        else:
            mask[b] = 0.5 * (1.0 + _m.cos(_m.pi * (f - f_hi) / max(trans_hz, 1.0)))
    return mask.view(1, 1, n_bins)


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
    "NSF_VOCOS_48K_V6": VocosConfig(d_model=320, ffn_mult=3, n_blocks=8, lookahead=2, **_STUDIO_48K_V6_VOCOS),
    "NSF_VOCOS_48K_V6_1": VocosConfig(d_model=256, ffn_mult=3, n_blocks=8, lookahead=2, **_STUDIO_48K_V6_1_VOCOS),
    "NSF_VOCOS_48K_V6_2_KESTREL_W480": VocosConfig(
        d_model=256,
        ffn_mult=3,
        n_blocks=8,
        lookahead=2,
        sample_rate=V2_48K.sample_rate,
        hop_samples=V2_48K.hop_samples,
        win_samples=480,
        fft_size=512,
        n_bins=257,
        n_mels=V2_48K.n_mels,
        periodic_hann=True,
        sqrt_hann=True,
        stft_sub_hops=2,
        soft_cubic_head=True,
        prosody_conditioning=True,
        ap_conditioning=True,
        use_hns=True,
        hns_harmonics=48,
        hns_spectral_residual=False,
        three_comp_v3=False,
        four_comp_v4=False,
        source_true_v5=True,
        no_quiet_smooth=True,
        harm_bins=108,
        n_erb_noise=96,
        zero_dc_bin=True,
        fp32_weights=False,
    ),
    "NSF_VOCOS_48K_V6_2_KESTREL_W720": VocosConfig(
        d_model=256,
        ffn_mult=3,
        n_blocks=8,
        lookahead=2,
        sample_rate=V2_48K.sample_rate,
        hop_samples=V2_48K.hop_samples,
        win_samples=720,
        fft_size=1024,
        n_bins=513,
        n_mels=V2_48K.n_mels,
        periodic_hann=True,
        sqrt_hann=False,
        stft_sub_hops=2,
        soft_cubic_head=True,
        prosody_conditioning=True,
        ap_conditioning=True,
        use_hns=True,
        hns_harmonics=48,
        hns_spectral_residual=False,
        three_comp_v3=False,
        four_comp_v4=False,
        source_true_v5=True,
        no_quiet_smooth=True,
        harm_bins=214,
        n_erb_noise=96,
        zero_dc_bin=True,
        fp32_weights=False,
    ),
    "NSF_VOCOS_48K_V6_2_KESTREL_W960": VocosConfig(
        d_model=256,
        ffn_mult=3,
        n_blocks=8,
        lookahead=2,
        sample_rate=V2_48K.sample_rate,
        hop_samples=V2_48K.hop_samples,
        win_samples=960,
        fft_size=1024,
        n_bins=513,
        n_mels=V2_48K.n_mels,
        periodic_hann=True,
        sqrt_hann=False,
        stft_sub_hops=2,
        soft_cubic_head=True,
        prosody_conditioning=True,
        ap_conditioning=True,
        use_hns=True,
        hns_harmonics=48,
        hns_spectral_residual=False,
        three_comp_v3=False,
        four_comp_v4=False,
        source_true_v5=True,
        no_quiet_smooth=True,
        harm_bins=214,
        n_erb_noise=96,
        zero_dc_bin=True,
        fp32_weights=False,
    ),
    "NSF_VOCOS_48K_V6_2_KESTREL_W1440": VocosConfig(
        d_model=256,
        ffn_mult=3,
        n_blocks=8,
        lookahead=2,
        sample_rate=V2_48K.sample_rate,
        hop_samples=V2_48K.hop_samples,
        win_samples=1440,
        fft_size=2048,
        n_bins=1025,
        n_mels=V2_48K.n_mels,
        periodic_hann=True,
        sqrt_hann=False,
        stft_sub_hops=2,
        soft_cubic_head=True,
        prosody_conditioning=True,
        ap_conditioning=True,
        use_hns=True,
        hns_harmonics=48,
        hns_spectral_residual=False,
        three_comp_v3=False,
        four_comp_v4=False,
        source_true_v5=True,
        no_quiet_smooth=True,
        harm_bins=427,
        n_erb_noise=96,
        zero_dc_bin=True,
        fp32_weights=False,
    ),
}


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, mult: int = 3, kernel: int = 7, ls_init: float = 0.1, lookahead: int = 0):
        super().__init__()
        self.k = kernel
        self.lookahead = max(0, min(int(lookahead), kernel - 1))
        self.dw = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), ls_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        pad_l = self.k - 1 - self.lookahead
        pad_r = self.lookahead
        y = self.dw(F.pad(x.transpose(1, 2), (pad_l, pad_r))).transpose(1, 2)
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
        self.source_true_v6 = bool(cfg.use_hns and cfg.source_true_v6)
        self.source_true_v5 = bool(cfg.use_hns and (cfg.source_true_v5 or cfg.source_true_v6))
        self.sub_frame_gate = bool(self.source_true_v6 and cfg.sub_frame_gate)
        self.use_burst_head = bool(self.source_true_v6 and cfg.use_burst_head)
        self.cepstral_orders = int(cfg.cepstral_orders) if self.source_true_v6 else 0
        self.harm_filter_mode = str(cfg.harm_filter_mode or "")
        if self.cepstral_orders > 0:
            if self.harm_filter_mode == "":
                self.harm_filter_mode = "cepstral_flat_v1"
            if self.harm_filter_mode not in ("hilbert_logm_v1", "cepstral_flat_v1"):
                raise ValueError(
                    f"unsupported harm_filter_mode {self.harm_filter_mode!r} for cepstral_orders={self.cepstral_orders}"
                )
        self.is_hilbert_logm = bool(
            self.source_true_v6 and self.cepstral_orders > 0 and self.harm_filter_mode == "hilbert_logm_v1"
        )
        self.stft_sub_hops = cfg.effective_stft_sub_hops
        self.istft_hop = cfg.effective_istft_hop
        if self.cepstral_orders > cfg.fft_size // 2:
            raise ValueError(f"cepstral_orders ({self.cepstral_orders}) exceeds fft_size//2 ({cfg.fft_size // 2})")
        self.four_comp_v4 = bool(cfg.use_hns and cfg.four_comp_v4 and not self.source_true_v5)
        self.three_comp_v3 = bool(cfg.use_hns and cfg.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5)
        self.hns_spectral_residual = bool(
            cfg.use_hns and cfg.hns_spectral_residual and not self.three_comp_v3 and not self.four_comp_v4 and not self.source_true_v5
        )
        self.no_quiet_smooth = bool(cfg.no_quiet_smooth)
        self.harm_bins = int(min(cfg.harm_bins, cfg.n_bins))
        self.n_erb_noise = int(cfg.n_erb_noise)
        self.lookahead_blocks = max(0, min(int(cfg.lookahead_blocks), cfg.n_blocks, self.lookahead))
        self.in_conv_lookahead = max(0, self.lookahead - self.lookahead_blocks)
        self.exc_stride = max(1, int(cfg.exc_stride))
        if self.use_hns and (cfg.hop_samples % self.exc_stride != 0):
            raise ValueError(f"hop_samples ({cfg.hop_samples}) must be divisible by exc_stride ({self.exc_stride})")
        self.exc_mid_idx = cfg.n_blocks // 2
        self._last_v3_aux: dict[str, torch.Tensor] | None = None
        self._last_anchor: torch.Tensor | None = None
        self._last_burst_pcm: torch.Tensor | None = None
        if self.use_hns:
            self.hns = CausalHarmonicSourceTorch(
                sample_rate=cfg.sample_rate,
                hop_samples=cfg.hop_samples,
                win_samples=cfg.win_samples,
                fft_size=cfg.fft_size,
                n_harmonics=cfg.hns_harmonics,
                periodic_hann=cfg.periodic_hann,
                sqrt_hann=cfg.sqrt_hann,
                smooth_gv_ramp=cfg.smooth_gv_ramp,
            )
            exc_in_dim = cfg.hop_samples // self.exc_stride
            self.exc_in = nn.Linear(exc_in_dim, cfg.d_model)
            self.exc_mid = nn.Linear(exc_in_dim, cfg.d_model)
        else:
            self.hns = None
            self.exc_in = None
            self.exc_mid = None
        if self.source_true_v5:
            if self.source_true_v6 or self.n_erb_noise != 96 or self.stft_sub_hops > 1:
                erb_mat = build_smooth_erb128_to_bin_matrix(self.n_erb_noise, cfg.n_bins, cfg.sample_rate)
            else:
                erb_mat = build_hybrid_erb96_to_bin_matrix(self.n_erb_noise, cfg.n_bins, cfg.sample_rate)
            self.register_buffer("erb_to_bin", erb_mat, persistent=False)
            w_base = torch.hann_window(cfg.win_samples, periodic=True)
            w_stft = torch.sqrt(w_base.clamp(min=0.0)) if cfg.sqrt_hann else w_base
            w_pow = float(w_stft.pow(2).sum().item()) * 0.5
            erb_w_sum = erb_mat.sum(dim=1).clamp(min=1e-6)  # [n_erb]
            self.register_buffer("erb_energy_norm", (erb_mat / erb_w_sum.unsqueeze(1)).t().contiguous(), persistent=False)  # [n_bins, n_erb]
            self.register_buffer("erb_expected_pow", torch.tensor(w_pow, dtype=torch.float32), persistent=False)
            if self.source_true_v6:
                self.register_buffer("hf_band_mask", build_hf_band_mask(cfg.n_bins, cfg.sample_rate), persistent=False)
                if self.is_hilbert_logm:
                    h_in, h_out = build_hilbert_logm_tables(self.harm_bins, self.cepstral_orders, cfg.fft_size)
                    self.register_buffer("hilbert_in", h_in, persistent=False)
                    self.register_buffer("hilbert_out", h_out, persistent=False)
                elif self.cepstral_orders > 0:
                    cep_c, cep_s = build_cepstral_mp_tables(self.harm_bins, self.cepstral_orders, cfg.fft_size)
                    self.register_buffer("cep_cos", cep_c, persistent=False)
                    self.register_buffer("cep_sin", cep_s, persistent=False)
            # Cepstral v6.1 widens AP slope to [0.10, 0.90] initialized at 0.50 (raw=0.0) so 2-8 kHz
            # voiced harmonics aren't crushed into Gaussian noise (fixes fast:E_2-4k~lpc_kurt sign!).
            self.ap_alpha_raw = nn.Parameter(torch.full((4,), 0.0 if self.cepstral_orders > 0 else 1.6))
            self.room_floor_log = nn.Parameter(torch.full((self.n_erb_noise,), -6.2))
            sc_out = 10 if self.source_true_v6 else 8
            self.source_ctrl_head = nn.Linear(cfg.d_model, sc_out)
            nn.init.zeros_(self.source_ctrl_head.weight)
            nn.init.zeros_(self.source_ctrl_head.bias)
            self.source_ctrl_head.bias.data[0] = -0.5
            self.source_ctrl_head.bias.data[2] = -3.0
            # Calibrate jitter/shimmer for 20 ms win=960 (preserves ~2x more cycle-level modulation than 40 ms win=1920):
            # bias[6]=-4.2 -> sigma_jit=0.00059 (~0.16% jitter), bias[7]=-5.2 -> sigma_shim=0.00082 (~0.07 dB shimmer).
            self.source_ctrl_head.bias.data[6] = -4.2 if self.cepstral_orders > 0 else -4.0
            self.source_ctrl_head.bias.data[7] = -5.2 if self.cepstral_orders > 0 else -4.0
            if self.source_true_v6:
                self.source_ctrl_head.bias.data[8] = -2.70 if self.sub_frame_gate else -3.0  # live grad above 0.06 deadzone on v6.1
                self.source_ctrl_head.bias.data[9] = 0.0   # hf_gate_phase starts at 0 rad
            if self.sub_frame_gate:
                if cfg.hop_samples % 4 != 0:
                    raise ValueError(f"hop_samples ({cfg.hop_samples}) must be divisible by 4 for sub_frame_gate")
                self.sub_env_head = nn.Linear(cfg.d_model, 4)
                nn.init.zeros_(self.sub_env_head.weight)
                nn.init.zeros_(self.sub_env_head.bias)
                sub_hop = cfg.hop_samples // 4
                self.register_buffer(
                    "sub_env_alpha",
                    torch.arange(1, sub_hop + 1, dtype=torch.float32) / float(sub_hop),
                    persistent=False,
                )
            if self.use_burst_head:
                self.burst_head = nn.Linear(cfg.d_model, 19)
                nn.init.zeros_(self.burst_head.weight)
                nn.init.zeros_(self.burst_head.bias)
                # Break bilinear zero saddle point (b_gate * b_fir) at step 0:
                # small live gate above 0.05 deadzone (sigmoid(-2.40)=0.083 -> b_gate=0.035) + weak HP dipole FIR
                self.burst_head.bias.data[0] = -2.40
                self.burst_head.bias.data[3] = 0.50
                self.burst_head.bias.data[4] = -0.50
                self.register_buffer("burst_n_axis", torch.arange(cfg.hop_samples, dtype=torch.float32), persistent=False)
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
            CausalConvNeXtBlock(
                cfg.d_model,
                cfg.ffn_mult,
                cfg.conv_kernel,
                cfg.layer_scale_init,
                lookahead=(1 if i < self.lookahead_blocks else 0),
            )
            for i in range(cfg.n_blocks)
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        if self.is_hilbert_logm:
            # Source-True v6.1 Hilbert Log-Mag: 100 Hz [log_m(hb), G_erb(n_erb_noise)] -> 214 + 128 = 342!
            head_out = self.harm_bins + self.n_erb_noise
        elif self.source_true_v6 and self.cepstral_orders > 0:
            # Source-True v6.1 Cepstral: stft_sub_hops * [c_raw(C), G_erb(n_erb_noise)] -> 2 * (64 + 128) = 384!
            sub_stride = self.cepstral_orders + self.n_erb_noise
            head_out = self.stft_sub_hops * sub_stride
        elif self.source_true_v5:
            # Source-True v5 (or v6.2 Kestrel W480 with stft_sub_hops=2):
            # stft_sub_hops * [H_re(hb), H_im(hb), G_erb(n_erb_noise)]
            head_out = self.stft_sub_hops * (2 * self.harm_bins + self.n_erb_noise)
        elif self.three_comp_v3 or self.four_comp_v4:
            # [T_a(hb), T_b(hb), H_a(hb), H_b(hb), G_erb(n_erb_noise)]
            head_out = 4 * self.harm_bins + self.n_erb_noise
        elif self.hns_spectral_residual:
            head_out = 4 * cfg.n_bins
        else:
            head_out = 2 * cfg.n_bins
        self.head = nn.Linear(cfg.d_model, head_out)
        if self.is_hilbert_logm:
            # LF-calibrated log|H| initial bias (-1.35 @ 0 Hz -> -2.55 @ 2 kHz -> -3.0 @ 4..10 kHz)
            # + quiet ERB noise logits (-3.0) so voiced 0-10 kHz harmonics lead cleanly from Step 0!
            freqs = torch.linspace(0.0, float(self.harm_bins - 1) * (cfg.sample_rate / cfg.fft_size), self.harm_bins)
            lm_bias = (-1.35 - 0.55 * torch.log1p(freqs / 400.0)).clamp(min=-3.05, max=-1.30)
            with torch.no_grad():
                nn.init.normal_(self.head.weight, mean=0.0, std=0.005)
                self.head.bias[: self.harm_bins].copy_(lm_bias)
                self.head.bias[self.harm_bins :].fill_(-3.0)
        elif self.source_true_v6 and self.cepstral_orders > 0:
            sub_stride = self.cepstral_orders + self.n_erb_noise
            # Symmetric sub-hop initialization (prevents 100 Hz sub0/sub1 symmetry breaking!)
            # and quiet initial ERB noise bias (-3.5 -> g_erb ~ 0.0023, matching v6.0.0 floor).
            w0 = torch.empty((sub_stride, cfg.d_model), dtype=self.head.weight.dtype)
            nn.init.normal_(w0, mean=0.0, std=0.005)
            b0 = torch.zeros(sub_stride, dtype=self.head.bias.dtype)
            b0[0] = -2.0  # conservative initial harmonic log-gain c[0]
            b0[self.cepstral_orders :] = -3.5  # quiet initial ERB noise logits
            with torch.no_grad():
                for s in range(self.stft_sub_hops):
                    self.head.weight.data[s * sub_stride : (s + 1) * sub_stride].copy_(w0)
                    self.head.bias.data[s * sub_stride : (s + 1) * sub_stride].copy_(b0)

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.float())
        self.cmvn.istd.copy_(istd.float())

    def _forward_spec_core(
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
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor] | None,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Pure per-call spectral synthesis returning local `(re, im, bal, aux, anchor, burst_pcm)`."""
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
        pad_l = self.k_in - 1 - self.in_conv_lookahead
        pad_r = self.in_conv_lookahead
        x = self.in_conv(F.pad(x.transpose(1, 2), (pad_l, pad_r))).transpose(1, 2)
        exc_t: torch.Tensor | None = None
        exc_feat: torch.Tensor | None = None
        exc_noise_t: torch.Tensor | None = None
        exc_noise_raw: torch.Tensor | None = None
        ar_z_v6: torch.Tensor | None = None
        hns_phase_v4: torch.Tensor | None = None
        hns_gv_v4: torch.Tensor | None = None
        f0_used: torch.Tensor | None = None
        vuv_used: torch.Tensor | None = None
        ap_alpha_used: torch.Tensor | None = None
        f_hmax_used: float = 10_000.0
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
                if self.source_true_v6:
                    if self.cepstral_orders > 0:
                        ap_alpha_used = 0.10 + 0.80 * torch.sigmoid(self.ap_alpha_raw)
                    else:
                        ap_alpha_used = 0.35 + 0.60 * torch.sigmoid(self.ap_alpha_raw)
                    f_hmax_used = float(self.harm_bins - 1) * (float(self.cfg.sample_rate) / float(self.cfg.fft_size))
                    exc_noise_raw, ar_z_v6 = self.hns.sample_v6_noise_and_ar(
                        B, T, x.device, deterministic_noise=not self.training, seed=seed, triangular_noise=True
                    )
                    exc_t, hns_phase_v4, hns_gv_v4 = self.hns.synthesize_v6_harmonics(
                        f0_hz,
                        vuv,
                        ap_4band=ap_4band,
                        ap_alpha=ap_alpha_used,
                        f_harm_max_hz=f_hmax_used,
                    )
                elif self.source_true_v5:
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
            assert self.exc_in is not None and exc_t is not None
            exc_feat = exc_t[..., :: self.exc_stride] if self.exc_stride > 1 else exc_t
            x = x + self.exc_in(exc_feat.to(x.dtype))
        x = self.in_norm(x)
        bal = x.new_zeros(())
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if self.use_hns and exc_feat is not None and (idx + 1) == self.exc_mid_idx:
                assert self.exc_mid is not None
                x = x + self.exc_mid(exc_feat.to(x.dtype))
            if return_balancer:
                bal = bal + activation_balancer_loss(x)
        if return_balancer and len(self.blocks) > 0:
            bal = bal / float(len(self.blocks))
        x = self.final_norm(x)
        local_anchor = x
        local_aux: dict[str, torch.Tensor] | None = None
        local_burst_pcm: torch.Tensor | None = None
        # CRITICAL: escape torch.autocast(bfloat16) so head + phase/complex synthesis run in exact FP32!
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            out = self.head(xf)
            if self.source_true_v6:
                assert self.hns is not None and exc_t is not None and exc_noise_raw is not None
                assert f0_used is not None and vuv_used is not None and ar_z_v6 is not None
                hb = self.harm_bins

                sc = self.source_ctrl_head(xf)  # [B, T, 10]
                m_g = 0.88 * torch.sigmoid(sc[..., 0])
                theta_g = 3.14159265 * torch.tanh(sc[..., 1])
                b_depth = torch.sigmoid(sc[..., 2])
                b_off = torch.sigmoid(sc[..., 3]) * float(self.cfg.hop_samples - 24)
                b_rise = (0.5 + 3.5 * torch.sigmoid(sc[..., 4])) * (float(self.cfg.sample_rate) / 1000.0)
                b_dec = (1.0 + 9.0 * torch.sigmoid(sc[..., 5])) * (float(self.cfg.sample_rate) / 1000.0)
                sigma_jit = 0.04 * torch.sigmoid(sc[..., 6])
                sigma_shim = 0.15 * torch.sigmoid(sc[..., 7])
                if self.sub_frame_gate:
                    hf_gate_depth = 0.85 * (F.relu(torch.sigmoid(sc[..., 8]) - 0.06) * (1.0 / 0.94))
                else:
                    hf_gate_depth = 0.85 * torch.sigmoid(sc[..., 8])
                hf_gate_phase = 3.14159265 * torch.tanh(sc[..., 9])

                # Live AR(1) cycle jitter/shimmer harmonic carrier (wires channels [6..7] with full grads!)
                exc_harm_v6, phase_v6, gv_v6 = self.hns.synthesize_v6_harmonics(
                    f0_used,
                    vuv_used,
                    ap_4band=ap_4band,
                    ap_alpha=ap_alpha_used,
                    sigma_jit=sigma_jit,
                    sigma_shim=sigma_shim,
                    ar_z=ar_z_v6,
                    f_harm_max_hz=f_hmax_used,
                )

                if self.is_hilbert_logm:
                    # 100 Hz log|H[hb]| -> factored Hilbert_Q minimum phase -> exact causal 100->200 Hz linear interp!
                    exc_noise_bb = self.hns.apply_v5_noise_shaping(
                        exc_noise_raw, phase_v6, gv_v6, m_g, theta_g, b_depth, b_off, b_rise, b_dec
                    )
                    lm_100 = out[..., :hb].clamp(-9.0, 5.0)
                    lm_for_ph = lm_100.detach() if self.training else lm_100
                    ph_100 = torch.matmul(torch.matmul(lm_for_ph, self.hilbert_in), self.hilbert_out)
                    g_100 = out[..., hb : hb + self.n_erb_noise]
                    if self.stft_sub_hops == 2:
                        lm_prev = torch.cat([lm_100[:, :1], lm_100[:, :-1]], dim=1)
                        ph_prev = torch.cat([ph_100[:, :1], ph_100[:, :-1]], dim=1)
                        g_prev = torch.cat([g_100[:, :1], g_100[:, :-1]], dim=1)
                        B_out = out.shape[0]
                        lm_sub = torch.stack([0.5 * (lm_prev + lm_100), lm_100], dim=2).reshape(B_out, -1, hb)
                        ph_sub = torch.stack([0.5 * (ph_prev + ph_100), ph_100], dim=2).reshape(B_out, -1, hb)
                        g_erb_raw = torch.stack([0.5 * (g_prev + g_100), g_100], dim=2).reshape(
                            B_out, -1, self.n_erb_noise
                        )
                    else:
                        lm_sub, ph_sub, g_erb_raw = lm_100, ph_100, g_100

                    mag = torch.exp(lm_sub)
                    m_re = mag * torch.cos(ph_sub)
                    m_im = mag * torch.sin(ph_sub)

                    eh_re, eh_im = self.hns.exc_centered_stft_subhop(exc_harm_v6, self.istft_hop)
                    eh_re_h = eh_re[..., :hb]
                    eh_im_h = eh_im[..., :hb]
                    harm_re = m_re * eh_re_h - m_im * eh_im_h
                    harm_im = m_re * eh_im_h + m_im * eh_re_h

                    room_floor = torch.exp(self.room_floor_log.clamp(-12.0, -3.5)).view(1, 1, self.n_erb_noise)
                    g_erb = F.softplus(g_erb_raw - 1.5) * 0.35 + room_floor
                    en_re, en_im = self.hns.exc_centered_stft_subhop(exc_noise_bb, self.istft_hop)
                    en_pow = en_re * en_re + en_im * en_im
                    band_pow = torch.matmul(en_pow, self.erb_energy_norm)
                    band_scale = torch.rsqrt((band_pow / self.erb_expected_pow).clamp(min=0.0625, max=16.0))
                    g_eff_bins = torch.matmul(g_erb * band_scale, self.erb_to_bin)
                    noise_re = g_eff_bins * en_re
                    noise_im = g_eff_bins * en_im
                elif self.cepstral_orders > 0:
                    # Causal Cepstral Minimum-Phase Vocal Tract + 200 Hz K=4 Sub-hop Synthesis (ZERO 4th hf_gate FFT!)
                    exc_noise_bb = self.hns.apply_v5_noise_shaping(
                        exc_noise_raw, phase_v6, gv_v6, m_g, theta_g, b_depth, b_off, b_rise, b_dec
                    )
                    B_out, T_out, _ = out.shape
                    sub_stride = self.cepstral_orders + self.n_erb_noise
                    out_sub = out.reshape(B_out, T_out * self.stft_sub_hops, sub_stride)
                    c_raw = out_sub[..., : self.cepstral_orders]
                    g_erb_raw = out_sub[..., self.cepstral_orders : sub_stride]

                    log_m = torch.matmul(c_raw, self.cep_cos.t()).clamp(-9.0, 5.0)
                    ph = torch.matmul(c_raw, self.cep_sin.t())
                    mag = torch.exp(log_m)
                    m_re = mag * torch.cos(ph)
                    m_im = mag * torch.sin(ph)

                    eh_re, eh_im = self.hns.exc_centered_stft_subhop(exc_harm_v6, self.istft_hop)
                    eh_re_h = eh_re[..., :hb]
                    eh_im_h = eh_im[..., :hb]
                    harm_re = m_re * eh_re_h - m_im * eh_im_h
                    harm_im = m_re * eh_im_h + m_im * eh_re_h

                    room_floor = torch.exp(self.room_floor_log.clamp(-12.0, -3.5)).view(1, 1, self.n_erb_noise)
                    g_erb = F.softplus(g_erb_raw - 1.5) * 0.35 + room_floor
                    en_re, en_im = self.hns.exc_centered_stft_subhop(exc_noise_bb, self.istft_hop)
                    en_pow = en_re * en_re + en_im * en_im
                    band_pow = torch.matmul(en_pow, self.erb_energy_norm)
                    band_scale = torch.rsqrt((band_pow / self.erb_expected_pow).clamp(min=0.0625, max=16.0))
                    g_eff_bins = torch.matmul(g_erb * band_scale, self.erb_to_bin)
                    noise_re = g_eff_bins * en_re
                    noise_im = g_eff_bins * en_im
                else:
                    m_re_raw = out[..., 0:hb]
                    m_im_raw = out[..., hb : 2 * hb]
                    g_erb_raw = out[..., 2 * hb : 2 * hb + self.n_erb_noise]

                    # Broadband + pitch-period 4-16 kHz HF noise modulation gate (wires channels [8..9]!)
                    exc_noise_bb, exc_noise_hf = self.hns.apply_v6_noise_shaping(
                        exc_noise_raw,
                        phase_v6,
                        gv_v6,
                        m_g,
                        theta_g,
                        b_depth,
                        b_off,
                        b_rise,
                        b_dec,
                        hf_gate_depth=hf_gate_depth,
                        hf_gate_phase=hf_gate_phase,
                    )

                    # Unclamped Smooth Radial Harmonic Filter H_h (0..10 kHz)
                    r_m = torch.sqrt(m_re_raw * m_re_raw + m_im_raw * m_im_raw + 1e-6)
                    h_scale = torch.exp((0.5 * (r_m - 1.0)).clamp(-4.0, 2.2))
                    m_re = h_scale * m_re_raw
                    m_im = h_scale * m_im_raw
                    eh_re, eh_im = self.hns.exc_centered_stft(exc_harm_v6)
                    eh_re_h = eh_re[..., :hb]
                    eh_im_h = eh_im[..., :hb]
                    harm_re = m_re * eh_re_h - m_im * eh_im_h
                    harm_im = m_re * eh_im_h + m_im * eh_re_h

                    # Per-Band Energy-Normalized 128-ERB Smooth Stochastic Noise N (0..24 kHz, ZERO 12 kHz ridge!)
                    room_floor = torch.exp(self.room_floor_log.clamp(-12.0, -3.5)).view(1, 1, self.n_erb_noise)
                    g_erb = F.softplus(g_erb_raw - 1.5) * 0.35 + room_floor  # [B, T, 128]
                    en_re, en_im = self.hns.exc_centered_stft(exc_noise_bb)
                    if exc_noise_hf is not None:
                        en_hf_re, en_hf_im = self.hns.exc_centered_stft(exc_noise_hf)
                        hm = self.hf_band_mask
                        en_re = (1.0 - hm) * en_re + hm * en_hf_re
                        en_im = (1.0 - hm) * en_im + hm * en_hf_im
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

                local_aux = {
                    "re": re,
                    "im": im,
                    "Z_pred": torch.complex(re, im).transpose(1, 2),
                    "m_re": m_re,
                    "m_im": m_im,
                    "harm_re": harm_re,
                    "harm_im": harm_im,
                    "noise_re": noise_re,
                    "noise_im": noise_im,
                    "g_bins": g_eff_bins,
                    "g_erb": g_erb,
                    "b_depth": b_depth,
                    "sigma_jit": sigma_jit,
                    "sigma_shim": sigma_shim,
                    "hf_gate_depth": hf_gate_depth,
                    "hf_gate_phase": hf_gate_phase,
                    "istft_hop": self.istft_hop,
                    "sqrt_hann": self.cfg.sqrt_hann,
                }
                if self.is_hilbert_logm:
                    local_aux["log_m_100"] = lm_100
                    local_aux["g_erb_raw"] = g_erb_raw
                elif self.cepstral_orders > 0:
                    local_aux["c_raw"] = c_raw
                    local_aux["g_erb_raw"] = g_erb_raw
                if self.sub_frame_gate:
                    se = self.sub_env_head(xf)  # [B, T, 4]
                    knots = 2.0 * torch.sigmoid(se).reshape(x.shape[0], -1)  # [B, 4*T]
                    prev_knots = torch.cat([knots.new_ones((x.shape[0], 1)), knots[:, :-1]], dim=1)
                    sub_hop = self.cfg.hop_samples // 4
                    alpha = self.sub_env_alpha.view(1, 1, sub_hop)
                    sub_env_pcm = (
                        prev_knots.unsqueeze(-1) + (knots - prev_knots).unsqueeze(-1) * alpha
                    ).reshape(x.shape[0], -1)
                    local_aux["sub_env_pcm"] = sub_env_pcm
                    local_aux["sub_env_knots"] = knots
                if self.use_burst_head:
                    if prosody is not None:
                        log_e_z = prosody[..., 2].float()
                        g_sil = torch.sigmoid(6.0 * (log_e_z - (-2.0)))
                    else:
                        g_sil = xf.new_ones((x.shape[0], x.shape[1]))
                    bp = self.burst_head(xf)  # [B, T, 19]
                    b_gate = (F.relu(torch.sigmoid(bp[..., 0]) - 0.05) * (1.0 / 0.95)) * g_sil
                    b_off = torch.sigmoid(bp[..., 1]) * float(self.cfg.hop_samples - 24)
                    b_dec = (1.0 + 7.0 * torch.sigmoid(bp[..., 2])) * (float(self.cfg.sample_rate) / 1000.0)
                    b_fir = torch.tanh(bp[..., 3:19]) * 0.15
                    n_pad = F.pad(exc_noise_raw, (15, 0))
                    n_unf = n_pad.unfold(-1, 16, 1)
                    shaped = (n_unf * b_fir.unsqueeze(2)).sum(dim=-1)
                    dt_s = self.burst_n_axis.view(1, 1, -1) - b_off.unsqueeze(-1)
                    env_b = torch.sigmoid(dt_s * 0.5) * torch.exp(-F.relu(dt_s) / b_dec.unsqueeze(-1).clamp(min=24.0))
                    local_burst_pcm = (b_gate.unsqueeze(-1) * env_b * shaped).reshape(x.shape[0], -1)
                    local_aux["burst_gate"] = b_gate
            elif self.source_true_v5:
                assert self.hns is not None and exc_t is not None and exc_noise_raw is not None
                assert hns_phase_v4 is not None and hns_gv_v4 is not None
                hb = self.harm_bins
                if self.stft_sub_hops > 1:
                    sub_stride = 2 * hb + self.n_erb_noise
                    out_use = out.reshape(out.shape[0], out.shape[1] * self.stft_sub_hops, sub_stride)
                else:
                    out_use = out
                m_re_raw = out_use[..., 0:hb]
                m_im_raw = out_use[..., hb : 2 * hb]
                g_erb_raw = out_use[..., 2 * hb : 2 * hb + self.n_erb_noise]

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
                if self.stft_sub_hops > 1:
                    eh_re, eh_im = self.hns.exc_centered_stft_subhop(exc_t, self.istft_hop)
                else:
                    eh_re, eh_im = self.hns.exc_centered_stft(exc_t)
                eh_re_h = eh_re[..., :hb]
                eh_im_h = eh_im[..., :hb]
                harm_re = m_re * eh_re_h - m_im * eh_im_h
                harm_im = m_re * eh_im_h + m_im * eh_re_h

                # Per-Band Energy-Normalized 96-ERB Stochastic Noise N (0..24 kHz, ZERO fricative smearing!)
                room_floor = torch.exp(self.room_floor_log.clamp(-14.0, -3.5)).view(1, 1, self.n_erb_noise)
                g_erb = F.softplus(g_erb_raw - 1.5) * 0.35 + room_floor  # [B, T*sub, 96]
                if self.stft_sub_hops > 1:
                    en_re, en_im = self.hns.exc_centered_stft_subhop(exc_noise_shaped, self.istft_hop)
                else:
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
                if self.cfg.zero_dc_bin and self.cfg.fft_size < 1024:
                    re = torch.cat([torch.zeros_like(re[..., :1]), re[..., 1:]], dim=-1)
                    im = torch.cat([torch.zeros_like(im[..., :1]), im[..., 1:-1], torch.zeros_like(im[..., -1:])], dim=-1)

                local_aux = {
                    "re": re,
                    "im": im,
                    "Z_pred": torch.complex(re, im).transpose(1, 2),
                    "m_re": m_re,
                    "m_im": m_im,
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
                n_pad = F.pad(exc_noise_raw, (15, 0))  # [B, T, hop+15]
                n_unf = n_pad.unfold(-1, 16, 1)  # [B, T, hop, 16]
                shaped = (n_unf * b_fir.unsqueeze(2)).sum(dim=-1)  # [B, T, hop]
                dt_s = self.burst_n_axis.view(1, 1, -1) - b_off.unsqueeze(-1)  # [B, T, hop]
                env_b = torch.sigmoid(dt_s * 0.5) * torch.exp(-F.relu(dt_s) / b_dec.unsqueeze(-1).clamp(min=24.0))
                local_burst_pcm = (b_gate.unsqueeze(-1) * env_b * shaped).reshape(x.shape[0], -1)

                local_aux = {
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

                t_gain = t_a * t_a + t_b * t_b + 1e-3
                t_re = t_gain * t_a
                t_im = t_gain * t_b

                m_re = 4.0 * torch.tanh(0.25 * m_re_raw)
                m_im = 4.0 * torch.tanh(0.25 * m_im_raw)
                eh_re, eh_im = self.hns.exc_centered_stft(exc_t)
                eh_re_h = eh_re[..., :hb]
                eh_im_h = eh_im[..., :hb]
                harm_re = m_re * eh_re_h - m_im * eh_im_h
                harm_im = m_re * eh_im_h + m_im * eh_re_h

                g_erb = F.softplus(g_erb_raw - 3.5) * 0.25  # [B, T, 80] >= 0
                g_bins = torch.matmul(g_erb, self.erb_to_bin)  # [B, T, n_bins]
                en_re, en_im = self.hns.exc_centered_stft(exc_noise_t)
                noise_re = g_bins * en_re
                noise_im = g_bins * en_im

                if hb < self.cfg.n_bins:
                    pad_bins = self.cfg.n_bins - hb
                    re = F.pad(harm_re + t_re, (0, pad_bins)) + noise_re
                    im = F.pad(harm_im + t_im, (0, pad_bins)) + noise_im
                else:
                    re = harm_re + t_re + noise_re
                    im = harm_im + t_im + noise_im

                local_aux = {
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
        return re, im, bal, local_aux, local_anchor, local_burst_pcm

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
        re, im, bal, local_aux, local_anchor, local_burst_pcm = self._forward_spec_core(
            mel, already_normalized, return_balancer=return_balancer,
            prosody=prosody, ap_4band=ap_4band, f0_hz=f0_hz, vuv=vuv, exc=exc, seed=seed,
        )
        self._last_anchor = local_anchor
        self._last_v3_aux = local_aux
        self._last_burst_pcm = local_burst_pcm
        if return_balancer:
            return re, im, bal
        return re, im

    def _add_post_istft_burst(
        self,
        wav: torch.Tensor,
        burst_pcm: torch.Tensor | None = None,
        aux: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.four_comp_v4 or self.sub_frame_gate or self.use_burst_head:
            if aux is not None:
                aux["wav_istft"] = wav
            # Align excitation sample 0 with iSTFT index pad_l_samples = (win - istft_hop) // 2
            off = self.cfg.pad_l_samples
            sub_env_pcm = aux.get("sub_env_pcm") if aux is not None else None
            if self.sub_frame_gate and sub_env_pcm is not None:
                n_mul = min(sub_env_pcm.shape[-1], wav.shape[-1] - off)
                if n_mul > 0:
                    right_pad = wav.shape[-1] - off - n_mul
                    env_full = F.pad(sub_env_pcm[:, :n_mul].to(wav.dtype), (off, right_pad), value=1.0)
                    wav = wav * env_full
            if burst_pcm is not None and (self.four_comp_v4 or self.use_burst_head):
                n_add = min(burst_pcm.shape[-1], wav.shape[-1] - off)
                if n_add > 0:
                    right_pad = wav.shape[-1] - off - n_add
                    wav = wav + F.pad(burst_pcm[:, :n_add].to(wav.dtype), (off, right_pad), value=0.0)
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
        return_result: bool = False,
        route_id: str = "default",
    ):
        """mel: (B, T, n_mels) -> wav (B, win_samples + (T - 1) * hop_samples), or immutable `SynthesisTrainingResult`."""
        re, im, bal, local_aux, local_anchor, local_burst_pcm = self._forward_spec_core(
            mel, already_normalized, return_balancer=return_balancer,
            prosody=prosody, ap_4band=ap_4band, f0_hz=f0_hz, vuv=vuv, exc=exc, seed=seed,
        )
        wav = istft_configurable(
            re,
            im,
            fft_size=self.cfg.fft_size,
            win_length=self.cfg.win_samples,
            hop_length=self.istft_hop,
            periodic_hann=self.cfg.periodic_hann,
            zero_dc_bin=(self.cfg.zero_dc_bin and self.cfg.fft_size >= 1024),
            sqrt_hann=self.cfg.sqrt_hann,
        )
        wav = self._add_post_istft_burst(wav, burst_pcm=local_burst_pcm, aux=local_aux)
        if return_result:
            # Strictly immutable per-call return: NEVER mutates self._last_v3_aux / self._last_anchor!
            return SynthesisTrainingResult(
                waveform=wav,
                source_aux=local_aux,
                anchor=local_anchor,
                route_id=route_id,
                seed=int(seed),
                balancer=(bal if return_balancer else None),
            )
        # Backward-compatible mutable cache update for legacy v3/v4/v5 callers
        self._last_anchor = local_anchor
        self._last_v3_aux = local_aux
        self._last_burst_pcm = local_burst_pcm
        if return_balancer:
            return wav, bal
        return wav

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _build_erb_transfer_matrix(src_centers: torch.Tensor, dst_centers: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear resampling matrix `[n_dst, n_src]` mapping v5 ERB bands -> v6 ERB bands."""
    n_src = len(src_centers)
    n_dst = len(dst_centers)
    mat = torch.zeros((n_dst, n_src), dtype=torch.float32)
    for j in range(n_dst):
        f = float(dst_centers[j].item())
        idx = int(torch.searchsorted(src_centers, torch.tensor(f)).item())
        if idx <= 0:
            mat[j, 0] = 1.0
        elif idx >= n_src:
            mat[j, n_src - 1] = 1.0
        else:
            c0 = float(src_centers[idx - 1].item())
            c1 = float(src_centers[idx].item())
            w = (f - c0) / max(c1 - c0, 1e-6)
            mat[j, idx - 1] = 1.0 - w
            mat[j, idx] = w
    return mat


@torch.no_grad()
def warmstart_vocos_v6_from_v5(
    voc_v6: XsrVocos,
    v5_state_dict: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Warm-start `NSF_VOCOS_48K_V6` cleanly from `NSF_VOCOS_48K_V5` weights.

    - Exact copy for identical-shape tensors (`cmvn.*`, `ap_alpha_raw`)
    - Sliced copy for widened `d_model` (256 -> 320) and `ffn` (768 -> 960), zero-init new output
      projections (`pw2`, `head[:, 256:]`, `source_ctrl_head[:, 256:]`) so step-0 output closely
      matches v5 while gradients immediately wake up the widened channels!
    - Strided downsample (`sum(dim=-1)` over stride=4 groups) for `exc_in`/`exc_mid` (480 -> 120)
    - Smooth frequency-aligned 96 -> 128 ERB interpolation for `head` noise rows & `room_floor_log`
    - 8 -> 10 channel copy for `source_ctrl_head` keeping safe v6 bias init on channels `[8..9]`
    """
    dst_sd = voc_v6.state_dict()
    exact = 0
    partial = 0
    fresh = 0
    hb = voc_v6.harm_bins
    erb_xfer: torch.Tensor | None = None
    if (voc_v6.source_true_v6 or voc_v6.stft_sub_hops > 1) and "room_floor_log" in v5_state_dict:
        src_n_erb = int(v5_state_dict["room_floor_log"].shape[0])
        if src_n_erb == 96 and (voc_v6.n_erb_noise != 96 or voc_v6.stft_sub_hops > 1):
            erb_xfer = _build_erb_transfer_matrix(
                _hybrid_erb96_centers(voc_v6.cfg.sample_rate),
                _smooth_erb128_centers(voc_v6.n_erb_noise, voc_v6.cfg.sample_rate),
            )

    for k, dst in dst_sd.items():
        if k not in v5_state_dict:
            fresh += 1
            continue
        src = v5_state_dict[k].detach().to(device=dst.device, dtype=dst.dtype)
        # Preserve v6.1 cepstral's wide AP init [0.10, 0.90] (raw=0.0) & un-saddled jitter/shimmer bias
        if voc_v6.cepstral_orders > 0 and k == "ap_alpha_raw":
            fresh += 1
            continue
        if voc_v6.is_hilbert_logm and k == "head.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape != dst.shape:
            # Transfer trained v5/v6 ERB noise rows into [hb : hb + n_erb] while preserving LF-calibrated log_m init [0:hb]
            d_cp = min(src.shape[1], dst.shape[1])
            src_n_erb = int(v5_state_dict["room_floor_log"].shape[0]) if "room_floor_log" in v5_state_dict else voc_v6.n_erb_noise
            src_hb = max(0, (src.shape[0] - src_n_erb) // 2)
            src_erb_slice = src[2 * src_hb : 2 * src_hb + src_n_erb, :d_cp]
            if erb_xfer is not None and src_erb_slice.shape[0] == erb_xfer.shape[1]:
                erb_w = erb_xfer.to(device=dst.device, dtype=dst.dtype) @ src_erb_slice
            elif src_erb_slice.shape[0] == voc_v6.n_erb_noise:
                erb_w = src_erb_slice
            else:
                erb_w = None
            if erb_w is not None and dst.shape[0] == hb + voc_v6.n_erb_noise:
                dst[hb : hb + voc_v6.n_erb_noise].zero_()
                dst[hb : hb + voc_v6.n_erb_noise, :d_cp].copy_(erb_w)
                partial += 1
            else:
                fresh += 1
            continue
        if voc_v6.is_hilbert_logm and k == "head.bias" and src.ndim == 1 and dst.ndim == 1 and src.shape != dst.shape:
            src_n_erb = int(v5_state_dict["room_floor_log"].shape[0]) if "room_floor_log" in v5_state_dict else voc_v6.n_erb_noise
            src_hb = max(0, (src.shape[0] - src_n_erb) // 2)
            src_erb_slice = src[2 * src_hb : 2 * src_hb + src_n_erb]
            if erb_xfer is not None and src_erb_slice.shape[0] == erb_xfer.shape[1]:
                erb_b = erb_xfer.to(device=dst.device, dtype=dst.dtype) @ src_erb_slice
            elif src_erb_slice.shape[0] == voc_v6.n_erb_noise:
                erb_b = src_erb_slice
            else:
                erb_b = None
            if erb_b is not None and dst.shape[0] == hb + voc_v6.n_erb_noise:
                dst[hb : hb + voc_v6.n_erb_noise].copy_(erb_b)
                partial += 1
            else:
                fresh += 1
            continue
        if voc_v6.cepstral_orders > 0 and k == "head.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape != dst.shape:
            # Copy trained v5/v6 ERB noise rows symmetrically into EVERY sub-hop [s*sub_stride + C : (s+1)*sub_stride]
            # while preserving the symmetric fresh cepstral rows [0..C]!
            d_cp = min(src.shape[1], dst.shape[1])
            src_n_erb = int(v5_state_dict["room_floor_log"].shape[0]) if "room_floor_log" in v5_state_dict else voc_v6.n_erb_noise
            src_hb = max(0, (src.shape[0] - src_n_erb) // 2)
            src_erb_slice = src[2 * src_hb : 2 * src_hb + src_n_erb, :d_cp]
            sub_stride = voc_v6.cepstral_orders + voc_v6.n_erb_noise
            if erb_xfer is not None and src_erb_slice.shape[0] == erb_xfer.shape[1]:
                erb_w = erb_xfer.to(device=dst.device, dtype=dst.dtype) @ src_erb_slice
            elif src_erb_slice.shape[0] == voc_v6.n_erb_noise:
                erb_w = src_erb_slice
            else:
                erb_w = None
            if erb_w is not None and dst.shape[0] == voc_v6.stft_sub_hops * sub_stride:
                for s in range(voc_v6.stft_sub_hops):
                    r0 = s * sub_stride + voc_v6.cepstral_orders
                    dst[r0 : r0 + voc_v6.n_erb_noise].zero_()
                    dst[r0 : r0 + voc_v6.n_erb_noise, :d_cp].copy_(erb_w)
                partial += 1
            else:
                fresh += 1
            continue
        if voc_v6.cepstral_orders > 0 and k == "head.bias" and src.ndim == 1 and dst.ndim == 1 and src.shape != dst.shape:
            src_n_erb = int(v5_state_dict["room_floor_log"].shape[0]) if "room_floor_log" in v5_state_dict else voc_v6.n_erb_noise
            src_hb = max(0, (src.shape[0] - src_n_erb) // 2)
            src_erb_slice = src[2 * src_hb : 2 * src_hb + src_n_erb]
            sub_stride = voc_v6.cepstral_orders + voc_v6.n_erb_noise
            if erb_xfer is not None and src_erb_slice.shape[0] == erb_xfer.shape[1]:
                erb_b = erb_xfer.to(device=dst.device, dtype=dst.dtype) @ src_erb_slice
            elif src_erb_slice.shape[0] == voc_v6.n_erb_noise:
                erb_b = src_erb_slice
            else:
                erb_b = None
            if erb_b is not None and dst.shape[0] == voc_v6.stft_sub_hops * sub_stride:
                for s in range(voc_v6.stft_sub_hops):
                    r0 = s * sub_stride + voc_v6.cepstral_orders
                    dst[r0 : r0 + voc_v6.n_erb_noise].copy_(erb_b)
                partial += 1
            else:
                fresh += 1
            continue
        if src.shape == dst.shape:
            dst.copy_(src)
            if voc_v6.cepstral_orders > 0 and k == "source_ctrl_head.bias" and dst.shape[0] >= 8:
                dst[6] = -4.2
                dst[7] = -5.2
            exact += 1
            continue

        # 1. room_floor_log: 96 -> 128 via smooth frequency interpolation
        if k == "room_floor_log" and erb_xfer is not None:
            dst.copy_(erb_xfer.to(device=dst.device, dtype=dst.dtype) @ src)
            partial += 1
            continue

        # 2. exc_in / exc_mid: [256, 480] -> [320, 120] (stride-4 excitation folding)
        if k in ("exc_in.weight", "exc_mid.weight") and src.ndim == 2 and dst.ndim == 2:
            d_src, k_src = src.shape
            d_dst, k_dst = dst.shape
            dst.zero_()
            d_cp = min(d_src, d_dst)
            if k_src > k_dst and k_src % k_dst == 0:
                stride = k_src // k_dst
                folded = src[:d_cp].reshape(d_cp, k_dst, stride).sum(dim=-1)
                dst[:d_cp, :k_dst].copy_(folded)
            else:
                k_cp = min(k_src, k_dst)
                dst[:d_cp, :k_cp].copy_(src[:d_cp, :k_cp])
            partial += 1
            continue

        # 3. head: harmonic rows [0:2*hb] (with exact frequency-aligned subsampling if FFT 2048 -> 1024 or 512,
        #          and symmetric tiling across stft_sub_hops > 1 for Kestrel W480!);
        #          ERB rows [2*hb:] copied or 96->128 interpolated
        if k == "head.weight" and src.ndim == 2 and dst.ndim == 2:
            d_cp = min(src.shape[1], dst.shape[1])
            dst.zero_()
            src_n_erb = int(v5_state_dict["room_floor_log"].shape[0]) if "room_floor_log" in v5_state_dict else voc_v6.n_erb_noise
            src_hb = max(0, (src.shape[0] - src_n_erb) // 2)
            sub_stride = 2 * hb + voc_v6.n_erb_noise
            n_sub = voc_v6.stft_sub_hops if (dst.shape[0] == voc_v6.stft_sub_hops * sub_stride and voc_v6.stft_sub_hops > 1) else 1
            sub_w = dst.new_zeros((sub_stride, dst.shape[1]))
            if src_hb == hb:
                sub_w[: 2 * hb, :d_cp].copy_(src[: 2 * hb, :d_cp])
            elif src_hb > hb and src_hb == 2 * hb - 1:
                sub_w[0:hb, :d_cp].copy_(src[0:src_hb:2, :d_cp])
                sub_w[hb : 2 * hb, :d_cp].copy_(src[src_hb : 2 * src_hb : 2, :d_cp])
            elif src_hb > hb and hb > 1:
                idx = torch.linspace(0.0, float(src_hb - 1), hb, device=src.device)
                i0 = idx.floor().long()
                i1 = (i0 + 1).clamp(max=src_hb - 1)
                fr = (idx - i0.float())[:, None]
                sub_w[0:hb, :d_cp].copy_((1.0 - fr) * src[i0, :d_cp] + fr * src[i1, :d_cp])
                sub_w[hb : 2 * hb, :d_cp].copy_((1.0 - fr) * src[src_hb + i0, :d_cp] + fr * src[src_hb + i1, :d_cp])
            else:
                h_cp = min(src_hb, hb)
                sub_w[0:h_cp, :d_cp].copy_(src[0:h_cp, :d_cp])
                sub_w[hb : hb + h_cp, :d_cp].copy_(src[src_hb : src_hb + h_cp, :d_cp])
            src_erb_slice = src[2 * src_hb : 2 * src_hb + src_n_erb, :d_cp]
            if erb_xfer is not None and src_erb_slice.shape[0] == erb_xfer.shape[1] and sub_stride == 2 * hb + erb_xfer.shape[0]:
                xm = erb_xfer.to(device=dst.device, dtype=dst.dtype)
                sub_w[2 * hb :, :d_cp].copy_(xm @ src_erb_slice)
            elif src_erb_slice.shape[0] == voc_v6.n_erb_noise:
                sub_w[2 * hb :, :d_cp].copy_(src_erb_slice)
            if n_sub > 1:
                for s in range(n_sub):
                    dst[s * sub_stride : (s + 1) * sub_stride].copy_(sub_w)
            else:
                dst[:sub_stride].copy_(sub_w[: dst.shape[0]])
            partial += 1
            continue

        if k == "head.bias" and src.ndim == 1 and dst.ndim == 1:
            dst.zero_()
            src_n_erb = int(v5_state_dict["room_floor_log"].shape[0]) if "room_floor_log" in v5_state_dict else voc_v6.n_erb_noise
            src_hb = max(0, (src.shape[0] - src_n_erb) // 2)
            sub_stride = 2 * hb + voc_v6.n_erb_noise
            n_sub = voc_v6.stft_sub_hops if (dst.shape[0] == voc_v6.stft_sub_hops * sub_stride and voc_v6.stft_sub_hops > 1) else 1
            sub_b = dst.new_zeros((sub_stride,))
            if src_hb == hb:
                sub_b[: 2 * hb].copy_(src[: 2 * hb])
            elif src_hb > hb and src_hb == 2 * hb - 1:
                sub_b[0:hb].copy_(src[0:src_hb:2])
                sub_b[hb : 2 * hb].copy_(src[src_hb : 2 * src_hb : 2])
            elif src_hb > hb and hb > 1:
                idx = torch.linspace(0.0, float(src_hb - 1), hb, device=src.device)
                i0 = idx.floor().long()
                i1 = (i0 + 1).clamp(max=src_hb - 1)
                fr = idx - i0.float()
                sub_b[0:hb].copy_((1.0 - fr) * src[i0] + fr * src[i1])
                sub_b[hb : 2 * hb].copy_((1.0 - fr) * src[src_hb + i0] + fr * src[src_hb + i1])
            else:
                h_cp = min(src_hb, hb)
                sub_b[0:h_cp].copy_(src[0:h_cp])
                sub_b[hb : hb + h_cp].copy_(src[src_hb : src_hb + h_cp])
            src_erb_slice = src[2 * src_hb : 2 * src_hb + src_n_erb]
            if erb_xfer is not None and src_erb_slice.shape[0] == erb_xfer.shape[1] and sub_stride == 2 * hb + erb_xfer.shape[0]:
                xm = erb_xfer.to(device=dst.device, dtype=dst.dtype)
                sub_b[2 * hb :].copy_(xm @ src_erb_slice)
            elif src_erb_slice.shape[0] == voc_v6.n_erb_noise:
                sub_b[2 * hb :].copy_(src_erb_slice)
            if n_sub > 1:
                # Calibrate ultra-short-window (< 20 ms) noise floor bias so step-0 RMS matches v5's W1920 noise floor.
                # W960 (20 ms, K=4) and W1440 (30 ms, K=6) preserve the v5 ERB noise gain directly without offset.
                if voc_v6.cfg.win_samples < 960:
                    sub_b[2 * hb :].sub_(0.7 if voc_v6.cfg.win_samples >= 720 else 1.4)
                for s in range(n_sub):
                    dst[s * sub_stride : (s + 1) * sub_stride].copy_(sub_b)
            else:
                dst[:sub_stride].copy_(sub_b[: dst.shape[0]])
            partial += 1
            continue

        # 4. source_ctrl_head: [8, 256] -> [10, 320] (preserve v6 safe bias init on [8..9]!)
        if k == "source_ctrl_head.weight" and src.ndim == 2 and dst.ndim == 2:
            r_cp = min(src.shape[0], dst.shape[0])
            c_cp = min(src.shape[1], dst.shape[1])
            dst.zero_()
            dst[:r_cp, :c_cp].copy_(src[:r_cp, :c_cp])
            partial += 1
            continue

        if k == "source_ctrl_head.bias" and src.ndim == 1 and dst.ndim == 1:
            r_cp = min(src.shape[0], dst.shape[0])
            dst[:r_cp].copy_(src[:r_cp])
            if voc_v6.cepstral_orders > 0 and dst.shape[0] >= 8:
                dst[6] = -4.2
                dst[7] = -5.2
            partial += 1
            continue

        # 5. Norms & LayerScale gamma (1D)
        if dst.ndim == 1 and src.ndim == 1:
            n_cp = min(src.shape[0], dst.shape[0])
            if k.endswith(".norm.weight") or k in ("in_norm.weight", "final_norm.weight"):
                dst.fill_(1.0)
                dst[:n_cp].copy_(src[:n_cp])
                # RT-36: compensate LayerNorm variance dilation when zero-padded channels widen d_src -> d_dst
                if dst.shape[0] > src.shape[0] and src.shape[0] > 0:
                    dst[:n_cp].mul_((float(src.shape[0]) / float(dst.shape[0])) ** 0.5)
            elif k.endswith(".gamma"):
                dst.fill_(float(voc_v6.cfg.layer_scale_init))
                dst[:n_cp].copy_(src[:n_cp])
            else:
                dst.zero_()
                dst[:n_cp].copy_(src[:n_cp])
            partial += 1
            continue

        # 6. Linear layers (pw1, pw2, etc.)
        if dst.ndim == 2 and src.ndim == 2:
            r_cp = min(src.shape[0], dst.shape[0])
            c_cp = min(src.shape[1], dst.shape[1])
            if k.endswith(".pw1.weight"):
                # Keep tiny random init on new hidden rows [r_cp:, :c_cp] so gradients flow into new dims immediately,
                # while pw2[:, r_cp:] = 0 preserves step-0 identity!
                nn.init.normal_(dst, mean=0.0, std=0.02)
                dst[:, c_cp:].zero_()
                dst[:r_cp, :c_cp].copy_(src[:r_cp, :c_cp])
            else:
                dst.zero_()
                dst[:r_cp, :c_cp].copy_(src[:r_cp, :c_cp])
            partial += 1
            continue

        # 7. Conv1d (in_conv, dw) with RT-36 exact lookahead tap alignment!
        if dst.ndim == 3 and src.ndim == 3:
            c0 = min(src.shape[0], dst.shape[0])
            c1 = min(src.shape[1], dst.shape[1])
            ck = min(src.shape[2], dst.shape[2])
            dst.zero_()
            if k == "in_conv.weight":
                # v5 had lookahead=cfg.lookahead on in_conv; v6 moves lookahead_blocks into blocks[0..la-1].
                v5_in_la = int(voc_v6.cfg.lookahead)
                d_la = v5_in_la - int(voc_v6.in_conv_lookahead)
                if d_la > 0 and d_la < ck:
                    dst[:c0, :c1, d_la:ck].copy_(src[:c0, :c1, : ck - d_la])
                else:
                    dst[:c0, :c1, :ck].copy_(src[:c0, :c1, :ck])
            elif k.startswith("blocks.") and k.endswith(".dw.weight"):
                parts = k.split(".")
                b_idx = int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else -1
                la = int(getattr(voc_v6.blocks[b_idx], "lookahead", 0)) if 0 <= b_idx < len(voc_v6.blocks) else 0
                if la > 0 and la < ck:
                    dst[:c0, :c1, : ck - la].copy_(src[:c0, :c1, la:ck])
                else:
                    dst[:c0, :c1, :ck].copy_(src[:c0, :c1, :ck])
            else:
                dst[:c0, :c1, :ck].copy_(src[:c0, :c1, :ck])
            partial += 1
            continue

        fresh += 1

    return {"exact": exact, "partial": partial, "fresh": fresh}


def estimate_vocos_macs_per_sec(cfg: VocosConfig) -> dict[str, float]:
    """Analytical 100 Hz MACs/second breakdown for `XsrVocos` (INT8 trunk vs FP32 heads/exc)."""
    fps = float(cfg.sample_rate) / float(cfg.hop_samples)  # 100 Hz at 48k/480
    in_ch = cfg.n_mels + 3 * int(cfg.prosody_conditioning) + 4 * int(cfg.ap_conditioning)
    d = cfg.d_model
    ffn = d * cfg.ffn_mult
    k = cfg.conv_kernel
    hb = min(cfg.harm_bins, cfg.n_bins)

    in_conv_macs = in_ch * d * k * fps
    dw_macs = cfg.n_blocks * d * k * fps
    pw_macs = cfg.n_blocks * (2 * d * ffn) * fps

    exc_stride = max(1, int(cfg.exc_stride))
    exc_macs = (2 * (cfg.hop_samples // exc_stride) * d * fps) if cfg.use_hns else 0.0

    if cfg.source_true_v6 and cfg.cepstral_orders > 0:
        head_out = cfg.effective_stft_sub_hops * (cfg.cepstral_orders + cfg.n_erb_noise)
        sc_out = 10 + (4 if cfg.sub_frame_gate else 0) + (19 if cfg.use_burst_head else 0)
        ctrl_macs = d * sc_out * fps
    elif cfg.source_true_v6 or cfg.source_true_v5:
        head_out = cfg.effective_stft_sub_hops * (2 * hb + cfg.n_erb_noise)
        sc_out = (10 if cfg.source_true_v6 else 8) + (4 if cfg.sub_frame_gate else 0) + (19 if cfg.use_burst_head else 0)
        ctrl_macs = d * sc_out * fps
    elif cfg.four_comp_v4 or cfg.three_comp_v3:
        head_out = 4 * hb + cfg.n_erb_noise
        ctrl_macs = d * (21 if cfg.four_comp_v4 else 0) * fps
    elif cfg.hns_spectral_residual:
        head_out = 4 * cfg.n_bins
        ctrl_macs = 0.0
    else:
        head_out = 2 * cfg.n_bins
        ctrl_macs = 0.0
    head_macs = d * head_out * fps

    int8_macs = in_conv_macs + pw_macs
    fp32_macs = dw_macs + exc_macs + head_macs + ctrl_macs
    return {
        "int8_trunk_macs_m": round(int8_macs / 1e6, 2),
        "fp32_head_exc_macs_m": round(fp32_macs / 1e6, 2),
        "exc_macs_m": round(exc_macs / 1e6, 2),
        "head_macs_m": round(head_macs / 1e6, 2),
        "total_macs_m": round((int8_macs + fp32_macs) / 1e6, 2),
    }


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
