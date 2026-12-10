"""Exact JSR-parity acoustic features (LogMel + GlobalCMVN), inverse GlobalCMVN,
differentiable 512-pt iSTFT with exact 400w/160h Hann OLA, and 100 Hz F0/energy extraction.

Every constant matches `/home/ubuntu/jsr/python/ultra/train/features.py` bit-for-bit:
  SAMPLE_RATE = 16000, WIN = 400 (25 ms), HOP = 160 (10 ms = 100 Hz),
  N_FFT = 512 (257 bins), N_MELS = LEGACY.n_mels, F_MIN = 20.0, F_MAX = 7600.0, LOG_FLOOR = 1e-6.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from xsr.audio_profile import AudioProfile, LEGACY

SAMPLE_RATE = LEGACY.sample_rate
WIN = LEGACY.analysis_window
HOP = LEGACY.hop_samples
N_FFT = LEGACY.fft_size
N_BINS = N_FFT // 2 + 1  # 257
N_MELS = LEGACY.n_mels
F_MIN = 20.0
F_MAX = 7600.0
LOG_FLOOR = 1e-6

# Global F0 & energy normalisation constants (deterministic, streaming-safe).
LOG_F0_MEAN = 5.0   # ~148 Hz
LOG_F0_STD = 0.5
F0_MIN_HZ = 50.0
F0_MAX_HZ = 650.0
LOG_ENERGY_MEAN = -4.0
LOG_ENERGY_STD = 2.0


def _hz_to_mel(f: float) -> float:
    return 1127.0 * math.log(1.0 + f / 700.0)


def mel_filterbank(
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    sr: int = SAMPLE_RATE,
    fmin: float = F_MIN,
    fmax: float = F_MAX,
) -> torch.Tensor:
    """Triangular HTK-mel filterbank, shape (n_fft // 2 + 1, n_mels). Bit-exact with JSR."""
    n_bins = n_fft // 2 + 1
    freqs = torch.linspace(0, sr / 2, n_bins, dtype=torch.float64)
    mel = 1127.0 * torch.log1p(freqs / 700.0)
    edges = torch.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=torch.float64)
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    up = (mel[:, None] - lo[None]) / (mid - lo)[None]
    down = (hi[None] - mel[:, None]) / (hi - mid)[None]
    return torch.clamp(torch.minimum(up, down), min=0.0).to(torch.float32)


def num_mel_frames(n_samples: int) -> int:
    """Causal JSR frame count: frame i covers [160*i, 160*i + 400)."""
    return LEGACY.num_frames(n_samples)


def samples_for_frames(n_frames: int) -> int:
    """Exact PCM sample count covered by `n_frames` causal 400w/160h frames."""
    return LEGACY.samples_for_frames(n_frames)


class LogMel(nn.Module):
    """Exact JSR 80-bin HTK log-mel frontend (supports 1D (N,) or batched 2D (B, N) audio)."""

    def __init__(self, differentiable: bool = False):
        super().__init__()
        self.differentiable = differentiable
        self.register_buffer("window", torch.hann_window(WIN, periodic=False), persistent=False)
        self.register_buffer("fbank", mel_filterbank(), persistent=False)

    def num_frames(self, n_samples: int) -> int:
        return num_mel_frames(n_samples)

    def _compute(self, wav: torch.Tensor) -> torch.Tensor:
        squeeze = wav.ndim == 1
        if squeeze:
            wav = wav.unsqueeze(0)
        b, n_samp = wav.shape
        n = self.num_frames(n_samp)
        if n == 0:
            out = wav.new_zeros(b, 0, N_MELS)
            return out[0] if squeeze else out
        frames = wav[:, : WIN + (n - 1) * HOP].unfold(1, WIN, HOP)  # (B, T, WIN)
        frames = frames - frames.mean(dim=-1, keepdim=True)  # per-frame DC removal (causal)
        spec = torch.fft.rfft(frames * self.window, n=N_FFT).abs().pow(2)
        out = torch.log(spec @ self.fbank + LOG_FLOOR)
        return out[0] if squeeze else out

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if self.differentiable:
            return self._compute(wav)
        with torch.no_grad():
            return self._compute(wav)


class LogMelConfigurable(nn.Module):
    """Configurable causal log-mel frontend supporting both 16 kHz (v1.x) and 24 kHz (v2.0)."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        win_length: int = WIN,
        hop_length: int = HOP,
        n_mels: int = N_MELS,
        fmin: float = F_MIN,
        fmax: float = F_MAX,
        periodic_hann: bool = False,
        differentiable: bool = False,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.differentiable = differentiable
        self.register_buffer(
            "window", torch.hann_window(win_length, periodic=periodic_hann), persistent=False
        )
        self.register_buffer(
            "fbank",
            mel_filterbank(n_mels=n_mels, n_fft=n_fft, sr=sample_rate, fmin=fmin, fmax=fmax),
            persistent=False,
        )

    def num_frames(self, n_samples: int) -> int:
        return 0 if n_samples < self.win_length else 1 + (n_samples - self.win_length) // self.hop_length

    def samples_for_frames(self, n_frames: int) -> int:
        return 0 if n_frames <= 0 else self.win_length + (n_frames - 1) * self.hop_length

    def _compute(self, wav: torch.Tensor) -> torch.Tensor:
        squeeze = wav.ndim == 1
        if squeeze:
            wav = wav.unsqueeze(0)
        b, n_samp = wav.shape
        n = self.num_frames(n_samp)
        if n == 0:
            out = wav.new_zeros(b, 0, self.n_mels)
            return out[0] if squeeze else out
        frames = wav[:, : self.win_length + (n - 1) * self.hop_length].unfold(
            1, self.win_length, self.hop_length
        )
        frames = frames - frames.mean(dim=-1, keepdim=True)
        spec = torch.fft.rfft(frames * self.window, n=self.n_fft).abs().pow(2)
        out = torch.log(spec @ self.fbank + LOG_FLOOR)
        return out[0] if squeeze else out

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if self.differentiable:
            return self._compute(wav)
        with torch.no_grad():
            return self._compute(wav)


def make_logmel(profile: AudioProfile, differentiable: bool = False) -> nn.Module:
    if profile == LEGACY:
        return LogMel(differentiable=differentiable)
    # Use fmin=20.0 Hz for studio v2_24k/v2_48k (prevents DC/infrasonic energy from polluting mel bin 0)
    fmin = 20.0 if profile.hop_samples in (240, 480) else 0.0
    return LogMelConfigurable(
        sample_rate=profile.sample_rate, n_fft=profile.fft_size,
        win_length=profile.analysis_window, hop_length=profile.hop_samples,
        n_mels=profile.n_mels, fmin=fmin, fmax=profile.sample_rate / 2,
        periodic_hann=profile.periodic_hann, differentiable=differentiable,
    )


def pcm_to_float(pcm: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(pcm.astype(np.float32) / 32768.0)


class GlobalCMVN(nn.Module):
    """Fixed affine normalisation (x - mean) * istd (exact JSR contract)."""

    def __init__(self, dim: int = N_MELS):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("istd", torch.ones(dim))

    def set_stats(self, feats: list[torch.Tensor]) -> None:
        x = torch.cat(feats, 0).double()
        self.mean.copy_(x.mean(0).float())
        self.istd.copy_((1.0 / x.std(0).clamp(min=1e-3)).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) * self.istd


class InverseGlobalCMVN(nn.Module):
    """Exact inverse of JSR GlobalCMVN: x_raw = x_norm / istd + mean."""

    def __init__(self, dim: int = N_MELS):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def load_from_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.mean.copy_(mean.float())
        self.std.copy_((1.0 / istd.float().clamp(min=1e-6)))

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.std + self.mean


def stft_jsr(wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal 400-win / 160-hop / 512-FFT Hann STFT matching JSR framing (no DC removal).

    wav: (B, N) or (N,) -> (re, im) each (B, T, 257) or (T, 257).
    """
    squeeze = wav.ndim == 1
    if squeeze:
        wav = wav.unsqueeze(0)
    n = num_mel_frames(wav.shape[-1])
    win = torch.hann_window(WIN, periodic=False, device=wav.device, dtype=torch.float32)
    frames = wav[:, : WIN + (n - 1) * HOP].float().unfold(1, WIN, HOP) * win
    z = torch.fft.rfft(frames, n=N_FFT)
    re, im = z.real, z.imag
    return (re[0], im[0]) if squeeze else (re, im)


def istft_configurable(
    re: torch.Tensor,
    im: torch.Tensor,
    fft_size: int = N_FFT,
    win_length: int = WIN,
    hop_length: int = HOP,
    periodic_hann: bool = False,
    ola_eps: float | None = None,
    zero_dc_bin: bool = False,
    sqrt_hann: bool = False,
) -> torch.Tensor:
    """Exact differentiable IRFFT + Hann/Sqrt-Hann OLA matching `crates/xsr-audio::PortableIstft` bit-for-algorithm.

    Supports:
      - v1.0.0 legacy:   fft=512,  win=400,  hop=160, periodic=False, eps=1e-4
      - v1.1 16k COLA:   fft=512,  win=480,  hop=160, periodic=True,  eps=0.25 (sum w^2 = 1.125 exact)
      - v2.0 24k 256h:   fft=1024, win=1024, hop=256, periodic=True,  eps=0.25 (sum w^2 = 1.500 exact)
      - v2.0 24k 100Hz:  fft=1024, win=960,  hop=240, periodic=True,  eps=0.25 (sum w^2 = 1.500 exact)
      - v2.0 48k 100Hz:  fft=2048, win=1920, hop=480, periodic=True,  eps=0.25 (sum w^2 = 1.500 exact)
      - v6.1 48k 100Hz:  fft=1024, win=960,  hop=480, periodic=True,  sqrt_hann=True (sum w^2 = 1.000 exact, 0 dB ripple!)
    """
    squeeze = re.ndim == 2
    if squeeze:
        re = re.unsqueeze(0)
        im = im.unsqueeze(0)
    B, T, _ = re.shape
    if T == 0:
        out = re.new_zeros(B, 0)
        return out[0] if squeeze else out
    eps = (0.25 if periodic_hann else 1e-4) if ola_eps is None else ola_eps
    with torch.autocast(device_type=re.device.type, enabled=False):
        win = torch.hann_window(
            win_length, periodic=periodic_hann, device=re.device, dtype=torch.float32
        )
        if sqrt_hann:
            win = torch.sqrt(win.clamp(min=0.0))
        re_f = re.float()
        im_f = im.float()
        if zero_dc_bin:
            # Structural DC + sub-30 Hz limit-cycle suppression (matches Rust PortableIstft::zero_dc_bin)
            mask = torch.ones_like(re_f[0, 0])
            mask[0] = 0.0
            if mask.numel() > 1:
                mask[1] = 0.25
            re_f = re_f * mask
            im_f = im_f * mask
        z = torch.complex(re_f, im_f)
        frames = torch.fft.irfft(z, n=fft_size, dim=-1)[..., :win_length] * win
        out_len = win_length + (T - 1) * hop_length
        y = F.fold(
            frames.transpose(1, 2),
            output_size=(1, out_len),
            kernel_size=(1, win_length),
            stride=(1, hop_length),
        ).squeeze(1).squeeze(1)
        w2 = (win * win).view(1, win_length, 1).expand(1, win_length, T)
        env = F.fold(
            w2,
            output_size=(1, out_len),
            kernel_size=(1, win_length),
            stride=(1, hop_length),
        ).squeeze(1).squeeze(1)
        y = y / env.clamp(min=eps)
    return y[0] if squeeze else y


def istft_jsr(re: torch.Tensor, im: torch.Tensor, ola_eps: float = 1e-4) -> torch.Tensor:
    """Exact inverse 512-pt RFFT + 400-sample Hann OLA at 160-sample hop."""
    return istft_configurable(
        re, im, fft_size=N_FFT, win_length=WIN, hop_length=HOP, periodic_hann=False, ola_eps=ola_eps
    )


def extract_f0_energy(
    pcm_i16: np.ndarray, refine_f0: bool = False, *, profile: AudioProfile = LEGACY
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract 100 Hz continuous normalized log-F0, V/UV mask, normalized log-energy, and est SNR.

    Aligned to exact `num_mel_frames(len(pcm_i16))` JSR frames.
    Returns:
      log_f0_norm: float32 (T,)
      vuv:         float32 (T,) in {0.0, 1.0}
      log_e_norm:  float32 (T,)
      snr_db:      float (rough frame-energy dynamic-range proxy for voice ranking)
    """
    import pyworld as pw

    n_frames = profile.num_frames(len(pcm_i16))
    if n_frames == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, 0.0

    y = pcm_i16.astype(np.float64) / 32768.0
    # Frame RMS energy on exact causal [160*i, 160*i + 400) windows.
    # Vectorized stride view:
    stride = y.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n_frames, profile.analysis_window), strides=(profile.hop_samples * stride, stride)
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    log_e = np.log(rms + 1e-5).astype(np.float32)
    # Speech-to-noise floor dynamic range proxy in dB (p90 vs p10 frame RMS).
    p90 = float(np.percentile(rms, 90))
    p10 = float(np.percentile(rms, 10))
    snr_db = float(20.0 * math.log10((p90 + 1e-6) / (p10 + 1e-6)))
    log_e_norm = ((log_e - LOG_ENERGY_MEAN) / LOG_ENERGY_STD).astype(np.float32)

    # Fast DIO F0 at 10.0 ms hop (100 Hz); optional StoneMask refinement.
    f0, t = pw.dio(
        y, profile.sample_rate, f0_floor=F0_MIN_HZ, f0_ceil=F0_MAX_HZ,
        frame_period=1000.0 / profile.frame_rate
    )
    if refine_f0:
        f0 = pw.stonemask(y, f0, t, profile.sample_rate)
    # Align length to n_frames (dio outputs ceil(N / 160) + 1 frames).
    if len(f0) >= n_frames:
        f0 = f0[:n_frames]
    else:
        f0 = np.pad(f0, (0, n_frames - len(f0)), mode="edge")

    vuv = (f0 > 0.0).astype(np.float32)
    voiced_idx = np.flatnonzero(f0 > 0.0)
    if voiced_idx.size > 0:
        log_f0 = np.zeros(n_frames, dtype=np.float32)
        vf = np.log(np.clip(f0[voiced_idx], F0_MIN_HZ, F0_MAX_HZ)).astype(np.float32)
        if voiced_idx.size == 1:
            log_f0[:] = vf[0]
        else:
            log_f0 = np.interp(np.arange(n_frames, dtype=np.float32), voiced_idx, vf).astype(
                np.float32
            )
    else:
        log_f0 = np.full(n_frames, LOG_F0_MEAN, dtype=np.float32)

    log_f0_norm = ((log_f0 - LOG_F0_MEAN) / LOG_F0_STD).astype(np.float32)
    return log_f0_norm, vuv, log_e_norm, snr_db
