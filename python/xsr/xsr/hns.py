"""0-ULP Chebyshev 48-Harmonic Nyquist-Capped Causal Harmonic-Plus-Noise Source (HNS v2).

Mirrors `crates/xsr-audio/src/hns.rs`:
  1. `causal_hns_reference_np(...)`: exact 0-ULP sample-for-sample mirror of Rust
     `CausalHarmonicSource::push_frame` (Chebyshev recurrence, cosine^2 anti-aliasing taper
     `0.40..0.46 * sr`, `-3 dB/oct` `0.1 / sqrt(k)` tilt, xorshift32 noise).
  2. `CausalHarmonicSourceTorch(nn.Module)`: vectorized GPU PyTorch module generating
     both time-domain patches `[B, T, hop_samples]` AND causal windowed STFT frames
     `(exc_re, exc_im)` of shape `[B, T, fft_size // 2 + 1]` for Dual-Domain Harmonic
     Spectral Residual synthesis in `NSF-Vocos-48H`.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HNS_DEFAULT_SEED = 0x5853_5232  # "XSR2"
HNS_MAX_HARMONICS = 64


def _trunc_div_i64(a: int, b: int) -> int:
    return int(a / b) if (a ^ b) >= 0 else -((-a) // b) if a < 0 else -(a // (-b))


def causal_hns_reference_np(
    f0_hz: np.ndarray,
    vuv: np.ndarray,
    sample_rate: int = 48_000,
    hop_samples: int = 480,
    n_harmonics: int = 48,
    seed: int = HNS_DEFAULT_SEED,
) -> np.ndarray:
    """Exact mirror of Rust `xsr_audio::CausalHarmonicSource::push_frame`."""
    f0_arr = np.asarray(f0_hz, dtype=np.float32).reshape(-1)
    vuv_arr = np.asarray(vuv, dtype=np.float32).reshape(-1)
    T = int(f0_arr.shape[0])
    assert vuv_arr.shape[0] == T
    nh = max(1, min(int(n_harmonics), HNS_MAX_HARMONICS))
    out = np.zeros((T, hop_samples), dtype=np.float32)

    sr_f = np.float32(sample_rate)
    nyq_lo = np.float32(np.float32(0.40) * sr_f)
    nyq_hi = np.float32(np.float32(0.46) * sr_f)
    span = max(float(nyq_hi - nyq_lo), 1.0)
    inv_k = [np.float32(0.1 / math.sqrt(float(k))) for k in range(1, nh + 1)]
    scale_inc = 4_294_967_296.0 / float(sample_rate)
    phase_to_rad = (2.0 * math.pi) / 4_294_967_296.0

    phase = 0
    prev_inc = 0
    prev_voiced = False
    rng = int(seed) & 0xFFFFFFFF

    for t in range(T):
        f0_raw = float(f0_arr[t])
        vuv_raw = float(vuv_arr[t])
        f0 = np.float32(min(max(f0_raw, 0.0), float(nyq_hi))) if math.isfinite(f0_raw) else np.float32(0.0)
        vuv_c = np.float32(min(max(vuv_raw, 0.0), 1.0)) if math.isfinite(vuv_raw) else np.float32(0.0)
        voiced = bool(float(vuv_c) > 0.0 and float(f0) > 1.0)
        cur_inc = int(math.floor(float(f0) * scale_inc + 0.5)) if voiced else 0
        start_inc = prev_inc if (prev_voiced and voiced) else cur_inc

        w_harm: list[np.float32] = []
        if voiced:
            for k in range(1, nh + 1):
                fk = float(np.float32(f0 * np.float32(k)))
                if fk >= float(nyq_hi):
                    break
                if fk <= float(nyq_lo):
                    aa = np.float32(1.0)
                else:
                    frac = (fk - float(nyq_lo)) / span
                    aa = np.float32(0.5 * (1.0 + math.cos(math.pi * frac)))
                w_harm.append(np.float32(inv_k[k - 1] * aa))

        max_k = len(w_harm)
        delta_inc = cur_inc - start_inc
        noise_amp = np.float32(np.float32(0.003) + np.float32(np.float32(0.027) * np.float32(np.float32(1.0) - vuv_c)))

        for n in range(hop_samples):
            inc_n = (start_inc + _trunc_div_i64(delta_inc * n, hop_samples)) & 0xFFFFFFFF
            phase = (phase + inc_n) & 0xFFFFFFFF

            h = np.float32(0.0)
            if max_k > 0:
                c1 = np.float32(math.cos(float(phase) * phase_to_rad))
                two_c1 = np.float32(np.float32(2.0) * c1)
                c_prev2 = np.float32(1.0)
                c_prev1 = c1
                h = np.float32(h + np.float32(c_prev1 * w_harm[0]))
                for wk in w_harm[1:]:
                    ck = np.float32(np.float32(two_c1 * c_prev1) - c_prev2)
                    h = np.float32(h + np.float32(ck * wk))
                    c_prev2 = c_prev1
                    c_prev1 = ck

            x = rng
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= (x >> 17) & 0xFFFFFFFF
            x ^= (x << 5) & 0xFFFFFFFF
            rng = x
            x_i32 = x - 0x100000000 if x >= 0x80000000 else x
            noise = np.float32(np.float32(x_i32) * np.float32(1.0 / 2_147_483_648.0))
            out[t, n] = np.float32(np.float32(vuv_c * h) + np.float32(noise_amp * noise))

        prev_inc = cur_inc
        prev_voiced = voiced

    return out


class CausalHarmonicSourceTorch(nn.Module):
    """Vectorized GPU/CPU PyTorch 48-Harmonic Chebyshev-equivalent HNS + Causal STFT."""

    def __init__(
        self,
        sample_rate: int = 48_000,
        hop_samples: int = 480,
        win_samples: int = 1920,
        fft_size: int = 2048,
        n_harmonics: int = 48,
        periodic_hann: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_samples = int(hop_samples)
        self.win_samples = int(win_samples)
        self.fft_size = int(fft_size)
        self.n_harmonics = max(1, min(int(n_harmonics), HNS_MAX_HARMONICS))
        ks = torch.arange(1, self.n_harmonics + 1, dtype=torch.float32)
        self.register_buffer("harm_k", ks, persistent=False)
        self.register_buffer("harm_w", 0.1 / torch.sqrt(ks), persistent=False)
        self.register_buffer(
            "hop_ramp",
            torch.arange(self.hop_samples, dtype=torch.float32) / float(self.hop_samples),
            persistent=False,
        )
        self.register_buffer(
            "stft_win",
            torch.hann_window(self.win_samples, periodic=periodic_hann, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        deterministic_noise: bool = False,
    ) -> torch.Tensor:
        """Synthesize `[B, T, hop_samples]` continuous-phase excitation frames."""
        B, T = f0_hz.shape
        device = f0_hz.device
        nyq_lo = 0.40 * float(self.sample_rate)
        nyq_hi = 0.46 * float(self.sample_rate)
        span = max(nyq_hi - nyq_lo, 1.0)

        f0 = torch.nan_to_num(f0_hz.float(), nan=0.0, posinf=nyq_hi, neginf=0.0).clamp(0.0, nyq_hi)
        vuv_c = torch.nan_to_num(vuv.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        voiced = (vuv_c > 0.0) & (f0 > 1.0)

        cur_inc = torch.where(voiced, f0 / float(self.sample_rate), torch.zeros_like(f0))
        prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
        prev_v = torch.cat([torch.zeros_like(voiced[:, :1]), voiced[:, :-1]], dim=1)
        start_inc = torch.where(prev_v & voiced, prev_inc, cur_inc)

        inc_n = start_inc.unsqueeze(-1) + (cur_inc - start_inc).unsqueeze(-1) * self.hop_ramp.view(1, 1, -1)
        # Double-precision cumsum prevents phase precision drift on long utterances!
        phase_flat = torch.cumsum(inc_n.double().reshape(B, T * self.hop_samples), dim=1)
        phase_flat = (phase_flat - torch.floor(phase_flat)).float()
        phase = phase_flat.view(B, T, self.hop_samples)  # [B, T, hop]

        # Smooth cosine^2 anti-aliasing taper from 0.40*sr to 0.46*sr (zero aliasing!)
        fk = f0.unsqueeze(-1) * self.harm_k.view(1, 1, -1)  # [B, T, K]
        taper = ((fk - nyq_lo) / span).clamp(0.0, 1.0)
        aa_mask = 0.5 * (1.0 + torch.cos(math.pi * taper))
        aa_mask = torch.where(fk >= nyq_hi, torch.zeros_like(aa_mask), aa_mask)
        aa_mask = aa_mask * voiced.float().unsqueeze(-1)
        w_eff = aa_mask * self.harm_w.view(1, 1, -1)  # [B, T, K]

        # Compute sum_k w_k * cos(2*pi*k*phase) via Chebyshev recurrence in float32 (low VRAM & fast!)
        c1 = torch.cos((2.0 * math.pi) * phase)  # [B, T, hop]
        two_c1 = 2.0 * c1
        c_prev2 = torch.ones_like(c1)
        c_prev1 = c1
        h = c_prev1 * w_eff[..., 0:1]
        for k_idx in range(1, self.n_harmonics):
            ck = two_c1 * c_prev1 - c_prev2
            h = h + ck * w_eff[..., k_idx : k_idx + 1]
            c_prev2 = c_prev1
            c_prev1 = ck

        noise_amp = 0.003 + 0.027 * (1.0 - vuv_c).unsqueeze(-1)
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(HNS_DEFAULT_SEED)
            noise = (torch.rand((B, T, self.hop_samples), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        else:
            noise = torch.rand((B, T, self.hop_samples), device=device, dtype=torch.float32) * 2.0 - 1.0

        return vuv_c.unsqueeze(-1) * h + noise_amp * noise

    def exc_causal_stft(self, exc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly causal windowed STFT of excitation `[B, T, hop]` -> `(re, im)` `[B, T, n_bins]`.

        Frame `t` covers the exact `win_samples` ending at sample `(t + 1) * hop_samples`,
        requiring only a `win_samples` streaming ring buffer in Rust (0 lookahead!).
        """
        B, T, hop = exc.shape
        assert hop == self.hop_samples
        wav = exc.float().reshape(B, T * hop)
        pad_l = self.win_samples - hop
        wav_pad = F.pad(wav, (pad_l, 0))
        frames = wav_pad.unfold(1, self.win_samples, hop)  # [B, T, win_samples]
        z = torch.fft.rfft(frames * self.stft_win, n=self.fft_size, dim=-1)
        return z.real, z.imag
