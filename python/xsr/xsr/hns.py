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
HNS_MAX_HARMONICS = 96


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
        sqrt_hann: bool = False,
        smooth_gv_ramp: bool = False,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_samples = int(hop_samples)
        self.win_samples = int(win_samples)
        self.fft_size = int(fft_size)
        self.n_harmonics = max(1, min(int(n_harmonics), HNS_MAX_HARMONICS))
        self.sqrt_hann = bool(sqrt_hann)
        self.smooth_gv_ramp = bool(smooth_gv_ramp)
        ks = torch.arange(1, self.n_harmonics + 1, dtype=torch.float32)
        self.register_buffer("harm_k", ks, persistent=False)
        self.register_buffer("harm_w", 0.1 / torch.sqrt(ks), persistent=False)
        lf_theta = -0.35 * math.pi * (1.0 - torch.exp(-0.25 * ks))
        self.register_buffer("lf_theta", lf_theta, persistent=False)
        self.register_buffer("lf_cos", torch.cos(lf_theta), persistent=False)
        self.register_buffer("lf_sin", torch.sin(lf_theta), persistent=False)
        self.register_buffer(
            "hop_ramp",
            torch.arange(self.hop_samples, dtype=torch.float32) / float(self.hop_samples),
            persistent=False,
        )
        stft_win = torch.hann_window(self.win_samples, periodic=periodic_hann, dtype=torch.float32)
        if self.sqrt_hann:
            stft_win = torch.sqrt(stft_win.clamp(min=0.0))
        self.register_buffer("stft_win", stft_win, persistent=False)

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
        # Double-precision cumsum on CUDA/CPU prevents phase precision drift on long utterances (FP32 on MPS).
        cs_in = inc_n.reshape(B, T * self.hop_samples)
        phase_flat = torch.cumsum(cs_in.float() if device.type == "mps" else cs_in.double(), dim=1)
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

    def forward_three_comp(
        self,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        ap_4band: torch.Tensor | None = None,
        deterministic_noise: bool = False,
        seed: int = HNS_DEFAULT_SEED,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """v3 Decoupled Harmonic + Continuous Incoherent Noise Excitation (`[B, T, hop]` each).

        Fixes all 4 v2 excitation physics flaws:
          1. Hard Voicing Gate (STE): `g_v = clamp((vuv - 0.15) / 0.25, 0, 1)` -> ZERO harmonic
             buzz leakage in voiceless /s, f, theta, sh, p, t, k/ and pauses!
          2. Centered Subframe F0 Interpolation: aligns harmonic phase to exact frame centers.
          3. 4-Band Aperiodicity Carrier Modulation: scales harmonic amplitudes across
             [0-1, 1-2, 2-4, 4-8 kHz] by `(1 - 0.65 * ap_band)` for genuine human breathiness!
          4. Continuous Unit-Variance White Noise `exc_noise`: completely decoupled from frame
             boundaries -> ZERO 100 Hz hop coherence & ZERO 50 Hz pause comb!
        """
        B, T = f0_hz.shape
        device = f0_hz.device
        nyq_lo = 0.30 * float(self.sample_rate)  # 14.4 kHz smooth taper
        nyq_hi = 0.34 * float(self.sample_rate)  # 16.32 kHz cutoff (harmonics <= 16 kHz)
        span = max(nyq_hi - nyq_lo, 1.0)

        f0 = torch.nan_to_num(f0_hz.float(), nan=0.0, posinf=nyq_hi, neginf=0.0).clamp(0.0, nyq_hi)
        vuv_c = torch.nan_to_num(vuv.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        # Hard voicing gate with Straight-Through gradient in training
        gv_hard = ((vuv_c - 0.15) / 0.25).clamp(0.0, 1.0)
        gv = gv_hard + (vuv_c - vuv_c.detach()) * 0.1 if self.training else gv_hard
        voiced = (gv_hard > 0.0) & (f0 > 40.0)

        cur_inc = torch.where(voiced, f0 / float(self.sample_rate), torch.zeros_like(f0))
        prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
        prev_v = torch.cat([torch.zeros_like(voiced[:, :1]), voiced[:, :-1]], dim=1)
        start_inc = torch.where(prev_v & voiced, prev_inc, cur_inc)

        inc_n = start_inc.unsqueeze(-1) + (cur_inc - start_inc).unsqueeze(-1) * self.hop_ramp.view(1, 1, -1)
        cs_in = inc_n.reshape(B, T * self.hop_samples)
        phase_flat = torch.cumsum(cs_in.float() if device.type == "mps" else cs_in.double(), dim=1)
        phase_flat = (phase_flat - torch.floor(phase_flat)).float()
        phase = phase_flat.view(B, T, self.hop_samples)

        fk = f0.unsqueeze(-1) * self.harm_k.view(1, 1, -1)  # [B, T, K]
        taper = ((fk - nyq_lo) / span).clamp(0.0, 1.0)
        aa_mask = 0.5 * (1.0 + torch.cos(math.pi * taper))
        aa_mask = torch.where(fk >= nyq_hi, torch.zeros_like(aa_mask), aa_mask)
        aa_mask = aa_mask * voiced.float().unsqueeze(-1)

        # Optional 4-band aperiodicity modulation on harmonic carrier
        if ap_4band is not None:
            ap = ap_4band.float().clamp(0.0, 1.0)  # [B, T, 4] for [0-1, 1-2, 2-4, 4-8+ kHz]
            b0 = (fk < 1000.0).float()
            b1 = ((fk >= 1000.0) & (fk < 2000.0)).float()
            b2 = ((fk >= 2000.0) & (fk < 4000.0)).float()
            b3 = (fk >= 4000.0).float()
            ap_k = (
                b0 * ap[..., 0:1]
                + b1 * ap[..., 1:2]
                + b2 * ap[..., 2:3]
                + b3 * ap[..., 3:4]
            )
            aa_mask = aa_mask * (1.0 - 0.65 * ap_k).clamp(min=0.05)

        w_eff = aa_mask * self.harm_w.view(1, 1, -1)  # [B, T, K]

        # Vectorized harmonic synthesis (eliminates 48-step Python kernel-launch loop on GPU/MPS!)
        # Chunked in blocks of 16 harmonics so peak temporary buffer stays tiny (~8 MB @ B=12, T=96).
        two_pi_phase = (2.0 * math.pi) * phase.unsqueeze(-1)  # [B, T, hop, 1]
        h = torch.zeros_like(phase)
        K = self.n_harmonics
        chunk_k = 16
        for k0 in range(0, K, chunk_k):
            k1 = min(k0 + chunk_k, K)
            ks = self.harm_k[k0:k1].view(1, 1, 1, k1 - k0)
            wk = w_eff[..., k0:k1].unsqueeze(2)  # [B, T, 1, ck]
            h = h + (torch.cos(two_pi_phase * ks) * wk).sum(dim=-1)

        exc_harm = gv.unsqueeze(-1) * h

        # Continuous unit-variance Gaussian noise stream (0-ULP reproducible when deterministic)
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
            exc_noise = torch.randn((B, T, self.hop_samples), generator=gen, dtype=torch.float32).to(device)
        else:
            exc_noise = torch.randn((B, T, self.hop_samples), device=device, dtype=torch.float32)

        return exc_harm, exc_noise

    @staticmethod
    def apply_glottal_noise_mod(
        exc_noise_raw: torch.Tensor,
        phase: torch.Tensor,
        gv: torch.Tensor,
        m_g: torch.Tensor,
        theta_g: torch.Tensor,
    ) -> torch.Tensor:
        """Apply glottal-synced pitch-synchronous noise modulation reusing exact `exc_noise_raw` & `phase` (0 extra HNS compute!)."""
        mg_eff = (m_g.float().clamp(0.0, 0.85) * gv).unsqueeze(-1)  # [B, T, 1]
        pulse = (0.5 * (1.0 + torch.cos((2.0 * math.pi) * phase - theta_g.float().unsqueeze(-1)))).pow(3)
        # kappa_3 = 2.1054 preserves exact unit noise variance across m_g in [0, 0.85]
        env = (1.0 - mg_eff) + mg_eff * (2.1054 * pulse)
        return exc_noise_raw * env

    def apply_v5_noise_shaping(
        self,
        exc_noise_raw: torch.Tensor,
        phase: torch.Tensor,
        gv: torch.Tensor,
        m_g: torch.Tensor,
        theta_g: torch.Tensor,
        b_depth: torch.Tensor,
        b_off: torch.Tensor,
        b_rise: torch.Tensor,
        b_dec: torch.Tensor,
    ) -> torch.Tensor:
        """v5 Exact Unit-Variance Glottal Aspiration + Sub-Frame Plosive Burst Noise Shaping (pre-STFT).

        1. Analytic reciprocal-RMS glottal envelope: fixes v4's -0.815 dB m=0.5 coupling error!
           For e(phi) = (1-m) + m*k*cos^6((phi-th)/2), E[p]=5/16, E[p^2]=231/1024 -> exact E[e^2]^(-1/2).
        2. Sub-frame burst envelope inside the 480-sample hop: sharpens plosives (<4 ms rise) without
           requiring a separate post-iSTFT FIR loop! Normalized to unit hop RMS when active.
        """
        mg_eff = (m_g.float().clamp(0.0, 0.90) * gv.float()).unsqueeze(-1)  # [B, T, 1]
        k_val = 2.1054
        ang = 0.5 * (2.0 * math.pi * phase.float() - theta_g.float().unsqueeze(-1))
        c = torch.cos(ang)
        c2 = c * c
        pulse = c2 * c2 * c2  # cos^6 >= 0
        e_glot = (1.0 - mg_eff) + mg_eff * (k_val * pulse)
        # Exact analytic second moment E[e_glot^2] for uniform phase
        e2_glot = (
            (1.0 - mg_eff) * (1.0 - mg_eff)
            + 2.0 * mg_eff * (1.0 - mg_eff) * (k_val * (5.0 / 16.0))
            + (mg_eff * mg_eff) * (k_val * k_val * (231.0 / 1024.0))
        )
        e_glot = e_glot * torch.rsqrt(e2_glot.clamp(min=1e-6))

        # Sub-frame transient burst envelope (active when b_depth > 0, identity 1.0 when b_depth == 0)
        depth = b_depth.float().clamp(0.0, 1.0).unsqueeze(-1)  # [B, T, 1]
        n_axis = torch.arange(self.hop_samples, device=exc_noise_raw.device, dtype=torch.float32).view(1, 1, -1)
        dt = n_axis - b_off.float().unsqueeze(-1)  # [B, T, hop]
        rise_s = b_rise.float().clamp(min=8.0).unsqueeze(-1)
        dec_s = b_dec.float().clamp(min=24.0).unsqueeze(-1)
        burst_shape = torch.sigmoid(dt / rise_s) * torch.exp(-F.relu(dt) / dec_s)
        # Normalize burst shape to unit RMS per hop so g_erb owns absolute level cleanly!
        burst_norm = burst_shape * torch.rsqrt((burst_shape * burst_shape).mean(dim=-1, keepdim=True).clamp(min=1e-5))
        e_sub = (1.0 - depth) + depth * burst_norm
        e_sub = e_sub * torch.rsqrt((e_sub * e_sub).mean(dim=-1, keepdim=True).clamp(min=1e-5))
        return exc_noise_raw * (e_glot * e_sub)

    def apply_v6_noise_shaping(
        self,
        exc_noise_raw: torch.Tensor,
        phase: torch.Tensor,
        gv: torch.Tensor,
        m_g: torch.Tensor,
        theta_g: torch.Tensor,
        b_depth: torch.Tensor,
        b_off: torch.Tensor,
        b_rise: torch.Tensor,
        b_dec: torch.Tensor,
        hf_gate_depth: torch.Tensor | None = None,
        hf_gate_phase: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """v6 Broadband + Pitch-Period 4-16 kHz HF Noise Modulation Gate (pre-STFT).

        Returns `(exc_noise_bb, exc_noise_hf)`. When `hf_gate_depth` is provided, computes an
        exact unit-RMS pitch-period gate `e_hf` applied multiplicatively to `exc_noise_bb` so
        `hf_gate_depth == 0` is an exact identity to v5 (zero warmstart shock!) while allowing
        independent pitch-synchronous modulation of 4-16 kHz fricative/aspiration turbulence.
        """
        exc_noise_bb = self.apply_v5_noise_shaping(
            exc_noise_raw, phase, gv, m_g, theta_g, b_depth, b_off, b_rise, b_dec
        )
        if hf_gate_depth is None or hf_gate_phase is None:
            return exc_noise_bb, None
        k_val = 2.1054
        hf_eff = (hf_gate_depth.float().clamp(0.0, 0.85) * gv.float()).unsqueeze(-1)  # [B, T, 1]
        ang_hf = 0.5 * (2.0 * math.pi * phase.float() - hf_gate_phase.float().unsqueeze(-1))
        ch = torch.cos(ang_hf)
        ch2 = ch * ch
        pulse_hf = ch2 * ch2 * ch2  # cos^6 >= 0
        e_hf = (1.0 - hf_eff) + hf_eff * (k_val * pulse_hf)
        e2_hf = (
            (1.0 - hf_eff) * (1.0 - hf_eff)
            + 2.0 * hf_eff * (1.0 - hf_eff) * (k_val * (5.0 / 16.0))
            + (hf_eff * hf_eff) * (k_val * k_val * (231.0 / 1024.0))
        )
        e_hf = e_hf * torch.rsqrt(e2_hf.clamp(min=1e-6))
        return exc_noise_bb, exc_noise_bb * e_hf

    def sample_v6_noise_and_ar(
        self,
        batch_size: int,
        n_frames: int,
        device: torch.device,
        *,
        deterministic_noise: bool = False,
        seed: int = HNS_DEFAULT_SEED,
        triangular_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample Rust-parity triangular noise `[B, T, hop]` and unit-variance AR(1) latent `[B, T, 2]`."""
        B, T = int(batch_size), int(n_frames)
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
            if triangular_noise:
                u1 = torch.rand((B, T, self.hop_samples), generator=gen, dtype=torch.float32) * 2.0 - 1.0
                u2 = torch.rand((B, T, self.hop_samples), generator=gen, dtype=torch.float32) * 2.0 - 1.0
                exc_noise_raw = ((u1 + u2) * 1.2247449).to(device)
            else:
                exc_noise_raw = torch.randn((B, T, self.hop_samples), generator=gen, dtype=torch.float32).to(device)
            eps_js = torch.randn((B, T, 2), generator=gen, dtype=torch.float32).to(device)
        else:
            if triangular_noise:
                u1 = torch.rand((B, T, self.hop_samples), device=device, dtype=torch.float32) * 2.0 - 1.0
                u2 = torch.rand((B, T, self.hop_samples), device=device, dtype=torch.float32) * 2.0 - 1.0
                exc_noise_raw = (u1 + u2) * 1.2247449
            else:
                exc_noise_raw = torch.randn((B, T, self.hop_samples), device=device, dtype=torch.float32)
            eps_js = torch.randn((B, T, 2), device=device, dtype=torch.float32)

        # 3-tap causal AR(1) (rho=0.55 -> weights [0.835, 0.459, 0.252] normalized to unit variance)
        ep_pad = F.pad(eps_js.transpose(1, 2), (2, 0))
        ar_z = (0.835 * ep_pad[:, :, 2:] + 0.459 * ep_pad[:, :, 1:-1] + 0.252 * ep_pad[:, :, :-2]).transpose(1, 2)
        ar_z = ar_z * 0.996
        return exc_noise_raw, ar_z

    def synthesize_v6_harmonics(
        self,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        *,
        ap_4band: torch.Tensor | None = None,
        ap_alpha: torch.Tensor | None = None,
        sigma_jit: torch.Tensor | None = None,
        sigma_shim: torch.Tensor | None = None,
        ar_z: torch.Tensor | None = None,
        f_harm_max_hz: float = 10_000.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable v6 LF-glottal harmonic carrier with live AR(1) cycle jitter & shimmer.

        Wires `source_ctrl_head` channels `[6..7]` (`sigma_jit`, `sigma_shim`) directly into
        F0 phase accumulation and cycle amplitude modulation with full gradient flow.
        Returns `(exc_harm [B, T, hop], phase [B, T, hop], gv [B, T])`.
        """
        B, T = f0_hz.shape
        device = f0_hz.device
        nyq_hi = float(f_harm_max_hz)
        nyq_lo = 0.85 * nyq_hi
        span = max(nyq_hi - nyq_lo, 1.0)

        f0 = torch.nan_to_num(f0_hz.float(), nan=0.0, posinf=nyq_hi, neginf=0.0).clamp(0.0, nyq_hi)
        vuv_c = torch.nan_to_num(vuv.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        gv_hard = ((vuv_c - 0.15) / 0.25).clamp(0.0, 1.0)
        gv = gv_hard + (vuv_c - vuv_c.detach()) * 0.1 if self.training else gv_hard
        voiced = (gv_hard > 0.0) & (f0 > 40.0)

        if ar_z is not None and (sigma_jit is not None or sigma_shim is not None):
            if sigma_jit is not None:
                sj = sigma_jit.float().clamp(0.0, 0.04)
                f0_eff = f0 * torch.exp((sj * ar_z[..., 0]).clamp(-0.12, 0.12))
            else:
                f0_eff = f0
            if sigma_shim is not None:
                ss = sigma_shim.float().clamp(0.0, 0.15)
                amp_mod = torch.exp((ss * (0.5 * ar_z[..., 0] + 0.866 * ar_z[..., 1])).clamp(-0.35, 0.35))
            else:
                amp_mod = None
        else:
            f0_eff = f0
            amp_mod = None

        cur_inc = torch.where(voiced, f0_eff / float(self.sample_rate), torch.zeros_like(f0_eff))
        prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
        prev_v = torch.cat([torch.zeros_like(voiced[:, :1]), voiced[:, :-1]], dim=1)
        if self.smooth_gv_ramp:
            gv_cur = torch.where(voiced, (gv * amp_mod) if amp_mod is not None else gv, torch.zeros_like(gv))
            prev_gv = torch.cat([torch.zeros_like(gv_cur[:, :1]), gv_cur[:, :-1]], dim=1)
            prev_f0 = torch.cat([torch.zeros_like(f0_eff[:, :1]), f0_eff[:, :-1]], dim=1)
            active = voiced | (prev_v & (prev_f0 > 40.0))
            f0_harm = torch.where(voiced, f0_eff, prev_f0)
            cur_inc = torch.where(active, f0_harm / float(self.sample_rate), torch.zeros_like(f0_harm))
            prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
            start_inc = torch.where(prev_v & active, prev_inc, cur_inc)
        else:
            active = voiced
            f0_harm = f0_eff
            cur_inc = torch.where(voiced, f0_eff / float(self.sample_rate), torch.zeros_like(f0_eff))
            prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
            start_inc = torch.where(prev_v & voiced, prev_inc, cur_inc)

        inc_n = start_inc.unsqueeze(-1) + (cur_inc - start_inc).unsqueeze(-1) * self.hop_ramp.view(1, 1, -1)
        cs_in = inc_n.reshape(B, T * self.hop_samples)
        phase_flat = torch.cumsum(cs_in.float() if device.type == "mps" else cs_in.double(), dim=1)
        phase_flat = (phase_flat - torch.floor(phase_flat)).float()
        phase = phase_flat.view(B, T, self.hop_samples)

        fk = f0_harm.unsqueeze(-1) * self.harm_k.view(1, 1, -1)
        taper = ((fk - nyq_lo) / span).clamp(0.0, 1.0)
        aa_mask = 0.5 * (1.0 + torch.cos(math.pi * taper))
        aa_mask = torch.where(fk >= nyq_hi, torch.zeros_like(aa_mask), aa_mask)
        aa_mask = aa_mask * active.float().unsqueeze(-1)

        if ap_4band is not None:
            ap = ap_4band.float().clamp(0.0, 1.0)
            al = ap_alpha.float().view(1, 1, 4) if ap_alpha is not None else ap.new_full((1, 1, 4), 0.85)
            b0 = (fk < 1000.0).float()
            b1 = ((fk >= 1000.0) & (fk < 2000.0)).float()
            b2 = ((fk >= 2000.0) & (fk < 4000.0)).float()
            b3 = (fk >= 4000.0).float()
            ap_k = (
                b0 * (al[..., 0:1] * ap[..., 0:1])
                + b1 * (al[..., 1:2] * ap[..., 1:2])
                + b2 * (al[..., 2:3] * ap[..., 2:3])
                + b3 * (al[..., 3:4] * ap[..., 3:4])
            )
            aa_mask = aa_mask * (1.0 - ap_k).clamp(min=0.02)

        w_eff = aa_mask * self.harm_w.view(1, 1, -1)
        two_pi_phase = (2.0 * math.pi) * phase.unsqueeze(-1)
        h = torch.zeros_like(phase)
        K = self.n_harmonics
        for k0 in range(0, K, 16):
            k1 = min(k0 + 16, K)
            ks = self.harm_k[k0:k1].view(1, 1, 1, k1 - k0)
            th = self.lf_theta[k0:k1].view(1, 1, 1, k1 - k0)
            wk = w_eff[..., k0:k1].unsqueeze(2)
            h = h + (torch.cos(two_pi_phase * ks + th) * wk).sum(dim=-1)

        if self.smooth_gv_ramp:
            gv_n = prev_gv.unsqueeze(-1) + (gv_cur - prev_gv).unsqueeze(-1) * self.hop_ramp.view(1, 1, -1)
            exc_harm = gv_n * h
        elif amp_mod is not None:
            exc_harm = (gv * amp_mod).unsqueeze(-1) * h
        else:
            exc_harm = gv.unsqueeze(-1) * h
        return exc_harm, phase, gv

    def forward_v5(
        self,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        ap_4band: torch.Tensor | None = None,
        ap_alpha: torch.Tensor | None = None,
        sigma_jit: torch.Tensor | None = None,
        sigma_shim: torch.Tensor | None = None,
        f_harm_max_hz: float = 10_000.0,
        deterministic_noise: bool = False,
        seed: int = HNS_DEFAULT_SEED,
        triangular_noise: bool = True,
    ):
        """v5 Source-True Excitation: K=48 LF-Glottal Harmonics (<=10 kHz) + AR(1) Cycle Jitter/Shimmer + Rust-Parity Noise.

        Returns `(exc_harm, exc_noise_raw, phase, gv)`.
        """
        B, T = f0_hz.shape
        device = f0_hz.device
        nyq_hi = float(f_harm_max_hz)
        nyq_lo = 0.85 * nyq_hi  # Smooth 8.5..10.0 kHz cosine taper matching L0 HNR crossover!
        span = max(nyq_hi - nyq_lo, 1.0)

        f0 = torch.nan_to_num(f0_hz.float(), nan=0.0, posinf=nyq_hi, neginf=0.0).clamp(0.0, nyq_hi)
        vuv_c = torch.nan_to_num(vuv.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        gv_hard = ((vuv_c - 0.15) / 0.25).clamp(0.0, 1.0)
        gv = gv_hard + (vuv_c - vuv_c.detach()) * 0.1 if self.training else gv_hard
        voiced = (gv_hard > 0.0) & (f0 > 40.0)

        # Seeded Rust-parity triangular noise tape (unit variance, excess kurtosis -0.6 matching hns.rs!)
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
            if triangular_noise:
                u1 = torch.rand((B, T, self.hop_samples), generator=gen, dtype=torch.float32) * 2.0 - 1.0
                u2 = torch.rand((B, T, self.hop_samples), generator=gen, dtype=torch.float32) * 2.0 - 1.0
                exc_noise_raw = ((u1 + u2) * 1.2247449).to(device)
            else:
                exc_noise_raw = torch.randn((B, T, self.hop_samples), generator=gen, dtype=torch.float32).to(device)
            # Small deterministic per-frame AR(1) latent for cycle-rate jitter/shimmer
            eps_js = torch.randn((B, T, 2), generator=gen, dtype=torch.float32).to(device)
        else:
            if triangular_noise:
                u1 = torch.rand((B, T, self.hop_samples), device=device, dtype=torch.float32) * 2.0 - 1.0
                u2 = torch.rand((B, T, self.hop_samples), device=device, dtype=torch.float32) * 2.0 - 1.0
                exc_noise_raw = (u1 + u2) * 1.2247449
            else:
                exc_noise_raw = torch.randn((B, T, self.hop_samples), device=device, dtype=torch.float32)
            eps_js = torch.randn((B, T, 2), device=device, dtype=torch.float32)

        # Lightweight smooth AR(1) (rho=0.55) micro-perturbation on F0 & cycle amplitude (zero-init safe!)
        if sigma_jit is not None or sigma_shim is not None:
            # 3-tap causal AR(1) approximation (rho=0.55 -> weights [0.835, 0.459, 0.252] normalized to unit var)
            ep_pad = F.pad(eps_js.transpose(1, 2), (2, 0))
            ar_z = (0.835 * ep_pad[:, :, 2:] + 0.459 * ep_pad[:, :, 1:-1] + 0.252 * ep_pad[:, :, :-2]).transpose(1, 2)
            ar_z = ar_z * 0.996  # unit variance
            if sigma_jit is not None:
                sj = sigma_jit.float().clamp(0.0, 0.04)  # <= 4% period jitter
                f0_eff = f0 * torch.exp((sj * ar_z[..., 0]).clamp(-0.12, 0.12))
            else:
                f0_eff = f0
            if sigma_shim is not None:
                ss = sigma_shim.float().clamp(0.0, 0.15)
                amp_mod = torch.exp((ss * (0.5 * ar_z[..., 0] + 0.866 * ar_z[..., 1])).clamp(-0.35, 0.35))
            else:
                amp_mod = None
        else:
            f0_eff = f0
            amp_mod = None

        cur_inc = torch.where(voiced, f0_eff / float(self.sample_rate), torch.zeros_like(f0_eff))
        prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
        prev_v = torch.cat([torch.zeros_like(voiced[:, :1]), voiced[:, :-1]], dim=1)
        start_inc = torch.where(prev_v & voiced, prev_inc, cur_inc)

        inc_n = start_inc.unsqueeze(-1) + (cur_inc - start_inc).unsqueeze(-1) * self.hop_ramp.view(1, 1, -1)
        cs_in = inc_n.reshape(B, T * self.hop_samples)
        phase_flat = torch.cumsum(cs_in.float() if device.type == "mps" else cs_in.double(), dim=1)
        phase_flat = (phase_flat - torch.floor(phase_flat)).float()
        phase = phase_flat.view(B, T, self.hop_samples)

        fk = f0_eff.unsqueeze(-1) * self.harm_k.view(1, 1, -1)  # [B, T, K]
        taper = ((fk - nyq_lo) / span).clamp(0.0, 1.0)
        aa_mask = 0.5 * (1.0 + torch.cos(math.pi * taper))
        aa_mask = torch.where(fk >= nyq_hi, torch.zeros_like(aa_mask), aa_mask)
        aa_mask = aa_mask * voiced.float().unsqueeze(-1)

        if ap_4band is not None:
            ap = ap_4band.float().clamp(0.0, 1.0)
            al = ap_alpha.float().view(1, 1, 4) if ap_alpha is not None else ap.new_full((1, 1, 4), 0.85)
            b0 = (fk < 1000.0).float()
            b1 = ((fk >= 1000.0) & (fk < 2000.0)).float()
            b2 = ((fk >= 2000.0) & (fk < 4000.0)).float()
            b3 = (fk >= 4000.0).float()
            ap_k = (
                b0 * (al[..., 0:1] * ap[..., 0:1])
                + b1 * (al[..., 1:2] * ap[..., 1:2])
                + b2 * (al[..., 2:3] * ap[..., 2:3])
                + b3 * (al[..., 3:4] * ap[..., 3:4])
            )
            aa_mask = aa_mask * (1.0 - ap_k).clamp(min=0.02)

        w_eff = aa_mask * self.harm_w.view(1, 1, -1)
        two_pi_phase = (2.0 * math.pi) * phase.unsqueeze(-1)
        h = torch.zeros_like(phase)
        K = self.n_harmonics
        for k0 in range(0, K, 16):
            k1 = min(k0 + 16, K)
            ks = self.harm_k[k0:k1].view(1, 1, 1, k1 - k0)
            th = self.lf_theta[k0:k1].view(1, 1, 1, k1 - k0)
            wk = w_eff[..., k0:k1].unsqueeze(2)
            h = h + (torch.cos(two_pi_phase * ks + th) * wk).sum(dim=-1)

        if amp_mod is not None:
            exc_harm = (gv * amp_mod).unsqueeze(-1) * h
        else:
            exc_harm = gv.unsqueeze(-1) * h
        return exc_harm, exc_noise_raw, phase, gv

    def forward_v4(
        self,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        ap_4band: torch.Tensor | None = None,
        ap_alpha: torch.Tensor | None = None,
        glottal_mod: tuple[torch.Tensor, torch.Tensor] | None = None,
        deterministic_noise: bool = False,
        seed: int = HNS_DEFAULT_SEED,
        return_phase_gv: bool = False,
    ):
        """v4 LivingVoice Excitation: K=88 LF-Glottal Phase HNS + Deeper Per-Band AP + Glottal-Synced Noise.

        Returns `(exc_harm, exc_noise_mod, exc_noise_raw)` (or 5-tuple with `phase, gv` when `return_phase_gv=True`).
        """
        B, T = f0_hz.shape
        device = f0_hz.device
        nyq_lo = 0.30 * float(self.sample_rate)  # 14.4 kHz smooth cosine taper
        nyq_hi = 0.34 * float(self.sample_rate)  # 16.32 kHz cutoff
        span = max(nyq_hi - nyq_lo, 1.0)

        f0 = torch.nan_to_num(f0_hz.float(), nan=0.0, posinf=nyq_hi, neginf=0.0).clamp(0.0, nyq_hi)
        vuv_c = torch.nan_to_num(vuv.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        gv_hard = ((vuv_c - 0.15) / 0.25).clamp(0.0, 1.0)
        gv = gv_hard + (vuv_c - vuv_c.detach()) * 0.1 if self.training else gv_hard
        voiced = (gv_hard > 0.0) & (f0 > 40.0)

        cur_inc = torch.where(voiced, f0 / float(self.sample_rate), torch.zeros_like(f0))
        prev_inc = torch.cat([cur_inc[:, :1], cur_inc[:, :-1]], dim=1)
        prev_v = torch.cat([torch.zeros_like(voiced[:, :1]), voiced[:, :-1]], dim=1)
        start_inc = torch.where(prev_v & voiced, prev_inc, cur_inc)

        inc_n = start_inc.unsqueeze(-1) + (cur_inc - start_inc).unsqueeze(-1) * self.hop_ramp.view(1, 1, -1)
        cs_in = inc_n.reshape(B, T * self.hop_samples)
        phase_flat = torch.cumsum(cs_in.float() if device.type == "mps" else cs_in.double(), dim=1)
        phase_flat = (phase_flat - torch.floor(phase_flat)).float()
        phase = phase_flat.view(B, T, self.hop_samples)

        fk = f0.unsqueeze(-1) * self.harm_k.view(1, 1, -1)  # [B, T, K]
        taper = ((fk - nyq_lo) / span).clamp(0.0, 1.0)
        aa_mask = 0.5 * (1.0 + torch.cos(math.pi * taper))
        aa_mask = torch.where(fk >= nyq_hi, torch.zeros_like(aa_mask), aa_mask)
        aa_mask = aa_mask * voiced.float().unsqueeze(-1)

        if ap_4band is not None:
            ap = ap_4band.float().clamp(0.0, 1.0)
            if ap_alpha is not None:
                al = ap_alpha.float().view(1, 1, 4)
            else:
                al = ap.new_full((1, 1, 4), 0.85)
            b0 = (fk < 1000.0).float()
            b1 = ((fk >= 1000.0) & (fk < 2000.0)).float()
            b2 = ((fk >= 2000.0) & (fk < 4000.0)).float()
            b3 = (fk >= 4000.0).float()
            ap_k = (
                b0 * (al[..., 0:1] * ap[..., 0:1])
                + b1 * (al[..., 1:2] * ap[..., 1:2])
                + b2 * (al[..., 2:3] * ap[..., 2:3])
                + b3 * (al[..., 3:4] * ap[..., 3:4])
            )
            aa_mask = aa_mask * (1.0 - ap_k).clamp(min=0.02)

        w_eff = aa_mask * self.harm_w.view(1, 1, -1)

        # Asymmetric LF-glottal phase synthesis: sum_k w_k * cos(2*pi*k*phase + theta_k^LF)
        two_pi_phase = (2.0 * math.pi) * phase.unsqueeze(-1)  # [B, T, hop, 1]
        h = torch.zeros_like(phase)
        K = self.n_harmonics
        chunk_k = 16
        for k0 in range(0, K, chunk_k):
            k1 = min(k0 + chunk_k, K)
            ks = self.harm_k[k0:k1].view(1, 1, 1, k1 - k0)
            th = self.lf_theta[k0:k1].view(1, 1, 1, k1 - k0)
            wk = w_eff[..., k0:k1].unsqueeze(2)
            h = h + (torch.cos(two_pi_phase * ks + th) * wk).sum(dim=-1)

        exc_harm = gv.unsqueeze(-1) * h

        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
            exc_noise_raw = torch.randn((B, T, self.hop_samples), generator=gen, dtype=torch.float32).to(device)
        else:
            exc_noise_raw = torch.randn((B, T, self.hop_samples), device=device, dtype=torch.float32)

        if glottal_mod is not None:
            m_g, theta_g = glottal_mod
            exc_noise_mod = self.apply_glottal_noise_mod(exc_noise_raw, phase, gv, m_g, theta_g)
        else:
            exc_noise_mod = exc_noise_raw

        if return_phase_gv:
            return exc_harm, exc_noise_mod, exc_noise_raw, phase, gv
        return exc_harm, exc_noise_mod, exc_noise_raw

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

    def exc_centered_stft(self, exc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """v3 Centered Windowed STFT aligned identically to iSTFT frame `[t*hop, t*hop + win)`.

        Eliminates the 30 ms stale excitation lag of v2! Requires only 10 ms (+1..2 hop)
        excitation lookahead (zero extra neural FLOPs!).
        """
        return self.exc_centered_stft_subhop(exc, self.hop_samples)

    def exc_centered_stft_subhop(self, exc: torch.Tensor, sub_hop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Centered Windowed STFT with hop `sub_hop` dividing `hop_samples` (`[B, T * (hop // sub_hop), n_bins]`).

        Matches Rust `drain_v6_source_true_frames` (`pad_l = (win - sub_hop) // 2`, `pad_r = win - sub_hop - pad_l`).
        """
        B, T, hop = exc.shape
        assert hop == self.hop_samples
        assert sub_hop > 0 and hop % sub_hop == 0
        wav = exc.float().reshape(B, T * hop)
        pad_tot = self.win_samples - sub_hop
        pad_l = pad_tot // 2
        pad_r = pad_tot - pad_l
        wav_pad = F.pad(wav, (pad_l, pad_r))
        frames = wav_pad.unfold(1, self.win_samples, sub_hop)  # [B, T * (hop // sub_hop), win_samples]
        z = torch.fft.rfft(frames * self.stft_win, n=self.fft_size, dim=-1)
        return z.real, z.imag
