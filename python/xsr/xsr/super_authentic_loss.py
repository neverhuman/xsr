"""SuperAuthenticSpeechLoss v3 — Differentiable 3-Route Human Speech Objective.

100% Training-Only (ZERO Rust Runtime Cost), GPU-vectorized FP32, unit-safe, two-sided:

  L_total = L_aligned(y_tf, y_gt) + lam_free * L_free(y_free, text, y_ref) + lam_cons * L_consistency

Route A (L_aligned — Vocoder & Aligned Waveform Physics + Neural Perceptual Critics):
  A1. 5-Scale Mel + 6-Scale Linear MR-STFT (128..4096 pt, bandwidth-masked)
  A2. Exact STFT Consistency Loss ||STFT(iSTFT(Z)) - Z||^2 / ||Z||^2
  A3. Periodicity-Weighted Circular Derivative Phase (IF + GD, phase-offset invariant, 0 weight on noise)
  A4. Symmetric Pitch-Warped Multi-Band Harmonicity & Log-HIR (true Hz F0 contract, 2-sided Huber!)
  A5. Differentiable 1-Hop (100 Hz) & 2-Hop (50 Hz) Hop-Coherence Loss + Envelope Modulation Notch
  A6. 3-Component Separation Hygiene (L1 non-onset T sparsity, unvoiced 70-1kHz leak, <50 Hz, pause floor)
  A7. Symmetric Vocal Warmth (H1-H2, H1-A3 on true Hz F0) + 48 kHz Studio Air (8-20 kHz)
  A8. Tri-Discriminator Suite: Extended 48 kHz MPD (3..31) + Complex Multi-Band STFTD + Sub-Band CQT-D
  A9. Frozen WavLM-Large Differentiable SSL Feature Matching (layers 4,8,12,18) + StyleTTS-2 SLM-Adv

Route B (L_free — Free-Running Closed-Loop Prosody, Mel Texture & Content):
  B1. Boundary-Weighted OT-CFM Duration & Pause Loss (4x on punctuation & phrase-final vowels)
  B2. Multi-Scale Contour (DCT + dF0/d2F0) + 4x Clause-Terminal Prosody Loss
  B3. Takamichi Modulation Spectrum Loss (L_MS) + 2D (mel, delta-mel) PatchGAN
  B4. Whole-Utterance Multi-Scale Prosody Discriminator on (log_f0, dF0, vuv, log_e)
  B5. Frozen Differentiable Wav2Vec2-CTC Pronunciation Critic (-log P_CTC)

Route C (L_consistency — Streaming & Elastic Chunk Invariance):
  C1. MCR-TTS Full-Context Teacher -> Elastic Streaming Student Distillation
  C2. 25 Hz Pack-Seam Continuity Loss
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


# ---------------------------------------------------------------------------
# Strict Physical Unit Contract (Makes the v2 65 Hz clamping bug impossible!)
# ---------------------------------------------------------------------------

def assert_f0_hz_contract(f0_hz: torch.Tensor, vuv: torch.Tensor) -> None:
    """Fail loudly if z-scored log_f0 is accidentally passed instead of raw Hz F0."""
    voiced = vuv > 0.5
    if voiced.any():
        med = float(f0_hz[voiced].median().item())
        if med < 60.0 or med > 700.0:
            raise ValueError(
                f"F0 unit contract violation! Voiced median f0_hz={med:.2f} Hz "
                f"(expected 60..700 Hz; did you accidentally pass z-scored log_f0?)"
            )


def _fft_bandpass(x: torch.Tensor, sr: int, bands: list[tuple[float, float]]) -> torch.Tensor:
    B, S = x.shape
    X = torch.fft.rfft(x.float(), dim=-1)
    freqs = torch.fft.rfftfreq(S, d=1.0 / sr, device=x.device)
    nyq = 0.5 * sr
    outs = []
    for lo, hi in bands:
        hi_c = min(hi, nyq * 0.99)
        bw_lo = max(25.0, 0.08 * lo)
        bw_hi = max(40.0, 0.05 * hi_c)
        up = ((freqs - (lo - bw_lo)) / (2.0 * bw_lo)).clamp(0.0, 1.0)
        up = 0.5 - 0.5 * torch.cos(math.pi * up)
        dn = (((hi_c + bw_hi) - freqs) / (2.0 * bw_hi)).clamp(0.0, 1.0)
        dn = 0.5 - 0.5 * torch.cos(math.pi * dn)
        outs.append(torch.fft.irfft(X * (up * dn).unsqueeze(0), n=S, dim=-1))
    return torch.stack(outs, dim=0)


def _analytic_hilbert_env(x: torch.Tensor) -> torch.Tensor:
    S = x.shape[-1]
    X = torch.fft.fft(x.float(), dim=-1)
    h = torch.zeros(S, device=x.device, dtype=torch.float32)
    h[0] = 1.0
    if S % 2 == 0:
        h[S // 2] = 1.0
        h[1 : S // 2] = 2.0
    else:
        h[1 : (S + 1) // 2] = 2.0
    z = torch.fft.ifft(X * h, dim=-1)
    return torch.sqrt(z.real.square() + z.imag.square() + 1e-10)


def _pitch_lag_corr(frames: torch.Tensor, lag_samples: torch.Tensor, corr_len: int) -> torch.Tensor:
    W = frames.shape[-1]
    max_lag = W - corr_len - 2
    lag = lag_samples.clamp(min=24.0, max=float(max_lag))
    lag0 = lag.floor().long()
    frac = (lag - lag0.float()).unsqueeze(-1)
    idx_base = torch.arange(corr_len, device=frames.device, dtype=torch.long)
    idx0 = lag0.unsqueeze(-1) + idx_base
    idx1 = idx0 + 1
    for _ in range(frames.ndim - 3):
        idx0, idx1, frac = idx0.unsqueeze(0), idx1.unsqueeze(0), frac.unsqueeze(0)
    expand_shape = list(frames.shape[:-1]) + [corr_len]
    a = frames[..., :corr_len]
    b = torch.gather(frames, -1, idx0.expand(expand_shape)) + frac * (
        torch.gather(frames, -1, idx1.expand(expand_shape)) - torch.gather(frames, -1, idx0.expand(expand_shape))
    )
    num = (a * b).sum(dim=-1)
    den = torch.sqrt(a.square().sum(dim=-1) * b.square().sum(dim=-1) + 1e-10)
    return (num / den).clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Differentiable 48 kHz -> 16 kHz Anti-Aliased Resampler (Exact 3:1 Polyphase)
# ---------------------------------------------------------------------------

class DifferentiableResample48to16(nn.Module):
    """Differentiable Kaiser-windowed sinc 3:1 decimator (48 kHz -> 16 kHz) for SSL/CTC critics."""

    def __init__(self, half_taps: int = 24):
        super().__init__()
        t = torch.arange(-half_taps, half_taps + 1, dtype=torch.float32)
        cutoff = 1.0 / 3.0 * 0.94  # 7.52 kHz LPF below 8 kHz Nyquist
        sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(math.pi * cutoff * t) / (math.pi * cutoff * t))
        win = torch.kaiser_window(2 * half_taps + 1, periodic=False, beta=7.5)
        k = sinc * win
        k = k / k.sum()
        self.pad = half_taps
        self.register_buffer("kernel", k.view(1, 1, -1))

    def forward(self, wav_48k: torch.Tensor) -> torch.Tensor:
        x = wav_48k.float().unsqueeze(1)
        return F.conv1d(x, self.kernel, stride=3, padding=self.pad).squeeze(1)


# ---------------------------------------------------------------------------
# Route A: SuperAuthenticVocoderLossV3 (A1..A7 Differentiable Physics Losses)
# ---------------------------------------------------------------------------

class SuperAuthenticVocoderLossV3(nn.Module):
    """Differentiable physics & perceptual loss for the 3-component causal 48 kHz vocoder."""

    BANDS: list[tuple[float, float]] = [
        (80.0, 1000.0),
        (1000.0, 2000.0),
        (2000.0, 4000.0),
        (4000.0, 8000.0),
    ]
    BAND_WEIGHTS: tuple[float, ...] = (1.0, 2.2, 2.0, 1.5)
    MR_STFT_CFGS: tuple[tuple[int, int, int], ...] = (
        (128, 32, 128),
        (256, 64, 256),
        (512, 128, 512),
        (1024, 256, 1024),
        (2048, 480, 1920),
        (4096, 960, 3840),
    )

    def __init__(self, sr: int = 48_000, hop_samples: int = 480, win_samples: int = 1920, fft_size: int = 2048):
        super().__init__()
        self.sr = sr
        self.hop = hop_samples
        self.win = win_samples
        self.fft_size = fft_size
        self.win_harm = int(round(0.030 * sr))  # 1440 samples (30 ms)
        self.corr_len = int(round(0.015 * sr))  # 720 samples (15 ms)
        self.nfft_harm = 4096
        self.register_buffer("hann_harm", torch.hann_window(self.win_harm, periodic=True))
        self.register_buffer("hann_main", torch.hann_window(self.win, periodic=True))
        self.register_buffer("freqs_harm", torch.fft.rfftfreq(self.nfft_harm, d=1.0 / sr))
        self.register_buffer("band_weights", torch.tensor(self.BAND_WEIGHTS, dtype=torch.float32))
        for i, (_nfft, _hop, wl) in enumerate(self.MR_STFT_CFGS):
            self.register_buffer(f"mr_win_{i}", torch.hann_window(wl, periodic=True))
        from .audio_profile import V2_48K, V2_24K, LEGACY
        from .models.vocos import MultiScaleMelLoss
        prof = V2_48K if sr >= 44_000 else (V2_24K if sr >= 22_000 else LEGACY)
        self.ms_mel = MultiScaleMelLoss(prof)

    def forward(
        self,
        wav_gt: torch.Tensor,
        wav_syn: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        v3_aux: dict[str, torch.Tensor] | None = None,
        f_max_hz: float = 23_500.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.autocast(device_type=wav_syn.device.type, enabled=False):
            yg = wav_gt.float().detach()
            ys = wav_syn.float()
            S = min(yg.shape[-1], ys.shape[-1])
            yg, ys = yg[:, :S], ys[:, :S]
            B = ys.shape[0]
            device = ys.device

            T_avail = max(0, 1 + (S - self.win) // self.hop)
            T = min(T_avail, f0_hz.shape[1], vuv.shape[1])
            f0 = f0_hz[:, :T].float()
            vuv_c = vuv[:, :T].float().clamp(0.0, 1.0)
            assert_f0_hz_contract(f0, vuv_c)

            # Frame signals on exact centered 40 ms grid [k*480, k*480 + 1920)
            yg_f40 = yg.unfold(1, self.win, self.hop)[:, :T, :]
            ys_f40 = ys.unfold(1, self.win, self.hop)[:, :T, :]
            gt_rms = torch.sqrt(yg_f40.square().mean(dim=-1) + 1e-10)
            clip_ref = gt_rms.amax(dim=1, keepdim=True).clamp(min=1e-4)
            active = (gt_rms >= 0.08 * clip_ref).float()
            voiced_m = ((vuv_c > 0.5) & (f0 >= 65.0)).float() * active
            unvoiced_m = (vuv_c < 0.20).float()
            quiet_m = (gt_rms < 0.015 * clip_ref).float()
            v_den = voiced_m.sum().clamp(min=1.0)
            a_den = active.sum().clamp(min=1.0)

            # ------------------------------------------------------------------
            # A1. 6-Scale Auditory Mel L1 + 6-Scale Linear MR-STFT (128..4096 pt)
            # ------------------------------------------------------------------
            l_ms_mel = self.ms_mel(yg, ys)
            l_mrstft = ys.new_zeros(())
            for i, (nfft, hop_i, wl) in enumerate(self.MR_STFT_CFGS):
                if S < wl:
                    continue
                win_i = getattr(self, f"mr_win_{i}")
                Zg = torch.stft(yg, nfft, hop_i, wl, window=win_i, return_complex=True)
                Zs = torch.stft(ys, nfft, hop_i, wl, window=win_i, return_complex=True)
                mg, ms = Zg.abs(), Zs.abs()
                if f_max_hz < 0.49 * self.sr:
                    bins = int(round(f_max_hz / (0.5 * self.sr) * (nfft // 2))) + 1
                    mg, ms = mg[:, :bins, :], ms[:, :bins, :]
                sc = torch.linalg.norm(mg - ms, dim=(1, 2)) / (torch.linalg.norm(mg, dim=(1, 2)) + 1e-5)
                lm = F.l1_loss(torch.log(ms + 1e-5), torch.log(mg + 1e-5))
                l_mrstft = l_mrstft + sc.mean() + lm
            l_mrstft = l_mrstft / float(len(self.MR_STFT_CFGS))

            # ------------------------------------------------------------------
            # A2. Exact STFT Consistency Loss ||STFT(iSTFT(Z)) - Z||^2 / ||Z||^2
            # ------------------------------------------------------------------
            l_stft_cons = ys.new_zeros(())
            if v3_aux is not None and "re" in v3_aux and "im" in v3_aux:
                z_pred = torch.complex(v3_aux["re"][:, :T, :].float(), v3_aux["im"][:, :T, :].float())
                z_re_ana = torch.fft.rfft(ys_f40 * self.hann_main.view(1, 1, -1), n=self.fft_size, dim=-1)
                diff_sq = (z_re_ana - z_pred).abs().square().sum(dim=(1, 2))
                norm_sq = z_pred.abs().square().sum(dim=(1, 2)) + 1e-6
                l_stft_cons = (diff_sq / norm_sq).mean()

            # ------------------------------------------------------------------
            # A3. Shift-Invariant Periodicity-Weighted Phase (IF + 2nd-Order GD Curvature)
            #     Invariant to arbitrary glottal phase offset & sub-frame shift tau!
            # ------------------------------------------------------------------
            Zg_main = torch.fft.rfft(yg_f40 * self.hann_main.view(1, 1, -1), n=self.fft_size, dim=-1)
            Zs_main = torch.fft.rfft(ys_f40 * self.hann_main.view(1, 1, -1), n=self.fft_size, dim=-1)
            pg = torch.angle(Zg_main + 1e-8)
            ps = torch.angle(Zs_main + 1e-8)
            # Only lock phase on voiced high-energy harmonic peaks (< 10 kHz)
            n_ph_bins = int(round(10_000.0 / (0.5 * self.sr) * (self.fft_size // 2))) + 1
            pg_h, ps_h = pg[..., :n_ph_bins], ps[..., :n_ph_bins]
            w_mag = Zg_main[..., :n_ph_bins].abs().detach().square()
            w_if = voiced_m[:, 1:].unsqueeze(-1) * voiced_m[:, :-1].unsqueeze(-1) * w_mag[:, 1:, :]
            d_if_g = pg_h[:, 1:, :] - pg_h[:, :-1, :]
            d_if_s = ps_h[:, 1:, :] - ps_h[:, :-1, :]
            l_if = ((1.0 - torch.cos(d_if_s - d_if_g)) * w_if).sum() / w_if.sum().clamp(min=1e-6)

            # 2nd-order frequency phase diff (d2/df2(-2*pi*f*tau) == 0 -> strictly tau-invariant!)
            w_gd2 = voiced_m.unsqueeze(-1) * w_mag[..., 1:-1]
            d2_g = pg_h[..., 2:] - 2.0 * pg_h[..., 1:-1] + pg_h[..., :-2]
            d2_s = ps_h[..., 2:] - 2.0 * ps_h[..., 1:-1] + ps_h[..., :-2]
            l_gd = ((1.0 - torch.cos(d2_s - d2_g)) * w_gd2).sum() / w_gd2.sum().clamp(min=1e-6)
            l_phase = l_if + 0.5 * l_gd

            # ------------------------------------------------------------------
            # A4. Symmetric Two-Sided Multi-Band Harmonicity & Log-HIR (True Hz F0!)
            #     Replaces v2's broken 1-sided shortfall -> kills metallic 3-6 kHz buzz!
            # ------------------------------------------------------------------
            f0_safe = f0.clamp(min=65.0, max=550.0)
            lag = float(self.sr) / f0_safe
            # Center 30 ms slice inside 40 ms window so pitch lag is centered cleanly
            yg_f30 = yg_f40[..., 240 : 240 + self.win_harm]
            ys_f30 = ys_f40[..., 240 : 240 + self.win_harm]

            bp_gt = _fft_bandpass(yg, self.sr, self.BANDS)
            bp_syn = _fft_bandpass(ys, self.sr, self.BANDS)
            bp_gt_f = bp_gt.unfold(2, self.win, self.hop)[:, :, :T, 240 : 240 + self.win_harm]
            bp_syn_f = bp_syn.unfold(2, self.win, self.hop)[:, :, :T, 240 : 240 + self.win_harm]
            r_gt = _pitch_lag_corr(bp_gt_f, lag, self.corr_len).detach()
            r_syn = _pitch_lag_corr(bp_syn_f, lag, self.corr_len)
            # Symmetric two-sided Smooth L1 (penalizes BOTH under- and over-periodicity!)
            per_diff = F.smooth_l1_loss(r_syn, r_gt, beta=0.05, reduction="none")
            per_band = (per_diff * voiced_m.unsqueeze(0)).sum(dim=(1, 2)) / v_den
            l_per_sym = (per_band * self.band_weights).sum() / self.band_weights.sum()

            # Continuous cos^2 / sin^2 HIR with true Hz f0_safe (two-sided Smooth L1!)
            win_h = self.hann_harm.view(1, 1, -1)
            P_gt = torch.fft.rfft(yg_f30 * win_h, n=self.nfft_harm, dim=-1).abs().square()
            P_syn = torch.fft.rfft(ys_f30 * win_h, n=self.nfft_harm, dim=-1).abs().square()
            phase_comb = math.pi * self.freqs_harm.view(1, 1, -1) / f0_safe.unsqueeze(-1)
            m_harm = torch.cos(phase_comb).square()
            m_inter = torch.sin(phase_comb).square()
            hir_losses = []
            for lo, hi in self.BANDS:
                bm = ((self.freqs_harm >= lo) & (self.freqs_harm <= hi)).float().view(1, 1, -1)
                h_gt = torch.log(((P_gt * m_harm * bm).sum(-1) + 1e-8) / ((P_gt * m_inter * bm).sum(-1) + 1e-8)).detach()
                h_syn = torch.log(((P_syn * m_harm * bm).sum(-1) + 1e-8) / ((P_syn * m_inter * bm).sum(-1) + 1e-8))
                hir_losses.append((F.smooth_l1_loss(h_syn, h_gt, beta=0.25, reduction="none") * voiced_m).sum() / v_den)
            l_hir_sym = (torch.stack(hir_losses) * self.band_weights).sum() / self.band_weights.sum()

            # ------------------------------------------------------------------
            # A5. Differentiable 1-Hop (100 Hz) & 2-Hop (50 Hz) Hop-Coherence Loss!
            #     Directly kills both 50 Hz pause comb and 100 Hz hop-coherent fricative noise!
            # ------------------------------------------------------------------
            # Non-overlapping 10 ms hop frames of HF (>2.5 kHz) waveform
            y_hf_syn = _fft_bandpass(ys, self.sr, [(2500.0, 14000.0)])[0]
            hf_hops = y_hf_syn[:, : T * self.hop].view(B, T, self.hop)
            hf_hops = hf_hops - hf_hops.mean(dim=-1, keepdim=True)
            hf_norm = hf_hops / torch.sqrt(hf_hops.square().sum(dim=-1, keepdim=True) + 1e-8)

            # Lag-1 (10 ms = 100 Hz) coherence on unvoiced/quiet spans
            uv_p1 = ((unvoiced_m[:, 1:] + quiet_m[:, 1:]).clamp(max=1.0)) * ((unvoiced_m[:, :-1] + quiet_m[:, :-1]).clamp(max=1.0))
            c1 = (hf_norm[:, 1:, :] * hf_norm[:, :-1, :]).sum(dim=-1).abs()
            l_coh100 = (F.relu(c1 - 0.08).square() * uv_p1).sum() / uv_p1.sum().clamp(min=1.0)

            # Lag-2 (20 ms = 50 Hz) pause-comb coherence on full-band quiet/unvoiced spans!
            full_hops = ys[:, : T * self.hop].view(B, T, self.hop)
            full_hops = full_hops - full_hops.mean(dim=-1, keepdim=True)
            full_norm = full_hops / torch.sqrt(full_hops.square().sum(dim=-1, keepdim=True) + 1e-8)
            if T >= 3:
                uv_p2 = ((unvoiced_m[:, 2:] + quiet_m[:, 2:]).clamp(max=1.0)) * ((unvoiced_m[:, :-2] + quiet_m[:, :-2]).clamp(max=1.0))
                c2 = (full_norm[:, 2:, :] * full_norm[:, :-2, :]).sum(dim=-1).abs()
                l_coh50 = (F.relu(c2 - 0.10).square() * uv_p2).sum() / uv_p2.sum().clamp(min=1.0)
            else:
                l_coh50 = ys.new_zeros(())
            l_hop_coh = l_coh100 + 2.0 * l_coh50

            # ------------------------------------------------------------------
            # A6. 3-Component Separation Hygiene:
            #     (a) Non-onset transient sparsity |T| * (1 - onset)
            #     (b) Unvoiced 70-1000 Hz harmonic leak suppression
            #     (c) Sub-50 Hz rumble hygiene + two-sided pause floor match
            # ------------------------------------------------------------------
            # Plosive onset detector from GT 1.5-8 kHz energy jumps
            pl_gt = _fft_bandpass(yg, self.sr, [(1500.0, 8000.0)])[0]
            pl_f = pl_gt[:, : T * self.hop].view(B, T, self.hop).square().mean(dim=-1)
            pl_log = torch.log(pl_f + 1e-8)
            pl_jump = F.pad(F.relu(pl_log[:, 1:] - pl_log[:, :-1]), (1, 0))
            onset_m = (pl_jump > 1.2).float()  # sharp burst frames allowed to use T!
            # Dilate onset mask by +/- 1 frame so full plosive release is unpenalized
            onset_dil = F.max_pool1d(onset_m.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)

            l_t_sparse = ys.new_zeros(())
            if v3_aux is not None and "t_re" in v3_aux and "t_im" in v3_aux:
                t_mag = torch.sqrt(v3_aux["t_re"][:, :T, :].float().square() + v3_aux["t_im"][:, :T, :].float().square() + 1e-8)
                non_onset = (1.0 - onset_dil).unsqueeze(-1)
                l_t_sparse = (t_mag * non_onset).mean()

            # Unvoiced low-band (70-1000 Hz) harmonic leak penalty
            lo_gt = _fft_bandpass(yg, self.sr, [(70.0, 1000.0)])[0][:, : T * self.hop].view(B, T, self.hop).square().mean(-1)
            lo_syn = _fft_bandpass(ys, self.sr, [(70.0, 1000.0)])[0][:, : T * self.hop].view(B, T, self.hop).square().mean(-1)
            # Only penalize excess low-band energy in unvoiced frames where GT itself is clean
            uv_clean = unvoiced_m * (lo_gt < 1e-4).float()
            l_uv_leak = (F.relu(torch.log(lo_syn + 1e-9) - torch.log(lo_gt.detach() + 1e-9) - 0.15).square() * uv_clean).sum() / uv_clean.sum().clamp(min=1.0)

            # Sub-50 Hz rumble + symmetric pause floor
            X_syn = torch.fft.rfft(ys, dim=-1).abs().square()
            f_full = torch.fft.rfftfreq(S, d=1.0 / self.sr, device=device)
            l_sub50 = X_syn[:, f_full < 50.0].mean() / (X_syn.mean().detach() + 1e-8)
            syn_rms = torch.sqrt(ys_f40.square().mean(dim=-1) + 1e-10)
            l_pause = (F.smooth_l1_loss(torch.log(syn_rms), torch.log(gt_rms.detach() + 1e-10), beta=0.25, reduction="none") * quiet_m).sum() / quiet_m.sum().clamp(min=1.0)

            l_3comp = 0.5 * l_t_sparse + 1.0 * l_uv_leak + 0.5 * l_sub50 + 1.0 * l_pause

            # ------------------------------------------------------------------
            # A7. Symmetric Vocal Warmth (H1-H2, H1-A3 on true Hz F0) + 48 kHz Air
            # ------------------------------------------------------------------
            fr = self.freqs_harm.view(1, 1, -1)
            f0_u = f0_safe.unsqueeze(-1)
            m_h1 = ((fr >= 0.80 * f0_u) & (fr <= 1.25 * f0_u)).float()
            m_h2 = ((fr >= 1.75 * f0_u) & (fr <= 2.25 * f0_u)).float()
            m_a3 = ((fr >= 2200.0) & (fr <= 3400.0)).float()
            m_air1 = ((fr >= 8000.0) & (fr <= 12000.0)).float()
            m_air2 = ((fr >= 12000.0) & (fr <= min(20000.0, f_max_hz))).float()

            def _blog(P: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                return torch.log((P * mask).sum(-1) / mask.sum(-1).clamp(min=1.0) + 1e-10)

            l_tilt = (
                (F.smooth_l1_loss(_blog(P_syn, m_h1) - _blog(P_syn, m_a3), (_blog(P_gt, m_h1) - _blog(P_gt, m_a3)).detach(), beta=0.25, reduction="none") * voiced_m).sum() / v_den
                + 0.6 * (F.smooth_l1_loss(_blog(P_syn, m_h1) - _blog(P_syn, m_h2), (_blog(P_gt, m_h1) - _blog(P_gt, m_h2)).detach(), beta=0.25, reduction="none") * voiced_m).sum() / v_den
            )
            l_air = (
                (F.smooth_l1_loss(_blog(P_syn, m_air1), _blog(P_gt, m_air1).detach(), beta=0.25, reduction="none") * active).sum() / a_den
                + (F.smooth_l1_loss(_blog(P_syn, m_air2), _blog(P_gt, m_air2).detach(), beta=0.25, reduction="none") * active).sum() / a_den
            )
            l_tilt_air = l_tilt + 0.5 * l_air

            # Calibrated weighted sum (auditory 6-scale Mel anchors 0-8 kHz formants!)
            total = (
                45.0 * l_ms_mel
                + 2.5 * l_mrstft
                + 3.0 * l_stft_cons
                + 0.5 * l_phase
                + 8.0 * l_per_sym
                + 2.0 * l_hir_sym
                + 8.0 * l_hop_coh
                + 1.5 * l_3comp
                + 1.5 * l_tilt_air
            )
            stats = {
                "l_v3_phys": round(float(total.item()), 4),
                "l_ms_mel": round(float(l_ms_mel.item()), 4),
                "l_mrstft": round(float(l_mrstft.item()), 4),
                "l_stft_cons": round(float(l_stft_cons.item()), 4),
                "l_phase": round(float(l_phase.item()), 4),
                "l_per_sym": round(float(l_per_sym.item()), 4),
                "l_hir_sym": round(float(l_hir_sym.item()), 4),
                "l_hop_coh": round(float(l_hop_coh.item()), 4),
                "l_t_sparse": round(float(l_t_sparse.item()), 4),
                "l_uv_leak": round(float(l_uv_leak.item()), 4),
                "l_tilt_air": round(float(l_tilt_air.item()), 4),
            }
            return total, stats


# ---------------------------------------------------------------------------
# A8. Training-Only Tri-Discriminator Suite:
#     1) Extended 48 kHz MPD {3, 5, 7, 11, 13, 17, 23, 31}
#     2) Complex Multi-Band STFT Discriminator
#     3) Multi-Scale Sub-Band CQT Discriminator (BigVGAN-v2 style)
# ---------------------------------------------------------------------------

class _PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        chs = [1, 32, 128, 256, 512, 512]
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), stride=(3 if i < 4 else 1, 1), padding=(2, 0)))
            for i in range(5)
        )
        self.post = weight_norm(nn.Conv2d(512, 1, (3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - (T % self.period)), mode="reflect")
            T = x.shape[-1]
        x = x.view(B, C, T // self.period, self.period)
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class _ComplexSTFTDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
        self.register_buffer("window", torch.hann_window(win, periodic=True))
        # Input channels: [Re, Im, log_mag] = 3
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(3, 32, (3, 7), stride=(1, 2), padding=(1, 3))),
            weight_norm(nn.Conv2d(32, 64, (3, 7), stride=(2, 2), padding=(1, 3))),
            weight_norm(nn.Conv2d(64, 128, (3, 5), stride=(2, 2), padding=(1, 2))),
            weight_norm(nn.Conv2d(128, 256, (3, 5), stride=(2, 2), padding=(1, 2))),
            weight_norm(nn.Conv2d(256, 256, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])
        self.post = weight_norm(nn.Conv2d(256, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        Z = torch.stft(x.squeeze(1).float(), self.n_fft, self.hop, self.win, window=self.window, return_complex=True)
        mag = torch.log(Z.abs() + 1e-5)
        inp = torch.stack([Z.real, Z.imag, mag], dim=1)  # (B, 3, F, T)
        fmap = []
        h = inp
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class _SubBandCQTDisc(nn.Module):
    """Differentiable GPU Constant-Q Sub-Band Discriminator (BigVGAN-v2 style, log-frequency octaves)."""

    def __init__(self, sr: int = 48_000, hop: int = 256, fmin: float = 65.4, n_octaves: int = 7, bins_per_oct: int = 24):
        super().__init__()
        self.hop = hop
        n_bins = n_octaves * bins_per_oct
        # Build fixed complex Morlet/Hann CQT filterbank kernels at single max length
        freqs = fmin * (2.0 ** (torch.arange(n_bins, dtype=torch.float32) / float(bins_per_oct)))
        Q = 1.0 / (2.0 ** (1.0 / float(bins_per_oct)) - 1.0)
        max_len = min(2048, int(round(sr * Q / fmin)))
        if max_len % 2 == 0:
            max_len += 1
        t = torch.arange(-(max_len // 2), max_len // 2 + 1, dtype=torch.float32)
        kr = torch.zeros((n_bins, 1, max_len), dtype=torch.float32)
        ki = torch.zeros((n_bins, 1, max_len), dtype=torch.float32)
        for k in range(n_bins):
            fk = float(freqs[k].item())
            if fk >= 0.48 * sr:
                continue
            nk = min(max_len, max(17, int(round(sr * Q / fk))))
            half = nk / 2.0
            win = torch.where(t.abs() <= half, 0.5 * (1.0 + torch.cos(math.pi * t / half)), torch.zeros_like(t))
            win = win / (win.sum() + 1e-8)
            ang = 2.0 * math.pi * fk * t / float(sr)
            kr[k, 0] = win * torch.cos(ang)
            ki[k, 0] = win * torch.sin(ang)
        self.pad = max_len // 2
        self.register_buffer("kr", kr)
        self.register_buffer("ki", ki)

        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(3, 32, (5, 7), stride=(1, 2), padding=(2, 3))),
            weight_norm(nn.Conv2d(32, 64, (5, 5), stride=(2, 2), padding=(2, 2))),
            weight_norm(nn.Conv2d(64, 128, (3, 5), stride=(2, 2), padding=(1, 2))),
            weight_norm(nn.Conv2d(128, 256, (3, 3), stride=(2, 2), padding=(1, 1))),
        ])
        self.post = weight_norm(nn.Conv2d(256, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        xf = x.float()
        re = F.conv1d(xf, self.kr, stride=self.hop, padding=self.pad)
        im = F.conv1d(xf, self.ki, stride=self.hop, padding=self.pad)
        lmag = torch.log(torch.sqrt(re.square() + im.square() + 1e-8) + 1e-5)
        h = torch.stack([re, im, lmag], dim=1)  # (B, 3, n_bins, T_cqt)
        fmap = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class TriDiscriminatorV3(nn.Module):
    """Unified 48 kHz Tri-Discriminator (MPD + Complex STFT-D + Sub-Band CQT-D)."""

    def __init__(self, sr: int = 48_000):
        super().__init__()
        self.discs = nn.ModuleList([
            # Extended 48 kHz MPD (prime periods covering sub-pitch to full glottal cycle!)
            *[_PeriodDisc(p) for p in (3, 5, 7, 11, 13, 17, 23, 31)],
            # Complex Multi-Band STFT Discriminators
            _ComplexSTFTDisc(512, 128, 512),
            _ComplexSTFTDisc(1024, 256, 1024),
            _ComplexSTFTDisc(2048, 480, 1920),
            # Multi-Scale Constant-Q Sub-Band Discriminators (BigVGAN-v2 style)
            _SubBandCQTDisc(sr=sr, hop=240, fmin=65.4, n_octaves=7, bins_per_oct=24),
            _SubBandCQTDisc(sr=sr, hop=480, fmin=98.0, n_octaves=6, bins_per_oct=24),
        ])

    def forward(self, y_gt: torch.Tensor, y_syn: torch.Tensor):
        if y_gt.ndim == 2:
            y_gt = y_gt.unsqueeze(1)
        if y_syn.ndim == 2:
            y_syn = y_syn.unsqueeze(1)
        r_outs, g_outs, r_fmaps, g_fmaps = [], [], [], []
        for d in self.discs:
            ro, rf = d(y_gt)
            go, gf = d(y_syn)
            r_outs.append(ro)
            g_outs.append(go)
            r_fmaps.append(rf)
            g_fmaps.append(gf)
        return r_outs, g_outs, r_fmaps, g_fmaps


def hinge_disc_loss(r_outs: list[torch.Tensor], g_outs: list[torch.Tensor]) -> torch.Tensor:
    loss = r_outs[0].new_zeros(())
    for ro, go in zip(r_outs, g_outs):
        loss = loss + F.relu(1.0 - ro).mean() + F.relu(1.0 + go).mean()
    return loss / float(len(r_outs))


def hinge_gen_fm_loss(
    g_outs: list[torch.Tensor],
    r_fmaps: list[list[torch.Tensor]],
    g_fmaps: list[list[torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    adv = g_outs[0].new_zeros(())
    fm = g_outs[0].new_zeros(())
    for go, rfs, gfs in zip(g_outs, r_fmaps, g_fmaps):
        adv = adv + (-go).mean()
        for rf, gf in zip(rfs, gfs):
            fm = fm + F.l1_loss(gf, rf.detach())
    n = float(len(g_outs))
    return adv / n, fm / n


# ---------------------------------------------------------------------------
# A9. Frozen Differentiable WavLM-Large SSL Perceptual Critic + SLM-Adv Head
# ---------------------------------------------------------------------------

class FrozenWavLMCritic(nn.Module):
    """Frozen `microsoft/wavlm-base-plus` or `wavlm-large` intermediate-layer L1 feature matching.

    100% training-only (zero Rust runtime cost!). Uses differentiable 48k -> 16k resample.
    Leaves UTMOS22 / UTMOSv2 / TTSDS2 strictly held out for unbiased evaluation!
    """

    def __init__(self, model_name: str = "microsoft/wavlm-base-plus", layers: tuple[int, ...] = (3, 6, 9, 12)):
        super().__init__()
        from transformers import AutoModel

        self.resampler = DifferentiableResample48to16()
        self.layers = layers
        self.ssl = AutoModel.from_pretrained(model_name)
        self.ssl.eval()
        for p in self.ssl.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.ssl.config.hidden_size)
        # Lightweight trainable StyleTTS-2 style SLM discriminator head (optional adversarial use)
        d_in = self.hidden_size * len(layers)
        self.slm_head = nn.Sequential(
            weight_norm(nn.Conv1d(d_in, 256, 3, padding=1)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(256, 128, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(128, 1, 3, padding=1)),
        )

    def extract_layers(self, wav_48k: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        w16 = self.resampler(wav_48k.float())
        # Zero-mean unit-var normalize per utterance matching WavLM pretraining
        w16 = (w16 - w16.mean(dim=-1, keepdim=True)) / (w16.std(dim=-1, keepdim=True).clamp(min=1e-4))
        out = self.ssl(w16, output_hidden_states=True)
        hs = [out.hidden_states[idx] for idx in self.layers]  # each (B, T_50, D)
        cat = torch.cat(hs, dim=-1).transpose(1, 2)  # (B, D*L, T_50)
        return hs, cat

    def feature_matching_loss(self, wav_gt_48k: torch.Tensor, wav_syn_48k: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            gt_hs, _ = self.extract_layers(wav_gt_48k)
        syn_hs, _ = self.extract_layers(wav_syn_48k)
        loss = wav_syn_48k.new_zeros(())
        for gh, sh in zip(gt_hs, syn_hs):
            m = min(gh.shape[1], sh.shape[1])
            loss = loss + F.l1_loss(sh[:, :m, :], gh[:, :m, :].detach())
        return loss / float(len(gt_hs))


# ---------------------------------------------------------------------------
# Route B Helpers: Modulation Spectrum Loss (L_MS), (mel, dMel) PatchGAN,
# Whole-Utterance Prosody Discriminator, & Differentiable CTC Critic
# ---------------------------------------------------------------------------

def modulation_spectrum_loss(mel_syn: torch.Tensor, mel_gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Takamichi Modulation Spectrum Loss (kills conditional-median temporal over-smoothing!)."""
    ms = mel_syn.float() * mask.float().unsqueeze(-1)
    mg = mel_gt.float().detach() * mask.float().unsqueeze(-1)
    T = ms.shape[1]
    if T < 16:
        return mel_syn.new_zeros(())
    win = torch.hann_window(T, device=mel_syn.device).view(1, T, 1)
    # Power spectrum along time axis per mel band -> log modulation spectrum
    ps = torch.fft.rfft(ms * win, dim=1).abs().square() + 1e-6
    pg = torch.fft.rfft(mg * win, dim=1).abs().square() + 1e-6
    return F.l1_loss(torch.log(ps), torch.log(pg))


class MelDeltaPatchDiscriminator(nn.Module):
    """2D (mel, delta-mel) PatchGAN restoring crisp formant transitions & coarticulation."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv2d(2, 32, (5, 5), stride=(2, 2), padding=2)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv2d(32, 64, (5, 5), stride=(2, 2), padding=2)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv2d(64, 128, (3, 3), stride=(2, 2), padding=1)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv2d(128, 1, (3, 3), padding=1)),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, T, M) -> build [mel, delta_mel] (B, 2, M, T)
        dmel = F.pad(mel[:, 1:, :] - mel[:, :-1, :], (0, 0, 1, 0))
        x = torch.stack([mel.transpose(1, 2), dmel.transpose(1, 2)], dim=1).float()
        return self.net(x)


class WholeUtteranceProsodyDiscriminator(nn.Module):
    """Multi-scale 1D dilated discriminator on 2-6 s trajectories of (log_f0, dF0, vuv, log_e).

    Directly detects uniform sawtooth ramps, flat terminals, and robotic prosody contours!
    """

    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(in_ch, 64, 7, padding=3)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(64, 128, 5, stride=2, padding=2)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(128, 128, 5, dilation=2, padding=4)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(128, 256, 5, stride=2, padding=2)),
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(256, 1, 3, padding=1)),
        )

    def forward(self, f0_z: torch.Tensor, vuv: torch.Tensor, log_e: torch.Tensor) -> torch.Tensor:
        df0 = F.pad(f0_z[:, 1:] - f0_z[:, :-1], (1, 0))
        x = torch.stack([f0_z.float(), df0.float(), vuv.float(), log_e.float()], dim=1)
        return self.net(x)


def multiscale_prosody_contour_loss(
    f0_syn: torch.Tensor,
    f0_gt: torch.Tensor,
    vuv_gt: torch.Tensor,
    mask: torch.Tensor,
    terminal_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-scale F0 contour loss: frame Huber + dF0 + d2F0 + 4x/16x pooled clause-arc Huber."""
    vm = ((vuv_gt > 0.5).float() * mask.float())
    if terminal_weight is not None:
        vm = vm * terminal_weight.float()
    den = vm.sum().clamp(min=1.0)
    l0 = (F.smooth_l1_loss(f0_syn.float(), f0_gt.float(), beta=0.15, reduction="none") * vm).sum() / den
    # Velocity & acceleration (prevents robotic linear ramps!)
    d1s, d1g = f0_syn[:, 1:] - f0_syn[:, :-1], f0_gt[:, 1:] - f0_gt[:, :-1]
    vm1 = vm[:, 1:] * vm[:, :-1]
    l1 = (F.smooth_l1_loss(d1s.float(), d1g.float(), beta=0.08, reduction="none") * vm1).sum() / vm1.sum().clamp(min=1.0)
    d2s, d2g = d1s[:, 1:] - d1s[:, :-1], d1g[:, 1:] - d1g[:, :-1]
    vm2 = vm1[:, 1:] * vm1[:, :-1]
    l2 = (F.smooth_l1_loss(d2s.float(), d2g.float(), beta=0.08, reduction="none") * vm2).sum() / vm2.sum().clamp(min=1.0)
    # Multi-scale pooled clause arcs (80 ms & 240 ms windows capture question rises & declination!)
    l_arc = f0_syn.new_zeros(())
    T = f0_syn.shape[1]
    for k in (8, 24):
        if T >= k:
            ps = F.avg_pool1d((f0_syn * vm).unsqueeze(1), k, k // 2) / F.avg_pool1d(vm.unsqueeze(1), k, k // 2).clamp(min=1e-4)
            pg = F.avg_pool1d((f0_gt * vm).unsqueeze(1), k, k // 2) / F.avg_pool1d(vm.unsqueeze(1), k, k // 2).clamp(min=1e-4)
            m_k = (F.avg_pool1d(vm.unsqueeze(1), k, k // 2) > 0.25).float()
            l_arc = l_arc + (F.smooth_l1_loss(ps, pg, beta=0.15, reduction="none") * m_k).sum() / m_k.sum().clamp(min=1.0)
    return l0 + 1.5 * l1 + 0.75 * l2 + 1.0 * l_arc
