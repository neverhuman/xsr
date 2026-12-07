"""Differentiable Holistic Authentic Human Speech Loss (`HolisticHumanSpeechLoss`).

Training-only, GPU-vectorized PyTorch multi-objective loss directly optimizing every
physical & perceptual dimension of authentic studio human speech (zero Rust runtime cost):

  1. MultiBandHarmonicCoherenceLoss  -- Pitch-lag autocorrelation & continuous cos^2/sin^2
                                        Harmonic-to-Interharmonic Ratio (HIR) across
                                        0-1, 1-2, 2-3, 3-4, 4-6 kHz.
  2. HFPitchSyncEnvelopeLoss         -- Analytic Hilbert envelope pitch-synchrony in 4-8 kHz.
  3. HopBuzzSuppressionLoss          -- 2-6 kHz modulation-spectrum notch killing 100/200/300 Hz
                                        frame-rate buzz (guarding real F0).
  4. TransientOnsetSharpnessLoss     -- 0.5 ms-hop 1.5-8 kHz burst onset slope + 128-pt STFT
                                        crispness for sharp human plosives (/p,t,k,b,d,g/).
  5. SpectralTiltAndAirLoss          -- Voiced H1-A3 / H1-H2 vocal warmth lock + active-speech
                                        8-12 kHz & 12-20 kHz 48 kHz studio air balance.
  6. PauseFloorHygieneLoss           -- Quiet-frame residual noise suppression.
  7. CoarticulationDynamicsLoss      -- Active-frame delta-mel & delta2-mel trajectory crispness.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fft_bandpass(x: torch.Tensor, sr: int, bands: list[tuple[float, float]]) -> torch.Tensor:
    """Zero-phase raised-cosine FFT bandpass filter -> shape (K, B, S)."""
    B, S = x.shape
    X = torch.fft.rfft(x.float(), dim=-1)  # (B, F)
    freqs = torch.fft.rfftfreq(S, d=1.0 / sr, device=x.device)  # (F,)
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
        mask = (up * dn).unsqueeze(0)  # (1, F)
        outs.append(torch.fft.irfft(X * mask, n=S, dim=-1))
    return torch.stack(outs, dim=0)  # (K, B, S)


def _analytic_hilbert_env(x: torch.Tensor) -> torch.Tensor:
    """Differentiable analytic Hilbert envelope along last axis."""
    S = x.shape[-1]
    X = torch.fft.fft(x.float(), dim=-1)
    h = torch.zeros(S, device=x.device, dtype=torch.float32)
    if S % 2 == 0:
        h[0] = 1.0
        h[S // 2] = 1.0
        h[1 : S // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (S + 1) // 2] = 2.0
    z = torch.fft.ifft(X * h, dim=-1)
    return torch.sqrt(z.real.square() + z.imag.square() + 1e-10)


def _pitch_lag_corr(frames: torch.Tensor, lag_samples: torch.Tensor, corr_len: int) -> torch.Tensor:
    """Vectorized fractional-lag normalized autocorrelation on framed waveforms.

    Args:
        frames: (..., T, W) framed signals (W >= max_lag + corr_len + 2).
        lag_samples: (B, T) fractional lag in samples.
        corr_len: correlation inner-product length L.
    Returns:
        r: (..., T) cosine correlation at pitch lag.
    """
    W = frames.shape[-1]
    max_lag = W - corr_len - 2
    lag = lag_samples.clamp(min=24.0, max=float(max_lag))
    lag0 = lag.floor().long()  # (B, T)
    frac = (lag - lag0.float()).unsqueeze(-1)  # (B, T, 1)

    idx_base = torch.arange(corr_len, device=frames.device, dtype=torch.long)  # (L,)
    idx0 = lag0.unsqueeze(-1) + idx_base  # (B, T, L)
    idx1 = idx0 + 1

    # Broadcast gather indices to match leading dims of frames
    lead = frames.ndim - 3
    for _ in range(lead):
        idx0 = idx0.unsqueeze(0)
        idx1 = idx1.unsqueeze(0)
        frac = frac.unsqueeze(0)
    expand_shape = list(frames.shape[:-1]) + [corr_len]
    idx0 = idx0.expand(expand_shape)
    idx1 = idx1.expand(expand_shape)

    a = frames[..., :corr_len]
    b0 = torch.gather(frames, dim=-1, index=idx0)
    b1 = torch.gather(frames, dim=-1, index=idx1)
    b = b0 + frac * (b1 - b0)

    num = (a * b).sum(dim=-1)
    den = torch.sqrt(a.square().sum(dim=-1) * b.square().sum(dim=-1) + 1e-10)
    return (num / den).clamp(-1.0, 1.0)


class HolisticHumanSpeechLoss(nn.Module):
    """Unified differentiable multi-objective authentic human speech loss."""

    BANDS: list[tuple[float, float]] = [
        (80.0, 1000.0),
        (1000.0, 2000.0),
        (2000.0, 3000.0),
        (3000.0, 4000.0),
        (4000.0, 6000.0),
    ]
    # Extra emphasis on 1-3 kHz where neural vocoders most commonly lose harmonic lock!
    BAND_WEIGHTS: tuple[float, ...] = (0.8, 2.5, 2.2, 1.5, 1.0)

    def __init__(self, sr: int = 48_000, hop_samples: int = 480) -> None:
        super().__init__()
        self.sr = sr
        self.hop = hop_samples
        self.win_harm = int(round(0.030 * sr))  # 1440 samples (30 ms)
        self.corr_len = int(round(0.015 * sr))  # 720 samples (15 ms)
        self.nfft_harm = 4096 if sr >= 32_000 else 2048
        self.register_buffer("hann_harm", torch.hann_window(self.win_harm, periodic=True))
        self.register_buffer("hann_short", torch.hann_window(128, periodic=True))
        self.register_buffer("freqs_harm", torch.fft.rfftfreq(self.nfft_harm, d=1.0 / sr))
        self.register_buffer("band_weights", torch.tensor(self.BAND_WEIGHTS, dtype=torch.float32))

    def forward(
        self,
        wav_gt: torch.Tensor,
        wav_syn: torch.Tensor,
        log_f0_crop: torch.Tensor,
        vuv_crop: torch.Tensor,
        mel_post_norm: torch.Tensor | None = None,
        mel_tgt_norm: torch.Tensor | None = None,
        mel_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute all differentiable holistic human speech sub-losses in FP32."""
        with torch.autocast(device_type=wav_syn.device.type, enabled=False):
            yg = wav_gt.float().detach()
            ys = wav_syn.float()
            B, S = ys.shape
            device = ys.device

            # Align frame grid to 10 ms hop matching log_f0_crop / vuv_crop
            T_avail = max(0, 1 + (S - self.win_harm) // self.hop)
            T = min(T_avail, log_f0_crop.shape[1])
            f0 = torch.exp(log_f0_crop[:, :T].float().clamp(min=math.log(65.0), max=math.log(550.0)))
            vuv = (vuv_crop[:, :T].float() > 0.5).float()

            # Require strong GT voiced frame energy (skip edges)
            yg_frames = yg.unfold(1, self.win_harm, self.hop)[:, :T, :]  # (B, T, W)
            ys_frames = ys.unfold(1, self.win_harm, self.hop)[:, :T, :]
            gt_rms = torch.sqrt(yg_frames.square().mean(dim=-1) + 1e-10)  # (B, T)
            clip_ref = gt_rms.amax(dim=1, keepdim=True).clamp(min=1e-4)
            active = (gt_rms >= 0.12 * clip_ref).float()
            voiced_m = vuv * active  # (B, T)
            v_denom = voiced_m.sum().clamp(min=1.0)
            a_denom = active.sum().clamp(min=1.0)

            lag = float(self.sr) / f0  # (B, T)

            # ------------------------------------------------------------------
            # 1. Multi-Band Pitch-Lag Periodicity + Continuous cos^2/sin^2 HIR
            # ------------------------------------------------------------------
            bp_gt = _fft_bandpass(yg, self.sr, self.BANDS)  # (5, B, S)
            bp_syn = _fft_bandpass(ys, self.sr, self.BANDS)
            # Frame all 5 bands in one unfold: (5, B, T, W)
            bp_gt_f = bp_gt.unfold(2, self.win_harm, self.hop)[:, :, :T, :]
            bp_syn_f = bp_syn.unfold(2, self.win_harm, self.hop)[:, :, :T, :]
            r_gt = _pitch_lag_corr(bp_gt_f, lag, self.corr_len).detach()  # (5, B, T)
            r_syn = _pitch_lag_corr(bp_syn_f, lag, self.corr_len)

            # Shortfall-heavy periodicity loss so syn harmonics lock tightly to GT
            per_diff = F.relu(r_gt - r_syn).square() + 0.25 * (r_gt - r_syn).abs()
            per_band = (per_diff * voiced_m.unsqueeze(0)).sum(dim=(1, 2)) / v_denom  # (5,)
            l_per = (per_band * self.band_weights).sum() / self.band_weights.sum()

            # Continuous harmonic-comb HIR (cos^2 peaks at k*f0, sin^2 peaks at (k+0.5)*f0)
            win = self.hann_harm.view(1, 1, -1)
            P_gt = torch.fft.rfft(yg_frames * win, n=self.nfft_harm, dim=-1).abs().square()  # (B, T, F)
            P_syn = torch.fft.rfft(ys_frames * win, n=self.nfft_harm, dim=-1).abs().square()
            phase_comb = math.pi * self.freqs_harm.view(1, 1, -1) / f0.unsqueeze(-1)  # (B, T, F)
            m_harm = torch.cos(phase_comb).square()
            m_inter = torch.sin(phase_comb).square()

            hir_losses = []
            for bi, (lo, hi) in enumerate(self.BANDS):
                bm = ((self.freqs_harm >= lo) & (self.freqs_harm <= hi)).float().view(1, 1, -1)
                h_gt = torch.log(((P_gt * m_harm * bm).sum(dim=-1) + 1e-8) / ((P_gt * m_inter * bm).sum(dim=-1) + 1e-8))
                h_syn = torch.log(((P_syn * m_harm * bm).sum(dim=-1) + 1e-8) / ((P_syn * m_inter * bm).sum(dim=-1) + 1e-8))
                # Soft shortfall + tracking in log-ratio (1 nat = 4.34 dB)
                diff_h = F.relu(h_gt.detach() - h_syn).square() + 0.20 * (h_gt.detach() - h_syn).abs()
                hir_losses.append((diff_h * voiced_m).sum() / v_denom)
            hir_vec = torch.stack(hir_losses)
            l_hir = (hir_vec * self.band_weights).sum() / self.band_weights.sum()

            # ------------------------------------------------------------------
            # 2. 4-8 kHz Pitch-Synchronous Hilbert Envelope Modulation (F5)
            # ------------------------------------------------------------------
            hf_gt = _fft_bandpass(yg, self.sr, [(4000.0, 8000.0)])[0]
            hf_syn = _fft_bandpass(ys, self.sr, [(4000.0, 8000.0)])[0]
            eh_gt = _analytic_hilbert_env(hf_gt).unfold(1, self.win_harm, self.hop)[:, :T, :]
            eh_syn = _analytic_hilbert_env(hf_syn).unfold(1, self.win_harm, self.hop)[:, :T, :]
            eh_gt = eh_gt - eh_gt.mean(dim=-1, keepdim=True)
            eh_syn = eh_syn - eh_syn.mean(dim=-1, keepdim=True)
            sync_gt = _pitch_lag_corr(eh_gt, lag, self.corr_len).detach()
            sync_syn = _pitch_lag_corr(eh_syn, lag, self.corr_len)
            l_hf_sync = ((F.relu(sync_gt - sync_syn).square() + 0.25 * (sync_gt - sync_syn).abs()) * voiced_m).sum() / v_denom

            # ------------------------------------------------------------------
            # 3. 100 / 200 / 300 Hz Hop-Rate Modulation Buzz Suppression (F5)
            # ------------------------------------------------------------------
            hb_gt = _fft_bandpass(yg, self.sr, [(2000.0, 6000.0)])[0]
            hb_syn = _fft_bandpass(ys, self.sr, [(2000.0, 6000.0)])[0]
            env_hb_gt = _analytic_hilbert_env(hb_gt)
            env_hb_syn = _analytic_hilbert_env(hb_syn)
            dec = max(1, self.sr // 2000)  # 24 at 48 kHz -> 2000 Hz envelope rate
            e_gt_ds = F.avg_pool1d(env_hb_gt.unsqueeze(1), dec, dec).squeeze(1)
            e_syn_ds = F.avg_pool1d(env_hb_syn.unsqueeze(1), dec, dec).squeeze(1)
            e_gt_ds = e_gt_ds - e_gt_ds.mean(dim=-1, keepdim=True)
            e_syn_ds = e_syn_ds - e_syn_ds.mean(dim=-1, keepdim=True)
            n_mod = e_syn_ds.shape[-1]
            win_m = torch.hann_window(n_mod, device=device).unsqueeze(0)
            pm_gt = torch.fft.rfft(e_gt_ds * win_m, dim=-1).abs().square() + 1e-10
            pm_syn = torch.fft.rfft(e_syn_ds * win_m, dim=-1).abs().square() + 1e-10
            f_mod = torch.fft.rfftfreq(n_mod, d=float(dec) / float(self.sr), device=device)

            # Mean voiced F0 per clip to avoid penalizing genuine F0 harmonics
            clip_f0 = (f0 * voiced_m).sum(dim=1) / voiced_m.sum(dim=1).clamp(min=1.0)  # (B,)
            l_hop = ys.new_zeros(())
            for hz_t in (100.0, 200.0, 300.0):
                pk_m = (f_mod >= hz_t - 4.0) & (f_mod <= hz_t + 4.0)
                bg_m = ((f_mod >= hz_t - 22.0) & (f_mod <= hz_t - 6.0)) | (
                    (f_mod >= hz_t + 6.0) & (f_mod <= hz_t + 22.0)
                )
                if pk_m.any() and bg_m.any():
                    prom_gt = torch.log(pm_gt[:, pk_m].amax(dim=-1) / (pm_gt[:, bg_m].mean(dim=-1) + 1e-10)).detach()
                    prom_syn = torch.log(pm_syn[:, pk_m].amax(dim=-1) / (pm_syn[:, bg_m].mean(dim=-1) + 1e-10))
                    # Only guard if clip F0 isn't sitting directly on hz_t (±18 Hz)
                    not_f0 = ((clip_f0 - hz_t).abs() > 18.0).float()
                    # Margin 0.08 nat (~0.35 dB)
                    l_hop = l_hop + (F.relu(prom_syn - prom_gt - 0.08).square() * not_f0).mean()
            l_hop = l_hop / 3.0

            # ------------------------------------------------------------------
            # 4. Plosive Transient Onset Sharpness (0.5 ms hop + 128-pt STFT)
            # ------------------------------------------------------------------
            pl_gt = _fft_bandpass(yg, self.sr, [(1500.0, 8000.0)])[0]
            pl_syn = _fft_bandpass(ys, self.sr, [(1500.0, 8000.0)])[0]
            k_pl = max(8, int(round(0.002 * self.sr)))  # 2 ms RMS window
            h_pl = max(4, int(round(0.0005 * self.sr)))  # 0.5 ms hop
            env_pl_gt = torch.log(F.avg_pool1d(pl_gt.square().unsqueeze(1), k_pl, h_pl).squeeze(1) + 1e-7)
            env_pl_syn = torch.log(F.avg_pool1d(pl_syn.square().unsqueeze(1), k_pl, h_pl).squeeze(1) + 1e-7)
            d_gt = F.relu(env_pl_gt[:, 1:] - env_pl_gt[:, :-1]).detach()
            d_syn = F.relu(env_pl_syn[:, 1:] - env_pl_syn[:, :-1])
            onset_m = (d_gt > 0.35).float()
            l_onset = (F.relu(d_gt - d_syn).square() * onset_m).sum() / onset_m.sum().clamp(min=1.0)
            # Ultra-short 128-pt (2.67 ms win, 0.67 ms hop) STFT magnitude match for burst crispness
            st_gt = torch.stft(yg, 128, 32, 128, window=self.hann_short, return_complex=True).abs()
            st_syn = torch.stft(ys, 128, 32, 128, window=self.hann_short, return_complex=True).abs()
            l_stft_short = F.l1_loss(torch.log(st_syn + 1e-5), torch.log(st_gt.detach() + 1e-5))
            l_transient = l_onset + 0.5 * l_stft_short

            # ------------------------------------------------------------------
            # 5. Spectral Tilt (H1-A3, H1-H2) & 48 kHz Studio Air (8-20 kHz)
            # ------------------------------------------------------------------
            fr = self.freqs_harm.view(1, 1, -1)
            f0_u = f0.unsqueeze(-1)
            m_h1 = ((fr >= 0.80 * f0_u) & (fr <= 1.25 * f0_u)).float()
            m_h2 = ((fr >= 1.75 * f0_u) & (fr <= 2.25 * f0_u)).float()
            m_a3 = ((fr >= 2200.0) & (fr <= 3400.0)).float()
            m_air1 = ((fr >= 8000.0) & (fr <= 12000.0)).float()
            m_air2 = ((fr >= 12000.0) & (fr <= 20000.0)).float()

            def _band_log(P: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                return torch.log((P * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0) + 1e-10)

            h1a3_gt = (_band_log(P_gt, m_h1) - _band_log(P_gt, m_a3)).detach()
            h1a3_syn = _band_log(P_syn, m_h1) - _band_log(P_syn, m_a3)
            h1h2_gt = (_band_log(P_gt, m_h1) - _band_log(P_gt, m_h2)).detach()
            h1h2_syn = _band_log(P_syn, m_h1) - _band_log(P_syn, m_h2)
            l_tilt = (
                ((h1a3_syn - h1a3_gt).abs() * voiced_m).sum() / v_denom
                + 0.5 * ((h1h2_syn - h1h2_gt).abs() * voiced_m).sum() / v_denom
            )
            l_air = (
                ((_band_log(P_syn, m_air1) - _band_log(P_gt, m_air1).detach()).abs() * active).sum() / a_denom
                + ((_band_log(P_syn, m_air2) - _band_log(P_gt, m_air2).detach()).abs() * active).sum() / a_denom
            )
            l_tilt_air = l_tilt + 0.5 * l_air

            # ------------------------------------------------------------------
            # 6. Pause-Floor Silence Hygiene (Quiet frames stay <= GT floor)
            # ------------------------------------------------------------------
            quiet_m = (gt_rms < 0.004).float()  # ~ -48 dBFS
            if quiet_m.sum() > 0:
                syn_rms = torch.sqrt(ys_frames.square().mean(dim=-1) + 1e-10)
                l_pause = (F.relu(torch.log(syn_rms) - torch.log(gt_rms.detach() + 1e-10)).square() * quiet_m).sum() / quiet_m.sum().clamp(min=1.0)
            else:
                l_pause = ys.new_zeros(())

            # ------------------------------------------------------------------
            # 7. Coarticulation Trajectory Dynamics (delta-mel & delta2-mel)
            # ------------------------------------------------------------------
            l_coart = ys.new_zeros(())
            if mel_post_norm is not None and mel_tgt_norm is not None and mel_mask is not None:
                mp = mel_post_norm.float()
                mt = mel_tgt_norm.float().detach()
                mm = mel_mask.float()
                if mp.shape[1] >= 4:
                    m1 = mm[:, 1:] * mm[:, :-1]
                    m2 = mm[:, 2:] * mm[:, 1:-1] * mm[:, :-2]
                    d1_p, d1_t = mp[:, 1:] - mp[:, :-1], mt[:, 1:] - mt[:, :-1]
                    d2_p, d2_t = d1_p[:, 1:] - d1_p[:, :-1], d1_t[:, 1:] - d1_t[:, :-1]
                    l_d1 = ((d1_p - d1_t).abs() * m1.unsqueeze(-1)).sum() / (m1.sum().clamp(min=1.0) * mp.shape[-1])
                    l_d2 = ((d2_p - d2_t).abs() * m2.unsqueeze(-1)).sum() / (m2.sum().clamp(min=1.0) * mp.shape[-1])
                    l_coart = l_d1 + 0.5 * l_d2

            # Calibrated holistic sum (scaled cleanly alongside E2E Mel/STFT/GAN losses)
            total = (
                12.0 * l_per
                + 4.0 * l_hir
                + 6.0 * l_hf_sync
                + 4.0 * l_hop
                + 3.0 * l_transient
                + 2.0 * l_tilt_air
                + 2.0 * l_pause
                + 1.5 * l_coart
            )
            stats = {
                "l_hol": round(float(total.item()), 4),
                "l_per": round(float(l_per.item()), 4),
                "l_hir": round(float(l_hir.item()), 4),
                "l_hf_sync": round(float(l_hf_sync.item()), 4),
                "l_hop": round(float(l_hop.item()), 4),
                "l_trans": round(float(l_transient.item()), 4),
                "l_tilt": round(float(l_tilt_air.item()), 4),
                "l_pause": round(float(l_pause.item()), 4),
                "l_coart": round(float(l_coart.item()), 4),
            }
            return total, stats
