"""LivingVoiceLoss v4 (LVL-v4) — The Differentiable Living Human Voice Objective.

100% Training-Only (ZERO Rust Runtime FLOPs / ZERO Inference Bytes), GPU-vectorized FP32,
unit-safe, two-sided, dynamically balanced across 4 computation anchors:

  L_LVL_v4 = sum_{a in {y_tf, y_fr, m_fr, p_fr}} Balance_a({(L_k, s_k)})
           + sum_j lambda_j * (c_j - eps_j)
           + L_CFM + L_shortcut_consistency

7 Differentiable Weighted Pillars (Every Needle in the Haystack):
  P1. Psychoacoustic 96-ERB Stevens' Specific Loudness (asym 2.2x buzz vs 1.0x dip),
      Liftered Cepstral Formant Envelope (q in [1..36]), & Voiced/Unvoiced Spectral Tilt
  P2. Singularity-Free Complex-Unit IF, Harmonic-Indexed tau-Invariant GCI Phase Curvature R,
      Differentiable Voiced Skew/Kurtosis/Soft-Crest CF_8, & Differentiable CPP
  P3. Sub-Band Voiced HNR (4 bands, 2x 1-4 kHz), FM-Robust 20ms Periodicity & Two-Sided uv_leak,
      5-Band HF Hilbert Pitch-Synchrony (2-20 kHz), Multi-Band 1ms Plosive Onset & Pre-Echo,
      L_6 Slew-Rate Control, & Pause Sample-Grid Coherence (P={240,480,960,1920})
  P4. TriDiscriminatorV4 (w/ dedicated 8-24 kHz HF Complex STFT-D) + Frozen WavLM Critic + SSL Frechet
  P5. 3-Scale Conditional Prosody Critics (0.43s, 5s, 24s Transformer), Variance-Whitened
      PackProsodyFlow Weights ([3.0, 1.5, 1.2, 0.35, 0.6]), ClausePlan Consistency, & Pause Hierarchy
  P6. 3-Scale Mel-Delta PatchGAN + Banded Windowed Modulation Spectrum (2.5x on 3.5-7.5 Hz)
  P7. Differentiable 48->16k JSR-CTC Pronunciation & Speech-LPIPS Critic + 4x 25 Hz Pack-Seam Loss
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from .audio_profile import V2_48K
from .features import LOG_FLOOR, mel_filterbank
from .super_authentic_loss import (
    DifferentiableResample48to16,
    FrozenWavLMCritic,
    TriDiscriminatorV3,
    _analytic_hilbert_env,
    _fft_bandpass,
    _pitch_lag_corr,
    assert_f0_hz_contract,
)


# ---------------------------------------------------------------------------
# Core Balancing, Dual-Ascent Physics, Dead-Zone dHND & Salience Controller
# ---------------------------------------------------------------------------

class AnchorGradientBalancer(nn.Module):
    """EnCodec-style EMA gradient-norm equalizer at a single computation anchor tensor.

    Guarantees each term `k` receives its exact target gradient share `s_k` regardless of
    raw loss scale (eliminating v3's 45x Mel L1 drowning out phase/HNR/crest/air!).
    """

    def __init__(self, shares: dict[str, float], ema_decay: float = 0.99, refresh_every: int = 16):
        super().__init__()
        self.base_shares = dict(shares)
        self.shares = dict(shares)
        self.ema_decay = float(ema_decay)
        self.refresh_every = max(1, int(refresh_every))
        self.ema_norms: dict[str, float] = {}
        self.step_count = 0

    def set_shares(self, new_shares: dict[str, float]) -> None:
        for k, v in new_shares.items():
            if k in self.shares:
                self.shares[k] = float(v)

    def combine(
        self,
        losses: dict[str, torch.Tensor],
        anchor: torch.Tensor | None = None,
        total_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return balanced total loss + per-term effective weights."""
        active = {k: v for k, v in losses.items() if k in self.shares and v.requires_grad}
        if not active:
            zero = next(iter(losses.values())).new_zeros(()) if losses else torch.tensor(0.0)
            return zero, {}

        do_measure = (
            anchor is not None
            and anchor.requires_grad
            and (self.step_count % self.refresh_every == 0 or len(self.ema_norms) < len(active))
        )
        if do_measure:
            for k, lk in active.items():
                try:
                    g = torch.autograd.grad(lk, anchor, retain_graph=True, allow_unused=True)[0]
                    gn = float(g.detach().float().norm().item()) if g is not None else 0.0
                except RuntimeError:
                    gn = 0.0
                if not math.isfinite(gn) or gn < 1e-8:
                    continue
                if k not in self.ema_norms:
                    self.ema_norms[k] = gn
                else:
                    self.ema_norms[k] = self.ema_decay * self.ema_norms[k] + (1.0 - self.ema_decay) * gn
        self.step_count += 1

        # Normalize relative to geometric-mean EMA norm so 1 vs 1e4 scales equalize symmetrically!
        valid_norms = [self.ema_norms[k] for k in active if k in self.ema_norms and self.ema_norms[k] > 1e-8]
        if valid_norms:
            ref_norm = math.exp(sum(math.log(v) for v in valid_norms) / len(valid_norms))
        else:
            ref_norm = 1.0

        share_sum = sum(self.shares[k] for k in active)
        eff_w: dict[str, float] = {}
        total = active[next(iter(active))].new_zeros(())
        for k, lk in active.items():
            target_s = self.shares[k] / max(share_sum, 1e-8)
            gn = self.ema_norms.get(k, ref_norm)
            w = float(total_scale) * target_s * (ref_norm / max(gn, 1e-8))
            w = max(1e-6, min(w, 1e5))
            eff_w[k] = w
            total = total + w * lk
        return total, eff_w


class DualAscentPhysicsConstraints(nn.Module):
    """Lagrangian dual-ascent penalty enforcing hard physical ceilings on unitless O(1) relative scale."""

    def __init__(self, ceilings: dict[str, float], lr: float = 0.02, max_lambda: float = 10.0):
        super().__init__()
        self.ceilings = dict(ceilings)
        self.lr = float(lr)
        self.max_lambda = float(max_lambda)
        self.lambdas: dict[str, float] = {k: 0.25 for k in ceilings}

    def forward(self, values: dict[str, torch.Tensor], update: bool = True) -> tuple[torch.Tensor, dict[str, float]]:
        total = None
        stats: dict[str, float] = {}
        for k, eps in self.ceilings.items():
            if k not in values:
                continue
            v = values[k]
            denom = max(float(eps), 1e-8)
            rel_excess = F.relu(v / denom - 1.0).clamp(max=10.0)
            lam = self.lambdas[k]
            term = lam * rel_excess
            total = term if total is None else (total + term)
            if update:
                rel_delta = max(-1.0, min(5.0, float(v.detach().item()) / denom - 1.0))
                self.lambdas[k] = max(0.0, min(self.max_lambda, lam + self.lr * rel_delta))
            stats[f"lam_{k}"] = self.lambdas[k]
        if total is None:
            total = torch.tensor(0.0)
        return total, stats


class SplitHalfDeadZoneDHND(nn.Module):
    """Differentiable Split-Half Dead-Zone Human-Normalised Distance with Minkowski p=3 pooling.

    Strictly ZERO gradient inside Jenny human-to-human variance (d <= 1.0), preventing
    over-cleaning (like v3's -26.8 dB unvoiced leak)!
    """

    def __init__(self, refbank_path: str | None = None, queue_size: int = 512, warmup_steps: int = 10_000):
        super().__init__()
        self.queue_size = queue_size
        self.warmup_steps = warmup_steps
        self.step = 0
        self.ref_q101: dict[str, torch.Tensor] = {}
        self.ref_sh: dict[str, float] = {}
        self.ref_mean: dict[str, float] = {}
        self.ref_std: dict[str, float] = {}
        self.queues: dict[str, torch.Tensor] = {}

        if refbank_path:
            from safetensors.torch import load_file
            st = load_file(refbank_path)
            for k, v in st.items():
                if k.startswith("q101."):
                    name = k[5:]
                    q = v.float()
                    self.ref_q101[name] = q
                    self.ref_mean[name] = float(q.mean().item())
                    self.ref_std[name] = max(float(q.std().item()), 1e-4)
                elif k.startswith("sh."):
                    self.ref_sh[k[3:]] = max(float(v.float().item()), 1e-5)

    def register_reference(self, name: str, q101: torch.Tensor, s_h: float) -> None:
        q = q101.detach().float()
        self.ref_q101[name] = q
        self.ref_sh[name] = max(float(s_h), 1e-5)
        self.ref_mean[name] = float(q.mean().item())
        self.ref_std[name] = max(float(q.std().item()), 1e-4)

    def forward(
        self,
        batch_stats: dict[str, torch.Tensor],
        weights: dict[str, float] | None = None,
        use_quantiles: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        self.step += 1
        use_q = (self.step > self.warmup_steps) if use_quantiles is None else use_quantiles
        psis: list[torch.Tensor] = []
        ws: list[float] = []
        diag: dict[str, float] = {}
        dev = None

        for name, vals in batch_stats.items():
            if name not in self.ref_q101:
                continue
            v = vals.float().reshape(-1)
            v = v[torch.isfinite(v)]
            if v.numel() == 0:
                continue
            dev = v.device
            s_h = self.ref_sh[name]
            q_ref = self.ref_q101[name].to(dev)

            # Combine current differentiable batch with detached FIFO history for smooth quantile estimate
            prev = self.queues.get(name)
            if prev is not None and prev.numel() > 0:
                pool = torch.cat([v, prev.to(dev)], dim=0)
            else:
                pool = v
            # Update FIFO queue with detached values
            with torch.no_grad():
                new_q = pool.detach()
                if new_q.numel() > self.queue_size:
                    new_q = new_q[: self.queue_size]
                self.queues[name] = new_q.cpu()

            if use_q and pool.numel() >= 8:
                # Differentiable 1D Wasserstein-1 distance via sorted quantile interpolation
                s_pool, _ = torch.sort(pool)
                idx = torch.linspace(0, s_pool.numel() - 1, 101, device=dev)
                lo = idx.floor().long()
                hi = (lo + 1).clamp(max=s_pool.numel() - 1)
                frac = idx - lo.float()
                q_cand = s_pool[lo] * (1.0 - frac) + s_pool[hi] * frac
                w1 = (q_cand - q_ref).abs().mean()
            else:
                # Smooth moment-matching warmup (well-behaved gradients from step 0!)
                mu_diff = (pool.mean() - self.ref_mean[name]).abs()
                sd_diff = (pool.std(unbiased=False) - self.ref_std[name]).abs() if pool.numel() >= 2 else pool.new_zeros(())
                w1 = mu_diff + 0.5 * sd_diff

            d_norm = w1 / s_h
            excess = F.relu(d_norm - 1.0)
            psi = F.huber_loss(excess, torch.zeros_like(excess), delta=2.0)
            psis.append(psi)
            ws.append(float(weights.get(name, 1.0)) if weights else 1.0)
            diag[f"dhnd_{name}"] = float(psi.detach().item())

        if not psis:
            z = torch.tensor(0.0, device=dev) if dev is not None else torch.tensor(0.0)
            return z, diag

        p_stack = torch.stack(psis)
        w_t = torch.tensor(ws, device=p_stack.device, dtype=torch.float32)
        w_t = w_t / w_t.sum().clamp(min=1e-8)
        # Worst-deficit Minkowski p=3 pooling: focuses gradient on lagging needles!
        loss = (w_t * (p_stack + 1e-8).pow(3.0)).sum().pow(1.0 / 3.0) - 1e-8
        loss = F.relu(loss)
        diag["dhnd_p3"] = float(loss.detach().item())
        return loss, diag


class DeficitSalienceController:
    """Updates outer pillar shares every ~2k steps from live validation HSI-v4 deficits."""

    def __init__(self, base_shares: dict[str, float], ema: float = 0.8):
        self.base = dict(base_shares)
        self.current = dict(base_shares)
        self.ema = float(ema)

    def update(self, deficits: dict[str, float]) -> dict[str, float]:
        for k, base_k in self.base.items():
            dk = max(0.0, float(deficits.get(k, 0.5)))
            target = base_k * ((0.25 + dk) ** 0.75)
            target = max(0.5 * base_k, min(2.5 * base_k, target))
            self.current[k] = self.ema * self.current[k] + (1.0 - self.ema) * target
        return dict(self.current)


# ---------------------------------------------------------------------------
# P1: Psychoacoustic 96-ERB Loudness, Liftered Formant Cepstrum & HF Tilt
# ---------------------------------------------------------------------------

def _hz_to_erb(f: torch.Tensor) -> torch.Tensor:
    return 21.4 * torch.log10(1.0 + 0.00437 * f)


def _erb_to_hz(e: torch.Tensor) -> torch.Tensor:
    return (10.0 ** (e / 21.4) - 1.0) / 0.00437


def build_hybrid_erb96_matrix(n_fft: int, sr: int = 48_000, fmin: float = 50.0, fmax: float = 23_500.0) -> tuple[torch.Tensor, torch.Tensor]:
    """96-band hybrid piecewise-ERB filterbank: 48 ERB (50..8k), 32 fine (8..16k), 16 air (16..23.5k)."""
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr)
    e0 = _hz_to_erb(torch.tensor(fmin))
    e1 = _hz_to_erb(torch.tensor(8000.0))
    c_lo = _erb_to_hz(torch.linspace(float(e0), float(e1), 49))[:-1]  # 48 bands
    c_mid = torch.linspace(8000.0, 16000.0, 33)[:-1]  # 32 fine sibilance bands (~250 Hz)
    c_hi = torch.linspace(16000.0, fmax, 17)[1:]  # 16 smooth air bands
    centers = torch.cat([c_lo, c_mid, c_hi], dim=0)  # [96]
    edges = torch.cat([torch.tensor([max(20.0, fmin - 20.0)]), centers, torch.tensor([min(sr * 0.5, fmax + 400.0)])])
    fb = torch.zeros(len(freqs), len(centers), dtype=torch.float32)
    for m in range(len(centers)):
        fl, fc, fr = edges[m], edges[m + 1], edges[m + 2]
        up = ((freqs - fl) / (fc - fl + 1e-6)).clamp(0.0, 1.0)
        dn = ((fr - freqs) / (fr - fc + 1e-6)).clamp(0.0, 1.0)
        w = torch.minimum(up, dn)
        s = w.sum()
        if s > 0:
            fb[:, m] = w / s
    return fb, centers


class PsychoacousticErbFormantLoss(nn.Module):
    """Pillar 1: 5-Scale Asymmetric Stevens' Specific Loudness + Liftered Cepstrum + V/UV Tilt."""

    SCALES: tuple[tuple[int, int, int], ...] = (
        (256, 64, 256),
        (512, 128, 512),
        (1024, 256, 1024),
        (2048, 480, 1920),
        (4096, 960, 3840),
    )

    def __init__(self, sr: int = 48_000):
        super().__init__()
        self.sr = sr
        for si, (nfft, _hop, wl) in enumerate(self.SCALES):
            fb, centers = build_hybrid_erb96_matrix(nfft, sr=sr)
            self.register_buffer(f"win_{si}", torch.hann_window(wl, periodic=True))
            self.register_buffer(f"fb_{si}", fb)  # [F, 96]

        # Auditory spreading matrix (+25 dB/ERB lower slope, -10 dB/ERB upper slope) & threshold in quiet
        _, centers = build_hybrid_erb96_matrix(2048, sr=sr)
        erb_c = _hz_to_erb(centers)  # [96]
        diff = erb_c[:, None] - erb_c[None, :]  # target - masker
        spread_db = torch.where(diff >= 0.0, -10.0 * diff, 25.0 * diff).clamp(min=-60.0)
        spread = 10.0 ** (spread_db / 10.0)
        spread = spread / spread.sum(dim=1, keepdim=True).clamp(min=1e-8)
        self.register_buffer("spread", spread)

        # Terhardt ISO-226 approximate threshold in quiet (relative to 88 dB SPL full-scale)
        fk = centers / 1000.0
        tq_db = (
            3.64 * (fk.clamp(min=0.05) ** -0.8)
            - 6.5 * torch.exp(-0.6 * (fk - 3.3) ** 2)
            + 1e-3 * (fk ** 4)
        ).clamp(-5.0, 65.0)
        e_thr = 10.0 ** ((tq_db - 88.0) / 10.0)
        self.register_buffer("e_thr", e_thr.view(1, 1, 96))

        # Per-band perceptual salience weights (1.6x presence 1.2-4.5k, 1.4x sibilance/air 8-18k)
        bw = torch.ones(96, dtype=torch.float32)
        bw[(centers >= 1200.0) & (centers <= 4500.0)] = 1.6
        bw[(centers >= 8000.0) & (centers <= 18000.0)] = 1.4
        self.register_buffer("band_w", bw.view(1, 1, 96))
        self.register_buffer("air_mask", (centers >= 12000.0).float().view(1, 1, 96))
        self.register_buffer("freqs_2048", torch.fft.rfftfreq(2048, d=1.0 / sr))

    def forward(
        self, yg: torch.Tensor, ys: torch.Tensor, vuv: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # 1a. 5-scale asymmetric Stevens' specific-loudness ERB + archival >12k log-ERB
        l_loud = ys.new_zeros(())
        l_air_arch = ys.new_zeros(())
        e_2048_g = e_2048_s = None

        for si, (nfft, hop, wl) in enumerate(self.SCALES):
            win = getattr(self, f"win_{si}")
            fb = getattr(self, f"fb_{si}")
            Zg = torch.stft(yg, n_fft=nfft, hop_length=hop, win_length=wl, window=win, center=False, return_complex=True)
            Zs = torch.stft(ys, n_fft=nfft, hop_length=hop, win_length=wl, window=win, center=False, return_complex=True)
            Pg = (Zg.real.square() + Zg.imag.square()).transpose(1, 2) / float(nfft)  # [B, T, F]
            Ps = (Zs.real.square() + Zs.imag.square()).transpose(1, 2) / float(nfft)
            Eg = torch.matmul(Pg, fb)  # [B, T, 96]
            Es = torch.matmul(Ps, fb)
            # Auditory excitation spreading
            Ex_g = torch.matmul(Eg, self.spread.T)
            Ex_s = torch.matmul(Es, self.spread.T)
            # Stevens' specific loudness N = (E + E_thr)^0.23 - E_thr^0.23
            e0 = self.e_thr
            Ng = (Ex_g + e0).pow(0.23) - e0.pow(0.23)
            Ns = (Ex_s + e0).pow(0.23) - e0.pow(0.23)
            diff = Ns - Ng
            # Asymmetric masking: penalize additive buzz/hiss 2.2x vs subtractive dip 1.0x!
            asym_w = torch.where(diff > 0.0, 2.2, 1.0) * self.band_w
            l_loud = l_loud + (asym_w * diff.abs()).mean()
            # Archival 12-23.5 kHz log-ERB preservation
            log_diff = (torch.log(Es.clamp(min=1e-10)) - torch.log(Eg.clamp(min=1e-10))).abs()
            l_air_arch = l_air_arch + (log_diff * self.air_mask).sum() / (self.air_mask.sum() * Eg.shape[0] * Eg.shape[1] + 1e-6)
            if nfft == 2048:
                e_2048_g, e_2048_s = Pg, Ps

        l_loud = l_loud / len(self.SCALES)
        l_air_arch = l_air_arch / len(self.SCALES)

        # 1b. Liftered Cepstral Formant-Envelope Loss (0..8 kHz, quefrency q in [1..36] excludes pitch!)
        assert e_2048_g is not None and e_2048_s is not None
        f_mask_8k = self.freqs_2048 <= 8000.0
        log_g = torch.log(e_2048_g[:, :, f_mask_8k].clamp(min=1e-10))
        log_s = torch.log(e_2048_s[:, :, f_mask_8k].clamp(min=1e-10))
        cg = torch.fft.irfft(log_g, dim=-1)[..., 1:37].contiguous()
        cs = torch.fft.irfft(log_s, dim=-1)[..., 1:37].contiguous()
        l_formant = F.smooth_l1_loss(cs, cg, beta=0.2)
        if cs.shape[1] > 2:
            l_formant = l_formant + 0.5 * F.smooth_l1_loss(
                (cs[:, 1:] - cs[:, :-1]).contiguous(), (cg[:, 1:] - cg[:, :-1]).contiguous(), beta=0.2
            )

        # 1c. Voiced / Unvoiced Decoupled Spectral Tilt (L_hf_balance)
        T = min(e_2048_g.shape[1], vuv.shape[1])
        Pg_t = e_2048_g[:, :T]
        Ps_t = e_2048_s[:, :T]
        vm = (vuv[:, :T] > 0.5).float()
        uvm = (vuv[:, :T] < 0.2).float()
        fr = self.freqs_2048

        def _bdb(P: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
            m = (fr >= lo) & (fr < hi)
            return 10.0 * torch.log10(P[:, :, m].mean(dim=-1).clamp(min=1e-12))

        eg_lo, es_lo = _bdb(Pg_t, 100.0, 1000.0), _bdb(Ps_t, 100.0, 1000.0)
        eg_mid, es_mid = _bdb(Pg_t, 1000.0, 4000.0), _bdb(Ps_t, 1000.0, 4000.0)
        eg_48, es_48 = _bdb(Pg_t, 4000.0, 8000.0), _bdb(Ps_t, 4000.0, 8000.0)
        eg_812, es_812 = _bdb(Pg_t, 8000.0, 12000.0), _bdb(Ps_t, 8000.0, 12000.0)
        eg_1216, es_1216 = _bdb(Pg_t, 12000.0, 16000.0), _bdb(Ps_t, 12000.0, 16000.0)
        eg_1620, es_1620 = _bdb(Pg_t, 16000.0, 20000.0), _bdb(Ps_t, 16000.0, 20000.0)

        # Unvoiced sibilance tilt (strictly masked to active fricatives!)
        fric_w = uvm * (eg_48 > (eg_48.mean(dim=-1, keepdim=True) - 3.0)).float()
        l_sib = (F.huber_loss(es_812 - es_48, eg_812 - eg_48, reduction="none", delta=2.0) * fric_w).sum() / fric_w.sum().clamp(min=1.0)
        # Voiced mid-presence & air tilt
        l_mid = (F.huber_loss(es_mid - es_lo, eg_mid - eg_lo, reduction="none", delta=2.0) * vm).sum() / vm.sum().clamp(min=1.0)
        l_air1 = (F.huber_loss(es_1216 - es_lo, eg_1216 - eg_lo, reduction="none", delta=2.5) * vm).sum() / vm.sum().clamp(min=1.0)
        l_air2 = (F.huber_loss(es_1620 - es_lo, eg_1620 - eg_lo, reduction="none", delta=3.0) * vm).sum() / vm.sum().clamp(min=1.0)
        l_hf_bal = 0.25 * (l_sib + l_mid + 0.7 * l_air1 + 0.5 * l_air2)

        total = 12.0 * l_loud + 0.05 * l_air_arch + 1.5 * l_formant + 0.8 * l_hf_bal
        return total, {
            "p1_erb_loud": l_loud,
            "p1_air_arch": l_air_arch,
            "p1_formant_cep": l_formant,
            "p1_hf_balance": l_hf_bal,
        }


# ---------------------------------------------------------------------------
# P2: Harmonic-Indexed tau-Invariant Glottal Phase, Soft-Crest, Kurtosis & CPP
# ---------------------------------------------------------------------------

class GlottalPhaseMorphologyLoss(nn.Module):
    """Pillar 2: Restores crisp LF glottal closure impulse (R, crest, kurtosis, CPP)."""

    def __init__(self, sr: int = 48_000, hop: int = 480, win: int = 1920, max_harm: int = 16):
        super().__init__()
        self.sr = sr
        self.hop = hop
        self.win = win
        self.nfft = 4096
        self.max_harm = max_harm
        self.win30 = int(round(0.030 * sr))
        self.off30 = (win - self.win30) // 2
        self.register_buffer("hann", torch.hann_window(win, periodic=True))
        self.register_buffer("h_idx", torch.arange(1, max_harm + 1, dtype=torch.float32))
        q_min = int(round(0.002 * sr))
        q_max = int(round(0.016 * sr))
        self.q_min = q_min
        self.q_max = q_max
        q_axis = torch.arange(q_min, q_max, dtype=torch.float32)
        self.register_buffer("q_centered", q_axis - q_axis.mean())
        self.register_buffer("q_var", (q_axis - q_axis.mean()).square().sum().clamp(min=1.0))

    def _gather_harm_phasor(self, ur_full: torch.Tensor, ui_full: torch.Tensor, f0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fractional-bin gather of unit phasors (ur, ui) [B, T, F] at harmonics h * f0 (100% real FP32, MPS-safe!)."""
        F_bins = ur_full.shape[-1]
        df = float(self.sr) / float(self.nfft)
        bf = (f0.clamp(min=70.0, max=550.0).unsqueeze(-1) * self.h_idx.view(1, 1, -1)) / df
        bf = bf.clamp(min=1.0, max=float(F_bins - 2))
        b0 = bf.floor().long()
        b1 = b0 + 1
        frac = bf - b0.float()
        ur = torch.gather(ur_full, -1, b0) * (1.0 - frac) + torch.gather(ur_full, -1, b1) * frac
        ui = torch.gather(ui_full, -1, b0) * (1.0 - frac) + torch.gather(ui_full, -1, b1) * frac
        mag = torch.sqrt(ur.square() + ui.square() + 1e-8)
        return ur / mag, ui / mag

    def _diff_cpp(self, mag: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        """Differentiable Cepstral Peak Prominence [B, T] via smooth LogSumExp around 1/F0."""
        log_pow = 10.0 * torch.log10(mag.square() + 1e-10)
        cep = torch.fft.irfft(log_pow, n=self.nfft, dim=-1)  # [B, T, 4096]
        cep_q = cep[..., self.q_min : self.q_max]  # [B, T, Q]
        c_mean = cep_q.mean(dim=-1, keepdim=True)
        slope = ((cep_q - c_mean) * self.q_centered.view(1, 1, -1)).sum(dim=-1, keepdim=True) / self.q_var
        prom = cep_q - (c_mean + slope * self.q_centered.view(1, 1, -1))  # [B, T, Q]

        # Soft Gaussian window around target pitch quefrency q0 = sr / f0 (+/- 10%)
        q0 = (float(self.sr) / f0.clamp(min=70.0, max=550.0)).unsqueeze(-1)  # [B, T, 1]
        q_pos = (self.q_centered + 0.5 * (self.q_min + self.q_max - 1)).view(1, 1, -1)
        mask = torch.exp(-0.5 * ((q_pos - q0) / (0.10 * q0).clamp(min=4.0)).square())
        # Smooth soft-max (beta=4.0) inside pitch window
        w_prom = prom + torch.log(mask.clamp(min=1e-6)) / 4.0
        cpp = 2.0 * (torch.logsumexp(4.0 * w_prom, dim=-1) / 4.0)
        return F.relu(cpp)

    def forward(
        self, yg_f40: torch.Tensor, ys_f40: torch.Tensor, f0_hz: torch.Tensor, vuv: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # yg_f40, ys_f40: [B, T, 1920] — 100% real/imag FP32 (zero complex backward -> MPS & CUDA safe!)
        vm = ((vuv > 0.5) & (f0_hz >= 75.0) & (f0_hz <= 550.0)).float()
        v_den = vm.sum().clamp(min=1.0)

        Zg = torch.fft.rfft(yg_f40 * self.hann.view(1, 1, -1), n=self.nfft, dim=-1)
        Zs = torch.fft.rfft(ys_f40 * self.hann.view(1, 1, -1), n=self.nfft, dim=-1)
        zr_g, zi_g = Zg.real, Zg.imag
        zr_s, zi_s = Zs.real, Zs.imag
        mg = torch.sqrt(zr_g.square() + zi_g.square() + 1e-8)
        ms = torch.sqrt(zr_s.square() + zi_s.square() + 1e-8)
        ur_g, ui_g = zr_g / mg, zi_g / mg
        ur_s, ui_s = zr_s / ms, zi_s / ms

        # 2a. Singularity-free unit instantaneous frequency (IF) phase on voiced frames: u[t] * conj(u[t-1])
        if ur_g.shape[1] >= 2:
            n8k = int(round(8000.0 * self.nfft / self.sr))
            if_gr = ur_g[:, 1:, :n8k] * ur_g[:, :-1, :n8k] + ui_g[:, 1:, :n8k] * ui_g[:, :-1, :n8k]
            if_gi = ui_g[:, 1:, :n8k] * ur_g[:, :-1, :n8k] - ur_g[:, 1:, :n8k] * ui_g[:, :-1, :n8k]
            if_sr = ur_s[:, 1:, :n8k] * ur_s[:, :-1, :n8k] + ui_s[:, 1:, :n8k] * ui_s[:, :-1, :n8k]
            if_si = ui_s[:, 1:, :n8k] * ur_s[:, :-1, :n8k] - ur_s[:, 1:, :n8k] * ui_s[:, :-1, :n8k]
            w_if = (vm[:, 1:] * vm[:, :-1]).unsqueeze(-1) * (mg[:, 1:, :n8k] / (mg[:, 1:, :n8k].mean(dim=-1, keepdim=True) + 1e-6)).clamp(0.0, 3.0)
            cos_if = if_sr * if_gr + if_si * if_gi
            l_if = ((1.0 - cos_if) * w_if).sum() / w_if.sum().clamp(min=1.0)
        else:
            l_if = ys_f40.new_zeros(())

        # 2b. Harmonic-indexed tau-invariant GCI phase curvature: psi_h = u_{h+1} * u_{h-1} * conj(u_h)^2
        def _curv(ur: torch.Tensor, ui: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # p = u_{h+1} * u_{h-1}
            pr = ur[..., 2:] * ur[..., :-2] - ui[..., 2:] * ui[..., :-2]
            pi = ur[..., 2:] * ui[..., :-2] + ui[..., 2:] * ur[..., :-2]
            # q = conj(u_h)^2 = (ur^2 - ui^2) - j*(2*ur*ui)
            um_r, um_i = ur[..., 1:-1], ui[..., 1:-1]
            qr = um_r.square() - um_i.square()
            qi = -2.0 * um_r * um_i
            return pr * qr - pi * qi, pr * qi + pi * qr

        uhr_g, uhi_g = self._gather_harm_phasor(ur_g, ui_g, f0_hz)
        uhr_s, uhi_s = self._gather_harm_phasor(ur_s, ui_s, f0_hz)
        psir_g, psii_g = _curv(uhr_g, uhi_g)
        psir_s, psii_s = _curv(uhr_s, uhi_s)
        curv_cos = (psir_s * psir_g + psii_s * psii_g).mean(dim=-1)
        l_gci_curv = ((1.0 - curv_cos) * vm).sum() / v_den
        r_g = torch.sqrt(psir_g.mean(dim=-1).square() + psii_g.mean(dim=-1).square() + 1e-8)
        r_s = torch.sqrt(psir_s.mean(dim=-1).square() + psii_s.mean(dim=-1).square() + 1e-8)
        l_gci_r = ((r_s - r_g).abs() * vm).sum() / v_den

        # 2c. Differentiable Glottal Morphology: skew, excess kurtosis, soft crest CF_8 (30 ms voiced)
        s30_g = yg_f40[..., self.off30 : self.off30 + self.win30]
        s30_s = ys_f40[..., self.off30 : self.off30 + self.win30]
        s30_g = s30_g - s30_g.mean(dim=-1, keepdim=True)
        s30_s = s30_s - s30_s.mean(dim=-1, keepdim=True)
        rms_g = torch.sqrt(s30_g.square().mean(dim=-1, keepdim=True) + 1e-8)
        rms_s = torch.sqrt(s30_s.square().mean(dim=-1, keepdim=True) + 1e-8)
        ng = (s30_g / rms_g).clamp(-12.0, 12.0)
        ns = (s30_s / rms_s).clamp(-12.0, 12.0)
        beta = 8.0
        cf_off = math.log(float(self.win30)) / beta
        cf_g = torch.logsumexp(beta * ng.abs(), dim=-1) / beta - cf_off
        cf_s = torch.logsumexp(beta * ns.abs(), dim=-1) / beta - cf_off
        kurt_g = torch.log1p(F.relu(ng.pow(4).mean(dim=-1) - 1.0))
        kurt_s = torch.log1p(F.relu(ns.pow(4).mean(dim=-1) - 1.0))
        skew_g = ng.pow(3).mean(dim=-1)
        skew_s = ns.pow(3).mean(dim=-1)
        l_morph = (
            (F.huber_loss(cf_s, cf_g, reduction="none", delta=0.5) * vm).sum()
            + 0.5 * (F.huber_loss(kurt_s, kurt_g, reduction="none", delta=0.5) * vm).sum()
            + 0.25 * (F.huber_loss(skew_s, skew_g, reduction="none", delta=0.5) * vm).sum()
        ) / v_den

        # 2d. Differentiable CPP median + SD
        cpp_g = self._diff_cpp(mg, f0_hz)
        cpp_s = self._diff_cpp(ms, f0_hz)
        l_cpp = (F.huber_loss(cpp_s, cpp_g, reduction="none", delta=0.5) * vm).sum() / v_den

        total = 1.0 * l_if + 2.5 * l_gci_curv + 3.0 * l_gci_r + 1.5 * l_morph + 1.0 * l_cpp
        return total, {
            "p2_if_phase": l_if,
            "p2_gci_curv": l_gci_curv,
            "p2_gci_r": l_gci_r,
            "p2_morph": l_morph,
            "p2_cpp": l_cpp,
            "val_gci_r": (r_s * vm).sum() / v_den,
            "val_soft_crest": (cf_s * vm).sum() / v_den,
        }


# ---------------------------------------------------------------------------
# P3: Sub-Band HNR, 5-Band HF Pitch-Sync, Plosive Onset/Pre-Echo, Slew & Grid
# ---------------------------------------------------------------------------

class SubbandHnrSyncTransientLoss(nn.Module):
    """Pillar 3: Fixes F3 HNR collapse, HF pitch-sync, plosive smear, slew spikes & pause grid."""

    HNR_BANDS = [(100.0, 1000.0), (1000.0, 2500.0), (2500.0, 4000.0), (4000.0, 8000.0)]
    HNR_WEIGHTS = (1.0, 2.0, 2.5, 1.5)
    HF_SYNC_BANDS = [
        (2000.0, 4000.0),
        (4000.0, 8000.0),
        (8000.0, 12000.0),
        (12000.0, 16000.0),
        (16000.0, 20000.0),
    ]
    HF_SYNC_WEIGHTS = (1.0, 1.6, 1.8, 1.2, 1.0)

    def __init__(self, sr: int = 48_000, hop: int = 480, win: int = 1920):
        super().__init__()
        self.sr = sr
        self.hop = hop
        self.win = win
        # 1280-sample window with 600-sample corr_len supports pitch lags up to 678 samples (~70.8 Hz F0!)
        self.win20 = int(round(0.0266667 * sr))  # 1280 samples @ 48 kHz
        self.corr_len = int(round(0.0125 * sr))  # 600 samples @ 48 kHz
        self.off20 = (win - self.win20) // 2
        self.register_buffer("hnr_w", torch.tensor(self.HNR_WEIGHTS, dtype=torch.float32).view(-1, 1, 1))
        self.register_buffer("hf_w", torch.tensor(self.HF_SYNC_WEIGHTS, dtype=torch.float32).view(-1, 1, 1))
        self.register_buffer("hann_1920", torch.hann_window(win, periodic=True))

    def forward(
        self,
        yg: torch.Tensor,
        ys: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        v4_aux: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        B, S = ys.shape
        T = min(f0_hz.shape[1], vuv.shape[1], max(0, 1 + (S - self.win) // self.hop))
        f0 = f0_hz[:, :T]
        vc = vuv[:, :T]
        vm = ((vc > 0.5) & (f0 >= 75.0) & (f0 <= 550.0)).float()
        uvm = (vc < 0.2).float()
        v_den = vm.sum().clamp(min=1.0)
        lag = float(self.sr) / f0.clamp(min=75.0, max=550.0)

        # 3a. 4-band Voiced HNR (20 ms FM-robust window, 2-2.5x on 1-4 kHz!)
        bg = _fft_bandpass(yg, self.sr, self.HNR_BANDS)  # [4, B, S]
        bs = _fft_bandpass(ys, self.sr, self.HNR_BANDS)
        fg = bg.unfold(-1, self.win, self.hop)[:, :, :T, self.off20 : self.off20 + self.win20]
        fs = bs.unfold(-1, self.win, self.hop)[:, :, :T, self.off20 : self.off20 + self.win20]
        fg = fg - fg.mean(dim=-1, keepdim=True)
        fs = fs - fs.mean(dim=-1, keepdim=True)
        rg = _pitch_lag_corr(fg, lag, self.corr_len).clamp(0.01, 0.992)
        rs = _pitch_lag_corr(fs, lag, self.corr_len).clamp(0.01, 0.992)
        hnr_g = 10.0 * torch.log10(rg / (1.0 - rg))
        hnr_s = 10.0 * torch.log10(rs / (1.0 - rs))
        l_hnr = (F.huber_loss(hnr_s, hnr_g, reduction="none", delta=2.0) * self.hnr_w * vm.unsqueeze(0)).sum() / (
            self.hnr_w.sum() * v_den
        )

        # 3b. Two-sided symmetric unvoiced leak (replaces v3's 1-sided relu over-cleaning!)
        e_lo_g = fg[0].square().mean(dim=-1)
        e_lo_s = fs[0].square().mean(dim=-1)
        e_hi_g = fg[3].square().mean(dim=-1)
        e_hi_s = fs[3].square().mean(dim=-1)
        fric = uvm * (e_hi_g > (e_hi_g.mean(dim=-1, keepdim=True) * 0.25 + 1e-8)).float()
        uv_g = 10.0 * torch.log10((e_lo_g + 1e-10) / (e_hi_g + 1e-10))
        uv_s = 10.0 * torch.log10((e_lo_s + 1e-10) / (e_hi_s + 1e-10))
        l_uv_sym = (F.huber_loss(uv_s, uv_g, reduction="none", delta=3.0) * fric).sum() / fric.sum().clamp(min=1.0)

        # 3c. 5-Band HF Hilbert-Envelope Pitch-Synchrony (2-20 kHz, softmax lag around T0)
        hfg = _fft_bandpass(yg, self.sr, self.HF_SYNC_BANDS)
        hfs = _fft_bandpass(ys, self.sr, self.HF_SYNC_BANDS)
        env_g = _analytic_hilbert_env(hfg)
        env_s = _analytic_hilbert_env(hfs)
        # Smooth LP ~1.5 kHz via 31-tap avg pool (exact linear-phase, fast!)
        env_g = F.avg_pool1d(env_g.reshape(-1, 1, S), kernel_size=31, stride=1, padding=15).view_as(env_g)
        env_s = F.avg_pool1d(env_s.reshape(-1, 1, S), kernel_size=31, stride=1, padding=15).view_as(env_s)
        ef_g = env_g.unfold(-1, self.win, self.hop)[:, :, :T, self.off20 : self.off20 + self.win20]
        ef_s = env_s.unfold(-1, self.win, self.hop)[:, :, :T, self.off20 : self.off20 + self.win20]
        ef_g = ef_g - ef_g.mean(dim=-1, keepdim=True)
        ef_s = ef_s - ef_s.mean(dim=-1, keepdim=True)
        # Softmax over lag multipliers {0.96, 1.0, 1.04} for FM tolerance
        cg_list, cs_list = [], []
        for mult in (0.96, 1.0, 1.04):
            cg_list.append(_pitch_lag_corr(ef_g, lag * mult, self.corr_len))
            cs_list.append(_pitch_lag_corr(ef_s, lag * mult, self.corr_len))
        rg_hf = torch.logsumexp(8.0 * torch.stack(cg_list, dim=0), dim=0) / 8.0
        rs_hf = torch.logsumexp(8.0 * torch.stack(cs_list, dim=0), dim=0) / 8.0
        l_hf_sync = (F.huber_loss(rs_hf, rg_hf, reduction="none", delta=0.15) * self.hf_w * vm.unsqueeze(0)).sum() / (
            self.hf_w.sum() * v_den
        )

        # 3d. Multi-Band Plosive Onset Sharpness & [-25, -6] ms Pre-Echo Suppression (1 ms env / 0.25 ms hop)
        w1 = max(4, int(round(0.001 * self.sr)))  # 48 samples
        h1 = max(2, int(round(0.00025 * self.sr)))  # 12 samples
        eg_1ms = torch.sqrt(F.avg_pool1d(yg.unsqueeze(1).square(), w1, stride=h1).squeeze(1) + 1e-10)
        es_1ms = torch.sqrt(F.avg_pool1d(ys.unsqueeze(1).square(), w1, stride=h1).squeeze(1) + 1e-10)
        lg_1ms = torch.log(eg_1ms + 1e-5)
        ls_1ms = torch.log(es_1ms + 1e-5)
        # Sharp 3 ms positive onset jump (12 steps = 3 ms)
        if lg_1ms.shape[-1] > 120:
            dg = F.relu(lg_1ms[:, 12:] - lg_1ms[:, :-12])
            ds = F.relu(ls_1ms[:, 12:] - ls_1ms[:, :-12])
            onset_w = (dg > 1.2).float()
            l_onset = ((ds - dg).abs() * (0.2 + 3.0 * onset_w)).mean()
            # Pre-echo window: [-25, -6] ms before GT sharp onset peak (shift onset_w by +12 steps so
            # pre_mask NEVER overlaps the [-3, 0] ms onset attack ramp itself!)
            if onset_w.shape[-1] > 88:
                pre_mask = F.max_pool1d(onset_w[:, 12:].unsqueeze(1), kernel_size=76, stride=1, padding=0).squeeze(1)
                L_p = min(pre_mask.shape[-1], ls_1ms.shape[-1] - 24)
            else:
                L_p = 0
            if L_p > 10:
                l_preecho = (F.relu(ls_1ms[:, :L_p] - lg_1ms[:, :L_p] - 0.15) * pre_mask[:, :L_p]).sum() / pre_mask[:, :L_p].sum().clamp(min=1.0)
            else:
                l_preecho = ys.new_zeros(())
        else:
            l_onset = ys.new_zeros(())
            l_preecho = ys.new_zeros(())

        # 3e. Waveform L_6 Slew-Rate Distribution (kills v3's 6,304 slew spikes!)
        dxg = (yg[:, 1:] - yg[:, :-1]).abs()
        dxs = (ys[:, 1:] - ys[:, :-1]).abs()
        slew_g = (dxg.pow(6).mean(dim=-1) + 1e-12).pow(1.0 / 6.0)
        slew_s = (dxs.pow(6).mean(dim=-1) + 1e-12).pow(1.0 / 6.0)
        l_slew = F.huber_loss(slew_s, slew_g, delta=0.05) + 2.0 * F.relu(dxs - 0.32).square().mean()

        # 3f. Differentiable Physics Constraint Observables (for Dual-Ascent Constraints!)
        # (i) 100 Hz hop coherence in unvoiced frames (2.5-14 kHz)
        hf_uv = _fft_bandpass(ys, self.sr, [(2500.0, 14000.0)])[0]
        n_h = S // self.hop
        hf_f = hf_uv[:, : n_h * self.hop].view(B, n_h, self.hop)
        hf_f = hf_f - hf_f.mean(dim=-1, keepdim=True)
        c100 = (hf_f[:, :-1] * hf_f[:, 1:]).sum(dim=-1) / torch.sqrt(
            hf_f[:, :-1].square().sum(dim=-1) * hf_f[:, 1:].square().sum(dim=-1) + 1e-10
        )
        u_pair = (uvm[:, : min(T, n_h) - 1] * uvm[:, 1 : min(T, n_h)]) if T >= 2 else ys.new_ones(B, n_h - 1)
        m_p = min(c100.shape[1], u_pair.shape[1])
        hop_coh_100 = (c100[:, :m_p].abs() * u_pair[:, :m_p]).sum() / u_pair[:, :m_p].sum().clamp(min=1.0)

        # (ii) Pause sample-grid coherence across P in {240, 480, 960, 1920} (MPS-safe via sort!)
        rms_h = torch.sqrt(yg[:, : n_h * self.hop].view(B, n_h, self.hop).square().mean(dim=-1) + 1e-12)
        q90_idx = max(0, min(n_h - 1, int(0.90 * (n_h - 1))))
        ref_r = torch.sort(rms_h, dim=-1).values[:, q90_idx : q90_idx + 1]
        q_mask = (rms_h < (ref_r * 0.05).clamp(min=1e-4)).float()  # [B, n_h]
        q_samp = q_mask.unsqueeze(-1).expand(B, n_h, self.hop).reshape(B, n_h * self.hop)
        ys_q = ys[:, : n_h * self.hop] * q_samp
        grid_coh = ys.new_zeros(())
        if float(q_mask.sum().item()) >= 8.0:
            for P in (240, 480, 960, 1920):
                m_g = ys_q.shape[-1] // P
                if m_g >= 4:
                    mat = ys_q[:, : m_g * P].view(B, m_g, P)
                    coh_e = mat.mean(dim=1).square().mean(dim=-1)
                    tot_e = mat.square().mean(dim=(1, 2)) + 1e-10
                    grid_coh = grid_coh + F.relu((coh_e * m_g) / tot_e - 1.5).mean()
            grid_coh = grid_coh * 0.25

        # (iii) Sub-50 Hz rumble + exact right-padded pre-burst STFT OLA consistency + true peak
        sub50 = _fft_bandpass(ys, self.sr, [(5.0, 45.0)])[0].square().mean()
        peak_ex = F.relu(ys.abs() - 0.92).square().mean()
        stft_cons = ys.new_zeros(())
        if v4_aux is not None and "re" in v4_aux and "im" in v4_aux:
            # Exact right-padded RFFT matching istft_configurable (ZERO 64-sample phase shift!),
            # evaluated on pre-burst `wav_istft` with `zero_dc_bin` mask applied to target (re, im)!
            y_ola = v4_aux.get("wav_istft", ys).float()
            n_bins_aux = int(v4_aux["re"].shape[-1])
            n_fft_ola = max(512, (n_bins_aux - 1) * 2)
            win_ola = 960 if n_fft_ola == 1024 else self.win
            hop_ola = int(v4_aux.get("istft_hop", self.hop))
            use_sqrt = bool(v4_aux.get("sqrt_hann", False))
            if win_ola == self.win and not use_sqrt:
                hann_ola = self.hann_1920
            else:
                w_base = torch.hann_window(win_ola, periodic=True, device=y_ola.device, dtype=torch.float32)
                hann_ola = torch.sqrt(w_base.clamp(min=0.0)) if use_sqrt else w_base
            n_f_ola = max(0, 1 + (y_ola.shape[-1] - win_ola) // hop_ola)
            Tz = min(v4_aux["re"].shape[1], n_f_ola)
            if Tz > 0:
                f40 = y_ola.unfold(1, win_ola, hop_ola)[:, :Tz, :]
                Z_re = torch.fft.rfft(f40 * hann_ola.view(1, 1, -1), n=n_fft_ola, dim=-1)
                re_t = v4_aux["re"][:, :Tz].float().clone()
                im_t = v4_aux["im"][:, :Tz].float().clone()
                # Match zero_dc_bin=True attenuation on bins 0 & 1
                re_t[..., 0] = 0.0
                im_t[..., 0] = 0.0
                re_t[..., 1] = re_t[..., 1] * 0.25
                im_t[..., 1] = im_t[..., 1] * 0.25
                diff_sq = (Z_re.real - re_t).square() + (Z_re.imag - im_t).square()
                ref_sq = re_t.square() + im_t.square()
                stft_cons = diff_sq.mean() / (ref_sq.mean() + 1e-6)

        constraints = {
            "hop_coh_100": hop_coh_100,
            "pause_grid_coh": grid_coh,
            "sub50_rumble": sub50,
            "stft_ola_cons": stft_cons,
            "true_peak_ex": peak_ex,
        }

        total = 1.2 * l_hnr + 0.8 * l_uv_sym + 2.5 * l_hf_sync + 2.0 * l_onset + 2.5 * l_preecho + 2.0 * l_slew
        return total, {
            "p3_subband_hnr": l_hnr,
            "p3_uv_sym": l_uv_sym,
            "p3_hf_sync": l_hf_sync,
            "p3_plosive_onset": l_onset,
            "p3_preecho": l_preecho,
            "p3_slew": l_slew,
        }, constraints


# ---------------------------------------------------------------------------
# P4: TriDiscriminatorV4 (Adds Dedicated 8-24 kHz HF Complex STFT-D)
# ---------------------------------------------------------------------------

class HFComplexSTFTDiscriminator(nn.Module):
    """Dedicated 8-24 kHz high-frequency Complex STFT discriminator (eliminates HF vocoder sheen)."""

    def __init__(self, n_fft: int = 512, hop: int = 128, sr: int = 48_000):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr)
        self.b0 = int((freqs >= 8000.0).nonzero()[0].item())
        self.register_buffer("win", torch.hann_window(n_fft, periodic=True))
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(2, 32, (3, 7), stride=(1, 2), padding=(1, 3))),
            weight_norm(nn.Conv2d(32, 64, (3, 7), stride=(2, 2), padding=(1, 3))),
            weight_norm(nn.Conv2d(64, 128, (3, 5), stride=(2, 2), padding=(1, 2))),
            weight_norm(nn.Conv2d(128, 128, (3, 5), stride=(2, 1), padding=(1, 2))),
            weight_norm(nn.Conv2d(128, 1, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        Z = torch.stft(wav.float(), n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.win, center=True, return_complex=True)
        Z_hf = Z[:, self.b0 :, :]  # [B, F_hf (8..24kHz), T]
        x = torch.stack([Z_hf.real, Z_hf.imag], dim=1)
        fmap = []
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.convs) - 1:
                x = F.leaky_relu(x, 0.1)
                fmap.append(x)
        return x.flatten(1), fmap


class TriDiscriminatorV4(nn.Module):
    """48 kHz TriDiscriminatorV3 + Dedicated 8-24 kHz HF Complex STFT-D."""

    def __init__(self, sr: int = 48_000):
        super().__init__()
        self.base = TriDiscriminatorV3(sr=sr)
        self.hf_d = HFComplexSTFTDiscriminator(n_fft=512, hop=128, sr=sr)

    def forward(
        self, y_real: torch.Tensor, y_fake: torch.Tensor, no_grad_real: bool = False
    ) -> tuple[list, list, list, list]:
        if no_grad_real:
            y_real = y_real.detach()
        yr_o, yf_o, fm_r, fm_f = self.base(y_real, y_fake)
        if no_grad_real:
            with torch.no_grad():
                hr, fhr = self.hf_d(y_real)
            yr_o = [o.detach() for o in yr_o]
            fm_r = [[f.detach() for f in fs] for fs in fm_r]
        else:
            hr, fhr = self.hf_d(y_real)
        hf, fhf = self.hf_d(y_fake)
        yr_o.append(hr)
        yf_o.append(hf)
        fm_r.append(fhr)
        fm_f.append(fhf)
        return yr_o, yf_o, fm_r, fm_f


def differentiable_ssl_frechet_distance(feat_syn: torch.Tensor, feat_real: torch.Tensor) -> torch.Tensor:
    """Differentiable diagonal+trace Frechet distance on frozen SSL features [N, D]."""
    fs = feat_syn.float().reshape(-1, feat_syn.shape[-1])
    fr = feat_real.detach().float().reshape(-1, feat_real.shape[-1])
    mu_s, mu_r = fs.mean(dim=0), fr.mean(dim=0)
    sd_s = torch.sqrt(fs.var(dim=0, unbiased=False) + 1e-5)
    sd_r = torch.sqrt(fr.var(dim=0, unbiased=False) + 1e-5)
    return (mu_s - mu_r).square().mean() + (sd_s - sd_r).square().mean()


# ---------------------------------------------------------------------------
# P5: 3-Scale Conditional Prosody Critics (0.43s, 5s, 8-24s Transformer)
# ---------------------------------------------------------------------------

class MultiScaleProsodyDiscriminatorV4(nn.Module):
    """3-scale conditional Prosody Discriminator on 100 Hz (log_f0_z, d_f0, vuv, log_e_z, ap_4band):
      - D_s: short-range conv (~0.43 s RF, phoneme/syllable micro-prosody)
      - D_m: mid-range dilated conv (~5.0 s RF, clause contours & terminal rises)
      - D_l: long-range downsampled Transformer (~8-24 s RF, paragraph declination & cadence!)
    """

    def __init__(self, in_ch: int = 8, d_tr: int = 128):
        super().__init__()
        self.d_short = nn.Sequential(
            weight_norm(nn.Conv1d(in_ch, 64, 5, padding=2)), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv1d(64, 128, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv1d(128, 128, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv1d(128, 1, 3, padding=1)),
        )
        self.d_mid = nn.Sequential(
            weight_norm(nn.Conv1d(in_ch, 64, 7, stride=2, padding=3)), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv1d(64, 128, 7, stride=2, dilation=2, padding=6)), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv1d(128, 128, 7, stride=2, dilation=4, padding=12)), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv1d(128, 1, 5, padding=2)),
        )
        self.l_in = nn.Conv1d(in_ch, d_tr, kernel_size=16, stride=8, padding=4)  # 12.5 Hz
        enc_layer = nn.TransformerEncoderLayer(d_model=d_tr, nhead=4, dim_feedforward=256, dropout=0.0, activation="gelu", batch_first=True)
        self.l_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.l_out = nn.Linear(d_tr, 1)

    def forward(self, pros_100: torch.Tensor) -> list[torch.Tensor]:
        # pros_100: [B, T, 8]
        x = pros_100.transpose(1, 2)  # [B, 8, T] (honors active autocast bf16!)
        o_s = self.d_short(x).flatten(1)
        o_m = self.d_mid(x).flatten(1)
        h_l = self.l_in(x).transpose(1, 2)  # [B, T/8, d_tr]
        o_l = self.l_out(self.l_tr(h_l)).squeeze(-1)
        return [o_s, o_m, o_l]


# ---------------------------------------------------------------------------
# P6: Banded Windowed Modulation Spectrum (2.5x on 3.5-7.5 Hz) & 3-Scale Mel-Delta PatchGAN
# ---------------------------------------------------------------------------

class ArticulationRhythmLossV4(nn.Module):
    """Pillar 6: Banded windowed modulation spectrum (2.5x on 3.5-7.5 Hz syllabic rhythm) + dMel/d2Mel."""

    def __init__(self, win: int = 64, hop: int = 16):
        super().__init__()
        self.win = win
        self.hop = hop
        self.register_buffer("hann", torch.hann_window(win, periodic=True))
        freqs = torch.fft.rfftfreq(win, d=0.010)  # 0..50 Hz at 100 Hz mel rate
        w = torch.ones_like(freqs)
        w[(freqs >= 3.5) & (freqs <= 7.5)] = 2.5  # Syllabic rhythm boost!
        w[(freqs >= 8.0) & (freqs <= 20.0)] = 1.4  # Phonemic transition sharpness
        w[0] = 0.0  # Ignore DC
        self.register_buffer("mod_w", w.view(1, 1, 1, -1))

    def forward(
        self, mel_pred: torch.Tensor, mel_gt: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # mel_pred, mel_gt: [B, T, 128]
        B, T, M = mel_pred.shape
        mp_f = mel_pred.float()
        mg_f = mel_gt.detach().float()
        if mask is not None:
            m3 = mask.float().unsqueeze(-1)
            mp_f = mp_f * m3
            mg_f = mg_f * m3
        # 4 mel-band groups: [0..32, 32..64, 64..96, 96..128]
        mp = mp_f.view(B, T, 4, M // 4).mean(dim=-1)  # [B, T, 4]
        mg = mg_f.view(B, T, 4, M // 4).mean(dim=-1)
        if T >= self.win:
            fp = mp.transpose(1, 2).unfold(-1, self.win, self.hop) * self.hann.view(1, 1, 1, -1)
            fg = mg.transpose(1, 2).unfold(-1, self.win, self.hop) * self.hann.view(1, 1, 1, -1)
            zp = torch.fft.rfft(fp, dim=-1)
            zg = torch.fft.rfft(fg, dim=-1)
            sp = torch.log(zp.real.square() + zp.imag.square() + 1e-6)
            sg = torch.log(zg.real.square() + zg.imag.square() + 1e-6)
            l_mod = (F.huber_loss(sp, sg, reduction="none", delta=1.0) * self.mod_w).mean()
        else:
            l_mod = mel_pred.new_zeros(())

        # Delta-mel & Delta2-mel dynamics (targets Jenny L0 dMel RMS; zero NaN via +1e-8 inside sqrt!)
        if T >= 3:
            dp = mp_f[:, 1:] - mp_f[:, :-1]
            dg = mg_f[:, 1:] - mg_f[:, :-1]
            if mask is not None:
                m1 = (mask[:, 1:] & mask[:, :-1]).float().unsqueeze(-1)
                den1 = (m1.sum(dim=(1, 2)) * M).clamp(min=1.0)
                rms_dp = ((dp.square() * m1).sum(dim=(1, 2)) / den1 + 1e-8).sqrt()
                rms_dg = ((dg.square() * m1).sum(dim=(1, 2)) / den1 + 1e-8).sqrt()
                l_d1 = (rms_dp - rms_dg).abs().mean()
                d2p = dp[:, 1:] - dp[:, :-1]
                d2g = dg[:, 1:] - dg[:, :-1]
                m2 = (mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]).float().unsqueeze(-1)
                den2 = (m2.sum(dim=(1, 2)) * M).clamp(min=1.0)
                rms_d2p = ((d2p.square() * m2).sum(dim=(1, 2)) / den2 + 1e-8).sqrt()
                rms_d2g = ((d2g.square() * m2).sum(dim=(1, 2)) / den2 + 1e-8).sqrt()
                l_d2 = (rms_d2p - rms_d2g).abs().mean()
            else:
                l_d1 = ((dp.square().mean(dim=(1, 2)) + 1e-8).sqrt() - (dg.square().mean(dim=(1, 2)) + 1e-8).sqrt()).abs().mean()
                d2p = dp[:, 1:] - dp[:, :-1]
                d2g = dg[:, 1:] - dg[:, :-1]
                l_d2 = ((d2p.square().mean(dim=(1, 2)) + 1e-8).sqrt() - (d2g.square().mean(dim=(1, 2)) + 1e-8).sqrt()).abs().mean()
        else:
            l_d1 = l_d2 = mel_pred.new_zeros(())

        total = 1.5 * l_mod + 2.0 * l_d1 + 1.0 * l_d2
        return total, {"p6_mod_spec": l_mod, "p6_dmel_rms": l_d1, "p6_d2mel_rms": l_d2}


class MultiScaleMelDeltaPatchGAN(nn.Module):
    """3-scale 2D PatchGAN on (mel, delta-mel) covering 0.4 s, 1.5 s, and 6.0 s receptive fields."""

    def __init__(self):
        super().__init__()
        self.s1 = self._make_net(stride_t=2)
        self.s2 = self._make_net(stride_t=4)
        self.s3 = self._make_net(stride_t=8)

    @staticmethod
    def _make_net(stride_t: int) -> nn.Sequential:
        return nn.Sequential(
            weight_norm(nn.Conv2d(2, 32, (5, 5), stride=(2, 2), padding=(2, 2))), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv2d(32, 64, (5, 5), stride=(max(1, stride_t // 2), 2), padding=(2, 2))), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv2d(64, 128, (5, 3), stride=(2, 2), padding=(2, 1))), nn.LeakyReLU(0.2),
            weight_norm(nn.Conv2d(128, 1, (3, 3), stride=(1, 1), padding=(1, 1))),
        )

    def _pack(self, mel: torch.Tensor) -> torch.Tensor:
        dmel = F.pad(mel[:, 1:] - mel[:, :-1], (0, 0, 1, 0))
        return torch.stack([mel, dmel], dim=1)  # [B, 2, T, M] (honors active autocast bf16!)

    def forward(self, mel: torch.Tensor) -> list[torch.Tensor]:
        x = self._pack(mel)
        return [self.s1(x).flatten(1), self.s2(x).flatten(1), self.s3(x).flatten(1)]


# ---------------------------------------------------------------------------
# P7: Differentiable 48 -> 16 kHz JSR-CTC Pronunciation & Speech-LPIPS Critic
# ---------------------------------------------------------------------------

class JsrWaveformCriticV4(nn.Module):
    """Differentiable 48 kHz waveform -> 16 kHz exact JSR 80-mel (`LogMel`) -> Frozen JSR-CTC & Speech LPIPS."""

    def __init__(self, ckpt_path: str, spm_path: str):
        super().__init__()
        from .features import LogMel
        from .jsr_critic import JsrAsrCritic
        self.resampler = DifferentiableResample48to16()
        self.logmel = LogMel(differentiable=True)
        self.jsr = JsrAsrCritic(ckpt_path=ckpt_path, tokenizer_path=spm_path)
        for p in self.jsr.parameters():
            p.requires_grad_(False)
        self.jsr.eval()

    def _wav48_to_jsr_mel80(self, wav48: torch.Tensor) -> torch.Tensor:
        y16 = self.resampler(wav48.float())
        return self.logmel(y16)

    def forward(
        self,
        wav_syn_48k: torch.Tensor,
        wav_gt_48k: torch.Tensor | None = None,
        texts: list[str] | None = None,
        lens_100: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=wav_syn_48k.device.type, enabled=False):
            mel_s = self._wav48_to_jsr_mel80(wav_syn_48k.float())
            if wav_gt_48k is not None:
                with torch.no_grad():
                    mel_g = self._wav48_to_jsr_mel80(wav_gt_48k.detach().float())
                T = min(mel_s.shape[1], mel_g.shape[1])
                mel_s, mel_g = mel_s[:, :T], mel_g[:, :T]
            else:
                T = mel_s.shape[1]
                mel_g = mel_s.detach()
            if lens_100 is not None:
                lens = lens_100.to(device=mel_s.device, dtype=torch.long).clamp(min=4, max=T)
            else:
                lens = torch.full((mel_s.shape[0],), T, dtype=torch.long, device=mel_s.device)
            return self.jsr.losses(mel_s, mel_g, lens, texts=texts)


def pack_seam_continuity_loss(
    mel_pred: torch.Tensor, mel_gt: torch.Tensor, seam_weight: float = 4.0, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Explicit 4x-weighted 25 Hz pack-seam (t % 4 == 0) continuity loss (eliminates 25 Hz click!)."""
    if mel_pred.shape[1] < 8:
        return mel_pred.new_zeros(())
    dp = mel_pred[:, 1:] - mel_pred[:, :-1]
    dg = mel_gt.detach()[:, 1:] - mel_gt.detach()[:, :-1]
    idx = torch.arange(1, mel_pred.shape[1], device=mel_pred.device)
    w = torch.where((idx % 4) == 0, seam_weight, 1.0).view(1, -1, 1)
    err = F.huber_loss(dp, dg, reduction="none", delta=1.0) * w
    if mask is not None:
        m = (mask[:, 1:] & mask[:, :-1]).float().unsqueeze(-1)
        return (err * m).sum() / (m.sum() * mel_pred.shape[-1]).clamp(min=1.0)
    return err.mean()


# ---------------------------------------------------------------------------
# Unified LivingVoiceVocoderLossV4 (P1 + P2 + P3 + Dual-Ascent + Anchor Balancer)
# ---------------------------------------------------------------------------

class LivingVoiceVocoderLossV4(nn.Module):
    """Complete training-only differentiable Vocoder objective (`LVL-v4` Pillars 1-3 + Physics)."""

    def __init__(self, sr: int = 48_000, hop: int = 480, win: int = 1920):
        super().__init__()
        self.sr = sr
        self.hop = hop
        self.win = win
        self.p1 = PsychoacousticErbFormantLoss(sr=sr)
        self.p2 = GlottalPhaseMorphologyLoss(sr=sr, hop=hop, win=win)
        self.p3 = SubbandHnrSyncTransientLoss(sr=sr, hop=hop, win=win)
        self.balancer = AnchorGradientBalancer(
            shares={"P1": 0.55, "P2": 0.25, "P3": 0.20},
            ema_decay=0.99,
            refresh_every=16,
        )
        self.physics = DualAscentPhysicsConstraints(
            ceilings={
                "hop_coh_100": 0.14,
                "pause_grid_coh": 0.25,
                "sub50_rumble": 1e-5,
                "stft_ola_cons": 0.08,
                "true_peak_ex": 1e-4,
            },
            lr=0.005,
            max_lambda=2.0,
        )

    def forward(
        self,
        wav_gt: torch.Tensor,
        wav_syn: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        v4_aux: dict[str, torch.Tensor] | None = None,
        anchor: torch.Tensor | None = None,
        update_dual: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.autocast(device_type=wav_syn.device.type, enabled=False):
            yg = wav_gt.float().detach()
            ys = wav_syn.float()
            S = min(yg.shape[-1], ys.shape[-1])
            yg, ys = yg[:, :S], ys[:, :S]
            T = min(f0_hz.shape[1], vuv.shape[1], max(0, 1 + (S - self.win) // self.hop))
            f0 = f0_hz[:, :T].float()
            vc = vuv[:, :T].float().clamp(0.0, 1.0)
            assert_f0_hz_contract(f0, vc)

            yg_f40 = yg.unfold(1, self.win, self.hop)[:, :T, :]
            ys_f40 = ys.unfold(1, self.win, self.hop)[:, :T, :]

            l_p1, d1 = self.p1(yg, ys, vc)
            l_p2, d2 = self.p2(yg_f40, ys_f40, f0, vc)
            l_p3, d3, constr = self.p3(yg, ys, f0, vc, v4_aux=v4_aux)

            l_bal, eff_w = self.balancer.combine({"P1": l_p1, "P2": l_p2, "P3": l_p3}, anchor=anchor, total_scale=3.0)
            l_phys, lam_d = self.physics(constr, update=update_dual)
            total = l_bal + l_phys

            logs: dict[str, float] = {"lvl4_voc_total": float(total.detach().item())}
            for d in (d1, d2, d3, constr):
                for k, v in d.items():
                    logs[k] = float(v.detach().item())
            for k, v in eff_w.items():
                logs[f"w_{k}"] = float(v)
            logs.update(lam_d)
            return total, logs
