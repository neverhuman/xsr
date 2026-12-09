"""Differentiable Vocal-Tract Formant Cepstrum & Velopharyngeal Nasalization Flux Loss (`hvo5/tract.py`).

FP32-only (autocast strictly disabled) vocal-tract physiology objective:
  1. Liftered Formant Cepstrum (quefrencies q=1..q_max below pitch period) + delta cepstrum +
     reconstructed smooth formant log-envelope (200..5000 Hz) — pitch-invariant, gain-invariant,
     catches formant blurring and static vocal-tract resonances.
  2. Velopharyngeal Nasalization Flux (`A1-P0` / `A1-P1`):
       r[t] = log((E[200..450 Hz] + 1e-9) / (E[850..1250 Hz] + 1e-9))
     Supervises BOTH paired frame-wise Huber AND voiced temporal std / first-difference flux std
     of `r[t]` with a strict `+ 1e-9` silence floor so silent frames NEVER produce NaNs!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class VocalTractNasalFormantLoss(nn.Module):
    """FP32 differentiable liftered formant cepstrum + velopharyngeal nasalization flux loss."""

    def __init__(
        self,
        sr: int = 48_000,
        n_fft: int = 2048,
        hop: int = 480,
        win: int = 1920,
        q_max: int = 64,
        formant_band_hz: tuple[float, float] = (200.0, 5000.0),
        murmur_band_hz: tuple[float, float] = (200.0, 450.0),
        antiformant_band_hz: tuple[float, float] = (850.0, 1250.0),
        eps: float = 1e-9,
        w_cep: float = 1.0,
        w_dcep: float = 0.5,
        w_env: float = 0.5,
        w_nasal_paired: float = 0.6,
        w_nasal_std: float = 0.8,
        w_nasal_flux: float = 0.6,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.win = int(win)
        self.q_max = int(min(q_max, n_fft // 4))
        self.eps = float(eps)
        self.w_cep = float(w_cep)
        self.w_dcep = float(w_dcep)
        self.w_env = float(w_env)
        self.w_nasal_paired = float(w_nasal_paired)
        self.w_nasal_std = float(w_nasal_std)
        self.w_nasal_flux = float(w_nasal_flux)

        self.register_buffer("hann", torch.hann_window(win, periodic=True, dtype=torch.float32))

        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), dtype=torch.float32)
        self.register_buffer("voice_mask", (freqs >= 80.0) & (freqs <= 4000.0))
        self.register_buffer("formant_mask", (freqs >= formant_band_hz[0]) & (freqs <= formant_band_hz[1]))
        self.register_buffer("p0_mask", (freqs >= murmur_band_hz[0]) & (freqs <= murmur_band_hz[1]))
        self.register_buffer("p1_mask", (freqs >= antiformant_band_hz[0]) & (freqs <= antiformant_band_hz[1]))

        # Smooth raised-cosine cepstral lifter on q=1..q_max (removes pitch harmonics without Gibbs ringing)
        q = torch.arange(1, self.q_max + 1, dtype=torch.float32)
        lifter = 0.5 * (1.0 + torch.cos(math.pi * q / float(self.q_max + 1)))
        self.register_buffer("lifter", lifter.view(1, self.q_max, 1))

        # Full symmetric real-cepstrum lifter mask [1, n_fft, 1] (zero DC q=0 for gain invariance)
        full_lifter = torch.zeros(n_fft, dtype=torch.float32)
        full_lifter[1 : self.q_max + 1] = lifter
        full_lifter[n_fft - self.q_max :] = torch.flip(lifter, dims=[0])
        self.register_buffer("full_lifter", full_lifter.view(1, n_fft, 1))

    @staticmethod
    def _weighted_std(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-item weighted temporal std [B] with strict eps inside sqrt and valid mask [B]."""
        w_sum = w.sum(dim=-1)
        valid = (w_sum >= 2.0).float()
        denom = w_sum.clamp(min=1.0)
        mu = (x * w).sum(dim=-1, keepdim=True) / denom.unsqueeze(-1)
        var = (((x - mu) ** 2) * w).sum(dim=-1) / denom
        std = torch.sqrt(var + eps) * valid
        return std, valid

    def _stft_power(self, y: torch.Tensor) -> torch.Tensor:
        w = self.hann.to(device=y.device, dtype=torch.float32)
        X = torch.stft(
            y,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=w,
            center=False,
            return_complex=True,
        )
        return X.real * X.real + X.imag * X.imag

    def extract_nasal_ratio(self, y: torch.Tensor) -> torch.Tensor:
        """Compute frame-wise velopharyngeal nasalization proxy log((E[200..450]+eps)/(E[850..1250]+eps))."""
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            y32 = y.float()
            if y32.dim() == 1:
                y32 = y32.unsqueeze(0)
            P = self._stft_power(y32)
            e_p0 = P[:, self.p0_mask, :].mean(dim=1)
            e_p1 = P[:, self.p1_mask, :].mean(dim=1)
            return torch.log((e_p0 + self.eps) / (e_p1 + self.eps))

    def forward(
        self,
        y_pred: torch.Tensor,
        y_ref: torch.Tensor,
        vuv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            yp = y_pred.float()
            yr = y_ref.float()
            if yp.dim() == 1:
                yp = yp.unsqueeze(0)
                yr = yr.unsqueeze(0)
            n = min(yp.shape[-1], yr.shape[-1])
            yp, yr = yp[:, :n], yr[:, :n]
            if n < self.win:
                z = yp.new_zeros(())
                return z, {
                    "tract_cep": z.detach(),
                    "tract_env": z.detach(),
                    "nasal_a1p0_paired": z.detach(),
                    "nasal_a1p0_std_err": z.detach(),
                    "nasal_flux_std_err": z.detach(),
                    "tract_total": z.detach(),
                }

            Pp = self._stft_power(yp)  # [B, F, T]
            Pr = self._stft_power(yr)  # [B, F, T]
            T = Pp.shape[-1]

            # Voiced + non-silent energy mask (strictly detached from reference)
            e_voice_r = Pr[:, self.voice_mask, :].mean(dim=1).detach()
            active = (e_voice_r > 1e-8).float()
            if vuv is not None:
                vuv32 = vuv.float()
                if vuv32.dim() == 1:
                    vuv32 = vuv32.unsqueeze(0)
                Tm = min(T, vuv32.shape[-1])
                Pp, Pr = Pp[:, :, :Tm], Pr[:, :, :Tm]
                vm = (vuv32[:, :Tm] > 0.5).float() * active[:, :Tm]
                T = Tm
            else:
                vm = active

            vm_sum = vm.sum().clamp(min=1.0)
            vm3 = vm.unsqueeze(1)  # [B, 1, T]

            # 1. Differentiable Liftered Formant Cepstrum (pitch- & gain-invariant)
            log_mp = 0.5 * torch.log(Pp + self.eps)
            log_mr = 0.5 * torch.log(Pr + self.eps)
            cep_p = torch.fft.irfft(log_mp, n=self.n_fft, dim=1)  # [B, n_fft, T]
            cep_r = torch.fft.irfft(log_mr, n=self.n_fft, dim=1)  # [B, n_fft, T]

            lifter = self.lifter.to(device=yp.device)
            full_lifter = self.full_lifter.to(device=yp.device)
            cp = cep_p[:, 1 : self.q_max + 1, :] * lifter
            cr = (cep_r[:, 1 : self.q_max + 1, :] * lifter).detach()

            l_cep = (
                F.huber_loss(cp, cr, reduction="none", delta=0.25) * vm3
            ).sum() / (vm_sum * float(self.q_max))

            if T >= 2:
                vm_pair = vm[:, 1:] * vm[:, :-1]
                vm_pair_sum = vm_pair.sum().clamp(min=1.0)
                dcp = cp[:, :, 1:] - cp[:, :, :-1]
                dcr = cr[:, :, 1:] - cr[:, :, :-1]
                l_dcep = (
                    F.huber_loss(dcp, dcr, reduction="none", delta=0.20) * vm_pair.unsqueeze(1)
                ).sum() / (vm_pair_sum * float(self.q_max))
            else:
                vm_pair = vm.new_zeros((yp.shape[0], 0))
                l_dcep = yp.new_zeros(())

            # Reconstructed smooth zero-mean liftered formant envelope on [200..5000 Hz]
            env_p = torch.fft.rfft(cep_p * full_lifter, n=self.n_fft, dim=1).real[:, self.formant_mask, :]
            env_r = torch.fft.rfft(cep_r * full_lifter, n=self.n_fft, dim=1).real[:, self.formant_mask, :].detach()
            n_fb = max(1, int(env_p.shape[1]))
            l_env = (
                F.huber_loss(env_p, env_r, reduction="none", delta=0.50) * vm3
            ).sum() / (vm_sum * float(n_fb))

            # 2. Velopharyngeal Nasalization Flux (A1-P0 / A1-P1) with strict +1e-9 silence floor
            e_p0_p = Pp[:, self.p0_mask, :].mean(dim=1)
            e_p1_p = Pp[:, self.p1_mask, :].mean(dim=1)
            e_p0_r = Pr[:, self.p0_mask, :].mean(dim=1)
            e_p1_r = Pr[:, self.p1_mask, :].mean(dim=1)

            ratio_p = torch.log((e_p0_p + self.eps) / (e_p1_p + self.eps))  # [B, T]
            ratio_r = torch.log((e_p0_r + self.eps) / (e_p1_r + self.eps)).detach()  # [B, T]

            l_nasal_paired = (
                F.huber_loss(ratio_p, ratio_r, reduction="none", delta=0.50) * vm
            ).sum() / vm_sum

            std_p, valid_b = self._weighted_std(ratio_p, vm, self.eps)
            std_r, _ = self._weighted_std(ratio_r, vm, self.eps)
            std_r = std_r.detach()
            l_nasal_std = (
                F.huber_loss(std_p, std_r, reduction="none", delta=0.50) * valid_b
            ).sum() / valid_b.sum().clamp(min=1.0)

            if T >= 2:
                flux_p = ratio_p[:, 1:] - ratio_p[:, :-1]
                flux_r = ratio_r[:, 1:] - ratio_r[:, :-1]
                fstd_p, valid_fp = self._weighted_std(flux_p, vm_pair, self.eps)
                fstd_r, _ = self._weighted_std(flux_r, vm_pair, self.eps)
                fstd_r = fstd_r.detach()
                l_nasal_flux = (
                    F.huber_loss(fstd_p, fstd_r, reduction="none", delta=0.25) * valid_fp
                ).sum() / valid_fp.sum().clamp(min=1.0)
            else:
                l_nasal_flux = yp.new_zeros(())

            total = (
                self.w_cep * l_cep
                + self.w_dcep * l_dcep
                + self.w_env * l_env
                + self.w_nasal_paired * l_nasal_paired
                + self.w_nasal_std * l_nasal_std
                + self.w_nasal_flux * l_nasal_flux
            )

            diag = {
                "tract_cep": l_cep.detach(),
                "tract_dcep": l_dcep.detach(),
                "tract_env": l_env.detach(),
                "nasal_a1p0_paired": l_nasal_paired.detach(),
                "nasal_a1p0_std_err": (std_p - std_r).detach().abs().mean(),
                "nasal_flux_std_err": l_nasal_flux.detach(),
                "nasal_ratio_std_pred": std_p.detach().mean(),
                "nasal_ratio_std_ref": std_r.detach().mean(),
                "tract_total": total.detach(),
            }
            return total, diag


def _self_test() -> None:
    torch.manual_seed(2026)
    sr = 48_000
    n = sr  # 1.0 s
    t = torch.arange(n, dtype=torch.float32) / float(sr)

    # Synthetic voiced utterance with time-varying velopharyngeal nasal murmur (300 Hz)
    # and dynamic formant/anti-formant (1050 Hz & 2400 Hz)
    f0 = 210.0 + 25.0 * torch.sin(2.0 * math.pi * 2.0 * t)
    phase = torch.cumsum(2.0 * math.pi * f0 / float(sr), dim=0)
    nasal_mod = 0.5 + 0.5 * torch.sin(2.0 * math.pi * 3.5 * t)
    anti_mod = 1.0 - 0.65 * nasal_mod
    y_ref = (
        0.35 * nasal_mod * torch.sin(phase * 1.5)  # ~315 Hz nasal murmur P0
        + 0.30 * anti_mod * torch.sin(phase * 5.0)  # ~1050 Hz A1/P1 region
        + 0.20 * torch.sin(phase * 11.0)            # ~2310 Hz F2/F3
    ).unsqueeze(0)

    loss_fn = VocalTractNasalFormantLoss(sr=sr)

    # 1. Exact identity minimum == 0.0
    yp_id = y_ref.clone().requires_grad_(True)
    l_id, diag_id = loss_fn(yp_id, y_ref)
    assert float(l_id.item()) < 1e-6, f"Identity loss not ~0: {l_id.item()}"
    print(f"[PASS 1/4] Identity minimum = {float(l_id.item()):.3e} (diag_total={float(diag_id['tract_total'].item()):.3e})")

    # 2. Sensitivity to nasalization flattening & formant blur
    # 2a. Static/flat nasalization (removes dynamic velopharyngeal port modulation)
    y_static_nasal = (
        0.35 * 0.5 * torch.sin(phase * 1.5)
        + 0.30 * 0.675 * torch.sin(phase * 5.0)
        + 0.20 * torch.sin(phase * 11.0)
    ).unsqueeze(0)
    l_nasal, diag_nasal = loss_fn(y_static_nasal, y_ref)
    assert float(l_nasal.item()) > 0.05, f"Weak nasalization sensitivity: {l_nasal.item()}"
    assert float(diag_nasal["nasal_a1p0_std_err"].item()) > 0.10, diag_nasal

    # 2b. Formant blur (heavy spectral/temporal low-pass smoothing)
    kern = torch.ones(1, 1, 65) / 65.0
    y_blur = F.conv1d(F.pad(y_ref.unsqueeze(1), (32, 32), mode="reflect"), kern).squeeze(1)
    l_blur, diag_blur = loss_fn(y_blur, y_ref)
    assert float(l_blur.item()) > 0.10, f"Weak formant blur sensitivity: {l_blur.item()}"
    assert float(diag_blur["tract_env"].item()) > 0.05, diag_blur
    print(
        f"[PASS 2/4] Sensitivity verified: static_nasal={float(l_nasal.item()):.4f} "
        f"(std_err={float(diag_nasal['nasal_a1p0_std_err'].item()):.4f}), "
        f"formant_blur={float(l_blur.item()):.4f} (env={float(diag_blur['tract_env'].item()):.4f})"
    )

    # 3. Silence safety (all-zero tensors & silent pred vs voiced ref -> zero NaNs, finite grads!)
    z_pred = torch.zeros(2, n, requires_grad=True)
    z_ref = torch.zeros(2, n)
    l_sil, _ = loss_fn(z_pred, z_ref)
    l_sil.backward()
    assert torch.isfinite(l_sil) and float(l_sil.item()) == 0.0, f"Silence loss bad: {l_sil.item()}"
    assert torch.isfinite(z_pred.grad).all(), "Non-finite grad on all-zero silence!"

    z_pred2 = torch.zeros(1, n, requires_grad=True)
    l_sil_vs_v, _ = loss_fn(z_pred2, y_ref)
    l_sil_vs_v.backward()
    assert torch.isfinite(l_sil_vs_v) and float(l_sil_vs_v.item()) > 0.0
    assert torch.isfinite(z_pred2.grad).all(), "Non-finite grad on silent pred vs voiced ref!"
    print(f"[PASS 3/4] Silence safety verified (sil_vs_sil={float(l_sil.item()):.1f}, sil_vs_voiced={float(l_sil_vs_v.item()):.4f}, 0 NaNs)")

    # 4. Finite nonzero gradients (including under autocast bfloat16 & with explicit vuv mask!)
    yp_pert = (y_ref + 0.05 * torch.randn_like(y_ref)).detach().requires_grad_(True)
    n_frames = 1 + (n - loss_fn.win) // loss_fn.hop
    vuv = torch.ones(1, n_frames)
    vuv[:, :10] = 0.0  # mixed unvoiced + voiced
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_pert, _ = loss_fn(yp_pert, y_ref, vuv=vuv)
    l_pert.backward()
    assert l_pert.dtype == torch.float32, f"Expected FP32 loss, got {l_pert.dtype}"
    assert torch.isfinite(l_pert) and torch.isfinite(yp_pert.grad).all()
    assert float(yp_pert.grad.norm().item()) > 0.0, "Zero gradient on perturbed speech!"
    print(f"[PASS 4/4] FP32 autocast-safe gradients verified (loss={float(l_pert.item()):.4f}, |g|={float(yp_pert.grad.norm().item()):.4f})")
    print("\nALL 4 VocalTractNasalFormantLoss SELF-TESTS PASSED!")


if __name__ == "__main__":
    _self_test()
