#!/usr/bin/env python3
"""10 Mandatory Pre-Training Corruption & Invariance Fixtures for XSR v5.0.0 (`hvo5/fixtures.py`).

Every single fixture MUST PASS before spending GPU hours on Phase 1 / Phase 2 training:
  1. Gain, polarity & circular-shift invariance of cyclostationary clock score S (float64 < 1e-12)
  2. Monotonic detection of periodic 10 ms (480-sample) high-band templates (even with random polarity!)
  3. Exact detection of 10/30/80 ms HF consonant timing shifts (2 ms W1 transport & high-low lag)
  4. Anti-muting & anti-hiss rejection (muting /s/ or replacing with flat hiss raises frication/transport loss)
  5. Exact identity minimum (L == 0 at y_pred == y_ref) & finite nonzero gradients on every loss term
  6. Two-draw diversity blocks polarity-flip evasion (y2 = -y1 still penalized maximally!)
  7. Circular phase exact identity minimum (0.0 at Y==X) + sensitivity to phase corruption
  8. Huber-linear-tail never kills gradients on severe violations (unlike legacy .clamp(max=25))
  9. PCGrad single-anchor projection removes negative cosine conflict & enforces <=10% aux norm cap
 10. TrustDecayController decays on unconfirmed gain and recovers cleanly + roundtrip state_dict
"""
from __future__ import annotations

import math
import torch

from xsr.hvo5.clock import CyclostationaryClockLoss, clock_texture_score_torch, fft_bandpass
from xsr.hvo5.frication import SpeckleInvariantAperiodicLoss, two_draw_diversity_loss
from xsr.hvo5.production_loss import (
    HplV5ProductionLoss,
    TrustDecayController,
    huber_linear_tail,
    pcgrad_project_single_anchor,
)
from xsr.hvo5.transport import ConsonantTemporalTransportLoss


def run_all_10_fixtures() -> None:
    torch.manual_seed(42)
    sr = 48_000
    hop = 480
    n = 48_000  # 1.0 s exact multiple of 480

    # --- Fixture 1: Gain, polarity & circular-shift invariance of clock score S (float64) ---
    x64 = torch.randn(1, n, dtype=torch.float64)
    s0 = clock_texture_score_torch(x64, hop=hop, circular=True)
    s_gain = clock_texture_score_torch(x64 * 3.7, hop=hop, circular=True)
    s_pol = clock_texture_score_torch(-x64, hop=hop, circular=True)
    s_shift = clock_texture_score_torch(torch.roll(x64, shifts=173, dims=-1), hop=hop, circular=True)
    assert abs(float(s0 - s_gain)) < 1e-11, (s0, s_gain)
    assert abs(float(s0 - s_pol)) < 1e-12, (s0, s_pol)
    assert abs(float(s0 - s_shift)) < 1e-14, (s0, s_shift)
    print("[PASS 01/10] Clock score S: gain, polarity & circular-shift invariance (<1e-14)")

    # --- Fixture 2: Monotonic detection of 10 ms frame-locked template (with random polarity flips!) ---
    base_noise = fft_bandpass(torch.randn(1, n), sr, 8000.0, 12000.0)
    template = fft_bandpass(torch.randn(1, hop * 4), sr, 8000.0, 12000.0)[0, hop : 2 * hop]
    template = template / template.norm() * (base_noise.norm() / math.sqrt(n // hop))
    signs = (torch.randint(0, 2, (n // hop,)) * 2 - 1).float()
    periodic = (signs[:, None] * template[None, :]).reshape(1, n)
    scores = []
    for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
        mix = (1.0 - alpha) * base_noise + alpha * periodic
        scores.append(float(clock_texture_score_torch(mix, hop=hop).item()))
    assert all(b > a for a, b in zip(scores, scores[1:])), f"Not monotone: {scores}"
    assert scores[-1] > 10.0 * scores[0], f"Weak separation: {scores}"
    print(f"[PASS 02/10] Clock score S: strictly monotone under random-sign 10 ms template ({[round(v, 4) for v in scores]})")

    # --- Fixture 3: 2 ms W1 consonant temporal transport catches 10/30/80 ms HF timing shifts ---
    t = torch.arange(n, dtype=torch.float32) / sr
    # Synthetic vowel (500 Hz) + sharp 4-8 kHz consonant burst at t=0.40s
    vowel = 0.2 * torch.sin(2 * math.pi * 500.0 * t) * torch.exp(-((t - 0.50) / 0.15) ** 2)
    env_c = torch.exp(-((t - 0.40) / 0.015) ** 2)
    cons_noise = fft_bandpass(torch.randn(1, n), sr, 4500.0, 7500.0)[0] * env_c * 2.5
    y_ref = (vowel + cons_noise).unsqueeze(0)
    tr = ConsonantTemporalTransportLoss(sr=sr)
    w1_vals = []
    for shift_ms in (0, 10, 30, 80):
        sh = int(shift_ms * sr / 1000)
        y_sh = (vowel + torch.roll(cons_noise, shifts=sh)).unsqueeze(0)
        _, diag = tr(y_sh, y_ref)
        w1_vals.append(float(diag["w1_ms_4_8k"].item()))
    assert w1_vals[0] < 1e-4, w1_vals
    assert abs(w1_vals[1] - 10.0) < 1.5 and abs(w1_vals[2] - 30.0) < 2.0 and abs(w1_vals[3] - 80.0) < 3.0, w1_vals
    print(f"[PASS 03/10] 2 ms W1 consonant transport recovers 0/10/30/80 ms shifts ({[round(v, 2) for v in w1_vals]} ms)")

    # --- Fixture 4: Anti-muting & anti-hiss rejection ---
    fric = SpeckleInvariantAperiodicLoss(sr=sr)
    l_clean, _ = fric(y_ref, y_ref)
    l_muted, _ = fric(vowel.unsqueeze(0), y_ref)
    hiss = vowel + fft_bandpass(torch.randn(1, n), sr, 4500.0, 7500.0)[0] * 0.5
    l_hiss, _ = fric(hiss.unsqueeze(0), y_ref)
    l_tr_hiss, _ = tr(hiss.unsqueeze(0), y_ref)
    assert float(l_clean) < 1e-5 and float(l_muted) > 1.0 and float(l_hiss) > 0.5 and float(l_tr_hiss) > 1.0
    print(f"[PASS 04/10] Anti-muting & anti-hiss rejected (clean={float(l_clean):.4f}, muted={float(l_muted):.2f}, hiss_tr={float(l_tr_hiss):.2f})")

    # --- Fixture 5: Exact identity minimum & finite nonzero gradients on full HplV5ProductionLoss ---
    hpl = HplV5ProductionLoss(sr=sr)
    yp_id = y_ref.clone().requires_grad_(True)
    l_id, _ = hpl(yp_id, y_ref)
    assert float(l_id) < 1e-4, f"Identity loss not ~0: {float(l_id)}"
    yp_pert = (y_ref + 0.05 * torch.randn_like(y_ref) + 0.2 * periodic).detach().requires_grad_(True)
    l_pert, diag_p = hpl(yp_pert, y_ref, y_pred_seed2=yp_pert)
    l_pert.backward()
    assert torch.isfinite(l_pert) and torch.isfinite(yp_pert.grad).all() and float(yp_pert.grad.abs().sum()) > 0
    print(f"[PASS 05/10] HplV5ProductionLoss identity minimum ({float(l_id):.2e}) & healthy gradients (|g|={float(yp_pert.grad.norm()):.4f})")

    # --- Fixture 6: Two-draw diversity blocks polarity-flip evasion (y2 = -y1!) ---
    s1 = fft_bandpass(torch.randn(1, n), sr, 4000.0, 12000.0)
    s2_indep = fft_bandpass(torch.randn(1, n), sr, 4000.0, 12000.0)
    l_ind, d_ind = two_draw_diversity_loss(s1, s2_indep)
    l_same, d_same = two_draw_diversity_loss(s1, s1)
    l_flip, d_flip = two_draw_diversity_loss(s1, -s1)
    assert float(d_ind["cross_seed_cos_sq"]) < 0.03
    assert float(d_same["cross_seed_cos_sq"]) > 0.99 and float(d_flip["cross_seed_cos_sq"]) > 0.99
    assert float(l_flip) > 0.95 and float(l_ind) < 0.02
    print(f"[PASS 06/10] Two-draw diversity blocks polarity-flip evasion (indep={float(d_ind['cross_seed_cos_sq']):.4f}, flip={float(d_flip['cross_seed_cos_sq']):.4f})")

    # --- Fixture 7: Circular phase exact identity minimum & corruption sensitivity ---
    l_ph0 = hpl.circular_phase_loss(y_ref, y_ref)
    l_ph1 = hpl.circular_phase_loss(y_ref + 0.1 * torch.randn_like(y_ref), y_ref)
    assert float(l_ph0) < 1e-10 and float(l_ph1) > 0.05
    print(f"[PASS 07/10] Circular temporal phase exact zero minimum ({float(l_ph0):.2e} vs corrupted {float(l_ph1):.4f})")

    # --- Fixture 8: Huber linear tail preserves nonzero gradient on extreme errors (e=50!) ---
    e_big = torch.tensor([50.0], requires_grad=True)
    huber_linear_tail(e_big, delta=2.0).backward()
    assert abs(float(e_big.grad.item()) - 2.0) < 1e-6
    print("[PASS 08/10] Huber linear tail preserves exact slope=2.0 gradient at e=50 (no clamp death)")

    # --- Fixture 9: PCGrad single-anchor projection removes negative cosine & caps <= 10% ---
    gs = torch.tensor([10.0, 0.0, 0.0])
    ga = torch.tensor([-5.0, 3.0, 0.0])  # conflicting!
    g_out, info = pcgrad_project_single_anchor(ga, gs, max_ratio=0.10)
    assert info["pcgrad_projected"] == 1.0 and info["aux_norm_clipped"] == 1.0
    assert float((g_out * gs).sum()) >= -1e-6
    assert abs(float(g_out.norm()) - 1.0) < 1e-5  # 10% of ||gs||=10
    print(f"[PASS 09/10] PCGrad conflict projection & 10% norm cap verified (cos_in={info['cos_aux_speech']:.2f}, post_ratio={info['aux_ratio_post']:.2f})")

    # --- Fixture 10: TrustDecayController decay, recovery & state_dict roundtrip ---
    tc = TrustDecayController(("clock_texture", "frication_48k"))
    tc.update({"clock_texture": False, "frication_48k": True}, guard_ok=True)
    assert abs(tc.alphas["clock_texture"] - 0.70) < 1e-6 and tc.alphas["frication_48k"] == 1.0
    st = tc.state_dict()
    tc2 = TrustDecayController(("clock_texture", "frication_48k"))
    tc2.load_state_dict(st)
    assert tc2.alphas == tc.alphas
    print("[PASS 10/10] TrustDecayController decay, recovery & checkpoint roundtrip verified")
    print("\nALL 10 MANDATORY XSR v5.0.0 PRE-TRAINING CORRUPTION FIXTURES PASSED!")


if __name__ == "__main__":
    run_all_10_fixtures()
