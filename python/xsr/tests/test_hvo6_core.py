"""Lane 1 hvo6 core: identity, FP64 finite-difference, silence / full-scale, complexity and
behavioural tests for every differentiable core loss."""
from __future__ import annotations

import math
import resource
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import torch

torch.set_num_threads(min(8, torch.get_num_threads()))

import xsr.hvo6 as H  # noqa: E402
from xsr.hvo6 import auditory, contracts, coupling, events, phase, source, stochastic, tract  # noqa: E402

SR = 48_000
T = int(0.4 * SR)


# --------------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------------
def synth_voice(seed: int = 0, T: int = T, f0: float = 150.0, burst_s: float = 0.17, dtype=torch.float64) -> torch.Tensor:
    """Harmonic vowel / stop closure + burst / fricative / vowel, peak 0.5, ``[T]``."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T, dtype=torch.float64) / SR
    f = f0 * 2 ** (0.08 * torch.sin(2 * math.pi * 2.0 * t))
    ph = torch.cumsum(2 * math.pi * f / SR, 0)
    vow = sum((0.3 / h) * torch.sin(h * ph + 0.3 * h) for h in range(1, 40))
    n = torch.randn(T, generator=g, dtype=torch.float64)
    y = 1e-4 * n.clone()
    def seg(a, b):
        return slice(int(a * SR), int(b * SR))
    y[seg(0.0, 0.12)] += vow[seg(0.0, 0.12)]
    y[seg(0.12, burst_s)] = 1e-5 * n[seg(0.12, burst_s)]
    b0 = int(burst_s * SR)
    y[b0: b0 + int(0.005 * SR)] += 0.4 * n[b0: b0 + int(0.005 * SR)]
    hp = source.highpass(n[None], 4000.0)[0]
    y[seg(burst_s + 0.01, 0.27)] += 0.15 * hp[seg(burst_s + 0.01, 0.27)]
    y[seg(0.27, 0.4)] += vow[seg(0.27, 0.4)][: len(y[seg(0.27, 0.4)])]
    y = y / y.abs().max() * 0.5
    return y.to(dtype)


@pytest.fixture(scope="module")
def ref64() -> torch.Tensor:
    return torch.stack([synth_voice(0), synth_voice(1, f0=180.0)])


def _loss_factories():
    """name -> callable(y_hat, y) -> scalar loss; all reference-driven (FD-consistent)."""
    erb = auditory.AperiodicityAwareERBSpectralLoss(masking=False)
    erb_mask = auditory.AperiodicityAwareERBSpectralLoss(masking=True)
    src = source.GlottalSourceLoss()
    fric = stochastic.FricationAirLoss()
    clock = stochastic.MaskedCyclicClockExcessLoss()
    trans = events.PerEventConsonantTransportLoss()
    breath = events.BreathAndRespiratoryLoss()
    trc = tract.VocalTractLoss()
    cpl = coupling.ProductionCouplingLoss()
    ph = phase.GuardedCircularPhaseLoss()
    rate = stochastic.SpeedInvarianceRateLoss()
    return {
        "erb": lambda a, b: erb(a, b)[0],
        "erb_masked": lambda a, b: erb_mask(a, b)[0],
        "F1_source": lambda a, b: src(a, b)[0],
        "F2_frication": lambda a, b: fric(a, b)[0],
        "F8_clock": lambda a, b: clock(a, b)[0],
        "F8_rate": lambda a, b: rate(a, b)[0],
        "F3_transport": lambda a, b: trans(a, b)[0],
        "F3_onset_slope": lambda a, b: events.onset_slope_loss(a, b),
        "F7_breath": lambda a, b: breath(a, b)[0],
        "F4_tract": lambda a, b: trc(a, b)[0],
        "F5_coupling": lambda a, b: cpl(a, b)[0],
        "F6_phase": lambda a, b: ph(a, b)[0],
    }


LOSSES = _loss_factories()
# erb_masked uses audibility weights that depend on the (detached) model error by design, so it
# is excluded from the finite-difference check only.
FD_LOSSES = [k for k in LOSSES if k != "erb_masked"]


# --------------------------------------------------------------------------------------------------
# (a) identity
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(LOSSES))
def test_identity_zero_loss_zero_grad(name, ref64):
    y = ref64
    yh = y.clone().requires_grad_(True)
    loss = LOSSES[name](yh, y)
    (g,) = torch.autograd.grad(loss, yh, allow_unused=True)
    g = torch.zeros_like(yh) if g is None else g
    assert abs(float(loss)) < 1e-10, f"{name}: identity loss {float(loss)}"
    assert float(g.abs().max()) < 1e-9, f"{name}: identity grad {float(g.abs().max())}"


# --------------------------------------------------------------------------------------------------
# (b) FP64 central finite-difference directional derivative
# --------------------------------------------------------------------------------------------------
def _fd_check(fn, x: torch.Tensor, h: float = 1e-6, seed: int = 0) -> tuple[float, float, float]:
    x = x.detach().clone().requires_grad_(True)
    loss = fn(x)
    (g,) = torch.autograd.grad(loss, x)
    v = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed), dtype=x.dtype)
    v = v / v.norm()
    an = float((g * v).sum())
    with torch.no_grad():
        fd = (float(fn(x + h * v)) - float(fn(x - h * v))) / (2 * h)
    rel = abs(fd - an) / max(abs(fd), abs(an), 1e-12)
    return rel, fd, an


@pytest.mark.parametrize("name", FD_LOSSES)
def test_fp64_directional_derivative(name, ref64):
    y = ref64
    yh0 = y + 0.01 * torch.randn(y.shape, generator=torch.Generator().manual_seed(7), dtype=y.dtype)
    rel, fd, an = _fd_check(lambda a: LOSSES[name](a, y), yh0)
    assert math.isfinite(an) and abs(an) > 0, f"{name}: zero/non-finite directional derivative"
    assert rel < 1e-3, f"{name}: rel err {rel:.2e} (fd {fd:.6e}, an {an:.6e})"


def test_fp64_directional_derivative_distribution_losses():
    g = torch.Generator().manual_seed(0)
    zr = torch.randn(24, 6, generator=g, dtype=torch.float64)
    z0 = zr + 0.3 * torch.randn(24, 6, generator=g, dtype=torch.float64)
    utt = torch.arange(24) % 6
    mmd = coupling.ConditionalBiasedRBFMMDLoss(6).double()
    mmd.freeze(zr)
    rel, *_ = _fd_check(lambda z: mmd(z, zr, utt, utt)[0], z0)
    assert rel < 1e-3
    sw = coupling.SlicedW2Loss(6, n_projections=16, bank_size=0).double()
    rel, *_ = _fd_check(lambda z: sw(z, zr, update_bank=False)[0], z0)
    assert rel < 1e-3
    td = stochastic.TargetAnchoredTwoDrawKernelLoss(6).double()
    td.freeze(zr)
    z2 = zr - 0.2
    rel, *_ = _fd_check(lambda z: td(z, z2, zr)[0], z0)
    assert rel < 1e-3
    pdc = coupling.PairedDifferenceCalibrationLoss()
    rel, *_ = _fd_check(lambda z: pdc(z, zr)[0], z0)
    assert rel < 1e-3
    bd = events.BatchBreathDiversityLoss(target=0.5)
    S0 = torch.randn(1, 20, generator=g, dtype=torch.float64) + 0.3 * torch.randn(6, 20, generator=g, dtype=torch.float64)
    rel, *_ = _fd_check(lambda s: bd(s)[0], S0)
    assert rel < 1e-3


def test_fp64_directional_derivative_primitives():
    x0 = torch.randn(3, 50, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    for fn in (lambda x: contracts.pseudo_huber(x, 0.5).sum(),
               lambda x: contracts.safe_atan2(x[0], x[1]).sum(),
               lambda x: contracts.safe_log_power(x * x).sum(),
               lambda x: contracts.safe_stft_power(x, 16, 4).sum(),
               lambda x: contracts.deadzone_huber(x, 0.3, 0.5).sum()):
        rel, *_ = _fd_check(fn, x0)
        assert rel < 1e-3


# --------------------------------------------------------------------------------------------------
# (c) silence and full scale
# --------------------------------------------------------------------------------------------------
def _full_scale(T: int = T) -> torch.Tensor:
    t = torch.arange(T, dtype=torch.float64)
    sq = torch.sign(torch.sin(2 * math.pi * 220.0 * t / SR))
    sq[sq == 0] = 1.0
    return torch.stack([sq, -sq])


@pytest.mark.parametrize("name", list(LOSSES))
@pytest.mark.parametrize("case", ["silence_vs_silence", "silence_vs_voice", "voice_vs_silence", "fullscale_vs_voice",
                                  "fullscale_vs_fullscale"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_silence_and_full_scale_are_finite(name, case, dtype, ref64):
    z = torch.zeros_like(ref64)
    fs = _full_scale()
    a, b = {
        "silence_vs_silence": (z, z), "silence_vs_voice": (z, ref64), "voice_vs_silence": (ref64, z),
        "fullscale_vs_voice": (fs, ref64), "fullscale_vs_fullscale": (fs, fs),
    }[case]
    yh = a.to(dtype).clone().requires_grad_(True)
    loss = LOSSES[name](yh, b.to(dtype))
    (g,) = torch.autograd.grad(loss, yh, allow_unused=True)
    assert torch.isfinite(loss).all(), f"{name}/{case}: loss {loss}"
    assert g is None or bool(torch.isfinite(g).all()), f"{name}/{case}: non-finite gradient"


def test_primitives_at_zero_have_finite_zero_grads():
    z = torch.zeros(2, 400, dtype=torch.float32, requires_grad=True)
    P = contracts.safe_stft_power(z, 64, 16)
    (g,) = torch.autograd.grad(P.sum() + contracts.safe_log_power(P).sum(), z)
    assert torch.isfinite(g).all() and float(g.abs().max()) == 0.0
    re = torch.zeros(5, requires_grad=True)
    im = torch.zeros(5, requires_grad=True)
    out = contracts.safe_atan2(im, re)
    gr, gi = torch.autograd.grad(out.sum(), (re, im))
    assert torch.isfinite(gr).all() and torch.isfinite(gi).all() and float(gr.abs().max()) == 0.0


def test_regularized_lpc_on_digital_silence():
    fr = torch.zeros(4, 7, 960, requires_grad=True)
    a, ac = source.regularized_lpc(fr, 18)
    assert torch.isfinite(a).all() and float(a.abs().max()) == 0.0
    (g,) = torch.autograd.grad(a.sum(), fr)
    assert torch.isfinite(g).all()
    k = source.lp_residual_kurtosis(torch.zeros(1, 9600, requires_grad=True))
    assert torch.isfinite(k).all()


def test_nccf_is_finite_and_bounded():
    x = torch.zeros(1, 4000)
    x[0, 2000:] = 1e-20
    r = source.nccf(x, 480, 80, 200)
    assert torch.isfinite(r).all()
    v = torch.randn(1, 8000)
    r = source.nccf(v, 480, 80, 300)
    assert float(r.abs().max()) <= 1.0 + 1e-4


def test_cycle_perturbation_guards():
    x = torch.zeros(9600, requires_grad=True)
    out = source.cycle_perturbation(x, torch.full((40,), 150.0), torch.zeros(40))
    assert float(out["n_cycles"]) == 0.0
    out["jitter_med_pct"].backward()
    y = synth_voice(0)[: int(0.12 * SR)].requires_grad_(True)
    post = source.log_f0_posterior(y[None].detach())
    st = source.cycle_perturbation(y, 2 ** post["log2f0"][0], post["voicing"][0])
    assert float(st["n_cycles"]) >= 4
    for v in st.values():
        assert torch.isfinite(v).all()
    assert source.sorted_quantile(torch.zeros(0), [0.5]).shape == (1,)


def test_f0_posterior_tracks_pitch(ref64):
    post = source.log_f0_posterior(ref64)
    v = post["voicing"][0]
    f0 = 2 ** post["log2f0"][0]
    voiced = v > 0.5
    assert int(voiced.sum()) > 20
    med = float(f0[voiced].median())
    assert 135 < med < 165, med


# --------------------------------------------------------------------------------------------------
# (d) complexity, timing, behaviour
# --------------------------------------------------------------------------------------------------
def test_masking_weights_match_bruteforce():
    g = torch.Generator().manual_seed(0)
    E = torch.rand(2, 37, 60, generator=g, dtype=torch.float64) ** 4
    Eh = E * (1 + 0.5 * torch.rand(2, 37, 60, generator=g, dtype=torch.float64))
    fc = auditory.erb_to_hz(torch.linspace(2, 38, 37, dtype=torch.float64))
    a = auditory.masking_weights(E, Eh, fc, 0.005)
    b = auditory.masking_weights_bruteforce(E, Eh, fc, 0.005)
    assert float((a - b).abs().max()) < 1e-9


def test_masking_weights_memory_is_linear():
    """B*K*K*N would be 1 x 1024 x 1024 x 3000 x 4 B = 12.6 GB; the two-sweep version uses MBs."""
    B, K, N = 1, 1024, 3000
    E = torch.rand(B, K, N)
    fc = auditory.erb_to_hz(torch.linspace(1.5, 40, K))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    w = auditory.masking_weights(E, E * 1.1, fc, 0.005)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert w.shape == (B, K, N)
    assert (after - before) * 1024 < 1.5e9
    assert time.time() - t0 < 30


def test_stft_cache_and_exact_timestamps(ref64):
    cache = auditory.SharedFP32STFTCache()
    assert cache.resolutions == ((120, 128, 30), (240, 256, 60), (480, 512, 120), (960, 1024, 240),
                                 (1920, 2048, 480), (3840, 4096, 960))
    for r in cache.resolutions:
        tr = cache.track(ref64, r)
        assert tr.first_center_s == 0.0 and tr.hop_s == r[2] / SR
        assert tr.n_frames == T // r[2] + 1
        assert torch.allclose(tr.values, contracts.safe_stft_power(ref64, r[1], r[2], r[0]))
    cache.power(ref64, cache.resolutions[0])
    assert cache.hits >= 1
    # the center=False offset is reported, not hidden
    tm = contracts.stft_track_timing(2048, 480, center=False)
    assert abs(tm["first_center_s"] - 1024 / SR) < 1e-12 and abs(tm["first_center_s"] * 1000 - 21.333) < 1e-3
    # a centred frame really is centred: an impulse at sample n*hop peaks in frame n
    x = torch.zeros(1, 48000)
    x[0, 480 * 37] = 1.0
    P = contracts.safe_stft_power(x, 2048, 480, 1920)
    assert int(P.sum(1).argmax()) == 37


def test_aperiodic_cells_are_texture_invariant():
    """Two independent noise draws: the aperiodicity-aware loss is much smaller than the plain
    per-cell loss (it does not ask the generator to copy one noise realisation)."""
    g = torch.Generator().manual_seed(3)
    a = 0.1 * torch.randn(1, 24000, generator=g)
    b = 0.1 * torch.randn(1, 24000, generator=g)
    aware = auditory.AperiodicityAwareERBSpectralLoss(peak_weight=0.0)
    plain = auditory.AperiodicityAwareERBSpectralLoss(peak_weight=0.0, ap_threshold=2.0)  # never smooths
    la, lp = float(aware(a, b)[0]), float(plain(a, b)[0])
    assert la < 0.6 * lp, (la, lp)


def test_true_peak_hinge():
    x = torch.full((1, 1000), 0.5, requires_grad=True)
    assert float(auditory.true_peak_hinge(x)) == 0.0
    y = torch.full((1, 1000), 0.99, requires_grad=True)
    l = auditory.true_peak_hinge(y)
    l.backward()
    assert float(l) > 0 and float(y.grad.sum()) > 0
    # inter-sample peak: a fs/4 sine sampled at +-45 deg has sample peak 0.707 < 0.75 (-2.5 dBFS)
    # but a true peak of 1.0, which only the oversampled hinge sees
    t = torch.arange(2000, dtype=torch.float64)
    s = torch.sin(2 * math.pi * 0.25 * t + math.pi / 4)[None]
    assert float(s.abs().max()) < 0.75
    assert float(auditory.true_peak_hinge(s)) > 0
    assert float(auditory.true_peak_hinge(s, oversample_factor=1)) == 0.0


def test_band_split_discriminator(ref64):
    d = auditory.BandSplitSpectralDiscriminator48k()
    logits, fmaps = d(ref64.float())
    assert len(logits) == 5 and len(fmaps) == 5
    lo = [e for e in d.edges]
    assert lo[0][0] == 0 and lo[-1][1] == 1025
    loss = auditory.discriminator_hinge_loss(logits, logits) + auditory.generator_hinge_loss(logits)
    assert torch.isfinite(loss)


def test_twin_view_is_non_circular():
    x = torch.zeros(2, 4800, dtype=torch.float64)
    x[:, -10] = 1.0                       # impulse near the end: roll would wrap it to the start
    x[:, 100] = 0.5
    g = torch.Generator().manual_seed(0)
    seen_pos = seen_neg = False
    for _ in range(40):
        (vh, vr), p = coupling.twin_view(x, x.clone(), generator=g, max_shift=480, return_params=True)
        s = p["shift"]
        assert torch.equal(vh, vr)
        assert vh.shape == x.shape
        if s > 0:
            seen_pos = True
            assert float(vh[:, :s].abs().max()) == 0.0        # zero pad, no wrapped content
            assert float(vh[:, s: s + 10].abs().max()) == 0.0  # nothing from the end appears at the start
            ratio = vh[:, 100 + s] / x[:, 100]
            assert torch.allclose(ratio.abs(), p["gain"][:, 0].abs())
        elif s < 0:
            seen_neg = True
            assert float(vh[:, s:].abs().max()) == 0.0
    assert seen_pos and seen_neg


def test_two_draw_kernel_allows_negative_and_penalises_collapse():
    zr = torch.zeros(4, 5, dtype=torch.float64)
    td = stochastic.TargetAnchoredTwoDrawKernelLoss(5).double()
    td.freeze(torch.randn(64, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    l_coincide, _ = td(zr.clone(), zr.clone(), zr)
    assert abs(float(l_coincide) + 1.0) < 1e-12          # exactly -1: never clamped at 0
    d = 0.3 * torch.ones(4, 5, dtype=torch.float64)
    l_collapsed, _ = td(zr + d, zr + d, zr)
    l_diverse, _ = td(zr + d, zr - d, zr)
    assert float(l_diverse) < float(l_collapsed)
    # target-anchored: far-from-reference draws cost more than draws near it
    l_far, _ = td(zr + 10, zr - 10, zr)
    assert float(l_far) > float(l_diverse)
    # gradient pushes two collapsed draws apart
    z1 = (zr + d).requires_grad_(True)
    z2 = (zr + d + 1e-3).requires_grad_(True)
    l, _ = td(z1, z2, zr)
    g1, g2 = torch.autograd.grad(l, (z1, z2))
    sep = ((z1 - z2).detach() * (g1 - g2)).sum()          # descent increases |z1 - z2|  <=> sep < 0
    assert float(sep) < 0


def test_per_event_transport_sensitive_to_10ms_shift(ref64):
    y = ref64[:1]
    on = events.detect_onsets(y)
    assert bool(on["valid"][0, 0]), "the synthetic stop release must be detected"
    assert abs(int(on["positions"][0, 0]) - int(0.17 * SR)) <= 2 * 48
    loss = events.PerEventConsonantTransportLoss()

    def shifted(ms):
        s = int(ms * SR / 1000)
        return torch.nn.functional.pad(y[:, : y.shape[-1] - s], (s, 0))

    vals = {ms: loss(shifted(ms), y, on["positions"], on["valid"])[1]["transport_ms"].item() for ms in (0, 2, 10)}
    assert vals[0] == 0.0
    assert vals[10] > 3 * vals[2] > 0, vals
    assert 4.0 < vals[10] < 30.0, vals        # high + low band W1, each ~ the shift in ms


def test_detect_onsets_vectorised_no_loop(ref64):
    import inspect
    src = inspect.getsource(events.detect_onsets)
    assert "for " not in src.split('"""')[-1]
    out = events.detect_onsets(torch.zeros(3, 2000))
    assert out["positions"].shape == (3, 16) and not bool(out["valid"].any())


def test_breath_diversity_gradient_reduces_correlation():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(1, 40, generator=g, dtype=torch.float64)
    S = (base + 0.02 * torch.randn(8, 40, generator=g, dtype=torch.float64)).requires_grad_(True)
    bd = events.BatchBreathDiversityLoss(target=0.85)
    loss, aux = bd(S)
    assert float(aux["mean_corr"]) > 0.97 and float(loss) > 0
    (gS,) = torch.autograd.grad(loss, S)
    S2 = (S - 0.05 * gS / gS.norm()).detach()
    _, aux2 = bd(S2)
    assert float(aux2["mean_corr"]) < float(aux["mean_corr"])
    # below the human target: no pressure at all
    D = torch.randn(8, 40, generator=g, dtype=torch.float64).requires_grad_(True)
    l0, _ = bd(D)
    assert float(l0) == 0.0


def test_soft_reset_effort_matches_recursion():
    g = torch.Generator().manual_seed(0)
    e = torch.rand(2, 50, generator=g, dtype=torch.float64)
    r = (torch.rand(2, 50, generator=g, dtype=torch.float64) > 0.8).double() * 0.9
    C = events.soft_reset_cumulative_effort(e, r)
    ref = torch.zeros_like(e)
    c = torch.zeros(2, dtype=torch.float64)
    for t in range(50):
        c = (1 - r[:, t]) * (c + e[:, t])
        ref[:, t] = c
    assert torch.allclose(C, ref, atol=1e-5)


def test_respiratory_states_are_exclusive(ref64):
    st = events.respiratory_state_masks(ref64)
    tot = sum(st[k] for k in events.RESP_STATES)
    assert float(tot.max()) <= 1.0 + 1e-6 and float(tot.min()) >= 0.0


def test_frication_contexts_enforce_reference_mask(ref64):
    ctx = stochastic.frication_contexts(ref64)
    assert float(ctx["any_frication"].max()) > 0.5      # the synthetic fricative is found
    zero = torch.zeros(2, 10)
    ctx0 = stochastic.frication_contexts(ref64, reference_mask=zero)
    for k in stochastic.CONTEXTS:
        assert float(ctx0[k].abs().max()) == 0.0
    yh = ref64 + 0.05 * torch.randn_like(ref64)
    l, _ = stochastic.FricationAirLoss()(yh, ref64, reference_mask=zero)
    assert float(l) == 0.0
    l1, _ = stochastic.FricationAirLoss()(yh, ref64)
    assert float(l1) > 0.0


def test_air_features_detect_12k_ridge():
    g = torch.Generator().manual_seed(0)
    n = 0.05 * torch.randn(1, 24000, generator=g, dtype=torch.float64)
    t = torch.arange(24000, dtype=torch.float64) / SR
    ridge = n + 0.02 * torch.sin(2 * math.pi * 11900 * t)[None]
    P0 = contracts.safe_stft_power(n, 2048, 480, 1920)
    P1 = contracts.safe_stft_power(ridge, 2048, 480, 1920)
    f0, f1 = stochastic.air_features(P0), stochastic.air_features(P1)
    assert float(f1["edge_ridge_db"]) > float(f0["edge_ridge_db"]) + 3.0
    prof, fc = stochastic.full_band_profile(P0)
    assert prof.shape[1] == 44 and float(fc[0]) == 2250.0 and float(fc[-1]) == 23750.0


def test_clock_excess_detects_frame_clock_and_is_one_sided():
    g = torch.Generator().manual_seed(0)
    n = 0.05 * torch.randn(1, 48000, generator=g, dtype=torch.float64)
    t = torch.arange(48000, dtype=torch.float64)
    clocked = n * (1 + 0.8 * torch.cos(2 * math.pi * t / 480))[None]
    um = torch.ones(1, 100, dtype=torch.float64)
    L = stochastic.MaskedCyclicClockExcessLoss()
    l_bad, aux = L(clocked, n, unvoiced_mask=um)
    l_good, _ = L(n.flip(-1), clocked, unvoiced_mask=um)    # less clocked than the reference -> no penalty
    assert float(aux["clock/480"]) > 0.1
    assert float(l_bad) > float(l_good)
    l_voiced, _ = L(clocked, n, unvoiced_mask=torch.zeros(1, 100, dtype=torch.float64))
    assert float(l_voiced) == 0.0                           # strictly unvoiced-gated


def test_phase_loss_is_zero_on_noise():
    g = torch.Generator().manual_seed(0)
    a = 0.1 * torch.randn(2, 19200, generator=g, dtype=torch.float64)
    b = (0.1 * torch.randn(2, 19200, generator=g, dtype=torch.float64)).requires_grad_(True)
    L = phase.GuardedCircularPhaseLoss()
    l, aux = L(b, a)
    (gb,) = torch.autograd.grad(l, b)
    assert float(l) == 0.0 and float(gb.abs().max()) == 0.0 and float(aux["gate_mass"]) == 0.0
    l2, _ = L(b, a, pairing=contracts.PairingType.SAME_TEXT_UNALIGNED)
    assert float(l2) == 0.0


def test_phase_loss_sees_voiced_phase_error(ref64):
    y = ref64[:1]
    X = torch.fft.rfft(y)
    k = torch.arange(X.shape[-1], dtype=torch.float64)
    yd = torch.fft.irfft(X * torch.exp(-1j * 2 * math.pi * k * 0.37 / y.shape[-1] * 40), y.shape[-1])
    l, aux = phase.GuardedCircularPhaseLoss()(yd, y)
    assert float(aux["gate_mass"]) > 0 and float(l) > 0


def test_lagged_moments_never_cross_boundaries():
    g = torch.Generator().manual_seed(0)
    S = torch.randn(2, 3, 200, generator=g, dtype=torch.float64)
    valid = torch.ones(2, 200, dtype=torch.float64)
    valid[:, 150:] = 0.0
    M1 = coupling.lagged_cross_moments(S, valid)
    S2 = S.clone()
    S2[..., 150:] = 1e6 * torch.randn(2, 3, 50, generator=g, dtype=torch.float64)
    M2 = coupling.lagged_cross_moments(S2, valid)
    assert torch.allclose(M1, M2, atol=1e-9)
    seg = torch.zeros(2, 200, dtype=torch.long)
    seg[:, 100:] = 1
    M3 = coupling.lagged_cross_moments(S, torch.ones(2, 200, dtype=torch.float64), segment_ids=seg)
    S4 = S.clone()
    S4[..., 100:] = S4[..., 100:].flip(-1)
    M4 = coupling.lagged_cross_moments(S4, torch.ones(2, 200, dtype=torch.float64), segment_ids=seg)
    assert M3.shape == (2, 6, 3, 3) and torch.isfinite(M4).all()


def test_state_tracks_and_pct(ref64):
    tr = coupling.physiological_state_tracks(ref64)
    assert tr.values.shape[:2] == (2, 12) and tr.channel_names == coupling.STATE_TRACK_NAMES
    assert tr.hop_s == 0.005 and tr.first_center_s == 0.0
    pct = coupling.production_coupling_tensor(tr.values, tr.valid_mask, speed=1.5, tremor_beta=0.0)
    assert set(pct) == {"slow", "fast"} and pct["slow"].shape == (2, 12, 12)
    assert torch.isfinite(pct["slow"]).all()


def test_mmd_support_guard_and_identity():
    g = torch.Generator().manual_seed(0)
    zr = torch.randn(32, 4, generator=g)
    mmd = coupling.ConditionalBiasedRBFMMDLoss(4)
    mmd.freeze(zr)
    utt = torch.arange(32) % 8
    l, aux = mmd(zr.clone(), zr, utt, utt)
    assert abs(float(l)) < 1e-5 and float(aux["supported"]) == 1
    l2, aux2 = mmd(zr[:5], zr, utt[:5], utt)
    assert float(l2) == 0.0 and float(aux2["supported"]) == 0
    l3, aux3 = mmd(zr, zr, torch.zeros(32, dtype=torch.long), utt)       # 1 utterance only
    assert float(aux3["supported"]) == 0
    l4, _ = mmd(zr + 2.0, zr, utt, utt)
    assert float(l4) > 0.05


def test_sliced_w2_bank_and_identity():
    g = torch.Generator().manual_seed(0)
    zr = torch.randn(64, 8, generator=g)
    sw = coupling.SlicedW2Loss(8, n_projections=128, bank_size=100)
    assert sw.directions.shape == (128, 8)
    l, _ = sw(zr.clone(), zr, update_bank=False)
    assert float(l) < 1e-10
    for _ in range(3):
        sw(zr + 1.0, zr)
    assert sw.bank.shape[0] == 100
    l2, _ = sw(zr + 1.0, zr)
    assert float(l2) > 0.5


def test_paired_difference_calibration():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(20000, 3, generator=g, dtype=torch.float64)
    b = torch.randn(20000, 3, generator=g, dtype=torch.float64)
    pdc = coupling.PairedDifferenceCalibrationLoss()
    l, aux = pdc(a, b)                                    # human-like: var(d) = 2
    assert float(l) < 0.01
    l0, _ = pdc(a, a.clone())                             # deterministic model
    assert abs(float(l0) - 1.0) < 1e-12


def test_speed_invariance_rate_loss(ref64):
    L = stochastic.SpeedInvarianceRateLoss()
    l0, _ = L(ref64, ref64)
    assert float(l0) == 0.0
    l1, _ = L(ref64 * 0.5, ref64)                         # level only: rate-invariant profile ignores level
    l2, _ = L(source.highpass(ref64, 3000.0), ref64)      # voice quality change
    assert float(l2) > float(l1)


def test_fp32_and_half_inputs_stay_fp32(ref64):
    yh = ref64.half().requires_grad_(True)
    l, _ = auditory.AperiodicityAwareERBSpectralLoss()(yh, ref64.half())
    assert l.dtype == torch.float32 and torch.isfinite(l)
    l.backward()
    assert torch.isfinite(yh.grad.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_core_losses(ref64):
    y = ref64.float().cuda()
    yh = (y + 0.01 * torch.randn_like(y)).requires_grad_(True)
    tot = 0.0
    for name in ("erb_masked", "F1_source", "F2_frication", "F6_phase", "F3_transport"):
        tot = tot + LOSSES[name](yh, y)
    tot.backward()
    assert torch.isfinite(tot) and torch.isfinite(yh.grad).all()


# --------------------------------------------------------------------------------------------------
# (e) contracts and package exports
# --------------------------------------------------------------------------------------------------
def test_contracts():
    assert contracts.FAMILY_IDS == ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
    assert [r.value for r in contracts.Route] == ["A", "B", "C", "D"]
    assert {p.value for p in contracts.PairingType} == {
        "sample_aligned", "event_aligned", "same_text_unaligned", "context_matched_unpaired",
        "same_plan_different_texture_seed", "same_seed_different_stream_schedule"}
    lp = contracts.LossPiece("x", "F2", torch.tensor(1.0), contracts.Route.ROUTE_D,
                             contracts.PairingType.SAME_PLAN_DIFFERENT_TEXTURE_SEED)
    assert lp.valid_event_count == 1 and lp.metadata == {}
    assert lp.owner == "F2" and lp.pairing_type == "two_draw" and lp.draws == ("A", "B")
    assert lp.ledger_entry().value == 1.0
    with pytest.raises(ValueError):
        contracts.LossPiece("x", "F9", torch.tensor(1.0), contracts.Route.ROUTE_A, contracts.PairingType.SAMPLE_ALIGNED)
    with pytest.raises(Exception):
        tr = contracts.FeatureTrack(torch.zeros(1, 3), 48000, 0.0, 0.01, 0.02, 0.02)
        tr.hop_s = 0.5  # frozen
    r = contracts.SynthesisTrainingResult(torch.zeros(2, 10), torch.tensor([10, 5]))
    assert r.valid_sample_mask().sum() == 15
    assert torch.allclose(contracts.sorted_quantile(torch.arange(11.0), [0.5, 0.9]), torch.tensor([5.0, 9.0]))


def test_losspiece_integrates_with_lane2_if_present():
    try:
        from xsr.hvo6 import production_loss as pl  # type: ignore
    except ImportError:
        pytest.skip("Lane 2 production_loss not on this branch")
    lp = contracts.LossPiece("x", "F1", torch.tensor(0.5), contracts.Route.ROUTE_A, contracts.PairingType.SAMPLE_ALIGNED)
    p = pl.LossPiece.from_any(lp)
    pl.HplV6ProductionLoss.validate_piece(p)


def test_package_exports():
    for name in H.LANE1_EXPORTS:
        assert hasattr(H, name), name


def test_package_imports_without_lane2_modules():
    root = Path(H.__file__).resolve().parents[2]
    code = textwrap.dedent(f"""
        import sys, importlib.abc
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name.startswith('xsr.hvo6.') and name.rsplit('.', 1)[-1] in {H.LANE2_MODULES!r}:
                    raise ImportError('blocked ' + name)
                return None
        sys.meta_path.insert(0, Block())
        sys.path.insert(0, {str(root)!r})
        import xsr.hvo6 as H
        assert not H.AVAILABLE_LANE2, H.AVAILABLE_LANE2
        assert all(hasattr(H, n) for n in H.LANE1_EXPORTS)
        print('ok')
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr
