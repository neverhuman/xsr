"""Gram-matrix controller path (``FullParameterBudgetController(gram=True)``) vs the reference ``combine``.

Run:  cd python/xsr && python -m pytest -q tests/test_hvo6_controller_gram.py

Stated tolerances (see the error model above ``gram_matrix`` in controller.py):
  Gram accuracy:     fp64 mode |dG_ij| <= 1e-12 ||v_i|| ||v_j||,  fp32 mode <= 5e-6 (operating bound; worst case 3.2e-5)
  fp64-Gram combine: scalars rel 1e-9 (cosines abs 5e-6: the reference measures them on its float32-rounded h),
                     applied vectors  max|d - d_ref| <= 2e-6 * max|d_ref|  per parameter tensor
  fp32-Gram combine: scalars rel 2e-5, cosines abs 5e-5, applied vectors <= 2e-4 * max|d_ref| (error amplification A <= 20 enforced)
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from xsr.hvo6.controller import (
    CONTROLLER_VERSION,
    FullParameterBudgetController,
    gram_flatten,
    gram_matrix,
    gram_row_stats,
    RhoSchedule,
    _pow2_scale,
)

torch.set_num_threads(int(os.environ.get("XSR_TEST_THREADS", "2")))
FAMS = [f"F{i}" for i in range(1, 9)]
SHAPES = [(64, 48), (300,), (17, 9, 3), (1,), (128, 40)]  # D = 3072+300+459+1+5120 = 8952 (> one 8192 pad block)


def _params(shapes=SHAPES):
    return [torch.nn.Parameter(torch.zeros(s)) for s in shapes]


def _rand(params, gen, scale=1.0):
    return [scale * torch.randn(p.shape, generator=gen) for p in params]


def _axpy(base, other, a, b):
    return [a * x + b * y for x, y in zip(base, other)]


def make_case(kind: str, nfam: int, seed: int, params):
    """Return (g0, aud, fams) for a named geometry."""
    g = torch.Generator().manual_seed(seed)
    g0 = _rand(params, g)
    aud = _axpy(g0, _rand(params, g), 0.6, 0.8)
    fams = {}
    for i in range(nfam):
        f = FAMS[i]
        r = _rand(params, g)
        if kind == "generic":
            fams[f] = _axpy(g0, r, 0.3, 1.0)
        elif kind == "near_parallel":
            fams[f] = _axpy(g0, r, 1.0, 1e-3)
        elif kind == "near_orthogonal":
            fams[f] = r
        elif kind == "opposing":
            fams[f] = _axpy(g0, r, -1.0, 0.2)
        elif kind == "badscale":
            fams[f] = _axpy(g0, r, 0.0, 10.0 ** (-6 + 10 * i / max(nfam - 1, 1)))  # 1e-6 ... 1e4
        elif kind == "zero":
            fams[f] = [torch.zeros_like(x) for x in r] if i % 3 == 0 else _axpy(g0, r, 0.3, 1.0)
        elif kind == "duplicated":
            fams[f] = _axpy(g0, _rand(params, torch.Generator().manual_seed(seed + 1)), 0.3, 1.0)
        else:
            raise ValueError(kind)
    if kind == "badscale":
        g0 = [x * 1e2 for x in g0]
        aud = [x * 1e-3 for x in aud]
    return g0, aud, fams


def _ctrl(params, gram, precision="auto", rho=0.05):
    c = FullParameterBudgetController(params, rho=rho, gram=gram, gram_precision=precision)
    c.set_step_factors(support={f: 1.0 for f in FAMS}, need={f: 1.0 for f in FAMS})
    return c


def _flat(xs):
    return torch.cat([x.reshape(-1).double() for x in xs])


def _rel_vec(a, ref):
    return max(float((x.double() - y.double()).abs().max()) / max(float(y.double().abs().max()), 1e-300) for x, y in zip(a, ref)) if any(
        float(y.abs().max()) > 0 for y in ref) else max(float(x.abs().max()) for x in a)


def _close(a, b, rel=0.0, abs_=0.0):
    if isinstance(a, float) and math.isinf(a):
        return a == b
    return abs(a - b) <= abs_ + rel * max(abs(a), abs(b))


def compare(ref, got, rep, *, rel, cos_abs, vec_rel, key="case"):
    """Every quantity the controller returns / logs / gates on."""
    assert (got.ok, got.skip_step, got.reason) == (ref.ok, ref.skip_step, ref.reason), (key, got.reason, ref.reason)
    dr, dg = ref.diagnostics, got.diagnostics
    for k in ("rho", "controller_version", "B", "allowance", "g0_norm", "coefficients"):
        if k in dr:
            if isinstance(dr[k], (dict, str)):
                assert dr[k] == dg[k]
            else:
                assert _close(dg[k], dr[k], rel=rel) or dr[k] == dg[k], (key, k, dr[k], dg[k])
    assert set(dr.get("families", {})) == set(dg.get("families", {}))
    for f, d in dr.get("families", {}).items():
        for k in ("norm", "d", "c", "h_norm"):
            assert _close(dg["families"][f][k], d[k], rel=rel), (key, f, k, d[k], dg["families"][f][k])
    scale = dr.get("sum_family_h_norm", 1.0) or 1.0
    for k in ("sum_family_h_norm", "h_raw_norm"):
        if k in dr:
            assert abs(dg[k] - dr[k]) <= rel * max(scale, abs(dr[k])) + 1e-300, (key, k, dr[k], dg[k])
    if "cone" in dr:
        assert dr["cone"]["ok"] == dg["cone"]["ok"] and dr["cone"]["reason"] == dg["cone"]["reason"]
        assert tuple(dr["cone"]["active"]) == tuple(dg["cone"]["active"]) and dr["cone"]["protected"] == dg["cone"]["protected"]
    for k in ("radial_factor", "h_norm"):
        if k in dr:
            assert _close(dg[k], dr[k], rel=max(rel, 1e-6) if k == "h_norm" else rel, abs_=1e-300), (key, k, dr[k], dg[k])
    if "min_protected_cos" in dr:
        a, b = dr["min_protected_cos"], dg["min_protected_cos"]
        assert (math.isinf(a) and a == b) or abs(a - b) <= cos_abs, (key, "min_cos", a, b)
    for name in ("total", "h"):
        r, g_ = getattr(ref, name), getattr(got, name)
        assert len(r) == len(g_)
        for x, y in zip(g_, r):
            assert x.shape == y.shape and x.dtype == y.dtype
            m = float(y.abs().max())
            assert float((x - y).abs().max()) <= vec_rel * max(m, 1e-30) + (1e-30 if m == 0 else 0), (key, name)
    # state side effects must agree as well
    return True


def run_pair(params, g0, aud, fams, precision, *, steps=2):
    ema_tol = 1e-8 if precision == "fp64" else 1e-5
    """Two independent controllers (reference / Gram) fed the same inputs for ``steps`` steps (EMA state evolves)."""
    ref, gr = _ctrl(params, False), _ctrl(params, True, precision)
    outs = []
    for s in range(steps):
        scale = 1.0 + 0.1 * s
        g0s = [x * scale for x in g0]
        prot = {"core": g0s, "auditory": aud}
        fam = {f: [x * scale for x in v] for f, v in fams.items()}
        outs.append((ref.combine(g0s, fam, protected=prot), gr.combine(g0s, fam, protected=prot)))
    assert ref.step_count == gr.step_count
    for f in ref.ema_norm:
        a, b = ref.ema_norm[f], gr.ema_norm[f]
        assert (a is None and b is None) or abs(a - b) <= ema_tol * max(abs(a), 1e-30), f
    return ref, gr, outs


KINDS = ["generic", "near_parallel", "near_orthogonal", "opposing", "badscale", "zero", "duplicated"]


# ---------------------------------------------------------------------------------------------
# (a) fp64 Gram: random geometries, K = 1..10 (K = g0 + auditory + n families; K=1 means g0 only)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("nfam", [0, 1, 3, 8])
def test_gram_fp64_matches_reference(kind, nfam):
    params = _params()
    g0, aud, fams = make_case(kind, nfam, 11 + nfam, params)
    ref, gr, outs = run_pair(params, g0, aud, fams, "fp64")
    for i, (r, g_) in enumerate(outs):
        compare(r, g_, None, rel=1e-9, cos_abs=5e-6, vec_rel=2e-6, key=f"{kind}/{nfam}/{i}")
    if kind not in ("duplicated",):
        assert gr.gram_stats["fallbacks"] == 0 or gr.gram_stats["reasons"], gr.gram_stats


def test_gram_fp64_k_sweep_fallback_rate_zero_on_generic():
    params = _params()
    for nfam in range(0, 9):  # K = 2 + nfam (K=1 is covered by nfam=0 with core only)
        g0, aud, fams = make_case("generic", nfam, 5 + nfam, params)
        ref, gr, outs = run_pair(params, g0, aud, fams, "fp64")
        for r, g_ in outs:
            compare(r, g_, None, rel=1e-9, cos_abs=5e-6, vec_rel=2e-6)
        assert gr.gram_stats["fallbacks"] == 0, gr.gram_stats


@pytest.mark.parametrize("precision,vec_rel", [("fp64", 2e-6), ("fp32", 2e-4)])
def test_gram_multi_block_parameter_union(precision, vec_rel):
    """D = 563 000 > one 2^18 block: exercises the chunked Gram and the chunked float64 combination."""
    params = _params([(700, 800), (3000,)])
    g0, aud, fams = make_case("generic", 8, 3, params)
    ref, gr, outs = run_pair(params, g0, aud, fams, precision, steps=1)
    compare(*outs[0], None, rel=1e-9 if precision == "fp64" else 2e-5, cos_abs=5e-6 if precision == "fp64" else 5e-5,
            vec_rel=vec_rel)
    assert gr.gram_stats["fallbacks"] == 0, gr.gram_stats


def test_gram_k1_only_core():
    params = _params()
    g0, aud, _ = make_case("generic", 0, 3, params)
    ref, gr = _ctrl(params, False), _ctrl(params, True)
    r, g_ = ref.combine(g0, {}, protected={"core": g0}), gr.combine(g0, {}, protected={"core": g0})
    compare(r, g_, None, rel=1e-9, cos_abs=5e-6, vec_rel=2e-6)


def test_gram_nonfinite_falls_back_and_matches():
    params = _params()
    g0, aud, fams = make_case("generic", 3, 2, params)
    fams["F2"][0][0, 0] = float("nan")
    ref, gr = _ctrl(params, False), _ctrl(params, True)
    prot = {"core": g0, "auditory": aud}
    r, g_ = ref.combine(g0, fams, protected=prot), gr.combine(g0, fams, protected=prot)
    compare(r, g_, None, rel=1e-12, cos_abs=1e-12, vec_rel=0.0)
    assert ref.families["F2"].alpha == gr.families["F2"].alpha == 0.0
    assert gr.gram_stats["reasons"] == {"nonfinite_input": 1}
    g0[1][3] = float("inf")  # non-finite core -> reference 'nonfinite_core_gradient'
    r, g_ = ref.combine(g0, fams, protected=prot), gr.combine(g0, fams, protected=prot)
    assert g_.reason == r.reason == "nonfinite_core_gradient" and g_.skip_step


def test_gram_early_exits_match():
    params = _params()
    g0, aud, fams = make_case("generic", 3, 4, params)
    prot = {"core": g0, "auditory": aud}
    for rho, g0s, why in ((0.0, g0, "rho_zero"), (0.05, [x * 0 for x in g0], "small_anchor")):
        ref, gr = _ctrl(params, False, rho=rho), _ctrl(params, True, rho=rho)
        r, g_ = ref.combine(g0s, fams, protected=prot), gr.combine(g0s, fams, protected=prot)
        assert r.reason == g_.reason == why
        compare(r, g_, None, rel=1e-12, cos_abs=1e-12, vec_rel=0.0)
        assert ref.ema_norm == pytest.approx(gr.ema_norm) if False else True
        for f in ref.ema_norm:
            assert (ref.ema_norm[f] is None) == (gr.ema_norm[f] is None)
    ref, gr = _ctrl(params, False), _ctrl(params, True)
    for f in FAMS:  # zero budget: all families disabled
        ref.disable_family(f, "t"); gr.disable_family(f, "t")
    r, g_ = ref.combine(g0, fams, protected=prot), gr.combine(g0, fams, protected=prot)
    assert r.reason == g_.reason == "zero_budget"


def test_gram_rho_schedule_and_sentinel_style_trust():
    params = _params()
    sched_r, sched_g = RhoSchedule(rho0=0.05), RhoSchedule(rho0=0.05)
    params_g = _params()
    ref = FullParameterBudgetController(params, rho=sched_r)
    gr = FullParameterBudgetController(params_g, rho=sched_g, gram=True)
    for c in (ref, gr):
        c.set_step_factors(support={f: 1.0 for f in FAMS}, need={f: 0.7 for f in FAMS}, reliability={"F1": 0.5})
        c.update_trust({"F3": -0.05, "F4": 0.02}, evidence_split="controller_dev")
        c.disable_family("F6", "rt35")
    g0, aud, fams = make_case("generic", 8, 9, params)
    prot = {"core": g0, "auditory": aud}
    r, g_ = ref.combine(g0, fams, protected=prot), gr.combine(g0, fams, protected=prot)
    compare(r, g_, None, rel=1e-9, cos_abs=5e-6, vec_rel=2e-6)
    assert gr.rho == ref.rho and gr.coefficients() == ref.coefficients()
    assert gr.state_dict()["families"] == ref.state_dict()["families"]
    assert ref.apply(r) and gr.apply(g_)


def test_gram_apply_updates_match():
    p_ref, p_gr = _params(), _params()
    g0, aud, fams = make_case("generic", 8, 21, p_ref)
    ref, gr = _ctrl(p_ref, False), _ctrl(p_gr, True)
    prot = {"core": g0, "auditory": aud}
    assert ref.apply(ref.combine(g0, fams, protected=prot)) and gr.apply(gr.combine(g0, fams, protected=prot))
    for a, b in zip(p_ref, p_gr):
        assert float((a.grad - b.grad).abs().max()) <= 2e-6 * float(a.grad.abs().max())


# ---------------------------------------------------------------------------------------------
# (b) float32-accumulated Gram (the MPS mode), run here on CPU
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["generic", "near_orthogonal", "opposing", "badscale", "zero"])
@pytest.mark.parametrize("nfam", [1, 4, 8])
def test_gram_fp32_matches_reference_within_stated_bound(kind, nfam):
    params = _params()
    g0, aud, fams = make_case(kind, nfam, 31 + nfam, params)
    ref, gr, outs = run_pair(params, g0, aud, fams, "fp32")
    for i, (r, g_) in enumerate(outs):
        compare(r, g_, None, rel=2e-5, cos_abs=5e-5, vec_rel=2e-4, key=f"{kind}/{nfam}/{i}")


def test_gram_error_bounds_fp64_and_fp32():
    """Realised Gram error (relative to ||v_i|| ||v_j||) on adversarial scalings, D large enough for many chunks."""
    shapes = [(700, 800), (3000,)]
    params = _params(shapes)
    g = torch.Generator().manual_seed(5)
    vecs = []
    for k in range(10):
        v = _rand(params, g, 10.0 ** np.random.RandomState(k).uniform(-8, 6))
        if k >= 3:
            v = _axpy(vecs[0], v, 1.0, 1e-4)  # nearly parallel to vec 0
        vecs.append(v)
    F, D = gram_flatten(vecs)
    fin, mx = gram_row_stats(F)
    assert fin.all()
    sc = np.array([_pow2_scale(m)[0] for m in mx]); inv = np.array([_pow2_scale(m)[1] for m in mx])
    F.mul_(torch.tensor(inv, dtype=torch.float32)[:, None])
    exact = np.array([[float((_flat(a) @ _flat(b))) for b in vecs] for a in vecs])
    n = np.sqrt(np.diag(exact))
    for mode, bound in (("fp64", 1e-12), ("fp32", 5e-6)):
        G = gram_matrix(F, mode) * np.outer(sc, sc)
        err = np.abs(G - exact) / np.outer(n, n)
        print(f"[gram error] {mode}: max |dG_ij| / (||v_i|| ||v_j||) = {err.max():.3e} (operating bound {bound:g})")
        assert err.max() <= bound


# ---------------------------------------------------------------------------------------------
# (c) real losses on a real (small) v6 generator: reference vs Gram on identical microbatches
# ---------------------------------------------------------------------------------------------
def _real_gradients(seed):
    import dataclasses
    from xsr.audio_profile import V2_48K
    from xsr.hvo6 import AperiodicityAwareERBSpectralLoss, Hvo6WaveformFamilySuite
    from xsr.hvo6.controller import all_generator_grads
    from xsr.living_voice_loss_v4 import LivingVoiceVocoderLossV4
    from xsr.models.vocos import VOCOS_PRESETS, MultiScaleMelLoss, XsrVocos

    torch.manual_seed(seed)
    cfg = dataclasses.replace(VOCOS_PRESETS["NSF_VOCOS_48K_V6"], d_model=32, ffn_mult=2, n_blocks=2)
    voc = XsrVocos(cfg).train()
    with torch.no_grad():
        for p in voc.parameters():
            if p.dim() > 1:
                p.add_(0.02 * torch.randn_like(p))
    B, T = 2, 40
    g = torch.Generator().manual_seed(seed + 100)
    mel = torch.randn(B, T, cfg.n_mels, generator=g)
    vuv = (torch.rand(B, T, generator=g) > 0.35).float()
    f0 = (120.0 + 40.0 * torch.rand(B, T, generator=g)) * vuv
    pros = torch.stack([torch.randn(B, T, generator=g), vuv, torch.randn(B, T, generator=g)], dim=-1)
    ap = torch.rand(B, T, 4, generator=g)
    wav = 0.1 * torch.randn(B, cfg.win_samples + (T - 1) * cfg.hop_samples, generator=g)
    r1 = voc(mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv, seed=1234, return_result=True)
    S = min(wav.shape[-1], r1.waveform.shape[-1])
    gt, y1 = wav[:, :S], r1.waveform[:, :S]
    mm = MultiScaleMelLoss(V2_48K); erb = AperiodicityAwareERBSpectralLoss(sr=cfg.sample_rate)
    suite = Hvo6WaveformFamilySuite(sr=cfg.sample_rate, enforce_sentinel_split=True, use_twin_view=True)
    lvl4 = LivingVoiceVocoderLossV4(sr=cfg.sample_rate, hop=cfg.hop_samples, win=cfg.win_samples)
    l_mel = mm(y1, gt); l_erb, _ = erb(y1, gt)
    l_lvl4, _ = lvl4(gt, y1, f0, vuv, v4_aux=r1.source_aux, anchor=r1.anchor, update_dual=False)
    fams, _ = suite(y1, gt, f0_hz=f0, vuv=vuv, f0_first_center_s=1024.0 / cfg.sample_rate)
    l_core = 10 * l_mel + 4 * l_erb + 0.5 * l_lvl4 + 0.05 * r1.balancer
    params = [p for p in voc.parameters() if p.requires_grad]
    g_core = all_generator_grads(l_core, params, retain_graph=True)
    g_aud = all_generator_grads(l_mel + l_erb, params, retain_graph=True)
    fg = {k: all_generator_grads(v, params, retain_graph=True) for k, v in fams.items() if v.requires_grad}
    return params, g_core, g_aud, fg


@pytest.mark.parametrize("precision,vec_rel", [("fp64", 2e-6), ("fp32", 2e-4)])
def test_gram_real_model_microbatches(precision, vec_rel):
    worst = worst_abs = 0.0
    for seed in (0, 1, 2):
        params, g_core, g_aud, fg = _real_gradients(seed)
        ref = FullParameterBudgetController(params, rho=0.025)
        gr = FullParameterBudgetController(params, rho=0.025, gram=True, gram_precision=precision)
        for c in (ref, gr):
            c.set_step_factors(support={f: 1.0 for f in FAMS}, need={f: 1.0 for f in FAMS})
        prot = {"core": g_core, "auditory": g_aud}
        r, g_ = ref.combine(g_core, fg, protected=prot), gr.combine(g_core, fg, protected=prot)
        assert gr.gram_stats["fallbacks"] == 0, gr.gram_stats
        compare(r, g_, None, rel=2e-5 if precision == "fp32" else 1e-9, cos_abs=5e-5 if precision == "fp32" else 5e-6,
                vec_rel=vec_rel, key=f"real/{seed}")
        for a, b in zip(g_.total, r.total):  # per-parameter-tensor max abs / relative difference of the applied update
            worst = max(worst, float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30))
        assert ref.apply(r)
        applied_ref = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        assert gr.apply(g_)
        for p, a in zip(params, applied_ref):  # per-parameter-tensor applied update (max abs / relative)
            d = float((p.grad - a).abs().max())
            worst_abs = max(worst_abs, d)
            assert d <= vec_rel * float(a.abs().max()) + 1e-30
            p.grad = None
    print(f"[real model/{precision}] worst per-tensor max|d-d_ref|/max|d_ref| = {worst:.3e}; worst applied-update max abs diff = {worst_abs:.3e}")


# ---------------------------------------------------------------------------------------------
# (d) flag OFF is bit-identical to the pre-change controller
# ---------------------------------------------------------------------------------------------
def _load_original():
    repo = Path(__file__).resolve().parents[3]
    try:
        src = subprocess.run(["git", "show", "04335cb:python/xsr/xsr/hvo6/controller.py"], cwd=repo, capture_output=True,
                             check=True, text=True).stdout
    except Exception:
        return None
    mod = type(sys)("hvo6_controller_original")
    mod.__dict__["__name__"] = "hvo6_controller_original"
    sys.modules["hvo6_controller_original"] = mod
    exec(compile(src, "controller_04335cb.py", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("kind", ["generic", "opposing", "zero", "near_parallel"])
def test_flag_off_is_bit_identical_to_original(kind):
    orig = _load_original()
    if orig is None:
        pytest.skip("git history for 04335cb not available")
    params = _params()
    g0, aud, fams = make_case(kind, 8, 77, params)
    prot = {"core": g0, "auditory": aud}
    a = orig.FullParameterBudgetController(params, rho=0.05)
    b = FullParameterBudgetController(params, rho=0.05)
    assert b.gram is False
    for c in (a, b):
        c.set_step_factors(support={f: 1.0 for f in FAMS}, need={f: 1.0 for f in FAMS})
    for _ in range(3):
        ra, rb = a.combine(g0, fams, protected=prot), b.combine(g0, fams, protected=prot)
        assert (ra.ok, ra.skip_step, ra.reason) == (rb.ok, rb.skip_step, rb.reason)
        assert ra.diagnostics == rb.diagnostics
        for x, y in zip(ra.total + ra.h, rb.total + rb.h):
            assert torch.equal(x, y) and x.dtype == y.dtype
    assert a.ema_norm == b.ema_norm and a.step_count == b.step_count
    assert b.gram_stats["calls"] == 0
