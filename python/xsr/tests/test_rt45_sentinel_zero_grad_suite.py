"""RT-45 / RT-33: the sentinel zero-gradient guarantee, checked on the *whole* suite output.

``Hvo6WaveformFamilySuite.forward`` (all eight families, the F2 two-draw kernel term, the F5 SWD /
shrinkage-covariance terms, twin_view on) is run once with *test-only taps* installed.  A tap adds a
zero-valued leaf tensor to a feature where it is produced (only on the generated side, never on the
detached reference, otherwise the reference-minus-generated difference would cancel it).  The total
training loss ``sum_f share_f * F_f`` must then satisfy, for every sentinel feature of
``SENTINEL_PARTITION_V6``:

  * ``d total / d leaf == 0`` exactly, and
  * adding ``h`` to the feature leaves the loss unchanged (finite difference, bit-for-bit),

while active features show non-zero dependence (negative control, so a blind harness cannot pass).

Taps are applied by patching module-level feature functions inside the test only; production code is
untouched.  Five sentinel terms are computed inline (no function boundary to tap: ``F1/kurtosis``,
``F3/lag``, ``F4/delta2``, ``F6/freq``, ``F7/effort``).  For every sentinel and active term a
*term-level* check complements the feature taps: the autograd graph of the total loss is
differentiated with respect to the term tensor itself (captured via the ``aux`` entry it feeds).
"""
from __future__ import annotations

import contextlib
import copy
from unittest import mock

import pytest
import torch

from xsr.hvo6 import NOMINAL_FAMILY_SHARES, SENTINEL_PARTITION_V6, Hvo6WaveformFamilySuite
from xsr.hvo6 import coupling as cp
from xsr.hvo6 import source as src
from xsr.hvo6 import stochastic as st
from xsr.hvo6 import tract as tr

SR = 48_000
N = 24_000          # 0.5 s


def _signals():
    """Voiced harmonic first half, unvoiced HF noise (fricative-like) second half, plus a breathy tail."""
    g = torch.Generator().manual_seed(11)
    t = torch.arange(N) / SR
    out = []
    for seed, f0 in ((0, 120.0), (1, 135.0), (2, 128.0)):
        gg = torch.Generator().manual_seed(100 + seed)
        voiced = sum(torch.sin(2 * torch.pi * f0 * k * t + 0.3 * k) / k for k in range(1, 40)) * 0.08
        voiced = voiced + 0.004 * torch.randn(N, generator=gg)
        noise = torch.randn(N, generator=gg)
        # crude high-pass: first difference twice -> energy at 4-20 kHz
        hf = noise - torch.cat([torch.zeros(1), noise[:-1]])
        hf = (hf - torch.cat([torch.zeros(1), hf[:-1]])) * 0.12
        w = (t >= 0.25).float()
        out.append(voiced * (1 - w) + hf * w)
    return out[0][None], out[1][None], out[2][None]


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    s_ref, s_hat, s_d2 = _signals()
    y = torch.cat([s_ref, s_ref.flip(-1) * 0.9], 0)                 # batch 2 (breath-diversity needs B>=2)
    xh = torch.cat([s_hat, s_hat.flip(-1) * 0.8], 0)
    x2 = torch.cat([s_d2, s_d2.flip(-1) * 0.7], 0)
    T = N // 480
    vuv = torch.zeros(2, T)
    vuv[0, : T // 2] = 1.0
    vuv[1, T // 2:] = 1.0                                            # second item: flipped, so voiced late
    suite = Hvo6WaveformFamilySuite(sr=SR, enforce_sentinel_split=True, max_consec_nonfinite=3).train()
    return {"suite": suite, "x": xh, "y": y, "x2": x2, "vuv": vuv}


# ------------------------------------------------------------------------------------------------
# term capture (test only): maps each family's ``aux`` entry back to the grad-carrying tensor it came from
# ------------------------------------------------------------------------------------------------
class _DetachRecorder:
    def __init__(self):
        self.pairs: list[tuple[torch.Tensor, torch.Tensor]] = []        # (detached copy, source)

    def install(self, stack: contextlib.ExitStack):
        orig = torch.Tensor.detach
        rec = self

        def detach(self_, *a, **k):
            out = orig(self_, *a, **k)
            if self_.numel() == 1:
                rec.pairs.append((out, self_))
            return out

        stack.enter_context(mock.patch.object(torch.Tensor, "detach", detach))

    def source_of(self, detached: torch.Tensor):
        for d, s in reversed(self.pairs):
            if d is detached:
                return s
        return None


FAMILY_MODULES = {"F1": "f1_source", "F2": "f2_fric", "F3": "f3_events", "F4": "f4_tract", "F5": "f5_coupling",
                  "F6": "f6_phase", "F7": "f7_breath", "F8": "f8_clock"}


def _install_term_capture(stack, suite, terms: dict, rec: _DetachRecorder):
    rec.install(stack)

    def wrap_aux(fam, mod):
        orig = mod.forward

        def fwd(*a, **k):
            loss, aux = orig(*a, **k)
            for key, v in aux.items():
                s = rec.source_of(v) if isinstance(v, torch.Tensor) else None
                if s is not None:
                    terms[f"{fam}/{key}"] = s
            return loss, aux
        stack.enter_context(mock.patch.object(mod, "forward", fwd))

    for fam, attr in FAMILY_MODULES.items():
        wrap_aux(fam, getattr(suite, attr))

    def wrap_term(name, owner, attr, is_module=True):
        orig = getattr(owner, "forward" if is_module else attr)

        def fn(*a, **k):
            out = orig(*a, **k)
            terms[name] = out[0] if isinstance(out, tuple) else out
            return out
        stack.enter_context(mock.patch.object(owner, "forward" if is_module else attr, fn))

    wrap_term("F5/swd", suite.f5_swd, "forward")
    wrap_term("F5/cov", suite.f5_cov, "forward")
    wrap_term("F2/two_draw", suite.f2_two_draw, "forward")
    wrap_term("F7/breath_div", suite.f7_breath_div, "forward")
    wrap_term("F3/onset_slope", suite, "_onset_slope_loss", is_module=False)
    wrap_term("F3/closure_floor", suite, "_closure_floor_loss", is_module=False)


# ------------------------------------------------------------------------------------------------
# feature taps (test only)
# ------------------------------------------------------------------------------------------------
def _gen_only(out: torch.Tensor, leaf: torch.Tensor) -> torch.Tensor:
    """Add the leaf to generated-side features only (those carrying grad); the reference is detached."""
    return out + leaf if out.requires_grad else out


def _install_feature_taps(stack, suite, leaves: dict):
    def tap_fn(mod, name, leaf_key):
        orig = getattr(mod, name)
        stack.enter_context(mock.patch.object(mod, name, lambda *a, **k: _gen_only(orig(*a, **k), leaves[leaf_key])))

    def tap_dict_fn(mod, name, mapping):                       # mapping: dict key -> leaf key
        orig = getattr(mod, name)

        def fn(*a, **k):
            out = dict(orig(*a, **k))
            for dk, lk in mapping.items():
                out[dk] = _gen_only(out[dk], leaves[lk])
            return out
        stack.enter_context(mock.patch.object(mod, name, fn))

    # F2 air features: used by FricationAirLoss AND by the two-draw texture embedding
    tap_dict_fn(st, "air_features", {k: f"F2/air/{k}" for k in st.AIR_SCALES})
    # F2/profile/diffuse: the diffuse context mask that weights the pooled profile (generated-side profile depends on it)
    orig_ctx = st.frication_contexts

    def ctx(*a, **k):
        out = dict(orig_ctx(*a, **k))
        out["diffuse"] = out["diffuse"] + leaves["F2/profile/diffuse"]
        return out
    stack.enter_context(mock.patch.object(st, "frication_contexts", ctx))
    tap_fn(src, "cepstral_peak_prominence", "F1/cpp")
    tap_fn(tr, "subglottal_dispersion", "F4/subglottal")
    tap_dict_fn(cp, "production_coupling_tensor", {"slow": "F5/pct", "fast": "F5/pct"})
    tap_fn(st, "envelope_prominence_db", "F8/prominence")
    tap_fn(st, "spectral_curvature_db", "F8/curvature")
    tap_fn(st, "cyclic_clock_score", "F8/clock")
    tap_fn(cp, "lagged_cross_moments", "F5/lagged")

    def tap_term(mod, leaf_key):
        orig = mod.forward

        def fwd(*a, **k):
            out = orig(*a, **k)
            if isinstance(out, tuple):
                return (out[0] + leaves[leaf_key],) + out[1:]
            return out + leaves[leaf_key]
        stack.enter_context(mock.patch.object(mod, "forward", fwd))

    tap_term(suite.f5_cov, "F5/cov")
    tap_term(suite.f5_swd, "F5/swd")
    tap_term(suite.f2_two_draw, "F2/two_draw")


SENTINEL_TAPS = ("F1/cpp", "F2/air/air_slope_db_oct", "F2/air/scint", "F2/profile/diffuse", "F4/subglottal",
                 "F5/pct", "F5/cov", "F8/prominence", "F8/curvature")
ACTIVE_TAPS = ("F2/air/air_ratio_db", "F2/air/edge_ridge_db", "F2/air/roughness_db", "F2/air/comod",
               "F8/clock", "F5/lagged", "F5/swd", "F2/two_draw")
ALL_TAPS = SENTINEL_TAPS + ACTIVE_TAPS
TERM_LEVEL_ONLY = ("F1/kurtosis", "F3/lag", "F4/delta2", "F6/freq", "F7/effort")


def _run(setup, leaf_values: dict | None = None, *, capture: bool = False, suite=None):
    suite = copy.deepcopy(setup["suite"] if suite is None else suite)                                   # identical bank/kernel state each run
    torch.manual_seed(1234)                                                  # identical twin_view draw
    leaves = {k: torch.tensor(float((leaf_values or {}).get(k, 0.0)), requires_grad=True) for k in ALL_TAPS}
    x = setup["x"].clone().requires_grad_(True)
    x2 = setup["x2"].clone().requires_grad_(True)
    terms: dict[str, torch.Tensor] = {}
    with contextlib.ExitStack() as stack:
        _install_feature_taps(stack, suite, leaves)
        if capture:
            _install_term_capture(stack, suite, terms, _DetachRecorder())
        fams, diag = suite(x, setup["y"], f0_hz=None, vuv=setup["vuv"], wav_syn_draw2=x2, speed=1.5,
                           f0_first_center_s=1024.0 / SR)
    total = sum(NOMINAL_FAMILY_SHARES[k] * v for k, v in fams.items() if k in NOMINAL_FAMILY_SHARES)
    assert diag["nonfinite_drops_total"] == 0.0 and len(fams) == 8
    return total, fams, leaves, terms


@pytest.fixture(scope="module")
def base(setup):
    total, fams, leaves, terms = _run(setup, capture=True)
    keys = list(ALL_TAPS)
    grads = torch.autograd.grad(total, [leaves[k] for k in keys], allow_unused=True, retain_graph=True)
    tg = {}
    for name, t in terms.items():
        if t.requires_grad:
            g, = torch.autograd.grad(total, t, allow_unused=True, retain_graph=True)
        else:
            g = None
        tg[name] = g
    return {"total": float(total), "fams": {k: float(v) for k, v in fams.items()},
            "leaf_grad": dict(zip(keys, grads)), "term_grad": tg, "terms": terms}


def _zero(g) -> bool:
    return g is None or int(torch.count_nonzero(g)) == 0


@pytest.mark.parametrize("name", SENTINEL_TAPS)
def test_sentinel_feature_has_zero_gradient_and_no_finite_difference_effect(setup, base, name):
    assert _zero(base["leaf_grad"][name]), f"loss depends on sentinel feature {name}: grad={base['leaf_grad'][name]}"
    total, fams, _, _ = _run(setup, {name: 0.05})
    assert float(total) == base["total"], f"perturbing sentinel {name} changed the loss by {float(total) - base['total']:.3e}"
    assert {k: float(v) for k, v in fams.items()} == base["fams"]


@pytest.mark.parametrize("name", ACTIVE_TAPS)
def test_negative_control_active_feature_depends(setup, base, name):
    g = base["leaf_grad"][name]
    assert g is not None and float(g.abs()) > 1e-6, f"harness blind to active feature {name}: grad={g}"
    total, _, _, _ = _run(setup, {name: 0.05})
    assert abs(float(total) - base["total"]) > 1e-7


def test_two_draw_term_is_covered_and_depends_on_generated_draws(setup, base):
    # the two-draw branch ran (a tap on its output has coefficient 0.5 * F2 share) ...
    assert abs(float(base["leaf_grad"]["F2/two_draw"]) - 0.5 * NOMINAL_FAMILY_SHARES["F2"]) < 1e-6
    # ... and the F2 family loss is different with and without the second draw
    suite = copy.deepcopy(setup["suite"])
    torch.manual_seed(1234)
    f_no, _ = suite(setup["x"], setup["y"], vuv=setup["vuv"], speed=1.5, f0_first_center_s=1024.0 / SR)
    assert float(f_no["F2"]) != base["fams"]["F2"]


def test_every_partition_term_is_checked_at_term_level(base):
    """Fail closed: each term of the pinned partition must have been captured (no vacuous pass)."""
    all_terms = [t for d in SENTINEL_PARTITION_V6.values() for kind in ("active", "sentinel") for t in d[kind]]
    missing = [t for t in all_terms if t not in base["term_grad"]]
    assert not missing, f"terms not captured by the harness: {missing}"
    for fam, d in SENTINEL_PARTITION_V6.items():
        for t in d["sentinel"]:
            assert _zero(base["term_grad"][t]), f"total loss depends on sentinel term {t}"
        for t in d["active"]:
            g = base["term_grad"][t]
            assert g is not None and float(g.abs().max()) > 0.0, f"active term {t} carries no weight in the total"


def test_term_level_only_sentinels_are_in_the_partition():
    sent = {t for d in SENTINEL_PARTITION_V6.values() for t in d["sentinel"]}
    assert set(TERM_LEVEL_ONLY) <= sent


# ------------------------------------------------------------------------------------------------
# liveness control for the sentinel taps themselves: with the split OFF the sentinel terms are trained,
# so every tap / captured term must then show non-zero dependence.  A tap that could not see a leak
# would be exposed here.
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def unsplit(setup):
    s2 = dict(setup)
    s2["suite"] = Hvo6WaveformFamilySuite(sr=SR, enforce_sentinel_split=False).train()
    total, fams, leaves, terms = _run(s2, capture=True)
    keys = list(SENTINEL_TAPS)
    grads = dict(zip(keys, torch.autograd.grad(total, [leaves[k] for k in keys], allow_unused=True, retain_graph=True)))
    tg = {}
    for name in TERM_LEVEL_ONLY:
        g, = torch.autograd.grad(total, terms[name], allow_unused=True, retain_graph=True)
        tg[name] = g
    return {"leaf_grad": grads, "term_grad": tg}


@pytest.mark.parametrize("name", SENTINEL_TAPS)
def test_taps_are_live_when_the_split_is_off(unsplit, name):
    g = unsplit["leaf_grad"][name]
    assert g is not None and float(g.abs()) > 1e-6, f"tap {name} cannot see a trained feature"


@pytest.mark.parametrize("name", TERM_LEVEL_ONLY)
def test_term_capture_is_live_when_the_split_is_off(unsplit, name):
    g = unsplit["term_grad"][name]
    assert g is not None and float(g.abs().max()) > 0.0, f"term capture for {name} cannot see a trained term"
