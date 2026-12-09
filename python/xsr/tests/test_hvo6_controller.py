"""Tests for hvo6 controller / content / reference bank / production loss / audit (Lane 2)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xsr.hvo6.audit import AntiGoodhartSentinelAuditor, CorruptionBank
from xsr.hvo6.content import (
    CompleteSpanLatticeCTCLoss,
    DifferentiableResampler,
    FrozenRecognizer,
    PronunciationEntry,
    PronunciationLatticeBuilder,
    ctc_min_frames,
    ctc_sequence_log_prob,
)
from xsr.hvo6.controller import (
    NOMINAL_FAMILY_SHARES,
    CoreOnlyAdamWController,
    FullParameterBudgetController,
    GradientAccumulator,
    GradientBypassError,
    LossLedger,
    RhoSchedule,
    UnregisteredLossError,
    all_generator_grads,
    list_dot,
    list_norm,
    need_from_deficit,
    project_cone,
    project_cone_lists,
)
from xsr.hvo6.production_loss import HplV6ProductionLoss, LossPiece, PairingError
from xsr.hvo6.reference_bank import ReferenceBankV6, partition_dataset, stratified_sentinel_partition

torch.set_default_dtype(torch.float32)
FAMS = list(NOMINAL_FAMILY_SHARES)


# ======================================================================================
# (a) project_cone: analytical / failure fixtures + 600 randomized cases
# ======================================================================================
def _t(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float64))


def _check(h: np.ndarray, G: np.ndarray, out, kkt_bound: float = 1e-12) -> None:
    assert out.ok, out.reason
    v = out.vector.numpy()
    hn = float(np.linalg.norm(h))
    assert np.linalg.norm(v) <= hn * (1 + 5e-14) + 1e-300
    for key in ("stationarity", "primal", "dual", "complementarity", "gap"):
        assert out.kkt.get(key, 0.0) <= kkt_bound, (key, out.kkt)
    assert out.kkt.get("moreau", 0.0) < 1e-10
    if G.shape[1] and hn > 0:
        for j in range(G.shape[1]):
            gn = np.linalg.norm(G[:, j])
            if gn > 0:
                assert (G[:, j] / gn) @ (v / hn) >= -1e-12
        assert np.min(out.multipliers) >= 0
    again = project_cone(out.vector, _t(G))
    assert again.ok, again.reason
    assert np.linalg.norm(again.vector.numpy() - v) <= 2e-8 * max(hn, 1e-300)


KNOWN = [
    ([-2, 3], [[1], [0]], [0, 3]),
    ([-2, 3], [[1, 2, 1], [0, 0, 0]], [0, 3]),  # redundant normals
    ([-2, 3], [[1, -1], [0, 0]], [0, 3]),  # antagonistic normals
    ([-3, -4, 2], [[1, -1, 0], [0, 0, 1], [0, 0, 0]], [0, 0, 2]),
    ([-1, -1], [[1, -1], [0, 1]], [0, 0]),  # one-pass sequential PCGrad fails here
    ([-2, 3, 4], [[1, 0, 1], [0, 1, 1], [0, 0, 0]], [0, 3, 4]),
    ([0, 0], [[1, -1, 0], [0, 0, 1]], [0, 0]),
    ([-2, 3], np.zeros((2, 3)), [-2, 3]),
    ([-2, 3], np.zeros((2, 0)), [-2, 3]),
]


@pytest.mark.parametrize("h,G,expected", KNOWN)
def test_cone_known_fixtures(h, G, expected):
    h = np.asarray(h, dtype=float)
    G = np.asarray(G, dtype=float).reshape(h.size, -1)
    out = project_cone(_t(h), _t(G))
    _check(h, G, out)
    np.testing.assert_allclose(out.vector.numpy(), expected, rtol=1e-10, atol=1e-10)


def test_sequential_pcgrad_counterexample_is_not_reproduced():
    h = np.array([-1.0, -1.0])
    G = np.array([[1.0, -1.0], [0.0, 1.0]])
    # One pass of pairwise projection: after g1 then g2 the g1 constraint is violated again.
    x = h.copy()
    for j in range(2):
        g = G[:, j]
        if g @ x < 0:
            x = x - (g @ x) / (g @ g) * g
    assert min(G.T @ x) < -1e-9
    out = project_cone(_t(h), _t(G))
    assert out.ok and np.allclose(out.vector.numpy(), 0.0)


@pytest.mark.parametrize("eps", [1e-7, 1e-10, 1e-12])
def test_cone_ill_conditioned_fails_closed(eps):
    out = project_cone(_t([-1.0, -1.0]), _t([[1.0, -1.0], [0.0, eps]]))
    assert not out.ok and out.reason == "ill_conditioned_normals"
    assert torch.equal(out.vector, torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize("h,G", [([np.nan, 1], [[1], [0]]), ([1, 2], [[np.inf], [0]])])
def test_cone_nonfinite_fails_closed(h, G):
    out = project_cone(_t(h), _t(G))
    assert not out.ok and out.reason == "nonfinite_input"
    assert torch.equal(out.vector, torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize("h,G", [(np.zeros((2, 1)), np.zeros((2, 1))), (np.ones(2), np.zeros((2, 4)))])
def test_cone_contract_violations_raise(h, G):
    with pytest.raises(ValueError):
        project_cone(_t(h), _t(G))


def test_cone_fixture_count_is_16():
    assert len(KNOWN) + 3 + 2 + 2 == 16


def test_cone_600_randomized_cases():
    rng = np.random.default_rng(6102)
    max_kkt = 0.0
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for i in range(600):
        d = int(rng.integers(1, 41))
        k = int(rng.integers(1, 4))
        h = rng.normal(size=d)
        G = rng.normal(size=(d, k))
        if i % 9 == 0:
            G[:, -1] = 0
        if k > 1 and i % 11 == 0:
            G[:, 1] = G[:, 0]
        if k > 1 and i % 13 == 0:
            G[:, 1] = -G[:, 0]
        out = project_cone(_t(h), _t(G))
        if not out.ok:
            # Only the documented ill-conditioning guard may refuse a random case.
            assert out.reason == "ill_conditioned_normals", out.reason
            assert torch.count_nonzero(out.vector) == 0
            continue
        _check(h, G, out)
        max_kkt = max(max_kkt, out.kkt_error)
        counts[k] += 1
        # Positive rescaling of normals (incl. extreme 1e+-180) does not change the projection.
        factors = 10.0 ** rng.uniform(-180, 180, size=k)
        scaled = project_cone(_t(h), _t(G * factors))
        assert scaled.ok, scaled.reason
        np.testing.assert_allclose(scaled.vector.numpy(), out.vector.numpy(), rtol=1e-7, atol=1e-8)
        # Projection onto a cone commutes with positive scaling of h.
        hs = 10.0 ** float(rng.uniform(-90, 90))
        sh = project_cone(_t(h * hs), _t(G))
        assert sh.ok, sh.reason
        np.testing.assert_allclose(sh.vector.numpy() / hs, out.vector.numpy(), rtol=1e-7, atol=1e-8)
    assert max_kkt < 1e-12
    assert sum(counts.values()) >= 590 and all(counts[k] > 150 for k in (1, 2, 3))


def test_cone_list_api_matches_flat_and_returns_target_dtype():
    rng = np.random.default_rng(1)
    shapes = [(3, 4), (5,), (2, 2, 2)]
    D = sum(int(np.prod(s)) for s in shapes)
    h = rng.normal(size=D)
    G = rng.normal(size=(D, 3))
    flat = project_cone(_t(h), _t(G))

    def split(v, dtype=torch.float32):
        out, o = [], 0
        for s in shapes:
            n = int(np.prod(s))
            out.append(torch.tensor(v[o : o + n].reshape(s), dtype=dtype))
            o += n
        return out

    lst = project_cone_lists(split(h, torch.float64), [split(G[:, j], torch.float64) for j in range(3)])
    assert lst.ok and flat.ok
    np.testing.assert_allclose(torch.cat([t.reshape(-1) for t in lst.vector]).numpy(), flat.vector.numpy(), atol=1e-13)
    l32 = project_cone_lists(split(h), [split(G[:, j]) for j in range(3)])
    assert l32.ok and all(t.dtype == torch.float32 for t in l32.vector)


# ======================================================================================
# (b) Non-renormalization proofs
# ======================================================================================
def _toy_grads(seed=0, n=8):
    g = torch.Generator().manual_seed(seed)
    p = [torch.zeros(n, requires_grad=True), torch.zeros(3, 2, requires_grad=True)]
    g0 = [torch.randn(n, generator=g), torch.randn(3, 2, generator=g)]
    fam = {f: [torch.randn(n, generator=g), torch.randn(3, 2, generator=g)] for f in FAMS}
    return p, g0, fam


def test_no_renormalize_flag_is_locked():
    p, _, _ = _toy_grads()
    c = FullParameterBudgetController(p, rho=0.1)
    assert c.renormalize_active_families is False
    with pytest.raises(ValueError):
        c.renormalize_active_families = True


@pytest.mark.parametrize("n_drop", [1, 4, 7])
def test_dropping_families_never_inflates_surviving_shares(n_drop):
    p, g0, fam = _toy_grads()
    c = FullParameterBudgetController(p, rho=0.1)
    full = c.combine(g0, fam)
    base_coeff = c.coefficients()
    base_h = {f: d["h_norm"] for f, d in full.diagnostics["families"].items()}
    drop = FAMS[:n_drop]
    c2 = FullParameterBudgetController(p, rho=0.1)
    c2.set_step_factors(support={f: 0.0 for f in drop})
    res = c2.combine(g0, {f: v for f, v in fam.items() if f not in drop})
    for f in FAMS[n_drop:]:
        assert c2.coefficients()[f] == base_coeff[f]
        assert res.diagnostics["families"][f]["h_norm"] == pytest.approx(base_h[f], rel=1e-12)
    expected_B = sum(NOMINAL_FAMILY_SHARES[f] for f in FAMS[n_drop:])
    assert res.diagnostics["B"] == pytest.approx(expected_B)
    assert res.diagnostics["allowance"] == pytest.approx(0.1 * expected_B * list_norm(g0))
    if n_drop == 7:
        # The single survivor keeps its absolute allocation (0.08), not 100 %.
        assert res.diagnostics["B"] == pytest.approx(NOMINAL_FAMILY_SHARES["F8"])


def test_uniform_trust_decay_halves_budget():
    p, g0, fam = _toy_grads(3)
    c = FullParameterBudgetController(p, rho=0.1)
    r1 = c.combine(g0, fam)
    for f in FAMS:
        c.families[f].alpha = 0.5
    c.ema_norm = {f: None for f in FAMS}
    r2 = c.combine(g0, fam)
    assert r2.diagnostics["B"] == pytest.approx(0.5 * r1.diagnostics["B"])
    assert r2.diagnostics["allowance"] == pytest.approx(0.5 * r1.diagnostics["allowance"])
    assert r2.diagnostics["h_raw_norm"] == pytest.approx(0.5 * r1.diagnostics["h_raw_norm"], rel=1e-9)


def test_share_validation_and_trust_rules():
    p, _, _ = _toy_grads()
    with pytest.raises(ValueError):
        FullParameterBudgetController(p, shares={"F1": 0.30})
    with pytest.raises(ValueError):
        FullParameterBudgetController(p, shares={f: 0.2 for f in FAMS})
    c = FullParameterBudgetController(p, rho=0.1)
    with pytest.raises(ValueError):
        c.update_trust({"F1": 0.01}, evidence_split="train_loss")
    c.update_trust({"F1": -0.4, "F2": +0.3}, evidence_split="controller_dev")
    assert c.families["F1"].alpha == pytest.approx(0.95) and c.families["F2"].alpha == 1.0
    with pytest.raises(ValueError):
        c.set_step_factors(need={"F3": 1.5})
    assert need_from_deficit(0.2, 0.3) == 0.0 and need_from_deficit(2.0, 0.3, 1.0) == 1.0
    assert 0 < need_from_deficit(0.8, 0.3, 1.0) < 1


def test_rho_schedule_earned_and_halving():
    s = RhoSchedule()
    assert s.rho == 0.0
    assert s.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=0.6) == 0.05
    assert s.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=0.6) == 0.10
    assert s.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=0.4) == 0.05  # T < 0.5
    assert s.evaluate(wer_ok=False, anchor_ok=True, transfer_ratio=0.9) == 0.025
    assert s.evaluate(wer_ok=True, anchor_ok=False, transfer_ratio=0.9) == 0.02  # floor
    assert s.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=None) == 0.02
    assert s.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=0.5) == 0.05
    for _ in range(5):
        s.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=1.0)
    assert s.rho == 0.15
    assert RhoSchedule().evaluate(wer_ok=False, anchor_ok=True, transfer_ratio=1.0) == 0.0


# ======================================================================================
# (c) FullParameterBudgetController on a multi-layer generator with heads and two draws
# ======================================================================================
class DummyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16))
        self.f0_head = nn.Linear(16, 1)  # direct head
        self.voc = nn.Sequential(nn.Linear(16 + 4, 32), nn.Tanh(), nn.Linear(32, 8))
        self.unused = nn.Linear(3, 3)  # trainable but untouched: must be zero-filled

    def forward(self, x, seed):
        ctrl = self.enc(x)
        f0 = self.f0_head(ctrl)
        noise = torch.randn(x.shape[0], 4, generator=torch.Generator().manual_seed(seed))
        wave = self.voc(torch.cat([ctrl, noise], -1)).reshape(x.shape[0], -1)
        return {"wave": wave, "f0": f0, "controls": ctrl}


def _pieces(gen, x, y, core_scale=1.0):
    a = gen(x, seed=1)
    b = gen(x, seed=2)
    pieces = [
        LossPiece("auditory_l1", "core:auditory", "A", "aligned", core_scale * (a["wave"] - y).abs().mean(), requires_alignment=True),
        LossPiece("content_proxy", "core:content", "A", "aligned", core_scale * (a["wave"].mean(-1) - y.mean(-1)).pow(2).mean()),
        LossPiece("structure", "core:structure", "A", "aligned", core_scale * a["controls"].pow(2).mean() * 0.1),
        LossPiece("f1_head", "F1", "A", "aligned", (a["f0"] - 1.0).pow(2).mean(), valid_event_count=4),
        LossPiece("f1_wave", "F1", "B", "free_run", a["wave"].std(-1).sub(0.5).pow(2).mean(), valid_event_count=4),
        LossPiece("f2_two_draw", "F2", "D", "two_draw", F.cosine_similarity(a["wave"], b["wave"], dim=-1).pow(2).mean(),
                  draws=("A", "B"), valid_event_count=4),
        LossPiece("f3_draw2", "F3", "D", "two_draw", (b["wave"] - a["wave"].detach()).pow(2).mean() + 0 * a["wave"].sum(),
                  draws=("A", "B"), valid_event_count=4),
        LossPiece("f5_stream", "F5", "C", "streaming", a["wave"].diff(dim=-1).pow(2).mean(), valid_event_count=4),
    ]
    return pieces


@pytest.mark.parametrize("rho", [0.05, 0.10, 0.15])
def test_controller_global_norm_bound_with_heads_and_draw2(rho):
    torch.manual_seed(0)
    gen = DummyGenerator()
    x, y = torch.randn(5, 6), torch.randn(5, 8)
    hpl = HplV6ProductionLoss()
    ctrl = FullParameterBudgetController(gen.parameters(), rho=rho)
    out = hpl(_pieces(gen, x, y))
    step = hpl.gradient_step(out, ctrl)
    assert step.ok, step.reason
    g0n = step.diagnostics["g0_norm"]
    B = step.diagnostics["B"]
    hn = list_norm(step.h)
    assert hn > 0
    assert hn <= rho * B * g0n * (1 + 1e-6)
    # Families F4, F6, F7, F8 had no support -> v_f = 0, budget left unused.
    assert B == pytest.approx(sum(NOMINAL_FAMILY_SHARES[f] for f in ("F1", "F2", "F3", "F5")))
    # Cone: h* does not conflict with content, auditory, or the complete core gradient.
    params = ctrl.params
    for name in ("content", "auditory"):
        gp = all_generator_grads(out.protected_losses[name], params)
        assert list_dot(gp, step.h) >= -1e-6 * list_norm(gp) * hn
    g0 = all_generator_grads(out.core_total, params)
    assert list_dot(g0, step.h) >= -1e-6 * list_norm(g0) * hn
    # Written grads are exactly g0 + h*, the untouched layer is zero-filled.
    for p, g, h in zip(params, g0, step.h):
        torch.testing.assert_close(p.grad, g + h)
    assert torch.count_nonzero(gen.unused.weight.grad) == 0
    # Direct head and draw 2 contributed to their families' gradients.
    f1 = all_generator_grads(out.family_losses["F1"], params)
    assert list_norm([f1[next(i for i, q in enumerate(params) if q is gen.f0_head.weight)]]) > 0
    f3 = all_generator_grads(out.family_losses["F3"], params)
    assert list_norm(f3) > 0
    assert step.diagnostics["families"]["F3"]["h_norm"] > 0
    # Ledger has every piece and the controller scalars.
    assert set(out.ledger.entries) == {p.name for p in _pieces(gen, x, y)}
    assert "controller/B" in out.ledger.scalars and "controller/F1/alpha" in out.ledger.scalars


def test_controller_small_anchor_disables_aux():
    torch.manual_seed(0)
    gen = DummyGenerator()
    x, y = torch.randn(5, 6), torch.randn(5, 8)
    hpl = HplV6ProductionLoss()
    ctrl = FullParameterBudgetController(gen.parameters(), rho=0.1, anchor_floor=1e-6)
    out = hpl(_pieces(gen, x, y, core_scale=1e-12))
    step = hpl.gradient_step(out, ctrl)
    assert step.reason == "small_anchor"
    assert list_norm(step.h) == 0.0


def test_controller_refuses_bypass_and_nonfinite_core():
    torch.manual_seed(0)
    gen = DummyGenerator()
    x, y = torch.randn(5, 6), torch.randn(5, 8)
    hpl = HplV6ProductionLoss()
    ctrl = FullParameterBudgetController(gen.parameters(), rho=0.1)
    out = hpl(_pieces(gen, x, y))
    out.family_losses["F1"].backward(retain_graph=True)  # an auxiliary bypass
    with pytest.raises(GradientBypassError):
        hpl.gradient_step(out, ctrl)
    with pytest.raises(GradientBypassError):
        _ = out.total
    for p in gen.parameters():
        p.grad = None
    bad = [torch.full_like(p, float("nan")) for p in ctrl.params]
    st = ctrl.combine(bad, {})
    assert st.skip_step and not ctrl.apply(st)
    assert all(p.grad is None for p in ctrl.params)
    # Nonfinite family gradient disables that family immediately.
    good = [torch.ones_like(p) for p in ctrl.params]
    st = ctrl.combine(good, {"F2": bad})
    assert ctrl.families["F2"].alpha == 0.0 and st.ok


def test_microbatch_accumulation_then_control():
    torch.manual_seed(0)
    gen = DummyGenerator()
    hpl = HplV6ProductionLoss()
    ctrl = FullParameterBudgetController(gen.parameters(), rho=0.1)
    acc = GradientAccumulator(ctrl.params)
    for mb in range(3):
        x, y = torch.randn(4, 6), torch.randn(4, 8)
        out = hpl(_pieces(gen, x, y))
        acc.add("core", all_generator_grads(out.core_total, ctrl.params))
        for g, t in out.protected_losses.items():
            acc.add(g, all_generator_grads(t, ctrl.params))
        for f, t in out.family_losses.items():
            acc.add(f, all_generator_grads(t, ctrl.params))
        acc.end_microbatch()
    red = acc.finalize(amp_scale=1.0)
    st = ctrl.combine(red["core"], {f: red[f] for f in FAMS if f in red},
                      {"content": red["content"], "auditory": red["auditory"]})
    assert st.ok
    assert list_norm(st.h) <= 0.1 * st.diagnostics["B"] * list_norm(red["core"]) * (1 + 1e-6)


def test_ledger_rejects_unregistered_and_duplicate():
    led = LossLedger()
    t = torch.tensor(1.0, requires_grad=True)
    led.register("a", t * 2, owner="F1")
    with pytest.raises(ValueError):
        led.register("a", t, owner="F2")
    with pytest.raises(ValueError):
        led.register("b", t, owner="core:auditory", base_or_auxiliary="auxiliary")
    with pytest.raises(UnregisteredLossError):
        led.assert_complete(["a", "ghost"])
    json.loads(led.to_json())


def test_pairing_validation():
    hpl = HplV6ProductionLoss()
    s = torch.tensor(1.0, requires_grad=True)
    with pytest.raises(PairingError):
        hpl([LossPiece("x", "F1", "B", "aligned", s)])  # aligned pairing on free-run route
    with pytest.raises(PairingError):
        hpl([LossPiece("x", "F1", "B", "free_run", s, requires_alignment=True)])
    with pytest.raises(PairingError):
        hpl([LossPiece("x", "F2", "D", "two_draw", s, draws=("A",))])
    with pytest.raises(PairingError):
        hpl([LossPiece("x", "F2", "A", "aligned", s, draws=("A", "B"))])
    with pytest.raises(PairingError):
        hpl([LossPiece("x", "F9", "A", "aligned", s)])
    with pytest.raises(PairingError):
        hpl([LossPiece("x", "F1", "C", "two_draw", s)])
    out = hpl([LossPiece("x", "F7", "route_c", "paragraph", s), {"name": "y", "owner": "core:content", "route": "A",
                                                                   "pairing_type": "teacher_forced", "scalar": s * 2}])
    assert set(out.family_losses) == {"F7"} and "content" in out.protected_losses
    assert HplV6ProductionLoss.FAMILY_SHARES == NOMINAL_FAMILY_SHARES
    assert sum(NOMINAL_FAMILY_SHARES.values()) == pytest.approx(1.0)
    assert max(NOMINAL_FAMILY_SHARES.values()) <= 0.22


def test_core_only_adamw_keeps_moments_clean_and_update_space_cone():
    torch.manual_seed(0)
    p = [torch.zeros(4, requires_grad=True)]
    budget = FullParameterBudgetController(p, rho=0.15)
    opt = CoreOnlyAdamWController(p, budget, lr=1e-2, weight_decay=0.0)
    g0 = [torch.tensor([1.0, 1e-3, 1.0, 1e-3])]
    # Raw-gradient-agreeing aux (g0.h > 0) that a diagonal preconditioner would turn against g0.
    h = [torch.tensor([1.0, -10.0, 1.0, -10.0]) * 1e-3]
    assert float(g0[0] @ h[0]) > 0
    assert float(g0[0] @ (h[0] / g0[0].abs())) < 0  # P ~ 1/|g| reverses agreement
    ref_m = torch.zeros(4)
    ref_v = torch.zeros(4)
    for t in range(1, 4):
        info = opt.step(g0, {"F1": h})
        ref_m = 0.8 * ref_m + 0.2 * g0[0]
        ref_v = 0.99 * ref_v + 0.01 * g0[0] ** 2
        torch.testing.assert_close(opt.exp_avg[0], ref_m)
        torch.testing.assert_close(opt.exp_avg_sq[0], ref_v)
        d = info["delta_aux"][0]
        assert float(g0[0] @ d) <= 1e-12  # descent update never opposes the core
        assert info["aux_norm"] <= 0.15 * budget.budget() * info["delta0_norm"] * (1 + 1e-6)


# ======================================================================================
# (d) CompleteSpanLatticeCTCLoss
# ======================================================================================
class ToyRecognizer(nn.Module):
    """16 kHz -> frames of 160 samples -> linear logits."""

    def __init__(self, vocab=6, hop=160):
        super().__init__()
        self.hop = hop
        self.proj = nn.Linear(hop, vocab)

    def forward(self, wave, lengths):
        B, T = wave.shape
        n = T // self.hop
        fr = wave[:, : n * self.hop].reshape(B, n, self.hop)
        return self.proj(fr * 50.0), torch.div(lengths, self.hop, rounding_mode="floor")


def test_resampler_antialias_delay_and_grad():
    rs = DifferentiableResampler(48_000, 16_000)
    t = torch.arange(48_000, dtype=torch.float64) / 48_000
    lo = torch.sin(2 * math.pi * 1000 * t)
    hi = torch.sin(2 * math.pi * 20_000 * t)
    ylo, yhi = rs(lo.float()), rs(hi.float())
    assert ylo.numel() == 16_000
    core = slice(200, -200)
    assert abs(float(ylo[core].pow(2).mean().sqrt()) - 1 / math.sqrt(2)) < 1e-2
    assert float(yhi[core].pow(2).mean().sqrt()) < 1e-3  # >60 dB alias rejection
    imp = torch.zeros(4800)
    imp[3 * 700] = 1.0
    assert int(rs(imp).abs().argmax()) == 700  # zero net delay
    x = torch.randn(4800, requires_grad=True)
    rs(x).pow(2).sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0


def test_frozen_recognizer_and_input_jacobian():
    rec = ToyRecognizer()
    loss = CompleteSpanLatticeCTCLoss(rec)
    assert all(not p.requires_grad for p in rec.parameters()) and not rec.training
    loss.train()
    assert not rec.training
    wave = (0.1 * torch.randn(2, 48_000)).requires_grad_(True)
    res = loss(wave, torch.tensor([48_000, 48_000]), [[1, 2, 3], [4, 4, 5]])
    assert res.lexical_counters.scored == 2
    res.lexical.backward()
    assert wave.grad is not None and float(wave.grad.abs().sum()) > 0
    assert all(p.grad is None for p in rec.parameters())
    with torch.inference_mode():
        with pytest.raises(RuntimeError):
            loss(torch.randn(1, 4800), torch.tensor([4800]), [[1]])


def test_ctc_feasibility_counters_no_silent_zero_infinity():
    assert ctc_min_frames([1, 1, 2, 2, 2]) == 8
    rec = ToyRecognizer()
    loss = CompleteSpanLatticeCTCLoss(rec)
    # 4800 samples @48k -> 1600 @16k -> 10 frames.
    wave = (0.1 * torch.randn(5, 4800)).requires_grad_(True)
    targets = [[1, 2, 3], [1] * 6, [], [2, 3], [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]]
    capped = torch.tensor([False, False, False, True, False])
    res = loss(wave, torch.full((5,), 4800), targets, capped=capped)
    c = res.lexical_counters
    assert (c.total, c.scored, c.infeasible, c.empty_target, c.capped) == (5, 1, 2, 1, 1)
    assert c.skipped == 4 and c.coverage == pytest.approx(0.2)
    assert res.lexical_mask.tolist() == [True, False, False, False, False]
    assert torch.isnan(res.lexical_items[1:]).all()
    # [1]*6 needs 11 frames > 10: plain CTC gives +inf; zero_infinity would have hidden it.
    lp = F.log_softmax(torch.randn(1, 10, 6, dtype=torch.float64), -1)
    assert math.isinf(float(ctc_sequence_log_prob(lp, torch.tensor([10]), [[1] * 6])))
    # All infeasible: loss is an explicit zero with coverage 0, not a fake success.
    r2 = loss(wave[:1], torch.tensor([4800]), [[1] * 6])
    assert r2.lexical_counters.coverage == 0.0 and r2.lexical_counters.infeasible == 1
    assert loss.cumulative["lexical"].infeasible == 3


def test_lattice_logsumexp_and_gradient():
    torch.manual_seed(0)
    logits = torch.randn(1, 12, 6, dtype=torch.float64, requires_grad=True)
    lp = F.log_softmax(logits, -1)
    alts = [[1, 2, 3], [1, 4, 3], [1, 2, 3], [5, 5, 5, 5, 5, 5, 5]]  # dup + infeasible alt
    rec = ToyRecognizer()
    loss = CompleteSpanLatticeCTCLoss(rec, rec)
    val, items, mask, c = loss.lattice_loss(lp, torch.tensor([12]), [alts])
    assert c.alternatives_duplicate == 1 and c.alternatives_infeasible == 1 and c.scored == 1
    p1 = float(ctc_sequence_log_prob(lp, torch.tensor([12]), [[1, 2, 3]]).exp())
    p2 = float(ctc_sequence_log_prob(lp, torch.tensor([12]), [[1, 4, 3]]).exp())
    assert float(val) == pytest.approx(-math.log(p1 + p2) / 3, rel=1e-10)
    (g,) = torch.autograd.grad(val, logits, retain_graph=True)
    # Gradient equals the posterior-weighted mixture of per-alternative gradients.
    l1 = ctc_sequence_log_prob(lp, torch.tensor([12]), [[1, 2, 3]])[0]
    l2 = ctc_sequence_log_prob(lp, torch.tensor([12]), [[1, 4, 3]])[0]
    (g1,) = torch.autograd.grad(-l1 / 3, logits, retain_graph=True)
    (g2,) = torch.autograd.grad(-l2 / 3, logits)
    w1, w2 = p1 / (p1 + p2), p2 / (p1 + p2)
    torch.testing.assert_close(g, w1 * g1 + w2 * g2, rtol=1e-8, atol=1e-10)
    # Through the full module with a phone recognizer.
    wave = (0.1 * torch.randn(1, 4800)).requires_grad_(True)
    res = loss(wave, torch.tensor([4800]), [[1, 2]], phone_lattices=[alts])
    res.total.backward()
    assert res.phone_counters.scored == 1 and float(wave.grad.abs().sum()) > 0


def test_pronunciation_lattice_heteronym_and_semiotic():
    vocab = {p: i + 1 for i, p in enumerate(["R", "IY1", "D", "EH1", "N", "AY1", "T", "IY0", "F", "AO1", "W", "AH1", "TH", "Z", "AH0", "UW1"])}
    lex = {
        "read": [PronunciationEntry(("R", "IY1", "D"), "present"), PronunciationEntry(("R", "EH1", "D"), "past")],
        "nineteen": [PronunciationEntry(("N", "AY1", "N", "T", "IY1", "N"))],
        "eighty": [PronunciationEntry(("EY1", "T", "IY0"))],
        "four": [PronunciationEntry(("F", "AO1"))],
        "the": [PronunciationEntry(("D", "AH0")), PronunciationEntry(("D", "IY1"))],
        "bad": [PronunciationEntry(("B", "AE", "D"))],
    }
    vocab["EY1"] = 99
    b = PronunciationLatticeBuilder(lex, vocab, semiotic_readings={("1984", "year"): [["nineteen", "eighty", "four"]]})
    with pytest.raises(ValueError):
        b.build(["read"])  # unresolved heteronym is never a union of senses
    past = b.build([{"text": "read", "sense": "past"}])
    assert past == [[vocab["R"], vocab["EH1"], vocab["D"]]]
    assert len(b.build(["the", {"text": "read", "sense": "present"}])) == 2
    yr = b.build([{"text": "1984", "semiotic_class": "year"}])
    assert len(yr) == 1 and len(yr[0]) == 11
    with pytest.raises(KeyError):
        b.build([{"text": "1984", "semiotic_class": "cardinal"}])
    with pytest.raises(ValueError):
        b.build(["bad"])  # unstressed vowel in a stress-required alphabet


# ======================================================================================
# Reference bank and dataset partitioner
# ======================================================================================
def _bank(tmp_path=None):
    rng = np.random.default_rng(0)
    N = 400
    fids = [f"F{1 + i % 8}_feat{i}" for i in range(24)]
    fams = [f.split("_")[0] for f in fids]
    X = rng.normal(size=(N, 24)) * np.linspace(0.5, 3, 24) + np.arange(24)
    X[:, 1] = X[:, 0] * 0.9 + 0.1 * rng.normal(size=N)
    sessions = [f"s{i % 10}" for i in range(N)]
    channels = [f"c{i % 2}" for i in range(N)]
    return ReferenceBankV6.fit(X, fids, fams, session_ids=sessions, channel_ids=channels), X


def test_reference_bank_stats_and_roundtrip(tmp_path):
    bank, X = _bank()
    assert bank.quantiles.shape == (24, 65)
    np.testing.assert_allclose(bank.median, np.median(X, 0))
    assert np.all(bank.mad > 0) and np.all(bank.iqr > 0)
    C = bank.covariance
    W = bank.whitening
    np.testing.assert_allclose(W @ C @ W, np.eye(24), atol=1e-8)
    assert min(bank.vif[0], bank.vif[1]) > 1.2 * np.median(bank.vif[2:])  # collinear pair
    assert np.all((bank.reliability >= 0) & (bank.reliability <= 1))
    for fam in sorted(set(bank.families)):
        a, s = bank.active_feature_ids(fam), bank.sentinel_feature_ids(fam)
        assert len(a) == 2 and len(s) == 1 and not set(a) & set(s)
    assert len(bank.sentinel_feature_ids()) / 24 == pytest.approx(8 / 24)
    assert set(bank.training_view()["feature_ids"]) == set(bank.active_feature_ids())
    bank.save(tmp_path / "bank")
    b2 = ReferenceBankV6.load(tmp_path / "bank")
    np.testing.assert_array_equal(b2.whitening, bank.whitening)
    assert b2.partition == bank.partition
    raw = (tmp_path / "bank.safetensors").read_bytes()
    (tmp_path / "bank.safetensors").write_bytes(raw[:-8] + b"\x00" * 8)
    with pytest.raises(ValueError):
        ReferenceBankV6.load(tmp_path / "bank")


def test_sentinel_partition_is_70_30_and_order_independent():
    fids = [f"x{i}" for i in range(100)]
    fams = ["F1"] * 50 + ["F2"] * 50
    p1 = stratified_sentinel_partition(fids, fams)
    p2 = stratified_sentinel_partition(fids[::-1], fams[::-1])
    assert p1 == p2
    assert sum(v == "sentinel" for v in p1.values()) == 30


def test_dataset_partition_grouping_and_exclusion(tmp_path):
    recs = []
    for i in range(300):
        recs.append({"uid": f"u{i}", "session_id": f"s{i // 3}", "text": f"Sentence number {i % 120}!"})
    recs.append({"uid": "u_speed_fast", "session_id": "sX", "text": "sentence NUMBER 7"})  # same text family as u7
    excl = tmp_path / "panel_uids_exclude_from_training.txt"
    excl.write_text("# panel\nu5\nu42\n")
    part = partition_dataset(recs, exclude_path=excl, seed=6)
    all_uids = [u for s in part.splits.values() for u in s]
    assert len(all_uids) == len(set(all_uids)) == len(recs) - 2
    assert "u5" not in all_uids and "u42" not in all_uids
    for s in ("train", "controller_dev", "model_select"):
        assert not {"u3", "u4", "u5"} & set(part.splits[s])  # u5's session group is locked
    assert part.split_of("u_speed_fast") == part.split_of("u7")
    for g in set(part.group_of.values()):
        members = [u for u, gg in part.group_of.items() if gg == g and u not in part.excluded]
        assert len({part.split_of(u) for u in members}) <= 1
    again = partition_dataset(list(reversed(recs)), exclude_path=excl, seed=6)
    assert again.manifest["digest"] == part.manifest["digest"]
    dropped = partition_dataset(recs, exclude_uids={"u5"}, exclusion_mode="drop")
    assert not {"u3", "u4"} & set(dropped.splits["train"])


# ======================================================================================
# (e) Anti-Goodhart auditor and 14-corruption bank
# ======================================================================================
def test_sentinel_transfer_ratio_triggers_decay():
    part = {"F1": {"active": ["a1", "a2"], "sentinel": ["s1"]}, "F2": {"active": ["b1", "b2"], "sentinel": ["t1"]}}
    aud = AntiGoodhartSentinelAuditor(part)
    base = {"a1": 3.0, "a2": 3.0, "s1": 3.0, "b1": 3.0, "b2": 3.0, "t1": 3.0}
    assert aud.record_refresh(base) == {}
    # F1: active improved 2.0, sentinel improved 0.2 -> T=0.1 (Goodhart); F2 transfers (T=0.9).
    cur = {"a1": 1.0, "a2": 1.0, "s1": 2.8, "b1": 1.0, "b2": 1.0, "t1": 1.2}
    audits = aud.record_refresh(cur)
    assert audits["F1"].transfer_ratio == pytest.approx(0.1)
    assert audits["F2"].transfer_ratio == pytest.approx(0.9)
    assert audits["F1"].decay and not audits["F2"].decay
    p = [torch.zeros(2, requires_grad=True)]
    ctrl = FullParameterBudgetController(p, rho=0.1)
    aud.apply_to(ctrl, audits)
    assert ctrl.families["F1"].alpha == pytest.approx(0.95) and ctrl.families["F2"].alpha == 1.0
    assert aud.family_transfer(audits) == pytest.approx(0.1)
    # Overshoot: active features pushed through the human range to the other side.
    aud2 = AntiGoodhartSentinelAuditor(part)
    aud2.record_refresh(base)
    ov = aud2.record_refresh({"a1": -2.5, "a2": -2.5, "s1": -2.5, "b1": 3.0, "b2": 3.0, "t1": 3.0})
    assert ov["F1"].decay and ov["F1"].overshoot_fraction == 1.0


def test_auditor_from_bank():
    bank, _ = _bank()
    aud = AntiGoodhartSentinelAuditor.from_bank(bank)
    assert set(aud.partition) == set(bank.families)
    for f, v in aud.partition.items():
        assert v["sentinel"] == bank.sentinel_feature_ids(f)


def _test_wave(sr=48_000, dur=1.0):
    rng = np.random.default_rng(3)
    t = np.arange(int(sr * dur)) / sr
    f0 = 120 + 20 * np.sin(2 * np.pi * 1.5 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * ph) / k for k in range(1, 20)) * 0.2
    x = voiced + 0.02 * rng.standard_normal(t.size)
    x[int(0.10 * sr) : int(0.16 * sr)] += 0.1 * rng.standard_normal(int(0.06 * sr))  # fricative
    x[int(0.48 * sr) : int(0.56 * sr)] *= 0.05  # pause
    return x


def test_corruption_bank_14_kinds_sanity():
    sr = 48_000
    bank = CorruptionBank(sr)
    assert len(bank.KINDS) == 14
    x = _test_wave(sr)
    outs = bank.generate_all(x, include_variants=True)
    assert len(outs) == 16
    for c in outs:
        assert np.all(np.isfinite(c.wave)), c.kind
        if c.kind != "collapsed_pause":
            assert c.wave.size == x.size
            assert not np.allclose(c.wave, x), c.kind
        if c.localized and c.kind != "collapsed_pause":
            a, b = c.region
            outside = np.ones(x.size, bool)
            outside[a:b] = False
            np.testing.assert_array_equal(c.wave[outside], x[outside], err_msg=c.kind)
        again = bank.generate(c.kind, x, variant=c.variant)
        np.testing.assert_array_equal(again.wave, c.wave)
    by = {f"{c.kind}:{c.variant}": c for c in outs}
    a, b = by["missing_consonant:missing"].region
    assert np.max(np.abs(by["missing_consonant:missing"].wave[a + 200 : b - 200])) == 0
    assert by["collapsed_pause:default"].meta["removed_samples"] > 0.05 * sr
    assert np.max(np.abs(by["clipping:default"].wave)) <= 0.3 * np.max(np.abs(x)) + 1e-12
    assert np.max(np.abs(by["muted_ending:default"].wave[-10:])) < 1e-6

    def band(w, lo, hi, seg=None):
        s = w if seg is None else w[seg[0] : seg[1]]
        S = np.abs(np.fft.rfft(s)) ** 2
        f = np.fft.rfftfreq(s.size, 1 / sr)
        return S[(f >= lo) & (f < hi)].sum()

    r = by["ridge_12khz:default"]
    assert band(r.wave, 11_900, 12_100, r.region) > 10 * band(x, 11_900, 12_100, r.region)
    fe, fd = by["frication_level:excess"], by["frication_level:deficient"]
    assert band(fe.wave, 4000, 24000, fe.region) > band(x, 4000, 24000, fe.region) > band(fd.wave, 4000, 24000, fd.region)
    tl = by["channel_tilt_3db_oct:default"].wave
    assert band(tl, 8000, 16000) / band(tl, 250, 500) < band(x, 8000, 16000) / band(x, 250, 500)
    clk = by["periodic_hf_clock_10ms:default"].wave - x
    ac = np.correlate(clk[:9600], clk[:9600], "full")[9599:]
    assert ac[480] > 0.5 * ac[0]
    fp = by["flattened_pitch:default"]
    a, b = fp.region
    T0 = fp.meta["period"]
    seg = fp.wave[a + 1000 : b - 1000]
    assert np.corrcoef(seg[:-T0], seg[T0:])[0, 1] > 0.95
    bd = by["breath_duplication:default"]
    sa, sb = bd.meta["source"]
    ta, tb = bd.region
    mid = slice(200, -200)
    np.testing.assert_allclose(bd.wave[ta:tb][mid], x[sa:sb][mid])


def test_corruption_sensitivity_flags_insensitive_losses():
    bank = CorruptionBank(48_000)
    x = _test_wave()
    sens = bank.sensitivity(lambda w: float(np.mean((w[: x.size] - x[: w.size][: w.size]) ** 2)) if w.size == x.size else 1.0, x)
    assert len(sens) == 16 and all(v["insensitive"] == 0.0 for v in sens.values())
    flat = bank.sensitivity(lambda w: 0.0, x)
    assert all(v["insensitive"] == 1.0 for v in flat.values())
