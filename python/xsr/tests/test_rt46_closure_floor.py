"""RT-46: one-sided closure-floor guard for F3/onset_slope."""
from __future__ import annotations

import pytest
import torch

from xsr.hvo6 import Hvo6WaveformFamilySuite, SENTINEL_PARTITION_V6, sentinel_partition_sha256
from xsr.hvo6 import production_loss as pl
from xsr.hvo6.events import onset_slope_loss
from xsr.hvo6.production_loss import closure_floor_diag, closure_floor_loss, closure_floor_windows

SR = 48_000
OLD_HASH = "0c4897bb7f19cee8fa3a69c62bcfb59bb36ac378def3f1e2a7b0ee18d883575a"
NEW_HASH = "5d8e7019d9c527b4765e5ffb04a166529c175024e8efa584ad99058b016e121b"


def _hp_noise(n, gen):
    z = torch.randn(n, generator=gen)
    z = z - torch.cat([torch.zeros(1), z[:-1]])
    return z / z.pow(2).mean().sqrt()


def _make(rise_ms, closure_dbfs=-80.0, seed=0, T=2.0):
    g = torch.Generator().manual_seed(seed)
    n = int(T * SR)
    base = _hp_noise(n, g)
    y = base * 10 ** (closure_dbfs / 20)
    for s0 in (int(0.5 * SR), int(1.2 * SR)):
        L = int(0.12 * SR)
        t = torch.arange(L) / SR * 1000
        env = torch.clamp(t / rise_ms, 0, 1) * torch.exp(-t / 60.0)
        y[s0:s0 + L] += base[s0:s0 + L] * env * 0.1
    return y[None]


def _noise_in_closures(ref, level_dbfs, seed=5):
    g = torch.Generator().manual_seed(seed)
    idx, valid = closure_floor_windows(ref, stride=1)
    nz = _hp_noise(ref.shape[-1], g) * 10 ** (level_dbfs / 20)
    out = torch.zeros_like(ref)
    for e in range(idx.shape[1]):
        if valid[0, e]:
            a, b = int(idx[0, e, 0]), int(idx[0, e, -1])
            out[0, a:b] = nz[a:b]
    return out


@pytest.fixture(scope="module")
def ref():
    y = _make(0.3)
    assert int(closure_floor_windows(y)[1].sum()) == 2            # the reference really has detected closures
    return y


def test_identical_signals_give_exactly_zero_loss_and_gradient(ref):
    x = ref.clone().requires_grad_(True)
    loss, aux = closure_floor_loss(x, ref)
    g, = torch.autograd.grad(loss, x)
    assert float(loss) == 0.0 and int(torch.count_nonzero(g)) == 0 and float(aux["n_events"]) == 2


def test_closure_noise_is_penalised_and_the_gradient_removes_it(ref):
    gen = _make(0.3, seed=1)
    nz = _noise_in_closures(ref, -60.0)
    x = (gen + nz).requires_grad_(True)
    loss, aux = closure_floor_loss(x, ref)
    assert float(loss) > 0 and float(aux["excess_db"]) > 10
    g, = torch.autograd.grad(loss, x)
    assert float((g * nz).sum()) > 0                               # loss grows along the noise -> descent removes it
    step = 0.05 * float(nz.norm() / g.norm())                       # small descent step (relative to the noise size)
    x2 = (x - step * g).detach()
    assert float(closure_floor_loss(x2, ref)[0]) < float(loss)
    assert float((x2 - gen).norm()) < float(nz.norm())             # the added noise got smaller
    # the update acts (up to the 255-tap filter's spread) only inside the reference closures
    idx, valid = closure_floor_windows(ref, stride=1)
    inside = torch.zeros_like(g, dtype=torch.bool)
    for e in range(idx.shape[1]):
        if valid[0, e]:
            inside[0, int(idx[0, e, 0]):int(idx[0, e, -1]) + 1] = True
    assert float(g[~inside].norm()) < 0.05 * float(g[inside].norm())


@pytest.mark.parametrize("gen_rise", [4.0, 10.0])
def test_adding_closure_noise_is_not_a_descent_direction_of_onset_slope_plus_guard(ref, gen_rise, capsys):
    w_os, w_cf = 0.35, Hvo6WaveformFamilySuite(sr=SR).f3_closure_floor_weight
    assert w_cf == w_os                                            # default: guard on whenever onset_slope is on
    gen = _make(gen_rise, closure_dbfs=-100.0, seed=1)             # slow-onset generated, very quiet closures
    def total(y):
        return float(w_os * onset_slope_loss(y, ref) + w_cf * closure_floor_loss(y, ref)[0])
    base_os, base_tot = float(onset_slope_loss(gen, ref)), total(gen)
    rows = []
    for lv in (-70.0, -60.0, -50.0):
        y = gen + _noise_in_closures(ref, lv)
        d_os = float(onset_slope_loss(y, ref)) - base_os
        d_tot = total(y) - base_tot
        rows.append((lv, d_os, d_tot))
        assert d_tot >= 0.0, f"combined loss decreased by {d_tot:.3e} with {lv} dBFS closure noise"
    with capsys.disabled():
        print(f"\n[rt46] slow onset (rise {gen_rise} ms): d(onset_slope alone) / d(combined) at -70/-60/-50 dBFS = "
              + ", ".join(f"{a:+.5f}/{b:+.5f}" for _, a, b in rows))


def test_quieter_than_reference_closures_cost_nothing(ref):
    for floor in (-95.0, -120.0):
        x = _make(0.3, closure_dbfs=floor, seed=1).requires_grad_(True)
        loss, _ = closure_floor_loss(x, ref)
        g, = torch.autograd.grad(loss, x)
        assert float(loss) == 0.0 and int(torch.count_nonzero(g)) == 0, floor
    # digital silence inside the closures
    x = ref.clone()
    idx, valid = closure_floor_windows(ref, stride=1)
    for e in range(idx.shape[1]):
        if valid[0, e]:
            x[0, int(idx[0, e, 0]):int(idx[0, e, -1]) + 1] = 0.0
    x.requires_grad_(True)
    loss, _ = closure_floor_loss(x, ref)
    g, = torch.autograd.grad(loss, x)
    assert float(loss) == 0.0 and int(torch.count_nonzero(g)) == 0
    # a margin-sized excess is still free
    y = (ref + _noise_in_closures(ref, -80.0) * 0.0).clone().requires_grad_(True)
    assert float(closure_floor_loss(y, ref, margin_db=3.0)[0]) == 0.0


def test_margin_is_respected(ref):
    gen = ref * 1.0
    nz = _noise_in_closures(ref, -80.0)                           # same level as the closure floor -> ~ +3 dB when added
    lv_small = float(closure_floor_loss(gen + nz, ref, margin_db=6.0)[0])
    lv_big = float(closure_floor_loss(gen + nz, ref, margin_db=0.0)[0])
    assert lv_small == 0.0 and lv_big > 0.0


def test_suite_integration_partition_hashes_and_flag():
    on = Hvo6WaveformFamilySuite(sr=SR)
    off = Hvo6WaveformFamilySuite(sr=SR, closure_floor_weight=0.0)
    custom = Hvo6WaveformFamilySuite(sr=SR, closure_floor_weight=0.7, closure_floor_margin_db=1.5)
    assert "F3/closure_floor" in SENTINEL_PARTITION_V6["F3"]["active"]
    assert on.partition_sha256 == sentinel_partition_sha256() == NEW_HASH
    assert off.partition_sha256 == OLD_HASH and "F3/closure_floor" not in off.partition["F3"]["active"]
    assert custom.f3_closure_floor_weight == 0.7 and custom.f3_closure_floor_margin_db == 1.5
    assert set(pl.sentinel_terms("F3")) == {"lag"}


def test_suite_runs_the_term_and_off_is_numerically_the_old_f3(ref):
    gen = _make(4.0, seed=1)
    out = {}
    for name, w in (("on", None), ("off", 0.0)):
        torch.manual_seed(3)
        s = Hvo6WaveformFamilySuite(sr=SR, closure_floor_weight=w, use_twin_view=False).train()
        raw, sub = s._run_families(gen, ref, apply_twin_view=False)
        out[name] = (float(raw["F3"]), sub)
    assert "F3/closure_floor" in out["on"][1] and "F3/closure_floor" not in out["off"][1]
    assert out["on"][0] == pytest.approx(out["off"][0] + 0.35 * out["on"][1]["F3/closure_floor"], rel=1e-5, abs=1e-7)


def test_diagnostic_counts_and_levels(ref):
    d_ref = closure_floor_diag(ref)
    d_noisy = closure_floor_diag(ref + _noise_in_closures(ref, -60.0))
    assert d_ref["n_onsets"] == 2 and d_noisy["floor_db_rel_rms"] > d_ref["floor_db_rel_rms"] + 10
    assert closure_floor_diag(torch.zeros(1, SR))["n_onsets"] == 0
