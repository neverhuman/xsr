"""Tests the human-norm distance must pass before it trains anything (H §5.4.4, H1 §5.8)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from xsr.hvo4.bank import ReferenceBank
from xsr.hvo4.dhnd import (
    HumanNormDistance,
    exact_dhnd,
    noise_floor_at,
    noise_floor_table,
    psi_np,
    psi_torch,
    w1_to_reference_np,
)


def _human(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Three synthetic 'descriptors' with different shapes and scales."""
    return {
        "f0_range": rng.normal(4.2, 0.6, n),                 # semitones
        "pause_ms@sentence": rng.lognormal(6.3, 0.35, n),    # skewed
        "pause_ms@comma": rng.lognormal(5.3, 0.40, n),
        "pause_ms": rng.lognormal(5.8, 0.6, n),
        "dmel": rng.normal(1.18, 0.07, n),
    }


@pytest.fixture(scope="module")
def bank() -> ReferenceBank:
    return ReferenceBank.build(_human(np.random.default_rng(1), 4000), source="synthetic", min_count=200)


def test_psi_is_one_function() -> None:
    d = np.linspace(0.0, 8.0, 161)
    assert np.allclose(psi_np(d), psi_torch(torch.from_numpy(d)).numpy(), atol=1e-12)
    assert psi_np(1.0) == 0.0 and psi_np(0.3) == 0.0
    assert np.isclose(psi_np(3.0), 1.0) and np.isclose(psi_np(4.0), 2.0)  # continuous at e = 2
    assert np.all(np.diff(psi_np(d)) >= 0)


def test_noise_floor_shrinks_with_sample_size(bank: ReferenceBank) -> None:
    t = bank.noise_table("f0_range")
    assert np.all(np.diff(t) < 0), t
    # n-sample to population distance falls roughly as n^-1/2
    assert 1.6 < t[1] / t[3] < 2.6, (t[1], t[3])
    assert np.isclose(noise_floor_at(8, t), t[1]) and np.isclose(noise_floor_at(4 * 4096, t), t[-1] / 2)


def test_null_human_against_human(bank: ReferenceBank) -> None:
    """A fresh human sample scores inside or near the dead zone, at every sample size."""
    rng = np.random.default_rng(2)
    for n in (8, 32, 256):
        psis = []
        for _ in range(60):
            r = exact_dhnd(bank.as_samples(), _human(rng, n), tables=bank.tables(), min_cand=4)
            psis.append(r["dhnd"])
        assert np.median(psis) < 0.15, (n, np.median(psis))
        assert np.percentile(psis, 95) < 1.0, (n, np.percentile(psis, 95))


def test_targeted_damage_moves_only_its_descriptor(bank: ReferenceBank) -> None:
    rng = np.random.default_rng(3)
    cand = _human(rng, 256)
    base = exact_dhnd(bank.as_samples(), cand, tables=bank.tables())["descriptors"]
    flat = dict(cand)
    flat["f0_range"] = 4.2 + 0.5 * (cand["f0_range"] - 4.2) - 1.5          # compressed and lowered
    got = exact_dhnd(bank.as_samples(), flat, tables=bank.tables())["descriptors"]
    assert got["f0_range"]["d"] > 5.0
    for k in got:
        if k != "f0_range":
            assert got[k]["d"] == base[k]["d"]
    const = dict(cand)
    const["pause_ms@sentence"] = np.full(256, float(np.median(cand["pause_ms@sentence"])))
    got = exact_dhnd(bank.as_samples(), const, tables=bank.tables())["descriptors"]
    assert got["pause_ms@sentence"]["d"] > 3.0          # right median, no spread: still not human


def test_two_sided(bank: ReferenceBank) -> None:
    rng = np.random.default_rng(4)
    cand = _human(rng, 256)
    up, dn = dict(cand), dict(cand)
    up["dmel"] = cand["dmel"] + 0.2
    dn["dmel"] = cand["dmel"] - 0.2
    a = exact_dhnd(bank.as_samples(), up, tables=bank.tables())["descriptors"]["dmel"]["d"]
    b = exact_dhnd(bank.as_samples(), dn, tables=bank.tables())["descriptors"]["dmel"]["d"]
    assert a > 5 and b > 5 and abs(a - b) / max(a, b) < 0.15, (a, b)


def test_ladder_is_monotone(bank: ReferenceBank) -> None:
    rng = np.random.default_rng(5)
    cand = _human(rng, 256)
    ds = []
    for shift in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        c = dict(cand)
        c["f0_range"] = cand["f0_range"] - shift
        ds.append(exact_dhnd(bank.as_samples(), c, tables=bank.tables())["descriptors"]["f0_range"]["d"])
    assert all(b > a for a, b in zip(ds, ds[1:])), ds


def test_context_fallback(bank: ReferenceBank) -> None:
    assert bank.has("pause_ms@paragraph")                       # falls back to bare `pause_ms`
    assert np.array_equal(bank.values("pause_ms@paragraph"), bank.values("pause_ms"))
    assert not np.array_equal(bank.values("pause_ms@comma"), bank.values("pause_ms"))
    with pytest.raises(KeyError):
        bank.values("unknown_descriptor@x")


def test_differentiable_matches_exact(bank: ReferenceBank) -> None:
    rng = np.random.default_rng(6)
    for scale in (1.0, 0.5):
        cand = _human(rng, 64)
        cand["f0_range"] = 4.2 + scale * (cand["f0_range"] - 4.2)
        m = HumanNormDistance.from_bank(bank)
        loss, diag = m({k: torch.from_numpy(v) for k, v in cand.items()})
        ex = exact_dhnd(bank.as_samples(), cand, tables=bank.tables())
        for k, row in ex["descriptors"].items():
            assert abs(diag[f"d/{k}"] - row["d"]) <= 0.05 * max(row["d"], 1.0), (k, diag[f"d/{k}"], row["d"])
        assert abs(float(loss) - ex["dhnd"]) <= 0.05 * max(ex["dhnd"], 0.05)


def test_every_item_gets_gradient_and_queue_does_not_dilute(bank: ReferenceBank) -> None:
    rng = np.random.default_rng(7)
    m = HumanNormDistance.from_bank(bank, queue_size=512)
    # fill the queue with collapsed (too flat) values, as a model with collapsed prosody would
    for _ in range(80):
        m({"f0_range": torch.from_numpy(rng.normal(2.0, 0.1, 8))})
    v = torch.from_numpy(rng.normal(2.0, 0.1, 8)).requires_grad_(True)
    loss, diag = m({"f0_range": v})
    loss.backward()
    assert diag["d/f0_range"] > 5.0
    assert torch.all(v.grad != 0), v.grad                     # all 8 items, not a lucky few
    assert torch.all(v.grad < 0)                              # every item is told to widen upward
    # the per-item pull does not shrink as the queue fills: compare with an empty queue
    m2 = HumanNormDistance.from_bank(bank, queue_size=512)
    v2 = v.detach().clone().requires_grad_(True)
    l2, _ = m2({"f0_range": v2})
    l2.backward()
    ratio = float(v.grad.abs().mean() / v2.grad.abs().mean())
    assert ratio > 0.5, ratio


def test_gradient_descent_recovers_the_human_distribution(bank: ReferenceBank) -> None:
    """Start collapsed, follow the gradient, end inside the dead zone with human spread."""
    torch.manual_seed(0)
    x = torch.nn.Parameter(torch.full((256,), 2.0) + 0.05 * torch.randn(256))
    opt = torch.optim.Adam([x], lr=0.05)
    m = HumanNormDistance.from_bank(bank, queue_size=512)
    for _ in range(600):
        idx = torch.randint(0, 256, (16,))
        loss, _ = m({"f0_range": x[idx]})
        opt.zero_grad()
        loss.backward()
        opt.step()
    final = exact_dhnd(bank.as_samples(), {"f0_range": x.detach().numpy()}, tables=bank.tables())["descriptors"]["f0_range"]
    assert final["d"] < 2.5, final
    assert abs(float(x.mean()) - 4.2) < 0.25 and 0.4 < float(x.std()) < 0.8, (float(x.mean()), float(x.std()))


def test_dead_zone_has_zero_gradient(bank: ReferenceBank) -> None:
    v = torch.from_numpy(np.sort(bank.values("f0_range"))[::16].copy()).double().requires_grad_(True)
    m = HumanNormDistance.from_bank(bank)
    loss, diag = m({"f0_range": v})
    loss.backward()
    assert diag["d/f0_range"] < 1.0 and float(loss) == 0.0
    assert torch.all(v.grad == 0) and torch.isfinite(v.grad).all()


def test_edge_cases_are_finite(bank: ReferenceBank) -> None:
    m = HumanNormDistance.from_bank(bank)
    loss, diag = m({})
    assert float(loss) == 0.0 and diag == {}
    loss, _ = m({"f0_range": torch.tensor([float("nan"), float("inf")])})
    assert float(loss) == 0.0
    loss, _ = m({"not_in_bank": torch.randn(8)})
    assert float(loss) == 0.0
    v = torch.full((8,), 3.0, requires_grad=True)             # identical values (ties)
    loss, _ = m({"dmel": v})
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(v.grad).all()


def test_queue_survives_checkpoint(bank: ReferenceBank) -> None:
    m = HumanNormDistance.from_bank(bank)
    m({"f0_range": torch.randn(8) + 4.0})
    state = m.state_dict()
    m2 = HumanNormDistance.from_bank(bank)
    m2.load_state_dict(state)
    assert torch.equal(m2._queue["f0_range"], m._queue["f0_range"])


def test_bank_roundtrip_and_tamper_detection(tmp_path, bank: ReferenceBank) -> None:
    p = str(tmp_path / "bank.safetensors")
    bank.save(p)
    b2 = ReferenceBank.load(p)
    assert b2.meta["sha256"] == bank.meta["sha256"] and set(b2.keys()) == set(bank.keys())
    assert np.allclose(b2.noise_table("dmel"), bank.noise_table("dmel"))
    lo, hi = b2.band("dmel")
    assert lo < 1.18 < hi
    b2._v["dmel"] = b2._v["dmel"] + 0.01
    b2.save(p)                                                # stale manifest SHA is written back
    with pytest.raises(ValueError):
        ReferenceBank.load(p)


def test_small_contexts_are_dropped_not_silently_kept() -> None:
    rng = np.random.default_rng(8)
    b = ReferenceBank.build({"x": rng.normal(size=500), "x@rare": rng.normal(size=30)}, source="t", min_count=200)
    assert b.keys() == ["x"] and b.meta["dropped"] == {"x@rare": 30}
    assert np.array_equal(b.values("x@rare"), b.values("x"))          # fallback, not the 30 values
    assert w1_to_reference_np(b.values("x"), b.values("x")) < 0.02
    assert noise_floor_table(b.values("x")).shape == (11,)
