"""RT-50: the sentinel audit is a pure function of (weights, clips, a FIXED audit state)."""
from __future__ import annotations

import copy
from unittest import mock

import pytest
import torch

from xsr.hvo6 import Hvo6WaveformFamilySuite
from xsr.hvo6.audit import AntiGoodhartSentinelAuditor

SR, N = 48_000, 24_000
T = N // 480
DRIFT_TERMS = ("F1/cycle", "F1/cycle_w1", "F5/swd", "F5/cov")


def _sig(seed, f0):
    t = torch.arange(N) / SR
    g = torch.Generator().manual_seed(seed)
    v = sum(torch.sin(2 * torch.pi * f0 * k * t + 0.3 * k) / k for k in range(1, 40)) * 0.08 + 0.004 * torch.randn(N, generator=g)
    nz = torch.randn(N, generator=g)
    hf = nz - torch.cat([torch.zeros(1), nz[:-1]])
    hf = (hf - torch.cat([torch.zeros(1), hf[:-1]])) * 0.12
    w = (t >= 0.25).float()
    return v * (1 - w) + hf * w


@pytest.fixture(scope="module")
def data():
    y = torch.stack([_sig(1, 120.0), _sig(2, 140.0)])
    x = torch.stack([_sig(3, 121.0), _sig(4, 139.0)]) * 0.9
    vuv = torch.zeros(2, T)
    vuv[:, : T // 2] = 1.0
    return {"x": x, "y": y, "vuv": vuv, "f0": vuv * 130.0}


def _train(suite, d, k=1, scale=1.0):
    for i in range(k):
        torch.manual_seed(100 + i)
        suite(d["x"] * scale, d["y"], vuv=d["vuv"], f0_hz=d["f0"])


def _audit(suite, d):
    return suite.evaluate_sentinel_metrics(d["x"][:1], d["y"][:1], vuv=d["vuv"][:1], f0_hz=d["f0"][:1], f0_first_center_s=0.0)


def _live_state(suite):
    return ({k: v.clone() for k, v in suite.state_dict().items()}, suite._mmd_utt_counter, dict(suite.last_support_counts))


def _same(a, b):
    (sa, ca, la), (sb, cb, lb) = a, b
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa) and ca == cb and la == lb


@pytest.fixture()
def warm(data):
    s = Hvo6WaveformFamilySuite(sr=SR).train()
    _train(s, data, k=2)                              # banks filled by training, as at a real refresh
    return s


def test_audit_metrics_are_bit_identical_after_more_training(warm, data):          # (i)
    a = _audit(warm, data)
    _train(warm, data, k=3, scale=1.2)
    b = _audit(warm, data)
    assert a == b                                      # exact float equality for every metric


def test_drift_reproduction_now_reads_exactly_zero(data):                          # (v)
    s = Hvo6WaveformFamilySuite(sr=SR).train()
    _train(s, data, k=1)
    a = _audit(s, data)                               # baseline refresh
    _train(s, data, k=2)                              # same model, same inputs; training only moves the banks
    c = _audit(s, data)
    assert a.keys() == c.keys() and all(k in a for k in DRIFT_TERMS)
    assert all(c[k] - a[k] == 0.0 for k in DRIFT_TERMS)
    assert max(abs(c[k] - a[k]) for k in a) == 0.0


def test_live_state_is_bit_identical_around_an_audit_even_when_it_raises(warm, data):   # (ii)
    warm.last_support_counts = {f: 7 for f in warm.last_support_counts}              # an audit call overwrites these
    before = _live_state(warm)
    _audit(warm, data)
    assert _same(before, _live_state(warm))
    with mock.patch.object(warm.f5_cov, "forward", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            _audit(warm, data)
    assert _same(before, _live_state(warm))
    # and the very same tensor objects are back (not copies)
    assert warm.f5_swd._buffers["bank"] is warm.f5_swd.bank


def test_an_audit_does_not_change_the_next_training_forward(warm, data):           # (iii)
    ref = copy.deepcopy(warm)
    def step(suite):
        torch.manual_seed(777)
        x = data["x"].clone().requires_grad_(True)
        fams, _ = suite(x, data["y"], vuv=data["vuv"], f0_hz=data["f0"])
        loss = sum(v for v in fams.values())
        g, = torch.autograd.grad(loss, x)
        return float(loss), g
    _audit(warm, data)
    l1, g1 = step(warm)
    l2, g2 = step(ref)
    assert l1 == l2 and torch.equal(g1, g2)


def test_audits_never_write_training_banks_and_dev_clips_do_not_leak(data):         # leakage evidence
    s = Hvo6WaveformFamilySuite(sr=SR).train()
    assert all(getattr(s, m)._buffers[b].shape[0] == 0 for m, b in s.AUDIT_STATE_BUFFERS)
    for _ in range(3):
        _audit(s, data)
    assert all(getattr(s, m)._buffers[b].shape[0] == 0 for m, b in s.AUDIT_STATE_BUFFERS)   # nothing pushed by audits
    assert s._mmd_utt_counter == 0


def test_audit_state_round_trips_through_a_checkpoint(warm, data, tmp_path):        # (iv)
    a = _audit(warm, data)
    st = warm.audit_state_dict()
    torch.save({"audit_state": st}, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt", weights_only=False)
    fresh = Hvo6WaveformFamilySuite(sr=SR).train()
    _train(fresh, data, k=4, scale=0.7)                # completely different live training state
    fresh.load_audit_state(ck["audit_state"])
    assert _audit(fresh, data) == a
    with pytest.raises(KeyError):
        fresh.load_audit_state({"x": torch.zeros(1)})
    assert Hvo6WaveformFamilySuite(sr=SR).audit_state_dict() is None
    nbytes = sum(v.numel() * v.element_size() for v in st.values())
    assert nbytes < 2_000_000                          # small: <= (64x5x2 + 1024x128 + 128x24x2) floats


def test_auditor_baseline_and_eps_round_trip():
    part = {"F1": {"active": ["a"], "sentinel": ["s"]}}
    a = AntiGoodhartSentinelAuditor(part)
    a.calibrate_noise({"a": torch.rand(10).numpy(), "s": torch.rand(10).numpy()}, lambda f, v: float(v.mean()))
    a.record_refresh({"a": 1.0, "s": 1.0}, step=1)
    b = AntiGoodhartSentinelAuditor(part)
    b.load_state_dict(a.state_dict())
    assert b.baseline == a.baseline and b.eps_by_family == a.eps_by_family and b.record_refresh({"a": 0.5, "s": 0.5})


def test_trainer_wires_checkpoint_and_resume():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "scripts" / "train_v6_vocoder_48k.py").read_text()
    assert '"audit_state": hpl_v6.audit_state_dict()' in src and 'hpl_v6.load_audit_state(ck["audit_state"])' in src
    assert '"sentinel_auditor": sentinel_auditor.state_dict()' in src and "sentinel_auditor.load_state_dict" in src
