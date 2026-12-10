"""RT-50: a baseline audit taken with empty banks (e.g. at step 0) must not silently measure degenerate terms."""
from __future__ import annotations

import math

import pytest
import torch

import test_rt50_audit_state as H          # shared synthetic clips / helpers (same directory)
from xsr.hvo6 import Hvo6WaveformFamilySuite
from xsr.hvo6.audit import AntiGoodhartSentinelAuditor

EXCLUDED = {"F1/cycle", "F1/cycle_w1", "F5/swd", "F5/cov"}


@pytest.fixture(scope="module")
def data():
    y = torch.stack([H._sig(1, 120.0), H._sig(2, 140.0)])
    x = torch.stack([H._sig(3, 121.0), H._sig(4, 139.0)]) * 0.9
    vuv = torch.zeros(2, H.T)
    vuv[:, : H.T // 2] = 1.0
    return {"x": x, "y": y, "vuv": vuv, "f0": vuv * 130.0}


def test_step0_baseline_excludes_the_degenerate_terms_and_stays_finite(data):
    s = Hvo6WaveformFamilySuite(sr=H.SR).train()           # nothing trained yet: all five banks empty
    m = H._audit(s, data)
    ex = s.audit_excluded_terms()
    assert set(ex) == EXCLUDED and all("row" in r for r in ex.values())
    assert not (EXCLUDED & set(m))                         # not reported, so never counted as a measurement
    assert all(math.isfinite(v) for v in m.values()) and "F5/lagged" in m and "F1/lpc_flatness" in m


def test_result_identical_after_training_forwards_with_exclusions_kept(data):
    s = Hvo6WaveformFamilySuite(sr=H.SR).train()
    a = H._audit(s, data)
    H._train(s, data, k=3, scale=1.3)
    b = H._audit(s, data)
    assert a == b and set(s.audit_excluded_terms()) == EXCLUDED


def test_baseline_with_populated_banks_excludes_nothing(data):
    s = Hvo6WaveformFamilySuite(sr=H.SR).train()
    H._train(s, data, k=2)
    m = H._audit(s, data)
    assert s.audit_excluded_terms() == {} and EXCLUDED <= set(m)


def test_exclusion_survives_a_checkpoint_round_trip(data, tmp_path):
    s = Hvo6WaveformFamilySuite(sr=H.SR).train()
    a = H._audit(s, data)
    torch.save({"audit_state": s.audit_state_dict()}, tmp_path / "ck.pt")
    fresh = Hvo6WaveformFamilySuite(sr=H.SR).train()
    H._train(fresh, data, k=2)
    fresh.load_audit_state(torch.load(tmp_path / "ck.pt", weights_only=False)["audit_state"])
    assert set(fresh.audit_excluded_terms()) == EXCLUDED and H._audit(fresh, data) == a


def test_a_family_left_without_a_sentinel_reports_no_sentinel_features(data):
    # w_pct > 0 makes F5/cov the only F5 sentinel; excluded at an empty baseline -> F5 has no sentinel measurement
    s = Hvo6WaveformFamilySuite(sr=H.SR, w_pct=0.5).train()
    assert s.partition["F5"]["sentinel"] == ("F5/cov",)
    m0 = H._audit(s, data)
    aud = AntiGoodhartSentinelAuditor(s.partition)
    z0 = {k: 1.0 for k in m0}
    aud.record_refresh(z0, step=0)
    z1 = {k: 0.2 if k.startswith("F5/") else 1.0 for k in m0}          # F5 active terms improve
    audits = aud.record_refresh(z1, step=1)
    assert audits["F5"].transfer_ratio is None and "no_sentinel_features" in audits["F5"].reasons


def test_trainer_logs_the_exclusions():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "scripts" / "train_v6_vocoder_48k.py").read_text()
    assert src.count('"audit_excluded_terms": hpl_v6.audit_excluded_terms()') == 2
