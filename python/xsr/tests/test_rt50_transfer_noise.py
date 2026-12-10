"""RT-50: the transfer leg of the rho gate must not be driven by measurement noise (and must still cut on Goodhart)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from xsr.hvo6.audit import AntiGoodhartSentinelAuditor
from xsr.hvo6.controller import RhoSchedule

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FAMS = ("F1", "F2", "F3", "F4")
N_CLIPS = 24
SIGMA = 0.5


@pytest.fixture(scope="module")
def tr():
    spec = importlib.util.spec_from_file_location("train_v6_vocoder_48k_rt50", REPO_ROOT / "scripts" / "train_v6_vocoder_48k.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _partition():
    return {f: {"active": [f"{f}/a{i}" for i in range(3)], "sentinel": [f"{f}/s{i}" for i in range(2)]} for f in FAMS}


def _clips(rng, act, sen):
    """per-clip metric = |offset| + clip noise; the audit input is the mean over clips (distance-like, noise floor 0)."""
    out = {}
    for f in FAMS:
        for fid in _partition()[f]["active"]:
            out[fid] = act[f] + SIGMA * rng.standard_normal(N_CLIPS)
        for fid in _partition()[f]["sentinel"]:
            out[fid] = sen[f] + SIGMA * rng.standard_normal(N_CLIPS)
    return out


def _mean(fid, v):
    return float(np.mean(v))


def _refresh_pair(tr, *, base, new, seed, eps_mode="noise", aggregate="min", rho0=0.15, w1=(20.0, 19.0), anchor_ok=True,
                  nudge=None):
    """baseline refresh then one later refresh; returns (audits, decision, auditor)."""
    rng = np.random.default_rng(seed)
    aud = AntiGoodhartSentinelAuditor(_partition(), transfer_min=0.3)
    c0 = _clips(rng, *base)
    if eps_mode == "noise":
        aud.calibrate_noise(c0, _mean, k=tr.AUDIT_EPS_K, n_boot=tr.AUDIT_BOOTSTRAP_N, seed=tr.AUDIT_BOOTSTRAP_SEED)
    aud.record_refresh({k: float(np.mean(v)) for k, v in c0.items()}, step=500)
    c1 = _clips(rng, *new) if nudge is None else {                 # same clips, shifted by less than the noise level
        k: v + (-nudge if "/a" in k else nudge) for k, v in c0.items()}
    audits = aud.record_refresh({k: float(np.mean(v)) for k, v in c1.items()}, step=1000)
    rs = RhoSchedule(levels=(0.0, 0.05, 0.10, 0.15), transfer_min=0.5, floor=0.02, rho0=rho0)
    gate = tr.W1Gate("relative")
    gate.check(w1[0], 500)
    dec = tr.refresh_decision(rho_sched=rs, w1_gate=gate, step=1000, dev_w1_2ms=w1[1], anchor_ok=anchor_ok,
                              t_agg=aud.family_transfer(audits), audits_present=bool(audits), transfer_aggregate=aggregate,
                              defined_summary=aud.defined_summary(audits))
    return audits, dec, aud


def _same(v):
    return {f: v for f in FAMS}


# ----------------------------------------------------------------------------------- (a) eps from noise
def test_bootstrap_is_deterministic_uses_at_least_200_resamples_and_scales_with_noise(tr):
    rng = np.random.default_rng(0)
    aud = AntiGoodhartSentinelAuditor(_partition())
    clips = _clips(rng, _same(2.0), _same(2.0))
    r1 = aud.calibrate_noise(clips, _mean, k=2.0, n_boot=200, seed=1)
    r2 = AntiGoodhartSentinelAuditor(_partition()).calibrate_noise(clips, _mean, k=2.0, n_boot=200, seed=1)
    assert r1 == r2 and r1["n_boot"] >= 200 and r1["k"] == 2.0 and r1["n_clips"] == N_CLIPS
    for f in FAMS:
        assert r1["eps_active"][f] == pytest.approx(2.0 * r1["se_active"][f])
        # mean of 3 features x 24 clips: SE ~ sigma/sqrt(24) / sqrt(3) in the offset region
        assert 0.3 * SIGMA / np.sqrt(N_CLIPS * 3) < r1["se_active"][f] < 3 * SIGMA / np.sqrt(N_CLIPS)
        assert "F1" in r1["se_sentinel"]
    noisy = {k: v * 1.0 + (np.random.default_rng(1).standard_normal(N_CLIPS) * 2.0) for k, v in clips.items()}
    r3 = AntiGoodhartSentinelAuditor(_partition()).calibrate_noise(noisy, _mean, k=2.0, n_boot=200, seed=1)
    assert r3["se_active"]["F1"] > 2 * r1["se_active"]["F1"]
    with pytest.raises(ValueError):
        aud.calibrate_noise(clips, _mean, n_boot=50)


def test_per_family_eps_mapping_and_scalar_form_both_work():
    aud_s = AntiGoodhartSentinelAuditor(_partition(), eps=0.3)
    assert all(aud_s.eps_for(f) == 0.3 for f in FAMS)
    aud_m = AntiGoodhartSentinelAuditor(_partition(), eps={"F1": 0.5, "F2": 0.1})
    assert aud_m.eps_for("F1") == 0.5 and aud_m.eps_for("F2") == 0.1 and aud_m.eps_for("F3") == 1e-6
    assert AntiGoodhartSentinelAuditor(_partition()).eps_for("F1") == 1e-6                  # unchanged default (e2e trainer)
    # from_bank forwards eps (Lane 4 passes a scalar there)
    import inspect
    assert "eps" in inspect.signature(AntiGoodhartSentinelAuditor.__init__).parameters


# ----------------------------------------------------------------------------------- (b) undefined / hold
def test_noise_only_movement_leaves_T_undefined_and_rho_unchanged(tr):
    base = (_same(2.0), _same(2.0))
    for seed in range(5):
        # movement far below the measurement noise (~0.06): active distance -0.02, sentinel +0.02
        audits, dec, aud = _refresh_pair(tr, base=base, new=base, seed=seed, nudge=0.02)
        assert all(a.delta_active > 0 and a.delta_active < a.eps for a in audits.values())     # "improved", but inside eps
        assert all(a.transfer_ratio is None and a.defined is False and not a.decay for a in audits.values())
        assert dec["transfer_defined"] is False and dec["evaluated"] is False
        assert dec["rho_before"] == dec["rho_after"] == 0.15                          # holds: neither rises nor halves
        d = dec["defined_families"]
        assert d["n_defined"] == 0 and d["n_families"] == 4 and d["fewer_than_half_defined"] is True
        assert aud.trust_deltas(audits) == {}
        # the legacy scalar eps would have called the same data a (failing) transfer measurement
        a2, d2, _ = _refresh_pair(tr, base=base, new=base, seed=seed, nudge=0.02, eps_mode="scalar")
        assert d2["transfer_defined"] and d2["rho_after"] < d2["rho_before"]


def test_legacy_scalar_eps_is_driven_by_noise_and_cuts_rho(tr):
    """The bug: identical true distributions, only clip noise differs -> some family 'improves' by > 1e-6 and
    the family minimum halves rho at (almost) every refresh.  The noise rule defines far fewer / cuts far less."""
    base = (_same(2.0), _same(2.0))
    legacy_cut = noise_cut = legacy_def = noise_def = 0
    n = 120
    for seed in range(n):
        _, d_old, _ = _refresh_pair(tr, base=base, new=base, seed=seed, eps_mode="scalar")
        _, d_new, _ = _refresh_pair(tr, base=base, new=base, seed=seed, eps_mode="noise")
        legacy_cut += d_old["rho_after"] < d_old["rho_before"]
        noise_cut += d_new["rho_after"] < d_new["rho_before"]
        legacy_def += d_old["transfer_defined"]
        noise_def += d_new["transfer_defined"]
    assert legacy_def > 0.9 * n and legacy_cut > 0.8 * n
    assert noise_def < 0.45 * n and noise_cut < 0.45 * n and noise_cut < 0.6 * legacy_cut


# ----------------------------------------------------------------------------------- anti-Goodhart survives
def test_real_improvement_with_matching_sentinel_defines_T_and_lets_rho_rise(tr):
    audits, dec, _ = _refresh_pair(tr, base=(_same(2.0), _same(2.0)), new=(_same(1.0), _same(1.0)), seed=3, rho0=0.05)
    assert all(a.defined for a in audits.values()) and dec["transfer_ratio"] >= 0.5
    assert dec["evaluated"] and dec["rho_after"] == 0.10 > dec["rho_before"]


def _goodhart_scenario(tr, aggregate="min", sentinel=2.0):
    return _refresh_pair(tr, base=(_same(2.0), _same(2.0)), new=(_same(1.0), _same(sentinel)), seed=4, aggregate=aggregate)


@pytest.mark.parametrize("sentinel", [2.0, 2.4])             # flat / worsening sentinel
def test_real_active_improvement_with_flat_or_worse_sentinel_still_cuts_rho(tr, sentinel):
    audits, dec, _ = _goodhart_scenario(tr, sentinel=sentinel)
    assert all(a.defined and a.transfer_ratio < 0.5 for a in audits.values())
    assert dec["transfer_ratio"] is not None and dec["transfer_ratio"] < 0.5
    assert dec["rho_after"] == 0.075 < dec["rho_before"]                                    # halved


def test_the_goodhart_test_has_teeth_it_fails_if_the_cut_is_removed(tr, monkeypatch):
    # mutation: a transfer aggregate that ignores the audit (the cut removed) must make the previous assertion fail
    monkeypatch.setattr(AntiGoodhartSentinelAuditor, "family_transfer", lambda self, audits: None)
    with pytest.raises(AssertionError):
        test_real_active_improvement_with_flat_or_worse_sentinel_still_cuts_rho(tr, 2.0)


# ----------------------------------------------------------------------------------- aggregate option
def test_aggregate_option_defaults_to_min_and_trust_only_changes_only_the_rho_leg(tr):
    assert "default=\"min\"" in (REPO_ROOT / "scripts" / "train_v6_vocoder_48k.py").read_text().split("--transfer-aggregate")[1][:200]
    _, d_min, aud = _goodhart_scenario(tr, aggregate="min")
    _, d_tr, _ = _goodhart_scenario(tr, aggregate="trust_only")
    assert d_min["rho_after"] < d_min["rho_before"] and d_tr["rho_after"] >= d_tr["rho_before"]
    assert d_tr["transfer_ratio"] == d_min["transfer_ratio"]                       # raw T still reported
    audits = _goodhart_scenario(tr)[0]
    assert aud.trust_deltas(audits) and all(v < 0 for v in aud.trust_deltas(audits).values())   # trust decay unchanged
    with pytest.raises(ValueError):
        _refresh_pair(tr, base=(_same(2.0), _same(2.0)), new=(_same(1.0), _same(1.0)), seed=1, aggregate="bogus")


def test_trainer_wiring(tr):
    src = (REPO_ROOT / "scripts" / "train_v6_vocoder_48k.py").read_text()
    assert "sentinel_auditor.calibrate_noise(" in src and "AUDIT_EPS_K = 2.0" in src and "AUDIT_BOOTSTRAP_N = 200" in src
    assert '"--audit-clips", type=int, default=24' in src and '"--audit-eps-mode", default="noise"' in src
    assert 'rc["audit_noise"]' in src and '"audit_noise": audit_noise' in src
    assert "--audit-eps-k" not in src                                               # k is fixed in advance, not tunable
