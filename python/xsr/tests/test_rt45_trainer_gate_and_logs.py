"""RT-45 items 5-7: rho gate calibration, logging helpers, --w-pct partition, log-only diagnostics."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TRAINER = REPO_ROOT / "scripts" / "train_v6_vocoder_48k.py"


@pytest.fixture(scope="module")
def tr():
    spec = importlib.util.spec_from_file_location("train_v6_vocoder_48k_rt45", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


LIVE_W1 = [34.7, 20.4, 15.9]           # dev_w1_2ms over the first three refreshes of the live runs


# ------------------------------------------------------------------ item 5: gate
def test_legacy_absolute_gate_can_never_be_earned_from_a_35ms_start(tr):
    g = tr.W1Gate("absolute")
    assert [g.check(v, i) for i, v in enumerate(LIVE_W1)] == [False, False, False]


def test_relative_gate_passes_on_first_refresh_and_improvement_fails_on_regression(tr):
    g = tr.W1Gate("relative", rel_tol=0.05, abs_tol=0.25)
    assert [g.check(v, i) for i, v in enumerate(LIVE_W1)] == [True, True, True]
    assert g.baseline == 34.7 and g.baseline_step == 0
    assert g.check(34.7 * 1.05 + 0.25, 3) and not g.check(34.7 * 1.05 + 0.26, 4)
    assert not g.check(float("nan"), 5) and not g.check(float("inf"), 6)


def test_gate_baseline_survives_checkpoint_resume(tr, tmp_path):
    g = tr.W1Gate("relative")
    g.check(20.0, 1500)
    torch.save({"rho_gate": g.state_dict()}, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt", weights_only=False)
    g2 = tr.W1Gate("relative")
    g2.load_state_dict(ck["rho_gate"])
    assert g2.baseline == 20.0 and g2.baseline_step == 1500
    assert not g2.check(25.0, 3000)                      # a fresh gate would adopt 25.0 as baseline and pass
    assert tr.W1Gate("relative").check(25.0, 3000)
    # CLI settings are not overridden by the checkpoint
    g3 = tr.W1Gate("absolute", abs_threshold=7.0)
    g3.load_state_dict(ck["rho_gate"])
    assert g3.mode == "absolute" and g3.abs_threshold == 7.0 and g3.baseline == 20.0


def test_trainer_wires_gate_into_checkpoint_resume_and_run_config():
    src = TRAINER.read_text()
    assert '"rho_gate": w1_gate.state_dict()' in src and 'w1_gate.load_state_dict(ck["rho_gate"])' in src
    assert '"rho_gate": w1_gate.describe()' in src
    code = "\n".join(ln.split("#")[0] for ln in src.splitlines())
    assert "wer_ok" not in code.replace("wer_ok=w1_ok", "")        # no WER-named logging left (API kwarg only)


def test_rho_follows_the_gate_mode_like_the_live_runs(tr):
    from xsr.hvo6.controller import RhoSchedule

    def run(mode):
        rs = RhoSchedule(levels=(0.0, 0.05, 0.10, 0.15), transfer_min=0.5, floor=0.02, rho0=0.05)
        g = tr.W1Gate(mode)
        out = [tr.refresh_decision(rho_sched=rs, w1_gate=g, step=i, dev_w1_2ms=v, anchor_ok=True, t_agg=0.9,
                                   audits_present=True) for i, v in enumerate(LIVE_W1)]
        return [o["rho_after"] for o in out], out
    assert run("absolute")[0] == [0.025, 0.02, 0.02]                       # the observed 0.05 -> 0.025 -> 0.02
    rhos, recs = run("relative")
    assert rhos == [0.10, 0.15, 0.15]
    assert recs[0]["w1_gate"]["mode"] == "relative" and recs[0]["w1_gate"]["baseline_dev_w1_2ms"] == 34.7
    assert recs[0]["transfer_min"] == 0.5 and recs[0]["rho_floor"] == 0.02 and "w1_2ms_gate_ok" in recs[0]


def test_cli_defaults_and_flags(tr, monkeypatch, tmp_path):
    # the defaults must reproduce today's numbers except for the gate mode
    src = TRAINER.read_text()
    for needle in ('"--transfer-min", type=float, default=0.50', '"--rho-floor", type=float, default=0.02',
                   '"--rho-gate-abs-threshold", type=float, default=6.0', '"--rho-gate-mode", default="relative"',
                   '"--w-pct", type=float, default=0.0'):
        assert needle in src


# ------------------------------------------------------------------ item 6: logging
def test_fam_ctrl_record_from_a_real_controller_step(tr):
    from xsr.hvo6.controller import FullParameterBudgetController

    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(6)), torch.nn.Parameter(torch.randn(4))]
    ctl = FullParameterBudgetController(ps, rho=0.1)
    g0 = [torch.randn(6), torch.randn(4)]
    fam = {"F1": [torch.randn(6), torch.randn(4)], "F2": [torch.randn(6), torch.randn(4)]}
    step = ctl.combine(g0, fam, {"core": g0})
    rec = tr._fam_ctrl_record(step.diagnostics)
    assert set(rec) >= {"F1", "F2"}
    for f in ("F1", "F2"):
        assert set(rec[f]) == {"norm", "c", "h_norm", "h_share"} and rec[f]["norm"] > 0
    assert tr._num(step.diagnostics["h_norm"]) is not None and tr._num(step.diagnostics["g0_norm"]) > 0
    assert tr._fam_ctrl_record({}) == {} and tr._num(float("nan")) is None


def test_wlm_is_carried_to_the_odd_step_record():
    src = TRAINER.read_text()
    assert '"wlm": None if last_wlm is None else round(last_wlm, 4)' in src and '"wlm_step": last_wlm_step' in src
    assert "last_wlm, last_wlm_step = acc_wlm, step + 1" in src


# ------------------------------------------------------------------ item 6c: --w-pct
def test_w_pct_moves_pct_to_active_changes_hash_and_refuses_empty_sentinel_set(monkeypatch):
    from xsr.hvo6 import Hvo6WaveformFamilySuite, SENTINEL_PARTITION_V6, sentinel_partition_sha256
    from xsr.hvo6 import production_loss as pl

    base = Hvo6WaveformFamilySuite(sr=48_000)
    on = Hvo6WaveformFamilySuite(sr=48_000, w_pct=0.5)
    assert base.f5_coupling.w_pct == 0.0 and base.partition_sha256 == sentinel_partition_sha256()
    assert on.f5_coupling.w_pct == 0.5 and on.partition_sha256 != base.partition_sha256
    assert "F5/pct" in on.partition["F5"]["active"] and "F5/pct" not in on.partition["F5"]["sentinel"]
    assert on.partition["F5"]["sentinel"] == ("F5/cov",)             # F5's remaining sentinel
    assert SENTINEL_PARTITION_V6["F5"]["sentinel"] == ("F5/pct", "F5/cov")      # pinned constant untouched
    part = {f: {k: tuple(v) for k, v in d.items()} for f, d in SENTINEL_PARTITION_V6.items()}
    part["F5"]["sentinel"] = ("F5/pct",)
    monkeypatch.setattr(pl, "SENTINEL_PARTITION_V6", part)
    with pytest.raises(ValueError, match="without any sentinel"):
        Hvo6WaveformFamilySuite(sr=48_000, w_pct=0.5)
    Hvo6WaveformFamilySuite(sr=48_000, w_pct=0.0)                      # default still fine


# ------------------------------------------------------------------ item 7: diagnostics
def test_diagnostics_degrade_instead_of_failing(tr, tmp_path):
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(48000, dtype=np.float32), 48000)
    r = tr.run_physiology_diagnostics([wav], max_clips=2, timeout_s=5, scorer=tmp_path / "nope.py")
    assert r["status"] == "unavailable" and "scorer missing" in r["reason"] and r["diagnostic_only"]
    r = tr.run_physiology_diagnostics([wav], max_clips=2, timeout_s=5, anchors=tmp_path / "nope.json")
    assert r["status"] == "unavailable" and "anchor bank missing" in r["reason"]
    r = tr.run_physiology_diagnostics([wav], max_clips=0, timeout_s=5)
    assert r["status"] == "unavailable"
    bad = tmp_path / "bad_scorer.py"
    bad.write_text("raise ImportError('No module named soxr')\n")
    fake_bank = tmp_path / "bank.json"
    fake_bank.write_text("{}")
    r = tr.run_physiology_diagnostics([wav], max_clips=1, timeout_s=60, scorer=bad, anchors=fake_bank)
    assert r["status"] == "unavailable" and "soxr" in r["reason"]
    slow = tmp_path / "slow_scorer.py"
    slow.write_text("import time\ntime.sleep(60)\n")
    r = tr.run_physiology_diagnostics([wav], max_clips=1, timeout_s=1.5, scorer=slow, anchors=fake_bank)
    assert r["status"] == "unavailable" and "timeout" in r["reason"] and r["wall_s"] < 20


@pytest.mark.skipif(not Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/human_ref_profiles_v6.json").is_file(),
                    reason="pinned anchor bank only on some hosts")
def test_diagnostics_real_scorer_on_synthetic_clips(tr, tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("soxr")
    rng = np.random.default_rng(0)
    t = np.arange(48000 * 2) / 48000
    env = (np.sin(2 * np.pi * 3 * t) > 0).astype(float)
    for i in range(2):
        y = 0.1 * np.sin(2 * np.pi * (120 + 10 * i) * t) * env + 0.01 * rng.standard_normal(t.size)
        sf.write(tmp_path / f"c{i}.wav", y.astype(np.float32), 48000, subtype="PCM_16")
    r = tr.run_physiology_diagnostics(sorted(tmp_path.glob("*.wav")), max_clips=2, timeout_s=300)
    assert r["status"] == "ok", r
    for k in ("onset_rise20_ms", "onset_pre_echo_db", "pct_bandpass_dist", "mod_gt_12_5hz_share", "glottal_micro_dist"):
        assert k in r
    assert r["diagnostic_only"] is True


def test_diagnostics_can_never_reach_the_gating_code_path(tr):
    # (1) the decision function has no way to receive them
    params = set(inspect.signature(tr.refresh_decision).parameters)
    assert not any("diag" in p or "physio" in p for p in params)
    # (2) in main(): the diagnostics result is bound once, used only as an argument of _write_refresh_log, and that
    #     happens after the gate/rho/trust decisions of the same refresh.
    tree = ast.parse(TRAINER.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    uses, decision_line, apply_line, call_line = [], None, None, None
    parents = {}
    for node in ast.walk(main):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node
    for node in ast.walk(main):
        if isinstance(node, ast.Name) and node.id == "_diag_result" and isinstance(node.ctx, ast.Load):
            uses.append(node)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "refresh_decision":
            decision_line = node.lineno
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "apply_to":
            apply_line = node.lineno
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "run_physiology_diagnostics":
            call_line = node.lineno
    assert uses and call_line and decision_line and apply_line
    assert call_line > decision_line and call_line > apply_line
    for u in uses:                                                   # climb to the enclosing call
        p = parents[u]
        while not isinstance(p, ast.Call):
            p = parents[p]
        assert getattr(p.func, "id", None) == "_write_refresh_log", f"diagnostics used outside the logger at line {u.lineno}"
    # nothing else in the trainer mentions the diagnostics key or the runner
    src_lines = TRAINER.read_text().splitlines()
    mentions = [i + 1 for i, ln in enumerate(src_lines) if "run_physiology_diagnostics(" in ln and "def " not in ln]
    assert len(mentions) == 1
    assert sum("PHYSIO_DIAG_KEY" in ln for ln in src_lines) == 2    # definition + the log record
    # RT-46 closure-floor diagnostics obey the same rule
    cf_uses = [n for n in ast.walk(main) if isinstance(n, ast.Name) and n.id == "_closure_diag" and isinstance(n.ctx, ast.Load)]
    assert cf_uses
    for u in cf_uses:
        p = parents[u]
        while not isinstance(p, ast.Call):
            p = parents[p]
        assert getattr(p.func, "id", None) == "_write_refresh_log"


def test_set_pct_weight_is_equivalent_to_the_constructor_argument(monkeypatch):
    from xsr.hvo6 import Hvo6WaveformFamilySuite, SENTINEL_PARTITION_V6
    from xsr.hvo6 import production_loss as pl

    ref = Hvo6WaveformFamilySuite(sr=48_000, w_pct=0.5)
    s = Hvo6WaveformFamilySuite(sr=48_000)
    h0 = s.partition_sha256
    s.set_pct_weight(0.5)
    assert s.f5_coupling.w_pct == 0.5 and s.partition == ref.partition and s.partition_sha256 == ref.partition_sha256 != h0
    s.set_pct_weight(0.0)
    assert s.f5_coupling.w_pct == 0.0 and s.partition_sha256 == h0
    with pytest.raises(ValueError):
        s.set_pct_weight(-1.0)
    part = {f: {k: tuple(v) for k, v in d.items()} for f, d in SENTINEL_PARTITION_V6.items()}
    part["F5"]["sentinel"] = ("F5/pct",)
    monkeypatch.setattr(pl, "SENTINEL_PARTITION_V6", part)
    before = (s.partition, s.partition_sha256)
    with pytest.raises(ValueError, match="without any sentinel"):
        s.set_pct_weight(0.5)
    assert s.f5_coupling.w_pct == 0.0 and s.w_pct == 0.0 and (s.partition, s.partition_sha256) == before
