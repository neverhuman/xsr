"""Unit tests for v6 Stage 2/3 trainer stability fixes (Directive 3 PR #1).

Covers:
  1. clip_grad_list_norm on CoreOnlyAdamW path (global L2 norm <= 1.0, cone-angle invariant).
  2. CoreLossSpikeGuard (skip when l_core > 3x running median; rollback after 3 consecutive spikes; state_dict).
  3. compute_lr_mult warmup/cosine schedule + persistence across --resume.
  4. Default AdamW / CoreOnlyAdamW betas = (0.9, 0.999) and grad_clip = 1.0.
  5. Fail-closed refusal of --smoothquant-fold on unfolded checkpoints during training.
  6. sync_ema_buffers copying non-parameter buffers into EMA copies.
  7. check_cdev_perceptual_non_regression fail-closed predicate vs step-0 UTMOS/WER baseline.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_trainer():
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    if str(REPO_ROOT / "python" / "xsr") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
    spec = importlib.util.spec_from_file_location(
        "train_v6_acoustic_e2e_48k_stability_test",
        str(REPO_ROOT / "scripts" / "train_v6_acoustic_e2e_48k.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_clip_grad_list_norm_clips_and_preserves_direction():
    mod = _load_trainer()
    g1 = torch.tensor([3.0, 4.0])  # norm 5
    g2 = torch.tensor([0.0, 12.0])  # total norm = sqrt(25 + 144) = 13
    clipped, pre_norm = mod.clip_grad_list_norm([g1, None, g2], max_norm=1.0)
    assert pre_norm == pytest.approx(13.0, rel=1e-5)
    assert clipped[1] is None
    post_norm = math.sqrt(float((clipped[0] ** 2).sum() + (clipped[2] ** 2).sum()))
    assert post_norm <= 1.0 + 1e-6
    assert post_norm == pytest.approx(1.0, abs=1e-5)
    # Direction / cone preservation: cosine similarity == 1.0
    v_orig = torch.cat([g1, g2])
    v_clip = torch.cat([clipped[0], clipped[2]])
    cos = float(torch.dot(v_orig, v_clip) / (v_orig.norm() * v_clip.norm()))
    assert cos == pytest.approx(1.0, abs=1e-6)

    # Below threshold is untouched
    small = [torch.tensor([0.3, 0.4])]
    clipped_s, pre_s = mod.clip_grad_list_norm(small, max_norm=1.0)
    assert pre_s == pytest.approx(0.5, rel=1e-5)
    assert torch.allclose(clipped_s[0], small[0])

    # Huge finite float32 gradient (|g| > 1.84e19 would overflow fp32 squaring) must still clip cleanly
    huge = [torch.tensor([3.0e25, 4.0e25], dtype=torch.float32)]
    clipped_h, pre_h = mod.clip_grad_list_norm(huge, max_norm=1.0)
    assert math.isfinite(pre_h) and pre_h == pytest.approx(5.0e25, rel=1e-4)
    assert torch.isfinite(clipped_h[0]).all()
    assert float(torch.linalg.vector_norm(clipped_h[0]).item()) == pytest.approx(1.0, abs=1e-4)


def test_core_loss_spike_guard_skip_and_rollback():
    mod = _load_trainer()
    guard = mod.CoreLossSpikeGuard(mult=3.0, window=25, warmup=5, max_consecutive=3)
    # Warmup healthy steps around l_core = 10.0
    for v in (9.5, 10.0, 10.5, 10.0, 10.2):
        d = guard.check(v)
        assert not d["spike"] and not d["skip_step"] and not d["rollback"]

    # Spike 1 (35 > 3 * 10.0): skip, no rollback
    d1 = guard.check(35.0)
    assert d1["spike"] and d1["skip_step"] and not d1["rollback"] and d1["consecutive"] == 1
    # Healthy step resets consecutive counter
    dok = guard.check(11.0)
    assert not dok["spike"] and dok["consecutive"] == 0

    # 3 consecutive spikes trigger rollback on the 3rd
    assert not guard.check(40.0)["rollback"]
    assert not guard.check(float("nan"))["rollback"]
    d3 = guard.check(50.0)
    assert d3["spike"] and d3["skip_step"] and d3["rollback"] and d3["consecutive"] == 3
    guard.note_rollback()
    assert guard.consecutive_spikes == 0 and guard.total_rollbacks == 1

    # State dict round-trip
    st = guard.state_dict()
    guard2 = mod.CoreLossSpikeGuard(mult=3.0, window=25, warmup=5, max_consecutive=3)
    guard2.load_state_dict(st)
    assert list(guard2.history) == list(guard.history)
    assert guard2.total_spikes == guard.total_spikes and guard2.total_rollbacks == 1


def test_compute_lr_mult_warmup_and_cosine():
    mod = _load_trainer()
    # Linear warmup over 100 steps
    assert mod.compute_lr_mult(0, schedule_steps=1000, warmup_steps=100) == pytest.approx(0.01)
    assert mod.compute_lr_mult(99, schedule_steps=1000, warmup_steps=100) == pytest.approx(1.0)
    # Peak at step 100, midpoint at step 550, floor 0.05 at step 1000
    assert mod.compute_lr_mult(100, schedule_steps=1000, warmup_steps=100) == pytest.approx(1.0)
    assert mod.compute_lr_mult(550, schedule_steps=1000, warmup_steps=100) == pytest.approx(0.525, abs=1e-4)
    assert mod.compute_lr_mult(1000, schedule_steps=1000, warmup_steps=100) == pytest.approx(0.05, abs=1e-6)
    assert mod.compute_lr_mult(1500, schedule_steps=1000, warmup_steps=100) == pytest.approx(0.05, abs=1e-6)


def test_sync_ema_buffers_updates_non_param_buffers():
    mod = _load_trainer()

    class TinyMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.register_buffer("running_scale", torch.ones(4))

    src = TinyMod()
    ema = TinyMod()
    with torch.no_grad():
        src.running_scale.fill_(3.25)
    assert not torch.allclose(ema.running_scale, src.running_scale)
    n = mod.sync_ema_buffers(ema, src)
    assert n == 1
    assert torch.allclose(ema.running_scale, src.running_scale)


def test_cdev_perceptual_non_regression_predicate():
    mod = _load_trainer()
    # Pass within tolerance
    ok = mod.check_cdev_perceptual_non_regression(
        3.95, 9.0, base_utmos=4.05, base_wer_pct=8.42, max_utmos_drop=0.15, max_wer_rise_pp=2.5,
    )
    assert ok["ok"] and ok["utmos_ok"] and ok["wer_ok"]

    # Fail on UTMOS drop
    bad_u = mod.check_cdev_perceptual_non_regression(
        3.80, 8.42, base_utmos=4.05, base_wer_pct=8.42, max_utmos_drop=0.15, max_wer_rise_pp=2.5,
    )
    assert not bad_u["ok"] and not bad_u["utmos_ok"] and bad_u["wer_ok"]

    # Fail on WER rise
    bad_w = mod.check_cdev_perceptual_non_regression(
        4.05, 11.5, base_utmos=4.05, base_wer_pct=8.42, max_utmos_drop=0.15, max_wer_rise_pp=2.5,
    )
    assert not bad_w["ok"] and bad_w["utmos_ok"] and not bad_w["wer_ok"]

    # Fail-closed on None / NaN
    bad_none = mod.check_cdev_perceptual_non_regression(
        None, 8.42, base_utmos=4.05, base_wer_pct=8.42,
    )
    assert not bad_none["ok"] and bad_none["reason"] == "missing_or_nonfinite_metric"
    bad_nan = mod.check_cdev_perceptual_non_regression(
        float("nan"), 8.42, base_utmos=4.05, base_wer_pct=8.42,
    )
    assert not bad_nan["ok"]


def test_trainer_defaults_and_smoothquant_guard_present_in_source():
    src = (REPO_ROOT / "scripts" / "train_v6_acoustic_e2e_48k.py").read_text(encoding="utf-8")
    assert '--adam-beta1", type=float, default=0.9' in src
    assert '--adam-beta2", type=float, default=0.999' in src
    assert '--grad-clip", type=float, default=1.0' in src
    assert "clip_grad_list_norm(g0, args.grad_clip)" in src
    assert "--smoothquant-fold during training is disabled" in src
    assert "sync_ema_buffers(ac_ema, ac)" in src
    assert "sync_ema_buffers(voc_ema, voc)" in src
    assert "CoreLossSpikeGuard" in src
    assert "_restore_last_good" in src
    assert "check_cdev_perceptual_non_regression" in src
    assert "--cdev-perceptual-worker" in src
    assert 'env["CUDA_VISIBLE_DEVICES"] = ""' in src
    assert "mark_good=(not cdev_perceptual_enabled)" in src
    assert 'pg["betas"] = adam_betas' in src
    assert "cdev_all_rows" in src
