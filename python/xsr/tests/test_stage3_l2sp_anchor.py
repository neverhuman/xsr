"""Unit tests for Stage 3b decoupled L2-SP anchor regularization."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "train_v6_acoustic_e2e_48k.py"


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("train_v6_acoustic_e2e_48k", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decoupled_l2sp_exact_pullback_and_noop():
    mod = _load_trainer_module()
    net = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    anchor_sd = {k: torch.zeros_like(v) for k, v in net.state_dict().items()}
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(2.0)

    refs = mod.build_l2sp_anchor_refs(net, anchor_sd, torch.device("cpu"))
    assert len(refs) == 4

    # lam = 0.0 is an exact no-op on weights while still reporting distance
    d0 = mod.apply_decoupled_l2sp(refs, lr_cur=1e-5, lam=0.0)
    assert d0 > 0.0
    for p in net.parameters():
        assert torch.allclose(p, torch.full_like(p, 2.0))

    # lam = 150.0, lr = 1e-5 -> step_frac = 0.0015 -> p_new = 2.0 * (1 - 0.0015) = 1.997
    d1 = mod.apply_decoupled_l2sp(refs, lr_cur=1e-5, lam=150.0)
    assert d1 < d0
    for p in net.parameters():
        assert torch.allclose(p, torch.full_like(p, 2.0 * (1.0 - 0.0015)), atol=1e-6)

    # max_step_frac clamps huge lr*lam safely
    d2 = mod.apply_decoupled_l2sp(refs, lr_cur=1.0, lam=100.0, max_step_frac=0.05)
    assert d2 < d1
    for p in net.parameters():
        assert torch.allclose(p, torch.full_like(p, 2.0 * (1.0 - 0.0015) * 0.95), atol=1e-6)


def test_l2sp_cli_flags_exposed():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--l2sp-anchor" in proc.stdout
    assert "--l2sp-acoustic" in proc.stdout
    assert "--l2sp-vocoder" in proc.stdout
