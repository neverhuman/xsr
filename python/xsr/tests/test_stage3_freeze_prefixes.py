"""Unit tests for Stage 3c fail-closed --freeze-prefixes invariance."""
from __future__ import annotations

import copy
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "train_v6_acoustic_e2e_48k.py"


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("train_v6_acoustic_e2e_48k", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyAcoustic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prosody_flow = nn.Linear(4, 4)
        self.prosody_proj = nn.Linear(4, 4)
        self.decoder = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.prosody_proj(self.prosody_flow(x)))


def test_freeze_prefixes_fail_closed_on_unmatched():
    mod = _load_trainer_module()
    ac = _TinyAcoustic()
    with pytest.raises(ValueError, match="matched 0 parameters"):
        mod.apply_freeze_prefixes(ac, None, "prosody_flow,nonexistent_head")


def test_freeze_prefixes_bit_exact_through_opt_l2sp_and_ema():
    mod = _load_trainer_module()
    torch.manual_seed(0)
    ac = _TinyAcoustic()
    ac_ema = copy.deepcopy(ac)
    init_sd = {k: v.detach().clone() for k, v in ac.state_dict().items()}
    anchor_sd = {k: torch.zeros_like(v) for k, v in ac.state_dict().items()}

    meta = mod.apply_freeze_prefixes(ac, None, "prosody_flow,prosody_proj")
    assert meta["prefixes"] == ["prosody_flow", "prosody_proj"]
    assert meta["n_tensors"] == 4
    assert set(meta["frozen_names"]) == {
        "prosody_flow.weight", "prosody_flow.bias",
        "prosody_proj.weight", "prosody_proj.bias",
    }

    trainable = [p for p in ac.parameters() if p.requires_grad]
    assert len(trainable) == 2
    opt = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=1e-2)
    l2_refs = mod.build_l2sp_anchor_refs(ac, anchor_sd, torch.device("cpu"))
    assert len(l2_refs) == 2

    x = torch.randn(2, 4)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = ac(x).pow(2).mean()
        loss.backward()
        opt.step()
        mod.apply_decoupled_l2sp(l2_refs, lr_cur=1e-2, lam=1.0)
        with torch.no_grad():
            for pe, p in zip(ac_ema.parameters(), ac.parameters()):
                if p.requires_grad:
                    pe.mul_(0.9).add_(p, alpha=0.1)

    for k in meta["frozen_names"]:
        assert torch.equal(ac.state_dict()[k], init_sd[k]), f"raw frozen tensor {k} changed!"
        assert torch.equal(ac_ema.state_dict()[k], init_sd[k]), f"EMA frozen tensor {k} changed!"

    for k in ("decoder.weight", "decoder.bias"):
        assert not torch.equal(ac.state_dict()[k], init_sd[k]), f"unfrozen tensor {k} did not move!"
        assert not torch.equal(ac_ema.state_dict()[k], init_sd[k]), f"unfrozen EMA {k} did not move!"


def test_freeze_prefixes_cli_exposed():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--freeze-prefixes" in proc.stdout
