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
    ac_frozen_keys = frozenset(n for n in meta["frozen_names"] if not n.startswith("vocoder."))
    ac_swa_sd = None
    for swa_step in range(1, 21):
        opt.zero_grad(set_to_none=True)
        loss = ac(x).pow(2).mean()
        loss.backward()
        opt.step()
        mod.apply_decoupled_l2sp(l2_refs, lr_cur=1e-2, lam=1.0)
        with torch.no_grad():
            for pe, p in zip(ac_ema.parameters(), ac.parameters()):
                if p.requires_grad:
                    pe.mul_(0.9).add_(p, alpha=0.1)
            ac_swa_sd = mod._update_convex_swa(ac_swa_sd, ac.state_dict(), swa_step, frozen_keys=ac_frozen_keys)

    assert ac_swa_sd is not None
    for k in meta["frozen_names"]:
        assert torch.equal(ac.state_dict()[k], init_sd[k]), f"raw frozen tensor {k} changed!"
        assert torch.equal(ac_ema.state_dict()[k], init_sd[k]), f"EMA frozen tensor {k} changed!"
        assert torch.equal(ac_swa_sd[k], init_sd[k]), f"SWA frozen tensor {k} drifted!"

    for k in ("decoder.weight", "decoder.bias"):
        assert not torch.equal(ac.state_dict()[k], init_sd[k]), f"unfrozen tensor {k} did not move!"
        assert not torch.equal(ac_ema.state_dict()[k], init_sd[k]), f"unfrozen EMA {k} did not move!"
        assert not torch.equal(ac_swa_sd[k], init_sd[k]), f"unfrozen SWA {k} did not move!"


def test_convex_swa_large_tensor_no_ulp_drift_on_frozen_keys():
    """Regression test: 20+ SWA averages on a large FP32 tensor must have 0-ULP drift on frozen keys."""
    mod = _load_trainer_module()
    torch.manual_seed(42)
    frozen_t = torch.randn(1024, 128, dtype=torch.float32)
    trainable_t = torch.randn(64, 64, dtype=torch.float32)
    init_frozen = frozen_t.clone()
    swa_sd = None
    for n in range(1, 41):
        cur = {"prosody_flow.weight": frozen_t, "decoder.weight": trainable_t + 0.01 * n}
        swa_sd = mod._update_convex_swa(swa_sd, cur, n, frozen_keys=frozenset({"prosody_flow.weight"}))
    assert swa_sd is not None
    assert torch.equal(swa_sd["prosody_flow.weight"], init_frozen)
    assert not torch.equal(swa_sd["decoder.weight"], trainable_t)


def test_freeze_prefixes_cli_exposed():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--freeze-prefixes" in proc.stdout
