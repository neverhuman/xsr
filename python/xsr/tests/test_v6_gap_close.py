"""Spec gaps still open on main after PR #26.

Family shares, the §4.7 pause-speed law, plan-side terms outside the balancer,
and the signed robust-z overshoot.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from xsr.g2p import B_COMMA_ID, SP_LONG_ID
from xsr.hvo6.controller import NOMINAL_FAMILY_SHARES
from xsr.hvo6.production_loss import compute_signed_overshoot

REPO = Path(__file__).resolve().parents[3]

SPEC_SHARES = {
    "F1": 0.16,
    "F2": 0.16,
    "F3": 0.14,
    "F4": 0.14,
    "F5": 0.12,
    "F6": 0.10,
    "F7": 0.10,
    "F8": 0.08,
}


def _load(rel: str, name: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_family_shares_match_differentiable_spec_12_2():
    assert NOMINAL_FAMILY_SHARES == SPEC_SHARES
    assert sum(NOMINAL_FAMILY_SHARES.values()) == pytest.approx(1.0)
    assert max(NOMINAL_FAMILY_SHARES.values()) <= 0.22


def test_pause_speed_law_matches_section_4_7():
    mod = _load("scripts/train_v6_acoustic_e2e_48k.py", "train_v6_ac_gap")
    by_name = {}
    for tokens, gamma, floor in mod.PAUSE_SPEED_LAW_V6:
        if mod.B_COMMA_ID in tokens:
            by_name["comma"] = (gamma, floor)
        if mod.B_SEMI_ID in tokens and mod.B_COLON_ID in tokens:
            by_name["clause"] = (gamma, floor)
        if mod.SP_LONG_ID in tokens and mod.B_ELLIPSIS_ID in tokens:
            by_name["sentence"] = (gamma, floor)
        if mod.B_PARAGRAPH_ID in tokens:
            by_name["paragraph"] = (gamma, floor)
    assert by_name == {
        "comma": (0.8, 0.0),
        "clause": (0.5, 120.0),
        "sentence": (0.5, 200.0),
        "paragraph": (0.4, 400.0),
    }
    stay = mod.speed_pause_target(torch.tensor([165.0]), 1.5, 0.5, 200.0)
    mid = mod.speed_pause_target(torch.tensor([300.0]), 1.5, 0.5, 200.0)
    capped = mod.speed_pause_target(torch.tensor([450.0]), 1.5, 0.4, 400.0)
    short = mod.speed_pause_target(torch.tensor([80.0]), 1.5, 0.5, 200.0)
    assert float(stay) == pytest.approx(165.0, abs=1e-3)
    assert float(mid) == pytest.approx(300.0 * (1.5 ** -0.5), abs=1e-2)
    assert float(capped) == pytest.approx(400.0, abs=1e-3)
    assert float(short) == pytest.approx(80.0, abs=1e-3)
    comma_short = mod.speed_pause_target(torch.tensor([80.0]), 1.5, 0.8, 0.0)
    assert float(comma_short) < 80.0


def test_pause_loss_is_zero_on_the_law_and_positive_when_collapsed():
    mod = _load("scripts/train_v6_acoustic_e2e_48k.py", "train_v6_ac_gap_loss")
    ids = torch.tensor([[SP_LONG_ID, 0]])
    pad = torch.tensor([[False, True]])
    d1 = torch.tensor([[30.0, 0.0]])
    matched = mod.pause_floor_15x_loss(d1.clone(), ids, pad, speed=1.0, d1_pred_durs=d1)
    assert float(matched) == pytest.approx(0.0, abs=1e-5)
    collapsed = mod.pause_floor_15x_loss(torch.tensor([[15.0, 0.0]]), ids, pad, speed=1.5, d1_pred_durs=d1)
    assert float(collapsed) > 0.1

    # An 80 ms comma is compressed, not pinned up to a 100 ms absolute floor.
    comma_ids = torch.tensor([[B_COMMA_ID, 0]])
    d1_c = torch.tensor([[8.0, 0.0]])
    tgt_ms = float(mod.speed_pause_target(torch.tensor([80.0]), 1.5, 0.8, 0.0))
    assert tgt_ms < 80.0
    on_law = mod.pause_floor_15x_loss(
        torch.tensor([[tgt_ms / 10.0, 0.0]]), comma_ids, pad, speed=1.5, d1_pred_durs=d1_c,
    )
    assert float(on_law) == pytest.approx(0.0, abs=1e-4)


def test_plan_side_terms_stay_out_of_the_balancer():
    text = (REPO / "scripts" / "train_v6_acoustic_e2e_48k.py").read_text(encoding="utf-8")
    assert 'fam_losses: dict[str, torch.Tensor] = {}' in text
    assert '"F5": l_fr_pros' not in text
    assert '"F7": l_breath_div' not in text
    assert '"F8": l_stream_multi' not in text
    assert "l_core = l_core + 0.5 * l_fr_pros + 0.2 * l_breath_div + 0.25 * l_stream_multi" in text
    assert 'fam_losses["F8"]' not in text


def test_signed_overshoot_is_a_signed_robust_z():
    part = {"F1": {"active": ("a",), "sentinel": ("b",)}}
    ref = {"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 1.0, 1.0, 1.0]}
    up = {"a": [2.0, 3.0, 4.0, 5.0], "b": [1.0, 1.0, 1.0, 1.0]}
    down = {"a": [-2.0, -1.0, 0.0, 1.0], "b": [1.0, 1.0, 1.0, 1.0]}
    assert compute_signed_overshoot(up, ref, part)["F1"] > 0
    assert compute_signed_overshoot(down, ref, part)["F1"] < 0
    assert compute_signed_overshoot(ref, ref, part)["F1"] == 0.0
    assert compute_signed_overshoot({}, {}, part) == {}


def test_gate_reader_skips_a_null_transfer_ratio(tmp_path):
    mod = _load("scripts/eval_v6_gate.py", "eval_v6_gate_gap")
    path = tmp_path / "sentinel_receipt.json"
    path.write_text(json.dumps({
        "transfer_ratio": None,
        "transfer_ratio_min": 0.61,
        "sentinel_fraction": 0.3,
    }), encoding="utf-8")
    loaded = mod.load_sentinel_transfer_ratio(str(path))
    assert loaded["transfer_ratio"] == pytest.approx(0.61)
