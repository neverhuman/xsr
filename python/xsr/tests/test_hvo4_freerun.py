"""The decoder-free pass equals the full free-running pass; the loss reaches the flows."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch

CKPT = "/mnt/xbabe3-external/xsr/v4_studio/runs/stage2_soup/stage2_soup_AB.pt"
CACHE = "/mnt/xbabe3-external/xsr/v4_studio/cache"
V4_REPO = os.environ.get("XSR_V4_REPO", "/home/ubuntu/xsr")
BANK = "/mnt/xbabe3-external/xsr/evals/v4_claude/refbank_tracks/refbank_hvo4.safetensors"

pytestmark = pytest.mark.skipif(not (os.path.exists(CKPT) and os.path.exists(BANK)), reason="v4 checkpoint or bank not on this host")


@pytest.fixture(scope="module")
def model():
    import xsr

    v4 = os.path.join(V4_REPO, "python", "xsr", "xsr")
    if v4 not in xsr.__path__:
        xsr.__path__.append(v4)                    # v4 model code lives in the main checkout until merged
    for m in [k for k in sys.modules if k.startswith("xsr.models") or k == "xsr.g2p"]:
        del sys.modules[m]
    xsr.__path__.remove(v4); xsr.__path__.insert(0, v4)
    from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel

    cmvn = json.load(open(f"{CACHE}/cmvn_48k.json"))
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V4_48K_STUDIO"])
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ac.load_state_dict(ck.get("ema", ck.get("acoustic", ck.get("model", ck))), strict=False)
    ac.set_cmvn(torch.tensor(cmvn["mean"]), torch.tensor(cmvn["istd"]))
    ac.set_prosody_whitening(cmvn["prosody_whitening"])
    return ac.eval()


def _batch(n: int = 3):
    align = json.load(open(f"{CACHE}/align_v4.json"))
    rows = [json.loads(l) for i, l in enumerate(open(f"{CACHE}/manifest_dev.jsonl")) if i < n]
    seqs = [align[r["uid"]]["phone_ids"] for r in rows]
    U = max(map(len, seqs))
    ids = torch.zeros(len(seqs), U, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    return ids, torch.tensor([len(s) for s in seqs]), torch.zeros(len(seqs), dtype=torch.long)


def test_matches_forward_closed_loop_at_its_temperatures(model) -> None:
    """Same random stream, same temperatures (0.80 plan and durations, 0.82 prosody) -> same durations."""
    from xsr.hvo4.freerun import prosody_free

    ids, lens, spk = _batch(2)
    torch.manual_seed(5)
    with torch.no_grad():
        full = model.forward_closed_loop(ids, lens, spk)
    torch.manual_seed(5)
    with torch.no_grad():
        mine = prosody_free(model, ids, lens, spk, temp=0.80)
    assert torch.allclose(full["pred_durs"], mine["pred_durs"], atol=1e-5)
    assert torch.equal(full["len_100"], mine["len_100"])
    T = int(full["len_100"].min())
    assert mine["log_f0"].shape[1] >= T and torch.isfinite(mine["log_f0"]).all()


def test_loss_reaches_duration_plan_and_prosody_flows(model) -> None:
    from xsr.hvo4.bank import ReferenceBank
    from xsr.hvo4.dhnd import HumanNormDistance
    from xsr.hvo4.freerun import FreeRunProsodyLoss

    fr = FreeRunProsodyLoss(HumanNormDistance.from_bank(ReferenceBank.load(BANK)))
    ids, lens, spk = _batch(3)
    model.zero_grad()
    torch.manual_seed(1)
    loss, log, _ = fr(model, ids, lens, spk)
    assert torch.isfinite(loss) and len([k for k in log if k.startswith("d/")]) >= 8
    loss.backward()

    def gnorm(mod) -> float:
        return float(sum(p.grad.abs().sum() for p in mod.parameters() if p.grad is not None)) if mod is not None else 0.0

    got = {"dur_flow": gnorm(model.dur_flow), "prosody_flow": gnorm(model.prosody_flow),
           "clause_plan_flow": gnorm(model.clause_plan_flow), "text_encoder": gnorm(model.text_encoder)}
    assert all(np.isfinite(v) for v in got.values()), got
    assert got["dur_flow"] > 0 and got["prosody_flow"] > 0 and got["text_encoder"] > 0, got
    assert gnorm(model.decoder) == 0.0                     # the decoder is not run at all
    model.zero_grad()
