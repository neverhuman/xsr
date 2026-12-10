"""RT-45: the F2 two-draw texture embedding must not contain the F2 sentinel air features."""
from __future__ import annotations

import logging

import pytest
import torch

from xsr.hvo6 import Hvo6WaveformFamilySuite, SENTINEL_PARTITION_V6, stochastic_texture_embedding
from xsr.hvo6 import production_loss as pl
from xsr.hvo6 import stochastic as st


def _wave(seed: int = 0, n: int = 24000) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, n, generator=g) * 0.1


def test_embedding_drops_exactly_the_partition_sentinels():
    assert set(st.sentinel_air_keys()) == {"air_slope_db_oct", "scint"}
    x = _wave()
    z92 = stochastic_texture_embedding(x)
    z94 = stochastic_texture_embedding(x, exclude_air=())
    assert z92.shape[-1] == 92 == st.texture_embedding_dim()
    assert z94.shape[-1] == 94 == st.texture_embedding_dim(())
    names = list(st.AIR_SCALES)
    keep = [i for i in range(94) if not (i >= 88 and names[i - 88] in ("air_slope_db_oct", "scint"))]
    assert torch.equal(z92, z94[:, keep])          # remaining columns are bit-identical, only two removed


def test_excluded_keys_follow_the_partition_not_a_second_list(monkeypatch):
    part = {f: {k: tuple(v) for k, v in d.items()} for f, d in SENTINEL_PARTITION_V6.items()}
    part["F2"]["sentinel"] = ("F2/profile/diffuse", "F2/air/comod")
    part["F2"]["active"] = tuple(t for t in SENTINEL_PARTITION_V6["F2"]["active"] if t != "F2/air/comod") + (
        "F2/air/scint", "F2/air/air_slope_db_oct")
    monkeypatch.setattr(pl, "SENTINEL_PARTITION_V6", part)
    assert st.sentinel_air_keys() == ("comod",)
    assert st.texture_embedding_air_keys() == tuple(k for k in st.AIR_SCALES if k != "comod")


def test_suite_two_draw_dimension_matches_embedding():
    suite = Hvo6WaveformFamilySuite(sr=48_000, enforce_sentinel_split=True)
    assert suite.f2_two_draw.ref_scale.shape == (92,)
    assert suite._tex_emb(_wave()).shape[-1] == 92
    free = Hvo6WaveformFamilySuite(sr=48_000, enforce_sentinel_split=False)   # nothing held out -> full layout
    assert free.f2_two_draw.ref_scale.shape == (94,)
    assert free._tex_emb(_wave()).shape[-1] == 94
    # F2 air exclusion list is derived from the same partition
    assert set(suite.f2_fric.exclude_terms) == {"profile/diffuse", "air/air_slope_db_oct", "air/scint"}


def test_legacy_94d_checkpoint_is_migrated_explicitly(caplog):
    suite = Hvo6WaveformFamilySuite(sr=48_000, enforce_sentinel_split=True)
    legacy = st.TargetAnchoredTwoDrawKernelLoss(dim=94)             # what the pre-RT-45 code stored
    zr = torch.randn(16, 94) * torch.linspace(0.5, 3.0, 94)
    legacy.freeze(zr)
    sd = {f"f2_two_draw.{k}": v for k, v in legacy.state_dict().items()}
    cur = {k: v for k, v in suite.state_dict().items()}
    cur.update(sd)
    with caplog.at_level(logging.WARNING, logger=st.__name__):
        res = suite.load_state_dict(cur, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert any("pre RT-45" in r.message for r in caplog.records)
    k = suite.f2_two_draw
    keep = [i for i in range(94) if i not in (90, 92)]
    assert torch.equal(k.ref_scale, legacy.ref_scale[keep])         # columns aligned, not truncated
    assert not bool(k.frozen)                                       # stale 94-D bandwidth discarded
    z = torch.randn(4, 92)
    k(z, z + 0.1, z - 0.1)                                          # re-freezes on first use, runs
    assert bool(k.frozen)


def test_incompatible_checkpoint_still_fails_loudly():
    k = st.TargetAnchoredTwoDrawKernelLoss(dim=92, legacy_dim=94, legacy_drop=(90, 92))
    bad = st.TargetAnchoredTwoDrawKernelLoss(dim=50)
    with pytest.raises(RuntimeError, match="size mismatch"):
        k.load_state_dict(bad.state_dict())
