"""Differentiable descriptors agree with the exact ones and pass gradient where they should."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from xsr.hvo4.descriptors import batch_descriptors, track_descriptors_torch
from xsr.hvo4.exact import split_clauses, track_descriptors

CACHE = "/mnt/xbabe3-external/xsr/v4_studio/cache"


def _synthetic(rng: np.random.Generator, n_clauses: int = 3):
    """<sil> [pt] phones , [pt] phones . ... with a declining, wobbling F0."""
    ids, durs = [1], [12]
    for c in range(n_clauses):
        last = c == n_clauses - 1
        ids.append(83 if last else 87); durs.append(0)
        for _ in range(int(rng.integers(8, 16))):
            ids.append(int(rng.integers(6, 76))); durs.append(int(rng.integers(3, 14)))
        ids.append(3 if last else 78); durs.append(int(rng.integers(8, 40)))
    T = int(sum(durs))
    t = np.arange(T) / 100.0
    f0 = 220.0 * np.exp(-0.05 * t + 0.12 * np.sin(2 * np.pi * 1.3 * t + rng.uniform(0, 6)) + 0.01 * rng.normal(size=T))
    vuv = (np.sin(2 * np.pi * 2.1 * t + rng.uniform(0, 6)) > -0.6).astype(np.float32)
    log_e = -2.0 + 0.8 * np.sin(2 * np.pi * 3.0 * t) + 0.1 * rng.normal(size=T)
    return ids, durs, f0.astype(np.float32), vuv, log_e.astype(np.float32)


def _compare(ids, durs, f0, vuv, log_e) -> int:
    ex = track_descriptors(ids, durs, f0, vuv, log_e)
    got = track_descriptors_torch(torch.tensor(ids), torch.tensor(durs, dtype=torch.float32),
                                  torch.log(torch.from_numpy(np.maximum(f0, 1e-3))), torch.from_numpy(vuv),
                                  torch.from_numpy(log_e))
    n = 0
    for k, vals in ex.items():
        if k.startswith("f0_rise_final"):
            continue
        g = np.array([float(v) for v in got[k]])
        assert len(g) == len(vals), k
        assert np.allclose(g, vals, rtol=2e-3, atol=2e-3), (k, g[:4], vals[:4])
        n += len(vals)
    assert set(got) == {k for k in ex if not k.startswith("f0_rise_final")}
    return n


def test_matches_exact_on_synthetic_items() -> None:
    rng = np.random.default_rng(0)
    total = sum(_compare(*_synthetic(rng, int(rng.integers(1, 5)))) for _ in range(40))
    assert total > 1500


@pytest.mark.skipif(not os.path.exists(f"{CACHE}/align_v4.json"), reason="v4 cache not on this host")
def test_matches_exact_on_recordings() -> None:
    rows = [json.loads(l) for i, l in enumerate(open(f"{CACHE}/manifest_dev.jsonl")) if i < 60]
    align = json.load(open(f"{CACHE}/align_v4.json"))
    total = 0
    for r in rows:
        z = np.load(f"{CACHE}/feat/dev/{r['uid']}.npz")
        a = align[r["uid"]]
        total += _compare(a["phone_ids"], a["durs_100"], z["f0_hz"].astype(np.float32),
                          z["vuv"].astype(np.float32), z["log_e_raw"].astype(np.float32))
    assert total > 1000


def test_gradients_reach_durations_and_tracks() -> None:
    rng = np.random.default_rng(1)
    ids, durs, f0, vuv, log_e = _synthetic(rng, 3)
    d = torch.tensor(durs, dtype=torch.float32, requires_grad=True)
    lf = torch.log(torch.from_numpy(f0)).requires_grad_(True)
    le = torch.from_numpy(log_e).requires_grad_(True)
    out = track_descriptors_torch(torch.tensor(ids), d, lf, torch.from_numpy(vuv), le)
    for key, wrt in (("pause_ms", d), ("rate_phones_s", d), ("final_lengthening", d), ("f0_range_st", lf),
                     ("f0_final_st", lf), ("f0_terminal_slope_st_s", lf), ("f0_declination_st_s", lf),
                     ("f0_velocity_st_s", lf), ("f0_reset_st", lf), ("loge_sd", le)):
        g, = torch.autograd.grad(torch.stack(out[key]).sum(), wrt, retain_graph=True, allow_unused=True)
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0, key
    # pause gradient lands on the pause token only
    g, = torch.autograd.grad(out["pause_ms"][0], d, retain_graph=True)
    _, pauses = split_clauses(ids, durs)
    assert int(torch.nonzero(g).squeeze()) == pauses[0]["tok"] and float(g[pauses[0]["tok"]]) == 10.0


def test_degenerate_inputs() -> None:
    assert track_descriptors_torch(torch.tensor([1, 3]), torch.tensor([5.0, 5.0]), torch.zeros(10), torch.zeros(10)) == {}
    ids, durs, f0, vuv, log_e = _synthetic(np.random.default_rng(2), 2)
    out = track_descriptors_torch(torch.tensor(ids), torch.tensor(durs, dtype=torch.float32),
                                  torch.log(torch.from_numpy(f0)), torch.zeros(len(f0)))      # all unvoiced
    assert not any(k.startswith("f0_") for k in out) and "pause_ms" in out


def test_batch_wrapper_feeds_the_distance() -> None:
    from xsr.hvo4.dhnd import HumanNormDistance

    rng = np.random.default_rng(3)
    items = [_synthetic(rng, 3) for _ in range(4)]
    U, T = max(len(i[0]) for i in items), max(len(i[2]) for i in items)
    ids = torch.zeros(4, U, dtype=torch.long); durs = torch.zeros(4, U); lf = torch.zeros(4, T); vv = torch.zeros(4, T)
    for b, (i, d, f, v, _) in enumerate(items):
        ids[b, :len(i)] = torch.tensor(i); durs[b, :len(d)] = torch.tensor(d, dtype=torch.float32)
        lf[b, :len(f)] = torch.log(torch.from_numpy(f)); vv[b, :len(v)] = torch.from_numpy(v)
    durs.requires_grad_(True); lf.requires_grad_(True)
    desc = batch_descriptors(ids, torch.tensor([len(i[0]) for i in items]), durs, lf, vv,
                             torch.tensor([len(i[2]) for i in items]))
    m = HumanNormDistance()
    m.register_reference("pause_ms@comma", rng.lognormal(6.0, 0.3, 2000))       # humans pause far longer here
    m.register_reference("f0_range_st", rng.normal(9.0, 1.0, 2000))             # and range wider
    loss, diag = m(desc)
    loss.backward()
    assert float(loss) > 0 and float(durs.grad.abs().sum()) > 0 and float(lf.grad.abs().sum()) > 0
