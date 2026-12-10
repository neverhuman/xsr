"""RT-45 item 4: voicing / f0 masks given to F2, F4, F6, F7 must follow the twin_view time shift."""
from __future__ import annotations

from unittest import mock

import pytest
import torch

from xsr.hvo6 import Hvo6WaveformFamilySuite
from xsr.hvo6.coupling import _shift_crop_pad

SR, N = 48_000, 24_000
T = N // 480


def _signal():
    t = torch.arange(N) / SR
    g = torch.Generator().manual_seed(0)
    voiced = sum(torch.sin(2 * torch.pi * 120 * k * t) / k for k in range(1, 30)) * 0.08
    nz = torch.randn(N, generator=g)
    hf = nz - torch.cat([torch.zeros(1), nz[:-1]])
    hf = (hf - torch.cat([torch.zeros(1), hf[:-1]])) * 0.12
    return (voiced * (t < 0.25).float() + hf * (t >= 0.25).float())[None]


def _vuv():
    # frame i centred at i*10 ms; voiced up to 250 ms; sharp boundary; distinct f0 per frame so shifts are visible
    v = (torch.arange(T) * 0.01 < 0.25).float()[None]
    return v, v * (100.0 + torch.arange(T, dtype=torch.float32)[None])


def _run(shift: int, *, use_twin_view: bool = True, evaluate: bool = False):
    y = _signal()
    vuv, f0 = _vuv()
    suite = Hvo6WaveformFamilySuite(sr=SR, use_twin_view=use_twin_view).train()
    seen: dict[str, dict] = {}

    def fake_tv(yh, yr, max_shift=480, return_params=False):
        out = (_shift_crop_pad(yh, shift, 48), _shift_crop_pad(yr, shift, 48))
        return out, {"shift": shift, "gain": torch.ones(yh.shape[0], 1)}

    def rec(name, mod):
        orig = mod.forward

        def fwd(*a, **k):
            seen[name] = {"y_ref": a[1].detach().clone(), **k}
            return orig(*a, **k)
        return mock.patch.object(mod, "forward", fwd)

    with mock.patch.object(suite, "_twin_view", fake_tv), rec("F1", suite.f1_source), rec("F2", suite.f2_fric), \
            rec("F4", suite.f4_tract), rec("F6", suite.f6_phase), rec("F7", suite.f7_breath):
        if evaluate:
            suite.evaluate_sentinel_metrics(y * 0.9, y, vuv=vuv, f0_hz=f0, f0_first_center_s=0.0)
        else:
            suite(y * 0.9, y, vuv=vuv, f0_hz=f0, f0_first_center_s=0.0)
    return seen, vuv, f0


@pytest.mark.parametrize("shift", [480, -480, 960])
def test_whole_frame_shift_moves_masks_by_exactly_that_many_frames(shift):
    seen, vuv, f0 = _run(shift)
    k = shift // 480                       # positive shift = audio delayed = mask content moves to later frames
    for fam in ("F2", "F4", "F6", "F7"):
        got = seen[fam]["voicing_ref"]
        want = torch.zeros_like(vuv)
        if k > 0:
            want[:, k:] = vuv[:, :-k]
            want[:, :k] = vuv[:, :1]       # edge hold, as in F1's first-centre path
        else:
            want[:, :k] = vuv[:, -k:]
            want[:, k:] = vuv[:, -1:]
        assert torch.allclose(got, want, atol=1e-6), (fam, shift)
    for fam in ("F4", "F6"):
        assert torch.allclose(seen[fam]["f0_ref"][:, 10:20], f0[:, 10 - k: 20 - k], atol=1e-3), (fam, shift)


def test_sub_frame_shift_interpolates_and_f1_keeps_original_tracks_with_shifted_first_centre():
    seen, vuv, f0 = _run(240)
    got = seen["F2"]["voicing_ref"]
    # boundary frame 24 (voiced, centre 240 ms) / 25 (unvoiced): half-frame delay -> frame 25 becomes 0.5
    assert float(got[0, 24]) == pytest.approx(1.0, abs=1e-4) and float(got[0, 25]) == pytest.approx(0.5, abs=1e-4)
    assert float(got[0, 26]) == 0.0
    # F1 is untouched (no double shift): original tracks, first centre moved by shift/sr
    assert torch.equal(seen["F1"]["voicing_ref"], vuv) and torch.equal(seen["F1"]["f0_ref"], f0)
    assert seen["F1"]["ref_first_center_s"] == pytest.approx(240 / SR)


def _hf_boundary_ms(x, hop=240):
    fr = x.unfold(-1, 480, hop)[0]
    spec = torch.fft.rfft(fr * torch.hann_window(480), dim=-1).abs() ** 2
    f = torch.fft.rfftfreq(480, 1 / SR)
    frac = spec[:, f > 4000].sum(-1) / spec.sum(-1).clamp_min(1e-12)
    c = (torch.arange(len(frac)) * hop + 240) / SR * 1000
    i = int(torch.nonzero(frac > 0.5)[0])
    return float(c[i - 1] + (0.5 - frac[i - 1]) / (frac[i] - frac[i - 1]) * (c[i] - c[i - 1]))


def _mask_boundary_ms(m):
    m = m[0]
    i = int(torch.nonzero(m < 0.5)[0])
    return float((i - 1) * 10 + 5 + (m[i - 1] - 0.5) / (m[i - 1] - m[i]) * 10)


@pytest.mark.parametrize("shift", [0, 480, -480, 240])
def test_mask_boundary_stays_aligned_with_the_shifted_waveform(shift):
    seen, _, _ = _run(shift)
    off0 = _mask_boundary_ms(_vuv()[0]) - _hf_boundary_ms(_signal())          # detector bias without any shift
    off = _mask_boundary_ms(seen["F2"]["voicing_ref"]) - _hf_boundary_ms(seen["F2"]["y_ref"])
    assert off == pytest.approx(off0, abs=0.6), f"mask/waveform misaligned by {off - off0:+.2f} ms at shift {shift}"


def test_no_shift_paths_are_untouched():
    for seen, vuv, f0 in (_run(0), _run(480, use_twin_view=False), _run(480, evaluate=True)):
        for fam in ("F2", "F4", "F6", "F7"):
            assert torch.equal(seen[fam]["voicing_ref"], vuv)
