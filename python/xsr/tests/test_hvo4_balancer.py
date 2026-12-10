"""The balancer sets gradient shares regardless of loss scale; the controller moves them within bounds."""
from __future__ import annotations

import pytest
import torch

from xsr.hvo4.balancer import DeficitShareController, GradientShareBalancer


def _setup(scale_b: float = 1e4):
    torch.manual_seed(0)
    net = torch.nn.Linear(16, 32)
    ta, tb = torch.randn(8, 32), torch.randn(8, 32)

    def step(x):
        y = net(x)                                   # the anchor
        return y, {"a": (y - ta).abs().mean(), "b": scale_b * ((y - tb) ** 2).mean()}

    return net, step


def _grad_norm_at(loss, anchor) -> float:
    (g,) = torch.autograd.grad(loss, anchor, retain_graph=True)
    return float(g.flatten(1).norm(dim=1).mean())


def test_equal_shares_give_equal_gradient_norms_despite_1e4_scale() -> None:
    net, step = _setup()
    bal = GradientShareBalancer({"a": 1.0, "b": 1.0}, {"a": "y", "b": "y"}, {"y": 1.0}, every=4, max_weight=100.0)
    opt = torch.optim.SGD(net.parameters(), lr=1e-3)
    for i in range(200):
        y, losses = step(torch.randn(8, 16))
        total, log = bal.combine(losses, {"y": y}, i)
        opt.zero_grad(); total.backward(); opt.step()
    y, losses = step(torch.randn(8, 16))
    na = bal.weight("a") * _grad_norm_at(losses["a"], y)
    nb = bal.weight("b") * _grad_norm_at(losses["b"], y)
    assert abs(na - nb) / max(na, nb) < 0.05, (na, nb)
    assert abs(na - 0.5) < 0.05                     # half of ref_norm 1.0 each


def test_shares_are_honoured() -> None:
    net, step = _setup(scale_b=37.0)
    bal = GradientShareBalancer({"a": 3.0, "b": 1.0}, {"a": "y", "b": "y"}, {"y": 2.0}, every=1, ema=0.9, max_weight=100.0)
    for i in range(100):
        y, losses = step(torch.randn(8, 16))
        bal.combine(losses, {"y": y}, i)
    y, losses = step(torch.randn(8, 16))
    na = bal.weight("a") * _grad_norm_at(losses["a"], y)
    nb = bal.weight("b") * _grad_norm_at(losses["b"], y)
    assert abs(na / nb - 3.0) < 0.3 and abs(na + nb - 2.0) < 0.2, (na, nb)


def test_anchors_are_independent_and_unmeasured_groups_wait() -> None:
    bal = GradientShareBalancer({"a": 1.0, "p": 1.0, "late": 1.0}, {"a": "y", "p": "p", "late": "y"}, {"y": 1.0, "p": 4.0}, every=1)
    w = torch.randn(4, 8, requires_grad=True)
    y, p = w * 2.0, w.sum(dim=1, keepdim=True) * 1.0
    total, log = bal.combine({"a": y.pow(2).mean(), "p": 100.0 * p.abs().mean()}, {"y": y, "p": p}, 0)
    assert abs(bal.weight("a") * _grad_norm_at(y.pow(2).mean(), y) - 1.0) < 1e-4      # alone at its anchor
    assert abs(bal.weight("p") * _grad_norm_at(100.0 * p.abs().mean(), p) - 4.0) < 1e-3
    assert bal.weight("late") is None
    total, log = bal.combine({"late": y.detach().sum() * 0 + y.mean()}, {"y": y}, 1)    # step 1, every=1 -> measured
    assert "w/late" in log
    with pytest.raises(KeyError):
        bal.combine({"nope": y.mean()}, {"y": y}, 2)


def test_state_roundtrip() -> None:
    net, step = _setup()
    bal = GradientShareBalancer({"a": 1.0, "b": 1.0}, {"a": "y", "b": "y"})
    for i in range(20):
        y, losses = step(torch.randn(8, 16))
        bal.combine(losses, {"y": y}, i * 16)
    b2 = GradientShareBalancer({"a": 1.0, "b": 1.0}, {"a": "y", "b": "y"})
    b2.load_state_dict(bal.state_dict())
    assert b2.weight("a") == bal.weight("a") and b2.weight("b") == bal.weight("b")


def test_controller_moves_shares_within_bounds() -> None:
    bal = GradientShareBalancer({"f0": 1.0, "pause": 1.0, "mel": 2.0, "wave": 1.0},
                                {"f0": "p", "pause": "p", "mel": "m", "wave": "y"})
    ctl = DeficitShareController(bal, rate=0.5)
    for _ in range(40):
        s = ctl.update({"f0": 6.0, "pause": 0.0})          # range collapsed, pauses fine
    assert abs(s["f0"] - 2.5) < 1e-3 and abs(s["pause"] - 0.5) < 1e-3      # both at their bounds
    y = torch.randn(4, 8, requires_grad=True)
    bal.combine({"f0": y.pow(2).mean(), "pause": y.abs().mean()}, {"p": y}, 0)
    nf = bal.weight("f0") * _grad_norm_at(y.pow(2).mean(), y)
    npause = bal.weight("pause") * _grad_norm_at(y.abs().mean(), y)
    assert abs(nf + npause - 1.0) < 1e-4 and abs(nf / npause - 5.0) < 1e-3  # anchor total unchanged, split 5:1
    assert s["mel"] == 2.0 and s["wave"] == 1.0            # no deficit reported -> base
    for _ in range(40):
        s = ctl.update({"f0": 0.0, "pause": 0.0})          # both inside the human band -> back to base ratio
    assert abs(s["f0"] - s["pause"]) < 1e-3
