"""Critics: receptive fields as specified, conditioning used, masks respected, losses train."""
from __future__ import annotations

import torch

from xsr.hvo4.critics import (
    BOUNDARIES, N_COND, PHONE_CLASSES, ConditionalProsodyCritics, critic_loss, frame_conditioning,
    generator_loss, r1_penalty,
)

SYM = {6: "AA0", 7: "AA1", 8: "AA2", 30: "B", 60: "S", 61: "T"}


def _rf(critic, T: int = 1400) -> int:
    x = torch.randn(1, 3, T, requires_grad=True)
    logit, _, _ = critic(x, torch.zeros(1, N_COND, T), torch.ones(1, T))
    (g,) = torch.autograd.grad(logit[0, logit.shape[-1] // 2], x)
    nz = torch.nonzero(g.abs().sum(dim=(0, 1)) > 0).squeeze(-1)
    return int(nz[-1] - nz[0] + 1)


def test_receptive_fields() -> None:
    torch.manual_seed(0)
    c = ConditionalProsodyCritics()
    assert _rf(c.critics["local"]) == 43
    assert _rf(c.critics["phrase"]) == 505
    x = torch.randn(1, 3, 900, requires_grad=True)
    logit, _, _ = c.critics["global"](x, torch.zeros(1, N_COND, 900), torch.ones(1, 900))
    (g,) = torch.autograd.grad(logit.sum(), x)
    assert float((g.abs().sum(dim=(0, 1)) > 0).float().mean()) > 0.99        # sees the whole window


def test_frame_conditioning() -> None:
    ids = [1, 87, 30, 7, 61, 6, 78, 83, 60, 7, 61, 8, 3]
    durs = [10, 0, 5, 9, 6, 8, 20, 0, 7, 10, 6, 12, 15]
    c = frame_conditioning(ids, durs, SYM)
    assert c.shape == (N_COND, sum(durs))
    assert torch.all(c[: len(PHONE_CLASSES)].sum(0) == 1)                     # exactly one phone class per frame
    assert c[PHONE_CLASSES.index("vowel"), 15:24].all() and c[PHONE_CLASSES.index("voiced_cons"), 10:15].all()
    assert c[PHONE_CLASSES.index("unvoiced_cons"), 24:30].all() and c[PHONE_CLASSES.index("pause"), 38:58].all()
    ob = len(PHONE_CLASSES)
    assert c[ob + BOUNDARIES.index("comma"), 10:58].all()                     # first clause and its pause
    assert c[ob + BOUNDARIES.index("sentence"), 58:93].all()
    assert float(c[-2, 10]) == 0.0 and float(c[-2, 37]) == 1.0                # position runs 0..1 inside the clause


def test_padding_does_not_change_scores() -> None:
    torch.manual_seed(1)
    c = ConditionalProsodyCritics().eval()
    x, cond = torch.randn(1, 3, 640), torch.rand(1, N_COND, 640)
    a = c(x, cond, torch.ones(1, 640))
    xp = torch.cat([x, 50 * torch.randn(1, 3, 320)], dim=-1)
    cp = torch.cat([cond, torch.rand(1, N_COND, 320)], dim=-1)
    mp = torch.cat([torch.ones(1, 640), torch.zeros(1, 320)], dim=-1)
    b = c(xp, cp, mp)
    assert torch.allclose(a["global"][0], b["global"][0], atol=1e-4)
    n = a["local"][0].shape[-1]
    assert torch.allclose(a["local"][0][..., : n - 40], b["local"][0][..., : n - 40], atol=1e-4)
    assert float(b["local"][1][0, 640:].sum()) == 0.0


def test_critic_learns_a_conditional_defect_the_marginal_cannot_show() -> None:
    """Real: F0 falls in 'decl' clauses and rises in 'ynq' clauses. Fake: the same two contours,
    assigned at random. Marginal statistics are identical; only conditioning separates them."""
    torch.manual_seed(2)
    T, B = 128, 32
    op = len(PHONE_CLASSES) + len(BOUNDARIES)

    def batch(matched: bool):
        x, cond = torch.zeros(B, 3, T), torch.zeros(B, N_COND, T)
        for i in range(B):
            q = int(torch.rand(()) < 0.5)
            rise = q if matched else int(torch.rand(()) < 0.5)
            ramp = torch.linspace(-1, 1, T) * (1.0 if rise else -1.0)
            x[i, 0] = ramp + 0.1 * torch.randn(T)
            cond[i, op + (2 if q else 1)] = 1.0
        return x, cond, torch.ones(B, T)

    c = ConditionalProsodyCritics(width=32)
    opt = torch.optim.Adam(c.parameters(), lr=2e-3, betas=(0.5, 0.9))
    for _ in range(150):
        loss, _ = critic_loss(c(*batch(True)), c(*batch(False)))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _, log = critic_loss(c(*batch(True)), c(*batch(False)))
    assert log["real/global"] - log["fake/global"] > 0.5, log


def test_generator_loss_and_r1_have_gradients() -> None:
    torch.manual_seed(3)
    c = ConditionalProsodyCritics(width=32)
    x = torch.randn(2, 3, 300, requires_grad=True)
    cond, mask = torch.rand(2, N_COND, 300), torch.ones(2, 300)
    adv, fm = generator_loss(c(x, cond, mask))
    adv.backward()
    assert torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0 and float(fm) == 0.0
    _, fm = generator_loss(c(x, cond, mask), c(torch.randn(2, 3, 300), cond, mask))
    assert float(fm) > 0
    r1 = r1_penalty(c, torch.randn(2, 3, 300), cond, mask)
    r1.backward()
    assert float(r1) > 0 and any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in c.parameters())
