"""Tests for XSR-StreamSync (EF-INT8 conservation, 2-worker overlapped sync, CRC32, max-lag guard)."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

from xsr.streamsync import (
    EFInt8Compressor,
    StreamSyncClient,
    bench_tcp_throughput,
    decompress_ef_int8,
    partition_named_tensors,
)
from xsr.streamsync_hub import StreamSyncHub


def test_ef_int8_exact_conservation():
    rng = np.random.default_rng(42)
    names = ["w0", "w1", "b0"]
    shapes = {"w0": (64, 48), "w1": (32, 32), "b0": (64,)}
    comp = EFInt8Compressor()

    cum_true = {n: np.zeros(shapes[n], dtype=np.float32) for n in names}
    cum_deq = {n: np.zeros(shapes[n], dtype=np.float32) for n in names}

    for step in range(25):
        # Tiny gradients (well below 1-bit INT8 step on a single round) must still accumulate losslessly!
        deltas = {
            n: (rng.standard_normal(shapes[n]).astype(np.float32) * (1e-3 if step % 2 == 0 else 1e-1))
            for n in names
        }
        wire, _ = comp.compress_fragment(names, deltas)
        decoded = decompress_ef_int8(wire, names, shapes)
        for n in names:
            cum_true[n] += deltas[n]
            cum_deq[n] += decoded[n]

    for n in names:
        reconstructed = cum_deq[n] + comp.residuals[n]
        err = float(np.max(np.abs(reconstructed - cum_true[n])))
        assert err < 1e-5, f"EF-INT8 residual conservation violated for {n}: max_err={err}"


def test_partition_balanced_and_deterministic():
    m = torch.nn.Sequential(
        torch.nn.Linear(128, 256),
        torch.nn.Linear(256, 256),
        torch.nn.Linear(256, 128),
        torch.nn.Linear(128, 64),
    )
    f1 = partition_named_tensors(m.named_parameters(), n_frags=4)
    f2 = partition_named_tensors(list(m.named_parameters())[::-1], n_frags=4)
    assert f1 == f2
    assert len(f1) == 4
    flat = [n for f in f1 for n in f]
    assert len(flat) == len(list(m.named_parameters()))


def test_two_worker_overlapped_streamsync_and_staleness_guard():
    hub = StreamSyncHub(
        host="127.0.0.1",
        port=0,
        http_port=0,
        outer_lr=0.8,
        outer_momentum=0.2,
        max_lag=2,
        scale_mode="sqrt_k",
    )
    _, port = hub.start_background()
    try:
        # Localhost raw TCP bench sanity
        mb_s = bench_tcp_throughput("127.0.0.1", port, mb=2, rounds=2)
        assert mb_s > 50.0

        torch.manual_seed(0)
        target = torch.randn(32, 32)

        def make_model() -> torch.nn.Module:
            return torch.nn.Sequential(
                torch.nn.Linear(32, 64),
                torch.nn.SiLU(),
                torch.nn.Linear(64, 64),
                torch.nn.SiLU(),
                torch.nn.Linear(64, 32),
            )

        m1 = make_model()
        m2 = make_model()
        m_solo = make_model()
        m_solo.load_state_dict(m1.state_dict())

        x_val = torch.randn(64, 32, generator=torch.Generator().manual_seed(999))
        y_val = x_val @ target
        with torch.no_grad():
            loss_init = float(((m1(x_val) - y_val) ** 2).mean().item())

        # Baseline: 1 solo worker for 160 steps
        g_solo = torch.Generator().manual_seed(1)
        opt_solo = torch.optim.AdamW(m_solo.parameters(), lr=2e-3)
        for _ in range(160):
            xs = torch.randn(16, 32, generator=g_solo)
            ys = xs @ target + 0.5 * torch.randn(16, 32, generator=g_solo)
            loss_s = ((m_solo(xs) - ys) ** 2).mean()
            opt_solo.zero_grad()
            loss_s.backward()
            opt_solo.step()
        with torch.no_grad():
            loss_solo = float(((m_solo(x_val) - y_val) ** 2).mean().item())

        c1 = StreamSyncClient(f"127.0.0.1:{port}", m1, worker_id="w1", n_frags=4, h_frag=4)
        c2 = StreamSyncClient(f"127.0.0.1:{port}", m2, worker_id="w2", n_frags=4, h_frag=4)

        # Verify worker 2 pulled exact initial master weights from worker 1 via hub!
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.allclose(p1, p2, atol=1e-6)

        errors: list[Exception] = []

        def run_worker(model: torch.nn.Module, client: StreamSyncClient, seed: int, steps: int):
            try:
                g = torch.Generator().manual_seed(seed)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
                for s in range(steps):
                    x = torch.randn(16, 32, generator=g)
                    y = x @ target + 0.5 * torch.randn(16, 32, generator=g)
                    loss = ((model(x) - y) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    client.step_end(s, n_frames=800)
                    time.sleep(0.0005)
                client.flush()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=run_worker, args=(m1, c1, 1, 160))
        t2 = threading.Thread(target=run_worker, args=(m2, c2, 2, 160))
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)
        assert not errors, f"worker errors: {errors}"

        # Verify convergence & finite weights on both workers + hub master.
        assert c1.syncs_completed == 40
        assert c2.syncs_completed == 40
        for p in list(m1.parameters()) + list(m2.parameters()):
            assert torch.isfinite(p).all()

        # Check hub master beat solo worker in the same wall steps (2x data via XSR-StreamSync!).
        eval_m = make_model()
        with torch.no_grad():
            for n, p in eval_m.named_parameters():
                p.copy_(torch.from_numpy(hub.master[n]))
            loss_val = float(((eval_m(x_val) - y_val) ** 2).mean().item())
        print(
            f"[test] init={loss_init:.3f} solo_1w={loss_solo:.3f} streamsync_2w={loss_val:.3f} "
            f"resets={hub.total_resets}",
            flush=True,
        )
        assert loss_val < loss_init * 0.5, f"Hub master did not converge: {loss_val} vs init {loss_init}"
        assert loss_val < loss_solo, f"2-worker StreamSync ({loss_val:.3f}) did not beat 1-worker solo ({loss_solo:.3f})"

        # Trigger hard max-lag guard explicitly: advance w1 by 5 rounds while w2 sits idle.
        for _ in range(5):
            for s in range(16):
                c1.step_end(s, n_frames=100)
            c1.flush()
        # Now w2 syncs frag 0 with lag > max_lag(=2) -> hub must issue FULL_RESET_RESP!
        resets_before = c2.resets_received
        for s in range(16):
            c2.step_end(s, n_frames=100)
        c2.flush()
        assert c2.resets_received > resets_before, "Expected hard max-lag reset guard to trigger"

        c1.close()
        c2.close()
    finally:
        hub.stop()
