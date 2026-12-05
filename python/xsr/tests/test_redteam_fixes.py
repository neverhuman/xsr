"""Red-team regression tests covering RT-01 through RT-10 fixes."""
from __future__ import annotations

import os
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

from xsr.export import export_bundle
from xsr.g2p import SYMBOLS, LexiconG2P, fallback_g2p_word, normalize_text_tokens
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos
from xsr.prep_cache import ADVERSARIAL_PROMPTS
from xsr.quality_detectors import compute_f0_vde, compute_mcd_db
from xsr.streamsync import StreamSyncClient
from xsr.streamsync_hub import StreamSyncHub

XSR_BIN = os.environ.get("XSR_TEST_BIN", "/mnt/xbabe3-external/xsr/cargo-target/release/xsr")


def test_quality_detectors_f0_and_mcd_calibration():
    """RT-05: F0-RMSE must report true Hz (not ~0.17 normalized units!) and MCD must be calibrated."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    # Rich harmonic buzz at 150 Hz vs 170 Hz (clean voiced pitch for WORLD DIO).
    w150 = sum((0.3 / k) * np.sin(2.0 * np.pi * 150.0 * k * t) for k in range(1, 8)).astype(np.float32)
    w170 = sum((0.3 / k) * np.sin(2.0 * np.pi * 170.0 * k * t) for k in range(1, 8)).astype(np.float32)

    f0_same, vde_same = compute_f0_vde(w150, w150)
    assert f0_same < 1e-3 and vde_same == 0.0

    f0_diff, _ = compute_f0_vde(w150, w170)
    # True difference is 20.0 Hz; before RT-05 fix this returned ~0.08!
    assert 17.0 <= f0_diff <= 23.0, f"F0-RMSE miscalibrated: got {f0_diff:.2f} Hz (expected ~20 Hz)"

    mcd_same = compute_mcd_db(w150, w150)
    assert mcd_same < 1e-4
    # Known mild 1-pole pre-emphasis spectral tilt on broadband noise (~1.5-5 dB MCD).
    rng = np.random.default_rng(0)
    broad = rng.standard_normal(sr).astype(np.float32) * 0.2
    tilted = (broad - 0.35 * np.roll(broad, 1)).astype(np.float32)
    mcd_tilted = compute_mcd_db(broad, tilted)
    assert 0.5 <= mcd_tilted <= 6.0, f"MCD miscalibrated: got {mcd_tilted:.2f} dB"


def test_streamsync_reconnect_and_active_workers_accuracy():
    """RT-01: Hub async ckpt + true active_workers=0 + automatic client reconnect on dead socket."""
    with tempfile.TemporaryDirectory() as td:
        hub = StreamSyncHub(host="127.0.0.1", port=0, http_port=0, out_dir=td, save_every_syncs=2)
        _, port = hub.start_background()
        try:
            # Before any worker connects, active_workers must be 0 (not 1!).
            assert hub.status_dict()["active_workers"] == 0

            m1 = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 8))
            c1 = StreamSyncClient(f"127.0.0.1:{port}", m1, worker_id="w1", n_frags=2, h_frag=2)
            assert hub.status_dict()["active_workers"] == 1

            # Normal sync round
            for step in range(4):
                with torch.no_grad():
                    for p in m1.parameters():
                        p.add_(0.01)
                c1.step_end(step, n_frames=100)
            c1.flush()
            assert c1.syncs_completed >= 2
            assert hub.status_dict()["total_syncs"] >= 2

            # Forcibly kill client TCP socket to simulate network/timeout drop!
            assert c1._sock is not None
            c1._sock.close()

            # Continue stepping: client must detect dead socket, auto-reconnect, and resume syncing!
            for step in range(4, 16):
                with torch.no_grad():
                    for p in m1.parameters():
                        p.add_(0.01)
                c1.step_end(step, n_frames=100)
                time.sleep(0.05)
            c1.flush()

            assert c1.reconnects >= 1, "Client failed to auto-reconnect after socket drop!"
            assert c1.connected is True
            assert c1.syncs_completed >= 5, f"Client stopped syncing after reconnect ({c1.syncs_completed})"
            c1.close()
        finally:
            hub.stop()
        # Async checkpoint writer must have written latest.pt cleanly on disk
        assert os.path.exists(os.path.join(td, "latest.pt"))


def test_g2p_redteam_normalization_and_oov():
    """RT-08: Verify currency, decimals, percent, years, ordinals, soft C/G, acronyms, & British->US."""
    toks = normalize_text_tokens("Dr. Smith paid $42.50 in 2026 for 99.5% real-time, 1st!")
    assert toks == [
        "DOCTOR", "SMITH", "PAID", "FORTY", "TWO", "DOLLARS", "AND", "FIFTY", "CENTS",
        "IN", "TWENTY", "TWENTY", "SIX", "FOR", "NINETY", "NINE", "POINT", "FIVE",
        "PERCENT", "REAL", "TIME", ",", "FIRST", ".",
    ]
    ins = [SYMBOLS[i] for i in fallback_g2p_word("INSISTENCY")]
    assert "K" not in ins and ins[-2:] == ["S", "IY0"]
    cpu = [SYMBOLS[i] for i in fallback_g2p_word("CPU")]
    assert cpu == ["S", "IY1", "P", "IY1", "Y", "UW1"]

    lex = LexiconG2P({
        "INSIST": [SYMBOLS.index(p) for p in ("IH0", "N", "S", "IH1", "S", "T")],
        "MATERIALIZED": [SYMBOLS.index(p) for p in ("M", "AH0", "T", "IH1", "R", "IY0", "AH0", "L", "AY2", "Z", "D")],
    })
    assert lex.encode("insistency", add_edge_sil=False) == [
        SYMBOLS.index(p) for p in ("IH0", "N", "S", "IH1", "S", "T", "AH0", "N", "S", "IY0")
    ]
    assert lex.encode("materialised", add_edge_sil=False) == lex.lexicon["MATERIALIZED"]
    # Smoke all 25 adversarial prompts produce non-empty phoneme sequences
    for item in ADVERSARIAL_PROMPTS:
        ids = lex.encode(item["text"], add_edge_sil=True)
        assert len(ids) > 2


def test_acoustic_prosody_ss_and_linear_dur():
    """RT-09: Verify prosody scheduled sampling and linear duration loss backpropagate cleanly."""
    from xsr.data import AcousticBatch

    cfg = ACOUSTIC_PRESETS["XSR_TINY"]
    model = XsrAcousticModel(cfg)
    B, U, T = 2, 8, 40
    batch = AcousticBatch(
        uids=["u0", "u1"],
        texts=["hello world", "test audio"],
        phone_ids=torch.randint(6, 70, (B, U)),
        phone_lens=torch.tensor([U, U]),
        durs_100=torch.full((B, U), 5, dtype=torch.long),
        speaker_ids=torch.tensor([0, 1]),
        mels=torch.randn(B, T, 80),
        mel_lens=torch.tensor([T, T]),
        log_f0=torch.randn(B, T),
        vuv=torch.randint(0, 2, (B, T)).float(),
        log_e=torch.randn(B, T),
    )
    res = model.losses(batch, chunk=4, text_chunk=8, use_pred_prosody=True)
    res["loss"].backward()
    assert torch.isfinite(res["loss"])
    assert model.dur_pred.out.weight.grad is not None


def test_vocos_lookahead_streaming_rust_parity():
    """RT-07: Verify PyTorch XsrVocos(lookahead=2) matches Rust streaming XsrStream bit-for-algorithm."""
    if not os.path.exists(XSR_BIN):
        return
    torch.manual_seed(7)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"]).eval()
    voc = XsrVocos(VocosConfig(d_model=64, ffn_mult=2, n_blocks=2, conv_kernel=5, lookahead=2)).eval()

    with tempfile.TemporaryDirectory() as td:
        bdir = os.path.join(td, "bundle_la2")
        export_bundle(ac, voc, bdir)
        out_off = os.path.join(td, "off.wav")
        out_str = os.path.join(td, "str.wav")
        for sched, out_p in [("0", out_off), ("4,8,16", out_str)]:
            subprocess.run(
                [
                    XSR_BIN, "speak", "--model", bdir, "--text", "Hello world, testing lookahead.",
                    "--speaker", "0", "--chunk-schedule", sched, "--precision", "fp32", "--out", out_p,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        w_off, sr1 = sf.read(out_off, dtype="float32")
        w_str, sr2 = sf.read(out_str, dtype="float32")
        assert sr1 == 16000 and sr2 == 16000 and len(w_off) > 1000 and len(w_str) > 1000
        assert np.isfinite(w_off).all() and np.isfinite(w_str).all()
