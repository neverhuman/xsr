"""Synthetic smoke tests for Stage 2 / Stage 3 joint training and the Track A + Track B exporter.

Everything runs on a miniature Jenny-style cache (a dozen ~1.4 s synthetic utterances) through the
real trainer `main()` and the real exporter:

  * Stage 2 ``--arch v6`` (v5 -> v6 surgical warm start, SWA, resume)
  * Stage 3 ``--arch v6 --qat --qat-vocos --smoothquant-fold`` (4 routes, discriminators, CTC,
    step-0 calibrated rho gate, controller_dev refresh, log-only /v3 physiology monitor, resume)
  * Stage 3 ``--arch v5 --qat --qat-vocos`` (Track A; ``--core-only-adamw``, ``--batch-size 8 --grad-accum 1``)
  * ``scripts/export_v6_safetensors.py`` for Track A (``xsr_v6_0_0_trackA_int8``) and Track B
    (``xsr_v6_0_0_int8``)

The models are the studio v5 / v6 presets with every v5 / v6 feature flag kept and only the widths
and depths cut down, so a checkpoint is a few MB and a training step takes seconds on CPU.  The
loss stack, discriminators, controller and data pipeline are the production ones.

Environment:
  XSR_SMOKE_DEVICE   cpu (default) | mps | cuda - run the same smokes on the training host first
  XSR_SMOKE_SCRATCH  directory for the scratch files (default: /dev/shm when present, else pytest tmp)
  XSR_SMOKE_KEEP     set to 1 to keep the scratch directory
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from xsr.audio_profile import V2_48K  # noqa: E402
from xsr.features import make_logmel  # noqa: E402
from xsr.g2p import (  # noqa: E402
    B_COMMA_ID,
    BREATH_ID,
    QUESTION_ID,
    SIL_ID,
    SP_LONG_ID,
)
from xsr.hvo6.splits import compute_manifest_sha256  # noqa: E402

SR = 48_000
HOP = 480
WIN = 1920
SMOKE_DEVICE = os.environ.get("XSR_SMOKE_DEVICE", "cpu")

# (phone id, frames, kind).  Ids 10..60 are ordinary phones; the rest are boundary tokens.
_UTT_TEMPLATE: tuple[tuple[int, int, str], ...] = (
    (SIL_ID, 8, "sil"),
    (12, 9, "vowel"), (50, 5, "stop"), (14, 10, "vowel"), (40, 8, "fric"),
    (B_COMMA_ID, 6, "sil"),
    (16, 10, "vowel"), (42, 7, "fric"), (18, 9, "vowel"),
    (SP_LONG_ID, 14, "sil"),
    (BREATH_ID, 12, "breath"),
    (20, 10, "vowel"), (52, 6, "stop"), (22, 11, "vowel"),
    (QUESTION_ID, 7, "sil"),
    (SIL_ID, 8, "sil"),
)


def _synth_utterance(seed: int) -> dict:
    """One synthetic utterance: 48 kHz audio plus frame-aligned phones, durations and features."""
    rng = np.random.default_rng(seed)
    phones = [(p, max(3, d + int(rng.integers(-1, 2))), k) for p, d, k in _UTT_TEMPLATE]
    total = sum(d for _, d, _ in phones)
    pad = (-total) % 4
    phones[-1] = (phones[-1][0], phones[-1][1] + pad, phones[-1][2])
    n_frames = total + pad
    n_samples = (n_frames - 1) * HOP + WIN

    wav = (1e-4 * rng.standard_normal(n_samples)).astype(np.float32)
    f0 = np.full(n_frames, 200.0, dtype=np.float32)
    vuv = np.zeros(n_frames, dtype=np.float32)
    ap = np.full((n_frames, 4), 0.95, dtype=np.float32)
    base_f0 = 180.0 + 8.0 * (seed % 7)
    cur = 0
    for _pid, dur, kind in phones:
        s0, s1 = cur * HOP, (cur + dur) * HOP
        n = s1 - s0
        t = np.arange(n, dtype=np.float32) / SR
        if kind == "vowel":
            f_start = base_f0 * (1.0 + 0.05 * float(rng.standard_normal()))
            f_track = np.linspace(f_start, f_start * 1.06, n, dtype=np.float32)
            phase = 2.0 * math.pi * np.cumsum(f_track) / SR
            seg = sum((0.22 / h) * np.sin(h * phase) for h in range(1, 13))
            env = np.minimum(1.0, np.arange(n) / (0.003 * SR)) * np.minimum(1.0, (n - np.arange(n)) / (0.006 * SR))
            wav[s0:s1] += (seg * env).astype(np.float32)
            f0[cur : cur + dur] = np.linspace(f_start, f_start * 1.06, dur, dtype=np.float32)
            vuv[cur : cur + dur] = 1.0
            ap[cur : cur + dur] = np.array([0.08, 0.2, 0.4, 0.7], dtype=np.float32)
        elif kind == "fric":
            noise = rng.standard_normal(n).astype(np.float32)
            wav[s0:s1] += 0.05 * np.diff(noise, prepend=0.0).astype(np.float32)
        elif kind == "stop":
            burst0 = int(0.6 * n)
            burst = rng.standard_normal(n - burst0).astype(np.float32)
            wav[s0 + burst0 : s1] += 0.18 * burst * np.exp(-t[: n - burst0] / 0.004).astype(np.float32)
        elif kind == "breath":
            noise = rng.standard_normal(n).astype(np.float32)
            wav[s0:s1] += 0.01 * np.convolve(noise, np.ones(8, dtype=np.float32) / 8.0, mode="same")
        cur += dur

    with torch.no_grad():
        mel = make_logmel(V2_48K)(torch.from_numpy(wav)).numpy().astype(np.float32)
    assert mel.shape == (n_frames, 128), mel.shape
    frames = np.lib.stride_tricks.sliding_window_view(wav, WIN)[::HOP][:n_frames]
    log_e = np.log(np.sqrt((frames * frames).mean(axis=1)) + 1e-5).astype(np.float32)
    return {
        "wav": wav,
        "mel": mel,
        "f0_hz": f0,
        "log_f0_hz": np.log(f0).astype(np.float32),
        "vuv": vuv,
        "log_e_raw": log_e,
        "ap_4band": ap,
        "phone_ids": [int(p) for p, _, _ in phones],
        "durs_100": [int(d) for _, d, _ in phones],
        "n_frames": n_frames,
    }


def _sha_lines(items: list[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update((s + "\n").encode("utf-8"))
    return h.hexdigest()


def build_synthetic_cache(root: Path, *, n_train: int = 12, n_dev: int = 3) -> dict:
    """Write a miniature Jenny 48 kHz cache, alignments and a verified ``splits_v6.json``."""
    cache = root / "cache"
    align: dict[str, dict] = {}
    train_rows, dev_rows, train_mels, train_lf0, train_le = [], [], [], [], []
    for split, n, rows, uid_fmt in (("train", n_train, train_rows, "syn_tr_{:04d}"), ("dev", n_dev, dev_rows, "syn_dev_{:04d}")):
        (cache / "feat" / split).mkdir(parents=True, exist_ok=True)
        (cache / "wav48" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            uid = uid_fmt.format(i)
            u = _synth_utterance(seed=(1000 if split == "train" else 5000) + i)
            np.savez(
                cache / "feat" / split / f"{uid}.npz",
                mel=u["mel"], f0_hz=u["f0_hz"], log_f0_hz=u["log_f0_hz"], vuv=u["vuv"],
                log_e_raw=u["log_e_raw"], ap_4band=u["ap_4band"],
            )
            sf.write(str(cache / "wav48" / split / f"{uid}.flac"), u["wav"], SR)
            align[uid] = {
                "phone_ids": u["phone_ids"],
                "durs_100": u["durs_100"],
                "clause_plans": [[0.0] * 9 for _ in u["phone_ids"]],
            }
            rows.append({
                "uid": uid, "seq_id": i, "n_frames": u["n_frames"], "split": split,
                "dur_s": round(len(u["wav"]) / SR, 3), "text": "the quick brown fox, jumps over. the lazy dog?",
            })
            if split == "train":
                train_mels.append(u["mel"])
                train_lf0.append(u["log_f0_hz"][u["vuv"] > 0.5])
                train_le.append(u["log_e_raw"])
    (cache / "manifest_train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    (cache / "manifest_dev.jsonl").write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8")

    mel_all = np.concatenate(train_mels, axis=0)
    lf0_all = np.concatenate(train_lf0)
    le_all = np.concatenate(train_le)
    cmvn = {
        "mean": mel_all.mean(axis=0).tolist(),
        "istd": (1.0 / np.maximum(mel_all.std(axis=0), 1e-3)).tolist(),
        "prosody_whitening": {
            "log_f0_mean": float(lf0_all.mean()), "log_f0_std": float(max(lf0_all.std(), 0.05)),
            "log_e_mean": float(le_all.mean()), "log_e_std": float(max(le_all.std(), 0.25)),
            "vuv_logit_mean": 0.0, "vuv_logit_std": 3.0,
            "ap_logit_mean": [-1.5, -0.5, 0.5, 1.5], "ap_logit_std": [1.5, 1.5, 1.5, 1.5],
        },
    }
    (cache / "cmvn_48k.json").write_text(json.dumps(cmvn), encoding="utf-8")
    align_path = root / "align.json"
    align_path.write_text(json.dumps(align), encoding="utf-8")

    splits = {
        "train": [r["uid"] for r in train_rows],
        "controller_dev": [r["uid"] for r in dev_rows[:-1]],
        "model_select": [dev_rows[-1]["uid"]],
        "locked_test": ["syn_locked_0000"],
    }
    payload = {"schema": "xsr.splits/v6", "splits": splits, "split_sha256": {k: _sha_lines(v) for k, v in splits.items()}}
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    splits_path = root / "splits_v6.json"
    splits_path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "cache": cache, "align": align_path, "splits": splits_path, "splits_sha256": payload["manifest_sha256"],
        "train_uids": splits["train"], "cdev_uids": splits["controller_dev"], "cmvn": cmvn,
    }


@pytest.fixture(scope="module")
def scratch(tmp_path_factory):
    """Scratch root.  RAM-backed by default: the smokes write a few hundred MB of checkpoints and
    must not depend on (or load) whatever disk the repository happens to live on."""
    env = os.environ.get("XSR_SMOKE_SCRATCH", "")
    shm = Path("/dev/shm")
    if env:
        Path(env).mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="xsr_stage23_smoke_", dir=env))
    elif shm.is_dir() and os.access(shm, os.W_OK) and shutil.disk_usage(shm).free > 3 * 2**30:
        root = Path(tempfile.mkdtemp(prefix="xsr_stage23_smoke_", dir=str(shm)))
    else:
        root = tmp_path_factory.mktemp("stage23_smoke")
    yield root
    if os.environ.get("XSR_SMOKE_KEEP", "") != "1":
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def synth(scratch) -> dict:
    return build_synthetic_cache(scratch / "synth")


def _trainer():
    return importlib.import_module("train_v6_acoustic_e2e_48k")


def run_trainer(argv: list[str]) -> None:
    mod = _trainer()
    old = sys.argv
    sys.argv = ["train_v6_acoustic_e2e_48k.py", *[str(a) for a in argv]]
    try:
        mod.main()
    finally:
        sys.argv = old


def base_args(synth: dict, out_dir: Path, *, stage: int, arch: str) -> list:
    return [
        "--stage", stage, "--arch", arch, "--device", SMOKE_DEVICE,
        "--cache-dir", synth["cache"], "--align-json", synth["align"],
        "--splits-json", synth["splits"], "--splits-sha256", synth["splits_sha256"],
        "--out-dir", out_dir, "--workers", 0, "--no-wavlm",
        "--route-b-frames", 64, "--max-frames", 400,
    ]


# ======================================================================================
# Scaled-down presets, init checkpoints, fake recognizer
# ======================================================================================
SMOKE_PRESETS = {"v5": ("SMOKE_XSR_V5", "SMOKE_VOCOS_V5"), "v6": ("SMOKE_XSR_V6", "SMOKE_VOCOS_V6")}


def register_smoke_presets() -> None:
    """Studio presets with every feature flag kept; only widths and depths are reduced.

    The v5 -> v6 differences are kept in proportion (wider flow refiner and vocoder trunk,
    decoder FFN x3 instead of x4) so the surgical warm start takes the same code paths.
    """
    from xsr.models.acoustic import ACOUSTIC_PRESETS
    from xsr.models.vocos import VOCOS_PRESETS

    rep = dataclasses.replace

    def small_ac(name: str, flow_dim: int):
        c = ACOUSTIC_PRESETS[name]
        te = rep(c.text_enc, d_model=64, n_heads=4, kv_heads=2, n_blocks=2, lower_blocks=1, middle_blocks=1, final_blocks=1)
        de = rep(c.decoder, d_model=96, n_heads=4, kv_heads=2, n_blocks=2, lower_blocks=1, middle_blocks=1, final_blocks=1)
        return rep(c, d_up=64, flow_dim=flow_dim, flow_layers=2, prosody_flow_dim=48, bidir_clause_dim=48,
                   bidir_clause_layers=1, text_enc=te, decoder=de)

    ACOUSTIC_PRESETS.setdefault("SMOKE_XSR_V5", small_ac("XSR_V5_48K_STUDIO", 48))
    ACOUSTIC_PRESETS.setdefault("SMOKE_XSR_V6", small_ac("XSR_V6_48K_STUDIO", 64))
    VOCOS_PRESETS.setdefault("SMOKE_VOCOS_V5", rep(VOCOS_PRESETS["NSF_VOCOS_48K_V5"], d_model=64, n_blocks=2))
    VOCOS_PRESETS.setdefault("SMOKE_VOCOS_V6", rep(VOCOS_PRESETS["NSF_VOCOS_48K_V6"], d_model=80, n_blocks=2))


def _exporter():
    return importlib.import_module("export_v6_safetensors")


def _fresh_models(arch: str, cmvn: dict, seed: int):
    from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
    from xsr.models.vocos import VOCOS_PRESETS, XsrVocos

    register_smoke_presets()
    torch.manual_seed(seed)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS[SMOKE_PRESETS[arch][0]])
    voc = XsrVocos(VOCOS_PRESETS[SMOKE_PRESETS[arch][1]])
    mean = torch.tensor(cmvn["mean"], dtype=torch.float32)
    istd = torch.tensor(cmvn["istd"], dtype=torch.float32)
    ac.set_cmvn(mean, istd)
    ac.set_prosody_whitening(cmvn["prosody_whitening"])
    voc.set_cmvn(mean, istd)
    return ac, voc


@pytest.fixture(scope="module")
def inits(scratch, synth) -> dict:
    """Init checkpoints in the layouts the real runs hand over."""
    from xsr.hvo6 import BandSplitSpectralDiscriminator48k
    from xsr.living_voice_loss_v4 import TriDiscriminatorV4

    d = scratch / "inits"
    d.mkdir()
    wh = synth["cmvn"]["prosody_whitening"]
    ac5, voc5 = _fresh_models("v5", synth["cmvn"], seed=11)
    _ac6, voc6 = _fresh_models("v6", synth["cmvn"], seed=12)

    # `v5_0_0_champion_archive.pt`: a DiLoCo e2e merge holding both v5 models.
    archive = d / "v5_champion_archive.pt"
    torch.save({
        "diloco_round": 7, "outer_lr": 0.7, "outer_momentum": 0.9, "worker_weights": [0.5, 0.5],
        "model": ac5.state_dict(), "ema": ac5.state_dict(), "cfg": ac5.cfg.to_dict(), "prosody_whitening": wh,
        "vocoder_cfg": voc5.cfg.to_dict(), "vocoder": voc5.state_dict(), "vocoder_ema": voc5.state_dict(),
    }, archive)

    # `vocos_v6_latest.pt` as `train_v6_vocoder_48k.py` writes it (generator + discriminators).
    torch.manual_seed(13)
    vocos_v6 = d / "vocos_v6_latest.pt"
    torch.save({
        "step": 100, "model": voc6.state_dict(), "ema": voc6.state_dict(), "swa": None, "swa_count": 0,
        "cfg": voc6.cfg.to_dict(), "preset": SMOKE_PRESETS["v6"][1],
        "disc_bs": BandSplitSpectralDiscriminator48k(sr=SR).state_dict(),
        "disc_tri": TriDiscriminatorV4(sr=SR).state_dict(),
        "opt_g": {}, "opt_d": {}, "sched_g": {}, "sched_d": {}, "controller": {},
    }, vocos_v6)
    return {"archive": archive, "vocos_v6": vocos_v6, "ac5": ac5, "voc5": voc5, "voc6": voc6}


@pytest.fixture(scope="module")
def refbank(scratch, synth) -> Path:
    spec = importlib.util.spec_from_file_location("build_refbank_v6_mod", str(SCRIPTS_DIR / "build_refbank_v6.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    out = scratch / "refbank_v6.npz"
    mod.build_refbank_v6(
        manifest_train=synth["cache"] / "manifest_train.jsonl", cache_dir=synth["cache"],
        splits_json=synth["splits"], out_npz=out, max_clips=12, workers=1, sr=SR,
    )
    return out


class _FakeSpm:
    def encode(self, text: str, out_type=int) -> list[int]:
        return [(ord(c) % 29) + 1 for c in text.lower() if c.isalpha()][:12]


class _FakeJsrModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sp = _FakeSpm()
        self.cmvn = torch.nn.Identity()
        self.proj = torch.nn.Linear(80, 24)
        self.ctc_head = torch.nn.Linear(24, 32)

    def encoder(self, x, lens, capture_indices=(), chunk=0):
        h = self.proj(x)[:, ::2]
        return h, torch.div(lens + 1, 2, rounding_mode="floor").clamp(max=h.shape[1]), None


class _FakeLogMel(torch.nn.Module):
    """wave_16k [B, S] -> [B, T, 80] at a 10 ms hop (differentiable)."""

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        frames = wav.unfold(-1, 400, 160)
        e = torch.log(frames.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        band = frames[..., :80] * 20.0
        return e + band


class FakeJsrCritic(torch.nn.Module):
    """Stands in for `JsrWaveformCriticV4(ckpt, spm)`: same attributes the trainer adapter reads."""

    def __init__(self, ckpt_path: str, spm_path: str) -> None:
        super().__init__()
        torch.manual_seed(5)
        self.logmel = _FakeLogMel()
        self.jsr = _FakeJsrModel()
        for prm in self.jsr.parameters():
            prm.requires_grad_(False)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _ckpt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _drop_step_copies(out_dir: Path) -> None:
    """The numbered copy written at the last step duplicates `latest`; keep the scratch small."""
    for extra in out_dir.glob("e2e_stage*_v6_step*.pt"):
        extra.unlink()


# ======================================================================================
# Stage 2  --arch v6
# ======================================================================================
@pytest.fixture(scope="module")
def stage2_v6(scratch, synth, inits) -> dict:
    register_smoke_presets()
    out = scratch / "s2_v6"
    argv = base_args(synth, out, stage=2, arch="v6") + [
        "--preset", SMOKE_PRESETS["v6"][0], "--warmstart-v5-acoustic", inits["archive"],
        "--steps", 2, "--batch-size", 2, "--grad-accum", 1, "--save-every", 2, "--log-every", 1,
        "--swa-start", 1, "--swa-every", 1,
    ]
    run_trainer(argv)
    _drop_step_copies(out)
    first = _ckpt(out / "e2e_stage2_v6_latest.pt")
    cfg_first = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    # The resumed leg takes the opt-in Gram controller path; the first leg ran the reference path.
    run_trainer(argv[: argv.index("--steps")] + ["--steps", 3] + argv[argv.index("--steps") + 2:]
                + ["--resume", "auto", "--controller-gram"])
    _drop_step_copies(out)
    return {"out": out, "first": first, "cfg_first": cfg_first}


def test_stage2_v6_trains_from_v5_archive(stage2_v6, synth):
    out, ck = stage2_v6["out"], stage2_v6["first"]
    cfg = stage2_v6["cfg_first"]
    assert cfg["stage"] == 2 and cfg["arch"] == "v6" and cfg["ac_preset"] == SMOKE_PRESETS["v6"][0]
    # Provenance the gate reads back.
    assert cfg["actual_train_uid_count"] == len(synth["train_uids"]) == 12
    assert cfg["actual_train_uid_sha256"] == hashlib.sha256("\n".join(sorted(synth["train_uids"])).encode()).hexdigest()
    assert cfg["splits_manifest_sha256"] == synth["splits_sha256"]
    from xsr.hvo6 import sentinel_partition_sha256
    assert cfg["partition_sha256"] == sentinel_partition_sha256() and len(cfg["partition_sha256"]) == 64
    assert cfg["batch_size"] == 2 and cfg["grad_accum"] == 1
    # The v5 archive went through the surgical v5 -> v6 path, not a silent partial load.
    assert cfg["init"]["acoustic"]["mode"] == "surgical_v5_to_v6" and cfg["init"]["acoustic"]["key"] == "ema"
    assert cfg["init"]["acoustic"]["covered"] >= 0.9 * cfg["init"]["acoustic"]["target"]

    assert ck["step"] == 2 and ck["stage"] == 2 and ck["arch"] == "v6" and "vocoder" not in ck
    assert ck["swa_count"] == 2 and isinstance(ck["swa"], dict)
    assert all(torch.isfinite(v).all() for v in ck["acoustic"].values() if v.is_floating_point())
    recs = [r for r in _read_jsonl(out / "train_stage2_v6_v6.jsonl") if "l_core" in r]
    assert [r["step"] for r in recs[:2]] == [1, 2]
    assert all(math.isfinite(r["l_core"]) and math.isfinite(r["l_p15"]) for r in recs)
    assert recs[0]["rho"] == pytest.approx(0.05)
    # Stage 2 has no waveform families, so there is no auxiliary budget to spend.
    assert recs[0]["fam_loss"] == {} and recs[0]["aux_share"] == 0.0
    # DiLoCo artifacts: the anchor this worker started from and its delta.
    anchor = _ckpt(out / "diloco_anchor_state.pt")
    assert set(anchor["model"]) == set(ck["acoustic"]) and "vocoder" not in anchor
    assert (out / "diloco_worker_delta.pt").is_file()


def test_stage2_v6_resume_continues(stage2_v6):
    out, first = stage2_v6["out"], stage2_v6["first"]
    ck = _ckpt(out / "e2e_stage2_v6_latest.pt")
    assert ck["step"] == 3 and ck["swa_count"] == 3
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["start_step"] == 2 and cfg["resumed_from"].endswith("e2e_stage2_v6_latest.pt")
    changed = sum(int(not torch.equal(first["acoustic"][k], ck["acoustic"][k])) for k in ck["acoustic"])
    assert changed > 10
    # Resuming keeps diffing against the original anchor, not against the resumed weights.
    delta = _ckpt(out / "diloco_worker_delta.pt")
    assert delta["step"] == 3
    # The resumed leg ran with --controller-gram: the flag is recorded and the Gram path was taken.
    assert stage2_v6["cfg_first"]["controller_gram"] is False and cfg["controller_gram"] is True
    steps = [r for r in _read_jsonl(out / "train_stage2_v6_v6.jsonl") if "l_core" in r]
    assert "ctrl_gram" not in steps[0] and steps[-1]["step"] == 3 and steps[-1]["ctrl_gram"]["calls"] >= 1


def test_missing_inputs_fail_closed(scratch, synth, inits, stage2_v6):
    register_smoke_presets()
    base = base_args(synth, scratch / "s2_fail", stage=2, arch="v6") + ["--preset", SMOKE_PRESETS["v6"][0], "--steps", 1]
    with pytest.raises(ValueError, match="no acoustic init"):
        run_trainer(base)
    with pytest.raises(FileNotFoundError, match="--resume"):
        run_trainer(base + ["--allow-random-init", "--resume", scratch / "nope.pt"])
    with pytest.raises(FileNotFoundError, match="--jsr-ckpt"):
        run_trainer(base + ["--allow-random-init", "--jsr-ckpt", scratch / "nope.pt", "--jsr-spm", scratch / "nope.model"])
    with pytest.raises(ValueError, match="--qat-vocos needs --stage 3"):
        run_trainer(base + ["--allow-random-init", "--qat-vocos"])
    v5_base = base_args(synth, scratch / "s2_fail", stage=2, arch="v5") + ["--preset", SMOKE_PRESETS["v5"][0], "--steps", 1]
    # A vocoder checkpoint handed over as the acoustic init: its `ema` / `model` are not this model.
    with pytest.raises(RuntimeError, match="no acoustic state_dict found"):
        run_trainer(v5_base + ["--init-acoustic", inits["vocos_v6"]])
    # A v6 acoustic checkpoint is not accepted as a Track A (v5) init.
    with pytest.raises(RuntimeError, match="fits only"):
        run_trainer(v5_base + ["--init-acoustic", stage2_v6["out"] / "e2e_stage2_v6_latest.pt"])


# ======================================================================================
# Stage 3  --arch v6  --qat --qat-vocos --smoothquant-fold
# ======================================================================================
@pytest.fixture(scope="module")
def stage3_v6(scratch, synth, inits, refbank, stage2_v6) -> dict:
    register_smoke_presets()
    mod = _trainer()
    jsr_ckpt, jsr_spm = scratch / "fake_jsr.pt", scratch / "fake_jsr.model"
    jsr_ckpt.write_bytes(b"fake")
    jsr_spm.write_bytes(b"fake")
    out = scratch / "s3_v6"
    argv = base_args(synth, out, stage=3, arch="v6") + [
        "--preset", SMOKE_PRESETS["v6"][0], "--vocos-preset", SMOKE_PRESETS["v6"][1],
        "--init-acoustic", stage2_v6["out"] / "e2e_stage2_v6_latest.pt",
        "--init-vocoder", inits["vocos_v6"], "--init-disc", inits["vocos_v6"],
        "--refbank-v6", refbank, "--jsr-ckpt", jsr_ckpt, "--jsr-spm", jsr_spm,
        "--qat", "--qat-vocos", "--smoothquant-fold", "--unsafe-allow-train-smoothquant-fold", "--smoothquant-calib-batches", 2,
        "--steps", 1, "--batch-size", 2, "--grad-accum", 2, "--disc-start", 0, "--route-d-every", 1,
        "--swa-start", 1, "--swa-every", 1, "--sentinel-every", 1, "--save-every", 1, "--log-every", 1,
        "--physio-clips", 2, "--rho-floor", 0.02, "--rho-target", 0.10,
        # The stand-in recognizer is untrained: its CTC NLL is far above any real ceiling.
        "--gate-ctc-max", 1.0e6,
    ]
    real_critic = mod.JsrWaveformCriticV4
    mod.JsrWaveformCriticV4 = FakeJsrCritic
    # The trainer cleans CTC target text with the real `xsr.jsr_critic._clean_text_for_jsr`.  That
    # module imports `sentencepiece` at the top; where the package is absent, stand in for the
    # import only (the tokenizer itself is the fake above) and undo it afterwards.
    shimmed = False
    if importlib.util.find_spec("sentencepiece") is None:
        import types
        shim = types.ModuleType("sentencepiece")
        shim.SentencePieceProcessor = _FakeSpm  # type: ignore[attr-defined]
        sys.modules["sentencepiece"] = shim
        shimmed = True
    try:
        run_trainer(argv)
        _drop_step_copies(out)
        first = _ckpt(out / "e2e_stage3_v6_latest.pt")
        run_trainer(argv[: argv.index("--steps")] + ["--steps", 2] + argv[argv.index("--steps") + 2:] + ["--resume", "auto"])
        _drop_step_copies(out)
    finally:
        mod.JsrWaveformCriticV4 = real_critic
        if shimmed:
            sys.modules.pop("sentencepiece", None)
            sys.modules.pop("xsr.jsr_critic", None)
    return {"out": out, "first": first}


def test_stage3_v6_qat_smoothquant_run(stage3_v6, synth):
    out, ck = stage3_v6["out"], stage3_v6["first"]
    assert ck["step"] == 1 and ck["arch"] == "v6" and ck["qat"] and ck["qat_vocos"] and ck["smoothquant_folded"]
    # Everything a resume or an export needs is in the checkpoint.
    for key in ("acoustic", "ema", "swa", "vocoder", "vocoder_ema", "vocoder_swa", "disc_bs", "disc_tri", "controller",
                "opt_g", "opt_d", "gate_baseline", "family_need", "sentinel_baseline", "loss_state", "cfg", "vocoder_cfg",
                "prosody_whitening", "partition_sha256"):
        assert ck.get(key) is not None, key
    assert ck["swa_count"] == 1
    for name in ("acoustic", "ema", "swa", "vocoder", "vocoder_ema", "vocoder_swa"):
        assert all(torch.isfinite(v).all() for v in ck[name].values() if v.is_floating_point()), name

    recs = _read_jsonl(out / "train_stage3_v6_v6.jsonl")
    steps = [r for r in recs if "l_core" in r]
    assert [r["step"] for r in steps] == [1, 2]  # one step, then one more after the resume
    for r in steps:
        assert math.isfinite(r["l_core"]) and r["l_ms_mel"] > 0.0 and r["l_erb"] > 0.0
        # Per-family budget view: losses, coefficients and shares of the core gradient norm.
        assert set(r["fam_loss"]) and set(r["fam_loss"]) <= {f"F{i}" for i in range(1, 9)}
        assert set(r["fam_share"]) == set(r["fam_c"]) >= set(r["fam_loss"])
        assert 0.0 <= r["aux_share"] <= r["rho"] * r["B"] * (1 + 1e-6) + 1e-9
    # The fake recognizer scored free-run audio: the CTC term is live, not a silent zero.
    assert any(r["l_ctc"] is not None and r["l_ctc"] > 0.0 and r["ctc_scored"] > 0 for r in steps)
    assert steps[0]["d_loss"] is not None and steps[0]["d_loss"] > 0.0  # --disc-start 0

    # Step-0 baseline, then gated refreshes; rho stays inside [--rho-floor, --rho-target].
    refreshes = [r for r in recs if r.get("event") == "controller_dev_refresh"]
    assert refreshes[0]["step"] == 0 and refreshes[0]["baseline"] and refreshes[0]["rho_action"] == "baseline"
    assert refreshes[1]["step"] == 1 and not refreshes[1]["baseline"]
    # Nothing regressed against its own step-0 value after one step, so no gate may fail.
    assert refreshes[1]["gates"]["anchor_ok"] and refreshes[1]["gates"]["wer_ok"]
    assert refreshes[1]["rho_action"] in ("step_up", "cut_transfer_below_min", "hold_no_transfer_evidence")
    assert refreshes[0]["rho_before"] == refreshes[0]["rho_after"] == pytest.approx(0.05)
    assert all(0.02 - 1e-12 <= r["rho_after"] <= 0.10 + 1e-12 for r in refreshes)
    base = json.loads((out / "sentinel_receipt_step0.json").read_text(encoding="utf-8"))
    assert base["evidence_split"] == "controller_dev" and base["n_utts"] == len(synth["cdev_uids"])
    assert base["gate_baseline"]["anchor_l1"] == pytest.approx(base["anchor_mel_l1"], abs=1e-3)
    # The free-run audit ran (it was dead while the trainer read `ds.align`): pauses and CTC measured.
    assert base["freerun_n_aligned_clips"] == len(synth["cdev_uids"])
    assert base["freerun_15x_n_pauses"] > 0 and base["freerun_15x_pause_median_ms"] is not None
    assert base["freerun_1x_ctc_n"] > 0 and base["freerun_1x_ctc_mean"] is not None
    assert ck["gate_baseline"]["anchor_l1"] == pytest.approx(base["gate_baseline"]["anchor_l1"])
    assert ck["gate_baseline"]["p15_ms"] is not None and ck["gate_baseline"]["ctc"] is not None
    # The receipt, the run config and the checkpoint all say which active/sentinel split was audited.
    assert base["audit_partition_source"] in ("bank_stored_partition", "bank_features_mapped_to_loss_partition")
    assert base["n_active"] > 0 and len(ck["auditor_partition_fingerprint"]) == 64

    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["audit_partition_source"] == base["audit_partition_source"]
    assert cfg["partition_sha256"] == ck["partition_sha256"] == base["partition_sha256"]
    assert cfg["rho"]["floor"] == 0.02 and cfg["rho"]["target"] == 0.10 and cfg["rho"]["ladder"] == [0.02, 0.05, 0.1]


def test_stage3_v6_init_and_fold_bookkeeping(stage3_v6, inits):
    out = stage3_v6["out"]
    first_cfg_init = _ckpt(out / "diloco_anchor_state.pt")
    # The anchor is taken after the fold, in the coordinates the worker trains in.
    assert first_cfg_init["smoothquant_folded"] is True and "vocoder" in first_cfg_init
    ws = first_cfg_init["vocoder"]
    assert set(ws) == set(inits["voc6"].state_dict())
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    # run_config.json is rewritten by the resume; it must not fold a second time.
    assert cfg["resumed_from"].endswith("e2e_stage3_v6_latest.pt") and cfg["start_step"] == 1
    assert cfg["smoothquant"]["folded"] is True and cfg["smoothquant"]["applied_this_run"] is False
    assert cfg["qat_layers"]["acoustic"] > 20 and cfg["qat_layers"]["vocoder"] >= 5


def test_stage3_v6_resume_restores_gan_and_gate_state(stage3_v6):
    out, first = stage3_v6["out"], stage3_v6["first"]
    ck = _ckpt(out / "e2e_stage3_v6_latest.pt")
    assert ck["step"] == 2 and ck["swa_count"] == 2
    # The gate baseline is the step-0 one from the first run, not re-measured at the resume point.
    assert ck["gate_baseline"] == first["gate_baseline"] and ck["gate_baseline"]["step"] == 0.0
    assert ck["sentinel_baseline"] == first["sentinel_baseline"]
    # The discriminators were restored and trained on: their optimizer kept its step count.
    d_first = next(iter(first["opt_d"]["state"].values()))["step"]
    d_now = next(iter(ck["opt_d"]["state"].values()))["step"]
    assert float(d_now) > float(d_first) >= 1.0
    assert any(not torch.equal(first["disc_bs"][k], ck["disc_bs"][k]) for k in ck["disc_bs"])
    recs = _read_jsonl(out / "train_stage3_v6_v6.jsonl")
    assert [r["step"] for r in recs if r.get("event") == "controller_dev_refresh"] == [0, 1, 2]


def test_stage3_v6_physiology_monitor_is_log_only(stage3_v6):
    out = stage3_v6["out"]
    rows = _read_jsonl(out / "physio_metrics.jsonl")
    assert rows and all(r["log_only"] and r["evidence_split"] == "controller_dev" for r in rows)
    assert rows[0]["step"] == 0 and rows[0]["baseline"] is True
    ok = [r for r in rows if r.get("ok")]
    assert ok, f"the /v3 scorer failed on every refresh: {[r.get('error') for r in rows]}"
    for r in ok:
        assert r["schema"] == "xsr.physio_monitor/v3" and {"gen", "ref"} <= set(r["sets"])
        for sc in r["sets"].values():
            assert {"onset_rise20_ms_med", "onset_pre_echo_db_med", "pct_bandpass_dist", "n_onsets"} <= set(sc)
        assert r["sets"]["ref"]["n_clips"] == 2
    # Nothing but the logs holds a physiology number: not the checkpoint, not the controller state.
    ck = _ckpt(out / "e2e_stage3_v6_latest.pt")
    assert not [k for k in ck if "physio" in k]
    assert "physio" not in json.dumps(ck["controller"]) and "physio" not in json.dumps(ck["gate_baseline"])
    assert not list((out / "physio").rglob("*.wav")), "scored wavs are removed once the scorer has read them"


# ======================================================================================
# Stage 3  --arch v5  --qat --qat-vocos   (Track A)
# ======================================================================================
@pytest.fixture(scope="module")
def stage3_v5(scratch, synth, inits) -> dict:
    register_smoke_presets()
    out = scratch / "s3_v5"
    run_trainer(base_args(synth, out, stage=3, arch="v5") + [
        "--preset", SMOKE_PRESETS["v5"][0], "--vocos-preset", SMOKE_PRESETS["v5"][1],
        # The champion archive serves both models; its acoustic `ema` must never reach the vocoder.
        "--init-acoustic", inits["archive"], "--init-vocoder", inits["archive"],
        "--qat", "--qat-vocos", "--core-only-adamw", "--lr", 1.5e-4, "--voc-lr", 4.0e-5,
        "--steps", 1, "--batch-size", 8, "--grad-accum", 1, "--disc-start", 100,
        "--swa-start", 1, "--swa-every", 1, "--sentinel-every", 1, "--save-every", 1, "--log-every", 1,
        "--physio-clips", 0,
    ])
    _drop_step_copies(out)
    return {"out": out}


def test_stage3_v5_track_a_qat_run(stage3_v5, inits):
    out = stage3_v5["out"]
    ck = _ckpt(out / "e2e_stage3_v6_latest.pt")
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert ck["arch"] == "v5" and ck["step"] == 1 and cfg["batch_size"] == 8 and cfg["grad_accum"] == 1
    assert cfg["init"]["acoustic"]["mode"] == "direct" and cfg["init"]["acoustic"]["key"] == "ema"
    assert cfg["init"]["vocoder"]["mode"] == "direct" and cfg["init"]["vocoder"]["key"] == "vocoder_ema"
    assert ck["vocoder_cfg"]["source_true_v5"] is True and not ck["vocoder_cfg"].get("source_true_v6", False)
    assert set(ck["vocoder"]) == set(inits["voc5"].state_dict()) and set(ck["acoustic"]) == set(inits["ac5"].state_dict())
    # Core-only AdamW: its moments are checkpointed, and the vocoder moved at --voc-lr, not --lr.
    co = ck["core_only_adamw"]
    assert co["t"] == 1 and len(co["exp_avg"]) == len(co["lr_scales"])
    assert sorted(set(round(x, 6) for x in co["lr_scales"])) == [round(4.0e-5 / 1.5e-4, 6), 1.0]
    steps = [r for r in _read_jsonl(out / "train_stage3_v6_v5.jsonl") if "l_core" in r]
    assert len(steps) == 1 and all(math.isfinite(r["l_core"]) and r["fam_loss"] for r in steps)
    assert steps[0]["d_loss"] is None  # --disc-start 100: the GAN has not started
    # No reference bank: the refresh takes the suite's own sentinel metrics; baseline at 0, gate at 1.
    refreshes = [r for r in _read_jsonl(out / "train_stage3_v6_v5.jsonl") if r.get("event") == "controller_dev_refresh"]
    assert [r["step"] for r in refreshes] == [0, 1]
    assert ck["swa_count"] == 1 and isinstance(ck["vocoder_swa"], dict)


# ======================================================================================
# Trainer units: init-key extraction, rho schedule, gates, PCT weight, group learning rates
# ======================================================================================
def test_vocoder_state_dict_key_extraction(inits):
    mod = _trainer()
    voc6, ac5, voc5 = inits["voc6"], inits["ac5"], inits["voc5"]
    sd = voc6.state_dict()
    for layout_key in ("vocoder_swa", "vocoder_ema", "vocoder", "vocos", "swa_model", "swa", "ema", "gen_ema", "model", "gen"):
        got, key = mod._pick_state_dict({layout_key: sd, "cfg": {}}, mod.VOCODER_SD_KEYS, voc6, label="vocoder")
        assert key == layout_key and got is sd
    # `vocos_v6_latest.pt`: `swa` is None until SWA starts, then it wins over `ema`.
    assert mod._pick_state_dict({"model": sd, "ema": sd, "swa": None}, mod.VOCODER_SD_KEYS, voc6, label="vocoder")[1] == "ema"
    assert mod._pick_state_dict({"model": sd, "ema": sd, "swa": sd}, mod.VOCODER_SD_KEYS, voc6, label="vocoder")[1] == "swa"
    # Champion archive: `ema` / `model` are the ACOUSTIC model and must be skipped for the vocoder.
    archive = {"model": ac5.state_dict(), "ema": ac5.state_dict(), "vocoder": voc5.state_dict(), "vocoder_ema": voc5.state_dict()}
    assert mod._pick_state_dict(archive, mod.VOCODER_SD_KEYS, voc5, label="vocoder")[1] == "vocoder_ema"
    assert mod._pick_state_dict(archive, mod.ACOUSTIC_SD_KEYS, ac5, label="acoustic")[1] == "ema"
    # A bare state_dict is accepted; an acoustic-only checkpoint is refused for the vocoder.
    assert mod._pick_state_dict(sd, mod.VOCODER_SD_KEYS, voc6, label="vocoder")[1] == "<bare state_dict>"
    with pytest.raises(RuntimeError, match="no vocoder state_dict"):
        mod._pick_state_dict({"model": ac5.state_dict(), "ema": ac5.state_dict()}, mod.VOCODER_SD_KEYS, voc5, label="vocoder")
    with pytest.raises(RuntimeError, match="does not fit"):
        mod._load_state_checked(voc6, {k: v for i, (k, v) in enumerate(sd.items()) if i % 2 == 0}, label="half")


def test_v5_vocoder_archive_takes_surgical_path_into_v6(inits, scratch):
    mod = _trainer()
    from xsr.models.vocos import VOCOS_PRESETS, XsrVocos

    voc = XsrVocos(VOCOS_PRESETS[SMOKE_PRESETS["v6"][1]])
    info = mod.load_vocoder_init(voc, str(inits["archive"]), label="--init-vocoder", tag="test")
    assert info["mode"] == "surgical_v5_to_v6" and info["key"] == "vocoder_ema" and info["covered"] >= 0.9 * info["target"]
    info6 = mod.load_vocoder_init(voc, str(inits["vocos_v6"]), label="--init-vocoder", tag="test")
    assert info6["mode"] == "direct" and info6["key"] == "ema" and info6["has_discriminators"] is True


def test_rho_schedule_floor_target_and_gates():
    mod = _trainer()
    sched, ladder = mod.build_rho_schedule("0.0,0.05,0.10,0.15", rho0=0.05, floor=0.02, target=0.0, transfer_min=0.5)
    assert ladder == [0.02, 0.05, 0.10, 0.15] and sched.rho == 0.05
    kw = dict(anchor_tol=0.05, p15_target_ms=140.0, p15_tol=0.10, ctc_tol=0.25, ctc_abs_max=5.0)

    # A v5 warm start whose 1.5x pause median starts at 82 ms: the old absolute `>= 140 ms` gate
    # failed every refresh and walked rho down to the floor for good.
    g = mod.gate_decision(anchor_l1=1.00, anchor_base=1.00, p15_ms=82.0, p15_base=82.0, ctc=1.2, ctc_base=1.2, **kw)
    assert g["anchor_ok"] and g["wer_ok"] and g["p15_floor_ms"] == pytest.approx(73.8)
    for _ in range(4):
        sched.evaluate(wer_ok=g["wer_ok"], anchor_ok=g["anchor_ok"], transfer_ratio=0.8)
    assert sched.rho == 0.15, "passing gates must be able to earn the top level"

    # Real regressions against the step-0 value still cut the budget, and never below the floor.
    assert not mod.gate_decision(anchor_l1=1.20, anchor_base=1.00, p15_ms=82.0, p15_base=82.0, ctc=1.2, ctc_base=1.2, **kw)["anchor_ok"]
    assert not mod.gate_decision(anchor_l1=1.00, anchor_base=1.00, p15_ms=60.0, p15_base=82.0, ctc=1.2, ctc_base=1.2, **kw)["anchor_ok"]
    bad = mod.gate_decision(anchor_l1=1.00, anchor_base=1.00, p15_ms=150.0, p15_base=82.0, ctc=2.0, ctc_base=1.2, **kw)
    assert bad["anchor_ok"] and not bad["wer_ok"] and bad["ctc_limit"] == pytest.approx(1.6)
    for _ in range(6):
        sched.evaluate(wer_ok=bad["wer_ok"], anchor_ok=bad["anchor_ok"], transfer_ratio=0.8)
    assert sched.rho == 0.02
    sched.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=0.8)
    assert sched.rho == 0.05, "the floor is not a trap: one passing refresh climbs off it"
    # RT-67 fail-closed: unmeasured pause gate is "undefined" (HOLD -> anchor_ok=False); 0 pauses fails with no_pauses.
    none = mod.gate_decision(anchor_l1=1.0, anchor_base=None, p15_ms=None, p15_base=None, ctc=None, ctc_base=None, **kw)
    assert not none["anchor_ok"] and none["wer_ok"] and none["p15_ok"] == "undefined" and none["ctc_ok"] is None
    zero_p = mod.gate_decision(anchor_l1=1.0, anchor_base=None, p15_ms=None, p15_base=None, p15_n_pauses=0, ctc=None, ctc_base=None, **kw)
    assert not zero_p["anchor_ok"] and zero_p["p15_ok"] is False and zero_p["p15_reason"] == "no_pauses"
    assert not mod.gate_decision(anchor_l1=float("nan"), anchor_base=1.0, p15_ms=None, p15_base=None, ctc=None, ctc_base=None, **kw)["anchor_ok"]

    # --rho-target caps the ladder; --rho-floor == --rho-target pins rho for a fixed-budget A/B.
    capped, lad2 = mod.build_rho_schedule("0.0,0.05,0.10,0.15", rho0=0.05, floor=0.03, target=0.08, transfer_min=0.5)
    assert lad2 == [0.03, 0.05, 0.08]
    for _ in range(5):
        capped.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=1.0)
    assert capped.rho == 0.08
    pinned, lad3 = mod.build_rho_schedule("0.0,0.05,0.10,0.15", rho0=0.05, floor=0.10, target=0.10, transfer_min=0.5)
    assert lad3 == [0.10] and pinned.rho == 0.10
    pinned.evaluate(wer_ok=False, anchor_ok=False, transfer_ratio=None)
    assert pinned.rho == 0.10
    pinned.rho = 0.5
    assert mod.clamp_rho(pinned, 0.10, 0.10) == 0.10
    with pytest.raises(ValueError):
        mod.build_rho_schedule("0.0,0.05", rho0=0.05, floor=0.2, target=0.1, transfer_min=0.5)


def test_transfer_noise_threshold_keeps_noise_from_voting():
    """A family whose active features moved by a hair must not define (and veto with) a transfer ratio."""
    from xsr.hvo6 import AntiGoodhartSentinelAuditor

    part = {"F1": {"active": ["a1"], "sentinel": ["s1"]}, "F2": {"active": ["a2"], "sentinel": ["s2"]}}
    z0 = {"a1": 2.0, "s1": 2.0, "a2": 2.0, "s2": 2.0}
    z1 = {"a1": 1.0, "s1": 1.1, "a2": 1.999, "s2": 2.004}  # F1 really improved; F2 is measurement noise
    default = AntiGoodhartSentinelAuditor(part)
    default.record_refresh(z0)
    assert default.family_transfer(default.record_refresh(z1)) < 0.0  # the noisy family vetoes
    calibrated = AntiGoodhartSentinelAuditor(part, eps=0.05)
    calibrated.record_refresh(z0)
    assert calibrated.family_transfer(calibrated.record_refresh(z1)) == pytest.approx(0.9)


def test_sentinel_audit_follows_what_the_loss_trains(refbank):
    """The refresh audits the split the loss trains under.  With an hvo6 build that has
    `effective_audit_partition` (RT-45 fix) no trained bank feature is counted as a sentinel;
    before that fix the bank's stored split is used and reported as such."""
    mod = _trainer()
    from xsr.hvo6 import SENTINEL_PARTITION_V6, load_refbank_v6

    aud, info = mod.build_sentinel_auditor(None, SENTINEL_PARTITION_V6, eps=0.05)
    assert info == {"audit_partition_source": "loss_partition"} and aud.eps == 0.05
    assert {f: set(v["sentinel"]) for f, v in aud.partition.items()} == {f: set(v["sentinel"]) for f, v in SENTINEL_PARTITION_V6.items()}

    bank = load_refbank_v6(str(refbank))
    aud_b, info_b = mod.build_sentinel_auditor(bank, SENTINEL_PARTITION_V6, eps=0.05)
    assert aud_b.eps == 0.05 and set(aud_b.noise_floor) == set(bank.feature_ids)
    audited = {i for v in aud_b.partition.values() for k in ("active", "sentinel") for i in v[k]}
    if mod._effective_audit_partition is None:
        assert info_b == {"audit_partition_source": "bank_stored_partition"} and audited == set(bank.feature_ids)
    else:
        assert info_b["audit_partition_source"] == "bank_features_mapped_to_loss_partition"
        assert len(info_b["audit_partition_sha256"]) == 64 and len(info_b["refbank_partition_sha256"]) == 64
        sentinels = {i for v in aud_b.partition.values() for i in v["sentinel"]}
        assert not sentinels & set(info_b["bank_sentinel_but_loss_trained"])
        assert all(info_b["audit_classes"][i] == "sentinel" for i in sentinels)
        # Features no loss term drives are measured but stay out of the transfer ratio.
        assert audited == set(bank.feature_ids) - set(info_b["undriven_features"])
    # A baseline is only reused under the split it was measured with.
    fp, fp_b = mod.auditor_partition_fingerprint(aud), mod.auditor_partition_fingerprint(aud_b)
    assert len(fp) == 64 and fp != fp_b and mod.auditor_partition_fingerprint(None) is None
    assert fp == mod.auditor_partition_fingerprint(mod.build_sentinel_auditor(None, SENTINEL_PARTITION_V6, eps=0.5)[0])


def test_w_pct_is_refused_while_pct_is_a_sentinel_and_follows_the_suite_setter():
    mod = _trainer()
    from xsr.hvo6 import SENTINEL_PARTITION_V6, Hvo6WaveformFamilySuite

    suite = Hvo6WaveformFamilySuite(sr=SR, enforce_sentinel_split=True, use_twin_view=True)
    assert mod.set_pct_weight(suite, 0.0) in ("f5_coupling.w_pct", "suite.set_pct_weight")
    if callable(getattr(suite, "set_pct_weight", None)):
        # hvo6 with the RT-45 fix: the suite owns the change and moves F5/pct to the trained side.
        sha0 = suite.partition_sha256
        assert mod.set_pct_weight(suite, 0.25) == "suite.set_pct_weight"
        assert suite.f5_coupling.w_pct == 0.25 and suite.partition_sha256 != sha0
        assert "F5/pct" in suite.partition["F5"]["active"] and "F5/pct" not in suite.partition["F5"]["sentinel"]
        return
    if "F5/pct" in SENTINEL_PARTITION_V6["F5"]["sentinel"]:
        with pytest.raises(RuntimeError, match="frozen sentinel"):
            mod.set_pct_weight(suite, 0.25)
        assert suite.f5_coupling.w_pct == 0.0
    else:
        assert mod.set_pct_weight(suite, 0.25) == "f5_coupling.w_pct" and suite.f5_coupling.w_pct == 0.25


def test_group_lr_core_only_adamw_matches_two_group_adamw():
    """With no auxiliary families the wrapper must be exactly AdamW with one lr per group."""
    mod = _trainer()
    from xsr.hvo6 import CoreOnlyAdamWController, FullParameterBudgetController

    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(6, 5))
    b = torch.nn.Parameter(torch.randn(7))
    a_ref, b_ref = torch.nn.Parameter(a.detach().clone()), torch.nn.Parameter(b.detach().clone())
    lr, voc_lr, wd = 1.0e-2, 2.5e-3, 1.0e-2
    ref = torch.optim.AdamW([{"params": [a_ref], "lr": lr}, {"params": [b_ref], "lr": voc_lr}], betas=(0.8, 0.98), weight_decay=wd)
    budget = FullParameterBudgetController([a, b], shares={"F1": 0.2}, rho=0.05)
    opt = mod.GroupLrCoreOnlyAdamW(CoreOnlyAdamWController([a, b], budget, lr=lr, betas=(0.8, 0.98), weight_decay=wd), [1.0, voc_lr / lr])
    for i in range(5):
        torch.manual_seed(100 + i)
        ga, gb = torch.randn_like(a), torch.randn_like(b)
        a_ref.grad, b_ref.grad = ga.clone(), gb.clone()
        ref.step()
        info = opt.step([ga, gb], {}, protected={"core": [ga, gb]})
        assert not info.get("skipped")
    assert torch.allclose(a, a_ref, atol=1e-6, rtol=1e-5) and torch.allclose(b, b_ref, atol=1e-6, rtol=1e-5)
    state = opt.state_dict()
    assert state["t"] == 5 and state["lr_scales"] == [1.0, 0.25]
    opt.load_state_dict(state)


def test_device_selection_fails_closed_when_unavailable():
    mod = _trainer()
    dev, _ = mod._select_device("cpu")
    assert dev.type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            mod._select_device("cuda")
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        with pytest.raises(RuntimeError):
            mod._select_device("mps")


# ======================================================================================
# Export: Track A (--arch v5) and Track B (--arch v6) -> xsr.bundle/v6
# ======================================================================================
def _bundle_checks(report: dict, *, name: str, graph_v6: bool, schema: str = "xsr.bundle/v6") -> None:
    from safetensors.numpy import load_file

    ex = _exporter()
    int8_dir, fp32_dir = Path(report["int8_dir"]), Path(report["fp32_dir"])
    assert int8_dir.name == name and fp32_dir.name == name[: -len("_int8")] + "_fp32"
    for bundle, precision in ((int8_dir, "int8"), (fp32_dir, "fp32")):
        manifest = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
        arch = json.loads((bundle / "arch.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == arch["schema"] == report["bundle_schema"] == schema and manifest["precision"] == precision
        assert {"arch.json", f"acoustic.{precision}.safetensors", f"vocos.{precision}.safetensors", "provenance.json"} == set(manifest["files"])
        for fn, meta in manifest["files"].items():
            raw = (bundle / fn).read_bytes()
            assert len(raw) == meta["bytes"] and hashlib.sha256(raw).hexdigest() == meta["sha256"]
        assert arch["folded_layerscale"] is True and arch["voice_catalog"]["default"] == "jenny"
        assert set(arch["prosody_whitening"]) >= {"log_f0_mean", "log_f0_std", "log_e_mean", "log_e_std"}
        assert bool(arch["vocos"].get("source_true_v6", False)) is graph_v6
        assert bool(arch["acoustic"].get("learned_rate_elastic", False)) is graph_v6
        ex.verify_manifest(bundle, precision=precision, bundle_schema=schema)

    fp_ac = load_file(str(fp32_dir / "acoustic.fp32.safetensors"))
    q_ac = load_file(str(int8_dir / "acoustic.int8.safetensors"))
    q_voc = load_file(str(int8_dir / "vocos.int8.safetensors"))
    assert all(v.dtype == np.float32 for v in fp_ac.values())
    assert not [k for k in fp_ac if k.endswith((".ls_ff1", ".ls_att", ".ls_conv", ".ls_ff2", ".gamma"))]
    # Packed layer: int8 codes in the Rust panel layout + per-row scale and row sums; FP32 layers untouched.
    pfx = "decoder.blocks.0.ff1.w1"
    n, k = fp_ac[f"{pfx}.weight"].shape
    assert f"{pfx}.weight" not in q_ac and q_ac[f"{pfx}.q"].dtype == np.int8
    assert q_ac[f"{pfx}.q"].shape == (-(-n // 16) * 16 * -(-k // 4) * 4,) and q_ac[f"{pfx}.scale"].shape == (-(-n // 16) * 16,)
    assert int(q_ac[f"{pfx}.q"].min()) >= -127
    codes = ex.unpack_codes(q_ac[f"{pfx}.q"], n, k)
    deq = codes.astype(np.float32) * q_ac[f"{pfx}.scale"][:n, None]
    assert np.abs(deq - fp_ac[f"{pfx}.weight"]).max() <= 0.5 * q_ac[f"{pfx}.scale"][:n].max() * (1 + 1e-5)
    assert np.array_equal(q_ac[f"{pfx}.bias"], fp_ac[f"{pfx}.bias"])
    for fp32_only in ("up_stem.mel_proj", "flow_refiner.out_proj", "prosody_proj"):
        assert f"{fp32_only}.weight" in q_ac and f"{fp32_only}.q" not in q_ac
    assert "head.weight" in q_voc and "head.q" not in q_voc and any(key.endswith(".q") for key in q_voc)
    assert np.array_equal(q_ac["phone_emb.weight"], fp_ac["phone_emb.weight"])
    ck = report["checks"]
    assert ck["acoustic_int8"]["qat_only"] == [] and ck["acoustic_int8"]["pack_only"] == []
    assert ck["vocos_int8"]["qat_only"] == [] and ck["vocos_int8"]["pack_only"] == []
    assert ck["acoustic_int8"]["packed_layers"] > 20 and ck["vocos_int8"]["packed_layers"] >= 5


def test_export_track_b_v6_one_command(scratch, stage3_v6):
    ex = _exporter()
    root = scratch / "exports"
    rc = ex.main(["--arch", "v6", "--e2e-ckpt", str(stage3_v6["out"] / "e2e_stage3_v6_latest.pt"),
                  "--out-root", str(root), "--allow-custom-preset"])
    assert rc == 0
    report = ex.export_track(arch="v6", e2e_ckpt=str(stage3_v6["out"] / "e2e_stage3_v6_latest.pt"), out_root=str(root),
                             allow_custom_preset=True, force=True)
    assert report["track"] == "B" and report["weights"] == {"acoustic": "swa [swa]", "vocoder": "swa [vocoder_swa]"}
    _bundle_checks(report, name="xsr_v6_0_0_int8", graph_v6=True)
    prov = json.loads((Path(report["int8_dir"]) / "provenance.json").read_text(encoding="utf-8"))
    assert prov["track"] == "B" and prov["acoustic"]["kind"] == "swa" and prov["acoustic"]["smoothquant_folded"] is True
    assert prov["preset_match"] is False and len(prov["partition_sha256"]) == 64
    # The exported tensors are the SWA weights with LayerScale folded in, value for value.
    from safetensors.torch import load_file as torch_load_file
    from xsr.export import fold_vocos_layerscale
    ck = _ckpt(stage3_v6["out"] / "e2e_stage3_v6_latest.pt")
    want = fold_vocos_layerscale(ck["vocoder_swa"])
    got = torch_load_file(str(Path(report["fp32_dir"]) / "vocos.fp32.safetensors"))
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    # Existing bundles are never overwritten without --force.
    assert ex.main(["--arch", "v6", "--e2e-ckpt", str(stage3_v6["out"] / "e2e_stage3_v6_latest.pt"),
                    "--out-root", str(root), "--allow-custom-preset"]) == 1


def test_export_track_a_v5_one_command(scratch, stage3_v5):
    ex = _exporter()
    root = scratch / "exports"
    rc = ex.main(["--arch", "v5", "--e2e-ckpt", str(stage3_v5["out"] / "e2e_stage3_v6_latest.pt"),
                  "--out-root", str(root), "--allow-custom-preset"])
    assert rc == 0
    report = ex.export_track(arch="v5", e2e_ckpt=str(stage3_v5["out"] / "e2e_stage3_v6_latest.pt"), out_root=str(root),
                             allow_custom_preset=True, force=True, weights="ema")
    assert report["track"] == "A" and report["weights"] == {"acoustic": "ema [ema]", "vocoder": "ema [vocoder_ema]"}
    _bundle_checks(report, name="xsr_v6_0_0_trackA_int8", graph_v6=False)
    arch = json.loads((Path(report["int8_dir"]) / "arch.json").read_text(encoding="utf-8"))
    # Track A stays a pure v5 graph inside the v6 container.
    for v6_key in ("source_true_v6", "lookahead_blocks", "exc_stride"):
        assert v6_key not in arch["vocos"]
    for v6_key in ("refiner_lookahead", "learned_rate_elastic", "breath_timbre_dim"):
        assert v6_key not in arch["acoustic"]
    # `certify_v6_release.py` expects Track A labelled xsr.bundle/v5: same tensors, other label.
    assert ex.main(["--arch", "v5", "--e2e-ckpt", str(stage3_v5["out"] / "e2e_stage3_v6_latest.pt"), "--weights", "ema",
                    "--out-root", str(root / "v5_label"), "--allow-custom-preset", "--bundle-schema", "xsr.bundle/v5"]) == 0
    rep_v5 = ex.export_track(arch="v5", e2e_ckpt=str(stage3_v5["out"] / "e2e_stage3_v6_latest.pt"), weights="ema",
                             out_root=str(root / "v5_label"), allow_custom_preset=True, force=True,
                             bundle_schema="xsr.bundle/v5")
    _bundle_checks(rep_v5, name="xsr_v6_0_0_trackA_int8", graph_v6=False, schema="xsr.bundle/v5")
    for fn in ("acoustic.int8.safetensors", "vocos.int8.safetensors"):
        assert rep_v5["int8_manifest"]["files"][fn]["sha256"] == report["int8_manifest"]["files"][fn]["sha256"]
    # A bundle labelled v5 is not accepted where v6 is asked for, and the reverse.
    with pytest.raises(ex.ExportError, match="schema"):
        ex.verify_manifest(Path(rep_v5["int8_dir"]), precision="int8")
    with pytest.raises(ex.ExportError, match="schema"):
        ex.verify_manifest(Path(report["int8_dir"]), precision="int8", bundle_schema="xsr.bundle/v5")


def test_export_from_separate_checkpoints_and_archive(scratch, inits, stage2_v6):
    ex = _exporter()
    root = scratch / "exports_split"
    # Track B from a Stage 2 acoustic checkpoint + `vocos_v6_latest.pt` (no SWA there yet -> EMA).
    rep_b = ex.export_track(arch="v6", acoustic_ckpt=str(stage2_v6["out"] / "e2e_stage2_v6_latest.pt"),
                            vocoder_ckpt=str(inits["vocos_v6"]), out_root=str(root), allow_custom_preset=True)
    assert rep_b["weights"] == {"acoustic": "swa [swa]", "vocoder": "ema [ema]"}
    _bundle_checks(rep_b, name="xsr_v6_0_0_int8", graph_v6=True)
    # Track A straight from the v5 champion archive layout.
    rep_a = ex.export_track(arch="v5", acoustic_ckpt=str(inits["archive"]), vocoder_ckpt=str(inits["archive"]),
                            out_root=str(root), allow_custom_preset=True)
    assert rep_a["weights"] == {"acoustic": "ema [ema]", "vocoder": "ema [vocoder_ema]"}
    _bundle_checks(rep_a, name="xsr_v6_0_0_trackA_int8", graph_v6=False)


def test_export_refuses_wrong_track_custom_preset_and_bad_weights(scratch, inits, stage3_v5):
    ex = _exporter()
    root = scratch / "exports_bad"
    v5_ckpt = str(stage3_v5["out"] / "e2e_stage3_v6_latest.pt")
    with pytest.raises(ex.ExportError, match="does not match the checkpoint graph"):
        ex.export_track(arch="v6", e2e_ckpt=v5_ckpt, out_root=str(root), allow_custom_preset=True)
    with pytest.raises(ex.ExportError, match="differ from XSR_V5_48K_STUDIO"):
        ex.export_track(arch="v5", e2e_ckpt=v5_ckpt, out_root=str(root))
    # The widened v6 graph is never labelled as a v5 bundle.
    with pytest.raises(ex.ExportError, match="not valid for --arch v6"):
        ex.export_track(arch="v6", e2e_ckpt=v5_ckpt, out_root=str(root), allow_custom_preset=True,
                        bundle_schema="xsr.bundle/v5")
    with pytest.raises(ex.ExportError, match="no acoustic weights for --weights swa"):
        ex.export_track(arch="v5", acoustic_ckpt=str(inits["archive"]), vocoder_ckpt=str(inits["archive"]),
                        out_root=str(root), allow_custom_preset=True, weights="swa")
    # A vocoder trained against another CMVN must not be paired with this acoustic model.
    bad = _ckpt(inits["archive"])
    bad["vocoder_ema"] = {k: (v + 0.5 if k == "cmvn.mean" else v) for k, v in bad["vocoder_ema"].items()}
    bad_path = scratch / "archive_bad_cmvn.pt"
    torch.save(bad, bad_path)
    with pytest.raises(ex.ExportError, match="different mel CMVN"):
        ex.export_track(arch="v5", acoustic_ckpt=str(bad_path), vocoder_ckpt=str(bad_path), out_root=str(root), allow_custom_preset=True)
    nan = _ckpt(inits["archive"])
    key = next(k for k, v in nan["ema"].items() if v.is_floating_point() and v.ndim == 2)
    nan["ema"] = {k: (torch.full_like(v, float("nan")) if k == key else v) for k, v in nan["ema"].items()}
    nan_path = scratch / "archive_nan.pt"
    torch.save(nan, nan_path)
    with pytest.raises(ex.ExportError, match="non-finite"):
        ex.export_track(arch="v5", acoustic_ckpt=str(nan_path), vocoder_ckpt=str(nan_path), out_root=str(root), allow_custom_preset=True)
    # Nothing half-written is left behind by a failed export.
    assert not root.exists() or not [p for p in root.iterdir()]


def test_int8_packer_mirrors_rust_quantizer():
    ex = _exporter()
    rng = np.random.default_rng(3)
    w = rng.standard_normal((19, 10)).astype(np.float32)
    w[3] = 0.0                      # an all-zero row keeps scale 0 and codes 0
    w[5, :4] = [0.5, 1.5, 2.5, -0.5]  # exact ties after scaling: round half to even
    w[5, 4:] = 0.0
    w[5, 9] = 127.0
    codes, data, scale, wsum = ex.quantize_rows(w)
    assert codes.dtype == np.int8 and data.shape == (2 * 16 * 12,) and scale.shape == wsum.shape == (32,)
    assert list(codes[5, :4]) == [0, 2, 2, 0] and codes[5, 9] == 127 and not codes[3].any() and scale[3] == 0.0
    assert int(codes.min()) >= -127 and np.all(np.abs(codes).max(axis=1)[[0, 1, 2, 4]] == 127)
    # Element (row, kk) sits at ((p * (kp / KG) + kk / KG) * NR + j) * KG + kk % KG.
    for row, kk in ((0, 0), (7, 9), (16, 3), (18, 8)):
        p_, j_ = divmod(row, 16)
        assert data[((p_ * 3 + kk // 4) * 16 + j_) * 4 + kk % 4] == codes[row, kk]
    assert np.array_equal(ex.unpack_codes(data, 19, 10), codes)
    assert np.array_equal(wsum[:19], codes.astype(np.int64).sum(axis=1).astype(np.float32) * scale[:19]) and not wsum[19:].any()
    # Same weights the QAT forward sees.
    from xsr.qat import int8_weight_ste
    assert np.allclose(codes.astype(np.float32) * scale[:19, None], int8_weight_ste(torch.from_numpy(w)).numpy(), atol=1e-6)
    assert (ex.NR, ex.KG) == (16, 4)


def test_python_allowlist_matches_rust_source():
    """Drift guard: every layer name the Rust `should_quantize_key` keeps FP32 is kept FP32 here too."""
    ex = _exporter()
    rust = (REPO_ROOT / "crates" / "xsr-engine" / "src" / "layers.rs").read_text(encoding="utf-8")
    body = rust[rust.index("fn should_quantize_key("): rust.index("fn pack_file_to_int8(")]
    voc_block, ac_block = body.split("if prefix.ends_with", 1)
    voc_names = re.findall(r'prefix != "([^"]+)"', voc_block)
    assert len(voc_names) >= 6
    for name in voc_names:
        assert not ex._should_quantize_rust_exact(name, True, 0, v4_mixed_precision=True), name
    assert ex._should_quantize_rust_exact("blocks.0.pw1", True, 0, v4_mixed_precision=True)
    for name in re.findall(r'prefix == "([^"]+)"', ac_block):
        assert not ex._should_quantize_rust_exact(name, False, 0, v4_mixed_precision=True), name
    for pre in re.findall(r'prefix\.starts_with\("([^"]+)"\)', ac_block):
        assert not ex._should_quantize_rust_exact(pre + "x", False, 0, v4_mixed_precision=True), pre
    for suf in re.findall(r'ends_with\("([^"]+)"\)', "if prefix.ends_with" + ac_block):
        assert not ex._should_quantize_rust_exact("decoder.blocks.0" + suf, False, 0, v4_mixed_precision=True), suf
    assert ex._should_quantize_rust_exact("decoder.blocks.0.ff1.w1", False, 0, v4_mixed_precision=True)
    quant = (REPO_ROOT / "crates" / "xsr-kernels" / "src" / "quant.rs").read_text(encoding="utf-8")
    assert re.search(r"pub const NR: usize = (\d+);", quant).group(1) == str(ex.NR)
    assert re.search(r"pub const KG: usize = (\d+);", quant).group(1) == str(ex.KG)


def test_studio_presets_pack_exactly_the_qat_layers():
    """On the real Track A / Track B studio presets the INT8 layer set equals the QAT layer set."""
    ex = _exporter()
    from xsr.export import fold_conformer_layerscale, fold_vocos_layerscale
    from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
    from xsr.models.vocos import VOCOS_PRESETS, XsrVocos
    from xsr.qat import int8_qat_targets

    for arch, spec in ex.TRACKS.items():
        ac = XsrAcousticModel(ACOUSTIC_PRESETS[spec["ac_preset"]]).eval()
        voc = XsrVocos(VOCOS_PRESETS[spec["voc_preset"]]).eval()
        ex.check_track(arch, ac.cfg, voc.cfg, allow_custom_preset=False)
        ac_t = {k: v.numpy() for k, v in fold_conformer_layerscale(fold_conformer_layerscale(ac.state_dict(), "text_encoder."), "decoder.").items()}
        voc_t = {k: v.numpy() for k, v in fold_vocos_layerscale(voc.state_dict()).items()}
        assert set(ex.packable_prefixes(ac_t, is_vocos=False, postnet_layers=ac.cfg.postnet_layers)) == set(
            int8_qat_targets(ac, is_vocos=False, postnet_layers=ac.cfg.postnet_layers, v4_mixed_precision=True)), arch
        assert set(ex.packable_prefixes(voc_t, is_vocos=True, postnet_layers=0)) == set(
            int8_qat_targets(voc, is_vocos=True, postnet_layers=0, v4_mixed_precision=True)), arch
    with pytest.raises(ex.ExportError, match="does not match the checkpoint graph"):
        ex.check_track("v5", ACOUSTIC_PRESETS["XSR_V6_48K_STUDIO"], VOCOS_PRESETS["NSF_VOCOS_48K_V6"], allow_custom_preset=False)


@pytest.mark.skipif(not os.environ.get("XSR_REAL_V5_ARCHIVE"), reason="set XSR_REAL_V5_ARCHIVE=/path/to/v5_0_0_champion_archive.pt")
def test_real_v5_champion_archive_exports_as_track_a(scratch):
    """Opt-in: the real v5 champion archive must export as Track A with the studio presets."""
    ex = _exporter()
    path = os.environ["XSR_REAL_V5_ARCHIVE"]
    report = ex.export_track(arch="v5", acoustic_ckpt=path, vocoder_ckpt=path, out_root=str(scratch / "exports_real"))
    assert report["preset_match"] is True
    _bundle_checks(report, name="xsr_v6_0_0_trackA_int8", graph_v6=False)


def test_rt59_code_tree_sha_and_git_head_fallback(tmp_path: Path):
    """RT-59 provenance: _code_tree_sha256 is deterministic and _git_head falls back to .git_head on rsynced trees."""
    tr = _trainer()
    sha1 = tr._code_tree_sha256(REPO_ROOT)
    sha2 = tr._code_tree_sha256(REPO_ROOT)
    assert len(sha1) == 64 and sha1 == sha2
    fake_repo = tmp_path / "rsync_repo"
    fake_repo.mkdir()
    assert tr._git_head(fake_repo) == ""
    (fake_repo / ".git_head").write_text("be4c6fe1234567890abcdef\n", encoding="utf-8")
    assert tr._git_head(fake_repo) == "be4c6fe1234567890abcdef"


def test_rt59_stage3_noise_calibration_and_audit_state_persist(scratch):
    """RT-59: Stage 3 wires calibrate_noise(k=2, n_boot=200), persists audit_state & sentinel_auditor, and logs audit_excluded_terms."""
    tr = _trainer()
    src = (REPO_ROOT / "scripts" / "train_v6_acoustic_e2e_48k.py").read_text(encoding="utf-8")
    assert "sentinel_auditor.calibrate_noise" in src
    assert "hpl_v6.audit_state_dict()" in src
    assert "hpl_v6.load_audit_state" in src
    assert "sentinel_auditor.state_dict()" in src
    assert "sentinel_auditor.load_state_dict" in src
    assert "audit_excluded_terms" in src
    assert tr.AUDIT_EPS_K == 2.0 and tr.AUDIT_BOOTSTRAP_N == 200 and tr.AUDIT_BOOTSTRAP_SEED == 20260601
