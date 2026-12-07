#!/usr/bin/env python3
"""Stage 1: Train XSR v3.0.0 3-Component Causal 48 kHz Vocoder (`NSF_VOCOS_48K_V3`).

Combines:
  - 3-Component Causal Vocoder (Centered HNS + 80-ERB continuous white noise + sparse T; -31% head FLOPs!)
  - SuperAuthenticVocoderLossV3 (A1..A7: 6-scale MR-STFT, exact STFT consistency, periodicity-weighted
    IF/GD phase, symmetric two-sided pitch-lag periodicity & log-HIR on TRUE Hz F0, differentiable
    50 Hz / 100 Hz Hop-Coherence Loss, non-onset T sparsity, unvoiced leak, H1-H2/H1-A3 + 48 kHz air)
  - TriDiscriminatorV3 (A8: Extended 48 kHz MPD {3..31} + Complex STFT-D + Sub-Band CQT-D)
  - FrozenWavLMCritic (A9: Differentiable 48k->16k WavLM intermediate-layer L1 feature matching)
  - EMA weights (decay=0.999) + periodic dev copy-synthesis WAV dumps for L1 attribution checks!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.models.vocos import VOCOS_PRESETS, XsrVocos
from xsr.super_authentic_loss import (
    FrozenWavLMCritic,
    SuperAuthenticVocoderLossV3,
    TriDiscriminatorV3,
    hinge_disc_loss,
    hinge_gen_fm_loss,
)


class JennyVocoderDatasetV3(Dataset):
    """Random 1.28 s (128 frames @ 100 Hz = 61,440 samples @ 48 kHz) exact centered-grid crops."""

    def __init__(self, manifest_path: str, crop_frames: int = 128, hop: int = 480, win: int = 1920, preload_ram: bool = False):
        self.rows = []
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["n_frames"] >= crop_frames + 4:
                    self.rows.append(r)
        self.crop_frames = crop_frames
        self.hop = hop
        self.win = win
        self.feat_cache: list[dict[str, np.ndarray]] | None = None
        if preload_ram:
            t0 = time.time()
            self.feat_cache = []
            for r in self.rows:
                with np.load(r["feat_path"]) as z:
                    self.feat_cache.append({
                        "mel": z["mel"].astype(np.float16),
                        "f0_hz": z["f0_hz"].astype(np.float32),
                        "log_f0_z": z["log_f0_z"].astype(np.float16),
                        "vuv": z["vuv"].astype(np.float16),
                        "log_e_z": z["log_e_z"].astype(np.float16),
                        "ap_4band": z["ap_4band"].astype(np.float16),
                    })
            print(f"[Stage1] Preloaded {len(self.feat_cache)} Jenny .npz features into RAM in {time.time()-t0:.1f}s!", flush=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        if self.feat_cache is not None:
            z = self.feat_cache[idx]
            mel = z["mel"].astype(np.float32)
            f0_hz = z["f0_hz"]
            log_f0_z = z["log_f0_z"].astype(np.float32)
            vuv = z["vuv"].astype(np.float32)
            log_e_z = z["log_e_z"].astype(np.float32)
            ap_4band = z["ap_4band"].astype(np.float32)
        else:
            z = np.load(r["feat_path"])
            mel = z["mel"].astype(np.float32)  # (T, 128)
            f0_hz = z["f0_hz"].astype(np.float32)  # (T,) TRUE Hz!
            log_f0_z = z["log_f0_z"].astype(np.float32)
            vuv = z["vuv"].astype(np.float32)
            log_e_z = z["log_e_z"].astype(np.float32)
            ap_4band = z["ap_4band"].astype(np.float32)  # (T, 4)

        T = mel.shape[0]
        cf = self.crop_frames
        f0_start = random.randint(0, max(0, T - cf))
        f0_end = f0_start + cf

        s0 = f0_start * self.hop
        n_samp = (cf - 1) * self.hop + self.win
        wav, _ = sf.read(r["wav_path"], start=s0, frames=n_samp, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) < n_samp:
            wav = np.pad(wav, (0, n_samp - len(wav)))

        pros = np.stack([log_f0_z[f0_start:f0_end], vuv[f0_start:f0_end], log_e_z[f0_start:f0_end]], axis=-1)
        return {
            "wav": torch.from_numpy(wav[:n_samp].copy()),
            "mel": torch.from_numpy(mel[f0_start:f0_end].copy()),
            "pros": torch.from_numpy(pros.copy()),
            "ap": torch.from_numpy(ap_4band[f0_start:f0_end].copy()),
            "f0_hz": torch.from_numpy(f0_hz[f0_start:f0_end].copy()),
            "vuv": torch.from_numpy(vuv[f0_start:f0_end].copy()),
        }


@torch.no_grad()
def dump_dev_copysynth(
    voc: XsrVocos,
    dev_manifest: str,
    out_dir: Path,
    device: torch.device,
    max_utts: int = 20,
) -> None:
    voc.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(dev_manifest, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][:max_utts]
    for r in rows:
        z = np.load(r["feat_path"])
        mel = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
        f0_hz = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
        vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
        pros = torch.from_numpy(
            np.stack([z["log_f0_z"], z["vuv"], z["log_e_z"]], axis=-1).astype(np.float32)
        ).unsqueeze(0).to(device)
        ap = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)
        wav = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv).squeeze(0).cpu().numpy()
        sf.write(out_dir / f"{r['uid']}.wav", wav, 48_000, subtype="PCM_16")
    voc.train()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=120_000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument("--lr-g", type=float, default=3e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--gan-start", type=int, default=15_000)
    ap.add_argument("--wavlm-start", type=int, default=20_000)
    ap.add_argument("--aug-start", type=int, default=35_000)
    ap.add_argument("--wavlm-weight", type=float, default=6.0)
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--save-every", type=int, default=15_000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--resume", default="")
    ap.add_argument("--preload-ram", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    cfg = VOCOS_PRESETS["NSF_VOCOS_48K_V3"]
    voc = XsrVocos(cfg).to(device)
    voc.set_cmvn(torch.tensor(cmvn["mean"]), torch.tensor(cmvn["istd"]))
    voc_ema = copy.deepcopy(voc).eval()
    for p in voc_ema.parameters():
        p.requires_grad_(False)

    disc = TriDiscriminatorV3(sr=48_000).to(device)
    phys_loss = SuperAuthenticVocoderLossV3(sr=48_000, hop_samples=480, win_samples=1920, fft_size=2048).to(device)

    wavlm_critic: FrozenWavLMCritic | None = None
    if not args.no_wavlm:
        print("Loading frozen microsoft/wavlm-base-plus SSL perceptual critic...", flush=True)
        wavlm_critic = FrozenWavLMCritic("microsoft/wavlm-base-plus", layers=(3, 6, 9, 12)).to(device)
        wavlm_critic.eval()

    opt_g = torch.optim.AdamW(voc.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=1e-5)

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        voc.load_state_dict(ck["model"])
        voc_ema.load_state_dict(ck.get("ema", ck["model"]))
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        start_step = int(ck.get("step", 0))
        print(f"Resumed vocoder v3 from {args.resume} at step {start_step}", flush=True)

    ds = JennyVocoderDatasetV3(str(cache_dir / "manifest_train.jsonl"), crop_frames=args.crop_frames, preload_ram=args.preload_ram)
    dl_kwargs = dict(batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    if args.workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4
    dl = DataLoader(ds, **dl_kwargs)
    it = iter(dl)

    print(
        f"Training NSF_VOCOS_48K_V3 ({sum(p.numel() for p in voc.parameters())/1e6:.2f}M params) "
        f"on {len(ds)} Jenny 48 kHz utterances -> {args.steps} steps | device={device}",
        flush=True,
    )
    t0 = time.time()
    ema_decay = 0.999

    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        wav_gt = batch["wav"].to(device, non_blocking=True)
        mel = batch["mel"].to(device, non_blocking=True)
        pros = batch["pros"].to(device, non_blocking=True)
        ap = batch["ap"].to(device, non_blocking=True)
        f0_hz = batch["f0_hz"].to(device, non_blocking=True)
        vuv = batch["vuv"].to(device, non_blocking=True)

        use_gan = step >= args.gan_start
        use_wavlm = (wavlm_critic is not None) and (step >= args.wavlm_start)

        # Mild acoustic-gap augmentation after aug_start (anti train-inference gap!)
        mel_in = mel
        f0_in = f0_hz
        if step >= args.aug_start and random.random() < 0.35:
            k = torch.tensor([0.15, 0.70, 0.15], device=device, dtype=mel.dtype).view(1, 1, 3)
            m_t = mel.transpose(1, 2)
            B_a, M_a, _ = m_t.shape
            m_sm = torch.nn.functional.conv1d(torch.nn.functional.pad(m_t, (1, 1), mode="replicate"), k.expand(M_a, 1, 3), groups=M_a).transpose(1, 2)
            alpha = random.uniform(0.0, 0.45)
            mel_in = (1.0 - alpha) * mel + alpha * m_sm + 0.025 * torch.randn_like(mel)
            f0_in = f0_hz * (1.0 + 0.01 * torch.randn_like(f0_hz)).clamp(0.96, 1.04)

        # 1. Forward generator (BF16 backbone + FP32 3-component head!)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            wav_syn, l_bal = voc(mel_in, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0_in, vuv=vuv)
        S = min(wav_gt.shape[-1], wav_syn.shape[-1])
        wav_gt_s = wav_gt[:, :S]
        wav_syn_s = wav_syn[:, :S]
        v3_aux = voc._last_v3_aux

        # 2. Discriminator update (after warmup)
        l_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ro, go, _, _ = disc(wav_gt_s, wav_syn_s.detach())
                l_d = hinge_disc_loss(ro, go)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            l_d_val = float(l_d.item())

        # 3. Generator update (SuperAuthenticVocoderLossV3 + Tri-Disc + WavLM FM)
        opt_g.zero_grad(set_to_none=True)
        l_phys, st = phys_loss(wav_gt_s, wav_syn_s, f0_hz, vuv, v3_aux=v3_aux, f_max_hz=23_500.0)
        l_g = l_phys + 0.05 * l_bal

        l_adv_val, l_fm_val, l_wlm_val = 0.0, 0.0, 0.0
        if use_gan:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, go, rf, gf = disc(wav_gt_s, wav_syn_s)
                l_adv, l_fm = hinge_gen_fm_loss(go, rf, gf)
            gan_ramp = min(1.0, (step - args.gan_start + 1) / 5000.0)
            l_g = l_g + gan_ramp * (1.5 * l_adv + 4.0 * l_fm)
            l_adv_val, l_fm_val = float(l_adv.item()), float(l_fm.item())

        if use_wavlm:
            assert wavlm_critic is not None
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                l_wlm = wavlm_critic.feature_matching_loss(wav_gt_s, wav_syn_s)
            wlm_ramp = min(1.0, (step - args.wavlm_start + 1) / 5000.0)
            l_g = l_g + (wlm_ramp * args.wavlm_weight) * l_wlm
            l_wlm_val = float(l_wlm.item())

        l_g.backward()
        torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
        opt_g.step()
        sched_g.step()
        if use_gan:
            sched_d.step()

        # EMA update
        with torch.no_grad():
            d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                pe.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)

        if step % args.log_every == 0 or step == start_step + 1:
            dt = time.time() - t0
            sps = max(1, step - start_step) / max(dt, 1e-3)
            print(
                f"[S1 step {step:6d}/{args.steps}] ({sps:.1f} it/s) "
                f"phys={st['l_v3_phys']:.2f} mel={st['l_ms_mel']:.3f} mrstft={st['l_mrstft']:.3f} cons={st['l_stft_cons']:.3f} "
                f"ph={st['l_phase']:.3f} per={st['l_per_sym']:.3f} coh={st['l_hop_coh']:.4f} "
                f"t_sp={st['l_t_sparse']:.3f} uv={st['l_uv_leak']:.3f} "
                f"adv={l_adv_val:.3f} fm={l_fm_val:.3f} d={l_d_val:.3f} wlm={l_wlm_val:.3f}",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt_p = out_dir / f"voc_v3_step{step:06d}.pt"
            torch.save(
                {
                    "step": step,
                    "cfg": cfg.to_dict(),
                    "model": voc.state_dict(),
                    "ema": voc_ema.state_dict(),
                    "disc": disc.state_dict(),
                    "cmvn": cmvn,
                },
                ckpt_p,
            )
            torch.save(
                {
                    "step": step,
                    "cfg": cfg.to_dict(),
                    "model": voc_ema.state_dict(),
                    "ema": voc_ema.state_dict(),
                    "disc": disc.state_dict(),
                    "cmvn": cmvn,
                },
                out_dir / "voc_v3_latest_ema.pt",
            )
            dump_dev_copysynth(voc_ema, str(cache_dir / "manifest_dev.jsonl"), out_dir / f"dev_l1_step{step:06d}", device)
            print(f"Saved {ckpt_p} + L1 copy-synth dev WAVs!", flush=True)


if __name__ == "__main__":
    main()
