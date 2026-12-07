#!/usr/bin/env python3
"""Train XSR v2.0.0 FP32 `NSF-Vocos-48H` Single-Female Studio Neural Vocoder.

Architecture:
  - 128-bin HTK log-mel (20 Hz - 24 kHz) + 3 prosody channels (log_f0, vuv, log_e) @ exact 100.0 Hz
  - 48-Harmonic Chebyshev Nyquist-Capped Causal HNS (dual-domain: time exc + causal STFT residual!)
  - 8x CausalConvNeXt (d=320, k=7, lookahead=2 frames = 20 ms)
  - FP32 Dual-Domain Complex Head (learned harmonic filter mask H * STFT(exc) + soft-cubic residual)
  - Hard-zero DC bin 0 & taper bin 1 before 2048-pt exact-COLA periodic Hann iSTFT (win=1920, hop=480)

Losses (training-only, 0 inference cost):
  - MPD (periods 2, 3, 5, 7, 11, 13) + Complex Multi-Band STFTD (256, 512, 1024, 2048, 4096)
  - Unstarved Hinge GAN + Feature Matching
  - 48 kHz Multi-Scale Mel (256..4096) + Linear MR-STFT + Anti-Wrapping Phase (IP/GD/IF) + Sub-50 Hz Penalty
  - Feature-smoothing & F0-jitter augmentation after warmup (bridges copy-synth -> predicted-mel gap!)
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_speech_quality import aggregate, analyze_wav
from xsr.audio_profile import V2_48K
from xsr.features import LOG_F0_MEAN, LOG_F0_STD
from xsr.models.vocos import (
    VOCOS_PRESETS,
    AntiWrappingPhaseLoss,
    ComplexMultiBandSTFTDiscriminator,
    MultiPeriodDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    SubSonicEnergyLoss,
    XsrVocos,
    discriminator_hinge_loss_sum,
    feature_matching_loss_sum,
    generator_hinge_loss_sum,
)


class StudioVocoderDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "train", crop_frames: int = 80):
        self.root = Path(data_dir)
        self.crop_frames = int(crop_frames)
        self.hop = V2_48K.hop_samples  # 480
        self.win = V2_48K.analysis_window  # 1920
        self.crop_samples = self.win + (self.crop_frames - 1) * self.hop
        self.rows: list[dict] = []
        with open(self.root / f"manifest_{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["n_frames"] >= self.crop_frames + 4:
                    self.rows.append(r)
        self.split = split

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        npz = np.load(self.root / r["feat"])
        mel = npz["mel"].astype(np.float32)
        log_f0 = npz["log_f0"].astype(np.float32)
        vuv = npz["vuv"].astype(np.float32)
        log_e = npz["log_e"].astype(np.float32)
        wav, sr = sf.read(self.root / r["flac"], dtype="float32")
        assert sr == V2_48K.sample_rate

        T = mel.shape[0]
        max_start = T - self.crop_frames
        if self.split == "train":
            s = random.randint(0, max_start)
        else:
            s = max_start // 2

        mel_c = mel[s : s + self.crop_frames]
        f0_c = log_f0[s : s + self.crop_frames]
        vuv_c = vuv[s : s + self.crop_frames]
        e_c = log_e[s : s + self.crop_frames]
        wav_s = s * self.hop
        wav_c = wav[wav_s : wav_s + self.crop_samples]
        if len(wav_c) < self.crop_samples:
            wav_c = np.pad(wav_c, (0, self.crop_samples - len(wav_c)))

        pros = np.stack([f0_c, vuv_c, e_c], axis=-1)
        return (
            torch.from_numpy(mel_c),
            torch.from_numpy(pros),
            torch.from_numpy(wav_c.copy()),
        )


@torch.no_grad()
def evaluate_dev(
    gen: XsrVocos,
    data_dir: str,
    device: torch.device,
    out_wav_dir: Path | None = None,
    max_files: int = 12,
) -> dict[str, float]:
    gen.eval()
    root = Path(data_dir)
    rows = []
    with open(root / "manifest_dev.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["duration_s"] >= 1.5:
                rows.append(r)
    rows = rows[:max_files]
    syn_metrics = []
    mel_l1s = []
    mel_fn = MultiScaleMelLoss(V2_48K).to(device)
    if out_wav_dir is not None:
        out_wav_dir.mkdir(parents=True, exist_ok=True)

    for r in rows:
        npz = np.load(root / r["feat"])
        mel = torch.from_numpy(npz["mel"].astype(np.float32)).unsqueeze(0).to(device)
        pros = torch.from_numpy(
            np.stack(
                [
                    npz["log_f0"].astype(np.float32),
                    npz["vuv"].astype(np.float32),
                    npz["log_e"].astype(np.float32),
                ],
                axis=-1,
            )
        ).unsqueeze(0).to(device)
        wav_gt, _ = sf.read(root / r["flac"], dtype="float32")
        wav_syn = gen(mel, already_normalized=False, prosody=pros).squeeze(0).cpu().numpy()
        n = min(len(wav_gt), len(wav_syn))
        gt_t = torch.from_numpy(wav_gt[:n]).unsqueeze(0).to(device)
        sy_t = torch.from_numpy(wav_syn[:n]).unsqueeze(0).to(device)
        mel_l1s.append(float(mel_fn(gt_t, sy_t).item()))
        syn_metrics.append(analyze_wav(wav_syn[:n], V2_48K.sample_rate))
        if out_wav_dir is not None:
            sf.write(out_wav_dir / f"{r['uid']}.wav", np.clip(wav_syn[:n], -1.0, 1.0), V2_48K.sample_rate, subtype="PCM_16")

    ag = aggregate(syn_metrics)
    ag["val_ms_mel"] = round(float(np.mean(mel_l1s)), 4)
    gen.train()
    return ag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default="NSF_VOCOS_48K_FAST")
    ap.add_argument("--steps", type=int, default=45_000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-frames", type=int, default=80)
    ap.add_argument("--lr-g", type=float, default=2.5e-4)
    ap.add_argument("--lr-d", type=float, default=2.0e-4)
    ap.add_argument("--gan-start", type=int, default=2_000)
    ap.add_argument("--aug-start", type=int, default=15_000)
    ap.add_argument("--eval-every", type=int, default=3_000)
    ap.add_argument("--save-every", type=int, default=3_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.data_dir) / "cmvn_48k.json", encoding="utf-8") as f:
        cmvn = json.load(f)

    cfg = VOCOS_PRESETS[args.preset]
    gen = XsrVocos(cfg).to(device)
    gen.set_cmvn(torch.tensor(cmvn["mean"]), torch.tensor(cmvn["istd"]))
    print(f"{args.preset} params: {gen.num_params():,} ({gen.num_params()*4/1e6:.1f} MB FP32)", flush=True)

    mpd = MultiPeriodDiscriminator(periods=(2, 3, 5, 7, 11, 13)).to(device)
    mrd = ComplexMultiBandSTFTDiscriminator(
        specs=(
            (256, 64, 256),
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
            (4096, 1024, 4096),
        ),
        band_fracs=((0.0, 0.20), (0.20, 0.50), (0.50, 1.0)),
    ).to(device)

    mel_loss_fn = MultiScaleMelLoss(V2_48K).to(device)
    stft_loss_fn = MultiResolutionSTFTLoss(
        scales=((256, 64, 256), (512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))
    ).to(device)
    awp_loss_fn = AntiWrappingPhaseLoss(scales=((1024, 240, 960), (2048, 480, 1920))).to(device)
    sub_loss_fn = SubSonicEnergyLoss(sample_rate=48_000, cutoff_hz=50.0, n_fft=4096).to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()),
        lr=args.lr_d,
        betas=(0.8, 0.99),
        weight_decay=1e-4,
    )
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=1e-5)

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"])
        mpd.load_state_dict(ck["mpd"])
        mrd.load_state_dict(ck["mrd"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        sched_g.load_state_dict(ck["sched_g"])
        sched_d.load_state_dict(ck["sched_d"])
        start_step = int(ck["step"])
        print(f"Resumed from step {start_step}", flush=True)

    ds = StudioVocoderDataset(args.data_dir, split="train", crop_frames=args.crop_frames)
    print(f"Train dataset: {len(ds)} utts (crop={args.crop_frames} frames = {args.crop_frames*10} ms)", flush=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    step = start_step
    t0 = time.time()
    log_path = out_dir / "train_log.jsonl"
    data_iter = iter(loader)

    while step < args.steps:
        try:
            mel, pros, wav_gt = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            mel, pros, wav_gt = next(data_iter)

        mel = mel.to(device, non_blocking=True)
        pros = pros.to(device, non_blocking=True)
        wav_gt = wav_gt.to(device, non_blocking=True)

        # Feature-smoothing & mild F0 jitter augmentation after aug_start (anti train-inference gap!)
        mel_in = mel
        pros_in = pros
        if step >= args.aug_start and random.random() < 0.35:
            # 3-tap temporal smoothing along time axis + tiny Gaussian noise
            k = torch.tensor([0.15, 0.70, 0.15], device=device, dtype=mel.dtype).view(1, 1, 3)
            m_t = mel.transpose(1, 2)  # (B, M, T)
            B, M, T = m_t.shape
            m_sm = F.conv1d(F.pad(m_t, (1, 1), mode="replicate"), k.expand(M, 1, 3), groups=M).transpose(1, 2)
            alpha = random.uniform(0.0, 0.5)
            mel_in = (1.0 - alpha) * mel + alpha * m_sm + 0.03 * torch.randn_like(mel)
            # Mild ±1.2% F0 jitter (in normalized log_f0 space, 1.2% ~ 0.024)
            pros_in = pros.clone()
            pros_in[..., 0] = pros_in[..., 0] + 0.02 * torch.randn_like(pros_in[..., 0])

        use_gan = step >= args.gan_start

        # --- Forward Generator ---
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            wav_syn, bal = gen(mel_in, already_normalized=False, return_balancer=True, prosody=pros_in)

        min_len = min(wav_gt.shape[-1], wav_syn.shape[-1])
        wav_gt_c = wav_gt[..., :min_len]
        wav_syn_c = wav_syn[..., :min_len]

        # --- Discriminator Update ---
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                r_p, g_p, _, _ = mpd(wav_gt_c, wav_syn_c.detach())
                r_s, g_s, _, _ = mrd(wav_gt_c, wav_syn_c.detach())
                loss_d = discriminator_hinge_loss_sum(r_p, g_p) + discriminator_hinge_loss_sum(r_s, g_s)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 10.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # --- Generator Update ---
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            l_mel = mel_loss_fn(wav_gt_c, wav_syn_c)
            l_stft = stft_loss_fn(wav_gt_c, wav_syn_c)
            l_awp = awp_loss_fn(wav_gt_c, wav_syn_c)
            l_sub = sub_loss_fn(wav_syn_c)
            loss_g = 45.0 * l_mel + 4.0 * l_stft + 2.0 * l_awp + 10.0 * l_sub + 0.01 * bal
            l_adv_val, l_fm_val = 0.0, 0.0
            if use_gan:
                _, g_p, fmr_p, fmg_p = mpd(wav_gt_c, wav_syn_c, no_grad_real=True)
                _, g_s, fmr_s, fmg_s = mrd(wav_gt_c, wav_syn_c, no_grad_real=True)
                l_adv = generator_hinge_loss_sum(g_p) + generator_hinge_loss_sum(g_s)
                l_fm = feature_matching_loss_sum(fmr_p, fmg_p) + feature_matching_loss_sum(fmr_s, fmg_s)
                loss_g = loss_g + l_adv + 2.0 * l_fm
                l_adv_val = float(l_adv.item())
                l_fm_val = float(l_fm.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        sched_g.step()
        if use_gan:
            sched_d.step()

        step += 1
        if step % 100 == 0 or step == 1:
            dt = time.time() - t0
            sps = step / max(dt, 1e-3)
            msg = {
                "step": step,
                "sps": round(sps, 2),
                "l_mel": round(float(l_mel.item()), 4),
                "l_stft": round(float(l_stft.item()), 4),
                "l_awp": round(float(l_awp.item()), 4),
                "l_sub": round(float(l_sub.item()), 4),
                "l_adv": round(l_adv_val, 4),
                "l_fm": round(l_fm_val, 4),
                "l_d": round(loss_d_val, 4),
                "lr_g": round(sched_g.get_last_lr()[0], 7),
            }
            print(json.dumps(msg), flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(msg) + "\n")

        if step % args.save_every == 0 or step == args.steps:
            ck_path = out_dir / f"vocos_step{step:06d}.pt"
            torch.save(
                {
                    "step": step,
                    "cfg": cfg.to_dict(),
                    "gen": gen.state_dict(),
                    "mpd": mpd.state_dict(),
                    "mrd": mrd.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "sched_g": sched_g.state_dict(),
                    "sched_d": sched_d.state_dict(),
                },
                ck_path,
            )
            # Also save lightweight generator-only weights
            torch.save({"step": step, "cfg": cfg.to_dict(), "gen": gen.state_dict()}, out_dir / "latest_gen.pt")

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_dev(gen, args.data_dir, device, out_wav_dir=out_dir / f"eval_step{step:06d}")
            ev_rec = {"step": step, "eval": ev}
            print("EVAL:", json.dumps(ev_rec), flush=True)
            with open(out_dir / "eval_log.jsonl", "a", encoding="utf-8") as ef:
                ef.write(json.dumps(ev_rec) + "\n")


if __name__ == "__main__":
    main()
