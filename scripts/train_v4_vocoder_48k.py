#!/usr/bin/env python3
"""Stage 1: Train XSR v4.0.0 4-Component LivingVoice 48 kHz Vocoder (`NSF_VOCOS_48K_V4`).

Combines:
  - `NSF_VOCOS_48K_V4` (4.49M params FP32: K=88 LF-glottal phase HNS, deeper learned per-band AP slope,
    glottal-synced 96-ERB noise, unclamped H_h up to 24.5x, silence-gated T, stationary learned
    96-band room-tone floor, & sparse post-iSTFT time-domain plosive bursts — 0 extra FFTs!)
  - `LivingVoiceVocoderLossV4` (`LVL-v4` Pillars P1-P3 + AnchorGradientBalancer + DualAscentPhysicsConstraints)
  - 6-scale auditory MultiScaleMelLoss warmup anchor (guarantees rapid crisp convergence from step 0!)
  - `TriDiscriminatorV4` (48 kHz MPD {3..31} + Complex STFT-D + Sub-Band CQT-D + 8-24 kHz HF Complex STFT-D)
  - `FrozenWavLMCritic` (differentiable 48k -> 16k WavLM multi-layer feature matching)
  - EMA weights (decay=0.999) + periodic dev copy-synthesis (`L1`) HSI-v4 forensic telemetry!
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.audio_profile import V2_48K
from xsr.living_voice_loss_v4 import LivingVoiceVocoderLossV4, TriDiscriminatorV4
from xsr.models.vocos import VOCOS_PRESETS, MultiScaleMelLoss, XsrVocos
from xsr.super_authentic_loss import FrozenWavLMCritic, hinge_disc_loss, hinge_gen_fm_loss


class JennyVocoderDatasetV4(Dataset):
    """Random 1.28 s (128 frames @ 100 Hz = 62,880 samples @ 48 kHz) exact centered-grid crops."""

    def __init__(
        self,
        manifest_path: str,
        cache_dir: Path,
        wh: dict,
        crop_frames: int = 128,
        hop: int = 480,
        win: int = 1920,
        preload_ram: bool = True,
    ):
        self.cache_dir = cache_dir
        self.wh_lf0_mean = float(wh["log_f0_mean"])
        self.wh_lf0_std = max(float(wh["log_f0_std"]), 0.05)
        self.wh_le_mean = float(wh["log_e_mean"])
        self.wh_le_std = max(float(wh["log_e_std"]), 0.25)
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
                fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
                with np.load(fp) as z:
                    lf0_z = ((z["log_f0_hz"].astype(np.float32) - self.wh_lf0_mean) / self.wh_lf0_std).astype(np.float16)
                    le_z = ((z["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std).astype(np.float16)
                    self.feat_cache.append({
                        "mel": z["mel"].astype(np.float16),
                        "f0_hz": z["f0_hz"].astype(np.float32),
                        "log_f0_z": lf0_z,
                        "vuv": z["vuv"].astype(np.float16),
                        "log_e_z": le_z,
                        "ap_4band": z["ap_4band"].astype(np.float16),
                    })
            print(f"[Stage1-v4] Preloaded {len(self.feat_cache)} Jenny .npz features into RAM in {time.time()-t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        wp = str(self.cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
        if self.feat_cache is not None:
            z = self.feat_cache[idx]
            mel = z["mel"].astype(np.float32)
            f0_hz = z["f0_hz"]
            log_f0_z = z["log_f0_z"].astype(np.float32)
            vuv = z["vuv"].astype(np.float32)
            log_e_z = z["log_e_z"].astype(np.float32)
            ap_4band = z["ap_4band"].astype(np.float32)
        else:
            fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
            with np.load(fp) as z:
                mel = z["mel"].astype(np.float32)
                f0_hz = z["f0_hz"].astype(np.float32)
                log_f0_z = (z["log_f0_hz"].astype(np.float32) - self.wh_lf0_mean) / self.wh_lf0_std
                vuv = z["vuv"].astype(np.float32)
                log_e_z = (z["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std
                ap_4band = z["ap_4band"].astype(np.float32)

        T = mel.shape[0]
        cf = self.crop_frames
        f0_start = random.randint(0, max(0, T - cf))
        f0_end = f0_start + cf
        s0 = f0_start * self.hop
        n_samp = (cf - 1) * self.hop + self.win
        wav, _ = sf.read(wp, start=s0, frames=n_samp, dtype="float32", always_2d=False)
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
def dump_dev_copy_synth(
    voc: XsrVocos, dev_manifest: str, cache_dir: Path, wh: dict, out_dir: Path, device: torch.device, max_utts: int = 16
) -> dict[str, float]:
    was_training = voc.training
    voc.eval()
    lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
    le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(dev_manifest, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rows = rows[:max_utts]
    m_errs = []
    hsi_r, hsi_crest, hsi_grid, hsi_rise = [], [], [], []
    try:
        from xsr.hsi_v4 import analyze_utterance_v4
        has_hsi = True
    except Exception:
        has_hsi = False

    for r in rows:
        fp = str(cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
        wp = str(cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
        with np.load(fp) as z:
            mel = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
            f0_hz = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
            vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
            lf0_z = (z["log_f0_hz"].astype(np.float32) - lf0_m) / lf0_s
            le_z = (z["log_e_raw"].astype(np.float32) - le_m) / le_s
            pros = torch.from_numpy(
                np.stack([lf0_z, z["vuv"].astype(np.float32), le_z], axis=-1)
            ).unsqueeze(0).to(device)
            ap = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)
        wav = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv, seed=0x5853_5234)[0].float().cpu().numpy()
        wav = np.clip(wav, -0.99, 0.99)
        sf.write(str(out_dir / f"{r['uid']}.wav"), wav, 48_000, subtype="PCM_16")
        gt, _ = sf.read(wp, dtype="float32")
        m_len = min(len(gt), len(wav))
        m_errs.append(float(np.mean(np.abs(gt[:m_len] - wav[:m_len]))))
        if has_hsi and len(hsi_r) < 6:
            hm = analyze_utterance_v4(wav, 48_000)
            if math.isfinite(hm["glottal_phase_r"]):
                hsi_r.append(hm["glottal_phase_r"])
            if math.isfinite(hm["voiced_crest"]):
                hsi_crest.append(hm["voiced_crest"])
            hsi_grid.append(hm["pause_grid_coh_480_db"])
            if math.isfinite(hm["plosive_rise_ms_med"]):
                hsi_rise.append(hm["plosive_rise_ms_med"])
    if was_training:
        voc.train()
    return {
        "dev_wav_l1": float(np.mean(m_errs)),
        "dev_gci_r": float(np.median(hsi_r)) if hsi_r else float("nan"),
        "dev_crest": float(np.median(hsi_crest)) if hsi_crest else float("nan"),
        "dev_grid480_db": float(np.median(hsi_grid)) if hsi_grid else float("nan"),
        "dev_plosive_ms": float(np.median(hsi_rise)) if hsi_rise else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default="NSF_VOCOS_48K_V4")
    ap.add_argument("--steps", type=int, default=65_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--disc-start", type=int, default=4_000)
    ap.add_argument("--wavlm-start", type=int, default=8_000)
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--warmstart-ckpt", default="", help="Surgical v3->v4 warm-start init checkpoint (weights only)")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.5, help="LR multiplier on pretrained vocoder backbone")
    ap.add_argument("--warmup-new-steps", type=int, default=1_000, help="Steps to warm up new v4 heads with 0.1x backbone LR")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=20260401)
    ap.add_argument("--no-preload", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        amp_dtype = torch.bfloat16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        amp_dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        amp_dtype = torch.float32

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    cfg = VOCOS_PRESETS[args.preset]
    voc = XsrVocos(cfg).to(device)
    use_diff_lr = bool(args.warmstart_ckpt)
    if args.warmstart_ckpt and os.path.exists(args.warmstart_ckpt) and not args.resume:
        wck = torch.load(args.warmstart_ckpt, map_location="cpu", weights_only=False)
        wsd = wck.get("ema", wck.get("model", wck))
        miss, unexp = voc.load_state_dict(wsd, strict=False)
        print(f"[Stage1-v4] Warm-started from {args.warmstart_ckpt} (missing={len(miss)}, unexp={len(unexp)})", flush=True)
    voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    voc_ema = copy.deepcopy(voc).eval()
    for p in voc_ema.parameters():
        p.requires_grad_(False)

    disc = TriDiscriminatorV4(sr=cfg.sample_rate).to(device)
    lvl4_loss = LivingVoiceVocoderLossV4(sr=cfg.sample_rate, hop=cfg.hop_samples, win=cfg.win_samples).to(device)
    ms_mel_anchor = MultiScaleMelLoss(V2_48K).to(device)

    wavlm: FrozenWavLMCritic | None = None
    if not args.no_wavlm:
        try:
            wavlm = FrozenWavLMCritic(model_name=args.wavlm_model).to(device)
            print(f"[Stage1-v4] Loaded FrozenWavLMCritic ({args.wavlm_model})", flush=True)
        except Exception as exc:
            print(f"[Stage1-v4] WARNING: WavLM unavailable ({exc}); continuing with LVL-v4 + TriDiscV4", flush=True)

    if use_diff_lr:
        new_prefixes = ("head.", "burst_head.", "glottal_mod_head.", "room_floor_log", "ap_alpha_raw")
        bb_params = [p for n, p in voc.named_parameters() if p.requires_grad and not n.startswith(new_prefixes)]
        new_params = [p for n, p in voc.named_parameters() if p.requires_grad and n.startswith(new_prefixes)]
        opt_g = torch.optim.AdamW(
            [{"params": bb_params, "lr": args.lr}, {"params": new_params, "lr": args.lr}],
            betas=(0.8, 0.99), weight_decay=1e-4,
        )
        print(f"[Stage1-v4] 2-group diff-LR: backbone={len(bb_params)} tensors ({args.backbone_lr_mult}x), "
              f"v4-heads={len(new_params)} tensors (1.5x for {args.warmup_new_steps} steps)", flush=True)
    else:
        opt_g = torch.optim.AdamW(voc.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.8, betas=(0.8, 0.99), weight_decay=1e-4)

    def _lr_mult(step: int) -> float:
        warm = 1000
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, (step - warm) / max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_mult_bb(step: int) -> float:
        base = _lr_mult(step)
        if step < args.warmup_new_steps:
            return base * 0.10
        return base * float(args.backbone_lr_mult)

    def _lr_mult_new(step: int) -> float:
        base = _lr_mult(step)
        if step < args.warmup_new_steps:
            return base * 1.50
        return base

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, [_lr_mult_bb, _lr_mult_new] if use_diff_lr else _lr_mult)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_mult)

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["model"], strict=False)
        if "ema" in ck:
            voc_ema.load_state_dict(ck["ema"], strict=False)
        if "disc" in ck:
            disc.load_state_dict(ck["disc"], strict=False)
        if "opt_g" in ck:
            opt_g.load_state_dict(ck["opt_g"])
        if "opt_d" in ck:
            opt_d.load_state_dict(ck["opt_d"])
        if "sched_g" in ck:
            sched_g.load_state_dict(ck["sched_g"])
        if "sched_d" in ck:
            sched_d.load_state_dict(ck["sched_d"])
        if "lvl4_lambdas" in ck:
            lvl4_loss.physics.lambdas.update(ck["lvl4_lambdas"])
        if "lvl4_ema_norms" in ck:
            lvl4_loss.balancer.ema_norms.update(ck["lvl4_ema_norms"])
        start_step = int(ck.get("step", 0))
        print(f"[Stage1-v4] Resumed from {args.resume} at step {start_step}", flush=True)

    wh = cmvn["prosody_whitening"]
    ds = JennyVocoderDatasetV4(
        str(cache_dir / "manifest_train.jsonl"),
        cache_dir=cache_dir,
        wh=wh,
        crop_frames=args.crop_frames,
        hop=cfg.hop_samples,
        win=cfg.win_samples,
        preload_ram=not args.no_preload,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )

    print(
        f"[Stage1-v4] Training {args.preset} ({voc.num_params():,} params) on {len(ds)} Jenny utts | "
        f"device={device} bs={args.batch_size} steps={args.steps} lr={args.lr}",
        flush=True,
    )

    step = start_step
    t0 = time.time()
    log_f = open(out_dir / "train_vocoder_v4.jsonl", "a", encoding="utf-8")

    while step < args.steps:
        for batch in dl:
            if step >= args.steps:
                break
            wav_gt = batch["wav"].to(device, non_blocking=True)
            mel = batch["mel"].to(device, non_blocking=True)
            pros = batch["pros"].to(device, non_blocking=True)
            ap = batch["ap"].to(device, non_blocking=True)
            f0_hz = batch["f0_hz"].to(device, non_blocking=True)
            vuv = batch["vuv"].to(device, non_blocking=True)

            use_disc = step >= args.disc_start
            use_wavlm = (wavlm is not None) and (step >= args.wavlm_start)

            # 1. Generator forward
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                wav_syn, l_bal = voc(mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv)
            S = min(wav_gt.shape[-1], wav_syn.shape[-1])
            wav_gt_s = wav_gt[:, :S]
            wav_syn_s = wav_syn[:, :S]

            # 2. Discriminator update
            d_loss_val = 0.0
            if use_disc:
                opt_d.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    yr, yf, _, _ = disc(wav_gt_s, wav_syn_s.detach())
                    loss_d = hinge_disc_loss(yr, yf)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()
                sched_d.step()
                d_loss_val = float(loss_d.item())

            # 3. Generator update under LivingVoiceVocoderLossV4 + MultiScaleMel + TriDiscV4 + WavLM
            opt_g.zero_grad(set_to_none=True)
            l_lvl4, logs = lvl4_loss(
                wav_gt_s,
                wav_syn_s,
                f0_hz,
                vuv,
                v4_aux=voc._last_v3_aux,
                anchor=voc._last_anchor,
                update_dual=(step >= 1000),
            )
            # Multi-scale auditory mel anchor (45.0 matches v3's 4.28-UTMOS perceptual clarity anchor!)
            mel_w = 45.0
            l_mel = ms_mel_anchor(wav_syn_s.float(), wav_gt_s.float())
            loss_g = l_lvl4 + mel_w * l_mel + 0.05 * l_bal

            # Sparse burst regularization: encourage burst gate sparsity (~3-8% of frames!)
            if voc._last_v3_aux is not None and "burst_gate" in voc._last_v3_aux:
                bg = voc._last_v3_aux["burst_gate"]
                l_b_sparse = F.relu(bg.mean() - 0.08) * 4.0 + bg.mean() * 0.2
                loss_g = loss_g + l_b_sparse

            g_adv_val = g_fm_val = wavlm_val = 0.0
            if use_disc:
                disc_ramp = min(1.0, (step - args.disc_start) / 3000.0)
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    _, yf_g, fm_r, fm_f = disc(wav_gt_s, wav_syn_s, no_grad_real=True)
                    l_adv, l_fm = hinge_gen_fm_loss(yf_g, fm_r, fm_f)
                loss_g = loss_g + disc_ramp * (1.5 * l_adv + 3.0 * l_fm)
                g_adv_val = float(l_adv.item())
                g_fm_val = float(l_fm.item())

            if use_wavlm and (step % 2 == 0):
                w_ramp = min(1.0, (step - args.wavlm_start) / 3000.0)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    l_wlm = wavlm.feature_matching_loss(wav_gt_s.float(), wav_syn_s.float())
                loss_g = loss_g + w_ramp * 10.0 * l_wlm.float()
                wavlm_val = float(l_wlm.item())

            loss_g.backward()
            if use_disc:
                for p in disc.parameters():
                    p.requires_grad_(True)
            torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
            opt_g.step()
            sched_g.step()

            # EMA update
            with torch.no_grad():
                ema_d = 0.995 if step < 2000 else 0.999
                for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                    pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)

            step += 1
            if step % 100 == 0 or step == 1:
                dt = time.time() - t0
                sps = max(1, step - start_step) / max(dt, 1e-3)
                rec = {
                    "step": step,
                    "loss_g": round(float(loss_g.item()), 4),
                    "l_mel": round(float(l_mel.item()), 4),
                    "p1_erb": round(logs.get("p1_erb_loud", 0.0), 4),
                    "p2_gci_r": round(logs.get("p2_gci_r", 0.0), 4),
                    "val_r": round(logs.get("val_gci_r", 0.0), 3),
                    "p3_hnr": round(logs.get("p3_subband_hnr", 0.0), 4),
                    "p3_hfsync": round(logs.get("p3_hf_sync", 0.0), 4),
                    "p3_preecho": round(logs.get("p3_preecho", 0.0), 4),
                    "d_loss": round(d_loss_val, 4),
                    "g_adv": round(g_adv_val, 4),
                    "wlm": round(wavlm_val, 4),
                    "sps": round(sps, 2),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"[S1-v4 {step:6d}/{args.steps}] G={rec['loss_g']:.2f} mel={rec['l_mel']:.3f} "
                    f"erb={rec['p1_erb']:.3f} R={rec['val_r']:.3f} hnr={rec['p3_hnr']:.2f} "
                    f"hfs={rec['p3_hfsync']:.3f} pre={rec['p3_preecho']:.3f} "
                    f"D={d_loss_val:.3f} adv={g_adv_val:.2f} wlm={wavlm_val:.3f} | {sps:.2f} it/s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                ev = dump_dev_copy_synth(voc_ema, str(cache_dir / "manifest_dev.jsonl"), cache_dir, wh, out_dir / f"dev_step{step}", device)
                print(
                    f"  >>> [DEV L1 step {step}] wav_l1={ev['dev_wav_l1']:.4f} | GCI_R={ev['dev_gci_r']:.3f} | "
                    f"crest={ev['dev_crest']:.2f} | grid480={ev['dev_grid480_db']:.2f} dB | plosive={ev['dev_plosive_ms']:.2f} ms",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.steps:
                ck = {
                    "step": step,
                    "preset": args.preset,
                    "cfg": cfg.to_dict(),
                    "model": voc.state_dict(),
                    "ema": voc_ema.state_dict(),
                    "disc": disc.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "sched_g": sched_g.state_dict(),
                    "sched_d": sched_d.state_dict(),
                    "lvl4_lambdas": dict(lvl4_loss.physics.lambdas),
                    "lvl4_ema_norms": dict(lvl4_loss.balancer.ema_norms),
                }
                torch.save(ck, out_dir / "vocos_v4_latest.pt")
                if step % (args.save_every * 2) == 0 or step == args.steps:
                    torch.save(ck, out_dir / f"vocos_v4_step{step}.pt")
                print(f"  [Saved] {out_dir / 'vocos_v4_latest.pt'} (step {step})", flush=True)

    log_f.close()
    print(f"[Stage1-v4] COMPLETE ({args.steps} steps in {(time.time()-t0)/3600:.2f} h)!", flush=True)


if __name__ == "__main__":
    main()
