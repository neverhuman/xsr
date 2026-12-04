"""Stage 1: Causal 100 Hz `XsrVocos` GAN pretraining on LibriSpeech 16 kHz -> JSR Log-Mel.

Supports single-GPU RTX 3090 and `torchrun` multi-GPU DDP. Writes checkpoints and sample WAVs
strictly under `--out` (default: `/mnt/xbabe3-external/xsr/runs/vocos_s_libri460`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from xsr.data import VocoderParquetStream
from xsr.features import SAMPLE_RATE
from xsr.models.vocos import (
    VOCOS_PRESETS,
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    XsrVocos,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")


def _resolve_device(req: str) -> torch.device:
    if req == "cuda":
        return torch.device("cuda")
    if req == "mps":
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _init_ddp(req_device: str = "auto") -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        return rank, world, dev
    return 0, 1, _resolve_device(req_device)


def _cosine_lr(step: int, total: int, warmup: int, lr_max: float, lr_min: float = 1e-6) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * p))


@torch.no_grad()
def _ema_update(ema: torch.nn.Module, src: torch.nn.Module, decay: float) -> None:
    for pe, ps in zip(ema.parameters(), src.parameters(), strict=True):
        pe.mul_(decay).add_(ps.float(), alpha=1.0 - decay)
    for be, bs in zip(ema.buffers(), src.buffers(), strict=True):
        be.copy_(bs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="VOCOS_S", choices=list(VOCOS_PRESETS))
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--parquet-root", default=os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all"))
    ap.add_argument("--cmvn", default=os.path.join(XSR_DATA, "cache/libri460_v1/global_cmvn.npz"))
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "runs/vocos_s_libri460"))
    ap.add_argument("--steps", type=int, default=250_000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--mel-weight", type=float, default=45.0)
    ap.add_argument("--mr-stft-weight", type=float, default=15.0)
    ap.add_argument("--fm-weight", type=float, default=2.0)
    ap.add_argument("--bal-weight", type=float, default=0.10)
    ap.add_argument("--adv-start", type=int, default=2000, help="pure mel warmup steps before GAN")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--keep-last", type=int, default=3, help="rolling checkpoint cap to prevent disk overrun")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    a = ap.parse_args()

    rank, world, device = _init_ddp(a.device)
    torch.manual_seed(a.seed + rank)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    cfg = VOCOS_PRESETS[a.preset]
    gen = XsrVocos(cfg).to(device)
    if os.path.exists(a.cmvn):
        z = np.load(a.cmvn)
        gen.set_cmvn(torch.from_numpy(z["mean"]), torch.from_numpy(z["istd"]))
    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    mel_loss_fn = MultiScaleMelLoss().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)

    gen_ema = copy.deepcopy(gen).eval()
    for p in gen_ema.parameters():
        p.requires_grad_(False)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=a.lr, betas=(0.8, 0.9), weight_decay=0.01)
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()),
        lr=a.lr,
        betas=(0.8, 0.9),
        weight_decay=0.01,
    )

    step0 = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"])
        gen_ema.load_state_dict(ck.get("gen_ema", ck["gen"]))
        mpd.load_state_dict(ck["mpd"])
        mrd.load_state_dict(ck["mrd"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        step0 = int(ck["step"])

    if world > 1:
        gen_m = DDP(gen, device_ids=[device.index] if device.type == "cuda" else None)
        mpd_m = DDP(mpd, device_ids=[device.index] if device.type == "cuda" else None)
        mrd_m = DDP(mrd, device_ids=[device.index] if device.type == "cuda" else None)
    else:
        gen_m, mpd_m, mrd_m = gen, mpd, mrd

    stream = VocoderParquetStream(
        parquet_root=a.parquet_root,
        splits=a.splits,
        crop_frames=a.crop_frames,
        batch_size=a.batch_size,
        seed=a.seed,
        rank=rank,
        world_size=world,
        max_shards=a.max_shards,
    )
    it = iter(stream)

    if rank == 0:
        print(
            f"[train_vocoder] preset={a.preset} params={gen.num_params()/1e6:.2f}M "
            f"world={world} device={device} step0={step0} target={a.steps}",
            flush=True,
        )

    use_amp = device.type == "cuda"
    t_log = time.time()
    metrics_path = os.path.join(a.out, "metrics.jsonl")

    for step in range(step0, a.steps):
        wav, mel = next(it)
        wav = wav.to(device, non_blocking=True)
        mel = mel.to(device, non_blocking=True)
        lr = _cosine_lr(step, a.steps, a.warmup, a.lr)
        for pg in opt_g.param_groups:
            pg["lr"] = lr
        for pg in opt_d.param_groups:
            pg["lr"] = lr

        use_gan = step >= a.adv_start

        # 1. Generator forward
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            wav_hat, bal = gen_m(mel, return_balancer=True)
        wav_hat = wav_hat.float()

        # 2. Discriminator update
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                yr_p, yg_p, _, _ = mpd_m(wav, wav_hat.detach())
                yr_r, yg_r, _, _ = mrd_m(wav, wav_hat.detach())
                loss_d = discriminator_hinge_loss(yr_p, yg_p) + discriminator_hinge_loss(yr_r, yg_r)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 10.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # 3. Generator update
        opt_g.zero_grad(set_to_none=True)
        loss_mel = mel_loss_fn(wav, wav_hat)
        loss_stft = stft_loss_fn(wav, wav_hat) if a.mr_stft_weight > 0 else loss_mel.new_zeros(())
        loss_g = a.mel_weight * loss_mel + a.mr_stft_weight * loss_stft + a.bal_weight * bal.float()
        loss_adv_val, loss_fm_val = 0.0, 0.0
        if use_gan:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, yg_p, fmr_p, fmg_p = mpd_m(wav, wav_hat)
                _, yg_r, fmr_r, fmg_r = mrd_m(wav, wav_hat)
            loss_adv = generator_hinge_loss(yg_p) + generator_hinge_loss(yg_r)
            loss_fm = feature_matching_loss(fmr_p, fmg_p) + feature_matching_loss(fmr_r, fmg_r)
            loss_g = loss_g + loss_adv + a.fm_weight * loss_fm
            loss_adv_val = float(loss_adv.item())
            loss_fm_val = float(loss_fm.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        _ema_update(gen_ema, gen, decay=min(0.999, (step + 1) / (step + 10.0)))

        if rank == 0 and ((step + 1) % a.log_every == 0 or step == step0):
            dt = time.time() - t_log
            t_log = time.time()
            rec = {
                "step": step + 1,
                "lr": round(lr, 7),
                "loss_mel": round(float(loss_mel.item()), 4),
                "loss_stft": round(float(loss_stft.item()), 4),
                "loss_adv": round(loss_adv_val, 4),
                "loss_fm": round(loss_fm_val, 4),
                "loss_d": round(loss_d_val, 4),
                "bal": round(float(bal.item()), 4),
                "sec": round(dt, 2),
            }
            print(f"[vocos] {json.dumps(rec)}", flush=True)
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if rank == 0 and ((step + 1) % a.save_every == 0 or step + 1 == a.steps):
            ck_path = os.path.join(a.out, f"ckpt_{step + 1:07d}.pt")
            tmp = ck_path + ".tmp"
            torch.save(
                {
                    "step": step + 1,
                    "preset": a.preset,
                    "cfg": cfg.to_dict(),
                    "gen": gen.state_dict(),
                    "gen_ema": gen_ema.state_dict(),
                    "mpd": mpd.state_dict(),
                    "mrd": mrd.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, ck_path)
            latest = os.path.join(a.out, "latest.pt")
            with open(os.path.join(a.out, "latest.txt"), "w", encoding="utf-8") as fh:
                fh.write(os.path.basename(ck_path) + "\n")
            try:
                if os.path.islink(latest) or os.path.exists(latest):
                    os.remove(latest)
                os.symlink(os.path.basename(ck_path), latest)
            except OSError:
                import shutil

                shutil.copy2(ck_path, latest)
            if a.keep_last > 0:
                import glob as _glob

                old = sorted(_glob.glob(os.path.join(a.out, "ckpt_*.pt")))
                for p_old in old[: max(0, len(old) - a.keep_last)]:
                    try:
                        os.remove(p_old)
                    except OSError:
                        pass
            with torch.no_grad():
                syn = gen_ema(mel[:1]).float().cpu().numpy()[0]
                ref = wav[0].float().cpu().numpy()
                sf.write(os.path.join(a.out, "samples", f"step_{step + 1:07d}_syn.wav"), np.clip(syn, -1, 1), SAMPLE_RATE)
                sf.write(os.path.join(a.out, "samples", f"step_{step + 1:07d}_ref.wav"), np.clip(ref, -1, 1), SAMPLE_RATE)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
