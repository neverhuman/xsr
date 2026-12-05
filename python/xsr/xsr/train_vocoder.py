"""Stage 1: Causal `XsrVocos` GAN Training (v1.1 Exact-COLA & v2.0 24 kHz Ready).

Key audio quality & maximum-throughput upgrades over v1.0.0:
  - Strict FP32 head, phase, iSTFT, discriminators, and losses (kills bf16 phase quantization!)
  - Unstarved GAN + Feature Matching losses (fixes 24x loss starvation in v1.0.0)
  - Complex Multi-Band Multi-Scale STFT Discriminator (MB-STFTD) + MPD [2,3,5,7,11]
  - Anti-Wrapping Phase Loss (IP + GD + IF) + Multi-Scale Mel + Multi-Resolution STFT
  - 56-frame real past crop context + valid-interior loss masking (matches 52-frame causal RF!)
  - Multi-worker async FLAC/Parquet prefetch + TF32 + fused CUDA AdamW + XSR-StreamSync multi-node!
"""
from __future__ import annotations

import argparse
import copy
import glob as _glob
import json
import math
from pathlib import Path
import os
import shutil
import time

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from xsr.data import VocoderParquetStream
from xsr.models.vocos import (
    VOCOS_PRESETS,
    AntiWrappingPhaseLoss,
    ComplexMultiBandSTFTDiscriminator,
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    XsrVocos,
    discriminator_hinge_loss_sum,
    feature_matching_loss_sum,
    generator_hinge_loss_sum,
)
from xsr.qat import apply_int8_qat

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


def _cosine_lr(step: int, total: int, warmup: int, lr_max: float, lr_min: float = 1e-5) -> float:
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
    ap.add_argument("--preset", default="VOCOS_M_LA2_COLA", choices=list(VOCOS_PRESETS))
    ap.add_argument("--uid-list", help="One selected training utterance ID per line")
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--parquet-root", default=os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all"))
    ap.add_argument("--cmvn", default=os.path.join(XSR_DATA, "cache/libri460_v1/global_cmvn.npz"))
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "runs/vocos_m_la2_cola_v11"))
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--past-ctx-frames", type=int, default=56, help="Real past context frames before loss crop")
    ap.add_argument("--prefetch-workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--mel-weight", type=float, default=45.0)
    ap.add_argument("--mr-stft-weight", type=float, default=2.0)
    ap.add_argument("--awp-weight", type=float, default=1.0, help="Anti-Wrapping Phase loss weight")
    ap.add_argument("--fm-weight", type=float, default=2.0)
    ap.add_argument("--bal-weight", type=float, default=0.05)
    ap.add_argument("--adv-start", type=int, default=1000, help="pure mel+phase warmup steps before GAN")
    ap.add_argument("--legacy-mrd", action="store_true", help="Use legacy magnitude MRD instead of Complex MB-STFTD")
    ap.add_argument("--qat-int8", action="store_true", help="Enable Rust-exact Vocos INT8 QAT")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    ap.add_argument("--init-weights", default="", help="Warm-start generator weights from checkpoint")
    ap.add_argument("--resume", default="")
    ap.add_argument("--streamsync-hub", default="", help="Optional XSR-StreamSync host:port for multi-node GPU training")
    ap.add_argument("--streamsync-worker-id", default="")
    ap.add_argument("--streamsync-frags", type=int, default=4)
    ap.add_argument("--streamsync-h-frag", type=int, default=8)
    ap.add_argument("--worker-rank", type=int, default=0)
    ap.add_argument("--worker-world", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    a = ap.parse_args()

    rank, world, device = _init_ddp(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    eff_rank = a.worker_rank if world == 1 else rank
    eff_world = a.worker_world if world == 1 else world
    torch.manual_seed(a.seed + eff_rank)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    cfg = VOCOS_PRESETS[a.preset]
    gen = XsrVocos(cfg).to(device)
    if os.path.exists(a.cmvn):
        z = np.load(a.cmvn)
        if len(z["mean"]) == cfg.n_mels:
            gen.set_cmvn(torch.from_numpy(z["mean"]), torch.from_numpy(z["istd"]))

    if a.init_weights and os.path.exists(a.init_weights):
        ck0 = torch.load(a.init_weights, map_location=device, weights_only=False)
        src = ck0.get("gen_ema", ck0.get("gen", ck0.get("vocos", ck0.get("ema", ck0.get("model", ck0)))))
        cur = gen.state_dict()
        loaded = {k: v for k, v in src.items() if k in cur and cur[k].shape == v.shape}
        gen.load_state_dict(loaded, strict=False)
        if rank == 0:
            print(f"[train_vocoder] Warm-started {len(loaded)}/{len(cur)} tensors from {a.init_weights}", flush=True)

    if a.qat_int8:
        q_names = apply_int8_qat(gen, is_vocos=True)
        if rank == 0:
            print(f"[train_vocoder] Enabled Rust-exact INT8 QAT on {len(q_names)} Vocos layers", flush=True)

    mpd = MultiPeriodDiscriminator().to(device)
    mrd: torch.nn.Module = (
        MultiResolutionDiscriminator().to(device)
        if a.legacy_mrd
        else ComplexMultiBandSTFTDiscriminator().to(device)
    )
    mel_loss_fn = MultiScaleMelLoss(cfg.feature_profile).to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)
    awp_loss_fn = AntiWrappingPhaseLoss().to(device)

    gen_ema = copy.deepcopy(gen).eval()
    for p in gen_ema.parameters():
        p.requires_grad_(False)

    adam_kw = {"betas": (0.8, 0.9), "weight_decay": 0.01}
    if device.type == "cuda":
        adam_kw["fused"] = True
    opt_g = torch.optim.AdamW(gen.parameters(), lr=a.lr, **adam_kw)
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=a.lr, **adam_kw)

    step0 = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"])
        gen_ema.load_state_dict(ck.get("gen_ema", ck["gen"]))
        if "mpd" in ck:
            try:
                mpd.load_state_dict(ck["mpd"])
            except RuntimeError:
                pass
        if "mrd" in ck:
            try:
                mrd.load_state_dict(ck["mrd"])
            except RuntimeError:
                pass
        if "opt_g" in ck:
            try:
                opt_g.load_state_dict(ck["opt_g"])
            except Exception:
                pass
        if "opt_d" in ck:
            try:
                opt_d.load_state_dict(ck["opt_d"])
            except Exception:
                pass
        step0 = int(ck.get("step", 0))

    # Optional XSR-StreamSync multi-node generator synchronization (CUDA + Apple Silicon MPS!)
    sync_client = None
    if a.streamsync_hub:
        from xsr.streamsync import StreamSyncClient

        wid = a.streamsync_worker_id or f"vocos-r{eff_rank}-{device.type}"
        sync_client = StreamSyncClient(
            hub_addr=a.streamsync_hub,
            model=gen,
            worker_id=wid,
            n_frags=a.streamsync_frags,
            h_frag=a.streamsync_h_frag,
        )
        gen_ema.load_state_dict(gen.state_dict())

    if world > 1:
        gen_m = DDP(gen, device_ids=[device.index] if device.type == "cuda" else None)
        mpd_m = DDP(mpd, device_ids=[device.index] if device.type == "cuda" else None)
        mrd_m = DDP(mrd, device_ids=[device.index] if device.type == "cuda" else None)
    else:
        gen_m, mpd_m, mrd_m = gen, mpd, mrd

    if a.compile and device.type == "cuda" and not a.qat_int8:
        gen_m = torch.compile(gen_m)

    stream = VocoderParquetStream(
        parquet_root=a.parquet_root,
        splits=a.splits,
        crop_frames=a.crop_frames,
        past_ctx_frames=a.past_ctx_frames,
        batch_size=a.batch_size,
        seed=a.seed,
        rank=eff_rank,
        world_size=eff_world,
        max_shards=a.max_shards,
        prefetch_workers=a.prefetch_workers,
        sample_rate=cfg.sample_rate,
        n_fft=cfg.fft_size,
        win_length=cfg.feature_profile.analysis_window,
        hop_length=cfg.hop_samples,
        n_mels=cfg.n_mels,
        periodic_hann=cfg.feature_profile.periodic_hann,
        prosody_conditioning=cfg.prosody_conditioning,
        allowed_uids=set(Path(a.uid_list).read_text().splitlines()) if a.uid_list else None,
    )
    it = iter(stream)

    # Interior audio slice (excludes `past_ctx_frames` history + edge OLA ramp so losses see pure steady state!)
    hop = cfg.hop_samples
    valid_start = a.past_ctx_frames * hop
    tail_guard = cfg.win_samples

    if rank == 0:
        print(
            f"[train_vocoder] preset={a.preset} params={gen.num_params()/1e6:.2f}M "
            f"cola={cfg.periodic_hann} win={cfg.win_samples} hop={hop} past_ctx={a.past_ctx_frames} "
            f"disc={'legacy_mrd' if a.legacy_mrd else 'complex_mb_stftd'} "
            f"world={eff_world} rank={eff_rank} device={device} step0={step0} target={a.steps}",
            flush=True,
        )

    use_amp = device.type == "cuda"
    t_log = time.time()
    metrics_path = os.path.join(a.out, "metrics.jsonl")
    audio_frames_since_sync = 0

    for step in range(step0, a.steps):
        wav, mel, *conditioning = next(it)
        prosody = conditioning[0].to(device, non_blocking=True) if conditioning else None
        wav = wav.to(device, non_blocking=True)
        mel = mel.to(device, non_blocking=True)
        lr = _cosine_lr(step, a.steps, a.warmup, a.lr)
        for pg in opt_g.param_groups:
            pg["lr"] = lr
        for pg in opt_d.param_groups:
            pg["lr"] = lr

        use_gan = step >= a.adv_start

        # 1. Generator forward (ConvNeXt trunk in bf16; head + phase + iSTFT strictly FP32 inside XsrVocos!)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            wav_hat_full, bal = gen_m(mel, return_balancer=True, prosody=prosody)
        wav_hat_full = wav_hat_full.float()

        # Align lengths and slice strictly valid interior (past causal RF + non-edge steady state)
        min_len = min(wav.shape[-1], wav_hat_full.shape[-1])
        s0 = min(valid_start, max(0, min_len - 4096))
        s1 = max(s0 + 4096, min_len - tail_guard)
        wav_v = wav[:, s0:s1].float()
        wav_hat_v = wav_hat_full[:, s0:s1].float()

        # 2. Discriminator update (STRICT FP32 — no bf16 phase quantization!)
        loss_d_val = 0.0
        disc_params = list(mpd.parameters()) + list(mrd.parameters())
        if use_gan:
            for p in disc_params:
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=False):
                yr_p, yg_p, _, _ = mpd_m(wav_v, wav_hat_v.detach())
                yr_r, yg_r, _, _ = mrd_m(wav_v, wav_hat_v.detach())
                loss_d = discriminator_hinge_loss_sum(yr_p, yg_p) + discriminator_hinge_loss_sum(yr_r, yg_r)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc_params, 10.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # 3. Generator update (STRICT FP32 losses & unstarved GAN/FM; freeze D params + no_grad_real halves VRAM!)
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=False):
            loss_mel = mel_loss_fn(wav_v, wav_hat_v)
            loss_stft = stft_loss_fn(wav_v, wav_hat_v) if a.mr_stft_weight > 0 else loss_mel.new_zeros(())
            loss_awp = awp_loss_fn(wav_v, wav_hat_v) if a.awp_weight > 0 else loss_mel.new_zeros(())
            loss_g = (
                a.mel_weight * loss_mel
                + a.mr_stft_weight * loss_stft
                + a.awp_weight * loss_awp
                + a.bal_weight * bal.float()
            )
            loss_adv_val, loss_fm_val = 0.0, 0.0
            if use_gan:
                for p in disc_params:
                    p.requires_grad_(False)
                _, yg_p, fmr_p, fmg_p = mpd_m(wav_v, wav_hat_v, no_grad_real=True)
                _, yg_r, fmr_r, fmg_r = mrd_m(wav_v, wav_hat_v, no_grad_real=True)
                loss_adv = generator_hinge_loss_sum(yg_p) + generator_hinge_loss_sum(yg_r)
                loss_fm = feature_matching_loss_sum(fmr_p, fmg_p) + feature_matching_loss_sum(fmr_r, fmg_r)
                loss_g = loss_g + loss_adv + a.fm_weight * loss_fm
                loss_adv_val = float(loss_adv.item())
                loss_fm_val = float(loss_fm.item())

        loss_g.backward()
        if use_gan:
            for p in disc_params:
                p.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        _ema_update(gen_ema, gen, decay=min(0.999, (step + 1) / (step + 10.0)))

        audio_frames_since_sync += int(mel.shape[0] * a.crop_frames)
        if sync_client is not None:
            sync_client.step_end(step=step, n_frames=audio_frames_since_sync)
            audio_frames_since_sync = 0

        if rank == 0 and ((step + 1) % a.log_every == 0 or step == step0):
            dt = time.time() - t_log
            t_log = time.time()
            rec = {
                "step": step + 1,
                "lr": round(lr, 7),
                "loss_mel": round(float(loss_mel.item()), 4),
                "loss_stft": round(float(loss_stft.item()), 4),
                "loss_awp": round(float(loss_awp.item()), 4),
                "loss_adv": round(loss_adv_val, 4),
                "loss_fm": round(loss_fm_val, 4),
                "loss_d": round(loss_d_val, 4),
                "sec": round(dt, 2),
                "steps_per_s": round(a.log_every / max(dt, 1e-3), 2),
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
                shutil.copy2(ck_path, latest)
            if a.keep_last > 0:
                old = sorted(_glob.glob(os.path.join(a.out, "ckpt_*.pt")))
                for p_old in old[: max(0, len(old) - a.keep_last)]:
                    try:
                        os.remove(p_old)
                    except OSError:
                        pass
            with torch.no_grad():
                syn = gen_ema(mel[:1], prosody=prosody[:1] if prosody is not None else None).float().cpu().numpy()[0]
                ref = wav[0].float().cpu().numpy()
                sf.write(os.path.join(a.out, "samples", f"step_{step + 1:07d}_syn.wav"), np.clip(syn, -1, 1), cfg.sample_rate)
                sf.write(os.path.join(a.out, "samples", f"step_{step + 1:07d}_ref.wav"), np.clip(ref, -1, 1), cfg.sample_rate)

    if sync_client is not None:
        sync_client.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
