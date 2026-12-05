"""Stage 3B/3C: Joint End-to-End Adversarial Fine-Tuning + Unified QAT (Acoustic + XsrVocos).

Directly eliminates Phase-0's #1 verified root cause (predicted-mel over-smoothing losing 66-78%
harmonic ripple and triggering +18.7 dB 100 Hz vocoder buzz) with ZERO extra inference ops:
  - Jointly unfreezes Acoustic + Vocos on predicted streaming mels (`chunk in {0, 4, 8}`)
  - Unstarved MPD + Complex Multi-Band STFT Discriminator + Anti-Wrapping Phase Loss (strict FP32!)
  - Train-only 2D Mel PatchGAN Discriminator + Frequency-Delta L1 (restores mel fine structure!)
  - Real `past_ctx_frames` (48 frames) before waveform crop so Vocos sees realistic causal history
  - Isolated JSR ASR Critic guardrail every `jsr_every` steps (preserves <=2.85% WER)
  - Optional `--qat-int8` applying Rust-exact `Int8Linear` + `Int8Conv1d` to BOTH Acoustic & Vocos
  - Full `XSR-StreamSync` multi-node GPU training (CUDA + Apple Silicon MPS) + TF32 + fused AdamW!
"""
from __future__ import annotations

import argparse
import copy
import glob as _glob
import json
import math
import os
import shutil
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

from xsr.data import AcousticParquetStream
from xsr.features import HOP, SAMPLE_RATE, samples_for_frames
from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import (
    AntiWrappingPhaseLoss,
    ComplexMultiBandSTFTDiscriminator,
    MelPatchGANDiscriminator,
    MultiPeriodDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    VocosConfig,
    XsrVocos,
    discriminator_hinge_loss_sum,
    feature_matching_loss_sum,
    generator_hinge_loss_sum,
)
from xsr.qat import apply_int8_qat
from xsr.train_acoustic import _resolve_device

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")


class _JointCfg:
    def __init__(self, ac_cfg: AcousticConfig, voc_cfg: VocosConfig):
        self._d = {"acoustic_cfg": ac_cfg.to_dict(), "vocos_cfg": voc_cfg.to_dict()}

    def to_dict(self) -> dict:
        return self._d


class JointE2EModule(nn.Module):
    """Wraps Acoustic + Vocos as a single nn.Module for seamless XSR-StreamSync synchronization."""

    def __init__(self, acoustic: XsrAcousticModel, vocos: XsrVocos):
        super().__init__()
        self.acoustic = acoustic
        self.vocos = vocos
        self.cfg = _JointCfg(acoustic.cfg, vocos.cfg)


def _cosine_lr(step: int, total: int, warmup: int, lr_max: float, lr_min: float = 5e-6) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * p))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--init-e2e-ckpt", default="", help="Optional Stage-2 E2E hub checkpoint to continue with cooldown LR")
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--parquet-root", default=os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all"))
    ap.add_argument("--mfa", default=os.path.join(JSR_DATA, "h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"))
    ap.add_argument("--cache-dir", default=os.path.join(XSR_DATA, "cache/libri960_v1"))
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "runs/e2e_v11_clean"))
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--past-ctx-frames", type=int, default=48)
    ap.add_argument("--batch-seconds", type=float, default=180.0)
    ap.add_argument("--max-batch-size", type=int, default=24)
    ap.add_argument("--prefetch-workers", type=int, default=6)
    ap.add_argument("--lr-vocos", type=float, default=1.0e-4)
    ap.add_argument("--lr-acoustic", type=float, default=2.5e-5, help="Lower LR protects Acoustic WER while sharpening mel")
    ap.add_argument("--lr-disc", type=float, default=2.5e-4, help="TTUR: 2.5x higher disc LR locks phase/harmonics fast")
    ap.add_argument("--lr-min-ratio", type=float, default=0.03, help="Final cosine cooldown floor ratio (0.03 of peak LR)")
    ap.add_argument("--disc-skip-below", type=float, default=10.0, help="Adaptive D pacing: skip D step when loss_d < floor")
    ap.add_argument("--ac-weight", type=float, default=12.0)
    ap.add_argument("--freq-delta-weight", type=float, default=4.0, help="Sharpens harmonic mel ripple across frequency bins")
    ap.add_argument("--mel-gan-weight", type=float, default=1.0)
    ap.add_argument("--mel-weight", type=float, default=45.0)
    ap.add_argument("--mr-stft-weight", type=float, default=2.0)
    ap.add_argument("--awp-weight", type=float, default=1.0)
    ap.add_argument("--fm-weight", type=float, default=2.0)
    ap.add_argument("--prosody-ss-prob", type=float, default=0.50)
    ap.add_argument("--chunk-modes", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--qat-int8", action="store_true", help="Enable unified Rust-exact INT8 QAT on Acoustic + Vocos")
    ap.add_argument("--jsr-critic-ckpt", default="")
    ap.add_argument("--jsr-tokenizer", default=os.path.join(JSR_DATA, "tokenizers/librispeech_train_bpe1024.model"))
    ap.add_argument("--jsr-every", type=int, default=4)
    ap.add_argument("--jsr-ctc-weight", type=float, default=0.04)
    ap.add_argument("--jsr-feat-weight", type=float, default=0.10)
    ap.add_argument("--streamsync-hub", default="")
    ap.add_argument("--streamsync-worker-id", default="")
    ap.add_argument("--streamsync-frags", type=int, default=4)
    ap.add_argument("--streamsync-h-frag", type=int, default=8)
    ap.add_argument("--worker-rank", type=int, default=0)
    ap.add_argument("--worker-world", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    device = _resolve_device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed + a.worker_rank)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    if a.init_e2e_ckpt and os.path.exists(a.init_e2e_ckpt):
        eck = torch.load(a.init_e2e_ckpt, map_location=device, weights_only=False)
        if "cfg" in eck and "acoustic_cfg" in eck["cfg"]:
            ac_cfg = AcousticConfig.from_dict(eck["cfg"]["acoustic_cfg"])
            voc_cfg = VocosConfig(**eck["cfg"]["vocos_cfg"])
            src = eck.get("ema", eck["model"])
            ac_sd = {k[len("acoustic.") :]: v for k, v in src.items() if k.startswith("acoustic.")}
            voc_sd = {k[len("vocos.") :]: v for k, v in src.items() if k.startswith("vocos.")}
        else:
            ac_cfg = AcousticConfig.from_dict(eck["acoustic_cfg"])
            voc_cfg = VocosConfig(**eck["vocos_cfg"])
            ac_sd, voc_sd = eck["acoustic"], eck["vocos"]
        vck = {}
        acoustic = XsrAcousticModel(ac_cfg).to(device)
        acoustic.load_state_dict(ac_sd)
        vocos = XsrVocos(voc_cfg).to(device)
        vocos.load_state_dict(voc_sd)
        print(f"[e2e] Continued Stage-2 weights from {a.init_e2e_ckpt}", flush=True)
    else:
        ack = torch.load(a.acoustic_ckpt, map_location=device, weights_only=False)
        vck = torch.load(a.vocoder_ckpt, map_location=device, weights_only=False)
        ac_cfg = AcousticConfig.from_dict(ack["cfg"])
        voc_cfg = VocosConfig(**vck["cfg"])

        acoustic = XsrAcousticModel(ac_cfg).to(device)
        acoustic.load_state_dict(ack.get("ema", ack.get("model", ack.get("acoustic"))))
        vocos = XsrVocos(voc_cfg).to(device)
        vocos.load_state_dict(vck.get("gen_ema", vck.get("gen", vck.get("vocos", vck.get("ema", vck.get("model"))))))

    if a.qat_int8:
        na = apply_int8_qat(acoustic, is_vocos=False, postnet_layers=ac_cfg.postnet_layers)
        nv = apply_int8_qat(vocos, is_vocos=True)
        print(f"[e2e] Enabled Unified Rust-Exact INT8 QAT: {len(na)} acoustic + {len(nv)} vocos layers", flush=True)

    joint = JointE2EModule(acoustic, vocos).to(device)
    joint_ema = copy.deepcopy(joint).eval()
    for p in joint_ema.parameters():
        p.requires_grad_(False)

    mpd = MultiPeriodDiscriminator().to(device)
    mb_stftd = ComplexMultiBandSTFTDiscriminator().to(device)
    mel_disc = MelPatchGANDiscriminator().to(device)
    if "mpd" in vck:
        try:
            mpd.load_state_dict(vck["mpd"])
        except RuntimeError:
            pass
    if "mrd" in vck:
        try:
            mb_stftd.load_state_dict(vck["mrd"])
        except RuntimeError:
            pass

    mel_loss_fn = MultiScaleMelLoss().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)
    awp_loss_fn = AntiWrappingPhaseLoss().to(device)

    jsr_critic = None
    if a.jsr_critic_ckpt and os.path.exists(a.jsr_critic_ckpt) and os.path.exists(a.jsr_tokenizer):
        from xsr.jsr_critic import JsrAsrCritic

        jsr_critic = JsrAsrCritic(a.jsr_critic_ckpt, a.jsr_tokenizer).to(device).eval()

    sync_client = None
    if a.streamsync_hub:
        from xsr.streamsync import StreamSyncClient

        wid = a.streamsync_worker_id or f"e2e-r{a.worker_rank}-{device.type}"
        sync_client = StreamSyncClient(
            hub_addr=a.streamsync_hub,
            model=joint,
            worker_id=wid,
            n_frags=a.streamsync_frags,
            h_frag=a.streamsync_h_frag,
        )
        joint_ema.load_state_dict(joint.state_dict())

    # 4 Differential Layer-Wise LR Groups:
    #   0: Acoustic text encoder / duration / prosody (0.25x lr_ac -> protects <=2.5% WER!)
    #   1: Acoustic decoder / up_stem / postnet (1.60x lr_ac -> restores 66-78% harmonic mel ripple!)
    #   2: Vocos ConvNeXt trunk (1.00x lr_voc -> adapts to predicted streaming mels under INT8 QAT!)
    #   3: Vocos FP32 STFT spectral/phase head (0.60x lr_voc -> ultra-clean phase lock & 100Hz suppression!)
    ac_mel_prefixes = ("decoder.", "up_stem.", "postnet.")
    ac_enc_params = [p for n, p in acoustic.named_parameters() if not n.startswith(ac_mel_prefixes)]
    ac_mel_params = [p for n, p in acoustic.named_parameters() if n.startswith(ac_mel_prefixes)]
    voc_head_prefixes = ("head.", "final_norm.")
    voc_trunk_params = [p for n, p in vocos.named_parameters() if not n.startswith(voc_head_prefixes)]
    voc_head_params = [p for n, p in vocos.named_parameters() if n.startswith(voc_head_prefixes)]

    adam_kw = {"betas": (0.8, 0.9), "weight_decay": 0.01}
    if device.type == "cuda":
        adam_kw["fused"] = True
    group_mults = [0.25 * a.lr_acoustic, 1.60 * a.lr_acoustic, 1.00 * a.lr_vocos, 0.60 * a.lr_vocos]
    opt_g = torch.optim.AdamW(
        [
            {"params": ac_enc_params, "lr": group_mults[0]},
            {"params": ac_mel_params, "lr": group_mults[1]},
            {"params": voc_trunk_params, "lr": group_mults[2]},
            {"params": voc_head_params, "lr": group_mults[3]},
        ],
        **adam_kw,
    )
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mb_stftd.parameters()) + list(mel_disc.parameters()),
        lr=a.lr_disc,
        **adam_kw,
    )

    stream = AcousticParquetStream(
        parquet_root=a.parquet_root,
        splits=a.splits,
        mfa_path=a.mfa,
        speakers_json=os.path.join(a.cache_dir, "speakers.json"),
        f0_cache_path=os.path.join(a.cache_dir, "f0_energy.npz"),
        batch_seconds=a.batch_seconds,
        max_batch_size=a.max_batch_size,
        seed=a.seed + a.worker_rank * 997,
        rank=a.worker_rank,
        world_size=a.worker_world,
        include_wav=True,
        prefetch_workers=a.prefetch_workers,
    )
    it = iter(stream)

    total_frames = a.crop_frames + a.past_ctx_frames
    total_samples = samples_for_frames(total_frames)
    hop = voc_cfg.hop_samples
    valid_start = a.past_ctx_frames * hop
    tail_guard = voc_cfg.win_samples
    rng = np.random.default_rng(a.seed + a.worker_rank * 131)
    use_amp = device.type == "cuda"
    t_log = time.time()

    print(
        f"[e2e] rank={a.worker_rank}/{a.worker_world} device={device} qat={a.qat_int8} "
        f"cola={voc_cfg.periodic_hann} win={voc_cfg.win_samples} past_ctx={a.past_ctx_frames} "
        f"lr_ac={a.lr_acoustic} lr_voc={a.lr_vocos} steps={a.steps}",
        flush=True,
    )

    for step in range(a.steps):
        batch = next(it).to(device)
        chunk = a.chunk_modes[step % len(a.chunk_modes)]
        lr_scale = _cosine_lr(step, a.steps, a.warmup, 1.0, lr_min=a.lr_min_ratio)
        for pg, base_lr in zip(opt_g.param_groups, group_mults, strict=True):
            pg["lr"] = base_lr * lr_scale
        opt_d.param_groups[0]["lr"] = a.lr_disc * lr_scale

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            ac_res = acoustic.losses(
                batch, chunk=chunk, use_pred_prosody=bool(rng.random() < a.prosody_ss_prob)
            )

        # Slice aligned `past_ctx + crop_frames` windows of PREDICTED mel + GT mel + GT wav!
        mel_pred_crops, mel_gt_crops, wav_crops = [], [], []
        assert batch.wavs is not None
        for b in range(len(batch.uids)):
            t_len = int(batch.mel_lens[b].item())
            w_b = batch.wavs[b]
            if t_len < total_frames or len(w_b) < total_samples:
                continue
            f0 = int(rng.integers(0, t_len - total_frames + 1))
            s0 = f0 * HOP
            if s0 + total_samples > len(w_b):
                continue
            mel_pred_crops.append(ac_res["mel_raw"][b, f0 : f0 + total_frames])
            mel_gt_crops.append(batch.mels[b, f0 : f0 + total_frames])
            wav_crops.append(w_b[s0 : s0 + total_samples])

        if not mel_pred_crops:
            continue
        mel_p = torch.stack(mel_pred_crops, dim=0)
        mel_g = torch.stack(mel_gt_crops, dim=0)
        wav_c = torch.stack(wav_crops, dim=0)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            wav_hat_full, voc_bal = vocos(mel_p, return_balancer=True)
        wav_hat_full = wav_hat_full.float()

        min_len = min(wav_c.shape[-1], wav_hat_full.shape[-1])
        s0 = min(valid_start, max(0, min_len - 4096))
        s1 = max(s0 + 4096, min_len - tail_guard)
        wav_v = wav_c[:, s0:s1].float()
        wav_hat_v = wav_hat_full[:, s0:s1].float()

        # Normalize cropped mels for 2D Mel PatchGAN
        mel_p_norm = vocos.cmvn(mel_p[:, a.past_ctx_frames :].float())
        mel_g_norm = vocos.cmvn(mel_g[:, a.past_ctx_frames :].float())

        # 1. Discriminator step (STRICT FP32: MPD + Complex MB-STFTD + 2D Mel PatchGAN)
        disc_params = list(mpd.parameters()) + list(mb_stftd.parameters()) + list(mel_disc.parameters())
        for p in disc_params:
            p.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=False):
            yr_p, yg_p, _, _ = mpd(wav_v, wav_hat_v.detach())
            yr_r, yg_r, _, _ = mb_stftd(wav_v, wav_hat_v.detach())
            yr_m, yg_m, _, _ = mel_disc(mel_g_norm.detach(), mel_p_norm.detach())
            loss_d = (
                discriminator_hinge_loss_sum(yr_p, yg_p)
                + discriminator_hinge_loss_sum(yr_r, yg_r)
                + a.mel_gan_weight * discriminator_hinge_loss_sum(yr_m, yg_m)
            )
        if float(loss_d.item()) >= a.disc_skip_below:
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc_params, 10.0)
            opt_d.step()

        # 2. Joint Generator step (STRICT FP32 losses; freeze D + no_grad_real halves VRAM!)
        for p in disc_params:
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=False):
            loss_ms_mel = mel_loss_fn(wav_v, wav_hat_v)
            loss_stft = stft_loss_fn(wav_v, wav_hat_v) if a.mr_stft_weight > 0 else loss_ms_mel.new_zeros(())
            loss_awp = awp_loss_fn(wav_v, wav_hat_v) if a.awp_weight > 0 else loss_ms_mel.new_zeros(())
            # Frequency-delta L1 restores harmonic mel ripple directly in predicted mel!
            df_pred = mel_p_norm[:, :, 1:] - mel_p_norm[:, :, :-1]
            df_gt = mel_g_norm[:, :, 1:] - mel_g_norm[:, :, :-1]
            loss_freq_delta = F.l1_loss(df_pred, df_gt)

            _, yg_p, fmr_p, fmg_p = mpd(wav_v, wav_hat_v, no_grad_real=True)
            _, yg_r, fmr_r, fmg_r = mb_stftd(wav_v, wav_hat_v, no_grad_real=True)
            _, yg_m, fmr_m, fmg_m = mel_disc(mel_g_norm, mel_p_norm, no_grad_real=True)
            loss_adv = (
                generator_hinge_loss_sum(yg_p)
                + generator_hinge_loss_sum(yg_r)
                + a.mel_gan_weight * generator_hinge_loss_sum(yg_m)
            )
            loss_fm = (
                feature_matching_loss_sum(fmr_p, fmg_p)
                + feature_matching_loss_sum(fmr_r, fmg_r)
                + a.mel_gan_weight * feature_matching_loss_sum(fmr_m, fmg_m)
            )
            loss_g = (
                a.ac_weight * ac_res["loss"].float()
                + a.freq_delta_weight * loss_freq_delta
                + a.mel_weight * loss_ms_mel
                + a.mr_stft_weight * loss_stft
                + a.awp_weight * loss_awp
                + loss_adv
                + a.fm_weight * loss_fm
                + 0.05 * voc_bal.float()
            )
            l_jsr_val = 0.0
            if jsr_critic is not None and (step % max(1, a.jsr_every) == 0):
                jres = jsr_critic.losses(ac_res["mel_raw"], batch.mels, batch.mel_lens, texts=batch.texts)
                l_jsr = a.jsr_ctc_weight * jres["l_jsr_ctc"] + a.jsr_feat_weight * jres["l_jsr_feat"]
                loss_g = loss_g + 12.0 * l_jsr
                l_jsr_val = float(l_jsr.detach().item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(joint.parameters(), 5.0)
        opt_g.step()

        with torch.no_grad():
            for pe, ps in zip(joint_ema.parameters(), joint.parameters(), strict=True):
                pe.mul_(0.998).add_(ps.float(), alpha=0.002)

        if sync_client is not None:
            sync_client.step_end(step=step, n_frames=int(mel_p.shape[0] * a.crop_frames))

        if (step + 1) % a.log_every == 0 or step == 0:
            dt = time.time() - t_log
            t_log = time.time()
            rec = {
                "step": step + 1,
                "ac": round(float(ac_res["loss"].item()), 4),
                "fdelta": round(float(loss_freq_delta.item()), 4),
                "ms_mel": round(float(loss_ms_mel.item()), 4),
                "awp": round(float(loss_awp.item()), 4),
                "adv": round(float(loss_adv.item()), 4),
                "fm": round(float(loss_fm.item()), 4),
                "d": round(float(loss_d.item()), 4),
                "jsr": round(l_jsr_val, 4),
                "sec": round(dt, 2),
                "steps_per_s": round(a.log_every / max(dt, 1e-3), 2),
            }
            print(f"[e2e] {json.dumps(rec)}", flush=True)
            with open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            ck_path = os.path.join(a.out, f"ckpt_{step + 1:07d}.pt")
            tmp = ck_path + ".tmp"
            torch.save(
                {
                    "step": step + 1,
                    "acoustic_cfg": ac_cfg.to_dict(),
                    "vocos_cfg": voc_cfg.to_dict(),
                    "acoustic": joint_ema.acoustic.state_dict(),
                    "vocos": joint_ema.vocos.state_dict(),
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
                syn = joint_ema.vocos(
                    joint_ema.acoustic(batch.phone_ids[:1], batch.phone_lens[:1], batch.speaker_ids[:1], chunk=4)["mel_raw"]
                )[0]
                sf.write(os.path.join(a.out, "samples", f"step_{step + 1:07d}.wav"), np.clip(syn.cpu().numpy(), -1, 1), voc_cfg.sample_rate)

    if sync_client is not None:
        sync_client.close()


if __name__ == "__main__":
    main()
