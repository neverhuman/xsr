"""Stage 3: Joint End-to-End Adversarial Fine-Tuning (Acoustic Model + XsrVocos + MPD/MRD).

Eliminates 1-pass mel over-smoothing without adding a single op at inference time by slicing
random aligned 1.28 s windows from predicted mel -> XsrVocos -> waveform and supervising jointly
with MPD/MRD adversarial loss, Multi-Scale Mel loss, Feature Matching loss, and acoustic L1/prosody.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import soundfile as sf
import torch

from xsr.data import AcousticParquetStream
from xsr.features import HOP, SAMPLE_RATE, samples_for_frames
from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import (
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    MultiScaleMelLoss,
    VocosConfig,
    XsrVocos,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", required=True)
    ap.add_argument("--vocoder-ckpt", required=True)
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--parquet-root", default=os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all"))
    ap.add_argument("--mfa", default=os.path.join(JSR_DATA, "h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"))
    ap.add_argument("--cache-dir", default=os.path.join(XSR_DATA, "cache/libri460_v1"))
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "runs/e2e_s_mr_libri460"))
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--chunk-modes", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jsr-critic-ckpt", default="")
    ap.add_argument("--jsr-tokenizer", default=os.path.join(JSR_DATA, "tokenizers/librispeech_train_bpe1024.model"))
    ap.add_argument("--jsr-ctc-weight", type=float, default=0.10)
    ap.add_argument("--jsr-feat-weight", type=float, default=0.25)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    ack = torch.load(a.acoustic_ckpt, map_location=device, weights_only=False)
    vck = torch.load(a.vocoder_ckpt, map_location=device, weights_only=False)
    ac_cfg = AcousticConfig.from_dict(ack["cfg"])
    voc_cfg = VocosConfig(**vck["cfg"])

    acoustic = XsrAcousticModel(ac_cfg).to(device)
    acoustic.load_state_dict(ack.get("ema", ack["model"]))
    vocos = XsrVocos(voc_cfg).to(device)
    vocos.load_state_dict(vck.get("gen_ema", vck["gen"]))

    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    if "mpd" in vck:
        mpd.load_state_dict(vck["mpd"])
    if "mrd" in vck:
        mrd.load_state_dict(vck["mrd"])
    mel_loss_fn = MultiScaleMelLoss().to(device)
    jsr_critic = None
    if a.jsr_critic_ckpt and os.path.exists(a.jsr_critic_ckpt) and os.path.exists(a.jsr_tokenizer):
        from xsr.jsr_critic import JsrAsrCritic

        jsr_critic = JsrAsrCritic(a.jsr_critic_ckpt, a.jsr_tokenizer).to(device).eval()

    ac_ema = copy.deepcopy(acoustic).eval()
    voc_ema = copy.deepcopy(vocos).eval()
    opt_g = torch.optim.AdamW(
        list(acoustic.parameters()) + list(vocos.parameters()), lr=a.lr, betas=(0.8, 0.9)
    )
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()), lr=a.lr, betas=(0.8, 0.9)
    )

    stream = AcousticParquetStream(
        parquet_root=a.parquet_root,
        splits=a.splits,
        mfa_path=a.mfa,
        speakers_json=os.path.join(a.cache_dir, "speakers.json"),
        f0_cache_path=os.path.join(a.cache_dir, "f0_energy.npz"),
        batch_seconds=90.0,
        max_batch_size=12,
        seed=a.seed,
        include_wav=True,
    )
    it = iter(stream)
    crop_samples = samples_for_frames(a.crop_frames)
    rng = np.random.default_rng(a.seed)
    use_amp = device.type == "cuda"
    t_log = time.time()

    for step in range(a.steps):
        batch = next(it).to(device)
        chunk = a.chunk_modes[step % len(a.chunk_modes)]

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            ac_res = acoustic.losses(batch, chunk=chunk)

        # Slice aligned random `crop_frames` windows for waveform adversarial refinement.
        mel_crops, wav_crops = [], []
        assert batch.wavs is not None
        for b in range(len(batch.uids)):
            t_len = int(batch.mel_lens[b].item())
            w_b = batch.wavs[b]
            if t_len < a.crop_frames or len(w_b) < crop_samples:
                continue
            f0 = int(rng.integers(0, t_len - a.crop_frames + 1))
            s0 = f0 * HOP
            if s0 + crop_samples > len(w_b):
                continue
            mel_crops.append(ac_res["mel_raw"][b, f0 : f0 + a.crop_frames])
            wav_crops.append(w_b[s0 : s0 + crop_samples])

        if not mel_crops:
            continue
        mel_c = torch.stack(mel_crops, dim=0)
        wav_c = torch.stack(wav_crops, dim=0)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            wav_hat, voc_bal = vocos(mel_c, return_balancer=True)
        wav_hat = wav_hat.float()

        # Discriminator step
        opt_d.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            yr_p, yg_p, _, _ = mpd(wav_c, wav_hat.detach())
            yr_r, yg_r, _, _ = mrd(wav_c, wav_hat.detach())
            loss_d = discriminator_hinge_loss(yr_p, yg_p) + discriminator_hinge_loss(yr_r, yg_r)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 10.0)
        opt_d.step()

        # Joint Generator step
        opt_g.zero_grad(set_to_none=True)
        loss_ms_mel = mel_loss_fn(wav_c, wav_hat)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, yg_p, fmr_p, fmg_p = mpd(wav_c, wav_hat)
            _, yg_r, fmr_r, fmg_r = mrd(wav_c, wav_hat)
        loss_adv = generator_hinge_loss(yg_p) + generator_hinge_loss(yg_r)
        loss_fm = feature_matching_loss(fmr_p, fmg_p) + feature_matching_loss(fmr_r, fmg_r)
        loss_g = 20.0 * ac_res["loss"] + 45.0 * loss_ms_mel + loss_adv + 2.0 * loss_fm + 0.05 * voc_bal.float()
        l_jsr_ctc_val = 0.0
        if jsr_critic is not None:
            jres = jsr_critic.losses(ac_res["mel_raw"], batch.mels, batch.mel_lens, texts=batch.texts)
            l_jsr_ctc_val = float(jres["l_jsr_ctc"].detach().item())
            loss_g = loss_g + 20.0 * (a.jsr_ctc_weight * jres["l_jsr_ctc"] + a.jsr_feat_weight * jres["l_jsr_feat"])
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(list(acoustic.parameters()) + list(vocos.parameters()), 5.0)
        opt_g.step()

        with torch.no_grad():
            for pe, ps in zip(ac_ema.parameters(), acoustic.parameters(), strict=True):
                pe.mul_(0.998).add_(ps.float(), alpha=0.002)
            for pe, ps in zip(voc_ema.parameters(), vocos.parameters(), strict=True):
                pe.mul_(0.998).add_(ps.float(), alpha=0.002)

        if (step + 1) % a.log_every == 0 or step == 0:
            rec = {
                "step": step + 1,
                "ac_loss": round(float(ac_res["loss"].item()), 4),
                "ms_mel": round(float(loss_ms_mel.item()), 4),
                "adv": round(float(loss_adv.item()), 4),
                "fm": round(float(loss_fm.item()), 4),
                "d": round(float(loss_d.item()), 4),
                "sec": round(time.time() - t_log, 2),
            }
            t_log = time.time()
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
                    "acoustic": ac_ema.state_dict(),
                    "vocos": voc_ema.state_dict(),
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
            with torch.no_grad():
                syn = voc_ema(ac_ema(batch.phone_ids[:1], batch.phone_lens[:1], batch.speaker_ids[:1], chunk=4)["mel_raw"])[0]
                sf.write(os.path.join(a.out, "samples", f"step_{step + 1:07d}.wav"), np.clip(syn.cpu().numpy(), -1, 1), SAMPLE_RATE)


if __name__ == "__main__":
    main()
