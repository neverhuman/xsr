#!/usr/bin/env python3
"""Train XSR v2.0.0 Single-Female 48 kHz Studio Acoustic Model + Joint E2E + Acoustic INT8 QAT.

Stages:
  Stage A (`--stage acoustic`):
    - Trains `XSR_S_MR_48K_STUDIO` (2-step Causal Rectified-Bridge `FlowMelRefiner`) OR
      `XSR_S_MR_48K_STUDIO_POST` (5-layer Adversarial `CausalPostNet`) on exact 10.0 ms MFA alignments.
    - Losses: Coarse Mel L1 + Refined Mel L1/L2 + Delta-Mel L1 + Rectified-Bridge Flow Velocity L1
      + High-Band Spectral Ripple Shortfall (`F4`) + Formant-Contrast Shortfall (`F6`)
      + Prosody Naturalness Loss (`F7`, F0 contour/variance + internal pauses)
      + MelPatchGAN Adversarial + Feature Matching Loss (ZERO inference cost!).
    - Scheduled sampling on predicted prosody (GT -> mixed -> predicted) to close `O -> P`.

  Stage B (`--stage e2e`):
    - Unfreezes Acoustic + `NSF-Vocos-48H` (FP32) jointly with differentiable STE durations,
      free-running predicted prosody + mel -> 48 kHz waveform!
    - Full MPD + Complex Multi-Band STFTD + 48 kHz Multi-Scale Mel + AWP + Sub-50 Hz Penalty
      + optional Acoustic INT8 QAT (`--qat`, keeping `NSF-Vocos-48H` strictly FP32!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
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
from xsr.holistic_speech_loss import HolisticHumanSpeechLoss
from xsr.human_speech_kpi import compute_hsi
from xsr.g2p import (
    EXCLAMATION_ID,
    PAD_ID,
    QUESTION_ID,
    SIL_ID,
)
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import (
    VOCOS_PRESETS,
    AntiWrappingPhaseLoss,
    ComplexMultiBandSTFTDiscriminator,
    MelPatchGANDiscriminator,
    MultiPeriodDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    SubSonicEnergyLoss,
    XsrVocos,
    discriminator_hinge_loss_sum,
    feature_matching_loss_sum,
    generator_hinge_loss_sum,
)
from xsr.naturalness_losses import (
    formant_contrast_shortfall,
    high_mel_ripple_shortfall,
    prosody_naturalness_loss,
    ripple_bin_start,
)


@dataclass
class StudioBatch:
    uids: list[str]
    phone_ids: torch.Tensor
    phone_lens: torch.Tensor
    speaker_ids: torch.Tensor
    durs_100: torch.Tensor
    mels: torch.Tensor
    mel_lens: torch.Tensor
    log_f0: torch.Tensor
    vuv: torch.Tensor
    log_e: torch.Tensor
    wavs: torch.Tensor | None = None
    wav_lens: torch.Tensor | None = None

    def to(self, device: torch.device) -> StudioBatch:
        return StudioBatch(
            uids=self.uids,
            phone_ids=self.phone_ids.to(device, non_blocking=True),
            phone_lens=self.phone_lens.to(device, non_blocking=True),
            speaker_ids=self.speaker_ids.to(device, non_blocking=True),
            durs_100=self.durs_100.to(device, non_blocking=True),
            mels=self.mels.to(device, non_blocking=True),
            mel_lens=self.mel_lens.to(device, non_blocking=True),
            log_f0=self.log_f0.to(device, non_blocking=True),
            vuv=self.vuv.to(device, non_blocking=True),
            log_e=self.log_e.to(device, non_blocking=True),
            wavs=self.wavs.to(device, non_blocking=True) if self.wavs is not None else None,
            wav_lens=self.wav_lens.to(device, non_blocking=True) if self.wav_lens is not None else None,
        )


def _inject_punctuation_tokens(
    phone_ids: list[int], durs: list[int], text: str
) -> tuple[list[int], list[int]]:
    """Map trailing/internal punctuation intent (`.`/`!`/`?`/`,`) onto aligned pause tokens."""
    t = text.strip().rstrip('"\')]} ')
    if not t:
        return phone_ids, durs
    end_ch = t[-1]
    if end_ch not in ("?", "!"):
        return phone_ids, durs
    target_tok = QUESTION_ID if end_ch == "?" else EXCLAMATION_ID
    # Replace trailing SIL_ID (or append a 1-frame intent token before EOS) so the encoder sees ? / !
    p = list(phone_ids)
    d = list(durs)
    if len(p) >= 2 and p[-1] == SIL_ID:
        p[-1] = target_tok
    else:
        p.append(target_tok)
        d.append(2)
    return p, d


class StudioAlignedDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        align_json: str,
        split: str = "train",
        load_wav: bool = False,
        max_frames: int = 1200,
    ):
        self.root = Path(data_dir)
        self.load_wav = load_wav
        with open(align_json, encoding="utf-8") as f:
            self.aligns: dict[str, dict] = json.load(f)
        self.rows: list[dict] = []
        with open(self.root / f"manifest_{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                uid = r["uid"]
                if uid in self.aligns and 16 <= r["n_frames"] <= max_frames:
                    a = self.aligns[uid]
                    if len(a["phone_ids"]) >= 3 and sum(a["durs_100"]) > 0:
                        self.rows.append(r)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        uid = r["uid"]
        a = self.aligns[uid]
        npz = np.load(self.root / r["feat"])
        mel = npz["mel"].astype(np.float32)
        log_f0 = npz["log_f0"].astype(np.float32)
        vuv = npz["vuv"].astype(np.float32)
        log_e = npz["log_e"].astype(np.float32)
        T = mel.shape[0]

        pids, durs = _inject_punctuation_tokens(a["phone_ids"], a["durs_100"], r["text"])
        # Reconcile total aligned frames to exact T (distribute tiny rounding residual on trailing silence)
        tot = sum(durs)
        if tot != T:
            diff = T - tot
            durs = list(durs)
            if diff > 0:
                durs[-1] += diff
            else:
                # Trim from largest silence or last tokens safely >= 1
                rem = -diff
                for j in range(len(durs) - 1, -1, -1):
                    take = min(rem, max(0, durs[j] - 1))
                    durs[j] -= take
                    rem -= take
                    if rem == 0:
                        break
                if rem > 0:
                    T = sum(durs)
                    mel, log_f0, vuv, log_e = mel[:T], log_f0[:T], vuv[:T], log_e[:T]

        item = {
            "uid": uid,
            "phone_ids": torch.tensor(pids, dtype=torch.long),
            "durs_100": torch.tensor(durs, dtype=torch.long),
            "mel": torch.from_numpy(mel),
            "log_f0": torch.from_numpy(log_f0),
            "vuv": torch.from_numpy(vuv),
            "log_e": torch.from_numpy(log_e),
        }
        if self.load_wav:
            wav, _ = sf.read(self.root / r["flac"], dtype="float32")
            n_samp = V2_48K.samples_for_frames(T)
            if len(wav) >= n_samp:
                wav = wav[:n_samp]
            else:
                wav = np.pad(wav, (0, n_samp - len(wav)))
            item["wav"] = torch.from_numpy(wav.copy())
        return item


def collate_studio(items: list[dict]) -> StudioBatch:
    B = len(items)
    max_u = max(x["phone_ids"].shape[0] for x in items)
    max_t = max(x["mel"].shape[0] for x in items)
    # Pad T to multiple of 4 for 4:1 sub-frame packing
    max_t = max(4, ((max_t + 3) // 4) * 4)
    n_mels = items[0]["mel"].shape[-1]

    phone_ids = torch.full((B, max_u), PAD_ID, dtype=torch.long)
    phone_lens = torch.zeros(B, dtype=torch.long)
    durs_100 = torch.zeros((B, max_u), dtype=torch.long)
    mels = torch.zeros((B, max_t, n_mels), dtype=torch.float32)
    mel_lens = torch.zeros(B, dtype=torch.long)
    log_f0 = torch.zeros((B, max_t), dtype=torch.float32)
    vuv = torch.zeros((B, max_t), dtype=torch.float32)
    log_e = torch.zeros((B, max_t), dtype=torch.float32)
    speaker_ids = torch.zeros(B, dtype=torch.long)

    has_wav = "wav" in items[0]
    wavs = None
    wav_lens = None
    if has_wav:
        max_w = max(x["wav"].shape[0] for x in items)
        wavs = torch.zeros((B, max_w), dtype=torch.float32)
        wav_lens = torch.zeros(B, dtype=torch.long)

    uids = []
    for i, x in enumerate(items):
        uids.append(x["uid"])
        u = x["phone_ids"].shape[0]
        t = x["mel"].shape[0]
        phone_ids[i, :u] = x["phone_ids"]
        phone_lens[i] = u
        durs_100[i, :u] = x["durs_100"]
        mels[i, :t] = x["mel"]
        mel_lens[i] = t
        log_f0[i, :t] = x["log_f0"]
        vuv[i, :t] = x["vuv"]
        log_e[i, :t] = x["log_e"]
        if has_wav and wavs is not None and wav_lens is not None:
            w = x["wav"].shape[0]
            wavs[i, :w] = x["wav"]
            wav_lens[i] = w

    return StudioBatch(
        uids=uids,
        phone_ids=phone_ids,
        phone_lens=phone_lens,
        speaker_ids=speaker_ids,
        durs_100=durs_100,
        mels=mels,
        mel_lens=mel_lens,
        log_f0=log_f0,
        vuv=vuv,
        log_e=log_e,
        wavs=wavs,
        wav_lens=wav_lens,
    )


def apply_fake_int8_qat_hooks(model: nn.Module) -> list:
    """Attach symmetric per-channel STE fake INT8 quantization to acoustic Linear layers (NOT Vocos!)."""
    hooks = []

    def _pre_hook(mod: nn.Linear, _inp):
        w = mod.weight
        if not w.requires_grad:
            return
        max_abs = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
        scale = max_abs / 127.0
        w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
        # Straight-through estimator via temporary data swap is avoided; use functional forward patch
        mod._orig_w = w
        mod.weight = nn.Parameter(w + (w_q - w).detach(), requires_grad=True)

    # Cleaner: patch nn.Linear.forward with STE weight quantizer on acoustic trunk only
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not name.startswith("phone_emb") and not name.startswith("spk_emb"):
            orig_fwd = mod.forward

            def _make_qat_fwd(m: nn.Linear, f):
                def _qat_fwd(x: torch.Tensor) -> torch.Tensor:
                    w = m.weight
                    scale = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
                    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
                    w_ste = w + (w_q - w).detach()
                    return F.linear(x, w_ste, m.bias)
                return _qat_fwd

            mod.forward = _make_qat_fwd(mod, orig_fwd)
            hooks.append((mod, orig_fwd))
    return hooks


@torch.no_grad()
def evaluate_e2e_dev(
    acoustic: XsrAcousticModel,
    vocoder: XsrVocos | None,
    dev_loader: DataLoader,
    device: torch.device,
    out_wav_dir: Path | None = None,
    max_utts: int = 12,
) -> dict[str, float]:
    acoustic.eval()
    if vocoder is not None:
        vocoder.eval()
    mel_l1s = []
    dur_l1s = []
    wav_metrics = []
    if out_wav_dir is not None:
        out_wav_dir.mkdir(parents=True, exist_ok=True)

    seen = 0
    for batch in dev_loader:
        b = batch.to(device)
        # 1. Teacher-forced duration validation (O -> Mel L1)
        out_tf = acoustic(
            b.phone_ids, b.phone_lens, b.speaker_ids,
            durs_100=b.durs_100, log_f0=b.log_f0, vuv=b.vuv, log_e=b.log_e,
            use_pred_prosody=True,
        )
        tgt_norm = acoustic.cmvn(b.mels.float())
        T = tgt_norm.shape[1]
        mask = (torch.arange(T, device=device)[None] < b.mel_lens[:, None]).float()
        l1 = ((out_tf["mel_post_norm"][:, :T].float() - tgt_norm).abs() * mask[..., None]).sum() / (
            mask.sum().clamp(min=1.0) * tgt_norm.shape[-1]
        )
        mel_l1s.append(float(l1.item()))

        U = b.phone_ids.shape[1]
        um = (torch.arange(U, device=device)[None] < b.phone_lens[:, None]).float()
        pred_d = torch.expm1(out_tf["log_dur_pred"].float().clamp(min=-2.0, max=5.0)).clamp(min=0.0)
        dl1 = ((pred_d - b.durs_100.float()).abs() * um).sum() / um.sum().clamp(min=1.0)
        dur_l1s.append(float(dl1.item()))

        # 2. Free-running end-to-end audio synthesis (P -> Vocoder)
        if vocoder is not None and seen < max_utts:
            out_fr = acoustic(b.phone_ids, b.phone_lens, b.speaker_ids)
            for i in range(b.phone_ids.shape[0]):
                if seen >= max_utts:
                    break
                t_i = int(out_fr["len_100"][i].item())
                if t_i < 20:
                    continue
                mel_i = out_fr["mel_raw"][i : i + 1, :t_i]
                pros_i = out_fr["vocoder_prosody"][i : i + 1, :t_i]
                wav_i = vocoder(mel_i, already_normalized=False, prosody=pros_i).squeeze(0).cpu().numpy()
                wav_metrics.append(analyze_wav(wav_i, V2_48K.sample_rate))
                if out_wav_dir is not None:
                    sf.write(
                        out_wav_dir / f"{b.uids[i]}.wav",
                        np.clip(wav_i, -1.0, 1.0),
                        V2_48K.sample_rate,
                        subtype="PCM_16",
                    )
                seen += 1

    res = {
        "val_mel_l1": round(float(np.mean(mel_l1s)), 4),
        "val_dur_l1_frames": round(float(np.mean(dur_l1s)), 3),
    }
    if wav_metrics:
        ag = aggregate(wav_metrics)
        hsi_ev = compute_hsi(ag)
        res["val_hsl_p1_p6"] = hsi_ev["hsl_acoustic_p1_p6"]
        res["val_hsi_p1_p6"] = hsi_ev["hsi_acoustic_p1_p6"]
        for k in (
            "periodicity_0_1k", "periodicity_1_2k", "periodicity_2_3k", "periodicity_3_4k",
            "hir_db_1_2k", "hir_db_2_3k", "hir_db_3_4k",
            "h1_a3_db", "h1_h2_db", "formant_contrast_db", "hf_4_8k_env_sync",
            "jitter_local_pct", "shimmer_local_db", "delta_mel_rms",
            "plosive_rise_ms_med", "hop_max_100hz_db", "sub30_dbfs", "f0_iqr_st",
        ):
            if k in ag:
                res[k] = ag[k]
    acoustic.train()
    if vocoder is not None:
        vocoder.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["acoustic", "e2e"], default="acoustic")
    ap.add_argument("--preset", default="XSR_S_MR_48K_STUDIO")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocoder-ckpt", type=str, default=None)
    ap.add_argument("--acoustic-ckpt", type=str, default=None)
    ap.add_argument("--steps", type=int, default=35_000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-voc", type=float, default=5e-5)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--gan-start", type=int, default=3_000)
    ap.add_argument("--eval-every", type=int, default=2_500)
    ap.add_argument("--save-every", type=int, default=2_500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--qat", action="store_true", help="Enable fake INT8 QAT on acoustic backbone only")
    ap.add_argument("--holistic-loss", action="store_true", help="Enable differentiable HolisticHumanSpeechLoss in E2E")
    ap.add_argument("--holistic-weight", type=float, default=1.0, help="Global scale on HolisticHumanSpeechLoss")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using compute device: {device}", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.data_dir) / "cmvn_48k.json", encoding="utf-8") as f:
        cmvn = json.load(f)

    ac_cfg = ACOUSTIC_PRESETS[args.preset]
    acoustic = XsrAcousticModel(ac_cfg).to(device)
    acoustic.set_cmvn(torch.tensor(cmvn["mean"]), torch.tensor(cmvn["istd"]))
    if args.acoustic_ckpt and Path(args.acoustic_ckpt).exists():
        ck = torch.load(args.acoustic_ckpt, map_location=device, weights_only=False)
        sd = ck["acoustic"] if "acoustic" in ck else ck
        acoustic.load_state_dict(sd, strict=True)
        print(f"Loaded acoustic init from {args.acoustic_ckpt}", flush=True)

    if args.qat:
        q_hooks = apply_fake_int8_qat_hooks(acoustic)
        print(f"Enabled STE INT8 QAT on {len(q_hooks)} acoustic Linear layers (Vocos stays pure FP32!)", flush=True)

    vocoder: XsrVocos | None = None
    if args.vocoder_ckpt and Path(args.vocoder_ckpt).exists():
        from xsr.models.vocos import VocosConfig
        vck = torch.load(args.vocoder_ckpt, map_location=device, weights_only=False)
        v_cfg_d = vck.get("vocos_cfg", vck.get("cfg"))
        v_cfg = VocosConfig(**v_cfg_d) if v_cfg_d is not None else VOCOS_PRESETS["NSF_VOCOS_48K_FAST"]
        vocoder = XsrVocos(v_cfg).to(device)
        vocoder.load_state_dict(vck.get("vocos", vck.get("gen", vck)), strict=True)
        print(f"Loaded FP32 NSF-Vocos-48H (d={v_cfg.d_model}) from {args.vocoder_ckpt}", flush=True)

    print(f"Stage={args.stage} | Acoustic ({args.preset}) params: {acoustic.num_params():,}", flush=True)

    train_ds = StudioAlignedDataset(
        args.data_dir, args.align_json, split="train", load_wav=(args.stage == "e2e")
    )
    dev_ds = StudioAlignedDataset(
        args.data_dir, args.align_json, split="dev", load_wav=False
    )
    print(f"Aligned train={len(train_ds)} utts, dev={len(dev_ds)} utts", flush=True)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=pin_mem, drop_last=True,
        collate_fn=collate_studio, persistent_workers=args.workers > 0,
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=8, shuffle=False, num_workers=2, collate_fn=collate_studio,
    )

    mel_disc = MelPatchGANDiscriminator().to(device)
    rip_start = ripple_bin_start(V2_48K)

    if args.stage == "acoustic":
        opt_g = torch.optim.AdamW(acoustic.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
        opt_d = torch.optim.AdamW(mel_disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=1e-5)

        step = 0
        t0 = time.time()
        data_iter = iter(train_loader)
        while step < args.steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            b = batch.to(device)
            # Scheduled sampling on predicted prosody: 0% -> 50% after 30% steps
            ss_prob = 0.0 if step < int(0.3 * args.steps) else 0.5
            use_pred_pros = random.random() < ss_prob
            use_gan = step >= args.gan_start
            # Chunk schedule variation matching streaming inference
            chunk = random.choice([4, 8, 16])

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss_dict = acoustic.losses(
                    b, chunk=chunk, balancer_weight=0.05,
                    use_pred_prosody=use_pred_pros, voiced_f0_only=True,
                    naturalness_weight=0.35,
                )
                out = loss_dict["out"]
                tgt_norm = acoustic.cmvn(b.mels.float())
                T = tgt_norm.shape[1]
                mel_mask = (torch.arange(T, device=device)[None] < b.mel_lens[:, None]).float()
                voiced_m = mel_mask * b.vuv[:, :T].float()
                m_pre = out["mel_pre_norm"][:, :T].float()
                m_post = out["mel_post_norm"][:, :T].float()

                # Rectified-Bridge Flow Velocity Matching Loss (when FlowMelRefiner active)
                l_flow_val = 0.0
                l_flow = m_post.new_zeros(())
                if acoustic.flow_refiner is not None:
                    t_rand = torch.rand((b.mels.shape[0], 1, 1), device=device)
                    m_t = (1.0 - t_rand) * m_pre.detach() + t_rand * tgt_norm
                    v_tgt = tgt_norm - m_pre.detach()
                    cond_h = acoustic.flow_refiner.cond_proj(out["h_up"][:, :T])
                    v_pred = acoustic.flow_refiner.predict_velocity(m_t, t_rand, cond_h).float()
                    l_flow = ((v_pred - v_tgt).abs() * mel_mask[..., None]).sum() / (
                        mel_mask.sum().clamp(min=1.0) * tgt_norm.shape[-1]
                    )
                    l_flow_val = float(l_flow.item())

                # High-band harmonic ripple & vocal-tract formant contrast sharpness losses (F4 + F6)
                l_rip = high_mel_ripple_shortfall(m_post, tgt_norm, voiced_m, rip_start)
                l_fc = formant_contrast_shortfall(m_post, tgt_norm, voiced_m, bin_lo=8, bin_hi=78)

                loss_g = loss_dict["loss"] + 1.0 * l_flow + 2.5 * l_rip + 1.5 * l_fc

            # MelPatchGAN Discriminator step
            l_d_val, l_adv_val, l_fm_val = 0.0, 0.0, 0.0
            if use_gan and T >= 32:
                opt_d.zero_grad(set_to_none=True)
                m_r = tgt_norm * mel_mask[..., None]
                m_f = m_post.detach() * mel_mask[..., None]
                r_o, g_o, _, _ = mel_disc(m_r, m_f)
                loss_d = discriminator_hinge_loss_sum(r_o, g_o)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(mel_disc.parameters(), 5.0)
                opt_d.step()
                sched_d.step()
                l_d_val = float(loss_d.item())

                _, g_o2, fmr, fmg = mel_disc(m_r, m_post * mel_mask[..., None], no_grad_real=True)
                l_adv = generator_hinge_loss_sum(g_o2)
                l_fm = feature_matching_loss_sum(fmr, fmg)
                loss_g = loss_g + 0.25 * l_adv + 1.0 * l_fm
                l_adv_val = float(l_adv.item())
                l_fm_val = float(l_fm.item())

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(acoustic.parameters(), 2.0)
            opt_g.step()
            sched_g.step()

            step += 1
            if step % 100 == 0 or step == 1:
                sps = step / max(time.time() - t0, 1e-3)
                rec = {
                    "step": step, "sps": round(sps, 2),
                    "l_tot": round(float(loss_g.item()), 4),
                    "l1_post": round(float(loss_dict["l1_post"].item()), 4),
                    "l_dur": round(float(loss_dict["l_dur"].item()), 4),
                    "l_f0": round(float(loss_dict["l_f0"].item()), 4),
                    "l_flow": round(l_flow_val, 4),
                    "l_rip": round(float(l_rip.item()), 4),
                    "l_fc": round(float(l_fc.item()), 4),
                    "l_adv": round(l_adv_val, 4),
                    "l_d": round(l_d_val, 4),
                }
                print(json.dumps(rec), flush=True)
                with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")

            if step % args.save_every == 0 or step == args.steps:
                torch.save(
                    {"step": step, "cfg": ac_cfg.to_dict(), "acoustic": acoustic.state_dict()},
                    out_dir / f"acoustic_step{step:06d}.pt",
                )
                torch.save(
                    {"step": step, "cfg": ac_cfg.to_dict(), "acoustic": acoustic.state_dict()},
                    out_dir / "latest_acoustic.pt",
                )

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_e2e_dev(
                    acoustic, vocoder, dev_loader, device,
                    out_wav_dir=out_dir / f"eval_step{step:06d}",
                )
                print("EVAL:", json.dumps({"step": step, "eval": ev}), flush=True)
                with open(out_dir / "eval_log.jsonl", "a", encoding="utf-8") as ef:
                    ef.write(json.dumps({"step": step, "eval": ev}) + "\n")

    else:
        # Stage B: Joint End-to-End Fine-Tuning (Acoustic + FP32 NSF-Vocos-48H + optional Acoustic QAT)
        assert vocoder is not None, "--vocoder-ckpt required for --stage e2e"
        mpd = MultiPeriodDiscriminator(periods=(2, 3, 5, 7, 11, 13)).to(device)
        mrd = ComplexMultiBandSTFTDiscriminator(
            specs=((256, 64, 256), (512, 128, 512), (1024, 256, 1024), (2048, 512, 2048), (4096, 1024, 4096)),
            band_fracs=((0.0, 0.20), (0.20, 0.50), (0.50, 1.0)),
        ).to(device)
        mel_loss_fn = MultiScaleMelLoss(V2_48K).to(device)
        stft_loss_fn = MultiResolutionSTFTLoss(
            scales=((256, 64, 256), (512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))
        ).to(device)
        awp_loss_fn = AntiWrappingPhaseLoss(scales=((1024, 240, 960), (2048, 480, 1920))).to(device)
        sub_loss_fn = SubSonicEnergyLoss(sample_rate=48_000, cutoff_hz=50.0, n_fft=4096).to(device)
        holistic_loss_fn = HolisticHumanSpeechLoss(sr=48_000, hop_samples=V2_48K.hop_samples).to(device) if args.holistic_loss else None
        if holistic_loss_fn is not None:
            print(f"Enabled Differentiable HolisticHumanSpeechLoss (weight={args.holistic_weight})", flush=True)

        opt_g = torch.optim.AdamW(
            [
                {"params": acoustic.parameters(), "lr": args.lr},
                {"params": vocoder.parameters(), "lr": args.lr_voc},
            ],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        opt_d = torch.optim.AdamW(
            list(mpd.parameters()) + list(mrd.parameters()),
            lr=args.lr_d,
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=5e-6)

        crop_f = 64  # 640 ms aligned waveform crop for GPU VRAM efficiency at 48 kHz!
        hop = V2_48K.hop_samples
        win = V2_48K.analysis_window
        crop_s = win + (crop_f - 1) * hop

        step = 0
        t0 = time.time()
        data_iter = iter(train_loader)
        while step < args.steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            b = batch.to(device)
            assert b.wavs is not None
            chunk = random.choice([4, 8, 16])

            # Progressive predicted-prosody ratio (50% -> 100%)
            use_pred_pros = random.random() < (0.5 + 0.5 * (step / max(args.steps, 1)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss_dict = acoustic.losses(
                    b, chunk=chunk, balancer_weight=0.05,
                    use_pred_prosody=use_pred_pros, voiced_f0_only=True,
                    naturalness_weight=0.35,
                )
                out = loss_dict["out"]
                # Crop random 64-frame segment per utterance for exact aligned 48 kHz waveform synthesis
                B = b.mels.shape[0]
                mel_crops, pros_crops, wav_crops, f0_crops, vuv_crops = [], [], [], [], []
                for i in range(B):
                    ti = int(b.mel_lens[i].item())
                    if ti <= crop_f:
                        s0 = 0
                        e0 = ti
                        m_c = F.pad(out["mel_raw"][i, :e0], (0, 0, 0, crop_f - e0))
                        p_c = F.pad(out["vocoder_prosody"][i, :e0], (0, 0, 0, crop_f - e0))
                        f_c = F.pad(b.log_f0[i, :e0], (0, crop_f - e0))
                        v_c = F.pad(b.vuv[i, :e0], (0, crop_f - e0))
                        w_c = b.wavs[i, :crop_s]
                        if w_c.shape[0] < crop_s:
                            w_c = F.pad(w_c, (0, crop_s - w_c.shape[0]))
                    else:
                        s0 = random.randint(0, ti - crop_f)
                        m_c = out["mel_raw"][i, s0 : s0 + crop_f]
                        p_c = out["vocoder_prosody"][i, s0 : s0 + crop_f]
                        f_c = b.log_f0[i, s0 : s0 + crop_f]
                        v_c = b.vuv[i, s0 : s0 + crop_f]
                        ws = s0 * hop
                        w_c = b.wavs[i, ws : ws + crop_s]
                        if w_c.shape[0] < crop_s:
                            w_c = F.pad(w_c, (0, crop_s - w_c.shape[0]))
                    mel_crops.append(m_c)
                    pros_crops.append(p_c)
                    wav_crops.append(w_c)
                    f0_crops.append(f_c)
                    vuv_crops.append(v_c)

                mel_b = torch.stack(mel_crops, dim=0)
                pros_b = torch.stack(pros_crops, dim=0)
                wav_gt_b = torch.stack(wav_crops, dim=0)
                f0_b = torch.stack(f0_crops, dim=0)
                vuv_b = torch.stack(vuv_crops, dim=0)

                wav_syn_b, v_bal = vocoder(mel_b, already_normalized=False, return_balancer=True, prosody=pros_b)
                ml = min(wav_gt_b.shape[-1], wav_syn_b.shape[-1])
                wav_gt_b = wav_gt_b[..., :ml]
                wav_syn_b = wav_syn_b[..., :ml]

            # Discriminator update
            use_gan = step >= min(args.gan_start, 500)
            l_d_val = 0.0
            if use_gan:
                opt_d.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    r_p, g_p, _, _ = mpd(wav_gt_b, wav_syn_b.detach())
                    r_s, g_s, _, _ = mrd(wav_gt_b, wav_syn_b.detach())
                    loss_d = discriminator_hinge_loss_sum(r_p, g_p) + discriminator_hinge_loss_sum(r_s, g_s)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 10.0)
                opt_d.step()
                sched_d.step()
                l_d_val = float(loss_d.item())

            # Generator update (Acoustic + FP32 Vocoder jointly!)
            opt_g.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                l_mel_w = mel_loss_fn(wav_gt_b, wav_syn_b)
                l_stft_w = stft_loss_fn(wav_gt_b, wav_syn_b)
                l_awp_w = awp_loss_fn(wav_gt_b, wav_syn_b)
                l_sub_w = sub_loss_fn(wav_syn_b)

                tgt_norm = acoustic.cmvn(b.mels.float())
                T = tgt_norm.shape[1]
                mel_mask = (torch.arange(T, device=device)[None] < b.mel_lens[:, None]).float()
                voiced_m = mel_mask * b.vuv[:, :T].float()
                l_rip = high_mel_ripple_shortfall(out["mel_post_norm"][:, :T].float(), tgt_norm, voiced_m, rip_start)
                l_fc = formant_contrast_shortfall(out["mel_post_norm"][:, :T].float(), tgt_norm, voiced_m, 8, 78)

                loss_g = (
                    2.0 * loss_dict["loss"]
                    + 2.0 * l_rip
                    + 1.5 * l_fc
                    + 30.0 * l_mel_w
                    + 3.0 * l_stft_w
                    + 1.5 * l_awp_w
                    + 10.0 * l_sub_w
                    + 0.01 * v_bal
                )
                hol_stats: dict[str, float] = {}
                if holistic_loss_fn is not None:
                    l_hol, hol_stats = holistic_loss_fn(
                        wav_gt_b, wav_syn_b, f0_b, vuv_b,
                        mel_post_norm=out["mel_post_norm"][:, :T],
                        mel_tgt_norm=tgt_norm,
                        mel_mask=mel_mask,
                    )
                    loss_g = loss_g + args.holistic_weight * l_hol
                l_adv_val = 0.0
                if use_gan:
                    _, g_p, fmr_p, fmg_p = mpd(wav_gt_b, wav_syn_b, no_grad_real=True)
                    _, g_s, fmr_s, fmg_s = mrd(wav_gt_b, wav_syn_b, no_grad_real=True)
                    l_adv = generator_hinge_loss_sum(g_p) + generator_hinge_loss_sum(g_s)
                    l_fm = feature_matching_loss_sum(fmr_p, fmg_p) + feature_matching_loss_sum(fmr_s, fmg_s)
                    loss_g = loss_g + l_adv + 2.0 * l_fm
                    l_adv_val = float(l_adv.item())

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(acoustic.parameters()) + list(vocoder.parameters()), 5.0)
            opt_g.step()
            sched_g.step()

            step += 1
            if step % 100 == 0 or step == 1:
                sps = step / max(time.time() - t0, 1e-3)
                rec = {
                    "step": step, "sps": round(sps, 2),
                    "l_ac": round(float(loss_dict["loss"].item()), 4),
                    "l_mel_w": round(float(l_mel_w.item()), 4),
                    "l_stft_w": round(float(l_stft_w.item()), 4),
                    "l_awp": round(float(l_awp_w.item()), 4),
                    "l_sub": round(float(l_sub_w.item()), 4),
                    "l_adv": round(l_adv_val, 4),
                    "l_d": round(l_d_val, 4),
                    **hol_stats,
                }
                print(json.dumps(rec), flush=True)
                with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")

            if step % args.save_every == 0 or step == args.steps:
                ckpt = {
                    "step": step,
                    "acoustic_cfg": ac_cfg.to_dict(),
                    "vocos_cfg": vocoder.cfg.to_dict(),
                    "acoustic": acoustic.state_dict(),
                    "vocos": vocoder.state_dict(),
                    "qat": bool(args.qat),
                }
                torch.save(ckpt, out_dir / f"e2e_step{step:06d}.pt")
                torch.save(ckpt, out_dir / "latest_e2e.pt")

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_e2e_dev(
                    acoustic, vocoder, dev_loader, device,
                    out_wav_dir=out_dir / f"eval_step{step:06d}",
                )
                print("EVAL:", json.dumps({"step": step, "eval": ev}), flush=True)
                with open(out_dir / "eval_log.jsonl", "a", encoding="utf-8") as ef:
                    ef.write(json.dumps({"step": step, "eval": ev}) + "\n")


if __name__ == "__main__":
    main()
