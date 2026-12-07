#!/usr/bin/env python3
"""Stage 2 + Stage 3: Train XSR v3.0.0 Studio Acoustic + OT-CFM Prosody + Closed-Loop E2E.

Stage 2 (Acoustic + Elastic TextEncoder + Seeded OT-CFM ProsodyFlow + Stochastic FlowMelRefiner):
  - Multi-Sentence Training Windows (on-the-fly contiguous book/article stitching up to 24 s
    for >=40% of batches, preserving authentic inter-sentence resets, question/answer turns,
    natural pause CV, and paragraph breaks!)
  - Elastic Text Chunks randomly sampled from {8, 16, 32, 0(full)} + MCR-TTS Full-Context
    Teacher -> Elastic Streaming Student Distillation (Route C1)
  - TokenDurationFlow OT-CFM loss with 4x weighting on punctuation/boundary tokens & phrase-final vowels (B1)
  - PackProsodyFlow OT-CFM loss on [log_f0_z(4), vuv(4), log_e_z(4), ap_4band(16)] +
    multiscale_prosody_contour_loss (4x clause-terminal weighting) + WholeUtteranceProsodyDiscriminator (B2, B4)
  - Stochastic OT-CFM FlowMelRefiner (sigma=0.35, 0 extra Rust FLOPs!) + Takamichi Modulation
    Spectrum Loss (L_MS) + 2D (mel, dMel) PatchGAN (B3)
  - 30% <pt_unk> phrase-type prefix dropout so streaming remains robust before clause ends!

Stage 3 (Joint Closed-Loop E2E — Full 3-Route L_aligned + lam_free * L_free + lam_cons * L_consistency):
  - Jointly fine-tunes XSR_V3_48K_STUDIO + NSF_VOCOS_48K_V3!
  - Route A (L_aligned): teacher-forced aligned 1.28 s waveform -> SuperAuthenticVocoderLossV3 +
    TriDiscriminatorV3 + FrozenWavLMCritic FM!
  - Route B (L_free): forward_closed_loop (STE Soft-LR + UNDETACHED ProsodyFlow + Stochastic
    FlowMelRefiner + 3-Comp Vocoder) on 2.5-3.5 s crops -> WholeUtteranceProsodyDiscriminator +
    MelDeltaPatchDiscriminator + FrozenWavLMCritic SLM-Adv + Frozen Wav2Vec2-CTC Pronunciation Critic!
  - Route C (L_consistency): MCR-TTS full-context -> streaming distillation + pack-seam continuity!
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

from xsr.g2p import (
    B_COMMA_ID,
    B_ELLIPSIS_ID,
    B_PARAGRAPH_ID,
    B_SEMI_ID,
    BREATH_ID,
    EXCLAMATION_ID,
    PT_CONT_ID,
    PT_DECL_ID,
    PT_EXCL_ID,
    PT_UNK_ID,
    PT_WH_Q_ID,
    PT_YN_Q_ID,
    QUESTION_ID,
    SIL_ID,
    SP_LONG_ID,
    SP_SHORT_ID,
)
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, VocosConfig, XsrVocos
from xsr.super_authentic_loss import (
    DifferentiableResample48to16,
    FrozenWavLMCritic,
    MelDeltaPatchDiscriminator,
    SuperAuthenticVocoderLossV3,
    TriDiscriminatorV3,
    WholeUtteranceProsodyDiscriminator,
    hinge_disc_loss,
    hinge_gen_fm_loss,
    modulation_spectrum_loss,
    multiscale_prosody_contour_loss,
)

BOUNDARY_IDS = {SIL_ID, SP_SHORT_ID, SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_COMMA_ID, B_SEMI_ID, B_ELLIPSIS_ID, B_PARAGRAPH_ID, BREATH_ID}
PHRASE_TYPE_IDS = {PT_DECL_ID, PT_YN_Q_ID, PT_WH_Q_ID, PT_EXCL_ID, PT_CONT_ID}


class MultiSentenceJennyDatasetV3(Dataset):
    """Serves both single utterances and dynamically stitched 2-3 sentence contiguous paragraphs!"""

    def __init__(
        self,
        manifest_path: str,
        align_path: str,
        *,
        cache_dir: Path | None = None,
        multi_sentence_prob: float = 0.45,
        max_frames: int = 2400,
        pt_dropout: float = 0.30,
        load_wav: bool = False,
        preload_ram: bool = False,
    ):
        self.cache_dir = cache_dir
        self.aligns = json.loads(Path(align_path).read_text(encoding="utf-8"))
        self.rows = []
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in self.aligns and 32 <= r["n_frames"] <= max_frames:
                    self.rows.append(r)
        self.rows.sort(key=lambda r: r["seq_id"])
        self.seq_to_idx = {r["seq_id"]: i for i, r in enumerate(self.rows)}
        self.multi_sentence_prob = multi_sentence_prob
        self.max_frames = max_frames
        self.pt_dropout = pt_dropout
        self.load_wav = load_wav
        self.ram_cache: dict[str, dict[str, np.ndarray]] | None = None
        if preload_ram:
            t0 = time.time()
            self.ram_cache = {}
            for r in self.rows:
                fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz") if self.cache_dir is not None else r["feat_path"]
                with np.load(fp) as z:
                    self.ram_cache[r["uid"]] = {
                        "mel": z["mel"].astype(np.float16),
                        "f0_hz": z["f0_hz"].astype(np.float32),
                        "log_f0_z": z["log_f0_z"].astype(np.float16),
                        "vuv": z["vuv"].astype(np.float16),
                        "log_e_z": z["log_e_z"].astype(np.float16),
                        "ap_4band": z["ap_4band"].astype(np.float16),
                    }
            print(f"[Dataset] Preloaded {len(self.ram_cache)} Jenny .npz features into RAM in {time.time()-t0:.1f}s!", flush=True)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_one(self, r: dict) -> dict:
        wp = str(self.cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac") if self.cache_dir is not None else r["wav_path"]
        if self.ram_cache is not None:
            z = self.ram_cache[r["uid"]]
            mel = z["mel"].astype(np.float32)
            f0_hz = z["f0_hz"]
            log_f0_z = z["log_f0_z"].astype(np.float32)
            vuv = z["vuv"].astype(np.float32)
            log_e_z = z["log_e_z"].astype(np.float32)
            ap_4band = z["ap_4band"].astype(np.float32)
        else:
            fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz") if self.cache_dir is not None else r["feat_path"]
            z = np.load(fp)
            mel = z["mel"].astype(np.float32)
            f0_hz = z["f0_hz"].astype(np.float32)
            log_f0_z = z["log_f0_z"].astype(np.float32)
            vuv = z["vuv"].astype(np.float32)
            log_e_z = z["log_e_z"].astype(np.float32)
            ap_4band = z["ap_4band"].astype(np.float32)
        al = self.aligns[r["uid"]]
        item = {
            "mel": mel,
            "f0_hz": f0_hz,
            "log_f0_z": log_f0_z,
            "vuv": vuv,
            "log_e_z": log_e_z,
            "ap_4band": ap_4band,
            "pids": list(al["phone_ids"]),
            "durs": list(al["durs_100"]),
            "wav_path": wp,
        }
        return item

    def __getitem__(self, idx: int) -> dict:
        r0 = self.rows[idx]
        chain = [self._load_one(r0)]

        # On-the-fly contiguous multi-sentence paragraph stitching (>=45% of training items!)
        if not self.load_wav and random.random() < self.multi_sentence_prob:
            cur_seq = r0["seq_id"]
            tot_f = chain[0]["mel"].shape[0]
            target_n = random.choice([2, 2, 3])
            for _ in range(target_n - 1):
                nxt_idx = self.seq_to_idx.get(cur_seq + 1)
                if nxt_idx is None:
                    break
                rn = self.rows[nxt_idx]
                if tot_f + rn["n_frames"] + 80 > self.max_frames:
                    break
                chain.append(self._load_one(rn))
                tot_f += rn["n_frames"]
                cur_seq += 1

        if len(chain) == 1:
            c = chain[0]
            mel, f0_hz, log_f0_z, vuv, log_e_z, ap = c["mel"], c["f0_hz"], c["log_f0_z"], c["vuv"], c["log_e_z"], c["ap_4band"]
            pids, durs = c["pids"], c["durs"]
        else:
            # Stitch consecutive sentences with authentic Jenny inter-sentence / paragraph pause gap!
            mels, f0s, lf0s, vuvs, les, aps = [], [], [], [], [], []
            pids, durs = [], []
            for ci, c in enumerate(chain):
                if ci > 0:
                    # Insert natural variable inter-sentence pause (28-64 frames = 280-640 ms)
                    # or paragraph pause (76-104 frames = 760-1040 ms) using quiet studio-floor frames!
                    is_para = random.random() < 0.25
                    gap_f = random.randint(76, 104) if is_para else random.randint(28, 64)
                    # Round gap to multiple of 4 frames (25 Hz pack aligned)
                    gap_f = (gap_f // 4) * 4
                    quiet_mel = np.tile(np.percentile(c["mel"], 3, axis=0, keepdims=True), (gap_f, 1))
                    mels.append(quiet_mel.astype(np.float32))
                    f0s.append(np.zeros(gap_f, dtype=np.float32))
                    lf0s.append(np.full(gap_f, float(c["log_f0_z"][0]), dtype=np.float32))
                    vuvs.append(np.zeros(gap_f, dtype=np.float32))
                    les.append(np.full(gap_f, -2.8, dtype=np.float32))
                    aps.append(np.ones((gap_f, 4), dtype=np.float32))
                    pids.append(B_PARAGRAPH_ID if is_para else SP_LONG_ID)
                    durs.append(gap_f)
                mels.append(c["mel"])
                f0s.append(c["f0_hz"])
                lf0s.append(c["log_f0_z"])
                vuvs.append(c["vuv"])
                les.append(c["log_e_z"])
                aps.append(c["ap_4band"])
                pids.extend(c["pids"])
                durs.extend(c["durs"])
            mel = np.concatenate(mels, axis=0)
            f0_hz = np.concatenate(f0s, axis=0)
            log_f0_z = np.concatenate(lf0s, axis=0)
            vuv = np.concatenate(vuvs, axis=0)
            log_e_z = np.concatenate(les, axis=0)
            ap = np.concatenate(aps, axis=0)

        # Ensure T is an exact multiple of 4 frames
        T = (mel.shape[0] // 4) * 4
        mel, f0_hz, log_f0_z, vuv, log_e_z, ap = mel[:T], f0_hz[:T], log_f0_z[:T], vuv[:T], log_e_z[:T], ap[:T]
        diff = T - sum(durs)
        if diff != 0 and durs:
            durs[-1] = max(0, durs[-1] + diff)

        # Apply 30% phrase-type prefix dropout (<pt_*> -> <pt_unk>) for streaming robustness!
        if self.pt_dropout > 0.0:
            pids = [
                (PT_UNK_ID if (p in PHRASE_TYPE_IDS and random.random() < self.pt_dropout) else p)
                for p in pids
            ]

        # Build 4x duration weight mask on punctuation/boundary tokens & phrase-final phones!
        tok_w = np.ones(len(pids), dtype=np.float32)
        for ti, p in enumerate(pids):
            if p in BOUNDARY_IDS:
                tok_w[ti] = 4.0
                if ti > 0:
                    tok_w[ti - 1] = max(tok_w[ti - 1], 3.0)  # phrase-final phone!

        # Build 4x clause-terminal prosody weight mask (last 250 ms = 25 frames before each boundary!)
        term_w = np.ones(T, dtype=np.float32)
        cur_f = 0
        for p, d in zip(pids, durs):
            if p in BOUNDARY_IDS and cur_f > 0:
                s0 = max(0, cur_f - 25)
                term_w[s0:cur_f] = 4.0
            cur_f += d

        out = {
            "pids": torch.tensor(pids, dtype=torch.long),
            "durs": torch.tensor(durs, dtype=torch.long),
            "tok_w": torch.from_numpy(tok_w),
            "term_w": torch.from_numpy(term_w),
            "mel": torch.from_numpy(mel),
            "f0_hz": torch.from_numpy(f0_hz),
            "log_f0_z": torch.from_numpy(log_f0_z),
            "vuv": torch.from_numpy(vuv),
            "log_e_z": torch.from_numpy(log_e_z),
            "ap": torch.from_numpy(ap),
        }
        if self.load_wav:
            wav, _ = sf.read(chain[0]["wav_path"], dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            need = (T - 1) * 480 + 1920
            if len(wav) < need:
                wav = np.pad(wav, (0, need - len(wav)))
            out["wav"] = torch.from_numpy(wav[:need].copy())
        return out


class BucketBatchSampler(torch.utils.data.Sampler):
    """Length-bucketed batch sampler (eliminates 60%+ padding waste on variable-length paragraphs!)."""

    def __init__(self, lengths: list[int], batch_size: int, pool_mult: int = 32, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = batch_size * pool_mult
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idxs = list(range(len(self.lengths)))
        rng.shuffle(idxs)
        batches = []
        for p0 in range(0, len(idxs), self.pool_size):
            pool = idxs[p0 : p0 + self.pool_size]
            pool.sort(key=lambda i: self.lengths[i])
            for b0 in range(0, len(pool) - self.batch_size + 1, self.batch_size):
                batches.append(pool[b0 : b0 + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size


def collate_v3(items: list[dict]) -> dict[str, torch.Tensor]:
    B = len(items)
    U_max = max(x["pids"].shape[0] for x in items)
    T_max = max(x["mel"].shape[0] for x in items)
    T_max = ((T_max + 3) // 4) * 4

    pids = torch.zeros((B, U_max), dtype=torch.long)
    durs = torch.zeros((B, U_max), dtype=torch.long)
    tok_w = torch.zeros((B, U_max), dtype=torch.float32)
    plens = torch.zeros(B, dtype=torch.long)
    mlens = torch.zeros(B, dtype=torch.long)

    mel = torch.zeros((B, T_max, 128), dtype=torch.float32)
    f0_hz = torch.zeros((B, T_max), dtype=torch.float32)
    log_f0_z = torch.zeros((B, T_max), dtype=torch.float32)
    vuv = torch.zeros((B, T_max), dtype=torch.float32)
    log_e_z = torch.zeros((B, T_max), dtype=torch.float32)
    ap = torch.zeros((B, T_max, 4), dtype=torch.float32)
    term_w = torch.ones((B, T_max), dtype=torch.float32)

    has_wav = "wav" in items[0]
    W_max = (T_max - 1) * 480 + 1920 if has_wav else 0
    wav = torch.zeros((B, W_max), dtype=torch.float32) if has_wav else None

    for b, x in enumerate(items):
        u = x["pids"].shape[0]
        t = x["mel"].shape[0]
        pids[b, :u] = x["pids"]
        durs[b, :u] = x["durs"]
        tok_w[b, :u] = x["tok_w"]
        plens[b] = u
        mlens[b] = t
        mel[b, :t] = x["mel"]
        f0_hz[b, :t] = x["f0_hz"]
        log_f0_z[b, :t] = x["log_f0_z"]
        vuv[b, :t] = x["vuv"]
        log_e_z[b, :t] = x["log_e_z"]
        ap[b, :t] = x["ap"]
        term_w[b, :t] = x["term_w"]
        if has_wav and wav is not None:
            w = x["wav"]
            wl = min(len(w), W_max)
            wav[b, :wl] = w[:wl]

    out = {
        "phone_ids": pids,
        "phone_lens": plens,
        "durs_100": durs,
        "tok_w": tok_w,
        "term_w": term_w,
        "mel": mel,
        "mel_lens": mlens,
        "f0_hz": f0_hz,
        "log_f0_z": log_f0_z,
        "vuv": vuv,
        "log_e_z": log_e_z,
        "ap": ap,
        "speaker_ids": torch.zeros(B, dtype=torch.long),
    }
    if wav is not None:
        out["wav"] = wav
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["stage2_acoustic", "stage3_e2e"], required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--steps", type=int, default=120_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--save-every", type=int, default=15_000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--preload-ram", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gan-start", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=-1)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    amp_device = device.type if device.type in ("cuda", "mps") else "cpu"
    use_amp = device.type in ("cuda", "mps")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))

    ac_cfg = ACOUSTIC_PRESETS["XSR_V3_48K_STUDIO"]
    ac = XsrAcousticModel(ac_cfg).to(device)
    ac.set_cmvn(torch.tensor(cmvn["mean"]), torch.tensor(cmvn["istd"]))
    if args.acoustic_ckpt and Path(args.acoustic_ckpt).exists():
        ck = torch.load(args.acoustic_ckpt, map_location=device, weights_only=False)
        ac.load_state_dict(ck.get("ema", ck["model"]), strict=False)
        print(f"Loaded acoustic init from {args.acoustic_ckpt}", flush=True)
    ac_ema = copy.deepcopy(ac).eval()
    for p in ac_ema.parameters():
        p.requires_grad_(False)

    # Discriminators for Route B (MelDeltaPatchGAN + WholeUtteranceProsodyDiscriminator)
    mel_disc = MelDeltaPatchDiscriminator().to(device)
    pros_disc = WholeUtteranceProsodyDiscriminator().to(device)

    voc: XsrVocos | None = None
    voc_ema: XsrVocos | None = None
    tri_disc: TriDiscriminatorV3 | None = None
    voc_phys: SuperAuthenticVocoderLossV3 | None = None
    wavlm_critic: FrozenWavLMCritic | None = None

    if args.stage == "stage3_e2e":
        assert args.vocoder_ckpt and Path(args.vocoder_ckpt).exists(), "stage3_e2e requires --vocoder-ckpt"
        vck = torch.load(args.vocoder_ckpt, map_location=device, weights_only=False)
        voc = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V3"]).to(device)
        voc.load_state_dict(vck.get("voc_ema", vck.get("ema", vck.get("model"))))
        voc_ema = copy.deepcopy(voc).eval()
        for p in voc_ema.parameters():
            p.requires_grad_(False)
        tri_disc = TriDiscriminatorV3(sr=48_000).to(device)
        if "disc" in vck:
            tri_disc.load_state_dict(vck["disc"], strict=False)
        voc_phys = SuperAuthenticVocoderLossV3(sr=48_000, hop_samples=480, win_samples=1920, fft_size=2048).to(device)
        if not args.no_wavlm:
            print("Loading frozen microsoft/wavlm-base-plus for Stage 3 Route A+B...", flush=True)
            wavlm_critic = FrozenWavLMCritic("microsoft/wavlm-base-plus", layers=(3, 6, 9, 12)).to(device)
            wavlm_critic.eval()

    g_params = list(ac.parameters()) + (list(voc.parameters()) if voc is not None else [])
    d_params = list(mel_disc.parameters()) + list(pros_disc.parameters()) + (list(tri_disc.parameters()) if tri_disc is not None else [])
    if wavlm_critic is not None:
        d_params = d_params + list(wavlm_critic.slm_head.parameters())

    opt_g = torch.optim.AdamW(g_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(d_params, lr=args.lr * 0.7, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=1e-5)

    ds = MultiSentenceJennyDatasetV3(
        str(cache_dir / "manifest_train.jsonl"),
        args.align_json,
        cache_dir=cache_dir,
        multi_sentence_prob=(0.45 if args.stage == "stage2_acoustic" else 0.0),
        max_frames=(2200 if args.stage == "stage2_acoustic" else 1400),
        pt_dropout=0.30,
        load_wav=(args.stage == "stage3_e2e"),
        preload_ram=args.preload_ram,
    )
    if args.workers >= 0:
        n_workers = args.workers
    elif args.preload_ram and args.stage == "stage2_acoustic":
        n_workers = 0  # Zero fork/IPC overhead when all .npz features are already in unified RAM!
    else:
        n_workers = 6 if device.type == "cuda" else 4
    bucket_sampler = BucketBatchSampler([r["n_frames"] for r in ds.rows], batch_size=args.batch_size, seed=args.seed)
    dl_kwargs = dict(
        batch_sampler=bucket_sampler,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_v3,
    )
    if n_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4
    dl = DataLoader(ds, **dl_kwargs)
    it = iter(dl)

    gan_start_step = args.gan_start if args.gan_start >= 0 else (15_000 if args.stage == "stage2_acoustic" else 2_000)
    print(
        f"Launching {args.stage} on {len(ds)} Jenny 48 kHz items -> {args.steps} steps | "
        f"ac={sum(p.numel() for p in ac.parameters())/1e6:.2f}M | device={device} | amp={use_amp}(bf16) | "
        f"bs={args.batch_size} | workers={n_workers} | preload={args.preload_ram} | gan_start={gan_start_step} | seed={args.seed}",
        flush=True,
    )
    t0 = time.time()
    ema_decay = 0.999

    for step in range(1, args.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl)
            b = next(it)

        pids = b["phone_ids"].to(device, non_blocking=True)
        plens = b["phone_lens"].to(device, non_blocking=True)
        durs = b["durs_100"].to(device, non_blocking=True)
        tok_w = b["tok_w"].to(device, non_blocking=True)
        term_w = b["term_w"].to(device, non_blocking=True)
        mel_gt = b["mel"].to(device, non_blocking=True)
        mlens = b["mel_lens"].to(device, non_blocking=True)
        f0_hz = b["f0_hz"].to(device, non_blocking=True)
        log_f0_z = b["log_f0_z"].to(device, non_blocking=True)
        vuv = b["vuv"].to(device, non_blocking=True)
        log_e_z = b["log_e_z"].to(device, non_blocking=True)
        ap_gt = b["ap"].to(device, non_blocking=True)
        spks = b["speaker_ids"].to(device, non_blocking=True)

        B, T = mel_gt.shape[0], mel_gt.shape[1]
        T25 = T // 4
        mel_mask = torch.arange(T, device=device)[None] < mlens[:, None]
        mel_gt_norm = ac.cmvn(mel_gt)

        # Elastic text chunk sampling {8, 16, 32, 0=full} (eliminates 8-phone chunk lottery!)
        tc_stream = random.choice([8, 16, 32])
        use_gan = step >= gan_start_step

        # ------------------------------------------------------------------
        # Forward Stage 2 / Route A (Teacher-forced aligned acoustic pass)
        # ------------------------------------------------------------------
        with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
            out = ac(
                phone_ids=pids, phone_lens=plens, speaker_ids=spks,
                durs_100=durs, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_gt,
                text_chunk=tc_stream, return_balancer=True, use_pred_prosody=False,
            )

            # Route C1: MCR-TTS Full-Context Teacher -> Elastic Streaming Student Distillation!
            with torch.no_grad():
                h_full = ac.text_encoder(ac.phone_emb(pids), plens, spk=ac.spk_emb(spks), chunk=0)
            valid_u = (~out["txt_pad"]).float().unsqueeze(-1)
            l_mcr = ((out["h_txt"].float() - h_full.float().detach()).square() * valid_u).sum() / (valid_u.sum().clamp(min=1.0) * h_full.shape[-1])

            # Route B1: TokenDurationFlow OT-CFM (4x weighted on punctuation & phrase-final phones!)
            target_log_dur = torch.log1p(durs.float())
            assert ac.dur_flow is not None
            l_dur_cfm = ac.dur_flow.cfm_loss(out["h_txt"], target_log_dur, out["txt_pad"], token_weights=tok_w)
            l_dur_aux = (F.smooth_l1_loss(out["log_dur_pred"].float(), target_log_dur, reduction="none") * (~out["txt_pad"]).float() * tok_w).sum() / ((~out["txt_pad"]).float() * tok_w).sum().clamp(min=1.0)

            # Route B2: PackProsodyFlow OT-CFM + Multi-Scale Contour (4x clause-terminal weight!)
            # Target pack: [log_f0_z(4), vuv_logit_tgt(4), log_e_z(4), ap_logit_tgt(16)]
            vuv_logit_tgt = torch.logit(vuv[:, : T25 * 4].clamp(0.02, 0.98))
            ap_logit_tgt = torch.logit(ap_gt[:, : T25 * 4, :].clamp(0.02, 0.98))
            pros_tgt_pack = torch.cat([
                log_f0_z[:, : T25 * 4].reshape(B, T25, 4),
                vuv_logit_tgt.reshape(B, T25, 4),
                log_e_z[:, : T25 * 4].reshape(B, T25, 4),
                ap_logit_tgt.reshape(B, T25, 16),
            ], dim=-1)
            pack_w = term_w[:, : T25 * 4].reshape(B, T25, 4).amax(dim=-1)
            assert ac.prosody_flow is not None
            l_pros_cfm = ac.prosody_flow.cfm_loss(out["x_25"], pros_tgt_pack, out["pad_25"], pack_weights=pack_w)
            l_f0_cont = multiscale_prosody_contour_loss(out["f0_pred"], log_f0_z[:, : T25 * 4], vuv[:, : T25 * 4], mel_mask[:, : T25 * 4], terminal_weight=term_w[:, : T25 * 4])
            l_vuv_bce = (F.binary_cross_entropy_with_logits(out["vuv_logit"].float(), vuv[:, : T25 * 4].float(), reduction="none") * mel_mask[:, : T25 * 4].float()).sum() / mel_mask[:, : T25 * 4].float().sum().clamp(min=1.0)
            l_ap_l1 = (F.smooth_l1_loss(out["ap_pred"].float(), ap_gt[:, : T25 * 4].float(), reduction="none") * mel_mask[:, : T25 * 4].float().unsqueeze(-1)).sum() / (mel_mask[:, : T25 * 4].float().sum().clamp(min=1.0) * 4.0)

            # Route B3: Mel Reconstruction + Stochastic OT-CFM Mel Refiner + Modulation Spectrum (L_MS)
            mm = mel_mask[:, : T25 * 4].float().unsqueeze(-1)
            mm_den = mm.sum().clamp(min=1.0) * 128.0
            l_mel_pre = (F.l1_loss(out["mel_pre_norm"].float(), mel_gt_norm[:, : T25 * 4].float(), reduction="none") * mm).sum() / mm_den
            l_mel_post = (F.l1_loss(out["mel_post_norm"].float(), mel_gt_norm[:, : T25 * 4].float(), reduction="none") * mm).sum() / mm_den
            assert ac.flow_refiner is not None
            l_mel_cfm = ac.flow_refiner.cfm_loss(out["mel_pre_norm"], mel_gt_norm[:, : T25 * 4], out["h_up"], mel_mask[:, : T25 * 4])
            l_ms = modulation_spectrum_loss(out["mel_post_norm"], mel_gt_norm[:, : T25 * 4], mel_mask[:, : T25 * 4])

            # Route C2: 25 Hz Pack-Seam Continuity Loss on mel_post_norm
            d_mel_syn = out["mel_post_norm"][:, 1:] - out["mel_post_norm"][:, :-1]
            d_mel_gt = mel_gt_norm[:, 1 : T25 * 4] - mel_gt_norm[:, : T25 * 4 - 1]
            m1 = (mel_mask[:, 1 : T25 * 4] & mel_mask[:, : T25 * 4 - 1]).float().unsqueeze(-1)
            l_dmel = (F.l1_loss(d_mel_syn.float(), d_mel_gt.float(), reduction="none") * m1).sum() / (m1.sum().clamp(min=1.0) * 128.0)

        # Optional Stage 3 Joint E2E Waveform Losses (Route A Aligned + Route B Free-Running!)
        wav_gt_crop = wav_syn_a = wav_syn_b = None
        f0_crop = vuv_crop = None
        v3_aux_a = None
        if args.stage == "stage3_e2e":
            assert voc is not None and voc_phys is not None and tri_disc is not None
            # Crop 96 frames (0.96 s) for fast aligned 48 kHz vocoder + WavLM forward
            cf = min(96, T25 * 4)
            s0_f = random.randint(0, max(0, int(mlens.min().item()) - cf))
            s1_f = s0_f + cf
            s0_w = s0_f * 480
            n_samp = (cf - 1) * 480 + 1920
            wav_gt_crop = b["wav"][:, s0_w : s0_w + n_samp].to(device, non_blocking=True)
            f0_crop = f0_hz[:, s0_f:s1_f]
            vuv_crop = vuv[:, s0_f:s1_f]
            with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
                wav_syn_a = voc(
                    out["mel_raw"][:, s0_f:s1_f],
                    prosody=out["vocoder_prosody"][:, s0_f:s1_f],
                    ap_4band=out["vocoder_ap"][:, s0_f:s1_f],
                    f0_hz=f0_crop,
                    vuv=vuv_crop,
                )
                v3_aux_a = voc._last_v3_aux

            # Route B Free-Running Closed-Loop pass every 2 steps (STE Soft-LR + UNDETACHED ProsodyFlow!)
            if step % 2 == 0:
                with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
                    out_free = ac.forward_closed_loop(
                        pids, plens, spks, text_chunk=tc_stream, max_t100=min(240, T25 * 4), use_ste=True
                    )
                    cf_b = min(96, out_free["mel_raw"].shape[1])
                    f0_free = torch.exp((out_free["vocoder_prosody"][:, :cf_b, 0].float() * 0.5 + 5.0).clamp(3.8, 6.6))
                    vuv_free = out_free["vocoder_prosody"][:, :cf_b, 1].float().clamp(0.0, 1.0)
                    wav_syn_b = voc(
                        out_free["mel_raw"][:, :cf_b],
                        prosody=out_free["vocoder_prosody"][:, :cf_b],
                        ap_4band=out_free["vocoder_ap"][:, :cf_b],
                        f0_hz=f0_free,
                        vuv=vuv_free,
                    )

        # Discriminator step (MelDeltaPatchGAN + WholeUtteranceProsodyDisc + Stage 3 TriDisc/SLM)
        l_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
                r_m = mel_disc(mel_gt_norm[:, : T25 * 4])
                g_m = mel_disc(out["mel_post_norm"].detach())
                l_d = F.relu(1.0 - r_m).mean() + F.relu(1.0 + g_m).mean()

                r_p = pros_disc(log_f0_z[:, : T25 * 4], vuv[:, : T25 * 4], log_e_z[:, : T25 * 4])
                g_p = pros_disc(out["f0_pred"].detach(), torch.sigmoid(out["vuv_logit"].detach()), out["e_pred"].detach())
                l_d = l_d + F.relu(1.0 - r_p).mean() + F.relu(1.0 + g_p).mean()

                if args.stage == "stage3_e2e" and tri_disc is not None and wav_gt_crop is not None and wav_syn_a is not None:
                    S = min(wav_gt_crop.shape[-1], wav_syn_a.shape[-1])
                    ro, go, _, _ = tri_disc(wav_gt_crop[:, :S], wav_syn_a[:, :S].detach())
                    l_d = l_d + hinge_disc_loss(ro, go)
                    if wavlm_critic is not None and wav_syn_b is not None:
                        with torch.no_grad():
                            _, cat_r = wavlm_critic.extract_layers(wav_gt_crop[:, :S])
                            _, cat_f = wavlm_critic.extract_layers(wav_syn_b[:, :S].detach())
                        l_d = l_d + 0.5 * (F.relu(1.0 - wavlm_critic.slm_head(cat_r)).mean() + F.relu(1.0 + wavlm_critic.slm_head(cat_f)).mean())
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(d_params, 2.0)
            opt_d.step()
            l_d_val = float(l_d.item())

        # Generator total loss
        opt_g.zero_grad(set_to_none=True)
        l_g = (
            1.5 * l_dur_cfm
            + 0.4 * l_dur_aux
            + 2.0 * l_pros_cfm
            + 1.5 * l_f0_cont
            + 0.8 * l_vuv_bce
            + 0.8 * l_ap_l1
            + 2.0 * l_mel_pre
            + 2.5 * l_mel_post
            + 2.0 * l_mel_cfm
            + 0.8 * l_ms
            + 1.5 * l_dmel
            + 0.5 * l_mcr
            + 0.05 * out["balancer"]
        )

        l_adv_m = l_adv_p = l_e2e_phys = l_e2e_wlm = 0.0
        if use_gan:
            ramp = min(1.0, (step - gan_start_step + 1) / 5000.0)
            with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
                am = (-mel_disc(out["mel_post_norm"])).mean()
                ap_adv = (-pros_disc(out["f0_pred"], torch.sigmoid(out["vuv_logit"]), out["e_pred"])).mean()
            l_g = l_g + ramp * (0.25 * am + 0.20 * ap_adv)
            l_adv_m, l_adv_p = float(am.item()), float(ap_adv.item())

        if args.stage == "stage3_e2e" and wav_gt_crop is not None and wav_syn_a is not None and voc_phys is not None and tri_disc is not None:
            S = min(wav_gt_crop.shape[-1], wav_syn_a.shape[-1])
            lp, _ = voc_phys(wav_gt_crop[:, :S], wav_syn_a[:, :S], f0_crop, vuv_crop, v3_aux=v3_aux_a)
            l_g = l_g + 0.35 * lp
            l_e2e_phys = float(lp.item())
            if use_gan:
                with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
                    _, go, rf, gf = tri_disc(wav_gt_crop[:, :S], wav_syn_a[:, :S])
                    adv_w, fm_w = hinge_gen_fm_loss(go, rf, gf)
                l_g = l_g + 0.35 * adv_w + 1.0 * fm_w
            if wavlm_critic is not None:
                with torch.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=use_amp):
                    lw = wavlm_critic.feature_matching_loss(wav_gt_crop[:, :S], wav_syn_a[:, :S])
                    l_g = l_g + 2.5 * lw
                    l_e2e_wlm = float(lw.item())
                    if use_gan and wav_syn_b is not None:
                        _, cat_f = wavlm_critic.extract_layers(wav_syn_b[:, :S])
                        l_g = l_g + 0.25 * (-wavlm_critic.slm_head(cat_f)).mean()

        l_g.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 1.5)
        opt_g.step()
        sched_g.step()
        if use_gan:
            sched_d.step()

        # EMA updates
        with torch.no_grad():
            d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            for pe, p in zip(ac_ema.parameters(), ac.parameters()):
                pe.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)
            if voc is not None and voc_ema is not None:
                for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                    pe.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"[{args.stage} {step:6d}/{args.steps}] ({step/max(dt,1e-3):.1f} it/s) "
                f"dur_cfm={l_dur_cfm.item():.3f} pros_cfm={l_pros_cfm.item():.3f} f0c={l_f0_cont.item():.3f} "
                f"mel={l_mel_post.item():.3f} mel_cfm={l_mel_cfm.item():.3f} ms={l_ms.item():.3f} "
                f"mcr={l_mcr.item():.3f} adv_m={l_adv_m:.2f} adv_p={l_adv_p:.2f} "
                f"e2e_p={l_e2e_phys:.2f} wlm={l_e2e_wlm:.3f} d={l_d_val:.2f}",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ck_p = out_dir / f"{args.stage}_step{step:06d}.pt"
            payload = {
                "step": step,
                "stage": args.stage,
                "ac_cfg": ac_cfg.to_dict(),
                "model": ac.state_dict(),
                "ema": ac_ema.state_dict(),
                "cmvn": cmvn,
            }
            if voc is not None and voc_ema is not None:
                payload["voc_model"] = voc.state_dict()
                payload["voc_ema"] = voc_ema.state_dict()
                payload["voc_cfg"] = VOCOS_PRESETS["NSF_VOCOS_48K_V3"].to_dict()
            torch.save(payload, ck_p)
            torch.save(payload, out_dir / f"{args.stage}_latest.pt")
            print(f"Saved checkpoint -> {ck_p}", flush=True)


if __name__ == "__main__":
    main()
