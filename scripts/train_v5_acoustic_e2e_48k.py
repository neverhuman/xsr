#!/usr/bin/env python3
"""Stage 2 + Stage 3 + SmoothQuant/QAT: Train XSR v5.0.0 (`XSR_V4_48K_STUDIO` + Source-True v5 Vocoder + HPL-v5 + HVO-4).

Upgrades over `train_v4_acoustic_e2e_48k.py`:
  1. Zero-dropout frame-aligned `_crossfade_concat_wavs` + strict panel-UID exclusion from training.
  2. Supports BOTH `NSF_VOCOS_48K_V5` (`source_true_v5`) and `NSF_VOCOS_48K_V4_NOSMOOTH` via `--vocos-preset`.
  3. Wires ALL of `xsr.hvo4` (`GradientShareBalancer`, `DeficitShareController`, `HumanNormDistance`,
     `ConditionalProsodyCritics`, `FreeRunProsodyLoss`) + `xsr.hvo5` (`HplV5ProductionLoss`,
     `VocalTractNasalFormantLoss`, single-anchor `pcgrad_project_single_anchor`, `TrustDecayController`).
  4. Moves `MultiScaleMelLoss` INSIDE `GradientShareBalancer` (eliminating v4's 35x vs 0.25x drowning!).
  5. Removes pointwise `l_mel_post` from stochastic `FlowMelRefiner` outputs (refiner supervised strictly
     via OT-CFM shortcut + `MultiScaleMelDeltaPatchGAN` + `ArticulationRhythmLossV4` + downstream vocoder/perceptual).
  6. Route B free-running audio runs unpaired `TriDiscriminatorV4` + full-span `JSR-CTC` + `FrozenWavLMCritic`
     + `HplV5ProductionLoss`, PLUS Route C streaming consistency, PLUS pause-hierarchy monotonicity hinge
     (`E[pause|para] >= E[pause|sent] + 0.15s >= E[pause|comma] + 0.10s`).
  7. Supports `--qat`, `--qat-vocos`, `--smoothquant-fold`, and emits `training_health_receipt.json` every save.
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
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.audio_profile import V2_48K
from xsr.g2p import (
    B_COLON_ID,
    B_COMMA_ID,
    B_ELLIPSIS_ID,
    B_PARAGRAPH_ID,
    B_SEMI_ID,
    BREATH_ID,
    BREATH_SOFT_ID,
    EXCLAMATION_ID,
    ID_TO_SYM,
    LIST_ITEM_ID,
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
from xsr.hvo4.balancer import DeficitShareController, GradientShareBalancer
from xsr.hvo4.bank import ReferenceBank
from xsr.hvo4.critics import (
    ConditionalProsodyCritics,
    critic_loss as cond_pros_critic_loss,
    frame_conditioning,
    generator_loss as cond_pros_gen_loss,
    r1_penalty as cond_pros_r1_penalty,
)
from xsr.hvo4.dhnd import HumanNormDistance
from xsr.hvo4.freerun import FreeRunProsodyLoss
from xsr.hvo5.production_loss import (
    HplV5ProductionLoss,
    TrustDecayController,
    pcgrad_project_single_anchor,
)
from xsr.hvo5.tract import VocalTractNasalFormantLoss
from xsr.living_voice_loss_v4 import (
    ArticulationRhythmLossV4,
    JsrWaveformCriticV4,
    LivingVoiceVocoderLossV4,
    MultiScaleMelDeltaPatchGAN,
    MultiScaleProsodyDiscriminatorV4,
    TriDiscriminatorV4,
    differentiable_ssl_frechet_distance,
    pack_seam_continuity_loss,
)
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, MultiScaleMelLoss, VocosConfig, XsrVocos
from xsr.qat import apply_int8_qat, apply_smoothquant_fold
from xsr.super_authentic_loss import FrozenWavLMCritic, hinge_disc_loss, hinge_gen_fm_loss

BOUNDARY_IDS = {
    SIL_ID, SP_SHORT_ID, SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID,
    B_COMMA_ID, B_SEMI_ID, B_COLON_ID, B_ELLIPSIS_ID, B_PARAGRAPH_ID,
    LIST_ITEM_ID, BREATH_ID, BREATH_SOFT_ID,
}
PHRASE_TYPE_IDS = {PT_DECL_ID, PT_YN_Q_ID, PT_WH_Q_ID, PT_EXCL_ID, PT_CONT_ID}
TERMINAL_BOOST_IDS = {QUESTION_ID, EXCLAMATION_ID, LIST_ITEM_ID, B_COLON_ID}
ID_TO_SYM_MAP: dict[int, str] = {i: s for i, s in enumerate(ID_TO_SYM)}

DEFAULT_EXCLUDE_UIDS = "/mnt/xbabe3-external/xsr/evals/v4_claude/panels/panel_uids_exclude_from_training.txt"


class RealBreathRoomBank:
    """Loaded real Jenny 48 kHz studio inhalation breaths & quiet room-tone segments."""

    def __init__(self, npz_path: str | None):
        self.breaths: list[dict[str, np.ndarray]] = []
        self.rooms: list[dict[str, np.ndarray]] = []
        if not npz_path or not os.path.exists(npz_path):
            return
        z = np.load(npz_path, allow_pickle=False)
        nb = int(z["n_breaths"][0])
        nr = int(z["n_rooms"][0])
        keys = ("wav", "mel", "f0_hz", "log_f0_hz", "vuv", "log_e_raw", "log_e_z", "ap_4band")
        for i in range(nb):
            self.breaths.append({k: z[f"b_{i}_{k}"] for k in keys if f"b_{i}_{k}" in z})
        for i in range(nr):
            self.rooms.append({k: z[f"r_{i}_{k}"] for k in keys if f"r_{i}_{k}" in z})
        print(f"[BreathBank] Loaded {len(self.breaths)} real Jenny breaths & {len(self.rooms)} room-tone spans", flush=True)

    def sample(self, want_breath: bool) -> tuple[dict[str, np.ndarray] | None, bool]:
        if want_breath and self.breaths:
            return random.choice(self.breaths), True
        if self.rooms:
            return random.choice(self.rooms), False
        if self.breaths:
            return random.choice(self.breaths), True
        return None, False


def _crossfade_concat_wavs(segs: list[np.ndarray], frame_counts: list[int], hop: int = 480, win: int = 1920) -> np.ndarray:
    """Exact frame-aligned 48 kHz multi-sentence PCM stitcher (ZERO +30/+60 ms shift, ZERO -4.27 dB dropout!)."""
    if len(segs) == 1:
        want = (frame_counts[0] - 1) * hop + win
        w = segs[0]
        return np.pad(w, (0, want - len(w))) if len(w) < want else w[:want]
    total_f = sum(frame_counts)
    want_s = (total_f - 1) * hop + win
    out = np.zeros(want_s, dtype=np.float32)
    xf = hop  # 10 ms = 480-sample raised-cosine crossfade
    fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf, dtype=np.float32) / xf))
    fade_out = 1.0 - fade_in
    cursor = 0
    for idx, (w, nf) in enumerate(zip(segs, frame_counts)):
        is_last = idx == len(segs) - 1
        seg_len = ((nf - 1) * hop + win) if is_last else (nf * hop + xf)
        if len(w) < seg_len:
            w = np.pad(w, (0, seg_len - len(w)))
        chunk = w[:seg_len].copy()
        if idx > 0 and seg_len >= xf:
            out[cursor : cursor + xf] = out[cursor : cursor + xf] * fade_out + chunk[:xf] * fade_in
            out[cursor + xf : cursor + seg_len] = chunk[xf:]
        else:
            out[cursor : cursor + seg_len] = chunk
        cursor += nf * hop
    return out


class MultiSentenceJennyDatasetV5(Dataset):
    """Serves single utterances & dynamically stitched 2-3 sentence Jenny paragraphs with strict panel exclusion."""

    def __init__(
        self,
        manifest_path: str,
        align_path: str,
        breath_bank: RealBreathRoomBank,
        wh: dict,
        *,
        cache_dir: Path | None = None,
        exclude_uids: set[str] | None = None,
        allowed_uids: set[str] | None = None,
        multi_sentence_prob: float = 0.50,
        max_frames: int = 2400,
        pt_dropout: float = 0.25,
        load_wav: bool = False,
        preload_ram: bool = True,
    ):
        self.cache_dir = cache_dir
        self.bank = breath_bank
        self.wh_lf0_mean = float(wh["log_f0_mean"])
        self.wh_lf0_std = max(float(wh["log_f0_std"]), 0.05)
        self.wh_le_mean = float(wh["log_e_mean"])
        self.wh_le_std = max(float(wh["log_e_std"]), 0.25)
        self.aligns = json.loads(Path(align_path).read_text(encoding="utf-8"))
        excl = exclude_uids or set()
        self.rows = []
        n_excl_hit = 0
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in excl or (allowed_uids is not None and r["uid"] not in allowed_uids):
                    n_excl_hit += 1
                    continue
                if r["uid"] in self.aligns and 32 <= r["n_frames"] <= max_frames:
                    self.rows.append(r)
        self.rows.sort(key=lambda r: r["seq_id"])
        self.seq_to_idx = {r["seq_id"]: i for i, r in enumerate(self.rows)}
        self.multi_sentence_prob = multi_sentence_prob
        self.max_frames = max_frames
        self.pt_dropout = pt_dropout
        self.load_wav = load_wav
        self.ram_cache: dict[str, dict[str, np.ndarray]] | None = None
        if n_excl_hit:
            print(f"[Dataset-v5] Strictly excluded {n_excl_hit} panel UIDs from training split", flush=True)

        self.sample_indices = list(range(len(self.rows)))
        for idx, r in enumerate(self.rows):
            pids = self.aligns[r["uid"]]["phone_ids"]
            if PT_YN_Q_ID in pids or PT_WH_Q_ID in pids or LIST_ITEM_ID in pids:
                self.sample_indices.append(idx)

        if preload_ram:
            t0 = time.time()
            self.ram_cache = {}
            for r in self.rows:
                fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz") if self.cache_dir is not None else r["feat_path"]
                with np.load(fp) as z:
                    lf0_z = ((z["log_f0_hz"].astype(np.float32) - self.wh_lf0_mean) / self.wh_lf0_std).astype(np.float16)
                    le_z = ((z["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std).astype(np.float16)
                    self.ram_cache[r["uid"]] = {
                        "mel": z["mel"].astype(np.float16),
                        "f0_hz": z["f0_hz"].astype(np.float32),
                        "log_f0_z": lf0_z,
                        "vuv": z["vuv"].astype(np.float16),
                        "log_e_z": le_z,
                        "ap_4band": z["ap_4band"].astype(np.float16),
                    }
            print(f"[Dataset-v5] Preloaded {len(self.ram_cache)} Jenny .npz features into RAM in {time.time()-t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.sample_indices)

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
            with np.load(fp) as z:
                mel = z["mel"].astype(np.float32)
                f0_hz = z["f0_hz"].astype(np.float32)
                log_f0_z = (z["log_f0_hz"].astype(np.float32) - self.wh_lf0_mean) / self.wh_lf0_std
                vuv = z["vuv"].astype(np.float32)
                log_e_z = (z["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std
                ap_4band = z["ap_4band"].astype(np.float32)
        al = self.aligns[r["uid"]]
        item = {
            "mel": mel,
            "f0_hz": f0_hz,
            "log_f0_z": log_f0_z,
            "vuv": vuv,
            "log_e_z": log_e_z,
            "ap_4band": ap_4band,
            "phone_ids": list(al["phone_ids"]),
            "durs_100": list(al["durs_100"]),
            "clause_plans": [list(p) for p in al["clause_plans"]],
            "text": r.get("mfa_lab") or r.get("text") or "",
        }
        if self.load_wav:
            wav, _ = sf.read(wp, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            item["wav"] = wav
        return item

    @staticmethod
    def _strip_edge_sil(it: dict, strip_lead: bool = False, strip_trail: bool = False) -> None:
        if strip_trail and len(it["phone_ids"]) >= 2 and it["phone_ids"][-1] == SIL_ID:
            dt = it["durs_100"][-1]
            if dt < len(it["mel"]) - 16:
                it["phone_ids"].pop()
                it["durs_100"].pop()
                it["clause_plans"].pop()
                if dt > 0:
                    it["mel"] = it["mel"][:-dt]
                    it["f0_hz"] = it["f0_hz"][:-dt]
                    it["log_f0_z"] = it["log_f0_z"][:-dt]
                    it["vuv"] = it["vuv"][:-dt]
                    it["log_e_z"] = it["log_e_z"][:-dt]
                    it["ap_4band"] = it["ap_4band"][:-dt]
                    if "wav" in it:
                        want = (len(it["mel"]) - 1) * 480 + 1920
                        it["wav"] = it["wav"][:want]
        if strip_lead and len(it["phone_ids"]) >= 2 and it["phone_ids"][0] == SIL_ID:
            dl = it["durs_100"][0]
            if dl < len(it["mel"]) - 16:
                it["phone_ids"].pop(0)
                it["durs_100"].pop(0)
                it["clause_plans"].pop(0)
                if dl > 0:
                    it["mel"] = it["mel"][dl:]
                    it["f0_hz"] = it["f0_hz"][dl:]
                    it["log_f0_z"] = it["log_f0_z"][dl:]
                    it["vuv"] = it["vuv"][dl:]
                    it["log_e_z"] = it["log_e_z"][dl:]
                    it["ap_4band"] = it["ap_4band"][dl:]
                    if "wav" in it:
                        it["wav"] = it["wav"][dl * 480 :]

    def __getitem__(self, raw_idx: int) -> dict:
        idx = self.sample_indices[raw_idx]
        r0 = self.rows[idx]
        it = self._load_one(r0)

        if self.multi_sentence_prob > 0.0 and random.random() < self.multi_sentence_prob:
            n_chain = random.choice([2, 2, 3])
            mels = [it["mel"]]
            f0s = [it["f0_hz"]]
            lf0s = [it["log_f0_z"]]
            vuvs = [it["vuv"]]
            les = [it["log_e_z"]]
            aps = [it["ap_4band"]]
            pids = list(it["phone_ids"])
            durs = list(it["durs_100"])
            plans = list(it["clause_plans"])
            texts = [it["text"]]
            wavs = [it["wav"]] if self.load_wav else None
            wav_frames = [len(it["mel"])]
            tot_f = len(it["mel"])
            cur_seq = r0["seq_id"]

            for _ in range(n_chain - 1):
                nxt_idx = self.seq_to_idx.get(cur_seq + 1)
                if nxt_idx is None:
                    break
                r_nxt = self.rows[nxt_idx]
                if tot_f + r_nxt["n_frames"] + 52 > self.max_frames:
                    break
                nxt = self._load_one(r_nxt)
                self._strip_edge_sil(nxt, strip_lead=True, strip_trail=False)
                want_breath = random.random() < 0.65
                gap_clip, is_real_breath = self.bank.sample(want_breath=want_breath)
                if gap_clip is not None:
                    gf = len(gap_clip["mel"])
                    mels.append(gap_clip["mel"].astype(np.float32))
                    f0s.append(gap_clip["f0_hz"].astype(np.float32))
                    f_prev = float(lf0s[-1][-1]) if len(lf0s[-1]) else 0.0
                    f_next = float(nxt["log_f0_z"][0]) if len(nxt["log_f0_z"]) else 0.0
                    lf0s.append(np.linspace(f_prev, f_next, gf, dtype=np.float32))
                    vuvs.append(gap_clip["vuv"].astype(np.float32))
                    gap_le = (gap_clip["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std if "log_e_raw" in gap_clip else gap_clip["log_e_z"].astype(np.float32)
                    les.append(gap_le)
                    aps.append(gap_clip["ap_4band"].astype(np.float32))
                    if wavs is not None and "wav" in gap_clip:
                        wavs.append(gap_clip["wav"].astype(np.float32))
                        wav_frames.append(gf)
                    is_para = random.random() < 0.28
                    if is_real_breath and gf >= 20:
                        b_tok = BREATH_ID if random.random() < 0.7 else BREATH_SOFT_ID
                        p_tok = B_PARAGRAPH_ID if is_para else SP_LONG_ID
                        d_p = max(4, gf // 2)
                        pids.extend([p_tok, b_tok])
                        durs.extend([d_p, gf - d_p])
                        plans.extend([[0.0] * 9, [0.0] * 9])
                    else:
                        pids.append(B_PARAGRAPH_ID if is_para else SP_LONG_ID)
                        durs.append(gf)
                        plans.append([0.0] * 9)
                    tot_f += gf
                mels.append(nxt["mel"])
                f0s.append(nxt["f0_hz"])
                lf0s.append(nxt["log_f0_z"])
                vuvs.append(nxt["vuv"])
                les.append(nxt["log_e_z"])
                aps.append(nxt["ap_4band"])
                pids.extend(nxt["phone_ids"])
                durs.extend(nxt["durs_100"])
                plans.extend(nxt["clause_plans"])
                texts.append(nxt["text"])
                if wavs is not None:
                    wavs.append(nxt["wav"])
                    wav_frames.append(len(nxt["mel"]))
                tot_f += len(nxt["mel"])
                cur_seq = r_nxt["seq_id"]

            it["mel"] = np.concatenate(mels, axis=0)
            it["f0_hz"] = np.concatenate(f0s, axis=0)
            it["log_f0_z"] = np.concatenate(lf0s, axis=0)
            it["vuv"] = np.concatenate(vuvs, axis=0)
            it["log_e_z"] = np.concatenate(les, axis=0)
            it["ap_4band"] = np.concatenate(aps, axis=0)
            it["phone_ids"] = pids
            it["durs_100"] = durs
            it["clause_plans"] = plans
            it["text"] = " ".join(t for t in texts if t)
            if wavs is not None:
                it["wav"] = _crossfade_concat_wavs(wavs, wav_frames, hop=480, win=1920)

        T4 = (len(it["mel"]) // 4) * 4
        if T4 < len(it["mel"]):
            diff = len(it["mel"]) - T4
            it["mel"] = it["mel"][:T4]
            it["f0_hz"] = it["f0_hz"][:T4]
            it["log_f0_z"] = it["log_f0_z"][:T4]
            it["vuv"] = it["vuv"][:T4]
            it["log_e_z"] = it["log_e_z"][:T4]
            it["ap_4band"] = it["ap_4band"][:T4]
            rem = diff
            for k in range(len(it["durs_100"]) - 1, -1, -1):
                take = min(it["durs_100"][k], rem)
                it["durs_100"][k] -= take
                rem -= take
                if rem <= 0:
                    break
            if "wav" in it:
                want_s = (T4 - 1) * 480 + 1920
                if len(it["wav"]) < want_s:
                    it["wav"] = np.pad(it["wav"], (0, want_s - len(it["wav"])))
                it["wav"] = it["wav"][:want_s]

        pids = list(it["phone_ids"])
        if self.pt_dropout > 0.0:
            for k in range(len(pids)):
                if pids[k] in PHRASE_TYPE_IDS and random.random() < self.pt_dropout:
                    pids[k] = PT_UNK_ID
        it["phone_ids"] = pids
        return it


def collate_v5(batch: list[dict]) -> dict[str, Any]:
    B = len(batch)
    max_u = max(len(x["phone_ids"]) for x in batch)
    max_t = max(len(x["mel"]) for x in batch)
    max_t = ((max_t + 3) // 4) * 4

    phone_ids = torch.zeros(B, max_u, dtype=torch.long)
    phone_lens = torch.zeros(B, dtype=torch.long)
    durs_100 = torch.zeros(B, max_u, dtype=torch.long)
    clause_plans = torch.zeros(B, max_u, 9, dtype=torch.float32)
    mel = torch.zeros(B, max_t, 128, dtype=torch.float32)
    f0_hz = torch.zeros(B, max_t, dtype=torch.float32)
    log_f0_z = torch.zeros(B, max_t, dtype=torch.float32)
    vuv = torch.zeros(B, max_t, dtype=torch.float32)
    log_e_z = torch.zeros(B, max_t, dtype=torch.float32)
    ap_4band = torch.ones(B, max_t, 4, dtype=torch.float32)
    mel_lens = torch.zeros(B, dtype=torch.long)
    texts = []
    has_wav = "wav" in batch[0]
    max_w = max(len(x["wav"]) for x in batch) if has_wav else 0
    wav = torch.zeros(B, max_w, dtype=torch.float32) if has_wav else None

    for i, x in enumerate(batch):
        u = len(x["phone_ids"])
        t = len(x["mel"])
        phone_ids[i, :u] = torch.tensor(x["phone_ids"], dtype=torch.long)
        phone_lens[i] = u
        durs_100[i, :u] = torch.tensor(x["durs_100"], dtype=torch.long)
        clause_plans[i, :u] = torch.tensor(x["clause_plans"], dtype=torch.float32)
        mel[i, :t] = torch.from_numpy(x["mel"])
        f0_hz[i, :t] = torch.from_numpy(x["f0_hz"])
        log_f0_z[i, :t] = torch.from_numpy(x["log_f0_z"])
        vuv[i, :t] = torch.from_numpy(x["vuv"])
        log_e_z[i, :t] = torch.from_numpy(x["log_e_z"])
        ap_4band[i, :t] = torch.from_numpy(x["ap_4band"])
        mel_lens[i] = t
        texts.append(x["text"])
        if wav is not None:
            w = x["wav"]
            wav[i, : len(w)] = torch.from_numpy(w)

    out = {
        "phone_ids": phone_ids,
        "phone_lens": phone_lens,
        "speaker_ids": torch.zeros(B, dtype=torch.long),
        "durs_100": durs_100,
        "clause_plans": clause_plans,
        "mel": mel,
        "f0_hz": f0_hz,
        "log_f0_z": log_f0_z,
        "vuv": vuv,
        "log_e_z": log_e_z,
        "ap_4band": ap_4band,
        "mel_lens": mel_lens,
        "texts": texts,
    }
    if wav is not None:
        out["wav"] = wav
    return out


class BucketBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Length-bucketed batch sampler (minimizes padding waste by ~40% on multi-sentence batches)."""

    def __init__(self, ds: MultiSentenceJennyDatasetV5, batch_size: int, seed: int = 42):
        self.ds = ds
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idxs = list(range(len(self.ds)))
        idxs.sort(key=lambda i: self.ds.rows[self.ds.sample_indices[i]]["n_frames"] + rng.randint(-60, 60))
        batches = [idxs[k : k + self.batch_size] for k in range(0, len(idxs) - self.batch_size + 1, self.batch_size)]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self.ds) // self.batch_size


def build_token_and_pack_weights(
    phone_ids: torch.Tensor, durs_100: torch.Tensor, max_t25: int
) -> tuple[torch.Tensor, torch.Tensor]:
    B, U = phone_ids.shape
    dev = phone_ids.device
    tok_w = torch.ones((B, U), device=dev, dtype=torch.float32)
    pack_w = torch.ones((B, max_t25), device=dev, dtype=torch.float32)
    pids_cpu = phone_ids.cpu().tolist()
    durs_cpu = durs_100.cpu().tolist()
    for b in range(B):
        cur_f = 0
        for u, (p, d) in enumerate(zip(pids_cpu[b], durs_cpu[b])):
            if p in BOUNDARY_IDS:
                tok_w[b, u] = 4.0
            if p in TERMINAL_BOOST_IDS:
                p_end = min(max_t25, (cur_f + 3) // 4)
                p_start = max(0, p_end - 9)
                if p_end > p_start:
                    pack_w[b, p_start:p_end] = 6.0
            elif p in (B_COMMA_ID, B_SEMI_ID, SP_LONG_ID, B_PARAGRAPH_ID):
                p_end = min(max_t25, (cur_f + 3) // 4)
                p_start = max(0, p_end - 6)
                if p_end > p_start:
                    pack_w[b, p_start:p_end] = torch.clamp(pack_w[b, p_start:p_end], min=3.0)
            cur_f += d
    return tok_w, pack_w


def build_whitened_prosody_pack(
    ac: XsrAcousticModel,
    log_f0_z: torch.Tensor,
    vuv: torch.Tensor,
    log_e_z: torch.Tensor,
    ap_4band: torch.Tensor,
    t25: int,
) -> torch.Tensor:
    B = log_f0_z.shape[0]
    T = t25 * 4
    vuv_c = vuv[:, :T].float().clamp(0.02, 0.98)
    vuv_l = torch.log(vuv_c / (1.0 - vuv_c))
    vuv_z = (vuv_l - ac.wh_vuv_mean) / ac.wh_vuv_std
    ap_c = ap_4band[:, :T, :].float().clamp(0.02, 0.98)
    ap_l = torch.log(ap_c / (1.0 - ap_c))
    ap_z = (ap_l - ac.wh_ap_mean.view(1, 1, 4)) / ac.wh_ap_std.view(1, 1, 4)
    return torch.cat([
        log_f0_z[:, :T].float().view(B, t25, 4),
        vuv_z.view(B, t25, 4),
        log_e_z[:, :T].float().view(B, t25, 4),
        ap_z.reshape(B, t25, 16),
    ], dim=-1)


def pause_hierarchy_monotonicity_hinge(
    durs_frames: torch.Tensor, phone_ids: torch.Tensor, txt_pad: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    """v5 Pause-Hierarchy Monotonicity Hinge (at 100 Hz = 10 ms/frame):
        E[pause | para] >= E[pause | sent] + 0.15 s (15 frames)
        E[pause | sent] >= E[pause | comma] + 0.10 s (10 frames)
    """
    d_lin = durs_frames.float().clamp(min=0.0)
    valid = ~txt_pad
    m_c = valid & (phone_ids == B_COMMA_ID)
    m_s = valid & ((phone_ids == SP_LONG_ID) | (phone_ids == QUESTION_ID) | (phone_ids == EXCLAMATION_ID))
    m_p = valid & (phone_ids == B_PARAGRAPH_ID)

    loss = d_lin.new_zeros(())
    stats: dict[str, float] = {}
    if m_c.any():
        stats["comma_ms"] = float(d_lin[m_c].detach().mean().item()) * 10.0
    if m_s.any():
        stats["sent_ms"] = float(d_lin[m_s].detach().mean().item()) * 10.0
    if m_p.any():
        stats["para_ms"] = float(d_lin[m_p].detach().mean().item()) * 10.0

    # E[pause|sent] >= E[pause|comma] + 0.10s (10 frames)
    if m_c.any() and m_s.any():
        loss = loss + F.relu(d_lin[m_c].mean() + 10.0 - d_lin[m_s].mean()) * 0.15
    # E[pause|para] >= E[pause|sent] + 0.15s (15 frames)
    if m_s.any() and m_p.any():
        loss = loss + F.relu(d_lin[m_s].mean() + 15.0 - d_lin[m_p].mean()) * 0.15
    # Transitive direct guard when para & comma co-occur without sent: >= 0.25s (25 frames)
    if m_c.any() and m_p.any():
        loss = loss + F.relu(d_lin[m_c].mean() + 25.0 - d_lin[m_p].mean()) * 0.08
    return loss, stats


def _build_cond_batch(
    phone_ids: torch.Tensor,
    phone_lens: torch.Tensor,
    durs_frames: torch.Tensor,
    n_frames: int,
    device: torch.device,
) -> torch.Tensor:
    """Build batched `[B, N_COND, T]` frame conditioning for `ConditionalProsodyCritics`."""
    B = phone_ids.shape[0]
    conds = []
    pids_cpu = phone_ids.detach().cpu()
    plens_cpu = phone_lens.detach().cpu()
    durs_cpu = torch.round(durs_frames.detach().float().clamp(min=0.0)).long().cpu()
    for b in range(B):
        u = int(plens_cpu[b].item())
        c = frame_conditioning(
            pids_cpu[b, :u].tolist(),
            durs_cpu[b, :u].tolist(),
            ID_TO_SYM_MAP,
            n_frames=n_frames,
        )
        conds.append(c)
    return torch.stack(conds, dim=0).to(device=device, non_blocking=True)


def _unvoiced_sample_mask(vuv: torch.Tensor, n_samples: int, hop: int = 480) -> torch.Tensor:
    """Expand 100 Hz `[B, T]` unvoiced mask (`vuv < 0.25`) to `[B, N]` sample mask."""
    uvm_f = (vuv.float() < 0.25).float()
    uvm_s = uvm_f.repeat_interleave(hop, dim=-1)
    if uvm_s.shape[-1] < n_samples:
        uvm_s = F.pad(uvm_s, (0, n_samples - uvm_s.shape[-1]), mode="replicate")
    return uvm_s[:, :n_samples]


def _load_state_shape_safe(model: nn.Module, sd: dict[str, torch.Tensor]) -> tuple[list[str], list[str], list[str]]:
    """Load state_dict skipping shape-mismatched tensors (e.g. v4 -> v5 vocoder head transfer)."""
    cur = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in sd.items():
        if k in cur and cur[k].shape == v.shape:
            filtered[k] = v
        elif k in cur:
            skipped.append(f"{k}: ckpt{tuple(v.shape)}!=model{tuple(cur[k].shape)}")
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    return missing, unexpected, skipped


@torch.no_grad()
def calibrate_and_apply_smoothquant(
    ac: XsrAcousticModel,
    voc: XsrVocos | None,
    dl: DataLoader,
    device: torch.device,
    *,
    n_batches: int = 16,
    alpha: float = 0.5,
) -> dict[str, int]:
    """Collect per-channel activation maxes on calibration batches and apply offline SmoothQuant folding."""
    ac_was_train = ac.training
    ac.eval()
    voc_was_train = voc.training if voc is not None else False
    if voc is not None:
        voc.eval()

    act_max_ac: dict[str, torch.Tensor] = {}
    act_max_voc: dict[str, torch.Tensor] = {}
    hooks = []

    def _register(mod: nn.Module, store: dict[str, torch.Tensor]) -> None:
        for name, m in mod.named_modules():
            if isinstance(m, nn.Linear) and name.endswith((".w1", ".qkv", ".pw1")):
                def _hook(_m, inp, _out, key=name, dst=store):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x = inp[0].detach().float().abs()
                    mx = x.reshape(-1, x.shape[-1]).amax(dim=0)
                    dst[key] = torch.maximum(dst[key], mx) if key in dst else mx
                hooks.append(m.register_forward_hook(_hook))

    _register(ac, act_max_ac)
    if voc is not None:
        _register(voc, act_max_voc)

    try:
        for bi, batch in enumerate(dl):
            if bi >= n_batches:
                break
            phone_ids = batch["phone_ids"].to(device)
            phone_lens = batch["phone_lens"].to(device)
            spk = batch["speaker_ids"].to(device)
            durs_100 = batch["durs_100"].to(device)
            clause_plans = batch["clause_plans"].to(device)
            log_f0_z = batch["log_f0_z"].to(device)
            vuv = batch["vuv"].to(device)
            log_e_z = batch["log_e_z"].to(device)
            ap_4band = batch["ap_4band"].to(device)
            f0_hz = batch["f0_hz"].to(device)
            mel_gt = batch["mel"].to(device)
            out = ac(
                phone_ids, phone_lens, spk,
                durs_100=durs_100, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                clause_plan=clause_plans, chunk=8, text_chunk=16, prosody_temp=0.0,
            )
            if voc is not None:
                T_c = min(128, mel_gt.shape[1], out["mel_raw"].shape[1])
                vp = torch.stack([log_f0_z[:, :T_c], vuv[:, :T_c], log_e_z[:, :T_c]], dim=-1)
                _ = voc(mel_gt[:, :T_c], prosody=vp, ap_4band=ap_4band[:, :T_c], f0_hz=f0_hz[:, :T_c], vuv=vuv[:, :T_c])
    finally:
        for h in hooks:
            h.remove()

    folded_ac = apply_smoothquant_fold(ac, act_max_ac, alpha=alpha)
    folded_voc = apply_smoothquant_fold(voc, act_max_voc, alpha=alpha) if voc is not None else 0
    if ac_was_train:
        ac.train()
    if voc is not None and voc_was_train:
        voc.train()
    print(f"[SmoothQuant] Folded {folded_ac} acoustic & {folded_voc} vocoder LN->Linear pairs (alpha={alpha})", flush=True)
    return {"acoustic_folded": folded_ac, "vocoder_folded": folded_voc}


def write_training_health_receipt(
    out_dir: Path,
    *,
    step: int,
    stage: int,
    preset: str,
    vocos_preset: str,
    qat: bool,
    qat_vocos: bool,
    smoothquant_info: dict[str, int] | None,
    elapsed_s: float,
    sps: float,
    window_metrics: dict[str, list[float]],
    balancer: GradientShareBalancer,
    trust: TrustDecayController,
    pause_window: dict[str, list[float]],
    nan_inf_count: int,
) -> Path:
    def _mean(vals: list[float]) -> float | None:
        clean = [v for v in vals if math.isfinite(v)]
        return round(float(sum(clean) / len(clean)), 5) if clean else None

    losses = {k: _mean(v) for k, v in sorted(window_metrics.items())}
    c_ms = _mean(pause_window.get("comma_ms", []))
    s_ms = _mean(pause_window.get("sent_ms", []))
    p_ms = _mean(pause_window.get("para_ms", []))
    mono_ok = None
    if c_ms is not None and s_ms is not None and p_ms is not None:
        mono_ok = (p_ms >= s_ms + 100.0) and (s_ms >= c_ms + 60.0)

    bal_weights = {
        k: round(float(w), 6)
        for k in sorted(balancer.shares)
        if (w := balancer.weight(k)) is not None
    }
    healthy = (
        nan_inf_count == 0
        and (losses.get("loss_g") is not None and math.isfinite(losses["loss_g"]))
    )

    receipt = {
        "schema": "xsr.training_health/v5",
        "step": int(step),
        "stage": int(stage),
        "preset": preset,
        "vocos_preset": vocos_preset,
        "qat": bool(qat),
        "qat_vocos": bool(qat_vocos),
        "smoothquant_folded": smoothquant_info or {"acoustic_folded": 0, "vocoder_folded": 0},
        "elapsed_s": round(elapsed_s, 2),
        "steps_per_sec": round(sps, 3),
        "healthy": bool(healthy),
        "nan_inf_count": int(nan_inf_count),
        "losses": losses,
        "pcgrad": {
            "cos_aux_speech": losses.get("pcgrad/cos_aux_speech"),
            "aux_ratio_post": losses.get("pcgrad/aux_ratio_post"),
            "pcgrad_projected_rate": losses.get("pcgrad/pcgrad_projected"),
            "aux_norm_clipped_rate": losses.get("pcgrad/aux_norm_clipped"),
        },
        "hpl_v5_diagnostics": {
            k: v for k, v in losses.items()
            if k.startswith(("hpl/", "tract/"))
        },
        "trust_alphas": {k: round(float(v), 4) for k, v in sorted(trust.state_dict().items())},
        "balancer_shares": {k: round(float(v), 4) for k, v in sorted(balancer.shares.items())},
        "balancer_weights": bal_weights,
        "pause_hierarchy_ms": {
            "comma_ms": c_ms,
            "sent_ms": s_ms,
            "para_ms": p_ms,
            "monotonic_ok": mono_ok,
        },
    }
    latest = out_dir / "training_health_receipt.json"
    tmp = out_dir / "training_health_receipt.json.tmp"
    payload = json.dumps(receipt, indent=2)
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, latest)
    (out_dir / f"training_health_receipt_step{step}.json").write_text(payload, encoding="utf-8")
    return latest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[2, 3], required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--breath-bank", default="")
    ap.add_argument("--refbank", default="", help="Path to train_only refbank_v5.safetensors (or refbank_hvo4.safetensors)")
    ap.add_argument("--exclude-uids", default=DEFAULT_EXCLUDE_UIDS, help="Panel UIDs strictly excluded from training")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--preset",
        default="XSR_V5_48K_STUDIO" if "XSR_V5_48K_STUDIO" in ACOUSTIC_PRESETS else "XSR_V4_48K_STUDIO",
        choices=sorted(ACOUSTIC_PRESETS.keys()),
    )
    ap.add_argument(
        "--vocos-preset",
        default="NSF_VOCOS_48K_V5",
        choices=sorted(VOCOS_PRESETS.keys()),
        help="Vocoder architecture preset (supports NSF_VOCOS_48K_V5 [source_true_v5] & NSF_VOCOS_48K_V4_NOSMOOTH)",
    )
    ap.add_argument("--init-acoustic", default="")
    ap.add_argument("--init-vocoder", default="")
    ap.add_argument("--init-disc", default="", help="Optional warm-start discriminator/critic state across Stage 2/3 DiLoCo rounds")
    ap.add_argument("--warmstart-ckpt", default="", help="Warm-start acoustic checkpoint (enables 2-phase diff-LR)")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.5)
    ap.add_argument("--warmup-new-steps", type=int, default=2_000)
    ap.add_argument("--resume", default="", help="Resume Stage 2/3 checkpoint with full optimizer/disc/balancer/trust state")
    ap.add_argument("--jsr-ckpt", default="")
    ap.add_argument("--jsr-spm", default="")
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--voc-lr", type=float, default=5.0e-5)
    ap.add_argument("--disc-start", type=int, default=3_000)
    ap.add_argument("--multi-sentence-prob", type=float, default=0.50)
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--route-b-frames", type=int, default=320)
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--aux-max-ratio", type=float, default=0.10, help="PCGrad hard ceiling ||g_aux|| <= ratio * ||g_speech||")
    ap.add_argument("--balancer-every", type=int, default=16, help="GradientShareBalancer measurement cadence")
    ap.add_argument("--deficit-update-every", type=int, default=1_000, help="DeficitShareController update cadence")
    ap.add_argument("--trust-update-every", type=int, default=2_000, help="TrustDecayController update cadence")
    ap.add_argument("--two-draw-every", type=int, default=2, help="Run 2-seed diversity vocoder pass every N steps")
    ap.add_argument("--freerun-temp", type=float, default=0.80)
    ap.add_argument("--r1-gamma", type=float, default=1.0, help="R1 gradient penalty strength for ConditionalProsodyCritics")
    ap.add_argument("--qat", action="store_true", help="Enable Mixed-Precision INT8 QAT on acoustic")
    ap.add_argument("--qat-vocos", action="store_true", help="Enable Hybrid Trunk-INT8 QAT on vocoder")
    ap.add_argument("--smoothquant-fold", action="store_true", help="Apply offline SmoothQuant LN->Linear fold before QAT")
    ap.add_argument("--smoothquant-alpha", type=float, default=0.5)
    ap.add_argument("--smoothquant-calib-batches", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=2_500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--no-preload", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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
    wh = cmvn["prosody_whitening"]

    exclude_uids: set[str] = set()
    if args.exclude_uids and os.path.exists(args.exclude_uids):
        exclude_uids = {ln.strip() for ln in Path(args.exclude_uids).read_text(encoding="utf-8").splitlines() if ln.strip()}

    ac_cfg = ACOUSTIC_PRESETS[args.preset]
    ac = XsrAcousticModel(ac_cfg).to(device)

    use_diff_lr = bool(args.warmstart_ckpt)
    load_warmstart = bool(args.warmstart_ckpt and os.path.exists(args.warmstart_ckpt) and not args.resume)
    init_ac_path = args.warmstart_ckpt if load_warmstart else args.init_acoustic
    if init_ac_path and os.path.exists(init_ac_path) and not args.resume:
        ck = torch.load(init_ac_path, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("acoustic", ck.get("model", ck)))
        missing, unexpected, skipped = _load_state_shape_safe(ac, sd)
        tag = "warmstart" if load_warmstart else "init_acoustic"
        print(f"[S{args.stage}-v5] Loaded {tag} {init_ac_path} (missing={len(missing)}, unexp={len(unexpected)}, skipped={len(skipped)})", flush=True)

    ac.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    ac.set_prosody_whitening(wh)

    # Dataset & DataLoader (initialized before SmoothQuant so calibration can run cleanly!)
    breath_bank = RealBreathRoomBank(args.breath_bank)
    ds = MultiSentenceJennyDatasetV5(
        str(cache_dir / "manifest_train.jsonl"),
        args.align_json,
        breath_bank,
        wh=wh,
        cache_dir=cache_dir,
        exclude_uids=exclude_uids,
        multi_sentence_prob=args.multi_sentence_prob,
        max_frames=args.max_frames,
        pt_dropout=0.25,
        load_wav=(args.stage == 3),
        preload_ram=not args.no_preload,
    )
    sampler = BucketBatchSampler(ds, batch_size=args.batch_size, seed=args.seed)
    dl = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate_v5,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    # Stage 3 Vocoder setup (explicitly supports NSF_VOCOS_48K_V5 and NSF_VOCOS_48K_V4_NOSMOOTH!)
    voc: XsrVocos | None = None
    voc_ema: XsrVocos | None = None
    wav_disc: TriDiscriminatorV4 | None = None
    lvl4_voc: LivingVoiceVocoderLossV4 | None = None
    ms_mel_loss: MultiScaleMelLoss | None = None
    hpl_v5: HplV5ProductionLoss | None = None
    tract_loss: VocalTractNasalFormantLoss | None = None
    wavlm: FrozenWavLMCritic | None = None
    jsr_critic: JsrWaveformCriticV4 | None = None

    if args.stage == 3:
        vcfg = VOCOS_PRESETS[args.vocos_preset]
        voc = XsrVocos(vcfg).to(device)
        if args.init_vocoder and os.path.exists(args.init_vocoder) and not args.resume:
            vck = torch.load(args.init_vocoder, map_location="cpu", weights_only=False)
            voc_sd = vck.get("vocoder_ema", vck.get("vocoder", vck.get("ema", vck.get("model", vck))))
            vm, vu, vs = _load_state_shape_safe(voc, voc_sd)
            print(
                f"[S3-v5] Loaded vocoder {args.init_vocoder} into preset={args.vocos_preset} "
                f"(source_true_v5={voc.source_true_v5}, no_quiet_smooth={voc.no_quiet_smooth}) "
                f"(missing={len(vm)}, unexp={len(vu)}, shape_skipped={len(vs)})",
                flush=True,
            )
        voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
        wav_disc = TriDiscriminatorV4(sr=vcfg.sample_rate).to(device)
        lvl4_voc = LivingVoiceVocoderLossV4(sr=vcfg.sample_rate, hop=vcfg.hop_samples, win=vcfg.win_samples).to(device)
        ms_mel_loss = MultiScaleMelLoss(V2_48K).to(device)
        hpl_v5 = HplV5ProductionLoss(sr=vcfg.sample_rate, hop=vcfg.hop_samples, win=vcfg.win_samples, n_fft=vcfg.fft_size).to(device)
        tract_loss = VocalTractNasalFormantLoss(sr=vcfg.sample_rate, n_fft=vcfg.fft_size, hop=vcfg.hop_samples, win=vcfg.win_samples).to(device)
        if not args.no_wavlm:
            wavlm = FrozenWavLMCritic(model_name=args.wavlm_model).to(device)
            print(f"[S3-v5] Loaded FrozenWavLMCritic ({args.wavlm_model})", flush=True)
        if args.jsr_ckpt and args.jsr_spm:
            assert os.path.exists(args.jsr_ckpt) and os.path.exists(args.jsr_spm), "Missing --jsr-ckpt or --jsr-spm!"
            jsr_critic = JsrWaveformCriticV4(args.jsr_ckpt, args.jsr_spm).to(device)
            print("[S3-v5] Wired-in Differentiable JsrWaveformCriticV4 (JSR-CTC + Speech LPIPS)", flush=True)

    # Optional offline SmoothQuant folding BEFORE QAT (0 Rust FLOPs!)
    smoothquant_info = None
    if args.smoothquant_fold and not args.resume:
        smoothquant_info = calibrate_and_apply_smoothquant(
            ac, voc, dl, device,
            n_batches=args.smoothquant_calib_batches,
            alpha=args.smoothquant_alpha,
        )

    if args.qat:
        q_names = apply_int8_qat(ac, is_vocos=False, postnet_layers=0, v4_mixed_precision=True)
        print(f"[S{args.stage}-v5] Enabled Mixed-Precision INT8 QAT on {len(q_names)} acoustic layers", flush=True)
    if args.qat_vocos and voc is not None:
        qv_names = apply_int8_qat(voc, is_vocos=True, postnet_layers=0, v4_mixed_precision=True)
        print(f"[S3-v5] Enabled Hybrid Trunk-INT8 QAT on {len(qv_names)} vocoder layers (head/exc FP32!)", flush=True)

    ac_ema = copy.deepcopy(ac).eval()
    for p in ac_ema.parameters():
        p.requires_grad_(False)
    if voc is not None:
        voc_ema = copy.deepcopy(voc).eval()
        for p in voc_ema.parameters():
            p.requires_grad_(False)

    # Channel weights for PackProsodyFlow: [log_f0_z(4): 3.0, vuv_z(4): 1.2, log_e_z(4): 1.5, ap_z(16): 0.35]
    pros_ch_weights = torch.tensor([3.0] * 4 + [1.2] * 4 + [1.5] * 4 + [0.35] * 16, device=device, dtype=torch.float32)

    # HVO-4 HumanNormDistance + FreeRunProsodyLoss + ConditionalProsodyCritics
    hnd = HumanNormDistance(queue_size=512, min_pool=4).to(device)
    if args.refbank and os.path.exists(args.refbank) and args.refbank.endswith(".safetensors"):
        ref_bank = ReferenceBank.load(args.refbank, verify=True)
        hnd = HumanNormDistance.from_bank(ref_bank, queue_size=512).to(device)
        print(
            f"[S{args.stage}-v5] Loaded verified train_only ReferenceBank ({len(hnd.keys())} keys, "
            f"sha256={ref_bank.meta.get('sha256', '')[:16]})",
            flush=True,
        )
    elif args.refbank:
        print(f"[S{args.stage}-v5] WARNING: --refbank {args.refbank} not a .safetensors ReferenceBank; FreeRunProsodyLoss inactive until bank built", flush=True)

    freerun_pros_loss = FreeRunProsodyLoss(hnd, temp=args.freerun_temp).to(device)
    cond_pros_critics = ConditionalProsodyCritics(in_ch=3, width=96).to(device)

    # Legacy P5/P6 critics (Prosody-D + Mel-Delta PatchGAN + ArticulationRhythmLossV4)
    pros_disc = MultiScaleProsodyDiscriminatorV4(in_ch=8).to(device)
    mel_disc = MultiScaleMelDeltaPatchGAN().to(device)
    art_loss = ArticulationRhythmLossV4().to(device)

    if args.init_disc and os.path.exists(args.init_disc) and not args.resume:
        dck = torch.load(args.init_disc, map_location="cpu", weights_only=False)
        loaded_d = []
        for k, mod in (
            ("pros_disc", pros_disc),
            ("mel_disc", mel_disc),
            ("cond_pros_critics", cond_pros_critics),
        ):
            if k in dck and isinstance(dck[k], dict):
                mod.load_state_dict(dck[k], strict=False)
                loaded_d.append(k)
        if wav_disc is not None:
            wsd = dck.get("wav_disc", dck.get("disc"))
            if isinstance(wsd, dict):
                wav_disc.load_state_dict(wsd, strict=False)
                loaded_d.append("wav_disc")
        if loaded_d:
            print(f"[S{args.stage}-v5] Warm-started critics {loaded_d} from {args.init_disc}", flush=True)

    # Unified Anti-Goodhart TrustDecayController across HPL-v5 families + tract_nasal
    trust_families = tuple(HplV5ProductionLoss.FAMILY_WEIGHTS.keys()) + ("tract_nasal",)
    trust_ctrl = TrustDecayController(trust_families)
    if hpl_v5 is not None:
        hpl_v5.trust = trust_ctrl

    # HVO-4 GradientShareBalancer + DeficitShareController (MultiScaleMelLoss INSIDE the balancer!)
    shares = {
        # Anchor m_post (stochastic FlowMelRefiner output — NO pointwise l_mel_post!)
        "mel_adv": 0.35,
        "art": 0.65,
        # Anchor p_fr (free-running prosody & timing)
        "fr_dhnd": 0.65,
        "fr_pros_critic": 0.35,
        # Anchor y_tf (Route A aligned waveform — MultiScaleMelLoss balanced directly alongside physics & GAN!)
        "ms_mel": 0.35,
        "lvl4_voc": 0.27,
        "wav_adv": 0.18,
        "jsr_feat": 0.20,
        # Anchor y_fr (Route B free-running waveform)
        "fr_wav_adv": 0.15,
        "fr_jsr_ctc": 0.35,
        "fr_wavlm": 0.28,
        "fr_hpl": 0.22,
    }
    anchor_of = {
        "mel_adv": "m_post",
        "art": "m_post",
        "fr_dhnd": "p_fr",
        "fr_pros_critic": "p_fr",
        "ms_mel": "y_tf",
        "lvl4_voc": "y_tf",
        "wav_adv": "y_tf",
        "jsr_feat": "y_tf",
        "fr_wav_adv": "y_fr",
        "fr_jsr_ctc": "y_fr",
        "fr_wavlm": "y_fr",
        "fr_hpl": "y_fr",
    }
    # Calibrated to natural acoustic/waveform anchor L2 grad norms so adversarial terms never overpower structural losses!
    ref_norm = {"m_post": 0.25, "p_fr": 0.20, "y_tf": 0.35, "y_fr": 0.25}
    balancer = GradientShareBalancer(shares, anchor_of, ref_norm=ref_norm, ema=0.98, every=args.balancer_every, max_weight=6.0)
    deficit_ctrl = DeficitShareController(balancer, lo=0.5, hi=2.5, rate=0.2)

    # Optimizers & Schedulers
    if use_diff_lr:
        new_prefixes = ("bidir_clause_enc.", "clause_plan_flow.", "prosody_flow.", "flow_refiner.", "rate_txt_proj.", "rate_dec_proj.")
        trunk_params = [p for n, p in ac.named_parameters() if p.requires_grad and not n.startswith(new_prefixes)]
        new_params = [p for n, p in ac.named_parameters() if p.requires_grad and n.startswith(new_prefixes)]
        g_params = [
            {"params": trunk_params, "lr": args.lr},
            {"params": new_params, "lr": args.lr},
        ]
    else:
        g_params = [{"params": ac.parameters(), "lr": args.lr}]
    if voc is not None:
        g_params.append({"params": voc.parameters(), "lr": args.voc_lr})
    opt_g = torch.optim.AdamW(g_params, betas=(0.8, 0.98), weight_decay=1e-4)

    d_params = list(pros_disc.parameters()) + list(mel_disc.parameters()) + list(cond_pros_critics.parameters())
    if wav_disc is not None:
        d_params += list(wav_disc.parameters())
    opt_d = torch.optim.AdamW(d_params, lr=max(args.lr, args.voc_lr) * 1.1, betas=(0.8, 0.99), weight_decay=1e-4)

    def _lr_mult(st: int) -> float:
        warm = min(1500, max(1, args.steps // 10))
        if st < warm:
            return float(st + 1) / float(warm)
        prog = min(1.0, (st - warm) / max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_mult_trunk(st: int) -> float:
        base = _lr_mult(st)
        return base * (0.15 if st < args.warmup_new_steps else float(args.backbone_lr_mult))

    def _lr_mult_new(st: int) -> float:
        base = _lr_mult(st)
        return base * (1.50 if st < args.warmup_new_steps else 1.0)

    if use_diff_lr:
        lr_lambdas = [_lr_mult_trunk, _lr_mult_new] + ([_lr_mult] if voc is not None else [])
        sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambdas)
    else:
        sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_mult)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_mult)

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        ac.load_state_dict(rck["acoustic"], strict=False)
        if "ema" in rck:
            ac_ema.load_state_dict(rck["ema"], strict=False)
        if voc is not None and "vocoder" in rck:
            voc.load_state_dict(rck["vocoder"], strict=False)
        if voc_ema is not None and "vocoder_ema" in rck:
            voc_ema.load_state_dict(rck["vocoder_ema"], strict=False)
        for key, mod in (
            ("pros_disc", pros_disc),
            ("mel_disc", mel_disc),
            ("cond_pros_critics", cond_pros_critics),
            ("hnd", hnd),
        ):
            if key in rck:
                mod.load_state_dict(rck[key], strict=False)
        if wav_disc is not None and "wav_disc" in rck:
            wav_disc.load_state_dict(rck["wav_disc"], strict=False)
        if "balancer" in rck:
            balancer.load_state_dict(rck["balancer"])
        if "trust_alphas" in rck:
            trust_ctrl.load_state_dict(rck["trust_alphas"])
        for key, obj in (("opt_g", opt_g), ("opt_d", opt_d), ("sched_g", sched_g), ("sched_d", sched_d)):
            if key in rck:
                obj.load_state_dict(rck[key])
        if lvl4_voc is not None and "lvl4_lambdas" in rck:
            lvl4_voc.physics.lambdas.update(rck["lvl4_lambdas"])
        if lvl4_voc is not None and "lvl4_ema_norms" in rck:
            lvl4_voc.balancer.ema_norms.update(rck["lvl4_ema_norms"])
        start_step = int(rck.get("step", 0))
        print(f"[S{args.stage}-v5] Resumed from {args.resume} at step {start_step}", flush=True)

    print(
        f"[S{args.stage}-v5] Training {args.preset} ({sum(p.numel() for p in ac.parameters()):,} ac params)"
        + (f" + {args.vocos_preset} ({sum(p.numel() for p in voc.parameters()):,} voc params)" if voc is not None else "")
        + f" | multi_sent={args.multi_sentence_prob} | qat={args.qat}/{args.qat_vocos} | device={device} bs={args.batch_size}x{args.grad_accum}",
        flush=True,
    )

    step = start_step
    micro = 0
    t0 = time.time()
    log_f = open(out_dir / f"train_stage{args.stage}_v5.jsonl", "a", encoding="utf-8")
    elastics = [8, 16, 32, 0]
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)

    window_metrics: dict[str, list[float]] = defaultdict(list)
    pause_window: dict[str, list[float]] = defaultdict(list)
    psi_ema: dict[str, float] = {}
    prev_guard_mel: float | None = None
    prev_family_losses: dict[str, float] = {}
    nan_inf_count = 0

    while step < args.steps:
        for batch in dl:
            if step >= args.steps:
                break
            phone_ids = batch["phone_ids"].to(device, non_blocking=True)
            phone_lens = batch["phone_lens"].to(device, non_blocking=True)
            spk = batch["speaker_ids"].to(device, non_blocking=True)
            durs_100 = batch["durs_100"].to(device, non_blocking=True)
            clause_plans = batch["clause_plans"].to(device, non_blocking=True)
            mel_gt = batch["mel"].to(device, non_blocking=True)
            f0_hz = batch["f0_hz"].to(device, non_blocking=True)
            log_f0_z = batch["log_f0_z"].to(device, non_blocking=True)
            vuv = batch["vuv"].to(device, non_blocking=True)
            log_e_z = batch["log_e_z"].to(device, non_blocking=True)
            ap_4band = batch["ap_4band"].to(device, non_blocking=True)
            mel_lens = batch["mel_lens"].to(device, non_blocking=True)
            texts = batch["texts"]
            wav_gt = batch["wav"].to(device, non_blocking=True) if "wav" in batch else None

            B, T_max, _ = mel_gt.shape
            mel_mask = torch.arange(T_max, device=device)[None] < mel_lens[:, None]
            mel_gt_norm = ac.cmvn(mel_gt)
            t25_max = T_max // 4
            tok_w, pack_w = build_token_and_pack_weights(phone_ids, durs_100, t25_max)

            tc_choice = random.choice(elastics)
            dec_chunk = random.choice([4, 8, 16, 0])
            is_first_micro = (micro % args.grad_accum == 0)
            use_disc = step >= args.disc_start
            use_pred_pros_a = (args.stage == 3) and (random.random() < 0.20)
            do_two_draw = (args.stage == 3) and is_first_micro and (step % max(1, args.two_draw_every) == 0)
            # Natural speaking-rate conditioning on 25% of Stage 2/3 aligned batches (trains rate_txt_proj & rate_dec_proj while keeping speed=1.0 exact 0.0!)
            dur_scale_a = 1.0
            if getattr(ac.cfg, "rate_aware_elastic", False) and random.random() < 0.25:
                avg_fpp = float(mel_lens.float().sum().item()) / max(float(phone_lens.float().sum().item()), 1.0)
                dur_scale_a = max(0.72, min(1.38, avg_fpp / 7.4))

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                # ---------------------------------------------------------------
                # 1. Teacher-Forced / Decoupled Forward (ZERO pointwise l_mel_post on FlowMelRefiner!)
                # ---------------------------------------------------------------
                out_a = ac(
                    phone_ids, phone_lens, spk,
                    durs_100=durs_100, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                    clause_plan=clause_plans, dur_scale=dur_scale_a, chunk=dec_chunk, text_chunk=tc_choice,
                    return_balancer=True, use_pred_prosody=use_pred_pros_a, prosody_temp=0.80,
                )
                T_a = min(T_max, out_a["mel_pre_norm"].shape[1])
                m_a = mel_mask[:, :T_a]
                m_a3 = m_a.float().unsqueeze(-1)
                t25_a = T_a // 4

                # Coarse deterministic mel anchor ONLY (FlowMelRefiner is NEVER pulled with pointwise l_mel_post!)
                l_mel_pre = (F.l1_loss(out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), reduction="none").mean(dim=-1) * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)
                l_seam = pack_seam_continuity_loss(out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), seam_weight=4.0, mask=m_a)

                # Flow Matching Objectives: ClausePlan + Duration + Prosody + 2-Step Shortcut FlowMelRefiner
                l_plan = ac.clause_plan_flow.cfm_loss(out_a["h_txt_pre_plan"], clause_plans, out_a["txt_pad"]) if ac.clause_plan_flow is not None else mel_gt.new_zeros(())
                log_dur_tgt = torch.log1p(durs_100.float())
                l_dur_cfm = ac.dur_flow.cfm_loss(out_a["h_txt"], log_dur_tgt, out_a["txt_pad"], token_weights=tok_w)

                # Pause-hierarchy monotonicity hinge (para >= sent + 0.15s >= comma + 0.10s) + ODE duration calibration
                dur_ode_det = ac.dur_flow.sample(out_a["h_txt"], out_a["txt_pad"], temp=0.0, seed=None)
                valid_tok = (~out_a["txt_pad"]).float()
                pred_d_det = torch.expm1(dur_ode_det.float().clamp(min=-2.0, max=4.4)).clamp(min=0.0, max=80.0) * valid_tok
                l_pause_mono, pause_stats = pause_hierarchy_monotonicity_hinge(pred_d_det, phone_ids, out_a["txt_pad"])
                for pk, pv in pause_stats.items():
                    pause_window[pk].append(pv)

                gt_d_tok = durs_100.float() * valid_tok
                l_dur_tok_cal = (F.smooth_l1_loss(pred_d_det, gt_d_tok, reduction="none", beta=1.0) * valid_tok).sum() / valid_tok.sum().clamp(min=1.0)
                l_pause_ord = l_pause_mono + 4.0 * F.smooth_l1_loss(pred_d_det.sum(dim=-1) / 100.0, gt_d_tok.sum(dim=-1) / 100.0, beta=0.10) + 0.35 * l_dur_tok_cal

                pros_tgt_pack = build_whitened_prosody_pack(ac, log_f0_z, vuv, log_e_z, ap_4band, t25_a)
                l_pros_cfm = ac.prosody_flow.cfm_loss(
                    out_a["x_25"][:, :t25_a],
                    pros_tgt_pack,
                    out_a["pad_25"][:, :t25_a],
                    pack_weights=pack_w[:, :t25_a],
                    channel_weights=pros_ch_weights,
                    delta_curv_weight=0.25,
                )

                # FlowMelRefiner supervised strictly via OT-CFM + 2-step dyadic shortcut (+ MelDeltaPatchGAN + vocoder!)
                l_flow_mel = ac.flow_refiner.cfm_loss(
                    out_a["mel_pre_norm"][:, :T_a],
                    mel_gt_norm[:, :T_a],
                    out_a["h_up"][:, :T_a],
                    m_a,
                    film_cond=out_a.get("film_cond")[:, :T_a] if out_a.get("film_cond") is not None else None,
                    shortcut_weight=1.0,
                )

                mel_post_anchor = out_a["mel_post_norm"][:, :T_a]
                l_art, _ = art_loss(mel_post_anchor.float(), mel_gt_norm[:, :T_a].float(), mask=m_a)

                # Deterministic ODE F0/VUV anchor (every 4th step, once per optimizer step)
                l_det_f0 = mel_gt.new_zeros(())
                if step % 4 == 0 and is_first_micro:
                    p_det = ac.prosody_flow.sample(out_a["x_25"][:, :t25_a], out_a["pad_25"][:, :t25_a], temp=0.0, seed=None)
                    f0_d, vuv_dl, _, _ = ac._unwhiten_v4_prosody(p_det)
                    vm_d = ((vuv[:, :T_a] > 0.5) & m_a).float()
                    l_det_f0 = (F.smooth_l1_loss(f0_d.reshape(B, T_a).float(), log_f0_z[:, :T_a].float(), reduction="none", beta=0.5) * vm_d).sum() / vm_d.sum().clamp(min=1.0)
                    l_det_f0 = l_det_f0 + 0.5 * (F.binary_cross_entropy_with_logits(vuv_dl.reshape(B, T_a).float(), vuv[:, :T_a].float(), reduction="none") * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)

                # Route C: Streaming consistency (full-context teacher -> elastic streaming distillation)
                l_mcr = mel_gt.new_zeros(())
                if tc_choice != 0 and step % 4 == 0 and is_first_micro:
                    with torch.no_grad():
                        out_full = ac(
                            phone_ids, phone_lens, spk, durs_100=durs_100,
                            log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                            clause_plan=clause_plans, chunk=0, text_chunk=0, prosody_temp=0.0,
                        )
                    l_mcr = (F.l1_loss(out_a["mel_pre_norm"][:, :T_a].float(), out_full["mel_pre_norm"][:, :T_a].float(), reduction="none").mean(dim=-1) * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)

                # ---------------------------------------------------------------
                # 2. HVO-4 Free-Running Prosody & Timing Pass (`FreeRunProsodyLoss` + `ConditionalProsodyCritics`)
                # ---------------------------------------------------------------
                l_fr_dhnd, fr_dhnd_diag, fr_pros_out = freerun_pros_loss(ac, phone_ids, phone_lens, spk)
                for dk, dv in fr_dhnd_diag.items():
                    if dk.startswith("psi/"):
                        psi_ema[dk[4:]] = 0.95 * psi_ema.get(dk[4:], dv) + 0.05 * dv
                l_pause_fr, _ = pause_hierarchy_monotonicity_hinge(fr_pros_out["pred_durs"], phone_ids, out_a["txt_pad"])
                l_pause_ord = l_pause_ord + 0.5 * l_pause_fr

                # 100 Hz [B, 3, T] tracks & conditioning for ConditionalProsodyCritics
                T_fr = fr_pros_out["log_f0"].shape[1]
                fr_lf0_z = (fr_pros_out["log_f0"] - ac.wh_lf0_mean) / ac.wh_lf0_std
                fr_le_z = (fr_pros_out["log_e"] - ac.wh_le_mean) / ac.wh_le_std
                cpros_fake = torch.stack([fr_lf0_z, fr_pros_out["vuv"], fr_le_z], dim=1)  # [B, 3, T_fr]
                cpros_fake_mask = (torch.arange(T_fr, device=device)[None] < fr_pros_out["len_100"][:, None]).float()
                cpros_fake_cond = _build_cond_batch(phone_ids, phone_lens, fr_pros_out["pred_durs"], T_fr, device)

                cpros_real = torch.stack([log_f0_z[:, :T_a].float(), vuv[:, :T_a].float(), log_e_z[:, :T_a].float()], dim=1)
                cpros_real_mask = m_a.float()
                cpros_real_cond = _build_cond_batch(phone_ids, phone_lens, durs_100.float(), T_a, device)

                # Legacy 8-ch prosody & masked mel for Prosody-D and MelDeltaPatchGAN
                def _pack_pros8(lf0: torch.Tensor, vv: torch.Tensor, le: torch.Tensor, ap4: torch.Tensor) -> torch.Tensor:
                    df0 = F.pad(lf0[:, 1:] - lf0[:, :-1], (1, 0))
                    p8 = torch.cat([lf0.unsqueeze(-1), df0.unsqueeze(-1), vv.clamp(0.02, 0.98).unsqueeze(-1), le.unsqueeze(-1), ap4.clamp(0.02, 0.98)], dim=-1)
                    return p8 * m_a3

                pros8_real = _pack_pros8(log_f0_z[:, :T_a], vuv[:, :T_a], log_e_z[:, :T_a], ap_4band[:, :T_a])
                pros8_fake = _pack_pros8(
                    out_a["f0_pred"][:, :T_a].float(),
                    torch.sigmoid(out_a["vuv_logit"][:, :T_a].float()),
                    out_a["e_pred"][:, :T_a].float(),
                    out_a["ap_pred"][:, :T_a].float(),
                )
                mel_real_m = mel_gt_norm[:, :T_a] * m_a3
                mel_fake_m = mel_post_anchor * m_a3

                # ---------------------------------------------------------------
                # 3. Stage 3 E2E Waveform: Route A (Aligned + HPL-v5 + Tract + PCGrad) & Route B (Free-Running)
                # ---------------------------------------------------------------
                l_ms_mel = mel_gt.new_zeros(())
                l_lvl4_a = mel_gt.new_zeros(())
                l_hpl_a = mel_gt.new_zeros(())
                l_tract_a = mel_gt.new_zeros(())
                l_jsr_feat = mel_gt.new_zeros(())
                l_jsr_ctc = mel_gt.new_zeros(())
                l_fr_wavlm = mel_gt.new_zeros(())
                l_fr_hpl = mel_gt.new_zeros(())
                l_wavlm_a = mel_gt.new_zeros(())
                wav_real_crop = wav_syn_a = wav_free_b = wav_ref_b = None
                diag_hpl_a: dict[str, torch.Tensor] = {}
                diag_tract_a: dict[str, torch.Tensor] = {}

                if (
                    args.stage == 3
                    and voc is not None
                    and wav_gt is not None
                    and lvl4_voc is not None
                    and ms_mel_loss is not None
                    and hpl_v5 is not None
                    and tract_loss is not None
                ):
                    use_gt_voc_a = use_pred_pros_a or (step % 3 == 0)
                    cf_a = min(128, int(mel_lens.min().item()), T_a)
                    cf_a = max(32, (cf_a // 4) * 4)
                    n_s = (cf_a - 1) * 480 + 1920
                    mel_crops, vp_crops, va_crops, f0_crops, vuv_crops, wav_r_crops = [], [], [], [], [], []
                    for b in range(B):
                        valid_b = min(int(mel_lens[b].item()), T_a)
                        s0_b = random.randint(0, max(0, valid_b - cf_a))
                        e0_b = s0_b + cf_a
                        if use_gt_voc_a:
                            mc = mel_gt[b, s0_b:e0_b]
                            vp = torch.stack([log_f0_z[b, s0_b:e0_b], vuv[b, s0_b:e0_b], log_e_z[b, s0_b:e0_b]], dim=-1)
                            va = ap_4band[b, s0_b:e0_b]
                            f0_b_a = f0_hz[b, s0_b:e0_b]
                            vuv_b_a = vuv[b, s0_b:e0_b]
                        else:
                            mc = out_a["mel_raw"][b, s0_b:e0_b]
                            vp = out_a["vocoder_prosody"][b, s0_b:e0_b]
                            va = out_a["vocoder_ap"][b, s0_b:e0_b]
                            f0_b_a = f0_hz[b, s0_b:e0_b]
                            vuv_b_a = vuv[b, s0_b:e0_b]
                        s0_s = s0_b * 480
                        wr = wav_gt[b, s0_s : s0_s + n_s]
                        if wr.shape[-1] < n_s:
                            wr = F.pad(wr, (0, n_s - wr.shape[-1]))
                        mel_crops.append(mc)
                        vp_crops.append(vp)
                        va_crops.append(va)
                        f0_crops.append(f0_b_a)
                        vuv_crops.append(vuv_b_a)
                        wav_r_crops.append(wr)

                    mel_a_b = torch.stack(mel_crops, dim=0)
                    vp_a = torch.stack(vp_crops, dim=0)
                    va_a = torch.stack(va_crops, dim=0)
                    f0_voc_a = torch.stack(f0_crops, dim=0)
                    vuv_voc_a = torch.stack(vuv_crops, dim=0)
                    wav_real_crop = torch.stack(wav_r_crops, dim=0)

                    seed1 = (args.seed + step * 31 + micro) & 0x7FFFFFFF
                    seed2 = (seed1 ^ 0x5A5A5A5A) + 1337
                    wav_syn_a = voc(mel_a_b, prosody=vp_a, ap_4band=va_a, f0_hz=f0_voc_a, vuv=vuv_voc_a, seed=seed1)
                    Sm = min(wav_real_crop.shape[-1], wav_syn_a.shape[-1])
                    wav_real_crop, wav_syn_a = wav_real_crop[:, :Sm], wav_syn_a[:, :Sm]

                    wav_syn_a_s2 = None
                    if do_two_draw:
                        wav_syn_a_s2 = voc(mel_a_b, prosody=vp_a, ap_4band=va_a, f0_hz=f0_voc_a, vuv=vuv_voc_a, seed=seed2)[:, :Sm]

                    l_lvl4_a, _ = lvl4_voc(
                        wav_real_crop, wav_syn_a, f0_voc_a, vuv_voc_a,
                        v4_aux=voc._last_v3_aux, anchor=voc._last_anchor, update_dual=(step >= 500),
                    )
                    # MultiScaleMelLoss is now balanced inside GradientShareBalancer (ZERO 35x drowning!)
                    l_ms_mel = ms_mel_loss(wav_syn_a.float(), wav_real_crop.float())

                    uvm_a_s = _unvoiced_sample_mask(vuv_voc_a, Sm, hop=480)
                    l_hpl_a, diag_hpl_a = hpl_v5(
                        wav_syn_a, wav_real_crop,
                        y_pred_seed2=wav_syn_a_s2, vuv=vuv_voc_a, unvoiced_sample_mask=uvm_a_s,
                    )
                    l_tract_a, diag_tract_a = tract_loss(wav_syn_a, wav_real_crop, vuv=vuv_voc_a)

                    if jsr_critic is not None:
                        j_a = jsr_critic(wav_syn_a.float(), wav_real_crop.float(), texts=None)
                        l_jsr_feat = j_a["l_jsr_feat"]

                    # Route B: Full-Span Free-Running Synthesis (unpaired TriDiscV4 + JSR-CTC + WavLM + HPL-v5!)
                    B_rb = min(B, 4)
                    dur_scale_b = random.choice([0.67, 0.80, 1.25]) if (getattr(ac.cfg, "rate_aware_elastic", False) and random.random() < 0.25) else 1.0
                    out_free = ac.forward_closed_loop(
                        phone_ids[:B_rb], phone_lens[:B_rb], spk[:B_rb],
                        chunk=dec_chunk, text_chunk=tc_choice, max_t100=min(T_max, max(400, args.route_b_frames)),
                        dur_scale=dur_scale_b,
                    )
                    Tf = out_free["mel_raw"].shape[1]
                    cf_b = min(args.route_b_frames, Tf)
                    # Prefer bf0 == 0 (70%) so full-span JSR-CTC sees complete utterances frequently!
                    bf0 = 0 if (Tf <= cf_b or random.random() < 0.70) else max(0, Tf - cf_b)
                    bf1 = bf0 + cf_b
                    vp_b = out_free["vocoder_prosody"][:, bf0:bf1]
                    va_b = out_free["vocoder_ap"][:, bf0:bf1]
                    f0_b = torch.exp((vp_b[..., 0].float() * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                    vuv_b = vp_b[..., 1].float().clamp(0.0, 1.0)
                    wav_free_b = voc(
                        out_free["mel_raw"][:, bf0:bf1], prosody=vp_b, ap_4band=va_b, f0_hz=f0_b, vuv=vuv_b, seed=seed1 + 7,
                    )
                    n_sb = wav_free_b.shape[-1]
                    ref_b_list = []
                    for b in range(B_rb):
                        max_s_b = max(n_sb, int(mel_lens[b].item()) * 480)
                        rb0 = random.randint(0, max(0, min(wav_gt.shape[-1], max_s_b) - n_sb))
                        wr_b = wav_gt[b, rb0 : rb0 + n_sb]
                        if wr_b.shape[-1] < n_sb:
                            wr_b = F.pad(wr_b, (0, n_sb - wr_b.shape[-1]))
                        ref_b_list.append(wr_b)
                    wav_ref_b = torch.stack(ref_b_list, dim=0)
                    Sb = min(wav_free_b.shape[-1], wav_ref_b.shape[-1])
                    wav_free_b, wav_ref_b = wav_free_b[:, :Sb], wav_ref_b[:, :Sb]

                    # HPL-v5 on Route B free-running audio (clock texture + optional 2-draw diversity)
                    wav_free_b_s2 = None
                    if do_two_draw:
                        wav_free_b_s2 = voc(
                            out_free["mel_raw"][:, bf0:bf1], prosody=vp_b, ap_4band=va_b, f0_hz=f0_b, vuv=vuv_b, seed=seed2 + 11,
                        )[:, :Sb]
                    uvm_b_s = _unvoiced_sample_mask(vuv_b, Sb, hop=480)
                    l_fr_hpl, _ = hpl_v5(
                        wav_free_b, y_ref=None,
                        y_pred_seed2=wav_free_b_s2, vuv=vuv_b, unvoiced_sample_mask=uvm_b_s,
                    )

                    if wavlm is not None:
                        with torch.no_grad():
                            f_real, _ = wavlm.extract_layers(wav_ref_b.float())
                        f_syn, _ = wavlm.extract_layers(wav_free_b.float())
                        l_fr_wavlm = sum(differentiable_ssl_frechet_distance(fs.float(), fr.float()) for fs, fr in zip(f_syn, f_real)) / max(len(f_syn), 1)
                        l_wavlm_a = wavlm.feature_matching_loss(wav_real_crop.float(), wav_syn_a.float()).float()

                    if jsr_critic is not None and bf0 == 0:
                        ctc_idxs = [b for b in range(B_rb) if int(out_free["len_100"][b].item()) <= cf_b and texts[b].strip()]
                        if ctc_idxs:
                            idx_t = torch.tensor(ctc_idxs, device=device, dtype=torch.long)
                            j_ctc = jsr_critic(
                                wav_free_b.index_select(0, idx_t).float(),
                                wav_gt_48k=None,
                                texts=[texts[b] for b in ctc_idxs],
                                lens_100=out_free["len_100"].index_select(0, idx_t),
                            )
                            l_jsr_ctc = j_ctc["l_jsr_ctc"]

            # ---------------------------------------------------------------
            # 4. Discriminator Micro-Batch Backward (Prosody-D + ConditionalProsodyCritics + Mel-D + TriDiscV4 A & B)
            # ---------------------------------------------------------------
            d_loss_val = 0.0
            if use_disc:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    pr_r = pros_disc(pros8_real.detach())
                    pr_f = pros_disc(pros8_fake.detach())
                    ml_r = mel_disc(mel_real_m.detach())
                    ml_f = mel_disc(mel_fake_m.detach())
                    loss_d = hinge_disc_loss(pr_r, pr_f) + hinge_disc_loss(ml_r, ml_f)

                    # HVO-4 ConditionalProsodyCritics on free-running tracks (+ lazy R1 every 16 steps)
                    cp_r = cond_pros_critics(cpros_real.detach(), cpros_real_cond, cpros_real_mask)
                    cp_f = cond_pros_critics(cpros_fake.detach(), cpros_fake_cond, cpros_fake_mask)
                    l_cp_d, _ = cond_pros_critic_loss(cp_r, cp_f)
                    loss_d = loss_d + l_cp_d
                    if step % 16 == 0 and is_first_micro and args.r1_gamma > 0.0:
                        with torch.autocast(device_type=device.type, enabled=False):
                            l_r1 = cond_pros_r1_penalty(cond_pros_critics, cpros_real.float(), cpros_real_cond.float(), cpros_real_mask.float())
                        loss_d = loss_d + (8.0 * args.r1_gamma) * l_r1

                    # TriDiscriminatorV4 on BOTH Route A (aligned) AND Route B (unpaired free-running!)
                    if wav_disc is not None and wav_real_crop is not None and wav_syn_a is not None:
                        wr_a, wf_a, _, _ = wav_disc(wav_real_crop.detach(), wav_syn_a.detach())
                        loss_d = loss_d + hinge_disc_loss(wr_a, wf_a)
                    if wav_disc is not None and wav_ref_b is not None and wav_free_b is not None:
                        wr_b, wf_b, _, _ = wav_disc(wav_ref_b.detach(), wav_free_b.detach())
                        loss_d = loss_d + 0.5 * hinge_disc_loss(wr_b, wf_b)

                if torch.isfinite(loss_d):
                    (loss_d / args.grad_accum).backward()
                    d_loss_val = float(loss_d.item())
                else:
                    nan_inf_count += 1

            # ---------------------------------------------------------------
            # 5. Generator Micro-Batch Backward (GradientShareBalancer + Single-Anchor PCGrad!)
            # ---------------------------------------------------------------
            g_adv_val = 0.0
            bal_losses: dict[str, torch.Tensor] = {}
            anchors: dict[str, torch.Tensor] = {}

            if mel_post_anchor.requires_grad:
                anchors["m_post"] = mel_post_anchor
                bal_losses["art"] = l_art

            if fr_pros_out["pros_raw"].requires_grad:
                anchors["p_fr"] = fr_pros_out["pros_raw"]
                if l_fr_dhnd.requires_grad:
                    bal_losses["fr_dhnd"] = l_fr_dhnd

            if wav_syn_a is not None and wav_syn_a.requires_grad:
                anchors["y_tf"] = wav_syn_a
                bal_losses["ms_mel"] = l_ms_mel
                bal_losses["lvl4_voc"] = l_lvl4_a
                if l_jsr_feat.requires_grad:
                    bal_losses["jsr_feat"] = l_jsr_feat

            if wav_free_b is not None and wav_free_b.requires_grad:
                anchors["y_fr"] = wav_free_b
                if l_fr_hpl.requires_grad:
                    bal_losses["fr_hpl"] = l_fr_hpl
                if l_fr_wavlm.requires_grad:
                    bal_losses["fr_wavlm"] = l_fr_wavlm
                if l_jsr_ctc.requires_grad:
                    bal_losses["fr_jsr_ctc"] = l_jsr_ctc

            l_adv_pros_legacy = mel_gt.new_zeros(())
            l_wav_clarity = mel_gt.new_zeros(())
            if args.stage == 3 and wav_syn_a is not None and wav_syn_a.requires_grad:
                l_wav_clarity = 3.0 * l_ms_mel + (1.8 * l_wavlm_a if l_wavlm_a.requires_grad else 0.0)
            # Warm up discriminators before injecting adversarial gradients into G (50 steps if warm-started, else 200),
            # and NEVER multiply losses by ramp before GradientShareBalancer (that cancels ramp and causes 1/ramp explosion!).
            # Instead, ramp the balancer share itself smoothly from 0.05x -> 1.0x!
            disc_warm = 50 if (args.init_disc and os.path.exists(args.init_disc)) else 200
            use_g_adv = step >= (args.disc_start + disc_warm)
            ramp = min(1.0, max(0.05, (step - (args.disc_start + disc_warm)) / 400.0)) if use_g_adv else 0.0
            for adv_k in ("mel_adv", "fr_pros_critic", "wav_adv", "fr_wav_adv"):
                if adv_k in balancer.base_shares:
                    balancer.shares[adv_k] = balancer.base_shares[adv_k] * (ramp if use_g_adv else 0.0)
            if use_g_adv:
                for p in d_params:
                    p.requires_grad_(False)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    pr_fg = pros_disc(pros8_fake)
                    l_adv_pros_legacy = sum(F.relu(1.0 - o).mean() for o in pr_fg) / len(pr_fg)

                    ml_fg = mel_disc(mel_fake_m)
                    l_mel_adv = sum(F.relu(1.0 - o).mean() for o in ml_fg) / len(ml_fg)
                    if "m_post" in anchors:
                        bal_losses["mel_adv"] = l_mel_adv

                    cp_fg = cond_pros_critics(cpros_fake, cpros_fake_cond, cpros_fake_mask)
                    l_cp_g, _ = cond_pros_gen_loss(cp_fg, real=None)
                    if "p_fr" in anchors and l_cp_g.requires_grad:
                        bal_losses["fr_pros_critic"] = l_cp_g

                    if wav_disc is not None and wav_real_crop is not None and wav_syn_a is not None and "y_tf" in anchors:
                        _, wf_ag, fm_ra, fm_fa = wav_disc(wav_real_crop.detach(), wav_syn_a, no_grad_real=True)
                        lw_adv_a, lw_fm_a = hinge_gen_fm_loss(wf_ag, fm_ra, fm_fa)
                        bal_losses["wav_adv"] = lw_adv_a + 2.5 * lw_fm_a
                        l_wav_clarity = l_wav_clarity + ramp * (0.25 * lw_adv_a + 1.25 * lw_fm_a)

                    # Unpaired TriDiscriminatorV4 adversarial hinge on Route B free-running audio (ZERO paired FM!)
                    if wav_disc is not None and wav_ref_b is not None and wav_free_b is not None and "y_fr" in anchors:
                        _, wf_bg, _, _ = wav_disc(wav_ref_b.detach(), wav_free_b, no_grad_real=True)
                        lw_adv_b = sum(F.relu(1.0 - o).mean() for o in wf_bg) / len(wf_bg)
                        bal_losses["fr_wav_adv"] = lw_adv_b

                    g_adv_val = float((l_mel_adv + l_adv_pros_legacy).detach().item())

            # Trigger immediate measurement whenever a newly active loss group has no EMA yet (once per optimizer step!)
            need_measure = any(balancer.norm(k) is None for k in bal_losses)
            bal_step = 0 if need_measure else (step if is_first_micro else 1)
            l_balanced, bal_log = balancer.combine(bal_losses, anchors, bal_step)

            # Single-anchor PCGrad orthogonal projection + <=10% aux-to-speech norm ceiling at y_tf!
            l_aux_injected = mel_gt.new_zeros(())
            pcgrad_info: dict[str, float] = {}
            if wav_syn_a is not None and wav_syn_a.requires_grad and l_hpl_a.requires_grad:
                l_speech_anchor = l_wav_clarity if l_wav_clarity.requires_grad else mel_gt.new_zeros(())
                for k in ("ms_mel", "lvl4_voc", "wav_adv", "jsr_feat"):
                    if k in bal_losses and balancer.weight(k) is not None:
                        l_speech_anchor = l_speech_anchor + balancer.weight(k) * bal_losses[k]
                w_tract = float(trust_ctrl.alphas.get("tract_nasal", 1.0)) * 0.20
                l_aux_raw = l_hpl_a + w_tract * l_tract_a
                if l_speech_anchor.requires_grad and l_aux_raw.requires_grad:
                    g_s = torch.autograd.grad(l_speech_anchor, wav_syn_a, retain_graph=True, allow_unused=True)[0]
                    g_a = torch.autograd.grad(l_aux_raw, wav_syn_a, retain_graph=True, allow_unused=True)[0]
                    if g_s is not None and g_a is not None and torch.isfinite(g_s).all() and torch.isfinite(g_a).all():
                        g_a_proj, pcgrad_info = pcgrad_project_single_anchor(g_a, g_s, max_ratio=args.aux_max_ratio)
                        l_aux_injected = (wav_syn_a * g_a_proj.detach()).sum()

            # Structural acoustic anchor losses (ZERO pointwise l_mel_post!)
            mel_pre_w = 2.0 if args.stage == 3 else 2.5
            l_bd_sparse = mel_gt.new_zeros(())
            if voc is not None and getattr(voc, "_last_v3_aux", None) is not None and "b_depth" in voc._last_v3_aux:
                bd = voc._last_v3_aux["b_depth"]
                l_bd_sparse = F.relu(bd.mean() - 0.03) * 8.0
            loss_g = (
                mel_pre_w * l_mel_pre
                + 1.0 * l_seam
                + 1.5 * l_plan
                + 2.0 * l_dur_cfm
                + 1.0 * l_pause_ord
                + 4.5 * l_pros_cfm
                + 3.0 * l_flow_mel
                + 0.8 * l_det_f0
                + 0.6 * l_mcr
                + 0.05 * out_a["balancer"]
                + (ramp * 0.25 * l_adv_pros_legacy if use_g_adv else 0.0)
                + l_wav_clarity
                + l_balanced
                + l_aux_injected
                + l_bd_sparse
            )

            if torch.isfinite(loss_g):
                (loss_g / args.grad_accum).backward()
            else:
                nan_inf_count += 1
                opt_g.zero_grad(set_to_none=True)

            if use_disc:
                for p in d_params:
                    p.requires_grad_(True)

            micro += 1
            if micro % args.grad_accum != 0:
                continue

            if use_disc:
                torch.nn.utils.clip_grad_norm_(d_params, 2.0)
                opt_d.step()
                opt_d.zero_grad(set_to_none=True)
                sched_d.step()

            torch.nn.utils.clip_grad_norm_(ac.parameters(), 2.0)
            if voc is not None:
                torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
            opt_g.step()
            opt_g.zero_grad(set_to_none=True)
            sched_g.step()

            with torch.no_grad():
                ema_d = 0.995 if step < 2000 else 0.999
                for pe, p in zip(ac_ema.parameters(), ac.parameters()):
                    pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)
                if voc is not None and voc_ema is not None:
                    for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                        pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)

            step += 1

            # Record rolling diagnostics
            window_metrics["loss_g"].append(float(loss_g.detach().item()))
            window_metrics["mel_pre"].append(float(l_mel_pre.detach().item()))
            window_metrics["pros_cfm"].append(float(l_pros_cfm.detach().item()))
            window_metrics["dur_cfm"].append(float(l_dur_cfm.detach().item()))
            window_metrics["plan"].append(float(l_plan.detach().item()))
            window_metrics["flow_mel"].append(float(l_flow_mel.detach().item()))
            window_metrics["pause_ord"].append(float(l_pause_ord.detach().item()))
            window_metrics["art"].append(float(l_art.detach().item()))
            window_metrics["fr_dhnd"].append(float(l_fr_dhnd.detach().item()))
            window_metrics["ms_mel"].append(float(l_ms_mel.detach().item()))
            window_metrics["lvl4_voc"].append(float(l_lvl4_a.detach().item()))
            window_metrics["hpl_a"].append(float(l_hpl_a.detach().item()))
            window_metrics["tract_a"].append(float(l_tract_a.detach().item()))
            window_metrics["jsr_ctc"].append(float(l_jsr_ctc.detach().item()))
            window_metrics["fr_wavlm"].append(float(l_fr_wavlm.detach().item()))
            window_metrics["D"].append(d_loss_val)
            window_metrics["adv"].append(g_adv_val)
            for pk, pv in pcgrad_info.items():
                window_metrics[f"pcgrad/{pk}"].append(float(pv))
            for hk, hv in diag_hpl_a.items():
                window_metrics[f"hpl/{hk}"].append(float(hv.item()))
            for tk, tv in diag_tract_a.items():
                window_metrics[f"tract/{tk}"].append(float(tv.item()))

            # Periodic DeficitShareController update
            if step % args.deficit_update_every == 0 and psi_ema:
                deficits: dict[str, float] = {}
                pros_psis = [v for k, v in psi_ema.items() if not k.startswith("a.")]
                if pros_psis:
                    deficits["fr_dhnd"] = float(sum(pros_psis) / len(pros_psis))
                if window_metrics["hpl/clk_4_8k"]:
                    clk_m = sum(window_metrics["hpl/clk_4_8k"][-100:]) / len(window_metrics["hpl/clk_4_8k"][-100:])
                    deficits["fr_hpl"] = max(0.0, (clk_m - 0.015) / 0.015)
                if deficits:
                    deficit_ctrl.update(deficits)

            # Periodic TrustDecayController guard update
            if step % args.trust_update_every == 0:
                cur_mel = sum(window_metrics["mel_pre"][-200:]) / max(1, len(window_metrics["mel_pre"][-200:]))
                guard_ok = (prev_guard_mel is None) or (cur_mel <= prev_guard_mel * 1.15)
                fam_ok: dict[str, bool] = {}
                for fam in trust_families:
                    key = "tract/tract_total" if fam == "tract_nasal" else f"hpl/hpl_{fam}"
                    vals = window_metrics.get(key, [])
                    if vals:
                        cur_f = sum(vals[-200:]) / len(vals[-200:])
                        prev_f = prev_family_losses.get(fam)
                        # Guard against degenerate zeroing without speech health
                        fam_ok[fam] = guard_ok and (prev_f is None or cur_f <= prev_f * 1.25)
                        prev_family_losses[fam] = cur_f
                trust_ctrl.update(fam_ok, guard_ok=guard_ok)
                prev_guard_mel = cur_mel

            if step % 50 == 0 or step == 1:
                sps = max(1, step - start_step) / max(time.time() - t0, 1e-3)
                bal_max_w = max(((balancer.weight(k) or 0.0) for k in balancer.shares), default=0.0)
                rec = {
                    "step": step,
                    "loss_g": round(float(loss_g.detach().item()), 4),
                    "mel_pre": round(float(l_mel_pre.detach().item()), 4),
                    "pros_cfm": round(float(l_pros_cfm.detach().item()), 4),
                    "dur_cfm": round(float(l_dur_cfm.detach().item()), 4),
                    "flow_mel": round(float(l_flow_mel.detach().item()), 4),
                    "fr_dhnd": round(float(l_fr_dhnd.detach().item()), 4),
                    "ms_mel": round(float(l_ms_mel.detach().item()), 4),
                    "hpl_a": round(float(l_hpl_a.detach().item()), 4),
                    "tract_a": round(float(l_tract_a.detach().item()), 4),
                    "jsr_ctc": round(float(l_jsr_ctc.detach().item()), 4),
                    "fr_wavlm": round(float(l_fr_wavlm.detach().item()), 4),
                    "D": round(d_loss_val, 4),
                    "bal_max_w": round(float(bal_max_w), 3),
                    "pcgrad_cos": round(pcgrad_info.get("cos_aux_speech", 0.0), 3),
                    "aux_ratio": round(pcgrad_info.get("aux_ratio_post", 0.0), 3),
                    "sps": round(sps, 2),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"[S{args.stage}-v5 {step:6d}/{args.steps}] G={rec['loss_g']:.2f} mel={rec['mel_pre']:.3f} "
                    f"pros={rec['pros_cfm']:.3f} dur={rec['dur_cfm']:.3f} fmel={rec['flow_mel']:.3f} "
                    f"dhnd={rec['fr_dhnd']:.3f} msmel={rec['ms_mel']:.3f} hpl={rec['hpl_a']:.3f} "
                    f"tract={rec['tract_a']:.3f} ctc={rec['jsr_ctc']:.3f} D={d_loss_val:.3f} "
                    f"maxW={bal_max_w:.2f} pcg={rec['pcgrad_cos']:+.2f}/{rec['aux_ratio']:.2f} | {sps:.2f} it/s",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.steps:
                sps = max(1, step - start_step) / max(time.time() - t0, 1e-3)
                ck = {
                    "step": step,
                    "stage": args.stage,
                    "preset": args.preset,
                    "vocos_preset": args.vocos_preset,
                    "cfg": ac_cfg.to_dict(),
                    "acoustic": ac.state_dict(),
                    "ema": ac_ema.state_dict(),
                    "pros_disc": pros_disc.state_dict(),
                    "mel_disc": mel_disc.state_dict(),
                    "cond_pros_critics": cond_pros_critics.state_dict(),
                    "hnd": hnd.state_dict(),
                    "balancer": balancer.state_dict(),
                    "trust_alphas": trust_ctrl.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "sched_g": sched_g.state_dict(),
                    "sched_d": sched_d.state_dict(),
                    "prosody_whitening": wh,
                }
                if voc is not None and voc_ema is not None:
                    ck["vocoder"] = voc.state_dict()
                    ck["vocoder_ema"] = voc_ema.state_dict()
                    ck["vocoder_cfg"] = voc.cfg.to_dict()
                if wav_disc is not None:
                    ck["wav_disc"] = wav_disc.state_dict()
                if lvl4_voc is not None:
                    ck["lvl4_lambdas"] = dict(lvl4_voc.physics.lambdas)
                    ck["lvl4_ema_norms"] = dict(lvl4_voc.balancer.ema_norms)
                tag = f"s{args.stage}{'_qat' if (args.qat or args.qat_vocos) else ''}"
                torch.save(ck, out_dir / f"acoustic_v5_{tag}_latest.pt")
                if step % args.save_every == 0 or step == args.steps:
                    torch.save(ck, out_dir / f"acoustic_v5_{tag}_step{step}.pt")

                health_path = write_training_health_receipt(
                    out_dir,
                    step=step,
                    stage=args.stage,
                    preset=args.preset,
                    vocos_preset=args.vocos_preset,
                    qat=args.qat,
                    qat_vocos=args.qat_vocos,
                    smoothquant_info=smoothquant_info,
                    elapsed_s=time.time() - t0,
                    sps=sps,
                    window_metrics=window_metrics,
                    balancer=balancer,
                    trust=trust_ctrl,
                    pause_window=pause_window,
                    nan_inf_count=nan_inf_count,
                )
                window_metrics.clear()
                pause_window.clear()
                print(f"  [Saved] acoustic_v5_{tag}_latest.pt + {health_path.name} (step {step})", flush=True)

    log_f.close()
    print(f"[S{args.stage}-v5] COMPLETE ({args.steps} steps in {(time.time()-t0)/3600:.2f} h)!", flush=True)


if __name__ == "__main__":
    main()
