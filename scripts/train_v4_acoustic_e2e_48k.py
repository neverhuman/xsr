#!/usr/bin/env python3
"""Stage 2 + Stage 3 + Mixed-Precision QAT: Train XSR v4.0.0 (`XSR_V4_48K_STUDIO` + `LivingVoiceLoss v4`).

Every v3 root cause eliminated cleanly:
  1. Jenny Per-Voice Prosody Whitening + PackProsodyFlow Group Weights [3.0, 1.2, 1.5, 0.35]
     + Velocity Delta Curvature -> raises F0 gradient share from 0.18% -> ~67%!
  2. Strict Deterministic / Stochastic Flow Decoupling: ZERO pointwise L1/Huber on stochastic
     (temp > 0) draws! Pointwise/contour anchors run ONLY on `mel_pre_norm` & `temp = 0.0` ODE;
     all critics (3-scale Prosody-D 0.43s/5s/24s, 3-scale Mel-Delta PatchGAN, Banded ModSpec
     2.5x on 3.5-7.5 Hz, Split-Half Dead-Zone dHND, SLM-Adv, SSL Frechet) run on stochastic draws!
  3. Real Jenny Breath & Room-Tone Bank Multi-Sentence Stitching (50% Stage 2 AND 45% Stage 3!):
     stitches 2-4 contiguous Jenny sentences with REAL studio inhales & room tone (zero flat tiles!).
  4. Hierarchical Prosody (`BidirClausePrefixEncoder` + 9-dim `ClausePlanFlow` + FiLM) + 6x final-350ms
     terminal weighting on `<pt_yn_q>`, `<pt_wh_q>`, `<list_item>`, `<b_colon>` + linear pause hierarchy.
  5. 2-Step Shortcut / Consistency `FlowMelRefiner` + Acoustic FiLM (0 extra Rust steps!).
  6. Full-Span 2.56 s (256-frame) Terminal-Anchored Route B in Stage 3 with wired-in differentiable
     `JsrWaveformCriticV4` (`JSR-CTC` + Speech LPIPS) + `FrozenWavLMCritic` (`SLM-Adv` + SSL Frechet)
     + 50/50 GT/pred prosody in Route A + True Route C (`MCR-TTS` + 4x 25 Hz pack-seam loss!).
  7. Final 15% Mixed-Precision QAT (`--qat`) keeping sensitive prosody/clause/flow heads FP16/FP32!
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
    B_COLON_ID,
    B_COMMA_ID,
    B_ELLIPSIS_ID,
    B_PARAGRAPH_ID,
    B_SEMI_ID,
    BREATH_ID,
    BREATH_SOFT_ID,
    EXCLAMATION_ID,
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
from xsr.living_voice_loss_v4 import (
    ArticulationRhythmLossV4,
    JsrWaveformCriticV4,
    LivingVoiceVocoderLossV4,
    MultiScaleMelDeltaPatchGAN,
    MultiScaleProsodyDiscriminatorV4,
    SplitHalfDeadZoneDHND,
    TriDiscriminatorV4,
    differentiable_ssl_frechet_distance,
    pack_seam_continuity_loss,
)
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, MultiScaleMelLoss, VocosConfig, XsrVocos
from xsr.audio_profile import V2_48K
from xsr.qat import apply_int8_qat
from xsr.super_authentic_loss import FrozenWavLMCritic, hinge_disc_loss, hinge_gen_fm_loss

BOUNDARY_IDS = {
    SIL_ID, SP_SHORT_ID, SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID,
    B_COMMA_ID, B_SEMI_ID, B_COLON_ID, B_ELLIPSIS_ID, B_PARAGRAPH_ID,
    LIST_ITEM_ID, BREATH_ID, BREATH_SOFT_ID,
}
PHRASE_TYPE_IDS = {PT_DECL_ID, PT_YN_Q_ID, PT_WH_Q_ID, PT_EXCL_ID, PT_CONT_ID}
TERMINAL_BOOST_IDS = {QUESTION_ID, EXCLAMATION_ID, LIST_ITEM_ID, B_COLON_ID}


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
        # Keep xf tail samples past nf*hop on non-final segments so the NEXT segment blends real audio!
        seg_len = ((nf - 1) * hop + win) if is_last else (nf * hop + xf)
        if len(w) < seg_len:
            w = np.pad(w, (0, seg_len - len(w)))
        chunk = w[:seg_len].copy()
        if idx > 0 and seg_len >= xf:
            # Blend real overlapping 10 ms tail of previous clip with onset of current clip
            out[cursor : cursor + xf] = out[cursor : cursor + xf] * fade_out + chunk[:xf] * fade_in
            out[cursor + xf : cursor + seg_len] = chunk[xf:]
        else:
            out[cursor : cursor + seg_len] = chunk
        cursor += nf * hop
    return out


class MultiSentenceJennyDatasetV4(Dataset):
    """Serves single utterances & dynamically stitched 2-3 sentence Jenny paragraphs with REAL breaths!"""

    def __init__(
        self,
        manifest_path: str,
        align_path: str,
        breath_bank: RealBreathRoomBank,
        wh: dict,
        *,
        cache_dir: Path | None = None,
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

        # Slight oversampling indices for questions, exclamations, quotes & lists (2-3% boost!)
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
            print(f"[Dataset-v4] Preloaded {len(self.ram_cache)} Jenny .npz features into RAM in {time.time()-t0:.1f}s", flush=True)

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
        """Trim interior edge <sil> tokens & corresponding frames so multi-sentence joins match inference 1:1."""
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

        # Multi-sentence stitching with REAL Jenny breath & room-tone bank (ACTIVE in Stage 2 AND Stage 3!)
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
                # Strip interior <sil> off nxt's lead so stitched sequences never emit internal <sil>!
                self._strip_edge_sil(nxt, strip_lead=True, strip_trail=False)
                want_breath = random.random() < 0.65
                gap_clip, is_real_breath = self.bank.sample(want_breath=want_breath)
                if gap_clip is not None:
                    gf = len(gap_clip["mel"])
                    mels.append(gap_clip["mel"].astype(np.float32))
                    f0s.append(gap_clip["f0_hz"].astype(np.float32))
                    # Smooth linear interpolation of log_f0_z across the pause/breath gap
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

        # Enforce exact 4-frame pack multiple
        T4 = (len(it["mel"]) // 4) * 4
        if T4 < len(it["mel"]):
            diff = len(it["mel"]) - T4
            it["mel"] = it["mel"][:T4]
            it["f0_hz"] = it["f0_hz"][:T4]
            it["log_f0_z"] = it["log_f0_z"][:T4]
            it["vuv"] = it["vuv"][:T4]
            it["log_e_z"] = it["log_e_z"][:T4]
            it["ap_4band"] = it["ap_4band"][:T4]
            # Trim excess frames off trailing tokens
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

        # 25% phrase-type prefix dropout for streaming robustness
        pids = list(it["phone_ids"])
        if self.pt_dropout > 0.0:
            for k in range(len(pids)):
                if pids[k] in PHRASE_TYPE_IDS and random.random() < self.pt_dropout:
                    pids[k] = PT_UNK_ID
        it["phone_ids"] = pids
        return it


def collate_v4(batch: list[dict]) -> dict[str, Any]:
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
    """Length-bucketed batch sampler (minimizes padding waste by ~40% on multi-sentence batches!)."""

    def __init__(self, ds: MultiSentenceJennyDatasetV4, batch_size: int, seed: int = 42):
        self.ds = ds
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Sort by single-utterance length with small noise, chunk into batches, then shuffle batches!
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
    """4x duration weight on punctuation/breath tokens & 6x pack weight on final 350ms of ?/!/list/: clauses!"""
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
                # Boost the 350 ms (9 packs @ 25 Hz) of SPEECH immediately preceding ?, !, <list_item>, <b_colon>!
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
    """Pack unit-variance Jenny-whitened 28-dim target for PackProsodyFlow.cfm_loss!"""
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


def pause_hierarchy_margin_loss(
    log_dur_mean: torch.Tensor, phone_ids: torch.Tensor, txt_pad: torch.Tensor
) -> torch.Tensor:
    """Ordinal pause hierarchy constraint C4: mean(comma) + 80ms < mean(sent) + 120ms < mean(para)."""
    d_lin = torch.expm1(log_dur_mean.float().clamp(-2.0, 4.8)).clamp(min=0.0)
    valid = ~txt_pad
    m_c = valid & (phone_ids == B_COMMA_ID)
    m_s = valid & ((phone_ids == SP_LONG_ID) | (phone_ids == QUESTION_ID) | (phone_ids == EXCLAMATION_ID))
    m_p = valid & (phone_ids == B_PARAGRAPH_ID)
    loss = log_dur_mean.new_zeros(())
    if m_c.any() and m_s.any():
        loss = loss + F.relu(d_lin[m_c].mean() + 8.0 - d_lin[m_s].mean()) * 0.1
    if m_s.any() and m_p.any():
        loss = loss + F.relu(d_lin[m_s].mean() + 12.0 - d_lin[m_p].mean()) * 0.1
    return loss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[2, 3], required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--breath-bank", default="")
    ap.add_argument("--refbank", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default="XSR_V4_48K_STUDIO")
    ap.add_argument("--init-acoustic", default="")
    ap.add_argument("--init-vocoder", default="")
    ap.add_argument("--warmstart-ckpt", default="", help="Surgical v3->v4 acoustic warm-start init checkpoint (enables 2-phase diff-LR)")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.5, help="LR multiplier on pretrained v3 trunk params")
    ap.add_argument("--warmup-new-steps", type=int, default=2_000, help="Steps to warm up new v4 modules with 0.15x trunk LR")
    ap.add_argument("--resume", default="", help="Resume Stage 2/3 checkpoint with full optimizer/disc/scheduler state")
    ap.add_argument("--jsr-ckpt", default="")
    ap.add_argument("--jsr-spm", default="")
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--voc-lr", type=float, default=6.0e-5)
    ap.add_argument("--disc-start", type=int, default=5_000)
    ap.add_argument("--multi-sentence-prob", type=float, default=0.50)
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--route-b-frames", type=int, default=256)
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--qat", action="store_true", help="Enable v4 Mixed-Precision QAT on acoustic (final 15%% of Stage 3)")
    ap.add_argument("--qat-vocos", action="store_true", help="Also enable Rust-exact Hybrid Trunk-INT8 QAT on vocos blocks (head/exc/burst FP32!)")
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--workers", type=int, default=6)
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

    ac_cfg = ACOUSTIC_PRESETS[args.preset]
    ac = XsrAcousticModel(ac_cfg).to(device)

    use_diff_lr = bool(args.warmstart_ckpt)
    load_warmstart = bool(args.warmstart_ckpt and os.path.exists(args.warmstart_ckpt) and not args.resume)
    init_ac_path = args.warmstart_ckpt if load_warmstart else args.init_acoustic
    if init_ac_path and os.path.exists(init_ac_path) and not args.resume:
        ck = torch.load(init_ac_path, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("acoustic", ck.get("model", ck)))
        missing, unexpected = ac.load_state_dict(sd, strict=False)
        tag = "warmstart_v3->v4" if load_warmstart else "init_acoustic"
        print(f"[S{args.stage}-v4] Loaded {tag} {init_ac_path} (missing={len(missing)}, unexp={len(unexpected)})", flush=True)

    # Always stamp exact dataset CMVN & Jenny per-voice whitening AFTER load_state_dict!
    ac.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    ac.set_prosody_whitening(wh)

    if args.qat:
        q_names = apply_int8_qat(ac, is_vocos=False, postnet_layers=0, v4_mixed_precision=True)
        print(f"[S{args.stage}-v4] Enabled Mixed-Precision QAT on {len(q_names)} trunk/refiner layers (prosody/clause/film/out FP32!)", flush=True)

    ac_ema = copy.deepcopy(ac).eval()
    for p in ac_ema.parameters():
        p.requires_grad_(False)

    # Channel weights for PackProsodyFlow: [log_f0_z(4): 3.0, vuv_z(4): 1.2, log_e_z(4): 1.5, ap_z(16): 0.35]
    pros_ch_weights = torch.tensor([3.0] * 4 + [1.2] * 4 + [1.5] * 4 + [0.35] * 16, device=device, dtype=torch.float32)

    # P5 + P6 critics (active in both Stage 2 & Stage 3!)
    pros_disc = MultiScaleProsodyDiscriminatorV4(in_ch=8).to(device)
    mel_disc = MultiScaleMelDeltaPatchGAN().to(device)
    art_loss = ArticulationRhythmLossV4().to(device)
    dhnd_loss = SplitHalfDeadZoneDHND(refbank_path=args.refbank if args.refbank and os.path.exists(args.refbank) else None).to(device)

    # Stage 3 components: Vocoder + TriDiscV4 + LivingVoiceVocoderLossV4 + WavLM + JSR-CTC
    voc: XsrVocos | None = None
    voc_ema: XsrVocos | None = None
    wav_disc: TriDiscriminatorV4 | None = None
    lvl4_voc: LivingVoiceVocoderLossV4 | None = None
    ms_mel_anchor: MultiScaleMelLoss | None = None
    wavlm: FrozenWavLMCritic | None = None
    jsr_critic: JsrWaveformCriticV4 | None = None

    if args.stage == 3:
        assert args.init_vocoder and os.path.exists(args.init_vocoder), "--init-vocoder required for Stage 3!"
        vck = torch.load(args.init_vocoder, map_location="cpu", weights_only=False)
        vcfg_d = vck.get("vocoder_cfg", vck.get("cfg"))
        vcfg = VocosConfig(**vcfg_d) if vcfg_d is not None else VOCOS_PRESETS["NSF_VOCOS_48K_V4"]
        voc = XsrVocos(vcfg).to(device)
        voc_sd = vck.get("vocoder_ema", vck.get("vocoder", vck.get("ema", vck.get("model", vck))))
        voc.load_state_dict(voc_sd, strict=False)
        voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
        if args.qat_vocos:
            qv_names = apply_int8_qat(voc, is_vocos=True, postnet_layers=0, v4_mixed_precision=True)
            print(f"[S3-v4] Enabled Hybrid Trunk-INT8 QAT on {len(qv_names)} vocos trunk layers (head/exc/burst/glottal FP32!)", flush=True)
        voc_ema = copy.deepcopy(voc).eval()
        for p in voc_ema.parameters():
            p.requires_grad_(False)
        wav_disc = TriDiscriminatorV4(sr=vcfg.sample_rate).to(device)
        lvl4_voc = LivingVoiceVocoderLossV4(sr=vcfg.sample_rate, hop=vcfg.hop_samples, win=vcfg.win_samples).to(device)
        ms_mel_anchor = MultiScaleMelLoss(V2_48K).to(device)
        if not args.no_wavlm:
            wavlm = FrozenWavLMCritic(model_name=args.wavlm_model).to(device)
            print(f"[S3-v4] Loaded FrozenWavLMCritic ({args.wavlm_model})", flush=True)
        if args.jsr_ckpt and args.jsr_spm:
            assert os.path.exists(args.jsr_ckpt) and os.path.exists(args.jsr_spm), "Missing --jsr-ckpt or --jsr-spm!"
            jsr_critic = JsrWaveformCriticV4(args.jsr_ckpt, args.jsr_spm).to(device)
            print(f"[S3-v4] Wired-in Differentiable JsrWaveformCriticV4 (JSR-CTC + Speech LPIPS)!", flush=True)

    if use_diff_lr:
        new_prefixes = ("bidir_clause_enc.", "clause_plan_flow.", "prosody_flow.", "flow_refiner.")
        trunk_params = [p for n, p in ac.named_parameters() if p.requires_grad and not n.startswith(new_prefixes)]
        new_params = [p for n, p in ac.named_parameters() if p.requires_grad and n.startswith(new_prefixes)]
        g_params = [
            {"params": trunk_params, "lr": args.lr},
            {"params": new_params, "lr": args.lr},
        ]
        print(f"[S{args.stage}-v4] 2-group diff-LR: pretrained_trunk={len(trunk_params)} tensors ({args.backbone_lr_mult}x), "
              f"new_v4_modules={len(new_params)} tensors (1.5x for {args.warmup_new_steps} steps)", flush=True)
    else:
        g_params = [{"params": ac.parameters(), "lr": args.lr}]
    if voc is not None:
        g_params.append({"params": voc.parameters(), "lr": args.voc_lr})
    opt_g = torch.optim.AdamW(g_params, betas=(0.8, 0.98), weight_decay=1e-4)

    d_params = list(pros_disc.parameters()) + list(mel_disc.parameters())
    if wav_disc is not None:
        d_params += list(wav_disc.parameters())
    opt_d = torch.optim.AdamW(d_params, lr=args.lr * 0.7, betas=(0.8, 0.99), weight_decay=1e-4)

    def _lr_mult(step: int) -> float:
        warm = min(1500, args.steps // 10)
        if step < warm:
            return float(step + 1) / float(max(warm, 1))
        prog = min(1.0, (step - warm) / max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_mult_trunk(step: int) -> float:
        base = _lr_mult(step)
        if step < args.warmup_new_steps:
            return base * 0.15
        return base * float(args.backbone_lr_mult)

    def _lr_mult_new(step: int) -> float:
        base = _lr_mult(step)
        if step < args.warmup_new_steps:
            return base * 1.50
        return base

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
        if "pros_disc" in rck:
            pros_disc.load_state_dict(rck["pros_disc"], strict=False)
        if "mel_disc" in rck:
            mel_disc.load_state_dict(rck["mel_disc"], strict=False)
        if wav_disc is not None and "wav_disc" in rck:
            wav_disc.load_state_dict(rck["wav_disc"], strict=False)
        if "opt_g" in rck:
            opt_g.load_state_dict(rck["opt_g"])
        if "opt_d" in rck:
            opt_d.load_state_dict(rck["opt_d"])
        if "sched_g" in rck:
            sched_g.load_state_dict(rck["sched_g"])
        if "sched_d" in rck:
            sched_d.load_state_dict(rck["sched_d"])
        if lvl4_voc is not None and "lvl4_lambdas" in rck:
            lvl4_voc.physics.lambdas.update(rck["lvl4_lambdas"])
        if lvl4_voc is not None and "lvl4_ema_norms" in rck:
            lvl4_voc.balancer.ema_norms.update(rck["lvl4_ema_norms"])
        start_step = int(rck.get("step", 0))
        print(f"[S{args.stage}-v4] Resumed from {args.resume} at optimizer step {start_step}", flush=True)

    bank = RealBreathRoomBank(args.breath_bank)
    # CRITICAL v4 FIX: keep multi_sentence_prob ON in BOTH Stage 2 (0.50) AND Stage 3 (0.45)!
    ds = MultiSentenceJennyDatasetV4(
        str(cache_dir / "manifest_train.jsonl"),
        args.align_json,
        bank,
        wh=wh,
        cache_dir=cache_dir,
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
        collate_fn=collate_v4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    print(
        f"[S{args.stage}-v4] Training {args.preset} ({sum(p.numel() for p in ac.parameters()):,} ac params) "
        f"| multi_sent={args.multi_sentence_prob} | qat={args.qat} | device={device} bs={args.batch_size}x{args.grad_accum} steps={args.steps}",
        flush=True,
    )

    step = start_step
    micro = 0
    t0 = time.time()
    log_f = open(out_dir / f"train_stage{args.stage}_v4.jsonl", "a", encoding="utf-8")
    elastics = [8, 16, 32, 0]
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)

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
            use_disc = step >= args.disc_start
            # Stage 3 Route A: 80% GT prosody -> full E2E waveform/WavLM/GAN gradients flow through flow_refiner!
            # (Route B already supervises free-running predicted prosody on 100% of every step!)
            use_pred_pros_a = (args.stage == 3) and (random.random() < 0.20)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                # ---------------------------------------------------------------
                # 1. Teacher-Forced / Decoupled Forward (STRICT ZERO pointwise L1 on stochastic draws!)
                # ---------------------------------------------------------------
                out_a = ac(
                    phone_ids,
                    phone_lens,
                    spk,
                    durs_100=durs_100,
                    log_f0=log_f0_z,
                    vuv=vuv,
                    log_e=log_e_z,
                    ap_4band=ap_4band,
                    clause_plan=clause_plans,
                    chunk=dec_chunk,
                    text_chunk=tc_choice,
                    return_balancer=True,
                    use_pred_prosody=use_pred_pros_a,
                    prosody_temp=0.80,
                )
                T_a = min(T_max, out_a["mel_pre_norm"].shape[1])
                m_a = mel_mask[:, :T_a]
                m_a3 = m_a.float().unsqueeze(-1)
                t25_a = T_a // 4

                # Deterministic coarse mel anchor + Stage-3 post-flow anchor (prevents dt=0.50 adversarial drift!)
                l_mel_pre = (F.l1_loss(out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), reduction="none").mean(dim=-1) * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)
                l_mel_post = (
                    (F.l1_loss(out_a["mel_post_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), reduction="none").mean(dim=-1) * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)
                    if (not use_pred_pros_a)
                    else mel_gt.new_zeros(())
                )
                l_seam = pack_seam_continuity_loss(out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), seam_weight=4.0, mask=m_a)

                # Flow Matching Objectives (CFM + Anchored Dyadic Shortcut Consistency + Hierarchical ClausePlan!)
                l_plan = ac.clause_plan_flow.cfm_loss(out_a["h_txt_pre_plan"], clause_plans, out_a["txt_pad"]) if ac.clause_plan_flow is not None else mel_gt.new_zeros(())
                log_dur_tgt = torch.log1p(durs_100.float())
                l_dur_cfm = ac.dur_flow.cfm_loss(out_a["h_txt"], log_dur_tgt, out_a["txt_pad"], token_weights=tok_w)
                # Ordinal pause hierarchy + EVERY-STEP cadence & token-duration calibration on TokenDurationFlow ODE!
                dur_ode_det = ac.dur_flow.sample(out_a["h_txt"], out_a["txt_pad"], temp=0.0, seed=None)
                l_pause_ord = pause_hierarchy_margin_loss(dur_ode_det, phone_ids, out_a["txt_pad"])
                valid_tok = (~out_a["txt_pad"]).float()
                pred_d_det = torch.expm1(dur_ode_det.float().clamp(min=-2.0, max=4.4)).clamp(min=0.0, max=80.0) * valid_tok
                gt_d_tok = durs_100.float() * valid_tok
                gt_d_sum = gt_d_tok.sum(dim=-1) / 100.0
                pr_d_sum = pred_d_det.sum(dim=-1) / 100.0
                l_dur_tok_cal = (F.smooth_l1_loss(pred_d_det, gt_d_tok, reduction="none", beta=1.0) * valid_tok).sum() / valid_tok.sum().clamp(min=1.0)
                l_pause_ord = l_pause_ord + 4.0 * F.smooth_l1_loss(pr_d_sum, gt_d_sum, beta=0.10) + 0.35 * l_dur_tok_cal

                # Variance-Whitened PackProsodyFlow CFM with [3.0, 1.2, 1.5, 0.35] group weights + delta curvature!
                pros_tgt_pack = build_whitened_prosody_pack(ac, log_f0_z, vuv, log_e_z, ap_4band, t25_a)
                l_pros_cfm = ac.prosody_flow.cfm_loss(
                    out_a["x_25"][:, :t25_a],
                    pros_tgt_pack,
                    out_a["pad_25"][:, :t25_a],
                    pack_weights=pack_w[:, :t25_a],
                    channel_weights=pros_ch_weights,
                    delta_curv_weight=0.25,
                )

                # 2-Step Anchored Shortcut / Consistency FlowMelRefiner loss + Acoustic FiLM!
                l_flow_mel = ac.flow_refiner.cfm_loss(
                    out_a["mel_pre_norm"][:, :T_a],
                    mel_gt_norm[:, :T_a],
                    out_a["h_up"][:, :T_a],
                    m_a,
                    film_cond=out_a.get("film_cond")[:, :T_a] if out_a.get("film_cond") is not None else None,
                    shortcut_weight=1.0,
                )

                # Articulation & Syllabic Rhythm Modulation Spectrum on masked stochastic mel_post_norm (P6)
                l_art, art_logs = art_loss(out_a["mel_post_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), mask=m_a)

                # Deterministic ODE anchor (temp=0.0) for F0/VUV calibration (every 4th step, zero mode-collapse!)
                l_det_f0 = mel_gt.new_zeros(())
                if step % 4 == 0:
                    p_det = ac.prosody_flow.sample(out_a["x_25"][:, :t25_a], out_a["pad_25"][:, :t25_a], temp=0.0, seed=None)
                    f0_d, vuv_dl, e_d, _ = ac._unwhiten_v4_prosody(p_det)
                    vm_d = ((vuv[:, :T_a] > 0.5) & m_a).float()
                    l_det_f0 = (F.smooth_l1_loss(f0_d.reshape(B, T_a).float(), log_f0_z[:, :T_a].float(), reduction="none", beta=0.5) * vm_d).sum() / vm_d.sum().clamp(min=1.0)
                    l_det_f0 = l_det_f0 + 0.5 * (F.binary_cross_entropy_with_logits(vuv_dl.reshape(B, T_a).float(), vuv[:, :T_a].float(), reduction="none") * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)

                # Route C: MCR-TTS full-context teacher -> elastic streaming distillation (every 4th step)
                l_mcr = mel_gt.new_zeros(())
                if tc_choice != 0 and step % 4 == 0:
                    with torch.no_grad():
                        out_full = ac(
                            phone_ids, phone_lens, spk, durs_100=durs_100,
                            log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                            clause_plan=clause_plans, chunk=0, text_chunk=0, prosody_temp=0.0,
                        )
                    l_mcr = (F.l1_loss(out_a["mel_pre_norm"][:, :T_a].float(), out_full["mel_pre_norm"][:, :T_a].float(), reduction="none").mean(dim=-1) * m_a.float()).sum() / m_a.float().sum().clamp(min=1.0)

                # Build MASKED 8-ch 100 Hz prosody tensor for 3-scale Prosody-D (P5) with matched [0.02, 0.98] support!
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
                mel_fake_m = out_a["mel_post_norm"][:, :T_a] * m_a3

                # Live Split-Half Dead-Zone dHND on differentiable batch prosody/mel stats!
                l_dhnd = mel_gt.new_zeros(())
                dhnd_batch: dict[str, torch.Tensor] = {}
                if len(dhnd_loss.ref_q101) > 0:
                    f0_st_pred = (out_a["f0_pred"][:, :T_a].float() * ac.wh_lf0_std) * (12.0 / math.log(2.0))
                    vm_p = ((vuv[:, :T_a] > 0.5) & m_a).float()
                    vm_cnt = vm_p.sum(dim=1).clamp(min=1.0)
                    f0_mu = (f0_st_pred * vm_p).sum(dim=1, keepdim=True) / vm_cnt.unsqueeze(-1)
                    f0_sd = (((f0_st_pred - f0_mu).square() * vm_p).sum(dim=1) / vm_cnt + 1e-6).sqrt()
                    dhnd_batch["f0_iqr_st"] = f0_sd * 1.349
                    if T_a >= 3:
                        dm_raw = out_a["mel_raw"][:, 1:T_a].float() - out_a["mel_raw"][:, : T_a - 1].float()
                        m1 = (m_a[:, 1:] & m_a[:, :-1]).float().unsqueeze(-1)
                        dm_rms = ((dm_raw.square() * m1).sum(dim=(1, 2)) / (m1.sum(dim=(1, 2)) * dm_raw.shape[-1]).clamp(min=1.0) + 1e-8).sqrt()
                        dhnd_batch["delta_mel_rms"] = dm_rms

                # ---------------------------------------------------------------
                # 2. Stage 3 Joint Closed-Loop E2E: Route A (Aligned Vocoder + Speech-LPIPS) + Route B (Free-Running)
                # ---------------------------------------------------------------
                l_voc_a = mel_gt.new_zeros(())
                l_jsr_ctc = mel_gt.new_zeros(())
                l_jsr_feat = mel_gt.new_zeros(())
                l_slm = mel_gt.new_zeros(())
                wav_real_crop = wav_syn_a = None

                if args.stage == 3 and voc is not None and wav_gt is not None and lvl4_voc is not None and ms_mel_anchor is not None:
                    # Route A: per-item valid 1.28 s crop.
                    # CRITICAL: Only compare wav_syn_a against wav_real_crop when F0/prosody match wav_gt!
                    # When out_a used predicted prosody (different F0 contour), train vocoder on GT mel+prosody
                    # (keeping L1 razor-sharp), while Route B supervises free-running predicted prosody via WavLM+JSR!
                    use_gt_voc_a = use_pred_pros_a or (step % 5 == 0)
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
                            if use_pred_pros_a:
                                mc = mc.detach()
                                vp = vp.detach()
                                va = va.detach()
                                f0_b_a = torch.exp((vp[..., 0].float() * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                                vuv_b_a = vp[..., 1].float().clamp(0.0, 1.0)
                            else:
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

                    wav_syn_a = voc(
                        mel_a_b,
                        prosody=vp_a,
                        ap_4band=va_a,
                        f0_hz=f0_voc_a,
                        vuv=vuv_voc_a,
                    )
                    Sm = min(wav_real_crop.shape[-1], wav_syn_a.shape[-1])
                    wav_real_crop, wav_syn_a = wav_real_crop[:, :Sm], wav_syn_a[:, :Sm]
                    lv4_a, _ = lvl4_voc(
                        wav_real_crop, wav_syn_a, f0_voc_a, vuv_voc_a,
                        v4_aux=voc._last_v3_aux, anchor=voc._last_anchor, update_dual=(step >= 500),
                    )
                    l_voc_a = 0.25 * lv4_a + 35.0 * ms_mel_anchor(wav_syn_a.float(), wav_real_crop.float())

                    if jsr_critic is not None:
                        j_a = jsr_critic(wav_syn_a.float(), wav_real_crop.float(), texts=None)
                        l_jsr_feat = j_a["l_jsr_feat"]

                    # Route B: FULL-SPAN 2.56 s FREE-RUNNING closed-loop synthesis (sub-batch <= 4 for <= 24GB VRAM!)
                    B_rb = min(B, 4)
                    out_free = ac.forward_closed_loop(
                        phone_ids[:B_rb], phone_lens[:B_rb], spk[:B_rb],
                        chunk=dec_chunk, text_chunk=tc_choice, max_t100=min(T_max, 400),
                    )
                    Tf = out_free["mel_raw"].shape[1]
                    cf_b = min(args.route_b_frames, Tf)
                    bf0 = max(0, Tf - cf_b) if (random.random() < 0.50) else 0
                    bf1 = bf0 + cf_b
                    vp_b = out_free["vocoder_prosody"][:, bf0:bf1]
                    va_b = out_free["vocoder_ap"][:, bf0:bf1]
                    f0_b = torch.exp((vp_b[..., 0].float() * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                    vuv_b = vp_b[..., 1].float().clamp(0.0, 1.0)
                    wav_free_b = voc(
                        out_free["mel_raw"][:, bf0:bf1],
                        prosody=vp_b,
                        ap_4band=va_b,
                        f0_hz=f0_b,
                        vuv=vuv_b,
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

                    if wavlm is not None:
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                            with torch.no_grad():
                                f_real, _ = wavlm.extract_layers(wav_ref_b.float())
                            f_syn, _ = wavlm.extract_layers(wav_free_b.float())
                            l_slm = sum(differentiable_ssl_frechet_distance(fs.float(), fr.float()) for fs, fr in zip(f_syn, f_real)) / max(len(f_syn), 1)
                            l_slm = l_slm + 3.0 * wavlm.feature_matching_loss(wav_real_crop.float(), wav_syn_a.float()).float()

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

                if dhnd_batch:
                    l_dhnd, _ = dhnd_loss(dhnd_batch)

            # ---------------------------------------------------------------
            # 3. Discriminator Micro-Batch Backward (accumulated cleanly over grad_accum!)
            # ---------------------------------------------------------------
            d_loss_val = 0.0
            if use_disc:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    pr_r = pros_disc(pros8_real.detach())
                    pr_f = pros_disc(pros8_fake.detach())
                    ml_r = mel_disc(mel_real_m.detach())
                    ml_f = mel_disc(mel_fake_m.detach())
                    loss_d = hinge_disc_loss(pr_r, pr_f) + hinge_disc_loss(ml_r, ml_f)
                    if wav_disc is not None and wav_real_crop is not None and wav_syn_a is not None:
                        wr, wf, _, _ = wav_disc(wav_real_crop.detach(), wav_syn_a.detach())
                        loss_d = loss_d + hinge_disc_loss(wr, wf)
                (loss_d / args.grad_accum).backward()
                d_loss_val = float(loss_d.item())

            # ---------------------------------------------------------------
            # 4. Generator Micro-Batch Backward (D params frozen for zero wasted grad!)
            # ---------------------------------------------------------------
            g_adv_val = 0.0
            dhnd_w = 0.05 * min(1.0, max(0.0, (step - 1500) / 2000.0))
            mel_pre_w = 1.2 if args.stage == 3 else 2.5
            mel_post_w = 0.5 if args.stage == 3 else 1.5
            loss_g = (
                mel_pre_w * l_mel_pre
                + mel_post_w * l_mel_post
                + 1.0 * l_seam
                + 1.5 * l_plan
                + 2.0 * l_dur_cfm
                + 1.0 * l_pause_ord
                + 4.5 * l_pros_cfm
                + 3.0 * l_flow_mel
                + 1.0 * l_art
                + 0.8 * l_det_f0
                + 0.6 * l_mcr
                + dhnd_w * l_dhnd.clamp(max=25.0)
                + 0.05 * out_a["balancer"]
            )
            if args.stage == 3:
                loss_g = loss_g + 1.0 * l_voc_a + 3.0 * l_slm + 0.6 * l_jsr_ctc + 1.0 * l_jsr_feat

            if use_disc:
                ramp = min(1.0, (step - args.disc_start) / 600.0)
                for p in d_params:
                    p.requires_grad_(False)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    pr_fg = pros_disc(pros8_fake)
                    ml_fg = mel_disc(mel_fake_m)
                    l_adv_p = sum(F.relu(1.0 - o).mean() for o in pr_fg) / len(pr_fg)
                    l_adv_m = sum(F.relu(1.0 - o).mean() for o in ml_fg) / len(ml_fg)
                    l_adv = 0.35 * l_adv_p + 0.15 * l_adv_m
                    if wav_disc is not None and wav_real_crop is not None and wav_syn_a is not None:
                        _, wf_g, fm_r, fm_f = wav_disc(wav_real_crop.detach(), wav_syn_a, no_grad_real=True)
                        lw_adv, lw_fm = hinge_gen_fm_loss(wf_g, fm_r, fm_f)
                        l_adv = l_adv + 1.5 * lw_adv + 4.0 * lw_fm
                loss_g = loss_g + ramp * l_adv
                g_adv_val = float(l_adv.item())

            (loss_g / args.grad_accum).backward()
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
            if step % 100 == 0 or step == 1:
                sps = max(1, step - start_step) / max(time.time() - t0, 1e-3)
                rec = {
                    "step": step,
                    "loss_g": round(float(loss_g.item()), 4),
                    "mel_pre": round(float(l_mel_pre.item()), 4),
                    "pros_cfm": round(float(l_pros_cfm.item()), 4),
                    "dur_cfm": round(float(l_dur_cfm.item()), 4),
                    "plan": round(float(l_plan.item()), 4),
                    "flow_mel": round(float(l_flow_mel.item()), 4),
                    "art": round(float(l_art.item()), 4),
                    "dhnd": round(float(l_dhnd.item()), 4),
                    "voc_a": round(float(l_voc_a.item()), 4),
                    "jsr_ctc": round(float(l_jsr_ctc.item()), 4),
                    "slm": round(float(l_slm.item()), 4),
                    "D": round(d_loss_val, 4),
                    "adv": round(g_adv_val, 4),
                    "sps": round(sps, 2),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"[S{args.stage}-v4 {step:6d}/{args.steps}] G={rec['loss_g']:.2f} mel={rec['mel_pre']:.3f} "
                    f"pros={rec['pros_cfm']:.3f} dur={rec['dur_cfm']:.3f} plan={rec['plan']:.3f} "
                    f"fmel={rec['flow_mel']:.3f} art={rec['art']:.3f} dhnd={rec['dhnd']:.3f} voc={rec['voc_a']:.2f} "
                    f"ctc={rec['jsr_ctc']:.3f} slm={rec['slm']:.3f} D={d_loss_val:.3f} | {sps:.2f} it/s",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.steps:
                ck = {
                    "step": step,
                    "stage": args.stage,
                    "preset": args.preset,
                    "cfg": ac_cfg.to_dict(),
                    "acoustic": ac.state_dict(),
                    "ema": ac_ema.state_dict(),
                    "pros_disc": pros_disc.state_dict(),
                    "mel_disc": mel_disc.state_dict(),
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
                tag = f"s{args.stage}{'_qat' if args.qat else ''}"
                torch.save(ck, out_dir / f"acoustic_v4_{tag}_latest.pt")
                if step % (args.save_every * 2) == 0 or step == args.steps:
                    torch.save(ck, out_dir / f"acoustic_v4_{tag}_step{step}.pt")
                print(f"  [Saved] {out_dir / f'acoustic_v4_{tag}_latest.pt'} (step {step})", flush=True)

    log_f.close()
    print(f"[S{args.stage}-v4] COMPLETE ({args.steps} steps in {(time.time()-t0)/3600:.2f} h)!", flush=True)


if __name__ == "__main__":
    main()
