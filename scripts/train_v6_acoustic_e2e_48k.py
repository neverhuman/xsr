#!/usr/bin/env python3
"""Stage 2/3 + SmoothQuant/QAT v6: Joint 4-Route E2E Training (`--arch v5` Track A OR `--arch v6` Track B).

Implements the complete XSR v6.0.0 4-route joint training architecture:
  - Route A (Aligned): Teacher-forced coarse mel + OT-CFM flows (`ClausePlan`, `Duration`, `Prosody`,
    `FlowMelRefiner` shortcut) + aligned vocoder (`SynthesisTrainingResult(route_id="route_a")`)
    + `AperiodicityAwareERBSpectralLoss` + `BandSplitSpectralDiscriminator48k` + `HplV6ProductionLoss`.
  - Route B (Free-Run): Differentiable `forward_closed_loop` at 1.0x AND 1.5x (`dur_scale=0.667`)
    + `CompleteSpanLatticeCTCLoss` (complete-span lexical/phoneme lattice CTC) + 1.0x & 1.5x
    pause-hierarchy monotonicity hinge (fixes 82 ms 1.5x pause collapse!) + `FreeRunProsodyLoss`.
  - Route C (Streaming & Multi-Sentence Crops): Streaming chunk consistency (`[4, 8, 16]` vs full
    context) + multi-sentence paragraph crops + stochastic 4-dim breath-timbre diversity regularization.
  - Route D (Target-Anchored Two-Draw): Independent seeded draws (`route_d_draw1`, `route_d_draw2`)
    returning immutable `SynthesisTrainingResult` objects (zero draw-2 overwrite race!).

Controlled end-to-end by `FullParameterBudgetController` + `project_cone` (3 protected normals:
`content`, `auditory`, `core`) + earned adaptive `RhoSchedule`, Pure Convex SWA (`--swa-start`),
and DiLoCo anchor/worker delta persistence (`--diloco-anchor`).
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

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))

from train_v5_acoustic_e2e_48k import (
    DEFAULT_EXCLUDE_UIDS,
    BucketBatchSampler,
    MultiSentenceJennyDatasetV5,
    RealBreathRoomBank,
    build_token_and_pack_weights,
    build_whitened_prosody_pack,
    calibrate_and_apply_smoothquant,
    collate_v5,
    pause_hierarchy_monotonicity_hinge,
)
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
    QUESTION_ID,
    SP_LONG_ID,
)
from xsr.hvo4.bank import ReferenceBank
from xsr.hvo4.dhnd import HumanNormDistance
from xsr.hvo4.freerun import FreeRunProsodyLoss
from xsr.living_voice_loss_v4 import (
    ArticulationRhythmLossV4,
    JsrWaveformCriticV4,
    LivingVoiceVocoderLossV4,
    TriDiscriminatorV4,
    differentiable_ssl_frechet_distance,
    pack_seam_continuity_loss,
)
from xsr.models.acoustic import (
    ACOUSTIC_PRESETS,
    XsrAcousticModel,
    estimate_acoustic_macs_per_sec,
    warmstart_acoustic_v6_from_v5,
)
from xsr.models.vocos import (
    VOCOS_PRESETS,
    MultiScaleMelLoss,
    SynthesisTrainingResult,
    XsrVocos,
    estimate_vocos_macs_per_sec,
    warmstart_vocos_v6_from_v5,
)
from xsr.qat import apply_int8_qat
from xsr.super_authentic_loss import FrozenWavLMCritic, hinge_disc_loss, hinge_gen_fm_loss

# Clean v6 hvo6 imports (Lanes 1 & 2)
try:
    from xsr.hvo6 import (
        NOMINAL_FAMILY_SHARES,
        SENTINEL_PARTITION_V6,
        AntiGoodhartSentinelAuditor,
        AperiodicityAwareERBSpectralLoss,
        BandSplitSpectralDiscriminator48k,
        CompleteSpanLatticeCTCLoss,
        CoreOnlyAdamWController,
        FullParameterBudgetController,
        HplV6ProductionLoss,
        Hvo6WaveformFamilySuite,
        SpeedInvarianceRateLoss,
        assert_train_eval_disjoint,
        compute_sentinel_active_correlations,
        compute_signed_overshoot,
        deadzone_huber,
        extract_utterance_features_v6,
        load_and_verify_splits,
        load_refbank_v6,
        project_cone,
        voiced_compressed_complex_stft_loss,
    )
    from xsr.hvo6.controller import (
        GradientAccumulator,
        RhoSchedule,
        all_generator_grads,
        need_from_deficit,
        support_from_count,
    )
    HAS_HVO6 = True
    _HVO6_IMPORT_ERR: Exception | None = None
except Exception as _exc:
    HAS_HVO6 = False
    _HVO6_IMPORT_ERR = _exc
    AperiodicityAwareERBSpectralLoss = None  # type: ignore[assignment,misc]
    BandSplitSpectralDiscriminator48k = None  # type: ignore[assignment,misc]
    CompleteSpanLatticeCTCLoss = None  # type: ignore[assignment,misc]
    FullParameterBudgetController = None  # type: ignore[assignment,misc]
    HplV6ProductionLoss = None  # type: ignore[assignment,misc]
    project_cone = None  # type: ignore[assignment,misc]
    GradientAccumulator = None  # type: ignore[assignment,misc]
    RhoSchedule = None  # type: ignore[assignment,misc]
    all_generator_grads = None  # type: ignore[assignment,misc]


ARCH_PRESETS = {
    "v5": ("XSR_V5_48K_STUDIO", "NSF_VOCOS_48K_V5"),
    "v6": ("XSR_V6_48K_STUDIO", "NSF_VOCOS_48K_V6"),
}


def _select_device(requested: str = "auto") -> tuple[torch.device, torch.dtype]:
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda"), torch.bfloat16
    if requested == "mps" or (requested == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def _extract_sd(ck: dict[str, Any], keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
    for k in keys:
        if k in ck and isinstance(ck[k], dict):
            return ck[k]
    return ck


def _call_disc(disc: nn.Module, wav_real: torch.Tensor, wav_fake: torch.Tensor, *, no_grad_real: bool = False):
    if BandSplitSpectralDiscriminator48k is not None and isinstance(disc, BandSplitSpectralDiscriminator48k):
        if no_grad_real:
            with torch.no_grad():
                yr, fmr = disc(wav_real)
        else:
            yr, fmr = disc(wav_real)
        yf, fmg = disc(wav_fake)
        return yr, yf, fmr, fmg
    try:
        return disc(wav_real, wav_fake, no_grad_real=no_grad_real)
    except TypeError:
        return disc(wav_real, wav_fake)


class _JsrLexicalRecognizerAdapter(nn.Module):
    """Adapt frozen `JsrWaveformCriticV4` to `FrozenRecognizer` contract: `(wave_16k, lens) -> (logits[B,T',V], out_lens)`."""

    def __init__(self, jsr_critic: JsrWaveformCriticV4):
        super().__init__()
        self.logmel = jsr_critic.logmel
        self.jsr = jsr_critic.jsr

    def forward(self, wave_16k: torch.Tensor, lengths_16k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.logmel(wave_16k.float())
        T_mel = mel.shape[1]
        mel_lens = (lengths_16k.to(device=mel.device, dtype=torch.long) // 160).clamp(min=4, max=T_mel)
        x = self.jsr.cmvn(mel)
        h, enc_lens, _ = self.jsr.encoder(x, mel_lens, capture_indices=(), chunk=0)
        logits = self.jsr.ctc_head(h.float())
        return logits, enc_lens


SPEED_CURRICULUM_V6: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75)
SPEED_CURRICULUM_WEIGHTS: tuple[float, ...] = (0.45, 0.20, 0.25, 0.10)

PAUSE_TOKEN_IDS = frozenset({B_COMMA_ID, SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_PARAGRAPH_ID, BREATH_ID, BREATH_SOFT_ID})


def speed_pause_target(
    d1_ms: torch.Tensor,
    speed: float | torch.Tensor,
    gamma: torch.Tensor | float,
    floor_ms: torch.Tensor | float,
) -> torch.Tensor:
    """Elastic boundary-pause target at speed ``s`` (ms): ``max(d1 * s**(-gamma), min(floor_ms, d1))``.

    Guarantees ``gamma < 1`` compresses pauses less than speech, preserves >= 200 ms sentence and
    >= 400 ms paragraph floors at 1.5x when the 1.0x pause is at least that long, and never
    artificially lengthens a pause beyond its 1.0x duration.
    """
    d1 = d1_ms.detach().float()
    s = torch.as_tensor(speed, device=d1.device, dtype=d1.dtype).clamp_min(0.25)
    g = torch.as_tensor(gamma, device=d1.device, dtype=d1.dtype)
    fl = torch.as_tensor(floor_ms, device=d1.device, dtype=d1.dtype)
    return torch.maximum(d1 * torch.pow(s, -g), torch.minimum(fl, d1))


# Objective spec §4.7 starting values. Each row is (token ids, gamma, floor_ms).
# The floor is min(floor, d1), so a 1.0x pause shorter than the floor is not lengthened.
# Ellipsis is grouped with the sentence class, matching the acoustic boundary groups.
# Clause is semicolon and colon. Dash and parenthesis have no phone id.
PAUSE_SPEED_LAW_V6: tuple[tuple[tuple[int, ...], float, float], ...] = (
    ((B_COMMA_ID,), 0.8, 0.0),
    ((B_SEMI_ID, B_COLON_ID), 0.5, 120.0),
    ((SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_ELLIPSIS_ID), 0.5, 200.0),
    ((B_PARAGRAPH_ID,), 0.4, 400.0),
)


def _pause_class_mask(phone_ids: torch.Tensor, valid: torch.Tensor, tokens: tuple[int, ...]) -> torch.Tensor:
    mask = torch.zeros_like(valid)
    for pid in tokens:
        mask = mask | (phone_ids == pid)
    return mask & valid


def pause_floor_15x_loss(
    pred_durs_fast: torch.Tensor,
    phone_ids: torch.Tensor,
    txt_pad: torch.Tensor,
    *,
    speed: float = 1.5,
    d1_pred_durs: torch.Tensor | None = None,
    phone_floor_frames: torch.Tensor | None = None,
) -> torch.Tensor:
    """§4.7 class-conditional pause law, plus the GT fastest-5% speech-phone floor.

    ``d*(s) = max(d1 * s**(-gamma), min(floor, d1))`` and the loss is a dead-zoned Huber
    on ``(log d_hat - log d*) / 0.25``, averaged over boundary tokens. ``d1`` is the 1.0x
    reference duration in 100 Hz frames.
    """
    d = pred_durs_fast.float()
    ids = phone_ids
    pad = txt_pad
    d1 = d1_pred_durs
    if d1 is not None:
        t = min(d.shape[-1], d1.shape[-1], ids.shape[-1], pad.shape[-1])
        d, d1, ids, pad = d[..., :t], d1[..., :t], ids[..., :t], pad[..., :t]
    else:
        t = min(d.shape[-1], ids.shape[-1], pad.shape[-1])
        d, ids, pad = d[..., :t], ids[..., :t], pad[..., :t]
    valid = ~pad
    loss = d.new_zeros(())
    pause_any = torch.zeros_like(valid)
    if d1 is not None:
        d1_ms = d1.detach().float() * 10.0
        d_ms = d * 10.0
        pieces: list[torch.Tensor] = []
        for tokens, gamma_b, floor_b in PAUSE_SPEED_LAW_V6:
            mask_b = _pause_class_mask(ids, valid, tokens)
            pause_any = pause_any | mask_b
            if mask_b.any():
                tgt_ms = speed_pause_target(d1_ms[mask_b], speed, gamma_b, floor_b)
                z = (torch.log(d_ms[mask_b].clamp_min(1.0)) - torch.log(tgt_ms.clamp_min(1.0))) / 0.25
                pieces.append(z)
        if pieces:
            loss = loss + deadzone_huber(torch.cat(pieces), 0.20).mean()
    else:
        for tokens, _gamma_b, _floor_b in PAUSE_SPEED_LAW_V6:
            pause_any = pause_any | _pause_class_mask(ids, valid, tokens)

    # GT fastest-5% per-phone duration floors for non-pause speech phones.
    if phone_floor_frames is not None and speed > 1.05:
        is_pause = pause_any | (ids == BREATH_ID) | (ids == BREATH_SOFT_ID) | (ids <= 2)
        m_sp = valid & (~is_pause)
        if m_sp.any():
            p_clamped = ids[m_sp].clamp(0, phone_floor_frames.numel() - 1)
            fl_sp = phone_floor_frames.to(d.device)[p_clamped]
            loss = loss + F.relu(fl_sp - d[m_sp]).mean() * 0.20

    l_mono, _ = pause_hierarchy_monotonicity_hinge(d, ids, pad)
    return loss + l_mono


def compute_gt_phone_duration_floors(ds: Any, vocab_size: int = 256, min_floor_frames: float = 2.0) -> torch.Tensor:
    """Compute GT fastest-5% per-phone frame duration floors from training alignment durations."""
    by_phone: dict[int, list[int]] = defaultdict(list)
    align_map = getattr(ds, "align", None)
    if isinstance(align_map, dict):
        for r in getattr(ds, "rows", []):
            ent = align_map.get(r["uid"])
            if not isinstance(ent, dict):
                continue
            pids = ent.get("phone_ids") or ent.get("phones") or []
            durs = ent.get("durs_100") or ent.get("durs") or []
            for p, d in zip(pids, durs):
                if isinstance(p, int) and 0 <= p < vocab_size and isinstance(d, (int, float)) and d > 0:
                    by_phone[p].append(int(d))
    floors = torch.full((vocab_size,), float(min_floor_frames), dtype=torch.float32)
    for pid, vals in by_phone.items():
        if len(vals) >= 10:
            q05 = float(np.percentile(vals, 5.0))
            floors[pid] = max(float(min_floor_frames), min(q05, 8.0))
    return floors


def punctuation_boundary_f0_contrast_loss(
    pred_pros: torch.Tensor,
    phone_ids: torch.Tensor,
    durs_100: torch.Tensor,
    txt_pad: torch.Tensor,
    *,
    win_frames: int = 10,
) -> torch.Tensor:
    """R1 Macro-Prosody: punctuation-conditioned terminal F0 slope contrast (`.` vs `,` vs `?` vs `!`)."""
    B, T, _ = pred_pros.shape
    f0_z = pred_pros[..., 0].float()
    vuv_p = pred_pros[..., 1].float().clamp(0.0, 1.0)
    pids = phone_ids.detach().cpu().tolist()
    durs = durs_100.detach().cpu().tolist()
    pads = txt_pad.detach().cpu().tolist()

    slopes: dict[str, list[torch.Tensor]] = {"period": [], "comma": [], "question": [], "exclaim": []}
    levels: dict[str, list[torch.Tensor]] = {"period": [], "exclaim": []}

    for b in range(B):
        cur = 0
        for p, d, is_pad in zip(pids[b], durs[b], pads[b]):
            if is_pad:
                break
            dur_i = max(0, int(round(float(d))))
            if p in (SP_LONG_ID, B_COMMA_ID, QUESTION_ID, EXCLAMATION_ID) and cur >= 6:
                s0 = max(0, cur - win_frames)
                s1 = min(T, cur)
                if s1 - s0 >= 4:
                    seg_f = f0_z[b, s0:s1]
                    seg_v = vuv_p[b, s0:s1].detach()
                    if float(seg_v.sum().item()) >= 2.0:
                        t_ax = torch.linspace(-1.0, 1.0, s1 - s0, device=f0_z.device, dtype=f0_z.dtype)
                        w_sum = seg_v.sum().clamp_min(1.0)
                        t_m = (t_ax * seg_v).sum() / w_sum
                        f_m = (seg_f * seg_v).sum() / w_sum
                        dt = t_ax - t_m
                        sl = ((dt * (seg_f - f_m)) * seg_v).sum() / ((dt * dt * seg_v).sum().clamp_min(1e-3))
                        if p == SP_LONG_ID:
                            slopes["period"].append(sl)
                            levels["period"].append(f_m)
                        elif p == B_COMMA_ID:
                            slopes["comma"].append(sl)
                        elif p == QUESTION_ID:
                            slopes["question"].append(sl)
                        elif p == EXCLAMATION_ID:
                            slopes["exclaim"].append(sl)
                            levels["exclaim"].append(f_m)
            cur += dur_i
            if cur >= T:
                break

    loss = f0_z.new_zeros(())
    n_terms = 0
    sl_p = torch.stack(slopes["period"]).mean() if slopes["period"] else None
    sl_c = torch.stack(slopes["comma"]).mean() if slopes["comma"] else None
    sl_q = torch.stack(slopes["question"]).mean() if slopes["question"] else None
    sl_e = torch.stack(slopes["exclaim"]).mean() if slopes["exclaim"] else None

    if sl_q is not None:
        loss = loss + F.relu(0.10 - sl_q)
        n_terms += 1
        if sl_p is not None:
            loss = loss + F.relu(0.20 - (sl_q - sl_p))
            n_terms += 1
        if sl_c is not None:
            loss = loss + F.relu(0.10 - (sl_q - sl_c))
            n_terms += 1
    if sl_p is not None:
        loss = loss + F.relu(sl_p + 0.02)
        n_terms += 1
        if sl_c is not None:
            loss = loss + F.relu(0.06 - (sl_c - sl_p))
            n_terms += 1
    if levels["exclaim"] and levels["period"]:
        lv_e = torch.stack(levels["exclaim"]).mean()
        lv_p = torch.stack(levels["period"]).mean()
        loss = loss + F.relu(0.15 - (lv_e - lv_p))
        n_terms += 1
    elif sl_e is not None:
        loss = loss + F.relu(0.08 - sl_e.abs())
        n_terms += 1
    return loss / float(max(n_terms, 1))


def breath_phrase_planning_loss(
    pred_durs: torch.Tensor,
    phone_ids: torch.Tensor,
    txt_pad: torch.Tensor,
) -> torch.Tensor:
    """R3 Macro-Prosody: breath duration scales monotonically with upcoming phrase length."""
    d = pred_durs.float()
    B, L = d.shape
    pids = phone_ids.detach().cpu().tolist()
    pads = txt_pad.detach().cpu().tolist()
    entries: list[tuple[int, torch.Tensor]] = []
    floor_pen: list[torch.Tensor] = []

    for b in range(B):
        valid_len = 0
        for i in range(L):
            if pads[b][i]:
                break
            valid_len = i + 1
        for i in range(valid_len):
            if pids[b][i] in (BREATH_ID, BREATH_SOFT_ID):
                next_len = 0
                for j in range(i + 1, valid_len):
                    pj = pids[b][j]
                    if pj in (SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_PARAGRAPH_ID, BREATH_ID, BREATH_SOFT_ID):
                        break
                    if pj not in (B_COMMA_ID,) and pj > 2:
                        next_len += 1
                di = d[b, i]
                entries.append((next_len, di))
                target_min = 12.0 + 0.30 * float(min(next_len, 65))
                floor_pen.append(F.relu(target_min - di))

    if not entries:
        return d.new_zeros(())
    loss = torch.stack(floor_pen).mean() * 0.10
    pair_pen: list[torch.Tensor] = []
    for idx_i, (li, di) in enumerate(entries):
        for lj, dj in entries[idx_i + 1 :]:
            if li >= lj + 8:
                pair_pen.append(F.relu(dj - di + 1.0))
            elif lj >= li + 8:
                pair_pen.append(F.relu(di - dj + 1.0))
    if pair_pen:
        loss = loss + torch.stack(pair_pen).mean() * 0.15
    return loss


def breath_timbre_diversity_loss(
    mel_post_1: torch.Tensor,
    mel_post_2: torch.Tensor,
    phone_ids: torch.Tensor,
    durs_100: torch.Tensor,
    *,
    target_max_cos: float = 0.80,
) -> torch.Tensor:
    """Encourage independent 4-dim breath-timbre draws to produce genuinely distinct breath spectra.

    Penalizes excess cosine similarity above `target_max_cos` (breaking v5's 0.973 templated breaths!)
    ONLY over frames belonging to `<breath>` / `<breath_soft>` tokens.
    """
    B, T, _ = mel_post_1.shape
    m1 = mel_post_1.float()
    m2 = mel_post_2.float()
    pids = phone_ids.detach().cpu().tolist()
    durs = durs_100.detach().cpu().tolist()
    penalties = []
    for b in range(B):
        cur = 0
        for p, d in zip(pids[b], durs[b]):
            end = min(T, cur + int(d))
            if p in (BREATH_ID, BREATH_SOFT_ID) and (end - cur) >= 4:
                v1 = m1[b, cur:end].mean(dim=0)
                v2 = m2[b, cur:end].mean(dim=0)
                cos = F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0), dim=-1).squeeze(0)
                penalties.append(F.relu(cos - target_max_cos).square())
            cur = end
            if cur >= T:
                break
    if not penalties:
        return m1.new_zeros(())
    return torch.stack(penalties).mean()


def _update_convex_swa(
    swa_sd: dict[str, torch.Tensor] | None,
    model_sd: dict[str, torch.Tensor],
    swa_count: int,
) -> dict[str, torch.Tensor]:
    """Pure Convex SWA running average: theta_swa = (1 - 1/n) * theta_swa + (1/n) * theta."""
    if swa_sd is None or swa_count <= 1:
        return {k: v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone() for k, v in model_sd.items()}
    alpha = 1.0 / float(swa_count)
    for k, v in model_sd.items():
        if v.is_floating_point():
            swa_sd[k].mul_(1.0 - alpha).add_(v.detach().cpu().float(), alpha=alpha)
        else:
            swa_sd[k] = v.detach().cpu().clone()
    return swa_sd


def save_diloco_e2e_delta(
    out_path: Path,
    ac_sd: dict[str, torch.Tensor],
    ac_anchor: dict[str, torch.Tensor],
    voc_sd: dict[str, torch.Tensor] | None,
    voc_anchor: dict[str, torch.Tensor] | None,
    *,
    worker_id: str,
    step: int,
    arch: str,
) -> Path:
    def _diff(cur: dict[str, torch.Tensor], anc: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            k: (v.detach().cpu().float() - anc[k].detach().cpu().float()).contiguous()
            for k, v in cur.items()
            if k in anc and anc[k].shape == v.shape and v.is_floating_point()
        }

    payload: dict[str, Any] = {
        "schema": "xsr.diloco_e2e_delta/v6",
        "worker_id": worker_id,
        "step": int(step),
        "arch": arch,
        "acoustic_delta": _diff(ac_sd, ac_anchor),
    }
    if voc_sd is not None and voc_anchor is not None:
        payload["vocoder_delta"] = _diff(voc_sd, voc_anchor)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[2, 3], required=True)
    ap.add_argument("--arch", default="v6", choices=["v5", "v6"], help="Track A (v5) or Track B (v6)")
    ap.add_argument("--preset", default="", help="Optional acoustic preset override")
    ap.add_argument("--vocos-preset", default="", help="Optional vocoder preset override")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--breath-bank", default="")
    ap.add_argument("--refbank", default="")
    ap.add_argument("--refbank-v6", default="", help="Frozen ReferenceBankV6 (.npz or prefix) for signed z-offsets, r_f, coupling scale & Route B quantiles")
    ap.add_argument("--core-only-adamw", action="store_true", help="Use CoreOnlyAdamWController (Adam moments see core gradients only)")
    ap.add_argument("--exclude-uids", default="", help="Optional extra UID exclusion file (fail-closed if specified and missing)")
    ap.add_argument("--splits-json", default="", help="Verified splits_v6.json (required fail-closed unless --allow-unsplit-smoke)")
    ap.add_argument("--splits-sha256", default="", help="Optional pinned manifest_sha256 for --splits-json")
    ap.add_argument("--allow-unsplit-smoke", action="store_true", help="Allow running without --splits-json ONLY for synthetic unit smoke tests")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-acoustic", default="")
    ap.add_argument("--init-vocoder", default="")
    ap.add_argument("--warmstart-v5-acoustic", default="", help="Warm-start Track B acoustic from v5 champion weights")
    ap.add_argument("--warmstart-v5-vocoder", default="", help="Warm-start Track B vocoder from v5 champion weights")
    ap.add_argument("--diloco-anchor", default="", help="DiLoCo anchor E2E checkpoint for delta tracking")
    ap.add_argument("--worker-id", default="worker0")
    ap.add_argument("--init-disc", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--jsr-ckpt", default="")
    ap.add_argument("--jsr-spm", default="")
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--voc-lr", type=float, default=4.0e-5)
    ap.add_argument("--disc-start", type=int, default=1_500)
    ap.add_argument("--multi-sentence-prob", type=float, default=0.55)
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--route-b-frames", type=int, default=320)
    ap.add_argument("--route-d-every", type=int, default=2, help="Target-anchored two-draw cadence")
    ap.add_argument("--rho0", type=float, default=0.05)
    ap.add_argument("--rho-levels", default="0.0,0.05,0.10,0.15")
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--freerun-temp", type=float, default=0.80)
    ap.add_argument("--qat", action="store_true", help="Enable Rust-exact Mixed-Precision INT8 QAT on acoustic")
    ap.add_argument("--qat-vocos", action="store_true", help="Enable Rust-exact Trunk-INT8 QAT on vocoder")
    ap.add_argument("--smoothquant-fold", action="store_true")
    ap.add_argument("--smoothquant-alpha", type=float, default=0.5)
    ap.add_argument("--smoothquant-calib-batches", type=int, default=16)
    ap.add_argument("--swa-start", type=int, default=0, help="Step to begin Pure Convex SWA averaging (0=off)")
    ap.add_argument("--swa-every", type=int, default=500)
    ap.add_argument("--sentinel-every", type=int, default=500, help="Periodic controller_dev sentinel refresh cadence in Stage 3")
    ap.add_argument("--save-every", type=int, default=2_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260608)
    ap.add_argument("--no-preload", action="store_true")
    args = ap.parse_args()

    if not HAS_HVO6:
        raise ImportError(
            f"xsr.hvo6 package is required to run train_v6_acoustic_e2e_48k.py (merge Lanes 1 & 2 first): {_HVO6_IMPORT_ERR}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device, amp_dtype = _select_device(args.device)

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    wh = cmvn["prosody_whitening"]

    exclude_uids: set[str] = set()
    if args.exclude_uids:
        if not os.path.isfile(args.exclude_uids):
            raise FileNotFoundError(f"RT-20 fail-closed: --exclude-uids not found: {args.exclude_uids}")
        exclude_uids = {ln.strip() for ln in Path(args.exclude_uids).read_text(encoding="utf-8").splitlines() if ln.strip()}

    splits_payload: dict[str, Any] | None = None
    allowed_uids: set[str] | None = None
    if args.splits_json:
        splits_payload = load_and_verify_splits(args.splits_json, expected_sha256=args.splits_sha256 or None)
        allowed_uids = set(splits_payload["splits"]["train"]) - exclude_uids
        print(
            f"[S{args.stage}-v6] Verified splits_v6.json sha256={splits_payload['manifest_sha256'][:16]}... "
            f"(train_allowed={len(allowed_uids)}, controller_dev={len(splits_payload['splits']['controller_dev'])}, "
            f"model_select={len(splits_payload['splits']['model_select'])}, locked_test={len(splits_payload['splits']['locked_test'])})",
            flush=True,
        )
    elif not args.allow_unsplit_smoke:
        raise ValueError(
            "RT-12 fail-closed: --splits-json splits_v6.json is required for training "
            "(pass --allow-unsplit-smoke ONLY for synthetic unit smoke tests)."
        )

    def_ac, def_voc = ARCH_PRESETS[args.arch]
    ac_preset = args.preset or def_ac
    voc_preset = args.vocos_preset or def_voc
    ac_cfg = ACOUSTIC_PRESETS[ac_preset]
    voc_cfg = VOCOS_PRESETS[voc_preset]

    ac = XsrAcousticModel(ac_cfg).to(device)
    ac_macs = estimate_acoustic_macs_per_sec(ac_cfg)
    print(
        f"[S{args.stage}-v6/{args.arch}] Acoustic={ac_preset} ({ac.num_params():,} params, "
        f"MACs/s={ac_macs['total_macs_m']:.1f}M: dec={ac_macs['decoder_macs_m']:.1f}M, flow={ac_macs['flow_refiner_macs_m']:.1f}M)",
        flush=True,
    )

    # Load acoustic weights (DiLoCo anchor > v5->v6 warmstart > init_acoustic)
    ac_anchor_sd: dict[str, torch.Tensor] | None = None
    voc_anchor_sd: dict[str, torch.Tensor] | None = None
    if args.diloco_anchor and not args.resume:
        if not os.path.exists(args.diloco_anchor):
            raise FileNotFoundError(f"--diloco-anchor not found (fail-closed): {args.diloco_anchor}")
        ack = torch.load(args.diloco_anchor, map_location="cpu", weights_only=False)
        ac_sd = _extract_sd(ack, ("swa", "ema", "acoustic", "model"))
        miss, unexp = ac.load_state_dict(ac_sd, strict=False)
        matched = len(ac.state_dict()) - len(miss)
        if matched < int(0.90 * len(ac.state_dict())):
            raise RuntimeError(f"DiLoCo acoustic anchor coverage too low ({matched}/{len(ac.state_dict())})")
        ac_anchor_sd = {k: v.detach().cpu().clone() for k, v in ac.state_dict().items()}
        print(f"[S{args.stage}-v6] Loaded DiLoCo acoustic anchor {args.diloco_anchor} ({matched}/{len(ac.state_dict())})", flush=True)
    elif args.warmstart_v5_acoustic and not args.resume:
        if not os.path.exists(args.warmstart_v5_acoustic):
            raise FileNotFoundError(f"--warmstart-v5-acoustic not found (fail-closed): {args.warmstart_v5_acoustic}")
        wck = torch.load(args.warmstart_v5_acoustic, map_location="cpu", weights_only=False)
        wsd = _extract_sd(wck, ("swa", "ema", "acoustic", "model"))
        if args.arch == "v6":
            ws_info = warmstart_acoustic_v6_from_v5(ac, wsd)
            covered = sum(int(ws_info.get(k, 0)) for k in ("exact", "partial", "pruned_ffn", "widened_flow"))
            target_n = len(ac.state_dict())
            if target_n == 0 or covered < int(0.90 * target_n):
                raise RuntimeError(f"RT-2 fail-closed: v5->v6 acoustic warmstart covered only {covered}/{target_n}: {ws_info}")
            print(f"[S{args.stage}-v6] Surgical v5->v6 acoustic warmstart ({covered}/{target_n} target tensors): {ws_info}", flush=True)
        else:
            miss, unexp = ac.load_state_dict(wsd, strict=False)
            matched = len(ac.state_dict()) - len(miss)
            if len(wsd) == 0 or matched < int(0.90 * len(wsd)):
                raise RuntimeError(f"RT-2 fail-closed: v5 acoustic init matched only {matched}/{len(wsd)}")
    elif args.init_acoustic and not args.resume:
        if not os.path.exists(args.init_acoustic):
            raise FileNotFoundError(f"--init-acoustic not found (fail-closed): {args.init_acoustic}")
        ick = torch.load(args.init_acoustic, map_location="cpu", weights_only=False)
        ac.load_state_dict(_extract_sd(ick, ("swa", "ema", "acoustic", "model")), strict=False)
    ac.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    ac.set_prosody_whitening(wh)
    if ac_anchor_sd is None:
        ac_anchor_sd = {k: v.detach().cpu().clone() for k, v in ac.state_dict().items()}

    # Dataset & DataLoader (multi-sentence crops for Route C)
    breath_bank = RealBreathRoomBank(args.breath_bank)
    ds = MultiSentenceJennyDatasetV5(
        str(cache_dir / "manifest_train.jsonl"), args.align_json, breath_bank, wh=wh,
        cache_dir=cache_dir, exclude_uids=exclude_uids, allowed_uids=allowed_uids,
        multi_sentence_prob=args.multi_sentence_prob, max_frames=args.max_frames,
        pt_dropout=0.25, load_wav=(args.stage == 3), preload_ram=not args.no_preload,
    )
    if splits_payload is not None:
        assert_train_eval_disjoint([r["uid"] for r in ds.rows], splits_payload, label=f"acoustic_s{args.stage}_ds")
    import hashlib as _hl
    _e2e_uids_sorted = sorted(r["uid"] for r in ds.rows)
    _e2e_uids_sha = _hl.sha256("\n".join(_e2e_uids_sorted).encode("utf-8")).hexdigest()
    (out_dir / "run_config.json").write_text(json.dumps({
        "schema": f"xsr.run_config.e2e_stage{args.stage}/v6",
        "worker_id": args.worker_id,
        "stage": args.stage,
        "arch": args.arch,
        "ac_preset": ac_preset,
        "voc_preset": voc_preset,
        "seed": args.seed,
        "splits_manifest_sha256": splits_payload["manifest_sha256"] if splits_payload is not None else "",
        "actual_train_uid_count": len(_e2e_uids_sorted),
        "actual_train_uid_sha256": _e2e_uids_sha,
    }, indent=2) + "\n", encoding="utf-8")
    sampler = BucketBatchSampler(ds, batch_size=args.batch_size, seed=args.seed)
    dl = DataLoader(
        ds, batch_sampler=sampler, num_workers=args.workers, collate_fn=collate_v5,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0),
    )
    phone_floor_frames = compute_gt_phone_duration_floors(ds, vocab_size=ac_cfg.vocab_size).to(device)
    print(
        f"[S{args.stage}-v6] Computed GT fastest-5% per-phone duration floors "
        f"(median={float(phone_floor_frames.median().item()):.2f} frames)",
        flush=True,
    )

    # Stage 3 Vocoder & Waveform Critics
    voc: XsrVocos | None = None
    voc_ema: XsrVocos | None = None
    disc_bs: nn.Module | None = None
    disc_tri: TriDiscriminatorV4 | None = None
    ms_mel_loss: MultiScaleMelLoss | None = None
    erb_ap_loss: nn.Module | None = None
    lvl4_voc: LivingVoiceVocoderLossV4 | None = None
    hpl_v6: nn.Module | None = None
    wavlm: FrozenWavLMCritic | None = None
    jsr_critic: JsrWaveformCriticV4 | None = None
    lattice_ctc: nn.Module | None = None

    if args.stage == 3:
        voc = XsrVocos(voc_cfg).to(device)
        vmacs = estimate_vocos_macs_per_sec(voc_cfg)
        print(
            f"[S3-v6/{args.arch}] Vocoder={voc_preset} ({voc.num_params():,} params, "
            f"MACs/s={vmacs['total_macs_m']:.1f}M)",
            flush=True,
        )
        if args.diloco_anchor and not args.resume:
            ack = torch.load(args.diloco_anchor, map_location="cpu", weights_only=False)
            vsd = _extract_sd(ack, ("vocoder_swa", "vocoder_ema", "vocoder", "vocos"))
            if isinstance(vsd, dict) and vsd is not ack:
                voc.load_state_dict(vsd, strict=False)
            voc_anchor_sd = {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()}
        elif args.warmstart_v5_vocoder and not args.resume:
            if not os.path.exists(args.warmstart_v5_vocoder):
                raise FileNotFoundError(f"--warmstart-v5-vocoder not found (fail-closed): {args.warmstart_v5_vocoder}")
            vck = torch.load(args.warmstart_v5_vocoder, map_location="cpu", weights_only=False)
            vsd = _extract_sd(vck, ("vocoder_swa", "vocoder_ema", "vocoder", "vocos", "swa", "ema", "model"))
            if voc_cfg.source_true_v6:
                vws = warmstart_vocos_v6_from_v5(voc, vsd)
                vcov = int(vws.get("exact", 0)) + int(vws.get("partial", 0))
                if len(vsd) == 0 or vcov < int(0.90 * len(vsd)):
                    raise RuntimeError(f"RT-2 fail-closed: v5->v6 vocoder warmstart covered only {vcov}/{len(vsd)}: {vws}")
                print(f"[S3-v6] Surgical v5->v6 vocoder warmstart ({vcov}/{len(vsd)}): {vws}", flush=True)
            else:
                vmiss, _ = voc.load_state_dict(vsd, strict=False)
                vmat = len(voc.state_dict()) - len(vmiss)
                if len(vsd) == 0 or vmat < int(0.90 * len(vsd)):
                    raise RuntimeError(f"RT-2 fail-closed: v5 vocoder init matched only {vmat}/{len(vsd)}")
        elif args.init_vocoder and not args.resume:
            if not os.path.exists(args.init_vocoder):
                raise FileNotFoundError(f"--init-vocoder not found (fail-closed): {args.init_vocoder}")
            vck = torch.load(args.init_vocoder, map_location="cpu", weights_only=False)
            voc.load_state_dict(_extract_sd(vck, ("vocoder_swa", "vocoder_ema", "vocoder", "vocos", "swa", "ema", "model")), strict=False)
        voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
        if voc_anchor_sd is None:
            voc_anchor_sd = {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()}

        disc_bs = BandSplitSpectralDiscriminator48k(sr=voc_cfg.sample_rate).to(device)
        disc_tri = TriDiscriminatorV4(sr=voc_cfg.sample_rate).to(device)
        ms_mel_loss = MultiScaleMelLoss(V2_48K).to(device)
        erb_ap_loss = AperiodicityAwareERBSpectralLoss(sr=voc_cfg.sample_rate).to(device)
        lvl4_voc = LivingVoiceVocoderLossV4(sr=voc_cfg.sample_rate, hop=voc_cfg.hop_samples, win=voc_cfg.win_samples).to(device)
        hpl_v6 = Hvo6WaveformFamilySuite(sr=voc_cfg.sample_rate, enforce_sentinel_split=True, use_twin_view=True).to(device)
        speed_inv_loss = SpeedInvarianceRateLoss().to(device)
        if not args.no_wavlm:
            wavlm = FrozenWavLMCritic(model_name=args.wavlm_model).to(device)
        if args.jsr_ckpt and args.jsr_spm and os.path.exists(args.jsr_ckpt) and os.path.exists(args.jsr_spm):
            jsr_critic = JsrWaveformCriticV4(args.jsr_ckpt, args.jsr_spm).to(device)
            jsr_adapter = _JsrLexicalRecognizerAdapter(jsr_critic).to(device)
            lattice_ctc = CompleteSpanLatticeCTCLoss(
                jsr_adapter, input_sr=voc_cfg.sample_rate, recognizer_sr=16_000, blank=0
            ).to(device)
            print("[S3-v6] Wired CompleteSpanLatticeCTCLoss on JsrWaveformCriticV4 adapter", flush=True)

    # Optional SmoothQuant + Rust-exact INT8 QAT (using fixed qat.py FP32 allowlist!)
    if args.smoothquant_fold and not args.resume:
        calibrate_and_apply_smoothquant(
            ac, voc, dl, device,
            n_batches=args.smoothquant_calib_batches, alpha=args.smoothquant_alpha,
        )
    if args.qat:
        q_ac = apply_int8_qat(ac, is_vocos=False, postnet_layers=0, v4_mixed_precision=True)
        print(f"[S{args.stage}-v6] Enabled Rust-exact INT8 QAT on {len(q_ac)} acoustic layers", flush=True)
    if args.qat_vocos and voc is not None:
        q_voc = apply_int8_qat(voc, is_vocos=True, postnet_layers=0, v4_mixed_precision=True)
        print(f"[S3-v6] Enabled Rust-exact INT8 QAT on {len(q_voc)} vocoder layers", flush=True)

    ac_ema = copy.deepcopy(ac).eval()
    for p in ac_ema.parameters():
        p.requires_grad_(False)
    ac_swa_sd: dict[str, torch.Tensor] | None = None
    voc_swa_sd: dict[str, torch.Tensor] | None = None
    swa_count = 0
    if voc is not None:
        voc_ema = copy.deepcopy(voc).eval()
        for p in voc_ema.parameters():
            p.requires_grad_(False)

    pros_ch_weights = torch.tensor([3.0] * 4 + [1.2] * 4 + [1.5] * 4 + [0.35] * 16, device=device, dtype=torch.float32)

    # Free-run prosody & rhythm critics (dead unused pros_disc & mel_disc removed!)
    hnd = HumanNormDistance(queue_size=512, min_pool=4).to(device)
    if args.refbank and os.path.exists(args.refbank) and args.refbank.endswith(".safetensors"):
        ref_bank = ReferenceBank.load(args.refbank, verify=True)
        hnd = HumanNormDistance.from_bank(ref_bank, queue_size=512).to(device)
    freerun_pros_loss = FreeRunProsodyLoss(hnd, temp=args.freerun_temp).to(device)
    art_loss = ArticulationRhythmLossV4().to(device)

    refbank_v6 = None
    if args.refbank_v6:
        refbank_v6 = load_refbank_v6(args.refbank_v6)
        if hpl_v6 is not None:
            hpl_v6.set_reference_bank(refbank_v6)
        print(
            f"[S{args.stage}-v6] Loaded ReferenceBankV6 ({args.refbank_v6}): "
            f"n_samples={refbank_v6.n_samples}, active={len(refbank_v6.active_feature_ids())}, "
            f"sentinel={len(refbank_v6.sentinel_feature_ids())}",
            flush=True,
        )

    # FullParameterBudgetController + earned RhoSchedule over the full trainable generator union
    ac_params = [p for p in ac.parameters() if p.requires_grad]
    voc_params = [p for p in voc.parameters() if p.requires_grad] if voc is not None else []
    gen_params = ac_params + voc_params

    rho_levels = tuple(float(x) for x in args.rho_levels.split(",") if x.strip())
    rho_sched = RhoSchedule(levels=rho_levels, transfer_min=0.50, floor=0.02, rho0=args.rho0)
    fam_shares = dict(NOMINAL_FAMILY_SHARES)
    controller = FullParameterBudgetController(gen_params, shares=fam_shares, rho=rho_sched)
    if refbank_v6 is not None:
        fam_rel = {f: float(refbank_v6.family_reliability(f)) for f in fam_shares}
        controller.set_step_factors(reliability=fam_rel)
        print(f"[S{args.stage}-v6] Set controller reliability r_f from ReferenceBankV6: {fam_rel}", flush=True)
    family_need: dict[str, float] = {f: 1.0 for f in fam_shares}
    core_only_opt: CoreOnlyAdamWController | None = None
    if args.core_only_adamw:
        core_only_opt = CoreOnlyAdamWController(
            gen_params, controller, lr=args.lr, betas=(0.8, 0.98), weight_decay=1e-4,
        )
        print(f"[S{args.stage}-v6] Enabled CoreOnlyAdamWController (core-only Adam moments)", flush=True)

    sentinel_auditor = None
    if args.stage == 3:
        sentinel_auditor = (
            AntiGoodhartSentinelAuditor.from_bank(refbank_v6)
            if refbank_v6 is not None
            else AntiGoodhartSentinelAuditor(SENTINEL_PARTITION_V6)
        )

    g_groups: list[dict[str, Any]] = [{"params": ac_params, "lr": args.lr}]
    if voc_params:
        g_groups.append({"params": voc_params, "lr": args.voc_lr})
    opt_g = torch.optim.AdamW(g_groups, betas=(0.8, 0.98), weight_decay=1e-4)

    d_params: list[torch.nn.Parameter] = []
    if disc_bs is not None:
        d_params += list(disc_bs.parameters())
    if disc_tri is not None:
        d_params += list(disc_tri.parameters())
    opt_d = (
        torch.optim.AdamW(d_params, lr=max(args.lr, args.voc_lr) * 1.1, betas=(0.8, 0.99), weight_decay=1e-4)
        if d_params
        else None
    )

    def _lr_mult(st: int) -> float:
        warm = min(1500, max(1, args.steps // 10))
        if st < warm:
            return float(st + 1) / float(warm)
        prog = min(1.0, (st - warm) / max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_mult)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_mult) if opt_d is not None else None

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
        if "controller" in rck:
            controller.load_state_dict(rck["controller"])
        for k, obj in (("opt_g", opt_g), ("opt_d", opt_d), ("sched_g", sched_g), ("sched_d", sched_d)):
            if k in rck and obj is not None and rck[k] is not None:
                obj.load_state_dict(rck[k])
        if "swa" in rck and isinstance(rck["swa"], dict):
            ac_swa_sd = rck["swa"]
            voc_swa_sd = rck.get("vocoder_swa")
            swa_count = int(rck.get("swa_count", 1))
        start_step = int(rck.get("step", 0))
        print(f"[S{args.stage}-v6] Resumed from {args.resume} at step {start_step}", flush=True)

    step = start_step
    t0 = time.time()
    anchor_baseline_mel_l1: float | None = None
    log_f = open(out_dir / f"train_stage{args.stage}_v6_{args.arch}.jsonl", "a", encoding="utf-8")
    stream_chunks = [4, 8, 16]
    dl_iter = iter(dl)

    def _next_batch() -> dict[str, Any]:
        nonlocal dl_iter
        try:
            return next(dl_iter)
        except StopIteration:
            dl_iter = iter(dl)
            return next(dl_iter)

    while step < args.steps:
        use_disc = (opt_d is not None) and (step >= args.disc_start)
        do_route_d = (args.stage == 3) and (step % max(1, args.route_d_every) == 0)

        opt_g.zero_grad(set_to_none=True)
        if use_disc and opt_d is not None:
            opt_d.zero_grad(set_to_none=True)

        grad_acc = GradientAccumulator(gen_params)
        stats: dict[str, float] = defaultdict(float)

        for micro in range(args.grad_accum):
            batch = _next_batch()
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

            # Route C streaming chunk selection from [4, 8, 16]
            dec_chunk = random.choice(stream_chunks)
            tc_choice = random.choice([8, 16, 32, 0])
            dur_scale_a = 1.0
            if random.random() < 0.25:
                avg_fpp = float(mel_lens.float().sum().item()) / max(float(phone_lens.float().sum().item()), 1.0)
                dur_scale_a = max(0.72, min(1.38, avg_fpp / 7.4))

            # =====================================================================
            # ROUTE A: Aligned acoustic + flows + aligned vocoder
            # =====================================================================
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                out_a = ac(
                    phone_ids, phone_lens, spk,
                    durs_100=durs_100, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                    clause_plan=clause_plans, dur_scale=dur_scale_a, chunk=dec_chunk, text_chunk=tc_choice,
                    return_balancer=True, prosody_temp=0.80,
                )

            with torch.autocast(device_type=device.type, enabled=False):
                T_a = min(T_max, out_a["mel_pre_norm"].shape[1])
                m_a = mel_mask[:, :T_a]
                m_af = m_a.float()
                t25_a = T_a // 4

                l_mel_pre = (F.l1_loss(out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), reduction="none").mean(dim=-1) * m_af).sum() / m_af.sum().clamp(min=1.0)
                l_seam = pack_seam_continuity_loss(out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), seam_weight=4.0, mask=m_a)
                l_plan = ac.clause_plan_flow.cfm_loss(out_a["h_txt_pre_plan"], clause_plans, out_a["txt_pad"]) if ac.clause_plan_flow is not None else mel_gt.new_zeros(())
                l_dur_cfm = ac.dur_flow.cfm_loss(out_a["h_txt"], torch.log1p(durs_100.float()), out_a["txt_pad"], token_weights=tok_w)
                pros_tgt_pack = build_whitened_prosody_pack(ac, log_f0_z, vuv, log_e_z, ap_4band, t25_a)
                l_pros_cfm = ac.prosody_flow.cfm_loss(
                    out_a["x_25"][:, :t25_a], pros_tgt_pack, out_a["pad_25"][:, :t25_a],
                    pack_weights=pack_w[:, :t25_a], channel_weights=pros_ch_weights, delta_curv_weight=0.25,
                )
                l_flow_mel = ac.flow_refiner.cfm_loss(
                    out_a["mel_pre_norm"][:, :T_a], mel_gt_norm[:, :T_a], out_a["h_up"][:, :T_a], m_a,
                    film_cond=out_a.get("film_cond")[:, :T_a] if out_a.get("film_cond") is not None else None,
                    shortcut_weight=1.0,
                )
                l_art, _ = art_loss(out_a["mel_post_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), mask=m_a)

                # Core acoustic anchor loss (strictly FP32)
                l_core = (
                    2.0 * l_mel_pre + 0.5 * l_seam + 0.8 * l_plan + 1.0 * l_dur_cfm
                    + 1.5 * l_pros_cfm + 2.0 * l_flow_mel + 0.5 * l_art + 0.05 * out_a["balancer"].float()
                )
                l_auditory = l_mel_pre + l_flow_mel + l_art
                l_content = mel_gt.new_zeros(())

                # =====================================================================
                # ROUTE C: Streaming consistency ([4,8,16] vs full) + Breath timbre diversity
                # =====================================================================
                l_stream_multi = mel_gt.new_zeros(())
                out_full = None
                if micro == 0:
                    with torch.no_grad():
                        out_full = ac(
                            phone_ids, phone_lens, spk, durs_100=durs_100,
                            log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                            clause_plan=clause_plans, chunk=0, text_chunk=0, prosody_temp=0.0,
                        )
                    l_stream_multi = (F.l1_loss(out_a["mel_pre_norm"][:, :T_a].float(), out_full["mel_pre_norm"][:, :T_a].float(), reduction="none").mean(dim=-1) * m_af).sum() / m_af.sum().clamp(min=1.0)

                l_breath_div = mel_gt.new_zeros(())
                if ac.breath_timbre_proj is not None and micro == 0:
                    out_a_b2 = ac(
                        phone_ids, phone_lens, spk,
                        durs_100=durs_100, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                        clause_plan=clause_plans, dur_scale=dur_scale_a, chunk=dec_chunk, text_chunk=tc_choice,
                        prosody_temp=0.80,
                    )
                    l_breath_div = breath_timbre_diversity_loss(
                        out_a["mel_post_norm"][:, :T_a], out_a_b2["mel_post_norm"][:, :T_a], phone_ids, durs_100
                    )

                # =====================================================================
                # ROUTE B: Free-Run (continuous speed mix {1.0, 1.25, 1.5, 1.75} + Macro-Prosody R1-R5)
                # =====================================================================
                l_fr_dhnd, _, fr_out = freerun_pros_loss(ac, phone_ids, phone_lens, spk)
                l_pause_1x, _ = pause_hierarchy_monotonicity_hinge(fr_out["pred_durs"], phone_ids, out_a["txt_pad"])
                # R1: punctuation-conditioned terminal F0 slope contrast (`.` vs `,` vs `?` vs `!`)
                l_r1_punct = punctuation_boundary_f0_contrast_loss(
                    out_a["vocoder_prosody"][:, :T_a], phone_ids, durs_100, out_a["txt_pad"],
                )
                # R3: breath-duration-to-next-phrase planning loss
                l_r3_breath = breath_phrase_planning_loss(fr_out["pred_durs"], phone_ids, out_a["txt_pad"])
                l_fr_pros = l_fr_dhnd + 0.5 * l_pause_1x + 0.25 * l_r1_punct
                l_breath_div = l_breath_div + 0.30 * l_r3_breath
                # Objective spec §4.7: plan-side terms never enter the waveform balancer.
                l_core = l_core + 0.5 * l_fr_pros + 0.2 * l_breath_div + 0.25 * l_stream_multi

                B_rb = min(B, 4)
                # Continuous speed curriculum {1.0, 1.25, 1.5, 1.75}
                speed_b = random.choices(SPEED_CURRICULUM_V6, weights=SPEED_CURRICULUM_WEIGHTS, k=1)[0]
                dur_scale_b = 1.0 / float(speed_b)
                out_free = ac.forward_closed_loop(
                    phone_ids[:B_rb], phone_lens[:B_rb], spk[:B_rb],
                    chunk=dec_chunk, text_chunk=tc_choice, max_t100=min(T_max, max(400, args.route_b_frames)),
                    dur_scale=dur_scale_b,
                )
                l_p15 = pause_floor_15x_loss(
                    out_free["pred_durs"],
                    phone_ids[:B_rb],
                    out_a["txt_pad"][:B_rb],
                    speed=speed_b,
                    d1_pred_durs=durs_100[:B_rb],
                    phone_floor_frames=phone_floor_frames,
                )
                l_core = l_core + 0.4 * l_p15
                stats["l_p15"] += float(l_p15.item()) / float(args.grad_accum)

                # =====================================================================
                # STAGE 3 WAVEFORM: Route A aligned + Route B free-run + Route D two-draw!
                # F5/F7/F8 below are waveform-suite families only.
                # =====================================================================
                fam_losses: dict[str, torch.Tensor] = {}
                wav_real_crop = wav_syn_a = wav_free_b = wav_ref_b = None

                if args.stage == 3 and voc is not None and wav_gt is not None and disc_bs is not None and disc_tri is not None:
                    cf_a = max(32, (min(128, int(mel_lens.min().item()), T_a) // 4) * 4)
                    n_s = (cf_a - 1) * 480 + 1920
                    mc_l, vp_l, va_l, f0_l, vuv_l, wr_l = [], [], [], [], [], []
                    use_gt_mel = (step % 3 == 0)
                    for b in range(B):
                        vb = min(int(mel_lens[b].item()), T_a)
                        s0 = random.randint(0, max(0, vb - cf_a))
                        e0 = s0 + cf_a
                        if use_gt_mel:
                            mc_l.append(mel_gt[b, s0:e0])
                            vp_l.append(torch.stack([log_f0_z[b, s0:e0], vuv[b, s0:e0], log_e_z[b, s0:e0]], dim=-1))
                            va_l.append(ap_4band[b, s0:e0])
                        else:
                            mc_l.append(out_a["mel_raw"][b, s0:e0])
                            vp_l.append(out_a["vocoder_prosody"][b, s0:e0])
                            va_l.append(out_a["vocoder_ap"][b, s0:e0])
                        f0_l.append(f0_hz[b, s0:e0])
                        vuv_l.append(vuv[b, s0:e0])
                        wr = wav_gt[b, s0 * 480 : s0 * 480 + n_s]
                        if wr.shape[-1] < n_s:
                            wr = F.pad(wr, (0, n_s - wr.shape[-1]))
                        wr_l.append(wr)

                    mel_a_b = torch.stack(mc_l)
                    vp_a = torch.stack(vp_l)
                    va_a = torch.stack(va_l)
                    f0_a = torch.stack(f0_l)
                    vuv_a = torch.stack(vuv_l)
                    wav_real_crop = torch.stack(wr_l).float()

                    seed1 = (args.seed + step * 31 + micro) & 0x7FFFFFFF
                    seed2 = (seed1 ^ 0x5A5A5A5A) + 1337

                    # Route A immutable SynthesisTrainingResult
                    res_a: SynthesisTrainingResult = voc(
                        mel_a_b, prosody=vp_a, ap_4band=va_a, f0_hz=f0_a, vuv=vuv_a,
                        seed=seed1, return_result=True, route_id="route_a",
                    )
                    Sm = min(wav_real_crop.shape[-1], res_a.waveform.shape[-1])
                    wav_real_crop = wav_real_crop[:, :Sm]
                    wav_syn_a = res_a.waveform[:, :Sm].float()

                    # Route D: Target-Anchored Two-Draw (independent immutable result -> ZERO overwrite of res_a!)
                    wav_d2: torch.Tensor | None = None
                    if do_route_d and micro == 0:
                        res_d2: SynthesisTrainingResult = voc(
                            mel_a_b, prosody=vp_a, ap_4band=va_a, f0_hz=f0_a, vuv=vuv_a,
                            seed=seed2, return_result=True, route_id="route_d_draw2",
                        )
                        wav_d2 = res_d2.waveform[:, :Sm].float()

                    # Core aligned waveform fidelity (strictly FP32)
                    l_ms_mel = ms_mel_loss(wav_syn_a, wav_real_crop)
                    l_erb_a, _ = erb_ap_loss(wav_syn_a, wav_real_crop)
                    l_cplx_a = voiced_compressed_complex_stft_loss(wav_syn_a, wav_real_crop, vuv=vuv_a, sr=voc_cfg.sample_rate)
                    l_lvl4_a, _ = lvl4_voc(
                        wav_real_crop, wav_syn_a, f0_a, vuv_a,
                        v4_aux=res_a.source_aux, anchor=res_a.anchor, update_dual=(step >= 500 and micro == 0),
                    )
                    l_core = l_core + 4.0 * l_ms_mel + 2.5 * l_erb_a + 0.3 * l_cplx_a + 0.5 * l_lvl4_a
                    l_auditory = l_auditory + l_ms_mel + l_erb_a
                    stats["l_ms_mel"] += float(l_ms_mel.item()) / float(args.grad_accum)
                    stats["l_erb"] += float(l_erb_a.item()) / float(args.grad_accum)

                    # HPL-v6 F1..F8 active-only families (RT-33 sentinel split + RT-35 NaN auto-disable + live speed physics)
                    hpl_fams, _ = hpl_v6(
                        wav_syn_a, wav_real_crop, f0_hz=f0_a, vuv=vuv_a, wav_syn_draw2=wav_d2,
                        speed=1.0 / max(float(dur_scale_a), 0.25),
                        controller=controller,
                        f0_first_center_s=1024.0 / float(voc_cfg.sample_rate),
                        ref_bank=refbank_v6,
                    )
                    for fk, fv in hpl_fams.items():
                        if fk in fam_shares:
                            fam_losses[fk] = (fam_losses[fk] + fv) if fk in fam_losses else fv

                    # Route C waveform-level streaming chunk consistency ([4, 8, 16] vs full chunk=0)
                    if out_full is not None and not use_gt_mel and micro == 0:
                        cf_st = min(64, cf_a)
                        with torch.no_grad():
                            mf_full = torch.stack([out_full["mel_raw"][b, :cf_st] for b in range(B)])
                            vp_full = torch.stack([out_full["vocoder_prosody"][b, :cf_st] for b in range(B)])
                            va_full = torch.stack([out_full["vocoder_ap"][b, :cf_st] for b in range(B)])
                            f0_full = f0_hz[:, :cf_st]
                            vuv_full = vuv[:, :cf_st]
                            wav_full_ref = voc(
                                mf_full, prosody=vp_full, ap_4band=va_full, f0_hz=f0_full, vuv=vuv_full,
                                seed=seed1, return_result=True, route_id="route_c_full",
                            ).waveform.float()
                        wav_chunk_c = voc(
                            out_a["mel_raw"][:, :cf_st], prosody=out_a["vocoder_prosody"][:, :cf_st],
                            ap_4band=out_a["vocoder_ap"][:, :cf_st], f0_hz=f0_hz[:, :cf_st], vuv=vuv[:, :cf_st],
                            seed=seed1, return_result=True, route_id="route_c_chunk",
                        ).waveform.float()
                        Sc_st = min(wav_full_ref.shape[-1], wav_chunk_c.shape[-1])
                        l_stream_wav = ms_mel_loss(wav_chunk_c[:, :Sc_st], wav_full_ref[:, :Sc_st].detach())
                        if torch.isfinite(l_stream_wav).all():
                            l_core = l_core + 0.5 * l_stream_wav

                    # Route B free-run waveform + CompleteSpanLatticeCTCLoss (protected content normal!)
                    Tf = out_free["mel_raw"].shape[1]
                    cf_b = min(args.route_b_frames, Tf)
                    vp_b = out_free["vocoder_prosody"][:, :cf_b]
                    va_b = out_free["vocoder_ap"][:, :cf_b]
                    f0_b = torch.exp((vp_b[..., 0].float() * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                    vuv_b = vp_b[..., 1].float().clamp(0.0, 1.0)
                    res_b: SynthesisTrainingResult = voc(
                        out_free["mel_raw"][:, :cf_b], prosody=vp_b, ap_4band=va_b, f0_hz=f0_b, vuv=vuv_b,
                        seed=seed1 + 7, return_result=True, route_id="route_b",
                    )
                    wav_free_b = res_b.waveform.float()
                    Sb = min(wav_free_b.shape[-1], wav_gt.shape[-1])
                    wav_free_b = wav_free_b[:, :Sb]
                    wav_ref_b = wav_gt[:B_rb, :Sb].float()

                    # Route B distributional manifold objective (quantile_w1_deadzone + RankGauss SW2 + MMD + PDC)
                    l_fr_man, _ = hpl_v6.free_run_manifold_loss(wav_free_b, wav_ref_b, ref_bank=refbank_v6)
                    if torch.isfinite(l_fr_man).all():
                        fam_losses["F5"] = (fam_losses["F5"] + 0.5 * l_fr_man) if "F5" in fam_losses else (0.5 * l_fr_man)

                    # RFC §2 / §6.3: Rate-invariance loss pairing fast free-run render against detached 1.0x twin
                    if speed_b > 1.05 and micro == 0:
                        with torch.no_grad():
                            out_1x_twin = ac.forward_closed_loop(
                                phone_ids[:B_rb], phone_lens[:B_rb], spk[:B_rb],
                                chunk=dec_chunk, text_chunk=tc_choice, max_t100=min(T_max, max(400, args.route_b_frames)),
                                dur_scale=1.0,
                            )
                            cf_t = min(args.route_b_frames, out_1x_twin["mel_raw"].shape[1])
                            vp_t = out_1x_twin["vocoder_prosody"][:, :cf_t]
                            va_t = out_1x_twin["vocoder_ap"][:, :cf_t]
                            f0_t = torch.exp((vp_t[..., 0].float() * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                            vuv_t = vp_t[..., 1].float().clamp(0.0, 1.0)
                            wav_1x_twin = voc(
                                out_1x_twin["mel_raw"][:, :cf_t], prosody=vp_t, ap_4band=va_t, f0_hz=f0_t, vuv=vuv_t,
                                seed=seed1 + 7, return_result=True, route_id="route_b_1x_twin",
                            ).waveform.float()
                        l_rate_inv, _ = speed_inv_loss(wav_free_b, wav_1x_twin, speed=float(speed_b))
                        if torch.isfinite(l_rate_inv).all():
                            l_core = l_core + 0.5 * l_rate_inv

                    if lattice_ctc is not None and jsr_critic is not None:
                        complete_m = out_free["len_100"] <= cf_b
                        if complete_m.any():
                            ctc_idxs = [b for b in range(B_rb) if bool(complete_m[b]) and texts[b].strip()]
                            if ctc_idxs:
                                from xsr.jsr_critic import _clean_text_for_jsr
                                idx_t = torch.tensor(ctc_idxs, device=device, dtype=torch.long)
                                w_sel = wav_free_b.index_select(0, idx_t)
                                w_lens = (out_free["len_100"].index_select(0, idx_t) * 480).clamp(max=Sb)
                                lex_tgts = [
                                    [p + 1 for p in jsr_critic.jsr.sp.encode(_clean_text_for_jsr(texts[b]), out_type=int)]
                                    for b in ctc_idxs
                                ]
                                ctc_res = lattice_ctc(
                                    w_sel, w_lens,
                                    lexical_targets=lex_tgts,
                                    complete_span=torch.ones(len(ctc_idxs), dtype=torch.bool, device=device),
                                )
                                l_ctc = ctc_res.lexical if hasattr(ctc_res, "lexical") else (ctc_res.loss if hasattr(ctc_res, "loss") else ctc_res)
                                if isinstance(l_ctc, torch.Tensor) and l_ctc.requires_grad and torch.isfinite(l_ctc).all():
                                    l_content = l_content + l_ctc
                                    l_core = l_core + 1.5 * l_ctc
                                    stats["l_ctc"] += float(l_ctc.item()) / float(args.grad_accum)

                    if wavlm is not None:
                        with torch.no_grad():
                            f_r, _ = wavlm.extract_layers(wav_ref_b)
                        f_s, _ = wavlm.extract_layers(wav_free_b)
                        l_fr_wlm = sum(differentiable_ssl_frechet_distance(fs.float(), fr.float()) for fs, fr in zip(f_s, f_r)) / max(len(f_s), 1)
                        l_wlm_a = wavlm.feature_matching_loss(wav_real_crop, wav_syn_a).float()
                        l_core = l_core + 2.0 * l_wlm_a + 1.0 * l_fr_wlm
                        l_auditory = l_auditory + l_wlm_a

                    # Discriminator step (outside generator controller!)
                    if use_disc:
                        yr_bs, yf_bs, _, _ = _call_disc(disc_bs, wav_real_crop.detach(), wav_syn_a.detach())
                        yr_tr, yf_tr, _, _ = _call_disc(disc_tri, wav_real_crop.detach(), wav_syn_a.detach())
                        yr_b, yf_b, _, _ = _call_disc(disc_bs, wav_ref_b.detach(), wav_free_b.detach())
                        l_d_wav = hinge_disc_loss(yr_bs, yf_bs) + 0.5 * hinge_disc_loss(yr_tr, yf_tr) + 0.5 * hinge_disc_loss(yr_b, yf_b)
                        (l_d_wav / float(args.grad_accum)).backward()
                        stats["d_loss"] += float(l_d_wav.item()) / float(args.grad_accum)

                        for p in d_params:
                            p.requires_grad_(False)
                        _, yf_g_bs, fmr_bs, fmg_bs = _call_disc(disc_bs, wav_real_crop, wav_syn_a, no_grad_real=True)
                        _, yf_g_b, _, _ = _call_disc(disc_bs, wav_ref_b, wav_free_b, no_grad_real=True)
                        l_adv_a, l_fm_a = hinge_gen_fm_loss(yf_g_bs, fmr_bs, fmg_bs)
                        l_adv_b, _ = hinge_gen_fm_loss(yf_g_b, [], [])
                        l_core = l_core + 0.5 * (l_adv_a + 0.5 * l_adv_b) + 1.5 * l_fm_a
                        for p in d_params:
                            p.requires_grad_(True)

                # Collect exact full-parameter gradients for FullParameterBudgetController
                g_core = all_generator_grads(l_core, gen_params, retain_graph=True)
                g_aud = all_generator_grads(l_auditory, gen_params, retain_graph=True)
                grad_acc.add("core", g_core)
                grad_acc.add("auditory", g_aud)
                if l_content.requires_grad:
                    g_cont = all_generator_grads(l_content, gen_params, retain_graph=True)
                    grad_acc.add("content", g_cont)

                active_fams = [(k, v) for k, v in fam_losses.items() if k in fam_shares and isinstance(v, torch.Tensor) and v.requires_grad]
                for idx_f, (fk, fv) in enumerate(active_fams):
                    gf = all_generator_grads(fv, gen_params, retain_graph=((idx_f + 1) < len(active_fams)))
                    grad_acc.add(fk, gf)
                grad_acc.end_microbatch()
                stats["l_core"] += float(l_core.item()) / float(args.grad_accum)

        # Update detached step factors (support v_f, need s_f) + Controller combine/apply (or CoreOnlyAdamW)
        if hpl_v6 is not None:
            step_support = {
                f: support_from_count(hpl_v6.last_support_counts.get(f, 0), 1)
                for f in fam_shares
            }
        else:
            step_support = {f: (1.0 if f in fam_losses else 0.0) for f in fam_shares}
        controller.set_step_factors(support=step_support, need=family_need)
        reduced = grad_acc.finalize(mean_over_micro=True)
        g0 = reduced["core"]
        protected = {"core": g0, "auditory": reduced["auditory"]}
        if "content" in reduced:
            protected["content"] = reduced["content"]
        fam_grads = {k: v for k, v in reduced.items() if k in fam_shares}

        if use_disc and opt_d is not None and sched_d is not None:
            torch.nn.utils.clip_grad_norm_(d_params, 2.0)
            opt_d.step()
            sched_d.step()

        if core_only_opt is not None:
            core_only_opt.lr = args.lr * _lr_mult(step)
            co_info = core_only_opt.step(g0, fam_grads, protected=protected)
            ctrl_reason = str(co_info.get("cone_reason", co_info.get("reason", "core_only_ok")))
            ctrl_min_cos = 0.0
        else:
            ctrl_step = controller.combine(g0, fam_grads, protected=protected)
            ctrl_reason = str(ctrl_step.reason)
            ctrl_min_cos = float(ctrl_step.diagnostics.get("min_protected_cos", 0.0))
            if controller.apply(ctrl_step):
                torch.nn.utils.clip_grad_norm_(gen_params, 2.0)
                opt_g.step()
                sched_g.step()

        # EMA + Pure Convex SWA updates
        with torch.no_grad():
            ema_d = 0.995 if step < 2000 else 0.999
            for pe, p in zip(ac_ema.parameters(), ac.parameters()):
                pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)
            if voc is not None and voc_ema is not None:
                for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                    pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)
            if args.swa_start > 0 and (step + 1) >= args.swa_start and ((step + 1) % args.swa_every == 0):
                swa_count += 1
                ac_swa_sd = _update_convex_swa(ac_swa_sd, ac.state_dict(), swa_count)
                if voc is not None:
                    voc_swa_sd = _update_convex_swa(voc_swa_sd, voc.state_dict(), swa_count)

        step += 1
        if step % 50 == 0 or step == 1:
            sps = max(1, step - start_step) / max(time.time() - t0, 1e-3)
            rec = {
                "step": step,
                "stage": args.stage,
                "arch": args.arch,
                "l_core": round(stats["l_core"], 4),
                "l_ms_mel": round(stats["l_ms_mel"], 4),
                "l_erb": round(stats["l_erb"], 4),
                "l_ctc": round(stats["l_ctc"], 4),
                "l_p15": round(stats["l_p15"], 4),
                "rho": round(controller.rho, 4),
                "min_cos": round(ctrl_min_cos, 4),
                "ctrl_reason": ctrl_reason,
                "sps": round(sps, 2),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"[S{args.stage}-v6/{args.arch} {step:6d}/{args.steps}] core={rec['l_core']:.3f} "
                f"mel={rec['l_ms_mel']:.3f} erb={rec['l_erb']:.3f} ctc={rec['l_ctc']:.3f} "
                f"p15={rec['l_p15']:.3f} rho={rec['rho']:.3f} cos={rec['min_cos']:+.3f} | {sps:.2f} it/s",
                flush=True,
            )

        if (
            args.stage == 3
            and sentinel_auditor is not None
            and hpl_v6 is not None
            and voc_ema is not None
            and splits_payload is not None
            and args.sentinel_every > 0
            and (step % args.sentinel_every == 0 or step == args.steps)
        ):
            try:
                cdev_uids = set(splits_payload["splits"]["controller_dev"])
                dev_mpath = cache_dir / "manifest_dev.jsonl"
                if dev_mpath.is_file():
                    cdev_rows = [
                        json.loads(ln)
                        for ln in dev_mpath.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    cdev_rows = [r for r in cdev_rows if r["uid"] in cdev_uids][:24]
                    if cdev_rows:
                        was_tr_v = voc_ema.training
                        was_tr_a = ac_ema.training
                        voc_ema.eval()
                        ac_ema.eval()
                        acc_gen: dict[str, list[float]] = {}
                        acc_ref: dict[str, list[float]] = {}
                        acc_fr1x: dict[str, list[float]] = {}
                        acc_fr15x: dict[str, list[float]] = {}
                        cdev_mel_l1s: list[float] = []
                        cdev_ctc_losses: list[float] = []
                        cdev_p15_ms: list[float] = []
                        lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
                        le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
                        align_map = getattr(ds, "align", {}) or {}
                        with torch.no_grad():
                            for idx_c, r in enumerate(cdev_rows):
                                fp = str(cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
                                wp = str(cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
                                with np.load(fp) as z:
                                    mel_c = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
                                    f0_c = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
                                    vuv_c = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
                                    lf0_zc = (z["log_f0_hz"].astype(np.float32) - lf0_m) / lf0_s
                                    le_zc = (z["log_e_raw"].astype(np.float32) - le_m) / le_s
                                    pros_c = torch.from_numpy(np.stack([lf0_zc, z["vuv"].astype(np.float32), le_zc], axis=-1)).unsqueeze(0).to(device)
                                    ap_c = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)
                                res_c = voc_ema(mel_c, prosody=pros_c, ap_4band=ap_c, f0_hz=f0_c, vuv=vuv_c, seed=0x5853_5236, return_result=True)
                                gt_c, _ = sf.read(wp, dtype="float32")
                                Sc = min(len(gt_c), res_c.waveform.shape[-1])
                                gt_ct = torch.from_numpy(gt_c[:Sc]).unsqueeze(0).to(device)
                                syn_ct = res_c.waveform[:, :Sc].float()
                                if ms_mel_loss is not None:
                                    cdev_mel_l1s.append(float(ms_mel_loss(syn_ct, gt_ct).item()))

                                if refbank_v6 is not None:
                                    gf = extract_utterance_features_v6(syn_ct, sr=voc_cfg.sample_rate)
                                    rf = extract_utterance_features_v6(gt_ct, sr=voc_cfg.sample_rate)
                                    for mk, mv in gf.items():
                                        acc_gen.setdefault(mk, []).append(mv)
                                    for mk, mv in rf.items():
                                        acc_ref.setdefault(mk, []).append(mv)
                                else:
                                    sm = hpl_v6.evaluate_sentinel_metrics(
                                        syn_ct, gt_ct, f0_hz=f0_c, vuv=vuv_c,
                                        f0_first_center_s=1024.0 / float(voc_cfg.sample_rate),
                                    )
                                    sm_r = hpl_v6.evaluate_sentinel_metrics(
                                        gt_ct, gt_ct, f0_hz=f0_c, vuv=vuv_c,
                                        f0_first_center_s=1024.0 / float(voc_cfg.sample_rate),
                                    )
                                    for mk, mv in sm.items():
                                        acc_gen.setdefault(mk, []).append(mv)
                                    for mk, mv in sm_r.items():
                                        acc_ref.setdefault(mk, []).append(mv)

                                # Also audit ac_ema free-run (1.0x & 1.5x) alongside voc_ema on controller_dev!
                                if idx_c < 8:
                                    ent = align_map.get(r["uid"])
                                    p_seq = ent.get("phone_ids") if isinstance(ent, dict) else None
                                    if p_seq and len(p_seq) >= 4:
                                        pt = torch.tensor([p_seq], dtype=torch.long, device=device)
                                        pl = torch.tensor([len(p_seq)], dtype=torch.long, device=device)
                                        sp_t = torch.zeros(1, dtype=torch.long, device=device)
                                        for sp_tag, ds_val, bucket_d in (
                                            ("1x", 1.0, acc_fr1x),
                                            ("15x", 2.0 / 3.0, acc_fr15x),
                                        ):
                                            of_c = ac_ema.forward_closed_loop(
                                                pt, pl, sp_t, chunk=8, text_chunk=16, max_t100=600, dur_scale=ds_val,
                                            )
                                            cf_c = of_c["mel_raw"].shape[1]
                                            vp_cc = of_c["vocoder_prosody"][:, :cf_c]
                                            va_cc = of_c["vocoder_ap"][:, :cf_c]
                                            f0_cc = torch.exp((vp_cc[..., 0].float() * ac_ema.wh_lf0_std + ac_ema.wh_lf0_mean).clamp(4.1, 6.4))
                                            vuv_cc = vp_cc[..., 1].float().clamp(0.0, 1.0)
                                            w_fr = voc_ema(
                                                of_c["mel_raw"][:, :cf_c], prosody=vp_cc, ap_4band=va_cc,
                                                f0_hz=f0_cc, vuv=vuv_cc, seed=0x5853_5236, return_result=True,
                                            ).waveform.float()
                                            if refbank_v6 is not None and w_fr.shape[-1] >= int(0.4 * voc_cfg.sample_rate):
                                                fr_f = extract_utterance_features_v6(w_fr, sr=voc_cfg.sample_rate)
                                                for mk, mv in fr_f.items():
                                                    bucket_d.setdefault(mk, []).append(mv)
                                                    if sp_tag == "1x":
                                                        acc_gen.setdefault(mk, []).append(mv)
                                            if sp_tag == "15x":
                                                pd_c = of_c["pred_durs"][0].detach().cpu()
                                                for pi_v, di_v in zip(p_seq, pd_c.tolist()):
                                                    if pi_v in (SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_PARAGRAPH_ID):
                                                        cdev_p15_ms.append(float(di_v) * 10.0)
                                            elif lattice_ctc is not None and jsr_critic is not None and r.get("text", "").strip():
                                                from xsr.jsr_critic import _clean_text_for_jsr
                                                tgts_c = [[p_i + 1 for p_i in jsr_critic.jsr.sp.encode(_clean_text_for_jsr(r["text"]), out_type=int)]]
                                                if tgts_c[0]:
                                                    cr_c = lattice_ctc(
                                                        w_fr, torch.tensor([w_fr.shape[-1]], device=device, dtype=torch.long),
                                                        lexical_targets=tgts_c,
                                                        complete_span=torch.ones(1, dtype=torch.bool, device=device),
                                                    )
                                                    lv_c = cr_c.lexical if hasattr(cr_c, "lexical") else cr_c
                                                    if isinstance(lv_c, torch.Tensor) and torch.isfinite(lv_c):
                                                        cdev_ctc_losses.append(float(lv_c.item()))
                        if was_tr_v:
                            voc_ema.train()
                        if was_tr_a:
                            ac_ema.train()

                        cur_anchor_l1 = float(np.mean(cdev_mel_l1s)) if cdev_mel_l1s else float("nan")
                        if anchor_baseline_mel_l1 is None and math.isfinite(cur_anchor_l1):
                            anchor_baseline_mel_l1 = cur_anchor_l1
                        p15_med_ms = float(np.median(cdev_p15_ms)) if cdev_p15_ms else None
                        ctc_mean = float(np.mean(cdev_ctc_losses)) if cdev_ctc_losses else None
                        anchor_ok = (
                            math.isfinite(cur_anchor_l1)
                            and (anchor_baseline_mel_l1 is None or cur_anchor_l1 <= anchor_baseline_mel_l1 * 1.05 + 0.05)
                            and (p15_med_ms is None or p15_med_ms >= 140.0)
                        )
                        wer_ok = (ctc_mean is None) or (math.isfinite(ctc_mean) and ctc_mean < 5.0)

                        if refbank_v6 is not None:
                            z_offsets: dict[str, float] = {}
                            for fid in refbank_v6.feature_ids:
                                vals = acc_gen.get(fid)
                                if vals:
                                    med_g = float(np.median(vals))
                                    z_offsets[fid] = float(refbank_v6.robust_z(np.array([med_g]), [fid])[0])
                            audits = sentinel_auditor.record_refresh(z_offsets, step=step)
                            for fam_k in fam_shares:
                                act_ids = refbank_v6.active_feature_ids(fam_k)
                                zs = [abs(z_offsets[i]) for i in act_ids if i in z_offsets and math.isfinite(z_offsets[i])]
                                if zs:
                                    family_need[fam_k] = need_from_deficit(
                                        float(np.mean(zs)), refbank_v6.family_noise_floor(fam_k), width=1.0,
                                    )
                            n_act = len(refbank_v6.active_feature_ids())
                            n_sen = len(refbank_v6.sentinel_feature_ids())
                        else:
                            mean_m = {mk: float(np.mean(vs)) for mk, vs in acc_gen.items() if vs}
                            audits = sentinel_auditor.record_refresh(mean_m, step=step)
                            n_act = sum(len(v["active"]) for v in SENTINEL_PARTITION_V6.values())
                            n_sen = sum(len(v["sentinel"]) for v in SENTINEL_PARTITION_V6.values())

                        deltas = sentinel_auditor.apply_to(controller, audits) if audits else {}
                        t_agg = sentinel_auditor.family_transfer(audits) if audits else None
                        if audits and t_agg is not None:
                            rho_sched.evaluate(wer_ok=wer_ok, anchor_ok=anchor_ok, transfer_ratio=t_agg)
                        _corr = compute_sentinel_active_correlations(acc_gen, sentinel_auditor.partition)
                        signed_ov = compute_signed_overshoot(acc_gen, acc_ref, sentinel_auditor.partition)
                        receipt = {
                            "schema": "xsr.sentinel_receipt/v6",
                            "stage": 3,
                            "step": step,
                            "evidence_split": "controller_dev",
                            "splits_manifest_sha256": splits_payload["manifest_sha256"],
                            "partition_sha256": hpl_v6.partition_sha256,
                            "refbank_v6": str(args.refbank_v6),
                            "n_utts": len(cdev_rows),
                            "n_active": n_act,
                            "n_sentinel": n_sen,
                            "sentinel_fraction": round(float(n_sen) / max(float(n_act + n_sen), 1.0), 3),
                            "transfer_ratio": t_agg,
                            "transfer_ratio_min": t_agg,
                            "anchor_mel_l1": round(cur_anchor_l1, 4) if math.isfinite(cur_anchor_l1) else None,
                            "freerun_15x_pause_median_ms": round(p15_med_ms, 1) if p15_med_ms is not None else None,
                            "freerun_1x_ctc_mean": round(ctc_mean, 4) if ctc_mean is not None else None,
                            "freerun_1x_n_clips": len(acc_fr1x.get("F1/f0_med_oct", [])),
                            "freerun_15x_n_clips": len(acc_fr15x.get("F1/f0_med_oct", [])),
                            "anchor_ok": bool(anchor_ok),
                            "wer_ok": bool(wer_ok),
                            "rho_after": controller.rho,
                            "family_need": {k: round(v, 4) for k, v in family_need.items()},
                            "trust_deltas": deltas,
                            "sentinel_active_correlation": _corr,
                            "signed_overshoot_delta_m": signed_ov,
                            "nonfinite_drops": dict(hpl_v6.nonfinite_drops),
                            "families": {f: {
                                "delta_active": a.delta_active,
                                "delta_sentinel": a.delta_sentinel,
                                "transfer_ratio": a.transfer_ratio,
                                "overshoot_fraction": a.overshoot_fraction,
                                "decay": a.decay,
                                "reasons": a.reasons,
                            } for f, a in audits.items()},
                        }
                        (out_dir / "sentinel_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                        print(
                            f"  >>> [S3 SENTINEL controller_dev step {step}] T={t_agg} anchor_l1={cur_anchor_l1:.4f} "
                            f"p15_ms={p15_med_ms} rho={controller.rho:.3f}",
                            flush=True,
                        )
            except Exception as exc:
                print(f"  [S3 sentinel refresh warning] {exc}", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck: dict[str, Any] = {
                "schema": "xsr.ckpt.e2e/v6",
                "step": step,
                "stage": args.stage,
                "arch": args.arch,
                "cfg": ac_cfg.to_dict(),
                "vocoder_cfg": voc_cfg.to_dict(),
                "prosody_whitening": wh,
                "acoustic": ac.state_dict(),
                "ema": ac_ema.state_dict(),
                "swa": ac_swa_sd,
                "swa_count": swa_count,
                "controller": controller.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict() if opt_d is not None else None,
                "sched_g": sched_g.state_dict(),
                "sched_d": sched_d.state_dict() if sched_d is not None else None,
            }
            if voc is not None and voc_ema is not None:
                ck["vocoder"] = voc.state_dict()
                ck["vocoder_ema"] = voc_ema.state_dict()
                ck["vocoder_swa"] = voc_swa_sd
            torch.save(ck, out_dir / f"e2e_stage{args.stage}_v6_latest.pt")
            if step % (args.save_every * 2) == 0 or step == args.steps:
                torch.save(ck, out_dir / f"e2e_stage{args.stage}_v6_step{step}.pt")
            save_diloco_e2e_delta(
                out_dir / "diloco_worker_delta.pt",
                ac.state_dict(), ac_anchor_sd,
                voc.state_dict() if voc is not None else None, voc_anchor_sd,
                worker_id=args.worker_id, step=step, arch=args.arch,
            )
            print(f"  [Saved] {out_dir / f'e2e_stage{args.stage}_v6_latest.pt'} + diloco_worker_delta.pt (step {step})", flush=True)

    log_f.close()


if __name__ == "__main__":
    main()
