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

Budget gate (`--rho-floor`, `--rho-target`, `--transfer-min`, `--gate-*`): rho moves inside
`[--rho-floor, --rho-target]`.  The anchor / pause / CTC gates are measured against a step-0
`controller_dev` baseline of this very model, so a warm-started model is never failed for a value
it started with.  `/v3` physiology numbers (`rise-20`, `pre-echo`, `pct_bandpass`) are computed by
the frozen benchmark functions in a child process and are log-only: nothing in this file reads
them back into rho, trust, or checkpoint selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

PHYSIO_SCHEMA = "xsr.physio_monitor/v3"


def _physio_worker_main(job_path: str) -> int:
    """Child-process entry: score wav files with the frozen `/v3` benchmark functions.

    Runs in its own interpreter because importing the benchmark module pins
    `CUDA_VISIBLE_DEVICES=""` and BLAS thread counts for that process; none of that may reach the
    trainer.  Reads a job JSON, writes `job["out"]` atomically, and never touches the model.
    """
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_path = Path(job["out"])
    result: dict[str, Any] = {"schema": PHYSIO_SCHEMA, "step": job.get("step"), "ok": False}
    try:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import numpy as _np

        import eval_v6_competitor_superloss as bench

        result["formula_version"] = getattr(bench, "FORMULA_VERSION", None)
        metric = None
        bank_path = job.get("anchor_bank") or ""
        if bank_path:
            raw = Path(bank_path).read_bytes()
            bank = json.loads(raw.decode("utf-8"))
            profiles = [p for p in bank.get("speakers", {}).values() if isinstance(p, dict)]
            metric = bench._build_whitened_pct_bandpass_metric(profiles)
            result["anchor_bank_sha256"] = hashlib.sha256(raw).hexdigest()
            result["anchor_bank_n_speakers"] = len(profiles)

        def _score(paths: list[str]) -> dict[str, Any]:
            r20, pre, mod, vs, vf = [], [], [], [], []
            n_ok = 0
            for p in paths:
                clip = bench._analyze_clip_v6_worker(p)
                if clip is None:
                    continue
                n_ok += 1
                if len(clip["onset_r20"]):
                    r20.append(clip["onset_r20"])
                    pre.append(clip["onset_pre"])
                if math.isfinite(float(clip["mod_gt_12_5hz"])):
                    mod.append(float(clip["mod_gt_12_5hz"]))
                if len(clip["bp_vs"]):
                    vs.append(clip["bp_vs"])
                    vf.append(clip["bp_vf"])
            vec = bench._pct_bandpass_vec_from_velocities(vs, vf)
            has_vec = bool(vs) and any(abs(x) > 0.0 for x in vec)
            return {
                "n_clips": n_ok,
                "n_onsets": int(sum(len(x) for x in r20)),
                "onset_rise20_ms_med": round(float(_np.median(_np.concatenate(r20))), 4) if r20 else None,
                "onset_pre_echo_db_med": round(float(_np.median(_np.concatenate(pre))), 4) if pre else None,
                "mod_gt_12_5hz_share": round(float(_np.median(mod)), 5) if mod else None,
                "pct_bandpass_dist": (
                    bench._eval_whitened_pct_bandpass(vec, metric) if (metric is not None and has_vec) else None
                ),
                "_pct_vec": vec if has_vec else None,
            }

        sets = {name: _score(list(paths)) for name, paths in job["sets"].items()}
        ref_vec = sets.get("ref", {}).get("_pct_vec")
        rms_vs_ref: dict[str, float] = {}
        for name, sc in sets.items():
            if name == "ref" or ref_vec is None or sc.get("_pct_vec") is None:
                continue
            diff = _np.asarray(sc["_pct_vec"], dtype=_np.float64) - _np.asarray(ref_vec, dtype=_np.float64)
            rms_vs_ref[name] = round(float(_np.sqrt(_np.mean(diff * diff))), 5)
        result["pct_bandpass_rms_vs_ref"] = rms_vs_ref
        for v in sets.values():
            v.pop("_pct_vec", None)
        result["sets"] = sets
        result["ok"] = True
    except BaseException as exc:  # noqa: BLE001 - the monitor must never take the trainer down
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-2000:]
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return 0 if result["ok"] else 1


def _cdev_perceptual_worker_main(job_path: str) -> int:
    """Short-lived isolated subprocess for in-run controller_dev UTMOS22 + Whisper WER scoring.

    Runs on CPU with CUDA masked out so CTranslate2 / SpeechMOS never compete with Stage 3 VRAM
    on a 24 GB GPU, and frees 100% of judge memory on process exit.
    """
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_path = Path(job["out"])
    result: dict[str, Any] = {"ok": False, "utmos": None, "wer_pct": None, "n_clips": 0}
    try:
        repo_root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_root / "python" / "xsr"))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import numpy as _np
        from eval_v5_gate import score_utmos22, score_whisper_wer

        items = [(str(u), str(txt), Path(wp)) for u, txt, wp in job.get("items", [])]
        result["n_clips"] = len(items)
        if items:
            dev = str(job.get("device", "cpu"))
            utmos_scores = score_utmos22([p for _, _, p in items], device=dev)
            wer_pct, _ = score_whisper_wer(items, device=dev)
            result["utmos"] = float(_np.mean(utmos_scores))
            result["wer_pct"] = float(wer_pct)
            result["ok"] = True
        else:
            result["error"] = "no_items"
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-2000:]
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return 0 if result["ok"] else 1


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--physio-worker":
    raise SystemExit(_physio_worker_main(sys.argv[2]))
if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--cdev-perceptual-worker":
    raise SystemExit(_cdev_perceptual_worker_main(sys.argv[2]))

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
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    SynthesisTrainingResult,
    XsrVocos,
    estimate_vocos_macs_per_sec,
    warmstart_vocos_v6_from_v5,
)
from xsr.qat import apply_int8_qat
from xsr.super_authentic_loss import (
    FrozenWavLMCritic,
    hinge_disc_loss,
    hinge_gen_fm_loss,
    modulation_spectrum_loss,
)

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
        env_clock_100_200_loss,
        fast_envelope_2ms_loss,
        load_and_verify_splits,
        load_refbank_v6,
        min_phase_vocal_tract_prior,
        project_cone,
        sentinel_partition_sha256,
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

# RT-45 audit fix (hvo6 `effective_audit_partition`): classify reference-bank features by what the
# loss trains instead of by the bank's own hash split.  Optional so this trainer runs on an hvo6
# build from before that fix; `audit_partition_source` in run_config.json says which one ran.
try:
    from xsr.hvo6.production_loss import canonical_sha256 as _canonical_sha256
    from xsr.hvo6.production_loss import effective_audit_partition as _effective_audit_partition
except Exception:  # noqa: BLE001 - older hvo6 build
    _canonical_sha256 = None  # type: ignore[assignment]
    _effective_audit_partition = None  # type: ignore[assignment]


def build_sentinel_auditor(refbank: Any, loss_partition: Any, *, eps: float) -> tuple[Any, dict[str, Any]]:
    """Sentinel auditor for the controller_dev refresh + a description of the partition it audits.

    With a reference bank and an hvo6 build that has `effective_audit_partition`: each bank feature
    is `active` if a loss term that trains it is active, `sentinel` only if every term that drives
    it is a sentinel, and `undriven` (outside the transfer ratio) if no loss term drives it.  The
    bank's stored split is a hash-ranked 70/30 split that labels trained features as sentinels.
    Without that function the bank's stored split is used and reported as such.  Without a bank the
    auditor follows the loss partition itself.
    """
    if refbank is None:
        return AntiGoodhartSentinelAuditor(loss_partition, eps=eps), {"audit_partition_source": "loss_partition"}
    if _effective_audit_partition is None or _canonical_sha256 is None:
        return (AntiGoodhartSentinelAuditor.from_bank(refbank, eps=eps),
                {"audit_partition_source": "bank_stored_partition"})
    audit = _effective_audit_partition(refbank.feature_ids, refbank.families, loss_partition)
    classes = dict(audit["classes"])
    info = {
        "audit_partition_source": "bank_features_mapped_to_loss_partition",
        "refbank_partition_sha256": _canonical_sha256(dict(refbank.partition)),
        "audit_partition_sha256": _canonical_sha256(audit["partition"]),
        "audit_classes": classes,
        "audit_partition": audit["partition"],
        "bank_sentinel_but_loss_trained": sorted(f for f in refbank.sentinel_feature_ids() if classes.get(f) == "active"),
        "undriven_features": sorted(f for f, c in classes.items() if c == "undriven"),
    }
    auditor = AntiGoodhartSentinelAuditor(
        {f: {"active": v["active"], "sentinel": v["sentinel"]} for f, v in audit["partition"].items()},
        noise_floor={fid: float(refbank.noise_floor[i]) for i, fid in enumerate(refbank.feature_ids)},
        eps=eps,
    )
    return auditor, info


def auditor_partition_fingerprint(auditor: Any) -> str | None:
    """Identity of the active/sentinel split an auditor's baseline was measured under."""
    if auditor is None:
        return None
    part = {f: {k: sorted(v[k]) for k in ("active", "sentinel")} for f, v in auditor.partition.items()}
    return hashlib.sha256(json.dumps(part, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


ARCH_PRESETS = {
    "v5": ("XSR_V5_48K_STUDIO", "NSF_VOCOS_48K_V5"),
    "v6": ("XSR_V6_48K_STUDIO", "NSF_VOCOS_48K_V6"),
    "v6_1": ("XSR_V5_48K_STUDIO", "NSF_VOCOS_48K_V6_1"),
}


def _select_device(requested: str = "auto") -> tuple[torch.device, torch.dtype]:
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    if requested == "mps" and not has_mps:
        raise RuntimeError("--device mps requested but torch.backends.mps.is_available() is False")
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda"), torch.bfloat16
    if requested == "mps" or (requested == "auto" and has_mps):
        # bfloat16 autocast on MPS needs macOS 14+; older systems silently disable autocast, so
        # ask for float16 there instead of running an unintended FP32 graph.
        newer = getattr(torch.backends.mps, "is_macos_or_newer", None)
        bf16_ok = bool(newer(14, 0)) if callable(newer) else False
        return torch.device("mps"), (torch.bfloat16 if bf16_ok else torch.float16)
    return torch.device("cpu"), torch.float32


# Sub-dict names, most specific first.  Combined archives (`v5_0_0_champion_archive.pt`, DiLoCo
# merges, e2e checkpoints) hold the acoustic model under `ema`/`model` and the vocoder under
# `vocoder*`; `train_v6_vocoder_48k.py` holds the vocoder under `swa`/`ema`/`model`.
ACOUSTIC_SD_KEYS: tuple[str, ...] = ("swa", "ema", "acoustic", "model")
VOCODER_ONLY_SD_KEYS: tuple[str, ...] = ("vocoder_swa", "vocoder_ema", "vocoder", "vocos")
VOCODER_SD_KEYS: tuple[str, ...] = VOCODER_ONLY_SD_KEYS + ("swa_model", "swa", "ema", "gen_ema", "model", "gen")


def _is_state_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and len(obj) > 0 and all(isinstance(v, torch.Tensor) for v in obj.values())


def _pick_state_dict(
    ck: Any, keys: tuple[str, ...], target: nn.Module, *, label: str, allow_bare: bool = True,
) -> tuple[dict[str, torch.Tensor], str]:
    """Pick the first sub-dict of `ck` whose tensor names actually belong to `target`.

    A sub-dict is accepted only if at least half of its names exist in the target model, so an
    acoustic `ema` is never handed to the vocoder (or the reverse) and a checkpoint that stores
    the weights under an unexpected key raises instead of loading nothing.
    """
    target_names = set(target.state_dict().keys())

    def _overlap(sd: dict[str, torch.Tensor]) -> float:
        return sum(1 for k in sd if k in target_names) / float(max(len(sd), 1))

    rejected: list[str] = []
    if isinstance(ck, dict):
        for k in keys:
            sd = ck.get(k)
            if not _is_state_dict(sd):
                continue
            ov = _overlap(sd)
            if ov >= 0.5:
                return sd, k
            rejected.append(f"{k} (name overlap {ov:.2f})")
        if allow_bare and _is_state_dict(ck) and _overlap(ck) >= 0.5:
            return ck, "<bare state_dict>"
    top = sorted(ck.keys()) if isinstance(ck, dict) else type(ck).__name__
    raise RuntimeError(
        f"fail-closed: no {label} state_dict found (tried {list(keys)}; rejected {rejected or 'none'}); "
        f"top-level keys: {top}"
    )


def _load_state_checked(
    model: nn.Module, sd: dict[str, torch.Tensor], *, label: str, min_coverage: float = 0.98,
) -> dict[str, Any]:
    """Load `sd` into `model`, raising on shape mismatches or on low coverage of the target."""
    cur = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in cur and tuple(cur[k].shape) == tuple(v.shape)}
    mismatched = [f"{k}: ckpt{tuple(v.shape)} != model{tuple(cur[k].shape)}" for k, v in sd.items()
                  if k in cur and tuple(cur[k].shape) != tuple(v.shape)]
    missing = [k for k in cur if k not in sd]
    unexpected = [k for k in sd if k not in cur]
    coverage = len(matched) / float(max(len(cur), 1))
    info = {"matched": len(matched), "target": len(cur), "coverage": round(coverage, 4),
            "missing": len(missing), "unexpected": len(unexpected), "shape_mismatch": len(mismatched)}
    if mismatched or coverage < min_coverage:
        raise RuntimeError(
            f"fail-closed: {label} checkpoint does not fit the model ({info}); "
            f"shape mismatches: {mismatched[:4]}; missing: {missing[:4]}; unexpected: {unexpected[:4]}"
        )
    model.load_state_dict(matched, strict=False)
    return info


def _direct_fit(model: nn.Module, sd: dict[str, torch.Tensor]) -> float:
    cur = model.state_dict()
    return sum(1 for k, v in sd.items() if k in cur and tuple(cur[k].shape) == tuple(v.shape)) / float(max(len(cur), 1))


def load_acoustic_init(ac: XsrAcousticModel, path: str, *, arch: str, label: str, tag: str) -> dict[str, Any]:
    """Load acoustic weights from any supported checkpoint, same-arch or v5 -> v6 surgical."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{label} not found (fail-closed): {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, key = _pick_state_dict(ck, ACOUSTIC_SD_KEYS, ac, label="acoustic")
    fit = _direct_fit(ac, sd)
    if fit >= 0.98:
        info = _load_state_checked(ac, sd, label=label)
        info.update({"mode": "direct", "key": key})
    elif arch == "v6":
        ws = warmstart_acoustic_v6_from_v5(ac, sd)
        covered = sum(int(ws.get(k, 0)) for k in ("exact", "partial", "pruned_ffn", "widened_flow"))
        target_n = len(ac.state_dict())
        if covered < int(0.90 * target_n):
            raise RuntimeError(f"RT-2 fail-closed: v5->v6 acoustic warmstart from {path} covered only {covered}/{target_n}: {ws}")
        info = {"mode": "surgical_v5_to_v6", "key": key, "covered": covered, "target": target_n, "stats": dict(ws)}
    else:
        raise RuntimeError(
            f"fail-closed: {label} {path} [{key}] fits only {fit:.2%} of the --arch {arch} acoustic model "
            "(wrong architecture or wrong checkpoint?)"
        )
    info["path"] = str(path)
    info["smoothquant_folded"] = bool(isinstance(ck, dict) and ck.get("smoothquant_folded"))
    print(f"[{tag}] {label}: loaded acoustic from {path} [{key}] -> {info['mode']} "
          f"({info.get('matched', info.get('covered'))}/{info['target']})", flush=True)
    return info


def load_vocoder_init(
    voc: XsrVocos, path: str, *, label: str, tag: str, keys: tuple[str, ...] = VOCODER_SD_KEYS,
    ck: Any = None,
) -> dict[str, Any]:
    """Load vocoder weights from `vocos_v6_latest.pt`, an e2e checkpoint, a DiLoCo merge, or the
    v5 champion archive.  A v5-shaped vocoder going into a v6 model takes the surgical path."""
    if ck is None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found (fail-closed): {path}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, key = _pick_state_dict(ck, keys, voc, label="vocoder")
    fit = _direct_fit(voc, sd)
    if fit >= 0.98:
        info = _load_state_checked(voc, sd, label=label)
        info.update({"mode": "direct", "key": key})
    elif voc.cfg.source_true_v6:
        ws = warmstart_vocos_v6_from_v5(voc, sd)
        covered = int(ws.get("exact", 0)) + int(ws.get("partial", 0))
        if len(sd) == 0 or covered < int(0.90 * len(sd)):
            raise RuntimeError(f"RT-2 fail-closed: v5->v6 vocoder warmstart from {path} covered only {covered}/{len(sd)}: {ws}")
        info = {"mode": "surgical_v5_to_v6", "key": key, "covered": covered, "target": len(sd), "stats": dict(ws)}
    else:
        raise RuntimeError(
            f"fail-closed: {label} {path} [{key}] fits only {fit:.2%} of the vocoder "
            "(wrong architecture or wrong checkpoint?)"
        )
    info["path"] = str(path)
    info["smoothquant_folded"] = bool(isinstance(ck, dict) and ck.get("smoothquant_folded"))
    info["has_discriminators"] = bool(isinstance(ck, dict) and ("disc_bs" in ck or "disc_tri" in ck))
    print(f"[{tag}] {label}: loaded vocoder from {path} [{key}] -> {info['mode']} "
          f"({info.get('matched', info.get('covered'))}/{info['target']})", flush=True)
    return info


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Never leave a truncated checkpoint behind: write next to the target, then rename."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _loss_state(mod: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}


def _load_loss_state(mod: nn.Module, state: Any) -> int:
    """Restore a loss module's own running state (e.g. dual multipliers); same-shape entries only."""
    if not isinstance(state, dict):
        return 0
    own = mod.state_dict()
    fit = {k: v for k, v in state.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
    mod.load_state_dict(fit, strict=False)
    return len(fit)


class _FixedSeed:
    """Run a block under a fixed torch seed, then hand the training RNG stream back.

    The controller_dev refresh samples free-run prosody.  Without this, every refresh would
    compare a different noise draw against the step-0 baseline, and would also shift the
    training stream by however many draws it consumed.
    """

    def __init__(self, seed: int, device: torch.device):
        self.seed, self.device = int(seed), device
        self._cpu: Any = None
        self._cuda: Any = None

    def __enter__(self) -> "_FixedSeed":
        self._cpu = torch.random.get_rng_state()
        if self.device.type == "cuda":
            self._cuda = torch.cuda.get_rng_state_all()
        torch.manual_seed(self.seed)
        return self

    def __exit__(self, *exc: Any) -> None:
        torch.random.set_rng_state(self._cpu)
        if self._cuda is not None:
            torch.cuda.set_rng_state_all(self._cuda)
        elif self.device.type == "mps":
            # MPS exposes no get/set of its generator state; re-seed it from the restored CPU stream.
            torch.mps.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))


AUDIT_EPS_K = 2.0
AUDIT_BOOTSTRAP_N = 200
AUDIT_BOOTSTRAP_SEED = 20260601


def _git_head(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    gh = repo / ".git_head"
    if gh.is_file():
        try:
            return gh.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""


def _code_tree_sha256(repo: Path) -> str:
    """Deterministic SHA-256 over scripts/train_v6_acoustic_e2e_48k.py + python/xsr/xsr/hvo6/*.py (RT-59 provenance)."""
    h = hashlib.sha256()
    paths: list[Path] = []
    trainer = repo / "scripts" / "train_v6_acoustic_e2e_48k.py"
    if trainer.is_file():
        paths.append(trainer)
    hvo6_dir = repo / "python" / "xsr" / "xsr" / "hvo6"
    if hvo6_dir.is_dir():
        paths.extend(sorted(p for p in hvo6_dir.rglob("*.py") if p.is_file()))
    for p in paths:
        rel = p.relative_to(repo).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def build_rho_schedule(levels_csv: str, *, rho0: float, floor: float, target: float, transfer_min: float):
    """RhoSchedule confined to `[floor, target]`.

    `target <= 0` means "top of --rho-levels".  `floor == target` pins rho (a fixed-budget A/B).
    The ladder is the configured levels inside the interval plus both end points, so a passing
    gate can always climb from the floor and a failing gate can never drop below it.
    """
    levels = sorted({float(x) for x in levels_csv.split(",") if x.strip()})
    if not levels:
        raise ValueError("--rho-levels is empty")
    top = float(target) if target and target > 0.0 else levels[-1]
    if not (0.0 <= floor <= top):
        raise ValueError(f"need 0 <= --rho-floor ({floor}) <= --rho-target ({top})")
    ladder = sorted({lv for lv in levels if floor <= lv <= top} | {float(floor), top})
    start = min(max(float(rho0), float(floor)), top)
    sched = RhoSchedule(levels=tuple(ladder), transfer_min=float(transfer_min), floor=float(floor), rho0=start)
    return sched, ladder


def clamp_rho(sched: Any, floor: float, top: float) -> float:
    sched.rho = min(max(float(sched.rho), float(floor)), float(top))
    return sched.rho


def gate_decision(
    *, anchor_l1: float, anchor_base: float | None, p15_ms: float | None, p15_base: float | None,
    ctc: float | None, ctc_base: float | None, anchor_tol: float, p15_target_ms: float, p15_tol: float,
    ctc_tol: float, ctc_abs_max: float, p15_n_pauses: int | None = None,
) -> dict[str, Any]:
    """Pass/fail for the anchor and content gates, relative to this run's own step-0 values.

    * anchor: copy-synth mel L1 may not rise more than `anchor_tol` over its step-0 value.
    * pause (RT-67 fail-closed): the 1.5x sentence-pause median passes ONLY when measured and
      >= min(p15_target_ms, p15_base * (1 - p15_tol)). When p15_ms is None with p15_n_pauses == 0
      (pause collapse), p15_ok=False (reason='no_pauses'); when p15_ms is None due to measurement
      unavailability, p15_ok='undefined' (HOLD). Neither passes anchor_ok.
    * content: free-run CTC NLL may not rise more than `ctc_tol` over step 0, and never above
      `ctc_abs_max`.
    """
    out: dict[str, Any] = {}
    l1_ok = math.isfinite(anchor_l1) and (anchor_base is None or anchor_l1 <= anchor_base * (1.0 + anchor_tol) + 0.05)
    out["anchor_l1_ok"] = bool(l1_ok)
    if p15_n_pauses is not None:
        out["p15_n_pauses"] = int(p15_n_pauses)
    if p15_ms is None:
        if p15_n_pauses == 0:
            out["p15_ok"] = False
            out["p15_reason"] = "no_pauses"
        else:
            out["p15_ok"] = "undefined"
            out["p15_reason"] = "measurement_unavailable"
    else:
        floor_ms = p15_target_ms if p15_base is None else min(p15_target_ms, p15_base * (1.0 - p15_tol))
        out["p15_ok"] = bool(p15_ms >= floor_ms)
        out["p15_floor_ms"] = round(float(floor_ms), 2)
    if ctc is None:
        out["ctc_ok"] = None
    else:
        lim = ctc_abs_max if ctc_base is None else min(ctc_abs_max, ctc_base * (1.0 + ctc_tol) + 0.10)
        out["ctc_ok"] = bool(math.isfinite(ctc) and ctc <= lim)
        out["ctc_limit"] = round(float(lim), 4)
    out["anchor_ok"] = bool(l1_ok and out["p15_ok"] is True)
    out["wer_ok"] = bool(out["ctc_ok"] is not False)
    return out


def set_pct_weight(suite: nn.Module, w_pct: float) -> str:
    """Set the F5 PCT sub-term weight on the hvo6 suite, or raise if this build has no knob.

    At `1b7d49e` PCT is a frozen sentinel (`F5/pct`), so a non-zero weight is only accepted when
    the suite reports that its partition no longer lists it as one.
    """
    setter = getattr(suite, "set_pct_weight", None)
    if callable(setter):
        setter(float(w_pct))
        return "suite.set_pct_weight"
    coupling = getattr(suite, "f5_coupling", None)
    if coupling is None or not hasattr(coupling, "w_pct"):
        raise RuntimeError("--w-pct: this hvo6 build exposes no PCT weight (no set_pct_weight, no f5_coupling.w_pct)")
    sentinels = tuple(getattr(suite, "partition", {}).get("F5", {}).get("sentinel", ()))
    if float(w_pct) != 0.0 and bool(getattr(suite, "enforce_sentinel_split", False)) and "F5/pct" in sentinels:
        raise RuntimeError(
            "--w-pct > 0 refused: F5/pct is a frozen sentinel in this hvo6 partition "
            f"({getattr(suite, 'partition_sha256', '?')[:16]}...). Training it would break the RT-33 "
            "active/sentinel split; merge the hvo6 change that moves PCT to the active set first."
        )
    coupling.w_pct = float(w_pct)
    return "f5_coupling.w_pct"


def build_l2sp_anchor_refs(
    model: nn.Module, anchor_sd: dict[str, torch.Tensor], device: torch.device
) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    """Pair every trainable floating-point parameter with its detached anchor tensor on `device`."""
    refs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad or not p.is_floating_point():
            continue
        t = anchor_sd.get(name)
        if t is None or tuple(t.shape) != tuple(p.shape):
            continue
        refs.append((p, t.detach().to(device=device, dtype=p.dtype).clone()))
    return refs


@torch.no_grad()
def apply_decoupled_l2sp(
    refs: list[tuple[torch.nn.Parameter, torch.Tensor]],
    lr_cur: float,
    lam: float,
    max_step_frac: float = 0.05,
) -> float:
    """Apply decoupled L2-SP elastic pullback: p <- p - min(max_step_frac, lr_cur * lam) * (p - ref).

    Returns the post-update L2 distance ||theta - theta_anchor||_2 (0.0 when refs is empty).
    """
    if not refs:
        return 0.0
    step_frac = min(float(max_step_frac), max(0.0, float(lr_cur) * float(lam)))
    d2 = 0.0
    for p, ref in refs:
        if step_frac > 0.0:
            p.add_(p - ref, alpha=-step_frac)
        diff = (p - ref).float()
        d2 += float((diff * diff).sum().item())
    return math.sqrt(max(0.0, d2))


def apply_freeze_prefixes(
    ac: nn.Module,
    voc: nn.Module | None,
    raw_prefixes: str,
) -> dict[str, Any]:
    """Freeze parameters matching comma-separated module/parameter prefixes (fail-closed if any matches 0).

    Prefixes match either exact parameter names, dotted module prefixes (e.g. `prosody_flow` matches
    `prosody_flow.blocks.0.weight`), or `vocoder.<prefix>` to target the vocoder explicitly.
    """
    prefixes = [p.strip() for p in str(raw_prefixes or "").split(",") if p.strip()]
    if not prefixes:
        return {"prefixes": [], "n_tensors": 0, "n_params": 0, "frozen_names": []}

    def _matches(full_name: str, pref: str) -> bool:
        p = pref.rstrip(".")
        return full_name == p or full_name.startswith(p + ".")

    frozen_names: list[str] = []
    frozen_params = 0
    matched_per_prefix: dict[str, int] = {p: 0 for p in prefixes}

    for name, param in ac.named_parameters():
        hits = [p for p in prefixes if not p.startswith("vocoder.") and _matches(name, p)]
        if hits:
            param.requires_grad_(False)
            frozen_names.append(name)
            frozen_params += int(param.numel())
            for h in hits:
                matched_per_prefix[h] += 1

    if voc is not None:
        for name, param in voc.named_parameters():
            hits = [
                p for p in prefixes
                if (p.startswith("vocoder.") and _matches(name, p[len("vocoder."):]))
            ]
            if hits:
                param.requires_grad_(False)
                frozen_names.append(f"vocoder.{name}")
                frozen_params += int(param.numel())
                for h in hits:
                    matched_per_prefix[h] += 1

    unmatched = [p for p, cnt in matched_per_prefix.items() if cnt == 0]
    if unmatched:
        raise ValueError(
            f"fail-closed: --freeze-prefixes matched 0 parameters for prefix(es): {unmatched}"
        )
    return {
        "prefixes": prefixes,
        "n_tensors": len(frozen_names),
        "n_params": frozen_params,
        "frozen_names": sorted(frozen_names),
    }


class GroupLrCoreOnlyAdamW:
    """`CoreOnlyAdamWController` with one learning-rate multiplier per parameter tensor.

    The wrapped controller has a single `lr`.  A tensor with multiplier `r` is stepped in the
    rescaled coordinate `q = p / r`: gradients are multiplied by `r` on the way in and the
    resulting move by `r` on the way out.  Adam is invariant to that gradient scale, so the core
    move is exactly `r * lr * m_hat / sqrt(v_hat)`, and every gradient-update inner product is
    unchanged, so the protected-cone guarantee holds for the move that is actually applied.
    """

    def __init__(self, inner: Any, lr_scales: list[float]):
        self.inner = inner
        self.lr_scales = [float(r) for r in lr_scales]
        if len(self.lr_scales) != len(inner.params):
            raise ValueError("one lr scale per controlled parameter tensor is required")
        self._scaled = [i for i, r in enumerate(self.lr_scales) if abs(r - 1.0) > 1e-12]

    @property
    def lr(self) -> float:
        return float(self.inner.lr)

    @lr.setter
    def lr(self, value: float) -> None:
        self.inner.lr = float(value)

    def _scale(self, grads: Any) -> list[torch.Tensor]:
        out = list(grads)
        for i in self._scaled:
            if out[i] is not None:
                out[i] = out[i] * self.lr_scales[i]
        return out

    @torch.no_grad()
    def step(self, g0: Any, family_grads: dict[str, Any], protected: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self._scaled:
            return self.inner.step(g0, family_grads, protected=protected)
        before = {i: self.inner.params[i].detach().clone() for i in self._scaled}
        info = self.inner.step(
            self._scale(g0), {k: self._scale(v) for k, v in family_grads.items()},
            protected=None if protected is None else {k: self._scale(v) for k, v in protected.items()},
        )
        if info.get("skipped"):
            return info
        lr, wd = float(self.inner.lr), float(self.inner.wd)
        for i in self._scaled:
            r = self.lr_scales[i]
            p = self.inner.params[i]
            move = info["delta0"][i] + info["delta_aux"][i]
            p.copy_(before[i] * (1.0 - r * lr * wd) + r * move)
        return info

    def state_dict(self) -> dict[str, Any]:
        return {
            "t": int(self.inner.t),
            "exp_avg": [m.detach().cpu() for m in self.inner.exp_avg],
            "exp_avg_sq": [v.detach().cpu() for v in self.inner.exp_avg_sq],
            "lr_scales": list(self.lr_scales),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if len(state["exp_avg"]) != len(self.inner.exp_avg):
            raise RuntimeError("core-only AdamW state does not match the parameter union")
        for dst, src in zip(self.inner.exp_avg, state["exp_avg"], strict=True):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        for dst, src in zip(self.inner.exp_avg_sq, state["exp_avg_sq"], strict=True):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        self.inner.t = int(state["t"])


def clip_grad_list_norm(
    grads: list[torch.Tensor | None],
    max_norm: float,
    eps: float = 1e-6,
) -> tuple[list[torch.Tensor | None], float]:
    """Clip a list of parameter gradients by global L2 norm (pure functional mirror of clip_grad_norm_).

    Uses float64 vector norms so huge finite float32 gradients (|g| > 1.8e19) cannot overflow to +inf
    before clipping.
    """
    per_norms: list[torch.Tensor] = []
    for g in grads:
        if g is not None:
            per_norms.append(torch.linalg.vector_norm(g.detach().to(torch.float64)))
    if not per_norms:
        return list(grads), 0.0
    total_norm = float(torch.linalg.vector_norm(torch.stack(per_norms)).item())
    if max_norm <= 0.0 or not math.isfinite(total_norm) or total_norm <= max_norm:
        return list(grads), total_norm
    scale = float(max_norm) / (total_norm + eps)
    clipped = [(g * scale if g is not None else None) for g in grads]
    return clipped, total_norm


def compute_lr_mult(
    step: int,
    *,
    schedule_steps: int,
    warmup_steps: int,
    min_mult: float = 0.05,
) -> float:
    """Linear warmup over `warmup_steps`, then cosine decay to `min_mult` over `schedule_steps`."""
    total = max(1, int(schedule_steps))
    warm = max(1, min(int(warmup_steps), total))
    st = max(0, int(step))
    if st < warm:
        return float(st + 1) / float(warm)
    prog = min(1.0, float(st - warm) / float(max(1, total - warm)))
    return float(min_mult) + (1.0 - float(min_mult)) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def sync_ema_buffers(ema_mod: nn.Module, src_mod: nn.Module) -> int:
    """Copy non-parameter buffers (e.g. CMVN / QAT running stats) from `src_mod` into `ema_mod`."""
    n = 0
    for be, b in zip(ema_mod.buffers(), src_mod.buffers(), strict=True):
        be.copy_(b)
        n += 1
    return n


class CoreLossSpikeGuard:
    """Skip optimizer steps when `l_core > mult * median(history)` and request rollback after
    `max_consecutive` consecutive spikes."""

    def __init__(
        self,
        *,
        mult: float = 3.0,
        window: int = 25,
        warmup: int = 10,
        max_consecutive: int = 3,
    ) -> None:
        self.mult = float(mult)
        self.window = max(3, int(window))
        self.warmup = max(1, int(warmup))
        self.max_consecutive = max(1, int(max_consecutive))
        self.history: deque[float] = deque(maxlen=self.window)
        self.consecutive_spikes: int = 0
        self.total_spikes: int = 0
        self.total_rollbacks: int = 0

    def check(self, l_core: float) -> dict[str, Any]:
        val = float(l_core)
        med = float(np.median(list(self.history))) if self.history else None
        is_nonfinite = not math.isfinite(val)
        is_spike = is_nonfinite or (
            self.mult > 0.0
            and len(self.history) >= self.warmup
            and med is not None
            and med > 0.0
            and val > self.mult * med
        )
        if is_spike:
            self.consecutive_spikes += 1
            self.total_spikes += 1
            rollback = self.consecutive_spikes >= self.max_consecutive
            ratio = (val / med) if (med is not None and med > 0.0 and math.isfinite(val)) else float("inf")
            return {
                "spike": True,
                "skip_step": True,
                "rollback": rollback,
                "reason": "nonfinite_l_core" if is_nonfinite else "l_core_gt_mult_median",
                "l_core": val if math.isfinite(val) else None,
                "median": med,
                "ratio": ratio if math.isfinite(ratio) else None,
                "consecutive": self.consecutive_spikes,
                "total_spikes": self.total_spikes,
            }
        self.history.append(val)
        self.consecutive_spikes = 0
        return {
            "spike": False,
            "skip_step": False,
            "rollback": False,
            "reason": "ok",
            "l_core": val,
            "median": med,
            "ratio": (val / med) if (med is not None and med > 0.0) else None,
            "consecutive": 0,
            "total_spikes": self.total_spikes,
        }

    def note_rollback(self) -> None:
        self.consecutive_spikes = 0
        self.total_rollbacks += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "mult": self.mult,
            "window": self.window,
            "warmup": self.warmup,
            "max_consecutive": self.max_consecutive,
            "history": list(self.history),
            "consecutive_spikes": self.consecutive_spikes,
            "total_spikes": self.total_spikes,
            "total_rollbacks": self.total_rollbacks,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.history = deque(
            [float(x) for x in state.get("history", []) if math.isfinite(float(x))],
            maxlen=self.window,
        )
        self.consecutive_spikes = int(state.get("consecutive_spikes", 0))
        self.total_spikes = int(state.get("total_spikes", 0))
        self.total_rollbacks = int(state.get("total_rollbacks", 0))


def check_cdev_perceptual_non_regression(
    utmos: float | None,
    wer_pct: float | None,
    *,
    base_utmos: float | None,
    base_wer_pct: float | None,
    max_utmos_drop: float = 0.15,
    max_wer_rise_pp: float = 2.5,
) -> dict[str, Any]:
    """Fail-closed in-run controller_dev UTMOS/WER non-regression predicate versus step 0."""
    if (
        utmos is None or wer_pct is None or base_utmos is None or base_wer_pct is None
        or not (math.isfinite(utmos) and math.isfinite(wer_pct) and math.isfinite(base_utmos) and math.isfinite(base_wer_pct))
    ):
        return {
            "ok": False,
            "utmos_ok": False,
            "wer_ok": False,
            "reason": "missing_or_nonfinite_metric",
            "utmos": utmos,
            "base_utmos": base_utmos,
            "utmos_delta": None,
            "wer_pct": wer_pct,
            "base_wer_pct": base_wer_pct,
            "wer_delta_pp": None,
        }
    utmos_delta = float(utmos) - float(base_utmos)
    wer_delta = float(wer_pct) - float(base_wer_pct)
    utmos_ok = utmos_delta >= -float(max_utmos_drop)
    wer_ok = wer_delta <= float(max_wer_rise_pp)
    reasons: list[str] = []
    if not utmos_ok:
        reasons.append(f"utmos_dropped_{abs(utmos_delta):.4f}_gt_{max_utmos_drop:.4f}")
    if not wer_ok:
        reasons.append(f"wer_rose_{wer_delta:.2f}pp_gt_{max_wer_rise_pp:.2f}pp")
    return {
        "ok": bool(utmos_ok and wer_ok),
        "utmos_ok": bool(utmos_ok),
        "wer_ok": bool(wer_ok),
        "reason": "ok" if (utmos_ok and wer_ok) else ";".join(reasons),
        "utmos": round(float(utmos), 4),
        "base_utmos": round(float(base_utmos), 4),
        "utmos_delta": round(utmos_delta, 4),
        "wer_pct": round(float(wer_pct), 3),
        "base_wer_pct": round(float(base_wer_pct), 3),
        "wer_delta_pp": round(wer_delta, 3),
    }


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
        if logits.device.type == "mps":
            # MPS has no native CTC loss.  Hand the logits to the CPU here (the transfer is
            # differentiable) so the lattice CTC and its backward never depend on the op fallback.
            return logits.cpu(), enc_lens.cpu()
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
    # `MultiSentenceJennyDatasetV5` keeps its alignments in `.aligns`; reading `.align` returned
    # None and left every floor at `min_floor_frames`.
    align_map = getattr(ds, "aligns", None) or getattr(ds, "align", None)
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
    frozen_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Pure Convex SWA running average: theta_swa = (1 - 1/n) * theta_swa + (1/n) * theta.

    Keys in `frozen_keys` are copied bit-exact from `model_sd` without FP32 multiply-add,
    avoiding ULP drift on frozen parameters.
    """
    if swa_sd is None or swa_count <= 1:
        return {k: v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone() for k, v in model_sd.items()}
    alpha = 1.0 / float(swa_count)
    frozen = frozen_keys or ()
    for k, v in model_sd.items():
        if k in frozen:
            swa_sd[k] = v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone()
        elif v.is_floating_point():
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
    ap.add_argument("--arch", default="v6", choices=["v5", "v6", "v6_1"], help="Track A (v5), Track B (v6), or Track C (v6_1 sub-frame-gated)")
    ap.add_argument("--preset", default="", help="Optional acoustic preset override")
    ap.add_argument("--vocos-preset", default="", help="Optional vocoder preset override")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--breath-bank", default="")
    ap.add_argument("--refbank", default="")
    ap.add_argument("--refbank-v6", default="", help="Frozen ReferenceBankV6 (.npz or prefix) for signed z-offsets, r_f, coupling scale & Route B quantiles")
    ap.add_argument("--core-only-adamw", action="store_true", help="Use CoreOnlyAdamWController (Adam moments see core gradients only)")
    ap.add_argument("--controller-gram", action="store_true",
                    help="Opt-in Gram-matrix FullParameterBudgetController.combine (same flag as train_v6_vocoder_48k.py: "
                         "no parameter-sized FP64 / host transfers; falls back to the reference path, counted, on any doubt). "
                         "Default OFF = reference path.")
    ap.add_argument("--controller-gram-precision", default="auto", choices=["auto", "fp64", "fp32"],
                    help="Gram accumulation: auto = fp64 on CPU/CUDA, float32 (chunked) on MPS")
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
    ap.add_argument("--l2sp-anchor", default="", help="Stage 3b: anchor checkpoint (e.g. Kestrel EMA) for decoupled L2-SP elastic regularization toward anchor weights")
    ap.add_argument("--l2sp-acoustic", type=float, default=0.0, help="Decoupled L2-SP strength on acoustic params (per-step pullback = min(0.05, lr_ac * l2sp_acoustic))")
    ap.add_argument("--l2sp-vocoder", type=float, default=0.0, help="Decoupled L2-SP strength on vocoder params (per-step pullback = min(0.05, lr_voc * l2sp_vocoder))")
    ap.add_argument("--worker-id", default="worker0")
    ap.add_argument("--init-disc", default="", help="Stage 3: warm-start discriminators from a checkpoint holding disc_bs/disc_tri (e.g. vocos_v6_latest.pt)")
    ap.add_argument("--resume", default="", help="Checkpoint to resume (fail-closed if missing), or 'auto' = <out-dir>/e2e_stage{N}_v6_latest.pt when it exists")
    ap.add_argument("--allow-random-init", action="store_true", help="Allow a model with no init checkpoint (synthetic smoke tests only)")
    ap.add_argument("--jsr-ckpt", default="")
    ap.add_argument("--jsr-spm", default="")
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--schedule-steps", type=int, default=0,
                    help="Total LR cosine schedule horizon (0 = --steps; persisted across --resume so resume keeps the original schedule)")
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="Linear LR warmup steps (0 = min(1500, max(1, schedule_steps // 10)); persisted across --resume)")
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--voc-lr", type=float, default=4.0e-5)
    ap.add_argument("--adam-beta1", type=float, default=0.9, help="AdamW / CoreOnlyAdamW beta1 (default 0.9)")
    ap.add_argument("--adam-beta2", type=float, default=0.999, help="AdamW / CoreOnlyAdamW beta2 (default 0.999)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global L2 grad norm clip on BOTH CoreOnlyAdamW and AdamW paths (<=0 disables)")
    ap.add_argument("--spike-mult", type=float, default=3.0, help="Skip optimizer step if l_core > spike_mult * running median (<=0 disables)")
    ap.add_argument("--spike-window", type=int, default=25, help="Rolling median window size for CoreLossSpikeGuard")
    ap.add_argument("--spike-warmup", type=int, default=10, help="Minimum healthy steps before CoreLossSpikeGuard activates")
    ap.add_argument("--spike-max-consecutive", type=int, default=3, help="Roll back to last_good checkpoint after this many consecutive spikes")
    ap.add_argument("--disc-start", type=int, default=1_500)
    ap.add_argument("--multi-sentence-prob", type=float, default=0.55)
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--route-b-frames", type=int, default=320)
    ap.add_argument("--route-d-every", type=int, default=2, help="Target-anchored two-draw cadence")
    ap.add_argument("--rho0", type=float, default=0.05)
    ap.add_argument("--rho-levels", default="0.0,0.05,0.10,0.15")
    ap.add_argument("--rho-floor", type=float, default=0.02, help="Lowest rho a failed gate can halve down to")
    ap.add_argument("--rho-target", type=float, default=0.0, help="Highest rho the schedule may earn (0 = top of --rho-levels); equal to --rho-floor pins rho")
    ap.add_argument("--transfer-min", type=float, default=0.50, help="Sentinel transfer ratio T required for a rho step up")
    ap.add_argument("--w-pct", type=float, default=None, help="F5 PCT sub-term weight (unset = hvo6 default). Moves F5/pct into active partition cleanly when > 0")
    ap.add_argument("--flow-rollout-distill", type=float, default=0.0,
                    help="v6.1: weight on 2-step student rollout + temporal mel-velocity/accel matching against mel_gt (0=off)")
    ap.add_argument("--freeze-non-flow", action="store_true",
                    help="Stage 2 only: freeze all acoustic params except flow_refiner and distill 2-step flow in strict FP32")
    ap.add_argument("--freeze-prefixes", default="",
                    help="Stage 2/3: comma-separated module/param prefixes to freeze bit-exact (e.g. prosody_flow,prosody_proj,dur_flow,clause_plan_flow; prefix with vocoder. for vocoder). Fail-closed if any prefix matches 0 params.")
    ap.add_argument("--gate-anchor-tol", type=float, default=0.05, help="Allowed relative rise of controller_dev copy-synth mel L1 over step 0")
    ap.add_argument("--gate-p15-target-ms", type=float, default=140.0, help="1.5x sentence-pause median that always passes the pause gate")
    ap.add_argument("--gate-p15-tol", type=float, default=0.10, help="Allowed relative shrink of the 1.5x pause median versus step 0")
    ap.add_argument("--gate-ctc-tol", type=float, default=0.25, help="Allowed relative rise of free-run CTC NLL over step 0")
    ap.add_argument("--gate-ctc-max", type=float, default=5.0, help="Absolute ceiling on free-run CTC NLL")
    ap.add_argument("--gate-min-active-delta", type=float, default=0.05,
                    help="Fallback scalar eps when --audit-eps-mode scalar (or before noise calibration)")
    ap.add_argument("--audit-eps-mode", default="noise", choices=["noise", "scalar"],
                    help="RT-50/RT-59: 'noise' calibrates per-family eps_f = 2*SE_f via 200-resample bootstrap at baseline refresh; 'scalar' uses --gate-min-active-delta")
    ap.add_argument("--audit-clips", type=int, default=24, help="Number of controller_dev clips audited per refresh")
    ap.add_argument("--physio-clips", type=int, default=12, help="controller_dev clips scored by the /v3 physiology monitor per refresh (0 = off)")
    ap.add_argument("--v3-anchor-bank", default="", help="human_ref_profiles_v6.json; enables the benchmark's pct_bandpass_dist in the physiology monitor")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--use-slm-disc", action="store_true",
                    help="v6.1: train FrozenWavLMCritic.slm_head as a StyleTTS2-style WavLM adversarial discriminator on Route A & B (zero Rust inference cost)")
    ap.add_argument("--slm-adv-weight", type=float, default=0.5,
                    help="Generator adversarial weight on WavLM SLM discriminator when --use-slm-disc is enabled")
    ap.add_argument("--mel-l1-anneal-end", type=float, default=-1.0,
                    help="v6.1: cosine-anneal Stage 3 mel_pre L1 weight from 2.0 down to this floor after disc_start (<0 disables)")
    ap.add_argument("--mod-spec-weight", type=float, default=0.0,
                    help="v6.1: optional Takamichi standard-mel modulation spectrum loss weight (0=off)")
    ap.add_argument("--min-phase-prior", type=float, default=0.0,
                    help="v6.1: Fant cepstral minimum-phase vocal-tract prior weight on (m_re, m_im) (0=off; training-only)")
    ap.add_argument("--env2ms-weight", type=float, default=0.0,
                    help="v6.1: paired 2 ms pre-emphasized log-RMS envelope L1 + attack-slope weight in l_core (0=off)")
    ap.add_argument("--controller-refresh-every", type=int, default=1,
                    help="v6.1: refresh full per-family EMA grad norms every K steps; in between use 1 preweighted aux backward + exact protected cone")
    ap.add_argument("--freerun-temp", type=float, default=0.80)
    ap.add_argument("--qat", action="store_true", help="Enable Rust-exact Mixed-Precision INT8 QAT on acoustic")
    ap.add_argument("--qat-vocos", action="store_true", help="Enable Rust-exact Trunk-INT8 QAT on vocoder")
    ap.add_argument("--smoothquant-fold", action="store_true",
                    help="Disabled during training (fold at export only, or start from an already-folded lineage)")
    ap.add_argument("--unsafe-allow-train-smoothquant-fold", action="store_true",
                    help="Legacy escape hatch ONLY for synthetic unit tests: permit SmoothQuant folding at training start")
    ap.add_argument("--smoothquant-alpha", type=float, default=0.5)
    ap.add_argument("--smoothquant-calib-batches", type=int, default=16)
    ap.add_argument("--swa-start", type=int, default=0, help="Step to begin Pure Convex SWA averaging (0=off)")
    ap.add_argument("--swa-every", type=int, default=500)
    ap.add_argument("--sentinel-every", type=int, default=500, help="Periodic controller_dev sentinel refresh cadence in Stage 3")
    ap.add_argument("--cdev-perceptual-every", type=int, default=0,
                    help="In-run controller_dev UTMOS22 + Whisper WER non-regression check cadence (0=off; e.g. 100 in Round 2)")
    ap.add_argument("--cdev-perceptual-clips", type=int, default=20, help="Number of aligned controller_dev clips for in-run UTMOS/WER check")
    ap.add_argument("--cdev-utmos-drop-tol", type=float, default=0.15, help="Max allowed controller_dev UTMOS drop vs step 0")
    ap.add_argument("--cdev-wer-rise-tol-pp", type=float, default=2.5, help="Max allowed controller_dev Whisper WER rise (pp) vs step 0")
    ap.add_argument("--cdev-perceptual-stop", action="store_true",
                    help="Stop training cleanly without overwriting latest/last_good if in-run controller_dev UTMOS/WER regresses vs step 0")
    ap.add_argument("--save-every", type=int, default=2_000)
    ap.add_argument("--save-steps", default="", help="Optional comma-separated explicit step numbers to archive (e.g. 500,750,1000)")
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
    tag = f"S{args.stage}-v6/{args.arch}"

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    wh = cmvn["prosody_whitening"]

    # Fail closed on every optional input that was named but does not exist.  Each of these used
    # to be skipped silently, which turns a typo into a run without CTC / breaths / reference bank.
    for flag, val in (("--jsr-ckpt", args.jsr_ckpt), ("--jsr-spm", args.jsr_spm), ("--breath-bank", args.breath_bank),
                      ("--refbank", args.refbank), ("--init-disc", args.init_disc), ("--v3-anchor-bank", args.v3_anchor_bank)):
        if val and not os.path.isfile(val):
            raise FileNotFoundError(f"{flag} not found (fail-closed): {val}")
    if bool(args.jsr_ckpt) != bool(args.jsr_spm):
        raise ValueError("--jsr-ckpt and --jsr-spm must be given together")
    if args.refbank and not args.refbank.endswith(".safetensors"):
        raise ValueError(f"--refbank must be a .safetensors hvo4 ReferenceBank: {args.refbank}")
    if args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("--batch-size and --grad-accum must be >= 1")

    latest_name = f"e2e_stage{args.stage}_v6_latest.pt"
    resume_path = ""
    if args.resume == "auto":
        if (out_dir / latest_name).is_file():
            resume_path = str(out_dir / latest_name)
        else:
            print(f"[{tag}] --resume auto: no {out_dir / latest_name}; starting from the init checkpoints", flush=True)
    elif args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"--resume not found (fail-closed): {args.resume}")
        resume_path = args.resume
    init_report: dict[str, Any] = {}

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
    # Every source goes through the same checked loader: the sub-dict must belong to this model
    # and must cover it, or the run stops here.
    ac_anchor_sd: dict[str, torch.Tensor] | None = None
    voc_anchor_sd: dict[str, torch.Tensor] | None = None
    for flag, val in (("--diloco-anchor", args.diloco_anchor), ("--warmstart-v5-acoustic", args.warmstart_v5_acoustic),
                      ("--init-acoustic", args.init_acoustic), ("--warmstart-v5-vocoder", args.warmstart_v5_vocoder),
                      ("--init-vocoder", args.init_vocoder)):
        if val and not os.path.isfile(val):
            raise FileNotFoundError(f"{flag} not found (fail-closed): {val}")
    if not resume_path:
        ac_src = next(((f, v) for f, v in (("--diloco-anchor", args.diloco_anchor),
                                           ("--warmstart-v5-acoustic", args.warmstart_v5_acoustic),
                                           ("--init-acoustic", args.init_acoustic)) if v), None)
        if ac_src is not None:
            init_report["acoustic"] = load_acoustic_init(ac, ac_src[1], arch=args.arch, label=ac_src[0], tag=tag)
            init_report["acoustic"]["flag"] = ac_src[0]
        elif not args.allow_random_init:
            raise ValueError(
                "fail-closed: no acoustic init (--diloco-anchor / --warmstart-v5-acoustic / --init-acoustic / --resume). "
                "Pass --allow-random-init only for synthetic smoke tests."
            )
        else:
            init_report["acoustic"] = {"mode": "random_init"}
            print(f"[{tag}] WARNING: acoustic model starts from RANDOM INIT (--allow-random-init)", flush=True)
    cache_mean = torch.tensor(cmvn["mean"], dtype=torch.float32)
    cache_istd = torch.tensor(cmvn["istd"], dtype=torch.float32)
    if init_report.get("acoustic", {}).get("mode") not in (None, "random_init"):
        # The warm-started weights were trained against the CMVN stored with them.  If the cache
        # carries different statistics, the model starts on shifted inputs; say so up front.
        sd0 = ac.state_dict()
        if "cmvn.mean" in sd0 and "cmvn.istd" in sd0:
            d_mean = float((sd0["cmvn.mean"].float().cpu().reshape(-1) - cache_mean).abs().max())
            d_istd = float((sd0["cmvn.istd"].float().cpu().reshape(-1) - cache_istd).abs().max())
            init_report["acoustic"]["cmvn_max_abs_diff_vs_cache"] = {"mean": round(d_mean, 6), "istd": round(d_istd, 6)}
            if d_mean > 1e-3 or d_istd > 1e-3:
                print(f"[{tag}] WARNING: init checkpoint CMVN differs from {cache_dir / 'cmvn_48k.json'} "
                      f"(max |d mean|={d_mean:.4f}, max |d istd|={d_istd:.4f}); the cache values are used", flush=True)
    ac.set_cmvn(cache_mean, cache_istd)
    ac.set_prosody_whitening(wh)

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
    _e2e_uids_sorted = sorted(r["uid"] for r in ds.rows)
    _e2e_uids_sha = hashlib.sha256("\n".join(_e2e_uids_sorted).encode("utf-8")).hexdigest()
    sampler = BucketBatchSampler(ds, batch_size=args.batch_size, seed=args.seed)
    if len(sampler) == 0:
        raise ValueError(
            f"fail-closed: {len(ds)} training items cannot fill one batch of {args.batch_size} "
            f"(rows={len(ds.rows)} after split/exclusion/length filters)"
        )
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
    mr_stft_loss: MultiResolutionSTFTLoss | None = None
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
        if not resume_path:
            # Precedence: a DiLoCo anchor that actually carries a vocoder, then --warmstart-v5-vocoder,
            # then --init-vocoder.  An acoustic-only anchor (Stage 2 merge) carries none, and used to
            # leave the vocoder at random init while --init-vocoder was skipped.
            loaded_voc = False
            if args.diloco_anchor:
                ack = torch.load(args.diloco_anchor, map_location="cpu", weights_only=False)
                has_voc = isinstance(ack, dict) and any(_is_state_dict(ack.get(k)) for k in VOCODER_ONLY_SD_KEYS)
                if has_voc:
                    init_report["vocoder"] = load_vocoder_init(
                        voc, args.diloco_anchor, label="--diloco-anchor", tag=tag, keys=VOCODER_ONLY_SD_KEYS, ck=ack,
                    )
                    init_report["vocoder"]["flag"] = "--diloco-anchor"
                    loaded_voc = True
                else:
                    print(f"[{tag}] --diloco-anchor {args.diloco_anchor} carries no vocoder state; "
                          "falling back to --warmstart-v5-vocoder / --init-vocoder", flush=True)
                del ack
            if not loaded_voc:
                voc_src = next(((f, v) for f, v in (("--warmstart-v5-vocoder", args.warmstart_v5_vocoder),
                                                    ("--init-vocoder", args.init_vocoder)) if v), None)
                if voc_src is not None:
                    init_report["vocoder"] = load_vocoder_init(voc, voc_src[1], label=voc_src[0], tag=tag)
                    init_report["vocoder"]["flag"] = voc_src[0]
                    if init_report["vocoder"].get("has_discriminators") and not args.init_disc:
                        print(f"[{tag}] note: {voc_src[1]} also holds trained discriminators; pass "
                              f"--init-disc {voc_src[1]} to start the GAN from them instead of from scratch", flush=True)
                elif not args.allow_random_init:
                    raise ValueError(
                        "fail-closed: Stage 3 has no vocoder init (--diloco-anchor with a vocoder / "
                        "--warmstart-v5-vocoder / --init-vocoder / --resume). Pass --allow-random-init only for smoke tests."
                    )
                else:
                    init_report["vocoder"] = {"mode": "random_init"}
                    print(f"[{tag}] WARNING: vocoder starts from RANDOM INIT (--allow-random-init)", flush=True)
        voc.set_cmvn(cache_mean, cache_istd)

        disc_bs = BandSplitSpectralDiscriminator48k(sr=voc_cfg.sample_rate).to(device)
        disc_tri = TriDiscriminatorV4(sr=voc_cfg.sample_rate).to(device)
        if args.init_disc and not resume_path:
            dck = torch.load(args.init_disc, map_location="cpu", weights_only=False)
            disc_loaded = {}
            for dkey, dmod in (("disc_bs", disc_bs), ("disc_tri", disc_tri)):
                dsd = dck.get(dkey) if isinstance(dck, dict) else None
                if dkey == "disc_tri" and not _is_state_dict(dsd) and isinstance(dck, dict):
                    dsd = dck.get("disc")
                if _is_state_dict(dsd):
                    disc_loaded[dkey] = _load_state_checked(dmod, dsd, label=f"--init-disc[{dkey}]")
            if not disc_loaded:
                raise RuntimeError(f"fail-closed: --init-disc {args.init_disc} holds neither disc_bs nor disc_tri")
            init_report["discriminators"] = {"path": args.init_disc, **disc_loaded}
            print(f"[{tag}] --init-disc: loaded {sorted(disc_loaded)} from {args.init_disc}", flush=True)
            del dck
        ms_mel_loss = MultiScaleMelLoss(V2_48K).to(device)
        mr_stft_loss = MultiResolutionSTFTLoss().to(device)
        erb_ap_loss = AperiodicityAwareERBSpectralLoss(sr=voc_cfg.sample_rate).to(device)
        lvl4_voc = LivingVoiceVocoderLossV4(sr=voc_cfg.sample_rate, hop=voc_cfg.hop_samples, win=V2_48K.analysis_window).to(device)
        hpl_v6 = Hvo6WaveformFamilySuite(
            sr=voc_cfg.sample_rate, enforce_sentinel_split=True, use_twin_view=True,
            w_pct=float(args.w_pct or 0.0),
        ).to(device)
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
    # The fold rescales LN -> Linear pairs.  It is applied exactly once per lineage: a checkpoint
    # that was already folded says so (`smoothquant_folded`) and is not folded again.
    init_folded = {k: bool(v.get("smoothquant_folded")) for k, v in init_report.items() if k in ("acoustic", "vocoder")}
    smoothquant_info: dict[str, Any] = {"requested": bool(args.smoothquant_fold), "applied_this_run": False,
                                        "alpha": args.smoothquant_alpha, "calib_batches": args.smoothquant_calib_batches}
    smoothquant_folded = any(init_folded.values())
    if args.smoothquant_fold and not resume_path:
        if init_folded and all(init_folded.values()):
            print(f"[{tag}] --smoothquant-fold: init checkpoint(s) are already folded; not folding again", flush=True)
        elif any(init_folded.values()):
            raise RuntimeError(
                f"fail-closed: --smoothquant-fold with a mix of folded and unfolded init checkpoints ({init_folded}); "
                "fold both from unfolded checkpoints, or start both from folded ones."
            )
        elif not args.unsafe_allow_train_smoothquant_fold:
            raise RuntimeError(
                "fail-closed: --smoothquant-fold during training is disabled (rescaling LN->Linear weights before AdamW "
                "destabilizes warm-started fine-tuning). Fold at export time only, or start from an already-folded lineage "
                "(pass --unsafe-allow-train-smoothquant-fold only for legacy synthetic tests)."
            )
        else:
            smoothquant_info.update(calibrate_and_apply_smoothquant(
                ac, voc, dl, device,
                n_batches=args.smoothquant_calib_batches, alpha=args.smoothquant_alpha,
            ))
            smoothquant_info["applied_this_run"] = True
            smoothquant_folded = True
    qat_layers = {"acoustic": 0, "vocoder": 0}
    if args.qat:
        q_ac = apply_int8_qat(ac, is_vocos=False, postnet_layers=ac_cfg.postnet_layers, v4_mixed_precision=True)
        qat_layers["acoustic"] = len(q_ac)
        print(f"[{tag}] Enabled Rust-exact INT8 QAT on {len(q_ac)} acoustic layers", flush=True)
    if args.qat_vocos:
        if voc is None:
            raise ValueError("--qat-vocos needs --stage 3 (Stage 2 trains no vocoder)")
        q_voc = apply_int8_qat(voc, is_vocos=True, postnet_layers=0, v4_mixed_precision=True)
        qat_layers["vocoder"] = len(q_voc)
        print(f"[{tag}] Enabled Rust-exact INT8 QAT on {len(q_voc)} vocoder layers", flush=True)

    # DiLoCo anchor = the weights this worker starts from, in the coordinates it trains in (after
    # the fold).  It is written once so a resumed run diffs against the same anchor, and it has
    # the layout `diloco_outer_step.py` and `--diloco-anchor` read.
    anchor_state_path = out_dir / "diloco_anchor_state.pt"
    if not resume_path:
        ac_anchor_sd = {k: v.detach().cpu().clone() for k, v in ac.state_dict().items()}
        if voc is not None:
            voc_anchor_sd = {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()}
        anchor_payload: dict[str, Any] = {
            "schema": "xsr.diloco_anchor_state/v6", "stage": args.stage, "arch": args.arch,
            "cfg": ac_cfg.to_dict(), "vocoder_cfg": voc_cfg.to_dict(), "prosody_whitening": wh,
            "smoothquant_folded": smoothquant_folded, "model": ac_anchor_sd, "ema": ac_anchor_sd,
        }
        if voc_anchor_sd is not None:
            anchor_payload["vocoder"] = voc_anchor_sd
            anchor_payload["vocoder_ema"] = voc_anchor_sd
        _atomic_torch_save(anchor_payload, anchor_state_path)
        del anchor_payload
    elif anchor_state_path.is_file():
        _anc = torch.load(anchor_state_path, map_location="cpu", weights_only=False)
        ac_anchor_sd = _anc.get("model")
        voc_anchor_sd = _anc.get("vocoder")
        del _anc
    else:
        print(f"[{tag}] resume: no {anchor_state_path}; diloco_worker_delta.pt will not be written "
              "(the anchor this run started from is unknown)", flush=True)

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
    if args.refbank:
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

    if args.freeze_non_flow:
        if args.stage != 2:
            raise ValueError("--freeze-non-flow is only supported with --stage 2")
        n_tr = 0
        for name, p in ac.named_parameters():
            keep = name.startswith("flow_refiner.")
            p.requires_grad_(keep)
            if keep:
                n_tr += p.numel()
        print(f"[{tag}] --freeze-non-flow: training ONLY flow_refiner ({n_tr:,} params) in strict FP32", flush=True)

    freeze_meta = apply_freeze_prefixes(ac, voc, args.freeze_prefixes)
    ac_frozen_keys = frozenset(n for n in freeze_meta["frozen_names"] if not n.startswith("vocoder."))
    voc_frozen_keys = frozenset(n[len("vocoder."):] for n in freeze_meta["frozen_names"] if n.startswith("vocoder."))
    if freeze_meta["n_tensors"] > 0:
        print(
            f"[{tag}] --freeze-prefixes {freeze_meta['prefixes']}: froze "
            f"{freeze_meta['n_tensors']} tensors ({freeze_meta['n_params']:,} params) bit-exact",
            flush=True,
        )

    # FullParameterBudgetController + earned RhoSchedule over the full trainable generator union
    ac_params = [p for p in ac.parameters() if p.requires_grad]
    voc_params = [p for p in voc.parameters() if p.requires_grad] if voc is not None else []
    gen_params = ac_params + voc_params

    rho_sched, rho_ladder = build_rho_schedule(
        args.rho_levels, rho0=args.rho0, floor=args.rho_floor, target=args.rho_target, transfer_min=args.transfer_min,
    )
    rho_top = rho_ladder[-1]
    print(f"[{tag}] rho schedule: start={rho_sched.rho:.4f} ladder={rho_ladder} floor={args.rho_floor} "
          f"target={rho_top} transfer_min={args.transfer_min}", flush=True)
    fam_shares = dict(NOMINAL_FAMILY_SHARES)
    controller = FullParameterBudgetController(
        gen_params, shares=fam_shares, rho=rho_sched,
        gram=args.controller_gram, gram_precision=args.controller_gram_precision,
    )
    if refbank_v6 is not None:
        fam_rel = {f: float(refbank_v6.family_reliability(f)) for f in fam_shares}
        controller.set_step_factors(reliability=fam_rel)
        print(f"[S{args.stage}-v6] Set controller reliability r_f from ReferenceBankV6: {fam_rel}", flush=True)
    family_need: dict[str, float] = {f: 1.0 for f in fam_shares}

    w_pct_via = ""
    if args.w_pct is not None:
        if hpl_v6 is None:
            raise ValueError("--w-pct needs --stage 3 (the F5 coupling loss is a waveform family)")
        w_pct_via = set_pct_weight(hpl_v6, args.w_pct)
        print(f"[{tag}] F5 PCT weight set to {args.w_pct} via {w_pct_via}", flush=True)
    partition_sha = hpl_v6.partition_sha256 if hpl_v6 is not None else sentinel_partition_sha256()

    adam_betas = (float(args.adam_beta1), float(args.adam_beta2))
    core_only_opt: GroupLrCoreOnlyAdamW | None = None
    if args.core_only_adamw:
        # One multiplier per tensor so the vocoder keeps --voc-lr (the wrapped controller has a
        # single lr and used to step the vocoder at the acoustic rate).
        voc_scale = float(args.voc_lr) / float(args.lr) if args.lr > 0 else 1.0
        core_only_opt = GroupLrCoreOnlyAdamW(
            CoreOnlyAdamWController(gen_params, controller, lr=args.lr, betas=adam_betas, weight_decay=1e-4),
            [1.0] * len(ac_params) + [voc_scale] * len(voc_params),
        )
        print(f"[{tag}] Enabled CoreOnlyAdamWController (core-only Adam moments; lr={args.lr}, "
              f"betas={adam_betas}, grad_clip={args.grad_clip}, vocoder lr scale={voc_scale:.4f})", flush=True)

    sentinel_auditor = None
    audit_info: dict[str, Any] = {}
    if args.stage == 3:
        # `eps` is the smallest active-feature improvement for which a transfer ratio is defined.
        # The hvo6 default (1e-6) lets measurement noise on 24 clips cast a vote, and the schedule
        # takes the minimum over families: one noisy family then halves rho at every refresh.
        # The partition is the one the loss trains under (after --w-pct), not the bank's stored split.
        sentinel_auditor, audit_info = build_sentinel_auditor(
            refbank_v6, getattr(hpl_v6, "partition", None) or SENTINEL_PARTITION_V6,
            eps=float(args.gate_min_active_delta),
        )
        _n_cls = {c: sum(len(v.get(c, ())) for v in sentinel_auditor.partition.values()) for c in ("active", "sentinel")}
        print(
            f"[{tag}] sentinel audit partition: source={audit_info['audit_partition_source']} "
            f"active={_n_cls['active']} sentinel={_n_cls['sentinel']} "
            f"undriven={len(audit_info.get('undriven_features', []))}"
            + (f" (sha256={audit_info['audit_partition_sha256'][:16]}...; bank-sentinel but trained by the loss: "
               f"{audit_info['bank_sentinel_but_loss_trained']})" if "audit_partition_sha256" in audit_info else ""),
            flush=True,
        )

    g_groups: list[dict[str, Any]] = [{"params": ac_params, "lr": args.lr}]
    if voc_params:
        g_groups.append({"params": voc_params, "lr": args.voc_lr})
    opt_g = torch.optim.AdamW(g_groups, betas=adam_betas, weight_decay=1e-4)

    l2sp_ac_refs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    l2sp_voc_refs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    l2sp_meta: dict[str, Any] = {
        "anchor": "", "anchor_sha256": None,
        "acoustic": float(args.l2sp_acoustic), "vocoder": float(args.l2sp_vocoder),
        "matched_acoustic": 0, "matched_vocoder": 0,
    }
    if args.l2sp_anchor:
        if not os.path.isfile(args.l2sp_anchor):
            raise FileNotFoundError(f"--l2sp-anchor not found (fail-closed): {args.l2sp_anchor}")
        l2ck = torch.load(args.l2sp_anchor, map_location="cpu", weights_only=False)
        l2_ac_sd = next((l2ck.get(k) for k in ("ema", "acoustic", "model") if _is_state_dict(l2ck.get(k))), None)
        l2_voc_sd = next((l2ck.get(k) for k in ("vocoder_ema", "vocoder") if _is_state_dict(l2ck.get(k))), None)
        if args.l2sp_acoustic > 0.0:
            if l2_ac_sd is None:
                raise RuntimeError(f"fail-closed: --l2sp-anchor {args.l2sp_anchor} holds no acoustic state_dict")
            l2sp_ac_refs = build_l2sp_anchor_refs(ac, l2_ac_sd, device)
            n_ac_fp = sum(1 for p in ac.parameters() if p.requires_grad and p.is_floating_point())
            if len(l2sp_ac_refs) < int(0.9 * max(1, n_ac_fp)):
                raise RuntimeError(f"fail-closed: --l2sp-anchor matched only {len(l2sp_ac_refs)}/{n_ac_fp} acoustic params")
        if voc is not None and args.l2sp_vocoder > 0.0:
            if l2_voc_sd is None:
                raise RuntimeError(f"fail-closed: --l2sp-anchor {args.l2sp_anchor} holds no vocoder state_dict")
            l2sp_voc_refs = build_l2sp_anchor_refs(voc, l2_voc_sd, device)
            n_voc_fp = sum(1 for p in voc.parameters() if p.requires_grad and p.is_floating_point())
            if len(l2sp_voc_refs) < int(0.9 * max(1, n_voc_fp)):
                raise RuntimeError(f"fail-closed: --l2sp-anchor matched only {len(l2sp_voc_refs)}/{n_voc_fp} vocoder params")
        h_l2 = hashlib.sha256()
        with open(args.l2sp_anchor, "rb") as _lf:
            for _chunk in iter(lambda: _lf.read(1 << 20), b""):
                h_l2.update(_chunk)
        l2sp_meta = {
            "anchor": args.l2sp_anchor,
            "anchor_sha256": h_l2.hexdigest(),
            "acoustic": float(args.l2sp_acoustic),
            "vocoder": float(args.l2sp_vocoder),
            "matched_acoustic": len(l2sp_ac_refs),
            "matched_vocoder": len(l2sp_voc_refs),
        }
        del l2ck
        print(
            f"[{tag}] Enabled decoupled L2-SP anchor ({args.l2sp_anchor}, sha={l2sp_meta['anchor_sha256'][:16]}...): "
            f"acoustic={args.l2sp_acoustic} ({len(l2sp_ac_refs)} params), "
            f"vocoder={args.l2sp_vocoder} ({len(l2sp_voc_refs)} params)",
            flush=True,
        )

    d_params: list[torch.nn.Parameter] = []
    if disc_bs is not None:
        d_params += list(disc_bs.parameters())
    if disc_tri is not None:
        d_params += list(disc_tri.parameters())
    if args.use_slm_disc and wavlm is not None:
        for p in wavlm.slm_head.parameters():
            p.requires_grad_(True)
        d_params += list(wavlm.slm_head.parameters())
        print(f"[{tag}] Enabled trainable WavLM SLM adversarial discriminator (slm_head params={sum(p.numel() for p in wavlm.slm_head.parameters()):,}, weight={args.slm_adv_weight})", flush=True)
    opt_d = (
        torch.optim.AdamW(d_params, lr=max(args.lr, args.voc_lr) * 1.1, betas=(0.8, 0.99), weight_decay=1e-4)
        if d_params
        else None
    )

    _init_sched_steps = int(args.schedule_steps) if int(args.schedule_steps) > 0 else int(args.steps)
    _init_warm_steps = (
        int(args.warmup_steps)
        if int(args.warmup_steps) > 0
        else min(1500, max(1, _init_sched_steps // 10))
    )
    lr_sched_cfg: dict[str, int] = {
        "schedule_steps": max(1, _init_sched_steps),
        "warmup_steps": max(1, _init_warm_steps),
    }

    def _lr_mult(st: int) -> float:
        return compute_lr_mult(
            st,
            schedule_steps=lr_sched_cfg["schedule_steps"],
            warmup_steps=lr_sched_cfg["warmup_steps"],
        )

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_mult)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_mult) if opt_d is not None else None

    spike_guard = CoreLossSpikeGuard(
        mult=args.spike_mult,
        window=args.spike_window,
        warmup=args.spike_warmup,
        max_consecutive=args.spike_max_consecutive,
    )
    explicit_save_steps: set[int] = {
        int(tok.strip()) for tok in str(args.save_steps).split(",") if tok.strip()
    }

    # Step-0 controller_dev baselines the gates are measured against (persisted in checkpoints).
    gate_base: dict[str, float | None] = {
        "anchor_l1": None, "p15_ms": None, "ctc": None, "step": None,
        "cdev_utmos": None, "cdev_wer_pct": None,
    }
    # Loss modules whose own state must survive a resume (the physics dual multipliers).  The
    # hvo6 suite is left out on purpose: its reference buffers come from --refbank-v6 and its
    # rolling banks refill within a few steps.
    stateful_losses: dict[str, nn.Module] = {k: m for k, m in (("lvl4_voc", lvl4_voc),) if m is not None}

    start_step = 0
    if resume_path:
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(rck, dict) or "acoustic" not in rck:
            raise RuntimeError(f"fail-closed: --resume {resume_path} is not an e2e trainer checkpoint (no 'acoustic' key)")
        for meta_k, want in (("arch", args.arch), ("stage", args.stage)):
            if meta_k in rck and rck[meta_k] != want:
                raise RuntimeError(
                    f"fail-closed: --resume {resume_path} is {meta_k}={rck[meta_k]!r} but this run is {meta_k}={want!r}. "
                    "To start a new stage from it, pass it as --init-acoustic / --init-vocoder instead."
                )
        _load_state_checked(ac, rck["acoustic"], label="--resume[acoustic]")
        _load_state_checked(ac_ema, rck.get("ema") or rck["acoustic"], label="--resume[ema]")
        if voc is not None and voc_ema is not None:
            if not _is_state_dict(rck.get("vocoder")):
                raise RuntimeError(f"fail-closed: --resume {resume_path} has no vocoder state for Stage 3")
            _load_state_checked(voc, rck["vocoder"], label="--resume[vocoder]")
            _load_state_checked(voc_ema, rck.get("vocoder_ema") or rck["vocoder"], label="--resume[vocoder_ema]")
            # The discriminators and their optimizer belong together: restore both or neither.
            if _is_state_dict(rck.get("disc_bs")) and _is_state_dict(rck.get("disc_tri")):
                _load_state_checked(disc_bs, rck["disc_bs"], label="--resume[disc_bs]")
                _load_state_checked(disc_tri, rck["disc_tri"], label="--resume[disc_tri]")
                if args.use_slm_disc and wavlm is not None:
                    if _is_state_dict(rck.get("slm_disc")):
                        _load_state_checked(wavlm.slm_head, rck["slm_disc"], label="--resume[slm_disc]")
                    else:
                        print(f"[{tag}] resume: checkpoint predates slm_disc; restarting opt_d/sched_d cleanly", flush=True)
                        rck["opt_d"] = None
                        rck["sched_d"] = None
            else:
                print(f"[{tag}] resume: checkpoint predates discriminator saving; discriminators and their "
                      "optimizer restart from scratch", flush=True)
                rck["opt_d"] = None
                rck["sched_d"] = None
        if "controller" in rck:
            controller.load_state_dict(rck["controller"])
        if isinstance(rck.get("lr_schedule"), dict):
            if int(args.schedule_steps) <= 0 and rck["lr_schedule"].get("schedule_steps"):
                lr_sched_cfg["schedule_steps"] = max(1, int(rck["lr_schedule"]["schedule_steps"]))
            if int(args.warmup_steps) <= 0 and rck["lr_schedule"].get("warmup_steps"):
                lr_sched_cfg["warmup_steps"] = max(1, int(rck["lr_schedule"]["warmup_steps"]))
            print(f"[{tag}] resume: restored original LR schedule {lr_sched_cfg}", flush=True)
        for k, obj in (("opt_g", opt_g), ("opt_d", opt_d), ("sched_g", sched_g), ("sched_d", sched_d)):
            if k in rck and obj is not None and rck[k] is not None:
                obj.load_state_dict(rck[k])
        for pg in opt_g.param_groups:
            pg["betas"] = adam_betas
        _res_mult = _lr_mult(int(rck.get("step", 0)))
        for pg, base_lr in zip(opt_g.param_groups, sched_g.base_lrs):
            pg["lr"] = float(base_lr) * _res_mult
        if core_only_opt is not None:
            if rck.get("core_only_adamw") is not None:
                core_only_opt.load_state_dict(rck["core_only_adamw"])
            else:
                print(f"[{tag}] resume: checkpoint has no core-only AdamW moments; they restart from zero", flush=True)
        if "swa" in rck and isinstance(rck["swa"], dict):
            ac_swa_sd = rck["swa"]
            voc_swa_sd = rck.get("vocoder_swa")
            swa_count = int(rck.get("swa_count", 1))
        if isinstance(rck.get("gate_baseline"), dict):
            gate_base.update({k: rck["gate_baseline"].get(k) for k in gate_base})
        if isinstance(rck.get("family_need"), dict):
            family_need.update({k: float(v) for k, v in rck["family_need"].items() if k in family_need})
        if sentinel_auditor is not None:
            saved_fp = rck.get("auditor_partition_fingerprint")
            fp_ok = saved_fp is None or saved_fp == auditor_partition_fingerprint(sentinel_auditor)
            if fp_ok:
                if isinstance(rck.get("sentinel_auditor"), dict) and hasattr(sentinel_auditor, "load_state_dict"):
                    sentinel_auditor.load_state_dict(rck["sentinel_auditor"])
                elif isinstance(rck.get("sentinel_baseline"), dict):
                    sentinel_auditor.baseline = dict(rck["sentinel_baseline"])
            else:
                # The baseline distances were averaged over another active/sentinel split (hvo6 changed
                # between the two legs, or --w-pct did): comparing against them would be meaningless.
                print(f"[{tag}] WARNING: the checkpoint's sentinel baseline was measured under a different audit "
                      f"partition; it is dropped and re-taken at the next controller_dev refresh", flush=True)
        if hpl_v6 is not None and isinstance(rck.get("audit_state"), dict) and hasattr(hpl_v6, "load_audit_state"):
            hpl_v6.load_audit_state(rck["audit_state"])
        for lname, lmod in stateful_losses.items():
            _load_loss_state(lmod, (rck.get("loss_state") or {}).get(lname))
        if isinstance(rck.get("spike_guard"), dict):
            spike_guard.load_state_dict(rck["spike_guard"])
        smoothquant_folded = bool(rck.get("smoothquant_folded", smoothquant_folded))
        start_step = int(rck.get("step", 0))
        sampler.epoch = (start_step * args.grad_accum) // max(len(sampler), 1)
        print(f"[{tag}] Resumed from {resume_path} at step {start_step}", flush=True)
        del rck
    clamp_rho(rho_sched, args.rho_floor, rho_top)

    run_config = {
        "schema": f"xsr.run_config.e2e_stage{args.stage}/v6",
        "worker_id": args.worker_id,
        "stage": args.stage,
        "arch": args.arch,
        "ac_preset": ac_preset,
        "voc_preset": voc_preset,
        "seed": args.seed,
        "device": device.type,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "torch_version": torch.__version__,
        "git_head": _git_head(REPO_ROOT),
        "code_tree_sha256": _code_tree_sha256(REPO_ROOT),
        "splits_manifest_sha256": splits_payload["manifest_sha256"] if splits_payload is not None else "",
        "splits_train_allowed_count": len(allowed_uids) if allowed_uids is not None else 0,
        "actual_train_uid_count": len(_e2e_uids_sorted),
        "actual_train_uid_sha256": _e2e_uids_sha,
        "partition_sha256": partition_sha,
        "sentinel_partition_sha256": partition_sha,
        **{k: audit_info[k] for k in ("audit_partition_source", "refbank_partition_sha256", "audit_partition_sha256",
                                      "bank_sentinel_but_loss_trained", "undriven_features") if k in audit_info},
        "refbank_v6": str(args.refbank_v6),
        "refbank_v6_sha256": _sha256_file(args.refbank_v6) if args.refbank_v6 and os.path.isfile(args.refbank_v6) else "",
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "steps": args.steps,
        "lr_schedule": dict(lr_sched_cfg),
        "lr": args.lr,
        "voc_lr": args.voc_lr,
        "adam_betas": list(adam_betas),
        "grad_clip": float(args.grad_clip),
        "spike_guard": {"mult": args.spike_mult, "window": args.spike_window, "warmup": args.spike_warmup, "max_consecutive": args.spike_max_consecutive},
        "cdev_perceptual": {
            "every": int(args.cdev_perceptual_every),
            "clips": int(args.cdev_perceptual_clips),
            "utmos_drop_tol": float(args.cdev_utmos_drop_tol),
            "wer_rise_tol_pp": float(args.cdev_wer_rise_tol_pp),
            "stop_on_regression": bool(args.cdev_perceptual_stop),
        },
        "save_steps": sorted(explicit_save_steps),
        "core_only_adamw": bool(args.core_only_adamw),
        "controller_gram": bool(args.controller_gram),
        "controller_gram_precision": args.controller_gram_precision if args.controller_gram else None,
        "controller_refresh_every": int(args.controller_refresh_every),
        "use_slm_disc": bool(args.use_slm_disc),
        "slm_adv_weight": float(args.slm_adv_weight) if args.use_slm_disc else 0.0,
        "mel_l1_anneal_end": float(args.mel_l1_anneal_end),
        "mod_spec_weight": float(args.mod_spec_weight),
        "min_phase_prior": float(args.min_phase_prior),
        "env2ms_weight": float(args.env2ms_weight),
        "l2sp": l2sp_meta,
        "freeze": freeze_meta,
        "rho": {"rho0": rho_sched.rho, "floor": args.rho_floor, "target": rho_top, "ladder": rho_ladder,
                "transfer_min": args.transfer_min},
        "gates": {"anchor_tol": args.gate_anchor_tol, "p15_target_ms": args.gate_p15_target_ms,
                  "p15_tol": args.gate_p15_tol, "ctc_tol": args.gate_ctc_tol, "ctc_max": args.gate_ctc_max,
                  "min_active_delta": args.gate_min_active_delta,
                  "audit_eps_mode": args.audit_eps_mode, "audit_clips": args.audit_clips},
        "w_pct": args.w_pct,
        "w_pct_via": w_pct_via,
        "qat": bool(args.qat),
        "qat_vocos": bool(args.qat_vocos),
        "qat_layers": qat_layers,
        "smoothquant": {**smoothquant_info, "folded": smoothquant_folded},
        "swa_start": args.swa_start,
        "swa_every": args.swa_every,
        "sentinel_every": args.sentinel_every,
        "jsr_ctc": bool(lattice_ctc is not None),
        "physio_clips": args.physio_clips,
        "v3_anchor_bank": str(args.v3_anchor_bank),
        "resumed_from": resume_path,
        "start_step": start_step,
        "init": init_report,
        "argv": sys.argv[1:],
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[{tag}] run_config.json: actual_train_uids={len(_e2e_uids_sorted)} (sha={_e2e_uids_sha[:16]}...) "
          f"partition_sha256={partition_sha[:16]}...", flush=True)

    step = start_step
    log_f = open(out_dir / f"train_stage{args.stage}_v6_{args.arch}.jsonl", "a", encoding="utf-8")

    # ------------------------------------------------------------------ checkpoint save & rollback
    last_good_path = out_dir / f"e2e_stage{args.stage}_v6_last_good.pt"

    def _build_checkpoint_dict(cur_step: int) -> dict[str, Any]:
        ck: dict[str, Any] = {
            "schema": "xsr.ckpt.e2e/v6",
            "step": cur_step,
            "stage": args.stage,
            "arch": args.arch,
            "ac_preset": ac_preset,
            "voc_preset": voc_preset,
            "cfg": ac_cfg.to_dict(),
            "vocoder_cfg": voc_cfg.to_dict(),
            "prosody_whitening": wh,
            "qat": bool(args.qat),
            "qat_vocos": bool(args.qat_vocos),
            "smoothquant_folded": bool(smoothquant_folded),
            "partition_sha256": partition_sha,
            "actual_train_uid_sha256": _e2e_uids_sha,
            "lr_schedule": dict(lr_sched_cfg),
            "spike_guard": spike_guard.state_dict(),
            "acoustic": ac.state_dict(),
            "ema": ac_ema.state_dict(),
            "swa": ac_swa_sd,
            "swa_count": swa_count,
            "controller": controller.state_dict(),
            "core_only_adamw": core_only_opt.state_dict() if core_only_opt is not None else None,
            "gate_baseline": dict(gate_base),
            "family_need": dict(family_need),
            "sentinel_baseline": dict(sentinel_auditor.baseline) if sentinel_auditor is not None and sentinel_auditor.baseline is not None else None,
            "sentinel_auditor": sentinel_auditor.state_dict() if (sentinel_auditor is not None and hasattr(sentinel_auditor, "state_dict")) else None,
            "audit_state": hpl_v6.audit_state_dict() if (hpl_v6 is not None and hasattr(hpl_v6, "audit_state_dict")) else None,
            "auditor_partition_fingerprint": auditor_partition_fingerprint(sentinel_auditor),
            "code_tree_sha256": run_config["code_tree_sha256"],
            "git_head": run_config["git_head"],
            "loss_state": {k: _loss_state(m) for k, m in stateful_losses.items()},
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict() if opt_d is not None else None,
            "sched_g": sched_g.state_dict(),
            "sched_d": sched_d.state_dict() if sched_d is not None else None,
        }
        if voc is not None and voc_ema is not None:
            ck["vocoder"] = voc.state_dict()
            ck["vocoder_ema"] = voc_ema.state_dict()
            ck["vocoder_swa"] = voc_swa_sd
        if disc_bs is not None and disc_tri is not None:
            ck["disc_bs"] = disc_bs.state_dict()
            ck["disc_tri"] = disc_tri.state_dict()
        if args.use_slm_disc and wavlm is not None:
            ck["slm_disc"] = wavlm.slm_head.state_dict()
        return ck

    def _save_last_good(cur_step: int) -> None:
        _atomic_torch_save(_build_checkpoint_dict(cur_step), last_good_path)

    def _restore_last_good(cur_step: int) -> int:
        nonlocal ac_swa_sd, voc_swa_sd, swa_count
        if not last_good_path.is_file():
            raise RuntimeError(f"fail-closed: spike rollback requested at step {cur_step} but {last_good_path} does not exist")
        rck = torch.load(last_good_path, map_location="cpu", weights_only=False)
        _load_state_checked(ac, rck["acoustic"], label="rollback[acoustic]")
        _load_state_checked(ac_ema, rck.get("ema") or rck["acoustic"], label="rollback[ema]")
        if voc is not None and voc_ema is not None:
            _load_state_checked(voc, rck["vocoder"], label="rollback[vocoder]")
            _load_state_checked(voc_ema, rck.get("vocoder_ema") or rck["vocoder"], label="rollback[vocoder_ema]")
        if disc_bs is not None and disc_tri is not None and _is_state_dict(rck.get("disc_bs")) and _is_state_dict(rck.get("disc_tri")):
            _load_state_checked(disc_bs, rck["disc_bs"], label="rollback[disc_bs]")
            _load_state_checked(disc_tri, rck["disc_tri"], label="rollback[disc_tri]")
        if args.use_slm_disc and wavlm is not None and _is_state_dict(rck.get("slm_disc")):
            _load_state_checked(wavlm.slm_head, rck["slm_disc"], label="rollback[slm_disc]")
        if "controller" in rck:
            controller.load_state_dict(rck["controller"])
        for k, obj in (("opt_g", opt_g), ("opt_d", opt_d), ("sched_g", sched_g), ("sched_d", sched_d)):
            if k in rck and obj is not None and rck[k] is not None:
                obj.load_state_dict(rck[k])
        for pg in opt_g.param_groups:
            pg["betas"] = adam_betas
        if core_only_opt is not None and rck.get("core_only_adamw") is not None:
            core_only_opt.load_state_dict(rck["core_only_adamw"])
        ac_swa_sd = rck.get("swa") if isinstance(rck.get("swa"), dict) else None
        voc_swa_sd = rck.get("vocoder_swa") if isinstance(rck.get("vocoder_swa"), dict) else None
        swa_count = int(rck.get("swa_count", 0))
        if isinstance(rck.get("family_need"), dict):
            family_need.update({k: float(v) for k, v in rck["family_need"].items() if k in family_need})
        if sentinel_auditor is not None and isinstance(rck.get("sentinel_auditor"), dict) and hasattr(sentinel_auditor, "load_state_dict"):
            sentinel_auditor.load_state_dict(rck["sentinel_auditor"])
        if hpl_v6 is not None and isinstance(rck.get("audit_state"), dict) and hasattr(hpl_v6, "load_audit_state"):
            hpl_v6.load_audit_state(rck["audit_state"])
        for lname, lmod in stateful_losses.items():
            _load_loss_state(lmod, (rck.get("loss_state") or {}).get(lname))
        restored_step = int(rck.get("step", cur_step))
        prev_total_spikes = spike_guard.total_spikes
        prev_total_rollbacks = spike_guard.total_rollbacks
        if isinstance(rck.get("spike_guard"), dict):
            spike_guard.load_state_dict(rck["spike_guard"])
        spike_guard.total_spikes = prev_total_spikes
        spike_guard.total_rollbacks = prev_total_rollbacks
        spike_guard.note_rollback()
        del rck
        return restored_step

    def _save_checkpoint(cur_step: int, *, mark_good: bool = True) -> None:
        ck = _build_checkpoint_dict(cur_step)
        latest = out_dir / latest_name
        _atomic_torch_save(ck, latest)
        if mark_good:
            _atomic_torch_save(ck, last_good_path)
        if (cur_step in explicit_save_steps) or (cur_step % (args.save_every * 2) == 0) or (cur_step == args.steps):
            _atomic_torch_save(ck, out_dir / f"e2e_stage{args.stage}_v6_step{cur_step}.pt")
        if ac_anchor_sd is not None:
            save_diloco_e2e_delta(
                out_dir / "diloco_worker_delta.pt",
                ac.state_dict(), ac_anchor_sd,
                voc.state_dict() if voc is not None else None, voc_anchor_sd,
                worker_id=args.worker_id, step=cur_step, arch=args.arch,
            )
        print(f"  [Saved] {latest}" + (" + diloco_worker_delta.pt" if ac_anchor_sd is not None else "")
              + f" (step {cur_step})", flush=True)

    # ------------------------------------------------------------------ /v3 physiology monitor (log-only)
    physio_jobs: list[dict[str, Any]] = []
    physio_log = out_dir / "physio_metrics.jsonl"

    def _spawn_physio(cur_step: int, sets: dict[str, list[str]], work: Path, *, baseline: bool) -> None:
        sets = {k: v for k, v in sets.items() if v}
        if not sets:
            return
        job = {"out": str(work / "result.json"), "step": cur_step, "anchor_bank": args.v3_anchor_bank, "sets": sets}
        (work / "job.json").write_text(json.dumps(job) + "\n", encoding="utf-8")
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "2"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--physio-worker", str(work / "job.json")]
        if shutil.which("nice"):
            cmd = ["nice", "-n", "10"] + cmd
        wlog = open(work / "worker.log", "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(cmd, stdout=wlog, stderr=subprocess.STDOUT, env=env)
        except OSError as exc:
            wlog.close()
            print(f"  [physio monitor] could not start the scorer ({exc}); skipped (log-only)", flush=True)
            return
        physio_jobs.append({"proc": proc, "step": cur_step, "work": work, "sets": sets, "log": wlog, "baseline": baseline})

    def _poll_physio(*, block: bool = False, timeout_s: float = 1800.0) -> None:
        """Collect finished scorer jobs.  Results are appended to the logs and read by nothing else."""
        deadline = time.time() + timeout_s
        for job in list(physio_jobs):
            proc = job["proc"]
            if block and proc.poll() is None:
                try:
                    proc.wait(timeout=max(1.0, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.poll() is None:
                continue
            physio_jobs.remove(job)
            job["log"].close()
            try:
                res = json.loads((job["work"] / "result.json").read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                res = {"schema": PHYSIO_SCHEMA, "step": job["step"], "ok": False,
                       "error": f"no result ({type(exc).__name__}: {exc}); see {job['work'] / 'worker.log'}"}
            res.pop("traceback", None)
            res.update({"event": "physio", "log_only": True, "evidence_split": "controller_dev",
                        "baseline": bool(job["baseline"])})
            line = json.dumps(res) + "\n"
            with open(physio_log, "a", encoding="utf-8") as fh:
                fh.write(line)
            log_f.write(line)
            log_f.flush()
            for paths in job["sets"].values():
                for wp_ in paths:
                    try:
                        os.remove(wp_)
                    except OSError:
                        pass
            if res.get("ok"):
                bits = []
                for sname, sc in res.get("sets", {}).items():
                    bits.append(f"{sname}: rise20={sc.get('onset_rise20_ms_med')}ms pre_echo={sc.get('onset_pre_echo_db_med')}dB "
                                f"pct_bandpass={sc.get('pct_bandpass_dist')} (onsets={sc.get('n_onsets')})")
                print(f"  >>> [physio /v3 log-only, step {res.get('step')}] " + " | ".join(bits)
                      + f" | pct_bandpass_rms_vs_ref={res.get('pct_bandpass_rms_vs_ref')}", flush=True)
            else:
                print(f"  [physio monitor warning, step {res.get('step')}] {res.get('error')} (log-only; training unaffected)", flush=True)

    # ------------------------------------------------------------------ controller_dev refresh & perceptual guard
    refresh_enabled = bool(
        args.stage == 3 and sentinel_auditor is not None and hpl_v6 is not None and voc_ema is not None
        and splits_payload is not None and args.sentinel_every > 0
    )
    need_cdev_rows = refresh_enabled or (args.stage == 3 and voc_ema is not None and int(args.cdev_perceptual_every) > 0 and splits_payload is not None)
    refresh_failures = 0
    cdev_all_rows: list[dict[str, Any]] = []
    cdev_rows: list[dict[str, Any]] = []
    if need_cdev_rows:
        assert splits_payload is not None
        cdev_uids = set(splits_payload["splits"]["controller_dev"])
        seen_cdev: set[str] = set()
        # controller_dev membership comes from the verified split file; the rows may sit in any manifest.
        for mname in ("manifest_dev.jsonl", "manifest_test.jsonl", "manifest_train.jsonl"):
            mpath = cache_dir / mname
            if not mpath.is_file():
                continue
            for ln in mpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row.get("uid") in cdev_uids and row["uid"] not in seen_cdev:
                    seen_cdev.add(row["uid"])
                    cdev_all_rows.append(row)
        cdev_rows = cdev_all_rows[: max(1, int(args.audit_clips))]
        if not cdev_all_rows:
            raise ValueError(
                f"fail-closed: none of the {len(cdev_uids)} controller_dev utterances of {args.splits_json} is in a "
                f"manifest under {cache_dir}; the rho/perceptual gates would have no evidence"
            )

    def _controller_dev_refresh(cur_step: int, *, baseline: bool) -> dict[str, Any]:
        """Score the EMA models on controller_dev.

        `baseline=True` records the step-0 values the gates are measured against and never moves
        rho.  Later calls evaluate the gates and the sentinel transfer and let the schedule act.
        """
        assert voc is not None and voc_ema is not None and hpl_v6 is not None and ms_mel_loss is not None
        assert sentinel_auditor is not None and splits_payload is not None
        acc_gen: dict[str, list[float]] = {}
        acc_ref: dict[str, list[float]] = {}
        acc_fr1x: dict[str, list[float]] = {}
        acc_fr15x: dict[str, list[float]] = {}
        cdev_mel_l1s: list[float] = []
        cdev_ctc_losses: list[float] = []
        cdev_p15_ms: list[float] = []
        n_fr_aligned = 0
        lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
        le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
        align_map = getattr(ds, "aligns", None) or getattr(ds, "align", None) or {}
        sr_v = int(voc_cfg.sample_rate)
        want_physio = args.physio_clips > 0 and not physio_jobs
        physio_dir = out_dir / "physio" / f"step{cur_step:07d}"
        physio_sets: dict[str, list[str]] = {"gen": [], "ref": [], "freerun": []}
        if want_physio:
            for sub in physio_sets:
                (physio_dir / sub).mkdir(parents=True, exist_ok=True)
        was_tr_v, was_tr_a = voc_ema.training, ac_ema.training
        voc_ema.eval()
        ac_ema.eval()
        try:
            with _FixedSeed(0x5853_5236, device), torch.no_grad():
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
                    _woff_c = voc_cfg.gt_wav_offset
                    if _woff_c > 0 and len(gt_c) > _woff_c:
                        gt_c = gt_c[_woff_c:]
                    Sc = min(len(gt_c), res_c.waveform.shape[-1])
                    gt_ct = torch.from_numpy(gt_c[:Sc]).unsqueeze(0).to(device)
                    syn_ct = res_c.waveform[:, :Sc].float()
                    cdev_mel_l1s.append(float(ms_mel_loss(syn_ct, gt_ct).item()))
                    if want_physio and idx_c < args.physio_clips:
                        for sub, wv in (("gen", syn_ct), ("ref", gt_ct)):
                            pw = str(physio_dir / sub / f"{r['uid']}.wav")
                            sf.write(pw, wv[0].detach().cpu().numpy(), sr_v, subtype="FLOAT")
                            physio_sets[sub].append(pw)

                    if refbank_v6 is not None:
                        gf = extract_utterance_features_v6(syn_ct, sr=sr_v)
                        rf = extract_utterance_features_v6(gt_ct, sr=sr_v)
                        for mk, mv in gf.items():
                            acc_gen.setdefault(mk, []).append(mv)
                        for mk, mv in rf.items():
                            acc_ref.setdefault(mk, []).append(mv)
                    else:
                        _f0_c_dev = (
                            1024.0
                            if (voc_cfg.win_samples == 1920 and voc_cfg.effective_stft_sub_hops == 1)
                            else float(voc_cfg.frame0_center_samples)
                        ) / float(sr_v)
                        sm = hpl_v6.evaluate_sentinel_metrics(
                            syn_ct, gt_ct, f0_hz=f0_c, vuv=vuv_c, f0_first_center_s=_f0_c_dev,
                        )
                        sm_r = hpl_v6.evaluate_sentinel_metrics(
                            gt_ct, gt_ct, f0_hz=f0_c, vuv=vuv_c, f0_first_center_s=_f0_c_dev,
                        )
                        for mk, mv in sm.items():
                            acc_gen.setdefault(mk, []).append(mv)
                        for mk, mv in sm_r.items():
                            acc_ref.setdefault(mk, []).append(mv)

                    # Free-run audit of ac_ema (1.0x and 1.5x) through voc_ema on the first 8 clips.
                    if idx_c >= 8:
                        continue
                    ent = align_map.get(r["uid"])
                    p_seq = ent.get("phone_ids") if isinstance(ent, dict) else None
                    if not p_seq or len(p_seq) < 4:
                        continue
                    n_fr_aligned += 1
                    pt = torch.tensor([p_seq], dtype=torch.long, device=device)
                    pl = torch.tensor([len(p_seq)], dtype=torch.long, device=device)
                    sp_t = torch.zeros(1, dtype=torch.long, device=device)
                    for sp_tag, ds_val, bucket_d in (("1x", 1.0, acc_fr1x), ("15x", 2.0 / 3.0, acc_fr15x)):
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
                        long_enough = w_fr.shape[-1] >= int(0.4 * sr_v)
                        if refbank_v6 is not None and long_enough:
                            fr_f = extract_utterance_features_v6(w_fr, sr=sr_v)
                            for mk, mv in fr_f.items():
                                bucket_d.setdefault(mk, []).append(mv)
                                if sp_tag == "1x":
                                    acc_gen.setdefault(mk, []).append(mv)
                        if sp_tag == "15x":
                            pd_c = of_c["pred_durs"][0].detach().float().cpu()
                            for pi_v, di_v in zip(p_seq, pd_c.tolist()):
                                if pi_v in (SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_PARAGRAPH_ID):
                                    cdev_p15_ms.append(float(di_v) * 10.0)
                            continue
                        if want_physio and long_enough and idx_c < args.physio_clips:
                            pw = str(physio_dir / "freerun" / f"{r['uid']}.wav")
                            sf.write(pw, w_fr[0].detach().cpu().numpy(), sr_v, subtype="FLOAT")
                            physio_sets["freerun"].append(pw)
                        if lattice_ctc is not None and jsr_critic is not None and str(r.get("text", "")).strip():
                            from xsr.jsr_critic import _clean_text_for_jsr
                            tgts_c = [[p_i + 1 for p_i in jsr_critic.jsr.sp.encode(_clean_text_for_jsr(r["text"]), out_type=int)]]
                            if tgts_c[0]:
                                cr_c = lattice_ctc(
                                    w_fr, torch.tensor([w_fr.shape[-1]], device=device, dtype=torch.long),
                                    lexical_targets=tgts_c,
                                    complete_span=torch.ones(1, dtype=torch.bool, device=device),
                                )
                                lv_c = cr_c.lexical if hasattr(cr_c, "lexical") else cr_c
                                n_sc = int(getattr(getattr(cr_c, "lexical_counters", None), "scored", 1))
                                if n_sc > 0 and isinstance(lv_c, torch.Tensor) and bool(torch.isfinite(lv_c).all()):
                                    cdev_ctc_losses.append(float(lv_c.item()))
                # RT-67: if the first 8 controller_dev clips carry zero sentence-boundary long-pause tokens,
                # scan controller_dev for utterances with internal long-pause tokens so the 1.5x pause gate
                # evaluates real mid-utterance sentence pauses instead of failing closed with no_pauses.
                if not cdev_p15_ms:
                    _long_ids = (SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID, B_PARAGRAPH_ID)
                    for r_p in cdev_all_rows:
                        ent_p = align_map.get(r_p["uid"])
                        p_seq_p = ent_p.get("phone_ids") if isinstance(ent_p, dict) else None
                        if not p_seq_p or len(p_seq_p) < 4:
                            continue
                        if not any(pid in _long_ids for pid in p_seq_p[:-2]):
                            continue
                        pt_p = torch.tensor([p_seq_p], dtype=torch.long, device=device)
                        pl_p = torch.tensor([len(p_seq_p)], dtype=torch.long, device=device)
                        sp_p = torch.zeros(1, dtype=torch.long, device=device)
                        of_p = ac_ema.forward_closed_loop(
                            pt_p, pl_p, sp_p, chunk=8, text_chunk=16, max_t100=600, dur_scale=2.0 / 3.0,
                        )
                        pd_p = of_p["pred_durs"][0].detach().float().cpu().tolist()
                        for idx_p, (pi_v, di_v) in enumerate(zip(p_seq_p, pd_p)):
                            if pi_v in _long_ids and idx_p < len(p_seq_p) - 2:
                                cdev_p15_ms.append(float(di_v) * 10.0)
        finally:
            if was_tr_v:
                voc_ema.train()
            if was_tr_a:
                ac_ema.train()

        cur_anchor_l1 = float(np.mean(cdev_mel_l1s)) if cdev_mel_l1s else float("nan")
        p15_med_ms = float(np.median(cdev_p15_ms)) if cdev_p15_ms else None
        ctc_mean = float(np.mean(cdev_ctc_losses)) if cdev_ctc_losses else None
        if baseline:
            if not math.isfinite(cur_anchor_l1):
                raise RuntimeError("controller_dev baseline: copy-synth mel L1 is not finite at step 0")
            gate_base.update({"anchor_l1": cur_anchor_l1, "p15_ms": p15_med_ms, "ctc": ctc_mean, "step": float(cur_step)})
            sentinel_auditor.baseline = None  # this refresh IS the reference the transfers are measured from
        gates = gate_decision(
            anchor_l1=cur_anchor_l1, anchor_base=gate_base["anchor_l1"],
            p15_ms=p15_med_ms, p15_base=gate_base["p15_ms"],
            p15_n_pauses=len(cdev_p15_ms),
            ctc=ctc_mean, ctc_base=gate_base["ctc"],
            anchor_tol=args.gate_anchor_tol, p15_target_ms=args.gate_p15_target_ms, p15_tol=args.gate_p15_tol,
            ctc_tol=args.gate_ctc_tol, ctc_abs_max=args.gate_ctc_max,
        )
        anchor_ok, wer_ok = bool(gates["anchor_ok"]), bool(gates["wer_ok"])
        if baseline and n_fr_aligned == 0:
            print(
                f"[{tag}] WARNING: none of the first {min(8, len(cdev_rows))} controller_dev clips has an entry in "
                f"--align-json; the free-run audit (1.5x pause median, dev CTC) is unmeasured and those gates cannot fail.",
                flush=True,
            )
        if baseline and not (anchor_ok and wer_ok):
            print(
                f"[{tag}] WARNING: a gate already FAILS at step {cur_step} before any training ({gates}); rho will be "
                f"cut to --rho-floor ({args.rho_floor}) at every refresh until it passes. Check --gate-ctc-max "
                f"(step-0 CTC NLL={ctc_mean}) and the init checkpoints.", flush=True,
            )

        # RT-50 / RT-59: measurement-noise calibration once at the baseline refresh (before any outcome is seen)
        audit_noise: dict[str, Any] | None = None
        if sentinel_auditor.baseline is None and args.audit_eps_mode == "noise" and hasattr(sentinel_auditor, "calibrate_noise"):
            if refbank_v6 is not None:
                _summ = lambda fid, v: float(refbank_v6.robust_z(np.array([np.median(v)]), [fid])[0])  # noqa: E731
            else:
                _summ = lambda fid, v: float(np.mean(v))  # noqa: E731
            try:
                audit_noise = sentinel_auditor.calibrate_noise(
                    acc_gen, _summ, k=AUDIT_EPS_K, n_boot=AUDIT_BOOTSTRAP_N, seed=AUDIT_BOOTSTRAP_SEED,
                )
                rc_path = out_dir / "run_config.json"
                if rc_path.is_file():
                    rc = json.loads(rc_path.read_text(encoding="utf-8"))
                    rc["audit_noise"] = {**audit_noise, "baseline_step": cur_step, "mode": "noise"}
                    rc_path.write_text(json.dumps(rc, indent=2, default=str) + "\n", encoding="utf-8")
            except Exception as exc:  # never take training down; RT-59: HOLD rho (T=undefined) instead of unvalidated 0.05
                sentinel_auditor.eps_by_family = {fam: math.inf for fam in sentinel_auditor.partition}
                audit_noise = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "mode": "scalar_fallback",
                    "rho_policy": "hold_undefined",
                }
                print(
                    f"  >>> [AUDIT step {cur_step}] WARNING: RT-59 calibrate_noise failed ({type(exc).__name__}: {exc}); "
                    f"setting eps_f=+inf (all T undefined -> HOLD rho) until noise calibrates",
                    flush=True,
                )

        audit_excluded_terms = (
            hpl_v6.audit_excluded_terms()
            if (refbank_v6 is None and hasattr(hpl_v6, "audit_excluded_terms"))
            else {}
        )
        if refbank_v6 is not None:
            z_offsets: dict[str, float] = {}
            for fid in refbank_v6.feature_ids:
                vals = acc_gen.get(fid)
                if vals:
                    med_g = float(np.median(vals))
                    z_offsets[fid] = float(refbank_v6.robust_z(np.array([med_g]), [fid])[0])
            audits = sentinel_auditor.record_refresh(z_offsets, step=cur_step)
            # Per-family need s_f from the controller_dev deficit of the features the audit calls active.
            for fam_k in fam_shares:
                if "audit_partition" in audit_info:
                    act_ids = list(audit_info["audit_partition"].get(fam_k, {}).get("active", []))
                    nf_vals = [sentinel_auditor.noise_floor[i] for i in act_ids if i in sentinel_auditor.noise_floor]
                    fam_nf = float(np.median(nf_vals)) if nf_vals else math.inf
                else:
                    act_ids = refbank_v6.active_feature_ids(fam_k)
                    fam_nf = refbank_v6.family_noise_floor(fam_k)
                zs = [abs(z_offsets[i]) for i in act_ids if i in z_offsets and math.isfinite(z_offsets[i])]
                if zs:
                    family_need[fam_k] = need_from_deficit(float(np.mean(zs)), fam_nf, width=1.0)
            n_act = sum(len(v["active"]) for v in sentinel_auditor.partition.values())
            n_sen = sum(len(v["sentinel"]) for v in sentinel_auditor.partition.values())
        else:
            mean_m = {mk: float(np.mean(vs)) for mk, vs in acc_gen.items() if vs}
            audits = sentinel_auditor.record_refresh(mean_m, step=cur_step)
            n_act = sum(1 for v in sentinel_auditor.partition.values() for t in v["active"] if t not in audit_excluded_terms)
            n_sen = sum(1 for v in sentinel_auditor.partition.values() for t in v["sentinel"] if t not in audit_excluded_terms)
            if baseline and audit_excluded_terms:
                print(
                    f"  >>> [AUDIT step {cur_step}] baseline taken with near-empty audit banks: EXCLUDED from audit: "
                    f"{sorted(audit_excluded_terms)}",
                    flush=True,
                )

        defined_summary = (
            sentinel_auditor.defined_summary(audits)
            if (audits and hasattr(sentinel_auditor, "defined_summary"))
            else None
        )
        if defined_summary is not None and defined_summary.get("fewer_than_half_defined"):
            print(
                f"  >>> [AUDIT step {cur_step}] WARNING: only {defined_summary['n_defined']}/"
                f"{defined_summary['n_families']} families have a defined transfer ratio",
                flush=True,
            )

        rho_before = float(controller.rho)
        deltas: dict[str, float] = {}
        t_agg: float | None = None
        if baseline:
            rho_action = "baseline"
        else:
            deltas = sentinel_auditor.apply_to(controller, audits) if audits else {}
            t_agg = sentinel_auditor.family_transfer(audits) if audits else None
            if not (anchor_ok and wer_ok):
                # A protected gate regressed against its own step-0 value: cut, whatever the transfer says.
                rho_sched.evaluate(wer_ok=wer_ok, anchor_ok=anchor_ok, transfer_ratio=t_agg)
                rho_action = "cut_gate_failed"
            elif t_agg is not None:
                rho_sched.evaluate(wer_ok=True, anchor_ok=True, transfer_ratio=t_agg)
                rho_action = "step_up" if t_agg >= args.transfer_min else "cut_transfer_below_min"
            else:
                # No family moved its active features past the noise threshold: nothing to judge.
                rho_action = "hold_no_transfer_evidence"
            clamp_rho(rho_sched, args.rho_floor, rho_top)
        _corr = compute_sentinel_active_correlations(acc_gen, sentinel_auditor.partition)
        signed_ov = compute_signed_overshoot(acc_gen, acc_ref, sentinel_auditor.partition)
        coeff_now = controller.coefficients()
        receipt = {
            "schema": "xsr.sentinel_receipt/v6",
            "stage": 3,
            "arch": args.arch,
            "step": cur_step,
            "baseline": bool(baseline),
            "evidence_split": "controller_dev",
            "splits_manifest_sha256": splits_payload["manifest_sha256"],
            "partition_sha256": hpl_v6.partition_sha256,
            "audit_partition_source": audit_info.get("audit_partition_source"),
            "refbank_partition_sha256": audit_info.get("refbank_partition_sha256"),
            "audit_partition_sha256": audit_info.get("audit_partition_sha256"),
            "refbank_v6": str(args.refbank_v6),
            "n_utts": len(cdev_rows),
            "n_active": n_act,
            "n_sentinel": n_sen,
            "sentinel_fraction": round(float(n_sen) / max(float(n_act + n_sen), 1.0), 3),
            "audit_eps_mode": args.audit_eps_mode,
            "audit_noise": audit_noise,
            "audit_excluded_terms": audit_excluded_terms,
            "defined_summary": defined_summary,
            "code_tree_sha256": run_config["code_tree_sha256"],
            "git_head": run_config["git_head"],
            "transfer_ratio": t_agg,
            "transfer_ratio_min": t_agg,
            "transfer_min": args.transfer_min,
            "anchor_mel_l1": round(cur_anchor_l1, 4) if math.isfinite(cur_anchor_l1) else None,
            "freerun_15x_n_pauses": len(cdev_p15_ms),
            "freerun_15x_pause_median_ms": round(p15_med_ms, 1) if p15_med_ms is not None else None,
            "freerun_1x_ctc_mean": round(ctc_mean, 4) if ctc_mean is not None else None,
            "freerun_1x_ctc_n": len(cdev_ctc_losses),
            "freerun_n_aligned_clips": n_fr_aligned,
            "freerun_1x_n_clips": len(acc_fr1x.get("F1/f0_med_oct", [])),
            "freerun_15x_n_clips": len(acc_fr15x.get("F1/f0_med_oct", [])),
            "gate_baseline": dict(gate_base),
            "gates": gates,
            "anchor_ok": anchor_ok,
            "wer_ok": wer_ok,
            "rho_before": rho_before,
            "rho_after": controller.rho,
            "rho_action": rho_action,
            "rho_floor": args.rho_floor,
            "rho_target": rho_top,
            "rho_ladder": rho_ladder,
            "w_pct": args.w_pct,
            "family_need": {k: round(v, 4) for k, v in family_need.items()},
            "family_coefficients": {k: round(float(v), 6) for k, v in coeff_now.items()},
            "trust_deltas": deltas,
            "sentinel_active_correlation": _corr,
            "signed_overshoot_delta_m": signed_ov,
            "nonfinite_drops": dict(hpl_v6.nonfinite_drops),
            "refresh_failures": refresh_failures,
            "families": {f: {
                "delta_active": a.delta_active,
                "delta_sentinel": a.delta_sentinel,
                "transfer_ratio": a.transfer_ratio,
                "overshoot_fraction": a.overshoot_fraction,
                "decay": a.decay,
                "reasons": a.reasons,
            } for f, a in audits.items()},
        }
        tmp_r = out_dir / "sentinel_receipt.json.tmp"
        tmp_r.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
        os.replace(tmp_r, out_dir / "sentinel_receipt.json")
        if baseline:
            (out_dir / "sentinel_receipt_step0.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
        log_f.write(json.dumps({
            "step": cur_step, "event": "controller_dev_refresh", "baseline": bool(baseline),
            "anchor_mel_l1": receipt["anchor_mel_l1"], "p15_ms": receipt["freerun_15x_pause_median_ms"],
            "ctc": receipt["freerun_1x_ctc_mean"], "transfer_ratio": t_agg, "gates": gates,
            "rho_before": rho_before, "rho_after": controller.rho, "rho_action": rho_action,
            "family_T": {f: a.transfer_ratio for f, a in audits.items()},
            "family_need": receipt["family_need"], "family_coefficients": receipt["family_coefficients"],
        }, default=str) + "\n")
        log_f.flush()
        print(
            f"  >>> [S3 SENTINEL controller_dev step {cur_step}{' BASELINE' if baseline else ''}] T={t_agg} "
            f"anchor_l1={cur_anchor_l1:.4f} (base {gate_base['anchor_l1']}) p15_ms={p15_med_ms} (base {gate_base['p15_ms']}) "
            f"ctc={ctc_mean} anchor_ok={anchor_ok} wer_ok={wer_ok} rho {rho_before:.4f}->{controller.rho:.4f} [{rho_action}]",
            flush=True,
        )
        if want_physio:
            _spawn_physio(cur_step, physio_sets, physio_dir, baseline=baseline)
        return receipt

    # ------------------------------------------------------------------ in-run controller_dev UTMOS/WER non-regression
    cdev_perceptual_enabled = (
        args.stage == 3
        and voc_ema is not None
        and int(args.cdev_perceptual_every) > 0
        and len(cdev_all_rows) > 0
    )

    def _run_cdev_perceptual_check(cur_step: int, *, baseline: bool) -> dict[str, Any]:
        align_map = getattr(ds, "aligns", None) or getattr(ds, "align", None) or {}
        was_tr_a, was_tr_v = ac_ema.training, voc_ema.training  # type: ignore[union-attr]
        ac_ema.eval()
        voc_ema.eval()  # type: ignore[union-attr]
        n_want = max(1, int(args.cdev_perceptual_clips))
        utmos_val: float | None = None
        wer_val: float | None = None
        worker_err: str | None = None
        n_items = 0
        try:
            with tempfile.TemporaryDirectory(prefix=f"cdev_perc_s{cur_step}_") as td_s:
                td = Path(td_s)
                items: list[tuple[str, str, str]] = []
                with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                    for r in cdev_all_rows:
                        if len(items) >= n_want:
                            break
                        ent = align_map.get(r["uid"])
                        p_seq = ent.get("phone_ids") if isinstance(ent, dict) else None
                        txt = str(r.get("text", "")).strip()
                        if not p_seq or len(p_seq) < 4 or not txt:
                            continue
                        pt = torch.tensor([p_seq], dtype=torch.long, device=device)
                        pl = torch.tensor([len(p_seq)], dtype=torch.long, device=device)
                        sp_t = torch.zeros(1, dtype=torch.long, device=device)
                        of = ac_ema(pt, pl, sp_t, durs_100=None, use_pred_prosody=True, prosody_temp=0.78, seed=1000)
                        cf = min(int(of["mel_raw"].shape[1]), 1200)
                        vp = of["vocoder_prosody"][:, :cf]
                        va = of["vocoder_ap"][:, :cf]
                        f0 = torch.exp((vp[..., 0].float() * ac_ema.wh_lf0_std + ac_ema.wh_lf0_mean).clamp(4.1, 6.4))
                        vuv_p = vp[..., 1].float().clamp(0.0, 1.0)
                        w = voc_ema(  # type: ignore[misc]
                            of["mel_raw"][:, :cf], prosody=vp, ap_4band=va,
                            f0_hz=f0, vuv=vuv_p, seed=1000, return_result=True,
                        ).waveform.float()
                        wp = td / f"{r['uid']}.wav"
                        sf.write(str(wp), w[0].detach().cpu().numpy(), int(voc_cfg.sample_rate))
                        items.append((r["uid"], txt, str(wp)))
                n_items = len(items)
                if items:
                    job_path = td / "job.json"
                    res_path = td / "result.json"
                    job_path.write_text(json.dumps({"out": str(res_path), "device": "cpu", "items": items}), encoding="utf-8")
                    env = dict(os.environ)
                    env["CUDA_VISIBLE_DEVICES"] = ""
                    env.setdefault("OMP_NUM_THREADS", "8")
                    proc = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--cdev-perceptual-worker", str(job_path)],
                        env=env, capture_output=True, text=True,
                    )
                    if res_path.is_file():
                        wres = json.loads(res_path.read_text(encoding="utf-8"))
                        if wres.get("ok"):
                            utmos_val = float(wres["utmos"])
                            wer_val = float(wres["wer_pct"])
                        else:
                            worker_err = str(wres.get("error") or f"worker_rc={proc.returncode}")
                    else:
                        worker_err = f"worker_no_result_rc={proc.returncode}: {proc.stderr[-300:]}"
        finally:
            if was_tr_a:
                ac_ema.train()
            if was_tr_v:
                voc_ema.train()  # type: ignore[union-attr]
        if baseline or gate_base["cdev_utmos"] is None or gate_base["cdev_wer_pct"] is None:
            gate_base["cdev_utmos"] = round(utmos_val, 4) if utmos_val is not None else None
            gate_base["cdev_wer_pct"] = round(wer_val, 3) if wer_val is not None else None
        verdict = check_cdev_perceptual_non_regression(
            utmos_val, wer_val,
            base_utmos=gate_base["cdev_utmos"],
            base_wer_pct=gate_base["cdev_wer_pct"],
            max_utmos_drop=args.cdev_utmos_drop_tol,
            max_wer_rise_pp=args.cdev_wer_rise_tol_pp,
        )
        ev = {
            "step": cur_step, "event": "cdev_perceptual_check", "baseline": bool(baseline),
            "n_clips": n_items, **({"worker_error": worker_err} if worker_err else {}), **verdict,
        }
        log_f.write(json.dumps(ev) + "\n")
        log_f.flush()
        print(
            f"  >>> [CDEV PERCEPTUAL step {cur_step}{' BASELINE' if baseline else ''}] "
            f"n={n_items} UTMOS={verdict['utmos']} (base {verdict['base_utmos']}, d={verdict['utmos_delta']}) "
            f"WER={verdict['wer_pct']}% (base {verdict['base_wer_pct']}%, d={verdict['wer_delta_pp']}pp) "
            f"ok={verdict['ok']} [{verdict['reason']}]"
            + (f" err={worker_err}" if worker_err else ""),
            flush=True,
        )
        return ev

    # Step-0 baseline: the same code path every later refresh takes, run once before any update.
    # A failure here is fatal on purpose - it is far cheaper to find out now than at the first
    # periodic refresh, and without a baseline the gates have nothing to be calibrated against.
    if refresh_enabled and step < args.steps and gate_base["anchor_l1"] is None:
        _controller_dev_refresh(step, baseline=True)
    if cdev_perceptual_enabled and step < args.steps and gate_base["cdev_utmos"] is None:
        base_perc = _run_cdev_perceptual_check(step, baseline=True)
        if not base_perc["ok"]:
            raise RuntimeError(
                f"fail-closed: step-0 controller_dev perceptual baseline failed ({base_perc.get('reason')}; "
                f"worker_error={base_perc.get('worker_error')})"
            )
    if step < args.steps and ((not resume_path) or (not last_good_path.is_file())):
        _save_last_good(step)

    t0 = time.time()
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

        # v6.1: optional cosine anneal of mel L1 weight during adversarial Stage 3
        w_mel_pre = 2.0
        w_ms_mel = 4.0
        if args.stage == 3 and args.mel_l1_anneal_end >= 0.0 and step >= args.disc_start:
            span_s = max(1, args.steps - args.disc_start)
            prog = min(1.0, max(0.0, float(step - args.disc_start) / float(span_s)))
            c_an = 0.5 * (1.0 + math.cos(math.pi * prog))
            w_mel_pre = float(args.mel_l1_anneal_end) + (2.0 - float(args.mel_l1_anneal_end)) * c_an
            w_ms_mel = max(1.5, 4.0 * (w_mel_pre / 2.0))

        refresh_every = max(1, int(args.controller_refresh_every))
        fast_weights = (
            controller.cached_family_weights(fam_shares.keys())
            if (args.stage == 3 and refresh_every > 1 and (step % refresh_every != 0) and core_only_opt is None)
            else None
        )
        use_fast_preweighted = fast_weights is not None

        opt_g.zero_grad(set_to_none=True)
        if use_disc and opt_d is not None:
            opt_d.zero_grad(set_to_none=True)

        grad_acc = GradientAccumulator(gen_params)
        stats: dict[str, float] = defaultdict(float)
        fam_vals: dict[str, float] = defaultdict(float)
        ctc_sum, ctc_micro = 0.0, 0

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
            if args.freeze_non_flow:
                with torch.autocast(device_type=device.type, enabled=False):
                    with torch.no_grad():
                        out_a = ac(
                            phone_ids, phone_lens, spk,
                            durs_100=durs_100, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                            clause_plan=clause_plans, dur_scale=dur_scale_a, chunk=dec_chunk, text_chunk=tc_choice,
                            return_balancer=False, prosody_temp=0.80,
                        )
                    T_a = min(T_max, out_a["mel_pre_norm"].shape[1])
                    m_a = mel_mask[:, :T_a]
                    fc_a = out_a.get("film_cond")[:, :T_a].float() if out_a.get("film_cond") is not None else None
                    l_flow_mel = ac.flow_refiner.cfm_loss(
                        out_a["mel_pre_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(),
                        out_a["h_up"][:, :T_a].float(), m_a,
                        film_cond=fc_a,
                        shortcut_weight=1.0,
                        rollout_distill_weight=max(0.5, float(args.flow_rollout_distill)),
                    )
                    mel_post_s = ac.flow_refiner(
                        out_a["mel_pre_norm"][:, :T_a].float(), out_a["h_up"][:, :T_a].float(),
                        temp=0.80, film_cond=fc_a,
                    )
                    l_art, _ = art_loss(mel_post_s.float(), mel_gt_norm[:, :T_a].float(), mask=m_a)
                    l_core = 2.0 * l_flow_mel + 0.5 * l_art
                    l_auditory = l_core
                    l_content = mel_gt.new_zeros(())
                    fam_losses: dict[str, torch.Tensor] = {}
                    wav_real_crop = wav_syn_a = wav_free_b = wav_ref_b = None
                # Jump directly to gradient accumulation below
                g0_micro = all_generator_grads(l_core, gen_params, retain_graph=False)
                grad_acc.add("core", g0_micro)
                grad_acc.add("auditory", g0_micro)
                grad_acc.end_microbatch()
                stats["l_core"] += float(l_core.item()) / float(args.grad_accum)
                continue

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                out_a = ac(
                    phone_ids, phone_lens, spk,
                    durs_100=durs_100, log_f0=log_f0_z, vuv=vuv, log_e=log_e_z, ap_4band=ap_4band,
                    clause_plan=clause_plans, dur_scale=dur_scale_a, chunk=dec_chunk, text_chunk=tc_choice,
                    return_balancer=True, prosody_temp=0.80,
                )

            with torch.autocast(device_type=device.type, enabled=False):
                out_a = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out_a.items()}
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
                    rollout_distill_weight=float(args.flow_rollout_distill),
                )
                l_art, _ = art_loss(out_a["mel_post_norm"][:, :T_a].float(), mel_gt_norm[:, :T_a].float(), mask=m_a)

                # Core acoustic anchor loss (strictly FP32)
                l_core = (
                    w_mel_pre * l_mel_pre + 0.5 * l_seam + 0.8 * l_plan + 1.0 * l_dur_cfm
                    + 1.5 * l_pros_cfm + 2.0 * l_flow_mel + 0.5 * l_art + 0.05 * out_a["balancer"].float()
                )
                if args.mod_spec_weight > 0.0:
                    l_mod_spec = modulation_spectrum_loss(out_a["mel_post_norm"][:, :T_a], mel_gt_norm[:, :T_a], m_a)
                    l_core = l_core + float(args.mod_spec_weight) * l_mod_spec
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
                    wav_off_a = voc_cfg.gt_wav_offset
                    n_s = voc_cfg.output_samples(cf_a)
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
                        w_start = s0 * voc_cfg.hop_samples + wav_off_a
                        wr = wav_gt[b, w_start : w_start + n_s]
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
                    if voc_cfg.cepstral_orders > 0 and mr_stft_loss is not None:
                        l_cplx_a = mr_stft_loss(wav_real_crop, wav_syn_a)
                        w_cplx_a = 1.0
                    else:
                        l_cplx_a = voiced_compressed_complex_stft_loss(wav_syn_a, wav_real_crop, vuv=vuv_a, sr=voc_cfg.sample_rate)
                        w_cplx_a = 0.3
                    l_lvl4_a, _ = lvl4_voc(
                        wav_real_crop, wav_syn_a, f0_a, vuv_a,
                        v4_aux=res_a.source_aux, anchor=res_a.anchor, update_dual=(step >= 500 and micro == 0),
                    )
                    l_core = l_core + w_ms_mel * l_ms_mel + 2.5 * l_erb_a + w_cplx_a * l_cplx_a + 0.5 * l_lvl4_a
                    if res_a.source_aux is not None and "sub_env_knots" in res_a.source_aux:
                        kn4 = res_a.source_aux["sub_env_knots"].reshape(res_a.source_aux["sub_env_knots"].shape[0], -1, 4)
                        l_se_slot = (kn4.mean(dim=1) - 1.0).pow(2).mean()
                        l_core = l_core + 0.05 * (kn4 - 1.0).pow(2).mean() + 10.0 * l_se_slot
                    if res_a.source_aux is not None and "c_raw" in res_a.source_aux and "g_erb_raw" in res_a.source_aux and voc_cfg.effective_stft_sub_hops > 1:
                        assert voc_cfg.effective_stft_sub_hops == 2, f"expected stft_sub_hops==2, got {voc_cfg.effective_stft_sub_hops}"
                        cr = res_a.source_aux["c_raw"]
                        gr = res_a.source_aux["g_erb_raw"]
                        vm_a = (vuv_a > 0.5).float().unsqueeze(-1)
                        v_den_a = vm_a.sum(dim=1).clamp(min=1.0)
                        l_sub_sym = (
                            (cr[:, 0::2].mean(dim=1) - cr[:, 1::2].mean(dim=1)).pow(2).mean()
                            + (gr[:, 0::2].mean(dim=1) - gr[:, 1::2].mean(dim=1)).pow(2).mean()
                            + (((cr[:, 0::2] - cr[:, 1::2]) * vm_a).sum(dim=1) / v_den_a).pow(2).mean()
                            + (((gr[:, 0::2] - gr[:, 1::2]) * vm_a).sum(dim=1) / v_den_a).pow(2).mean()
                        )
                        l_sub_d2 = cr.new_zeros(())
                        if cr.shape[1] >= 3:
                            vm2_a = (vuv_a.repeat_interleave(2, dim=1) > 0.5).float().unsqueeze(-1)
                            vm_mid_a = vm2_a[:, :-2] * vm2_a[:, 1:-1] * vm2_a[:, 2:]
                            d2_c = cr[:, :-2] - 2.0 * cr[:, 1:-1] + cr[:, 2:]
                            d2_g = gr[:, :-2] - 2.0 * gr[:, 1:-1] + gr[:, 2:]
                            l_sub_d2_c = (F.smooth_l1_loss(d2_c, torch.zeros_like(d2_c), beta=0.15, reduction="none") * vm_mid_a).sum() / (
                                vm_mid_a.sum().clamp(min=1.0) * float(cr.shape[-1])
                            )
                            l_sub_d2 = 3.0 * l_sub_d2_c + F.smooth_l1_loss(d2_g, torch.zeros_like(d2_g), beta=0.25)
                        l_core = l_core + 10.0 * l_sub_sym + 0.05 * l_sub_d2 + 0.8 * env_clock_100_200_loss(wav_syn_a, sr=voc_cfg.sample_rate, margin_db=1.0)
                    elif voc_cfg.effective_stft_sub_hops > 1:
                        l_core = l_core + 3.0 * env_clock_100_200_loss(wav_syn_a, sr=voc_cfg.sample_rate, margin_db=0.5)
                    if res_a.source_aux is not None and "burst_gate" in res_a.source_aux:
                        bg_m = res_a.source_aux["burst_gate"].mean()
                        bg_l1_w = 0.15 * min(1.0, max(0.0, float(step - 400) / 400.0))
                        l_core = l_core + bg_l1_w * bg_m + F.relu(bg_m - 0.05) * 0.5
                    if voc_cfg.sub_frame_gate and voc_cfg.cepstral_orders == 0 and res_a.source_aux is not None and "hf_gate_depth" in res_a.source_aux:
                        l_core = l_core + 0.05 * res_a.source_aux["hf_gate_depth"].mean()
                    if args.min_phase_prior > 0.0 and res_a.source_aux is not None and "m_re" in res_a.source_aux:
                        l_core = l_core + float(args.min_phase_prior) * min_phase_vocal_tract_prior(
                            res_a.source_aux["m_re"], res_a.source_aux["m_im"], fft_size=voc_cfg.fft_size
                        )
                    if args.env2ms_weight > 0.0:
                        l_core = l_core + float(args.env2ms_weight) * fast_envelope_2ms_loss(
                            wav_syn_a, wav_real_crop, sr=voc_cfg.sample_rate
                        )
                    l_auditory = l_auditory + l_ms_mel + l_erb_a
                    stats["l_ms_mel"] += float(l_ms_mel.item()) / float(args.grad_accum)
                    stats["l_erb"] += float(l_erb_a.item()) / float(args.grad_accum)

                    # HPL-v6 F1..F8 active-only families (RT-33 sentinel split + RT-35 NaN auto-disable + live speed physics)
                    _f0_c_a = (
                        1024.0
                        if (voc_cfg.win_samples == 1920 and voc_cfg.effective_stft_sub_hops == 1)
                        else float(voc_cfg.frame0_center_samples)
                    ) / float(voc_cfg.sample_rate)
                    hpl_fams, _ = hpl_v6(
                        wav_syn_a, wav_real_crop, f0_hz=f0_a, vuv=vuv_a, wav_syn_draw2=wav_d2,
                        speed=1.0 / max(float(dur_scale_a), 0.25),
                        controller=controller,
                        f0_first_center_s=_f0_c_a,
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
                                # A result with nothing scored is an exact zero that still carries a
                                # graph; it is not a content measurement and must not become a
                                # protected normal or a logged "ctc = 0".
                                n_scored = int(getattr(getattr(ctc_res, "lexical_counters", None), "scored", len(ctc_idxs)))
                                if isinstance(l_ctc, torch.Tensor):
                                    l_ctc = l_ctc.to(device)  # the recognizer hops to CPU on MPS
                                    if n_scored > 0 and l_ctc.requires_grad and torch.isfinite(l_ctc).all():
                                        l_content = l_content + l_ctc
                                        l_core = l_core + 1.5 * l_ctc
                                        ctc_sum += float(l_ctc.item())
                                        ctc_micro += 1
                                        stats["ctc_scored"] += float(n_scored)

                    cat_r_a = cat_s_a = cat_r_b = cat_s_b = None
                    if wavlm is not None:
                        with torch.no_grad():
                            f_r, cat_r_b = wavlm.extract_layers(wav_ref_b)
                            f_ra, cat_r_a = wavlm.extract_layers(wav_real_crop)
                        f_s, cat_s_b = wavlm.extract_layers(wav_free_b)
                        f_sa, cat_s_a = wavlm.extract_layers(wav_syn_a)
                        l_fr_wlm = sum(differentiable_ssl_frechet_distance(fs.float(), fr.float()) for fs, fr in zip(f_s, f_r)) / max(len(f_s), 1)
                        l_wlm_a = sum(
                            F.l1_loss(
                                sh[:, :min(gh.shape[1], sh.shape[1]), :],
                                gh[:, :min(gh.shape[1], sh.shape[1]), :].detach(),
                            )
                            for gh, sh in zip(f_ra, f_sa)
                        ) / max(len(f_ra), 1)
                        l_core = l_core + 2.0 * l_wlm_a + 1.0 * l_fr_wlm
                        l_auditory = l_auditory + l_wlm_a

                    # Discriminator step (outside generator controller!)
                    if use_disc:
                        yr_bs, yf_bs, _, _ = _call_disc(disc_bs, wav_real_crop.detach(), wav_syn_a.detach())
                        yr_tr, yf_tr, _, _ = _call_disc(disc_tri, wav_real_crop.detach(), wav_syn_a.detach())
                        yr_b, yf_b, _, _ = _call_disc(disc_bs, wav_ref_b.detach(), wav_free_b.detach())
                        l_d_wav = hinge_disc_loss(yr_bs, yf_bs) + 0.5 * hinge_disc_loss(yr_tr, yf_tr) + 0.5 * hinge_disc_loss(yr_b, yf_b)
                        if args.use_slm_disc and wavlm is not None and cat_r_a is not None and cat_s_a is not None and cat_r_b is not None and cat_s_b is not None:
                            dr_sa = wavlm.slm_head(cat_r_a.detach().float())
                            df_sa = wavlm.slm_head(cat_s_a.detach().float())
                            dr_sb = wavlm.slm_head(cat_r_b.detach().float())
                            df_sb = wavlm.slm_head(cat_s_b.detach().float())
                            l_d_slm = hinge_disc_loss([dr_sa], [df_sa]) + hinge_disc_loss([dr_sb], [df_sb])
                            l_d_wav = l_d_wav + 0.5 * l_d_slm
                        (l_d_wav / float(args.grad_accum)).backward()
                        stats["d_loss"] += float(l_d_wav.item()) / float(args.grad_accum)

                        for p in d_params:
                            p.requires_grad_(False)
                        _, yf_g_bs, fmr_bs, fmg_bs = _call_disc(disc_bs, wav_real_crop, wav_syn_a, no_grad_real=True)
                        _, yf_g_b, _, _ = _call_disc(disc_bs, wav_ref_b, wav_free_b, no_grad_real=True)
                        l_adv_a, l_fm_a = hinge_gen_fm_loss(yf_g_bs, fmr_bs, fmg_bs)
                        l_adv_b, _ = hinge_gen_fm_loss(yf_g_b, [], [])
                        l_core = l_core + 0.5 * (l_adv_a + 0.5 * l_adv_b) + 1.5 * l_fm_a
                        if args.use_slm_disc and wavlm is not None and cat_s_a is not None and cat_s_b is not None:
                            g_sa = wavlm.slm_head(cat_s_a.float())
                            g_sb = wavlm.slm_head(cat_s_b.float())
                            l_adv_slm = 0.5 * ((-g_sa).mean() + (-g_sb).mean())
                            l_core = l_core + float(args.slm_adv_weight) * l_adv_slm
                        for p in d_params:
                            p.requires_grad_(True)

                # Collect exact full-parameter gradients for FullParameterBudgetController
                active_fams = [(k, v) for k, v in fam_losses.items() if k in fam_shares and isinstance(v, torch.Tensor) and v.requires_grad]
                for fk, fv in active_fams:
                    fam_vals[fk] += float(fv.detach().item()) / float(args.grad_accum)
                if use_fast_preweighted:
                    assert fast_weights is not None
                    l_aux_fast: torch.Tensor | None = None
                    for fk, fv in active_fams:
                        wf = fast_weights.get(fk, 0.0)
                        if wf > 0.0:
                            term = fv * wf
                            l_aux_fast = term if l_aux_fast is None else (l_aux_fast + term)
                    has_cont = bool(l_content.requires_grad)
                    has_aux = l_aux_fast is not None
                    g_core = all_generator_grads(l_core, gen_params, retain_graph=True)
                    g_aud = all_generator_grads(l_auditory, gen_params, retain_graph=(has_cont or has_aux))
                    grad_acc.add("core", g_core)
                    grad_acc.add("auditory", g_aud)
                    if has_cont:
                        g_cont = all_generator_grads(l_content, gen_params, retain_graph=has_aux)
                        grad_acc.add("content", g_cont)
                    if has_aux:
                        g_aux = all_generator_grads(l_aux_fast, gen_params, retain_graph=False)
                        grad_acc.add("__fast_aux__", g_aux)
                else:
                    has_cont = bool(l_content.requires_grad)
                    g_core = all_generator_grads(l_core, gen_params, retain_graph=True)
                    g_aud = all_generator_grads(l_auditory, gen_params, retain_graph=(has_cont or bool(active_fams)))
                    grad_acc.add("core", g_core)
                    grad_acc.add("auditory", g_aud)
                    if has_cont:
                        g_cont = all_generator_grads(l_content, gen_params, retain_graph=bool(active_fams))
                        grad_acc.add("content", g_cont)
                    for idx_f, (fk, fv) in enumerate(active_fams):
                        gf = all_generator_grads(fv, gen_params, retain_graph=((idx_f + 1) < len(active_fams)))
                        grad_acc.add(fk, gf)
                grad_acc.end_microbatch()
                stats["l_core"] += float(l_core.item()) / float(args.grad_accum)

        # Spike guard: check l_core BEFORE any optimizer or EMA update.
        spike_dec = spike_guard.check(stats["l_core"])
        if spike_dec["skip_step"]:
            opt_g.zero_grad(set_to_none=True)
            if opt_d is not None:
                opt_d.zero_grad(set_to_none=True)
            log_f.write(json.dumps({"step": step, "event": "core_loss_spike", **spike_dec}) + "\n")
            log_f.flush()
            print(
                f"  [SPIKE GUARD step {step}] skipped update: l_core={spike_dec['l_core']} "
                f"median={spike_dec['median']} ratio={spike_dec['ratio']} "
                f"consecutive={spike_dec['consecutive']}/{spike_guard.max_consecutive} [{spike_dec['reason']}]",
                flush=True,
            )
            if spike_dec["rollback"]:
                failing_step = step
                rb_step = _restore_last_good(failing_step)
                log_f.write(json.dumps({
                    "step": failing_step, "event": "spike_rollback", "restored_step": rb_step,
                    "total_rollbacks": spike_guard.total_rollbacks,
                }) + "\n")
                log_f.flush()
                print(
                    f"  [SPIKE ROLLBACK] {spike_guard.max_consecutive} consecutive spikes at step {failing_step}; "
                    f"rolled back to {last_good_path} (step {rb_step}, total_rollbacks={spike_guard.total_rollbacks})",
                    flush=True,
                )
                step = rb_step
                if spike_guard.total_rollbacks >= 5:
                    raise RuntimeError(
                        f"fail-closed: exceeded 5 spike rollbacks (last at failing step {failing_step}, "
                        f"restored to {rb_step}); aborting unstable run"
                    )
            continue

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
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(d_params, args.grad_clip)
            opt_d.step()
            sched_d.step()

        # Per-family budget view for the log: coefficient c_f = q*alpha*r*v*s, raw gradient norm,
        # and share = ||h_f|| / ||g_core|| (what the family asked to add before the cone projection).
        fam_ctrl: dict[str, dict[str, float]] = {}
        ctrl_min_cos: float | None = None
        ctrl_B = 0.0
        aux_share = 0.0
        g0_norm_pre_clip: float | None = None
        stale_vs_fresh_cos: float | None = None
        did_opt_step = False
        if core_only_opt is not None:
            if args.grad_clip > 0.0:
                g0, g0_norm_pre_clip = clip_grad_list_norm(g0, args.grad_clip)
                protected = {
                    k: (g0 if k == "core" else clip_grad_list_norm(v, args.grad_clip)[0])
                    for k, v in protected.items()
                }
                fam_grads = {k: clip_grad_list_norm(v, args.grad_clip)[0] for k, v in fam_grads.items()}
            core_only_opt.lr = args.lr * _lr_mult(step)
            co_info = core_only_opt.step(g0, fam_grads, protected=protected)
            did_opt_step = not bool(co_info.get("skipped"))
            ctrl_reason = str(co_info.get("reason") if co_info.get("skipped") else co_info.get("cone_reason", "core_only_ok"))
            ctrl_B = float(co_info.get("B", 0.0))
            d0n = float(co_info.get("delta0_norm", 0.0))
            aux_share = float(co_info.get("aux_norm", 0.0)) / d0n if d0n > 0.0 else 0.0
            co_coeff = controller.coefficients()
            fam_ctrl = {f: {"c": float(co_coeff.get(f, 0.0))} for f in fam_grads}
        else:
            if use_fast_preweighted and "__fast_aux__" in reduced:
                ctrl_step = controller.combine_preweighted(g0, reduced["__fast_aux__"], protected=protected)
            else:
                # On refresh steps when --controller-refresh-every > 1, measure cosine between stale-EMA
                # preweighted aux direction and fresh per-family direction for red-team auditability.
                _stale_w = (
                    controller.cached_family_weights(fam_grads.keys())
                    if (refresh_every > 1 and fam_grads)
                    else None
                )
                ctrl_step = controller.combine(g0, fam_grads, protected=protected)
                if _stale_w is not None and ctrl_step.ok:
                    _fd = ctrl_step.diagnostics.get("families", {})
                    _ws_map: dict[str, float] = {}
                    _wf_map: dict[str, float] = {}
                    for _f in fam_grads:
                        _ws = float(_stale_w.get(_f, 0.0))
                        _df = float(_fd.get(_f, {}).get("d", 0.0))
                        _cf = float(_fd.get(_f, {}).get("c", 0.0))
                        _wf = (_cf / _df) if (_df > 0.0 and _cf > 0.0) else 0.0
                        if _ws != 0.0 or _wf != 0.0:
                            _ws_map[_f] = _ws
                            _wf_map[_f] = _wf
                    if _ws_map:
                        _f_active = list(_ws_map.keys())
                        _n_p = len(fam_grads[_f_active[0]])
                        _dot = _ns2 = _nf2 = 0.0
                        for _pi in range(_n_p):
                            _vs = sum(_ws_map[_f] * fam_grads[_f][_pi].float() for _f in _f_active)
                            _vf = sum(_wf_map[_f] * fam_grads[_f][_pi].float() for _f in _f_active)
                            _dot += float((_vs * _vf).sum())
                            _ns2 += float((_vs * _vs).sum())
                            _nf2 += float((_vf * _vf).sum())
                        if _ns2 > 0.0 and _nf2 > 0.0:
                            stale_vs_fresh_cos = float(_dot / math.sqrt(_ns2 * _nf2))
            ctrl_reason = str(ctrl_step.reason)
            cdiag = ctrl_step.diagnostics
            mc = cdiag.get("min_protected_cos")
            ctrl_min_cos = float(mc) if isinstance(mc, (int, float)) and math.isfinite(mc) else None
            ctrl_B = float(cdiag.get("B", 0.0))
            g0n = float(cdiag.get("g0_norm", 0.0))
            aux_share = float(cdiag.get("h_norm", 0.0)) / g0n if g0n > 0.0 else 0.0
            for f, fd in cdiag.get("families", {}).items():
                fam_ctrl[f] = {"c": float(fd["c"]), "g_norm": float(fd["norm"]),
                               "share": (float(fd["h_norm"]) / g0n) if g0n > 0.0 else 0.0}
            if controller.apply(ctrl_step):
                if args.grad_clip > 0.0:
                    g0_norm_pre_clip = float(torch.nn.utils.clip_grad_norm_(gen_params, args.grad_clip))
                opt_g.step()
                sched_g.step()
                did_opt_step = True

        l2sp_ac_dist: float | None = None
        l2sp_voc_dist: float | None = None
        if did_opt_step and (l2sp_ac_refs or l2sp_voc_refs):
            lr_ac_cur = (
                float(core_only_opt.lr)
                if core_only_opt is not None
                else float(opt_g.param_groups[0]["lr"])
            )
            lr_voc_cur = (
                float(args.voc_lr) * _lr_mult(step)
                if core_only_opt is not None
                else (float(opt_g.param_groups[1]["lr"]) if len(opt_g.param_groups) > 1 else lr_ac_cur)
            )
            if l2sp_ac_refs:
                l2sp_ac_dist = apply_decoupled_l2sp(l2sp_ac_refs, lr_ac_cur, args.l2sp_acoustic)
            if l2sp_voc_refs:
                l2sp_voc_dist = apply_decoupled_l2sp(l2sp_voc_refs, lr_voc_cur, args.l2sp_vocoder)

        # EMA + buffer sync + Pure Convex SWA updates (frozen params remain bit-exact to init)
        with torch.no_grad():
            ema_d = 0.995 if step < 2000 else 0.999
            for pe, p in zip(ac_ema.parameters(), ac.parameters()):
                if p.requires_grad:
                    pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)
            sync_ema_buffers(ac_ema, ac)
            if voc is not None and voc_ema is not None:
                for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                    if p.requires_grad:
                        pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)
                sync_ema_buffers(voc_ema, voc)
            if args.swa_start > 0 and (step + 1) >= args.swa_start and ((step + 1) % args.swa_every == 0):
                swa_count += 1
                ac_swa_sd = _update_convex_swa(ac_swa_sd, ac.state_dict(), swa_count, frozen_keys=ac_frozen_keys)
                if voc is not None:
                    voc_swa_sd = _update_convex_swa(voc_swa_sd, voc.state_dict(), swa_count, frozen_keys=voc_frozen_keys)

        step += 1
        _poll_physio()
        if step % max(1, args.log_every) == 0 or step == 1 or step == args.steps:
            sps = max(1, step - start_step) / max(time.time() - t0, 1e-3)
            rec = {
                "step": step,
                "stage": args.stage,
                "arch": args.arch,
                "l_core": round(stats["l_core"], 4),
                "l_ms_mel": round(stats["l_ms_mel"], 4),
                "l_erb": round(stats["l_erb"], 4),
                "l_ctc": round(ctc_sum / ctc_micro, 4) if ctc_micro else None,
                "ctc_scored": int(stats["ctc_scored"]),
                "l_p15": round(stats["l_p15"], 4),
                "d_loss": round(stats["d_loss"], 4) if use_disc else None,
                "rho": round(controller.rho, 4),
                "B": round(ctrl_B, 5),
                "aux_share": round(aux_share, 6),
                "min_cos": round(ctrl_min_cos, 4) if ctrl_min_cos is not None else None,
                "stale_vs_fresh_cos": round(stale_vs_fresh_cos, 6) if stale_vs_fresh_cos is not None else None,
                "ctrl_reason": ctrl_reason,
                "fam_loss": {f: round(v, 5) for f, v in sorted(fam_vals.items())},
                "fam_c": {f: round(d["c"], 5) for f, d in sorted(fam_ctrl.items())},
                "fam_share": {f: round(d["share"], 6) for f, d in sorted(fam_ctrl.items()) if "share" in d},
                "lr_mult": round(_lr_mult(step - 1), 5),
                "g0_norm_pre_clip": round(g0_norm_pre_clip, 4) if (g0_norm_pre_clip is not None and math.isfinite(g0_norm_pre_clip)) else None,
                "swa_count": swa_count,
                **({"ctrl_gram": {"calls": controller.gram_stats["calls"], "fallbacks": controller.gram_stats["fallbacks"],
                                  "reasons": dict(controller.gram_stats["reasons"])}} if args.controller_gram else {}),
                **({"l2sp_ac_dist": round(l2sp_ac_dist, 5)} if l2sp_ac_dist is not None else {}),
                **({"l2sp_voc_dist": round(l2sp_voc_dist, 5)} if l2sp_voc_dist is not None else {}),
                "sps": round(sps, 2),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            ctc_txt = f"{rec['l_ctc']:.3f}" if rec["l_ctc"] is not None else "n/a"
            cos_txt = f"{rec['min_cos']:+.3f}" if rec["min_cos"] is not None else "n/a"
            share_txt = " ".join(f"{f}={v:.4f}" for f, v in rec["fam_share"].items())
            print(
                f"[{tag} {step:6d}/{args.steps}] core={rec['l_core']:.3f} "
                f"mel={rec['l_ms_mel']:.3f} erb={rec['l_erb']:.3f} ctc={ctc_txt} "
                f"p15={rec['l_p15']:.3f} rho={rec['rho']:.3f} aux={rec['aux_share']:.4f} cos={cos_txt} "
                f"[{ctrl_reason}] | {sps:.2f} it/s" + (f" | shares {share_txt}" if share_txt else ""),
                flush=True,
            )

        if refresh_enabled and (step % args.sentinel_every == 0 or step == args.steps):
            try:
                _controller_dev_refresh(step, baseline=False)
            except Exception as exc:  # noqa: BLE001 - a failed refresh holds rho; it must not kill hours of training
                refresh_failures += 1
                print(
                    f"  [S3 controller_dev refresh FAILED at step {step}; {refresh_failures} failure(s) so far; "
                    f"rho held at {controller.rho:.4f}] {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    flush=True,
                )
                log_f.write(json.dumps({
                    "step": step, "event": "controller_dev_refresh_error",
                    "error": f"{type(exc).__name__}: {exc}", "failures": refresh_failures,
                }) + "\n")
                log_f.flush()

        if cdev_perceptual_enabled and (step % int(args.cdev_perceptual_every) == 0 or step == args.steps):
            perc_ev = _run_cdev_perceptual_check(step, baseline=False)
            if perc_ev["ok"]:
                _save_last_good(step)
            elif args.cdev_perceptual_stop:
                stop_receipt = out_dir / "cdev_perceptual_stop.json"
                stop_receipt.write_text(json.dumps(perc_ev, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [CDEV PERCEPTUAL STOP] Regression detected at step {step} ({perc_ev['reason']}); "
                    f"stopping cleanly without overwriting latest/last_good -> {stop_receipt}",
                    flush=True,
                )
                break

        if (step in explicit_save_steps) or (step % args.save_every == 0) or (step == args.steps):
            _save_checkpoint(step, mark_good=(not cdev_perceptual_enabled))

    _poll_physio(block=True)
    if start_step >= args.steps:
        print(f"[{tag}] nothing to train (start_step={start_step} >= --steps={args.steps}); "
              f"anchor state is at {anchor_state_path}", flush=True)
    log_f.close()


if __name__ == "__main__":
    main()
