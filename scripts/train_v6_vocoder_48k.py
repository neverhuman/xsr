#!/usr/bin/env python3
"""Stage 1A/1B v6: Train XSR v6.0.0 48 kHz Vocoder (Track A `--arch v5` OR Track B `--arch v6`).

Key v6.0.0 upgrades over `train_v5_vocoder_48k.py`:
  1. Dual-track architecture support:
       - `--arch v5` (Track A frozen graph: `NSF_VOCOS_48K_V5`, d=256, 96-ERB, 8-ch source_ctrl_head)
       - `--arch v6` (Track B: `NSF_VOCOS_48K_V6`, d=320, ffn=960, 128 smooth ERB, lookahead_blocks=2,
         exc_stride=4, 10-ch source_ctrl_head wiring live AR(1) jitter/shimmer + 4-16 kHz HF noise gate)
  2. Immutable per-call `SynthesisTrainingResult` (`voc(..., return_result=True, route_id=...)`):
     eliminates v5's mutable `voc._last_v3_aux` / `voc._last_anchor` two-draw overwrite race!
  3. CUDA + Apple Silicon MPS (`PYTORCH_ENABLE_MPS_FALLBACK=1`) with strict FP32 enforcement inside
     `hvo6` losses, discriminators, and controller math.
  4. Full `hvo6` stack: `BandSplitSpectralDiscriminator48k` (`[0, 3, 6, 12, 18, 24] kHz`),
     `AperiodicityAwareERBSpectralLoss`, `HplV6ProductionLoss`, `FullParameterBudgetController`
     + `GradientAccumulator` + `project_cone` + earned `RhoSchedule`.
  5. Surgical v5 -> v6 warm-start (`warmstart_vocos_v6_from_v5`) + DiLoCo anchor/worker delta
     persistence (`--diloco-anchor`, `diloco_worker_delta.pt`) + Pure Convex SWA (`--swa-start`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------------------------------------
# Benchmark-aligned physiology DIAGNOSTICS (log-only, RT-45 item 7).  Runs in a child process so that importing the
# frozen benchmark scorer (it edits os.environ / sys.path and pulls scipy+soxr) can never touch training, and a
# timeout can never stall it.  The result is only ever written to the refresh log: it must not feed rho, trust,
# early stopping or checkpoint selection (red-team ruling; enforced structurally, see tests).
# ----------------------------------------------------------------------------------------------------------
PHYSIO_DIAG_KEY = "benchmark_physiology_diag"
PHYSIO_DIAG_SCORER = Path(__file__).resolve().parent / "eval_v6_competitor_superloss.py"
PHYSIO_DIAG_ANCHORS = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/human_ref_profiles_v6.json")


def _physio_diag_worker_main() -> None:
    """``python train_v6_vocoder_48k.py --physio-diag-worker '<json>'`` -> one ``PHYSIO_DIAG_JSON {...}`` line."""
    import importlib.util
    import math as _m

    a = json.loads(sys.argv[2])
    out: dict[str, Any] = {"status": "unavailable"}
    try:
        spec = importlib.util.spec_from_file_location("eval_v6_competitor_superloss", a["scorer"])
        sc = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = sc
        spec.loader.exec_module(sc)  # type: ignore[union-attr]
        import numpy as _np
        bank = sc.load_pinned_anchor_bank(Path(a["anchors"]))
        res = [r for r in (sc._analyze_clip_v6_worker(p) for p in a["paths"]) if r is not None]
        if not res:
            raise RuntimeError("no clip could be analysed")
        med = lambda xs: float(_np.median(xs)) if len(xs) else None  # noqa: E731
        # Mirrors the aggregation of sc.evaluate_engine_audio_v6 for exactly the fields the five inputs need.
        prof = sc._aggregate_fric_tract([r["fric_tract"] for r in res])
        tl = [r["t_act"] for r in res if len(r["t_act"]) > 0]
        if tl:
            X = _np.concatenate(tl)
            Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)
            prof["pct_c0_triu"] = [round(float(v), 5) for v in _np.clip(Xs.T @ Xs / max(len(Xs), 1), -1, 1)[_np.triu_indices(12, k=1)]]
        else:
            prof["pct_c0_triu"] = [0.0] * 66
        tp = [r["t_prev"] for r in res if len(r["t_prev"]) > 0]
        tn = [r["t_next"] for r in res if len(r["t_next"]) > 0]
        if tp and tn:
            Xp, Xn = _np.concatenate(tp), _np.concatenate(tn)
            Xps = (Xp - Xp.mean(0, keepdims=True)) / (Xp.std(0, keepdims=True) + 1e-8)
            Xns = (Xn - Xn.mean(0, keepdims=True)) / (Xn.std(0, keepdims=True) + 1e-8)
            prof["pct_c1_flat"] = [round(float(v), 5) for v in _np.clip(Xps.T @ Xns / max(len(Xps), 1), -1, 1).ravel()]
        else:
            prof["pct_c1_flat"] = [0.0] * 144
        lk = [r["lpr_lk"] for r in res if len(r["lpr_lk"]) > 0]
        cr = [r["lpr_cr"] for r in res if len(r["lpr_cr"]) > 0]
        if lk and cr:
            la, ca = _np.concatenate(lk), _np.concatenate(cr)
            prof["lpr_vec"] = [round(float(_np.median(la)), 4), round(float(_np.quantile(la, .75) - _np.quantile(la, .25)), 4),
                               round(float(_np.quantile(la, .90)), 4), round(float(_np.median(ca)), 4)]
        else:
            prof["lpr_vec"] = [0.0] * 4
        for key, rk in (("lpc_phase_var", "lpr_pvar"), ("glottal_asym", "lpr_asym")):
            v = [r[rk] for r in res if len(r[rk]) > 0]
            prof[key] = round(float(_np.median(_np.concatenate(v))), 4) if v else None
        for key in ("cycle_jitter_pct", "cycle_shimmer_db"):
            v = [r[key] for r in res if _m.isfinite(r[key])]
            prof[key] = round(float(_np.median(v)), 4) if v else None
        prof["pct_bandpass_slow_fast"] = sc._pct_bandpass_vec_from_velocities(
            [r["bp_vs"] for r in res if len(r["bp_vs"]) > 0], [r["bp_vf"] for r in res if len(r["bp_vf"]) > 0])
        r20 = [r["onset_r20"] for r in res if len(r["onset_r20"]) > 0]
        pre = [r["onset_pre"] for r in res if len(r["onset_pre"]) > 0]
        mod = [r["mod_gt_12_5hz"] for r in res if _m.isfinite(r["mod_gt_12_5hz"])]
        d = sc.compute_human_distances_v3(prof, bank)
        out = {
            "status": "ok",
            "n_clips": len(res),
            "onset_rise20_ms": med(_np.concatenate(r20)) if r20 else None,
            "onset_pre_echo_db": med(_np.concatenate(pre)) if pre else None,
            "pct_bandpass_dist": d["pct_bandpass_dist"],
            "mod_gt_12_5hz_share": float(_np.clip(_np.median(mod), 0.0, 1.0)) if mod else None,
            "glottal_micro_dist": d["glottal_micro_dist"],
            "anchor_set_sha256": d["anchor_set_sha256"],
        }
    except BaseException as exc:  # noqa: BLE001 - includes SystemExit from the fail-closed anchor loader
        out = {"status": "unavailable", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    print("PHYSIO_DIAG_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--physio-diag-worker":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _physio_diag_worker_main()
    raise SystemExit(0)

# Enable seamless MPS fallback before importing torch kernels on Apple Silicon workers
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.audio_profile import V2_48K
from xsr.hvo5.clock import clock_texture_score_torch, fft_bandpass
from xsr.hvo5.transport import ConsonantTemporalTransportLoss
from xsr.living_voice_loss_v4 import LivingVoiceVocoderLossV4, TriDiscriminatorV4
from xsr.models.vocos import (
    VOCOS_PRESETS,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    SynthesisTrainingResult,
    XsrVocos,
    estimate_vocos_macs_per_sec,
    warmstart_vocos_v6_from_v5,
)
from xsr.models.vocoder_v62 import (
    VOCODER_V62_PRESETS,
    ComplexVocos48kV62,
    build_v62_vocoder,
    estimate_v62_vocoder_macs_per_sec,
    warmstart_complex_vocos_v62_from_v61,
)
from xsr.super_authentic_loss import FrozenWavLMCritic, hinge_disc_loss, hinge_gen_fm_loss

# Clean v6 hvo6 imports (Lanes 1 & 2) — imported at module level with explicit diagnostic on missing merge
try:
    from xsr.hvo6 import (
        NOMINAL_FAMILY_SHARES,
        SENTINEL_PARTITION_V6,
        AntiGoodhartSentinelAuditor,
        AperiodicityAwareERBSpectralLoss,
        BandSplitSpectralDiscriminator48k,
        CoreOnlyAdamWController,
        FullParameterBudgetController,
        HplV6ProductionLoss,
        Hvo6WaveformFamilySuite,
        assert_train_eval_disjoint,
        compute_sentinel_active_correlations,
        compute_signed_overshoot,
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
    from xsr.hvo6.production_loss import (
        closure_floor_diag,
        canonical_sha256,
        effective_audit_partition,
        effective_loss_partition,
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
    FullParameterBudgetController = None  # type: ignore[assignment,misc]
    HplV6ProductionLoss = None  # type: ignore[assignment,misc]
    project_cone = None  # type: ignore[assignment,misc]
    GradientAccumulator = None  # type: ignore[assignment,misc]
    RhoSchedule = None  # type: ignore[assignment,misc]
    all_generator_grads = None  # type: ignore[assignment,misc]


ARCH_TO_PRESET = {
    "v5": "NSF_VOCOS_48K_V5",
    "v6": "NSF_VOCOS_48K_V6",
    "v6_1": "NSF_VOCOS_48K_V6_1",
    "v6_2_complex": "NSF_VOCOS_48K_V6_2_COMPLEX",
    "v6_2_pqmf": "PQMF4_48K_V6_2",
}


class JennyVocoderDatasetV6(Dataset):
    """Centered-grid 48 kHz Jenny crops with long-crop horizon and strict panel-UID exclusion."""

    def __init__(
        self,
        manifest_path: str,
        cache_dir: Path,
        wh: dict,
        crop_frames: int = 128,
        hop: int = 480,
        win: int = 1920,
        istft_hop: int | None = None,
        preload_ram: bool = True,
        exclude_uids: set[str] | None = None,
        allowed_uids: set[str] | None = None,
        gta_mel_dir: Path | None = None,
        gta_prob: float = 0.5,
    ):
        self.cache_dir = cache_dir
        self.gta_mel_dir = gta_mel_dir
        self.gta_prob = float(gta_prob)
        self.wh_lf0_mean = float(wh["log_f0_mean"])
        self.wh_lf0_std = max(float(wh["log_f0_std"]), 0.05)
        self.wh_le_mean = float(wh["log_e_mean"])
        self.wh_le_std = max(float(wh["log_e_std"]), 0.25)
        self.rows: list[dict[str, Any]] = []
        excl = exclude_uids or set()
        n_excl = 0
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in excl or (allowed_uids is not None and r["uid"] not in allowed_uids):
                    n_excl += 1
                    continue
                if r["n_frames"] >= crop_frames + 4:
                    self.rows.append(r)
        self.crop_frames = crop_frames
        self.hop = hop
        self.win = win
        self.istft_hop = int(istft_hop) if istft_hop is not None else hop
        pad_l = (self.win - self.istft_hop) // 2
        self.wav_offset = max(0, V2_48K.analysis_window // 2 - (pad_l + self.hop // 2))
        self.feat_cache: list[dict[str, np.ndarray]] | None = None
        if preload_ram:
            t0 = time.time()
            self.feat_cache = []
            for r in self.rows:
                fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
                with np.load(fp) as z:
                    lf0_z = ((z["log_f0_hz"].astype(np.float32) - self.wh_lf0_mean) / self.wh_lf0_std).astype(np.float16)
                    le_z = ((z["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std).astype(np.float16)
                    self.feat_cache.append({
                        "mel": z["mel"].astype(np.float16),
                        "f0_hz": z["f0_hz"].astype(np.float32),
                        "log_f0_z": lf0_z,
                        "vuv": z["vuv"].astype(np.float16),
                        "log_e_z": le_z,
                        "ap_4band": z["ap_4band"].astype(np.float16),
                    })
            print(
                f"[Stage1-v6] Preloaded {len(self.feat_cache)} Jenny .npz features "
                f"(crop={crop_frames}, excluded={n_excl}) in {time.time() - t0:.1f}s",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.rows[idx]
        wp = str(self.cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
        if self.feat_cache is not None:
            z = self.feat_cache[idx]
            mel = z["mel"].astype(np.float32)
            f0_hz = z["f0_hz"]
            log_f0_z = z["log_f0_z"].astype(np.float32)
            vuv = z["vuv"].astype(np.float32)
            log_e_z = z["log_e_z"].astype(np.float32)
            ap_4band = z["ap_4band"].astype(np.float32)
        else:
            fp = str(self.cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
            with np.load(fp) as z:
                mel = z["mel"].astype(np.float32)
                f0_hz = z["f0_hz"].astype(np.float32)
                log_f0_z = (z["log_f0_hz"].astype(np.float32) - self.wh_lf0_mean) / self.wh_lf0_std
                vuv = z["vuv"].astype(np.float32)
                log_e_z = (z["log_e_raw"].astype(np.float32) - self.wh_le_mean) / self.wh_le_std
                ap_4band = z["ap_4band"].astype(np.float32)

        T = mel.shape[0]
        used_gta = False
        if self.gta_mel_dir is not None and self.gta_prob > 0.0 and random.random() < self.gta_prob:
            gp = self.gta_mel_dir / f"{r['uid']}.npy"
            if gp.is_file():
                gmel = np.load(str(gp)).astype(np.float32)
                if gmel.shape[0] >= T:
                    mel = gmel[:T]
                    used_gta = True
                elif gmel.shape[0] > 0:
                    mel = np.concatenate([gmel, np.repeat(gmel[-1:, :], T - gmel.shape[0], axis=0)], axis=0)
                    used_gta = True
        cf = self.crop_frames
        f0_start = random.randint(0, max(0, T - cf))
        f0_end = f0_start + cf
        # Exact 0-sample center alignment between V2_48K analysis (center = 960 + k*480)
        # and synthesis output (center = pad_l + hop//2 + k*480; length = cf*hop + win - istft_hop).
        s0 = f0_start * self.hop + self.wav_offset
        n_samp = cf * self.hop + self.win - self.istft_hop
        wav, _ = sf.read(wp, start=s0, frames=n_samp, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) < n_samp:
            wav = np.pad(wav, (0, n_samp - len(wav)))

        pros = np.stack([log_f0_z[f0_start:f0_end], vuv[f0_start:f0_end], log_e_z[f0_start:f0_end]], axis=-1)
        return {
            "wav": torch.from_numpy(wav[:n_samp].copy()),
            "mel": torch.from_numpy(mel[f0_start:f0_end].copy()),
            "pros": torch.from_numpy(pros.copy()),
            "ap": torch.from_numpy(ap_4band[f0_start:f0_end].copy()),
            "f0_hz": torch.from_numpy(f0_hz[f0_start:f0_end].copy()),
            "vuv": torch.from_numpy(vuv[f0_start:f0_end].copy()),
            "is_gta": torch.tensor(used_gta, dtype=torch.bool),
        }


def _ridge_12khz_db(wav: np.ndarray, sr: int = 48_000, n_fft: int = 2048, hop: int = 480) -> float:
    """Measure narrowband 11.5-12.5 kHz spectral ridge excess (dB) above smooth 9.5-11 & 13-14.5 kHz shoulders."""
    if len(wav) < n_fft * 2:
        return float("nan")
    w = np.hanning(n_fft).astype(np.float64)
    n_frames = 1 + (len(wav) - n_fft) // hop
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + n_fft].astype(np.float64) * w
        spec = np.fft.rfft(seg)
        acc += spec.real * spec.real + spec.imag * spec.imag
    acc /= max(1, n_frames)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ridge_m = (freqs >= 11_500.0) & (freqs <= 12_500.0)
    sh_lo = (freqs >= 9_500.0) & (freqs < 11_000.0)
    sh_hi = (freqs > 13_000.0) & (freqs <= 14_500.0)
    p_ridge = float(np.mean(acc[ridge_m])) + 1e-18
    p_sh = 0.5 * (float(np.mean(acc[sh_lo])) + float(np.mean(acc[sh_hi]))) + 1e-18
    return float(10.0 * math.log10(p_ridge / p_sh))


def _pca8_tile_capture(wav: np.ndarray, sr: int, f_lo: float, f_hi: float, tile_len: int = 480) -> float:
    n = len(wav)
    if n < tile_len * 16:
        return float("nan")
    X = np.fft.rfft(wav.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    X[(freqs < f_lo) | (freqs > f_hi)] = 0.0
    bp = np.fft.irfft(X, n=n)
    m = (n // tile_len) * tile_len
    tiles = bp[:m].reshape(-1, tile_len)
    rms = np.sqrt(np.mean(tiles * tiles, axis=1) + 1e-18)
    act = tiles[rms >= np.percentile(rms, 60.0)]
    if act.shape[0] < 16:
        return float("nan")
    act = act - act.mean(axis=0, keepdims=True)
    s = np.linalg.svd(act, full_matrices=False, compute_uv=False)
    ev = s * s
    tot = float(ev.sum())
    return float(100.0 * ev[:8].sum() / tot) if tot > 1e-18 else float("nan")


def _extract_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    # RT-2 fix: always prefer vocoder-specific sub-dicts before generic acoustic `swa`/`ema`/`model`
    # so combined archives like `v5_0_0_champion_archive.pt` (which contain both `ema` acoustic
    # and `vocoder_ema` vocoder) never silently load acoustic weights into the vocoder.
    for key in ("vocoder_swa", "vocoder_ema", "vocoder", "vocos", "swa", "ema", "model"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    return ckpt


def save_diloco_delta(
    out_path: Path,
    worker_sd: dict[str, torch.Tensor],
    anchor_sd: dict[str, torch.Tensor],
    *,
    worker_id: str,
    step: int,
    arch: str,
    preset: str,
) -> Path:
    """Save DiLoCo worker pseudo-gradient delta `theta_worker - theta_anchor` with provenance."""
    delta: dict[str, torch.Tensor] = {}
    l2_sq = 0.0
    for k, w in worker_sd.items():
        if k in anchor_sd and anchor_sd[k].shape == w.shape and w.is_floating_point():
            d = (w.detach().cpu().float() - anchor_sd[k].detach().cpu().float()).contiguous()
            delta[k] = d
            l2_sq += float(d.square().sum().item())
    payload = {
        "schema": "xsr.diloco_delta/v6",
        "worker_id": worker_id,
        "step": int(step),
        "arch": arch,
        "preset": preset,
        "delta_l2": math.sqrt(max(l2_sq, 0.0)),
        "delta": delta,
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


@torch.no_grad()
def dump_dev_copy_synth_v6(
    voc: XsrVocos,
    dev_manifest: str,
    cache_dir: Path,
    wh: dict,
    out_dir: Path,
    device: torch.device,
    max_utts: int = 16,
) -> dict[str, float]:
    """Forensic L1 copy-synth check: L1, clock S, 8-PC capture, 2 ms W1, 12 kHz ridge, & v6 source controls."""
    was_training = voc.training
    voc.eval()
    lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
    le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in Path(dev_manifest).read_text(encoding="utf-8").splitlines() if ln.strip()][:max_utts]

    transport = ConsonantTemporalTransportLoss(sr=48_000).to(device)
    m_errs, w1_ms_list, ridge_list = [], [], []
    cs48, cs812, p48, p812 = [], [], [], []
    jit_list, shim_list, hf_list = [], [], []

    for r in rows:
        fp = str(cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
        wp = str(cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
        with np.load(fp) as z:
            mel = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
            f0_hz = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
            vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
            lf0_z = (z["log_f0_hz"].astype(np.float32) - lf0_m) / lf0_s
            le_z = (z["log_e_raw"].astype(np.float32) - le_m) / le_s
            pros = torch.from_numpy(np.stack([lf0_z, z["vuv"].astype(np.float32), le_z], axis=-1)).unsqueeze(0).to(device)
            ap = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)

        res: SynthesisTrainingResult = voc(
            mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv,
            seed=0x5853_5236, return_result=True, route_id="dev_l1",
        )
        if res.source_aux is not None:
            if "sigma_jit" in res.source_aux:
                jit_list.append(float(res.source_aux["sigma_jit"].mean().item()))
            if "sigma_shim" in res.source_aux:
                shim_list.append(float(res.source_aux["sigma_shim"].mean().item()))
            if "hf_gate_depth" in res.source_aux:
                hf_list.append(float(res.source_aux["hf_gate_depth"].mean().item()))

        wav = np.clip(res.waveform[0].float().cpu().numpy(), -0.99, 0.99)
        sf.write(str(out_dir / f"{r['uid']}.wav"), wav, 48_000, subtype="PCM_16")
        gt, _ = sf.read(wp, dtype="float32")
        wav_off = voc.cfg.gt_wav_offset
        if wav_off > 0 and len(gt) > wav_off:
            gt = gt[wav_off:]
        m_len = min(len(gt), len(wav))
        m_errs.append(float(np.mean(np.abs(gt[:m_len] - wav[:m_len]))))
        r12 = _ridge_12khz_db(wav[:m_len], 48_000)
        if math.isfinite(r12):
            ridge_list.append(r12)

        gt_t = torch.from_numpy(gt[:m_len]).unsqueeze(0).to(device)
        pr_t = torch.from_numpy(wav[:m_len]).unsqueeze(0).to(device)
        _, tr_logs = transport(pr_t, gt_t)
        w1_ms_list.append(0.5 * (float(tr_logs["w1_ms_4_8k"].item()) + float(tr_logs["w1_ms_8_12k"].item())))
        cs48.append(float(clock_texture_score_torch(fft_bandpass(pr_t, 48_000, 4000.0, 8000.0), hop=480).item()))
        cs812.append(float(clock_texture_score_torch(fft_bandpass(pr_t, 48_000, 8000.0, 12000.0), hop=480).item()))
        c48 = _pca8_tile_capture(wav[:m_len], 48_000, 4000.0, 8000.0)
        c812 = _pca8_tile_capture(wav[:m_len], 48_000, 8000.0, 12000.0)
        if math.isfinite(c48):
            p48.append(c48)
        if math.isfinite(c812):
            p812.append(c812)

    if was_training:
        voc.train()

    metrics = {
        "dev_wav_l1": round(float(np.mean(m_errs)), 5),
        "dev_clock_s_4_8k": round(float(np.median(cs48)), 5),
        "dev_clock_s_8_12k": round(float(np.median(cs812)), 5),
        "dev_pca8_4_8k": round(float(np.median(p48)), 2) if p48 else float("nan"),
        "dev_pca8_8_12k": round(float(np.median(p812)), 2) if p812 else float("nan"),
        "dev_w1_2ms": round(float(np.median(w1_ms_list)), 3),
        "dev_ridge_12khz_db": round(float(np.median(ridge_list)), 3) if ridge_list else float("nan"),
        "dev_sigma_jit": round(float(np.mean(jit_list)), 5) if jit_list else float("nan"),
        "dev_sigma_shim": round(float(np.mean(shim_list)), 5) if shim_list else float("nan"),
        "dev_hf_gate_depth": round(float(np.mean(hf_list)), 5) if hf_list else float("nan"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _build_band_split_disc(sr: int) -> nn.Module:
    if BandSplitSpectralDiscriminator48k is not None:
        return BandSplitSpectralDiscriminator48k(sr=sr)
    return TriDiscriminatorV4(sr=sr)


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


def _select_device(requested: str = "auto") -> tuple[torch.device, torch.dtype]:
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda"), torch.bfloat16
    if requested == "mps" or (requested == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def run_physiology_diagnostics(
    wav_paths: list[Path], *, max_clips: int, timeout_s: float,
    scorer: Path | None = None, anchors: Path | None = None,
) -> dict[str, Any]:
    """The five release-benchmark physiology inputs on generated clips.  NEVER raises, never blocks past the
    timeout; any problem becomes ``{"status": "unavailable", "reason": ...}``.  Return value is log-only."""
    import subprocess
    scorer = PHYSIO_DIAG_SCORER if scorer is None else scorer
    anchors = PHYSIO_DIAG_ANCHORS if anchors is None else anchors
    t0 = time.time()
    try:
        if max_clips <= 0:
            return {"status": "unavailable", "reason": "disabled (max_clips<=0)", "diagnostic_only": True}
        if not Path(scorer).is_file():
            return {"status": "unavailable", "reason": f"scorer missing: {scorer}", "diagnostic_only": True}
        if not Path(anchors).is_file():
            return {"status": "unavailable", "reason": f"anchor bank missing: {anchors}", "diagnostic_only": True}
        paths = [str(p) for p in sorted(wav_paths)[:max_clips]]
        if not paths:
            return {"status": "unavailable", "reason": "no clips", "diagnostic_only": True}
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        cp = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--physio-diag-worker",
             json.dumps({"scorer": str(scorer), "anchors": str(anchors), "paths": paths})],
            capture_output=True, text=True, timeout=float(timeout_s), env=env, preexec_fn=lambda: os.nice(10),
        )
        line = next((ln for ln in cp.stdout.splitlines() if ln.startswith("PHYSIO_DIAG_JSON ")), None)
        if line is None:
            tail = (cp.stderr or cp.stdout or "").strip().splitlines()[-1:] or [""]
            return {"status": "unavailable", "reason": f"worker rc={cp.returncode}: {tail[0][:200]}", "diagnostic_only": True}
        out = json.loads(line[len("PHYSIO_DIAG_JSON "):])
    except subprocess.TimeoutExpired:
        out = {"status": "unavailable", "reason": f"timeout after {timeout_s}s"}
    except BaseException as exc:  # noqa: BLE001 - diagnostics must never take training down
        out = {"status": "unavailable", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
    out["diagnostic_only"] = True
    out["wall_s"] = round(time.time() - t0, 2)
    return out


class W1Gate:
    """Dev-W1 (2 ms envelope transport, ms) leg of the rho gate.

    ``relative`` (default): passes unless the value regressed beyond ``rel_tol``/``abs_tol`` of the run's own first
    finite refresh (same spirit as ``anchor_ok``).  ``absolute``: the legacy ``value <= abs_threshold`` test."""

    MODES = ("relative", "absolute")

    def __init__(self, mode: str = "relative", rel_tol: float = 0.05, abs_tol: float = 0.25, abs_threshold: float = 6.0):
        if mode not in self.MODES:
            raise ValueError(f"w1 gate mode must be one of {self.MODES}")
        self.mode, self.rel_tol, self.abs_tol, self.abs_threshold = mode, float(rel_tol), float(abs_tol), float(abs_threshold)
        self.baseline: float | None = None
        self.baseline_step: int | None = None

    def check(self, value: float, step: int) -> bool:
        finite = math.isfinite(value)
        if self.baseline is None and finite:
            self.baseline, self.baseline_step = float(value), int(step)
        if self.mode == "absolute":
            return finite and value <= self.abs_threshold
        return finite and (self.baseline is None or value <= self.baseline * (1.0 + self.rel_tol) + self.abs_tol)

    def describe(self) -> dict[str, Any]:
        return {"mode": self.mode, "rel_tol": self.rel_tol, "abs_tol": self.abs_tol, "abs_threshold": self.abs_threshold,
                "baseline_dev_w1_2ms": self.baseline, "baseline_step": self.baseline_step}

    def state_dict(self) -> dict[str, Any]:
        return self.describe()

    def load_state_dict(self, st: dict[str, Any]) -> None:
        """Restore the baseline only (the mode/tolerances come from this run's CLI and are logged as such)."""
        b = st.get("baseline_dev_w1_2ms")
        self.baseline = None if b is None else float(b)
        self.baseline_step = st.get("baseline_step")


# RT-50: the transfer leg of the rho gate.  eps_f = AUDIT_EPS_K * SE_f from a bootstrap over the audit clips at the
# baseline refresh; fixed in advance, deliberately not CLI-tunable.
AUDIT_EPS_K = 2.0
AUDIT_BOOTSTRAP_N = 200
AUDIT_BOOTSTRAP_SEED = 20260610
TRANSFER_AGGREGATES = ("min", "trust_only")


def refresh_decision(*, rho_sched: Any, w1_gate: W1Gate, step: int, dev_w1_2ms: float, anchor_ok: bool,
                     t_agg: float | None, audits_present: bool, transfer_aggregate: str = "min",
                     defined_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """The rho gate of one refresh.  Deliberately takes NO diagnostics argument (RT-45 item 7).

    ``t_agg`` = min over families with a DEFINED transfer ratio, or None when no family is defined: then the schedule
    HOLDS (``evaluate`` is not called, rho neither rises nor halves).  ``transfer_aggregate``: "min" (default, the
    specified rule: T >= transfer_min on every defined family) or "trust_only" (information option: the transfer leg
    does not gate rho; a family's own T < 0.3 still decays only that family's trust through the auditor)."""
    if transfer_aggregate not in TRANSFER_AGGREGATES:
        raise ValueError(f"transfer_aggregate must be one of {TRANSFER_AGGREGATES}")
    rho_before = float(rho_sched.rho)
    w1_ok = w1_gate.check(float(dev_w1_2ms), step)
    t_for_rho = t_agg
    if transfer_aggregate == "trust_only" and t_agg is not None:
        t_for_rho = float(rho_sched.transfer_min)         # leg disabled: passes exactly at the threshold
    if audits_present and t_for_rho is not None:
        # RhoSchedule.evaluate keeps its legacy argument name; the Wasserstein test is passed through it.
        rho_sched.evaluate(wer_ok=w1_ok, anchor_ok=anchor_ok, transfer_ratio=t_for_rho)
    return {"transfer_aggregate": transfer_aggregate, "transfer_defined": t_agg is not None,
            "defined_families": defined_summary, **{"w1_2ms_gate_ok": bool(w1_ok), "w1_gate": w1_gate.describe(), "dev_w1_2ms": float(dev_w1_2ms),
            "anchor_ok": bool(anchor_ok), "transfer_ratio": t_agg, "transfer_min": float(rho_sched.transfer_min),
            "rho_floor": float(rho_sched.floor), "rho_before": rho_before, "rho_after": float(rho_sched.rho),
            "evaluated": bool(audits_present and t_for_rho is not None)}}


def _num(x: Any, nd: int = 6) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _fam_ctrl_record(diag: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """Per-family ``{norm, c, h_norm, h_share}`` from ``ControllerStep.diagnostics['families']`` (no controller change)."""
    fams = diag.get("families") or {}
    tot = sum(float(v.get("h_norm", 0.0)) for v in fams.values()) or 0.0
    return {
        f: {"norm": _num(v.get("norm")), "c": _num(v.get("c")), "h_norm": _num(v.get("h_norm")),
            "h_share": _num(float(v.get("h_norm", 0.0)) / tot) if tot > 0 else 0.0}
        for f, v in fams.items()
    }


def _closure_floor_summary(gen: list[dict[str, float]], ref: list[dict[str, float]]) -> dict[str, Any]:
    """Log-only (RT-46): detected-closure floor level (dB rel. clip RMS, median over clips) and onset counts."""
    def side(rows):
        fl = [r["floor_db_rel_rms"] for r in rows if math.isfinite(r["floor_db_rel_rms"])]
        return {"floor_db_rel_rms_median": _num(np.median(fl), 3) if fl else None,
                "n_onsets_total": int(sum(r["n_onsets"] for r in rows)), "n_clips_with_closure": len(fl), "n_clips": len(rows)}
    g, r = side(gen), side(ref)
    dfl = (None if g["floor_db_rel_rms_median"] is None or r["floor_db_rel_rms_median"] is None
           else round(g["floor_db_rel_rms_median"] - r["floor_db_rel_rms_median"], 3))
    return {"generated": g, "reference": r, "floor_diff_db": dfl, "n_onsets_diff": g["n_onsets_total"] - r["n_onsets_total"],
            "diagnostic_only": True}


def _write_refresh_log(path: Path, rec: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arch", default="v6", choices=["v5", "v6", "v6_1", "v6_2_complex", "v6_2_pqmf"], help="Vocoder architecture track")
    ap.add_argument("--preset", default="", help="Optional explicit Vocos/v6.2 vocoder preset override")
    ap.add_argument("--gta-mel-dir", default="", help="Optional dir of <uid>.npy teacher-forced Kestrel GTA mels for GT+GTA mixed training")
    ap.add_argument("--gta-prob", type=float, default=0.5, help="Probability of sampling GTA mel instead of GT mel per crop (when --gta-mel-dir is set)")
    ap.add_argument("--pqmf-subband-weight", type=float, default=2.0, help="Auxiliary PQMF subband L1+STFT loss weight for v6_2_pqmf")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--long-crop-frames", type=int, default=384)
    ap.add_argument("--long-crop-frac", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--disc-start", type=int, default=500)
    ap.add_argument("--wavlm-start", type=int, default=1_000)
    ap.add_argument("--wavlm-weight", type=float, default=4.0,
                    help="Weight on FrozenWavLMCritic feature-matching loss (default 4.0)")
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--two-draw-every", type=int, default=4, help="Run isolated two-draw diversity every N steps (0=off)")
    ap.add_argument("--rho0", type=float, default=0.05, help="Initial earned auxiliary budget rho(0)")
    ap.add_argument("--rho-levels", default="0.0,0.05,0.10,0.15", help="Earned RhoSchedule ladder")
    ap.add_argument("--transfer-min", type=float, default=0.50, help="RhoSchedule: minimum sentinel transfer ratio T to step rho up")
    ap.add_argument("--rho-floor", type=float, default=0.02, help="RhoSchedule: floor of the halving rule")
    ap.add_argument("--rho-gate-mode", default="relative", choices=list(W1Gate.MODES),
                    help="dev-W1 leg of the rho gate: 'relative' = no regression beyond tolerance vs this run's own first "
                         "refresh (default, changed from the legacy absolute test); 'absolute' = dev_w1_2ms <= --rho-gate-abs-threshold")
    ap.add_argument("--rho-gate-rel-tol", type=float, default=0.05, help="relative mode: allowed relative regression vs baseline")
    ap.add_argument("--rho-gate-abs-tol", type=float, default=0.25, help="relative mode: additional allowed regression (ms)")
    ap.add_argument("--rho-gate-abs-threshold", type=float, default=6.0, help="absolute mode: dev_w1_2ms threshold (ms)")
    ap.add_argument("--w-pct", type=float, default=0.0,
                    help="F5/pct weight (default 0 = pct stays a sentinel). >0 moves F5/pct to active in the effective "
                         "partition (hash changes); refused if F5 would be left without a sentinel term")
    ap.add_argument("--closure-floor-weight", type=float, default=None,
                    help="RT-46 F3/closure_floor weight inside F3. Default None = tied to the F3/onset_slope weight (0.35), "
                         "i.e. on whenever onset_slope is on; 0 disables the term")
    ap.add_argument("--closure-floor-margin-db", type=float, default=3.0,
                    help="generated closure level may exceed the reference's by this many dB before the guard acts")
    ap.add_argument("--audit-clips", type=int, default=24, help="controller_dev clips used by the sentinel audit (<=119)")
    ap.add_argument("--audit-eps-mode", default="noise", choices=["noise", "scalar"],
                    help="noise (default): per-family eps_f = 2*SE_f from a bootstrap at the baseline refresh (RT-50); "
                         "scalar: legacy eps=1e-6 for every family")
    ap.add_argument("--transfer-aggregate", default="min", choices=list(TRANSFER_AGGREGATES),
                    help="min (default, specified rule): rho needs T >= transfer-min on every defined family; trust_only: "
                         "the transfer leg does not gate rho (information option)")
    ap.add_argument("--no-physio-diag", action="store_true", help="disable the log-only benchmark physiology diagnostics at refresh")
    ap.add_argument("--physio-diag-max-clips", type=int, default=6, help="cap on dev clips for the diagnostics (0 = off)")
    ap.add_argument("--physio-diag-timeout-s", type=float, default=600.0)
    ap.add_argument("--eval-every", type=int, default=1_500)
    ap.add_argument("--save-every", type=int, default=1_500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmstart-v5", default="", help="Warm-start Track B v6 cleanly from NSF_VOCOS_48K_V5 checkpoint")
    ap.add_argument("--warmstart-v61", default="", help="Warm-start Arm A (ComplexVocos48kV62) 100 Hz trunk from v6.1 vocoder checkpoint")
    ap.add_argument("--mel-weight", type=float, default=10.0, help="Weight on MultiScaleMelLoss in l_core (default 10.0)")
    ap.add_argument("--mpd-weight", type=float, default=0.5, help="Relative weight on disc_tri (MPD+MRD+HF) vs disc_bs (default 0.5)")
    ap.add_argument("--grad-clip", type=float, default=2.0, help="Generator gradient clip max_norm (default 2.0)")
    ap.add_argument("--diloco-anchor", default="", help="DiLoCo round anchor checkpoint (initializes weights & saves delta)")
    ap.add_argument("--worker-id", default="worker0", help="DiLoCo worker identifier")
    ap.add_argument("--init-disc", default="", help="Optional warm-start discriminator checkpoint")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.5)
    ap.add_argument("--warmup-new-steps", type=int, default=500)
    ap.add_argument("--swa-start", type=int, default=0, help="Step to begin Pure Convex SWA averaging (0=off)")
    ap.add_argument("--swa-every", type=int, default=250)
    ap.add_argument("--exclude-uids", default="")
    ap.add_argument("--splits-json", default="", help="Verified splits_v6.json (required fail-closed unless --allow-unsplit-smoke)")
    ap.add_argument("--splits-sha256", default="", help="Optional pinned manifest_sha256 for --splits-json")
    ap.add_argument("--refbank-v6", default="", help="Frozen ReferenceBankV6 (.npz or prefix) for signed z-offsets, r_f, & frozen coupling scale")
    ap.add_argument("--core-only-adamw", action="store_true", help="Use CoreOnlyAdamWController (Adam moments see core gradients only)")
    ap.add_argument("--min-phase-prior", type=float, default=0.0,
                    help="v6.1: Fant cepstral minimum-phase vocal-tract prior weight on (m_re, m_im) (0=off; training-only)")
    ap.add_argument("--env2ms-weight", type=float, default=0.0,
                    help="v6.1: paired 2 ms pre-emphasized log-RMS envelope L1 + attack-slope weight in l_core (0=off)")
    ap.add_argument("--sub-sym-weight", type=float, default=0.0,
                    help="v6.2: voiced+global sub-hop symmetry weight for source_true_v5 stft_sub_hops==2 (kills 100 Hz ripple)")
    ap.add_argument("--sub-smooth-weight", type=float, default=0.0,
                    help="v6.2: voiced-only 2nd-diff temporal smoothness on (m_re, m_im, log g_erb) for stft_sub_hops==2")
    ap.add_argument("--gt-complex-weight", type=float, default=0.0,
                    help="v6.2: additional voiced_compressed_complex_stft_loss weight strictly on non-GTA (~is_gta) samples "
                         "(restores <5 kHz harmonic phase coherence on stft_sub_hops>1 runs while keeping MR-STFT for GTA)")
    ap.add_argument("--sub40hz-weight", type=float, default=0.0,
                    help="v6.2: excess sub-50 Hz rFFT log-power guard vs GT (eliminates short-window sub-40 Hz rumble)")
    ap.add_argument("--controller-gram", action="store_true",
                    help="Opt-in Gram-matrix FullParameterBudgetController.combine (no parameter-sized FP64 / host transfers; "
                         "falls back to the reference path, counted, on any doubt). Default OFF = reference path.")
    ap.add_argument("--controller-gram-precision", default="auto", choices=["auto", "fp64", "fp32"],
                    help="Gram accumulation: auto = fp64 on CPU/CUDA, float32 (chunked) on MPS")
    ap.add_argument(
        "--controller-refresh-every",
        type=int,
        default=1,
        help="Refresh full per-family EMA grad norms every K steps; in between use 1 preweighted aux backward + exact protected cone (K=10 gives ~2.5-3x speedup)",
    )
    ap.add_argument("--allow-unsplit-smoke", action="store_true", help="Allow running without --splits-json ONLY for synthetic unit smoke tests")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=20260601)
    ap.add_argument("--no-preload", action="store_true")
    args = ap.parse_args()

    if args.w_pct < 0.0:
        raise ValueError("--w-pct must be >= 0")
    if not HAS_HVO6:
        raise ImportError(
            f"xsr.hvo6 package is required to run train_v6_vocoder_48k.py (merge Lanes 1 & 2 first): {_HVO6_IMPORT_ERR}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device, amp_dtype = _select_device(args.device)

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    excl_uids: set[str] = set()
    if args.exclude_uids:
        if not os.path.isfile(args.exclude_uids):
            raise FileNotFoundError(f"RT-20 fail-closed: --exclude-uids not found: {args.exclude_uids}")
        excl_uids = {ln.strip() for ln in Path(args.exclude_uids).read_text(encoding="utf-8").splitlines() if ln.strip()}

    splits_payload: dict[str, Any] | None = None
    allowed_uids: set[str] | None = None
    if args.splits_json:
        splits_payload = load_and_verify_splits(args.splits_json, expected_sha256=args.splits_sha256 or None)
        allowed_uids = set(splits_payload["splits"]["train"]) - excl_uids
        print(
            f"[Stage1-v6] Verified splits_v6.json sha256={splits_payload['manifest_sha256'][:16]}... "
            f"(train_allowed={len(allowed_uids)}, controller_dev={len(splits_payload['splits']['controller_dev'])}, "
            f"model_select={len(splits_payload['splits']['model_select'])}, locked_test={len(splits_payload['splits']['locked_test'])})",
            flush=True,
        )
    elif not args.allow_unsplit_smoke:
        raise ValueError(
            "RT-12 fail-closed: --splits-json splits_v6.json is required for training "
            "(pass --allow-unsplit-smoke ONLY for synthetic unit smoke tests)."
        )

    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    preset_name = args.preset or ARCH_TO_PRESET[args.arch]
    if preset_name in VOCODER_V62_PRESETS:
        cfg, voc = build_v62_vocoder(preset_name)
        voc = voc.to(device)
        macs = estimate_v62_vocoder_macs_per_sec(cfg)
    else:
        cfg = VOCOS_PRESETS[preset_name]
        voc = XsrVocos(cfg).to(device)
        macs = estimate_vocos_macs_per_sec(cfg)
    print(
        f"[Stage1-v6] Arch={args.arch} preset={preset_name} | params={voc.num_params():,} | "
        f"MACs/s={macs['total_macs_m']:.1f}M (INT8={macs['int8_trunk_macs_m']:.1f}M, "
        f"FP32={macs['fp32_head_exc_macs_m']:.1f}M, exc={macs['exc_macs_m']:.1f}M)",
        flush=True,
    )
    if cfg.effective_stft_sub_hops > 1 and float(args.gt_complex_weight) <= 0.0:
        print(
            "[Stage1-v6] WARNING: stft_sub_hops > 1 replaces voiced_compressed_complex_stft_loss with "
            "phase-invariant MR-STFT and --gt-complex-weight is 0.0 (pass --gt-complex-weight > 0 for "
            "GT-sample phase supervision).",
            flush=True,
        )

    anchor_sd: dict[str, torch.Tensor] | None = None
    use_diff_lr = False
    if args.diloco_anchor and not args.resume:
        if not os.path.exists(args.diloco_anchor):
            raise FileNotFoundError(f"--diloco-anchor not found (fail-closed): {args.diloco_anchor}")
        ack = torch.load(args.diloco_anchor, map_location="cpu", weights_only=False)
        asd = _extract_state_dict(ack)
        miss, unexp = voc.load_state_dict(asd, strict=False)
        matched = len(voc.state_dict()) - len(miss)
        if matched < int(0.90 * len(voc.state_dict())):
            raise RuntimeError(
                f"DiLoCo vocoder anchor coverage too low ({matched}/{len(voc.state_dict())}); "
                f"check sub-dict keys in {args.diloco_anchor}"
            )
        anchor_sd = {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()}
        print(f"[Stage1-v6] Loaded DiLoCo anchor {args.diloco_anchor} (matched={matched}/{len(voc.state_dict())}, missing={len(miss)}, unexp={len(unexp)})", flush=True)
    elif args.warmstart_v61 and isinstance(voc, ComplexVocos48kV62) and not args.resume:
        if not os.path.exists(args.warmstart_v61):
            raise FileNotFoundError(f"--warmstart-v61 not found (fail-closed): {args.warmstart_v61}")
        wck = torch.load(args.warmstart_v61, map_location="cpu", weights_only=False)
        wsd = wck.get("vocoder_ema") or _extract_state_dict(wck)
        ws_stats = warmstart_complex_vocos_v62_from_v61(voc, wsd)
        if ws_stats["exact"] < 40:
            raise RuntimeError(f"Arm A warmstart from {args.warmstart_v61} copied too few tensors: {ws_stats}")
        print(f"[Stage1-v6] Warm-started Arm A 100 Hz trunk from {args.warmstart_v61}: {ws_stats}", flush=True)
        use_diff_lr = True
    elif args.warmstart_v5 and not args.resume:
        if not os.path.exists(args.warmstart_v5):
            raise FileNotFoundError(f"--warmstart-v5 not found (fail-closed): {args.warmstart_v5}")
        wck = torch.load(args.warmstart_v5, map_location="cpu", weights_only=False)
        wsd = _extract_state_dict(wck)
        if cfg.source_true_v6 or cfg.effective_stft_sub_hops > 1:
            ws_stats = warmstart_vocos_v6_from_v5(voc, wsd)
            covered = int(ws_stats.get("exact", 0)) + int(ws_stats.get("partial", 0))
            if len(wsd) == 0 or covered < int(0.90 * len(wsd)):
                raise RuntimeError(
                    f"RT-2 fail-closed: v5->v6 vocoder warmstart covered only {covered}/{len(wsd)} "
                    f"source tensors from {args.warmstart_v5}: {ws_stats}"
                )
            print(f"[Stage1-v6] Surgical v5->v6 warmstart from {args.warmstart_v5} ({covered}/{len(wsd)} tensors): {ws_stats}", flush=True)
            use_diff_lr = True
        else:
            miss, unexp = voc.load_state_dict(wsd, strict=False)
            matched = len(voc.state_dict()) - len(miss)
            if len(wsd) == 0 or matched < int(0.90 * len(wsd)):
                raise RuntimeError(
                    f"RT-2 fail-closed: v5 vocoder init matched only {matched}/{len(wsd)} tensors "
                    f"from {args.warmstart_v5} (missing={len(miss)}, unexp={len(unexp)})"
                )
            print(f"[Stage1-v6] Loaded v5 init from {args.warmstart_v5} (matched={matched}/{len(wsd)}, missing={len(miss)}, unexp={len(unexp)})", flush=True)
    voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    if anchor_sd is None:
        anchor_sd = {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()}

    voc_ema = copy.deepcopy(voc).eval()
    for p in voc_ema.parameters():
        p.requires_grad_(False)
    voc_swa_sd: dict[str, torch.Tensor] | None = None
    swa_count = 0

    # Discriminators: BandSplitSpectralDiscriminator48k ([0,3,6,12,18,24] kHz) + TriDiscriminatorV4
    disc_bs = _build_band_split_disc(cfg.sample_rate).to(device)
    disc_tri = TriDiscriminatorV4(sr=cfg.sample_rate).to(device)
    if args.init_disc and os.path.exists(args.init_disc) and not args.resume:
        dck = torch.load(args.init_disc, map_location="cpu", weights_only=False)
        if "disc_bs" in dck and isinstance(dck["disc_bs"], dict):
            disc_bs.load_state_dict(dck["disc_bs"], strict=False)
        if "disc_tri" in dck or "disc" in dck:
            dsd = dck.get("disc_tri", dck.get("disc"))
            if isinstance(dsd, dict):
                disc_tri.load_state_dict(dsd, strict=False)

    # Core & v6 Physics Losses (all run strictly in FP32 inside hvo6!)
    ms_mel = MultiScaleMelLoss(V2_48K).to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    erb_ap_loss = AperiodicityAwareERBSpectralLoss(sr=cfg.sample_rate).to(device)
    lvl4_loss = LivingVoiceVocoderLossV4(sr=cfg.sample_rate, hop=cfg.hop_samples, win=V2_48K.analysis_window).to(device)
    hpl_v6 = Hvo6WaveformFamilySuite(
        sr=cfg.sample_rate, enforce_sentinel_split=True, use_twin_view=True, w_pct=args.w_pct,
        closure_floor_weight=args.closure_floor_weight, closure_floor_margin_db=args.closure_floor_margin_db,
    ).to(device)   # raises if --w-pct>0 would leave F5 without a sentinel

    refbank_v6 = None
    audit_info: dict[str, Any] = {}
    if args.refbank_v6:
        refbank_v6 = load_refbank_v6(args.refbank_v6)
        hpl_v6.set_reference_bank(refbank_v6)
        # The bank's stored partition (stratified hash split) is NOT what the loss trains.  Reconcile at load time
        # (the bank file is immutable): classify every bank feature by the loss partition via an explicit mapping.
        _audit = effective_audit_partition(refbank_v6.feature_ids, refbank_v6.families, hpl_v6.partition)
        audit_info = {
            "refbank_partition_sha256": canonical_sha256(dict(refbank_v6.partition)),
            "audit_partition_sha256": canonical_sha256(_audit["partition"]),
            "audit_classes": _audit["classes"],
            "audit_partition": _audit["partition"],
            "bank_sentinel_but_loss_trained": sorted(
                f for f in refbank_v6.sentinel_feature_ids() if _audit["classes"][f] == "active"
            ),
            "undriven_features": sorted(f for f, c in _audit["classes"].items() if c == "undriven"),
        }
        sentinel_auditor = AntiGoodhartSentinelAuditor(
            {f: {"active": v["active"], "sentinel": v["sentinel"]} for f, v in _audit["partition"].items()},
            noise_floor={fid: float(refbank_v6.noise_floor[i]) for i, fid in enumerate(refbank_v6.feature_ids)},
        )
        _n_cls = {c: sum(1 for x in _audit["classes"].values() if x == c) for c in ("active", "sentinel", "undriven")}
        print(
            f"[Stage1-v6] Loaded ReferenceBankV6 ({args.refbank_v6}): n_samples={refbank_v6.n_samples}, "
            f"n_features={len(refbank_v6.feature_ids)}; bank-stored partition active={len(refbank_v6.active_feature_ids())}/"
            f"sentinel={len(refbank_v6.sentinel_feature_ids())} (sha256={audit_info['refbank_partition_sha256'][:16]}...) -> "
            f"EFFECTIVE audit partition (from the loss) active={_n_cls['active']}/sentinel={_n_cls['sentinel']}/"
            f"undriven={_n_cls['undriven']} (sha256={audit_info['audit_partition_sha256'][:16]}...)",
            flush=True,
        )
        print(
            f"[Stage1-v6] bank-sentinel but trained by the loss (moved to active in the audit): "
            f"{audit_info['bank_sentinel_but_loss_trained']}; undriven by any F1..F8 term: {audit_info['undriven_features']}",
            flush=True,
        )
    else:
        sentinel_auditor = AntiGoodhartSentinelAuditor(hpl_v6.partition)
    print(
        f"[Stage1-v6] RT-33 Active/Frozen-Sentinel split ENABLED (loss partition_sha256={hpl_v6.partition_sha256[:16]}...)",
        flush=True,
    )

    wavlm: FrozenWavLMCritic | None = None
    if not args.no_wavlm:
        try:
            wavlm = FrozenWavLMCritic(model_name=args.wavlm_model).to(device)
            print(f"[Stage1-v6] Loaded FrozenWavLMCritic ({args.wavlm_model})", flush=True)
        except Exception as exc:
            print(f"[Stage1-v6] WARNING: WavLM unavailable ({exc}); continuing without WavLM", flush=True)

    # FullParameterBudgetController + earned RhoSchedule over all generator params (F1..F8 nominal shares)
    gen_params = [p for p in voc.parameters() if p.requires_grad]
    rho_levels = tuple(float(x) for x in args.rho_levels.split(",") if x.strip())
    rho_sched = RhoSchedule(levels=rho_levels, transfer_min=args.transfer_min, floor=args.rho_floor, rho0=args.rho0)
    w1_gate = W1Gate(args.rho_gate_mode, args.rho_gate_rel_tol, args.rho_gate_abs_tol, args.rho_gate_abs_threshold)
    fam_shares = dict(NOMINAL_FAMILY_SHARES)
    controller = FullParameterBudgetController(
        gen_params, shares=fam_shares, rho=rho_sched,
        gram=args.controller_gram, gram_precision=args.controller_gram_precision,
    )
    if refbank_v6 is not None:
        fam_rel = {f: float(refbank_v6.family_reliability(f)) for f in fam_shares}
        controller.set_step_factors(reliability=fam_rel)
        print(f"[Stage1-v6] Set controller reliability r_f from ReferenceBankV6: {fam_rel}", flush=True)
    family_need: dict[str, float] = {f: 1.0 for f in fam_shares}
    core_only_opt: CoreOnlyAdamWController | None = None
    if args.core_only_adamw:
        core_only_opt = CoreOnlyAdamWController(
            gen_params, controller, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4,
        )
        print("[Stage1-v6] Enabled CoreOnlyAdamWController (update-space core-only Adam moments)", flush=True)

    if use_diff_lr:
        new_prefixes = ("head.", "up2x.", "up_norm.", "phase_proj.", "blocks_200.", "final_norm.", "source_ctrl_head.", "sub_env_head.", "burst_head.", "room_floor_log", "ap_alpha_raw", "exc_in.", "exc_mid.")
        bb_params = [p for n, p in voc.named_parameters() if p.requires_grad and not n.startswith(new_prefixes)]
        new_params = [p for n, p in voc.named_parameters() if p.requires_grad and n.startswith(new_prefixes)]
        opt_g = torch.optim.AdamW(
            [{"params": bb_params, "lr": args.lr}, {"params": new_params, "lr": args.lr}],
            betas=(0.8, 0.99), weight_decay=1e-4,
        )
    else:
        opt_g = torch.optim.AdamW(gen_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    disc_params = list(disc_bs.parameters()) + list(disc_tri.parameters())
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr * 1.1, betas=(0.8, 0.99), weight_decay=1e-4)

    def _lr_mult(step: int) -> float:
        warm = min(500, max(100, args.steps // 10))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, (step - warm) / max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_mult_bb(step: int) -> float:
        return _lr_mult(step) * (0.15 if step < args.warmup_new_steps else float(args.backbone_lr_mult))

    def _lr_mult_new(step: int) -> float:
        return _lr_mult(step) * (1.50 if step < args.warmup_new_steps else 1.0)

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, [_lr_mult_bb, _lr_mult_new] if use_diff_lr else _lr_mult)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_mult)

    start_step = 0
    audit_noise: dict[str, Any] | None = None       # RT-50: per-family SE / eps from the baseline refresh
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["model"], strict=False)
        if "ema" in ck:
            voc_ema.load_state_dict(ck["ema"], strict=False)
        if "disc_bs" in ck:
            disc_bs.load_state_dict(ck["disc_bs"], strict=False)
        if "disc_tri" in ck:
            disc_tri.load_state_dict(ck["disc_tri"], strict=False)
        for k, obj in (("opt_g", opt_g), ("opt_d", opt_d), ("sched_g", sched_g), ("sched_d", sched_d)):
            if k in ck:
                obj.load_state_dict(ck[k])
        if "controller" in ck:
            controller.load_state_dict(ck["controller"])
        if ck.get("audit_state") is not None:                     # RT-50: fixed audit banks + auditor baseline/eps
            hpl_v6.load_audit_state(ck["audit_state"])
        if isinstance(ck.get("sentinel_auditor"), dict):
            sentinel_auditor.load_state_dict(ck["sentinel_auditor"])
            audit_noise = (sentinel_auditor.noise_report if sentinel_auditor.noise_report else None)
        if isinstance(ck.get("rho_gate"), dict):
            w1_gate.load_state_dict(ck["rho_gate"])     # baseline survives a resume
        if "swa" in ck and isinstance(ck["swa"], dict):
            voc_swa_sd = ck["swa"]
            swa_count = int(ck.get("swa_count", 1))
        start_step = int(ck.get("step", 0))
        print(f"[Stage1-v6] Resumed from {args.resume} at step {start_step}", flush=True)

    wh = cmvn["prosody_whitening"]
    gta_dir = Path(args.gta_mel_dir) if args.gta_mel_dir else None
    if gta_dir is not None and not gta_dir.is_dir():
        raise FileNotFoundError(f"--gta-mel-dir not found (fail-closed): {gta_dir}")
    ds_short = JennyVocoderDatasetV6(
        str(cache_dir / "manifest_train.jsonl"), cache_dir, wh,
        crop_frames=args.crop_frames, hop=cfg.hop_samples, win=cfg.win_samples,
        istft_hop=cfg.effective_istft_hop,
        preload_ram=not args.no_preload, exclude_uids=excl_uids, allowed_uids=allowed_uids,
        gta_mel_dir=gta_dir, gta_prob=args.gta_prob,
    )
    if splits_payload is not None:
        assert_train_eval_disjoint([r["uid"] for r in ds_short.rows], splits_payload, label="vocoder_ds_short")
    # RT-37: log exact active train UID set + sha256 & partition_sha256 into run_config.json
    import hashlib as _hl
    _train_uids_sorted = sorted(r["uid"] for r in ds_short.rows)
    _train_uids_sha = _hl.sha256("\n".join(_train_uids_sorted).encode("utf-8")).hexdigest()
    _ws_sha = _hl.sha256(Path(args.warmstart_v5).read_bytes()).hexdigest() if args.warmstart_v5 and os.path.isfile(args.warmstart_v5) else ""
    run_cfg_payload = {
        "schema": "xsr.run_config.vocoder/v6",
        "worker_id": args.worker_id,
        "arch": args.arch,
        "preset": preset_name,
        "seed": args.seed,
        "crop_frames": args.crop_frames,
        "splits_manifest_sha256": splits_payload["manifest_sha256"] if splits_payload is not None else "",
        "splits_train_allowed_count": len(allowed_uids) if allowed_uids is not None else 0,
        "actual_train_uid_count": len(_train_uids_sorted),
        "actual_train_uid_sha256": _train_uids_sha,
        "filtered_short_utts_below_crop": (len(allowed_uids) - len(_train_uids_sorted)) if allowed_uids is not None else 0,
        "warmstart_v5_path": args.warmstart_v5,
        "warmstart_v5_sha256": _ws_sha,
        "sentinel_partition_sha256": hpl_v6.partition_sha256,
        "refbank_v6": str(args.refbank_v6),
        "w_pct": args.w_pct,
        "closure_floor": {"weight": hpl_v6.f3_closure_floor_weight, "margin_db": hpl_v6.f3_closure_floor_margin_db},
        "rho_gate": w1_gate.describe(),
        "rho_schedule": {"levels": list(rho_levels), "rho0": args.rho0, "transfer_min": args.transfer_min,
                         "floor": args.rho_floor},
        "controller_refresh_every": int(args.controller_refresh_every),
        "min_phase_prior": float(args.min_phase_prior),
        "env2ms_weight": float(args.env2ms_weight),
        "gt_complex_weight": float(args.gt_complex_weight),
        "sub40hz_weight": float(args.sub40hz_weight),
        "sub_sym_weight": float(args.sub_sym_weight),
        "sub_smooth_weight": float(args.sub_smooth_weight),
        "physio_diag": {"enabled": not args.no_physio_diag and args.physio_diag_max_clips > 0,
                        "max_clips": args.physio_diag_max_clips, "timeout_s": args.physio_diag_timeout_s,
                        "diagnostic_only": True},
        "audit_partition_source": "loss_partition" if refbank_v6 is None else "bank_features_mapped_to_loss_partition",
        **{k: audit_info[k] for k in ("refbank_partition_sha256", "audit_partition_sha256", "bank_sentinel_but_loss_trained",
                                      "undriven_features") if k in audit_info},
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Stage1-v6] RT-37 run_config.json: actual_train_uids={len(_train_uids_sorted)} "
        f"(sha={_train_uids_sha[:16]}..., crop_frames={args.crop_frames})",
        flush=True,
    )

    # RT-36: Step-0 parity receipt (v5 vs warm-started v6/v6_1 on 20 controller_dev clips)
    if args.warmstart_v5 and args.arch in ("v6", "v6_1") and not args.resume and splits_payload is not None:
        try:
            _dev_mpath = cache_dir / "manifest_dev.jsonl"
            if _dev_mpath.is_file():
                _cdev_uids = set(splits_payload["splits"]["controller_dev"])
                _p_rows = [json.loads(ln) for ln in _dev_mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
                _p_rows = [r for r in _p_rows if r["uid"] in _cdev_uids][:20]
                if _p_rows:
                    _v5_ref = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V5"]).to(device).eval()
                    _wck0 = torch.load(args.warmstart_v5, map_location="cpu", weights_only=False)
                    _v5_ref.load_state_dict(_extract_state_dict(_wck0), strict=True)
                    _v5_ref.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
                    voc.eval()
                    _m5_l, _m6_l, _m56_l, _r5_l, _r6_l = [], [], [], [], []
                    _lf0_m, _lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
                    _le_m, _le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
                    with torch.no_grad():
                        for r in _p_rows:
                            with np.load(str(cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")) as z:
                                _mel = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
                                _f0 = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
                                _vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
                                _lf0z = (z["log_f0_hz"].astype(np.float32) - _lf0_m) / _lf0_s
                                _lez = (z["log_e_raw"].astype(np.float32) - _le_m) / _le_s
                                _pros = torch.from_numpy(np.stack([_lf0z, z["vuv"].astype(np.float32), _lez], axis=-1)).unsqueeze(0).to(device)
                                _ap = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)
                            _gt, _ = sf.read(str(cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac"), dtype="float32")
                            _w5 = _v5_ref(_mel, prosody=_pros, ap_4band=_ap, f0_hz=_f0, vuv=_vuv, seed=0x5853_5236).float()
                            _w6 = voc(_mel, prosody=_pros, ap_4band=_ap, f0_hz=_f0, vuv=_vuv, seed=0x5853_5236).float()
                            _woff = cfg.gt_wav_offset
                            _gt_aligned = _gt[_woff:] if (_woff > 0 and len(_gt) > _woff) else _gt
                            _w5_aligned = _w5[:, _woff:] if (_woff > 0 and _w5.shape[-1] > _woff) else _w5
                            _S = min(len(_gt_aligned), _w5_aligned.shape[-1], _w6.shape[-1])
                            _gtt = torch.from_numpy(_gt_aligned[:_S]).unsqueeze(0).to(device)
                            _m5_l.append(float(ms_mel(_w5_aligned[:, :_S], _gtt)))
                            _m6_l.append(float(ms_mel(_w6[:, :_S], _gtt)))
                            _m56_l.append(float(ms_mel(_w6[:, :_S], _w5_aligned[:, :_S])))
                            _r5_l.append(float(_w5_aligned[:, :_S].pow(2).mean().sqrt().item()))
                            _r6_l.append(float(_w6[:, :_S].pow(2).mean().sqrt().item()))
                    voc.train()
                    del _v5_ref
                    _parity = {
                        "schema": "xsr.step0_warmstart_parity/v6",
                        "evidence_split": "controller_dev",
                        "n_utts": len(_p_rows),
                        "v5_to_gt_mel_l1": round(float(np.mean(_m5_l)), 4),
                        "v6_step0_to_gt_mel_l1": round(float(np.mean(_m6_l)), 4),
                        "v6_step0_to_v5_mel_l1": round(float(np.mean(_m56_l)), 4),
                        "rms_v5_mean": round(float(np.mean(_r5_l)), 5),
                        "rms_v6_step0_mean": round(float(np.mean(_r6_l)), 5),
                    }
                    (out_dir / "step0_v5_vs_v6_parity.json").write_text(json.dumps(_parity, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[Stage1-v6] RT-36 Step-0 parity (n={len(_p_rows)} controller_dev): "
                        f"v5->gt={_parity['v5_to_gt_mel_l1']:.4f} | v6_step0->gt={_parity['v6_step0_to_gt_mel_l1']:.4f} | "
                        f"v6_step0->v5={_parity['v6_step0_to_v5_mel_l1']:.4f} | rms={_parity['rms_v5_mean']:.4f} vs {_parity['rms_v6_step0_mean']:.4f}",
                        flush=True,
                    )
        except Exception as _exc:
            print(f"[Stage1-v6] RT-36 step-0 parity warning: {_exc}", flush=True)
    dl_short = DataLoader(
        ds_short, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.workers > 0),
    )
    dl_long = None
    if args.long_crop_frac > 0.0:
        ds_long = JennyVocoderDatasetV6(
            str(cache_dir / "manifest_train.jsonl"), cache_dir, wh,
            crop_frames=args.long_crop_frames, hop=cfg.hop_samples, win=cfg.win_samples,
            istft_hop=cfg.effective_istft_hop,
            preload_ram=False, exclude_uids=excl_uids, allowed_uids=allowed_uids,
            gta_mel_dir=gta_dir, gta_prob=args.gta_prob,
        )
        if splits_payload is not None:
            assert_train_eval_disjoint([r["uid"] for r in ds_long.rows], splits_payload, label="vocoder_ds_long")
        if len(ds_long) >= max(4, args.batch_size // 2):
            dl_long = DataLoader(
                ds_long, batch_size=max(1, args.batch_size // 2), shuffle=True,
                num_workers=max(1, args.workers // 2), pin_memory=(device.type == "cuda"), drop_last=True,
            )

    it_short = iter(dl_short)
    it_long = iter(dl_long) if dl_long is not None else None

    def _next_batch() -> dict[str, torch.Tensor]:
        nonlocal it_short, it_long
        if it_long is not None and random.random() < args.long_crop_frac:
            try:
                return next(it_long)
            except StopIteration:
                it_long = iter(dl_long)  # type: ignore[arg-type]
                return next(it_long)
        try:
            return next(it_short)
        except StopIteration:
            it_short = iter(dl_short)
            return next(it_short)

    step = start_step
    t0 = time.time()
    anchor_baseline_l1: float | None = None
    log_f = open(out_dir / f"train_vocoder_v6_{args.arch}.jsonl", "a", encoding="utf-8")
    last_wlm: float | None = None       # WavLM runs on even steps, the record is written on odd ones: keep the last value
    last_wlm_step: int | None = None

    while step < args.steps:
        use_disc = step >= args.disc_start
        use_wavlm = (wavlm is not None) and (step >= args.wavlm_start)
        do_two_draw = (args.two_draw_every > 0) and (step % args.two_draw_every == 0)

        opt_g.zero_grad(set_to_none=True)
        if use_disc:
            opt_d.zero_grad(set_to_none=True)

        grad_acc = GradientAccumulator(gen_params)
        acc_mel = acc_erb = acc_hpl = acc_d = acc_adv = acc_wlm = 0.0

        # Decide whether this optimizer step refreshes full per-family grad norms or uses fast preweighted cone
        refresh_every = max(1, int(args.controller_refresh_every))
        fast_weights = (
            controller.cached_family_weights(fam_shares.keys())
            if (refresh_every > 1 and (step % refresh_every != 0) and core_only_opt is None)
            else None
        )
        use_fast_preweighted = fast_weights is not None

        for micro in range(args.grad_accum):
            batch = _next_batch()
            wav_gt = batch["wav"].to(device, non_blocking=True)
            mel = batch["mel"].to(device, non_blocking=True)
            pros = batch["pros"].to(device, non_blocking=True)
            ap = batch["ap"].to(device, non_blocking=True)
            f0_hz = batch["f0_hz"].to(device, non_blocking=True)
            vuv = batch["vuv"].to(device, non_blocking=True)
            is_gta = batch["is_gta"].to(device, non_blocking=True) if "is_gta" in batch else torch.zeros(
                wav_gt.shape[0], dtype=torch.bool, device=device
            )

            # 1. Immutable per-call SynthesisTrainingResult (ZERO two-draw overwrite race!)
            seed_1 = random.randint(1, 0x7FFF_FF00)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                res1: SynthesisTrainingResult = voc(
                    mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv,
                    seed=seed_1, return_result=True, route_id="voc_draw1",
                )
            S = min(wav_gt.shape[-1], res1.waveform.shape[-1])
            wav_gt_s = wav_gt[:, :S].float()
            wav_syn_s = res1.waveform[:, :S].float()
            l_bal = res1.balancer if res1.balancer is not None else wav_syn_s.new_zeros(())

            res2: SynthesisTrainingResult | None = None
            wav_syn_2s: torch.Tensor | None = None
            if do_two_draw and micro == 0:
                seed_2 = seed_1 ^ 0x5A5A_1337
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    res2 = voc(
                        mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv,
                        seed=seed_2, return_result=True, route_id="voc_draw2",
                    )
                wav_syn_2s = res2.waveform[:, :S].float()

            # 2. Discriminator update (strictly FP32 inside hvo6 BandSplitSpectralDiscriminator48k!)
            if use_disc:
                with torch.autocast(device_type=device.type, enabled=False):
                    yr_bs, yf_bs, _, _ = _call_disc(disc_bs, wav_gt_s, wav_syn_s.detach())
                    yr_tr, yf_tr, _, _ = _call_disc(disc_tri, wav_gt_s, wav_syn_s.detach())
                    loss_d = (hinge_disc_loss(yr_bs, yf_bs) + float(args.mpd_weight) * hinge_disc_loss(yr_tr, yf_tr)) / float(args.grad_accum)
                loss_d.backward()
                acc_d += float(loss_d.item())

            # 3. Core objective + hvo6 physics families strictly in FP32!
            with torch.autocast(device_type=device.type, enabled=False):
                l_mel = ms_mel(wav_syn_s, wav_gt_s)
                l_erb, _ = erb_ap_loss(wav_syn_s, wav_gt_s)
                if cfg.cepstral_orders > 0 or cfg.effective_stft_sub_hops > 1 or getattr(cfg, "arch_type", "") in ("complex_vocos_v62", "pqmf4_v62"):
                    # Phase-invariant MR-STFT: essential for min-phase cepstral AND fresh v6.2 vocoders
                    # (especially with GTA mel mixing where 1-2 ms timing offsets rotate mic phase by pi).
                    l_cplx = mr_stft(wav_gt_s, wav_syn_s)
                    w_cplx = 1.5
                else:
                    l_cplx = voiced_compressed_complex_stft_loss(wav_syn_s, wav_gt_s, vuv=vuv, sr=cfg.sample_rate)
                    w_cplx = 0.5
                l_lvl4, _ = lvl4_loss(
                    wav_gt_s, wav_syn_s, f0_hz, vuv,
                    v4_aux=res1.source_aux, anchor=res1.anchor, update_dual=(step >= 500 and micro == 0),
                )
                l_core = float(args.mel_weight) * l_mel + 4.0 * l_erb + w_cplx * l_cplx + 0.5 * l_lvl4 + 0.05 * l_bal
                if args.gt_complex_weight > 0.0:
                    gt_mask = ~is_gta
                    if bool(gt_mask.any().item()):
                        gt_frac = float(gt_mask.float().mean().item())
                        l_gt_cplx = voiced_compressed_complex_stft_loss(
                            wav_syn_s[gt_mask], wav_gt_s[gt_mask], vuv=vuv[gt_mask], sr=cfg.sample_rate
                        )
                        l_core = l_core + (float(args.gt_complex_weight) * gt_frac) * l_gt_cplx
                if args.sub40hz_weight > 0.0 and wav_syn_s.shape[-1] >= 4096:
                    # Excess sub-50 Hz log-power guard vs GT (zeros out short-window 0-40 Hz rumble without touching speech)
                    w_hp = torch.hann_window(wav_syn_s.shape[-1], device=wav_syn_s.device, dtype=torch.float32)
                    X_syn = torch.fft.rfft(wav_syn_s * w_hp, dim=-1)
                    X_gt = torch.fft.rfft(wav_gt_s.detach() * w_hp, dim=-1)
                    n_lo = max(2, int(round(50.0 * wav_syn_s.shape[-1] / float(cfg.sample_rate))))
                    p_syn = (X_syn[..., :n_lo].real.pow(2) + X_syn[..., :n_lo].imag.pow(2)).clamp(min=1e-10)
                    p_gt = (X_gt[..., :n_lo].real.pow(2) + X_gt[..., :n_lo].imag.pow(2)).clamp(min=1e-10)
                    l_sub40 = F.relu(torch.log(p_syn) - torch.log(p_gt) - 0.25).mean()
                    l_core = l_core + float(args.sub40hz_weight) * l_sub40
                if (
                    args.pqmf_subband_weight > 0.0
                    and res1.source_aux is not None
                    and "pqmf_subbands" in res1.source_aux
                    and hasattr(voc, "pqmf")
                ):
                    sub_pred = res1.source_aux["pqmf_subbands"].float()
                    sub_gt = voc.pqmf.analysis(wav_gt_s).float()  # type: ignore[operator]
                    Sm = min(sub_pred.shape[-1], sub_gt.shape[-1])
                    l_sub = F.l1_loss(sub_pred[..., :Sm], sub_gt[..., :Sm])
                    l_core = l_core + float(args.pqmf_subband_weight) * l_sub

                if res1.source_aux is not None and "b_depth" in res1.source_aux:
                    l_core = l_core + F.relu(res1.source_aux["b_depth"].mean() - 0.03) * 4.0
                if res1.source_aux is not None and "sub_env_knots" in res1.source_aux:
                    # Anchor per-slot mean to 1.0 (blocks global collapse & 200 Hz sawtooth across 2.5 ms slots)
                    # while keeping individual closures free to duck to ~0 and attacks to peak cleanly.
                    kn4 = res1.source_aux["sub_env_knots"].reshape(res1.source_aux["sub_env_knots"].shape[0], -1, 4)
                    l_se_slot = (kn4.mean(dim=1) - 1.0).pow(2).mean()
                    l_core = l_core + 0.05 * (kn4 - 1.0).pow(2).mean() + 10.0 * l_se_slot
                if res1.source_aux is not None and "c_raw" in res1.source_aux and "g_erb_raw" in res1.source_aux and cfg.effective_stft_sub_hops > 1:
                    # Enforce BOTH global and voiced-only sub-hop symmetry (prevents voiced 100 Hz square wave)
                    # + voiced-only 2nd-diff smoothness on c_raw (keeps vowels clean without blurring plosives!) + clock guard!
                    assert cfg.effective_stft_sub_hops == 2, f"expected stft_sub_hops==2, got {cfg.effective_stft_sub_hops}"
                    cr = res1.source_aux["c_raw"]
                    gr = res1.source_aux["g_erb_raw"]
                    vm = (vuv > 0.5).float().unsqueeze(-1)
                    v_den = vm.sum(dim=1).clamp(min=1.0)
                    l_sub_sym = (
                        (cr[:, 0::2].mean(dim=1) - cr[:, 1::2].mean(dim=1)).pow(2).mean()
                        + (gr[:, 0::2].mean(dim=1) - gr[:, 1::2].mean(dim=1)).pow(2).mean()
                        + (((cr[:, 0::2] - cr[:, 1::2]) * vm).sum(dim=1) / v_den).pow(2).mean()
                        + (((gr[:, 0::2] - gr[:, 1::2]) * vm).sum(dim=1) / v_den).pow(2).mean()
                    )
                    l_sub_d2 = cr.new_zeros(())
                    if cr.shape[1] >= 3:
                        vm2 = (vuv.repeat_interleave(2, dim=1) > 0.5).float().unsqueeze(-1)
                        vm_mid = vm2[:, :-2] * vm2[:, 1:-1] * vm2[:, 2:]
                        d2_c = cr[:, :-2] - 2.0 * cr[:, 1:-1] + cr[:, 2:]
                        d2_g = gr[:, :-2] - 2.0 * gr[:, 1:-1] + gr[:, 2:]
                        # Voiced-only temporal smoothness on c_raw eliminates 200 Hz filter-jitter on vowels
                        # while leaving voiceless plosive attacks completely unblurred!
                        l_sub_d2_c = (F.smooth_l1_loss(d2_c, torch.zeros_like(d2_c), beta=0.15, reduction="none") * vm_mid).sum() / (
                            vm_mid.sum().clamp(min=1.0) * float(cr.shape[-1])
                        )
                        l_sub_d2 = 3.0 * l_sub_d2_c + F.smooth_l1_loss(d2_g, torch.zeros_like(d2_g), beta=0.25)
                    l_core = l_core + 10.0 * l_sub_sym + 0.05 * l_sub_d2 + 0.8 * env_clock_100_200_loss(wav_syn_s, sr=cfg.sample_rate, margin_db=1.0)
                elif cfg.effective_stft_sub_hops > 1:
                    if (
                        cfg.effective_stft_sub_hops == 2
                        and res1.source_aux is not None
                        and "m_re" in res1.source_aux
                        and "m_im" in res1.source_aux
                        and "g_erb" in res1.source_aux
                        and (args.sub_sym_weight > 0.0 or args.sub_smooth_weight > 0.0)
                    ):
                        mr = res1.source_aux["m_re"]
                        mi = res1.source_aux["m_im"]
                        ge = torch.log(res1.source_aux["g_erb"].clamp(min=1e-5))
                        if args.sub_sym_weight > 0.0:
                            vm = (vuv > 0.5).float().unsqueeze(-1)
                            v_den = vm.sum(dim=1).clamp(min=1.0)
                            l_sub_sym = (
                                (mr[:, 0::2].mean(dim=1) - mr[:, 1::2].mean(dim=1)).pow(2).mean()
                                + (mi[:, 0::2].mean(dim=1) - mi[:, 1::2].mean(dim=1)).pow(2).mean()
                                + (ge[:, 0::2].mean(dim=1) - ge[:, 1::2].mean(dim=1)).pow(2).mean()
                                + (((mr[:, 0::2] - mr[:, 1::2]) * vm).sum(dim=1) / v_den).pow(2).mean()
                                + (((mi[:, 0::2] - mi[:, 1::2]) * vm).sum(dim=1) / v_den).pow(2).mean()
                                + (((ge[:, 0::2] - ge[:, 1::2]) * vm).sum(dim=1) / v_den).pow(2).mean()
                            )
                            # Per-frame interior-voiced symmetry: locks sub0==sub1 on steady vowels (kills 100 Hz
                            # harmonic phase/amplitude chatter) while leaving voiced/voiceless plosive attacks free!
                            if vm.shape[1] >= 3:
                                vm_int = vm[:, :-2] * vm[:, 1:-1] * vm[:, 2:]
                                vi_den = vm_int.sum().clamp(min=1.0)
                                dm_r = mr[:, 0::2][:, 1:-1] - mr[:, 1::2][:, 1:-1]
                                dm_i = mi[:, 0::2][:, 1:-1] - mi[:, 1::2][:, 1:-1]
                                dm_g = ge[:, 0::2][:, 1:-1] - ge[:, 1::2][:, 1:-1]
                                l_sub_sym = l_sub_sym + (
                                    ((dm_r.pow(2) + dm_i.pow(2)) * vm_int).sum() / (vi_den * float(2 * mr.shape[-1]))
                                    + (dm_g.pow(2) * vm_int).sum() / (vi_den * float(ge.shape[-1]))
                                )
                            l_core = l_core + float(args.sub_sym_weight) * l_sub_sym
                        if args.sub_smooth_weight > 0.0 and mr.shape[1] >= 3:
                            vm2 = (vuv.repeat_interleave(2, dim=1) > 0.5).float().unsqueeze(-1)
                            vm_mid = vm2[:, :-2] * vm2[:, 1:-1] * vm2[:, 2:]
                            d2_r = mr[:, :-2] - 2.0 * mr[:, 1:-1] + mr[:, 2:]
                            d2_i = mi[:, :-2] - 2.0 * mi[:, 1:-1] + mi[:, 2:]
                            d2_g = ge[:, :-2] - 2.0 * ge[:, 1:-1] + ge[:, 2:]
                            l_sub_d2_h = (
                                (
                                    F.smooth_l1_loss(d2_r, torch.zeros_like(d2_r), beta=0.15, reduction="none")
                                    + F.smooth_l1_loss(d2_i, torch.zeros_like(d2_i), beta=0.15, reduction="none")
                                )
                                * vm_mid
                            ).sum() / (vm_mid.sum().clamp(min=1.0) * float(2 * mr.shape[-1]))
                            l_sub_d2 = 4.0 * l_sub_d2_h + F.smooth_l1_loss(d2_g, torch.zeros_like(d2_g), beta=0.25)
                            l_core = l_core + float(args.sub_smooth_weight) * l_sub_d2
                        l_core = l_core + 1.2 * env_clock_100_200_loss(wav_syn_s, sr=cfg.sample_rate, margin_db=0.5)
                    else:
                        l_core = l_core + 0.8 * env_clock_100_200_loss(wav_syn_s, sr=cfg.sample_rate, margin_db=1.0)
                if res1.source_aux is not None and "burst_gate" in res1.source_aux:
                    bg_m = res1.source_aux["burst_gate"].mean()
                    # Ramp L1 sparsity after step 400 so burst_head learns plosive locations before pruning non-plosives
                    bg_l1_w = 0.15 * min(1.0, max(0.0, float(step - 400) / 400.0))
                    l_core = l_core + bg_l1_w * bg_m + F.relu(bg_m - 0.05) * 0.5
                if cfg.sub_frame_gate and cfg.cepstral_orders == 0 and res1.source_aux is not None and "hf_gate_depth" in res1.source_aux:
                    l_core = l_core + 0.05 * res1.source_aux["hf_gate_depth"].mean()
                if args.min_phase_prior > 0.0 and res1.source_aux is not None and "m_re" in res1.source_aux:
                    l_core = l_core + float(args.min_phase_prior) * min_phase_vocal_tract_prior(
                        res1.source_aux["m_re"], res1.source_aux["m_im"], fft_size=cfg.fft_size
                    )
                if args.env2ms_weight > 0.0:
                    l_core = l_core + float(args.env2ms_weight) * fast_envelope_2ms_loss(
                        wav_syn_s, wav_gt_s, sr=cfg.sample_rate
                    )

                if use_disc:
                    for p in disc_params:
                        p.requires_grad_(False)
                    _, yf_g_bs, fmr_bs, fmg_bs = _call_disc(disc_bs, wav_gt_s, wav_syn_s, no_grad_real=True)
                    _, yf_g_tr, fmr_tr, fmg_tr = _call_disc(disc_tri, wav_gt_s, wav_syn_s, no_grad_real=True)
                    l_adv_bs, l_fm_bs = hinge_gen_fm_loss(yf_g_bs, fmr_bs, fmg_bs)
                    l_adv_tr, l_fm_tr = hinge_gen_fm_loss(yf_g_tr, fmr_tr, fmg_tr)
                    l_core = l_core + 1.0 * (l_adv_bs + float(args.mpd_weight) * l_adv_tr) + 2.0 * (l_fm_bs + float(args.mpd_weight) * l_fm_tr)
                    acc_adv += float(l_adv_bs.item()) / float(args.grad_accum)

                if use_wavlm and (step % 2 == 0):
                    l_wlm = wavlm.feature_matching_loss(wav_gt_s, wav_syn_s).float()
                    l_core = l_core + float(args.wavlm_weight) * l_wlm
                    acc_wlm += float(l_wlm.item()) / float(args.grad_accum)

                # Protected auditory gradient (for 2-normal cone projection: core + auditory)
                l_aud = l_mel + l_erb

                # Auxiliary v6 F1..F8 active-only families (RT-33 sentinel split + RT-35 NaN tracking!)
                f0_center_samples = (
                    1024.0
                    if (cfg.win_samples == 1920 and cfg.effective_stft_sub_hops == 1)
                    else float(cfg.frame0_center_samples)
                )
                fam_losses, hpl_diag = hpl_v6(
                    wav_syn_s,
                    wav_gt_s,
                    f0_hz=f0_hz,
                    vuv=vuv,
                    wav_syn_draw2=wav_syn_2s,
                    controller=controller,
                    f0_first_center_s=f0_center_samples / float(cfg.sample_rate),
                    ref_bank=refbank_v6,
                )
                l_hpl_log = sum(fam_shares[k] * v for k, v in hpl_diag.items() if k in fam_shares)

                # Collect exact full-parameter gradients WITHOUT writing to param.grad!
                active_fams = [(k, v) for k, v in fam_losses.items() if k in fam_shares and isinstance(v, torch.Tensor) and v.requires_grad]
                if use_fast_preweighted:
                    assert fast_weights is not None
                    l_aux_fast: torch.Tensor | None = None
                    for fk, fv in active_fams:
                        wf = fast_weights.get(fk, 0.0)
                        if wf > 0.0:
                            term = fv * wf
                            l_aux_fast = term if l_aux_fast is None else (l_aux_fast + term)
                    g_core = all_generator_grads(l_core, gen_params, retain_graph=True)
                    g_aud = all_generator_grads(l_aud, gen_params, retain_graph=(l_aux_fast is not None))
                    grad_acc.add("core", g_core)
                    grad_acc.add("auditory", g_aud)
                    if l_aux_fast is not None:
                        g_aux = all_generator_grads(l_aux_fast, gen_params, retain_graph=False)
                        grad_acc.add("__fast_aux__", g_aux)
                else:
                    g_core = all_generator_grads(l_core, gen_params, retain_graph=True)
                    g_aud = all_generator_grads(l_aud, gen_params, retain_graph=bool(active_fams))
                    grad_acc.add("core", g_core)
                    grad_acc.add("auditory", g_aud)
                    for idx_f, (fk, fv) in enumerate(active_fams):
                        keep_graph = (idx_f + 1) < len(active_fams)
                        gf = all_generator_grads(fv, gen_params, retain_graph=keep_graph)
                        grad_acc.add(fk, gf)
                grad_acc.end_microbatch()

                if use_disc:
                    for p in disc_params:
                        p.requires_grad_(True)

                acc_mel += float(l_mel.item()) / float(args.grad_accum)
                acc_erb += float(l_erb.item()) / float(args.grad_accum)
                acc_hpl += float(l_hpl_log) / float(args.grad_accum)

        if use_wavlm and (step % 2 == 0):
            last_wlm, last_wlm_step = acc_wlm, step + 1       # step index +1 == the "step" field of the record

        # 4. Update detached step factors (support v_f, need s_f) + Controller combine/apply (or CoreOnlyAdamW)
        step_support = {
            f: support_from_count(hpl_v6.last_support_counts.get(f, 0), 1)
            for f in fam_shares
        }
        controller.set_step_factors(support=step_support, need=family_need)
        reduced = grad_acc.finalize(mean_over_micro=True)
        g0 = reduced["core"]
        protected = {"core": g0, "auditory": reduced["auditory"]}
        fam_grads = {k: v for k, v in reduced.items() if k in fam_shares}

        if use_disc:
            torch.nn.utils.clip_grad_norm_(disc_params, 2.0)
            opt_d.step()
            sched_d.step()

        ctrl_diag: dict[str, Any] = {}
        ctrl_total_norm: float | None = None
        if core_only_opt is not None:
            core_only_opt.lr = args.lr * _lr_mult(step)
            co_info = core_only_opt.step(g0, fam_grads, protected=protected)
            ctrl_ok = bool(not co_info.get("skipped", False) and co_info.get("cone_ok", True))
            ctrl_reason = str(co_info.get("cone_reason", co_info.get("reason", "core_only_ok")))
            ctrl_min_cos = 0.0
        else:
            if use_fast_preweighted and "__fast_aux__" in reduced:
                ctrl_step = controller.combine_preweighted(g0, reduced["__fast_aux__"], protected=protected)
            else:
                ctrl_step = controller.combine(g0, fam_grads, protected=protected)
            ctrl_ok = bool(ctrl_step.ok)
            ctrl_reason = str(ctrl_step.reason)
            ctrl_min_cos = float(ctrl_step.diagnostics.get("min_protected_cos", 0.0))
            ctrl_diag = ctrl_step.diagnostics
            if step % 50 == 49 or step == 0:     # only when this step's record is written (cheap, off the hot path)
                ctrl_total_norm = float(math.sqrt(sum(float((g.float() ** 2).sum()) for g in ctrl_step.total)))
            if controller.apply(ctrl_step):
                torch.nn.utils.clip_grad_norm_(gen_params, float(args.grad_clip))
                opt_g.step()
                sched_g.step()

        # EMA & Pure Convex SWA updates
        with torch.no_grad():
            ema_d = 0.995 if step < 1500 else 0.999
            for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)
            if args.swa_start > 0 and (step + 1) >= args.swa_start and ((step + 1) % args.swa_every == 0):
                swa_count += 1
                if voc_swa_sd is None:
                    voc_swa_sd = {k: v.detach().cpu().float().clone() for k, v in voc.state_dict().items()}
                else:
                    alpha_swa = 1.0 / float(swa_count)
                    for k, v in voc.state_dict().items():
                        if v.is_floating_point():
                            voc_swa_sd[k].mul_(1.0 - alpha_swa).add_(v.detach().cpu().float(), alpha=alpha_swa)
                        else:
                            voc_swa_sd[k] = v.detach().cpu().clone()

        step += 1
        if step % 50 == 0 or step == 1:
            sps = max(1, step - start_step) / max(time.time() - t0, 1e-3)
            rec = {
                "step": step,
                "arch": args.arch,
                "l_mel": round(acc_mel, 4),
                "l_erb": round(acc_erb, 4),
                "l_hpl": round(acc_hpl, 4),
                "d_loss": round(acc_d, 4),
                "g_adv": round(acc_adv, 4),
                "wlm": None if last_wlm is None else round(last_wlm, 4),   # last computed value (even steps only)
                "wlm_step": last_wlm_step,
                "rho": round(controller.rho, 4),
                "ctrl_ok": ctrl_ok,
                "ctrl_reason": ctrl_reason,
                "min_cos": round(ctrl_min_cos, 4),
                "nan_drops": dict(hpl_v6.nonfinite_drops),
                "sps": round(sps, 2),
                # per-family controller view: gradient norm, budget coefficient c_f, step contribution ||h_f||, and
                # the share of the auxiliary step it makes up -> shows whether every active family gets gradient
                "fam_with_grad": sorted(fam_grads),
                "fam_ctrl": _fam_ctrl_record(ctrl_diag),
                "h_norm": _num(ctrl_diag.get("h_norm")),
                "g0_norm": _num(ctrl_diag.get("g0_norm")),
                "step_norm": _num(ctrl_total_norm),
                "partition_sha256": hpl_v6.partition_sha256[:16],
            }
            if args.controller_gram:
                rec["ctrl_gram"] = {"calls": controller.gram_stats["calls"], "fallbacks": controller.gram_stats["fallbacks"],
                                    "reasons": dict(controller.gram_stats["reasons"])}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"[S1-v6/{args.arch} {step:6d}/{args.steps}] mel={rec['l_mel']:.3f} erb={rec['l_erb']:.3f} "
                f"hpl={rec['l_hpl']:.3f} D={rec['d_loss']:.3f} rho={rec['rho']:.3f} "
                f"cos={rec['min_cos']:+.3f} ({rec['ctrl_reason']}) | {sps:.2f} it/s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ck = {
                "schema": "xsr.ckpt.vocoder/v6",
                "step": step,
                "arch": args.arch,
                "preset": preset_name,
                "cfg": cfg.to_dict(),
                "model": voc.state_dict(),
                "ema": voc_ema.state_dict(),
                "swa": voc_swa_sd,
                "swa_count": swa_count,
                "disc_bs": disc_bs.state_dict(),
                "disc_tri": disc_tri.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "sched_g": sched_g.state_dict(),
                "sched_d": sched_d.state_dict(),
                "controller": controller.state_dict(),
                "rho_gate": w1_gate.state_dict(),
                "audit_state": hpl_v6.audit_state_dict(),
                "sentinel_auditor": sentinel_auditor.state_dict(),
            }
            torch.save(ck, out_dir / "vocos_v6_latest.pt")
            if step % (args.save_every * 2) == 0 or step == args.steps:
                torch.save(ck, out_dir / f"vocos_v6_step{step}.pt")
            if anchor_sd is not None:
                save_diloco_delta(
                    out_dir / "diloco_worker_delta.pt",
                    voc.state_dict(),
                    anchor_sd,
                    worker_id=args.worker_id,
                    step=step,
                    arch=args.arch,
                    preset=preset_name,
                )
            print(f"  [Saved] {out_dir / 'vocos_v6_latest.pt'} + diloco_worker_delta.pt (step {step})", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            try:
                ev = dump_dev_copy_synth_v6(
                    voc_ema, str(cache_dir / "manifest_dev.jsonl"), cache_dir, wh, out_dir / f"dev_step{step}", device
                )
                print(
                    f"  >>> [DEV L1 v6/{args.arch} step {step}] l1={ev['dev_wav_l1']:.4f} | "
                    f"ridge12k={ev['dev_ridge_12khz_db']:+.2f}dB | clkS={ev['dev_clock_s_4_8k']:.4f}/{ev['dev_clock_s_8_12k']:.4f} | "
                    f"w1={ev['dev_w1_2ms']:.2f}ms | jit={ev['dev_sigma_jit']:.4f} shim={ev['dev_sigma_shim']:.4f} hf={ev['dev_hf_gate_depth']:.3f}",
                    flush=True,
                )
                # RT-33: Evaluate active vs frozen-sentinel transfer strictly on v5-unseen controller_dev
                if splits_payload is not None:
                    cdev_uids = set(splits_payload["splits"]["controller_dev"])
                    dev_rows = [
                        json.loads(ln)
                        for ln in (cache_dir / "manifest_dev.jsonl").read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    cdev_rows = [r for r in dev_rows if r["uid"] in cdev_uids][:max(2, args.audit_clips)]
                    if cdev_rows:
                        was_tr = voc_ema.training
                        voc_ema.eval()
                        _cf_gen: list[dict[str, float]] = []      # log-only closure-floor diagnostics
                        _cf_ref: list[dict[str, float]] = []
                        acc_gen: dict[str, list[float]] = {}
                        acc_ref: dict[str, list[float]] = {}
                        cdev_mel_l1s: list[float] = []
                        lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
                        le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
                        with torch.no_grad():
                            for r in cdev_rows:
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
                                _woff_c = cfg.gt_wav_offset
                                if _woff_c > 0 and len(gt_c) > _woff_c:
                                    gt_c = gt_c[_woff_c:]
                                Sc = min(len(gt_c), res_c.waveform.shape[-1])
                                gt_ct = torch.from_numpy(gt_c[:Sc]).unsqueeze(0).to(device)
                                syn_ct = res_c.waveform[:, :Sc].float()
                                _cf_gen.append(closure_floor_diag(syn_ct))
                                _cf_ref.append(closure_floor_diag(gt_ct))
                                cdev_mel_l1s.append(float(ms_mel(syn_ct, gt_ct).item()))
                                if refbank_v6 is not None:
                                    gf = extract_utterance_features_v6(syn_ct, sr=cfg.sample_rate)
                                    rf = extract_utterance_features_v6(gt_ct, sr=cfg.sample_rate)
                                    for mk, mv in gf.items():
                                        acc_gen.setdefault(mk, []).append(mv)
                                    for mk, mv in rf.items():
                                        acc_ref.setdefault(mk, []).append(mv)
                                else:
                                    _f0_c_s = (
                                        1024.0
                                        if (cfg.win_samples == 1920 and cfg.effective_stft_sub_hops == 1)
                                        else float(cfg.frame0_center_samples)
                                    ) / float(cfg.sample_rate)
                                    sm = hpl_v6.evaluate_sentinel_metrics(
                                        syn_ct, gt_ct, f0_hz=f0_c, vuv=vuv_c,
                                        f0_first_center_s=_f0_c_s,
                                    )
                                    sm_r = hpl_v6.evaluate_sentinel_metrics(
                                        gt_ct, gt_ct, f0_hz=f0_c, vuv=vuv_c,
                                        f0_first_center_s=_f0_c_s,
                                    )
                                    for mk, mv in sm.items():
                                        acc_gen.setdefault(mk, []).append(mv)
                                    for mk, mv in sm_r.items():
                                        acc_ref.setdefault(mk, []).append(mv)
                        if was_tr:
                            voc_ema.train()

                        cur_anchor_l1 = float(np.mean(cdev_mel_l1s)) if cdev_mel_l1s else float("nan")
                        if anchor_baseline_l1 is None and math.isfinite(cur_anchor_l1):
                            anchor_baseline_l1 = cur_anchor_l1
                        anchor_ok = (
                            math.isfinite(cur_anchor_l1)
                            and math.isfinite(ev["dev_wav_l1"])
                            and (anchor_baseline_l1 is None or cur_anchor_l1 <= anchor_baseline_l1 * 1.05 + 0.05)
                        )

                        # RT-50: measurement-noise calibration, once, at the baseline refresh (before any outcome is seen)
                        if sentinel_auditor.baseline is None and args.audit_eps_mode == "noise":
                            if refbank_v6 is not None:
                                _summ = lambda fid, v: float(refbank_v6.robust_z(np.array([np.median(v)]), [fid])[0])  # noqa: E731
                            else:
                                _summ = lambda fid, v: float(np.mean(v))  # noqa: E731
                            try:
                                audit_noise = sentinel_auditor.calibrate_noise(
                                    acc_gen, _summ, k=AUDIT_EPS_K, n_boot=AUDIT_BOOTSTRAP_N, seed=AUDIT_BOOTSTRAP_SEED)
                                rc = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
                                rc["audit_noise"] = {**audit_noise, "baseline_step": step, "mode": "noise"}
                                (out_dir / "run_config.json").write_text(json.dumps(rc, indent=2) + "\n", encoding="utf-8")
                            except Exception as exc:                      # never take training down; fall back to scalar eps
                                audit_noise = {"error": f"{type(exc).__name__}: {exc}", "mode": "scalar_fallback"}
                        if refbank_v6 is not None:
                            z_offsets: dict[str, float] = {}
                            for fid in refbank_v6.feature_ids:
                                vals = acc_gen.get(fid)
                                if vals:
                                    med_g = float(np.median(vals))
                                    z_offsets[fid] = float(refbank_v6.robust_z(np.array([med_g]), [fid])[0])
                            audits = sentinel_auditor.record_refresh(z_offsets, step=step)
                            # Update per-family calibrated dead-zone need s_f from controller_dev deficits of the
                            # features the LOSS trains (effective audit partition, not the bank's stored one)
                            for fam_k in fam_shares:
                                act_ids = audit_info["audit_partition"].get(fam_k, {}).get("active", [])
                                zs = [abs(z_offsets[i]) for i in act_ids if i in z_offsets and math.isfinite(z_offsets[i])]
                                if zs:
                                    nf = float(np.median([refbank_v6.noise_floor[refbank_v6.index(i)] for i in act_ids]))
                                    family_need[fam_k] = need_from_deficit(float(np.mean(zs)), nf, width=1.0)
                            n_act = sum(1 for c in audit_info["audit_classes"].values() if c == "active")
                            n_sen = sum(1 for c in audit_info["audit_classes"].values() if c == "sentinel")
                        else:
                            mean_m = {mk: float(np.mean(vs)) for mk, vs in acc_gen.items() if vs}
                            audits = sentinel_auditor.record_refresh(mean_m, step=step)
                            _excl = hpl_v6.audit_excluded_terms()
                            n_act = sum(1 for v in hpl_v6.partition.values() for t in v["active"] if t not in _excl)
                            n_sen = sum(1 for v in hpl_v6.partition.values() for t in v["sentinel"] if t not in _excl)

                        deltas = sentinel_auditor.apply_to(controller, audits) if audits else {}
                        t_agg = sentinel_auditor.family_transfer(audits) if audits else None
                        defined_summary = sentinel_auditor.defined_summary(audits) if audits else None
                        decision = refresh_decision(
                            rho_sched=rho_sched, w1_gate=w1_gate, step=step, dev_w1_2ms=float(ev["dev_w1_2ms"]),
                            anchor_ok=bool(anchor_ok), t_agg=t_agg, audits_present=bool(audits),
                            transfer_aggregate=args.transfer_aggregate, defined_summary=defined_summary,
                        )
                        if refbank_v6 is None and not audits and hpl_v6.audit_excluded_terms():
                            print(f"  >>> [AUDIT step {step}] baseline taken with near-empty audit banks: EXCLUDED from the audit: "
                                  f"{sorted(hpl_v6.audit_excluded_terms())}", flush=True)
                        if defined_summary is not None and defined_summary["fewer_than_half_defined"]:
                            print(f"  >>> [AUDIT step {step}] WARNING: only {defined_summary['n_defined']}/"
                                  f"{defined_summary['n_families']} families have a defined transfer ratio", flush=True)
                        _corr = compute_sentinel_active_correlations(acc_gen, sentinel_auditor.partition)
                        signed_ov = compute_signed_overshoot(acc_gen, acc_ref, sentinel_auditor.partition)
                        receipt = {
                            "schema": "xsr.sentinel_receipt/v6",
                            "step": step,
                            "evidence_split": "controller_dev",
                            "splits_manifest_sha256": splits_payload["manifest_sha256"],
                            "partition_sha256": hpl_v6.partition_sha256,
                            "audit_partition_source": "loss_partition" if refbank_v6 is None else "bank_features_mapped_to_loss_partition",
                            "refbank_partition_sha256": audit_info.get("refbank_partition_sha256"),
                            "audit_partition_sha256": audit_info.get("audit_partition_sha256", hpl_v6.partition_sha256),
                            "n_undriven": len(audit_info.get("undriven_features", [])),
                            "refbank_v6": str(args.refbank_v6),
                            "n_utts": len(cdev_rows),
                            "n_active": n_act,
                            "n_sentinel": n_sen,
                            "sentinel_fraction": round(float(n_sen) / max(float(n_act + n_sen), 1.0), 3),
                            "transfer_ratio": t_agg,
                            "transfer_ratio_min": t_agg,
                            "transfer_aggregate": args.transfer_aggregate,
                            "defined_families": defined_summary,
                            "audit_noise": audit_noise,
                            "audit_clips": len(cdev_rows),
                            "audit_excluded_terms": hpl_v6.audit_excluded_terms() if refbank_v6 is None else {},
                            "anchor_mel_l1": round(cur_anchor_l1, 4) if math.isfinite(cur_anchor_l1) else None,
                            "anchor_ok": bool(anchor_ok),
                            # NOTE: this is the 2 ms Wasserstein gate (formerly mislabelled "wer_ok")
                            "w1_2ms_gate_ok": decision["w1_2ms_gate_ok"],
                            "rho_gate": decision["w1_gate"],
                            "dev_w1_2ms": decision["dev_w1_2ms"],
                            "transfer_min": decision["transfer_min"],
                            "rho_floor": decision["rho_floor"],
                            "rho_before": decision["rho_before"],
                            "rho_after": controller.rho,
                            "family_need": {k: round(v, 4) for k, v in family_need.items()},
                            "trust_deltas": deltas,
                            "sentinel_active_correlation": _corr,
                            "signed_overshoot_delta_m": signed_ov,
                            "nonfinite_drops": dict(hpl_v6.nonfinite_drops),
                            "families": {f: {
                                "delta_active": a.delta_active,
                                "delta_sentinel": a.delta_sentinel,
                                "eps": a.eps,
                                "defined": a.defined,
                                "transfer_ratio": a.transfer_ratio,
                                "overshoot_fraction": a.overshoot_fraction,
                                "decay": a.decay,
                                "reasons": a.reasons,
                            } for f, a in audits.items()},
                        }
                        (out_dir / "sentinel_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                        # ---- LOG-ONLY diagnostics: computed strictly after the gate/rho/trust decisions above, and
                        # ---- their result goes to _write_refresh_log ONLY (never to rho, trust, stopping, selection).
                        _diag_result = (
                            {"status": "unavailable", "reason": "disabled by flag", "diagnostic_only": True}
                            if (args.no_physio_diag or args.physio_diag_max_clips <= 0)
                            else run_physiology_diagnostics(
                                sorted((out_dir / f"dev_step{step}").glob("*.wav")),
                                max_clips=args.physio_diag_max_clips, timeout_s=args.physio_diag_timeout_s,
                            )
                        )
                        _closure_diag = _closure_floor_summary(_cf_gen, _cf_ref)
                        _write_refresh_log(out_dir / "refresh_log.jsonl", {
                            "closure_floor_diag": _closure_diag,
                            "step": step, "decision": decision, "dev_metrics": ev, "partition_sha256": hpl_v6.partition_sha256,
                            "transfer_ratio": t_agg, "anchor_mel_l1": receipt["anchor_mel_l1"],
                            # per-clip audit inputs (24 clips x ~45 features, small) so SEs / replays can be reconstructed
                            "audit_uids": [r["uid"] for r in cdev_rows],
                            "audit_excluded_terms": hpl_v6.audit_excluded_terms() if refbank_v6 is None else {},
                            "audit_per_clip": {k: [round(float(x), 5) for x in v] for k, v in acc_gen.items()},
                            "audit_noise": audit_noise, "defined_families": defined_summary,
                            PHYSIO_DIAG_KEY: _diag_result,
                        })
                        print(
                            f"  >>> [SENTINEL controller_dev step {step}] T={t_agg} anchor_l1={cur_anchor_l1:.4f} "
                            f"(ok={anchor_ok}) rho={controller.rho:.3f} drops={sum(hpl_v6.nonfinite_drops.values())}",
                            flush=True,
                        )
            except Exception as exc:
                print(f"  [DEV L1 warning] {exc}", flush=True)

    log_f.close()


if __name__ == "__main__":
    main()
