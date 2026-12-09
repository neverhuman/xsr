#!/usr/bin/env python3
"""Stage 1A/1B: Train XSR v5.0.0 Source-True Living-Speech 48 kHz Vocoder (`NSF_VOCOS_48K_V5` or `NSF_VOCOS_48K_V4_NOSMOOTH`).

Key v5.0.0 breakthroughs over v4:
  1. Source-True `H + N` (`NSF_VOCOS_48K_V5`): harmonics strictly <= 10 kHz (`K=48, harm_bins=427`),
     cycle-rate AR(1) stochastic jitter/shimmer, pre-STFT reciprocal-RMS glottal envelope + sub-frame
     plosive burst, per-band energy-normalized 96-ERB noise (`N` genuinely alive!), NO `T`, NO `burst_head`,
     NO quiet-frame gain smearing!
  2. `MultiScaleMelLoss` moved INSIDE `GradientShareBalancer` (eliminating v4's unbudgeted 45x mel dominance!).
  3. Full `HplV5ProductionLoss`: exact shift-invariant cyclostationary hop-clock loss, 2 ms Smooth 1D W1
     consonant transport + signed level + inter-band lag, speckle-invariant multi-pool ERB frication loss,
     circular temporal phase loss, lagged joint dynamics, and periodic two-draw squared cross-seed diversity!
  4. Optional `VocalTractNasalFormantLoss` (`hvo5/tract.py`) for crisp vocal-tract formant & nasal resonance.
  5. Single-Anchor PCGrad (`pcgrad_project_single_anchor`) on waveform anchor `wav_syn` between primary
     speech reconstruction (`speech_mel + lvl4 + adv_fm + wavlm`) and auxiliary physics (`hpl_v5 + tract`).
  6. Multi-horizon long-crop curriculum (`--long-crop-frac` / `--long-crop-frames`) + `--grad-accum`
     for VRAM-safe heterogeneous 3-node Iterative DiLoCo (`xbabe1` 4090 + `xbabe3` 3090 + `xbabe4` M3 Ultra)!
  7. Forensic `L1` dev copy-synthesis telemetry: `wav_l1`, `clock_s_{4_8k,8_12k}`, `pca8_{4_8k,8_12k}`,
     `w1_2ms`, `pause_grid480_db`, `gci_r`, `n_unvoiced_share_pct`.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.audio_profile import V2_48K
from xsr.hvo4.balancer import GradientShareBalancer
from xsr.hvo5.clock import clock_texture_score_torch, fft_bandpass
from xsr.hvo5.production_loss import HplV5ProductionLoss, pcgrad_project_single_anchor
from xsr.hvo5.transport import ConsonantTemporalTransportLoss
from xsr.living_voice_loss_v4 import LivingVoiceVocoderLossV4, TriDiscriminatorV4
from xsr.models.vocos import VOCOS_PRESETS, MultiScaleMelLoss, XsrVocos
from xsr.super_authentic_loss import FrozenWavLMCritic, hinge_disc_loss, hinge_gen_fm_loss

try:
    from xsr.hvo5.tract import VocalTractNasalFormantLoss
except Exception:
    VocalTractNasalFormantLoss = None  # type: ignore[misc,assignment]


class JennyVocoderDatasetV5(Dataset):
    """Centered-grid 48 kHz Jenny crops with optional long-crop horizon and panel-UID exclusion."""

    def __init__(
        self,
        manifest_path: str,
        cache_dir: Path,
        wh: dict,
        crop_frames: int = 128,
        hop: int = 480,
        win: int = 1920,
        preload_ram: bool = True,
        exclude_uids: set[str] | None = None,
    ):
        self.cache_dir = cache_dir
        self.wh_lf0_mean = float(wh["log_f0_mean"])
        self.wh_lf0_std = max(float(wh["log_f0_std"]), 0.05)
        self.wh_le_mean = float(wh["log_e_mean"])
        self.wh_le_std = max(float(wh["log_e_std"]), 0.25)
        self.rows = []
        excl = exclude_uids or set()
        n_excl = 0
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in excl:
                    n_excl += 1
                    continue
                if r["n_frames"] >= crop_frames + 4:
                    self.rows.append(r)
        self.crop_frames = crop_frames
        self.hop = hop
        self.win = win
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
                f"[Stage1-v5] Preloaded {len(self.feat_cache)} Jenny .npz features (crop={crop_frames}, excluded={n_excl}) "
                f"in {time.time() - t0:.1f}s",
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
        cf = self.crop_frames
        f0_start = random.randint(0, max(0, T - cf))
        f0_end = f0_start + cf
        s0 = f0_start * self.hop
        n_samp = (cf - 1) * self.hop + self.win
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
        }


def _pca8_tile_capture(wav: np.ndarray, sr: int, f_lo: float, f_hi: float, tile_len: int = 480) -> float:
    """8-PC variance capture on 10 ms (480-sample) bandpassed tiles (exact forensic clock metric)."""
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
    thr = np.percentile(rms, 60.0)
    act = tiles[rms >= thr]
    if act.shape[0] < 16:
        return float("nan")
    act = act - act.mean(axis=0, keepdims=True)
    # Use SVD on act directly (n_tiles x 480)
    s = np.linalg.svd(act, full_matrices=False, compute_uv=False)
    ev = s * s
    tot = float(ev.sum())
    if tot <= 1e-18:
        return float("nan")
    return float(100.0 * ev[:8].sum() / tot)


@torch.no_grad()
def dump_dev_copy_synth_v5(
    voc: XsrVocos,
    dev_manifest: str,
    cache_dir: Path,
    wh: dict,
    out_dir: Path,
    device: torch.device,
    max_utts: int = 16,
) -> dict[str, float]:
    """Forensic L1 copy-synthesis check: L1, cyclostationary clock S, 8-PC tile capture, 2 ms W1, HSI-v4, & N share."""
    was_training = voc.training
    voc.eval()
    lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
    le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(dev_manifest, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rows = rows[:max_utts]

    transport = ConsonantTemporalTransportLoss(sr=48_000).to(device)
    m_errs, w1_ms_list = [], []
    cs48, cs812, p48, p812 = [], [], [], []
    hsi_r, hsi_crest, hsi_grid, hsi_rise = [], [], [], []
    n_shares = []
    try:
        from xsr.hsi_v4 import analyze_utterance_v4
        has_hsi = True
    except Exception:
        has_hsi = False

    for r in rows:
        fp = str(cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
        wp = str(cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
        with np.load(fp) as z:
            mel = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
            f0_hz = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
            vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
            lf0_z = (z["log_f0_hz"].astype(np.float32) - lf0_m) / lf0_s
            le_z = (z["log_e_raw"].astype(np.float32) - le_m) / le_s
            pros = torch.from_numpy(
                np.stack([lf0_z, z["vuv"].astype(np.float32), le_z], axis=-1)
            ).unsqueeze(0).to(device)
            ap = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)

        wav_t = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv, seed=0x5853_5235)
        # Measure N-branch unvoiced energy share via aux if present
        if voc._last_v3_aux is not None and "g_erb" in voc._last_v3_aux:
            ge = voc._last_v3_aux["g_erb"].float()  # (1, T, E)
            uvm = (vuv < 0.25).float()
            if uvm.sum() > 2:
                # Mean unvoiced ERB noise gain in 4-12 kHz (bands ~48..80 of 96)
                n_uv = float((ge[:, :, 48:80].mean(dim=-1) * uvm).sum() / uvm.sum().clamp(min=1.0))
                n_shares.append(n_uv)

        wav = wav_t[0].float().cpu().numpy()
        wav = np.clip(wav, -0.99, 0.99)
        sf.write(str(out_dir / f"{r['uid']}.wav"), wav, 48_000, subtype="PCM_16")
        gt, _ = sf.read(wp, dtype="float32")
        m_len = min(len(gt), len(wav))
        m_errs.append(float(np.mean(np.abs(gt[:m_len] - wav[:m_len]))))

        # 2 ms W1 consonant temporal transport
        gt_t = torch.from_numpy(gt[:m_len]).unsqueeze(0).to(device)
        pr_t = torch.from_numpy(wav[:m_len]).unsqueeze(0).to(device)
        _, tr_logs = transport(pr_t, gt_t)
        w1_val = 0.5 * (float(tr_logs["w1_ms_4_8k"].item()) + float(tr_logs["w1_ms_8_12k"].item()))
        w1_ms_list.append(w1_val)

        # Cyclostationary clock S (4-8k & 8-12k) + 8-PC 10 ms tile capture
        s48 = float(clock_texture_score_torch(fft_bandpass(pr_t, 48_000, 4000.0, 8000.0), hop=480).item())
        s812 = float(clock_texture_score_torch(fft_bandpass(pr_t, 48_000, 8000.0, 12000.0), hop=480).item())
        cs48.append(s48)
        cs812.append(s812)
        c48 = _pca8_tile_capture(wav[:m_len], 48_000, 4000.0, 8000.0)
        c812 = _pca8_tile_capture(wav[:m_len], 48_000, 8000.0, 12000.0)
        if math.isfinite(c48):
            p48.append(c48)
        if math.isfinite(c812):
            p812.append(c812)

        if has_hsi and len(hsi_r) < 8:
            hm = analyze_utterance_v4(wav, 48_000)
            if math.isfinite(hm["glottal_phase_r"]):
                hsi_r.append(hm["glottal_phase_r"])
            if math.isfinite(hm["voiced_crest"]):
                hsi_crest.append(hm["voiced_crest"])
            hsi_grid.append(hm["pause_grid_coh_480_db"])
            if math.isfinite(hm["plosive_rise_ms_med"]):
                hsi_rise.append(hm["plosive_rise_ms_med"])

    if was_training:
        voc.train()

    metrics = {
        "dev_wav_l1": round(float(np.mean(m_errs)), 5),
        "dev_clock_s_4_8k": round(float(np.median(cs48)), 5),
        "dev_clock_s_8_12k": round(float(np.median(cs812)), 5),
        "dev_pca8_4_8k": round(float(np.median(p48)), 2) if p48 else float("nan"),
        "dev_pca8_8_12k": round(float(np.median(p812)), 2) if p812 else float("nan"),
        "dev_w1_2ms": round(float(np.median(w1_ms_list)), 3),
        "dev_n_erb_uv_4_12k": round(float(np.median(n_shares)), 5) if n_shares else float("nan"),
        "dev_gci_r": round(float(np.median(hsi_r)), 3) if hsi_r else float("nan"),
        "dev_crest": round(float(np.median(hsi_crest)), 2) if hsi_crest else float("nan"),
        "dev_grid480_db": round(float(np.median(hsi_grid)), 2) if hsi_grid else float("nan"),
        "dev_plosive_ms": round(float(np.median(hsi_rise)), 2) if hsi_rise else float("nan"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _zero_grad_params(model: torch.nn.Module) -> None:
    for p in model.parameters():
        p.grad = None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default="NSF_VOCOS_48K_V5", choices=["NSF_VOCOS_48K_V5", "NSF_VOCOS_48K_V4_NOSMOOTH"])
    ap.add_argument("--steps", type=int, default=15_000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation micro-steps (effective bs = bs * grad_accum)")
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--long-crop-frames", type=int, default=384, help="Long-crop horizon frames (~3.84 s) for pause/breath mastery")
    ap.add_argument("--long-crop-frac", type=float, default=0.0, help="Fraction of batches using long-crop horizon (e.g. 0.25 in Stage 1B)")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--disc-start", type=int, default=500)
    ap.add_argument("--wavlm-start", type=int, default=1_000)
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--no-wavlm", action="store_true")
    ap.add_argument("--two-draw-every", type=int, default=8, help="Run two-draw cross-seed diversity every N steps (0=off)")
    ap.add_argument("--pcgrad-aux-cap", type=float, default=0.18, help="Max ||g_aux'|| / ||g_speech|| ratio at waveform anchor")
    ap.add_argument("--mel-share", type=float, default=0.55, help="GradientShareBalancer share for MultiScaleMelLoss")
    ap.add_argument("--wavlm-share", type=float, default=0.22, help="GradientShareBalancer share for FrozenWavLMCritic")
    ap.add_argument("--lvl4-share", type=float, default=0.13, help="GradientShareBalancer share for LivingVoiceVocoderLossV4")
    ap.add_argument("--adv-share", type=float, default=0.10, help="GradientShareBalancer share for TriDiscriminatorV4 adv+FM")
    ap.add_argument("--ref-norm", type=float, default=3.0, help="GradientShareBalancer reference L2 norm at wav_syn anchor")
    ap.add_argument("--eval-every", type=int, default=1_500)
    ap.add_argument("--save-every", type=int, default=1_500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmstart-ckpt", default="", help="Surgical v4->v5 warm-start init checkpoint (weights only, diff-LR)")
    ap.add_argument("--init-ckpt", default="", help="DiLoCo round init checkpoint (loads model/ema weights, fresh optimizer)")
    ap.add_argument("--init-disc", default="", help="Optional warm-start TriDiscriminatorV4 checkpoint across DiLoCo rounds")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.5)
    ap.add_argument("--warmup-new-steps", type=int, default=500)
    ap.add_argument("--exclude-uids", default="", help="Optional newline file of panel UIDs to exclude from training")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=20260501)
    ap.add_argument("--no-preload", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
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

    excl_uids: set[str] = set()
    if args.exclude_uids and os.path.exists(args.exclude_uids):
        excl_uids = {ln.strip() for ln in Path(args.exclude_uids).read_text(encoding="utf-8").splitlines() if ln.strip()}
        print(f"[Stage1-v5] Loaded {len(excl_uids)} excluded panel UIDs from {args.exclude_uids}", flush=True)

    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    cfg = VOCOS_PRESETS[args.preset]
    voc = XsrVocos(cfg).to(device)

    use_diff_lr = bool(args.warmstart_ckpt) and not bool(args.init_ckpt)
    init_path = args.init_ckpt or args.warmstart_ckpt
    if init_path and os.path.exists(init_path) and not args.resume:
        wck = torch.load(init_path, map_location="cpu", weights_only=False)
        wsd = wck.get("ema", wck.get("model", wck.get("vocoder_ema", wck.get("vocoder", wck))))
        miss, unexp = voc.load_state_dict(wsd, strict=False)
        print(f"[Stage1-v5] Initialized from {init_path} (missing={len(miss)}, unexp={len(unexp)})", flush=True)
    voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))

    voc_ema = copy.deepcopy(voc).eval()
    for p in voc_ema.parameters():
        p.requires_grad_(False)

    disc = TriDiscriminatorV4(sr=cfg.sample_rate).to(device)
    if args.init_disc and os.path.exists(args.init_disc) and not args.resume:
        dck = torch.load(args.init_disc, map_location="cpu", weights_only=False)
        dsd = dck.get("disc", dck.get("wav_disc"))
        if isinstance(dsd, dict):
            dm, du = disc.load_state_dict(dsd, strict=False)
            print(f"[Stage1-v5] Warm-started TriDiscriminatorV4 from {args.init_disc} (missing={len(dm)}, unexp={len(du)})", flush=True)
    lvl4_loss = LivingVoiceVocoderLossV4(sr=cfg.sample_rate, hop=cfg.hop_samples, win=cfg.win_samples).to(device)
    ms_mel_anchor = MultiScaleMelLoss(V2_48K).to(device)
    hpl_v5 = HplV5ProductionLoss(
        sr=cfg.sample_rate,
        hop=cfg.hop_samples,
        win=cfg.win_samples,
        n_fft=cfg.fft_size,
        f_harm_max_hz=10_000.0 if cfg.source_true_v5 else 18_000.0,
    ).to(device)
    tract_loss = VocalTractNasalFormantLoss(sr=cfg.sample_rate).to(device) if VocalTractNasalFormantLoss is not None else None
    if tract_loss is not None:
        print("[Stage1-v5] VocalTractNasalFormantLoss (hvo5/tract.py) ACTIVE!", flush=True)

    wavlm: FrozenWavLMCritic | None = None
    if not args.no_wavlm:
        try:
            wavlm = FrozenWavLMCritic(model_name=args.wavlm_model).to(device)
            print(f"[Stage1-v5] Loaded FrozenWavLMCritic ({args.wavlm_model})", flush=True)
        except Exception as exc:
            print(f"[Stage1-v5] WARNING: WavLM unavailable ({exc}); continuing without WavLM", flush=True)

    # Budgeted GradientShareBalancer: MultiScaleMel is INSIDE the share budget (no 45x unbudgeted domination!)
    shares_speech = {
        "speech_mel": float(args.mel_share),
        "lvl4_phys": float(args.lvl4_share),
        "adv_fm": float(args.adv_share),
        "wavlm": float(args.wavlm_share),
    }
    anchor_speech = {k: "wav_syn" for k in shares_speech}
    speech_balancer = GradientShareBalancer(
        shares=shares_speech,
        anchor_of=anchor_speech,
        ref_norm={"wav_syn": float(args.ref_norm)},
        ema=0.95,
        every=16,
    )

    if use_diff_lr:
        new_prefixes = ("head.", "source_ctrl_head.", "burst_head.", "glottal_mod_head.", "room_floor_log", "ap_alpha_raw")
        bb_params = [p for n, p in voc.named_parameters() if p.requires_grad and not n.startswith(new_prefixes)]
        new_params = [p for n, p in voc.named_parameters() if p.requires_grad and n.startswith(new_prefixes)]
        opt_g = torch.optim.AdamW(
            [{"params": bb_params, "lr": args.lr}, {"params": new_params, "lr": args.lr}],
            betas=(0.8, 0.99), weight_decay=1e-4,
        )
        print(
            f"[Stage1-v5] 2-group diff-LR: backbone={len(bb_params)} tensors ({args.backbone_lr_mult}x), "
            f"v5-heads={len(new_params)} tensors (1.5x for {args.warmup_new_steps} steps)",
            flush=True,
        )
    else:
        opt_g = torch.optim.AdamW(voc.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 1.1, betas=(0.8, 0.99), weight_decay=1e-4)

    def _lr_mult(step: int) -> float:
        warm = min(500, max(100, args.steps // 10))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, (step - warm) / max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_mult_bb(step: int) -> float:
        base = _lr_mult(step)
        if step < args.warmup_new_steps:
            return base * 0.15
        return base * float(args.backbone_lr_mult)

    def _lr_mult_new(step: int) -> float:
        base = _lr_mult(step)
        if step < args.warmup_new_steps:
            return base * 1.50
        return base

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, [_lr_mult_bb, _lr_mult_new] if use_diff_lr else _lr_mult)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_mult)

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["model"], strict=False)
        if "ema" in ck:
            voc_ema.load_state_dict(ck["ema"], strict=False)
        if "disc" in ck:
            disc.load_state_dict(ck["disc"], strict=False)
        if "opt_g" in ck:
            opt_g.load_state_dict(ck["opt_g"])
        if "opt_d" in ck:
            opt_d.load_state_dict(ck["opt_d"])
        if "sched_g" in ck:
            sched_g.load_state_dict(ck["sched_g"])
        if "sched_d" in ck:
            sched_d.load_state_dict(ck["sched_d"])
        if "speech_balancer" in ck:
            speech_balancer.load_state_dict(ck["speech_balancer"])
        if "hpl_trust" in ck:
            hpl_v5.trust.load_state_dict(ck["hpl_trust"])
        start_step = int(ck.get("step", 0))
        print(f"[Stage1-v5] Resumed from {args.resume} at step {start_step}", flush=True)

    wh = cmvn["prosody_whitening"]
    ds_short = JennyVocoderDatasetV5(
        str(cache_dir / "manifest_train.jsonl"),
        cache_dir=cache_dir,
        wh=wh,
        crop_frames=args.crop_frames,
        hop=cfg.hop_samples,
        win=cfg.win_samples,
        preload_ram=not args.no_preload,
        exclude_uids=excl_uids,
    )
    dl_short = DataLoader(
        ds_short,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )

    dl_long = None
    if args.long_crop_frac > 0.0:
        ds_long = JennyVocoderDatasetV5(
            str(cache_dir / "manifest_train.jsonl"),
            cache_dir=cache_dir,
            wh=wh,
            crop_frames=args.long_crop_frames,
            hop=cfg.hop_samples,
            win=cfg.win_samples,
            preload_ram=False,
            exclude_uids=excl_uids,
        )
        if len(ds_long) >= max(4, args.batch_size // 2):
            dl_long = DataLoader(
                ds_long,
                batch_size=max(1, args.batch_size // 2),
                shuffle=True,
                num_workers=max(1, args.workers // 2),
                pin_memory=(device.type == "cuda"),
                drop_last=True,
            )

    print(
        f"[Stage1-v5] Training {args.preset} ({voc.num_params():,} params) on {len(ds_short)} Jenny utts | "
        f"device={device} bs={args.batch_size}x{args.grad_accum} steps={args.steps} lr={args.lr} "
        f"long_frac={args.long_crop_frac} pcgrad_cap={args.pcgrad_aux_cap}",
        flush=True,
    )

    step = start_step
    t0 = time.time()
    log_f = open(out_dir / "train_vocoder_v5.jsonl", "a", encoding="utf-8")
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

    while step < args.steps:
        use_disc = step >= args.disc_start
        use_wavlm = (wavlm is not None) and (step >= args.wavlm_start)
        do_two_draw = (args.two_draw_every > 0) and (step % args.two_draw_every == 0)

        opt_g.zero_grad(set_to_none=True)
        if use_disc:
            opt_d.zero_grad(set_to_none=True)

        acc_mel = acc_hpl = acc_clock = acc_w1 = acc_fric = acc_div = acc_tract = 0.0
        acc_d = acc_adv = acc_wlm = acc_cos = acc_aux_rat = 0.0
        acc_lvl4_r = 0.0

        for micro in range(args.grad_accum):
            batch = _next_batch()
            wav_gt = batch["wav"].to(device, non_blocking=True)
            mel = batch["mel"].to(device, non_blocking=True)
            pros = batch["pros"].to(device, non_blocking=True)
            ap = batch["ap"].to(device, non_blocking=True)
            f0_hz = batch["f0_hz"].to(device, non_blocking=True)
            vuv = batch["vuv"].to(device, non_blocking=True)

            # 1. Generator forward (retain waveform anchor grad for exact single-anchor PCGrad!)
            seed_1 = random.randint(1, 0x7FFF_FF00)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                wav_syn, l_bal = voc(mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv, seed=seed_1)
            S = min(wav_gt.shape[-1], wav_syn.shape[-1])
            wav_gt_s = wav_gt[:, :S].float()
            wav_syn_s = wav_syn[:, :S].float()
            wav_syn_s.retain_grad()

            # Optional second independent seed draw for two-draw cross-seed diversity (only micro 0 to save VRAM!)
            wav_syn_2s = None
            if do_two_draw and micro == 0:
                seed_2 = seed_1 ^ 0x5A5A_1337
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    wav_syn_2 = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv, seed=seed_2)
                wav_syn_2s = wav_syn_2[:, :S].float()

            # 2. Discriminator update
            if use_disc:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    yr, yf, _, _ = disc(wav_gt_s, wav_syn_s.detach())
                    loss_d = hinge_disc_loss(yr, yf) / float(args.grad_accum)
                loss_d.backward()
                acc_d += float(loss_d.item())

            # 3. Primary speech reconstruction losses (ALL budgeted inside GradientShareBalancer!)
            l_mel = ms_mel_anchor(wav_syn_s, wav_gt_s)
            l_lvl4, logs_lvl4 = lvl4_loss(
                wav_gt_s,
                wav_syn_s,
                f0_hz,
                vuv,
                v4_aux=voc._last_v3_aux,
                anchor=voc._last_anchor,
                update_dual=(step >= 500 and micro == 0),
            )
            speech_terms: dict[str, torch.Tensor] = {
                "speech_mel": l_mel,
                "lvl4_phys": l_lvl4,
            }
            if use_disc:
                disc_ramp = 1.0 if (args.init_disc and os.path.exists(args.init_disc)) else min(1.0, max(0.05, (step - args.disc_start) / 1000.0))
                speech_balancer.shares["adv_fm"] = speech_balancer.base_shares["adv_fm"] * disc_ramp
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    _, yf_g, fm_r, fm_f = disc(wav_gt_s, wav_syn_s, no_grad_real=True)
                    l_adv, l_fm = hinge_gen_fm_loss(yf_g, fm_r, fm_f)
                speech_terms["adv_fm"] = 1.5 * l_adv + 3.0 * l_fm
                acc_adv += float(l_adv.item()) / float(args.grad_accum)

            if use_wavlm and (step % 2 == 0):
                w_ramp = 1.0 if (args.init_disc and os.path.exists(args.init_disc)) else min(1.0, max(0.05, (step - args.wavlm_start) / 1000.0))
                speech_balancer.shares["wavlm"] = speech_balancer.base_shares["wavlm"] * w_ramp
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type != "cpu")):
                    l_wlm = wavlm.feature_matching_loss(wav_gt_s, wav_syn_s)
                speech_terms["wavlm"] = l_wlm.float()
                acc_wlm += float(l_wlm.item()) / float(args.grad_accum)

            l_speech, _ = speech_balancer.combine(
                speech_terms,
                anchors={"wav_syn": wav_syn_s},
                step=step * args.grad_accum + micro,
            )
            # First step before balancer has measured: fall back to balanced raw sum
            if not l_speech.requires_grad:
                l_speech = 10.0 * l_mel + l_lvl4

            # 4. Auxiliary v5 Production Physics losses (HPL-v5 + VocalTract)
            l_hpl, hpl_logs = hpl_v5(
                wav_syn_s,
                wav_gt_s,
                vuv=vuv,
                y_pred_seed2=wav_syn_2s,
            )
            l_aux = l_hpl
            if tract_loss is not None:
                l_tr_out = tract_loss(wav_syn_s, wav_gt_s, vuv=vuv)
                l_tr = l_tr_out[0] if isinstance(l_tr_out, tuple) else l_tr_out
                l_aux = l_aux + 0.15 * l_tr
                acc_tract += float(l_tr.item()) / float(args.grad_accum)

            # 5. Single-Anchor PCGrad at wav_syn_s (guarantees cos >= 0 and ||g_aux'|| <= pcgrad_aux_cap * ||g_speech||)
            (g_speech_w,) = torch.autograd.grad(l_speech, wav_syn_s, retain_graph=True, allow_unused=True)
            (g_aux_w,) = torch.autograd.grad(l_aux, wav_syn_s, retain_graph=True, allow_unused=True)

            if g_speech_w is not None and g_aux_w is not None:
                g_aux_proj, pc_logs = pcgrad_project_single_anchor(
                    g_aux_w,
                    g_speech_w,
                    max_ratio=args.pcgrad_aux_cap,
                )
                # Inject exact combined gradient through wav_syn_s plus small head-side balancer & sparse burst term!
                g_comb = (g_speech_w + g_aux_proj).detach() / float(args.grad_accum)
                # Plosive burst sparsity ceiling: allow natural ~1.5-2.5% plosive bursts (zero penalty below 0.03; HPL-v5 guards 100 Hz clock!)
                aux_direct = (0.05 * l_bal) / float(args.grad_accum)
                if voc._last_v3_aux is not None and "b_depth" in voc._last_v3_aux:
                    bd = voc._last_v3_aux["b_depth"]
                    l_bd_sparse = F.relu(bd.mean() - 0.03) * 8.0
                    aux_direct = aux_direct + l_bd_sparse / float(args.grad_accum)
                if wav_syn_2s is not None:
                    (g_draw2,) = torch.autograd.grad(l_hpl, wav_syn_2s, retain_graph=True, allow_unused=True)
                else:
                    g_draw2 = None
                bwd_tensors = [wav_syn_s]
                bwd_grads = [g_comb]
                if g_draw2 is not None:
                    bwd_tensors.append(wav_syn_2s)  # type: ignore[arg-type]
                    bwd_grads.append((0.10 * g_draw2).detach() / float(args.grad_accum))
                if aux_direct.requires_grad:
                    bwd_tensors.append(aux_direct)
                    bwd_grads.append(torch.ones_like(aux_direct))
                torch.autograd.backward(bwd_tensors, bwd_grads)
                acc_cos += pc_logs["cos_aux_speech"] / float(args.grad_accum)
                acc_aux_rat += pc_logs["aux_ratio_post"] / float(args.grad_accum)
            else:
                loss_fallback = (l_speech + 0.25 * l_aux + 0.05 * l_bal) / float(args.grad_accum)
                loss_fallback.backward()

            if use_disc:
                for p in disc.parameters():
                    p.requires_grad_(True)

            acc_mel += float(l_mel.item()) / float(args.grad_accum)
            acc_hpl += float(l_hpl.item()) / float(args.grad_accum)
            acc_clock += float(hpl_logs.get("hpl_clock_texture", torch.zeros(())).item()) / float(args.grad_accum)
            w1_cur = 0.5 * (
                float(hpl_logs.get("w1_ms_4_8k", torch.zeros(())).item())
                + float(hpl_logs.get("w1_ms_8_12k", torch.zeros(())).item())
            )
            acc_w1 += w1_cur / float(args.grad_accum)
            acc_fric += float(hpl_logs.get("hpl_frication_48k", torch.zeros(())).item()) / float(args.grad_accum)
            acc_div += float(hpl_logs.get("hpl_two_draw_diversity", torch.zeros(())).item()) / float(args.grad_accum)
            acc_lvl4_r += float(logs_lvl4.get("val_gci_r", 0.0)) / float(args.grad_accum)

        # Optimizer steps
        if use_disc:
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            sched_d.step()
        torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
        opt_g.step()
        sched_g.step()

        # EMA update
        with torch.no_grad():
            ema_d = 0.995 if step < 1500 else 0.999
            for pe, p in zip(voc_ema.parameters(), voc.parameters()):
                pe.mul_(ema_d).add_(p, alpha=1.0 - ema_d)

        step += 1
        if step % 50 == 0 or step == 1:
            dt = time.time() - t0
            sps = max(1, step - start_step) / max(dt, 1e-3)
            rec = {
                "step": step,
                "l_mel": round(acc_mel, 4),
                "l_hpl": round(acc_hpl, 4),
                "clock": round(acc_clock, 4),
                "w1_ms": round(acc_w1, 3),
                "fric": round(acc_fric, 4),
                "div2": round(acc_div, 4),
                "tract": round(acc_tract, 4),
                "val_r": round(acc_lvl4_r, 3),
                "d_loss": round(acc_d, 4),
                "g_adv": round(acc_adv, 4),
                "wlm": round(acc_wlm, 4),
                "pc_cos": round(acc_cos, 3),
                "aux_rat": round(acc_aux_rat, 3),
                "sps": round(sps, 2),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"[S1-v5 {step:6d}/{args.steps}] mel={rec['l_mel']:.3f} hpl={rec['l_hpl']:.3f} "
                f"clk={rec['clock']:.3f} w1={rec['w1_ms']:.2f}ms fric={rec['fric']:.3f} "
                f"R={rec['val_r']:.3f} D={rec['d_loss']:.3f} adv={rec['g_adv']:.2f} "
                f"cos={rec['pc_cos']:+.2f} rat={rec['aux_rat']:.2f} | {sps:.2f} it/s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ck = {
                "step": step,
                "preset": args.preset,
                "cfg": cfg.to_dict(),
                "model": voc.state_dict(),
                "ema": voc_ema.state_dict(),
                "disc": disc.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "sched_g": sched_g.state_dict(),
                "sched_d": sched_d.state_dict(),
                "speech_balancer": speech_balancer.state_dict(),
                "hpl_trust": hpl_v5.trust.state_dict(),
            }
            torch.save(ck, out_dir / "vocos_v5_latest.pt")
            if step % (args.save_every * 2) == 0 or step == args.steps:
                torch.save(ck, out_dir / f"vocos_v5_step{step}.pt")
            print(f"  [Saved] {out_dir / 'vocos_v5_latest.pt'} (step {step})", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            try:
                ev = dump_dev_copy_synth_v5(
                    voc_ema,
                    str(cache_dir / "manifest_dev.jsonl"),
                    cache_dir,
                    wh,
                    out_dir / f"dev_step{step}",
                    device,
                )
                print(
                    f"  >>> [DEV L1 v5 step {step}] wav_l1={ev['dev_wav_l1']:.4f} | "
                    f"clkS={ev['dev_clock_s_4_8k']:.4f}/{ev['dev_clock_s_8_12k']:.4f} | "
                    f"pca8={ev['dev_pca8_4_8k']:.1f}%/{ev['dev_pca8_8_12k']:.1f}% | "
                    f"w1={ev['dev_w1_2ms']:.2f}ms | N_uv={ev['dev_n_erb_uv_4_12k']:.4f} | "
                    f"grid480={ev['dev_grid480_db']:.2f}dB | R={ev['dev_gci_r']:.3f}",
                    flush=True,
                )
            except Exception as exc:
                import traceback
                print(f"  [WARN] Dev copy-synth eval failed at step {step}: {exc}", flush=True)
                traceback.print_exc()

    log_f.close()
    print(f"[Stage1-v5] COMPLETE ({args.steps} steps in {(time.time() - t0) / 3600:.2f} h)!", flush=True)


if __name__ == "__main__":
    main()
