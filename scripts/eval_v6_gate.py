#!/usr/bin/env python3
"""Fail-Closed XSR v6.0.0 Certification Gate Runner (`eval_v6_gate.py`).

Scores Pure-Rust INT8 WAVs from an exported `xsr` binary + SafeTensors bundle across EVERY v6 release criterion:
  1. Suites rendered via Pure-Rust `xsr speak --prec int8`:
       - `test-153` (Jenny held-out test)
       - `dev-20` (2 independent seeds for cross-seed `two_draw` diversity)
       - `multi-30` (multi-sentence paragraphs for UTMOS22 & breath pairwise correlation)
       - `dev_clean100_cased` (LibriTTS-R / LibriSpeech cased OOD intelligibility)
       - `v5.0.0-complex` at BOTH `1.0x` AND `1.5x` speed (complex punctuation, numbers, multi-sentence pauses)
  2. Core quality & intelligibility:
       - `UTMOS22`: `test-153` (>= 4.30), `dev-20` (>= 4.35), `multi-30` (>= 4.25)
       - `Whisper-v3-turbo` WER: `test-153` (<= 2.25%), `dev_clean100_cased` (<= 2.50%),
         `v5.0.0-complex` 1.0x (<= 2.50%) & 1.5x (<= 3.50%)
       - `semiotic_1000` (100% pass) + `semiotic_v4` (100% pass)
       - `JPC-frozen` anti-Goodhart criterion (`p_human >= 0.65`)
  3. v6 Physics & Forensic Regression Gates:
       - `12 kHz` spectral ridge excess (`<= 1.50 dB` above smooth 9.5-11 & 13-14.5 kHz shoulders)
       - Breath pairwise spectral cosine correlation across `multi-30` (`<= 0.85`, breaking v5's 0.973!)
       - `1.5x` speed sentence pause median (`>= 140 ms`, fixing v5's 82 ms collapse!) & jitter stability
       - 30% frozen sentinel anti-Goodhart transfer ratio (`T >= 0.50`)
       - `audit_jenny_l0_v5`: 8-PC 10 ms capture, clock score S, 200 Hz env clock line, band-HNR, pause floor
       - `hvo5.transport`: 2 ms Smooth 1D W1 consonant temporal transport
       - `two_draw`: Cross-seed squared waveform cosine (`cos^2 <= 0.05` in 4-12 kHz)
  4. Pure-Rust Systems Contract:
       - `xsr verify` (SHA-256 manifest & SafeTensors integrity)
       - `--stdin == --text` 0-ULP SHA-256 parity
       - 1-core `xsr bench` (`RTFx >= 55.0x` configurable, `TTFA <= 15.0 ms`)

FAIL-CLOSED: Any missing, malformed, skipped-but-required, or failing gate exits non-zero (1).
Prints a formatted PASS/FAIL gate table and writes `hsi_v6_receipt.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import soundfile as sf
import soxr
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))

from audit_jenny_l0_v5 import audit_set
from eval_v5_gate import (
    _gate_entry,
    _read_mono_48k,
    _sha256_file,
    eval_semiotic_suites,
    eval_transport_pairs,
    eval_two_draw_cos_sq,
    eval_xsr_bench_1core,
    eval_xsr_verify,
    score_utmos22,
    score_whisper_wer,
)

SR = 48_000
DEFAULT_V6_CACHE_DIR = "/mnt/xbabe3-external/xsr/v6_studio/cache_jenny_48k"
DEFAULT_V6_SPLITS_JSON = "/mnt/xbabe3-external/xsr/v6_studio/refbank/splits_v6.json"

V5_COMPLEX_SUITE = [
    (
        "01-narrative",
        '"Did you lock the observatory?" Mara asked. Ellis held up the key, then stopped: a narrow ribbon of light moved beneath the door. '
        'Nobody spoke. Beyond the glass, something tapped twice against the brass telescope, waited, and tapped again. "That," she whispered, "wasn\'t the wind."',
    ),
    (
        "02-frication",
        "Silver grasses shivered beside the shallow estuary, their soft shadows shifting across the sand. "
        "Sylvia listened to the hiss of distant surf and the faint rustle of a fox slipping through the reeds. "
        "She answered in a whisper, letting the last small syllable settle into silence.",
    ),
    (
        "03-plosives",
        "Pack the black toolkit beside the battered copper bucket, but keep the brittle glass upright. "
        "Pete clicked the latch, tapped the brake, and dragged a cracked plank across the deck. "
        "Three quick knocks brought Greg back. The gate dropped shut with a clipped, abrupt thud.",
    ),
    (
        "04-prosody",
        "Are we leaving before sunrise, or after the ferry arrives? Before sunrise—no, wait, I meant after the first bell. "
        "Bring the blue folder, not the green one. You remembered the tickets, didn't you? Good. Then take a breath, count to three, and tell me what changed.",
    ),
    (
        "05-semiotics",
        "On December 9, 2026, at 7:35 a.m., the sensor reported −12.5 °C beside the northern gate. "
        "A 2.75 kg parcel cost $18.40 to ship, including a 7.5% surcharge. "
        "By 14:20, the crew had covered 3.6 km; only 25% of the reserve battery remained.",
    ),
    (
        "06-technical",
        "The CPU stayed cool while the USB microphone captured audio at 48 kHz. "
        "Our HTTPS request returned HTTP 503, so the API client saved its JSON response and waited. "
        "Before restarting the service, compare the SHA-256 digest with the signed release record, then check the cable again.",
    ),
    (
        "07-heteronyms",
        "Please record the record before we present the present to our guest. "
        "The wind may wind the loose ribbon around the rail. "
        "Lead the team away from the lead pipe, and give me a minute to inspect that minute crack. "
        "Context should guide each word toward its intended meaning.",
    ),
    (
        "08-oov",
        "Niamh and Siobhan met Xochitl near Quetzaltenango before traveling toward Eyjafjallajökull. "
        "Their field notebook described bioluminescence, chrysanthemum pollen, and the piezoelectric response of quartz. "
        "Professor Szymon added a careful note about anisotropy, then asked whether the unfamiliar names sounded as vivid aloud as they looked on paper.",
    ),
    (
        "09-punctuation",
        'The note contained three instructions: close the window; label the samples; leave a light on. '
        'Anna added a fourth (in unusually tiny writing)—check the attic. '
        '"Read the whole list," she said, "before you hurry upstairs." '
        "Outside, the rain paused, resumed, and finally softened to a steady murmur.",
    ),
    (
        "10-continuity",
        "At dawn, Leila found the lighthouse dark and a paper boat resting on its lowest step. Inside lay a tiny brass key.\n\n"
        '"You came back," said Tomas from the doorway. He carried the lamp they had repaired together the previous winter.\n\n'
        "Leila turned the key in the cabinet, lifted out the missing lens, and held it toward the pale horizon. The glass caught a thread of gold.\n\n"
        "Together they climbed the stairs. When the lamp finally shone, a distant fishing boat answered with one clear bell.",
    ),
]


def _run_xsr_speak_v6(
    xsr_bin: str,
    model: str,
    text: str,
    out_wav: Path,
    *,
    prec: str = "int8",
    seed: int = 1234,
    speed: float = 1.0,
) -> None:
    cmd = [
        xsr_bin, "speak", "--model", model, "--prec", prec,
        "--text", text, "--seed", str(seed), "-o", str(out_wav),
    ]
    if abs(float(speed) - 1.0) > 1e-4:
        cmd += ["--speed", f"{float(speed):.3f}"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def measure_12khz_ridge_db(wavs: list[np.ndarray], sr: int = SR, n_fft: int = 2048, hop: int = 480) -> dict[str, float | None]:
    """Measure narrowband 11.5-12.5 kHz spectral ridge excess (dB) over 9.5-11.0 & 13.0-14.5 kHz shoulders."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ridge_m = (freqs >= 11_500.0) & (freqs <= 12_500.0)
    sh_lo = (freqs >= 9_500.0) & (freqs < 11_000.0)
    sh_hi = (freqs > 13_000.0) & (freqs <= 14_500.0)
    win = np.hanning(n_fft).astype(np.float64)
    vals: list[float] = []
    for y in wavs:
        if len(y) < n_fft * 2:
            continue
        n_f = 1 + (len(y) - n_fft) // hop
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for i in range(n_f):
            seg = y[i * hop : i * hop + n_fft].astype(np.float64) * win
            sp = np.fft.rfft(seg)
            acc += sp.real * sp.real + sp.imag * sp.imag
        acc /= max(1, n_f)
        p_r = float(np.mean(acc[ridge_m])) + 1e-18
        p_s = 0.5 * (float(np.mean(acc[sh_lo])) + float(np.mean(acc[sh_hi]))) + 1e-18
        vals.append(10.0 * math.log10(p_r / p_s))
    if not vals:
        return {"ridge_12khz_median_db": None, "ridge_12khz_p90_db": None}
    return {
        "ridge_12khz_median_db": round(float(np.median(vals)), 3),
        "ridge_12khz_p90_db": round(float(np.percentile(vals, 90)), 3),
    }


def measure_breath_pairwise_corr(wavs: list[np.ndarray], sr: int = SR, hop: int = 480, n_fft: int = 2048) -> dict[str, Any]:
    """Detect inter-sentence breath segments across multi-sentence WAVs and measure pairwise spectral cosine.

    A breath segment is a contiguous 120-500 ms low-energy unvoiced aspiration span (between -52 dB and
    -24 dB relative to utterance speech peak, with spectral centroid >= 1.2 kHz).
    Returns median pairwise cosine similarity across detected breaths (v5 templated baseline: 0.973!).
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hi_m = (freqs >= 1000.0) & (freqs <= 10000.0)
    win = np.hanning(n_fft).astype(np.float64)
    breath_vecs: list[np.ndarray] = []

    for y in wavs:
        if len(y) < n_fft * 10:
            continue
        n_f = 1 + (len(y) - n_fft) // hop
        rms = np.zeros(n_f, dtype=np.float64)
        specs = np.zeros((n_f, int(hi_m.sum())), dtype=np.float64)
        cent = np.zeros(n_f, dtype=np.float64)
        for i in range(n_f):
            seg = y[i * hop : i * hop + n_fft].astype(np.float64)
            rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-18)
            sp = np.fft.rfft(seg * win)
            pw = sp.real * sp.real + sp.imag * sp.imag + 1e-18
            specs[i] = np.log(pw[hi_m])
            cent[i] = float(np.sum(freqs * pw) / np.sum(pw))
        peak_db = 20.0 * math.log10(float(np.percentile(rms, 95)) + 1e-12)
        db = 20.0 * np.log10(rms + 1e-12) - peak_db
        # Candidate breath frames: quiet but above silence floor (-52..-22 dB rel peak) + noisy/fricative centroid
        is_br = (db >= -52.0) & (db <= -22.0) & (cent >= 1100.0)
        # Extract contiguous runs of 12..55 frames (120..550 ms)
        i = 0
        while i < n_f:
            if not is_br[i]:
                i += 1
                continue
            j = i
            while j < n_f and is_br[j]:
                j += 1
            if 12 <= (j - i) <= 55:
                v = specs[i:j].mean(axis=0)
                v = v - v.mean()
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    breath_vecs.append(v / nrm)
            i = j

    if len(breath_vecs) < 2:
        return {"n_breaths": len(breath_vecs), "pairwise_cos_median": None, "pairwise_cos_p90": None}
    M = np.stack(breath_vecs, axis=0)
    G = M @ M.T
    tri = G[np.triu_indices(len(breath_vecs), k=1)]
    return {
        "n_breaths": len(breath_vecs),
        "pairwise_cos_median": round(float(np.median(tri)), 4),
        "pairwise_cos_p90": round(float(np.percentile(tri, 90)), 4),
    }


def _extract_pauses_ms(y: np.ndarray, sr: int = SR, hop: int = 480) -> list[float]:
    """Detect internal speech pauses (contiguous quiet runs >= 60 ms between active speech regions)."""
    n_f = len(y) // hop
    if n_f < 20:
        return []
    frames = y[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    peak = float(np.percentile(rms, 95)) + 1e-12
    quiet = (20.0 * np.log10(rms / peak + 1e-12)) < -30.0
    # Strip leading & trailing silence
    act = np.where(~quiet)[0]
    if len(act) < 4:
        return []
    s0, s1 = int(act[0]), int(act[-1])
    pauses: list[float] = []
    i = s0
    while i <= s1:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j <= s1 and quiet[j]:
            j += 1
        dur_ms = (j - i) * (1000.0 * hop / sr)
        if dur_ms >= 60.0:
            pauses.append(dur_ms)
        i = j
    return pauses


def _cycle_level_jitter_pct(y: np.ndarray, sr: int = SR) -> float:
    """Actual pitch-synchronous cycle-level median jitter (%) via ``hvo6.source.cycle_perturbation``."""
    from xsr.hvo6.source import cycle_perturbation, log_f0_posterior

    if len(y) < int(0.25 * sr):
        return float("nan")
    with torch.no_grad():
        wt = torch.from_numpy(np.asarray(y, dtype=np.float32))
        post = log_f0_posterior(wt[None])
        f0 = 2.0 ** post["log2f0"][0]
        v = post["voicing"][0]
        cp = cycle_perturbation(wt, f0, v, sr=sr)
        if float(cp["n_cycles"].item()) >= 4.0:
            val = float(cp["jitter_med_pct"].item())
            if math.isfinite(val):
                return val
    return float("nan")


def measure_d1_sibilant_air_db(wavs: list[np.ndarray], sr: int = SR, n_fft: int = 2048, hop: int = 480) -> dict[str, float | None]:
    """D1: Sibilant upper-octave air energy ratio (12-20 kHz minus 4-12 kHz, dB) & 12-16/16-20 kHz shares."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    m_mid = (freqs >= 4_000.0) & (freqs < 12_000.0)
    m_air = (freqs >= 12_000.0) & (freqs < 20_000.0)
    m_12_16 = (freqs >= 12_000.0) & (freqs < 16_000.0)
    m_16_20 = (freqs >= 16_000.0) & (freqs < 20_000.0)
    win = np.hanning(n_fft).astype(np.float64)
    ratios_db: list[float] = []
    pct_12_16: list[float] = []
    pct_16_20: list[float] = []
    for y in wavs:
        if len(y) < n_fft * 4:
            continue
        n_f = 1 + (len(y) - n_fft) // hop
        p_tot = np.zeros(n_f, dtype=np.float64)
        p_mid = np.zeros(n_f, dtype=np.float64)
        p_air = np.zeros(n_f, dtype=np.float64)
        p_a1 = np.zeros(n_f, dtype=np.float64)
        p_a2 = np.zeros(n_f, dtype=np.float64)
        for i in range(n_f):
            seg = y[i * hop : i * hop + n_fft].astype(np.float64) * win
            sp = np.fft.rfft(seg)
            pw = sp.real * sp.real + sp.imag * sp.imag
            p_tot[i] = float(pw.sum()) + 1e-18
            p_mid[i] = float(pw[m_mid].sum()) + 1e-18
            p_air[i] = float(pw[m_air].sum()) + 1e-18
            p_a1[i] = float(pw[m_12_16].sum())
            p_a2[i] = float(pw[m_16_20].sum())
        # Select top-30% sibilant frames by 4-12 kHz energy above -45 dB rel peak
        pk = float(np.percentile(p_mid, 95)) + 1e-18
        sib = p_mid >= max(float(np.percentile(p_mid, 70)), pk * 10.0 ** (-4.5))
        if int(sib.sum()) >= 3:
            ratios_db.append(10.0 * math.log10(float(p_air[sib].mean()) / float(p_mid[sib].mean())))
            tot_s = float(p_tot[sib].sum())
            pct_12_16.append(100.0 * float(p_a1[sib].sum()) / tot_s)
            pct_16_20.append(100.0 * float(p_a2[sib].sum()) / tot_s)
    if not ratios_db:
        return {"sibilant_air_ratio_median_db": None, "air_12_16k_pct": None, "air_16_20k_pct": None}
    return {
        "sibilant_air_ratio_median_db": round(float(np.median(ratios_db)), 3),
        "air_12_16k_pct": round(float(np.median(pct_12_16)), 4),
        "air_16_20k_pct": round(float(np.median(pct_16_20)), 5),
    }


def measure_d3_stop_release(wavs: list[np.ndarray], sr: int = SR, soft_db: float = 1.0) -> dict[str, Any]:
    """D3: Stop-release sharpness ``rise20_ms`` (soft dwell between +6 and +26 dB) and ``pre_echo_db``."""
    from xsr.hvo6.events import detect_onsets, fast_envelope_db

    rises: list[float] = []
    pre_echos: list[float] = []
    with torch.no_grad():
        for y in wavs:
            if len(y) < int(0.25 * sr):
                continue
            wt = torch.from_numpy(np.asarray(y, dtype=np.float32))[None]
            on = detect_onsets(wt)
            pos = on["positions"][0][on["valid"][0]]
            if pos.numel() == 0:
                continue
            L = fast_envelope_db(wt, 1500.0)[0]
            ok = (pos > 2400) & (pos + 1000 < L.numel())
            pos = pos[ok]
            if pos.numel() == 0:
                continue
            seg = L[pos[:, None] + torch.arange(-480, 720)[None]]
            floor = L[pos[:, None] + torch.arange(-2160, -960)[None]].mean(-1)
            pre = L[pos[:, None] + torch.arange(-720, -192)[None]].mean(-1) - floor
            above = seg >= (floor[:, None] + 26.0)
            t26 = torch.where(above.any(-1), above.float().argmax(-1), torch.full_like(pos, seg.shape[1] - 49))
            tgrid = torch.arange(seg.shape[1])[None]
            wwin = (tgrid <= (t26[:, None] + 48)).float()
            lo = torch.sigmoid((seg - (floor[:, None] + 6.0)) / soft_db)
            hi = torch.sigmoid((seg - (floor[:, None] + 26.0)) / soft_db)
            rise = (lo * (1.0 - hi) * wwin).sum(-1) / (float(sr) / 1000.0)
            rises.extend(float(v) for v in rise.tolist() if math.isfinite(float(v)))
            pre_echos.extend(float(v) for v in pre.tolist() if math.isfinite(float(v)))
    return {
        "n_releases": len(rises),
        "rise20_median_ms": round(float(np.median(rises)), 3) if rises else None,
        "pre_echo_median_db": round(float(np.median(pre_echos)), 3) if pre_echos else None,
    }


def measure_d7_true_peak_ceiling(
    wavs: list[np.ndarray],
    sr: int = SR,
    *,
    ceiling_dbfs: float = -1.5,
    margin_db: float = 1.0,
) -> dict[str, Any]:
    """D7: 4x oversampled true-peak ceiling contact count (samples within ``margin_db`` of ``ceiling_dbfs``)."""
    thr = 10.0 ** ((ceiling_dbfs - margin_db) / 20.0)
    per_file_contacts: list[int] = []
    max_tp_dbfs: list[float] = []
    for y in wavs:
        if len(y) < 32:
            continue
        y32 = np.asarray(y, dtype=np.float32)
        os4 = soxr.resample(y32, sr, sr * 4, quality="HQ")
        pk = float(np.max(np.abs(os4)))
        max_tp_dbfs.append(20.0 * math.log10(max(pk, 1e-12)))
        # Count sample-rate-equivalent contacts (4x contacts / 4) and raw sample contacts
        n_c = int(np.sum(np.abs(y32) >= thr))
        n_tp = int(math.ceil(int(np.sum(np.abs(os4) >= thr)) / 4.0))
        per_file_contacts.append(max(n_c, n_tp))
    if not per_file_contacts:
        return {"threshold_dbfs": ceiling_dbfs - margin_db, "max_contacts_per_file": None, "total_contacts": 0, "max_true_peak_dbfs": None}
    return {
        "threshold_dbfs": round(ceiling_dbfs - margin_db, 2),
        "max_contacts_per_file": int(max(per_file_contacts)),
        "total_contacts": int(sum(per_file_contacts)),
        "max_true_peak_dbfs": round(float(max(max_tp_dbfs)), 3),
    }


def run_corruption_bank_audit(ref_wav: np.ndarray, sr: int = SR) -> dict[str, Any]:
    """Run all 14 CorruptionBank localized probes (16 variants) against the active hvo6 + ERB objective."""
    from xsr.hvo6 import AperiodicityAwareERBSpectralLoss, CorruptionBank, Hvo6WaveformFamilySuite

    y = np.asarray(ref_wav, dtype=np.float64)
    # Trim to <= 3.0s for fast deterministic audit
    max_n = int(3.0 * sr)
    if y.size > max_n:
        y = y[:max_n]
    ref_t = torch.from_numpy(y.astype(np.float32))[None]
    erb = AperiodicityAwareERBSpectralLoss(sr=sr).eval()
    suite = Hvo6WaveformFamilySuite(sr=sr, enforce_sentinel_split=True, use_twin_view=False).eval()

    @torch.no_grad()
    def _score(cand_np: np.ndarray) -> float:
        ct = torch.from_numpy(np.asarray(cand_np, dtype=np.float32))[None]
        L = min(ct.shape[-1], ref_t.shape[-1])
        c_s, r_s = ct[:, :L], ref_t[:, :L]
        l_e, _ = erb(c_s, r_s)
        fams, _ = suite(c_s, r_s)
        tot = float(l_e.item()) + sum(float(v.item()) for v in fams.values())
        # Collapsed-pause shortens waveform; include duration mismatch penalty
        if abs(ct.shape[-1] - ref_t.shape[-1]) > 0:
            tot += abs(ct.shape[-1] - ref_t.shape[-1]) / float(sr)
        return tot

    bank = CorruptionBank(sr=sr, seed=937)
    sens = bank.sensitivity(_score, y, margin=1e-6)
    n_total = len(sens)
    n_sens = sum(1 for v in sens.values() if v["insensitive"] == 0.0)
    return {
        "n_probes": n_total,
        "n_sensitive": n_sens,
        "sensitive_fraction": round(float(n_sens) / max(float(n_total), 1.0), 4),
        "probes": {k: {"delta": round(float(v["delta"]), 6), "insensitive": bool(v["insensitive"])} for k, v in sens.items()},
    }


def check_track_a_structural_invariance(
    model_dir: str | Path,
    ref_bundle_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify Track A frozen v5 structural graph invariance (arch.json topology + optional SafeTensors shape parity)."""
    mdir = Path(model_dir)
    arch_p = mdir / "arch.json"
    if not arch_p.is_file():
        return {"checked": False, "is_track_a": False, "pass": False, "reasons": ["missing arch.json"]}
    arch = json.loads(arch_p.read_text(encoding="utf-8"))
    schema = str(arch.get("schema", ""))
    is_track_a = (schema == "xsr.bundle/v5")
    reasons: list[str] = []
    if is_track_a:
        voc = arch.get("vocos") or {}
        ac = arch.get("acoustic") or {}
        if int(voc.get("d_model", -1)) != 256:
            reasons.append(f"vocos.d_model={voc.get('d_model')} != 256")
        if int(voc.get("n_erb_noise", -1)) != 96:
            reasons.append(f"vocos.n_erb_noise={voc.get('n_erb_noise')} != 96")
        if bool(voc.get("source_true_v6", False)):
            reasons.append("vocos.source_true_v6 must be absent/False on Track A")
        if int((ac.get("decoder") or {}).get("ffn_mult", -1)) != 4:
            reasons.append(f"acoustic.decoder.ffn_mult={(ac.get('decoder') or {}).get('ffn_mult')} != 4")
        if int(ac.get("flow_dim", -1)) != 192:
            reasons.append(f"acoustic.flow_dim={ac.get('flow_dim')} != 192")
        if bool(ac.get("learned_rate_elastic", False)):
            reasons.append("acoustic.learned_rate_elastic must be absent/False on Track A")

    if ref_bundle_dir is not None and str(ref_bundle_dir).strip():
        rdir = Path(ref_bundle_dir)
        from safetensors import safe_open
        for fname in ("acoustic.fp32.safetensors", "vocos.fp32.safetensors"):
            pa, pb = mdir / fname, rdir / fname
            if not pa.is_file() or not pb.is_file():
                reasons.append(f"missing {fname} for Track A ref comparison")
                continue
            with safe_open(str(pa), framework="pt") as fa, safe_open(str(pb), framework="pt") as fb:
                ka, kb = sorted(fa.keys()), sorted(fb.keys())
                if ka != kb:
                    reasons.append(f"{fname}: key mismatch ({len(ka)} vs {len(kb)})")
                else:
                    for k in ka:
                        sa = tuple(fa.get_slice(k).get_shape())
                        sb = tuple(fb.get_slice(k).get_shape())
                        if sa != sb:
                            reasons.append(f"{fname}:{k} shape {sa} != {sb}")
                            break
    return {
        "checked": True,
        "schema": schema,
        "is_track_a": is_track_a,
        "ref_bundle_dir": str(ref_bundle_dir) if ref_bundle_dir else None,
        "pass": len(reasons) == 0,
        "reasons": reasons,
    }


def measure_speed15x_pause_and_jitter(
    wavs_1x: list[np.ndarray],
    wavs_15x: list[np.ndarray],
    sr: int = SR,
) -> dict[str, Any]:
    """Audit 1.5x speaking-rate accuracy, sentence pause preservation (fixes 82 ms collapse!), & cycle-level jitter."""
    pauses_1x: list[float] = []
    pauses_15x: list[float] = []
    rate_ratios: list[float] = []
    jit_1x: list[float] = []
    jit_15x: list[float] = []

    for w1, w15 in zip(wavs_1x, wavs_15x):
        pauses_1x.extend(_extract_pauses_ms(w1, sr=sr))
        pauses_15x.extend(_extract_pauses_ms(w15, sr=sr))
        if len(w15) > 0:
            rate_ratios.append(float(len(w1)) / float(len(w15)))
        j1 = _cycle_level_jitter_pct(w1, sr=sr)
        j15 = _cycle_level_jitter_pct(w15, sr=sr)
        if math.isfinite(j1):
            jit_1x.append(j1)
        if math.isfinite(j15):
            jit_15x.append(j15)

    j_ratio = (float(np.median(jit_15x)) / max(float(np.median(jit_1x)), 1e-6)) if (jit_1x and jit_15x) else None
    return {
        "n_utts": len(wavs_15x),
        "pause_1x_median_ms": round(float(np.median(pauses_1x)), 1) if pauses_1x else None,
        "pause_15x_median_ms": round(float(np.median(pauses_15x)), 1) if pauses_15x else None,
        "n_pauses_15x": len(pauses_15x),
        "effective_speed_median": round(float(np.median(rate_ratios)), 3) if rate_ratios else None,
        "cycle_jitter_1x_med_pct": round(float(np.median(jit_1x)), 4) if jit_1x else None,
        "cycle_jitter_15x_med_pct": round(float(np.median(jit_15x)), 4) if jit_15x else None,
        "jitter_15x_to_1x_ratio": round(j_ratio, 3) if j_ratio is not None else None,
    }


def load_sentinel_transfer_ratio(sentinel_receipt_path: str) -> dict[str, Any]:
    """Read 30% frozen-sentinel anti-Goodhart transfer ratio `T = delta_sentinel / delta_active`.

    Prefers the conservative worst-family ``transfer_ratio_min`` over aggregate ``transfer_ratio``
    so fail-closed gating cannot hide a single-family Goodhart collapse behind a mean.
    """
    if not sentinel_receipt_path or not os.path.exists(sentinel_receipt_path):
        return {
            "source": None,
            "source_key": None,
            "transfer_ratio": None,
            "transfer_ratio_min": None,
            "sentinel_fraction": 0.30,
        }
    data = json.loads(Path(sentinel_receipt_path).read_text(encoding="utf-8"))
    ratio = None
    source_key = None
    for key in ("transfer_ratio_min", "transfer_ratio", "sentinel_transfer_ratio"):
        raw = data.get(key)
        if raw is None:
            continue
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            ratio = parsed
            source_key = key
            break
    raw_min = data.get("transfer_ratio_min")
    try:
        parsed_min = float(raw_min) if raw_min is not None and math.isfinite(float(raw_min)) else None
    except (TypeError, ValueError):
        parsed_min = None
    return {
        "source": sentinel_receipt_path,
        "source_key": source_key,
        "transfer_ratio": round(ratio, 4) if ratio is not None else None,
        "transfer_ratio_min": round(parsed_min, 4) if parsed_min is not None else None,
        "sentinel_fraction": float(data.get("sentinel_fraction", 0.30)),
        "n_active": data.get("n_active"),
        "n_sentinel": data.get("n_sentinel"),
    }


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _valid_ci95_or_none(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        return None
    lo = _finite_float_or_none(val[0])
    hi = _finite_float_or_none(val[1])
    if lo is None or hi is None or lo > hi:
        return None
    return [round(lo, 6), round(hi, 6)]


def load_v6_eval_splits_rows(
    cache_dir: str | Path,
    *,
    splits_json: str | Path | None = DEFAULT_V6_SPLITS_JSON,
    splits_sha256: str = "",
    subset: str = "locked_test",
    allow_unsplit_smoke: bool = False,
    max_test: int = 153,
    max_dev: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load Jenny eval manifests enforcing fail-closed ``splits_v6.json`` (``locked_test`` or ``model_select``)."""
    if subset not in ("locked_test", "model_select"):
        raise ValueError(f"Fail-closed: unsupported eval subset {subset!r} (expected 'locked_test' or 'model_select')")

    cdir = Path(cache_dir)
    test_manifest = cdir / "manifest_test.jsonl"
    dev_manifest = cdir / "manifest_dev.jsonl"
    if not test_manifest.exists() or not dev_manifest.exists():
        raise FileNotFoundError(f"missing manifest_test.jsonl or manifest_dev.jsonl in {cdir}")

    raw_test_rows = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_dev_rows = [json.loads(l) for l in dev_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    sp_str = str(splits_json).strip() if splits_json is not None else ""
    if not sp_str:
        if not allow_unsplit_smoke:
            raise ValueError(
                "Fail-closed: --splits-json splits_v6.json is required to enforce locked splits "
                "(pass --allow-unsplit-smoke ONLY for synthetic unit smoke tests)."
            )
        selected_smoke = raw_dev_rows[:max_test] if subset == "model_select" else raw_test_rows[:max_test]
        return (
            selected_smoke,
            raw_dev_rows[:max_dev],
            {
                "enforced": False,
                "allow_unsplit_smoke": True,
                "eval_split": subset,
                "splits_json": None,
                "manifest_sha256": None,
                "test_153_count": len(selected_smoke),
                "eval_uids_selected": len(selected_smoke),
                "zero_train_leakage": None,
            },
        )

    from xsr.hvo6.splits import load_and_verify_splits

    payload = load_and_verify_splits(sp_str, expected_sha256=splits_sha256.strip() or None)
    splits = payload["splits"]
    train_uids = set(splits["train"])
    locked_test_uids = set(splits["locked_test"])
    model_select_uids = list(splits.get("model_select") or [])
    excluded_dup_uids = {
        str(r["uid"])
        for r in (payload.get("excluded_cross_split_text_duplicates") or [])
        if isinstance(r, dict) and r.get("uid")
    }

    lts = payload.get("locked_test_subsets") or {}
    test_153_uids = lts.get("test_153_uids")
    if not isinstance(test_153_uids, list) or len(test_153_uids) == 0:
        raise ValueError(f"Fail-closed: missing non-empty locked_test_subsets.test_153_uids in {sp_str}")
    if len(set(test_153_uids)) != len(test_153_uids):
        raise ValueError(f"Fail-closed: duplicate UIDs in locked_test_subsets.test_153_uids ({sp_str})")
    test_153_set = set(test_153_uids)
    not_in_locked = test_153_set - locked_test_uids
    if not_in_locked:
        raise ValueError(
            f"Fail-closed: {len(not_in_locked)} test_153_uids are not in splits.locked_test "
            f"(e.g. {sorted(not_in_locked)[:5]})"
        )
    leaked_t153 = test_153_set & (train_uids | excluded_dup_uids)
    if leaked_t153:
        raise ValueError(
            f"Fail-closed: {len(leaked_t153)} test_153_uids leaked into train/excluded duplicates "
            f"(e.g. {sorted(leaked_t153)[:5]})"
        )

    if not model_select_uids:
        raise ValueError(f"Fail-closed: missing non-empty splits.model_select in {sp_str}")
    if len(set(model_select_uids)) != len(model_select_uids):
        raise ValueError(f"Fail-closed: duplicate UIDs in splits.model_select ({sp_str})")
    model_select_set = set(model_select_uids)
    ms_overlap_locked = model_select_set & (locked_test_uids | test_153_set)
    if ms_overlap_locked:
        raise ValueError(
            f"Fail-closed (RT-52): {len(ms_overlap_locked)} model_select UIDs overlap locked_test/test_153 "
            f"(e.g. {sorted(ms_overlap_locked)[:5]})"
        )
    ms_leaked = model_select_set & (train_uids | excluded_dup_uids)
    if ms_leaked:
        raise ValueError(
            f"Fail-closed (RT-52): {len(ms_leaked)} model_select UIDs leaked into train/excluded duplicates "
            f"(e.g. {sorted(ms_leaked)[:5]})"
        )

    # Reject any cache manifest that leaks training UIDs (e.g. stale v5 cache mismatch)
    test_by_uid: dict[str, dict[str, Any]] = {}
    for row in raw_test_rows:
        uid = str(row["uid"])
        if uid in train_uids or uid in excluded_dup_uids:
            raise ValueError(f"Fail-closed: cache manifest_test.jsonl leaked train/excluded UID {uid!r} ({cdir})")
        test_by_uid[uid] = row

    dev_by_uid: dict[str, dict[str, Any]] = {}
    for row in raw_dev_rows:
        uid = str(row["uid"])
        if uid in train_uids or uid in excluded_dup_uids:
            raise ValueError(f"Fail-closed: cache manifest_dev.jsonl leaked train/excluded UID {uid!r} ({cdir})")
        dev_by_uid[uid] = row

    if subset == "model_select":
        all_non_train = {**test_by_uid, **dev_by_uid}
        missing_ms = [u for u in model_select_uids if u not in all_non_train]
        if missing_ms:
            raise ValueError(
                f"Fail-closed (RT-52): {len(missing_ms)}/{len(model_select_uids)} model_select UIDs missing from "
                f"{dev_manifest}/{test_manifest} (e.g. {missing_ms[:5]})"
            )
        target_uids = model_select_uids
        ordered_eval_rows = [all_non_train[u] for u in model_select_uids]
    else:
        missing_test = [u for u in test_153_uids if u not in test_by_uid]
        if missing_test:
            raise ValueError(
                f"Fail-closed: {len(missing_test)}/{len(test_153_uids)} locked test_153_uids missing from "
                f"{test_manifest} (e.g. {missing_test[:5]})"
            )
        target_uids = test_153_uids
        ordered_eval_rows = [test_by_uid[u] for u in test_153_uids]

    allowed_dev_order = list(splits["model_select"]) + list(splits["controller_dev"])
    ordered_dev_rows = [dev_by_uid[u] for u in allowed_dev_order if u in dev_by_uid]
    if not ordered_dev_rows:
        raise ValueError(
            f"Fail-closed: 0 dev rows in {dev_manifest} matched splits.model_select/controller_dev"
        )

    uid_list_sha = hashlib.sha256(("\n".join(target_uids) + "\n").encode("utf-8")).hexdigest()
    t153_sha = hashlib.sha256(("\n".join(test_153_uids) + "\n").encode("utf-8")).hexdigest()
    audit = {
        "enforced": True,
        "allow_unsplit_smoke": False,
        "eval_split": subset,
        "splits_json": str(Path(sp_str).resolve()),
        "manifest_sha256": payload["manifest_sha256"],
        "eval_uids_total": len(target_uids),
        "eval_uids_selected": len(ordered_eval_rows[:max_test]),
        "eval_uids_sha256": uid_list_sha,
        "disjoint_from_locked_test": bool(subset == "model_select" and model_select_set.isdisjoint(locked_test_uids | test_153_set)),
        "test_153_total": len(test_153_uids),
        "test_153_selected": len(ordered_eval_rows[:max_test]) if subset == "locked_test" else 0,
        "dev_selected": len(ordered_dev_rows[:max_dev]),
        "test_153_uids_sha256": t153_sha,
        "zero_train_leakage": True,
    }
    return ordered_eval_rows[:max_test], ordered_dev_rows[:max_dev], audit


def load_v3_superloss_receipt(v3_receipt_path: str) -> dict[str, Any] | None:
    """Load an optional `/v3` Super-Loss benchmark receipt (`xsr.tts_benchmark_entry/v6`)."""
    if not v3_receipt_path or not str(v3_receipt_path).strip():
        return None
    p = Path(v3_receipt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Fail-closed: --v3-receipt not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    sl = raw.get("v6_super_loss") if isinstance(raw.get("v6_super_loss"), dict) else raw
    formula_version = str(sl.get("formula_version") or "")
    composite_score = _finite_float_or_none(sl.get("composite_score"))
    composite_ci95 = _valid_ci95_or_none(sl.get("composite_ci95"))
    heldout_score = _finite_float_or_none(sl.get("heldout_composite_score"))
    heldout_ci95 = _valid_ci95_or_none(sl.get("heldout_ci95"))

    sent = raw.get("anti_goodhart_sentinel") if isinstance(raw.get("anti_goodhart_sentinel"), dict) else {}
    econ = raw.get("economics") if isinstance(raw.get("economics"), dict) else {}
    energy_mj = _finite_float_or_none(econ.get("energy_mj_per_audio_sec"))
    energy_j = round(energy_mj / 1000.0, 6) if energy_mj is not None else None

    eval_split = raw.get("eval_split") or sl.get("eval_split")
    return {
        "source_path": str(p.resolve()),
        "source_sha256": _sha256_file(p),
        "engine_id": raw.get("engine_id"),
        "schema_version": raw.get("schema_version"),
        "eval_split": str(eval_split) if eval_split else None,
        "formula_version": formula_version,
        "formula_version_sha256": sl.get("formula_version_sha256"),
        "is_v3": formula_version == "xsr.hpl_v6_superloss/v3",
        "composite_score": round(composite_score, 6) if composite_score is not None else None,
        "composite_ci95": composite_ci95,
        "heldout_composite_score": round(heldout_score, 6) if heldout_score is not None else None,
        "heldout_ci95": heldout_ci95,
        "term_breakdown": sl.get("term_breakdown"),
        "receipt_sentinel_p_human": _finite_float_or_none(sent.get("frozen_sentinel_p_human")),
        "receipt_sentinel_version": sent.get("sentinel_version"),
        "receipt_sentinel_eval_protocol": sent.get("sentinel_eval_protocol"),
        "receipt_sentinel_out_of_sample": sent.get("sentinel_out_of_sample"),
        "energy_mj_per_audio_sec": round(energy_mj, 3) if energy_mj is not None else None,
        "joules_per_audio_sec_modelled": energy_j,
    }


def score_sentinel_common_v6_wavs(
    wav_paths: list[Path],
    sentinel_joblib: str,
    *,
    engine_id: str | None = None,
    workers: int = 1,
) -> dict[str, Any] | None:
    """Score candidate WAVs with frozen common-band ``sentinel_common_v6.joblib`` (RT-40 cross-fitted)."""
    if not sentinel_joblib or not str(sentinel_joblib).strip():
        return None
    p = Path(sentinel_joblib)
    if not p.is_file():
        raise FileNotFoundError(f"Fail-closed: --sentinel-joblib not found: {p}")
    from build_sentinel_common_v6 import score_wavs_sentinel_common

    res = score_wavs_sentinel_common(wav_paths, p, workers=workers, engine_id=engine_id or None)
    p_mean = _finite_float_or_none(res.get("p_human_mean"))
    p_med = _finite_float_or_none(res.get("p_human_median"))
    p_hgb = _finite_float_or_none(res.get("p_human_hgb_mean"))
    p_lr = _finite_float_or_none(res.get("p_human_lr_mean"))
    return {
        "joblib_path": str(p.resolve()),
        "joblib_sha256": _sha256_file(p),
        "engine_id": engine_id or None,
        "n": int(res.get("n", 0)),
        "p_human_mean": round(p_mean, 5) if p_mean is not None else None,
        "p_human_median": round(p_med, 5) if p_med is not None else None,
        "p_human_hgb_mean": round(p_hgb, 5) if p_hgb is not None else None,
        "p_human_lr_mean": round(p_lr, 5) if p_lr is not None else None,
        "sentinel_version": res.get("sentinel_version"),
        "sentinel_eval_protocol": res.get("sentinel_eval_protocol"),
        "sentinel_out_of_sample": bool(res.get("sentinel_out_of_sample", False)),
        "sentinel_instrument_stats": res.get("sentinel_instrument_stats"),
    }


def print_v6_gate_table(gates: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 98)
    print(f"{'V6 GATE':40s} | {'STATUS':7s} | {'OBSERVED':18s} | {'THRESHOLD'}")
    print("-" * 98)
    for g in gates:
        obs = "MISSING" if g["observed"] is None else str(g["observed"])
        print(f"{g['gate']:40s} | {g['status']:7s} | {obs:18s} | {g['threshold']}")
    print("=" * 98)
    all_pass = all(g["status"] == "PASS" for g in gates)
    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    print(f"XSR v6.0.0 CERTIFICATION GATE: {'PASS' if all_pass else 'FAIL'} ({n_pass}/{len(gates)} passed)\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xsr-bin", required=True, help="Path to exported Pure-Rust `xsr` CLI binary")
    ap.add_argument("--model", required=True, help="Path to exported Pure-Rust SafeTensors bundle directory")
    ap.add_argument("--cache-dir", default=DEFAULT_V6_CACHE_DIR)
    ap.add_argument("--splits-json", default=DEFAULT_V6_SPLITS_JSON, help="Verified splits_v6.json enforcing exact locked splits (zero v5 cache leakage)")
    ap.add_argument("--splits-sha256", default="", help="Optional pinned manifest_sha256 for --splits-json")
    ap.add_argument(
        "--eval-split",
        default="locked_test",
        choices=["locked_test", "model_select"],
        help="Evaluation partition from splits_v6.json (RT-52: model_select for Track A/B selection; locked_test strictly for one-shot final report)",
    )
    ap.add_argument("--allow-unsplit-smoke", action="store_true", help="Allow running without --splits-json ONLY for synthetic unit smoke tests")
    ap.add_argument("--dev-clean100-json", default=str(REPO_ROOT / "docs" / "paper" / "data" / "prompts" / "dev_clean100_cased.json"))
    ap.add_argument("--out-dir", required=True, help="Output directory for renders and `hsi_v6_receipt.json`")
    ap.add_argument("--paired-wav-dir", default="", help="Optional vocoder-paired test WAV dir vs L0 for exact 2 ms W1")
    ap.add_argument("--jpc-frozen", default="", help="Path to sealed `jpc_frozen_v5.joblib` (or v6) anti-Goodhart auditor")
    ap.add_argument("--sentinel-receipt", default="", help="JSON receipt containing 30%% frozen-sentinel transfer_ratio_min")
    ap.add_argument("--v3-receipt", default="", help="Optional /v3 Super-Loss benchmark receipt JSON (xsr.tts_benchmark_entry/v6)")
    ap.add_argument("--sentinel-joblib", default="", help="Optional frozen sentinel_common_v6.joblib for cross-fitted common-band P(human)")
    ap.add_argument("--engine-id", default="", help="Optional engine_id for RT-40 cross-fitted sentinel routing (e.g. xsr_v6_0_0_int8)")
    ap.add_argument("--rust-encode-bin", default="")
    ap.add_argument("--prec", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--max-test", type=int, default=153)
    ap.add_argument("--max-dev", type=int, default=20)
    ap.add_argument("--max-multi", type=int, default=30)
    ap.add_argument("--max-clean100", type=int, default=100)
    ap.add_argument("--bench-iters", type=int, default=15)
    ap.add_argument("--min-rtfx", type=float, default=55.0)
    ap.add_argument("--max-ttfa-ms", type=float, default=15.0)
    ap.add_argument("--max-wer-test-pct", type=float, default=2.25)
    ap.add_argument("--max-wer-clean100-pct", type=float, default=2.50)
    ap.add_argument("--max-wer-complex1x-pct", type=float, default=2.50)
    ap.add_argument("--max-wer-complex15x-pct", type=float, default=3.50)
    ap.add_argument("--max-ridge-12khz-db", type=float, default=1.50)
    ap.add_argument("--max-breath-corr", type=float, default=0.85)
    ap.add_argument("--min-pause-15x-ms", type=float, default=140.0)
    ap.add_argument("--min-sentinel-transfer", type=float, default=0.50)
    ap.add_argument("--min-d1-air-db", type=float, default=-22.0)
    ap.add_argument("--max-d3-rise20-ms", type=float, default=4.5)
    ap.add_argument("--max-d3-pre-echo-db", type=float, default=2.5)
    ap.add_argument("--max-d7-ceiling-contacts", type=int, default=50)
    ap.add_argument("--run-corruption-audit", action="store_true", help="Run CorruptionBank 14-probe sanity verification")
    ap.add_argument("--track-a-ref-bundle", default="", help="Optional Track A v5 reference bundle dir for structural-invariance check")
    ap.add_argument("--whisper-model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--reuse-renders", action="store_true")
    ap.add_argument("--skip-whisper", action="store_true", help="Marks WER gates MISSING -> fails closed!")
    ap.add_argument("--skip-utmos", action="store_true", help="Marks UTMOS gates MISSING -> fails closed!")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    model_dir = Path(args.model)

    if not Path(args.xsr_bin).exists():
        print(f"ERROR: missing --xsr-bin {args.xsr_bin}", file=sys.stderr)
        return 2
    if not model_dir.is_dir():
        print(f"ERROR: missing --model directory {model_dir}", file=sys.stderr)
        return 2

    try:
        test_rows, dev_rows, splits_audit = load_v6_eval_splits_rows(
            cache_dir,
            splits_json=args.splits_json,
            splits_sha256=args.splits_sha256,
            subset=args.eval_split,
            allow_unsplit_smoke=args.allow_unsplit_smoke,
            max_test=args.max_test,
            max_dev=args.max_dev,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        v3_res = load_v3_superloss_receipt(args.v3_receipt)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: invalid --v3-receipt: {exc}", file=sys.stderr)
        return 2

    if args.sentinel_joblib and not Path(args.sentinel_joblib).is_file():
        print(f"ERROR: missing --sentinel-joblib {args.sentinel_joblib}", file=sys.stderr)
        return 2

    pool = test_rows + dev_rows
    multi_rows = []
    for i in range(0, min(len(pool) - 3, args.max_multi * 4), 4):
        txt = " ".join(pool[i + k]["text"].strip() for k in range(4))
        multi_rows.append({"uid": f"multi_{len(multi_rows):02d}", "text": txt})

    clean100_rows: list[dict[str, Any]] = []
    if args.dev_clean100_json and os.path.exists(args.dev_clean100_json):
        clean100_rows = json.loads(Path(args.dev_clean100_json).read_text(encoding="utf-8"))[: args.max_clean100]

    complex_rows = [{"uid": u, "text": t} for u, t in V5_COMPLEX_SUITE]

    def synth_group(name: str, rows: list[dict], *, seed_base: int = 1000, speed: float = 1.0) -> list[tuple[str, str, Path]]:
        gdir = out_dir / name
        gdir.mkdir(parents=True, exist_ok=True)
        items = []
        for idx, r in enumerate(rows):
            wp = gdir / f"{r['uid']}.wav"
            if not (args.reuse_renders and wp.exists()):
                _run_xsr_speak_v6(args.xsr_bin, args.model, r["text"], wp, prec=args.prec, seed=seed_base + idx, speed=speed)
            items.append((r["uid"], r["text"], wp))
        return items

    print(
        f"[Gate-v6] 1/10 Rendering Pure-Rust {args.prec.upper()} WAVs: test-{len(test_rows)}, dev-{len(dev_rows)} (2 seeds), "
        f"multi-{len(multi_rows)}, clean100-{len(clean100_rows)}, complex-{len(complex_rows)} (1.0x & 1.5x)...",
        flush=True,
    )
    test_items = synth_group("test_s0", test_rows, seed_base=1000)
    dev_items_s0 = synth_group("dev_s0", dev_rows, seed_base=2000)
    dev_items_s1 = synth_group("dev_s1", dev_rows, seed_base=9000)
    multi_items = synth_group("multi_s0", multi_rows, seed_base=3000)
    clean100_items = synth_group("dev_clean100", clean100_rows, seed_base=4000) if clean100_rows else []
    complex_1x_items = synth_group("complex_1x", complex_rows, seed_base=5000, speed=1.0)
    complex_15x_items = synth_group("complex_15x", complex_rows, seed_base=5000, speed=1.5)

    # 2. Pure-Rust xsr verify + --stdin == --text 0-ULP parity
    print("[Gate-v6] 2/10 Running `xsr verify` + `--stdin == --text` 0-ULP parity...", flush=True)
    verify_res = eval_xsr_verify(args.xsr_bin, args.model)
    p_txt = V5_COMPLEX_SUITE[0][1] + "\n\n" + V5_COMPLEX_SUITE[3][1]
    w_t, w_s = out_dir / "parity_text.wav", out_dir / "parity_stdin.wav"
    _run_xsr_speak_v6(args.xsr_bin, args.model, p_txt, w_t, prec=args.prec, seed=1234)
    subprocess.run(
        [args.xsr_bin, "stream", "--model", args.model, "--prec", args.prec, "--stdin", "--seed", "1234", "-o", str(w_s)],
        input=p_txt, text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sha_text, sha_stdin = _sha256_file(w_t), _sha256_file(w_s)
    stdin_eq_text = (sha_text is not None) and (sha_text == sha_stdin)

    # 3. 1-core xsr bench
    print(f"[Gate-v6] 3/10 Running 1-core `xsr bench` ({args.bench_iters} iters)...", flush=True)
    bench_res = eval_xsr_bench_1core(args.xsr_bin, args.model, iters=args.bench_iters, prec=args.prec)

    # 4. audit_jenny_l0_v5 + 12 kHz ridge + D1/D3/D7 forensic probes on test_s0 & complex
    print("[Gate-v6] 4/10 Running `audit_jenny_l0_v5`, 12 kHz ridge, & D1/D3/D7 forensic checks...", flush=True)
    test_wavs = [_read_mono_48k(p) for _, _, p in test_items[:80]]
    l0_audit = audit_set("candidate_v6_test", test_wavs)
    ridge_res = measure_12khz_ridge_db(test_wavs)

    # 5. Breath pairwise correlation on multi-30 + 1.5x pause/cycle-jitter + D1/D3/D7 on complex
    print("[Gate-v6] 5/10 Running multi-30 breath corr, 1.5x pause/cycle-jitter, & D1/D3/D7 probes...", flush=True)
    multi_wavs = [_read_mono_48k(p) for _, _, p in multi_items]
    breath_res = measure_breath_pairwise_corr(multi_wavs)
    c1x_wavs = [_read_mono_48k(p) for _, _, p in complex_1x_items]
    c15x_wavs = [_read_mono_48k(p) for _, _, p in complex_15x_items]
    speed15x_res = measure_speed15x_pause_and_jitter(c1x_wavs, c15x_wavs)
    d1_air_res = measure_d1_sibilant_air_db(c1x_wavs + test_wavs[:20])
    d3_stop_res = measure_d3_stop_release(c1x_wavs + test_wavs[:20])
    d7_ceil_res = measure_d7_true_peak_ceiling(c1x_wavs + c15x_wavs)
    track_a_res = check_track_a_structural_invariance(model_dir, args.track_a_ref_bundle or None)
    corruption_res = run_corruption_bank_audit(test_wavs[0], sr=SR) if (args.run_corruption_audit and test_wavs) else None

    # 6. hvo5.transport (2 ms W1) + two_draw cross-seed cos^2
    print("[Gate-v6] 6/10 Running 2 ms W1 consonant transport & two-draw cross-seed cos^2...", flush=True)
    two_draw_pairs = [(p0, p1) for (_, _, p0), (_, _, p1) in zip(dev_items_s0, dev_items_s1)]
    two_draw_res = eval_two_draw_cos_sq(two_draw_pairs)
    transport_pairs: list[tuple[Path, Path]] = []
    transport_mode = "paired_vocoder_vs_l0"
    if args.paired_wav_dir and os.path.isdir(args.paired_wav_dir):
        pdir = Path(args.paired_wav_dir)
        for r in test_rows[:80]:
            cand_p = pdir / f"{r['uid']}.wav"
            ref_raw = r.get("wav_path", "")
            ref_p = Path(ref_raw) if (ref_raw and os.path.exists(ref_raw)) else (cache_dir / "wav48" / r.get("split", "test") / f"{r['uid']}.flac")
            if cand_p.exists() and ref_p.exists():
                transport_pairs.append((cand_p, ref_p))
    else:
        transport_mode = "two_seed_tts_consistency"
        transport_pairs = two_draw_pairs
    transport_res = eval_transport_pairs(transport_pairs)
    transport_res["mode"] = transport_mode

    # 7. UTMOS22
    utmos_test = utmos_dev = utmos_multi = None
    if not args.skip_utmos:
        print("[Gate-v6] 7/10 Scoring UTMOS22 (test-153, dev-20, multi-30)...", flush=True)
        utmos_test = round(float(np.mean(score_utmos22([p for _, _, p in test_items], device=args.device))), 4)
        utmos_dev = round(float(np.mean(score_utmos22([p for _, _, p in dev_items_s0], device=args.device))), 4)
        utmos_multi = round(float(np.mean(score_utmos22([p for _, _, p in multi_items], device=args.device))), 4)

    # 8. Whisper-v3-turbo WER
    wer_test = wer_clean100 = wer_c1x = wer_c15x = None
    if not args.skip_whisper:
        print("[Gate-v6] 8/10 Scoring Whisper-v3-turbo WER (test-153, dev_clean100_cased, complex 1.0x & 1.5x)...", flush=True)
        wer_test, _ = score_whisper_wer(test_items, model_id=args.whisper_model, device=args.device)
        if clean100_items:
            wer_clean100, _ = score_whisper_wer(clean100_items, model_id=args.whisper_model, device=args.device)
        wer_c1x, _ = score_whisper_wer(complex_1x_items, model_id=args.whisper_model, device=args.device)
        wer_c15x, _ = score_whisper_wer(complex_15x_items, model_id=args.whisper_model, device=args.device)

    # 9. semiotic_v4 + semiotic_1000
    print("[Gate-v6] 9/10 Running `semiotic_v4` + `semiotic_1000`...", flush=True)
    semiotic_res = eval_semiotic_suites(model_dir / "lexicon.tsv", out_dir, rust_encode_bin=args.rust_encode_bin)

    # 10. JPC-frozen + 30% frozen sentinel transfer ratio + RFC §6.3 speed-invariance delta
    print("[Gate-v6] 10/10 Evaluating JPC-frozen, 1.0x vs 1.5x speed invariance, & 30% sentinel transfer...", flush=True)
    jpc_res = None
    jpc_speed_delta = None
    if args.jpc_frozen and os.path.exists(args.jpc_frozen):
        from build_v5_refbank import score_wavs_jpc_frozen
        jpc_res = score_wavs_jpc_frozen([p for _, _, p in test_items], args.jpc_frozen, workers=1)
        jpc_c1x = score_wavs_jpc_frozen([p for _, _, p in complex_1x_items], args.jpc_frozen, workers=1)
        jpc_c15x = score_wavs_jpc_frozen([p for _, _, p in complex_15x_items], args.jpc_frozen, workers=1)
        p1x = jpc_c1x.get("p_human_mean")
        p15x = jpc_c15x.get("p_human_mean")
        if p1x is not None and p15x is not None and math.isfinite(p1x) and math.isfinite(p15x):
            jpc_speed_delta = round(abs(float(p15x) - float(p1x)), 4)
    sentinel_res = load_sentinel_transfer_ratio(args.sentinel_receipt)
    sentinel_common_res = None
    if args.sentinel_joblib:
        sentinel_common_res = score_sentinel_common_v6_wavs(
            [p for _, _, p in test_items],
            args.sentinel_joblib,
            engine_id=args.engine_id or None,
            workers=1,
        )

    # ------------------------------------------------------------------
    # Fail-Closed v6 Gate Table
    # ------------------------------------------------------------------
    cap_4_8 = l0_audit["tile_8pc_capture_pct"]["4_8k"]
    cap_8_12 = l0_audit["tile_8pc_capture_pct"]["8_12k"]
    clk_4_8 = l0_audit["clock_score_S_median"]["4_8k"]
    clk_8_12 = l0_audit["clock_score_S_median"]["8_12k"]
    env200_4_8 = l0_audit["env_clock_prominence"]["4_8k"]["200hz_db"]
    env200_8_12 = l0_audit["env_clock_prominence"]["8_12k"]["200hz_db"]
    hnr_lo = l0_audit["band_hnr_median_db"].get("80_1000")
    hnr_hi = l0_audit["band_hnr_median_db"].get("6000_8000")
    pf_p50 = l0_audit["pause_floor_db"].get("p50")
    pf_sd = l0_audit["pause_floor_db"].get("sd")
    w1_4_8 = transport_res.get("w1_ms_4_8k")
    cos2_4_12 = two_draw_res.get("cos_sq_4_12k_med")
    r12_db = ridge_res.get("ridge_12khz_median_db")
    br_cos = breath_res.get("pairwise_cos_median")
    p15_ms = speed15x_res.get("pause_15x_median_ms")
    j15_rat = speed15x_res.get("jitter_15x_to_1x_ratio")
    d1_air = d1_air_res.get("sibilant_air_ratio_median_db")
    d3_rise = d3_stop_res.get("rise20_median_ms")
    d3_pre = d3_stop_res.get("pre_echo_median_db")
    d7_max_c = d7_ceil_res.get("max_contacts_per_file")
    s_tr = sentinel_res.get("transfer_ratio")
    p_h = jpc_res.get("p_human_mean") if jpc_res is not None else None

    w1_limit = 4.0 if transport_mode == "paired_vocoder_vs_l0" else 25.0

    gates = [
        # Core physics & v5 continuity
        _gate_entry("audit.tile_8pc_4_8k_pct", cap_4_8, "<= 35.0%", cap_4_8 <= 35.0),
        _gate_entry("audit.tile_8pc_8_12k_pct", cap_8_12, "<= 40.0%", cap_8_12 <= 40.0),
        _gate_entry("audit.clock_score_S_4_8k", clk_4_8, "<= 0.020", clk_4_8 <= 0.020),
        _gate_entry("audit.clock_score_S_8_12k", clk_8_12, "<= 0.025", clk_8_12 <= 0.025),
        _gate_entry("audit.env_200hz_4_8k_db", env200_4_8, "<= 2.0 dB", env200_4_8 <= 2.0),
        _gate_entry("audit.env_200hz_8_12k_db", env200_8_12, "<= 2.0 dB", env200_8_12 <= 2.0),
        _gate_entry("audit.band_hnr_80_1000_db", hnr_lo, ">= 15.0 dB", (hnr_lo >= 15.0) if hnr_lo is not None else None),
        _gate_entry("audit.band_hnr_6000_8000_db", hnr_hi, "<= -6.0 dB", (hnr_hi <= -6.0) if hnr_hi is not None else None),
        _gate_entry("audit.pause_floor_p50_db", pf_p50, "[-68.0, -44.0] dB", (-68.0 <= pf_p50 <= -44.0) if pf_p50 is not None else None),
        _gate_entry("audit.pause_floor_sd_db", pf_sd, ">= 4.0 dB", (pf_sd >= 4.0) if pf_sd is not None else None),
        _gate_entry(f"transport.w1_ms_4_8k ({transport_mode[:6]})", w1_4_8, f"<= {w1_limit:.1f} ms", (w1_4_8 <= w1_limit) if w1_4_8 is not None else None),
        _gate_entry("two_draw.cos_sq_4_12k", cos2_4_12, "<= 0.05", (cos2_4_12 <= 0.05) if cos2_4_12 is not None else None),
        # v6 Forensic Regression Fixes
        _gate_entry("v6.ridge_12khz_median_db", r12_db, f"<= {args.max_ridge_12khz_db:.2f} dB", (r12_db <= args.max_ridge_12khz_db) if r12_db is not None else None),
        _gate_entry("v6.breath_pairwise_cos_multi30", br_cos, f"<= {args.max_breath_corr:.2f} (v5: 0.973)", (br_cos <= args.max_breath_corr) if br_cos is not None else None),
        _gate_entry("v6.speed15x_pause_median_ms", p15_ms, f">= {args.min_pause_15x_ms:.0f} ms (v5: 82 ms)", (p15_ms >= args.min_pause_15x_ms) if p15_ms is not None else None),
        _gate_entry("v6.speed15x_cycle_jitter_ratio", j15_rat, "<= 1.35x", (j15_rat <= 1.35) if j15_rat is not None else None),
        _gate_entry("v6.d1_sibilant_air_ratio_db", d1_air, f">= {args.min_d1_air_db:.1f} dB", (d1_air >= args.min_d1_air_db) if d1_air is not None else None),
        _gate_entry("v6.d3_stop_rise20_ms", d3_rise, f"<= {args.max_d3_rise20_ms:.1f} ms", (d3_rise <= args.max_d3_rise20_ms) if d3_rise is not None else None),
        _gate_entry("v6.d3_stop_pre_echo_db", d3_pre, f"<= {args.max_d3_pre_echo_db:.1f} dB", (d3_pre <= args.max_d3_pre_echo_db) if d3_pre is not None else None),
        _gate_entry("v6.d7_ceiling_contacts_max", d7_max_c, f"<= {args.max_d7_ceiling_contacts} (v5: 421)", (d7_max_c <= args.max_d7_ceiling_contacts) if d7_max_c is not None else None),
        _gate_entry("v6.sentinel_30pct_transfer_ratio", s_tr, f">= {args.min_sentinel_transfer:.2f}", (s_tr >= args.min_sentinel_transfer) if s_tr is not None else None),
        _gate_entry("v6.jpc_frozen_p_human", p_h, ">= 0.65", (p_h >= 0.65) if (p_h is not None and math.isfinite(p_h)) else None),
        _gate_entry("v6.speed15x_p_human_delta", jpc_speed_delta, "<= 0.05", (jpc_speed_delta <= 0.05) if (jpc_speed_delta is not None and math.isfinite(jpc_speed_delta)) else None),
        # Quality & Intelligibility across all 5 suites
        _gate_entry("utmos22.test_153", utmos_test, ">= 4.30", (utmos_test >= 4.30) if utmos_test is not None else None),
        _gate_entry("utmos22.dev_20", utmos_dev, ">= 4.35", (utmos_dev >= 4.35) if utmos_dev is not None else None),
        _gate_entry("utmos22.multi_30", utmos_multi, ">= 4.25", (utmos_multi >= 4.25) if utmos_multi is not None else None),
        _gate_entry("whisper_v3_turbo.wer_test_153", wer_test, f"<= {args.max_wer_test_pct:.2f}%", (wer_test <= args.max_wer_test_pct) if wer_test is not None else None),
        _gate_entry("whisper_v3_turbo.wer_clean100", wer_clean100, f"<= {args.max_wer_clean100_pct:.2f}%", (wer_clean100 <= args.max_wer_clean100_pct) if wer_clean100 is not None else None),
        _gate_entry("whisper_v3_turbo.wer_complex_1x", wer_c1x, f"<= {args.max_wer_complex1x_pct:.2f}%", (wer_c1x <= args.max_wer_complex1x_pct) if wer_c1x is not None else None),
        _gate_entry("whisper_v3_turbo.wer_complex_15x", wer_c15x, f"<= {args.max_wer_complex15x_pct:.2f}%", (wer_c15x <= args.max_wer_complex15x_pct) if wer_c15x is not None else None),
        # Semiotics & Pure-Rust Contract
        _gate_entry("semiotic_v4.pass_100pct", semiotic_res.get("semiotic_v4_pass"), "True (100%)", bool(semiotic_res.get("semiotic_v4_pass"))),
        _gate_entry("semiotic_1000.pass_100pct", semiotic_res.get("semiotic_1000_pass"), "True (100%)", bool(semiotic_res.get("semiotic_1000_pass"))),
        _gate_entry("rust.xsr_verify", verify_res["pass"], "exit 0", bool(verify_res["pass"])),
        _gate_entry("rust.stdin_eq_text_0ulp", stdin_eq_text, "SHA-256 identical", bool(stdin_eq_text)),
        _gate_entry("bench_1core.rtfx_median", bench_res.get("rtfx_median"), f">= {args.min_rtfx:.1f}x RT", (bench_res["rtfx_median"] >= args.min_rtfx) if bench_res.get("rtfx_median") is not None else None),
        _gate_entry("bench_1core.ttfa_ms_median", bench_res.get("ttfa_ms_median"), f"<= {args.max_ttfa_ms:.1f} ms", (bench_res["ttfa_ms_median"] <= args.max_ttfa_ms) if bench_res.get("ttfa_ms_median") is not None else None),
    ]
    if splits_audit.get("enforced"):
        gates.append(_gate_entry(
            "v6.splits_test153_verified",
            f"{splits_audit['test_153_selected']}/{splits_audit['test_153_total']} (0 leak)",
            "splits_v6 locked test_153",
            bool(splits_audit.get("zero_train_leakage")),
        ))
    if v3_res is not None:
        v3_comp = v3_res.get("composite_score")
        v3_held = v3_res.get("heldout_composite_score")
        gates.append(_gate_entry(
            "v6.v3_superloss_composite",
            v3_comp,
            "finite (xsr.hpl_v6_superloss/v3)",
            bool(v3_res.get("is_v3") and v3_comp is not None),
        ))
        gates.append(_gate_entry(
            "v6.v3_heldout_subscore",
            v3_held,
            "finite (untrained heldout /v3)",
            bool(v3_res.get("is_v3") and v3_held is not None),
        ))
    if sentinel_common_res is not None:
        sc_ph = sentinel_common_res.get("p_human_mean")
        sc_oos = bool(sentinel_common_res.get("sentinel_out_of_sample"))
        gates.append(_gate_entry(
            "v6.sentinel_common_p_human",
            sc_ph,
            "finite OOS (sentinel_common_v6)",
            bool(sc_ph is not None and sc_oos),
        ))
    if track_a_res.get("is_track_a") or args.track_a_ref_bundle:
        gates.append(_gate_entry("v6.track_a_structural_invariance", track_a_res.get("pass"), "True", bool(track_a_res.get("pass"))))
    if corruption_res is not None:
        gates.append(_gate_entry(
            "v6.corruption_bank_14probe",
            f"{corruption_res['n_sensitive']}/{corruption_res['n_probes']}",
            ">= 75% sensitive",
            corruption_res["sensitive_fraction"] >= 0.75,
        ))

    overall_pass = all(g["status"] == "PASS" for g in gates)
    print_v6_gate_table(gates)
    if v3_res is not None or sentinel_common_res is not None:
        print("[Gate-v6] Optional /v3 Super-Loss & Cross-Fitted Sentinel Summary:")
        if v3_res is not None:
            print(
                f"  /v3 formula={v3_res.get('formula_version')} | "
                f"composite={v3_res.get('composite_score')} CI95={v3_res.get('composite_ci95')} | "
                f"heldout={v3_res.get('heldout_composite_score')} CI95={v3_res.get('heldout_ci95')}"
            )
        if sentinel_common_res is not None:
            print(
                f"  sentinel_common_v6 P(human)={sentinel_common_res.get('p_human_mean')} "
                f"(med={sentinel_common_res.get('p_human_median')}, "
                f"protocol={sentinel_common_res.get('sentinel_eval_protocol')}, "
                f"oos={sentinel_common_res.get('sentinel_out_of_sample')})"
            )

    receipt = {
        "schema": "xsr.hsi/v6",
        "pass": overall_pass,
        "eval_split": args.eval_split,
        "xsr_bin": str(args.xsr_bin),
        "xsr_bin_sha256": _sha256_file(Path(args.xsr_bin)),
        "model_dir": str(args.model),
        "manifest_sha256": _sha256_file(model_dir / "MANIFEST.json"),
        "prec": args.prec,
        "splits_v6": splits_audit,
        "v3_superloss": v3_res,
        "sentinel_common_v6": sentinel_common_res,
        "audit_jenny_l0_v5": l0_audit,
        "v6_ridge_12khz": ridge_res,
        "v6_breath_corr": breath_res,
        "v6_speed_15x": speed15x_res,
        "v6_d1_sibilant_air": d1_air_res,
        "v6_d3_stop_release": d3_stop_res,
        "v6_d7_true_peak_ceiling": d7_ceil_res,
        "v6_track_a_invariance": track_a_res,
        "v6_corruption_bank_audit": corruption_res,
        "v6_sentinel_transfer": sentinel_res,
        "hvo5_transport": transport_res,
        "two_draw_diversity": two_draw_res,
        "utmos22": {"test_153": utmos_test, "dev_20": utmos_dev, "multi_30": utmos_multi},
        "whisper_v3_turbo_wer_pct": {
            "test_153": wer_test,
            "dev_clean100_cased": wer_clean100,
            "complex_1x": wer_c1x,
            "complex_15x": wer_c15x,
        },
        "semiotic": semiotic_res,
        "xsr_verify": verify_res,
        "parity": {"stdin_eq_text_0ulp": stdin_eq_text, "sha256": sha_text},
        "bench_1core": bench_res,
        "jpc_frozen": jpc_res,
        "gates": gates,
    }
    receipt_path = out_dir / "hsi_v6_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Gate-v6] Wrote fail-closed certification receipt -> {receipt_path}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
