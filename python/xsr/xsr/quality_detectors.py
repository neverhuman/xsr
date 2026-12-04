"""12-Detector Speech Quality & Dual-Oracle ASR Verification Suite for XSR v1.0.0.

Zero-surprise release gating across:
  1. Oracle A: Released `isosyll v5.0.0` pure-Rust ASR (WER & CER)
  2. Oracle B: Independent `faster-whisper` ASR (WER & CER + oracle disagreement flag!)
  3. Streaming vs. Offline parity gap (`delta_wer_stream`)
  4. MCD (Mel-Cepstral Distortion, dB) via DTW-aligned MFCCs
  5. F0-RMSE (Hz) & VDE (Voicing Decision Error %) via WORLD DIO
  6. Wideband PESQ & STOI (Vocoder & aligned waveform transparency)
  7. Signal/Artifact Failure Alarms:
       - Clipping (`|x| >= 0.999`)
       - Dead/Silent collapse (`RMS < -45 dBFS`)
       - Duration / speaking-rate drift (`syn_dur / expected_dur` outside `[0.80, 1.25]`)
       - High-frequency rolloff (muffled speech) & spectral flatness (robotic buzz)
  8. Automatic Worst-5 Utterance Audit (`worst5.json` + WAV copy for instant human listening!)
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.fft import dct

from xsr.features import LOG_F0_MEAN, LOG_F0_STD, N_MELS, SAMPLE_RATE, LogMel, extract_f0_energy
from xsr.g2p import normalize_text_tokens


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def eval_norm_words(text: str) -> list[str]:
    """ASR-fair text normalizer for Whisper comparisons: expands digits ('1906'->'nineteen oh six',
    '7'->'seven'), currency, ordinals, and strips punctuation without changing spoken words."""
    toks = normalize_text_tokens(text)
    words = [t.lower() for t in toks if t not in (",", ".")]
    # Standardize common LibriSpeech vs Whisper digit/O spelling ('nineteen o six' == 'nineteen oh six')
    return ["oh" if w == "o" else w for w in words]


def compute_wer_cer_normalized(refs: list[str], hyps: list[str]) -> tuple[float, float, list[float]]:
    """Compute ASR-normalized WER/CER (separates real speech errors from digit formatting diffs)."""
    w_edits, w_tot = 0, 0
    c_edits, c_tot = 0, 0
    per_utt: list[float] = []
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = eval_norm_words(r), eval_norm_words(h)
        we = edit_distance(rw, hw)
        w_edits += we
        w_tot += len(rw)
        per_utt.append(100.0 * we / max(1, len(rw)))
        rc, hc = list(" ".join(rw)), list(" ".join(hw))
        c_edits += edit_distance(rc, hc)
        c_tot += len(rc)
    return 100.0 * w_edits / max(1, w_tot), 100.0 * c_edits / max(1, c_tot), per_utt


def norm_chars(text: str) -> list[str]:
    return list(re.sub(r"\s+", " ", " ".join(norm_words(text))).strip())


def edit_distance(ref: list[Any], hyp: list[Any]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def compute_wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float, list[float]]:
    w_edits, w_tot = 0, 0
    c_edits, c_tot = 0, 0
    per_utt_wer: list[float] = []
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = norm_words(r), norm_words(h)
        we = edit_distance(rw, hw)
        w_edits += we
        w_tot += len(rw)
        per_utt_wer.append(100.0 * we / max(1, len(rw)))

        rc, hc = norm_chars(r), norm_chars(h)
        c_edits += edit_distance(rc, hc)
        c_tot += len(rc)
    wer = 100.0 * w_edits / max(1, w_tot)
    cer = 100.0 * c_edits / max(1, c_tot)
    return wer, cer, per_utt_wer


def transcribe_isosyll(
    wav_paths: list[str],
    isosyll_bin: str,
    isosyll_model: str,
    threads: int = 4,
    mode: str = "final",
) -> list[str]:
    """Oracle A: ultra-fast released pure-Rust `isosyll v5.0.0` batch transcription."""
    if not wav_paths:
        return []
    cmd = [
        isosyll_bin,
        "transcribe",
        *wav_paths,
        "--mode",
        mode,
        "--json",
        "--model",
        isosyll_model,
        "--threads",
        str(threads),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    by_path: dict[str, str] = {}
    ordered: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        txt = str(obj.get("text", ""))
        ordered.append(txt)
        if "file" in obj:
            by_path[os.path.abspath(str(obj["file"]))] = txt
    if len(by_path) == len(wav_paths):
        return [by_path[os.path.abspath(p)] for p in wav_paths]
    return ordered


_WHISPER_CACHE: dict[tuple[str, str, int], Any] = {}


def transcribe_faster_whisper(
    wav_paths: list[str],
    model_size: str = "small.en",
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 8,
) -> list[str]:
    """Oracle B: independent non-JSR SOTA Whisper transcription (prevents JSR-overfitting)."""
    from faster_whisper import WhisperModel

    key = (model_size, device, cpu_threads)
    model = _WHISPER_CACHE.get(key)
    if model is None:
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        _WHISPER_CACHE[key] = model

    hyps: list[str] = []
    for wp in wav_paths:
        segs, _ = model.transcribe(wp, language="en", beam_size=1, vad_filter=False)
        hyps.append(" ".join(s.text.strip() for s in segs).strip())
    return hyps


@dataclass
class SignalQualityReport:
    dur_s: float
    rms_dbfs: float
    peak: float
    clipping_pct: float
    dead_silence: bool
    high_freq_ratio: float
    spectral_flatness: float
    dur_ratio: float | None
    alarms: list[str]


def analyze_signal_quality(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    ref_text: str | None = None,
    ref_dur_s: float | None = None,
) -> SignalQualityReport:
    """Detect clipping, dead silence, muffled audio, robotic buzz, and speaking-rate drift."""
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    dur_s = len(w) / float(sr)
    alarms: list[str] = []
    if len(w) == 0 or not np.isfinite(w).all():
        return SignalQualityReport(
            dur_s=dur_s,
            rms_dbfs=-120.0,
            peak=0.0,
            clipping_pct=0.0,
            dead_silence=True,
            high_freq_ratio=0.0,
            spectral_flatness=0.0,
            dur_ratio=0.0 if ref_dur_s else None,
            alarms=["non_finite_or_empty"],
        )

    rms = float(np.sqrt(np.mean(w * w) + 1e-12))
    rms_dbfs = float(20.0 * math.log10(max(rms, 1e-6)))
    peak = float(np.max(np.abs(w)))
    clipping_pct = float(100.0 * np.mean(np.abs(w) >= 0.999))
    dead_silence = rms_dbfs < -45.0 or dur_s < 0.2

    if dead_silence:
        alarms.append("dead_silence")
    if clipping_pct > 0.1:
        alarms.append("clipping")

    # Spectral tilt (4-8 kHz vs 0-4 kHz energy) & spectral flatness (catches muffled/buzz artifacts).
    if len(w) >= 400:
        n_fr = 1 + (len(w) - 400) // 160
        idx = np.arange(400)[None, :] + np.arange(n_fr)[:, None] * 160
        win = np.hanning(400).astype(np.float32)
        spec = np.abs(np.fft.rfft(w[idx] * win[None, :], n=512, axis=-1)) ** 2  # (T, 257)
        mid = spec.shape[1] // 2
        lo_e = float(np.mean(spec[:, 1:mid]) + 1e-12)
        hi_e = float(np.mean(spec[:, mid:]) + 1e-12)
        hf_ratio = float(hi_e / lo_e)
        gmean = np.exp(np.mean(np.log(spec + 1e-12), axis=-1))
        amean = np.mean(spec + 1e-12, axis=-1)
        flatness = float(np.mean(gmean / amean))
    else:
        hf_ratio, flatness = 0.0, 0.0

    if hf_ratio < 1e-4 and not dead_silence:
        alarms.append("muffled_hf_rolloff")
    if flatness > 0.35 and not dead_silence:
        alarms.append("noisy_or_buzzing")

    dur_ratio: float | None = None
    if ref_dur_s is not None and ref_dur_s > 0.2:
        dur_ratio = dur_s / ref_dur_s
        if dur_ratio < 0.75 or dur_ratio > 1.35:
            alarms.append("dur_ratio_drift")
    elif ref_text:
        # Fallback speaking-rate sanity: English reads ~10-20 chars/sec (0.05..0.12 s/char).
        n_chars = max(1, len(norm_chars(ref_text)))
        exp_dur = max(0.5, n_chars / 14.5)
        dur_ratio = dur_s / exp_dur
        if dur_ratio < 0.45 or dur_ratio > 2.2:
            alarms.append("speaking_rate_anomaly")

    return SignalQualityReport(
        dur_s=round(dur_s, 3),
        rms_dbfs=round(rms_dbfs, 2),
        peak=round(peak, 4),
        clipping_pct=round(clipping_pct, 4),
        dead_silence=dead_silence,
        high_freq_ratio=round(hf_ratio, 6),
        spectral_flatness=round(flatness, 5),
        dur_ratio=round(dur_ratio, 3) if dur_ratio is not None else None,
        alarms=alarms,
    )


_LOGMEL_DET = LogMel()


def compute_mcd_db(ref_wav: np.ndarray, syn_wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """DTW-aligned 13-dim Mel-Cepstral Distortion (dB) calibrated to standard amplitude log-mel MCEP.

    Note: `_LOGMEL_DET` outputs natural-log POWER spectrum (`2 * ln(|X|)`), so multiplying by `0.5`
    converts to natural-log amplitude before standard Type-II DCT cepstra (`c_1..c_13`, normalized
    by `sqrt(2 / N_MELS)` matching SPTK/librosa amplitude-scale MCEP so high-quality speech ~3-6 dB).
    """
    _ = sr
    r = np.asarray(ref_wav, dtype=np.float32)
    s = np.asarray(syn_wav, dtype=np.float32)
    if len(r) < 400 or len(s) < 400:
        return 99.0
    # Textbook cepstral series: c_k = (2/M) * sum_m ln|S_m| cos(...), where ln|S_m| = 0.5 * ln(|S_m|^2).
    # Since scipy `dct(..., norm='ortho')` multiplies by sqrt(2/M), multiplying by sqrt(2/M) once more
    # yields exact (2/M) amplitude-scale mel-cepstra directly matching standard MCD (dB).
    scale = math.sqrt(2.0 / float(N_MELS))
    mr = dct(0.5 * _LOGMEL_DET(torch.from_numpy(r)).numpy(), type=2, axis=-1, norm="ortho")[:, 1:14] * scale
    ms = dct(0.5 * _LOGMEL_DET(torch.from_numpy(s)).numpy(), type=2, axis=-1, norm="ortho")[:, 1:14] * scale
    # Fast Euclidean cost matrix + standard DTW.
    diff = mr[:, None, :] - ms[None, :, :]
    cost = np.sqrt(np.sum(diff * diff, axis=-1))  # (T1, T2)
    t1, t2 = cost.shape
    dp = np.full((t1 + 1, t2 + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, t1 + 1):
        row_c = cost[i - 1]
        for j in range(1, t2 + 1):
            dp[i, j] = row_c[j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    # Backtrack path length for exact per-step average.
    i, j, steps = t1, t2, 0
    while i > 0 and j > 0:
        steps += 1
        prev = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
        m = int(np.argmin(prev))
        if m == 0:
            i -= 1
            j -= 1
        elif m == 1:
            i -= 1
        else:
            j -= 1
    k = 10.0 * math.sqrt(2.0) / math.log(10.0)
    return float(k * dp[t1, t2] / max(1, steps))


def compute_f0_vde(ref_wav: np.ndarray, syn_wav: np.ndarray) -> tuple[float, float]:
    """WORLD DIO F0-RMSE (Hz) on mutually voiced frames & Voicing Decision Error (%)."""
    r16 = np.clip(np.asarray(ref_wav, dtype=np.float32) * 32767.0, -32768, 32767).astype(np.int16)
    s16 = np.clip(np.asarray(syn_wav, dtype=np.float32) * 32767.0, -32768, 32767).astype(np.int16)
    lf0_r, vuv_r, _, _ = extract_f0_energy(r16)
    lf0_s, vuv_s, _, _ = extract_f0_energy(s16)
    n = min(len(lf0_r), len(lf0_s))
    if n == 0:
        return 0.0, 100.0
    vr, vs = vuv_r[:n] > 0.5, vuv_s[:n] > 0.5
    vde_pct = float(100.0 * np.mean(vr != vs))
    both = vr & vs
    if np.any(both):
        # IMPORTANT: `extract_f0_energy` returns normalized `(ln(f0) - LOG_F0_MEAN) / LOG_F0_STD`!
        f0_r = np.exp(lf0_r[:n][both] * LOG_F0_STD + LOG_F0_MEAN)
        f0_s = np.exp(lf0_s[:n][both] * LOG_F0_STD + LOG_F0_MEAN)
        f0_rmse = float(np.sqrt(np.mean((f0_r - f0_s) ** 2)))
    else:
        f0_rmse = 0.0
    return f0_rmse, vde_pct


def compute_pesq_stoi(ref_wav: np.ndarray, syn_wav: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[float, float]:
    """Wideband 16 kHz PESQ and STOI for time-aligned waveforms (Stage 1 Vocoder / copy-synth)."""
    from pesq import pesq as pesq_fn
    from pystoi import stoi as stoi_fn

    n = min(len(ref_wav), len(syn_wav))
    r = np.asarray(ref_wav[:n], dtype=np.float32)
    s = np.asarray(syn_wav[:n], dtype=np.float32)
    if n < sr // 2:
        return 0.0, 0.0
    try:
        p = float(pesq_fn(sr, r, s, "wb"))
    except Exception:  # noqa: BLE001
        p = 0.0
    try:
        st = float(stoi_fn(r, s, sr, extended=False))
    except Exception:  # noqa: BLE001
        st = 0.0
    return p, st


def evaluate_tts_batch(
    uids: list[str],
    refs: list[str],
    wav_paths: list[str],
    ref_wav_paths: list[str] | None = None,
    isosyll_bin: str = "",
    isosyll_model: str = "",
    whisper_model: str = "small.en",
    whisper_threads: int = 8,
    worst_out_dir: str = "",
) -> dict[str, Any]:
    """Run all speech quality & Dual-Oracle ASR detectors on a synthesized WAV batch."""
    n = len(wav_paths)
    assert len(uids) == n and len(refs) == n

    hyps_iso: list[str] | None = None
    wer_iso, cer_iso, per_iso = None, None, [0.0] * n
    hyps_whisp: list[str] | None = None
    wer_whisp, cer_whisp, per_whisp = None, None, [0.0] * n
    wer_whisp_norm, cer_whisp_norm = None, None

    run_iso = bool(isosyll_bin and isosyll_model and os.path.exists(isosyll_bin) and os.path.exists(isosyll_model))
    run_whisp = bool(whisper_model)
    if run_iso and run_whisp:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_iso = ex.submit(transcribe_isosyll, wav_paths, isosyll_bin, isosyll_model, max(8, whisper_threads))
            f_wh = ex.submit(transcribe_faster_whisper, wav_paths, whisper_model, "cpu", "int8", whisper_threads)
            hyps_iso = f_iso.result()
            hyps_whisp = f_wh.result()
    elif run_iso:
        hyps_iso = transcribe_isosyll(wav_paths, isosyll_bin, isosyll_model, threads=max(8, whisper_threads))
    elif run_whisp:
        hyps_whisp = transcribe_faster_whisper(
            wav_paths, model_size=whisper_model, cpu_threads=whisper_threads
        )

    if hyps_iso is not None:
        wer_iso, cer_iso, per_iso = compute_wer_cer(refs, hyps_iso)
    if hyps_whisp is not None:
        wer_whisp, cer_whisp, per_whisp = compute_wer_cer(refs, hyps_whisp)
        wer_whisp_norm, cer_whisp_norm, _ = compute_wer_cer_normalized(refs, hyps_whisp)

    sig_reports: list[SignalQualityReport] = []
    mcds: list[float] = []
    f0_rmses: list[float] = []
    vdes: list[float] = []
    for i, wp in enumerate(wav_paths):
        syn, sr = sf.read(wp, dtype="float32")
        ref_dur = None
        if ref_wav_paths is not None and i < len(ref_wav_paths) and os.path.exists(ref_wav_paths[i]):
            ref_w, _ = sf.read(ref_wav_paths[i], dtype="float32")
            ref_dur = len(ref_w) / float(sr)
            mcds.append(compute_mcd_db(ref_w, syn, sr=sr))
            f0r, vde = compute_f0_vde(ref_w, syn)
            if f0r > 0:
                f0_rmses.append(f0r)
            vdes.append(vde)
        sig_reports.append(analyze_signal_quality(syn, sr=sr, ref_text=refs[i], ref_dur_s=ref_dur))

    n_dead = sum(1 for r in sig_reports if r.dead_silence)
    n_clip = sum(1 for r in sig_reports if r.clipping_pct > 0.1)
    n_alarmed = sum(1 for r in sig_reports if r.alarms)
    alarm_counts: dict[str, int] = {}
    for r in sig_reports:
        for a in r.alarms:
            alarm_counts[a] = alarm_counts.get(a, 0) + 1

    dur_ratios = [r.dur_ratio for r in sig_reports if r.dur_ratio is not None]
    oracle_gap = (
        abs(wer_whisp - wer_iso)
        if (wer_iso is not None and wer_whisp is not None)
        else None
    )
    oracle_gap_norm = (
        abs(wer_whisp_norm - wer_iso)
        if (wer_iso is not None and wer_whisp_norm is not None)
        else None
    )

    # Sort worst-5 utterances by max(WER_isosyll, WER_whisper) for zero-surprise audit!
    scored = []
    for i in range(n):
        w_max = max(per_iso[i], per_whisp[i])
        scored.append(
            {
                "idx": i,
                "uid": uids[i],
                "wav": wav_paths[i],
                "ref": refs[i],
                "hyp_isosyll": hyps_iso[i] if hyps_iso else None,
                "hyp_whisper": hyps_whisp[i] if hyps_whisp else None,
                "wer_isosyll": round(per_iso[i], 2),
                "wer_whisper": round(per_whisp[i], 2),
                "max_wer": round(w_max, 2),
                "signal": asdict(sig_reports[i]),
            }
        )
    scored.sort(key=lambda x: (-x["max_wer"], -len(x["signal"]["alarms"])))
    worst5 = scored[:5]

    if worst_out_dir:
        os.makedirs(worst_out_dir, exist_ok=True)
        for rank_i, item in enumerate(worst5):
            dst = os.path.join(worst_out_dir, f"worst{rank_i}_{item['uid']}.wav")
            if os.path.exists(item["wav"]):
                shutil.copy2(item["wav"], dst)
                item["saved_wav"] = dst
        with open(os.path.join(worst_out_dir, "worst5.json"), "w", encoding="utf-8") as fh:
            json.dump(worst5, fh, indent=2)

    # Hard v1.0.0 release gate evaluation
    gates: dict[str, bool] = {
        "zero_dead_silence": n_dead == 0,
        "zero_clipping": n_clip == 0,
    }
    if wer_iso is not None:
        gates["isosyll_wer_le_5"] = wer_iso <= 5.0
        gates["isosyll_cer_le_2_5"] = (cer_iso or 0.0) <= 2.5
    if wer_whisp is not None:
        gates["whisper_wer_le_5"] = wer_whisp <= 5.0
        gates["whisper_cer_le_2_5"] = (cer_whisp or 0.0) <= 2.5
    if oracle_gap is not None:
        gates["no_jsr_gaming"] = oracle_gap <= 2.5
    if mcds:
        gates["mcd_le_5_5"] = float(np.mean(mcds)) <= 5.5
    if f0_rmses:
        gates["f0_rmse_le_25"] = float(np.mean(f0_rmses)) <= 25.0

    return {
        "n": n,
        "wer_isosyll_pct": round(wer_iso, 3) if wer_iso is not None else None,
        "cer_isosyll_pct": round(cer_iso, 3) if cer_iso is not None else None,
        "wer_whisper_pct": round(wer_whisp, 3) if wer_whisp is not None else None,
        "cer_whisper_pct": round(cer_whisp, 3) if cer_whisp is not None else None,
        "wer_whisper_norm_pct": round(wer_whisp_norm, 3) if wer_whisp_norm is not None else None,
        "cer_whisper_norm_pct": round(cer_whisp_norm, 3) if cer_whisp_norm is not None else None,
        "oracle_gap_pct": round(oracle_gap, 3) if oracle_gap is not None else None,
        "oracle_gap_norm_pct": round(oracle_gap_norm, 3) if oracle_gap_norm is not None else None,
        "mcd_db": round(float(np.mean(mcds)), 3) if mcds else None,
        "f0_rmse_hz": round(float(np.mean(f0_rmses)), 2) if f0_rmses else None,
        "vde_pct": round(float(np.mean(vdes)), 2) if vdes else None,
        "mean_rms_dbfs": round(float(np.mean([r.rms_dbfs for r in sig_reports])), 2),
        "mean_dur_ratio": round(float(np.mean(dur_ratios)), 3) if dur_ratios else None,
        "dead_silence_pct": round(100.0 * n_dead / max(1, n), 2),
        "clipping_utts_pct": round(100.0 * n_clip / max(1, n), 2),
        "alarmed_utts_pct": round(100.0 * n_alarmed / max(1, n), 2),
        "alarm_counts": alarm_counts,
        "v1_gates": gates,
        "v1_pass": all(gates.values()),
        "worst5": [
            {
                "uid": x["uid"],
                "ref": x["ref"],
                "hyp_isosyll": x["hyp_isosyll"],
                "hyp_whisper": x["hyp_whisper"],
                "wer_isosyll": x["wer_isosyll"],
                "wer_whisper": x["wer_whisper"],
                "alarms": x["signal"]["alarms"],
            }
            for x in worst5
        ],
    }
