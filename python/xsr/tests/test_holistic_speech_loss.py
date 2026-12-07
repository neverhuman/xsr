"""Unit tests for HolisticHumanSpeechLoss & frozen XSR-HSI / HSL v1."""
from __future__ import annotations

import math
import torch

from xsr.holistic_speech_loss import HolisticHumanSpeechLoss
from xsr.human_speech_kpi import SPEC_SHA256, SPEC_VERSION, check_progression_gate, compute_hsi


def _make_harmonic_speech_stub(sr: int = 48_000, n_frames: int = 64, f0_hz: float = 210.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hop = 480
    S = 1920 + (n_frames - 1) * hop
    t = torch.arange(S, dtype=torch.float32) / float(sr)
    y = torch.zeros(S, dtype=torch.float32)
    for k in range(1, 28):
        if k * f0_hz < 7000.0:
            y = y + (1.0 / (k ** 0.85)) * torch.sin(2.0 * math.pi * k * f0_hz * t)
    # Add a sharp plosive burst around 0.25 s and a quiet pause at the end
    burst_t = torch.clamp((t - 0.25) / 0.004, 0.0, 1.0) * torch.exp(-torch.clamp(t - 0.25, min=0.0) / 0.015)
    burst_t = torch.where(t >= 0.25, burst_t, torch.zeros_like(burst_t))
    y = y * 0.15 + 0.18 * burst_t * torch.sin(2.0 * math.pi * 3200.0 * t)
    y[int(0.55 * sr) :] *= 0.002  # quiet pause tail

    log_f0 = torch.full((2, n_frames), math.log(f0_hz), dtype=torch.float32)
    vuv = torch.ones((2, n_frames), dtype=torch.float32)
    vuv[:, 55:] = 0.0
    return y.unsqueeze(0).repeat(2, 1), log_f0, vuv


def test_holistic_loss_identity_and_gradients():
    loss_fn = HolisticHumanSpeechLoss(sr=48_000, hop_samples=480)
    wav_gt, log_f0, vuv = _make_harmonic_speech_stub()
    mel_tgt = torch.randn(2, 64, 128)
    mel_mask = torch.ones(2, 64)

    # 1. Identity should be ~0
    tot_id, stats_id = loss_fn(wav_gt, wav_gt.clone(), log_f0, vuv, mel_tgt, mel_tgt, mel_mask)
    assert torch.isfinite(tot_id) and float(tot_id.item()) < 0.05, f"Identity loss too high: {stats_id}"

    # 2. Degraded signal (additive broadband noise + 100 Hz AM buzz + raised pause floor)
    t = torch.arange(wav_gt.shape[-1], dtype=torch.float32) / 48_000.0
    buzz = 1.0 + 0.35 * torch.sin(2.0 * math.pi * 100.0 * t)
    torch.manual_seed(0)
    wav_bad = (wav_gt * buzz + 0.04 * torch.randn_like(wav_gt)).detach().requires_grad_(True)
    mel_bad = (0.5 * mel_tgt).detach().requires_grad_(True)
    tot_bad, stats_bad = loss_fn(wav_gt, wav_bad, log_f0, vuv, mel_bad, mel_tgt, mel_mask)
    assert float(tot_bad.item()) > float(tot_id.item()) + 1.0, f"Degraded loss didn't rise: {stats_bad}"
    assert stats_bad["l_per"] > stats_id["l_per"]
    assert stats_bad["l_hir"] > stats_id["l_hir"]
    assert stats_bad["l_pause"] > stats_id["l_pause"]
    assert stats_bad["l_coart"] > stats_id["l_coart"]

    # 3. Finite non-zero gradients flow cleanly back into both wav_syn and mel_post
    tot_bad.backward()
    assert wav_bad.grad is not None and torch.isfinite(wav_bad.grad).all() and wav_bad.grad.abs().sum() > 0
    assert mel_bad.grad is not None and torch.isfinite(mel_bad.grad).all() and mel_bad.grad.abs().sum() > 0


def test_hsi_v1_calibration_and_regression_gate():
    # Studio Human spk=92 GT calibration check -> must score HSI >= 95 / HSL <= 0.06
    human_gt = {
        "lufs": -17.97, "true_peak_dbtp": -1.67, "sub30_dbfs": -87.8, "sub50_dbfs": -64.5,
        "start_10ms_dbfs": -85.7, "end_10ms_dbfs": -77.1, "pause_floor_dbfs": -58.7, "dc_offset": 0.0,
        "periodicity_0_1k": 0.980, "periodicity_1_2k": 0.781, "periodicity_2_3k": 0.413,
        "periodicity_3_4k": 0.329, "periodicity_4_6k": 0.254,
        "hir_db_0_1k": 27.72, "hir_db_1_2k": 14.76, "hir_db_2_3k": 7.53, "hir_db_3_4k": 6.18, "hir_db_4_6k": 5.26,
        "jitter_local_pct": 1.589, "shimmer_local_db": 0.843,
        "formant_contrast_db": 30.57, "h1_a3_db": 29.95, "h1_h2_db": 5.16,
        "delta_mel_rms": 1.495, "delta2_mel_rms": 1.709,
        "plosive_rise_ms_med": 6.65, "sibilant_centroid_hz": 6998.0,
        "band_8_12k_dbfs": -39.79, "band_12_20k_dbfs": -47.38, "rolloff99_hz": 7277.0,
        "hf_4_8k_env_sync": 0.443, "hop_max_100hz_db": 3.63, "hop_max_93hz_db": 4.08,
        "f0_iqr_st": 3.54, "question_vs_statement_f0_delta_hz": 18.0,
        "pause_frac": 0.216, "rhythm_pvi": 48.66, "crest_factor_db": 12.92,
        "utmos": 4.35, "whisper_test_wer_pct": 1.5, "isosyll_test_wer_pct": 3.0,
        "tech_acronym_pass_rate": 1.0, "speaker_cos_sim": 1.0,
        "apple_1core_xrt": 42.0, "compute_ttfa_ms": 9.5, "cross_isa_0ulp": True,
    }
    res_gt = compute_hsi(human_gt)
    assert res_gt["spec_version"] == SPEC_VERSION and len(res_gt["spec_sha256"]) == 16
    assert res_gt["completeness"] == 1.0
    assert res_gt["hsi"] >= 97.0 and res_gt["hsl"] <= 0.03, f"Human GT failed calibration: {res_gt}"

    # Degraded v2_preview must score much worse, and GT must strictly pass progression gate over it
    v2_prev = dict(human_gt)
    v2_prev.update({
        "sub30_dbfs": -42.2, "sub50_dbfs": -41.7, "start_10ms_dbfs": -39.4, "end_10ms_dbfs": -35.5,
        "pause_floor_dbfs": -48.1, "periodicity_1_2k": 0.358, "hir_db_1_2k": 6.29,
        "periodicity_2_3k": 0.280, "hir_db_2_3k": 3.33, "hf_4_8k_env_sync": 0.140,
        "band_12_20k_dbfs": -120.0, "utmos": 3.6, "whisper_test_wer_pct": 6.5,
    })
    res_prev = compute_hsi(v2_prev)
    assert res_prev["hsl"] > res_gt["hsl"] + 0.5
    ok, reasons = check_progression_gate(res_gt, res_prev)
    assert ok, reasons
    ok_rev, _ = check_progression_gate(res_prev, res_gt)
    assert not ok_rev


if __name__ == "__main__":
    test_holistic_loss_identity_and_gradients()
    test_hsi_v1_calibration_and_regression_gate()
    print(f"[PASS] All holistic loss & XSR-HSI v1 ({SPEC_SHA256}) tests passed!")
