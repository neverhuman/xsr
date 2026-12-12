"""Comprehensive unit & integration tests for XSR v6 benchmark schema, super-loss, red-team RT-1..RT-9 invariants, and strict v6-only dynamic plotters."""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V6_DIR = REPO_ROOT / "benchmarks" / "v6"
SCRIPTS_DIR = REPO_ROOT / "scripts"
SCHEMA_PATH = V6_DIR / "schema" / "tts_benchmark_entry.v6.schema.json"

sys.path.insert(0, str(V6_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import validate_benchmarks as vb  # noqa: E402
import plot_v6_hero as hero  # noqa: E402
import eval_v6_competitor_superloss as ev6  # noqa: E402


def _full_metrics(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "max_tile_8pc_hop_sweep_pct": 18.5,
        "max_env_prom_db_60_250hz": 1.65,
        "max_clock_s_hop_sweep": 0.017,
        "pct_joint_coupling_dist": 0.06,
        "pct_bandpass_dist": 0.05,
        "psht_periodicity_2_4k": 0.30,
        "midband_cepstral_sharpness": 4.10,
        "glottal_lpr_kurtosis_dist": 0.04,
        "glottal_micro_dist": 0.04,
        "onset_rise20_ms_med": 1.95,
        "onset_pre_echo_db_med": 0.40,
        "fric_erb_dist": 0.02,
        "tract_slope_dist": 0.05,
        "mod_gt_12_5hz_share": 0.122,
        "utmos22_mean": 4.30,
        "wer_pct": 3.0,
    }
    base.update(overrides)
    return base


def _make_sample_entry(
    *,
    engine_id: str = "synthetic_clean_48k",
    category: str = "oss_cpu",
    native_sr: int = 48000,
    archive_sr: int | None = None,
    scoring_mode: str = "waveform_measured",
    wer_pct: float | None = 2.8,
    utmos: float | None = 4.30,
    wer_judge: str | None = vb.DEFAULT_WER_JUDGE,
    utmos_judge: str | None = vb.DEFAULT_UTMOS_JUDGE,
    max_tile: float = 17.0,
    max_env: float = 1.4,
    max_clk: float = 0.012,
    pct_dist: float | None = 0.05,
    pct_bp_dist: float | None = 0.05,
    psht: float | None = 0.30,
    mid_sh: float | None = 4.10,
    lpr_dist: float | None = 0.04,
    glottal_micro_dist: float | None = 0.04,
    onset_rise20_ms: float | None = 1.95,
    onset_pre_echo_db: float | None = 0.40,
    mod_share: float | None = 0.122,
    air_12k: float | None = 4.2,
    frozen_sent: float | None = 0.91,
    jpc_mean: float | None = 0.94,
    rtfx: float | None = 50.0,
    anchor_corpus_ids: list[str] | None = None,
    source_receipt_path: str = "/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/synthetic",
) -> dict[str, Any]:
    arch_sr = native_sr if archive_sr is None else archive_sr
    eff_sr = min(native_sr, arch_sr)
    ta = {
        "clock_s_10ms": 0.008,
        "max_clock_s_hop_sweep": max_clk,
        "worst_clock_hop_ms": 20.0,
        "env_100hz_db": 0.25,
        "env_200hz_db": 0.40,
        "env_300hz_db": 0.50,
        "max_env_prom_db_60_250hz": max_env,
        "peak_env_freq_hz": 140.0,
        "tile_8pc_10ms_pct": max(0.0, max_tile - 2.0),
        "max_tile_8pc_hop_sweep_pct": max_tile,
        "fric_erb_dist": 0.02,
        "tract_slope_dist": 0.04,
        "gci_r_med": 0.40,
        "pause_grid_db": 0.0,
        "psht_periodicity_2_4k": psht,
        "midband_cepstral_sharpness": mid_sh,
        "pct_joint_coupling_dist": pct_dist,
        "glottal_lpr_kurtosis_dist": lpr_dist,
        "onset_rise20_ms_med": onset_rise20_ms,
        "onset_pre_echo_db_med": onset_pre_echo_db,
        "lpc_phase_var_med": 0.374 if glottal_micro_dist is not None else None,
        "glottal_asym_med": 0.744 if glottal_micro_dist is not None else None,
        "cycle_jitter_pct_med": 0.164 if glottal_micro_dist is not None else None,
        "cycle_shimmer_db_med": 0.068 if glottal_micro_dist is not None else None,
        "glottal_micro_dist": glottal_micro_dist,
        "pct_bandpass_dist": pct_bp_dist,
        "mod_gt_12_5hz_share": mod_share,
    }
    tb = (
        {
            "air_12khz_ridge_db": air_12k,
            "tile_8pc_8_12k_pct": 21.0,
            "tile_8pc_12_16k_pct": 24.0 if eff_sr >= 44100 else None,
            "clock_s_8_12k": 0.009,
            "env_100hz_8_12k_db": 0.4,
        }
        if eff_sr >= 32000
        else None
    )
    pc = {
        "utmos22_mean": utmos,
        "utmos22_median": utmos,
        "utmos22_p10": max(1.0, utmos - 0.15) if utmos is not None else None,
        "utmos22_max": min(5.0, utmos + 0.15) if utmos is not None else None,
        "utmos_judge": utmos_judge if utmos is not None else None,
        "utmos_judge_version": "torch==2.7.0;tarepan/SpeechMOS:v1.2.0" if utmos is not None else None,
        "wer_pct": wer_pct,
        "wer_judge": wer_judge if wer_pct is not None else None,
        "wer_judge_version": "faster-whisper==1.2.1" if wer_pct is not None else None,
    }
    if scoring_mode == "waveform_measured":
        score, terms = vb.compute_v6_super_loss({"tier_a_common_band": ta, "perceptual": pc})
        heldout_score = vb.compute_v6_super_loss_heldout({"tier_a_common_band": ta, "perceptual": pc})
        comp_ci = [round(max(0.0, score - 0.01), 4), round(score + 0.01, 4)] if score is not None else None
        held_ci = [round(max(0.0, heldout_score - 0.01), 4), round(heldout_score + 0.01, 4)] if heldout_score is not None else None
    else:
        score, terms, heldout_score, comp_ci, held_ci = None, None, None, None, None
    anchors = anchor_corpus_ids
    if anchors is None and scoring_mode == "waveform_measured":
        if engine_id == "real_human_librittsr_24k":
            anchors = ["hifitts"]
        elif engine_id == "real_human_hifitts_44k":
            anchors = ["librittsr"]
        else:
            anchors = ["hifitts", "librittsr"]
    entry: dict[str, Any] = {
        "schema_version": vb.SCHEMA_VERSION,
        "engine_id": engine_id,
        "display_name": f"Synthetic Model {engine_id}",
        "category": category,
        "architecture": {
            "family": "Test Non-AR",
            "vocoder_type": f"Test Vocoder ({native_sr // 1000} kHz)",
            "params_m": 42.0,
            "precision": "INT8",
            "license": "Apache-2.0",
            "source_id": f"test/{engine_id}",
        },
        "audio_format": {
            "native_sr_hz": native_sr,
            "archive_sr_hz": arch_sr,
            "panel_name": "jenny_test_153" if engine_id == "real_human_jenny_l0_48k" else "dev_clean100_cased",
            "n_utts": 153 if engine_id == "real_human_jenny_l0_48k" else 100,
            "total_audio_sec": 450.0,
        },
        "performance": {
            "hardware_class": "ground_truth" if category == "real_human" else ("gpu_cuda" if category == "oss_gpu" else "cpu_1core"),
            "host_device": "Human Studio" if category == "real_human" else "Apple M3 Ultra",
            "speed_host_cpu_model": None if category == "real_human" else "Apple M3 Ultra",
            "speed_protocol": "ground_truth" if category == "real_human" else "1-thread taskset pinned core",
            "threads": None if category == "real_human" else 1,
            "streaming": None if category == "real_human" else True,
            "rtfx_med": None if category == "real_human" else rtfx,
            "rtfx_pooled": None if category == "real_human" else rtfx,
            "ttfb_ms_med": None if category == "real_human" else 10.0,
            "compute_ttfa_ms": None if category == "real_human" else 10.0,
            "lead_silence_ms_med": None if category == "real_human" else 50.0,
            "audible_ttfa_ms": None if category == "real_human" else 60.0,
            "true_ttfa_ms_med": None if category == "real_human" else 60.0,
            "peak_rss_mb": None if category == "real_human" else 150.0,
            "artifact_mb": None if category == "real_human" else 55.0,
            "foreign_load_pct": None if category == "real_human" else 3.2,
            "speed_run_id": None if category == "real_human" else "run_20261209_test",
        },
        "v6_super_loss": {
            "formula_version": vb.FORMULA_VERSION,
            "formula_version_sha256": vb.FORMULA_VERSION_SHA256,
            "composite_score": score,
            "composite_ci95": comp_ci,
            "heldout_composite_score": heldout_score,
            "heldout_ci95": held_ci,
            "term_breakdown": terms,
            "tier_a_common_band": ta,
            "tier_b_studio_fullband": tb,
        },
        "anti_goodhart_sentinel": {
            "excluded_from_training_target": True,
            "sentinel_version": "jpc_frozen_v5" if (eff_sr >= 44100 and jpc_mean is not None) else None,
            "frozen_sentinel_p_human": frozen_sent,
            "jpc_frozen_p_human_mean": jpc_mean if eff_sr >= 44100 else None,
            "jpc_frozen_p_human_median": jpc_mean if eff_sr >= 44100 else None,
        },
        "perceptual": pc,
        "provenance": {
            "measured_utc": "2026-12-09T18:00:00Z",
            "git_sha": "abcdef1",
            "host_os_arch": "Linux/x86_64",
            "host_tag": "xbabe3",
            "scoring_mode": scoring_mode,
            "source_receipt_path": source_receipt_path,
            "wav_manifest_sha256": "a" * 64,
            "uid_list_sha256": ("c" * 64) if scoring_mode == "waveform_measured" else None,
            "clip_manifest_path": f"/mnt/xbabe3-external/xsr/v6_studio/bench/clip_manifests/{engine_id}.sha256.tsv",
            "anchor_set_sha256": ("b" * 64) if scoring_mode == "waveform_measured" else None,
            "anchor_corpus_ids": anchors,
            "n_anchor_speakers": 43 if scoring_mode == "waveform_measured" else None,
            "notes": "Unit test fixture.",
        },
    }
    entry["economics"] = vb.derive_economics(entry)
    return entry


def test_v6_weights_form_exact_convex_combination() -> None:
    assert math.isclose(sum(vb.V6_WEIGHTS.values()), 1.0, abs_tol=1e-9)
    assert all(w > 0.0 for w in vb.V6_WEIGHTS.values())
    # Exact /v3 pillar rebalance: Clock/Tile=0.24, Physiology=0.48, Perceptual=0.28
    clock_sum = vb.V6_WEIGHTS["term_tile"] + vb.V6_WEIGHTS["term_env_clock"] + vb.V6_WEIGHTS["term_cyc_clock"]
    phys_sum = (
        vb.V6_WEIGHTS["term_glottal_micro"]
        + vb.V6_WEIGHTS["term_onset_sharp"]
        + vb.V6_WEIGHTS["term_pct_bandpass"]
        + vb.V6_WEIGHTS["term_psht"]
        + vb.V6_WEIGHTS["term_midband_sharp"]
        + vb.V6_WEIGHTS["term_frication_air_mod"]
    )
    perc_sum = vb.V6_WEIGHTS["term_utmos"] + vb.V6_WEIGHTS["term_wer"]
    assert math.isclose(clock_sum, 0.24, abs_tol=1e-9)
    assert math.isclose(phys_sum, 0.48, abs_tol=1e-9)
    assert math.isclose(perc_sum, 0.28, abs_tol=1e-9)
    assert math.isclose(vb._HELDOUT_RAW_SUM, 0.38, abs_tol=1e-9)


def test_rt1_missing_term_returns_none_and_unranked(tmp_path: Path) -> None:
    """RT-1 BLOCKER: Missing ANY of the 13 required /v3 terms MUST return None (never 0.0) and remain unranked."""
    full = _full_metrics()
    base_score, base_terms = vb.compute_v6_super_loss(full)
    assert base_score is not None and base_terms is not None

    for req_key in vb.FORMULA_SPEC["required_inputs"]:
        incomplete = dict(full)
        incomplete[req_key] = None
        sc, tbk = vb.compute_v6_super_loss(incomplete)
        assert sc is None and tbk is None, f"RT-1 violation: missing {req_key} returned {sc} instead of None!"

    # Validator rejects a waveform_measured row with ANY null required term
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    bad_wm = _make_sample_entry(engine_id="bad_missing_pct", pct_bp_dist=None)
    errs = vb.validate_entry(bad_wm, "bad_missing_pct.json", schema)
    assert any("RT-1" in e for e in errs)

    # Pending rescore row MUST have composite_score=None and stay unranked behind/outside measured rows
    pending = _make_sample_entry(
        engine_id="pending_vits_ljs",
        scoring_mode="v5_migrated_pending_wav_rescore",
        pct_dist=None, pct_bp_dist=None, psht=None, mid_sh=None,
        lpr_dist=None, glottal_micro_dist=None, onset_rise20_ms=None,
        onset_pre_echo_db=None, mod_share=None, wer_pct=None,
    )
    assert pending["v6_super_loss"]["composite_score"] is None
    assert vb.validate_entry(pending, "pending_vits_ljs.json", schema) == []

    measured = _make_sample_entry(engine_id="measured_clean", pct_bp_dist=0.12)
    master = vb.compile_outputs([pending, measured], summary_dir=tmp_path / "sum", paper_data_dir=None)
    assert [e["engine_id"] for e in master["ranked_entries"]] == ["measured_clean"]
    assert [e["engine_id"] for e in master["pending_rescore_entries"]] == ["pending_vits_ljs"]


def test_compute_v6_super_loss_anchors_monotonicity_and_antigoodhart() -> None:
    human_score, _ = vb.compute_v6_super_loss(_full_metrics(pct_bandpass_dist=0.05, glottal_micro_dist=0.04))
    assert human_score is not None and 0.0 <= human_score <= 0.08

    # High-MOS clock-tiling / smeared-onset model must score poorly (>0.60) despite 4.45 MOS & 1.5% WER
    tiler_score, _ = vb.compute_v6_super_loss(_full_metrics(
        max_tile_8pc_hop_sweep_pct=65.0,
        max_env_prom_db_60_250hz=12.0,
        max_clock_s_hop_sweep=0.085,
        pct_bandpass_dist=0.80,
        psht_periodicity_2_4k=0.65,
        glottal_micro_dist=0.60,
        onset_rise20_ms_med=5.5,
        onset_pre_echo_db_med=2.5,
        fric_erb_dist=0.45,
        mod_gt_12_5hz_share=0.04,
        utmos22_mean=4.45,
        wer_pct=1.5,
    ))
    assert tiler_score is not None and tiler_score > 0.60

    # High-WER / muddy model must be penalized heavily
    clean_score, _ = vb.compute_v6_super_loss(_full_metrics(wer_pct=2.8))
    muddy_score, muddy_terms = vb.compute_v6_super_loss(_full_metrics(wer_pct=18.0, psht_periodicity_2_4k=0.08, midband_cepstral_sharpness=1.8))
    assert clean_score is not None and muddy_score is not None and muddy_terms is not None
    assert muddy_score > clean_score + 0.45
    assert muddy_terms["term_wer"] > 0.35

    # Strict Anti-Goodhart invariance: sentinel & Tier-B fields NEVER affect v6_super_loss
    s_a, _ = vb.compute_v6_super_loss({**_full_metrics(), "frozen_sentinel_p_human": 0.01, "jpc_frozen_p_human_mean": 0.01, "air_12khz_ridge_db": 20.0})
    s_b, _ = vb.compute_v6_super_loss({**_full_metrics(), "frozen_sentinel_p_human": 0.99, "jpc_frozen_p_human_mean": 0.99, "air_12khz_ridge_db": 0.1})
    assert s_a == s_b

    # RT-13/RT-34: Held-out strictly untrained sub-score depends ONLY on tile + UTMOS + WER (raw sum 0.38 -> renorm 1.00)
    assert math.isclose(sum(vb.V6_HELDOUT_WEIGHTS.values()), 1.0, abs_tol=1e-9)
    h1 = vb.compute_v6_super_loss_heldout(_full_metrics(pct_bandpass_dist=0.0, glottal_micro_dist=0.0, onset_rise20_ms_med=1.8, psht_periodicity_2_4k=0.30))
    h2 = vb.compute_v6_super_loss_heldout(_full_metrics(pct_bandpass_dist=9.9, glottal_micro_dist=9.9, onset_rise20_ms_med=9.9, psht_periodicity_2_4k=0.95))
    assert h1 is not None and h1 == h2, "RT-13 held-out score must be invariant to hvo6 physiological terms!"
    assert vb.compute_v6_super_loss_heldout(_full_metrics(wer_pct=None)) is None
    assert vb.compute_v6_super_loss_heldout(_full_metrics(utmos22_mean=None)) is None


def test_rt3_rt5_rt8_rt9_validator_fail_closed() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    valid = _make_sample_entry(engine_id="valid_48k", native_sr=48000)
    assert vb.validate_entry(valid, "valid_48k.json", schema) == []

    # RT-3: Reject mixed WER judge on waveform_measured row
    bad_wer_j = _make_sample_entry(engine_id="bad_judge", wer_judge="Systran/faster-whisper-small.en")
    assert any("RT-3" in e for e in vb.validate_entry(bad_wer_j, "bad_judge.json", schema))

    # RT-5 + RT-11: Reject Jenny in anchor_corpus_ids & reject self-corpus LOCO
    bad_jenny_anc = _make_sample_entry(
        engine_id="xsr_v6_test",
        category="xsr",
        anchor_corpus_ids=["hifitts", "jenny", "librittsr"],
    )
    assert any("RT-11" in e for e in vb.validate_entry(bad_jenny_anc, "xsr_v6_test.json", schema))

    bad_loco = _make_sample_entry(
        engine_id="real_human_librittsr_24k",
        category="real_human",
        native_sr=24000,
        anchor_corpus_ids=["hifitts", "librittsr"],
    )
    assert any("RT-11 LOCO" in e for e in vb.validate_entry(bad_loco, "real_human_librittsr_24k.json", schema))

    # RT-8: Reject /tmp/ receipt path
    bad_tmp = _make_sample_entry(engine_id="bad_tmp_path", source_receipt_path="/tmp/xsr_v6_bench_wavs/foo")
    assert any("RT-8" in e for e in vb.validate_entry(bad_tmp, "bad_tmp_path.json", schema))

    # RT-9: Reject Tier-B on a 44.1 kHz native model stored in a 16 kHz archive (effective_sr = 16000 < 32000!)
    bad_sr = _make_sample_entry(engine_id="supertonic_arch16k", native_sr=44100, archive_sr=16000)
    assert bad_sr["v6_super_loss"]["tier_b_studio_fullband"] is None
    assert vb.validate_entry(bad_sr, "supertonic_arch16k.json", schema) == []
    bad_sr["v6_super_loss"]["tier_b_studio_fullband"] = {
        "air_12khz_ridge_db": 4.0, "tile_8pc_8_12k_pct": 20.0, "tile_8pc_12_16k_pct": None,
        "clock_s_8_12k": 0.01, "env_100hz_8_12k_db": 0.5,
    }
    assert any("RT-9" in e for e in vb.validate_entry(bad_sr, "supertonic_arch16k.json", schema))

    # Formula hash & Anti-Goodhart firewall checks
    bad_hash = copy.deepcopy(valid)
    bad_hash["v6_super_loss"]["formula_version_sha256"] = "0" * 64
    assert any("formula_version_sha256" in e for e in vb.validate_entry(bad_hash, "valid_48k.json", schema))

    bad_ag = copy.deepcopy(valid)
    bad_ag["anti_goodhart_sentinel"]["excluded_from_training_target"] = False
    assert vb.validate_entry(bad_ag, "valid_48k.json", schema)


def test_rt4_canonical_100_clip_manifest_and_rt5_loco_distances() -> None:
    # RT-4: Frozen 100-clip utterance ID manifest matches dev_clean100_cased.json exactly
    ids = ev6.load_canonical_utterance_ids()
    prompts = json.loads((REPO_ROOT / "docs/paper/data/prompts/dev_clean100_cased.json").read_text(encoding="utf-8"))
    assert len(ids) == 100 and len(set(ids)) == 100
    assert ids == [p["uid"] for p in prompts]

    # RT-5 + /v3: LOCO holds out the evaluated human corpus and produces non-tautological whitened bandpass PCT + glottal micro distances
    def _prof(bias: float) -> dict[str, Any]:
        return {
            "fric_erb_shape": [bias] * 8,
            "fric_pool_std_db": {"1": 2.0 + bias, "2": 2.0 + bias, "4": 2.0 + bias, "8": 2.0 + bias},
            "fric_hf_ratio_db": -12.0 + bias,
            "tract_tilt_db": 10.0 + bias,
            "tract_sharpness": 0.35 + bias * 0.1,
            "tract_cep_mean": [0.05 * bias] * 16,
            "nasal_mean": 0.1,
            "nasal_std": 0.4 + bias * 0.1,
            "nasal_flux_std": 0.2 + bias * 0.05,
            "pct_c0_triu": [0.1 * bias] * 66,
            "pct_c1_flat": [0.1 * bias] * 144,
            "pct_bandpass_slow_fast": [0.05 * bias] * 156,
            "lpr_vec": [1.5 + bias, 0.9, 2.5 + bias, 5.0 + bias],
            "lpc_phase_var": 0.37 + 0.01 * bias,
            "glottal_asym": 0.75 + 0.1 * bias,
            "cycle_jitter_pct": 0.16 + 0.02 * bias,
            "cycle_shimmer_db": 0.07 + 0.01 * bias,
        }

    # RT-11: Per-speaker 5-95% quantile anchors exclude Jenny and exclude own corpus for LOCO
    bank = {
        "anchor_protocol": "per_speaker_q05_q95_no_jenny",
        "speakers": {
            "hifitts:6097": _prof(0.0),
            "hifitts:9017": _prof(0.2),
            "hifitts:92": _prof(0.4),
            "librittsr:100": _prof(0.1),
            "librittsr:101": _prof(0.3),
            "librittsr:102": _prof(0.5),
            "librittsr:103": _prof(0.6),
        },
    }
    d_v3 = ev6.compute_human_distances_v3(_prof(3.0), bank, exclude_corpus="hifitts")
    assert d_v3["anchor_corpus_ids"] == ["librittsr"] and d_v3["n_anchor_speakers"] == 4 and len(d_v3["anchor_set_sha256"]) == 64
    assert d_v3["pct_bandpass_dist"] > 0.0 and d_v3["glottal_micro_dist"] > 0.0
    assert d_v3["pct_joint_coupling_dist"] > 0.0 and d_v3["glottal_lpr_kurtosis_dist"] > 0.0
    # Zero excess inside human band
    d_in = ev6.compute_human_distances_v3(_prof(0.35), bank, exclude_corpus="hifitts")
    assert d_in["pct_bandpass_dist"] == 0.0 and d_in["glottal_micro_dist"] == 0.0


def test_rt6_low_rtfx_economics_guard() -> None:
    slow = _make_sample_entry(engine_id="parler_slow", rtfx=0.009)
    ec_slow = vb.derive_economics(slow)
    assert ec_slow is not None
    assert ec_slow["economics_method"] == "modelled_assumed_platform_tdp_w"
    assert ec_slow["continuous_1x_rt_power_mw"] is None
    assert ec_slow["cost_usd_per_1m_chars"] is None
    assert ec_slow["economics_note"] and "RT-6" in ec_slow["economics_note"]

    fast = _make_sample_entry(engine_id="xsr_fast", rtfx=72.0)
    ec_fast = vb.derive_economics(fast)
    assert ec_fast is not None and ec_fast["economics_method"] == "modelled_assumed_platform_tdp_w"
    assert ec_fast["continuous_1x_rt_power_mw"] is not None and ec_fast["economics_note"] is None

    # RT-18: Tier-A common clock/tile/env band strictly 4.0-7.0 kHz + resampler pinned in FORMULA_SPEC
    assert vb.FORMULA_SPEC["tier_a_clock_tile_env_band_hz"] == [4000.0, 7000.0]
    assert ev6.TIER_A_BAND_HZ == (4000.0, 7000.0)
    assert vb.FORMULA_SPEC["resampler"]["lib"] == "soxr"
    assert vb.FORMULA_SPEC["resampler"]["quality"] == "HQ"


def test_rt7_strict_v6_only_enforcement_and_42_system_zero_overlap(tmp_path: Path) -> None:
    """RT-7 / §7d: Hero & ALL paper figures MUST fail without xsr_v6_* and NEVER draw v3/v4/v5."""
    # Verify generate_v6_plots.py contains zero longitudinal / xsr_old legacy code
    gen_src = (SCRIPTS_DIR / "generate_v6_plots.py").read_text(encoding="utf-8")
    assert "plot_5_longitudinal" not in gen_src
    assert "xsr_old" not in gen_src

    # 1. Fail closed when only v5 exists (no xsr_v6_*)
    v5_only_rows = [
        {"engine_id": "real_human_jenny_l0_48k", "display_name": "Real Human Jenny", "category": "real_human", "rank_status": "ranked", "x": None, "y": 0.04, "utmos": 4.36, "wer": 3.5, "n_utts": "100", "host_device": "Human"},
        {"engine_id": "xsr_v5_0_0_int8", "display_name": "XSR v5.0.0", "category": "xsr", "rank_status": "ranked", "x": 72.0, "y": 0.148, "utmos": 3.92, "wer": 3.55, "n_utts": "100", "host_device": "Apple M3 Ultra"},
    ]
    with pytest.raises(SystemExit, match="RT-7"):
        hero.latest_xsr_rows(v5_only_rows)

    # 2. Build 42-OSS-system + 3 humans + v3/v4/v5/v6 + pending row stress test
    rows: list[dict[str, Any]] = [
        {"engine_id": "real_human_jenny_l0_48k", "display_name": "Real Human Jenny (48 kHz)", "category": "real_human", "rank_status": "ranked", "x": None, "y": 0.035, "utmos": 4.36, "wer": 3.5, "n_utts": "100", "host_device": "Human Studio"},
        {"engine_id": "real_human_librittsr_24k", "display_name": "Real Human LibriTTS-R (24 kHz)", "category": "real_human", "rank_status": "ranked", "x": None, "y": 0.045, "utmos": 4.27, "wer": 2.4, "n_utts": "100", "host_device": "Human Audiobook"},
        {"engine_id": "real_human_hifitts_44k", "display_name": "Real Human HiFi-TTS (44.1 kHz)", "category": "real_human", "rank_status": "ranked", "x": None, "y": 0.055, "utmos": 4.30, "wer": 2.6, "n_utts": "100", "host_device": "Human Studio"},
        {"engine_id": "xsr_v3_0_0", "display_name": "XSR v3.0.0 (48 kHz)", "category": "xsr", "rank_status": "ranked", "x": 45.1, "y": 0.511, "utmos": 4.03, "wer": 5.35, "n_utts": "100", "host_device": "Apple M3 Ultra"},
        {"engine_id": "xsr_v4_0_0", "display_name": "XSR v4.0.0 (48 kHz)", "category": "xsr", "rank_status": "ranked", "x": 56.1, "y": 1.556, "utmos": 4.15, "wer": 5.03, "n_utts": "100", "host_device": "Apple M3 Ultra"},
        {"engine_id": "xsr_v5_0_0_int8", "display_name": "XSR v5.0.0 (48 kHz)", "category": "xsr", "rank_status": "ranked", "x": 72.0, "y": 0.148, "utmos": 3.92, "wer": 3.55, "n_utts": "100", "host_device": "Apple M3 Ultra"},
        {"engine_id": "xsr_v6_0_0_int8", "display_name": "XSR v6.0.0 (Pure-Rust INT8, 48 kHz)", "category": "xsr", "rank_status": "ranked", "x": 78.5, "y": 0.052, "utmos": 4.34, "wer": 2.40, "n_utts": "100", "host_device": "Apple M3 Ultra"},
        {"engine_id": "pending_unranked_model", "display_name": "Pending Unranked Model", "category": "oss_cpu", "rank_status": "pending_rescore", "x": 5.0, "y": None, "utmos": 4.0, "wer": None, "n_utts": "100", "host_device": "CPU"},
    ]
    for i in range(42):
        rtfx = 0.01 * (30000.0 ** (i / 41.0))
        sl = 0.12 + 1.45 * ((i * 7 % 41) / 41.0)
        rows.append({
            "engine_id": f"oss_model_{i:02d}",
            "display_name": f"Vendor SynthModel-{i:02d} (ONNX, 24 kHz)",
            "category": "oss_gpu" if (i % 7 == 0) else "oss_cpu",
            "rank_status": "ranked",
            "x": rtfx, "y": sl, "utmos": 4.0, "wer": 3.5, "n_utts": "100", "host_device": "CPU 1c",
        })

    assert [r["engine_id"] for r in hero.latest_xsr_rows(rows)] == ["xsr_v6_0_0_int8"]

    # Deterministic zero-overlap stress test across 42 OSS systems
    comp = [r for r in rows if r["category"].startswith("oss") and r["y"] is not None]
    reserved = [(0.0, 380.0, 740.0, 440.0), (0.0, 0.0, 210.0, 70.0)]
    p1 = hero.compute_label_placements(
        comp, xlim=(3e-3, 4500.0), ylim=(1.8, -0.06), ax_width_pt=740.0, ax_height_pt=440.0,
        fontsize=9.5, reserved_boxes=reserved, extra_markers=[(78.5, 0.052, 15.0)],
    )
    p2 = hero.compute_label_placements(
        comp, xlim=(3e-3, 4500.0), ylim=(1.8, -0.06), ax_width_pt=740.0, ax_height_pt=440.0,
        fontsize=9.5, reserved_boxes=reserved, extra_markers=[(78.5, 0.052, 15.0)],
    )
    assert len(p1) >= 24
    assert [x["box"] for x in p1] == [x["box"] for x in p2]
    for i in range(len(p1)):
        bi = p1[i]["box"]
        assert bi[0] >= 4.0 and bi[1] >= 4.0 and bi[2] <= 736.0 and bi[3] <= 436.0
        for rb in reserved:
            assert not hero._boxes_overlap(bi, rb, pad=1.0)
        for j in range(i + 1, len(p1)):
            assert not hero._boxes_overlap(bi, p1[j]["box"], pad=2.0)

    # Render SVG & PNG/PDF via ofmplot and assert ZERO XSR v3/v4/v5 or pending rows appear!
    # Same interpreter order as test_plot_v6_suite: XSR_PLOT_PYTHON, the host's ofmplot venv, this one.
    ofmplot_py = Path(os.environ.get("XSR_PLOT_PYTHON") or "/home/ubuntu/venvs/ofmplot/bin/python")
    if not os.access(ofmplot_py, os.X_OK):  # not Path.exists: it raises if /home/ubuntu is unreadable
        ofmplot_py = Path(sys.executable)
    csv_tmp = tmp_path / "stress42.csv"
    with open(csv_tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "engine_id", "display_name", "category", "rank_status", "rtfx_med",
            "v6_super_loss", "v6_super_loss_ci95_lo", "v6_super_loss_ci95_hi",
            "utmos22_mean", "wer_pct", "n_utts", "host_device", "speed_host_cpu_model",
        ])
        w.writeheader()
        for r in rows:
            y_val = r["y"]
            w.writerow({
                "engine_id": r["engine_id"], "display_name": r["display_name"], "category": r["category"],
                "rank_status": r["rank_status"], "rtfx_med": "" if r["x"] is None else r["x"],
                "v6_super_loss": "" if y_val is None else y_val,
                "v6_super_loss_ci95_lo": "" if y_val is None else round(max(0.0, y_val - 0.02), 4),
                "v6_super_loss_ci95_hi": "" if y_val is None else round(y_val + 0.02, 4),
                "utmos22_mean": "" if r["utmos"] is None else r["utmos"],
                "wer_pct": "" if r["wer"] is None else r["wer"],
                "n_utts": r["n_utts"], "host_device": r["host_device"],
                "speed_host_cpu_model": "AMD Ryzen Threadripper PRO 3995WX 64-Cores" if r["category"] in ("oss_cpu", "xsr") else "",
            })
    svg_out = tmp_path / "hero_rt7.svg"
    png_out = tmp_path / "hero_dark.png"
    pdf_out = tmp_path / "hero_light.pdf"
    subprocess.run(
        [
            str(ofmplot_py), "-c",
            f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); import plot_v6_hero as h; "
            f"rows = h.load_leaderboard_csv({str(csv_tmp)!r}); "
            f"h.plot_hero(rows, 'light', {str(svg_out)!r}); "
            f"h.plot_hero(rows, 'dark', {str(png_out)!r}); "
            f"h.plot_hero(rows, 'light', {str(pdf_out)!r})",
        ],
        check=True,
    )
    svg_txt = svg_out.read_text(encoding="utf-8")
    assert "XSR v6" in svg_txt
    assert "GPU / Metal (off 1-core CPU axis" in svg_txt, "RT-38 / G-4: GPU rows must be strictly OFF the 1-core CPU X-axis!"
    for forbidden in ("XSR v3", "XSR v4", "XSR v5", "Pending Unranked"):
        assert forbidden not in svg_txt, f"RT-7 violation: {forbidden!r} leaked into hero figure!"
    assert png_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf_out.read_bytes()[:5] == b"%PDF-"


def test_seeded_v6_benchmarks_strict_validation_and_compiler(tmp_path: Path) -> None:
    entries, errors = vb.validate_directory(V6_DIR / "engines", SCHEMA_PATH, strict=True)
    assert errors == [], f"Strict validation failed: {errors}"
    assert len(entries) >= 31, f"Expected >= 31 seeded v6 benchmark entries (30 v5 roster + HiFi-TTS), found {len(entries)}"

    by_id = {e["engine_id"]: e for e in entries}
    humans = [e for e in entries if e["category"] == "real_human"]
    assert len(humans) == 3
    assert by_id["real_human_jenny_l0_48k"]["audio_format"]["n_utts"] == 153
    assert by_id["real_human_librittsr_24k"]["audio_format"]["n_utts"] == 100
    assert by_id["real_human_hifitts_44k"]["audio_format"]["n_utts"] == 100
    for h in humans:
        anchors = h["provenance"]["anchor_corpus_ids"] or []
        assert not any("jenny" in a.lower() for a in anchors)
        assert h["engine_id"] not in anchors
        assert h["v6_super_loss"]["tier_a_common_band"]["pct_joint_coupling_dist"] is not None
        assert h["provenance"]["anchor_set_sha256"] is not None
        assert h["provenance"]["uid_list_sha256"] is not None

    # Reference models have freshly measured v6 Tier-A physics + RT-31 -40 dBFS lead silence
    for ref_id in ("xsr_v5_0_0_int8", "kokoro_82m", "piper_vits"):
        re_e = by_id[ref_id]
        assert re_e["audio_format"]["n_utts"] == 100
        assert re_e["v6_super_loss"]["tier_a_common_band"]["pct_joint_coupling_dist"] is not None
        assert re_e["performance"]["lead_silence_ms_med"] is not None
        assert re_e["performance"]["audible_ttfa_ms"] is not None
    assert by_id["kokoro_82m"]["audio_format"]["native_sr_hz"] == 24000
    assert by_id["kokoro_82m"]["audio_format"]["archive_sr_hz"] == 16000

    s_dir = tmp_path / "summary"
    p_dir = tmp_path / "paper_data"
    master = vb.compile_outputs(entries, summary_dir=s_dir, paper_data_dir=p_dir)
    assert master["n_entries"] == len(entries)
    assert master["n_ranked"] + master["n_pending_rescore"] == len(entries)

    macros_txt = (p_dir / "v6_superloss_macros.tex").read_text(encoding="utf-8")
    assert f"\\newcommand{{\\VSixBenchCount}}{{{len(entries)}}}" in macros_txt
    assert "??" not in macros_txt
    for m_name, m_val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macros_txt):
        assert m_name.startswith("VSix")
        assert m_val.strip().lower() not in ("", "nan", "inf", "-inf", "none", "n/a")


def test_five_host_fleet_sharding_and_shard_manifest_tsv(tmp_path: Path) -> None:
    assert set(ev6.FLEET_HOSTS.keys()) == {"xbabe0", "xbabe1", "xbabe2", "xbabe3", "xbabe4"}
    engines = [f"engine_{i:02d}" for i in range(35)]
    weights = [ev6.FLEET_HOSTS[h]["cores"] for h in sorted(ev6.FLEET_HOSTS.keys())]
    b1 = ev6.assign_fleet_shards(engines, shard_total=5, weights=weights)
    b2 = ev6.assign_fleet_shards(list(reversed(engines)), shard_total=5, weights=weights)
    assert b1 == b2
    flat = [e for bucket in b1 for e in bucket]
    assert len(flat) == len(engines) and set(flat) == set(engines)
    assert len(b1[0]) > len(b1[4]) >= 1

    manifest = tmp_path / "shard_manifest.tsv"
    ev6.upsert_shard_manifest(
        manifest, engine_id="kokoro_82m", stage="score", host="xbabe2", workers=32,
        wav_root="/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/kokoro_82m/dev_clean100_cased",
        status="done", receipt_path="benchmarks/v6/engines/kokoro_82m.json",
        sha256="b" * 64, scorer_commit="deadbeef",
        started_mt="2026-12-09T12:00:00-0700", finished_mt="2026-12-09T12:01:00-0700",
    )
    header = manifest.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert header == list(ev6.SHARD_MANIFEST_COLS)
    assert "scorer_commit" in header

    # RT-14 + G-2: Resume skip requires matching SHA, matching scorer_commit, AND non-/tmp wavs on disk
    wdir = tmp_path / "wavs"
    wdir.mkdir()
    w1 = wdir / "001.wav"
    w1.write_bytes(b"RIFFtestwav1")
    sha = ev6._wav_manifest_sha256([w1])
    edir = tmp_path / "engines"
    edir.mkdir()
    entry = _make_sample_entry(engine_id="kokoro_82m", native_sr=24000, archive_sr=16000)
    entry["provenance"]["wav_manifest_sha256"] = sha
    entry["provenance"]["git_sha"] = "freeze99"
    (edir / "kokoro_82m.json").write_text(json.dumps(entry), encoding="utf-8")

    # Pre-freeze commit hash MUST NOT satisfy post-freeze resume skip (G-2)
    assert ev6.can_resume_skip("kokoro_82m", [w1], edir, max_clips=10, expected_scorer_commit="newfreeze", wav_root=str(wdir))[0] is False
    # /tmp/ path MUST NOT satisfy resume skip (RT-14)
    assert ev6.can_resume_skip("kokoro_82m", [w1], edir, max_clips=10, expected_scorer_commit="freeze99", wav_root="/tmp/fake")[0] is False
    # Non-/tmp matching path + matching commit + matching SHA passes
    ok_dir = Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/real_human_jenny_l0_48k")
    if ok_dir.is_dir():
        j_wavs = sorted(ok_dir.glob("*.flac"))[:5]
        j_sha = ev6._wav_manifest_sha256(j_wavs)
        entry["provenance"]["wav_manifest_sha256"] = j_sha
        (edir / "kokoro_82m.json").write_text(json.dumps(entry), encoding="utf-8")
        ok, got_sha = ev6.can_resume_skip("kokoro_82m", j_wavs, edir, max_clips=5, expected_scorer_commit="freeze99", wav_root=str(ok_dir))
        assert ok is True and got_sha == j_sha


def test_rt22_rt25_rt26_rt27_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """RT-22 (100/153 clip counts + bootstrap CI), RT-25 (hard-coded pins), RT-26 (/v3 bump + strict SHA), RT-27 (4-7 kHz P90 floors)."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # RT-26: Formula version bumped to /v3; stale /v1 or /v2 on ranked entries and mismatched SHA on pending rejected
    assert vb.FORMULA_VERSION == "xsr.hpl_v6_superloss/v3"
    stale_ranked_v1 = _make_sample_entry(engine_id="stale_ranked_v1")
    stale_ranked_v1["v6_super_loss"]["formula_version"] = "xsr.hpl_v6_superloss/v1"
    assert any("RT-26" in e or "xsr.hpl_v6_superloss/v3" in e for e in vb.validate_entry(stale_ranked_v1, "stale_ranked_v1.json", schema))
    stale_ranked_v2 = _make_sample_entry(engine_id="stale_ranked_v2")
    stale_ranked_v2["v6_super_loss"]["formula_version"] = "xsr.hpl_v6_superloss/v2"
    assert any("RT-26" in e for e in vb.validate_entry(stale_ranked_v2, "stale_ranked_v2.json", schema))
    stale_pending = _make_sample_entry(engine_id="stale_pending", scoring_mode="v5_migrated_pending_wav_rescore", pct_dist=None, pct_bp_dist=None)
    stale_pending["v6_super_loss"]["formula_version_sha256"] = "0" * 64
    assert any("RT-26" in e for e in vb.validate_entry(stale_pending, "stale_pending.json", schema))

    # RT-25 + C-1: Hard-coded runtime & judge pins present in FORMULA_SPEC & assert_pinned_runtime_versions passes
    rt_pins = vb.FORMULA_SPEC["pinned_runtime"]
    assert rt_pins["soxr"] == vb.PINNED_SOXR_VERSION == "1.1.0"
    assert rt_pins["numpy_major_minor"] == vb.PINNED_NUMPY_MAJOR_MINOR
    assert rt_pins["scipy"] == vb.PINNED_SCIPY_VERSION
    assert vb.FORMULA_SPEC["pinned_whisper_hf_revision"] == vb.PINNED_WHISPER_HF_REVISION
    assert vb.FORMULA_SPEC["pinned_utmos_repo"] == vb.PINNED_UTMOS_REPO
    assert ev6.PINNED_WHISPER_CPU_THREADS == 4 and ev6.PINNED_WHISPER_NUM_WORKERS == 1
    # The scorer enforces the pins against the live runtime at startup (eval_v6_competitor_superloss.py). Here we test
    # the guard itself with patched versions, so the result does not depend on what the test host has installed.
    import numpy as _np
    import scipy as _sp
    import soxr as _soxr  # type: ignore
    import types

    monkeypatch.setattr(_soxr, "__version__", vb.PINNED_SOXR_VERSION, raising=False)
    monkeypatch.setattr(_np, "__version__", f"{vb.PINNED_NUMPY_MAJOR_MINOR}.0")
    monkeypatch.setattr(_sp, "__version__", vb.PINNED_SCIPY_VERSION)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(__version__=vb.PINNED_FASTER_WHISPER_VERSION))
    vb.assert_pinned_runtime_versions(check_perceptual=True)
    for mod, bad in ((_soxr, "0.0.0"), (_np, "0.0.0"), (_sp, "0.0.0")):
        good = mod.__version__
        monkeypatch.setattr(mod, "__version__", bad)
        with pytest.raises(RuntimeError, match="RT-25 pin mismatch"):
            vb.assert_pinned_runtime_versions()
        monkeypatch.setattr(mod, "__version__", good)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(__version__="0.0.0"))
    vb.assert_pinned_runtime_versions(check_perceptual=False)
    with pytest.raises(RuntimeError, match="faster-whisper"):
        vb.assert_pinned_runtime_versions(check_perceptual=True)

    # RT-27 + /v3: 4-7 kHz hinge floors & physiology anchors calibrated directly from 40 held-out speakers (no Jenny)
    hcal = vb.FORMULA_SPEC["hinge_floor_calibration"]
    assert hcal["band_hz"] == [4000.0, 7000.0]
    assert hcal["n_speakers"] >= 40
    assert all(v > 0 for v in hcal["speakers_above_zero"].values())
    assert vb.FORMULA_SPEC["anchors"]["tile_8pc_floor_pct"] == vb.RT27_TILE_8PC_FLOOR_PCT
    assert vb.FORMULA_SPEC["anchors"]["env_prom_floor_db"] == vb.RT27_ENV_PROM_FLOOR_DB
    assert vb.FORMULA_SPEC["anchors"]["clock_s_floor"] == vb.RT27_CLOCK_S_FLOOR
    assert vb.FORMULA_SPEC["anchors"]["psht_band_lo"] == vb.V3_PSHT_P10_LO
    assert vb.FORMULA_SPEC["anchors"]["psht_band_hi"] == vb.V3_PSHT_P90_HI
    assert vb.FORMULA_SPEC["anchors"]["midband_sharpness_floor_db"] == vb.V3_MIDBAND_SHARP_P10_FLOOR_DB
    assert vb.FORMULA_SPEC["anchors"]["onset_rise20_ceil_ms"] == vb.V3_ONSET_RISE20_P90_CEIL_MS
    assert vb.FORMULA_SPEC["anchors"]["onset_pre_echo_ceil_db"] == vb.V3_ONSET_PRE_ECHO_P90_CEIL_DB
    assert vb.FORMULA_SPEC["anchors"]["mod_gt_12_5hz_lo"] == vb.V3_MOD_GT_12_5HZ_P05_LO
    assert vb.FORMULA_SPEC["anchors"]["mod_gt_12_5hz_hi"] == vb.V3_MOD_GT_12_5HZ_P95_HI

    # C-5 metadata fixups check
    arch_k: dict[str, Any] = {"source_id": "k2-fsa/sherpa-onnx:kokoro-en-v0_19"}
    perf_k: dict[str, Any] = {"host_device": "xbabe1 (AMD Ryzen Threadripper PRO 3995WX 64-Cores)", "speed_host_cpu_model": "xbabe1 (AMD Ryzen Threadripper PRO 3995WX Zen 3)"}
    ev6._apply_metadata_fixups("kokoro_v1_sherpa", "Kokoro old", arch_k, perf_k)
    assert arch_k["source_id"] == "k2-fsa/sherpa-onnx:kokoro-multi-lang-v1_0"
    assert "Zen 2" in perf_k["host_device"] and "Zen 3" not in perf_k["speed_host_cpu_model"] and "Zen 2" in perf_k["speed_host_cpu_model"]
    arch_p: dict[str, Any] = {"precision": "FP32 ONNX"}
    ev6._apply_metadata_fixups("phonon_31m", "Phonon old", arch_p, {})
    assert arch_p["precision"] == "Q8 GGUF"

    # RT-22: n_utts == 100 (153 for Jenny) + non-null [lo, hi] bootstrap CI95 enforced for waveform_measured
    assert vb.FORMULA_SPEC["bootstrap"] == {"n_boot": 200, "seed": 20260601, "ci_level": 0.95}
    bad_n = _make_sample_entry(engine_id="partial_67")
    bad_n["audio_format"]["n_utts"] = 67
    assert any("RT-22" in e for e in vb.validate_entry(bad_n, "partial_67.json", schema))

    bad_jenny_n = _make_sample_entry(engine_id="real_human_jenny_l0_48k", category="real_human")
    bad_jenny_n["audio_format"]["n_utts"] = 100
    assert any("RT-22" in e for e in vb.validate_entry(bad_jenny_n, "real_human_jenny_l0_48k.json", schema))

    good_jenny = _make_sample_entry(engine_id="real_human_jenny_l0_48k", category="real_human")
    assert good_jenny["audio_format"]["n_utts"] == 153
    assert vb.validate_entry(good_jenny, "real_human_jenny_l0_48k.json", schema) == []

    bad_ci = _make_sample_entry(engine_id="missing_ci")
    bad_ci["v6_super_loss"]["composite_ci95"] = None
    assert any("RT-22" in e for e in vb.validate_entry(bad_ci, "missing_ci.json", schema))


def test_rt31_rt32_rt34_ttfa_load_and_honest_heldout() -> None:
    """RT-31 (compute vs audible TTFA), RT-32 (foreign_load_pct + speed_run_id), RT-34 (strictly untrained held-out sub-score)."""
    import numpy as np

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # RT-34: Held-out sub-score MUST include ONLY strictly untrained terms (tile + UTMOS + WER); NEVER env or clock (trained by F8)!
    assert vb.HELDOUT_TERM_KEYS == ("term_tile", "term_utmos", "term_wer")
    assert vb.FORMULA_SPEC["heldout_terms"] == ["term_tile", "term_utmos", "term_wer"]
    assert math.isclose(sum(vb.V6_HELDOUT_WEIGHTS.values()), 1.0, abs_tol=1e-9)
    # Changing env & clock MUST NOT change heldout_composite_score!
    h1 = vb.compute_v6_super_loss_heldout(_full_metrics(max_env_prom_db_60_250hz=1.0, max_clock_s_hop_sweep=0.01))
    h2 = vb.compute_v6_super_loss_heldout(_full_metrics(max_env_prom_db_60_250hz=15.0, max_clock_s_hop_sweep=0.25))
    assert h1 is not None and h1 == h2, f"RT-34 violation: heldout score depended on F8-trained env/clock ({h1} vs {h2})!"
    # Missing any of the 3 untrained terms MUST return None
    for req in ("max_tile_8pc_hop_sweep_pct", "utmos22_mean", "wer_pct"):
        assert vb.compute_v6_super_loss_heldout(_full_metrics(**{req: None})) is None

    # RT-31: Uniform -40 dBFS lead-silence onset detector & compute vs audible TTFA validation
    sr = 16000
    y = np.zeros(sr, dtype=np.float64)
    y[int(0.052 * sr) :] = 0.05  # 52 ms silence before -26 dBFS onset (> -40 dBFS)
    ls = ev6._measure_lead_silence_ms(y, sr, threshold_dbfs=-40.0)
    assert abs(ls - 52.0) < 0.2

    good = _make_sample_entry(engine_id="ttfa_ok")
    assert good["performance"]["compute_ttfa_ms"] == 10.0
    assert good["performance"]["audible_ttfa_ms"] == 60.0
    assert good["performance"]["foreign_load_pct"] == 3.2
    assert good["performance"]["speed_run_id"] == "run_20261209_test"
    assert vb.validate_entry(good, "ttfa_ok.json", schema) == []

    bad_ttfa = _make_sample_entry(engine_id="ttfa_mismatch")
    bad_ttfa["performance"]["audible_ttfa_ms"] = 10.0  # ignores 50 ms lead silence!
    assert any("RT-31" in e for e in vb.validate_entry(bad_ttfa, "ttfa_mismatch.json", schema))


def test_rt22_bootstrap_ci_determinism_on_real_clips() -> None:
    """RT-22: Clip-level bootstrap (seed=20260601) is deterministic and yields valid [lo, hi] CIs."""
    jdir = Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/real_human_jenny_l0_48k")
    ref_p = ev6.DEFAULT_REF_PROFILE
    if not (jdir.is_dir() and ref_p.is_file()):
        pytest.skip("Jenny bench_wavs or anchor bank not present on host")
    bank = json.loads(ref_p.read_text(encoding="utf-8"))
    wavs = sorted(jdir.glob("*.flac"))[:6]
    ev = ev6.evaluate_engine_audio_v6(
        "jenny_boot_smoke", wavs, workers=2, max_clips=6, run_jpc=False, clip_manifest_dir=None,
    )
    c1, h1 = ev6.compute_bootstrap_ci_v6(
        ev["_clip_res"], bank, mos_per_clip=[4.3, 4.4, 4.2, 4.35, 4.25, 4.45],
        wer_per_clip=[(0, 12), (1, 15), (0, 10), (0, 14), (1, 18), (0, 11)],
        n_boot=25, seed=vb.BOOTSTRAP_SEED,
    )
    c2, h2 = ev6.compute_bootstrap_ci_v6(
        ev["_clip_res"], bank, mos_per_clip=[4.3, 4.4, 4.2, 4.35, 4.25, 4.45],
        wer_per_clip=[(0, 12), (1, 15), (0, 10), (0, 14), (1, 18), (0, 11)],
        n_boot=25, seed=vb.BOOTSTRAP_SEED,
    )
    assert c1 == c2 and h1 == h2
    assert c1 is not None and len(c1) == 2 and 0.0 <= c1[0] <= c1[1]
    assert h1 is not None and len(h1) == 2 and 0.0 <= h1[0] <= h1[1]


def test_rt16_common_band_sentinel_zero_leakage_and_sr_invariance(tmp_path: Path) -> None:
    """RT-16: Verify sentinel_common_v6.joblib exists, has 0 Jenny & 0 XSR in train, strong LOCO AUC, and 0.0 SR bias (48k vs 16k)."""
    import soundfile as sf
    import soxr
    import build_sentinel_common_v6 as scv6

    jb_p = scv6.DEFAULT_OUT_JOBLIB
    rc_p = scv6.DEFAULT_OUT_RECEIPT
    if not (jb_p.is_file() and rc_p.is_file()):
        pytest.skip("sentinel_common_v6.joblib not present on host")

    rec = json.loads(rc_p.read_text(encoding="utf-8"))
    assert rec["assertions"]["jenny_not_in_train"] is True
    assert rec["assertions"]["xsr_not_in_train"] is True
    assert rec["assertions"]["strict_16khz_common_band_bottleneck"] is True
    corpora = list(rec["training_data"]["corpus_counts"].keys())
    assert all("jenny" not in c.lower() for c in corpora)
    assert all("xsr" not in c.lower() for c in corpora)
    assert rec["loco_cv"]["loco_oof_auc_ensemble"] >= 0.65
    assert rec["loco_cv"]["group5_oof_auc_ensemble"] >= 0.75

    # Exact sample-rate invariance: 48 kHz clip vs downsampled 16 kHz version MUST yield identical p_human!
    jdir = Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/real_human_jenny_l0_48k")
    if jdir.is_dir():
        p48 = sorted(jdir.glob("*.flac"))[0]
        y48, sr48 = sf.read(str(p48), dtype="float64")
        y16 = soxr.resample(y48, sr48, 16000, quality="HQ")
        p16 = tmp_path / "jenny_16k.wav"
        sf.write(str(p16), y16, 16000, subtype="FLOAT")
        s48 = scv6.score_wavs_sentinel_common([p48], jb_p, workers=1)
        s16 = scv6.score_wavs_sentinel_common([p16], jb_p, workers=1)
        assert abs(s48["p_human_mean"] - s16["p_human_mean"]) < 1e-4, f"SR bias detected: 48k={s48} vs 16k={s16}"


def test_v3_anchor_bank_matches_pinned_formula_constants() -> None:
    """Verify human_ref_profiles_v6.json 40-speaker quantiles match FORMULA_SPEC anchors (zero magic numbers)."""
    ref_p = ev6.DEFAULT_REF_PROFILE
    if not ref_p.is_file():
        pytest.skip("human_ref_profiles_v6.json not present on host")
    bank = json.loads(ref_p.read_text(encoding="utf-8"))
    assert bank["n_speakers"] == 40
    assert all("jenny" not in k.lower() for k in bank["speakers"])
    assert ev6.compute_anchor_set_sha256(bank["speakers"]) == vb.V3_ANCHOR_BANK_FULL_SHA256
    pa = bank["physiology_anchors_v3"]
    assert pa["psht_periodicity_2_4k"]["p10"] == vb.V3_PSHT_P10_LO
    assert pa["psht_periodicity_2_4k"]["p90"] == vb.V3_PSHT_P90_HI
    assert pa["midband_cepstral_sharpness"]["p10"] == vb.V3_MIDBAND_SHARP_P10_FLOOR_DB
    assert pa["onset_rise20_ms"]["p90"] == vb.V3_ONSET_RISE20_P90_CEIL_MS
    assert pa["onset_pre_echo_db"]["p90"] == vb.V3_ONSET_PRE_ECHO_P90_CEIL_DB
    assert pa["mod_gt_12_5hz_share"]["p05"] == vb.V3_MOD_GT_12_5HZ_P05_LO
    assert pa["mod_gt_12_5hz_share"]["p95"] == vb.V3_MOD_GT_12_5HZ_P95_HI


def test_rt41_pinned_anchor_bank_fail_closed(tmp_path: Path) -> None:
    """RT-41: load_pinned_anchor_bank fails closed with SystemExit and NEVER overwrites corrupted/missing banks."""
    missing = tmp_path / "missing_bank.json"
    with pytest.raises(SystemExit):
        ev6.load_pinned_anchor_bank(missing)
    assert not missing.exists()

    corrupt = tmp_path / "corrupt_bank.json"
    corrupt.write_text('{"corrupt": true}\n', encoding="utf-8")
    before = corrupt.read_bytes()
    with pytest.raises(SystemExit):
        ev6.load_pinned_anchor_bank(corrupt)
    assert corrupt.read_bytes() == before, "RT-41 violation: anchor bank was overwritten on load error"

    if ev6.DEFAULT_REF_PROFILE.is_file():
        loaded = ev6.load_pinned_anchor_bank(ev6.DEFAULT_REF_PROFILE)
        assert loaded["n_speakers"] == 40


def test_rt42_evaluate_engine_distance_placeholders_are_none() -> None:
    """RT-42: Direct callers of evaluate_engine_audio_v6 receive None (not 0.0) for anchor-relative distance placeholders."""
    jdir = Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/real_human_jenny_l0_48k")
    if not jdir.is_dir():
        pytest.skip("Jenny bench_wavs not present on host")
    wavs = sorted(jdir.glob("*.flac"))[:2]
    ev = ev6.evaluate_engine_audio_v6(
        "rt42_smoke", wavs, workers=1, max_clips=2, run_jpc=False, sentinel_joblib=None, clip_manifest_dir=None,
    )
    ta = ev["tier_a"]
    for k in (
        "fric_erb_dist",
        "tract_slope_dist",
        "pct_joint_coupling_dist",
        "glottal_lpr_kurtosis_dist",
        "glottal_micro_dist",
        "pct_bandpass_dist",
    ):
        assert ta[k] is None, f"RT-42 violation: {k} placeholder was {ta[k]!r}, expected None"


class _MockConstSentinelClf:
    def __init__(self, p: float) -> None:
        self.p = float(p)

    def predict_proba(self, X: Any) -> Any:
        import numpy as np
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])


def test_rt40_sentinel_crossfit_routing(tmp_path: Path) -> None:
    """RT-40: Training-negative engines & LOCO human corpora route strictly to held-out fold models; unseen engines use full ensemble."""
    import joblib
    import numpy as np
    import soundfile as sf
    import build_sentinel_common_v6 as scv6

    # Create a tiny synthetic 16 kHz voiced clip so feature extraction runs deterministically on any host
    t = np.arange(32000, dtype=np.float64) / 16000.0
    y = 0.2 * np.sin(2.0 * np.pi * 180.0 * t) + 0.08 * np.sin(2.0 * np.pi * 540.0 * t) + 0.02 * np.sin(2.0 * np.pi * 2400.0 * t)
    wav_p = tmp_path / "synth_16k.wav"
    sf.write(str(wav_p), y, 16000, subtype="FLOAT")
    feats = scv6.extract_common_band_sentinel_features(y, 16000)
    assert feats and len(feats) >= 5

    jb_p = tmp_path / "mock_sentinel_v6.joblib"
    mock_bundle = {
        "schema": scv6.SENTINEL_SCHEMA,
        "version": scv6.SENTINEL_VERSION,
        "feature_names": sorted(feats.keys()),
        "weights": {"hgb": 0.5, "cal_logreg": 0.5},
        "hgb": _MockConstSentinelClf(0.80),
        "cal_logreg": _MockConstSentinelClf(0.80),
        "train_tts_engines": ["coqui_vits_ljs", "kokoro_82m"],
        "loco_fold_models": {
            "holdout_hifitts_and_tts_even": {"hgb": _MockConstSentinelClf(0.61), "cal_logreg": _MockConstSentinelClf(0.61), "held_out_corpora": ["hifitts"]},
            "holdout_librittsr_and_tts_odd": {"hgb": _MockConstSentinelClf(0.62), "cal_logreg": _MockConstSentinelClf(0.62), "held_out_corpora": ["librittsr"]},
        },
        "group_fold_models": [
            {"fold": 0, "hgb": _MockConstSentinelClf(0.21), "cal_logreg": _MockConstSentinelClf(0.21), "held_out_groups": ["coqui_vits_ljs"]},
            {"fold": 1, "hgb": _MockConstSentinelClf(0.29), "cal_logreg": _MockConstSentinelClf(0.29), "held_out_groups": ["kokoro_82m"]},
        ],
        "loco_cv": {"loco_oof_auc_ensemble": 0.70, "group5_oof_auc_ensemble": 0.81, "folds": {}},
        "assertions": {"jenny_not_in_train": True, "xsr_not_in_train": True, "rt40_crossfit_fold_models_persisted": True},
    }
    joblib.dump(mock_bundle, str(jb_p))

    r_unseen = scv6.score_wavs_sentinel_common([wav_p], jb_p, workers=1, engine_id="real_human_jenny_l0_48k")
    assert r_unseen["sentinel_eval_protocol"] == "strict_unseen_full_ensemble"
    assert r_unseen["sentinel_out_of_sample"] is True
    assert math.isclose(r_unseen["p_human_mean"], 0.80, abs_tol=1e-4)

    r_comp = scv6.score_wavs_sentinel_common([wav_p], jb_p, workers=1, engine_id="coqui_vits_ljs")
    assert r_comp["sentinel_eval_protocol"] == "group5_crossfit_fold0_held_out"
    assert r_comp["sentinel_out_of_sample"] is True
    assert math.isclose(r_comp["p_human_mean"], 0.21, abs_tol=1e-4)

    r_hifi = scv6.score_wavs_sentinel_common([wav_p], jb_p, workers=1, engine_id="real_human_hifitts_44k")
    assert r_hifi["sentinel_eval_protocol"] == "loco_fold_holdout_hifitts"
    assert r_hifi["sentinel_out_of_sample"] is True
    assert math.isclose(r_hifi["p_human_mean"], 0.61, abs_tol=1e-4)

    # Also verify real frozen bundle on disk if present
    if scv6.DEFAULT_OUT_JOBLIB.is_file():
        real_r = scv6.score_wavs_sentinel_common([wav_p], scv6.DEFAULT_OUT_JOBLIB, workers=1, engine_id="coqui_vits_ljs")
        assert real_r["sentinel_eval_protocol"].startswith("group5_crossfit_fold")
        assert real_r["sentinel_out_of_sample"] is True


def test_rt62_scorer_commit_allowlist_and_clips_sidecar(tmp_path: Path):
    """RT-62: strict validator accepts exact {1b7d49e, 9518967} allowlist, allows clips_json_* provenance, and ignores *.clips.json."""
    schema = json.loads(vb.SCHEMA_PATH.read_text(encoding="utf-8"))
    assert vb.ALLOWED_SCORER_COMMITS == frozenset({"1b7d49e", "9518967"})

    e1 = _make_sample_entry(engine_id="coqui_vits_ljs", native_sr=22050, archive_sr=22050)
    e1["provenance"]["git_sha"] = "1b7d49e"
    assert vb.validate_entry(e1, "coqui_vits_ljs.json", schema, enforce_scorer_commit=True) == []

    e2 = _make_sample_entry(engine_id="xsr_v6_0_0_int8", native_sr=48000, archive_sr=48000)
    e2["provenance"]["git_sha"] = "9518967"
    e2["provenance"]["clips_json_path"] = "xsr_v6_0_0_int8.clips.json"
    e2["provenance"]["clips_json_sha256"] = "b" * 64
    assert vb.validate_entry(e2, "xsr_v6_0_0_int8.json", schema, enforce_scorer_commit=True) == []

    e_bad = _make_sample_entry(engine_id="bad_commit_tts", native_sr=24000, archive_sr=24000)
    e_bad["provenance"]["git_sha"] = "deadbee"
    errs = vb.validate_entry(e_bad, "bad_commit_tts.json", schema, enforce_scorer_commit=True)
    assert any("RT-62" in err for err in errs)

    # validate_directory skips *.clips.json sidecars cleanly
    edir = tmp_path / "engines"
    edir.mkdir()
    (edir / "xsr_v6_0_0_int8.json").write_text(json.dumps(e2), encoding="utf-8")
    (edir / "xsr_v6_0_0_int8.clips.json").write_text(json.dumps({"schema": "xsr.v6_clips/v1", "uids": []}), encoding="utf-8")
    entries, dir_errs = vb.validate_directory(edir, vb.SCHEMA_PATH, strict=False)
    assert dir_errs == [] and len(entries) == 1 and entries[0]["engine_id"] == "xsr_v6_0_0_int8"
