"""Comprehensive unit & integration tests for XSR v6 benchmark schema, super-loss, validator, and dynamic hero plotter."""
from __future__ import annotations

import copy
import json
import math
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


def _make_sample_entry(
    *,
    engine_id: str = "synthetic_clean_48k",
    category: str = "oss_cpu",
    sr: int = 48000,
    scoring_mode: str = "waveform_measured",
    wer_pct: float = 2.8,
    utmos: float = 4.30,
    max_tile: float = 17.0,
    max_env: float = 1.4,
    max_clk: float = 0.012,
    pct_dist: float | None = 0.05,
    psht: float | None = 0.30,
    mid_sh: float | None = 3.80,
    lpr_dist: float | None = 0.04,
    air_12k: float | None = 4.2,
    frozen_sent: float | None = 0.91,
    jpc_mean: float | None = 0.94,
) -> dict[str, Any]:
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
    }
    tb = (
        {
            "air_12khz_ridge_db": air_12k,
            "tile_8pc_8_12k_pct": 21.0,
            "tile_8pc_12_16k_pct": 24.0 if sr >= 44100 else None,
            "clock_s_8_12k": 0.009,
            "env_100hz_8_12k_db": 0.4,
        }
        if sr >= 32000
        else None
    )
    pc = {
        "utmos22_mean": utmos,
        "utmos22_median": utmos,
        "utmos22_p10": max(1.0, utmos - 0.15),
        "utmos22_max": min(5.0, utmos + 0.15),
        "utmos_judge": vb.DEFAULT_UTMOS_JUDGE,
        "wer_pct": wer_pct,
        "wer_judge": vb.DEFAULT_WER_JUDGE,
    }
    score, terms = vb.compute_v6_super_loss({"tier_a_common_band": ta, "perceptual": pc})
    return {
        "schema_version": vb.SCHEMA_VERSION,
        "engine_id": engine_id,
        "display_name": f"Synthetic Model {engine_id}",
        "category": category,
        "architecture": {
            "family": "Test Non-AR",
            "vocoder_type": f"Test Vocoder ({sr // 1000} kHz)",
            "params_m": 42.0,
            "precision": "INT8",
            "license": "Apache-2.0",
            "source_id": f"test/{engine_id}",
        },
        "audio_format": {
            "native_sr_hz": sr,
            "panel_name": "dev_clean100_cased",
            "n_utts": 100,
            "total_audio_sec": 450.0,
        },
        "performance": {
            "hardware_class": "ground_truth" if category == "real_human" else "cpu_1core",
            "host_device": "Human Studio" if category == "real_human" else "Apple M3 Ultra",
            "threads": None if category == "real_human" else 1,
            "streaming": None if category == "real_human" else True,
            "rtfx_med": None if category == "real_human" else 50.0,
            "rtfx_pooled": None if category == "real_human" else 50.0,
            "ttfb_ms_med": None if category == "real_human" else 10.0,
            "lead_silence_ms_med": None if category == "real_human" else 0.0,
            "true_ttfa_ms_med": None if category == "real_human" else 10.0,
            "peak_rss_mb": None if category == "real_human" else 150.0,
            "artifact_mb": None if category == "real_human" else 55.0,
        },
        "v6_super_loss": {
            "formula_version": vb.FORMULA_VERSION,
            "formula_version_sha256": vb.FORMULA_VERSION_SHA256,
            "composite_score": score,
            "term_breakdown": terms,
            "tier_a_common_band": ta,
            "tier_b_studio_fullband": tb,
        },
        "anti_goodhart_sentinel": {
            "excluded_from_training_target": True,
            "sentinel_version": "jpc_frozen_v5" if (sr >= 44100 and jpc_mean is not None) else None,
            "frozen_sentinel_p_human": frozen_sent,
            "jpc_frozen_p_human_mean": jpc_mean if sr >= 44100 else None,
            "jpc_frozen_p_human_median": jpc_mean if sr >= 44100 else None,
        },
        "perceptual": pc,
        "provenance": {
            "measured_utc": "2026-12-09T18:00:00Z",
            "git_sha": "abcdef1",
            "host_os_arch": "Linux/x86_64",
            "host_tag": "xbabe3",
            "scoring_mode": scoring_mode,
            "source_receipt_path": "/tmp/test_wavs",
            "wav_manifest_sha256": "a" * 64,
            "notes": "Unit test fixture.",
        },
    }


def test_v6_weights_form_exact_convex_combination() -> None:
    assert math.isclose(sum(vb.V6_WEIGHTS.values()), 1.0, abs_tol=1e-9)
    assert all(w > 0.0 for w in vb.V6_WEIGHTS.values())


def test_compute_v6_super_loss_anchors_and_monotonicity() -> None:
    # 1. Real human speech anchors near ~0.01-0.08
    human_score, _ = vb.compute_v6_super_loss({
        "max_tile_8pc_hop_sweep_pct": 18.8,
        "max_env_prom_db_60_250hz": 1.65,
        "max_clock_s_hop_sweep": 0.017,
        "pct_joint_coupling_dist": 0.0,
        "psht_periodicity_2_4k": 0.30,
        "midband_cepstral_sharpness": 3.65,
        "glottal_lpr_kurtosis_dist": 0.0,
        "fric_erb_dist": 0.0,
        "tract_slope_dist": 0.0,
        "utmos22_mean": 4.32,
        "wer_pct": 3.2,
    })
    assert 0.0 <= human_score <= 0.08, f"Human anchor out of range: {human_score}"

    # 2. High-MOS clock-tiling model must score poorly (>0.60) despite 4.45 MOS & 1.5% WER
    tiler_score, _ = vb.compute_v6_super_loss({
        "max_tile_8pc_hop_sweep_pct": 65.0,
        "max_env_prom_db_60_250hz": 12.0,
        "max_clock_s_hop_sweep": 0.085,
        "pct_joint_coupling_dist": 0.50,
        "psht_periodicity_2_4k": 0.55,
        "midband_cepstral_sharpness": 3.8,
        "glottal_lpr_kurtosis_dist": 0.20,
        "fric_erb_dist": 0.45,
        "tract_slope_dist": 0.40,
        "utmos22_mean": 4.45,
        "wer_pct": 1.5,
    })
    assert tiler_score > 0.60, f"Clock-tiling model scored too low: {tiler_score}"

    # 3. High-WER / muddy model must be penalized heavily and cannot outrank clean intelligible speech
    clean_score, _ = vb.compute_v6_super_loss({
        "max_tile_8pc_hop_sweep_pct": 19.0,
        "max_env_prom_db_60_250hz": 1.8,
        "max_clock_s_hop_sweep": 0.014,
        "pct_joint_coupling_dist": 0.15,
        "psht_periodicity_2_4k": 0.32,
        "midband_cepstral_sharpness": 3.7,
        "glottal_lpr_kurtosis_dist": 0.05,
        "fric_erb_dist": 0.05,
        "tract_slope_dist": 0.10,
        "utmos22_mean": 4.15,
        "wer_pct": 2.8,
    })
    muddy_score, muddy_terms = vb.compute_v6_super_loss({
        "max_tile_8pc_hop_sweep_pct": 19.0,
        "max_env_prom_db_60_250hz": 1.8,
        "max_clock_s_hop_sweep": 0.014,
        "pct_joint_coupling_dist": 0.15,
        "psht_periodicity_2_4k": 0.10,   # muffled midband
        "midband_cepstral_sharpness": 1.8,  # smeared formants
        "glottal_lpr_kurtosis_dist": 0.05,
        "fric_erb_dist": 0.05,
        "tract_slope_dist": 0.10,
        "utmos22_mean": 4.15,
        "wer_pct": 18.0,  # high WER
    })
    assert muddy_score > clean_score + 0.40
    assert muddy_terms["term_wer"] > 0.35
    assert muddy_terms["term_midband_clarity"] > 0.05

    # 4. Strict Anti-Goodhart invariance: sentinel & Tier-B fields NEVER affect v6_super_loss
    base_m = {
        "max_tile_8pc_hop_sweep_pct": 20.0,
        "max_env_prom_db_60_250hz": 2.0,
        "max_clock_s_hop_sweep": 0.015,
        "pct_joint_coupling_dist": 0.20,
        "psht_periodicity_2_4k": 0.35,
        "midband_cepstral_sharpness": 3.6,
        "glottal_lpr_kurtosis_dist": 0.10,
        "fric_erb_dist": 0.10,
        "tract_slope_dist": 0.15,
        "utmos22_mean": 4.10,
        "wer_pct": 4.0,
    }
    s_a, _ = vb.compute_v6_super_loss({**base_m, "frozen_sentinel_p_human": 0.01, "jpc_frozen_p_human_mean": 0.01, "air_12khz_ridge_db": 20.0})
    s_b, _ = vb.compute_v6_super_loss({**base_m, "frozen_sentinel_p_human": 0.99, "jpc_frozen_p_human_mean": 0.99, "air_12khz_ridge_db": 0.1})
    assert s_a == s_b


def test_schema_validator_fail_closed_invariants() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # Valid 48 kHz & valid 24 kHz entries pass cleanly
    e48 = _make_sample_entry(engine_id="valid_48k", sr=48000)
    assert vb.validate_entry(e48, "valid_48k.json", schema) == []
    e24 = _make_sample_entry(engine_id="valid_24k", sr=24000)
    assert vb.validate_entry(e24, "valid_24k.json", schema) == []

    # Reject non-null tier_b on <=24 kHz system
    bad_sr = copy.deepcopy(e24)
    bad_sr["v6_super_loss"]["tier_b_studio_fullband"] = {
        "air_12khz_ridge_db": 3.0,
        "tile_8pc_8_12k_pct": 20.0,
        "tile_8pc_12_16k_pct": None,
        "clock_s_8_12k": 0.01,
        "env_100hz_8_12k_db": 0.2,
    }
    errs = vb.validate_entry(bad_sr, "valid_24k.json", schema)
    assert any("tier_b_studio_fullband MUST be null" in m for m in errs)

    # Reject Anti-Goodhart firewall violation
    bad_ag = copy.deepcopy(e48)
    bad_ag["anti_goodhart_sentinel"]["excluded_from_training_target"] = False
    errs = vb.validate_entry(bad_ag, "valid_48k.json", schema)
    assert errs

    # Reject tampered composite_score or formula_version_sha256
    bad_score = copy.deepcopy(e48)
    bad_score["v6_super_loss"]["composite_score"] = 0.0001 if e48["v6_super_loss"]["composite_score"] > 0.01 else 0.9999
    errs = vb.validate_entry(bad_score, "valid_48k.json", schema)
    assert any("compute_v6_super_loss" in m for m in errs)

    bad_hash = copy.deepcopy(e48)
    bad_hash["v6_super_loss"]["formula_version_sha256"] = "0" * 64
    errs = vb.validate_entry(bad_hash, "valid_48k.json", schema)
    assert any("formula_version_sha256" in m for m in errs)

    # Reject filename mismatch
    errs = vb.validate_entry(e48, "wrong_name.json", schema)
    assert any("filename must equal" in m for m in errs)

    # Reject NaN / Inf
    bad_nan = copy.deepcopy(e48)
    bad_nan["v6_super_loss"]["tier_a_common_band"]["clock_s_10ms"] = float("nan")
    errs = vb.validate_entry(bad_nan, "valid_48k.json", schema)
    assert any("non-finite" in m for m in errs)


def test_seeded_v6_benchmarks_strict_validation_and_compiler(tmp_path: Path) -> None:
    entries, errors = vb.validate_directory(V6_DIR / "engines", SCHEMA_PATH, strict=True)
    assert errors == [], f"Strict validation failed: {errors}"
    assert len(entries) >= 30, f"Expected >= 30 seeded v6 benchmark entries, found {len(entries)}"

    humans = [e for e in entries if e["category"] == "real_human"]
    assert len(humans) >= 2
    for h in humans:
        assert h["v6_super_loss"]["composite_score"] <= 0.12

    # Verify summary & VSix LaTeX compiler in isolated temp dir
    s_dir = tmp_path / "summary"
    p_dir = tmp_path / "paper_data"
    master = vb.compile_outputs(entries, summary_dir=s_dir, paper_data_dir=p_dir)
    assert master["n_entries"] == len(entries)
    assert (s_dir / "leaderboard_v6_superloss.json").is_file()
    assert (s_dir / "leaderboard_v6_superloss.csv").is_file()
    assert (s_dir / "leaderboard_v6_superloss.md").is_file()

    macros_txt = (p_dir / "v6_superloss_macros.tex").read_text(encoding="utf-8")
    assert f"\\newcommand{{\\VSixBenchCount}}{{{len(entries)}}}" in macros_txt
    assert "??" not in macros_txt
    import re as _re
    for m_name, m_val in _re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macros_txt):
        assert m_name.startswith("VSix"), f"Macro missing VSix prefix: {m_name}"
        assert m_val.strip().lower() not in ("", "nan", "inf", "-inf", "none", "n/a"), f"Bad macro value: {m_name}={m_val}"
    assert (p_dir / "v6_superloss_table.tex").is_file()
    assert (p_dir / "v6_economics_table.tex").is_file()


def test_hero_plotter_dynamic_labels_zero_overlap_42_systems(tmp_path: Path) -> None:
    # Build synthetic 42-OSS-system stress test with dense clusters + 3 humans + XSR v5 + XSR v6
    rows: list[dict[str, Any]] = [
        {"engine_id": "real_human_jenny_l0_48k", "display_name": "Real Human Jenny (48 kHz)", "category": "real_human", "x": None, "y": 0.015, "utmos": 4.36, "wer": 3.67, "n_utts": "91", "host_device": "Human Studio"},
        {"engine_id": "real_human_librittsr_24k", "display_name": "Real Human LibriTTS-R (24 kHz)", "category": "real_human", "x": None, "y": 0.036, "utmos": 4.27, "wer": 2.39, "n_utts": "100", "host_device": "Human Audiobook"},
        {"engine_id": "real_human_hifitts_44k", "display_name": "Real Human HiFi-TTS (44.1 kHz)", "category": "real_human", "x": None, "y": 0.028, "utmos": None, "wer": None, "n_utts": "100", "host_device": "Human Studio"},
        {"engine_id": "xsr_v5_0_0_int8", "display_name": "XSR v5.0.0 (Pure-Rust INT8, 48 kHz)", "category": "xsr", "x": 72.0, "y": 0.145, "utmos": 3.92, "wer": 3.55, "n_utts": "100", "host_device": "Apple M3 Ultra"},
        {"engine_id": "xsr_v6_0_0_int8", "display_name": "XSR v6.0.0 (Pure-Rust INT8, 48 kHz)", "category": "xsr", "x": 78.5, "y": 0.048, "utmos": 4.34, "wer": 2.40, "n_utts": "100", "host_device": "Apple M3 Ultra"},
    ]
    for i in range(42):
        # Clustered speeds spanning 0.01x .. 300x and super-losses 0.12 .. 1.65
        rtfx = 0.01 * (30000.0 ** (i / 41.0))
        sl = 0.12 + 1.45 * ((i * 7 % 41) / 41.0)
        cat = "oss_gpu" if (i % 7 == 0) else "oss_cpu"
        rows.append({
            "engine_id": f"oss_model_{i:02d}",
            "display_name": f"Vendor SynthModel-{i:02d} (ONNX, 24 kHz)",
            "category": cat,
            "x": rtfx,
            "y": sl,
            "utmos": 4.0,
            "wer": 3.5,
            "n_utts": "100",
            "host_device": "CPU 1c",
        })

    # Latest XSR must pick ONLY v6 (never v3, v4, v5) — §7d invariant
    rows_with_lineage = [
        {"engine_id": "xsr_v3_0_0", "display_name": "XSR v3.0.0 (48 kHz)", "category": "xsr", "x": 45.1, "y": 0.511, "utmos": 4.03, "wer": 5.35, "n_utts": "100", "host_device": "Apple M3 Ultra"},
        {"engine_id": "xsr_v4_0_0", "display_name": "XSR v4.0.0 (48 kHz)", "category": "xsr", "x": 56.1, "y": 1.556, "utmos": 4.15, "wer": 5.03, "n_utts": "100", "host_device": "Apple M3 Ultra"},
    ] + rows
    latest = hero.latest_xsr_rows(rows_with_lineage)
    assert [r["engine_id"] for r in latest] == ["xsr_v6_0_0_int8"]
    # Confirm SVG rendered from rows_with_lineage contains XSR v6 and ZERO XSR v3/v4/v5 text!
    svg_out = tmp_path / "hero_s7d.svg"
    ofmplot_py = Path("/home/ubuntu/venvs/ofmplot/bin/python")
    try:
        hero.plot_hero(rows_with_lineage, "light", svg_out)
    except ImportError:
        import csv as _csv
        csv_s7d = tmp_path / "s7d.csv"
        with open(csv_s7d, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["engine_id", "display_name", "category", "rtfx_med", "v6_super_loss", "utmos22_mean", "wer_pct", "n_utts", "host_device"])
            w.writeheader()
            for r in rows_with_lineage:
                w.writerow({
                    "engine_id": r["engine_id"], "display_name": r["display_name"], "category": r["category"],
                    "rtfx_med": "" if r["x"] is None else r["x"], "v6_super_loss": r["y"],
                    "utmos22_mean": "" if r["utmos"] is None else r["utmos"], "wer_pct": "" if r["wer"] is None else r["wer"],
                    "n_utts": r["n_utts"], "host_device": r["host_device"],
                })
        subprocess.run(
            [str(ofmplot_py), "-c", f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); import plot_v6_hero as h; h.plot_hero(h.load_leaderboard_csv({str(csv_s7d)!r}), 'light', {str(svg_out)!r})"],
            check=True,
        )
    svg_txt = svg_out.read_text(encoding="utf-8")
    assert "XSR v6" in svg_txt
    for old_lbl in ("XSR v3", "XSR v4", "XSR v5"):
        assert old_lbl not in svg_txt, f"§7d violation: older XSR label {old_lbl!r} found in hero figure!"

    # Dynamic short label must strip noisy parentheticals and append (GPU) for GPU rows
    assert "(ONNX" not in hero.derive_short_label(rows[5])
    assert hero.derive_short_label(rows[5]).endswith("(GPU)")

    # Collision-free placement test on 42 OSS systems (deterministic + zero pairwise overlaps)
    comp = [r for r in rows if r["category"].startswith("oss")]
    reserved = [(0.0, 380.0, 740.0, 440.0), (0.0, 0.0, 210.0, 70.0)]
    p1 = hero.compute_label_placements(
        comp, xlim=(3e-3, 3000.0), ylim=(1.8, -0.06), ax_width_pt=740.0, ax_height_pt=440.0,
        fontsize=9.5, reserved_boxes=reserved, extra_markers=[(78.5, 0.048, 15.0)],
    )
    p2 = hero.compute_label_placements(
        comp, xlim=(3e-3, 3000.0), ylim=(1.8, -0.06), ax_width_pt=740.0, ax_height_pt=440.0,
        fontsize=9.5, reserved_boxes=reserved, extra_markers=[(78.5, 0.048, 15.0)],
    )
    assert len(p1) >= 24, f"Expected >=24 placed labels on 42-system stress test, got {len(p1)}"
    assert [x["box"] for x in p1] == [x["box"] for x in p2], "Label placement must be deterministic"

    for i in range(len(p1)):
        bi = p1[i]["box"]
        assert bi[0] >= 4.0 and bi[1] >= 4.0 and bi[2] <= 736.0 and bi[3] <= 436.0
        for rb in reserved:
            assert not hero._boxes_overlap(bi, rb, pad=1.0), f"Overlap with reserved box: {p1[i]['engine_id']}"
        for j in range(i + 1, len(p1)):
            assert not hero._boxes_overlap(bi, p1[j]["box"], pad=2.0), (
                f"Label overlap between {p1[i]['engine_id']} and {p1[j]['engine_id']}"
            )

    # Render dark PNG and light PDF cleanly (uses in-process matplotlib or ofmplot venv)
    png_out = tmp_path / "hero_dark.png"
    pdf_out = tmp_path / "hero_light.pdf"
    ofmplot_py = Path("/home/ubuntu/venvs/ofmplot/bin/python")
    try:
        hero.plot_hero(rows, "dark", png_out)
        hero.plot_hero(rows, "light", pdf_out)
    except ImportError:
        assert ofmplot_py.is_file(), "Neither system matplotlib nor /home/ubuntu/venvs/ofmplot/bin/python available"
        csv_tmp = tmp_path / "stress42.csv"
        import csv as _csv
        with open(csv_tmp, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["engine_id", "display_name", "category", "rtfx_med", "v6_super_loss", "utmos22_mean", "wer_pct", "n_utts", "host_device"])
            w.writeheader()
            for r in rows:
                w.writerow({
                    "engine_id": r["engine_id"],
                    "display_name": r["display_name"],
                    "category": r["category"],
                    "rtfx_med": "" if r["x"] is None else r["x"],
                    "v6_super_loss": r["y"],
                    "utmos22_mean": "" if r["utmos"] is None else r["utmos"],
                    "wer_pct": "" if r["wer"] is None else r["wer"],
                    "n_utts": r["n_utts"],
                    "host_device": r["host_device"],
                })
        subprocess.run(
            [str(ofmplot_py), str(SCRIPTS_DIR / "plot_v6_hero.py"), "--csv", str(csv_tmp), "--png", str(png_out), "--pdf", str(pdf_out)],
            check=True,
        )
    assert png_out.is_file() and png_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf_out.is_file() and pdf_out.read_bytes()[:5] == b"%PDF-"


def test_five_host_fleet_sharding_partition_and_weighting() -> None:
    import eval_v6_competitor_superloss as ev6

    assert set(ev6.FLEET_HOSTS.keys()) == {"xbabe0", "xbabe1", "xbabe2", "xbabe3", "xbabe4"}
    assert ev6.FLEET_HOSTS["xbabe0"]["cores"] == 128
    assert ev6.FLEET_HOSTS["xbabe1"]["cores"] == 102
    assert ev6.FLEET_HOSTS["xbabe2"]["cores"] == 128
    assert ev6.FLEET_HOSTS["xbabe3"]["cores"] == 128
    assert ev6.FLEET_HOSTS["xbabe4"]["cores"] == 32

    engines = [f"engine_{i:02d}" for i in range(35)]
    weights = [ev6.FLEET_HOSTS[h]["cores"] for h in sorted(ev6.FLEET_HOSTS.keys())]
    b1 = ev6.assign_fleet_shards(engines, shard_total=5, weights=weights)
    b2 = ev6.assign_fleet_shards(list(reversed(engines)), shard_total=5, weights=weights)
    assert b1 == b2, "Fleet shard assignment must be deterministic and input-order invariant"
    flat = [e for bucket in b1 for e in bucket]
    assert len(flat) == len(engines)
    assert set(flat) == set(engines), "Shards must form a disjoint full partition"
    # 128c hosts must receive strictly more engines than 32c xbabe4
    assert len(b1[0]) > len(b1[4])
    assert len(b1[4]) >= 1


def test_shard_manifest_tsv_schema_and_resume_skip(tmp_path: Path) -> None:
    import eval_v6_competitor_superloss as ev6

    manifest = tmp_path / "shard_manifest.tsv"
    ev6.upsert_shard_manifest(
        manifest,
        engine_id="kokoro_82m",
        stage="score",
        host="xbabe2",
        workers=32,
        wav_root="/tmp/wavs/kokoro_82m",
        status="done",
        receipt_path="benchmarks/v6/engines/kokoro_82m.json",
        sha256="b" * 64,
        started_mt="2026-12-09T12:00:00-0700",
        finished_mt="2026-12-09T12:01:00-0700",
    )
    header = manifest.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert tuple(header) == ev6.SHARD_MANIFEST_COLS
    assert header == [
        "engine_id", "stage", "host", "workers", "wav_root",
        "status", "receipt_path", "sha256", "started_mt", "finished_mt",
    ]
    rows = ev6.read_shard_manifest(manifest)
    assert ("kokoro_82m", "score") in rows
    assert rows[("kokoro_82m", "score")]["host"] == "xbabe2"

    # Test resumable SHA-256 skip
    wdir = tmp_path / "wavs"
    wdir.mkdir()
    w1 = wdir / "001.wav"
    w1.write_bytes(b"RIFFtestwav1")
    sha = ev6._wav_manifest_sha256([w1])
    edir = tmp_path / "engines"
    edir.mkdir()
    entry = _make_sample_entry(engine_id="kokoro_82m", sr=16000)
    entry["provenance"]["wav_manifest_sha256"] = sha
    (edir / "kokoro_82m.json").write_text(json.dumps(entry), encoding="utf-8")

    ok, got_sha = ev6.can_resume_skip("kokoro_82m", [w1], edir, max_clips=10)
    assert ok is True and got_sha == sha

    # Mutate WAV -> resume must NOT skip
    w1.write_bytes(b"RIFFmodifiedwav")
    ok2, _ = ev6.can_resume_skip("kokoro_82m", [w1], edir, max_clips=10)
    assert ok2 is False


