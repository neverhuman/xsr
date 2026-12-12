"""Leak guards and layout smoke tests for the v6 hero and the paper figure suite (Figures 1-4).

What is pinned here:
  (a) a synthetic 30-engine roster renders all four figures (plus the README hero) without an exception;
  (b) RT-7: `xsr_v3` / `xsr_v4` / `xsr_v5` rows are rejected by the guards and never reach the hero or
      Figures 1-3, neither as a drawn row nor as a string anywhere on the figure;
  (c) RT-38 / G-4: no GPU / Metal engine sits on the 1-core CPU speed axis;
  (d) the label solver leaves zero overlapping label boxes on 30 engines.
Also pinned: RT-51 (one speed host per CPU axis), RT-40 (sentinel only on request), RT-6 / RT-21 (economics).

The guards and the solver are pure Python and run in-process. Rendering needs matplotlib, which the test
interpreter does not have to provide: figures are rendered once in a subprocess (`XSR_PLOT_PYTHON`, else
the `ofmplot` venv, else this interpreter) and asserted through the audit JSON each figure writes.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import plot_v6_hero as hero  # noqa: E402
import plot_v6_paper_suite as suite  # noqa: E402

LEGACY_IDS = ["xsr_v3_0_0", "xsr_v4_0_0", "xsr_v5_0_0_int8"]
V6_IDS = ["xsr_v6_0_0_int8", "xsr_v6_0_0_trackA_int8"]
ACCEL_IDS = {"kokoro_82m_gpu", "soprano_1_1_gpu", "qwen3_tts_06b_mlx", "xtts_v2_gpu"}
PENDING_ID = "cosyvoice2_pending"
LEAK_FIGURES = ("hero", "fig1", "fig2", "fig3")  # everything that plots leaderboard rows


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _synthetic_rows() -> list[dict[str, Any]]:
    return hero.rows_from_entries(suite.build_synthetic_leaderboard()["entries"])


def _plot_python() -> str:
    """First interpreter that can import matplotlib."""
    candidates = [os.environ.get("XSR_PLOT_PYTHON"), "/home/ubuntu/venvs/ofmplot/bin/python", sys.executable]
    for cand in candidates:
        # os.access, not Path.exists: on a host where /home/ubuntu exists but is unreadable (CI guests),
        # Path.exists raises PermissionError instead of returning False.
        if cand and os.access(cand, os.X_OK):
            probe = subprocess.run([cand, "-c", "import matplotlib, numpy"], capture_output=True)
            if probe.returncode == 0:
                return cand
    pytest.fail("no Python interpreter with matplotlib found; point XSR_PLOT_PYTHON at one")


def _plot_env(scratch: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(scratch / "mplcfg"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return env


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """All four figures plus the dark README hero, rendered once from the synthetic 30-engine roster."""
    out = tmp_path_factory.mktemp("v6_suite")
    proc = subprocess.run(
        [_plot_python(), str(SCRIPTS_DIR / "plot_v6_paper_suite.py"), "--synthetic-preview", str(out), "--dpi", "110"],
        capture_output=True, text=True, env=_plot_env(out), cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"suite render failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr[-4000:]}"
    audits = {
        "hero": json.loads((out / "audit" / "hero_v6_superloss_speed_dark.audit.json").read_text(encoding="utf-8")),
        **{fig: json.loads((out / "audit" / f"{stem}.audit.json").read_text(encoding="utf-8")) for fig, stem in suite.FIG_STEMS.items()},
    }
    return {"out": out, "audits": audits, "leaderboard": json.loads((out / "synthetic_leaderboard_v6.json").read_text(encoding="utf-8"))}


def _drawn_ids(audit: dict[str, Any]) -> set[str]:
    return {str(i) for ids in audit["drawn"].values() for i in ids}


def _png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    return struct.unpack(">II", head[16:24])


# ---------------------------------------------------------------------------
# (b) RT-7 guards, in-process
# ---------------------------------------------------------------------------

def test_synthetic_roster_is_30_engines_plus_rows_that_must_never_be_drawn() -> None:
    ros = hero.build_roster(_synthetic_rows())
    drawn = ros["humans"] + ros["cpu"] + ros["accel"] + [ros["xsr"]] + ros["variants"]
    assert (len(ros["humans"]), len(ros["cpu"]), len(ros["accel"]), 1 + len(ros["variants"])) == (3, 21, 4, 2)
    assert len(drawn) == 30
    assert ros["xsr"]["engine_id"] == "xsr_v6_0_0_int8"
    assert [r["engine_id"] for r in ros["variants"]] == ["xsr_v6_0_0_trackA_int8"]
    assert ros["dropped_legacy_xsr"] == LEGACY_IDS
    assert PENDING_ID in ros["skipped_pending"]
    drawn_ids = {r["engine_id"] for r in drawn}
    assert not drawn_ids & set(LEGACY_IDS) and PENDING_ID not in drawn_ids


@pytest.mark.parametrize("legacy_id", LEGACY_IDS)
def test_rt7_guard_rejects_each_legacy_xsr_version(legacy_id: str) -> None:
    assert hero.is_legacy_xsr(legacy_id)
    assert hero.is_legacy_xsr({"engine_id": legacy_id, "category": "xsr"})
    with pytest.raises(SystemExit, match="RT-7"):
        hero.assert_v6_only([{"engine_id": "kokoro_82m", "category": "oss_cpu"}, {"engine_id": legacy_id, "category": "xsr"}], "test")
    with pytest.raises(SystemExit, match="RT-7"):
        hero.assert_v6_only([legacy_id], "test")


def test_rt7_guard_accepts_v6_and_non_xsr_rows() -> None:
    for eid in V6_IDS + ["kokoro_82m", "xtts_v2_gpu", "real_human_jenny_l0_48k"]:
        assert not hero.is_legacy_xsr(eid), eid
    hero.assert_v6_only(V6_IDS + ["kokoro_82m"], "test")
    # An XSR row whose version cannot be parsed is treated as legacy, never waved through.
    assert hero.is_legacy_xsr({"engine_id": "xsr_nightly", "category": "xsr"})


def test_rt7_text_scan_flags_legacy_version_strings_only() -> None:
    texts = ["XSR v5.0.0", "XSR v6.0.0", "xsr_v4_0_0", "XSR-v3", "Coqui XTTS-v2", "Silero v3_en", "v5 frozen graph + hvo6", "Track A · v5 graph + hvo6"]
    assert hero.legacy_xsr_mentions(texts) == ["XSR v5.0.0", "xsr_v4_0_0", "XSR-v3"]


def test_rt7_fails_closed_without_a_v6_row_and_preview_fallback_draws_no_xsr() -> None:
    rows = [r for r in _synthetic_rows() if r["engine_id"] not in V6_IDS]
    with pytest.raises(SystemExit, match="RT-7"):
        hero.build_roster(rows)
    with pytest.raises(SystemExit, match="RT-7"):
        hero.latest_xsr_rows(rows)
    ros = hero.build_roster(rows, allow_preview_fallback=True)
    assert ros["xsr"] is None and ros["variants"] == []
    assert ros["dropped_legacy_xsr"] == LEGACY_IDS
    assert not any(hero.is_xsr_row(r) for r in ros["cpu"] + ros["accel"] + ros["humans"])


def test_rt7_suite_roster_for_figures_2_and_3_uses_the_same_gate() -> None:
    lb = suite.build_synthetic_leaderboard()
    ros = suite.suite_roster(lb)
    ids = {r["engine_id"] for r in ros["humans"] + ros["cpu"] + ros["accel"] + [ros["xsr"]] + ros["variants"]}
    assert not ids & set(LEGACY_IDS) and PENDING_ID not in ids
    lb_no_v6 = {**lb, "entries": [e for e in lb["entries"] if e["engine_id"] not in V6_IDS]}
    with pytest.raises(SystemExit, match="RT-7"):
        suite.suite_roster(lb_no_v6)


# ---------------------------------------------------------------------------
# (c) GPU / Metal never on the 1-core CPU axis, in-process
# ---------------------------------------------------------------------------

def test_cpu_axis_classification_keeps_accelerators_off() -> None:
    ros = hero.build_roster(_synthetic_rows())
    assert {r["engine_id"] for r in ros["accel"]} == ACCEL_IDS
    assert not {r["engine_id"] for r in ros["cpu"]} & ACCEL_IDS
    assert all(hero.is_one_core_cpu(r) for r in ros["cpu"] + [ros["xsr"]] + ros["variants"])
    assert not any(hero.is_one_core_cpu(r) for r in ros["accel"] + ros["humans"])
    for hw in ("gpu_cuda", "gpu_metal", "gpu_unspecified", "npu"):
        row = {"engine_id": f"x_{hw}", "category": "oss_cpu", "hardware_class": hw, "x": 50.0, "y": 0.3}
        assert hero.is_accelerator(row) and not hero.is_one_core_cpu(row), hw
        with pytest.raises(SystemExit, match="RT-38"):
            hero.assert_cpu_axis_clean([row], "test")
    # A GPU-category row with no hardware class recorded still stays off the CPU axis.
    assert hero.is_accelerator({"engine_id": "mystery_gpu", "category": "oss_gpu"})
    # An XSR row that was not measured on one CPU core is refused outright.
    rows = _synthetic_rows()
    next(r for r in rows if r["engine_id"] == "xsr_v6_0_0_int8")["hardware_class"] = "gpu_metal"
    with pytest.raises(SystemExit, match="RT-38"):
        hero.build_roster(rows)


# ---------------------------------------------------------------------------
# (d) label solver, in-process
# ---------------------------------------------------------------------------

def _solver_items(width_pt: float, height_pt: float, fontsize: float) -> tuple[list[dict[str, Any]], list[hero.Box]]:
    """The 23 CPU-axis systems of the synthetic roster laid out on a log-x panel of the given size."""
    ros = hero.build_roster(_synthetic_rows())
    pts = ros["cpu"] + [ros["xsr"]] + ros["variants"]
    lx0, lx1 = math.log10(0.003), math.log10(1000.0)
    y_bot, y_top = 1.0, -0.05
    items = []
    for r in pts:
        y = min(float(r["y"]), 0.98)
        text = hero.derive_short_label(r)
        items.append({
            "id": r["engine_id"], "row": r, "marker_r": 4.5, "priority": 0 if hero.is_xsr_row(r) else 3,
            "px": (math.log10(float(r["x"])) - lx0) / (lx1 - lx0) * width_pt, "py": (y - y_bot) / (y_top - y_bot) * height_pt,
            "w": len(text) * fontsize * 0.56 + 4.0, "h": fontsize * 1.3 + 2.0,
        })
    band = (0.0, (0.118 - y_bot) / (y_top - y_bot) * height_pt, width_pt, (0.074 - y_bot) / (y_top - y_bot) * height_pt)
    return items, [band]


@pytest.mark.parametrize("size", [(580.0, 250.0, 8.4), (330.0, 165.0, 6.0)], ids=["hero_panel", "paper_panel"])
def test_label_solver_places_every_label_with_zero_overlap(size: tuple[float, float, float]) -> None:
    w, h, fs = size
    items, hard = _solver_items(w, h, fs)
    bounds = (3.0, 3.0, w - 3.0, h - 3.0)
    placed, unplaced = hero.solve_label_layout(items, bounds=bounds, hard_boxes=hard)
    assert unplaced == [] and len(placed) == len(items) == 23
    boxes = [p["box"] for p in placed]
    assert hero.count_box_overlaps(boxes) == 0
    for p in placed:
        b = p["box"]
        assert b[0] >= bounds[0] and b[1] >= bounds[1] and b[2] <= bounds[2] and b[3] <= bounds[3]
        assert not any(hero._boxes_overlap(b, hb) for hb in hard), f"{p['id']} sits on the human band"
        for it in items:
            mr = it["marker_r"]
            assert not hero._boxes_overlap(b, (it["px"] - mr, it["py"] - mr, it["px"] + mr, it["py"] + mr)), f"{p['id']} covers the marker of {it['id']}"
    # Same input, same layout.
    again, _ = hero.solve_label_layout(items, bounds=bounds, hard_boxes=hard)
    assert [(p["id"], p["box"]) for p in again] == [(p["id"], p["box"]) for p in placed]


def test_label_solver_leaves_a_label_out_rather_than_overlap() -> None:
    # Ten coincident points in a panel with room for far fewer labels.
    items = [{"id": f"e{i}", "px": 40.0, "py": 20.0, "w": 60.0, "h": 12.0, "marker_r": 4.0} for i in range(10)]
    placed, unplaced = hero.solve_label_layout(items, bounds=(0.0, 0.0, 110.0, 40.0))
    assert unplaced and len(placed) + len(unplaced) == 10
    assert hero.count_box_overlaps([p["box"] for p in placed]) == 0


def test_spread_1d_keeps_order_gaps_and_bounds() -> None:
    targets, heights = [50.0, 49.0, 48.5, 10.0, 9.0], [8.0, 8.0, 8.0, 8.0, 8.0]
    centers = hero.spread_1d(targets, heights, 2.0, 60.0, gap=1.5)
    spans = sorted(((c - 4.0, c + 4.0) for c in centers), reverse=True)
    assert all(lo >= 2.0 - 1e-9 and hi <= 60.0 + 1e-9 for lo, hi in spans)
    assert all(upper[0] - lower[1] >= 1.5 - 1e-9 for upper, lower in zip(spans, spans[1:]))
    assert centers == sorted(centers, reverse=True)  # the top-to-bottom order of the targets is kept


# ---------------------------------------------------------------------------
# Provenance, sentinel and economics rules, in-process
# ---------------------------------------------------------------------------

def test_figure_file_names_are_the_ones_the_paper_includes() -> None:
    assert suite.FIG_STEMS == {
        "fig1": "v6_hero_superloss_speed",
        "fig2": "fig2_v6_physiology_breakdown",
        "fig3": "fig3_v6_energy_economics",
        "fig4": "fig4_v6_ablation_and_sentinel",
    }
    # One Figure 1 PDF name whichever script writes it; the hero PNG defaults to the path README.md embeds; and the
    # suite's light PNG preview cannot land on the dark hero that generate_v6_plots.py writes.
    cli = inspect.getsource(hero.main)
    assert f'docs/paper/figures/{suite.FIG_STEMS["fig1"]}.pdf' in cli
    assert "docs/images/xsr_v6_hero_superloss_vs_speed.png" in cli
    assert suite.FIG1_PREVIEW_STEM != suite.FIG_STEMS["fig1"]


def test_speed_multiple_label_never_rounds_a_slow_engine_to_zero() -> None:
    assert hero.speed_multiple_label(0.05) == "0.05×"
    assert hero.speed_multiple_label(0.62) == "0.62×"
    assert hero.speed_multiple_label(3.25) == "3.2×"
    assert hero.speed_multiple_label(74.8) == "75×"
    assert hero.speed_multiple_label(1234.5) == "1,234×"
    assert hero.speed_multiple_label(None) == "" and hero.speed_multiple_label(0.0) == ""


def test_rt24_speed_host_label_comes_from_the_receipts() -> None:
    zen2 = [{"speed_host_cpu_model": "AMD EPYC 7R32"}] * 3
    assert hero.speed_host_label(zen2) == "1-core AMD EPYC 7R32 (Zen 2)"
    tr = [{"speed_host_cpu_model": "AMD Ryzen Threadripper PRO 3995WX 64-Cores"}]
    assert hero.speed_host_label(tr) == "1-core AMD Ryzen Threadripper PRO 3995WX (Zen 2)"
    mixed = hero.speed_host_label(tr * 2 + [{"host_device": "Apple M3 Ultra"}])
    assert "MIXED" in mixed and "Threadripper" in mixed and "Apple M3 Ultra" in mixed
    assert "not recorded" in hero.speed_host_label([{}])


def test_rt51_hero_refuses_a_cpu_speed_axis_measured_on_more_than_one_host() -> None:
    rows = _synthetic_rows()
    assert hero.assert_single_speed_host(hero.build_roster(rows)["cpu"], "test") is False
    # Half the open-source rows re-labelled as measured on Apple silicon: not like-for-like any more.
    mixed = [dict(r) for r in rows]
    for r in [r for r in mixed if r["category"] == "oss_cpu"][:8]:
        r["speed_host_cpu_model"] = "Apple M4 Max"
    with pytest.raises(SystemExit, match="RT-51"):
        hero.render_hero(mixed, "dark", "unused.png")
    with pytest.raises(SystemExit, match="RT-51"):
        hero.plot_hero(mixed, "light", "unused.pdf")
    cpu_axis = [r for r in mixed if r["category"] in ("oss_cpu", "xsr") and r["engine_id"] not in LEGACY_IDS and r["rank_status"] == "ranked" and hero.is_one_core_cpu(r)]
    assert hero.speed_host_models(cpu_axis) == (["AMD Ryzen Threadripper PRO 3995WX (Zen 2)", "Apple M4 Max"], 0)
    assert hero.assert_single_speed_host(cpu_axis, "test", allow_mixed=True) is True  # explicit preview opt-out
    # A host recorded on only some rows cannot establish a single-host axis either.
    partial = [dict(r) for r in rows]
    next(r for r in partial if r["engine_id"] == "xsr_v6_0_0_int8")["speed_host_cpu_model"] = None
    with pytest.raises(SystemExit, match="RT-51"):
        hero.render_hero(partial, "dark", "unused.png")
    # Redteam 02:37Z gap: a roster where NO CPU row records speed_host_cpu_model must also fail closed.
    all_missing = [dict(r, speed_host_cpu_model=None) for r in rows]
    with pytest.raises(SystemExit, match="RT-51"):
        hero.render_hero(all_missing, "dark", "unused.png")
    assert hero.assert_single_speed_host([{"speed_host_cpu_model": None}], "test", allow_mixed=True) is True
    # Two machines with the same CPU model are one host class.
    same = [{"speed_host_cpu_model": "AMD Ryzen Threadripper PRO 3995WX 64-Cores"}, {"speed_host_cpu_model": "xbabe1 (AMD Ryzen Threadripper PRO 3995WX 64-Cores)"}]
    assert hero.assert_single_speed_host(same, "test") is False


def test_rt40_sentinel_needs_the_flag_and_the_loco_auc() -> None:
    assert inspect.signature(hero.render_hero).parameters["include_crossfit_sentinel"].default is False
    with pytest.raises(SystemExit, match="RT-40"):
        hero.render_hero(_synthetic_rows(), "dark", "unused.png", include_crossfit_sentinel=True, sentinel_loco_auc=None)


def test_hero_geometry_defaults_match_the_readme_contract() -> None:
    assert tuple(hero.LAYOUTS["hero"]["figsize"]) == (12.0, 7.2)
    assert inspect.signature(hero.render_hero).parameters["dpi"].default == 300
    lay = hero.LAYOUTS["hero"]
    assert 0.12 <= lay["strip"] / lay["figsize"][0] <= 0.18  # detached GPU / Metal strip


def test_rt21_rt6_energy_is_marked_measured_or_modelled_and_nulls_are_skipped() -> None:
    assert suite.energy_of({"economics": {"measured_j_per_audio_s": 0.07, "energy_mj_per_audio_sec": 162.6}}) == (0.07, "measured")
    assert suite.energy_of({"performance": {"energy": {"net_j_per_audio_s": 0.05}}}) == (0.05, "measured")
    val, kind = suite.energy_of({"economics": {"energy_mj_per_audio_sec": 162.6}})
    assert kind == "modelled" and val == pytest.approx(0.1626)
    null_econ = {"economics": {"energy_mj_per_audio_sec": None, "cost_usd_per_1m_chars": None}}
    assert suite.energy_of(null_econ) == (None, "none") and suite.cost_of(null_econ) is None
    lb = suite.build_synthetic_leaderboard()
    slow = [e for e in lb["entries"] if e["performance"]["rtfx_med"] is not None and e["performance"]["rtfx_med"] < 0.1]
    assert slow and all(suite.energy_of(e) == (None, "none") and suite.cost_of(e) is None for e in slow)


def test_formula_weights_must_match_the_three_pillars() -> None:
    wts = suite.formula_weights(suite.build_synthetic_leaderboard())
    assert len(wts) == 11 and sum(wts.values()) == pytest.approx(1.0)
    shares = [sum(wts[t] for t in terms) for _, terms in suite.PILLARS]
    assert shares == pytest.approx([0.24, 0.48, 0.28])
    with pytest.raises(SystemExit, match="formula terms changed"):
        suite.formula_weights({"formula_weights": {**wts, "term_new": 0.0}})


TRACK_LOG = """[Stage1-v6] RT-33 Active/Frozen-Sentinel split ENABLED (partition_sha256={part}...)
  >>> [DEV L1 v6/{arch} step 500] l1=0.1121 | ridge12k=-3.93dB | clkS=0.0151/0.0180 | w1=22.16ms | jit=nan shim=nan hf=nan
  >>> [SENTINEL controller_dev step 500] T_min=None rho=0.050 drops=0
  >>> [DEV L1 v6/{arch} step 1000] l1=0.1123 | ridge12k=-4.04dB | clkS=0.0155/0.0195 | w1=19.80ms | jit=nan shim=nan hf=nan
  >>> [SENTINEL controller_dev step 1000] T_min={t1000} rho=0.025 drops=0
  >>> [DEV L1 v6/{arch} step 1500] l1=0.1121 | ridge12k={ridge}dB | clkS=0.0156/0.0194 | w1={w1}ms | jit=nan shim=nan hf=nan
  >>> [SENTINEL controller_dev step 1500] T_min={t1500} rho=0.020 drops=0
"""


def test_fig4_reads_w1_ridge_and_transfer_straight_from_trainer_logs(tmp_path: Path) -> None:
    spec = {
        "a": dict(arch="v5", part="019aa176deadbeef", t1000="-0.5701976788978295", t1500="-0.8250000000000001", ridge="-4.18", w1="18.31"),
        "b": dict(arch="v6", part="f328befe51516086", t1000="0.12480720126040537", t1500="0.1221854958603357", ridge="-4.33", w1="15.93"),
    }
    tracks = {}
    for key, kw in spec.items():
        d = tmp_path / key
        d.mkdir()
        (d / "train.log").write_text(TRACK_LOG.format(**kw), encoding="utf-8")
        (d / "sentinel_receipt.json").write_text(json.dumps({"step": 1500, "families": {"F7": {"transfer_ratio": float(kw["t1500"])}}}), encoding="utf-8")
        tracks[key] = suite.load_track(d, arch=kw["arch"])
    a, b = tracks["a"], tracks["b"]
    assert [e["step"] for e in a["evals"]] == [500, 1000, 1500] and a["arch"] == "v5" and b["arch"] == "v6"
    assert a["evals"][0]["t_min"] is None  # "T_min=None" is a missing value, not zero
    assert (a["evals"][-1]["w1_ms"], a["evals"][-1]["ridge12k_db"]) == (18.31, -4.18)
    assert (b["evals"][-1]["w1_ms"], b["evals"][-1]["ridge12k_db"]) == (15.93, -4.33)
    assert f"{a['evals'][-1]['t_min']:+.3f}" == "-0.825" and f"{b['evals'][-1]['t_min']:+.3f}" == "+0.122"
    assert a["partition_sha256"].startswith("019aa176") and b["partition_sha256"].startswith("f328befe")
    # A multi-phase pipeline log holds both graphs; `arch` picks the right run.
    both = tmp_path / "pipeline.log"
    both.write_text(TRACK_LOG.format(**spec["a"]) + "=== Phase 2 ===\n" + TRACK_LOG.format(**spec["b"]), encoding="utf-8")
    assert suite.load_track(None, log=both, arch="v5")["evals"][-1]["w1_ms"] == 18.31
    assert suite.load_track(None, log=both, arch="v6")["evals"][-1]["w1_ms"] == 15.93
    assert suite.load_track(tmp_path / "missing", arch="v6") is None


# ---------------------------------------------------------------------------
# (a)-(d) on the rendered figures
# ---------------------------------------------------------------------------

def test_all_four_figures_and_the_hero_render_from_the_30_engine_roster(rendered: dict[str, Any]) -> None:
    out = rendered["out"]
    for fig, stem in suite.FIG_STEMS.items():
        png_stem = suite.FIG1_PREVIEW_STEM if fig == "fig1" else stem
        assert (out / f"{stem}.pdf").read_bytes()[:5] == b"%PDF-", stem
        assert _png_size(out / f"{png_stem}.png")[0] > 600, png_stem
    # README hero: 12 x 7.2 in (rendered here at 110 DPI to keep the test quick; the default is 300).
    assert _png_size(out / "hero_v6_superloss_speed_dark.png") == (1320, 792)
    assert rendered["audits"]["hero"]["figsize_in"] == [12.0, 7.2]
    assert set(rendered["audits"]) == {"hero", "fig1", "fig2", "fig3", "fig4"}


@pytest.mark.parametrize("fig", LEAK_FIGURES)
def test_rt7_no_legacy_xsr_row_or_string_on_any_leaderboard_figure(rendered: dict[str, Any], fig: str) -> None:
    audit = rendered["audits"][fig]
    drawn = _drawn_ids(audit)
    assert not drawn & set(LEGACY_IDS), f"{fig} drew a legacy XSR row"
    assert PENDING_ID not in drawn, f"{fig} drew an unranked row"
    assert audit["dropped_legacy_xsr"] == LEGACY_IDS
    assert PENDING_ID in audit["skipped_pending"]
    assert hero.legacy_xsr_mentions(audit["texts"]) == [], f"{fig} mentions a legacy XSR version"
    joined = "\n".join(audit["texts"])
    assert "XSR v6.0.0" in joined
    assert "CosyVoice" not in joined
    assert "SYNTHETIC PREVIEW DATA" in joined  # simulated numbers are stamped on the figure itself


@pytest.mark.parametrize("fig", ["hero", "fig1"])
def test_all_30_engines_are_drawn_and_gpu_metal_stays_off_the_cpu_axis(rendered: dict[str, Any], fig: str) -> None:
    audit = rendered["audits"][fig]
    by_id = {e["engine_id"]: e for e in rendered["leaderboard"]["entries"]}
    cpu_axis = set(audit["drawn"]["cpu_axis"])
    assert len(cpu_axis) == 23 and not cpu_axis & ACCEL_IDS
    assert all(by_id[i]["performance"]["hardware_class"] == "cpu_1core" for i in cpu_axis)
    assert set(audit["drawn"]["accel_strip"]) == ACCEL_IDS
    assert len(audit["drawn"]["human_gutter"]) == 3
    assert len(cpu_axis | set(audit["drawn"]["accel_strip"]) | set(audit["drawn"]["human_gutter"])) == 30
    assert set(audit["drawn"]["xsr"]) == set(V6_IDS) and "xsr_v6_0_0_int8" in audit["frontier"]
    # Every CPU-axis system is labelled on the main panel; none was dropped for space.
    assert audit["unplaced_labels"] == [] and audit["main_labels_placed"] == 23
    label_keys = {lab["key"] for lab in audit["labels"]}
    assert {f"main__{i}" for i in cpu_axis} <= label_keys
    assert {f"strip__{i}" for i in ACCEL_IDS} <= label_keys
    assert "GPU / Metal (off 1-core CPU axis; 4 systems)" in audit["texts"]


@pytest.mark.parametrize("fig", ["hero", "fig1", "fig2", "fig3", "fig4"])
def test_zero_overlapping_label_boxes_on_every_figure(rendered: dict[str, Any], fig: str) -> None:
    audit = rendered["audits"][fig]
    assert audit["label_overlaps"] == 0, audit["label_overlap_pairs"]
    assert audit["label_marker_overlaps"] == 0, audit["label_marker_overlap_pairs"]
    # Recount from the recorded boxes rather than trusting the renderer's own tally.
    boxes = [tuple(lab["box"]) for lab in audit["labels"]]
    assert len(boxes) >= 8 and hero.count_box_overlaps(boxes) == 0
    for lab in audit["labels"]:
        hits = [m["key"] for m in audit["markers"] if hero._boxes_overlap(tuple(lab["box"]), tuple(m["box"]), pad=-0.6)]
        assert not hits, f"{fig}: label {lab['key']} covers marker(s) {hits}"


def test_hero_heldout_companion_sentinel_and_provenance_footer(rendered: dict[str, Any]) -> None:
    for fig in ("hero", "fig1"):
        audit = rendered["audits"][fig]
        comp = audit["drawn"]["heldout_companion"]
        assert set(V6_IDS) <= set(comp) and set(audit["frontier"]) <= set(comp) and not set(comp) & ACCEL_IDS
        # RT-40: the frozen-sentinel P(human) never appears unless explicitly requested.
        assert audit["sentinel_plotted"] is False
        assert not any("P(human)" in t for t in audit["texts"])
        footer = " ".join(audit["provenance_footer"])
        for needle in ("xsr.hpl_v6_superloss/v3", "FORMULA_VERSION_SHA256 000000000000", "scorer_commit 0000000", "95% CI: clip-level bootstrap (200 resamples)",
                       "1-core AMD Ryzen Threadripper PRO 3995WX (Zen 2)", "n = 100 clips per system"):
            assert needle in footer, f"{fig}: footer lacks {needle!r}"
        assert audit["offscale"] == ["bark_small"]  # beyond the Tukey fence: pinned at the edge, value in the label
        assert audit["mixed_speed_hosts"] is False and audit["speed_host_models"] == ["AMD Ryzen Threadripper PRO 3995WX (Zen 2)"]


def test_fig2_fig3_fig4_content(rendered: dict[str, Any]) -> None:
    a2, a3, a4 = (rendered["audits"][k] for k in ("fig2", "fig3", "fig4"))
    assert len(a2["drawn"]["terms"]) == 11 and a2["heldout_terms"] == ["term_tile", "term_utmos", "term_wer"]
    rows2 = a2["drawn"]["rows"]
    assert rows2[:3] == ["real_human_hifitts_44k", "real_human_librittsr_24k", "real_human_jenny_l0_48k"] and set(V6_IDS) <= set(rows2)
    # Fig 3: slow systems have null economics and are left out (RT-6); every energy value is typed (RT-21).
    assert a3["omitted_null_economics"] == ["bark_small", "f5_tts", "parler_mini_v1"]
    assert not set(a3["omitted_null_economics"]) & (set(a3["drawn"]["energy"]) | set(a3["drawn"]["cost"]))
    assert set(a3["energy_kinds"].values()) == {"measured", "modelled"}
    assert a3["energy_kinds"]["xsr_v6_0_0_int8"] == "measured" and a3["energy_kinds"]["kokoro_82m_gpu"] == "modelled"
    assert any("filled = measured" in t for t in a3["texts"]) and any("hollow = modelled" in t for t in a3["texts"])
    # Fig 4: both tracks, their final transfer ratios, and the caveats that go with them.
    assert set(a4["tracks"]) == {"A", "B"} and a4["tracks"]["A"]["arch"] == "v5" and a4["tracks"]["B"]["arch"] == "v6"
    assert a4["final_t_min"]["A"] < 0.0 < a4["final_t_min"]["B"] < a4["transfer_gate"] == 0.5
    assert a4["partitions_match"] is False and a4["rt45_attested"] is False
    notes = " ".join(a4["notes"])
    assert "partitions differ" in notes and "below the trainer's ρ gate" in notes and "RT-45" in notes


def test_suite_cli_fails_closed_when_the_leaderboard_has_no_v6_row(tmp_path: Path) -> None:
    lb = suite.build_synthetic_leaderboard()
    lb["entries"] = [e for e in lb["entries"] if e["engine_id"] not in V6_IDS]
    lb["ranked_entries"] = [e for e in lb["entries"] if e["rank_status"] == "ranked"]
    src = tmp_path / "v5_only.json"
    src.write_text(json.dumps(lb), encoding="utf-8")
    for only in ("fig1", "fig2", "fig3"):
        proc = subprocess.run(
            [_plot_python(), str(SCRIPTS_DIR / "plot_v6_paper_suite.py"), "--leaderboard", str(src), "--out-dir", str(tmp_path / "pdf"),
             "--png-dir", str(tmp_path / "png"), "--only", only, "--dpi", "80"],
            capture_output=True, text=True, env=_plot_env(tmp_path), cwd=str(REPO_ROOT),
        )
        assert proc.returncode != 0 and "RT-7" in proc.stderr, f"{only}: expected an RT-7 refusal, got rc={proc.returncode}\n{proc.stderr[-800:]}"
    assert not list(tmp_path.glob("pdf/*")) and not list(tmp_path.glob("png/*"))
