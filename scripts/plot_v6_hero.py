#!/usr/bin/env python3
"""XSR v6 hero figure (README hero PNG + paper Figure 1): v6 Super-Loss (`/v3`) vs 1-core CPU speed.

Strictly data-driven from `benchmarks/v6/summary/leaderboard_v6_superloss.{csv,json}`.

Layout (one figure, three aligned columns, two rows):

  [ human gutter | main panel: loss vs 1-core CPU RTFx (log) | GPU / Metal strip ]   composite `/v3`
  [ human gutter | frontier systems ranked by held-out score  | GPU / Metal strip ]   held-out sub-score

Hard invariants (asserted in code, exercised by `python/xsr/tests/test_plot_v6_suite.py`):
  - RT-7 / §7d: ONLY `xsr_v6_*` rows are ever drawn. Older XSR rows (`v3`/`v4`/`v5`) are filtered before
    plotting, and every text artist of the finished figure is scanned for a legacy XSR version string.
    Without a ranked `xsr_v6_*` row the figure fails closed; `--allow-preview-fallback` draws the
    competitors with NO XSR point at all (never an older version standing in for v6).
  - RT-1: only ranked, waveform-measured rows are drawn (`pending_rescore` rows never appear).
  - RT-38 / G-4: GPU / Metal engines never share the 1-core CPU x-axis; they live in a detached strip.
  - Real-human corpora have no speed: they sit in a reference gutter with no x-axis.
  - RT-22: every ranked point carries its 95% clip-bootstrap CI (`composite_ci95` / `heldout_ci95`).
  - RT-13 / RT-34: the companion row shows the strictly untrained held-out sub-score (tile + UTMOS22 + WER).
  - RT-40: `frozen_sentinel_p_human` is never read or drawn unless `--include-crossfit-sentinel` is passed,
    and then only for rows attested `sentinel_out_of_sample`, next to the sentinel's LOCO AUC.
  - RT-24: the speed-host label in the footer is derived from the receipts, never hardcoded.
  - RT-51: one speed axis, one host. The figure fails closed when the CPU-axis rows record more than one
    `speed_host_cpu_model`; `--allow-mixed-speed-hosts` draws a preview that says so in its footer.
  - Outliers beyond the upper Tukey fence are pinned at the axis edge with their value in the label, so
    one bad system cannot flatten everyone else (`--no-offscale` stretches the axis instead).
  - Label layout: measured text extents + deterministic greedy placement; label boxes never overlap each
    other or any marker (verified on the rendered artists and recorded in the audit JSON).

Colours (validated with the dataviz palette validator, all-pairs, both surfaces): three categorical hues
(1-core CPU, XSR, off-axis accelerator) plus neutral ink for the human reference. Hardware class is
double-encoded by marker shape, so identity never rests on hue alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

Box = tuple[float, float, float, float]

RELEASE_MAJOR = 6
CPU_HW = "cpu_1core"
ACCEL_HW = ("gpu_cuda", "gpu_metal")

# Chart surfaces, inks and the validated categorical slots (cpu, xsr, accel).
#   light: `#0072B2,#D55E00,#009E73` on #ffffff  -> all checks PASS (--pairs all)
#   dark : `#338ced,#e76624,#00a888` on #0d1117  -> all checks PASS (--pairs all)
THEMES: dict[str, dict[str, str]] = {
    "dark": dict(
        bg="#0d1117", fg="#e6edf3", sub="#9da7b3", faint="#6e7681", grid="#21262d", axis="#3d444d",
        cpu="#338ced", xsr="#e76624", accel="#00a888", human="#c9d1d9", frontier="#e6edf3",
    ),
    "light": dict(
        bg="#ffffff", fg="#1f2328", sub="#57606a", faint="#8c959f", grid="#e7e7e7", axis="#c2c2c2",
        cpu="#0072B2", xsr="#D55E00", accel="#009E73", human="#57606a", frontier="#1f2328",
    ),
}

# Geometry in inches. `hero` is the README image (12 x 7.2 in); `paper` is a full-width journal figure.
LAYOUTS: dict[str, dict[str, Any]] = {
    "hero": dict(
        figsize=(12.0, 7.2), left=0.74, gutter=1.06, gap_gm=0.04, gap_ms=0.22, strip=1.76, right=0.10,
        top_pad=1.18, footer=0.42, comp_ticks=0.40, comp_h=1.06, row_gap=0.66,
        fs=dict(base=10.0, label=8.4, small=7.6, title=17.0, subtitle=10.0, legend=8.8, footer=7.4, callout=11.0),
        marker=44.0, marker_dom=34.0, star=560.0, star_variant=300.0, lw_ci=0.9, lw_frontier=1.5, title=True,
    ),
    "paper": dict(
        figsize=(7.2, 4.8), left=0.50, gutter=0.80, gap_gm=0.03, gap_ms=0.14, strip=1.08, right=0.06,
        top_pad=0.38, footer=0.20, comp_ticks=0.34, comp_h=0.72, row_gap=0.50,
        fs=dict(base=7.0, label=6.0, small=5.6, title=9.0, subtitle=7.0, legend=6.2, footer=5.2, callout=7.4),
        marker=20.0, marker_dom=15.0, star=230.0, star_variant=125.0, lw_ci=0.7, lw_frontier=1.1, title=False,
    ),
}
THEME_DEFAULT_LAYOUT = {"dark": "hero", "light": "paper"}

_FONT_CHAIN = ("Helvetica Neue", "Helvetica", "Arial", "TeX Gyre Heros", "Nimbus Sans", "Liberation Sans", "DejaVu Sans")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _flt(v: Any) -> float | None:
    if v in (None, ""):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _truthy(v: Any) -> bool:
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def load_leaderboard_csv(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as f:
        rows: list[dict[str, Any]] = list(csv.DictReader(f))
    for r in rows:
        r["x"] = _flt(r.get("rtfx_med"))
        r["y"] = _flt(r.get("v6_super_loss"))
        r["ci95_lo"] = _flt(r.get("v6_super_loss_ci95_lo"))
        r["ci95_hi"] = _flt(r.get("v6_super_loss_ci95_hi"))
        r["held"] = _flt(r.get("v6_super_loss_heldout"))
        r["held_lo"] = _flt(r.get("v6_super_loss_heldout_ci95_lo"))
        r["held_hi"] = _flt(r.get("v6_super_loss_heldout_ci95_hi"))
        r["utmos"] = _flt(r.get("utmos22_mean"))
        r["wer"] = _flt(r.get("wer_pct"))
    return rows


def rows_from_entries(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Leaderboard JSON entries -> the same flat rows `load_leaderboard_csv` yields (plus the raw entry)."""
    rows: list[dict[str, Any]] = []
    for e in entries:
        p = e.get("performance") or {}
        sl = e.get("v6_super_loss") or {}
        pc = e.get("perceptual") or {}
        sent = e.get("anti_goodhart_sentinel") or {}
        ci = sl.get("composite_ci95") or [None, None]
        hci = sl.get("heldout_ci95") or [None, None]
        ranked = (e.get("provenance") or {}).get("scoring_mode") == "waveform_measured" and sl.get("composite_score") is not None
        rows.append({
            "engine_id": e.get("engine_id"), "display_name": e.get("display_name"), "category": e.get("category"),
            "rank_status": e.get("rank_status") or ("ranked" if ranked else "pending_rescore"),
            "hardware_class": p.get("hardware_class"), "host_device": p.get("host_device"),
            "speed_host_cpu_model": p.get("speed_host_cpu_model"), "n_utts": (e.get("audio_format") or {}).get("n_utts"),
            "x": _flt(p.get("rtfx_med")), "y": _flt(sl.get("composite_score")),
            "ci95_lo": _flt(ci[0]), "ci95_hi": _flt(ci[1]),
            "held": _flt(sl.get("heldout_composite_score")), "held_lo": _flt(hci[0]), "held_hi": _flt(hci[1]),
            "utmos": _flt(pc.get("utmos22_mean")), "wer": _flt(pc.get("wer_pct")),
            "frozen_sentinel_p_human": sent.get("frozen_sentinel_p_human"),
            "sentinel_out_of_sample": sent.get("sentinel_out_of_sample"),
            "sentinel_eval_protocol": sent.get("sentinel_eval_protocol"),
            "terms": sl.get("term_breakdown"), "entry": e,
        })
    return rows


def load_provenance(json_path: str | Path | None) -> dict[str, Any]:
    """Formula pin, scorer commits and per-engine sentinel attestations from the leaderboard JSON.

    Everything shown in the provenance footer comes from the data being plotted. Missing pieces stay
    `None` and are printed as "n/a" rather than being filled in from constants in this script.
    """
    out: dict[str, Any] = {
        "formula_version": None, "formula_version_sha256": None, "scorer_commits": [], "weights": None,
        "heldout_terms": None, "bootstrap_n": None, "synthetic": False, "per_engine": {}, "source": None,
    }
    if json_path is None or not Path(json_path).is_file():
        return out
    lb = json.loads(Path(json_path).read_text(encoding="utf-8"))
    spec = lb.get("formula_spec") or {}
    out.update(
        formula_version=lb.get("formula_version"),
        formula_version_sha256=lb.get("formula_version_sha256"),
        weights=lb.get("formula_weights") or spec.get("weights"),
        heldout_terms=spec.get("heldout_terms"),
        bootstrap_n=(spec.get("bootstrap") or {}).get("n_boot"),
        synthetic=bool(lb.get("synthetic")),
        source=str(json_path),
    )
    commits: list[str] = []
    for e in lb.get("ranked_entries") or [e for e in lb.get("entries", []) if e.get("rank_status") == "ranked"]:
        prov = e.get("provenance") or {}
        sha = str(prov.get("git_sha") or "").strip()
        if sha and sha not in commits:
            commits.append(sha)
        sent = e.get("anti_goodhart_sentinel") or {}
        out["per_engine"][str(e.get("engine_id"))] = {
            "sentinel_out_of_sample": sent.get("sentinel_out_of_sample"),
            "sentinel_eval_protocol": sent.get("sentinel_eval_protocol"),
            "formula_version_sha256": (e.get("v6_super_loss") or {}).get("formula_version_sha256"),
        }
    out["scorer_commits"] = commits
    return out


# ---------------------------------------------------------------------------
# RT-7 (v6-only) and RT-38 (1-core CPU axis) guards
# ---------------------------------------------------------------------------

_XSR_ID_RE = re.compile(r"^xsr_v(\d+)(?:_|$)")
# Any legacy XSR version mention: "XSR v5", "XSR-v4.0", "xsr_v3_0_0", ...
LEGACY_XSR_TEXT_RE = re.compile(r"\bxsr[\s_\-]*v\s*([0-9]+)", re.IGNORECASE)


def _engine_id(row_or_id: Any) -> str:
    return str(row_or_id.get("engine_id", "")) if isinstance(row_or_id, dict) else str(row_or_id)


def is_xsr_row(row_or_id: Any) -> bool:
    eid = _engine_id(row_or_id)
    cat = row_or_id.get("category") if isinstance(row_or_id, dict) else None
    return cat == "xsr" or eid.startswith("xsr_")


def xsr_major_from_id(engine_id: str) -> int | None:
    m = _XSR_ID_RE.match(str(engine_id))
    return int(m.group(1)) if m else None


def is_legacy_xsr(row_or_id: Any) -> bool:
    """True for any XSR row that is not release-major v6 (an unparseable XSR id counts as legacy)."""
    return is_xsr_row(row_or_id) and xsr_major_from_id(_engine_id(row_or_id)) != RELEASE_MAJOR


def split_legacy_xsr(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    kept = [r for r in rows if not is_legacy_xsr(r)]
    dropped = sorted(_engine_id(r) for r in rows if is_legacy_xsr(r))
    return kept, dropped


def assert_v6_only(drawn: Iterable[Any], where: str) -> None:
    """RT-7 hard gate on the set of rows / engine ids about to be drawn."""
    bad = sorted({_engine_id(r) for r in drawn if is_legacy_xsr(r)})
    if bad:
        raise SystemExit(f"RT-7 / §7d VIOLATION in {where}: legacy XSR rows would be drawn: {bad}")


def legacy_xsr_mentions(texts: Iterable[str]) -> list[str]:
    hits: list[str] = []
    for s in texts:
        for m in LEGACY_XSR_TEXT_RE.finditer(str(s)):
            if int(m.group(1)) != RELEASE_MAJOR:
                hits.append(str(s))
                break
    return hits


def figure_texts(fig: Any) -> list[str]:
    """Every non-empty string drawn on the figure (labels, ticks, legend, footer)."""
    import matplotlib.text as mtext

    return sorted({t.get_text() for t in fig.findobj(mtext.Text) if t.get_text().strip()})


def assert_no_legacy_xsr_text(fig: Any, where: str) -> None:
    """RT-7 hard gate on the finished figure: no text artist may mention an older XSR version."""
    hits = legacy_xsr_mentions(figure_texts(fig))
    if hits:
        raise SystemExit(f"RT-7 / §7d VIOLATION in {where}: legacy XSR version in figure text: {hits[:4]}")


def hardware_class(row: dict[str, Any]) -> str:
    hw = str(row.get("hardware_class") or "").strip()
    if hw:
        return hw
    cat = row.get("category")
    return {"oss_gpu": "gpu_unspecified", "real_human": "ground_truth"}.get(str(cat), CPU_HW)


def is_accelerator(row: dict[str, Any]) -> bool:
    """Anything that is not a plain 1-core CPU run (CUDA, Metal, unknown hardware) stays off the CPU axis."""
    if row.get("category") == "real_human":
        return False
    return row.get("category") == "oss_gpu" or hardware_class(row) != CPU_HW


def is_one_core_cpu(row: dict[str, Any]) -> bool:
    return row.get("category") in ("oss_cpu", "xsr") and not is_accelerator(row)


def assert_cpu_axis_clean(cpu_axis_rows: Iterable[dict[str, Any]], where: str) -> None:
    bad = sorted(_engine_id(r) for r in cpu_axis_rows if not is_one_core_cpu(r))
    if bad:
        raise SystemExit(f"RT-38 / G-4 VIOLATION in {where}: non-1-core-CPU rows on the CPU speed axis: {bad}")


def _xsr_version_tuple(row: dict[str, Any]) -> tuple[int, ...]:
    tail = str(row.get("engine_id", "")).split("_", 1)[-1]
    nums = [int(n) for n in re.findall(r"\d+", tail)[:3]]
    return tuple(nums) if nums else (0,)


def xsr_major_ver(row: dict[str, Any]) -> int:
    vt = _xsr_version_tuple(row)
    return vt[0] if vt else 0


def xsr_version_label(row: dict[str, Any]) -> str:
    return "v" + ".".join(str(n) for n in _xsr_version_tuple(row))


def latest_xsr_rows(rows: list[dict[str, Any]], *, allow_preview_fallback: bool = False) -> list[dict[str, Any]]:
    """Ranked rows of the latest `xsr_v6_*` version (RT-7 strict v6-only).

    Fails closed when no ranked `xsr_v6_*` row exists. With `allow_preview_fallback=True` (pre-release
    dry runs) it returns `[]`: the figure is then drawn without any XSR point. An older XSR version is
    never returned.
    """
    v6_xs = [
        r for r in rows
        if is_xsr_row(r) and not is_legacy_xsr(r)
        and r.get("x") is not None and r.get("y") is not None
        and r.get("rank_status", "ranked") == "ranked"
    ]
    if v6_xs:
        top = max(_xsr_version_tuple(r) for r in v6_xs)
        return [r for r in v6_xs if _xsr_version_tuple(r) == top]
    if not allow_preview_fallback:
        raise SystemExit(
            "RT-7 / §7d FAIL-CLOSED: no ranked `xsr_v6_*` row found in leaderboard. "
            "Pass --allow-preview-fallback ONLY for pre-release dry runs (draws no XSR point)."
        )
    return []


def is_track_a(row: dict[str, Any]) -> bool:
    return "tracka" in str(row.get("engine_id", "")).lower()


def pick_primary_xsr(xsr_rows: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Release row (starred) and its controlled variants such as Track A (outlined star)."""
    if not xsr_rows:
        return None, []
    mains = sorted((r for r in xsr_rows if not is_track_a(r)), key=lambda r: (not str(r["engine_id"]).endswith("_int8"), str(r["engine_id"])))
    primary = mains[0] if mains else sorted(xsr_rows, key=lambda r: str(r["engine_id"]))[0]
    variants = sorted((r for r in xsr_rows if r is not primary), key=lambda r: str(r["engine_id"]))
    return primary, variants


def build_roster(rows: list[dict[str, Any]], *, allow_preview_fallback: bool = False) -> dict[str, Any]:
    """Split the leaderboard into the panels of the figure. Nothing outside this roster is ever drawn."""
    pending = sorted(_engine_id(r) for r in rows if r.get("y") is None or r.get("rank_status", "ranked") != "ranked")
    ranked = [r for r in rows if r.get("y") is not None and r.get("rank_status", "ranked") == "ranked"]
    kept, dropped_legacy = split_legacy_xsr(ranked)
    xsr_rows = latest_xsr_rows(kept, allow_preview_fallback=allow_preview_fallback)
    primary, variants = pick_primary_xsr(xsr_rows)
    for r in xsr_rows:
        if not is_one_core_cpu(r):
            raise SystemExit(f"RT-38: XSR row {r['engine_id']!r} is not a 1-core CPU measurement ({hardware_class(r)!r})")
    humans = sorted((r for r in kept if r.get("category") == "real_human"), key=lambda r: (float(r["y"]), str(r["engine_id"])))
    oss = [r for r in kept if r.get("category") in ("oss_cpu", "oss_gpu")]
    cpu = sorted((r for r in oss if is_one_core_cpu(r) and r.get("x") is not None), key=lambda r: str(r["engine_id"]))
    no_speed = sorted(_engine_id(r) for r in oss if is_one_core_cpu(r) and r.get("x") is None)
    accel = sorted((r for r in oss if is_accelerator(r)), key=lambda r: (float(r["y"]), str(r["engine_id"])))
    roster = dict(
        humans=humans, cpu=cpu, accel=accel, xsr=primary, variants=variants,
        dropped_legacy_xsr=dropped_legacy, skipped_pending=pending, skipped_no_speed=no_speed,
    )
    drawn = humans + cpu + accel + variants + ([primary] if primary else [])
    assert_v6_only(drawn, "build_roster")
    assert_cpu_axis_clean(cpu + variants + ([primary] if primary else []), "build_roster")
    return roster


# ---------------------------------------------------------------------------
# Display strings
# ---------------------------------------------------------------------------

def derive_short_label(row: dict[str, Any], max_len: int = 20) -> str:
    """Derive a clean, compact display label directly from CSV metadata (zero hardcoded dicts)."""
    raw = str(row.get("display_name") or row.get("engine_id") or "").strip()
    cat = str(row.get("category") or "")
    # Remove trailing parenthetical specs like "(Sherpa-ONNX, 22.05 kHz)" or "(ONNX)"
    base = re.sub(r"\s*\([^)]*\)\s*", " ", raw).strip()
    # Collapse verbose vendor/noise prefixes while keeping recognizable model identity
    base = re.sub(r"^(?:Facebook|Microsoft|Supertone|Kyutai|Suno)\s+", "", base)
    base = re.sub(r"\s+(?:eng|v1\s+Base|VITS2|Formant DSP|TTS)\b", "", base, flags=re.IGNORECASE)
    base = re.sub(r"\ben_US-", "", base)
    base = re.sub(r"\s+\+\s+", "+", base)
    base = re.sub(r"\s+", " ", base).strip(" -")
    if not base:
        base = str(row.get("engine_id", "model"))
    if cat == "oss_gpu" and "GPU" not in base.upper():
        suffix = " (GPU)"
        if len(base) + len(suffix) > max_len:
            base = base[: max(4, max_len - len(suffix) - 1)].rstrip() + "…"
        return base + suffix
    if len(base) > max_len:
        base = base[: max(4, max_len - 1)].rstrip() + "…"
    return base


def human_short_label(row: dict[str, Any]) -> str:
    base = re.sub(r"\s*\([^)]*\)\s*", " ", str(row.get("display_name") or row.get("engine_id") or "")).strip()
    base = re.sub(r"^Real Human\s+", "", base, flags=re.IGNORECASE)
    base = re.sub(r"\s+(?:Studio|L0|test-clean|dev-clean|Audiobook)\b", "", base, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", base).strip() or str(row.get("engine_id", "human"))


def accel_short_label(row: dict[str, Any], max_len: int = 15) -> str:
    return derive_short_label(row, max_len=max_len + 6).replace(" (GPU)", "").strip()[: max_len + 1]


def speed_multiple_label(x: Any) -> str:
    """`12×`, `3.2×`, `0.05×`: whole numbers from 10 up, two significant figures below (never a rounded-away `0×`)."""
    v = _flt(x)
    if v is None or v <= 0.0:
        return ""
    return f"{v:,.0f}×" if v >= 9.95 else f"{v:.2g}×"


def short_device(row: dict[str, Any]) -> str:
    dev = str(row.get("host_device") or row.get("speed_host_cpu_model") or "")
    dev = re.sub(r"^(?:NVIDIA|Apple)\s+", "", dev)
    dev = re.sub(r"\s*\(([^)]*)\)", r" \1", dev)
    dev = re.sub(r"\s+GPU$", "", dev).strip()
    if dev:
        return dev[:16]
    return {"gpu_cuda": "CUDA GPU", "gpu_metal": "Apple Metal"}.get(hardware_class(row), "accelerator")


_MICROARCH = (("3995WX", "Zen 2"), ("7R32", "Zen 2"))


def _clean_host(raw: str) -> str:
    s = str(raw or "").strip()
    m = re.match(r"^xbabe\d+\s*\((.*)\)$", s)
    if m:
        s = m.group(1)
    s = re.sub(r"\s*\((?:1c[^)]*|MLX)\)", "", s)
    s = re.sub(r"\s+\d+-Cores?$", "", s).strip()
    for needle, arch in _MICROARCH:
        if needle in s and arch not in s:
            s += f" ({arch})"
    return s


def speed_host_label(cpu_axis_rows: Sequence[dict[str, Any]]) -> str:
    """RT-24: the 1-core speed host exactly as recorded in the receipts (mixed hosts are reported as mixed)."""
    counts: dict[str, int] = {}
    for r in cpu_axis_rows:
        h = _clean_host(r.get("speed_host_cpu_model") or r.get("host_device") or "")
        if h:
            counts[h] = counts.get(h, 0) + 1
    if not counts:
        return "1-core CPU (host not recorded)"
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ordered) == 1:
        return f"1-core {ordered[0][0]}"
    parts = [f"{h} (n={n})" for h, n in ordered[:3]]
    more = f" +{len(ordered) - 3} more" if len(ordered) > 3 else ""
    return "1-core CPU, MIXED hosts: " + "; ".join(parts) + more


def speed_host_models(cpu_axis_rows: Sequence[dict[str, Any]]) -> tuple[list[str], int]:
    """Distinct recorded `speed_host_cpu_model` values on the CPU axis, and how many rows record none."""
    recorded = [_clean_host(r["speed_host_cpu_model"]) for r in cpu_axis_rows if str(r.get("speed_host_cpu_model") or "").strip()]
    return sorted(set(recorded)), len(cpu_axis_rows) - len(recorded)


def assert_single_speed_host(cpu_axis_rows: Sequence[dict[str, Any]], where: str, *, allow_mixed: bool = False) -> bool:
    """RT-51 hard gate: one "x real-time on one core" axis must come from one verified CPU model.

    Raises when the CPU-axis rows record more than one `speed_host_cpu_model`, when only some of them
    record one, or when none of them record a host CPU model at all (redteam 02:37Z gap). Returns True
    when mixed/unverified hosts were explicitly allowed via --allow-mixed-speed-hosts (preview only).
    """
    models, missing = speed_host_models(cpu_axis_rows)
    unverified = bool(cpu_axis_rows) and len(models) == 0
    mixed = len(models) > 1 or bool(models and missing) or unverified
    if mixed and not allow_mixed:
        if unverified:
            raise SystemExit(
                f"RT-51 FAIL-CLOSED in {where}: none of the {missing} 1-core CPU speed-axis row(s) records "
                "a `speed_host_cpu_model`. Record a verified host CPU model on every CPU row, or pass "
                "--allow-mixed-speed-hosts ONLY for a labelled preview."
            )
        gap = f" and {missing} row(s) with no recorded host" if missing else ""
        raise SystemExit(
            f"RT-51 FAIL-CLOSED in {where}: the 1-core CPU speed axis mixes {len(models)} host CPU model(s) ({'; '.join(models)}){gap}. "
            "Re-measure every CPU row on one host, or pass --allow-mixed-speed-hosts ONLY for a labelled preview."
        )
    return mixed


def clip_count_label(drawn: Sequence[dict[str, Any]]) -> str:
    counts: dict[int, list[str]] = {}
    for r in drawn:
        n = _flt(r.get("n_utts"))
        if n is not None:
            counts.setdefault(int(n), []).append(_engine_id(r))
    if not counts:
        return "clip count not recorded"
    mode = max(counts, key=lambda k: (len(counts[k]), k))
    others = sorted((k, v) for k, v in counts.items() if k != mode)
    txt = f"n = {mode} clips per system"
    if others:
        extra = ", ".join(f"{k} for {len(v)}" for k, v in others[:2])
        txt += f" ({extra})"
    return txt


def provenance_lines(prov: dict[str, Any], *, cpu_axis_rows: Sequence[dict[str, Any]], drawn: Sequence[dict[str, Any]], csv_label: str) -> list[str]:
    """Two provenance lines. The CI method is stated only when at least one drawn row carries a CI."""
    fv = prov.get("formula_version") or "formula version n/a"
    sha = prov.get("formula_version_sha256")
    commits = prov.get("scorer_commits") or []
    if not commits:
        commit_txt = "scorer_commit n/a"
    elif len(commits) == 1:
        commit_txt = f"scorer_commit {commits[0][:7]}"
    else:
        commit_txt = "scorer_commit MIXED (" + ", ".join(c[:7] for c in commits[:3]) + ("…" if len(commits) > 3 else "") + ")"
    nboot = prov.get("bootstrap_n")
    has_ci = any(r.get("ci95_lo") is not None and r.get("ci95_hi") is not None for r in drawn)
    ci_txt = (f" · 95% CI: clip-level bootstrap ({nboot} resamples)" if nboot else " · 95% CI: clip-level bootstrap") if has_ci else " · no CI in source"
    line1 = f"{fv} · FORMULA_VERSION_SHA256 {sha[:12] if sha else 'n/a'} · {commit_txt}{ci_txt}"
    line2 = f"Speed: {speed_host_label(cpu_axis_rows)}, 1 pinned thread · {clip_count_label(drawn)} · source: {csv_label}"
    return [line1, line2]


def provenance_parts(prov: dict[str, Any], *, cpu_axis_rows: Sequence[dict[str, Any]], drawn: Sequence[dict[str, Any]], csv_label: str) -> list[str]:
    """The provenance footer as unbreakable parts (wrapped to the figure width by the renderer)."""
    return [part for line in provenance_lines(prov, cpu_axis_rows=cpu_axis_rows, drawn=drawn, csv_label=csv_label) for part in line.split(" · ")]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _boxes_overlap(a: Box, b: Box, pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _box_in_bounds(b: Box, bounds: Box) -> bool:
    return b[0] >= bounds[0] and b[1] >= bounds[1] and b[2] <= bounds[2] and b[3] <= bounds[3]


def _segments_intersect(p1: tuple[float, float], p2: tuple[float, float], q1: tuple[float, float], q2: tuple[float, float]) -> bool:
    def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1, o2 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    o3, o4 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _segment_hits_box(p: tuple[float, float], q: tuple[float, float], box: Box, pad: float = 0.0) -> bool:
    """Liang-Barsky clip test: does segment p-q pass through the (padded) box?"""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for d, lo, hi, s in ((dx, x0, x1, p[0]), (dy, y0, y1, p[1])):
        if abs(d) < 1e-12:
            if s < lo or s > hi:
                return False
            continue
        ta, tb = (lo - s) / d, (hi - s) / d
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def _closest_point_on_box(px: float, py: float, box: Box) -> tuple[float, float]:
    return min(max(px, box[0]), box[2]), min(max(py, box[1]), box[3])


def count_box_overlaps(boxes: Sequence[Box], pad: float = 0.0) -> int:
    n = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _boxes_overlap(boxes[i], boxes[j], pad=pad):
                n += 1
    return n


def pareto_frontier(rows: Sequence[dict[str, Any]], *, xkey: str = "x", ykey: str = "y", higher_x_better: bool = True) -> list[dict[str, Any]]:
    """Pareto-optimal rows (better x, lower y), returned from best-x to best-y."""
    sign = -1.0 if higher_x_better else 1.0
    pts = sorted(rows, key=lambda r: (sign * float(r[xkey]), float(r[ykey]), str(r.get("engine_id"))))
    best_y = float("inf")
    front: list[dict[str, Any]] = []
    for r in pts:
        y = float(r[ykey])
        if y < best_y - 1e-9:
            front.append(r)
            best_y = y
    return front


def _pareto_frontier_ids(comp: list[dict[str, Any]]) -> set[str]:
    """Identify speed (higher x) vs authenticity (lower y) Pareto-optimal systems."""
    return {str(r["engine_id"]) for r in pareto_frontier(comp)}


def frontier_step_path(front: Sequence[dict[str, Any]], *, x_far: float, y_far: float, xkey: str = "x", ykey: str = "y") -> tuple[list[float], list[float]]:
    """Staircase through the frontier (ordered best-x -> best-y); everything on its far side is dominated.

    `y_far` is where the best-x riser starts and `x_far` where the best-loss step ends. Passing the end
    points' own coordinates gives a staircase without tails.
    """
    if not front:
        return [], []
    xs: list[float] = [float(front[0][xkey])]
    ys: list[float] = [y_far]
    for i, r in enumerate(front):
        x, y = float(r[xkey]), float(r[ykey])
        if i:
            xs.append(x)
            ys.append(float(front[i - 1][ykey]))
        xs.append(x)
        ys.append(y)
    xs.append(x_far)
    ys.append(float(front[-1][ykey]))
    return xs, ys


def tukey_cap(values: Sequence[float]) -> float | None:
    """Upper Tukey fence (Q3 + 1.5 IQR), or `None` when nothing lies beyond it."""
    vs = sorted(v for v in values if v is not None and math.isfinite(v))
    if len(vs) < 8:
        return None

    def _q(p: float) -> float:
        k = (len(vs) - 1) * p
        lo, hi = int(math.floor(k)), int(math.ceil(k))
        return vs[lo] + (vs[hi] - vs[lo]) * (k - lo)

    q1, q3 = _q(0.25), _q(0.75)
    fence = q3 + 1.5 * (q3 - q1)
    return fence if vs[-1] > fence else None


def nice_ceil(v: float, step: float = 0.05) -> float:
    return math.ceil(v / step - 1e-9) * step


def spread_1d(targets: Sequence[float], heights: Sequence[float], lo: float, hi: float, gap: float = 1.5) -> list[float]:
    """Vertical centres with no two extents overlapping, kept in [lo, hi], moved as little as possible.

    Labels keep the top-to-bottom order of their targets. Touching labels are merged into a stack whose
    position minimises the summed squared displacement (so a crowded group stays centred on its markers).
    """
    n = len(targets)
    order = sorted(range(n), key=lambda i: (-targets[i], i))
    clusters: list[list[int]] = [[i] for i in order]

    def _offsets(cl: list[int]) -> list[float]:
        offs, run = [], 0.0
        for i in cl:
            offs.append(run + heights[i] / 2.0)
            run += heights[i] + gap
        return offs

    def _extent(cl: list[int]) -> float:
        return sum(heights[i] for i in cl) + gap * (len(cl) - 1)

    def _top(cl: list[int]) -> float:
        offs = _offsets(cl)
        top = sum(targets[i] + o for i, o in zip(cl, offs)) / len(cl)
        return max(min(top, hi), lo + _extent(cl))

    merged = True
    while merged and len(clusters) > 1:
        merged = False
        for k in range(len(clusters) - 1):
            a, b = clusters[k], clusters[k + 1]
            if _top(a) - _extent(a) - gap < _top(b) - 1e-9:
                clusters[k:k + 2] = [a + b]
                merged = True
                break
    pos: dict[int, float] = {}
    for cl in clusters:
        top = _top(cl)
        for i, o in zip(cl, _offsets(cl)):
            pos[i] = top - o
    return [pos[i] for i in range(n)]


# ---------------------------------------------------------------------------
# Deterministic greedy label placement (point space, measured boxes, zero overlap by construction)
# ---------------------------------------------------------------------------

# (angle_deg, preference_penalty): right of the point first, then left, then diagonals, then above/below.
_LABEL_DIRECTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0), (180.0, 0.5), (25.0, 1.0), (-25.0, 1.0),
    (155.0, 1.2), (-155.0, 1.2), (55.0, 2.0), (-55.0, 2.0),
    (125.0, 2.2), (-125.0, 2.2), (90.0, 3.0), (-90.0, 3.0),
    (40.0, 2.5), (-40.0, 2.5), (140.0, 2.5), (-140.0, 2.5),
)
# Gap between the marker edge and the label box; the first ring is "snug" and needs no leader line.
_LABEL_OFFSETS: tuple[float, ...] = (4.0, 9.0, 16.0, 25.0, 36.0, 50.0, 66.0, 84.0, 106.0, 132.0, 164.0)
_SNUG_OFFSET = 6.0


def _candidate_box(px: float, py: float, w: float, h: float, deg: float, rad: float) -> tuple[Box, str]:
    th = math.radians(deg)
    ux, uy = math.cos(th), math.sin(th)
    if abs(ux) >= 0.35:
        cy = py + rad * uy
        if ux > 0:
            return (px + rad * ux, cy - 0.5 * h, px + rad * ux + w, cy + 0.5 * h), "left"
        return (px + rad * ux - w, cy - 0.5 * h, px + rad * ux, cy + 0.5 * h), "right"
    cx = px + rad * ux
    if uy >= 0:
        return (cx - 0.5 * w, py + rad * uy, cx + 0.5 * w, py + rad * uy + h), "center"
    return (cx - 0.5 * w, py + rad * uy - h, cx + 0.5 * w, py + rad * uy), "center"


def solve_label_layout(
    items: Sequence[dict[str, Any]],
    *,
    bounds: Box,
    hard_boxes: Sequence[Box] = (),
    extra_markers: Sequence[tuple[float, float, float]] = (),
    thin_obstacles: Sequence[Box] = (),
    soft_segments: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
    label_pad: float = 2.4,
    hard_pad: float = 1.5,
    marker_pad: float = 1.5,
    offsets: Sequence[float] = _LABEL_OFFSETS,
    refine_passes: int = 4,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Place one box per item so that no box overlaps another box, any marker, or any hard box.

    `items`: dicts with `id`, `px`, `py` (anchor point), `w`, `h` (measured box size), optional `priority`
    (lower is placed first) and `marker_r`. All coordinates are points with the origin at the lower-left
    of the axes. `thin_obstacles` (CI whiskers) add a cost, so a label covers one only when every clear
    seat is much farther away. `soft_segments` (frontier line) are kept clear whenever any seat allows it.

    Deterministic: same input, same output. Returns `(placed, unplaced_ids)`; an item is left unplaced
    rather than ever being allowed to overlap.
    """
    pts = {str(it["id"]): (float(it["px"]), float(it["py"])) for it in items}
    marker_boxes: list[tuple[str, Box]] = []
    for it in items:
        px, py = pts[str(it["id"])]
        mr = float(it.get("marker_r", 5.5))
        marker_boxes.append((str(it["id"]), (px - mr, py - mr, px + mr, py + mr)))
    for idx, (ex, ey, er) in enumerate(extra_markers):
        marker_boxes.append((f"__extra_{idx}", (ex - er, ey - er, ex + er, ey + er)))

    def _crowding(it: dict[str, Any]) -> int:
        px, py = pts[str(it["id"])]
        return sum(1 for oid, (ox, oy) in pts.items() if oid != str(it["id"]) and abs(ox - px) < 60.0 and abs(oy - py) < 22.0)

    order = sorted(items, key=lambda it: (int(it.get("priority", 3)), -_crowding(it), str(it["id"])))
    placed: dict[str, dict[str, Any]] = {}
    # Above/below seats are also tried slid sideways, so a wide box near a panel edge still finds a seat.
    seats: list[tuple[float, float, float]] = []
    for deg, ang_pen in _LABEL_DIRECTIONS:
        seats.append((deg, ang_pen, 0.0))
        if abs(math.cos(math.radians(deg))) < 0.35:
            seats.extend([(deg, ang_pen, -0.36), (deg, ang_pen, 0.36)])

    def _search(it: dict[str, Any]) -> dict[str, Any] | None:
        # Seats clear of the frontier line first; a label lies across it only when no clear seat exists.
        return _seat(it, clear_of_segments=True) or _seat(it, clear_of_segments=False)

    def _seat(it: dict[str, Any], *, clear_of_segments: bool) -> dict[str, Any] | None:
        iid = str(it["id"])
        px, py = pts[iid]
        w, h = float(it["w"]), float(it["h"])
        mr = float(it.get("marker_r", 5.5))
        others = [p for oid, p in placed.items() if oid != iid]
        best: dict[str, Any] | None = None
        best_cost = float("inf")
        for ridx, off in enumerate(offsets):
            rad = mr + off
            for deg, ang_pen, shift in seats:
                box, ha = _candidate_box(px, py, w, h, deg, rad)
                if shift:
                    box = (box[0] + shift * w, box[1], box[2] + shift * w, box[3])
                    ang_pen += 0.8
                if not _box_in_bounds(box, bounds):
                    continue
                if any(_boxes_overlap(box, hb, pad=hard_pad) for hb in hard_boxes):
                    continue
                if any(_boxes_overlap(box, o["box"], pad=label_pad) for o in others):
                    continue
                if any(_boxes_overlap(box, mb, pad=marker_pad) for _, mb in marker_boxes):
                    continue
                seg_hits = sum(1 for s0, s1 in soft_segments if _segment_hits_box(s0, s1, box, pad=1.0))
                if seg_hits and clear_of_segments:
                    continue
                anchor = _closest_point_on_box(px, py, box)
                cost = off + ang_pen * 3.5
                cost += 16.0 * min(3, sum(1 for tb in thin_obstacles if _boxes_overlap(box, tb, pad=0.5)))
                for o in others:
                    if _segments_intersect((px, py), anchor, (o["px"], o["py"]), (o["anchor_x"], o["anchor_y"])):
                        cost += 35.0
                    if _segment_hits_box((px, py), anchor, o["box"], pad=0.5):
                        cost += 60.0
                    if _segment_hits_box((o["px"], o["py"]), (o["anchor_x"], o["anchor_y"]), box, pad=0.5):
                        cost += 60.0
                own_d = math.hypot(anchor[0] - px, anchor[1] - py)
                rivals = 0
                for mid, mb in marker_boxes:
                    if mid == iid:
                        continue
                    if _segment_hits_box((px, py), anchor, mb):
                        cost += 22.0
                    # Another marker hugging this label (or as near as its own marker) makes it ambiguous.
                    mx, my = 0.5 * (mb[0] + mb[2]), 0.5 * (mb[1] + mb[3])
                    qx, qy = _closest_point_on_box(mx, my, box)
                    d_f = math.hypot(qx - mx, qy - my) - 0.5 * (mb[2] - mb[0])
                    if d_f < 5.0 or (off <= _SNUG_OFFSET and d_f < off + 4.0):
                        rivals += 1
                cost += 10.0 * min(rivals, 3)
                cost += 42.0 * seg_hits
                if off > _SNUG_OFFSET:
                    cost += 6.0 * sum(1 for s0, s1 in soft_segments if _segments_intersect((px, py), anchor, s0, s1))
                if cost < best_cost:
                    best_cost = cost
                    best = {
                        "id": iid, "item": it, "px": px, "py": py, "box": box, "ha": ha,
                        "cx": 0.5 * (box[0] + box[2]), "cy": 0.5 * (box[1] + box[3]),
                        "anchor_x": anchor[0], "anchor_y": anchor[1],
                        "dist_pt": own_d, "offset_pt": off, "cost": cost, "rivals": rivals,
                    }
            # A farther ring costs at least its own offset, so stop once nothing farther can win.
            nxt = offsets[ridx + 1] if ridx + 1 < len(offsets) else None
            if best is not None and (nxt is None or best_cost <= nxt):
                break
        return best

    unplaced: list[str] = []
    for it in order:
        cand = _search(it)
        if cand is None:
            unplaced.append(str(it["id"]))
        else:
            placed[str(it["id"])] = cand

    # Refinement: re-seat each label against all others; accept only strictly cheaper feasible seats.
    for _ in range(max(0, refine_passes)):
        changed = False
        for it in order:
            iid = str(it["id"])
            cand = _search(it)
            if cand is None:
                continue
            if iid not in placed:
                placed[iid] = cand
                unplaced.remove(iid)
                changed = True
            elif cand["cost"] < placed[iid]["cost"] - 1e-6:
                placed[iid] = cand
                changed = True
        if not changed:
            break

    out = [placed[str(it["id"])] for it in order if str(it["id"]) in placed]
    for p in out:
        # A leader is drawn when the label is not snug against its marker, or when another marker is as near.
        p["needs_leader"] = p["offset_pt"] > _SNUG_OFFSET or bool(p.get("rivals"))
    return out, unplaced


def compute_label_placements(
    comp_rows: list[dict[str, Any]],
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    ax_width_pt: float,
    ax_height_pt: float,
    fontsize: float,
    reserved_boxes: list[Box] | None = None,
    extra_markers: list[tuple[float, float, float]] | None = None,
    max_labels: int | None = None,
) -> list[dict[str, Any]]:
    """Place non-overlapping labels for a log-x / linear-y panel from estimated text sizes.

    `ylim` may be inverted (e.g. `(y_bottom=2.1, y_top=-0.06)`): `y_pt = 0` is the bottom of the axes.
    Returns dicts `{row, engine_id, text, px, py, cx, cy, box, dx_pt, dy_pt, ha, needs_leader}`; every box
    is pairwise non-overlapping, clear of all markers and reserved boxes, and strictly inside the axes.
    The figure itself uses `solve_label_layout` with measured text extents; this wrapper serves callers
    that have no renderer.
    """
    if not comp_rows:
        return []
    lx0, lx1 = math.log10(xlim[0]), math.log10(xlim[1])
    y_bot, y_top = ylim[0], ylim[1]

    def _to_pt(x: float, y: float) -> tuple[float, float]:
        return (
            ((math.log10(max(x, 1e-9)) - lx0) / (lx1 - lx0)) * ax_width_pt,
            ((y - y_bot) / (y_top - y_bot)) * ax_height_pt,
        )

    pareto = _pareto_frontier_ids(comp_rows)
    xs = [float(r["x"]) for r in comp_rows]
    ys = [float(r["y"]) for r in comp_rows]
    items: list[dict[str, Any]] = []
    for r in comp_rows:
        x, y = float(r["x"]), float(r["y"])
        px, py = _to_pt(x, y)
        text = derive_short_label(r)
        is_ext = x in (min(xs), max(xs)) or y in (min(ys), max(ys))
        tier = 0 if str(r["engine_id"]) in pareto else (1 if is_ext else (2 if r.get("category") == "oss_gpu" else 3))
        items.append({
            "id": str(r["engine_id"]), "row": r, "text": text, "px": px, "py": py,
            "w": max(24.0, len(text) * fontsize * 0.58 + 6.0), "h": fontsize * 1.32 + 3.0,
            "priority": tier, "marker_r": 5.5,
        })
    if max_labels is not None:
        items = sorted(items, key=lambda it: (it["priority"], it["id"]))[:max_labels]
    extra = [(*_to_pt(ex, ey), er) for ex, ey, er in (extra_markers or [])]
    placed, _ = solve_label_layout(
        items,
        bounds=(4.0, 4.0, ax_width_pt - 4.0, ax_height_pt - 4.0),
        hard_boxes=list(reserved_boxes or []),
        extra_markers=extra,
    )
    out: list[dict[str, Any]] = []
    for p in placed:
        it = p["item"]
        ax_anchor = p["box"][0] if p["ha"] == "left" else (p["box"][2] if p["ha"] == "right" else p["cx"])
        out.append({
            "row": it["row"], "engine_id": it["id"], "text": it["text"], "px": p["px"], "py": p["py"],
            "cx": p["cx"], "cy": p["cy"], "anchor_x": ax_anchor, "anchor_y": p["cy"], "box": p["box"],
            "dx_pt": ax_anchor - p["px"], "dy_pt": p["cy"] - p["py"], "ha": p["ha"],
            "dist_pt": p["dist_pt"], "needs_leader": p["needs_leader"],
        })
    return out


# ---------------------------------------------------------------------------
# Matplotlib helpers (imported lazily so the guards and the solver work without matplotlib)
# ---------------------------------------------------------------------------

def setup_matplotlib(theme: str, base_fs: float) -> tuple[Any, dict[str, str]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    c = THEMES[theme]
    have = {f.name for f in fm.fontManager.ttflist}
    chain = [f for f in _FONT_CHAIN if f in have] or ["DejaVu Sans"]
    if "DejaVu Sans" not in chain:
        chain.append("DejaVu Sans")
    plt.rcParams.update({
        "font.family": chain,
        "font.size": base_fs,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.hinting": "none",
        "axes.unicode_minus": True,
        "figure.facecolor": c["bg"],
        "savefig.facecolor": c["bg"],
        "axes.facecolor": c["bg"],
        "axes.edgecolor": c["axis"],
        "axes.labelcolor": c["sub"],
        "axes.linewidth": 0.6,
        "text.color": c["fg"],
        "xtick.color": c["sub"],
        "ytick.color": c["sub"],
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "mathtext.default": "regular",
    })
    return plt, c


class FigureCanvasTools:
    """Text measurement, coordinate conversion and the label audit for one figure."""

    def __init__(self, fig: Any) -> None:
        self.fig = fig
        self.renderer = fig.canvas.get_renderer()
        self.k = 72.0 / fig.dpi
        self.label_artists: dict[str, list[Any]] = {}
        self.marker_boxes: list[tuple[str, Box]] = []

    def measure(self, text: str, fontsize: float, weight: str = "normal", linespacing: float = 1.15) -> tuple[float, float]:
        t = self.fig.text(0.0, 0.0, text, fontsize=fontsize, fontweight=weight, linespacing=linespacing)
        bb = t.get_window_extent(self.renderer)
        t.remove()
        return bb.width * self.k, bb.height * self.k

    def axes_pt(self, ax: Any, x: float, y: float) -> tuple[float, float]:
        dx, dy = ax.transData.transform((x, y))
        return (dx - ax.bbox.x0) * self.k, (dy - ax.bbox.y0) * self.k

    def axes_size_pt(self, ax: Any) -> tuple[float, float]:
        return ax.bbox.width * self.k, ax.bbox.height * self.k

    def axes_origin_pt(self, ax: Any) -> tuple[float, float]:
        return ax.bbox.x0 * self.k, ax.bbox.y0 * self.k

    def register_label(self, key: str, artist: Any) -> None:
        artist.set_gid("label__" + re.sub(r"[^A-Za-z0-9_]+", "_", key))
        self.label_artists.setdefault(key, []).append(artist)

    def register_marker(self, key: str, ax: Any, px: float, py: float, r: float) -> None:
        ox, oy = self.axes_origin_pt(ax)
        self.marker_boxes.append((key, (ox + px - r, oy + py - r, ox + px + r, oy + py + r)))

    def text_at(self, ax: Any, key: str, box: Box, lines: Sequence[tuple[str, float, str, str]], *, align: str = "left", halo: str | None = None, zorder: float = 8.0) -> None:
        """Draw `lines` (text, fontsize, weight, colour) top-down inside `box` (axes points)."""
        import matplotlib.patheffects as pe
        from matplotlib.transforms import ScaledTranslation

        effects = [pe.withStroke(linewidth=2.0, foreground=halo)] if halo else None
        y = box[3]
        for text, fs, weight, color in lines:
            _, h = self.measure(text, fs, weight)
            y -= h
            x = box[0] if align == "left" else (box[2] if align == "right" else 0.5 * (box[0] + box[2]))
            trans = ax.transAxes + ScaledTranslation(x / 72.0, y / 72.0, self.fig.dpi_scale_trans)
            t = ax.text(
                0.0, 0.0, text, transform=trans, fontsize=fs, fontweight=weight, color=color,
                ha=align, va="bottom", zorder=zorder, clip_on=False, path_effects=effects,
            )
            self.register_label(key, t)
            y -= 0.8

    def fit_lines(self, text: str, fontsize: float, weight: str, max_w: float, max_lines: int = 2) -> list[str]:
        """Wrap `text` at a space or hyphen into at most `max_lines` lines no wider than `max_w`, truncating if needed."""
        def _fits(s: str) -> bool:
            return self.measure(s, fontsize, weight)[0] <= max_w

        def _trunc(s: str) -> str:
            while len(s) > 3 and not _fits(s):
                s = s[:-2].rstrip(" -+·") + "…"
            return s

        if _fits(text) or max_lines < 2:
            return [_trunc(text)]
        cuts = [m.end() for m in re.finditer(r"[\s\-+]", text)]
        best: tuple[float, list[str]] | None = None
        for cut in cuts:
            a, b = text[:cut].rstrip(), text[cut:].strip()
            if a and b and _fits(a):
                wb = self.measure(b, fontsize, weight)[0]
                if best is None or wb < best[0]:
                    best = (wb, [a, _trunc(b)])
        return best[1] if best else [_trunc(text)]

    def wrap_parts(self, parts: Sequence[str], fontsize: float, max_w: float, sep: str = " · ") -> list[str]:
        """Greedily pack `parts` into lines no wider than `max_w` points (a part is never split)."""
        lines: list[str] = []
        for part in parts:
            if lines and self.measure(lines[-1] + sep + part, fontsize)[0] <= max_w:
                lines[-1] += sep + part
            else:
                lines.append(part)
        return lines

    def fig_text_fit(self, x: float, y: float, text: str, fontsize: float, max_w: float, *, min_fs: float, **kw: Any) -> Any:
        """Figure text that shrinks (down to `min_fs`) until it is no wider than `max_w` points."""
        fs = fontsize
        while fs > min_fs and self.measure(text, fs, kw.get("fontweight", "normal"))[0] > max_w:
            fs -= 0.25
        return self.fig.text(x, y, text, fontsize=fs, **kw)

    def legend_fit(self, entries: Sequence[tuple[Any, str]], anchor: tuple[float, float], fontsize: float, max_w: float, **kw: Any) -> Any:
        """One-row figure legend that shrinks, then wraps to two rows, to stay within `max_w` points."""
        from matplotlib.legend_handler import HandlerTuple

        handles, labels = [h for h, _ in entries], [t for _, t in entries]
        n = len(handles)
        tries = ((n, 1.0), (n, 0.94), (n, 0.88), ((n + 1) // 2, 0.94), ((n + 1) // 2, 0.84), ((n + 2) // 3, 0.84))
        leg = None
        for ncol, scale in tries:
            if leg is not None:
                leg.remove()
            leg = self.fig.legend(
                handles, labels, loc="lower left", bbox_to_anchor=anchor, ncol=max(ncol, 1), fontsize=fontsize * scale,
                handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)}, **kw,
            )
            if leg.get_window_extent(self.renderer).width * self.k <= max_w:
                break
        return leg

    def block_size(self, lines: Sequence[tuple[str, float, str, str]]) -> tuple[float, float]:
        sizes = [self.measure(t, fs, w) for t, fs, w, _ in lines]
        return max(s[0] for s in sizes), sum(s[1] for s in sizes) + 0.8 * (len(sizes) - 1)

    def audit(self) -> dict[str, Any]:
        """Rendered label boxes (figure points) with overlap counts against each other and all markers."""
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes: dict[str, Box] = {}
        for key, artists in self.label_artists.items():
            ext = [a.get_window_extent(renderer) for a in artists]
            boxes[key] = (
                min(e.x0 for e in ext) * self.k, min(e.y0 for e in ext) * self.k,
                max(e.x1 for e in ext) * self.k, max(e.y1 for e in ext) * self.k,
            )
        keys = sorted(boxes)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if _boxes_overlap(boxes[a], boxes[b])]
        hits = [(k, mk) for k in keys for mk, mb in self.marker_boxes if _boxes_overlap(boxes[k], mb, pad=-0.6)]
        return {
            "labels": [{"key": k, "box": [round(v, 2) for v in boxes[k]]} for k in keys],
            "markers": [{"key": mk, "box": [round(v, 2) for v in mb]} for mk, mb in self.marker_boxes],
            "label_overlaps": len(pairs), "label_overlap_pairs": pairs[:10],
            "label_marker_overlaps": len(hits), "label_marker_overlap_pairs": hits[:10],
            "texts": figure_texts(self.fig),
        }


def draw_ci(ax: Any, xs: Sequence[float], los: Sequence[float | None], his: Sequence[float | None], *, color: str, lw: float, cap: float, alpha: float = 0.9, zorder: float = 2.9) -> None:
    """Vertical 95% CI whiskers with flat caps."""
    keep = [(x, lo, hi) for x, lo, hi in zip(xs, los, his) if lo is not None and hi is not None]
    if not keep:
        return
    kx, klo, khi = zip(*keep)
    ax.vlines(kx, klo, khi, color=color, lw=lw, alpha=alpha, zorder=zorder)
    for ys in (klo, khi):
        ax.scatter(kx, ys, marker="_", s=cap, color=color, lw=lw, alpha=alpha, zorder=zorder)


def style_axes(ax: Any, c: dict[str, str], *, left: bool = True, bottom: bool = True) -> None:
    for side, sp in ax.spines.items():
        sp.set_visible((side == "left" and left) or (side == "bottom" and bottom))
        sp.set_color(c["axis"])
    ax.set_axisbelow(True)


def stamp_synthetic(fig: Any, c: dict[str, str], fs: float) -> Any:
    """Simulated rosters say so on the figure itself."""
    return fig.text(
        0.995, 0.995, "SYNTHETIC PREVIEW DATA — layout test, not measurements", ha="right", va="top",
        fontsize=fs, fontweight="bold", color=c["bg"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor=c["fg"], edgecolor="none"), zorder=50,
    )


MARKERS = {"cpu": "o", "gpu_cuda": "D", "gpu_metal": "^", "human": "s", "xsr": "*", "other": "P"}


def accel_marker(row: dict[str, Any]) -> str:
    return MARKERS.get(hardware_class(row), MARKERS["gpu_cuda"] if hardware_class(row) == "gpu_unspecified" else MARKERS["other"])


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

def render_hero(
    rows: list[dict[str, Any]],
    theme: str,
    out: str | Path,
    *,
    dpi: int = 300,
    layout: str | None = None,
    csv_label: str = "benchmarks/v6/summary/leaderboard_v6_superloss.csv",
    allow_preview_fallback: bool = False,
    provenance: dict[str, Any] | None = None,
    include_crossfit_sentinel: bool = False,
    sentinel_loco_auc: float | None = None,
    y_max: float | None = None,
    offscale: bool = True,
    max_companion: int | None = None,
    audit_path: str | Path | None = None,
    allow_mixed_speed_hosts: bool = False,
) -> dict[str, Any]:
    """Render the hero figure and return its audit record (what was drawn, where the labels sit)."""
    # Data gates first: they need no renderer and must fail before anything is drawn.
    if include_crossfit_sentinel and sentinel_loco_auc is None:
        raise SystemExit("RT-40: --include-crossfit-sentinel requires the sentinel LOCO AUC (pass --sentinel-receipt)")
    prov = provenance or load_provenance(None)
    roster = build_roster(rows, allow_preview_fallback=allow_preview_fallback)
    humans, cpu, accel = roster["humans"], roster["cpu"], roster["accel"]
    xsr, variants = roster["xsr"], roster["variants"]
    xsr_all = ([xsr] if xsr else []) + variants
    cpu_axis = cpu + xsr_all
    if not cpu_axis:
        raise SystemExit("hero: no ranked 1-core CPU row with a speed measurement to plot")
    mixed_hosts = assert_single_speed_host(cpu_axis, "hero", allow_mixed=allow_mixed_speed_hosts)

    L = LAYOUTS[layout or THEME_DEFAULT_LAYOUT[theme]]
    fs = L["fs"]
    plt, c = setup_matplotlib(theme, fs["base"])
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

    have_heldout = any(r.get("held") is not None for r in cpu_axis + accel + humans)
    figsize = L["figsize"]
    fig = plt.figure(figsize=figsize, dpi=dpi if str(out).lower().endswith(".png") else 150)
    tools = FigureCanvasTools(fig)
    W, H = figsize

    # ---- axes rectangles (inches -> figure fractions) ------------------------------------------------
    x_g = L["left"]
    x_m = x_g + L["gutter"] + L["gap_gm"]
    x_s = W - L["right"] - L["strip"]
    w_m = x_s - L["gap_ms"] - x_m
    full_w = (W - L["right"] - x_g) * 72.0
    # A simulated roster is stamped; without a title row the stamp gets a row of its own above the legend.
    stamp = stamp_synthetic(fig, c, fs["small"] + 0.4) if prov.get("synthetic") else None
    if stamp is not None:
        tools.register_label("synthetic_stamp", stamp)
    y_top = H - L["top_pad"] - (0.17 if stamp is not None and not L["title"] else 0.0)
    # Footer and companion-label room are measured, so the provenance lines can never be run into.
    foot_pitch = fs["footer"] * 1.35
    foot_known = provenance_parts(prov, cpu_axis_rows=cpu_axis, drawn=cpu_axis + accel + humans, csv_label=csv_label)
    foot_worst = foot_known + ["0 system(s) beyond the upper Tukey fence pinned at the axis edge ($\\blacktriangledown$, value in label)"]
    if roster["skipped_no_speed"]:
        foot_worst.append("0 CPU system(s) without a speed measurement not shown")
    if mixed_hosts:
        foot_worst.append("PREVIEW: 1-core speeds were measured on different CPUs and are not like-for-like (RT-51)")
    if include_crossfit_sentinel:
        foot_worst.append("Sentinel P(human): cross-fitted, out-of-sample rows only; LOCO AUC 0.000 (weak instrument)")
    n_foot = len(tools.wrap_parts(foot_worst, fs["footer"], full_w))
    footer_in = max(L["footer"], 0.06 + (n_foot * foot_pitch + 3.0) / 72.0)
    comp_line_h = tools.measure("Ag", fs["small"])[1] + 0.8
    comp_ticks_in = max(L["comp_ticks"], (3.0 + (4 if include_crossfit_sentinel else 3) * comp_line_h + 2.0) / 72.0)
    if have_heldout:
        y_c0 = footer_in + comp_ticks_in
        y_c1 = y_c0 + L["comp_h"]
        y_m0 = y_c1 + L["row_gap"]
    else:
        y_c0 = y_c1 = 0.0
        y_m0 = footer_in + L["row_gap"] * 0.85

    def _add(x0: float, y0: float, w: float, h: float, **kw: Any) -> Any:
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)

    ax = _add(x_m, y_m0, w_m, y_top - y_m0)
    ax_h = _add(x_g, y_m0, L["gutter"], y_top - y_m0, sharey=ax)
    ax_s = _add(x_s, y_m0, L["strip"], y_top - y_m0, sharey=ax)

    # ---- y range: linear, lower loss at the top; off-scale engines are pinned at the edge -----------
    def _hi(r: dict[str, Any], key: str = "ci95_hi", base: str = "y") -> float:
        return float(r[key]) if r.get(key) is not None else float(r[base])

    plotted = cpu_axis + accel
    y_vals = [float(r["y"]) for r in plotted]
    cap = y_max
    if cap is None and offscale:
        fence = tukey_cap(y_vals)
        if fence is not None:
            inliers = [r for r in plotted if float(r["y"]) <= fence]
            cap = nice_ceil(max(_hi(r) for r in inliers) * 1.06)
    off_ids = {_engine_id(r) for r in plotted if cap is not None and float(r["y"]) > cap}
    y_data_max = max([_hi(r) for r in plotted if _engine_id(r) not in off_ids] + [_hi(r) for r in humans] + [0.1])
    ymax = cap if cap is not None else nice_ceil(y_data_max * 1.07 + 0.01, 0.05 if y_data_max < 1.0 else 0.1)
    ymin = -0.045 * ymax
    y_pin = ymax - 0.012 * (ymax - ymin)

    xs_all = [float(r["x"]) for r in cpu_axis]
    xmin = 10.0 ** (math.floor(math.log10(min(xs_all)) * 2.0 - 0.3) / 2.0)
    xmax = 10.0 ** (math.ceil(math.log10(max(xs_all)) * 2.0 + 0.9) / 2.0)
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    for a in (ax_h, ax_s):
        a.set_xlim(0.0, 1.0)
        a.xaxis.set_major_locator(NullLocator())

    def _yv(r: dict[str, Any]) -> float:
        return y_pin if _engine_id(r) in off_ids else float(r["y"])

    # ---- chrome ---------------------------------------------------------------------------------------
    style_axes(ax, c, left=False)
    style_axes(ax_h, c, left=True, bottom=False)
    style_axes(ax_s, c, left=False, bottom=False)
    for a in (ax, ax_h, ax_s):
        a.grid(True, axis="y", color=c["grid"], lw=0.6)
    ax.grid(True, axis="x", which="major", color=c["grid"], lw=0.6)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax_s.tick_params(axis="y", left=False, labelleft=False)
    ax_h.tick_params(axis="y", labelsize=fs["small"] + 0.6)
    ax_h.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ticks = [10.0 ** k for k in range(-4, 6) if xmin <= 10.0 ** k <= xmax]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}×" if v >= 1 else f"{v:g}×"))
    ax.tick_params(axis="x", labelsize=fs["small"] + 0.6)
    fig.canvas.draw()
    for lab, tv in zip(ax.get_xticklabels(), ticks):
        if tv >= xmax * (1.0 - 1e-9):
            lab.set_ha("right")
        elif tv <= xmin * (1.0 + 1e-9):
            lab.set_ha("left")
    ax.set_xlabel("1-core CPU speed · × real-time (RTFx, log scale) · faster $\\rightarrow$", fontsize=fs["base"], color=c["fg"], labelpad=3)
    ax_h.set_ylabel("v6 Super-Loss /v3 · lower is closer to human $\\rightarrow$", fontsize=fs["base"], color=c["fg"], labelpad=4)
    ax_h.set_xlabel("Real human\n(no speed axis)", fontsize=fs["small"], color=c["sub"], labelpad=3)
    ax_s.set_xlabel("GPU / Metal\noff 1-core CPU axis", fontsize=fs["small"], color=c["sub"], labelpad=3)
    # Divider that visually detaches the accelerator strip from the CPU speed axis.
    div_x = (x_s - 0.5 * L["gap_ms"]) / W
    fig.add_artist(Line2D([div_x, div_x], [y_m0 / H, y_top / H], color=c["axis"], lw=0.8))
    if have_heldout:
        fig.add_artist(Line2D([div_x, div_x], [y_c0 / H, y_c1 / H], color=c["axis"], lw=0.8))

    # ---- real-human reference band -------------------------------------------------------------------
    band = (min(float(r["y"]) for r in humans), max(float(r["y"]) for r in humans)) if humans else None
    if band:
        for a in (ax, ax_h, ax_s):
            a.axhspan(band[0], band[1], color=c["human"], alpha=0.17, lw=0, zorder=1)
            a.axhline(band[1], color=c["human"], lw=0.6, alpha=0.75, zorder=1.1)
            a.axhline(band[0], color=c["human"], lw=0.6, alpha=0.75, zorder=1.1)

    # ---- 1-core CPU frontier, whiskers, markers ------------------------------------------------------
    on_scale = [r for r in cpu_axis if _engine_id(r) not in off_ids]
    front = pareto_frontier(on_scale)
    front_ids = {_engine_id(r) for r in front}
    # The staircase runs from the fastest frontier system to the best-scoring one, with no tails.
    fx, fy = frontier_step_path(front, x_far=float(front[-1]["x"]), y_far=float(front[0]["y"])) if front else ([], [])
    ax.plot(fx, fy, color=c["frontier"], lw=L["lw_frontier"], alpha=0.85, solid_joinstyle="miter", solid_capstyle="butt", zorder=2.4)

    cap_s = 16.0 if L is LAYOUTS["hero"] else 8.0
    cpu_on = [r for r in cpu if _engine_id(r) not in off_ids]
    draw_ci(ax, [r["x"] for r in cpu_on], [r.get("ci95_lo") for r in cpu_on], [r.get("ci95_hi") for r in cpu_on], color=c["cpu"], lw=L["lw_ci"], cap=cap_s, alpha=0.8)
    for is_front in (False, True):
        grp = [r for r in cpu_on if (_engine_id(r) in front_ids) == is_front]
        if grp:
            ax.scatter(
                [r["x"] for r in grp], [r["y"] for r in grp], s=L["marker"] if is_front else L["marker_dom"],
                marker=MARKERS["cpu"], color=c["cpu"], alpha=1.0 if is_front else 0.72,
                edgecolor=c["bg"], lw=0.9, zorder=3.2 if is_front else 3.0,
            )
    off_cpu = [r for r in cpu if _engine_id(r) in off_ids]
    if off_cpu:
        ax.scatter([r["x"] for r in off_cpu], [y_pin] * len(off_cpu), s=L["marker_dom"], marker="v", color=c["cpu"], alpha=0.72, edgecolor=c["bg"], lw=0.9, zorder=3.0, clip_on=False)

    for r in variants:
        draw_ci(ax, [r["x"]], [r.get("ci95_lo")], [r.get("ci95_hi")], color=c["xsr"], lw=L["lw_ci"] + 0.2, cap=cap_s * 1.3)
        ax.scatter([r["x"]], [_yv(r)], s=L["star_variant"], marker=MARKERS["xsr"], facecolor=c["bg"], edgecolor=c["xsr"], lw=1.3, zorder=5.5)
    if xsr:
        draw_ci(ax, [xsr["x"]], [xsr.get("ci95_lo")], [xsr.get("ci95_hi")], color=c["xsr"], lw=L["lw_ci"] + 0.5, cap=cap_s * 1.6, zorder=5.8)
        ax.scatter([xsr["x"]], [_yv(xsr)], s=L["star"], marker=MARKERS["xsr"], color=c["xsr"], edgecolor=c["bg"], lw=1.2, zorder=6)

    # Real-time reference
    if xmin < 1.0 < xmax:
        ax.axvline(1.0, color=c["axis"], lw=0.9, zorder=1.5)

    # ---- label placement on the main panel (measured boxes, zero overlap) ----------------------------
    aw, ah = tools.axes_size_pt(ax)
    r_cpu = math.sqrt(L["marker"]) * 0.5 + 0.8
    r_star = math.sqrt(L["star"]) * 0.42
    r_var = math.sqrt(L["star_variant"]) * 0.42
    items: list[dict[str, Any]] = []
    label_lines: dict[str, list[tuple[str, float, str, str]]] = {}

    def _add_item(r: dict[str, Any], lines: list[tuple[str, float, str, str]], priority: int, marker_r: float) -> None:
        px, py = tools.axes_pt(ax, float(r["x"]), _yv(r))
        w, h = tools.block_size(lines)
        iid = _engine_id(r)
        label_lines[iid] = lines
        items.append({"id": iid, "row": r, "px": px, "py": py, "w": w + 2.4, "h": h + 1.6, "priority": priority, "marker_r": marker_r})
        tools.register_marker(iid, ax, px, py, marker_r - 0.8)

    def _ci_txt(r: dict[str, Any], key: str = "y", lo: str = "ci95_lo", hi: str = "ci95_hi") -> str:
        if r.get(lo) is None or r.get(hi) is None:
            return f"{float(r[key]):.3f}"
        return f"{float(r[key]):.3f} [{float(r[lo]):.3f}, {float(r[hi]):.3f}]"

    if xsr:
        head = (f"XSR {xsr_version_label(xsr)}", fs["callout"], "bold", c["fg"])
        full = [head, (f"{speed_multiple_label(xsr['x'])} real-time, 1 core", fs["label"], "normal", c["sub"]), (f"loss {_ci_txt(xsr)}", fs["label"], "normal", c["sub"])]
        compact = [head, (f"{speed_multiple_label(xsr['x'])} real-time", fs["label"], "normal", c["sub"]), (f"loss {float(xsr['y']):.3f}", fs["label"], "normal", c["sub"])]
        room_right = (aw - 3.0) - (tools.axes_pt(ax, float(xsr["x"]), _yv(xsr))[0] + r_star + _LABEL_OFFSETS[0])
        _add_item(xsr, full if tools.block_size(full)[0] + 2.4 <= room_right else compact, 0, r_star)
    for r in variants:
        tag = "Track A · v5 graph + hvo6" if is_track_a(r) else derive_short_label(r, max_len=24)
        _add_item(r, [(tag, fs["label"], "bold", c["fg"]), (f"loss {float(r['y']):.3f}", fs["small"], "normal", c["sub"])], 1, r_var)
    cx_sorted = sorted(float(r["x"]) for r in cpu) if cpu else []
    for r in cpu:
        iid = _engine_id(r)
        name = derive_short_label(r, max_len=26 if L is LAYOUTS["hero"] else 20)
        if iid in off_ids:
            name += f" ({float(r['y']):.2f} $\\downarrow$)"
        is_ext = bool(cx_sorted) and float(r["x"]) in (cx_sorted[0], cx_sorted[-1])
        pri = 2 if iid in front_ids else (3 if is_ext else 4)
        _add_item(r, [(name, fs["label"], "bold" if iid in front_ids else "normal", c["fg"] if iid in front_ids else c["sub"])], pri, r_cpu)

    # Reserved text inside the panel: band caption and the real-time note.
    hard: list[Box] = []
    if band:
        cap_txt = f"Real-human band {band[0]:.3f}–{band[1]:.3f} · {len(humans)} corpora"
        bw, bh = tools.measure(cap_txt, fs["small"], "normal")
        _, band_py = tools.axes_pt(ax, xmin, band[1])
        _, band_top = tools.axes_pt(ax, xmin, band[0])
        if band_top + 2.5 + bh <= ah - 1.0:  # above the band (the better side), else just below it
            box = (5.0, band_top + 2.5, 5.0 + bw, band_top + 2.5 + bh)
        else:
            box = (5.0, band_py - bh - 2.5, 5.0 + bw, band_py - 2.5)
        tools.text_at(ax, "band_caption", box, [(cap_txt, fs["small"], "normal", c["sub"])], halo=c["bg"], zorder=7)
        hard.append(box)
        hard.append((0.0, band_py, aw, band_top))
    if xmin < 1.0 < xmax:
        rt_txt = "real-time (1×)"
        rw, rh = tools.measure(rt_txt, fs["small"], "normal")
        rt_px, _ = tools.axes_pt(ax, 1.0, ymax)
        # Left of the 1× line. A slow, high-loss point sits just to the right, on the
        # bottom edge where off-scale rows are pinned, and used to cover this note.
        box = (max(3.0, rt_px - rw - 4.0), 4.0, max(3.0, rt_px - rw - 4.0) + rw, 4.0 + rh)
        tools.text_at(ax, "realtime_note", box, [(rt_txt, fs["small"], "normal", c["sub"])], halo=c["bg"], zorder=7)
        hard.append(box)

    thin: list[Box] = []
    for r in cpu_axis:
        if r.get("ci95_lo") is None or r.get("ci95_hi") is None or _engine_id(r) in off_ids:
            continue
        px, p_lo = tools.axes_pt(ax, float(r["x"]), float(r["ci95_lo"]))
        _, p_hi = tools.axes_pt(ax, float(r["x"]), float(r["ci95_hi"]))
        thin.append((px - 1.0, min(p_lo, p_hi), px + 1.0, max(p_lo, p_hi)))
    # Whiskers and the frontier staircase cost a label dearly, so one is covered only as a last resort.
    f_pts = [tools.axes_pt(ax, max(x, xmin), min(y, ymax)) for x, y in zip(fx, fy)]
    soft = [(a, b) for a, b in zip(f_pts[:-1], f_pts[1:]) if a != b]

    placed, unplaced = solve_label_layout(
        items, bounds=(3.0, 3.0, aw - 3.0, ah - 3.0), hard_boxes=hard, thin_obstacles=thin, soft_segments=soft,
    )
    for p in placed:
        iid = p["id"]
        r = p["item"]["row"]
        is_x = is_xsr_row(r)
        inner = (p["box"][0] + 1.2, p["box"][1] + 0.8, p["box"][2] - 1.2, p["box"][3] - 0.8)
        align = "right" if p["cx"] < p["px"] and p["ha"] != "center" else "left"
        tools.text_at(ax, f"main__{iid}", inner, label_lines[iid], align=align, halo=c["bg"])
        if p["needs_leader"]:
            ax.annotate(
                "", xy=(float(r["x"]), _yv(r)), xycoords="data",
                xytext=(p["anchor_x"] - p["px"], p["anchor_y"] - p["py"]), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=c["xsr"] if is_x else c["faint"], lw=0.9 if is_x else 0.55, shrinkA=0.0, shrinkB=p["item"]["marker_r"]),
                zorder=4.5, annotation_clip=False,
            )

    # ---- detached accelerator strip ------------------------------------------------------------------
    sw, sh = tools.axes_size_pt(ax_s)
    mx_s = 0.13
    accel_drawn: list[dict[str, Any]] = []
    accel_more = 0
    if accel:
        two_line = len(accel) <= 7 and L is LAYOUTS["hero"]

        def _strip_lines(r: dict[str, Any]) -> list[tuple[str, float, str, str]]:
            suffix = f" ({float(r['y']):.2f})" if _engine_id(r) in off_ids else ""
            room = sw - (mx_s * sw + r_cpu + 7.0) - 1.0 - (tools.measure(suffix, fs["label"])[0] if suffix else 0.0)
            name = tools.fit_lines(accel_short_label(r, 28), fs["label"], "normal", room, max_lines=1)[0] + suffix
            lines = [(name, fs["label"], "normal", c["fg"])]
            if two_line:
                spd = f"{speed_multiple_label(r['x'])} · " if speed_multiple_label(r.get("x")) else ""
                lines.append((f"{spd}{short_device(r)}", fs["small"] - 0.4, "normal", c["sub"]))
            return lines

        blocks = [_strip_lines(r) for r in accel]
        sizes = [tools.block_size(b) for b in blocks]
        lo_pt, hi_pt = 3.0, (tools.axes_pt(ax_s, 0.0, band[1])[1] - 2.0) if band else sh - 3.0
        fit = max(1, int((hi_pt - lo_pt) // (max(s[1] for s in sizes) + 2.0)))
        accel_drawn, accel_more = accel[:fit], max(0, len(accel) - fit)
        blocks, sizes = blocks[:fit], sizes[:fit]
        targets = [tools.axes_pt(ax_s, mx_s, _yv(r))[1] for r in accel_drawn]
        centers = spread_1d(targets, [s[1] for s in sizes], lo_pt, hi_pt, gap=2.0)
        draw_ci(ax_s, [mx_s] * len(accel_drawn), [None if _engine_id(r) in off_ids else r.get("ci95_lo") for r in accel_drawn], [None if _engine_id(r) in off_ids else r.get("ci95_hi") for r in accel_drawn], color=c["accel"], lw=L["lw_ci"], cap=cap_s, alpha=0.85)
        lx = mx_s * sw + r_cpu + 7.0
        for r, blk, (bw, bh), cy, ty in zip(accel_drawn, blocks, sizes, centers, targets):
            iid = _engine_id(r)
            ax_s.scatter([mx_s], [_yv(r)], s=L["marker"], marker="v" if iid in off_ids else accel_marker(r), color=c["accel"], edgecolor=c["bg"], lw=0.9, zorder=4)
            tools.register_marker(iid, ax_s, mx_s * sw, ty, r_cpu - 0.8)
            tools.text_at(ax_s, f"strip__{iid}", (lx, cy - bh / 2.0, lx + bw, cy + bh / 2.0), blk, halo=c["bg"])
            if abs(cy - ty) > 2.5:
                ax_s.annotate("", xy=(mx_s, _yv(r)), xycoords="data", xytext=(lx - 1.5 - mx_s * sw, cy - ty), textcoords="offset points", arrowprops=dict(arrowstyle="-", color=c["faint"], lw=0.55, shrinkA=0.0, shrinkB=r_cpu), zorder=3.5, annotation_clip=False)

    # ---- real-human gutter ---------------------------------------------------------------------------
    def _draw_gutter(axg: Any, key: str, lo: str, hi: str, tag: str) -> None:
        gw, gh = tools.axes_size_pt(axg)
        hs = [r for r in humans if r.get(key) is not None]
        if not hs:
            return
        # Labels sit under the band (worse side) so the band edges never run through the text.
        worst_pt = min(tools.axes_pt(axg, 0.0, _hi(r, hi, key))[1] for r in hs)
        order = sorted(hs, key=lambda r: float(r[key]))  # best (lowest loss, highest on the axis) first
        n = len(order)
        step = 8.5 if L is LAYOUTS["hero"] else 6.2
        slot_px = [6.5 + step * (n - 1 - i) for i in range(n)]  # best corpus takes the right-most slot
        txt_x = 6.5 + step * (n - 1) + 6.0
        lines = [[(human_short_label(r), fs["small"], "normal", c["fg"])] for r in order]
        sizes = [tools.block_size(b) for b in lines]
        targets = [tools.axes_pt(axg, 0.0, float(r[key]))[1] for r in order]
        centers = spread_1d(targets, [s[1] for s in sizes], 3.0, max(worst_pt - 3.0, 3.0 + sum(s[1] + 1.2 for s in sizes)), gap=1.2)
        for r, sx, blk, (bw, bh), cy, ty in zip(order, slot_px, lines, sizes, centers, targets):
            xf = sx / gw
            draw_ci(axg, [xf], [r.get(lo)], [r.get(hi)], color=c["human"], lw=L["lw_ci"], cap=cap_s * 0.7, alpha=0.9)
            axg.scatter([xf], [float(r[key])], s=L["marker_dom"] * 0.8, marker=MARKERS["human"], color=c["human"], edgecolor=c["bg"], lw=0.8, zorder=4)
            tools.register_marker(f"{tag}{_engine_id(r)}", axg, sx, ty, math.sqrt(L["marker_dom"] * 0.8) * 0.5)
            tools.text_at(axg, f"{tag}{_engine_id(r)}", (txt_x, cy - bh / 2.0, txt_x + bw, cy + bh / 2.0), blk, halo=c["bg"])
            # Elbow leader: down from the marker, then across to the label.
            axg.plot([xf, xf, (txt_x - 1.5) / gw], [ty / gh, cy / gh, cy / gh], transform=axg.transAxes, color=c["faint"], lw=0.55, zorder=3, clip_on=False)

    _draw_gutter(ax_h, "y", "ci95_lo", "ci95_hi", "human__")

    # ---- companion row: strictly untrained held-out sub-score ----------------------------------------
    companion_ids: list[str] = []
    sentinel_drawn: list[str] = []
    if have_heldout:
        axc = _add(x_m, y_c0, w_m, L["comp_h"])
        axc_h = _add(x_g, y_c0, L["gutter"], L["comp_h"], sharey=axc)
        axc_s = _add(x_s, y_c0, L["strip"], L["comp_h"], sharey=axc)
        k_max = max_companion or (10 if L is LAYOUTS["hero"] else 8)
        pool = [r for r in cpu_axis if r.get("held") is not None]
        chosen = [r for r in pool if _engine_id(r) in front_ids or is_xsr_row(r)]
        rest = sorted((r for r in pool if r not in chosen), key=lambda r: (float(r["y"]), _engine_id(r)))
        chosen = (chosen + rest)[: max(k_max, len([r for r in chosen if is_xsr_row(r)]))]
        chosen.sort(key=lambda r: (float(r["held"]), _engine_id(r)))
        companion_ids = [_engine_id(r) for r in chosen]
        acc_h = [r for r in accel_drawn if r.get("held") is not None]
        hum_h = [r for r in humans if r.get("held") is not None]
        c_step = lambda v: 0.02 if v < 0.4 else 0.1  # noqa: E731
        c_cap = None
        if offscale:
            c_fence = tukey_cap([float(r["held"]) for r in chosen + acc_h])
            if c_fence is not None:
                top_in = max(_hi(r, "held_hi", "held") for r in [q for q in chosen + acc_h if float(q["held"]) <= c_fence] + hum_h)
                c_cap = nice_ceil(top_in * 1.08 + 0.005, c_step(top_in))
        c_off = {_engine_id(r) for r in chosen + acc_h if c_cap is not None and float(r["held"]) > c_cap}
        tops = [_hi(r, "held_hi", "held") for r in chosen + acc_h + hum_h if _engine_id(r) not in c_off]
        c_max = c_cap if c_cap is not None else nice_ceil(max(tops) * 1.10 + 0.005, c_step(max(tops)))
        c_pin = c_max - 0.035 * (1.07 * c_max)
        axc.set_ylim(c_max, -0.07 * c_max)

        def _cv(r: dict[str, Any]) -> float:
            return c_pin if _engine_id(r) in c_off else float(r["held"])

        def _cw(r: dict[str, Any], key: str) -> float | None:
            return None if _engine_id(r) in c_off else r.get(key)
        axc.set_xlim(-0.6, max(len(chosen) - 0.4, 0.6))
        for a in (axc_h, axc_s):
            a.set_xlim(0.0, 1.0)
            a.xaxis.set_major_locator(NullLocator())
        style_axes(axc, c, left=False)
        style_axes(axc_h, c, left=True, bottom=False)
        style_axes(axc_s, c, left=False, bottom=False)
        for a in (axc, axc_h, axc_s):
            a.grid(True, axis="y", color=c["grid"], lw=0.6)
        axc.tick_params(axis="y", left=False, labelleft=False)
        axc_s.tick_params(axis="y", left=False, labelleft=False)
        axc_h.tick_params(axis="y", labelsize=fs["small"])
        axc_h.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        axc_h.set_ylabel("held-out", fontsize=fs["small"] + 0.4, color=c["fg"], labelpad=4)
        if hum_h:
            hb = (min(float(r["held"]) for r in hum_h), max(float(r["held"]) for r in hum_h))
            for a in (axc, axc_h, axc_s):
                a.axhspan(hb[0], hb[1], color=c["human"], alpha=0.17, lw=0, zorder=1)
                a.axhline(hb[0], color=c["human"], lw=0.6, alpha=0.75, zorder=1.1)
                a.axhline(hb[1], color=c["human"], lw=0.6, alpha=0.75, zorder=1.1)
        xs_c = list(range(len(chosen)))
        for i, r in enumerate(chosen):
            is_x, col = is_xsr_row(r), (c["xsr"] if is_xsr_row(r) else c["cpu"])
            draw_ci(axc, [i], [_cw(r, "held_lo")], [_cw(r, "held_hi")], color=col, lw=L["lw_ci"] + (0.3 if is_x else 0.0), cap=cap_s, alpha=0.9)
            if is_x and r is xsr:
                axc.scatter([i], [_cv(r)], s=L["star"] * 0.55, marker=MARKERS["xsr"], color=col, edgecolor=c["bg"], lw=1.0, zorder=5)
            elif is_x:
                axc.scatter([i], [_cv(r)], s=L["star_variant"] * 0.6, marker=MARKERS["xsr"], facecolor=c["bg"], edgecolor=col, lw=1.2, zorder=5)
            else:
                axc.scatter([i], [_cv(r)], s=L["marker"], marker="v" if _engine_id(r) in c_off else MARKERS["cpu"], color=col, alpha=1.0 if _engine_id(r) in front_ids else 0.72, edgecolor=c["bg"], lw=0.9, zorder=4, clip_on=False)
        axc.xaxis.set_major_locator(FixedLocator(xs_c))
        axc.tick_params(axis="x", length=0, labelbottom=False)
        cw = tools.axes_size_pt(axc)[0]
        col_w = cw / max(len(chosen), 1)
        for i, r in enumerate(chosen):
            iid = _engine_id(r)
            if is_xsr_row(r):
                name = f"XSR {xsr_version_label(r)}" if r is xsr else "Track A" if is_track_a(r) else derive_short_label(r, 12)
            else:
                name = derive_short_label(r, max_len=24)
            wt = "bold" if is_xsr_row(r) else "normal"
            lines = [(ln, fs["small"], wt, c["fg"]) for ln in tools.fit_lines(name, fs["small"], wt, col_w - 4.0)]
            lines.append((f"{float(r['held']):.3f}" + (" $\\downarrow$" if iid in c_off else ""), fs["small"] - 0.3, "normal", c["sub"]))
            if include_crossfit_sentinel and _truthy(r.get("sentinel_out_of_sample")) and _flt(r.get("frozen_sentinel_p_human")) is not None:
                lines.append((f"P(human) {float(r['frozen_sentinel_p_human']):.2f}", fs["small"] - 0.6, "normal", c["sub"]))
                sentinel_drawn.append(iid)
            bw, bh = tools.block_size(lines)
            px = tools.axes_pt(axc, i, c_max)[0]
            tools.text_at(axc, f"comp__{iid}", (px - bw / 2.0, -3.0 - bh, px + bw / 2.0, -3.0), lines, align="center")
        # accelerator column of the companion row
        if acc_h:
            cs_w, cs_h = tools.axes_size_pt(axc_s)
            c_room = cs_w - (mx_s * cs_w + r_cpu + 7.0) - 1.0
            blocks = []
            for r in acc_h:
                suffix = f" ({float(r['held']):.2f})" if _engine_id(r) in c_off else ""
                nm = tools.fit_lines(accel_short_label(r, 28), fs["small"], "normal", c_room - (tools.measure(suffix, fs["small"])[0] if suffix else 0.0), max_lines=1)[0]
                blocks.append([(nm + suffix, fs["small"], "normal", c["fg"])])
            sizes = [tools.block_size(b) for b in blocks]
            fit = max(1, int((cs_h - 4.0) // (max(s[1] for s in sizes) + 1.2)))
            acc_h, blocks, sizes = acc_h[:fit], blocks[:fit], sizes[:fit]
            targets = [tools.axes_pt(axc_s, mx_s, _cv(r))[1] for r in acc_h]
            centers = spread_1d(targets, [s[1] for s in sizes], 2.0, cs_h - 2.0, gap=1.2)
            draw_ci(axc_s, [mx_s] * len(acc_h), [_cw(r, "held_lo") for r in acc_h], [_cw(r, "held_hi") for r in acc_h], color=c["accel"], lw=L["lw_ci"], cap=cap_s, alpha=0.85)
            lx = mx_s * cs_w + r_cpu + 7.0
            for r, blk, (bw, bh), cy, ty in zip(acc_h, blocks, sizes, centers, targets):
                axc_s.scatter([mx_s], [_cv(r)], s=L["marker"], marker="v" if _engine_id(r) in c_off else accel_marker(r), color=c["accel"], edgecolor=c["bg"], lw=0.9, zorder=4, clip_on=False)
                tools.register_marker(f"c_{_engine_id(r)}", axc_s, mx_s * cs_w, ty, r_cpu - 0.8)
                tools.text_at(axc_s, f"compstrip__{_engine_id(r)}", (lx, cy - bh / 2.0, lx + bw, cy + bh / 2.0), blk, halo=c["bg"])
                if abs(cy - ty) > 2.5:
                    axc_s.annotate("", xy=(mx_s, _cv(r)), xycoords="data", xytext=(lx - 1.5 - mx_s * cs_w, cy - ty), textcoords="offset points", arrowprops=dict(arrowstyle="-", color=c["faint"], lw=0.55, shrinkA=0.0, shrinkB=r_cpu), zorder=3.5, annotation_clip=False)
        _draw_gutter(axc_h, "held", "held_lo", "held_hi", "chuman__")
        cap_t = tools.fig_text_fit(
            x_m / W, (y_c1 + 0.07) / H,
            "Held-out sub-score · tile + UTMOS22 + WER, none trained by hvo6 (RT-13 / RT-34) · frontier and top-ranked 1-core CPU systems, best first",
            fs["small"] + 0.4, (W - L["right"] - x_m) * 72.0, min_fs=fs["small"] - 0.8, color=c["fg"], ha="left", va="bottom",
        )
        tools.register_label("heldout_caption", cap_t)

    # ---- legend, title, footer -----------------------------------------------------------------------
    ms = 6.5 if L is LAYOUTS["hero"] else 4.4
    entries: list[tuple[Any, str]] = []
    if xsr:
        entries.append((Line2D([], [], marker="*", ls="", ms=ms * 1.9, color=c["xsr"], mec=c["bg"], mew=0.6), f"XSR {xsr_version_label(xsr)} (1-core CPU)"))
    if variants:
        entries.append((Line2D([], [], marker="*", ls="", ms=ms * 1.5, mfc=c["bg"], mec=c["xsr"], mew=1.1), "XSR v6 control variant"))
    entries.append((Line2D([], [], marker="o", ls="", ms=ms, color=c["cpu"], mec=c["bg"], mew=0.6), f"Open-source TTS, 1-core CPU ({len(cpu)})"))
    if accel:
        hw_set = {hardware_class(r) for r in accel}
        marks = [m for m, hw in (("D", "gpu_cuda"), ("^", "gpu_metal")) if hw in hw_set] or ["D"]
        hs = tuple(Line2D([], [], marker=m, ls="", ms=ms * (0.92 if m == "D" else 1.0), color=c["accel"], mec=c["bg"], mew=0.6) for m in marks)
        entries.append((hs if len(hs) > 1 else hs[0], f"GPU / Metal (off 1-core CPU axis; {len(accel)} systems)"))
    if humans:
        entries.append((Line2D([], [], marker="s", ls="", ms=ms * 0.85, color=c["human"], mec=c["bg"], mew=0.6), f"Real human ({len(humans)} corpora)"))
    entries.append((Line2D([], [], ls="-", lw=L["lw_frontier"], color=c["frontier"], alpha=0.85), "1-core CPU Pareto frontier"))
    if any(r.get("ci95_lo") is not None and r.get("ci95_hi") is not None for r in plotted + humans):
        entries.append((Line2D([], [], marker="|", ls="", ms=ms * 1.5, mew=L["lw_ci"] + 0.2, color=c["sub"]), "95% bootstrap CI"))
    leg = tools.legend_fit(
        entries, (x_g / W - 0.004, (y_top + 0.05) / H), fs["legend"], full_w,
        frameon=False, labelcolor=c["sub"], handletextpad=0.35, columnspacing=1.1, borderaxespad=0.0, handlelength=1.3,
    )
    tools.register_label("legend", leg)
    n_oss = len(cpu) + len(accel)
    if L["title"]:
        who = f"XSR {xsr_version_label(xsr)}, " if xsr else ""
        title_t = tools.fig_text_fit(
            x_g / W, (H - 0.36) / H, f"Speech authenticity vs 1-core CPU speed: {who}{n_oss} open-source TTS systems, {len(humans)} human corpora",
            fs["title"], full_w, min_fs=fs["title"] * 0.72, fontweight="bold", color=c["fg"], ha="left", va="center",
        )
        wts = prov.get("weights")
        pillars = ""
        if wts:
            p1 = sum(wts.get(k, 0.0) for k in ("term_tile", "term_env_clock", "term_cyc_clock"))
            p3 = sum(wts.get(k, 0.0) for k in ("term_utmos", "term_wer"))
            pillars = f" ({len(wts)} terms: vocoder hygiene {p1:.0%} · speech physiology {1.0 - p1 - p3:.0%} · perceptual {p3:.0%})"
        sub_t = tools.fig_text_fit(
            x_g / W, (H - 0.66) / H, f"v6 Super-Loss /v3{pillars}; lower means closer to real human speech.",
            fs["subtitle"], full_w, min_fs=fs["subtitle"] * 0.8, color=c["sub"], ha="left", va="center",
        )
        tools.register_label("title", title_t)
        tools.register_label("subtitle", sub_t)
    notes: list[str] = []
    if xsr is None:
        notes.append("PREVIEW: no ranked xsr_v6_* row yet, so no XSR point is drawn")
    if mixed_hosts:
        notes.append("PREVIEW: 1-core speeds were measured on different CPUs and are not like-for-like (RT-51)")
    if off_ids:
        notes.append(f"{len(off_ids)} system(s) beyond the upper Tukey fence pinned at the axis edge ($\\blacktriangledown$, value in label)")
    if unplaced:
        notes.append(f"{len(unplaced)} label(s) omitted for space")
    if accel_more:
        notes.append(f"+{accel_more} GPU/Metal system(s) not shown")
    if roster["skipped_no_speed"]:
        notes.append(f"{len(roster['skipped_no_speed'])} CPU system(s) without a speed measurement not shown")
    if include_crossfit_sentinel:
        notes.append(f"Sentinel P(human): cross-fitted, out-of-sample rows only; LOCO AUC {sentinel_loco_auc:.3f} (weak instrument)")
    foot_fs = fs["footer"]
    foot = tools.wrap_parts(foot_known + notes, foot_fs, full_w)
    while len(foot) > n_foot and foot_fs > fs["footer"] * 0.8:
        foot_fs -= 0.2
        foot = tools.wrap_parts(foot_known + notes, foot_fs, full_w)
    foot_t = fig.text(x_g / W, 0.06 / H, "\n".join(foot), fontsize=foot_fs, color=c["faint"], ha="left", va="bottom", linespacing=1.35)
    tools.register_label("footer", foot_t)

    # ---- hard gates on the finished figure -----------------------------------------------------------
    drawn_rows = cpu + accel_drawn + humans + xsr_all
    assert_v6_only(drawn_rows, "hero")
    assert_cpu_axis_clean(cpu_axis, "hero main panel")
    assert_no_legacy_xsr_text(fig, "hero")
    if sentinel_drawn and not include_crossfit_sentinel:
        raise SystemExit("RT-40 VIOLATION: sentinel values drawn without --include-crossfit-sentinel")
    label_audit = tools.audit()
    if label_audit["label_overlaps"] or label_audit["label_marker_overlaps"]:
        raise SystemExit(f"hero: label layout produced overlaps: {label_audit['label_overlap_pairs']} {label_audit['label_marker_overlap_pairs']}")

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=c["bg"])
    plt.close(fig)

    audit: dict[str, Any] = {
        "figure": "hero", "theme": theme, "layout": layout or THEME_DEFAULT_LAYOUT[theme], "out": str(out_path),
        "figsize_in": list(figsize), "dpi": dpi,
        "drawn": {
            "cpu_axis": sorted(_engine_id(r) for r in cpu_axis),
            "accel_strip": [_engine_id(r) for r in accel_drawn],
            "human_gutter": [_engine_id(r) for r in humans],
            "xsr": [_engine_id(r) for r in xsr_all],
            "heldout_companion": companion_ids,
        },
        "frontier": [_engine_id(r) for r in front],
        "offscale": sorted(off_ids),
        "heldout_offscale": sorted(c_off) if have_heldout else [],
        "y_limits": [ymax, ymin],
        "dropped_legacy_xsr": roster["dropped_legacy_xsr"],
        "skipped_pending": roster["skipped_pending"],
        "skipped_no_speed": roster["skipped_no_speed"],
        "unplaced_labels": unplaced,
        "main_labels_placed": len(placed),
        "sentinel_plotted": bool(sentinel_drawn),
        "speed_host_label": speed_host_label(cpu_axis),
        "speed_host_models": speed_host_models(cpu_axis)[0], "mixed_speed_hosts": mixed_hosts,
        "provenance_footer": foot,
        **label_audit,
    }
    if audit_path is not None:
        Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
        Path(audit_path).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    audit["placements"] = placed
    return audit


def plot_hero(
    rows: list[dict[str, Any]],
    theme: str,
    out: str | Path,
    *,
    dpi: int = 300,
    csv_label: str = "benchmarks/v6/summary/leaderboard_v6_superloss.csv",
    allow_preview_fallback: bool = False,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Render the hero figure; returns the placed main-panel labels (see `render_hero` for the full audit)."""
    return render_hero(rows, theme, out, dpi=dpi, csv_label=csv_label, allow_preview_fallback=allow_preview_fallback, **kwargs)["placements"]


def attach_sentinel_attestations(rows: list[dict[str, Any]], prov: dict[str, Any]) -> None:
    """Copy `sentinel_out_of_sample` / protocol from the leaderboard JSON onto CSV rows (RT-40)."""
    for r in rows:
        pe = (prov.get("per_engine") or {}).get(_engine_id(r))
        if pe:
            r.setdefault("sentinel_out_of_sample", pe.get("sentinel_out_of_sample"))
            r.setdefault("sentinel_eval_protocol", pe.get("sentinel_eval_protocol"))


def read_sentinel_loco_auc(receipt_path: str | Path) -> float:
    """LOCO out-of-fold AUC of the common-band sentinel, shown beside any sentinel number (RT-40)."""
    def _walk(o: Any) -> float | None:
        if isinstance(o, dict):
            for k in ("loco_oof_auc_ensemble", "loco_oof_auc"):
                if _flt(o.get(k)) is not None:
                    return float(o[k])
            for v in o.values():
                got = _walk(v)
                if got is not None:
                    return got
        return None

    auc = _walk(json.loads(Path(receipt_path).read_text(encoding="utf-8")))
    if auc is None:
        raise SystemExit(f"RT-40: no LOCO AUC found in sentinel receipt {receipt_path}")
    return auc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="benchmarks/v6/summary/leaderboard_v6_superloss.csv")
    ap.add_argument("--leaderboard-json", default=None, help="Leaderboard JSON for the provenance footer (default: the CSV path with .json)")
    ap.add_argument("--png", default="docs/images/xsr_v6_hero_superloss_vs_speed.png", help="README hero (dark, 12 x 7.2 in @ 300 DPI); the path README.md embeds")
    ap.add_argument("--pdf", default="docs/paper/figures/v6_hero_superloss_speed.pdf", help="Paper Figure 1 (light, vector)")
    ap.add_argument("--audit-dir", default=None, help="Write <stem>.audit.json next to each output into this directory")
    ap.add_argument("--y-max", type=float, default=None, help="Fix the loss axis maximum (engines above it are pinned at the edge)")
    ap.add_argument("--no-offscale", action="store_true", help="Never pin outliers; stretch the loss axis to cover every engine")
    ap.add_argument(
        "--allow-preview-fallback", action="store_true",
        help="Pre-release dry run when no xsr_v6_* row exists yet: draws NO XSR point (default: fail closed, RT-7)",
    )
    ap.add_argument(
        "--allow-mixed-speed-hosts", action="store_true",
        help="Preview only: draw even though the CPU rows were measured on different CPU models (default: fail closed, RT-51)",
    )
    ap.add_argument(
        "--include-crossfit-sentinel", action="store_true",
        help="RT-40: annotate cross-fitted, out-of-sample sentinel P(human) in the held-out row. Only after red-team sign-off.",
    )
    ap.add_argument("--sentinel-receipt", default=None, help="Sentinel receipt JSON providing the LOCO AUC (required with --include-crossfit-sentinel)")
    args = ap.parse_args()

    rows = load_leaderboard_csv(args.csv)
    json_path = args.leaderboard_json or str(Path(args.csv).with_suffix(".json"))
    prov = load_provenance(json_path)
    auc = None
    if args.include_crossfit_sentinel:
        if not args.sentinel_receipt:
            raise SystemExit("RT-40: --include-crossfit-sentinel requires --sentinel-receipt")
        auc = read_sentinel_loco_auc(args.sentinel_receipt)
        attach_sentinel_attestations(rows, prov)
    common = dict(
        csv_label=args.csv, allow_preview_fallback=args.allow_preview_fallback, provenance=prov,
        include_crossfit_sentinel=args.include_crossfit_sentinel, sentinel_loco_auc=auc,
        y_max=args.y_max, offscale=not args.no_offscale, allow_mixed_speed_hosts=args.allow_mixed_speed_hosts,
    )
    for theme, out in (("dark", args.png), ("light", args.pdf)):
        audit_path = Path(args.audit_dir) / (Path(out).stem + f".{theme}.audit.json") if args.audit_dir else None
        a = render_hero(rows, theme, out, audit_path=audit_path, **common)
        print(f"[plot_v6_hero] {theme}: {a['main_labels_placed']} labels, {len(a['unplaced_labels'])} omitted, {a['label_overlaps']} overlaps -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
