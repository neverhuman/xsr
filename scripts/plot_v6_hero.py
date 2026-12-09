#!/usr/bin/env python3
"""XSR v6 hero plot: v6 Super-Loss (human authenticity + intelligibility) vs speed (x real-time).

Strictly data-driven from `benchmarks/v6/summary/leaderboard_v6_superloss.csv` (zero hardcoded
system counts, display-name maps, or static offset dictionaries).

Key properties:
  - Dynamically derives system counts (`n_oss`, `n_total`, `n_human`) from the compiled CSV.
  - Dynamically derives clean compact display labels from each row's `display_name` & `category`.
  - Uses deterministic multi-ring quadrant search + greedy box repulsion in point-space to guarantee
    ZERO label-label, label-marker, or label-frame collisions even at 40+ OSS systems.
  - Plots ONLY the latest XSR version (older XSR rows are never drawn).
  - Emits dark PNG (`12 x 7.2` in) for README and light vector PDF (`9 x 5.5` in) for the paper.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any

THEMES: dict[str, dict[str, str]] = {
    "dark": dict(
        bg="#0d1117",
        fg="#e6edf3",
        sub="#9da7b3",
        grid="#30363d",
        comp="#8b949e",
        comp_gpu="#d29922",
        band="#a371f7",
        xsr="#3fb950",
        lin="#58a6ff",
    ),
    "light": dict(
        bg="#ffffff",
        fg="#111827",
        sub="#4b5563",
        grid="#e5e7eb",
        comp="#6b7280",
        comp_gpu="#7c3aed",
        band="#006d77",
        xsr="#d9480f",
        lin="#256abf",
    ),
}


def load_leaderboard_csv(path: str | Path) -> list[dict[str, Any]]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))

    def _flt(r: dict[str, Any], k: str) -> float | None:
        v = r.get(k)
        if v in (None, ""):
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        except ValueError:
            return None

    for r in rows:
        r["x"] = _flt(r, "rtfx_med")
        r["y"] = _flt(r, "v6_super_loss")
        r["ci95_lo"] = _flt(r, "v6_super_loss_ci95_lo")
        r["ci95_hi"] = _flt(r, "v6_super_loss_ci95_hi")
        r["utmos"] = _flt(r, "utmos22_mean")
        r["wer"] = _flt(r, "wer_pct")
    return rows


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


def _xsr_version_tuple(row: dict[str, Any]) -> tuple[int, ...]:
    tail = str(row.get("engine_id", "")).split("_", 1)[-1]
    nums = [int(n) for n in re.findall(r"\d+", tail)[:3]]
    return tuple(nums) if nums else (0,)


def latest_xsr_rows(rows: list[dict[str, Any]], *, allow_preview_fallback: bool = False) -> list[dict[str, Any]]:
    """Return ONLY the latest XSR v6 row(s) (§7d / RT-7 strict v6-only).

    Fails closed when no `xsr_v6_*` row is present unless `allow_preview_fallback=True`
    is explicitly passed for pre-training dry runs. Older XSR rows (v3/v4/v5) are NEVER drawn.
    """
    ranked_xs = [
        r for r in rows
        if r.get("category") == "xsr"
        and r.get("x") is not None
        and r.get("y") is not None
        and r.get("rank_status", "ranked") == "ranked"
    ]
    v6_xs = [r for r in ranked_xs if str(r.get("engine_id", "")).startswith("xsr_v6_")]
    if v6_xs:
        top = max(_xsr_version_tuple(r) for r in v6_xs)
        return [r for r in v6_xs if _xsr_version_tuple(r) == top]
    if not allow_preview_fallback:
        raise SystemExit(
            "RT-7 / §7d FAIL-CLOSED: no ranked `xsr_v6_*` row found in leaderboard. "
            "Pass --allow-preview-fallback ONLY for pre-training dry runs."
        )
    if not ranked_xs:
        return []
    top = max(_xsr_version_tuple(r) for r in ranked_xs)
    return [r for r in ranked_xs if _xsr_version_tuple(r) == top]


def xsr_major_ver(row: dict[str, Any]) -> int:
    vt = _xsr_version_tuple(row)
    return vt[0] if vt else 0


def xsr_note(row: dict[str, Any], total_systems: int, n_humans: int) -> str:
    ver = xsr_major_ver(row)
    host = row.get("host_device") or "1 CPU core"
    n_utts = row.get("n_utts") or "?"
    if "preview" in str(row.get("engine_id", "")):
        return (
            f"XSR v{ver} point = preview checkpoint (n={n_utts}), "
            f"evaluated across {total_systems} total systems ({n_humans} real-human references)."
        )
    return (
        f"XSR v{ver} = Pure-Rust INT8 bundle (n={n_utts} prompts, {host}); "
        f"{total_systems}-system benchmark ({n_humans} real-human references)."
    )


# ---------------------------------------------------------------------------
# Deterministic Quadrant-Search + Greedy Repulsion Label Placement (Zero Overlap)
# ---------------------------------------------------------------------------

def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _box_in_bounds(b: tuple[float, float, float, float], bounds: tuple[float, float, float, float]) -> bool:
    return b[0] >= bounds[0] and b[1] >= bounds[1] and b[2] <= bounds[2] and b[3] <= bounds[3]


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1, o2 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    o3, o4 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _pareto_frontier_ids(comp: list[dict[str, Any]]) -> set[str]:
    """Identify speed (higher x) vs authenticity (lower y) Pareto-optimal OSS systems."""
    pts = sorted(comp, key=lambda r: (-float(r["x"]), float(r["y"])))
    best_y = float("inf")
    front: set[str] = set()
    for r in pts:
        y = float(r["y"])
        if y < best_y - 1e-9:
            front.add(str(r["engine_id"]))
            best_y = y
    return front


def compute_label_placements(
    comp_rows: list[dict[str, Any]],
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    ax_width_pt: float,
    ax_height_pt: float,
    fontsize: float,
    reserved_boxes: list[tuple[float, float, float, float]] | None = None,
    extra_markers: list[tuple[float, float, float]] | None = None,
    max_labels: int | None = None,
) -> list[dict[str, Any]]:
    """Deterministically place non-overlapping labels in axis point coordinates.

    `ylim` may be inverted (e.g. `(y_bottom=2.1, y_top=-0.06)`): `y_pt = 0` is bottom of axes,
    `y_pt = ax_height_pt` is top of axes.
    Returns a list of dicts: `{row, text, px, py, cx, cy, box, dx_pt, dy_pt, ha, needs_leader}`.
    Every returned box is guaranteed pairwise non-overlapping and strictly inside axis bounds.
    """
    if not comp_rows:
        return []

    lx0, lx1 = math.log10(xlim[0]), math.log10(xlim[1])
    y_bot, y_top = ylim[0], ylim[1]

    def _to_pt(x: float, y: float) -> tuple[float, float]:
        px = ((math.log10(max(x, 1e-9)) - lx0) / (lx1 - lx0)) * ax_width_pt
        py = ((y - y_bot) / (y_top - y_bot)) * ax_height_pt
        return px, py

    bounds = (4.0, 4.0, ax_width_pt - 4.0, ax_height_pt - 4.0)
    fixed_boxes: list[tuple[float, float, float, float]] = list(reserved_boxes or [])

    # Marker obstacle boxes for every OSS point + extra markers (e.g. XSR star)
    marker_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    pt_map: dict[str, tuple[float, float]] = {}
    for r in comp_rows:
        eid = str(r["engine_id"])
        px, py = _to_pt(float(r["x"]), float(r["y"]))
        pt_map[eid] = (px, py)
        mr = 5.5
        marker_boxes.append((eid, (px - mr, py - mr, px + mr, py + mr)))
    for idx, (ex, ey, er) in enumerate(extra_markers or []):
        epx, epy = _to_pt(ex, ey)
        marker_boxes.append((f"__extra_{idx}", (epx - er, epy - er, epx + er, epy + er)))

    # Saliency ordering: Pareto frontier -> extreme corners -> deterministic spacing
    pareto = _pareto_frontier_ids(comp_rows)
    xs = [float(r["x"]) for r in comp_rows]
    ys = [float(r["y"]) for r in comp_rows]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    def _saliency(r: dict[str, Any]) -> tuple[int, float, str]:
        eid = str(r["engine_id"])
        x, y = float(r["x"]), float(r["y"])
        is_ext = (x == x_min) or (x == x_max) or (y == y_min) or (y == y_max)
        tier = 0 if eid in pareto else (1 if is_ext else (2 if r.get("category") == "oss_gpu" else 3))
        # Prefer well-separated points inside same tier
        px, py = pt_map[eid]
        nn = min(
            (math.hypot(px - opx, py - opy) for oeid, (opx, opy) in pt_map.items() if oeid != eid),
            default=100.0,
        )
        return (tier, -nn, eid)

    ordered = sorted(comp_rows, key=_saliency)

    # 16-direction multi-ring quadrant search candidates (angle_deg, preference_penalty)
    angles_deg = [
        (0.0, 0.0), (180.0, 0.5), (25.0, 1.0), (-25.0, 1.0),
        (155.0, 1.2), (-155.0, 1.2), (55.0, 2.0), (-55.0, 2.0),
        (125.0, 2.2), (-125.0, 2.2), (90.0, 3.0), (-90.0, 3.0),
        (40.0, 2.5), (-40.0, 2.5), (140.0, 2.5), (-140.0, 2.5),
    ]
    radii = (10.0, 15.0, 22.0, 31.0, 42.0, 56.0, 72.0)

    placed: list[dict[str, Any]] = []
    placed_boxes: list[tuple[float, float, float, float]] = []
    placed_leaders: list[tuple[tuple[float, float], tuple[float, float]]] = []

    char_w = fontsize * 0.58
    box_h = fontsize * 1.32 + 3.0
    pad_box = 2.4

    for r in ordered:
        if max_labels is not None and len(placed) >= max_labels:
            break
        eid = str(r["engine_id"])
        text = derive_short_label(r)
        px, py = pt_map[eid]
        box_w = max(24.0, len(text) * char_w + 6.0)

        best_cand: dict[str, Any] | None = None
        best_cost = float("inf")

        for rad in radii:
            for deg, ang_pen in angles_deg:
                th = math.radians(deg)
                ux, uy = math.cos(th), math.sin(th)
                # Anchor box edge cleanly away from the point
                if abs(ux) >= 0.35:
                    if ux > 0:
                        ha = "left"
                        bx0 = px + rad * ux
                        bx1 = bx0 + box_w
                        ax_anchor = bx0
                    else:
                        ha = "right"
                        bx1 = px + rad * ux
                        bx0 = bx1 - box_w
                        ax_anchor = bx1
                    cy = py + rad * uy
                    by0, by1 = cy - 0.5 * box_h, cy + 0.5 * box_h
                else:
                    ha = "center"
                    cx_c = px + rad * ux
                    bx0, bx1 = cx_c - 0.5 * box_w, cx_c + 0.5 * box_w
                    if uy >= 0:
                        by0 = py + rad * uy
                        by1 = by0 + box_h
                    else:
                        by1 = py + rad * uy
                        by0 = by1 - box_h
                    ax_anchor = cx_c
                    cy = 0.5 * (by0 + by1)

                box = (bx0, by0, bx1, by1)
                if not _box_in_bounds(box, bounds):
                    continue
                if any(_boxes_overlap(box, fb, pad=1.5) for fb in fixed_boxes):
                    continue
                if any(_boxes_overlap(box, pb, pad=pad_box) for pb in placed_boxes):
                    continue
                if any(_boxes_overlap(box, mb, pad=1.5) for _, mb in marker_boxes):
                    continue

                anchor_pt = (ax_anchor, cy)
                cross_pen = 0.0
                for lp1, lp2 in placed_leaders:
                    if _segments_intersect((px, py), anchor_pt, lp1, lp2):
                        cross_pen += 35.0
                cost = rad + ang_pen * 3.5 + cross_pen
                if cost < best_cost:
                    best_cost = cost
                    best_cand = {
                        "row": r,
                        "engine_id": eid,
                        "text": text,
                        "px": px,
                        "py": py,
                        "cx": 0.5 * (bx0 + bx1),
                        "cy": cy,
                        "anchor_x": ax_anchor,
                        "anchor_y": cy,
                        "box": box,
                        "dx_pt": ax_anchor - px,
                        "dy_pt": cy - py,
                        "ha": ha,
                        "dist_pt": math.hypot(ax_anchor - px, cy - py),
                    }
            if best_cand is not None and best_cost < 26.0:
                break

        if best_cand is not None:
            placed.append(best_cand)
            placed_boxes.append(best_cand["box"])
            placed_leaders.append(((px, py), (best_cand["anchor_x"], best_cand["anchor_y"])))

    # Deterministic greedy repulsion refinement pass (nudges nearby boxes apart while preserving zero collisions)
    for _ in range(10):
        moved = False
        for i, item in enumerate(placed):
            bx0, by0, bx1, by1 = item["box"]
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            fx, fy = 0.0, 0.0
            for j, other in enumerate(placed):
                if i == j:
                    continue
                obx0, oby0, obx1, oby1 = other["box"]
                ocx, ocy = 0.5 * (obx0 + obx1), 0.5 * (oby0 + oby1)
                gap_x = max(0.0, max(bx0 - obx1, obx0 - bx1))
                gap_y = max(0.0, max(by0 - oby1, oby0 - by1))
                gap = math.hypot(gap_x, gap_y)
                if gap < 6.0:
                    dx = cx - ocx
                    dy = cy - ocy
                    dn = math.hypot(dx, dy) + 1e-6
                    push = (6.0 - gap) * 0.18
                    fx += push * (dx / dn)
                    fy += push * (dy / dn)
            # Mild spring pull toward own data point
            fx += (item["px"] - cx) * 0.015
            fy += (item["py"] - cy) * 0.015
            step_n = math.hypot(fx, fy)
            if step_n < 0.25:
                continue
            scale = min(1.0, 2.5 / step_n)
            nx, ny = fx * scale, fy * scale
            cand_box = (bx0 + nx, by0 + ny, bx1 + nx, by1 + ny)
            if not _box_in_bounds(cand_box, bounds):
                continue
            if any(_boxes_overlap(cand_box, fb, pad=1.5) for fb in fixed_boxes):
                continue
            if any(_boxes_overlap(cand_box, placed[j]["box"], pad=pad_box) for j in range(len(placed)) if j != i):
                continue
            if any(_boxes_overlap(cand_box, mb, pad=1.5) for _, mb in marker_boxes):
                continue
            item["box"] = cand_box
            item["cx"] = 0.5 * (cand_box[0] + cand_box[2])
            item["cy"] = 0.5 * (cand_box[1] + cand_box[3])
            item["anchor_x"] = cand_box[0] if item["ha"] == "left" else (cand_box[2] if item["ha"] == "right" else item["cx"])
            item["anchor_y"] = item["cy"]
            item["dx_pt"] = item["anchor_x"] - item["px"]
            item["dy_pt"] = item["anchor_y"] - item["py"]
            item["dist_pt"] = math.hypot(item["dx_pt"], item["dy_pt"])
            moved = True
        if not moved:
            break

    for item in placed:
        item["needs_leader"] = item["dist_pt"] > 15.0
    return placed


def plot_hero(
    rows: list[dict[str, Any]],
    theme: str,
    out: str | Path,
    *,
    dpi: int = 300,
    csv_label: str = "benchmarks/v6/summary/leaderboard_v6_superloss.csv",
    allow_preview_fallback: bool = False,
) -> list[dict[str, Any]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    c = THEMES[theme]
    is_dark = theme == "dark"
    figsize = (12.0, 7.2) if is_dark else (9.0, 5.5)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12.5 if is_dark else 11.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    # RT-1: Plot ONLY ranked waveform-measured rows (unranked pending_rescore rows are never plotted)
    ranked_rows = [r for r in rows if r.get("y") is not None and r.get("rank_status", "ranked") == "ranked"]
    humans = [r for r in ranked_rows if r.get("category") == "real_human"]
    # RT-38: Strictly separate 1-core CPU competitors from GPU/Metal rows (GPU rows NEVER share the 1-core CPU X-axis!)
    comp_cpu = [r for r in ranked_rows if r.get("category") == "oss_cpu" and r.get("x") is not None]
    comp_gpu = [r for r in ranked_rows if r.get("category") == "oss_gpu"]
    xsr_list = latest_xsr_rows(ranked_rows, allow_preview_fallback=allow_preview_fallback)
    if len(xsr_list) != 1:
        raise SystemExit(f"expected exactly one latest-XSR row, got {[r['engine_id'] for r in xsr_list]}")
    latest_xsr = xsr_list[0]

    if comp_gpu:
        fig, (ax, ax_gpu) = plt.subplots(
            1, 2, sharey=True,
            gridspec_kw={"width_ratios": [10.0, 2.3], "wspace": 0.05},
            figsize=figsize, facecolor=c["bg"],
        )
    else:
        fig, ax = plt.subplots(figsize=figsize, facecolor=c["bg"])
        ax_gpu = None
    ax.set_facecolor(c["bg"])
    for sp in ax.spines.values():
        sp.set_color(c["grid"])
    ax.tick_params(colors=c["fg"], labelsize=12.5 if is_dark else 11.0)
    ax.grid(True, which="major", color=c["grid"], lw=0.8, alpha=0.7)

    # Dynamic axis limits derived strictly from 1-core CPU systems (plus Y range covering all systems)
    all_x = [float(r["x"]) for r in comp_cpu] + [float(latest_xsr["x"])]
    all_y = (
        [float(r["y"]) for r in comp_cpu]
        + [float(r["y"]) for r in comp_gpu]
        + [float(latest_xsr["y"])]
        + [float(r["y"]) for r in humans]
    )
    xmin = min(3e-3, 10.0 ** math.floor(math.log10(min(all_x)) - 0.35))
    xmax = max(4500.0, 10.0 ** math.ceil(math.log10(max(all_x)) + 1.05))
    ymax = max(1.65, math.ceil((max(all_y) + 0.14) * 10.0) / 10.0)
    ymin = -0.06
    xlim = (xmin, xmax)
    ylim = (ymax, ymin)  # inverted: lower Super-Loss = higher on chart

    # Real-human reference band
    hmin = min(float(r["y"]) for r in humans) if humans else 0.02
    hmax = max(float(r["y"]) for r in humans) if humans else 0.08
    ax.axhspan(ymin, hmax, color=c["band"], alpha=0.16, lw=0, zorder=1)
    ax.axhline(hmax, color=c["band"], lw=0.9, ls=":", alpha=0.7, zorder=2)
    ax.text(
        xmin * 1.25,
        hmax * 0.45,
        f"Real humans ({len(humans)} corpora: {hmin:.3f}–{hmax:.3f})",
        color=c["band"],
        fontsize=11.5 if is_dark else 10.0,
        fontweight="bold",
        va="center",
        zorder=4,
    )

    def _plot_ci_bars(target_ax: Any, pts: list[dict[str, Any]], xs_override: list[float] | None, color: str, alpha: float = 0.55, lw: float = 1.1, capsize: float = 2.5, zorder: float = 2.8) -> None:
        xs_c: list[float] = []
        ys_c: list[float] = []
        y_lo: list[float] = []
        y_hi: list[float] = []
        for idx, p in enumerate(pts):
            if p.get("ci95_lo") is None or p.get("ci95_hi") is None:
                continue
            xs_c.append(xs_override[idx] if xs_override is not None else float(p["x"]))
            ys_c.append(float(p["y"]))
            y_lo.append(max(0.0, float(p["y"]) - float(p["ci95_lo"])))
            y_hi.append(max(0.0, float(p["ci95_hi"]) - float(p["y"])))
        if not xs_c:
            return
        target_ax.errorbar(
            xs_c, ys_c, yerr=[y_lo, y_hi],
            fmt="none", ecolor=color, elinewidth=lw, capsize=capsize, alpha=alpha, zorder=zorder,
        )

    # 1-core CPU competitors ONLY on main X-axis
    if comp_cpu:
        _plot_ci_bars(ax, comp_cpu, None, c["comp"], alpha=0.50, lw=1.0, capsize=2.2, zorder=2.8)
        ax.scatter(
            [r["x"] for r in comp_cpu],
            [r["y"] for r in comp_cpu],
            s=66 if is_dark else 52,
            color=c["comp"],
            alpha=0.78,
            edgecolor=c["bg"],
            lw=0.8,
            zorder=3,
            label=f"Open-source 1-core CPU TTS ({len(comp_cpu)} systems)",
        )

    # RT-38 / G-4: GPU / Metal systems strictly OFF the 1-core CPU X-axis in detached reference panel
    if comp_gpu and ax_gpu is not None:
        ax_gpu.set_facecolor(c["bg"])
        for sp in ax_gpu.spines.values():
            sp.set_color(c["grid"])
        ax_gpu.grid(True, axis="y", color=c["grid"], lw=0.8, alpha=0.7)
        ax_gpu.axhspan(ymin, hmax, color=c["band"], alpha=0.16, lw=0, zorder=1)
        ax_gpu.axhline(hmax, color=c["band"], lw=0.9, ls=":", alpha=0.7, zorder=2)
        gpu_sorted = sorted(comp_gpu, key=lambda r: (float(r["y"]), str(r["engine_id"])))
        gpu_xs = [0.22 for _ in gpu_sorted]
        _plot_ci_bars(ax_gpu, gpu_sorted, gpu_xs, c["comp_gpu"], alpha=0.65, lw=1.1, capsize=2.4, zorder=3.2)
        ax_gpu.scatter(
            gpu_xs,
            [float(r["y"]) for r in gpu_sorted],
            s=80 if is_dark else 62,
            marker="D",
            color=c["comp_gpu"],
            alpha=0.92,
            edgecolor=c["fg"],
            lw=0.9,
            zorder=4,
        )
        # Deterministic vertical de-overlap in the detached GPU reference strip
        min_dy = max(0.085, (ymax - ymin) * 0.058)
        placed_ys: list[float] = []
        for r in gpu_sorted:
            yv = float(r["y"])
            ty = yv
            for py_prev in placed_ys:
                if abs(ty - py_prev) < min_dy:
                    ty = py_prev + min_dy
            ty = min(ymax - 0.05, max(hmax + 0.05, ty))
            placed_ys.append(ty)
            lbl = derive_short_label(r, max_len=15).replace(" (GPU)", "")
            spd = f" ({float(r['x']):.0f}×)" if r.get("x") is not None else ""
            ax_gpu.annotate(
                f"{lbl}{spd}",
                (0.22, yv),
                xytext=(0.35, ty),
                textcoords="data",
                fontsize=8.2 if is_dark else 7.2,
                color=c["comp_gpu"],
                ha="left",
                va="center",
                zorder=5,
                arrowprops=dict(arrowstyle="-", color=c["comp_gpu"], lw=0.6, alpha=0.55) if abs(ty - yv) > 0.02 else None,
            )
        ax_gpu.set_xlim(0.0, 1.85)
        ax_gpu.set_xticks([])
        ax_gpu.tick_params(axis="y", left=False, labelleft=False)
        ax_gpu.set_xlabel(f"GPU / Metal\n(off 1-core CPU axis; {len(comp_gpu)})", color=c["comp_gpu"], fontsize=9.5 if is_dark else 8.2, fontweight="bold")
        # Dummy legend proxy on main axis so legend explains the detached GPU panel
        ax.scatter([], [], s=76 if is_dark else 60, marker="D", color=c["comp_gpu"], edgecolor=c["fg"], lw=0.9, label=f"GPU / Metal (off 1-core CPU axis; {len(comp_gpu)} systems)")

    # Latest XSR star
    ver = xsr_major_ver(latest_xsr)
    star_s = 820 if is_dark else 620
    _plot_ci_bars(ax, [latest_xsr], None, c["xsr"], alpha=0.85, lw=1.6, capsize=3.5, zorder=5.5)
    ax.scatter(
        [latest_xsr["x"]],
        [latest_xsr["y"]],
        s=star_s,
        marker="*",
        color=c["xsr"],
        edgecolor=c["fg"],
        lw=1.3,
        zorder=6,
        label=f"XSR v{ver}{' (preview)' if 'preview' in latest_xsr['engine_id'] else ''} (1-core Pure-Rust INT8)",
    )

    # Configure axes before computing exact point-space geometry
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ticks = [t for t in (0.01, 0.1, 1, 10, 100, 1000) if xlim[0] <= t <= xlim[1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.axvline(1.0, color=c["sub"], lw=1.0, ls="--", alpha=0.6, zorder=2)
    rt_label_y = ymax * 0.72
    ax.text(1.12, rt_label_y, "← slower than\n    real-time", color=c["sub"], fontsize=10.0 if is_dark else 8.8, ha="left", va="center")
    ax.set_ylim(*ylim)
    ax.set_xlabel("Speed: × real-time (1-core CPU, log scale) — higher is faster →", color=c["fg"], fontsize=13.5 if is_dark else 11.5)
    ax.set_ylabel("v6 Super-Loss  (lower = more human + intelligible) ↑", color=c["fg"], fontsize=13.5 if is_dark else 11.5)

    n_oss_all = len(comp_cpu) + len(comp_gpu)
    if is_dark:
        fig.suptitle(
            f"XSR v{ver}: highest authenticity & intelligibility above 10× real-time",
            color=c["fg"],
            fontsize=18.5,
            fontweight="bold",
            x=0.06,
            ha="left",
            y=0.985,
        )
        ax.set_title(
            f"v6 Super-Loss (sample-rate-fair physiological authenticity + WER) vs 1-core CPU speed · {n_oss_all} OSS + {len(humans)} human + XSR v{ver}",
            color=c["sub"],
            fontsize=11.5,
            loc="left",
            pad=10,
        )

    ax.legend(
        loc="lower left",
        frameon=True,
        fontsize=10.5 if is_dark else 9.0,
        facecolor=c["bg"],
        edgecolor=c["grid"],
        labelcolor=c["fg"],
        markerscale=0.72,
    )
    if is_dark:
        fig.text(
            0.06,
            0.012,
            xsr_note(latest_xsr, total_systems=len(rows), n_humans=len(humans))
            + "\nCPU systems: 1 core (Apple M3 Ultra / M4 Max, Threadripper PRO 3995WX Zen 2); GPU systems shown off-axis. Source: "
            + csv_label,
            color=c["sub"],
            fontsize=9.2,
            ha="left",
            va="bottom",
        )

    fig.tight_layout(rect=(0, 0.075, 1, 0.965) if is_dark else (0, 0, 1, 1))

    # Measure exact rendered axes width/height in points for zero-overlap placement
    ax_pos = ax.get_position()
    ax_w_pt = ax_pos.width * figsize[0] * 72.0
    ax_h_pt = ax_pos.height * figsize[1] * 72.0

    lx0, lx1 = math.log10(xlim[0]), math.log10(xlim[1])
    y_bot, y_top = ylim[0], ylim[1]

    def _to_pt(xv: float, yv: float) -> tuple[float, float]:
        return (
            ((math.log10(max(xv, 1e-9)) - lx0) / (lx1 - lx0)) * ax_w_pt,
            ((yv - y_bot) / (y_top - y_bot)) * ax_h_pt,
        )

    # Place XSR callout box to the right (or left if near right edge) using exact text width
    xsr_px, xsr_py = _to_pt(float(latest_xsr["x"]), float(latest_xsr["y"]))
    xsr_fs = 13.0 if is_dark else 11.0
    xsr_lines = [
        f"XSR v{ver}",
        f"{float(latest_xsr['x']):.1f}× real-time",
        f"v6 Loss {float(latest_xsr['y']):.3f}",
    ]
    if latest_xsr.get("wer") is not None:
        xsr_lines.append(f"WER {float(latest_xsr['wer']):.1f}%")
    xsr_txt = "\n".join(xsr_lines)
    callout_w = max(len(ln) for ln in xsr_lines) * xsr_fs * 0.68 + 14.0
    callout_h = len(xsr_lines) * xsr_fs * 1.38 + 10.0
    if xsr_px + 24.0 + callout_w <= ax_w_pt - 8.0:
        xsr_dx, xsr_ha = 22.0 if is_dark else 18.0, "left"
        xsr_box = (xsr_px + xsr_dx, xsr_py - callout_h / 2, xsr_px + xsr_dx + callout_w, xsr_py + callout_h / 2)
    else:
        xsr_dx, xsr_ha = -(22.0 if is_dark else 18.0), "right"
        xsr_box = (xsr_px + xsr_dx - callout_w, xsr_py - callout_h / 2, xsr_px + xsr_dx, xsr_py + callout_h / 2)

    ax.annotate(
        xsr_txt,
        (latest_xsr["x"], latest_xsr["y"]),
        xytext=(xsr_dx, 0.0),
        textcoords="offset points",
        ha=xsr_ha,
        va="center",
        fontsize=xsr_fs,
        fontweight="bold",
        color=c["xsr"],
        zorder=7,
        arrowprops=dict(arrowstyle="-", color=c["xsr"], lw=1.5),
    )

    # Reserved regions: human band at top, legend at lower-left, 1x line note, XSR callout
    _, hband_y_pt = _to_pt(xmin, hmax)
    rt_px, rt_py = _to_pt(1.0, rt_label_y)
    reserved: list[tuple[float, float, float, float]] = [
        (0.0, hband_y_pt - 4.0, ax_w_pt, ax_h_pt),  # Human ceiling band
        (0.0, 0.0, 235.0 if is_dark else 195.0, 74.0 if is_dark else 62.0),  # Legend lower-left
        (rt_px - 2.0, rt_py - 18.0, rt_px + 92.0, rt_py + 18.0),  # 1x RT label
        xsr_box,
    ]

    lbl_fs = 9.5 if is_dark else 8.2
    placements = compute_label_placements(
        comp_cpu,
        xlim=xlim,
        ylim=ylim,
        ax_width_pt=ax_w_pt,
        ax_height_pt=ax_h_pt,
        fontsize=lbl_fs,
        reserved_boxes=reserved,
        extra_markers=[(float(latest_xsr["x"]), float(latest_xsr["y"]), 15.0)],
    )

    for item in placements:
        r = item["row"]
        arrow = dict(arrowstyle="-", color=c["sub"], lw=0.65, alpha=0.55) if item["needs_leader"] else None
        ax.annotate(
            item["text"],
            (r["x"], r["y"]),
            xytext=(item["dx_pt"], item["dy_pt"]),
            textcoords="offset points",
            fontsize=lbl_fs,
            color=c["sub"],
            ha=item["ha"],
            va="center",
            zorder=5,
            arrowprops=arrow,
        )

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=c["bg"])
    plt.close(fig)
    return placements


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="benchmarks/v6/summary/leaderboard_v6_superloss.csv")
    ap.add_argument("--png", default="docs/plots/v6/v6_hero_superloss_speed.png")
    ap.add_argument("--pdf", default="docs/paper/figures/v6_hero_superloss_speed.pdf")
    ap.add_argument(
        "--allow-preview-fallback",
        action="store_true",
        help="Allow pre-training dry runs when no xsr_v6_* row exists yet (default: strict RT-7 v6-only)",
    )
    args = ap.parse_args()
    rows = load_leaderboard_csv(args.csv)
    p_dark = plot_hero(rows, "dark", args.png, csv_label=args.csv, allow_preview_fallback=args.allow_preview_fallback)
    p_light = plot_hero(rows, "light", args.pdf, csv_label=args.csv, allow_preview_fallback=args.allow_preview_fallback)
    print(f"[plot_v6_hero] Placed {len(p_dark)} dark labels -> {args.png}")
    print(f"[plot_v6_hero] Placed {len(p_light)} light labels -> {args.pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
