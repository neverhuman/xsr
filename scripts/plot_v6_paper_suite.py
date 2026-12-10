#!/usr/bin/env python3
"""XSR v6 paper figure suite: Figures 1-4 as vector PDFs plus 300 DPI PNG previews.

  v6_hero_superloss_speed           Figure 1: v6 Super-Loss (`/v3`) vs 1-core CPU speed, with the held-out
                                    companion row (rendered by `plot_v6_hero.py`, same file name as its own CLI)
  fig2_v6_physiology_breakdown      where each system loses: the 11 `/v3` terms in their three pillars
  fig3_v6_energy_economics          energy per audio-second and self-hosted cost vs v6 Super-Loss
  fig4_v6_ablation_and_sentinel     Track A (v5 frozen graph + hvo6) vs Track B (NSF_VOCOS_48K_V6 + hvo6):
                                    2 ms envelope W1, 12 kHz air ridge and the sentinel transfer ratio,
                                    parsed from the trainers' own logs and receipts

Figures 1-3 read `benchmarks/v6/summary/leaderboard_v6_superloss.json`. Figure 4 reads training run
directories (`train.log` or a pipeline log, `sentinel_receipt.json`, `run_config.json`).

Invariants (shared with the hero, asserted in code and in `python/xsr/tests/test_plot_v6_suite.py`):
  - RT-7: only `xsr_v6_*` rows are drawn; `v3`/`v4`/`v5` rows are filtered and the finished figures are
    scanned for legacy XSR version strings. Figure 4 names its control by graph ("v5 frozen graph"),
    never as an XSR release.
  - RT-1: only ranked, waveform-measured rows are drawn.
  - RT-51: Figure 1 refuses a 1-core CPU speed axis whose rows record more than one `speed_host_cpu_model`.
  - RT-6: rows with null economics (RTFx < 0.1) are left out of Figure 3 and listed in a note.
  - RT-21: every energy / cost value is marked measured or modelled; modelled values are never drawn
    with the measured marker.
  - RT-45: sentinel receipts that do not attest the F2 leak fix are captioned as such on Figure 4.

Measured energy: the leaderboard schema carries modelled economics only. Until measured receipts from
`crates/xsr-bench` are merged into it, Figure 3 looks for a measured value under the provisional keys in
`MEASURED_ENERGY_KEYS` and otherwise plots the modelled value, drawn hollow and labelled as modelled.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_v6_hero as hero  # noqa: E402

# PDF file stems in `docs/paper/figures/`. Figure 1 keeps the name `plot_v6_hero.py` and `generate_v6_plots.py`
# write, so the paper has one Figure 1 file whichever script produced it.
FIG_STEMS = {
    "fig1": "v6_hero_superloss_speed",
    "fig2": "fig2_v6_physiology_breakdown",
    "fig3": "fig3_v6_energy_economics",
    "fig4": "fig4_v6_ablation_and_sentinel",
}
# Figure 1's light PNG preview needs its own stem: `docs/plots/v6/v6_hero_superloss_speed.png` is the dark
# hero that `generate_v6_plots.py` writes.
FIG1_PREVIEW_STEM = "fig1_v6_hero_superloss_speed"

# Structure of the `/v3` composite. Weights always come from the leaderboard JSON; this only groups them.
PILLARS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Vocoder hygiene", ("term_tile", "term_env_clock", "term_cyc_clock")),
    ("Speech-authenticity physiology", (
        "term_glottal_micro", "term_onset_sharp", "term_pct_bandpass", "term_psht", "term_midband_sharp", "term_frication_air_mod",
    )),
    ("Perceptual", ("term_utmos", "term_wer")),
)
TERM_LABELS = {
    "term_tile": "8-PC\ntile", "term_env_clock": "env\nclock", "term_cyc_clock": "cyclic\nclock",
    "term_glottal_micro": "glottal\nmicro", "term_onset_sharp": "onset\nsharp", "term_pct_bandpass": "PCT\nband-pass",
    "term_psht": "PSHT\n2–4 kHz", "term_midband_sharp": "mid-band\nsharp", "term_frication_air_mod": "frication\nair mod",
    "term_utmos": "UTMOS22", "term_wer": "WER",
}
# Sequential one-hue ramp (light -> dark = more loss), per surface.
SEQ_RAMP = {
    "light": ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    "dark": ["#0d1117", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"],
}
# Provisional locations of a measured energy value (J per audio-second), first hit wins.
MEASURED_ENERGY_KEYS: tuple[tuple[str, ...], ...] = (
    ("economics", "measured_joules_per_audio_s"),  # the name scripts/certify_v6_release.py reads from a gate receipt
    ("performance", "energy", "net_j_per_audio_s"),
    ("performance", "energy", "j_per_audio_s"),
    ("economics", "measured_j_per_audio_s"),
    ("measured_energy", "j_per_audio_s"),
)

PAPER_FS = dict(base=7.0, label=6.0, small=5.6, tiny=5.0, panel=8.0, footer=5.2)


# ---------------------------------------------------------------------------
# Leaderboard access
# ---------------------------------------------------------------------------

def load_leaderboard(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def suite_roster(lb: dict[str, Any], *, allow_preview_fallback: bool = False) -> dict[str, Any]:
    """RT-1 / RT-7 filtered roster for Figures 1-3 (same gate as the hero)."""
    rows = hero.rows_from_entries(lb.get("entries") or [])
    return {"rows": rows, **hero.build_roster(rows, allow_preview_fallback=allow_preview_fallback)}


def formula_weights(lb: dict[str, Any]) -> dict[str, float]:
    wts = lb.get("formula_weights") or (lb.get("formula_spec") or {}).get("weights")
    if not wts:
        raise SystemExit("fig2: leaderboard JSON carries no `formula_weights`")
    known = {t for _, ts in PILLARS for t in ts}
    if set(wts) != known:
        raise SystemExit(f"fig2: formula terms changed; update PILLARS. unknown={sorted(set(wts) - known)} missing={sorted(known - set(wts))}")
    return {k: float(v) for k, v in wts.items()}


def _dig(d: Any, path: Sequence[str]) -> Any:
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def energy_of(entry: dict[str, Any]) -> tuple[float | None, str]:
    """`(J per audio-second, "measured" | "modelled" | "none")` for one leaderboard entry (RT-21)."""
    for path in MEASURED_ENERGY_KEYS:
        v = hero._flt(_dig(entry, path))
        if v is not None and v > 0.0:
            return v, "measured"
    mj = hero._flt(_dig(entry, ("economics", "energy_mj_per_audio_sec")))
    if mj is not None and mj > 0.0:
        return mj / 1000.0, "modelled"
    return None, "none"


def cost_of(entry: dict[str, Any]) -> float | None:
    v = hero._flt(_dig(entry, ("economics", "cost_usd_per_1m_chars")))
    return v if v is not None and v > 0.0 else None


# ---------------------------------------------------------------------------
# Shared drawing helpers
# ---------------------------------------------------------------------------

def _class_style(row: dict[str, Any], c: dict[str, str]) -> tuple[str, str]:
    """(marker, colour) by hardware / category, identical to the hero."""
    if row.get("category") == "real_human":
        return hero.MARKERS["human"], c["human"]
    if hero.is_xsr_row(row):
        return hero.MARKERS["xsr"], c["xsr"]
    if hero.is_accelerator(row):
        return hero.accel_marker(row), c["accel"]
    return hero.MARKERS["cpu"], c["cpu"]


def _row_name(row: dict[str, Any], primary: dict[str, Any] | None, max_len: int = 22) -> str:
    if row.get("category") == "real_human":
        return "Human · " + hero.human_short_label(row)
    if hero.is_xsr_row(row):
        if row is primary:
            return f"XSR {hero.xsr_version_label(row)}"
        return "XSR v6 Track A (v5 graph + hvo6)" if hero.is_track_a(row) else hero.derive_short_label(row, max_len)
    if hero.is_accelerator(row):
        return f"{hero.accel_short_label(row, 15)} · {hero.short_device(row)}"
    return hero.derive_short_label(row, max_len)


def _panel_tag(fig: Any, ax: Any, tag: str, title: str, c: dict[str, str], fs: dict[str, float], lift_in: float = 0.045) -> None:
    """Panel letter and descriptive title, `lift_in` inches above the axes."""
    bb = ax.get_position()
    y = bb.y1 + lift_in / fig.get_figheight()
    fig.text(bb.x0, y, tag, fontsize=fs["panel"], fontweight="bold", color=c["fg"], ha="left", va="bottom")
    fig.text(bb.x0 + 0.022, y + 0.001, title, fontsize=fs["base"], color=c["fg"], ha="left", va="bottom")


def _footer(fig: Any, text: str, c: dict[str, str], fs: dict[str, float], tools: Any | None = None) -> Any:
    """Provenance footer, wrapped at its " · " separators to the figure width."""
    if tools is not None:
        max_w = fig.get_figwidth() * 72.0 * (1.0 - 2 * 0.012)
        text = "\n".join(line for para in text.split("\n") for line in tools.wrap_parts(para.split(" · "), fs["footer"], max_w))
    t = fig.text(0.012, 0.012, text, fontsize=fs["footer"], color=c["faint"], ha="left", va="bottom", linespacing=1.35)
    if tools is not None:
        tools.register_label("footer", t)
    return t


def _stamp(fig: Any, c: dict[str, str], fs: dict[str, float], tools: Any | None = None) -> None:
    t = hero.stamp_synthetic(fig, c, fs["small"])
    if tools is not None:
        tools.register_label("synthetic_stamp", t)


def _ink_on(rgb: Sequence[float], c: dict[str, str]) -> str:
    """Whichever of the two text inks has the higher WCAG contrast on a filled cell."""
    from matplotlib.colors import to_rgb

    def _lum(v3: Sequence[float]) -> float:
        lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in v3[:3]]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def _ratio(a: float, b: float) -> float:
        return (max(a, b) + 0.05) / (min(a, b) + 0.05)

    cell = _lum(rgb)
    return max((c["fg"], c["bg"]), key=lambda ink: _ratio(cell, _lum(to_rgb(ink))))


def _finish(fig: Any, plt: Any, c: dict[str, str], out: Path, png: Path | None, dpi: int, where: str, tools: Any | None, audit: dict[str, Any], audit_path: Path | None) -> dict[str, Any]:
    hero.assert_no_legacy_xsr_text(fig, where)
    if tools is not None:
        la = tools.audit()
        if la["label_overlaps"] or la["label_marker_overlaps"]:
            raise SystemExit(f"{where}: label layout produced overlaps: {la['label_overlap_pairs']} {la['label_marker_overlap_pairs']}")
        audit.update(la)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=c["bg"])
    audit["out"] = str(out)
    if png is not None:
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=dpi, facecolor=c["bg"])
        audit["png"] = str(png)
    plt.close(fig)
    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def _prov_line(lb: dict[str, Any], source: str) -> str:
    sha = lb.get("formula_version_sha256")
    commits: list[str] = []
    for e in lb.get("entries") or []:
        s = str((e.get("provenance") or {}).get("git_sha") or "")
        if s and e.get("rank_status", "ranked") == "ranked" and s not in commits:
            commits.append(s)
    ctxt = "n/a" if not commits else (commits[0][:7] if len(commits) == 1 else "MIXED")
    return f"{lb.get('formula_version') or 'formula n/a'} · FORMULA_VERSION_SHA256 {sha[:12] if sha else 'n/a'} · scorer_commit {ctxt} · source: {source}"


# ---------------------------------------------------------------------------
# Figure 2: physiology breakdown
# ---------------------------------------------------------------------------

def plot_fig2_physiology(
    lb: dict[str, Any], out: str | Path, *, png: str | Path | None = None, theme: str = "light", dpi: int = 300,
    top_cpu: int = 9, top_accel: int = 3, allow_preview_fallback: bool = False, source: str = "leaderboard_v6_superloss.json",
    audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Heat-table of the 11 weighted `/v3` term contributions (row sum = composite), plus composite with CI."""
    fs = PAPER_FS
    plt, c = hero.setup_matplotlib(theme, fs["base"])
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    from matplotlib.patches import Rectangle

    wts = formula_weights(lb)
    ros = suite_roster(lb, allow_preview_fallback=allow_preview_fallback)
    heldout_terms = set((lb.get("formula_spec") or {}).get("heldout_terms") or [])

    def _has_terms(r: dict[str, Any]) -> bool:
        return isinstance(r.get("terms"), dict) and all(hero._flt(r["terms"].get(k)) is not None for k in wts)

    primary = ros["xsr"]
    groups: list[tuple[str, list[dict[str, Any]]]] = [
        ("Real human|Human", [r for r in ros["humans"] if _has_terms(r)]),
        ("XSR|XSR", [r for r in ([primary] if primary else []) + ros["variants"] if _has_terms(r)]),
        ("Open-source, 1-core CPU|1-core CPU", sorted((r for r in ros["cpu"] if _has_terms(r)), key=lambda r: (float(r["y"]), str(r["engine_id"])))[:top_cpu]),
        ("Open-source, GPU / Metal|GPU / Metal", [r for r in ros["accel"] if _has_terms(r)][:top_accel]),
    ]
    groups = [(g, rs) for g, rs in groups if rs]
    shown = [r for _, rs in groups for r in rs]
    if not shown:
        raise SystemExit("fig2: no ranked row carries a `term_breakdown`")
    hero.assert_v6_only(shown, "fig2")

    terms = [t for _, ts in PILLARS for t in ts]
    n_rows = len(shown)
    row_h, grp_gap, head_h = 0.185, 0.07, 0.82
    body_h = n_rows * row_h + (len(groups) - 1) * grp_gap
    y0 = 0.66
    fig_h = head_h + body_h + y0 + (0.30 if lb.get("synthetic") else 0.14)
    fig_w = 7.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    tools = hero.FigureCanvasTools(fig)
    left, right_w, gap = 1.95, 1.30, 0.14
    ax = fig.add_axes([left / fig_w, y0 / fig_h, (fig_w - left - right_w - gap - 0.08) / fig_w, body_h / fig_h])
    axr = fig.add_axes([(fig_w - right_w - 0.08) / fig_w, y0 / fig_h, right_w / fig_w, body_h / fig_h], sharey=ax)

    # column x positions with a pillar gap
    col_x: dict[str, float] = {}
    x = 0.0
    spans: list[tuple[str, float, float, float]] = []
    for name, ts in PILLARS:
        x_start = x
        for t in ts:
            col_x[t] = x
            x += 1.0
        spans.append((name, x_start, x, sum(wts[t] for t in ts)))
        x += 0.28
    x_end = x - 0.28
    # row y positions (top row first) with a group gap
    row_y: dict[str, float] = {}
    grp_span: list[tuple[str, float, float]] = []
    y = 0.0
    for gname, rs in groups:
        y_start = y
        for r in rs:
            row_y[str(r["engine_id"])] = y
            y += 1.0
        grp_span.append((gname, y_start, y))
        y += grp_gap / row_h
    y_end = y - grp_gap / row_h
    ax.set_xlim(-0.04, x_end + 0.04)
    ax.set_ylim(y_end, 0.0)

    vals = [float(r["terms"][t]) for r in shown for t in terms]
    nz = sorted(v for v in vals if v > 0.0)
    vmax = nz[min(len(nz) - 1, int(0.95 * len(nz)))] if nz else 1.0
    cmap = LinearSegmentedColormap.from_list("xsr_seq", SEQ_RAMP[theme])

    for r in shown:
        ry = row_y[str(r["engine_id"])]
        for t in terms:
            v = float(r["terms"][t])
            frac = min(1.0, v / vmax) if vmax > 0 else 0.0
            col = cmap(0.08 + 0.92 * frac) if v > 0.0 else to_rgb(c["bg"])
            ax.add_patch(Rectangle((col_x[t] + 0.04, ry + 0.07), 0.92, 0.86, facecolor=col, edgecolor="none"))
            if v > 0.0:
                txt = f"{v * 100.0:.1f}" if v * 100.0 < 9.95 else f"{v * 100.0:.0f}"
                ax.text(col_x[t] + 0.5, ry + 0.52, txt, ha="center", va="center", fontsize=fs["tiny"], color=_ink_on(col, c))
            else:
                ax.text(col_x[t] + 0.5, ry + 0.52, "·", ha="center", va="center", fontsize=fs["tiny"], color=c["faint"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both", length=0, labelbottom=False, labelleft=False)

    # column headers: pillar, share, term, weight, held-out mark
    to_y = lambda inches: -inches / row_h  # header offsets in row units above the body  # noqa: E731
    col_pt = tools.axes_size_pt(ax)[0] / (x_end + 0.08)
    head_fs = fs["small"]
    head_lines = [ln for t in terms for ln in TERM_LABELS.get(t, t).split("\n")]
    while head_fs > 4.4 and max(tools.measure(ln, head_fs)[0] for ln in head_lines) > col_pt - 1.6:
        head_fs -= 0.2
    for name, xs0, xs1, share in spans:
        ax.plot([xs0 + 0.05, xs1 - 0.05], [to_y(0.56)] * 2, color=c["axis"], lw=0.8, clip_on=False)
        tools.register_label(f"pillar__{name}", ax.text(0.5 * (xs0 + xs1), to_y(0.60), f"{name} · {share:.0%}", ha="center", va="bottom", fontsize=fs["label"], fontweight="bold", color=c["fg"], clip_on=False))
    for t in terms:
        tools.register_label(f"head__{t}", ax.text(col_x[t] + 0.5, to_y(0.20), TERM_LABELS.get(t, t), ha="center", va="bottom", fontsize=head_fs, color=c["fg"], linespacing=1.0, clip_on=False))
        tools.register_label(f"weight__{t}", ax.text(col_x[t] + 0.5, to_y(0.07), f"w {wts[t]:.2f}", ha="center", va="bottom", fontsize=fs["tiny"], color=c["sub"], clip_on=False))
        if t in heldout_terms:
            ax.plot([col_x[t] + 0.5], [to_y(0.035)], marker="v", ms=2.6, color=c["fg"], clip_on=False)

    # row labels with the class marker carrying identity
    name_room = (5.35 - 0.75 - 0.15) * col_pt
    for gname, ys0, ys1 in grp_span:
        full, short = gname.split("|")
        span_pt = (ys1 - ys0) * row_h * 72.0
        gtxt = full if tools.measure(full, fs["tiny"])[0] <= span_pt - 3.0 else short
        tools.register_label(f"group__{short}", ax.text(-5.35, 0.5 * (ys0 + ys1), gtxt, ha="left", va="center", fontsize=fs["tiny"], color=c["sub"], rotation=90, clip_on=False))
        ax.plot([-5.12, -5.12], [ys0 + 0.1, ys1 - 0.1], color=c["axis"], lw=0.8, clip_on=False)
    for r in shown:
        ry = row_y[str(r["engine_id"])] + 0.5
        mk, col = _class_style(r, c)
        hollow = hero.is_xsr_row(r) and r is not primary
        ax.plot([-4.85], [ry], marker=mk, ms=5.2 if mk == "*" else 3.6, color=col, clip_on=False,
                mfc=c["bg"] if hollow else col, mec=col if hollow else c["bg"], mew=0.9 if hollow else 0.4)
        wt = "bold" if r is primary else "normal"
        nm = tools.fit_lines(_row_name(r, primary), fs["label"], wt, name_room, max_lines=1)[0]
        tools.register_label(f"row__{r['engine_id']}", ax.text(-4.6, ry, nm, ha="left", va="center", fontsize=fs["label"], color=c["fg"], fontweight=wt, clip_on=False))

    # right panel: composite with CI on a common axis
    hero.style_axes(axr, c, left=False)
    axr.grid(True, axis="x", color=c["grid"], lw=0.6)
    xmax = hero.nice_ceil(max((float(r["ci95_hi"]) if r.get("ci95_hi") is not None else float(r["y"])) for r in shown) * 1.05, 0.1)
    axr.set_xlim(0.0, xmax)
    for r in shown:
        ry = row_y[str(r["engine_id"])] + 0.5
        mk, col = _class_style(r, c)
        if r.get("ci95_lo") is not None and r.get("ci95_hi") is not None:
            axr.plot([float(r["ci95_lo"]), float(r["ci95_hi"])], [ry, ry], color=col, lw=0.9, solid_capstyle="butt", zorder=3)
        hollow = hero.is_xsr_row(r) and r is not primary
        axr.plot([float(r["y"])], [ry], marker=mk, ms=6.0 if mk == "*" else 3.8, color=col, mfc=c["bg"] if hollow else col, mec=col if hollow else c["bg"], mew=0.9 if hollow else 0.5, zorder=4)
        x_txt = (float(r["ci95_hi"]) if r.get("ci95_hi") is not None else float(r["y"])) + 0.02 * xmax
        axr.text(x_txt, ry, f"{float(r['y']):.3f}", ha="left", va="center", fontsize=fs["tiny"], color=c["sub"])
    axr.tick_params(axis="y", left=False, labelleft=False)
    axr.tick_params(axis="x", labelsize=fs["small"])
    axr.set_xlabel("v6 Super-Loss /v3 (row sum) · 95% CI", fontsize=fs["small"], color=c["fg"], labelpad=2)
    axr.set_xlim(0.0, xmax * 1.16)

    # scale key + notes (their own row between the table and the provenance footer)
    kx0, kw = left / fig_w, 1.25 / fig_w
    axk = fig.add_axes([kx0, 0.37 / fig_h, kw, 0.055 / fig_h])
    grad = [[i / 255.0 for i in range(256)]]
    axk.imshow(grad, aspect="auto", cmap=cmap, extent=(0.0, vmax * 100.0, 0.0, 1.0), vmin=-0.087, vmax=1.0)
    axk.set_yticks([])
    axk.tick_params(axis="x", labelsize=fs["tiny"], length=1.5, pad=1)
    for sp in axk.spines.values():
        sp.set_visible(False)
    tools.register_label("key_note", fig.text(
        kx0 + kw + 0.012, 0.385 / fig_h, f"weighted term contribution ×100 (colour saturates at {vmax * 100.0:.1f})\n“·” = 0: inside the real-human reference range",
        fontsize=fs["tiny"], color=c["sub"], ha="left", va="center", linespacing=1.25,
    ))
    if heldout_terms:
        tools.register_label("heldout_note", fig.text(
            0.012, 0.385 / fig_h, "$\\blacktriangledown$ term of the held-out sub-score\n(not trained by hvo6)", fontsize=fs["tiny"], color=c["sub"], ha="left", va="center", linespacing=1.25,
        ))
    _footer(fig, _prov_line(lb, source), c, fs, tools)
    if lb.get("synthetic"):
        _stamp(fig, c, fs, tools)

    audit = {
        "figure": "fig2", "theme": theme, "figsize_in": [fig_w, round(fig_h, 3)],
        "drawn": {"rows": [str(r["engine_id"]) for r in shown], "terms": terms},
        "dropped_legacy_xsr": ros["dropped_legacy_xsr"], "skipped_pending": ros["skipped_pending"],
        "color_vmax": vmax, "heldout_terms": sorted(heldout_terms),
    }
    return _finish(fig, plt, c, Path(out), Path(png) if png else None, dpi, "fig2", tools, audit, Path(audit_path) if audit_path else None)


# ---------------------------------------------------------------------------
# Figure 3: energy and cost economics
# ---------------------------------------------------------------------------

def plot_fig3_energy(
    lb: dict[str, Any], out: str | Path, *, png: str | Path | None = None, theme: str = "light", dpi: int = 300,
    max_labels: int = 11, allow_preview_fallback: bool = False, source: str = "leaderboard_v6_superloss.json",
    audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Energy per audio-second (left) and modelled self-hosted cost (right) vs v6 Super-Loss."""
    fs = PAPER_FS
    plt, c = hero.setup_matplotlib(theme, fs["base"])
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

    ros = suite_roster(lb, allow_preview_fallback=allow_preview_fallback)
    primary = ros["xsr"]
    systems = ros["cpu"] + ros["accel"] + ([primary] if primary else []) + ros["variants"]
    # CPU rows without a speed measurement are not in `ros["cpu"]`; they have no economics either.
    hero.assert_v6_only(systems + ros["humans"], "fig3")

    pts_e: list[dict[str, Any]] = []
    pts_c: list[dict[str, Any]] = []
    omitted: list[str] = []
    for r in systems:
        e_val, e_kind = energy_of(r["entry"])
        c_val = cost_of(r["entry"])
        if e_val is None and c_val is None:
            omitted.append(str(r["engine_id"]))  # RT-6: null economics (RTFx < 0.1) are skipped, never guessed
            continue
        if e_val is not None:
            pts_e.append({**r, "ex": e_val, "kind": e_kind})
        if c_val is not None:
            pts_c.append({**r, "ex": c_val, "kind": "modelled"})
    if not pts_e and not pts_c:
        raise SystemExit("fig3: no ranked row carries economics")

    stamp_row = 0.17 if lb.get("synthetic") else 0.0
    fig_w, fig_h = 7.2, 3.95 + stamp_row
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    tools = hero.FigureCanvasTools(fig)
    y_b, y_t = 0.76, fig_h - 0.58 - stamp_row
    x0, pw, gap = 0.55, 3.14, 0.22
    ax_e = fig.add_axes([x0 / fig_w, y_b / fig_h, pw / fig_w, (y_t - y_b) / fig_h])
    ax_c = fig.add_axes([(x0 + pw + gap) / fig_w, y_b / fig_h, pw / fig_w, (y_t - y_b) / fig_h], sharey=ax_e)

    def _hi(r: dict[str, Any]) -> float:
        return float(r["ci95_hi"]) if r.get("ci95_hi") is not None else float(r["y"])

    all_pts = pts_e + pts_c
    fence = hero.tukey_cap([float(r["y"]) for r in systems if str(r["engine_id"]) not in omitted])
    cap = hero.nice_ceil(max(_hi(r) for r in all_pts if fence is None or float(r["y"]) <= fence) * 1.06) if fence is not None else None
    off_ids = {str(r["engine_id"]) for r in all_pts if cap is not None and float(r["y"]) > cap}
    ymax = cap if cap is not None else hero.nice_ceil(max(_hi(r) for r in all_pts + ros["humans"]) * 1.07 + 0.01, 0.05)
    ymin = -0.05 * ymax
    y_pin = ymax - 0.015 * (ymax - ymin)
    ax_e.set_ylim(ymax, ymin)
    band = (min(float(r["y"]) for r in ros["humans"]), max(float(r["y"]) for r in ros["humans"])) if ros["humans"] else None
    api_refs = _dig(lb, ("economics_model", "commercial_api_refs_usd_per_1m_chars")) or {}

    panels = [
        (ax_e, pts_e, "a", "Energy per audio-second", "J per audio-second (log) · lower is better $\\leftarrow$"),
        (ax_c, pts_c, "b", "Self-hosted compute cost (modelled)", "USD per 1M characters (log) · lower is better $\\leftarrow$"),
    ]
    drawn: dict[str, list[str]] = {}
    labelled: dict[str, list[str]] = {}
    unplaced_all: dict[str, list[str]] = {}
    kinds_seen: set[str] = set()
    for ax, pts, tag, title, xlabel in panels:
        hero.style_axes(ax, c)
        ax.grid(True, axis="both", which="major", color=c["grid"], lw=0.6)
        ax.set_xscale("log")
        _panel_tag(fig, ax, tag, title, c, fs)
        ax.tick_params(axis="both", labelsize=fs["small"])
        ax.set_xlabel(xlabel, fontsize=fs["base"], color=c["fg"], labelpad=2)
        if not pts:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", fontsize=fs["base"], color=c["sub"])
            continue
        xs = [float(p["ex"]) for p in pts]
        ref_vals: list[tuple[str, float]] = []
        if ax is ax_c:
            for name, v in api_refs.items():
                lo_v = min(v) if isinstance(v, (list, tuple)) else v
                if hero._flt(lo_v) is not None:
                    ref_vals.append((re.sub(r"_", " ", str(name)), float(lo_v)))
        lo_x = 10.0 ** math.floor(math.log10(min(xs)) - 0.25)
        hi_x = 10.0 ** math.ceil(math.log10(max(xs + [v for _, v in ref_vals])) + 0.35)
        ax.set_xlim(lo_x, hi_x)
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        fig.canvas.draw()
        for lab, tv in zip(ax.get_xticklabels(), ax.get_xticks()):  # edge ticks hug inward (adjacent panels)
            if tv >= hi_x * (1.0 - 1e-9):
                lab.set_ha("right")
            elif tv <= lo_x * (1.0 + 1e-9):
                lab.set_ha("left")
        if band:
            ax.axhspan(band[0], band[1], color=c["human"], alpha=0.17, lw=0, zorder=1)
            for b in band:
                ax.axhline(b, color=c["human"], lw=0.6, alpha=0.75, zorder=1.1)

        def _yv(p: dict[str, Any]) -> float:
            return y_pin if str(p["engine_id"]) in off_ids else float(p["y"])

        on = [p for p in pts if str(p["engine_id"]) not in off_ids]
        front = hero.pareto_frontier(on, xkey="ex", higher_x_better=False)
        front_ids = {str(p["engine_id"]) for p in front}
        fx, fy = hero.frontier_step_path(front, x_far=float(front[-1]["ex"]), y_far=float(front[0]["y"]), xkey="ex") if front else ([], [])
        ax.plot(fx, fy, color=c["frontier"], lw=1.0, alpha=0.8, solid_joinstyle="miter", solid_capstyle="butt", zorder=2.4)
        aw, ah = tools.axes_size_pt(ax)
        f_pts = [tools.axes_pt(ax, x, y) for x, y in zip(fx, fy)]
        soft = [(a, b) for a, b in zip(f_pts[:-1], f_pts[1:]) if a != b]
        thin: list[hero.Box] = []
        items: list[dict[str, Any]] = []
        lines_by_id: dict[str, list[tuple[str, float, str, str]]] = {}
        for p in pts:
            pid = str(p["engine_id"])
            mk, col = _class_style(p, c)
            is_x = hero.is_xsr_row(p)
            measured = p["kind"] == "measured"
            kinds_seen.add(p["kind"] if ax is ax_e else "cost_modelled")
            if pid not in off_ids:
                hero.draw_ci(ax, [p["ex"]], [p.get("ci95_lo")], [p.get("ci95_hi")], color=col, lw=0.7, cap=7.0, alpha=0.8)
                if p.get("ci95_lo") is not None and p.get("ci95_hi") is not None:
                    wx, w_lo = tools.axes_pt(ax, float(p["ex"]), float(p["ci95_lo"]))
                    _, w_hi = tools.axes_pt(ax, float(p["ex"]), float(p["ci95_hi"]))
                    thin.append((wx - 1.0, min(w_lo, w_hi), wx + 1.0, max(w_lo, w_hi)))
            size = (150.0 if not hero.is_track_a(p) else 90.0) if is_x else 20.0
            # RT-21: filled = measured, hollow = modelled. The cost panel is modelled throughout.
            ax.scatter([p["ex"]], [_yv(p)], s=size, marker="v" if pid in off_ids else mk,
                       facecolor=col if measured else c["bg"], edgecolor=c["bg"] if measured else col, lw=0.6 if measured else 1.0, zorder=6 if is_x else 3.2, clip_on=False)
            px, py = tools.axes_pt(ax, float(p["ex"]), _yv(p))
            mr = math.sqrt(size) * (0.42 if is_x else 0.5) + 0.8
            tools.register_marker(f"{tag}_{pid}", ax, px, py, mr - 0.8)
            if is_x:
                name = f"XSR {hero.xsr_version_label(p)}" if not hero.is_track_a(p) else "Track A"
            else:  # class colour and marker shape already say CPU vs GPU / Metal
                name = hero.accel_short_label(p, 18) + (" (Metal)" if hero.hardware_class(p) == "gpu_metal" else " (GPU)") if hero.is_accelerator(p) else hero.derive_short_label(p, 18)
            if pid in off_ids:
                name += f" ({float(p['y']):.2f})"
            lines = [(name, fs["label"], "bold" if is_x else "normal", c["fg"] if (is_x or pid in front_ids) else c["sub"])]
            lines_by_id[pid] = lines
            w, h = tools.block_size(lines)
            pri = 0 if is_x else (1 if pid in front_ids else 3)
            items.append({"id": pid, "row": p, "px": px, "py": py, "w": w + 2.4, "h": h + 1.4, "priority": pri, "marker_r": mr})
        hard: list[hero.Box] = []
        if band:
            _, by1 = tools.axes_pt(ax, lo_x, band[1])
            _, by0 = tools.axes_pt(ax, lo_x, band[0])
            hard.append((0.0, by1, aw, by0))
        for name, v in ref_vals:
            ax.axvline(v, color=c["axis"], lw=0.8, zorder=1.4)
            rx, _ = tools.axes_pt(ax, v, ymax)
            txt = f"{name} API, {v:g} USD"
            tw, th = tools.measure(txt, fs["tiny"])
            hard_box = (rx - th - 3.0, 4.0, rx - 1.0, 4.0 + tw + 2.0)
            t = ax.text(v, ymax, " " + txt, rotation=90, ha="right", va="bottom", fontsize=fs["tiny"], color=c["sub"], zorder=7)
            tools.register_label(f"{tag}_ref_{name}", t)
            hard.append(hard_box)
        # label the story (XSR + frontier) first, then whatever else fits, up to `max_labels`
        want = sorted(items, key=lambda it: (it["priority"], float(it["row"]["y"])))[:max_labels]
        want_ids = {it["id"] for it in want}
        placed, unplaced = hero.solve_label_layout(
            want, bounds=(3.0, 3.0, aw - 3.0, ah - 3.0), hard_boxes=hard, thin_obstacles=thin, soft_segments=soft,
            extra_markers=[(it["px"], it["py"], it["marker_r"]) for it in items if it["id"] not in want_ids],
        )
        for pl in placed:
            inner = (pl["box"][0] + 1.2, pl["box"][1] + 0.7, pl["box"][2] - 1.2, pl["box"][3] - 0.7)
            align = "right" if pl["cx"] < pl["px"] and pl["ha"] != "center" else "left"
            tools.text_at(ax, f"{tag}__{pl['id']}", inner, lines_by_id[pl["id"]], align=align, halo=c["bg"])
            if pl["needs_leader"]:
                row = pl["item"]["row"]
                ax.annotate("", xy=(float(row["ex"]), _yv(row)), xycoords="data", xytext=(pl["anchor_x"] - pl["px"], pl["anchor_y"] - pl["py"]), textcoords="offset points",
                            arrowprops=dict(arrowstyle="-", color=c["faint"], lw=0.5, shrinkA=0.0, shrinkB=pl["item"]["marker_r"]), zorder=4.5, annotation_clip=False)
        drawn[tag] = sorted(str(p["engine_id"]) for p in pts)
        labelled[tag] = sorted(pl["id"] for pl in placed)
        unplaced_all[tag] = sorted(unplaced)
    ax_e.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax_e.set_ylabel("v6 Super-Loss /v3 · lower is closer to human $\\rightarrow$", fontsize=fs["base"], color=c["fg"], labelpad=3)
    ax_c.tick_params(axis="y", labelleft=False)

    ms = 4.2
    entries: list[tuple[Any, str]] = []
    if primary:
        entries.append((Line2D([], [], marker="*", ls="", ms=ms * 1.9, color=c["xsr"], mec=c["bg"], mew=0.5), f"XSR {hero.xsr_version_label(primary)}"))
    entries += [
        (Line2D([], [], marker="o", ls="", ms=ms, color=c["cpu"], mec=c["bg"], mew=0.5), "open-source, 1-core CPU"),
        (Line2D([], [], marker="D", ls="", ms=ms * 0.9, color=c["accel"], mec=c["bg"], mew=0.5), "open-source, GPU / Metal"),
        (Line2D([], [], marker="o", ls="", ms=ms, color=c["sub"], mec=c["bg"], mew=0.5), "filled = measured"),
        (Line2D([], [], marker="o", ls="", ms=ms, mfc=c["bg"], mec=c["sub"], mew=0.9), "hollow = modelled (assumed platform W or USD/h ÷ RTFx)"),
        (Line2D([], [], ls="-", lw=1.0, color=c["frontier"], alpha=0.8), "Pareto frontier"),
    ]
    leg = tools.legend_fit(
        entries, (x0 / fig_w - 0.006, (y_t + 0.27) / fig_h), fs["small"], (fig_w - x0 - 0.08) * 72.0,
        frameon=False, labelcolor=c["sub"], handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0, handlelength=1.2,
    )
    tools.register_label("legend", leg)

    n_meas = sum(1 for p in pts_e if p["kind"] == "measured")
    e_parts = [f"Energy: {n_meas} measured, {len(pts_e) - n_meas} modelled (RT-21)", "Cost: modelled for all"]
    if band:
        e_parts.append(f"Shaded: real-human band {band[0]:.3f}–{band[1]:.3f}")
    if omitted:
        names = ", ".join(hero.derive_short_label(next(r for r in systems if str(r["engine_id"]) == i), 22) for i in omitted[:6])
        e_parts.append(f"Omitted, RTFx < 0.1 (RT-6): {names}" + (f" +{len(omitted) - 6} more" if len(omitted) > 6 else ""))
    if off_ids:
        e_parts.append("Triangles at the edge: loss beyond the upper Tukey fence, value in the label")
    _footer(fig, " · ".join(e_parts) + "\n" + _prov_line(lb, source), c, fs, tools)
    if lb.get("synthetic"):
        _stamp(fig, c, fs, tools)

    audit = {
        "figure": "fig3", "theme": theme, "figsize_in": [fig_w, fig_h],
        "drawn": {"energy": drawn.get("a", []), "cost": drawn.get("b", [])},
        "energy_kinds": {str(p["engine_id"]): p["kind"] for p in pts_e},
        "omitted_null_economics": sorted(omitted), "offscale": sorted(off_ids),
        "labelled": {"energy": labelled.get("a", []), "cost": labelled.get("b", [])},
        "unplaced_labels": {"energy": unplaced_all.get("a", []), "cost": unplaced_all.get("b", [])},
        "dropped_legacy_xsr": ros["dropped_legacy_xsr"], "skipped_pending": ros["skipped_pending"],
    }
    return _finish(fig, plt, c, Path(out), Path(png) if png else None, dpi, "fig3", tools, audit, Path(audit_path) if audit_path else None)


# ---------------------------------------------------------------------------
# Figure 4: Track A vs Track B training trajectory and sentinel transfer
# ---------------------------------------------------------------------------

_DEV_RE = re.compile(
    r"\[DEV L1 v6/(?P<arch>\w+) step (?P<step>\d+)\]\s*l1=(?P<l1>[-+\d.eE]+|nan)\s*\|\s*ridge12k=(?P<ridge>[-+\d.eE]+|nan)dB"
    r"\s*\|\s*clkS=(?P<clk1>[-+\d.eE]+|nan)/(?P<clk2>[-+\d.eE]+|nan)\s*\|\s*w1=(?P<w1>[-+\d.eE]+|nan)ms"
)
_SENT_RE = re.compile(
    r"\[SENTINEL controller_dev step (?P<step>\d+)\]\s*(?:T_min|T)=(?P<t>None|nan|[-+\d.eE]+)"
    r"(?:\s+anchor_l1=(?P<anchor>[-+\d.eE]+|nan))?.*?rho=(?P<rho>[-+\d.eE]+)"
)
_PART_RE = re.compile(r"partition_sha256=([0-9a-f]{8,64})")
_SEG_RE = re.compile(r"(=== PHASE|\[Stage1-v6\] Verified splits|\[Stage1-v6\] Arch=)")


def parse_training_log(text: str) -> list[dict[str, Any]]:
    """Split a trainer stdout log into runs and pull the dev / sentinel refresh lines of each.

    Returns one dict per run: `{arch, partition_sha256, evals: [{step, w1_ms, ridge12k_db, dev_l1, t_min, rho}]}`.
    A new run starts at a phase / start-up banner or when the step counter goes backwards.
    """
    runs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    pending_part: str | None = None  # a partition line printed before its run's first banner / dev line

    def _new() -> dict[str, Any]:
        nonlocal pending_part
        run: dict[str, Any] = {"arch": None, "partition_sha256": pending_part, "evals": {}, "header": ""}
        pending_part = None
        runs.append(run)
        return run

    def _f(s: str | None) -> float | None:
        if s is None or s in ("None", "nan"):
            return None
        return hero._flt(s)

    for line in text.splitlines():
        if _SEG_RE.search(line) and (cur is None or cur["evals"]):
            cur = _new()
            cur["header"] = line.strip()[:160]
        m = _PART_RE.search(line)
        if m:
            if cur is not None and not cur["evals"] and cur["partition_sha256"] is None:
                cur["partition_sha256"] = m.group(1)
            elif cur is None or cur["evals"]:
                pending_part = m.group(1)  # start-up line of the next run
        m = _DEV_RE.search(line)
        if m:
            step = int(m.group("step"))
            if cur is None or (cur["evals"] and step < max(cur["evals"])) or (cur["arch"] not in (None, m.group("arch"))):
                cur = _new()
            cur["arch"] = m.group("arch")
            cur["evals"].setdefault(step, {"step": step}).update(w1_ms=_f(m.group("w1")), ridge12k_db=_f(m.group("ridge")), dev_l1=_f(m.group("l1")))
            continue
        m = _SENT_RE.search(line)
        if m and cur is not None:
            step = int(m.group("step"))
            cur["evals"].setdefault(step, {"step": step}).update(t_min=_f(m.group("t")), rho=_f(m.group("rho")), anchor_l1=_f(m.group("anchor")))
    out = []
    for run in runs:
        if run["evals"]:
            run["evals"] = [run["evals"][k] for k in sorted(run["evals"])]
            out.append(run)
    return out


def load_track(run_dir: str | Path | None, *, log: str | Path | None = None, arch: str | None = None, name: str | None = None) -> dict[str, Any] | None:
    """One training track from its run directory (and/or an explicit stdout log).

    `arch` selects the run inside a multi-phase log (`v5` = frozen v5 graph, `v6` = NSF_VOCOS_48K_V6).
    """
    d = Path(run_dir) if run_dir else None
    log_paths = [Path(log)] if log else []
    if d and d.is_dir():
        log_paths += sorted(d.glob("train.log")) + sorted(d.glob("*.log"))
    runs: list[dict[str, Any]] = []
    used_log = None
    for lp in log_paths:
        if lp.is_file():
            runs = parse_training_log(lp.read_text(encoding="utf-8", errors="replace"))
            if arch:
                runs = [r for r in runs if r["arch"] == arch]
            if runs:
                used_log = lp
                break
    receipt = cfg = None
    if d and d.is_dir():
        if (d / "sentinel_receipt.json").is_file():
            receipt = json.loads((d / "sentinel_receipt.json").read_text(encoding="utf-8"))
        if (d / "run_config.json").is_file():
            cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    if not runs and receipt is None:
        return None
    run = runs[-1] if runs else {"arch": arch, "partition_sha256": None, "evals": []}
    part = (receipt or {}).get("partition_sha256") or (cfg or {}).get("sentinel_partition_sha256") or run.get("partition_sha256")
    return {
        "name": name or (d.name if d else str(used_log)),
        "arch": run.get("arch") or (cfg or {}).get("arch") or arch,
        "preset": (cfg or {}).get("preset"),
        "worker": (cfg or {}).get("worker_id"),
        "evals": run["evals"],
        "receipt": receipt,
        "partition_sha256": part,
        "log": str(used_log) if used_log else None,
        "dir": str(d) if d else None,
    }


def _rt45_attested(receipt: dict[str, Any] | None) -> bool:
    if not receipt:
        return False
    return any(hero._truthy(receipt.get(k)) for k in ("rt45_f2_leak_fixed", "f2_sentinel_leak_fixed", "rt45_fixed"))


def _track_label(tr: dict[str, Any], letter: str) -> str:
    graph = "v5 frozen graph" if tr.get("arch") == "v5" else (tr.get("preset") or "NSF_VOCOS_48K_V6")
    return f"Track {letter} · {graph} + hvo6"


def plot_fig4_ablation(
    track_a: dict[str, Any] | None, track_b: dict[str, Any] | None, out: str | Path, *, extra_b: Sequence[dict[str, Any]] = (),
    png: str | Path | None = None, theme: str = "light", dpi: int = 300, transfer_gate: float = 0.50, w1_gate_ms: float = 6.0,
    rt45_fixed: bool = False, synthetic: bool = False, audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """2x2: (a) 2 ms envelope W1, (b) 12 kHz air ridge, (c) minimum sentinel transfer over training, (d) per-family transfer."""
    fs = PAPER_FS
    plt, c = hero.setup_matplotlib(theme, fs["base"])
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    tracks = [(t, "A") for t in [track_a] if t] + [(t, "B") for t in [track_b] if t]
    if not tracks:
        raise SystemExit("fig4: no training track could be loaded (need a run dir with train.log / sentinel_receipt.json)")
    # Control in neutral ink, the v6 graph in the XSR accent (emphasis form: one series is the point).
    style = {"A": dict(color=c["sub"], marker="s"), "B": dict(color=c["xsr"], marker="o")}

    stamp_row = 0.17 if synthetic else 0.0
    fig_w, fig_h = 7.2, 5.16 + stamp_row
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    tools = hero.FigureCanvasTools(fig)
    px0, pw, ph, gx, gy, yb = 0.56, 3.05, 1.52, 0.50, 0.70, 0.90
    rects = {
        "a": (px0, yb + ph + gy), "b": (px0 + pw + gx, yb + ph + gy),
        "c": (px0, yb), "d": (px0 + pw + gx, yb),
    }
    axes = {k: fig.add_axes([x / fig_w, y / fig_h, pw / fig_w, ph / fig_h]) for k, (x, y) in rects.items()}
    for ax in axes.values():
        hero.style_axes(ax, c)
        ax.grid(True, axis="y", color=c["grid"], lw=0.6)
        ax.tick_params(axis="both", labelsize=fs["small"])

    def _series(tr: dict[str, Any], key: str) -> tuple[list[int], list[float]]:
        pts = [(e["step"], e[key]) for e in tr["evals"] if e.get(key) is not None]
        return [p[0] for p in pts], [p[1] for p in pts]

    max_step = max([e["step"] for t, _ in tracks for e in t["evals"]] + [e["step"] for t in extra_b for e in t["evals"]] + [1])
    last_steps = {max(e["step"] for e in t["evals"]) for t, _ in tracks if t["evals"]}
    # Latest step every compared track has reached: the only place where A and B can be read against each other.
    common = set.intersection(*[{e["step"] for e in t["evals"]} for t, _ in tracks]) if all(t["evals"] for t, _ in tracks) else set()
    matched_step = max(common) if common else None
    matched = {
        letter: next(({k: e.get(k) for k in ("w1_ms", "ridge12k_db", "t_min")} for e in t["evals"] if e["step"] == matched_step), None)
        for t, letter in tracks
    } if matched_step is not None else {}
    panel_specs = [
        ("a", "w1_ms", "2 ms envelope W1 on dev copy-synthesis", "W1 (ms) · lower is better", "{:.1f}"),
        ("b", "ridge12k_db", "12 kHz ridge excess on dev copy-synthesis", "ridge over shoulders (dB)", "{:+.2f}"),
        ("c", "t_min", "Sentinel transfer, minimum over families", "T = Δsentinel / Δactive", "{:+.3f}"),
    ]
    end_labels: dict[str, list[tuple[float, float, str, str]]] = {}
    for tag, key, title, ylabel, fmt in panel_specs:
        ax = axes[tag]
        _panel_tag(fig, ax, tag, title, c, fs, lift_in=0.13)
        ax.set_ylabel(ylabel, fontsize=fs["base"], color=c["fg"], labelpad=3)
        ax.set_xlabel("training step", fontsize=fs["base"], color=c["fg"], labelpad=2)
        ax.set_xlim(0, max_step * 1.24)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        for tr in extra_b:
            xs, ys = _series(tr, key)
            if xs:
                ax.plot(xs, ys, color=style["B"]["color"], lw=1.0, alpha=0.55, marker="o", ms=3.2, mfc=c["bg"], mew=0.9, zorder=3)
        for tr, letter in tracks:
            xs, ys = _series(tr, key)
            if not xs:
                continue
            st = style[letter]
            ax.plot(xs, ys, color=st["color"], lw=1.6, marker=st["marker"], ms=4.4, mec=c["bg"], mew=0.8, zorder=4, solid_capstyle="round")
            at = "" if len(last_steps) <= 1 else f" @{xs[-1]}"
            end_labels.setdefault(tag, []).append((xs[-1], ys[-1], f"{letter}  " + fmt.format(ys[-1]) + at, letter))
    # The ridge metric is an excess over the spectral shoulders: 0 dB is a flat spectrum, not a target to undershoot.
    axes["b"].axhline(0.0, color=c["axis"], lw=0.9, zorder=2)
    axes["b"].text(max_step * 1.22, 0.0, "flat spectrum (0 dB)", ha="right", va="top", fontsize=fs["tiny"], color=c["sub"])
    lo, hi = axes["b"].get_ylim()
    axes["b"].set_ylim(lo, max(hi, 0.0 + 0.12 * (max(hi, 0.0) - lo)))
    # gates
    if w1_gate_ms is not None:
        axes["a"].axhline(w1_gate_ms, color=c["axis"], lw=0.9, zorder=2)
        axes["a"].text(max_step * 1.22, w1_gate_ms, f"trainer ρ gate {w1_gate_ms:g} ms", ha="right", va="bottom", fontsize=fs["tiny"], color=c["sub"])
        lo, hi = axes["a"].get_ylim()
        axes["a"].set_ylim(min(lo, w1_gate_ms - 0.06 * (hi - lo)), hi)
    for tag in ("c",):
        axes[tag].axhline(0.0, color=c["axis"], lw=0.9, zorder=2)
        axes[tag].axhline(transfer_gate, color=c["axis"], lw=0.9, zorder=2)
        axes[tag].text(max_step * 1.22, transfer_gate, f"ρ gate T ≥ {transfer_gate:g}", ha="right", va="bottom", fontsize=fs["tiny"], color=c["sub"])
        lo, hi = axes[tag].get_ylim()
        axes[tag].set_ylim(min(lo, -0.1), max(hi, transfer_gate + 0.16))

    # direct end labels (value at the last refresh), spread so they never collide
    for tag, labs in end_labels.items():
        ax = axes[tag]
        ah = tools.axes_size_pt(ax)[1]
        blocks = [[(txt, fs["label"], "bold", c["fg"])] for _, _, txt, _ in labs]
        sizes = [tools.block_size(b) for b in blocks]
        targets = [tools.axes_pt(ax, x, y)[1] for x, y, _, _ in labs]
        centers = hero.spread_1d(targets, [s[1] for s in sizes], 2.0, ah - 2.0, gap=1.5)
        for (x, y, _, letter), blk, (bw, bh), cy in zip(labs, blocks, sizes, centers):
            lx = tools.axes_pt(ax, x, y)[0] + 7.0
            tools.text_at(ax, f"{tag}__end_{letter}", (lx, cy - bh / 2.0, lx + bw, cy + bh / 2.0), blk, halo=c["bg"])

    # (d) per-family transfer at the last sentinel receipt of each track
    axd = axes["d"]
    fams = sorted({f for t, _ in tracks for f in ((t.get("receipt") or {}).get("families") or {})})
    rt45_ok = rt45_fixed or all(_rt45_attested(t.get("receipt")) for t, _ in tracks if t.get("receipt"))
    decay_thr: float | None = None
    for t, _ in tracks:
        for a in ((t.get("receipt") or {}).get("families") or {}).values():
            for reason in a.get("reasons") or []:
                m = re.search(r"<\s*([0-9.]+)", str(reason))
                if m:
                    decay_thr = float(m.group(1))
    receipt_steps: dict[str, Any] = {}
    if fams:
        _panel_tag(fig, axd, "d", "Per-family transfer at the last sentinel receipt", c, fs, lift_in=0.13)
        ypos = {f: i for i, f in enumerate(fams)}
        axd.set_ylim(len(fams) - 0.4, -0.6)
        axd.set_yticks(list(ypos.values()))
        axd.set_yticklabels(fams, fontsize=fs["small"])
        axd.grid(True, axis="x", color=c["grid"], lw=0.6)
        axd.grid(False, axis="y")
        vals_all: list[float] = []
        for tr, letter in tracks:
            rec = tr.get("receipt") or {}
            receipt_steps[letter] = rec.get("step")
            st = style[letter]
            dy = -0.17 if letter == "A" else 0.17
            for f, a in (rec.get("families") or {}).items():
                v = hero._flt(a.get("transfer_ratio"))
                if v is None:
                    axd.text(0.0, ypos[f] + dy, " n/a" if letter == "B" else "n/a ", ha="left" if letter == "B" else "right", va="center", fontsize=fs["tiny"], color=st["color"])
                    continue
                vals_all.append(v)
                leaky = (f == "F2") and not rt45_ok
                axd.plot([0.0, v], [ypos[f] + dy] * 2, color=st["color"], lw=1.1, alpha=0.55, zorder=3, solid_capstyle="butt")
                axd.plot([v], [ypos[f] + dy], marker=st["marker"], ms=4.4, color=st["color"], mfc=c["bg"] if leaky else st["color"], mec=st["color"] if leaky else c["bg"], mew=1.0 if leaky else 0.8, zorder=4)
        lo_v, hi_v = min(vals_all + [-0.2]), max(vals_all + [transfer_gate + 0.2])
        span = hi_v - lo_v
        axd.set_xlim(lo_v - 0.08 * span, hi_v + 0.10 * span)
        axd.axvline(0.0, color=c["axis"], lw=0.9, zorder=2)
        axd.axvline(transfer_gate, color=c["axis"], lw=0.9, zorder=2)
        axd.text(transfer_gate, -0.62, f" ρ gate {transfer_gate:g}", ha="left", va="bottom", fontsize=fs["tiny"], color=c["sub"])
        if decay_thr is not None and abs(decay_thr - transfer_gate) > 1e-6:
            axd.axvline(decay_thr, color=c["grid"], lw=0.9, zorder=1.9)
            axd.text(decay_thr, -0.62, f"decay {decay_thr:g} ", ha="right", va="bottom", fontsize=fs["tiny"], color=c["sub"])
        steps_txt = ", ".join(f"{k} step {v}" for k, v in receipt_steps.items() if v is not None)
        axd.set_xlabel(f"transfer ratio T per hvo6 family ({steps_txt})", fontsize=fs["base"], color=c["fg"], labelpad=2)
    else:
        axd.text(0.5, 0.5, "no sentinel receipt", transform=axd.transAxes, ha="center", va="center", fontsize=fs["base"], color=c["sub"])

    handles = [Line2D([], [], color=style[letter]["color"], lw=1.6, marker=style[letter]["marker"], ms=4.4, mec=c["bg"], mew=0.8, label=_track_label(tr, letter) + (f" ({tr['worker']})" if tr.get("worker") else "")) for tr, letter in tracks]
    for tr in extra_b:
        handles.append(Line2D([], [], color=style["B"]["color"], lw=1.0, alpha=0.55, marker="o", ms=3.2, mfc=c["bg"], mew=0.9, label=f"Track B, second worker ({tr.get('worker') or tr['name']})"))
    if fams and not rt45_ok:
        handles.append(Line2D([], [], ls="", marker="o", ms=4.2, mfc=c["bg"], mec=c["sub"], mew=1.0, label="hollow = F2, pre-RT-45 receipt"))
    leg = tools.legend_fit(
        [(h, h.get_label()) for h in handles], (px0 / fig_w - 0.006, (yb + 2 * ph + gy + 0.34) / fig_h), fs["small"], (fig_w - px0 - 0.08) * 72.0,
        frameon=False, labelcolor=c["sub"], handletextpad=0.4, columnspacing=1.2, borderaxespad=0.0, handlelength=1.8,
    )
    tools.register_label("legend", leg)

    # caveats, all derived from the receipts
    notes: list[str] = []
    parts = {letter: tr.get("partition_sha256") for tr, letter in tracks if tr.get("partition_sha256")}
    if len(set(parts.values())) > 1:
        notes.append("Sentinel partitions differ (" + ", ".join(f"{k} {v[:8]}" for k, v in parts.items()) + "): the A-vs-B transfer comparison is indicative, not controlled.")
    elif parts:
        notes.append("Sentinel partition " + ", ".join(sorted({v[:8] for v in parts.values()})) + ".")
    finals = {letter: next((e["t_min"] for e in reversed(tr["evals"]) if e.get("t_min") is not None), None) for tr, letter in tracks}
    if matched_step is not None and len(matched) > 1 and len(last_steps) > 1:
        notes.append(f"Matched step {matched_step}: " + "; ".join(
            f"{k} W1 {v['w1_ms']:.2f} ms, ridge {v['ridge12k_db']:+.2f} dB" + (f", T {v['t_min']:+.3f}" if v.get("t_min") is not None else "")
            for k, v in matched.items() if v and v.get("w1_ms") is not None and v.get("ridge12k_db") is not None) + ".")
    if any(v is not None for v in finals.values()):
        below = [k for k, v in finals.items() if v is not None and v < transfer_gate]
        if below:
            notes.append("Latest minimum T: " + ", ".join(f"{k} {v:+.3f}" for k, v in finals.items() if v is not None) + f"; below the trainer's ρ gate (T ≥ {transfer_gate:g}): {' and '.join(below)}.")
    if fams and not rt45_ok:
        notes.append("Receipts pre-date the RT-45 fix (F2 back-propagates through two of its own sentinel features): F2 transfer is not anti-Goodhart evidence.")
    n_utts = sorted({(tr.get("receipt") or {}).get("n_utts") for tr, _ in tracks if (tr.get("receipt") or {}).get("n_utts")})
    src = "; ".join(f"{letter}: {Path(tr['dir'] or tr['log'] or '?').name}" for tr, letter in tracks)
    tail = f"Source: trainer stdout + sentinel_receipt.json ({src})" + (f" · controller_dev, n = {n_utts[0]} utterances" if len(n_utts) == 1 else "")
    _footer(fig, "\n".join(notes + [tail]), c, fs, tools)
    if synthetic:
        _stamp(fig, c, fs, tools)

    audit = {
        "figure": "fig4", "theme": theme, "figsize_in": [fig_w, fig_h],
        "tracks": {letter: {"name": tr["name"], "arch": tr["arch"], "partition_sha256": tr.get("partition_sha256"), "evals": tr["evals"], "receipt_step": (tr.get("receipt") or {}).get("step")} for tr, letter in tracks},
        "extra_b": [{"name": tr["name"], "evals": tr["evals"]} for tr in extra_b],
        "final_t_min": finals, "matched_step": matched_step, "matched": matched, "transfer_gate": transfer_gate, "decay_threshold": decay_thr,
        "rt45_attested": rt45_ok, "partitions_match": len(set(parts.values())) <= 1, "notes": notes,
    }
    return _finish(fig, plt, c, Path(out), Path(png) if png else None, dpi, "fig4", tools, audit, Path(audit_path) if audit_path else None)


# ---------------------------------------------------------------------------
# Synthetic 30-engine roster (layout tests and previews only; stamped on every figure it feeds)
# ---------------------------------------------------------------------------

_SYN_HOST = "AMD Ryzen Threadripper PRO 3995WX 64-Cores"
# (engine_id, display_name, category, hardware_class, host_device, rtfx, native_sr, target composite)
_SYN_ROSTER: tuple[tuple[str, str, str, str, str, float | None, int, float], ...] = (
    ("real_human_jenny_l0_48k", "Real Human Jenny Studio L0 (48 kHz)", "real_human", "ground_truth", "Human Studio (48 kHz L0)", None, 48000, 0.118),
    ("real_human_hifitts_44k", "Real Human HiFi-TTS test-clean (44.1 kHz)", "real_human", "ground_truth", "Human Studio Multi-Speaker", None, 44100, 0.074),
    ("real_human_librittsr_24k", "Real Human LibriTTS-R dev-clean (24 kHz)", "real_human", "ground_truth", "Human Audiobook", None, 24000, 0.091),
    ("xsr_v6_0_0_int8", "XSR v6.0.0 (Pure-Rust INT8, 48 kHz)", "xsr", "cpu_1core", _SYN_HOST, 61.5, 48000, 0.152),
    ("xsr_v6_0_0_trackA_int8", "XSR v6.0.0 Track A (v5 graph + hvo6, INT8)", "xsr", "cpu_1core", _SYN_HOST, 55.2, 48000, 0.214),
    ("xsr_v5_0_0_int8", "XSR v5.0.0 (Pure-Rust INT8, 48 kHz)", "xsr", "cpu_1core", _SYN_HOST, 52.0, 48000, 0.402),
    ("xsr_v4_0_0", "XSR v4.0.0 (Pure-Rust INT8, 48 kHz)", "xsr", "cpu_1core", _SYN_HOST, 41.0, 48000, 0.655),
    ("xsr_v3_0_0", "XSR v3.0.0 (Pure-Rust INT8, 48 kHz)", "xsr", "cpu_1core", _SYN_HOST, 33.0, 48000, 0.581),
    ("kokoro_82m", "Kokoro-82M (INT8 ONNX CPU)", "oss_cpu", "cpu_1core", _SYN_HOST, 4.67, 24000, 0.268),
    ("kokoro_v1_sherpa", "Kokoro v0.19 FP32 (Sherpa-ONNX, 24 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.13, 24000, 0.281),
    ("matcha_vocos", "Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 12.5, 22050, 0.334),
    ("piper_amy_medium", "Piper en_US-amy-medium (VITS, 22.05 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 9.5, 22050, 0.471),
    ("piper_ryan_high", "Piper en_US-ryan-high (VITS, 22.05 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.56, 22050, 0.455),
    ("piper_vits", "Piper VITS lessac-medium (ONNX)", "oss_cpu", "cpu_1core", _SYN_HOST, 18.4, 22050, 0.489),
    ("coqui_vits_ljs", "Coqui VITS-LJSpeech (22.05 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.52, 22050, 0.398),
    ("vits_vctk_sherpa", "VITS-VCTK (Sherpa-ONNX, 22.05 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.58, 22050, 0.527),
    ("melotts", "MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.08, 44100, 0.436),
    ("mms_tts", "Facebook MMS-TTS eng (VITS, 16 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.79, 16000, 0.742),
    ("pocket_tts", "Kyutai Pocket-TTS (100M, 24 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 1.60, 24000, 0.312),
    ("silero_v3", "Silero TTS v3_en (48 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 2.93, 48000, 0.603),
    ("speecht5", "Microsoft SpeechT5 + HiFi-GAN (16 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 0.74, 16000, 0.688),
    ("supertonic_3", "Supertone Supertonic 3 (ONNX, 16k archive)", "oss_cpu", "cpu_1core", _SYN_HOST, 3.19, 44100, 0.357),
    ("kitten_nano", "KittenTTS Nano 0.1 (ONNX)", "oss_cpu", "cpu_1core", _SYN_HOST, 20.5, 24000, 0.566),
    ("phonon_31m", "Phonon-31M (ONNX)", "oss_cpu", "cpu_1core", _SYN_HOST, 35.9, 24000, 0.517),
    ("pivo_1_4m", "Pivo 1.4M (ONNX, 16 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 39.6, 16000, 0.823),
    ("nano_edge_v23", "Nano-Edge v23 (ONNX)", "oss_cpu", "cpu_1core", _SYN_HOST, 226.4, 24000, 0.934),
    ("f5_tts", "F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 0.006, 24000, 0.243),
    ("parler_mini_v1", "Parler-TTS Mini v1 (DAC Codec, 44.1 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 0.009, 44100, 0.492),
    ("bark_small", "Suno Bark Small (EnCodec LLM, 24 kHz)", "oss_cpu", "cpu_1core", _SYN_HOST, 0.019, 24000, 1.624),
    ("kokoro_82m_gpu", "Kokoro-82M (FP32 RTX 4090 GPU)", "oss_gpu", "gpu_cuda", "NVIDIA RTX 4090", 67.1, 24000, 0.259),
    ("soprano_1_1_gpu", "Soprano 1.1 80M (RTX 3090 GPU)", "oss_gpu", "gpu_cuda", "NVIDIA RTX 3090", 2.91, 32000, 0.377),
    ("qwen3_tts_06b_mlx", "Qwen3-TTS 0.6B (MLX Metal)", "oss_gpu", "gpu_metal", "Apple M4 Max (MLX)", 4.41, 24000, 0.226),
    ("xtts_v2_gpu", "XTTS-v2 (RTX 4090 GPU)", "oss_gpu", "gpu_cuda", "NVIDIA RTX 4090", 3.6, 24000, 0.341),
    ("cosyvoice2_pending", "CosyVoice 2 (pending rescore)", "oss_cpu", "cpu_1core", _SYN_HOST, 0.4, 24000, 0.3),
)
_SYN_WEIGHTS = {
    "term_tile": 0.10, "term_env_clock": 0.08, "term_cyc_clock": 0.06, "term_glottal_micro": 0.10, "term_onset_sharp": 0.08,
    "term_pct_bandpass": 0.10, "term_psht": 0.06, "term_midband_sharp": 0.06, "term_frication_air_mod": 0.08, "term_utmos": 0.14, "term_wer": 0.14,
}
_SYN_HELDOUT = ("term_tile", "term_utmos", "term_wer")
_SYN_MEASURED_ENERGY = ("xsr_v6_0_0_int8", "xsr_v6_0_0_trackA_int8", "kokoro_82m", "matcha_vocos", "piper_amy_medium", "piper_vits", "kitten_nano", "phonon_31m", "pocket_tts", "supertonic_3", "silero_v3")


def build_synthetic_leaderboard(seed: int = 20261210) -> dict[str, Any]:
    """A plausible 30-system `/v3` leaderboard (plus legacy XSR and pending rows that must never be drawn).

    Every number is simulated. The returned dict carries `"synthetic": true`, which stamps each figure.
    """
    rng = random.Random(seed)
    entries: list[dict[str, Any]] = []
    for eid, name, cat, hw, host, rtfx, sr, target in _SYN_ROSTER:
        pending = eid.endswith("_pending")
        # split the target composite over the 11 terms: a random sparse profile, humans mostly in onset / PCT
        prof = {k: (rng.random() ** 2.2) * w for k, w in _SYN_WEIGHTS.items()}
        for k in prof:
            if rng.random() < (0.55 if cat == "real_human" else 0.22):
                prof[k] = 0.0
        if cat in ("real_human", "xsr"):
            for k in ("term_tile", "term_env_clock", "term_cyc_clock", "term_psht", "term_midband_sharp"):
                prof[k] = 0.0
            prof["term_onset_sharp"] += 0.03
            prof["term_pct_bandpass"] += 0.04
            prof["term_utmos"] = 0.004 + 0.010 * rng.random()
            prof["term_wer"] = 0.003 + 0.008 * rng.random()
        tot = sum(prof.values()) or 1.0
        terms = {k: round(v / tot * target, 4) for k, v in prof.items()}
        score = round(sum(terms.values()), 4)
        held = round(sum(terms[k] for k in _SYN_HELDOUT) / sum(_SYN_WEIGHTS[k] for k in _SYN_HELDOUT), 4)
        half = 0.012 + 0.07 * score * (0.6 + 0.8 * rng.random())
        hhalf = 0.015 + 0.09 * held * (0.6 + 0.8 * rng.random())
        econ: dict[str, Any] | None = None
        if rtfx is not None:
            pwr_w, hr_usd = {"gpu_cuda": (190.0 if "4090" in host else 210.0, 1.006), "gpu_metal": (28.0, 0.650)}.get(hw, (10.0, 0.0445))
            if rtfx < 0.1:
                econ = {"economics_method": "modelled_assumed_platform_tdp_w", "energy_mj_per_audio_sec": None, "cost_usd_per_1m_chars": None,
                        "economics_note": f"Excluded (RT-6): rtfx_med={rtfx:.3f} < 0.1"}
            else:
                econ = {"economics_method": "modelled_assumed_platform_tdp_w", "energy_mj_per_audio_sec": round(pwr_w * 1000.0 / rtfx, 2),
                        "cost_usd_per_1m_chars": round((1_000_000.0 / (950.0 * 60.0)) / rtfx * hr_usd, 4), "economics_note": None}
                if eid in _SYN_MEASURED_ENERGY:
                    econ["measured_j_per_audio_s"] = round(4.6 / rtfx * (0.85 + 0.3 * rng.random()), 4)
        entries.append({
            "schema_version": "xsr.tts_benchmark_entry/v6", "engine_id": eid, "display_name": name, "category": cat,
            "rank_status": "pending_rescore" if pending else "ranked",
            "audio_format": {"native_sr_hz": sr, "archive_sr_hz": sr, "n_utts": 153 if "jenny" in eid else 100},
            "performance": {"hardware_class": hw, "host_device": host, "speed_host_cpu_model": host if hw == "cpu_1core" else None, "rtfx_med": rtfx, "threads": 1},
            "v6_super_loss": {
                "formula_version": "xsr.hpl_v6_superloss/v3", "formula_version_sha256": "0" * 64,
                "composite_score": None if pending else score,
                "composite_ci95": None if pending else [round(max(0.0, score - half), 4), round(score + half, 4)],
                "heldout_composite_score": None if pending else held,
                "heldout_ci95": None if pending else [round(max(0.0, held - hhalf), 4), round(held + hhalf, 4)],
                "term_breakdown": None if pending else terms,
            },
            "anti_goodhart_sentinel": {"excluded_from_training_target": True, "frozen_sentinel_p_human": round(0.1 + 0.5 * rng.random(), 4),
                                       "sentinel_out_of_sample": cat in ("real_human", "xsr"), "sentinel_eval_protocol": "synthetic"},
            "perceptual": {"utmos22_mean": round(4.35 - terms["term_utmos"] / 0.14 * 0.8, 3), "wer_pct": round(3.5 + terms["term_wer"] / 0.14 * 5.0, 2)},
            "provenance": {"scoring_mode": "v5_migrated_pending_wav_rescore" if pending else "waveform_measured", "git_sha": "0" * 40, "host_tag": "synthetic"},
            "economics": econ,
        })
    return {
        "schema_version": "xsr.tts_benchmark_leaderboard/v6", "synthetic": True,
        "formula_version": "xsr.hpl_v6_superloss/v3", "formula_version_sha256": "0" * 64,
        "formula_weights": dict(_SYN_WEIGHTS),
        "formula_spec": {"weights": dict(_SYN_WEIGHTS), "heldout_terms": list(_SYN_HELDOUT), "bootstrap": {"n_boot": 200}},
        "economics_model": {"commercial_api_refs_usd_per_1m_chars": {"openai_tts_1": 15.0}},
        "n_entries": len(entries), "entries": entries,
        "ranked_entries": [e for e in entries if e["rank_status"] == "ranked"],
    }


def write_synthetic_leaderboard(out_dir: str | Path, seed: int = 20261210) -> tuple[Path, Path]:
    """Write the synthetic leaderboard as `<out_dir>/synthetic_leaderboard_v6.{json,csv}`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lb = build_synthetic_leaderboard(seed)
    jp, cp = out / "synthetic_leaderboard_v6.json", out / "synthetic_leaderboard_v6.csv"
    jp.write_text(json.dumps(lb, indent=1) + "\n", encoding="utf-8")
    cols = ["engine_id", "display_name", "category", "rank_status", "hardware_class", "host_device", "speed_host_cpu_model", "n_utts", "rtfx_med",
            "v6_super_loss", "v6_super_loss_ci95_lo", "v6_super_loss_ci95_hi", "v6_super_loss_heldout", "v6_super_loss_heldout_ci95_lo",
            "v6_super_loss_heldout_ci95_hi", "utmos22_mean", "wer_pct", "frozen_sentinel_p_human"]
    with open(cp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in hero.rows_from_entries(lb["entries"]):
            w.writerow({
                "engine_id": r["engine_id"], "display_name": r["display_name"], "category": r["category"], "rank_status": r["rank_status"],
                "hardware_class": r["hardware_class"], "host_device": r["host_device"], "speed_host_cpu_model": r["speed_host_cpu_model"], "n_utts": r["n_utts"],
                "rtfx_med": r["x"], "v6_super_loss": r["y"], "v6_super_loss_ci95_lo": r["ci95_lo"], "v6_super_loss_ci95_hi": r["ci95_hi"],
                "v6_super_loss_heldout": r["held"], "v6_super_loss_heldout_ci95_lo": r["held_lo"], "v6_super_loss_heldout_ci95_hi": r["held_hi"],
                "utmos22_mean": r["utmos"], "wer_pct": r["wer"], "frozen_sentinel_p_human": r["frozen_sentinel_p_human"],
            })
    return jp, cp


def synthetic_tracks() -> tuple[dict[str, Any], dict[str, Any]]:
    """Simulated Track A / Track B runs in the trainers' own log format (for layout tests only)."""
    def _log(arch: str, rows: Sequence[tuple[int, float, float, str]]) -> str:
        lines = [f"[Stage1-v6] RT-33 Active/Frozen-Sentinel split ENABLED (partition_sha256={'ab' * 8 if arch == 'v5' else 'cd' * 8}...)"]
        for step, w1, ridge, t in rows:
            lines.append(f"  >>> [DEV L1 v6/{arch} step {step}] l1=0.1100 | ridge12k={ridge:+.2f}dB | clkS=0.0150/0.0180 | w1={w1:.2f}ms | jit=nan shim=nan hf=nan")
            lines.append(f"  >>> [SENTINEL controller_dev step {step}] T={t} anchor_l1=0.6400 (ok=True) rho=0.025 drops=0")
        return "\n".join(lines)

    def _receipt(step: int, vals: dict[str, float | None]) -> dict[str, Any]:
        return {"schema": "xsr.sentinel_receipt/v6", "step": step, "n_utts": 24,
                "families": {f: {"transfer_ratio": v, "reasons": ([f"transfer_ratio {v:.3f} < 0.3"] if v is not None and v < 0.3 else [])} for f, v in vals.items()}}

    a = parse_training_log(_log("v5", [(500, 23.0, -3.9, "None"), (1000, 20.5, -4.0, "-0.41"), (1500, 19.0, -4.1, "-0.62")]))[0]
    b = parse_training_log(_log("v6", [(500, 33.0, -3.8, "None"), (1000, 21.0, -4.0, "0.09"), (1500, 16.5, -4.3, "0.18"), (2000, 13.0, -4.5, "0.31")]))[0]
    track_a = {"name": "synthetic_track_a", "arch": "v5", "preset": None, "worker": None, "evals": a["evals"], "partition_sha256": "ab" * 32, "log": None, "dir": "synthetic_track_a",
               "receipt": _receipt(1500, {"F1": -0.2, "F2": -0.3, "F3": None, "F4": 0.1, "F5": 0.15, "F6": None, "F7": -0.62, "F8": None})}
    track_b = {"name": "synthetic_track_b", "arch": "v6", "preset": "NSF_VOCOS_48K_V6", "worker": None, "evals": b["evals"], "partition_sha256": "cd" * 32, "log": None, "dir": "synthetic_track_b",
               "receipt": _receipt(2000, {"F1": 0.35, "F2": 1.6, "F3": 0.9, "F4": 0.31, "F5": 0.33, "F6": None, "F7": 0.45, "F8": None})}
    return track_a, track_b


# ---------------------------------------------------------------------------
# Suite driver
# ---------------------------------------------------------------------------

def render_suite(
    lb: dict[str, Any] | None, out_dir: str | Path, *, png_dir: str | Path | None = None, audit_dir: str | Path | None = None,
    source: str = "leaderboard_v6_superloss.json", allow_preview_fallback: bool = False, only: Sequence[str] = ("fig1", "fig2", "fig3", "fig4"),
    track_a: dict[str, Any] | None = None, track_b: dict[str, Any] | None = None, extra_b: Sequence[dict[str, Any]] = (),
    hero_png: str | Path | None = None, dpi: int = 300, tracks_synthetic: bool = False, rt45_fixed: bool = False,
    include_crossfit_sentinel: bool = False, sentinel_loco_auc: float | None = None, allow_mixed_speed_hosts: bool = False,
) -> dict[str, dict[str, Any]]:
    """Render the requested figures. Returns `{fig: audit}`; each audit is also written as JSON when `audit_dir` is set."""
    out_dir, png_dir = Path(out_dir), Path(png_dir) if png_dir else Path(out_dir)
    adir = Path(audit_dir) if audit_dir else None
    audits: dict[str, dict[str, Any]] = {}

    def _paths(fig: str) -> tuple[Path, Path, Path | None]:
        stem = FIG_STEMS[fig]
        png_stem = FIG1_PREVIEW_STEM if fig == "fig1" else stem
        return out_dir / f"{stem}.pdf", png_dir / f"{png_stem}.png", (adir / f"{stem}.audit.json") if adir else None

    if lb is not None:
        if "fig1" in only:
            rows = hero.rows_from_entries(lb.get("entries") or [])
            prov = _provenance_from_lb(lb, source)
            pdf, png, ap = _paths("fig1")
            common = dict(csv_label=source, allow_preview_fallback=allow_preview_fallback, provenance=prov,
                          include_crossfit_sentinel=include_crossfit_sentinel, sentinel_loco_auc=sentinel_loco_auc,
                          allow_mixed_speed_hosts=allow_mixed_speed_hosts)
            audits["fig1"] = _strip(hero.render_hero(rows, "light", pdf, audit_path=ap, **common))
            audits["fig1_png"] = _strip(hero.render_hero(rows, "light", png, dpi=dpi, **common))
            if hero_png is not None:
                hp = Path(hero_png)
                audits["hero"] = _strip(hero.render_hero(rows, "dark", hp, dpi=dpi, audit_path=(adir / f"{hp.stem}.audit.json") if adir else None, **common))
        if "fig2" in only:
            pdf, png, ap = _paths("fig2")
            audits["fig2"] = plot_fig2_physiology(lb, pdf, png=png, dpi=dpi, allow_preview_fallback=allow_preview_fallback, source=source, audit_path=ap)
        if "fig3" in only:
            pdf, png, ap = _paths("fig3")
            audits["fig3"] = plot_fig3_energy(lb, pdf, png=png, dpi=dpi, allow_preview_fallback=allow_preview_fallback, source=source, audit_path=ap)
    if "fig4" in only and (track_a or track_b):
        pdf, png, ap = _paths("fig4")
        audits["fig4"] = plot_fig4_ablation(track_a, track_b, pdf, extra_b=extra_b, png=png, dpi=dpi, synthetic=tracks_synthetic, rt45_fixed=rt45_fixed, audit_path=ap)
    return audits


def _strip(audit: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in audit.items() if k != "placements"}


def _provenance_from_lb(lb: dict[str, Any], source: str) -> dict[str, Any]:
    spec = lb.get("formula_spec") or {}
    commits: list[str] = []
    for e in lb.get("entries") or []:
        s = str((e.get("provenance") or {}).get("git_sha") or "")
        if s and e.get("rank_status", "ranked") == "ranked" and s not in commits:
            commits.append(s)
    return {
        "formula_version": lb.get("formula_version"), "formula_version_sha256": lb.get("formula_version_sha256"),
        "scorer_commits": commits, "weights": lb.get("formula_weights") or spec.get("weights"),
        "heldout_terms": spec.get("heldout_terms"), "bootstrap_n": (spec.get("bootstrap") or {}).get("n_boot"),
        "synthetic": bool(lb.get("synthetic")), "per_engine": {}, "source": source,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaderboard", default="benchmarks/v6/summary/leaderboard_v6_superloss.json")
    ap.add_argument("--out-dir", default="docs/paper/figures", help="Vector PDFs")
    ap.add_argument("--png-dir", default="docs/plots/v6", help="300 DPI PNG previews")
    ap.add_argument("--hero-png", default=None, help="Also render the dark README hero PNG (12 x 7.2 in) to this path")
    ap.add_argument("--audit-dir", default=None, help="Write one <stem>.audit.json per figure (what was drawn, label boxes)")
    ap.add_argument("--only", default="fig1,fig2,fig3,fig4", help="Comma-separated subset of fig1,fig2,fig3,fig4")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--allow-preview-fallback", action="store_true", help="Pre-release dry run without an xsr_v6_* row: draws NO XSR point (default: fail closed, RT-7)")
    ap.add_argument("--allow-mixed-speed-hosts", action="store_true", help="Preview only: draw Figure 1 even though its CPU rows were measured on different CPU models (default: fail closed, RT-51)")
    ap.add_argument("--track-a-dir", default=None, help="Track A run dir (v5 frozen graph + hvo6)")
    ap.add_argument("--track-a-log", default=None, help="Trainer stdout for Track A (a multi-phase pipeline log is fine)")
    ap.add_argument("--track-b-dir", default=None, help="Track B run dir (NSF_VOCOS_48K_V6 + hvo6)")
    ap.add_argument("--track-b-log", default=None)
    ap.add_argument("--track-b2-dir", default=None, help="Optional second Track B worker, drawn as a thin companion line")
    ap.add_argument("--track-b2-log", default=None)
    ap.add_argument("--rt45-fixed", action="store_true", help="Receipts post-date the RT-45 F2 sentinel-leak fix (drops the caveat). Only after red-team sign-off.")
    ap.add_argument("--include-crossfit-sentinel", action="store_true", help="RT-40: see plot_v6_hero.py. Only after red-team sign-off.")
    ap.add_argument("--sentinel-receipt", default=None)
    ap.add_argument("--synthetic-preview", default=None, metavar="DIR", help="Ignore --leaderboard and render all figures from the simulated 30-system roster into DIR")
    args = ap.parse_args()
    only = tuple(s.strip() for s in args.only.split(",") if s.strip())

    track_a = load_track(args.track_a_dir, log=args.track_a_log, arch="v5", name="Track A")
    track_b = load_track(args.track_b_dir, log=args.track_b_log, arch="v6", name="Track B")
    track_b2 = load_track(args.track_b2_dir, log=args.track_b2_log, arch="v6", name="Track B worker 2") if (args.track_b2_dir or args.track_b2_log) else None
    auc = None
    if args.include_crossfit_sentinel:
        if not args.sentinel_receipt:
            raise SystemExit("RT-40: --include-crossfit-sentinel requires --sentinel-receipt")
        auc = hero.read_sentinel_loco_auc(args.sentinel_receipt)

    if args.synthetic_preview:
        out = Path(args.synthetic_preview)
        jp, _ = write_synthetic_leaderboard(out)
        tracks_syn = not (track_a or track_b)
        if tracks_syn:
            track_a, track_b = synthetic_tracks()
        audits = render_suite(
            load_leaderboard(jp), out, png_dir=out, audit_dir=out / "audit", source=jp.name, only=only, track_a=track_a, track_b=track_b,
            extra_b=[track_b2] if track_b2 else (), hero_png=out / "hero_v6_superloss_speed_dark.png", dpi=args.dpi, tracks_synthetic=tracks_syn,
            rt45_fixed=args.rt45_fixed, include_crossfit_sentinel=args.include_crossfit_sentinel, sentinel_loco_auc=auc,
            allow_mixed_speed_hosts=args.allow_mixed_speed_hosts,
        )
    else:
        lb_path = Path(args.leaderboard)
        lb = load_leaderboard(lb_path) if lb_path.is_file() and set(only) & {"fig1", "fig2", "fig3"} else None
        audits = render_suite(
            lb, args.out_dir, png_dir=args.png_dir, audit_dir=args.audit_dir, source=str(lb_path), allow_preview_fallback=args.allow_preview_fallback,
            only=only, track_a=track_a, track_b=track_b, extra_b=[track_b2] if track_b2 else (), hero_png=args.hero_png, dpi=args.dpi,
            rt45_fixed=args.rt45_fixed, include_crossfit_sentinel=args.include_crossfit_sentinel, sentinel_loco_auc=auc,
            allow_mixed_speed_hosts=args.allow_mixed_speed_hosts,
        )
    for name, a in audits.items():
        print(f"[plot_v6_paper_suite] {name}: {a.get('out')}" + (f" (+ {a['png']})" if a.get("png") else "") + (f" · label overlaps {a['label_overlaps']}" if "label_overlaps" in a else ""))
    if not audits:
        print("[plot_v6_paper_suite] nothing rendered (no leaderboard and no training track found)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
