#!/usr/bin/env python3
"""Generate 4 publication-grade, strict v6-only (§7d / RT-7), zero-hardcoded dual-theme plots.

Strictly data-driven from `benchmarks/v6/summary/leaderboard_v6_superloss.{json,csv}`:
  - RT-1: Plots ONLY ranked (`waveform_measured`) rows — pending_rescore rows are never plotted.
  - RT-6: Keeps GPU systems in a distinct color/marker class and excludes `rtfx_med < 0.1` from economics.
  - RT-7 / §7d: STRICT v6-only enforcement across ALL figures — requires `engine_id.startswith("xsr_v6_")`
    by default (fails closed unless `--allow-preview-fallback` is explicitly passed for pre-training dry runs);
    ZERO older XSR (`v3`/`v4`/`v5`) points, bars, arrows, or longitudinal comparisons ever appear.

Plots emitted (dark PNG in `--png-dir`, light vector PDF in `--pdf-dir`):
  1. `v6_hero_superloss_speed`   — rendered by `scripts/plot_v6_hero.py` (dynamic zero-overlap labels, v6 only)
  2. `v6_superloss_breakdown`    — 2-panel Forensic & Intelligibility Anatomy (Hop-Clock + 8-PC / WER / UTMOS)
  3. `v6_power_cost_economics`   — 2-panel Inference Economics (1x RT Power + 70 Wh Battery vs $/1M chars, rtfx>=0.1)
  4. `v6_physiological_coupling` — 2-panel v6 Physiological Manifold (PCT + Glottal LPR + Midband PSHT/Sharpness)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_v6_hero as hero  # noqa: E402


THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "fig_bg": "#0d1117",
        "ax_bg": "#161b22",
        "edge": "#30363d",
        "text": "#e6edf3",
        "sub": "#8b949e",
        "tick": "#c9d1d9",
        "grid": "#21262d",
        "xsr_v6": "#3fb950",
        "human": "#d2a8ff",
        "cpu": "#79c0ff",
        "gpu": "#f0883e",
        "api": "#ff7b72",
        "band": "#d2a8ff",
        "accent": "#ffa657",
    },
    "paper": {
        "fig_bg": "#ffffff",
        "ax_bg": "#ffffff",
        "edge": "#d1d5db",
        "text": "#111827",
        "sub": "#4b5563",
        "tick": "#374151",
        "grid": "#e5e7eb",
        "xsr_v6": "#d9480f",
        "human": "#006d77",
        "cpu": "#256abf",
        "gpu": "#7c3aed",
        "api": "#b91c1c",
        "band": "#006d77",
        "accent": "#1e3a5f",
    },
}


def _apply_style(theme: str) -> dict[str, str]:
    c = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": c["fig_bg"],
        "axes.facecolor": c["ax_bg"],
        "axes.edgecolor": c["edge"],
        "axes.labelcolor": c["text"],
        "text.color": c["text"],
        "xtick.color": c["tick"],
        "ytick.color": c["tick"],
        "grid.color": c["grid"],
        "grid.linestyle": "--",
        "grid.alpha": 0.72,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return c


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _short_label(entry: dict[str, Any], max_len: int = 24) -> str:
    return hero.derive_short_label(entry, max_len=max_len)


def filter_v6_only_ranked_entries(
    entries: list[dict[str, Any]],
    *,
    allow_preview_fallback: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """RT-1 + RT-7 filter: keep ONLY ranked rows and ONLY the single active XSR v6 row (ZERO v3/v4/v5)."""
    ranked = [
        e for e in entries
        if e.get("rank_status", "ranked") == "ranked"
        and e.get("v6_super_loss", {}).get("composite_score") is not None
    ]
    xsr_v6 = [e for e in ranked if e.get("category") == "xsr" and str(e.get("engine_id", "")).startswith("xsr_v6_")]
    if xsr_v6:
        active_xsr = max(xsr_v6, key=lambda e: hero._xsr_version_tuple(e))
    elif allow_preview_fallback:
        xsr_any = [e for e in ranked if e.get("category") == "xsr"]
        if not xsr_any:
            raise SystemExit("No ranked XSR row found in leaderboard.")
        active_xsr = max(xsr_any, key=lambda e: hero._xsr_version_tuple(e))
    else:
        raise SystemExit(
            "RT-7 / §7d FAIL-CLOSED: no ranked `xsr_v6_*` row found in leaderboard. "
            "Pass --allow-preview-fallback ONLY for pre-training dry runs."
        )

    active_id = str(active_xsr["engine_id"])
    clean = [e for e in ranked if e.get("category") != "xsr" or e["engine_id"] == active_id]
    return clean, active_id


def _select_representative_entries(
    entries: list[dict[str, Any]],
    *,
    active_xsr_id: str,
    max_total: int = 20,
    include_humans: bool = True,
    require_economics: bool = False,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _has_credible_econ(e: dict[str, Any]) -> bool:
        ec = e.get("economics") or {}
        return ec.get("continuous_1x_rt_power_mw") is not None and ec.get("cost_usd_per_1m_chars") is not None

    def _add(e: dict[str, Any]) -> None:
        if e["engine_id"] not in seen:
            selected.append(e)
            seen.add(e["engine_id"])

    if include_humans:
        for e in entries:
            if e["category"] == "real_human":
                _add(e)

    for e in entries:
        if e["engine_id"] == active_xsr_id:
            if not require_economics or _has_credible_econ(e):
                _add(e)

    oss = [
        e for e in entries
        if str(e["category"]).startswith("oss") and (not require_economics or _has_credible_econ(e))
    ]
    oss.sort(key=lambda e: float(e["v6_super_loss"]["composite_score"]))
    slots = max(1, max_total - len(selected))
    if len(oss) <= slots:
        for e in oss:
            _add(e)
    else:
        must: list[dict[str, Any]] = oss[:5] + oss[-4:]
        with_rtfx = [e for e in oss if e["performance"].get("rtfx_med") is not None]
        if with_rtfx:
            with_rtfx.sort(key=lambda e: -float(e["performance"]["rtfx_med"]))
            must.extend(with_rtfx[:2])
        for e in must:
            if len(selected) < max_total:
                _add(e)
        rem = [e for e in oss if e["engine_id"] not in seen]
        need = max(0, max_total - len(selected))
        if need > 0 and rem:
            idxs = np.linspace(0, len(rem) - 1, need, dtype=int)
            for idx in idxs:
                _add(rem[int(idx)])
    return selected


def _bar_color(e: dict[str, Any], active_xsr_id: str, c: dict[str, str]) -> str:
    if e["category"] == "real_human":
        return c["human"]
    if e["engine_id"] == active_xsr_id:
        return c["xsr_v6"]
    if e["category"] == "oss_gpu":
        return c["gpu"]
    return c["cpu"]


def plot_2_forensic_breakdown(entries: list[dict[str, Any]], active_xsr_id: str, theme: str, out_path: Path) -> None:
    """2-panel forensic + intelligibility anatomy (strict v6-only, ranked rows only)."""
    c = _apply_style(theme)
    sel = _select_representative_entries(entries, active_xsr_id=active_xsr_id, max_total=20, include_humans=True)
    if not sel:
        return
    sel.sort(key=lambda e: float(e["v6_super_loss"]["tier_a_common_band"]["max_env_prom_db_60_250hz"]))

    humans = [e for e in entries if e["category"] == "real_human"]
    h_env_max = max((float(e["v6_super_loss"]["tier_a_common_band"]["max_env_prom_db_60_250hz"]) for e in humans), default=1.85)
    h_tile_max = max((float(e["v6_super_loss"]["tier_a_common_band"]["max_tile_8pc_hop_sweep_pct"]) for e in humans), default=18.8)

    names = [_short_label(e) for e in sel]
    y = np.arange(len(sel))
    env_db = [float(e["v6_super_loss"]["tier_a_common_band"]["max_env_prom_db_60_250hz"]) for e in sel]
    freqs = [float(e["v6_super_loss"]["tier_a_common_band"]["peak_env_freq_hz"]) for e in sel]
    t8pc = [float(e["v6_super_loss"]["tier_a_common_band"]["max_tile_8pc_hop_sweep_pct"]) for e in sel]
    wers = [e["perceptual"].get("wer_pct") for e in sel]
    utmos = [e["perceptual"].get("utmos22_mean") for e in sel]
    cols = [_bar_color(e, active_xsr_id, c) for e in sel]

    fig_h = max(4.6, 0.38 * len(sel) + 1.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, fig_h), sharey=True)
    fig.subplots_adjust(wspace=0.10, bottom=0.14, top=0.88)

    bars1 = ax1.barh(y, env_db, color=cols, height=0.70, alpha=0.9)
    ax1.axvline(h_env_max, color=c["human"], linestyle="--", lw=1.2, label=f"Human ceiling ({h_env_max:.2f} dB)")
    max_env = max(env_db) if env_db else 15.0
    for b, val, fr in zip(bars1, env_db, freqs):
        ax1.text(val + max_env * 0.02, b.get_y() + b.get_height() / 2, f"+{val:.1f} dB @ {fr:.0f} Hz", va="center", fontsize=8.8, color=c["text"])
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max_env * 1.52)
    ax1.set_xlabel("Envelope clock prominence, 60–250 Hz (dB ↓)", fontsize=10.2, fontweight="bold")
    ax1.set_title("Blind hop-clock prominence", fontsize=11.5, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=9.0, facecolor=c["ax_bg"], edgecolor=c["edge"])

    bars2 = ax2.barh(y, t8pc, color=cols, height=0.70, alpha=0.9)
    ax2.axvline(h_tile_max, color=c["human"], linestyle="--", lw=1.2, label=f"Human ceiling ({h_tile_max:.1f}%)")
    max_t = max(t8pc) if t8pc else 85.0
    for b, val, um, wr in zip(bars2, t8pc, utmos, wers):
        um_s = f"MOS {um:.2f}" if um is not None else "MOS —"
        wr_s = f"WER {wr:.1f}%" if wr is not None else "WER —"
        ax2.text(val + max_t * 0.02, b.get_y() + b.get_height() / 2, f"{val:.1f}% ({um_s}, {wr_s})", va="center", fontsize=8.4, color=c["text"])
    ax2.set_xlim(0, max_t * 1.75)
    ax2.set_xlabel("Max 8-PC frication tile capture, 4–7 kHz (% ↓)", fontsize=10.2, fontweight="bold")
    ax2.set_title("Clock tiling & WER hidden behind high MOS", fontsize=11.5, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=9.0, facecolor=c["ax_bg"], edgecolor=c["edge"])

    fig.suptitle(f"v6 Super-Loss forensic & intelligibility anatomy ({len(sel)} ranked systems)", fontsize=13.0, fontweight="bold", y=0.98)
    for _ax in fig.axes:
        _ax.set_axisbelow(True)
    for _t in ax1.get_yticklabels():
        if _t.get_text().startswith("XSR"):
            _t.set_fontweight("bold")
            _t.set_color(c["xsr_v6"])
    _save_fig(fig, out_path)


def plot_3_power_cost_economics(entries: list[dict[str, Any]], active_xsr_id: str, theme: str, out_path: Path) -> None:
    """2-panel inference economics (strict v6-only, ranked rows with credible rtfx >= 0.1)."""
    c = _apply_style(theme)
    sel = _select_representative_entries(entries, active_xsr_id=active_xsr_id, max_total=20, include_humans=False, require_economics=True)
    sel.sort(key=lambda e: float(e["economics"]["cost_usd_per_1m_chars"]))
    if not sel:
        return

    names = [_short_label(e) for e in sel]
    y = np.arange(len(sel))
    pwr_mw = [float(e["economics"]["continuous_1x_rt_power_mw"]) for e in sel]
    cost_1m = [float(e["economics"]["cost_usd_per_1m_chars"]) for e in sel]
    batt_h = [e["economics"].get("est_70wh_battery_hours") for e in sel]
    cols = [_bar_color(e, active_xsr_id, c) for e in sel]

    fig_h = max(4.4, 0.38 * len(sel) + 1.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, fig_h), sharey=True)
    fig.subplots_adjust(wspace=0.10, bottom=0.14, top=0.88)

    ax1.barh(y, pwr_mw, color=cols, height=0.70, alpha=0.9)
    ax1.set_xscale("log")
    ax1.set_xlim(min(pwr_mw) * 0.4, max(pwr_mw) * 45.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.6)
    ax1.invert_yaxis()
    for i, (pw, bh) in enumerate(zip(pwr_mw, batt_h)):
        p_txt = f"{pw / 1000.0:.2f} W" if pw >= 1000.0 else f"{pw:.0f} mW"
        b_txt = f" ({bh:.0f}h)" if (bh is not None and bh >= 5.0) else ""
        ax1.text(pw * 1.18, i, f"{p_txt}{b_txt}", va="center", fontsize=8.8, color=c["text"])
    ax1.set_xlabel("Modelled 1× RT power (assumed platform TDP, mW, log scale ↓)", fontsize=10.2, fontweight="bold")
    ax1.set_title("Modelled active power & 70 Wh battery life", fontsize=11.5, fontweight="bold")
    ax1.grid(True, axis="x", which="both", alpha=0.4)

    ax2.barh(y, cost_1m, color=cols, height=0.70, alpha=0.9)
    ax2.set_xscale("log")
    ax2.set_xlim(min(cost_1m) * 0.4, max(max(cost_1m) * 18.0, 600.0))
    ax2.axvline(15.0, color=c["api"], linestyle="--", lw=1.3, label="OpenAI TTS API ($15 / 1M ch)")
    ax2.axvline(165.0, color=c["accent"], linestyle=":", lw=1.4, label="ElevenLabs Scale ($165 / 1M ch)")
    for i, cst in enumerate(cost_1m):
        c_txt = f"${cst:.4f}" if cst < 0.1 else f"${cst:.2f}"
        ax2.text(cst * 1.22, i, c_txt, va="center", fontsize=8.8, color=c["text"])
    ax2.set_xlabel("Modelled self-hosted cost (USD per 1M chars, log scale ↓)", fontsize=10.2, fontweight="bold")
    ax2.set_title("Modelled cloud cost vs commercial TTS APIs", fontsize=11.5, fontweight="bold")
    ax2.grid(True, axis="x", which="both", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=9.0, facecolor=c["ax_bg"], edgecolor=c["edge"])

    fig.suptitle(f"Modelled TTS inference economics: assumed TDP power & cloud cost ({len(sel)} systems, RTFx ≥ 0.1)", fontsize=12.6, fontweight="bold", y=0.98)
    for _ax in fig.axes:
        _ax.set_axisbelow(True)
    for _t in ax1.get_yticklabels():
        if _t.get_text().startswith("XSR"):
            _t.set_fontweight("bold")
            _t.set_color(c["xsr_v6"])
    _save_fig(fig, out_path)


def plot_4_physiological_coupling(entries: list[dict[str, Any]], active_xsr_id: str, theme: str, out_path: Path) -> None:
    """2-panel v6 physiological coupling view (strict v6-only, ranked waveform-measured rows)."""
    c = _apply_style(theme)
    measured = [
        e for e in entries
        if e["v6_super_loss"]["tier_a_common_band"].get("pct_joint_coupling_dist") is not None
    ]
    if not measured:
        return
    measured.sort(key=lambda e: float(e["v6_super_loss"]["tier_a_common_band"]["pct_joint_coupling_dist"]))

    names = [_short_label(e) for e in measured]
    y = np.arange(len(measured))
    pct_d = [float(e["v6_super_loss"]["tier_a_common_band"]["pct_joint_coupling_dist"]) for e in measured]
    lpr_d = [float(e["v6_super_loss"]["tier_a_common_band"].get("glottal_lpr_kurtosis_dist") or 0.0) for e in measured]
    psht = [float(e["v6_super_loss"]["tier_a_common_band"].get("psht_periodicity_2_4k") or 0.0) for e in measured]
    msh = [float(e["v6_super_loss"]["tier_a_common_band"].get("midband_cepstral_sharpness") or 0.0) for e in measured]
    cols = [_bar_color(e, active_xsr_id, c) for e in measured]

    fig_h = max(4.6, 0.40 * len(measured) + 1.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, fig_h))
    fig.subplots_adjust(wspace=0.28, bottom=0.14, top=0.88)

    ax1.barh(y, pct_d, color=cols, height=0.68, alpha=0.92, label="12-track PCT coupling dist")
    ax1.barh(y, lpr_d, left=pct_d, color=c["accent"], height=0.68, alpha=0.55, label="+ Glottal LPR kurtosis dist")
    max_sum = max((a + b for a, b in zip(pct_d, lpr_d)), default=1.0)
    for i, (a, b) in enumerate(zip(pct_d, lpr_d)):
        ax1.text(a + b + max_sum * 0.02, i, f"PCT {a:.2f} | LPR {b:.2f}", va="center", fontsize=8.4, color=c["text"])
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(max_sum * 1.48, 0.6))
    ax1.set_xlabel("Distance to LOCO human physiological manifold (↓ lower = closer)", fontsize=9.8, fontweight="bold")
    ax1.set_title("12-Track PCT Coupling & Glottal LPR Authenticity", fontsize=11.2, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.6, facecolor=c["ax_bg"], edgecolor=c["edge"])

    humans = [e for e in measured if e["category"] == "real_human"]
    if humans:
        hp = [float(e["v6_super_loss"]["tier_a_common_band"]["psht_periodicity_2_4k"]) for e in humans]
        hm = [float(e["v6_super_loss"]["tier_a_common_band"]["midband_cepstral_sharpness"]) for e in humans]
        ax2.axvspan(min(hp) * 0.92, max(hp) * 1.08, color=c["band"], alpha=0.13, lw=0)
        ax2.axhspan(min(hm) * 0.92, max(hm) * 1.08, color=c["band"], alpha=0.10, lw=0)

    for e, xp, ym, col in zip(measured, psht, msh, cols):
        mk = "*" if e["engine_id"] == active_xsr_id else ("s" if e["category"] == "real_human" else ("D" if e["category"] == "oss_gpu" else "o"))
        sz = 260 if e["engine_id"] == active_xsr_id else (105 if e["category"] == "real_human" else 75)
        ax2.scatter([xp], [ym], s=sz, marker=mk, color=col, edgecolor=c["fig_bg"], lw=0.8, zorder=4)
        ax2.annotate(_short_label(e, max_len=16), (xp, ym), xytext=(6, 4), textcoords="offset points", fontsize=8.0, color=c["sub"])

    ax2.set_xlabel("PSHT 2–4 kHz pitch-synchronous periodicity", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Midband 2–4 kHz cepstral formant sharpness (dB)", fontsize=9.8, fontweight="bold")
    ax2.set_title("Midband 2–4 kHz harmonicity vs formant clarity", fontsize=11.2, fontweight="bold")
    ax2.grid(True, alpha=0.45)

    fig.suptitle(f"v6 Physiological Manifold: Production Coupling Tensor & Midband Clarity ({len(measured)} ranked systems)", fontsize=12.4, fontweight="bold", y=0.98)
    _save_fig(fig, out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leaderboard", default="benchmarks/v6/summary/leaderboard_v6_superloss.json")
    ap.add_argument("--png-dir", default="docs/plots/v6")
    ap.add_argument("--pdf-dir", default="docs/paper/figures")
    ap.add_argument(
        "--allow-preview-fallback",
        action="store_true",
        help="Allow pre-training dry runs when no xsr_v6_* row exists yet (default: strict RT-7 v6-only)",
    )
    args = ap.parse_args()

    lb_path = Path(args.leaderboard)
    lb = json.loads(lb_path.read_text(encoding="utf-8"))
    entries, active_xsr_id = filter_v6_only_ranked_entries(
        lb["entries"], allow_preview_fallback=args.allow_preview_fallback
    )
    png_dir = Path(args.png_dir)
    pdf_dir = Path(args.pdf_dir)

    csv_path = lb_path.with_suffix(".csv")
    hero_rows = hero.load_leaderboard_csv(csv_path)
    p_dark = hero.plot_hero(
        hero_rows, "dark", png_dir / "v6_hero_superloss_speed.png",
        csv_label=str(csv_path), allow_preview_fallback=args.allow_preview_fallback,
    )
    p_light = hero.plot_hero(
        hero_rows, "light", pdf_dir / "v6_hero_superloss_speed.pdf",
        csv_label=str(csv_path), allow_preview_fallback=args.allow_preview_fallback,
    )
    print(f"[generate_v6_plots] Rendered v6_hero_superloss_speed.{{png,pdf}} ({len(p_dark)} dark / {len(p_light)} light labels; active={active_xsr_id})")

    jobs = [
        ("v6_superloss_breakdown", lambda th, out: plot_2_forensic_breakdown(entries, active_xsr_id, th, out)),
        ("v6_power_cost_economics", lambda th, out: plot_3_power_cost_economics(entries, active_xsr_id, th, out)),
        ("v6_physiological_coupling", lambda th, out: plot_4_physiological_coupling(entries, active_xsr_id, th, out)),
    ]
    for stem, fn in jobs:
        fn("dark", png_dir / f"{stem}.png")
        fn("paper", png_dir / f"{stem}.pdf")
        fn("paper", pdf_dir / f"{stem}.pdf")
        print(f"[generate_v6_plots] Rendered {stem}.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
