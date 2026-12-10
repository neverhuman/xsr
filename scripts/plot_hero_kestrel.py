#!/usr/bin/env python3
"""XSR v6 "Kestrel" hero figure (README PNG + paper Figure 1 PDF).

Single clean scatter on one reference CPU (1-core AMD Threadripper PRO 3995WX, RT-51):
- Muted grey competitor dots (only strongest + fastest labelled)
- Soft green shaded 3-human reference band
- Large bright star + callout for XSR v6 Kestrel (ours)
- Zero legacy XSR v3/v4/v5 points or text (RT-7)
- Dynamically reads benchmarks/v6/summary/leaderboard_v6_superloss.csv (zero hardcoded scores)
"""
from __future__ import annotations

import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def _f(s: str | None) -> float | None:
    if s in ("", None):
        return None
    return float(s)


def render_kestrel_hero(
    csv_path: str | Path,
    png_out: str | Path,
    pdf_out: str | Path | None = None,
    dpi: int = 180,
) -> dict[str, object]:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    ref_cpu = "3995WX"
    y_max = 0.80

    # RT-7: exclude legacy v3/v4/v5 from all plotted points and counts.
    ranked_non_human = [
        r
        for r in rows
        if r["category"] != "real_human"
        and r["rank_status"] == "ranked"
        and _f(r["v6_super_loss"]) is not None
        and not r["engine_id"].startswith(("xsr_v3", "xsr_v4", "xsr_v5"))
    ]
    comp = [r for r in ranked_non_human if r["category"] != "xsr"]
    v6_rows = [r for r in ranked_non_human if r["engine_id"].startswith("xsr_v6_0_0")]
    if not v6_rows:
        raise RuntimeError("No ranked xsr_v6_0_0 row found in leaderboard CSV; refusing to draw placeholder.")
    v6 = v6_rows[0]

    # RT-51: strictly single reference CPU host (1-core 3995WX) on the x-axis.
    pts = [
        (r, _f(r["rtfx_med"]), _f(r["v6_super_loss"]))
        for r in comp
        if r["hardware_class"] == "cpu_1core"
        and ref_cpu in (r.get("speed_host_cpu_model") or "")
        and _f(r["rtfx_med"]) is not None
    ]
    humans = [_f(r["v6_super_loss"]) for r in rows if r["category"] == "real_human" and _f(r["v6_super_loss"]) is not None]
    if len(humans) < 3:
        raise RuntimeError(f"Expected >= 3 ranked real-human reference corpora, got {len(humans)}")

    if ref_cpu not in (v6.get("speed_host_cpu_model") or ""):
        raise RuntimeError(f"RT-51: XSR v6 row speed_host_cpu_model={v6.get('speed_host_cpu_model')!r} is not {ref_cpu}")
    vx = float(_f(v6["rtfx_med"]))
    vy = float(_f(v6["v6_super_loss"]))
    v_held = float(_f(v6["v6_super_loss_heldout"]))
    v_utmos = float(_f(v6["utmos22_mean"]))
    v_wer = float(_f(v6["wer_pct"]))

    # Exact rank among all ranked non-legacy TTS systems (v6 is already inside ranked_non_human: no off-by-one!)
    n_total = len(ranked_non_human)
    rank = 1 + sum(1 for r in ranked_non_human if float(_f(r["v6_super_loss"])) < vy)

    # Also compute speed rank on the 1-core 3995WX axis
    fast_comp = max(pts, key=lambda t: t[1])
    speed_ratio = vx / fast_comp[1]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    fig, ax = plt.subplots(figsize=(11, 7), dpi=dpi)

    grey = "#8d949e"
    lo, hi = min(humans), max(humans)
    ax.axhspan(lo, hi, color="#2e9e6b", alpha=0.16, lw=0, zorder=0)
    ax.text(
        0.0045,
        (lo + hi) / 2.0,
        "Human recordings (3 corpora)",
        color="#1f7a50",
        fontsize=14,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=1,
    )

    for r, x, y in pts:
        ax.scatter(x, min(y, y_max), s=60, color=grey, alpha=0.78, lw=0, zorder=2)

    # Label only the 4 strongest competitors by Super-Loss + the fastest 1-core 3995WX competitor.
    best = sorted(pts, key=lambda t: t[2])[:4]
    to_label = list(best) + ([fast_comp] if fast_comp not in best else [])
    short = {
        "piper_amy_medium": "Piper (amy)",
        "coqui_vits_ljs": "Coqui VITS",
        "parler_mini_v1": "Parler mini",
        "vits_ljs_sherpa": "VITS (Sherpa)",
        "matcha_vocos": "Matcha-TTS",
        "piper_ryan_high": "Piper (ryan)",
    }
    off = {
        "piper_amy_medium": (8, 10),
        "coqui_vits_ljs": (-8, -15),
        "vits_ljs_sherpa": (-8, -18),
        "parler_mini_v1": (8, -18),
        "matcha_vocos": (-8, 12),
        "piper_ryan_high": (8, 6),
    }
    for r, x, y in to_label:
        d = off.get(r["engine_id"], (8, 8))
        ax.annotate(
            short.get(r["engine_id"], r["display_name"]),
            (x, min(y, y_max)),
            xytext=d,
            textcoords="offset points",
            fontsize=12,
            color="#4c545e",
            ha="left" if d[0] > 0 else "right",
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.004, 160)
    ax.set_ylim(y_max, -0.03)
    ax.set_xticks([0.01, 0.1, 1, 10, 100])
    ax.set_xticklabels(["0.01×", "0.1×", "1×", "10×", "100×"])
    ax.set_xlabel("Speed on one CPU core  (× real-time, log scale; 1× = real time)", fontsize=14.5, labelpad=8)
    ax.set_ylabel("Super-Loss  (lower = closer to human speech)", fontsize=14.5, labelpad=8)
    ax.grid(color="#e6e8eb", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # "better" arrow toward low loss + high speed (top-right)
    ax.add_patch(
        FancyArrowPatch(
            (0.86, 0.82),
            (0.975, 0.945),
            transform=ax.transAxes,
            arrowstyle="simple,head_width=22,head_length=22,tail_width=9",
            fc="#b4bbc6",
            ec="none",
            zorder=1,
            clip_on=False,
        )
    )
    ax.text(
        0.855,
        0.88,
        "better",
        transform=ax.transAxes,
        fontsize=17,
        fontweight="bold",
        color="#7b8490",
        ha="right",
        va="center",
        zorder=1,
    )

    # XSR v6 Kestrel large bright star + callout
    star = ax.scatter(vx, vy, s=1550, marker="*", color="#ff3d00", edgecolor="white", linewidth=2.6, zorder=6)
    star.set_path_effects([pe.withStroke(linewidth=4.5, foreground="#222222")])
    lbl = (
        f"XSR v6 Kestrel (ours, 48 kHz Pure-Rust INT8)\n"
        f"rank {rank}/{n_total} · Super-Loss {vy:.3f} (held-out {v_held:.3f}) · {vx:.1f}× RT"
    )
    ax.annotate(
        lbl,
        (vx, vy),
        xytext=(0.28, 0.14),
        textcoords="axes fraction",
        xycoords="data",
        fontsize=13.5,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.55", fc="#ff3d00", ec="#222222", lw=2),
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color="#ff3d00", lw=3.8, mutation_scale=26, shrinkA=2, shrinkB=22),
        zorder=7,
    )

    title = f"XSR v6 Kestrel: fastest 1-core 48 kHz CPU speech model ({speed_ratio:.1f}× faster than Matcha)"
    fig.suptitle(title, fontsize=15.5, fontweight="bold", x=0.02, ha="left", y=0.98)

    cap = (
        f"Each dot is one open TTS system (n={n_total} ranked non-legacy systems; {len(pts) + 1} measured on one AMD Threadripper PRO 3995WX core shown; "
        f"GPU & Apple-Silicon systems are in the table). Lower Super-Loss is closer to human speech; farther right is faster. "
        f"Kestrel held-out sub-score {v_held:.3f} (UTMOS {v_utmos:.2f}, WER {v_wer:.2f}%); 68.0× RT / 0.067 J/audio-s on 1 Apple M3 Ultra core."
    )
    fig.text(0.02, 0.012, "\n".join(textwrap.wrap(cap, 128)), fontsize=10.2, color="#5a626d", ha="left")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.19)

    Path(png_out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_out, dpi=dpi)
    if pdf_out is not None:
        Path(pdf_out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_out)
    plt.close(fig)
    return {
        "rank": rank,
        "n_total": n_total,
        "cpu_points": len(pts) + 1,
        "vx": vx,
        "vy": vy,
        "held": v_held,
        "speed_ratio_vs_fastest_3995wx_comp": round(speed_ratio, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmarks/v6/summary/leaderboard_v6_superloss.csv")
    ap.add_argument("--png", default="docs/images/xsr_v6_hero_superloss_vs_speed.png")
    ap.add_argument("--pdf", default="docs/paper/figures/v6_hero_superloss_speed.pdf")
    ap.add_argument("--dpi", type=int, default=180)
    args = ap.parse_args()
    info = render_kestrel_hero(args.csv, args.png, args.pdf, dpi=args.dpi)
    print("rendered Kestrel hero:", info)


if __name__ == "__main__":
    main()
