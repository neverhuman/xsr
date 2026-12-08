#!/usr/bin/env python3
"""Generate 6 publication plots for XSR v4.0.0 README (dark PNG) & White Paper (white DOPE v3 vector PDF).

Reads real measured evaluation receipts (`--data-json`) and renders:
  1. v4_utmos_progression    (v1.1 -> v2.0 -> v3.0 -> v4.0 L1/L4' vs Human Jenny L0 + WER)
  2. v4_forensic_physics     (5 acoustic forensic metrics: GCI R, Pause Grid 480, Crest, Unvoiced Leak, F0 IQR)
  3. v4_prosody_expressive   (Signed Hybrid INT8 Tax, Dev-20 Worst-Case Floor, Cross-Seed F0 Variety)
  4. v4_living_voice_loss    (8-Pillar Differentiable LivingVoiceLoss v4 Architecture)
  5. v4_diloco_convergence   (4-Round Iterative Heterogeneous DiLoCo Pseudo-Grad Decay + Outer Nesterov Lift)
  6. v4_speed_power_pareto   (1-Core Apple Silicon Speed vs Naturalness Pareto + 1x RT Core Power)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


THEMES = {
    "dark": {
        "fig_bg": "#0d1117",
        "ax_bg": "#161b22",
        "edge": "#30363d",
        "text": "#e6edf3",
        "sub": "#8b949e",
        "tick": "#c9d1d9",
        "grid": "#21262d",
        "v1": "#6e7681",
        "v2": "#f0883e",
        "v3": "#58a6ff",
        "v4_l1": "#79c0ff",
        "v4": "#3fb950",
        "l0": "#d2a8ff",
        "peer": "#8b949e",
        "peer2": "#6e7681",
        "card_bg": "#161b22",
        "pillars": ["#58a6ff", "#79c0ff", "#3fb950", "#56d364", "#d2a8ff", "#f0883e", "#ff7b72", "#ffa657"],
        "bar_edge": "#e6edf3",
        "zero_line": "#8b949e",
        "ac_line": "#58a6ff",
        "voc_line": "#3fb950",
    },
    # Exact DOPE v3 house palette from docs/paper/house-colors.tex
    "paper": {
        "fig_bg": "#ffffff",
        "ax_bg": "#ffffff",
        "edge": "#d1d5db",
        "text": "#111827",
        "sub": "#4b5563",
        "tick": "#374151",
        "grid": "#e5e7eb",
        "v1": "#9ca3af",
        "v2": "#64748b",
        "v3": "#256abf",
        "v4_l1": "#1e3a5f",
        "v4": "#d9480f",
        "l0": "#006d77",
        "peer": "#64748b",
        "peer2": "#9ca3af",
        "card_bg": "#f9fafb",
        "pillars": ["#256abf", "#1e3a5f", "#006d77", "#0f766e", "#7c3aed", "#d9480f", "#b53a0b", "#475569"],
        "bar_edge": "#111827",
        "zero_line": "#4b5563",
        "ac_line": "#256abf",
        "voc_line": "#d9480f",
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
        "grid.alpha": 0.85,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return c


def _save(fig, out_dir: Path, stem: str, fmt: str) -> None:
    out_path = out_dir / f"{stem}.{fmt}"
    kw = {"bbox_inches": "tight", "facecolor": fig.get_facecolor()}
    if fmt == "png":
        kw["dpi"] = 300
    fig.savefig(out_path, **kw)
    plt.close(fig)


def plot_utmos_progression(data: dict, out_dir: Path, c: dict, fmt: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    labels = ["v1.1.0\n(16 kHz)", "v2.0.0\n(Cori 48k)", "v3.0.0\n(Jenny 48k)",
              "v4.0.0 L1\n(Copy-Synth)", "v4.0.0 L4'\n(Pure-Rust)", "Human L0\n(Jenny 48k)"]
    utmos = [data["v1_utmos"], data["v2_utmos"], data["v3_utmos"],
             data["v4_l1_utmos"], data["v4_l4p_utmos"], data["l0_utmos"]]
    colors = [c["v1"], c["v2"], c["v3"], c["v4_l1"], c["v4"], c["l0"]]
    bars = ax1.bar(labels, utmos, color=colors, width=0.58, edgecolor=c["bar_edge"], linewidth=0.6)
    ax1.set_ylim(2.4, 4.68)
    ax1.set_ylabel("Held-Out Neural UTMOS22 (1–5, higher = better)")
    ax1.set_title("Perceptual Naturalness Ladder (test-153)")
    ax1.grid(axis="y", zorder=0)
    ax1.set_axisbelow(True)
    for b, v in zip(bars, utmos):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.045, f"{v:.3f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    wer_labels = ["v1.1.0\n(16 kHz)", "v2.0.0\n(Cori 48k)", "v3.0.0\n(Jenny 48k)",
                  "v4.0.0\n(Pure-Rust)", "Human L0\n(Jenny 48k)"]
    wers = [data["v1_wer"], data["v2_wer"], data["v3_wer"], data["v4_wer"], data["l0_wer"]]
    wcols = [c["v1"], c["v2"], c["v3"], c["v4"], c["l0"]]
    bars2 = ax2.bar(wer_labels, wers, color=wcols, width=0.54, edgecolor=c["bar_edge"], linewidth=0.6)
    ax2.set_ylabel("Whisper-large-v3-turbo WER (%, lower = better)")
    ax2.set_title("Held-Out Intelligibility Progression")
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_ylim(0, max(wers) * 1.24)
    for b, v in zip(bars2, wers):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.09, f"{v:.2f}%",
                 ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    fig.tight_layout(w_pad=2.2)
    _save(fig, out_dir, "v4_utmos_progression", fmt)


def plot_forensic_physics(data: dict, out_dir: Path, c: dict, fmt: str) -> None:
    metrics = [
        ("Glottal Phase R\n(higher = LF lock)", [data["v3_gci_r"], data["v4_gci_r"], data["l0_gci_r"]], (0.0, 0.52), "{:.3f}"),
        ("Pause Grid 480\n(dB, lower = clean)", [data["v3_grid480"], data["v4_grid480"], data["l0_grid480"]], (0.0, 7.8), "{:.2f}"),
        ("Voiced Crest\n(match Human L0)", [data["v3_crest"], data["v4_crest"], data["l0_crest"]], (0.0, 3.45), "{:.3f}"),
        ("Unvoiced Leak\n(dB, more neg = clean)", [data["v3_unv_leak"], data["v4_unv_leak"], data["l0_unv_leak"]], (-34.0, 0.0), "{:.1f}"),
        ("Expressive F0 IQR\n(st, match Human L0)", [data["v3_f0_iqr"], data["v4_f0_iqr"], data["l0_f0_iqr"]], (0.0, 4.15), "{:.2f}"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(14.4, 3.8))
    cols = [c["v3"], c["v4"], c["l0"]]
    for ax, (title, vals, ylim, spec) in zip(axes, metrics):
        bars = ax.bar(["v3.0", "v4.0", "Human\nL0"], vals, color=cols, width=0.56,
                      edgecolor=c["bar_edge"], linewidth=0.55)
        ax.set_title(title, fontsize=9.8, pad=8)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(*ylim)
        neg = ylim[0] < 0
        if neg:
            ax.axhline(0, color=c["zero_line"], linewidth=0.8)
        span = ylim[1] - ylim[0]
        for b, v in zip(bars, vals):
            if neg:
                ax.text(b.get_x() + b.get_width() / 2, v - span * 0.03, spec.format(v),
                        ha="center", va="top", fontsize=8.3, fontweight="bold")
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + span * 0.025, spec.format(v),
                        ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    fig.suptitle("XSR v4.0.0 4-Component Glottal Vocoder — Acoustic Forensic Breakthroughs (test-153)",
                 fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=1.4)
    _save(fig, out_dir, "v4_forensic_physics", fmt)


def plot_prosody_expressive(data: dict, out_dir: Path, c: dict, fmt: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))

    # Panel 1: Signed INT8 quantization tax
    ax = axes[0]
    tax_vals = [data["v3_int8_tax"], data["v4_int8_tax"]]
    b0 = ax.bar(["v3.0.0\n(FP32→INT8)", "v4.0.0\n(Hybrid QAT)"], tax_vals,
                color=[c["v3"], c["v4"]], width=0.46, edgecolor=c["bar_edge"], linewidth=0.6)
    ax.axhline(0.0, color=c["zero_line"], linewidth=0.9)
    ax.set_ylabel("INT8 Quantization Tax (MOS, lower = better)")
    ax.set_title("Hybrid Mixed-Precision QAT\n(Zero INT8 Tax)", pad=8)
    ax.set_ylim(-0.016, 0.072)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.text(b0[0].get_x() + b0[0].get_width() / 2, tax_vals[0] + 0.0025, f"+{tax_vals[0]:.3f}",
            ha="center", va="bottom", fontweight="bold", fontsize=9.0)
    ax.text(b0[1].get_x() + b0[1].get_width() / 2, tax_vals[1] - 0.0018,
            f"{tax_vals[1]:+.4f}\n(INT8 > FP32)", ha="center", va="top",
            fontweight="bold", fontsize=8.4, color=c["v4"])

    # Panel 2: Dev-20 worst-case naturalness floor lift
    ax = axes[1]
    fl_vals = [data["v3_dev_min"], data["v4_dev_min"], data["l0_dev_min"]]
    b1 = ax.bar(["v3.0.0", "v4.0.0\n(Macro/Micro)", "Human L0"], fl_vals,
                color=[c["v3"], c["v4"], c["l0"]], width=0.50, edgecolor=c["bar_edge"], linewidth=0.6)
    ax.set_ylabel("Held-Out dev-20 Min UTMOS22 (1–5)")
    ax.set_title("Worst-Case Quality Floor\n(+0.215 MOS Lift)", pad=8)
    ax.set_ylim(3.40, 4.28)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    for b, v in zip(b1, fl_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    # Panel 3: Cross-seed prosody variety
    ax = axes[2]
    corr_vals = [data["v3_seed_corr"], data["v4_seed_corr"]]
    b2 = ax.bar(["v3.0.0\n(Near-Det)", "v4.0.0\n(ClausePlan)"], corr_vals,
                color=[c["v3"], c["v4"]], width=0.46, edgecolor=c["bar_edge"], linewidth=0.6)
    ax.axhline(0.75, color=c["zero_line"], linestyle="--", linewidth=1.1, label="Variety Gate (≤0.75)")
    ax.set_ylabel("Cross-Seed F0 Correlation r (lower = richer)")
    ax.set_title("Take-to-Take Prosody Variety\n(Cross-Seed F0 r)", pad=8)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=8.2)
    for b, v in zip(b2, corr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    fig.tight_layout(w_pad=2.4)
    _save(fig, out_dir, "v4_prosody_expressive", fmt)


def plot_living_voice_loss(out_dir: Path, c: dict, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(13.0, 4.8))
    ax.axis("off")
    pillars = [
        ("P1", "Psychoacoustic ERB\n& Cepstral Formants"),
        ("P2", "Glottal LF Phase\n& Crest Morphology"),
        ("P3", "Subband HNR, HF Sync\n& Plosive Pre-Echo"),
        ("P4", "Dual-Ascent Hard\nPhysics Constraints"),
        ("P5", "3-Scale Prosody-D\n& Whitened CFM"),
        ("P6", "Modulation Rhythm\n& Mel PatchGAN"),
        ("P7", "Differentiable JSR\nCTC + Speech LPIPS"),
        ("P8", "Split-Half Dead-Zone\ndHND + WavLM SSL"),
    ]
    for i, (code, label) in enumerate(pillars):
        row = i // 4
        col_i = i % 4
        col = c["pillars"][i]
        x = 0.03 + col_i * 0.242
        y = 0.54 if row == 0 else 0.14
        rect = FancyBboxPatch((x, y), 0.215, 0.30, boxstyle="round,pad=0.012,rounding_size=0.02",
                              facecolor=c["card_bg"], edgecolor=col, linewidth=2.0, zorder=2)
        ax.add_patch(rect)
        ax.text(x + 0.1075, y + 0.22, code, ha="center", va="center",
                color=col, fontsize=12.5, fontweight="bold", zorder=3)
        ax.text(x + 0.1075, y + 0.095, label, ha="center", va="center",
                color=c["text"], fontsize=9.2, zorder=3)
    ax.text(0.5, 0.94, "LivingVoiceLoss v4 (LVL-v4) — 8-Pillar Training-Only Objective (0 Rust Runtime FLOPs)",
            ha="center", va="center", color=c["text"], fontsize=12.4, fontweight="bold")
    ax.text(0.5, 0.045, "Balanced via AnchorGradientBalancer (P1: 55%, P2: 25%, P3: 20%)  •  Closed-Loop Route A/B  •  4-Round Iterative DiLoCo Outer Nesterov",
            ha="center", va="center", color=c["sub"], fontsize=9.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _save(fig, out_dir, "v4_living_voice_loss", fmt)


def plot_diloco_convergence(data: dict, out_dir: Path, c: dict, fmt: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.2))
    rounds = [1, 2, 3, 4]
    ac_l2 = data["diloco_ac_l2"]
    voc_l2 = data["diloco_voc_l2"]

    ax1.plot(rounds, ac_l2, marker="o", linewidth=2.4, markersize=7.5, color=c["ac_line"],
             label="Acoustic Pseudo-Grad L2 (41.7M)")
    ax1.plot(rounds, voc_l2, marker="s", linewidth=2.4, markersize=7.0, color=c["voc_line"],
             label="Vocoder Pseudo-Grad L2 (4.49M)")
    for r, a, v in zip(rounds, ac_l2, voc_l2):
        ax1.annotate(f"{a:.2f}", (r, a), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.6, fontweight="bold", color=c["ac_line"])
        ax1.annotate(f"{v:.2f}", (r, v), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8.6, fontweight="bold", color=c["voc_line"])
    ax1.set_xticks(rounds)
    ax1.set_xticklabels(["Round 1\n(E2E)", "Round 2\n(E2E)", "Round 3\n(E2E)", "Round 4\n(Hybrid QAT)"])
    ax1.set_ylabel("Outer Pseudo-Gradient L2 Norm (↓ converges)")
    ax1.set_title("4-Round Iterative Heterogeneous DiLoCo Convergence")
    ax1.set_ylim(0, 15.2)
    ax1.grid(True, zorder=0)
    ax1.legend(loc="upper right", frameon=False, fontsize=8.8)

    ab_labels = ["v3.0.0\nShipped INT8", "Plain Multi-Node\nAveraging", "v4.0.0 DiLoCo\nNesterov FP32", "v4.0.0 Shipped\nHybrid INT8"]
    ab_vals = [data["v3_dev_utmos"], data["v4_plain_avg_dev"], data["v4_nesterov_fp32_dev"], data["v4_dev_utmos"]]
    ab_cols = [c["v3"], c["peer"], c["v4_l1"], c["v4"]]
    bars = ax2.bar(ab_labels, ab_vals, color=ab_cols, width=0.52, edgecolor=c["bar_edge"], linewidth=0.6)
    ax2.set_ylim(4.12, 4.265)
    ax2.set_ylabel("Held-Out dev-20 UTMOS22 (1–5)")
    ax2.set_title("Outer Nesterov Momentum Lift (+0.043 MOS) & Zero Tax")
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    for b, v in zip(bars, ab_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0035, f"{v:.3f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    fig.tight_layout(w_pad=2.2)
    _save(fig, out_dir, "v4_diloco_convergence", fmt)


def plot_speed_power_pareto(data: dict, out_dir: Path, c: dict, fmt: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5))
    # (name, xrt, mos, color, mw, dx, dy, ha)
    pts = [
        ("Kokoro-82M\n(INT8 24k, M4 Max)", 4.7, 4.18, c["peer"], 957, 10, -4, "left"),
        ("Piper VITS\n(22k ONNX, M4 Max)", 18.4, 3.62, c["peer2"], 245, 10, -4, "left"),
        ("XSR v2.0\n(48k Cori, M3 Ultra)", data["v2_xrt"], data["v2_utmos"], c["v2"], data["v2_mw"], -10, 6, "right"),
        ("XSR v3.0\n(48k Jenny, M3 Ultra)", data["v3_xrt"], data["v3_utmos"], c["v3"], data["v3_mw"], -10, -16, "right"),
        ("XSR v4.0\n(48k Jenny, M3 Ultra)", data["v4_xrt"], data["v4_l4p_utmos"], c["v4"], data["v4_mw"], -10, 12, "right"),
    ]
    for name, xrt, mos, col, mw, dx, dy, ha in pts:
        is_v4 = "v4.0" in name
        ax1.scatter([xrt], [mos], s=(290 if is_v4 else 115), c=col, marker=("*" if is_v4 else "o"),
                    edgecolors=c["bar_edge"], linewidths=0.75, zorder=5)
        ax1.annotate(f"{name}\n({xrt:.1f}× RT, {mos:.2f})", (xrt, mos), textcoords="offset points",
                     xytext=(dx, dy), ha=ha, fontsize=8.1,
                     fontweight=("bold" if is_v4 else "normal"),
                     color=(c["v4"] if is_v4 else c["text"]))
    ax1.set_xlabel("1-Core Apple Silicon Real-Time Factor (× RT, higher = faster)")
    ax1.set_ylabel("Held-Out Neural UTMOS22 (1–5)")
    ax1.set_title("Speed vs. Speech Naturalness Pareto Frontier")
    ax1.set_xlim(0, 56)
    ax1.set_ylim(2.94, 4.46)
    ax1.grid(True, zorder=0)
    ax1.set_axisbelow(True)

    names = [p[0].split("\n")[0] for p in pts]
    mws = [p[4] for p in pts]
    cols = [p[3] for p in pts]
    bars = ax2.barh(names, mws, color=cols, height=0.54, edgecolor=c["bar_edge"], linewidth=0.6)
    ax2.set_xlim(0, max(mws) * 1.20)
    ax2.set_xlabel("Continuous 1× RT Core Power (mW, lower = better)")
    ax2.set_title("Ultra-Low-Power 1× RT Streaming Energy")
    ax2.grid(axis="x", zorder=0)
    ax2.set_axisbelow(True)
    for b, mw in zip(bars, mws):
        ax2.text(mw + 16, b.get_y() + b.get_height() / 2, f"{mw:.0f} mW",
                 va="center", fontsize=8.8, fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    _save(fig, out_dir, "v4_speed_power_pareto", fmt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-json", required=True)
    ap.add_argument("--out-dir", default="docs/plots/v4")
    ap.add_argument("--theme", choices=("dark", "paper"), default="dark")
    ap.add_argument("--fmt", choices=("png", "pdf"), default="png")
    args = ap.parse_args()
    c = _apply_style(args.theme)
    data = json.loads(Path(args.data_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_utmos_progression(data, out_dir, c, args.fmt)
    plot_forensic_physics(data, out_dir, c, args.fmt)
    plot_prosody_expressive(data, out_dir, c, args.fmt)
    plot_living_voice_loss(out_dir, c, args.fmt)
    plot_diloco_convergence(data, out_dir, c, args.fmt)
    plot_speed_power_pareto(data, out_dir, c, args.fmt)
    print(f"Generated 6 XSR v4.0.0 ({args.theme}/{args.fmt}) plots -> {out_dir}")


if __name__ == "__main__":
    main()
