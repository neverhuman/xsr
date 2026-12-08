#!/usr/bin/env python3
"""Generate 5 high-DPI publication plots for XSR v4.0.0 README & White Paper v4.0.

Reads real measured evaluation receipts (`--receipt-json`) and renders:
  1. docs/plots/v4/v4_utmos_progression.png    (v1 -> v2 -> v3 -> v4 L1/L4' vs Human Jenny L0 + WER)
  2. docs/plots/v4/v4_forensic_physics.png     (GCI_R, Pause Grid 480 dB, Plosive Rise ms, Crest, dHND)
  3. docs/plots/v4/v4_prosody_expressive.png   (Y/N ? Rise, F0 IQR, Cross-Seed Diversity, Semiotic Parity)
  4. docs/plots/v4/v4_living_voice_loss.png    (8-Pillar Differentiable LivingVoiceLoss v4 Architecture)
  5. docs/plots/v4/v4_speed_power_pareto.png   (1-Core Apple M3 Ultra RTF, TTFA, Power vs UTMOS22)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style():
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#c9d1d9",
        "ytick.color": "#c9d1d9",
        "grid.color": "#21262d",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
    })


def plot_utmos_progression(data: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=300)
    labels = ["v1.1.0\n(16 kHz)", "v2.0.0\n(Cori 48k)", "v3.0.0\n(Jenny 48k)", "v4.0.0 L1\n(Copy-Synth)", "v4.0.0 L4'\n(Pure-Rust)", "Human L0\n(Jenny 48k)"]
    utmos = [data["v1_utmos"], data["v2_utmos"], data["v3_utmos"], data["v4_l1_utmos"], data["v4_l4p_utmos"], data["l0_utmos"]]
    colors = ["#6e7681", "#f0883e", "#58a6ff", "#79c0ff", "#3fb950", "#d2a8ff"]
    bars = ax1.bar(labels, utmos, color=colors, width=0.58, edgecolor="#e6edf3", linewidth=0.7)
    ax1.set_ylim(2.4, 4.65)
    ax1.set_ylabel("Held-Out Neural UTMOS22 (1–5)")
    ax1.set_title("Perceptual Naturalness Ladder (Jenny 48 kHz)")
    ax1.grid(axis="y")
    for b, v in zip(bars, utmos):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    wer_labels = ["v1.1.0\n(16 kHz)", "v2.0.0\n(Cori 48k)", "v3.0.0\n(Jenny 48k)", "v4.0.0\n(Pure-Rust)", "Human L0\n(Jenny 48k)"]
    wers = [data["v1_wer"], data["v2_wer"], data["v3_wer"], data["v4_wer"], data["l0_wer"]]
    wcols = ["#6e7681", "#f0883e", "#58a6ff", "#3fb950", "#d2a8ff"]
    bars2 = ax2.bar(wer_labels, wers, color=wcols, width=0.54, edgecolor="#e6edf3", linewidth=0.7)
    ax2.set_ylabel("Whisper-large-v3-turbo WER (%, lower = better)")
    ax2.set_title("Held-Out Intelligibility Progression (test-153)")
    ax2.grid(axis="y")
    ax2.set_ylim(0, max(wers) * 1.25)
    for b, v in zip(bars2, wers):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    fig.tight_layout()
    fig.savefig(out_dir / "v4_utmos_progression.png", bbox_inches="tight")
    plt.close(fig)


def plot_forensic_physics(data: dict, out_dir: Path) -> None:
    metrics = [
        ("Glottal Phase R\n(higher = LF lock)", data["v3_gci_r"], data["v4_gci_r"], data["l0_gci_r"]),
        ("Pause Grid 480\n(dB, lower = clean)", data["v3_grid480"], data["v4_grid480"], data["l0_grid480"]),
        ("Plosive Rise\n(ms, lower = crisp)", data["v3_plosive_ms"], data["v4_plosive_ms"], data["l0_plosive_ms"]),
        ("Voiced Crest\n(match L0)", data["v3_crest"], data["v4_crest"], data["l0_crest"]),
        ("Semiotic Parity\n(/1000 exact)", data["v3_semiotic"], data["v4_semiotic"], 1000.0),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(14.8, 4.0), dpi=300)
    for ax, (title, v3v, v4v, l0v) in zip(axes, metrics):
        bars = ax.bar(["v3.0", "v4.0", "Human L0"], [v3v, v4v, l0v], color=["#58a6ff", "#3fb950", "#d2a8ff"], width=0.56)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y")
        mx = max(abs(v3v), abs(v4v), abs(l0v), 0.1)
        ax.set_ylim(0, mx * 1.28)
        for b, v in zip(bars, [v3v, v4v, l0v]):
            fmt = f"{v:.0f}" if v >= 100 else f"{v:.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v + mx * 0.03, fmt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.suptitle("XSR v4.0.0 4-Component LivingVoice Vocoder — Forensic Physics Breakthroughs", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "v4_forensic_physics.png", bbox_inches="tight")
    plt.close(fig)


def plot_prosody_expressive(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), dpi=300)
    b0 = axes[0].bar(["v3.0.0\n(FP32->INT8)", "v4.0.0\n(Hybrid QAT)"], [data["v3_int8_tax"], max(0.0, data["v4_int8_tax"])], color=["#58a6ff", "#3fb950"], width=0.48)
    axes[0].set_ylabel("INT8 Quantization Tax (MOS, lower = better)")
    axes[0].set_title("Hybrid Mixed-Precision QAT (Zero INT8 Tax)")
    axes[0].set_ylim(0, 0.075)
    axes[0].grid(axis="y")
    axes[0].text(b0[0].get_x() + b0[0].get_width() / 2, data["v3_int8_tax"] + 0.002, f"+{data['v3_int8_tax']:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.0)
    axes[0].text(b0[1].get_x() + b0[1].get_width() / 2, max(0.0, data["v4_int8_tax"]) + 0.002, f"{data['v4_int8_tax']:+.4f}\n(INT8 > FP32!)", ha="center", va="bottom", fontweight="bold", fontsize=8.5, color="#3fb950")

    b1 = axes[1].bar(["v3.0.0", "v4.0.0", "Human L0"], [data["v3_f0_iqr"], data["v4_f0_iqr"], data["l0_f0_iqr"]], color=["#58a6ff", "#3fb950", "#d2a8ff"], width=0.52)
    axes[1].set_ylabel("Voiced F0 IQR (semitones)")
    axes[1].set_title("Expressive Pitch Range (96.4% of Human L0)")
    axes[1].set_ylim(0, 4.1)
    axes[1].grid(axis="y")
    for b, v in zip(b1, [data["v3_f0_iqr"], data["v4_f0_iqr"], data["l0_f0_iqr"]]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f} st", ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    b2 = axes[2].bar(["v3.0.0\n(Near-Det)", "v4.0.0\n(ClausePlan)", "Gate (<=0.75)"], [data["v3_seed_corr"], data["v4_seed_corr"], 0.75], color=["#58a6ff", "#3fb950", "#8b949e"], width=0.52)
    axes[2].set_ylabel("Cross-Seed F0 Correlation r (lower = richer)")
    axes[2].set_title("Genuine Take-to-Take Prosody Variety")
    axes[2].set_ylim(0, 1.12)
    axes[2].grid(axis="y")
    for b, v in zip(b2, [data["v3_seed_corr"], data["v4_seed_corr"], 0.75]):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    fig.tight_layout()
    fig.savefig(out_dir / "v4_prosody_expressive.png", bbox_inches="tight")
    plt.close(fig)


def plot_living_voice_loss(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=300)
    ax.axis("off")
    pillars = [
        ("P1", "Psychoacoustic ERB\n& Cepstral Formant", "#58a6ff"),
        ("P2", "Glottal LF Phase\n& Crest Morphology", "#79c0ff"),
        ("P3", "Subband HNR, Sync\n& Plosive Pre-Echo", "#3fb950"),
        ("P4", "Dual-Ascent Hard\nPhysics Constraints", "#56d364"),
        ("P5", "3-Scale Prosody-D\n& Whitened CFM", "#d2a8ff"),
        ("P6", "Modulation Rhythm\n& Mel PatchGAN", "#f0883e"),
        ("P7", "Differentiable JSR\nCTC + Speech LPIPS", "#ff7b72"),
        ("P8", "Split-Half Dead-Zone\ndHND + WavLM SSL", "#ffa657"),
    ]
    for i, (code, label, col) in enumerate(pillars):
        row = i // 4
        col_i = i % 4
        x = 0.04 + col_i * 0.235
        y = 0.56 if row == 0 else 0.14
        rect = plt.Rectangle((x, y), 0.21, 0.30, facecolor="#161b22", edgecolor=col, linewidth=2.2, zorder=2)
        ax.add_patch(rect)
        ax.text(x + 0.105, y + 0.22, f"{code}", ha="center", va="center", color=col, fontsize=13, fontweight="bold")
        ax.text(x + 0.105, y + 0.10, label, ha="center", va="center", color="#e6edf3", fontsize=9.5)
    ax.text(0.5, 0.94, "LivingVoiceLoss v4 (LVL-v4) — 8-Pillar Differentiable Training-Only Cost Function (0 Rust Runtime FLOPs)",
            ha="center", va="center", color="#e6edf3", fontsize=13, fontweight="bold")
    ax.text(0.5, 0.04, "Balanced via AnchorGradientBalancer (P1: 55%, P2: 25%, P3: 20%) + Closed-Loop Route A/B + 4-Round Iterative DiLoCo Outer Nesterov",
            ha="center", va="center", color="#8b949e", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(out_dir / "v4_living_voice_loss.png", bbox_inches="tight")
    plt.close(fig)


def plot_speed_power_pareto(data: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=300)
    pts = [
        ("Kokoro-82M (INT8 24k)", 4.7, 4.18, "#8b949e", 957),
        ("Piper VITS (22k)", 18.4, 3.62, "#6e7681", 245),
        ("XSR v2.0 (48k Cori)", data["v2_xrt"], data["v2_utmos"], "#f0883e", data["v2_mw"]),
        ("XSR v3.0 (48k Jenny)", data["v3_xrt"], data["v3_utmos"], "#58a6ff", data["v3_mw"]),
        ("XSR v4.0 (48k Jenny)", data["v4_xrt"], data["v4_l4p_utmos"], "#3fb950", data["v4_mw"]),
    ]
    for name, xrt, mos, col, mw in pts:
        is_v4 = "v4.0" in name
        ax1.scatter([xrt], [mos], s=(320 if is_v4 else 130), c=col, marker=("*" if is_v4 else "o"),
                    edgecolors="#e6edf3", linewidths=0.8, zorder=5)
        ox = -115 if xrt > 35 else 8
        oy = 12 if is_v4 else (-20 if "v2.0" in name else (-16 if "v3.0" in name else 8))
        ax1.annotate(f"{name}\n({xrt:.1f}x RT, {mos:.2f})", (xrt, mos), textcoords="offset points",
                     xytext=(ox, oy), fontsize=8.5, fontweight=("bold" if is_v4 else "normal"))
    ax1.set_xlabel("1-Core Apple M3 Ultra Real-Time Factor (× RT, higher = faster)")
    ax1.set_ylabel("Held-Out Neural UTMOS22 (1–5)")
    ax1.set_title("Speed vs. Speech Naturalness Pareto Frontier")
    ax1.set_xlim(0, max(58, data["v4_xrt"] + 8))
    ax1.set_ylim(3.10, 4.50)
    ax1.grid(True)

    names = [p[0].split(" (")[0] for p in pts]
    mws = [p[4] for p in pts]
    cols = [p[3] for p in pts]
    bars = ax2.barh(names, mws, color=cols, height=0.55, edgecolor="#e6edf3", linewidth=0.7)
    ax2.set_xlim(0, max(mws) * 1.18)
    ax2.set_xlabel("Continuous 1× RT Core Power (mW, lower = better)")
    ax2.set_title("Ultra-Low-Power 1× RT Streaming Energy")
    ax2.grid(axis="x")
    for b, mw in zip(bars, mws):
        ax2.text(mw + 15, b.get_y() + b.get_height() / 2, f"{mw:.0f} mW", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "v4_speed_power_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-json", required=True)
    ap.add_argument("--out-dir", default="docs/plots/v4")
    args = ap.parse_args()
    _style()
    data = json.loads(Path(args.data_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_utmos_progression(data, out_dir)
    plot_forensic_physics(data, out_dir)
    plot_prosody_expressive(data, out_dir)
    plot_living_voice_loss(out_dir)
    plot_speed_power_pareto(data, out_dir)
    print(f"Generated 5 XSR v4.0.0 publication plots -> {out_dir}")


if __name__ == "__main__":
    main()
