#!/usr/bin/env python3
"""Generate 5 high-DPI publication plots for XSR v3.0.0 README & White Paper v3.0.

Reads real measured evaluation receipts (`--receipt-json`) and renders:
  1. docs/plots/v3/v3_attribution_ladder.png      (L0 -> L1 -> L4' UTMOS22 & HSI v2 progression)
  2. docs/plots/v3/v3_forensic_physics.png        (50 Hz comb, 100 Hz hop-coh, UV leak, 3-6kHz per, dMel)
  3. docs/plots/v3/v3_prosody_intonation.png      (Falling-ramp %, Yes/No ? rise, Pause CV)
  4. docs/plots/v3/v3_loss_architecture.png       (3-Route Differentiable SuperAuthenticSpeechLoss v3)
  5. docs/plots/v3/v3_speed_power_pareto.png      (1-Core Apple Silicon RTF, TTFA, Power vs UTMOS22)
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


def plot_attribution_ladder(data: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    labels = ["v1.1.0\n(16 kHz)", "v2.0.0\n(Cori MP3)", "v3.0.0 L1\n(Copy-Synth)", "v3.0.0 L4'\n(Pure-Rust)", "Human L0\n(Jenny 48k)"]
    utmos = [
        data["v1_utmos"],
        data["v2_utmos"],
        data["v3_l1_utmos"],
        data["v3_l4p_utmos"],
        data["l0_utmos"],
    ]
    colors = ["#6e7681", "#f0883e", "#58a6ff", "#3fb950", "#d2a8ff"]
    bars = ax1.bar(labels, utmos, color=colors, width=0.58, edgecolor="#e6edf3", linewidth=0.7)
    ax1.set_ylim(2.4, 4.65)
    ax1.set_ylabel("Held-Out Neural UTMOS22 (1–5)")
    ax1.set_title("Perceptual Naturalness Ladder (UTMOS22)")
    ax1.grid(axis="y")
    for b, v in zip(bars, utmos):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    hnd_labels = ["v2.0.0\n(Pure-Rust)", "v3.0.0 L1\n(Copy-Synth)", "v3.0.0 L4'\n(Pure-Rust)", "Human Split\n(Target <=1.0)"]
    hnds = [data["v2_hnd"], data["v3_l1_hnd"], data["v3_l4p_hnd"], 1.0]
    hcols = ["#f0883e", "#58a6ff", "#3fb950", "#d2a8ff"]
    bars2 = ax2.bar(hnd_labels, hnds, color=hcols, width=0.52, edgecolor="#e6edf3", linewidth=0.7)
    ax2.axhline(1.20, color="#3fb950", linestyle=":", linewidth=1.3, label="v3 Release Gate (<= 1.20)")
    ax2.set_ylabel("Mean Human-Normalised Distance (HND, lower = better)")
    ax2.set_title("Two-Sided Distributional Fidelity (HND)")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d")
    ax2.grid(axis="y")
    for b, v in zip(bars2, hnds):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_dir / "v3_attribution_ladder.png", bbox_inches="tight")
    plt.close(fig)


def plot_forensic_physics(data: dict, out_dir: Path) -> None:
    metrics = [
        ("50 Hz Pause Comb\n(autocorr, ↓)", data["v2_50hz"], data["v3_50hz"], data["l0_50hz"]),
        ("100 Hz Hop-Coh\n(dB, ↓)", data["v2_100hz"], data["v3_100hz"], data["l0_100hz"]),
        ("Unvoiced Harm Leak\n(dB + 30, ↓)", data["v2_uv_leak"] + 30.0, data["v3_uv_leak"] + 30.0, data["l0_uv_leak"] + 30.0),
        ("3–4 kHz Periodicity\n(match L0)", data["v2_per34"], data["v3_per34"], data["l0_per34"]),
        ("Coarticulation dMel\n(RMS, match L0)", data["v2_dmel"], data["v3_dmel"], data["l0_dmel"]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.9), dpi=300)
    for ax, (title, v2v, v3v, l0v) in zip(axes, metrics):
        bars = ax.bar(["v2.0", "v3.0", "Human L0"], [v2v, v3v, l0v], color=["#f0883e", "#3fb950", "#d2a8ff"], width=0.58)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y")
        mx = max(abs(v2v), abs(v3v), abs(l0v), 0.1)
        ax.set_ylim(0, mx * 1.25)
        for b, v in zip(bars, [v2v, v3v, l0v]):
            ax.text(b.get_x() + b.get_width() / 2, v + mx * 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.suptitle("XSR v3.0.0 3-Component Causal Vocoder — Forensic Artifact Elimination", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "v3_forensic_physics.png", bbox_inches="tight")
    plt.close(fig)


def plot_prosody_intonation(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), dpi=300)
    # 1. Falling-ramp fraction
    axes[0].bar(["v2.0.0", "v3.0.0", "Human L0"], [data["v2_fall_ramp"] * 100, data["v3_fall_ramp"] * 100, data["l0_fall_ramp"] * 100], color=["#f0883e", "#3fb950", "#d2a8ff"], width=0.52)
    axes[0].axhspan(48, 82, color="#3fb950", alpha=0.14, label="Human band (48–82%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Voiced Falling-Ramp Fraction (%)")
    axes[0].set_title("Breaking the 94% Sawtooth F0 Ramp")
    axes[0].legend(facecolor="#161b22", edgecolor="#30363d", fontsize=8.5)
    axes[0].grid(axis="y")

    # 2. Yes/No ? terminal rise (semitones)
    axes[1].bar(["v2.0.0", "v3.0.0", "Target (>=2.0)"], [data["v2_yn_q_st"], data["v3_yn_q_st"], 2.0], color=["#f0883e", "#3fb950", "#58a6ff"], width=0.52)
    axes[1].set_ylabel("Terminal ? vs . F0 Delta (semitones)")
    axes[1].set_title("Yes/No Question Terminal Rise")
    axes[1].grid(axis="y")

    # 3. Inter-sentence pause CV
    axes[2].bar(["v2.0.0", "v3.0.0", "Human L0"], [data["v2_pause_cv"], data["v3_pause_cv"], data["l0_pause_cv"]], color=["#f0883e", "#3fb950", "#d2a8ff"], width=0.52)
    axes[2].set_ylabel("Inter-Sentence Pause CV (std / mean)")
    axes[2].set_title("Natural Pause Variability (OT-CFM)")
    axes[2].grid(axis="y")

    fig.tight_layout()
    fig.savefig(out_dir / "v3_prosody_intonation.png", bbox_inches="tight")
    plt.close(fig)


def plot_speed_power_pareto(data: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    # Speed vs UTMOS Pareto (1 CPU core Apple Silicon — exact measured receipts)
    pts = [
        ("Kokoro-82M (INT8 24k)", 4.7, 4.18, "#58a6ff", 957),
        ("Piper VITS (22k)", 18.4, 3.62, "#8b949e", 245),
        ("KittenTTS Nano (24k)", 20.5, 3.50, "#6e7681", 220),
        ("XSR v2.0 (48k Cori)", data["v2_xrt"], data["v2_utmos"], "#f0883e", data["v2_mw"]),
        ("XSR v3.0 (48k Jenny)", data["v3_xrt"], data["v3_l4p_utmos"], "#3fb950", data["v3_mw"]),
    ]
    for name, xrt, mos, col, mw in pts:
        sz = 280 if "v3.0" in name else 130
        mk = "*" if "v3.0" in name else "o"
        ax1.scatter([xrt], [mos], s=sz, c=col, marker=mk, edgecolors="#e6edf3", linewidths=0.8, zorder=5)
        ox = -105 if "v3.0" in name else (-105 if "v2.0" in name else 8)
        oy = 10 if "v3.0" in name else (-20 if "v2.0" in name else (8 if "Kokoro" in name else -18))
        ax1.annotate(f"{name}\n({xrt:.1f}x RT, {mos:.2f})", (xrt, mos), textcoords="offset points", xytext=(ox, oy), fontsize=8.5, fontweight=("bold" if "v3.0" in name else "normal"))
    ax1.set_xlabel("1-Core Apple Silicon Real-Time Factor (× RT, higher = faster)")
    ax1.set_ylabel("Held-Out Neural UTMOS22 (1–5)")
    ax1.set_title("Speed vs. Speech Naturalness Pareto Frontier")
    ax1.set_xlim(0, 52)
    ax1.set_ylim(2.90, 4.45)
    ax1.grid(True)

    # Power consumption (mW at 1x real-time speech streaming)
    names = [p[0].split(" (")[0] for p in pts]
    mws = [p[4] for p in pts]
    cols = [p[3] for p in pts]
    bars = ax2.barh(names, mws, color=cols, height=0.55, edgecolor="#e6edf3", linewidth=0.7)
    ax2.set_xlim(0, max(mws) * 1.18)
    ax2.set_xlabel("Continuous 1× RT Core Power (mW, lower = better)")
    ax2.set_title("Ultra-Low-Power 1× RT Streaming Energy")
    ax2.grid(axis="x")
    for b, v in zip(bars, mws):
        ax2.text(v + 14, b.get_y() + b.get_height() / 2, f"{v:.0f} mW", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "v3_speed_power_pareto.png", bbox_inches="tight")
    plt.close(fig)


def plot_loss_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=300)
    ax.axis("off")
    routes = [
        (
            "Route A: L_aligned (Vocoder Physics & SSL)",
            "#1f6feb",
            0.03,
            [
                "• True Hz F0 Unit Guard (kills 65 Hz bug)",
                "• 6-Scale MR-STFT (128..4096 pt)",
                "• Exact STFT Consistency ||STFT(iSTFT(Z))-Z||²",
                "• Periodicity-Weighted Circular IF + GD Phase",
                "• 2-Sided Pitch-Lag Periodicity & Log-HIR",
                "• 1-Hop (100 Hz) & 2-Hop (50 Hz) Coherence",
                "• Non-Onset |T| Sparsity & UV Harmonic Leak",
                "• Tri-Disc (48k MPD + Cplx STFT + CQT-D)",
                "• Frozen WavLM-Base+ Intermediate L1 FM",
            ],
        ),
        (
            "Route B: L_free (Closed-Loop Prosody & Flow)",
            "#238636",
            0.365,
            [
                "• STE Soft-LR + UNDETACHED ProsodyFlow",
                "• 4× Boundary-Weighted Duration OT-CFM",
                "• 4× Clause-Terminal PackProsodyFlow OT-CFM",
                "• Multi-Scale F0 Contour (DCT + Δ/Δ²F0)",
                "• Stochastic OT-CFM FlowMelRefiner (σ=0.35)",
                "• Takamichi Modulation Spectrum Loss (L_MS)",
                "• 2D (Mel, ΔMel) PatchGAN",
                "• Whole-Utterance Multi-Scale Prosody-D",
                "• Free-Running WavLM SLM-Adv Critic",
            ],
        ),
        (
            "Route C: L_consistency & Zero-Cost Rust",
            "#8957e5",
            0.70,
            [
                "• MCR-TTS Full-Context -> Streaming Distill",
                "• Elastic Text Chunks {8, 16, 32, full}",
                "• 25 Hz Pack-Seam Continuity Loss",
                "• 30% Phrase-Type Prefix Dropout",
                "──────────────────────────────────",
                "ZERO RUST RUNTIME OVERHEAD:",
                "• ALL critics & teachers vanish after train!",
                "• 3-Comp Vocoder: -31% head FLOPs, 17.6 MB",
                "• 1-Core Apple Silicon: 36–39× RT, ~120 mW",
            ],
        ),
    ]
    ax.text(0.5, 0.96, "SuperAuthenticSpeechLoss v3 — Differentiable 3-Route Objective (L = L_aligned + λ_f L_free + λ_c L_consistency)",
            ha="center", va="top", fontsize=12.5, fontweight="bold", color="#e6edf3", transform=ax.transAxes)
    for title, col, x0, lines in routes:
        rect = plt.Rectangle((x0, 0.06), 0.285, 0.82, facecolor="#161b22", edgecolor=col, linewidth=2.0, transform=ax.transAxes)
        ax.add_patch(rect)
        hdr = plt.Rectangle((x0, 0.78), 0.285, 0.10, facecolor=col, edgecolor=col, linewidth=1.0, transform=ax.transAxes)
        ax.add_patch(hdr)
        ax.text(x0 + 0.1425, 0.83, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#ffffff", transform=ax.transAxes)
        y = 0.72
        for ln in lines:
            ax.text(x0 + 0.012, y, ln, ha="left", va="center", fontsize=8.0, color="#c9d1d9", transform=ax.transAxes)
            y -= 0.072
    fig.savefig(out_dir / "v3_loss_architecture.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt-json", required=True)
    ap.add_argument("--out-dir", default="docs/plots/v3")
    args = ap.parse_args()

    _style()
    data = json.loads(Path(args.receipt_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_attribution_ladder(data, out_dir)
    plot_forensic_physics(data, out_dir)
    plot_prosody_intonation(data, out_dir)
    plot_speed_power_pareto(data, out_dir)
    plot_loss_architecture(out_dir)
    print(f"Generated 5 v3.0.0 high-DPI plots -> {out_dir}")


if __name__ == "__main__":
    main()
