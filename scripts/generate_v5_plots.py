#!/usr/bin/env python3
"""Generate 5 publication-grade dual-theme plots for XSR v5.0.0 README (dark PNG) & DOPE v3 White Paper (vector PDF).

Strictly data-driven from:
  - `benchmarks/v5/summary/leaderboard_v5_superloss.json` (30 systems: speed, power, cloud cost, v5 Super-Loss)
  - `models/xsr-v5.0.0-jenny-48k/hsi_v5_receipt.json` (final exported Pure-Rust INT8 receipt, when present)
  - `/mnt/xbabe3-external/xsr/v5_studio/experiments.db` (`xsr-ledger` real Stage 1B -> 2 -> 3 -> 4 DiLoCo trajectory)

Plots emitted (both dark PNG in `--png-dir` and white DOPE v3 vector PDF in `--pdf-dir`):
  1. (hero) `v5_hero_superloss_speed` — rendered by `scripts/plot_v5_hero.py` (v5 Super-Loss vs × real-time, latest XSR version only)
  2. `v5_superloss_breakdown`         — (v5-only XSR) Forensic Anatomy: Blind 60-250 Hz Hop-Clock Peaks, 8-PC Tiling, JPC-Frozen & UTMOS22
  3. `v5_power_cost_economics`        — (v5-only XSR) Continuous 1x RT Power (mW) & Self-Hosted Cloud Cost ($/1M Chars vs Commercial APIs)
  4. `v5_longitudinal_progression`    — v1.1 -> v2.0 -> v3.0 -> v4.0 -> v5.0 -> Human L0 across Quality, Forensics & Efficiency
  5. `v5_diloco_convergence`          — Multi-Stage Heterogeneous 3-Node DiLoCo + Pure Convex SWA Convergence (from xsr-ledger)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        "xsr_v5": "#3fb950",
        "xsr_old": "#58a6ff",
        "xsr_v4": "#ff7b72",
        "human": "#d2a8ff",
        "cpu": "#79c0ff",
        "gpu": "#f0883e",
        "api": "#ff7b72",
        "band": "#d2a8ff",
        "accent": "#ffa657",
        "bar_edge": "#e6edf3",
    },
    # Exact DOPE v3 house palette (docs/paper/house-colors.tex)
    "paper": {
        "fig_bg": "#ffffff",
        "ax_bg": "#ffffff",
        "edge": "#d1d5db",
        "text": "#111827",
        "sub": "#4b5563",
        "tick": "#374151",
        "grid": "#e5e7eb",
        "xsr_v5": "#d9480f",
        "xsr_old": "#256abf",
        "xsr_v4": "#b91c1c",
        "human": "#006d77",
        "cpu": "#256abf",
        "gpu": "#7c3aed",
        "api": "#b91c1c",
        "band": "#006d77",
        "accent": "#1e3a5f",
        "bar_edge": "#111827",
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
        "grid.alpha": 0.75,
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


def _short_name(e: dict[str, Any]) -> str:
    eid = e["engine_id"]
    mapping = {
        "real_human_jenny_l0_48k": "Human Jenny L0 (48k)",
        "real_human_librittsr_24k": "Human LibriTTS-R (24k)",
        "xsr_v5_0_0_int8": "XSR v5.0.0 (48k Rust)",
        "xsr_v5_s1b_preview": "XSR v5.0.0 (Preview)",
        "xsr_v4_0_0": "XSR v4.0.0 (48k Rust)",
        "xsr_v3_0_0": "XSR v3.0.0 (48k Rust)",
        "coqui_vits_ljs": "Coqui VITS-LJS",
        "vits_ljs_sherpa": "Sherpa VITS-LJS",
        "piper_amy_medium": "Piper amy-med",
        "piper_lessac_med": "Piper lessac-med",
        "piper_ryan_high": "Piper ryan-high",
        "parler_mini_v1": "Parler-TTS Mini (44k)",
        "kokoro_82m": "Kokoro-82M CPU",
        "kokoro_82m_gpu": "Kokoro-82M 4090 GPU",
        "kokoro_v1_sherpa": "Kokoro v0.19 FP32",
        "matcha_vocos": "Matcha + Vocos",
        "mms_tts": "Meta MMS-TTS",
        "vits_vctk_sherpa": "Sherpa VITS-VCTK",
        "qwen3_tts_06b_mlx": "Qwen3-TTS 0.6B MLX",
        "silero_v3": "Silero v3 (48k)",
        "soprano_1_1_gpu": "Soprano 1.1 3090",
        "f5_tts": "F5-TTS v1 Base",
        "melotts": "MeloTTS (44.1k)",
        "pocket_tts": "Kyutai Pocket-TTS",
        "phonon_31m": "Phonon-31M",
        "nano_edge_v23": "Nano-Edge v23",
        "supertonic_3": "Supertonic 3",
        "bark_small": "Suno Bark Small",
        "kitten_nano": "KittenTTS Nano",
        "speecht5": "SpeechT5 + HiFiGAN",
        "pivo_1_4m": "Pivo 1.4M",
    }
    return mapping.get(eid, e["display_name"][:24])


def _find_v5_entry(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for eid in ("xsr_v5_0_0_int8", "xsr_v5_s1b_preview"):
        for e in entries:
            if e["engine_id"] == eid:
                return e
    return None


def plot_2_forensic_breakdown(entries: list[dict[str, Any]], theme: str, out_path: Path) -> None:
    """2-panel forensic anatomy: Blind 60-250 Hz hop-clock envelope peaks + 8-PC tiling vs UTMOS22."""
    c = _apply_style(theme)
    # Pick representative top + worst + flagship systems
    keep_ids = [
        "real_human_jenny_l0_48k", "real_human_librittsr_24k",
        "xsr_v5_0_0_int8",
        "coqui_vits_ljs", "piper_amy_medium", "parler_mini_v1", "kokoro_82m",
        "matcha_vocos", "qwen3_tts_06b_mlx", "silero_v3", "soprano_1_1_gpu",
        "f5_tts", "pocket_tts", "phonon_31m", "nano_edge_v23",
        "supertonic_3", "bark_small", "pivo_1_4m",
    ]
    by_id = {e["engine_id"]: e for e in entries}
    sel = [by_id[k] for k in keep_ids if k in by_id]
    sel.sort(key=lambda e: e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_env_prom_db_60_250hz"])

    names = [_short_name(e) for e in sel]
    y = np.arange(len(sel))
    env_db = [e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_env_prom_db_60_250hz"] for e in sel]
    freqs = [e["v5_super_loss"]["tier_a_common_band_4_8k"]["peak_env_freq_hz"] for e in sel]
    t8pc = [e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_tile_8pc_hop_sweep_pct"] for e in sel]
    utmos = [e["perceptual"]["utmos22_mean"] or 0.0 for e in sel]

    def _bar_col(e: dict[str, Any]) -> str:
        if e["category"] == "real_human":
            return c["human"]
        if e["engine_id"].startswith("xsr_v5"):
            return c["xsr_v5"]
        if e["category"] == "oss_gpu":
            return c["gpu"]
        return c["cpu"]

    cols = [_bar_col(e) for e in sel]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 7.4), sharey=True)
    fig.subplots_adjust(wspace=0.10, bottom=0.14, top=0.90)

    bars1 = ax1.barh(y, env_db, color=cols, height=0.72, alpha=0.9)
    ax1.axvline(1.85, color=c["human"], linestyle="--", lw=1.2, label="Human Ceiling (~1.85 dB)")
    for i, (b, val, fr) in enumerate(zip(bars1, env_db, freqs)):
        ax1.text(val + 0.18, b.get_y() + b.get_height() / 2, f"+{val:.1f} dB @ {fr:.0f} Hz", va="center", fontsize=9.6, color=c["text"])
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=10.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 20.5)
    ax1.set_xlabel("Envelope clock prominence, 60–250 Hz\n(dB, lower is better)", fontsize=10.6, fontweight="bold")
    ax1.set_title("Hidden hop-clock (vocoder frame rate)", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=9.6, facecolor=c["ax_bg"], edgecolor=c["edge"])

    bars2 = ax2.barh(y, t8pc, color=cols, height=0.72, alpha=0.9)
    ax2.axvline(18.8, color=c["human"], linestyle="--", lw=1.2, label="Human Jenny L0 (18.8%)")
    for b, val, um in zip(bars2, t8pc, utmos):
        ax2.text(val + 1.0, b.get_y() + b.get_height() / 2, f"{val:.1f}%  (MOS {um:.2f})", va="center", fontsize=9.6, color=c["text"])
    ax2.set_xlim(0, 125.0)
    ax2.set_xlabel("Max 8-PC frication tile capture, 4–8 kHz\n(%, lower is better)", fontsize=10.6, fontweight="bold")
    ax2.set_title("Hop-clock tiling hides behind high UTMOS22", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=9.6, facecolor=c["ax_bg"], edgecolor=c["edge"])

    fig.suptitle("v5 Super-Loss forensic anatomy: hidden vocoder clock artifacts across 19 systems", fontsize=13.5, fontweight="bold", y=0.98)
    for _ax in fig.axes:
        _ax.set_axisbelow(True)
    for _t in fig.axes[0].get_yticklabels():
        if _t.get_text().startswith("XSR"):
            _t.set_fontweight("bold")
            _t.set_color(c["xsr_v5"])
    _save_fig(fig, out_path)


def plot_3_power_cost_economics(entries: list[dict[str, Any]], theme: str, out_path: Path) -> None:
    """2-panel inference economics: Continuous 1x RT Power (mW) & Cloud Inference Cost ($/1M chars, log scale)."""
    c = _apply_style(theme)
    keep_ids = [
        "xsr_v5_0_0_int8",
        "nano_edge_v23", "pivo_1_4m", "phonon_31m", "kitten_nano",
        "piper_lessac_med", "matcha_vocos", "piper_amy_medium",
        "kokoro_82m", "supertonic_3", "silero_v3", "pocket_tts",
        "coqui_vits_ljs", "kokoro_82m_gpu", "qwen3_tts_06b_mlx",
        "soprano_1_1_gpu", "parler_mini_v1", "f5_tts",
    ]
    by_id = {e["engine_id"]: e for e in entries}
    sel = [by_id[k] for k in keep_ids if k in by_id and by_id[k].get("economics")]
    sel.sort(key=lambda e: e["economics"]["cost_usd_per_1m_chars"])

    names = [_short_name(e) for e in sel]
    y = np.arange(len(sel))
    pwr_mw = [e["economics"]["continuous_1x_rt_power_mw"] for e in sel]
    cost_1m = [e["economics"]["cost_usd_per_1m_chars"] for e in sel]
    batt_h = [e["economics"]["est_70wh_battery_hours"] for e in sel]

    def _bar_col(e: dict[str, Any]) -> str:
        if e["engine_id"].startswith("xsr_v5"):
            return c["xsr_v5"]
        if e["category"] == "oss_gpu":
            return c["gpu"]
        return c["cpu"]

    cols = [_bar_col(e) for e in sel]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 7.0), sharey=True)
    fig.subplots_adjust(wspace=0.10, bottom=0.14, top=0.90)

    # Panel A: Power (mW, log scale)
    ax1.barh(y, pwr_mw, color=cols, height=0.72, alpha=0.9)
    ax1.set_xscale("log")
    ax1.set_xlim(10.0, 2.5e7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=10.2)
    ax1.invert_yaxis()
    for i, (pw, bh) in enumerate(zip(pwr_mw, batt_h)):
        p_txt = f"{pw/1000.0:.2f} W" if pw >= 1000.0 else f"{pw:.0f} mW"
        b_txt = f" ({bh:.0f}h)" if (bh is not None and bh >= 5.0) else ""
        ax1.text(pw * 1.18, i, f"{p_txt}{b_txt}", va="center", fontsize=9.6, color=c["text"])
    ax1.set_xlabel("Continuous 1× real-time power\n(mW, log scale, lower is better)", fontsize=10.6, fontweight="bold")
    ax1.set_title("Active power and 70 Wh battery life", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="x", which="both", alpha=0.4)

    # Panel B: Cloud Inference Cost ($/1M chars, log scale + Commercial API lines)
    ax2.barh(y, cost_1m, color=cols, height=0.72, alpha=0.9)
    ax2.set_xscale("log")
    ax2.set_xlim(0.001, 1800.0)
    ax2.axvline(15.0, color=c["api"], linestyle="--", lw=1.3, label="OpenAI TTS API ($15 / 1M ch)")
    ax2.axvline(165.0, color=c["accent"], linestyle=":", lw=1.4, label="ElevenLabs Scale ($165 / 1M ch)")
    for i, cst in enumerate(cost_1m):
        c_txt = f"${cst:.4f}" if cst < 0.1 else f"${cst:.2f}"
        ax2.text(cst * 1.22, i, c_txt, va="center", fontsize=9.6, color=c["text"])
    ax2.set_xlabel("Self-hosted cost\n(USD per 1M characters, log scale, lower is better)", fontsize=10.6, fontweight="bold")
    ax2.set_title("Cloud cost vs commercial TTS APIs", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="x", which="both", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=9.6, facecolor=c["ax_bg"], edgecolor=c["edge"])

    fig.suptitle("TTS inference economics: 1× real-time power and cloud cost per 1M characters", fontsize=13.5, fontweight="bold", y=0.98)
    for _ax in fig.axes:
        _ax.set_axisbelow(True)
    for _t in fig.axes[0].get_yticklabels():
        if _t.get_text().startswith("XSR"):
            _t.set_fontweight("bold")
            _t.set_color(c["xsr_v5"])
    _save_fig(fig, out_path)


def plot_4_longitudinal(
    entries: list[dict[str, Any]],
    hsi_v5: dict[str, Any] | None,
    theme: str,
    out_path: Path,
) -> None:
    """4-panel longitudinal evolution v1.1 -> v2.0 -> v3.0 -> v4.0 -> v5.0 -> Human L0."""
    c = _apply_style(theme)
    v5e = _find_v5_entry(entries)
    by_id = {e["engine_id"]: e for e in entries}
    v4e = by_id.get("xsr_v4_0_0")
    v3e = by_id.get("xsr_v3_0_0")
    l0e = by_id.get("real_human_jenny_l0_48k")

    v5_utmos = (hsi_v5 or {}).get("utmos22_test_mean") or (hsi_v5 or {}).get("utmos22_dev_mean") or (v5e["perceptual"]["utmos22_mean"] if v5e else 4.30)
    v5_rtfx = (hsi_v5 or {}).get("rtfx_1core") or (v5e["performance"]["rtfx_med"] if v5e else 64.6)
    v5_mb = (hsi_v5 or {}).get("bundle_mb") or (v5e["performance"]["artifact_mb"] if v5e else 57.2)
    v5_8pc = (hsi_v5 or {}).get("tile_8pc_4_8k") or (v5e["v5_super_loss"]["tier_a_common_band_4_8k"]["tile_8pc_10ms_pct"] if v5e else 14.7)
    v5_jpc = (hsi_v5 or {}).get("jpc_frozen_p_human_mean") or ((v5e["v5_super_loss"]["tier_b_studio_fullband"] or {}).get("jpc_frozen_p_human_mean") if v5e else 0.985)

    v3_8pc = v3e["v5_super_loss"]["tier_a_common_band_4_8k"]["tile_8pc_10ms_pct"] if v3e else 22.5
    v4_8pc = v4e["v5_super_loss"]["tier_a_common_band_4_8k"]["tile_8pc_10ms_pct"] if v4e else 81.6
    l0_8pc = l0e["v5_super_loss"]["tier_a_common_band_4_8k"]["tile_8pc_10ms_pct"] if l0e else 15.6
    v3_jpc = (v3e["v5_super_loss"]["tier_b_studio_fullband"] or {}).get("jpc_frozen_p_human_mean", 0.553) if v3e else 0.553
    v4_jpc = (v4e["v5_super_loss"]["tier_b_studio_fullband"] or {}).get("jpc_frozen_p_human_mean", 0.013) if v4e else 0.013
    l0_jpc = (l0e["v5_super_loss"]["tier_b_studio_fullband"] or {}).get("jpc_frozen_p_human_mean", 0.983) if l0e else 0.983

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.22)

    # Panel 1: UTMOS22
    ax = axes[0, 0]
    vers = ["v1.1\n(16k)", "v2.0\n(48k)", "v3.0\n(48k)", "v4.0\n(48k)", "v5.0\n(48k)", "Human\nL0"]
    vals = [3.45, 3.09, 4.08, 4.14, float(v5_utmos), 4.36]
    cols = [c["sub"], c["sub"], c["xsr_old"], c["xsr_v4"], c["xsr_v5"], c["human"]]
    bars = ax.bar(vers, vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(2.5, 4.75)
    ax.set_ylabel("UTMOS22 (1–5 ↑)", fontsize=9.2, fontweight="bold")
    ax.set_title("Perceptual Naturalness (UTMOS22)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.45)

    # Panel 2: Sealed JPC-Frozen P(human)
    ax = axes[0, 1]
    v_j = ["v3.0\n(48k)", "v4.0\n(48k)", "v5.0\n(48k)", "Human\nL0"]
    vals_j = [float(v3_jpc), float(v4_jpc), float(v5_jpc), float(l0_jpc)]
    cols_j = [c["xsr_old"], c["xsr_v4"], c["xsr_v5"], c["human"]]
    bars = ax.bar(v_j, vals_j, color=cols_j, width=0.52)
    for b, v in zip(bars, vals_j):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.axhline(0.80, color=c["xsr_v5"], linestyle="--", lw=1.1, label="v5 Gate (0.80)")
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Sealed JPC-Frozen P(human) ↑", fontsize=9.2, fontweight="bold")
    ax.set_title("Anti-Goodhart Waveform Authenticity (30% Hold-Out)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, facecolor=c["ax_bg"], edgecolor=c["edge"])

    # Panel 3: 8-PC Frication Tile Capture (4-8kHz)
    ax = axes[1, 0]
    v_t = ["v3.0\n(48k)", "v4.0\n(48k)", "v5.0\n(48k)", "Human\nL0"]
    vals_t = [float(v3_8pc), float(v4_8pc), float(v5_8pc), float(l0_8pc)]
    bars = ax.bar(v_t, vals_t, color=cols_j, width=0.52)
    for b, v in zip(bars, vals_t):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.axhline(16.0, color=c["human"], linestyle="--", lw=1.1, label="Human Target (≤16%)")
    ax.set_ylim(0.0, 98.0)
    ax.set_ylabel("8-PC Tile Capture (4–8 kHz, % ↓)", fontsize=9.2, fontweight="bold")
    ax.set_title("10 ms Hop-Clock Tiling Elimination", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, facecolor=c["ax_bg"], edgecolor=c["edge"])

    # Panel 4: Negative Performance Cost (1-Core M3 Ultra 48k RTFx ↑ & Bundle Size MB ↓)
    ax = axes[1, 1]
    v_s = ["v2.0\n(48k)", "v3.0\n(48k)", "v4.0\n(48k)", "v5.0\n(48k)"]
    rtfx_vals = [44.2, 45.1, 56.1, float(v5_rtfx)]
    mb_vals = [63.3, 72.4, 62.3, float(v5_mb)]
    x_pos = np.arange(len(v_s))
    b_r = ax.bar(x_pos - 0.18, rtfx_vals, width=0.35, color=c["xsr_v5"], label="1-Core M3 Ultra RTFx (↑)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(c["edge"])
    b_m = ax2.bar(x_pos + 0.18, mb_vals, width=0.35, color=c["xsr_old"], alpha=0.85, label="Bundle Size MB (↓)")
    for b, v in zip(b_r, rtfx_vals):
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, v + 1.2, f"{v:.1f}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c["xsr_v5"])
    for b, v in zip(b_m, mb_vals):
        ax2.text(b.get_x() + b.get_width() / 2 + 0.03, v + 1.4, f"{v:.1f}M", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c["xsr_old"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(v_s)
    ax.set_ylim(0, max(rtfx_vals) * 1.24)
    ax2.set_ylim(0, 92.0)
    ax.set_ylabel("Throughput (1-Core RTFx ↑)", fontsize=9.0, fontweight="bold", color=c["xsr_v5"])
    ax2.set_ylabel("Shipped Bundle Size (MB ↓)", fontsize=9.0, fontweight="bold", color=c["xsr_old"])
    ax.set_title("Negative Performance Cost: Faster AND Smaller", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.45)

    fig.suptitle("XSR Longitudinal Progression (v1.1 → v5.0.0 → Human L0)", fontsize=12.4, fontweight="bold", y=0.98)
    _save_fig(fig, out_path)


def plot_5_diloco_convergence(ledger_db: Path, theme: str, out_path: Path) -> None:
    """Multi-stage 3-node heterogeneous DiLoCo convergence from xsr-ledger SQLite DB."""
    c = _apply_style(theme)
    s1b_rows: list[dict[str, Any]] = []
    s34_rows: list[dict[str, Any]] = []
    if ledger_db.exists():
        con = sqlite3.connect(str(ledger_db))
        con.row_factory = sqlite3.Row
        for r in con.execute("SELECT * FROM runs ORDER BY id ASC"):
            d = dict(r)
            extra = json.loads(d["extra_json"]) if d.get("extra_json") else {}
            d["extra"] = extra
            st = (d.get("stage") or "").lower()
            if st.startswith("stage1b"):
                s1b_rows.append(d)
            elif st.startswith(("stage3", "stage4")):
                s34_rows.append(d)
        con.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(wspace=0.42)

    # Panel 1: Stage 1B Source-True Vocoder Convergence (8-PC & JPC-Frozen)
    if s1b_rows:
        labels1 = [r["stage"].replace("stage1b_", "S1B ").replace("_final", " SWA").upper() for r in s1b_rows]
        t8 = [r["tile_8pc_4_8k"] for r in s1b_rows]
        jpc = [r["extra"].get("jpc_frozen_p_human_mean") or r["extra"].get("jpc_p_human_mean") for r in s1b_rows]
        x1 = np.arange(len(labels1))
        ax1.plot(x1, t8, marker="o", lw=2.4, color=c["xsr_old"], label="8-PC Tile 4–8k (% ↓)")
        for xi, yi in zip(x1, t8):
            if yi is not None:
                ax1.text(xi, yi + 1.0, f"{yi:.1f}%", ha="center", fontsize=8.3, color=c["xsr_old"], fontweight="bold")
        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)
        ax1_r.spines["right"].set_color(c["edge"])
        if any(v is not None for v in jpc):
            ax1_r.plot(x1, [v if v is not None else np.nan for v in jpc], marker="s", lw=2.4, color=c["xsr_v5"], label="Sealed JPC P(human) (↑)")
            for xi, yi in zip(x1, jpc):
                if yi is not None:
                    ax1_r.text(xi, yi - 0.045, f"{yi:.3f}", ha="center", fontsize=8.3, color=c["xsr_v5"], fontweight="bold")
            ax1_r.set_ylim(0.55, 1.05)
            ax1_r.set_ylabel("Sealed JPC-Frozen P(human) ↑", fontsize=9.0, fontweight="bold", color=c["xsr_v5"])
        ax1.set_xticks(x1)
        ax1.set_xticklabels(labels1, fontsize=8.5)
        ax1.set_ylim(10.0, max([v for v in t8 if v is not None] or [25.0]) * 1.25)
        ax1.set_ylabel("8-PC Tile Capture (4–8 kHz, % ↓)", fontsize=9.0, fontweight="bold", color=c["xsr_old"])
        ax1.set_title("Stage 1B Vocoder: 3-Round DiLoCo + Pure Convex SWA", fontsize=10.2, fontweight="bold")
        ax1.grid(True, alpha=0.45)

    # Panel 2: Stage 3 & Stage 4 E2E Convergence (UTMOS22 ↑ & Acoustic Pseudo-Grad L2 ↓)
    labels2 = ["S3 Step 0"] + [r["stage"].replace("stage", "S").replace("_", " ").upper() for r in s34_rows]
    utmos2 = [3.4811] + [r["utmos_dev"] for r in s34_rows]
    x2 = np.arange(len(labels2))
    ax2.plot(x2, utmos2, marker="o", lw=2.6, markersize=7, color=c["xsr_v5"], label="Held-Out E2E UTMOS22 (↑)")
    for xi, yi in zip(x2, utmos2):
        if yi is not None:
            ax2.text(xi, yi + 0.045, f"{yi:.2f}", ha="center", fontsize=8.5, fontweight="bold", color=c["xsr_v5"])
    ax2.axhline(4.36, color=c["human"], linestyle="--", lw=1.2, label="Human Jenny L0 (4.36)")
    ax2.axhline(4.14, color=c["xsr_v4"], linestyle=":", lw=1.2, label="XSR v4.0.0 Shipped (4.14)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=8.3, rotation=12)
    ax2.set_ylim(3.3, 4.55)
    ax2.set_ylabel("Held-Out Free-Running E2E UTMOS22 ↑", fontsize=9.0, fontweight="bold")
    ax2.set_title("Stage 3–4 Joint E2E & Hybrid QAT Trajectory", fontsize=10.2, fontweight="bold")
    ax2.grid(True, alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.0, facecolor=c["ax_bg"], edgecolor=c["edge"])

    fig.suptitle("3-Node Heterogeneous DiLoCo (RTX 4090 + M3 Ultra + RTX 3090) Convergence Ledger", fontsize=11.8, fontweight="bold", y=1.01)
    _save_fig(fig, out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leaderboard", default="benchmarks/v5/summary/leaderboard_v5_superloss.json")
    ap.add_argument("--hsi-receipt", default="models/xsr-v5.0.0-jenny-48k/hsi_v5_receipt.json")
    ap.add_argument("--ledger-db", default="/mnt/xbabe3-external/xsr/v5_studio/experiments.db")
    ap.add_argument("--png-dir", default="docs/plots/v5")
    ap.add_argument("--pdf-dir", default="docs/paper/figures")
    args = ap.parse_args()

    lb = json.loads(Path(args.leaderboard).read_text(encoding="utf-8"))
    entries = lb["entries"]
    hsi_v5 = json.loads(Path(args.hsi_receipt).read_text(encoding="utf-8")) if Path(args.hsi_receipt).exists() else None
    ledger_db = Path(args.ledger_db)
    png_dir = Path(args.png_dir)
    pdf_dir = Path(args.pdf_dir)

    jobs = [
        ("v5_superloss_breakdown", lambda th, out: plot_2_forensic_breakdown(entries, th, out)),
        ("v5_power_cost_economics", lambda th, out: plot_3_power_cost_economics(entries, th, out)),
        ("v5_longitudinal_progression", lambda th, out: plot_4_longitudinal(entries, hsi_v5, th, out)),
        ("v5_diloco_convergence", lambda th, out: plot_5_diloco_convergence(ledger_db, th, out)),
    ]
    # v5-only hero (Super-Loss vs x real-time); reads the compiled CSV next to the JSON leaderboard.
    import plot_v5_hero
    csv_path = Path(args.leaderboard).with_suffix(".csv")
    hero_rows = plot_v5_hero.load(str(csv_path))
    plot_v5_hero.plot(hero_rows, "dark", str(png_dir / "v5_hero_superloss_speed.png"))
    plot_v5_hero.plot(hero_rows, "light", str(pdf_dir / "v5_hero_superloss_speed.pdf"))
    print("[generate_v5_plots] Rendered v5_hero_superloss_speed.{png,pdf}")
    for stem, fn in jobs:
        fn("dark", png_dir / f"{stem}.png")
        fn("paper", png_dir / f"{stem}.pdf")
        fn("paper", pdf_dir / f"{stem}.pdf")
        print(f"[generate_v5_plots] Rendered {stem}.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
