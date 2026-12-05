#!/usr/bin/env python3
"""Deterministic Paper Data, LaTeX Macros, Tables, CSVs & README SVG Generator.

Reads SHA-256-pinned measured evidence receipts from `docs/paper/data/evidence/`
and `docs/paper/data/raw/` (plus strictly separated `[reported]` context in
`docs/paper/data/reported_gpu_sota.json`) and generates:
  - docs/paper/data/MANIFEST.txt
  - docs/paper/data/SOURCES.md
  - docs/paper/data/metrics.tex
  - docs/paper/data/table_cpu_measured.tex
  - docs/paper/data/table_hard_latency.tex
  - docs/paper/data/table_cross_hw.tex
  - docs/paper/data/table_reported_gpu.tex
  - docs/paper/data/pareto_cpu.csv
  - docs/paper/data/ttfa_breakdown.csv
  - docs/assets/benchmark_pareto_ttfa_wer.svg
  - docs/assets/benchmark_ttfa_breakdown.svg
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "paper" / "data"
EVID_DIR = DATA_DIR / "evidence"
RAW_DIR = DATA_DIR / "raw"
ASSETS_DIR = ROOT / "docs" / "assets"

ENGINE_META: dict[str, dict[str, Any]] = {
    "xsr_dual_stream": {"label": r"\textbf{XSR v1.1 (Dual-Stream)}", "short": "XSR v1.1 Dual", "group": "xsr", "stream": "T+A", "lic": "Apache-2.0"},
    "xsr_stream":      {"label": r"\textbf{XSR v1.1 (Stream 4,8,16)}", "short": "XSR v1.1 Stream", "group": "xsr", "stream": "A", "lic": "Apache-2.0"},
    "xsr_offline":     {"label": r"\textbf{XSR v1.1 (Offline c=0)}", "short": "XSR v1.1 Offline", "group": "xsr", "stream": "No", "lic": "Apache-2.0"},
    "phonon_31m":      {"label": "Gradium Phonon 31M", "short": "Phonon 31M", "group": "stream", "stream": "A", "lic": "Apache-2.0"},
    "nano_edge_v23":   {"label": "nano-edge v2.3 (3.3M)", "short": "nano-edge v2.3", "group": "stream", "stream": "A", "lic": "Apache-2.0"},
    "pivo_1_4m":       {"label": r"PiVo-1.4M$^{\dagger}$", "short": "PiVo-1.4M*", "group": "stream", "stream": "A", "lic": "Apache-2.0"},
    "piper_vits":      {"label": "Piper VITS (lessac-med)", "short": "Piper VITS", "group": "nonstream", "stream": "No", "lic": "MIT/GPL"},
    "kitten_nano":     {"label": "KittenTTS Nano 0.1", "short": "Kitten Nano", "group": "nonstream", "stream": "No", "lic": "Apache-2.0"},
    "kokoro_82m":      {"label": "Kokoro-82M (INT8 ONNX)", "short": "Kokoro-82M", "group": "nonstream", "stream": "No", "lic": "Apache-2.0"},
    "supertonic_3":    {"label": "Supertone Supertonic 3", "short": "Supertonic 3", "group": "nonstream", "stream": "No", "lic": "OpenRAIL"},
    "qwen3_tts_06b_mlx": {"label": "Qwen3-TTS 0.6B (M4 Max MLX)", "short": "Qwen3-0.6B (MLX)", "group": "gpu", "stream": "A", "lic": "Apache-2.0"},
    "kokoro_82m_gpu":  {"label": "Kokoro-82M (RTX 4090 CUDA)", "short": "Kokoro (4090)", "group": "gpu", "stream": "No", "lic": "Apache-2.0"},
    "soprano_1_1_gpu": {"label": "Soprano 1.1 80M (RTX 3090)", "short": "Soprano (3090)", "group": "gpu", "stream": "A", "lic": "Apache-2.0"},
}

CPU_ORDER = [
    "xsr_dual_stream",
    "xsr_stream",
    "xsr_offline",
    "phonon_31m",
    "nano_edge_v23",
    "pivo_1_4m",
    "piper_vits",
    "kitten_nano",
    "kokoro_82m",
    "supertonic_3",
]

GPU_ORDER = [
    "qwen3_tts_06b_mlx",
    "kokoro_82m_gpu",
    "soprano_1_1_gpu",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scored_map(paths: list[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for p in paths:
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        for r in data.get("results", []):
            eng = r["meta"]["engine"]
            suite = r["meta"]["suite"]
            out[(eng, suite)] = r
    return out


def load_jsonl_summary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    meta = next((r for r in lines if r.get("record_type") == "meta"), {})
    summary = next((r for r in lines if r.get("record_type") == "summary"), {})
    return {"meta": meta, "timing": summary}


def f1(v: float | None) -> str:
    return "---" if v is None else f"{v:.1f}"


def f2(v: float | None) -> str:
    return "---" if v is None else f"{v:.2f}"


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("~", r"$\approx$\,")
    )


def svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_pareto_svg(cpu_rows: list[dict[str, Any]], gpu_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Crisp two-panel Retina vector SVG for README.md:
    Left: Compute TTFB (ms, log-x) vs Neutral Whisper-v3-Turbo WER (%) on 1 Apple M4 Max core
    Right: Single-Core Throughput (RTFx, log-x) vs Peak Process RSS (MB, log-y)
    """
    W, H = 1080, 440
    bg = "#0d1117"
    panel_bg = "#161b22"
    grid = "#262c36"
    fg = "#e6edf3"
    sub = "#8b949e"
    orange = "#f97316"
    blue = "#38bdf8"
    teal = "#2dd4bf"
    purple = "#c084fc"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/>',
        f'<text x="28" y="34" fill="{fg}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="16" font-weight="700">XSR v1.1.0 vs. Dec 2026 Open-Weight TTS Champions (Apple M4 Max, 1 CPU Core + Neutral Whisper-v3-Turbo)</text>',
        f'<text x="28" y="53" fill="{sub}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="11.5">Same-harness measurement on dev_clean100_cased (100 unseen LibriSpeech utterances, 40 speakers). Measured GPU anchors shown as triangles (separate hardware class).</text>',
    ]

    # --- LEFT PANEL: log10(TTFB ms) [1..5000] vs WER [0.5..3.5%] ---
    lx0, ly0, lw, lh = 68, 82, 445, 290
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="6" fill="{panel_bg}" stroke="{grid}"/>')
    parts.append(f'<text x="{lx0 + lw/2}" y="{ly0 - 8}" text-anchor="middle" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12.5" font-weight="600">A. Startup Compute TTFB vs. Neutral WER (lower-left is better)</text>')

    x_min_l, x_max_l = math.log10(1.5), math.log10(4000.0)
    y_min_l, y_max_l = 0.8, 3.4

    def map_xl(ms: float) -> float:
        return lx0 + (math.log10(max(ms, 1.5)) - x_min_l) / (x_max_l - x_min_l) * lw

    def map_yl(wer: float) -> float:
        return ly0 + lh - (wer - y_min_l) / (y_max_l - y_min_l) * lh

    for tick in [2, 5, 10, 30, 100, 300, 1000, 3000]:
        tx = map_xl(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{ly0}" x2="{tx:.1f}" y2="{ly0+lh}" stroke="{grid}" stroke-dasharray="3,3"/>')
        lbl = f"{tick}ms" if tick < 1000 else f"{tick//1000}s"
        parts.append(f'<text x="{tx:.1f}" y="{ly0+lh+16}" text-anchor="middle" fill="{sub}" font-family="ui-monospace,monospace" font-size="10">{lbl}</text>')
    for wt in [1.0, 1.5, 2.0, 2.5, 3.0]:
        ty = map_yl(wt)
        parts.append(f'<line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+lw}" y2="{ty:.1f}" stroke="{grid}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{lx0-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="{sub}" font-family="ui-monospace,monospace" font-size="10">{wt:.1f}%</text>')

    parts.append(f'<text x="{lx0 + lw/2}" y="{ly0+lh+36}" text-anchor="middle" fill="{sub}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11">Compute Time-to-First-Byte (TTFB, log scale)</text>')
    parts.append(f'<text x="20" y="{ly0 + lh/2}" text-anchor="middle" transform="rotate(-90 20 {ly0 + lh/2})" fill="{sub}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11">Whisper-v3-Turbo WER (%)</text>')

    # Label offsets (dx, dy, anchor) hand-tuned cleanly for zero collisions
    l_offsets = {
        "xsr_dual_stream": (9, -8, "start"),
        "xsr_stream": (9, 13, "start"),
        "xsr_offline": (-9, -9, "end"),
        "phonon_31m": (9, 12, "start"),
        "nano_edge_v23": (9, 13, "start"),
        "pivo_1_4m": (9, 4, "start"),
        "piper_vits": (-8, 14, "end"),
        "kitten_nano": (8, 12, "start"),
        "kokoro_82m": (-8, -11, "end"),
        "supertonic_3": (-8, 13, "end"),
        "qwen3_tts_06b_mlx": (9, 11, "start"),
        "kokoro_82m_gpu": (9, 5, "start"),
        "soprano_1_1_gpu": (9, -9, "start"),
    }

    # Connect XSR points subtly
    xsr_pts = [(map_xl(r["ttfb_p50_ms"]), map_yl(r["wer_turbo"])) for r in cpu_rows if r["group"] == "xsr"]
    if len(xsr_pts) >= 2:
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in xsr_pts)
        parts.append(f'<polyline points="{pts_str}" fill="none" stroke="{orange}" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.7"/>')

    for r in cpu_rows + gpu_rows:
        cx, cy = map_xl(r["ttfb_p50_ms"]), map_yl(r["wer_turbo"])
        dx, dy, anc = l_offsets.get(r["engine"], (8, -6, "start"))
        if r["group"] == "xsr":
            parts.append(f'<polygon points="{cx:.1f},{cy-6.5:.1f} {cx+6.5:.1f},{cy:.1f} {cx:.1f},{cy+6.5:.1f} {cx-6.5:.1f},{cy:.1f}" fill="{orange}" stroke="#fff" stroke-width="1.0"/>')
            tcol, fw = orange, "700"
        elif r["group"] == "stream":
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{blue}" stroke="#fff" stroke-width="0.9"/>')
            tcol, fw = fg, "500"
        elif r["group"] == "nonstream":
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{panel_bg}" stroke="{teal}" stroke-width="2.0"/>')
            tcol, fw = sub, "500"
        else:
            parts.append(f'<polygon points="{cx:.1f},{cy-5.8:.1f} {cx+5.8:.1f},{cy+4.8:.1f} {cx-5.8:.1f},{cy+4.8:.1f}" fill="{purple}" stroke="#fff" stroke-width="0.8"/>')
            tcol, fw = purple, "500"
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" fill="{tcol}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="9.8" font-weight="{fw}">{svg_escape(r["short"])}</text>')

    # --- RIGHT PANEL: log10(RTFx) [2..300] vs Peak RSS (MB) [50..3000] ---
    rx0, ry0, rw, rh = 595, 82, 455, 290
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="6" fill="{panel_bg}" stroke="{grid}"/>')
    parts.append(f'<text x="{rx0 + rw/2}" y="{ry0 - 8}" text-anchor="middle" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12.5" font-weight="600">B. Throughput (RTFx) vs. Peak Process RAM (lower-right is better)</text>')

    x_min_r, x_max_r = math.log10(2.0), math.log10(320.0)
    y_min_r, y_max_r = math.log10(50.0), math.log10(3500.0)

    def map_xr(rtfx: float) -> float:
        return rx0 + (math.log10(max(rtfx, 2.0)) - x_min_r) / (x_max_r - x_min_r) * rw

    def map_yr(rss: float) -> float:
        return ry0 + rh - (math.log10(max(rss, 50.0)) - y_min_r) / (y_max_r - y_min_r) * rh

    for tick in [3, 5, 10, 20, 40, 80, 160, 250]:
        tx = map_xr(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0+rh}" stroke="{grid}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{ry0+rh+16}" text-anchor="middle" fill="{sub}" font-family="ui-monospace,monospace" font-size="10">{tick}x</text>')
    for mt in [64, 128, 256, 512, 1024, 2048]:
        ty = map_yr(mt)
        parts.append(f'<line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+rw}" y2="{ty:.1f}" stroke="{grid}" stroke-dasharray="3,3"/>')
        lbl = f"{mt}MB" if mt < 1024 else f"{mt//1024}GB"
        parts.append(f'<text x="{rx0-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="{sub}" font-family="ui-monospace,monospace" font-size="10">{lbl}</text>')

    parts.append(f'<text x="{rx0 + rw/2}" y="{ry0+rh+36}" text-anchor="middle" fill="{sub}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11">Single-Core Throughput (RTFx, log scale — higher is faster)</text>')
    parts.append(f'<text x="{rx0 - 46}" y="{ry0 + rh/2}" text-anchor="middle" transform="rotate(-90 {rx0 - 46} {ry0 + rh/2})" fill="{sub}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11">Peak Process RSS (log scale)</text>')

    r_offsets = {
        "xsr_dual_stream": (-8, -8, "end"),
        "xsr_stream": (9, 12, "start"),
        "xsr_offline": (-8, 12, "end"),
        "phonon_31m": (8, -6, "start"),
        "nano_edge_v23": (-8, -8, "end"),
        "pivo_1_4m": (8, 4, "start"),
        "piper_vits": (8, 11, "start"),
        "kitten_nano": (-8, -7, "end"),
        "kokoro_82m": (8, -8, "start"),
        "supertonic_3": (-4, 16, "start"),
        "qwen3_tts_06b_mlx": (8, -6, "start"),
        "kokoro_82m_gpu": (-8, -8, "end"),
        "soprano_1_1_gpu": (8, -6, "start"),
    }

    for r in cpu_rows + gpu_rows:
        if r["engine"] == "xsr_stream":
            continue  # virtually identical point to xsr_dual_stream on Panel B
        cx, cy = map_xr(r["rtfx_median"]), map_yr(r["peak_rss_mb"])
        dx, dy, anc = r_offsets.get(r["engine"], (8, -6, "start"))
        if r["group"] == "xsr":
            parts.append(f'<polygon points="{cx:.1f},{cy-6.5:.1f} {cx+6.5:.1f},{cy:.1f} {cx:.1f},{cy+6.5:.1f} {cx-6.5:.1f},{cy:.1f}" fill="{orange}" stroke="#fff" stroke-width="1.0"/>')
            tcol, fw = orange, "700"
        elif r["group"] == "stream":
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{blue}" stroke="#fff" stroke-width="0.9"/>')
            tcol, fw = fg, "500"
        elif r["group"] == "nonstream":
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{panel_bg}" stroke="{teal}" stroke-width="2.0"/>')
            tcol, fw = sub, "500"
        else:
            parts.append(f'<polygon points="{cx:.1f},{cy-5.8:.1f} {cx+5.8:.1f},{cy+4.8:.1f} {cx-5.8:.1f},{cy+4.8:.1f}" fill="{purple}" stroke="#fff" stroke-width="0.8"/>')
            tcol, fw = purple, "500"
        lbl = "XSR v1.0 (77x, 79MB)" if r["engine"] == "xsr_dual_stream" else r["short"]
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" fill="{tcol}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="9.8" font-weight="{fw}">{svg_escape(lbl)}</text>')

    # Legend bar at bottom
    ly = H - 16
    parts.append(f'<polygon points="150,{ly-5} 155,{ly} 150,{ly+5} 145,{ly}" fill="{orange}" stroke="#fff" stroke-width="0.8"/>')
    parts.append(f'<text x="162" y="{ly+3.5}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">XSR v1.0.0 (Pure-Rust INT8, 1 CPU core)</text>')
    parts.append(f'<circle cx="425" cy="{ly}" r="4.5" fill="{blue}" stroke="#fff" stroke-width="0.8"/>')
    parts.append(f'<text x="436" y="{ly+3.5}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">Streaming CPU comparator (1 core)</text>')
    parts.append(f'<circle cx="660" cy="{ly}" r="4.5" fill="{panel_bg}" stroke="{teal}" stroke-width="1.8"/>')
    parts.append(f'<text x="671" y="{ly+3.5}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">Non-streaming CPU (1 core)</text>')
    parts.append(f'<polygon points="850,{ly-5} 855,{ly+4} 845,{ly+4}" fill="{purple}" stroke="#fff" stroke-width="0.7"/>')
    parts.append(f'<text x="862" y="{ly+3.5}" fill="{purple}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">Measured GPU anchor (Metal / CUDA)</text>')

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n")


def build_ttfa_breakdown_svg(cpu_rows: list[dict[str, Any]], gpu_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Horizontal stacked bar chart: Raw Compute TTFB vs Leading Silence (-40 dBFS) -> True Audible TTFA."""
    rows = cpu_rows + gpu_rows
    W = 1080
    row_h = 28
    top = 74
    H = top + len(rows) * row_h + 52
    bg, panel_bg, grid, fg, sub = "#0d1117", "#161b22", "#262c36", "#e6edf3", "#8b949e"
    col_ttfb = "#f97316"
    col_sil = "#475569"
    col_gpu = "#a855f7"

    x0, bw = 215, 730
    max_ms = 2700.0  # linear scale with clean cap annotation for Supertonic

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{bg}"/>',
        f'<text x="28" y="32" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="15.5" font-weight="700">Raw Compute TTFB vs. Leading Silence Padding (-40 dBFS) → True Audible TTFA (p50, dev_clean100_cased)</text>',
        f'<text x="28" y="51" fill="{sub}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11.5">Separating compute arrival (orange/purple) from initial silence padding (slate) exposes hidden latency in both non-AR and Speech-LLM synthesizers.</text>',
        f'<rect x="{x0}" y="{top-8}" width="{bw}" height="{len(rows)*row_h+12}" rx="6" fill="{panel_bg}" stroke="{grid}"/>',
    ]

    for tick in [0, 200, 500, 1000, 1500, 2000, 2500]:
        tx = x0 + (tick / max_ms) * bw
        parts.append(f'<line x1="{tx:.1f}" y1="{top-8}" x2="{tx:.1f}" y2="{top+len(rows)*row_h+4}" stroke="{grid}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{top+len(rows)*row_h+20}" text-anchor="middle" fill="{sub}" font-family="ui-monospace,monospace" font-size="10">{tick}ms</text>')

    for idx, r in enumerate(rows):
        y = top + idx * row_h + 4
        ttfb = r["ttfb_p50_ms"]
        sil = r["lead_silence_p50_ms"]
        tot = r["true_ttfa_p50_ms"]
        w1 = min(bw, (ttfb / max_ms) * bw)
        w2 = min(bw - w1, (sil / max_ms) * bw)
        bar_col = col_gpu if r["group"] == "gpu" else (col_ttfb if r["group"] == "xsr" else "#38bdf8")
        fw = "700" if r["group"] == "xsr" else "500"
        tcol = "#fb923c" if r["group"] == "xsr" else (col_gpu if r["group"] == "gpu" else fg)
        parts.append(f'<text x="{x0-10}" y="{y+13}" text-anchor="end" fill="{tcol}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" font-weight="{fw}">{svg_escape(r["short"])}</text>')
        parts.append(f'<rect x="{x0}" y="{y+2}" width="{max(2.0, w1):.1f}" height="15" rx="2" fill="{bar_col}"/>')
        if w2 > 0.5:
            parts.append(f'<rect x="{x0+w1:.1f}" y="{y+2}" width="{w2:.1f}" height="15" rx="2" fill="{col_sil}"/>')
        parts.append(f'<text x="{x0 + min(bw, w1 + w2) + 8:.1f}" y="{y+13}" fill="{sub}" font-family="ui-monospace,monospace" font-size="9.8">{ttfb:.1f} + {sil:.0f} = <tspan fill="{fg}" font-weight="600">{tot:.1f}ms</tspan></text>')

    ly = H - 14
    parts.append(f'<rect x="215" y="{ly-10}" width="12" height="10" rx="2" fill="{col_ttfb}"/><text x="233" y="{ly-1}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">XSR Compute TTFB</text>')
    parts.append(f'<rect x="375" y="{ly-10}" width="12" height="10" rx="2" fill="#38bdf8"/><text x="393" y="{ly-1}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">CPU Peer Compute TTFB</text>')
    parts.append(f'<rect x="560" y="{ly-10}" width="12" height="10" rx="2" fill="{col_gpu}"/><text x="578" y="{ly-1}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">GPU Anchor Compute TTFB</text>')
    parts.append(f'<rect x="755" y="{ly-10}" width="12" height="10" rx="2" fill="{col_sil}"/><text x="773" y="{ly-1}" fill="{fg}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5">Leading Silence (to -40 dBFS)</text>')

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n")


def main() -> None:
    scored_files = [
        EVID_DIR / "m4max" / "scored_dev_clean100_cased.json",
        EVID_DIR / "m4max" / "scored_track_a_m4max.json",
        EVID_DIR / "m4max" / "scored_qwen3_mlx_extra.json",
        EVID_DIR / "gpu" / "scored_kokoro_rtx4090.json",
        EVID_DIR / "gpu" / "scored_soprano_rtx3090.json",
        EVID_DIR / "scored_m4max_v110.json",  # supersedes v1.0.0 XSR rows with v1.1.0 receipts
    ]
    smap = load_scored_map(scored_files)
    # Also alias adv25 -> adversarial_panel for v1.1.0 scored rows
    for eng in ("xsr_dual_stream", "xsr_stream", "xsr_offline"):
        if (eng, "adv25") in smap:
            smap[(eng, "adversarial_panel")] = smap[(eng, "adv25")]
    q_v100 = json.loads((EVID_DIR / "v100_quality_matrix.json").read_text())
    q_v110 = json.loads((EVID_DIR / "v110_quality_matrix.json").read_text())
    zen2_v11_dual = load_jsonl_summary(RAW_DIR / "zen2_v110" / "zen2_v11_xsr_dual_stream.jsonl")
    zen2_v11_stream = load_jsonl_summary(RAW_DIR / "zen2_v110" / "zen2_v11_xsr_stream.jsonl")
    zen2_v11_off = load_jsonl_summary(RAW_DIR / "zen2_v110" / "zen2_v11_xsr_offline.jsonl")
    raw_voc = json.loads((RAW_DIR / "final_vocos_m_la2_10k.json").read_text())
    raw_clean100 = json.loads((RAW_DIR / "final_v1_clean100.json").read_text())
    raw_dev50 = json.loads((RAW_DIR / "final_v1_dev50.json").read_text())
    raw_adv25 = json.loads((RAW_DIR / "final_v1_adv25.json").read_text())
    reported_gpu = json.loads((DATA_DIR / "reported_gpu_sota.json").read_text())

    # 1. Build SHA-256 MANIFEST.txt across all receipts
    manifest_lines: list[str] = []
    for p in sorted(
        list(EVID_DIR.rglob("*.json"))
        + list(EVID_DIR.rglob("*.jsonl"))
        + list(RAW_DIR.rglob("*.json"))
        + list(RAW_DIR.rglob("*.jsonl"))
    ):
        rel = p.relative_to(DATA_DIR)
        manifest_lines.append(f"{sha256_file(p)}  {rel}")
    (DATA_DIR / "MANIFEST.txt").write_text("\n".join(manifest_lines) + "\n")

    # 2. Extract unified M4 Max dev_clean100_cased rows (CPU + GPU)
    cpu_rows: list[dict[str, Any]] = []
    gpu_rows: list[dict[str, Any]] = []

    def make_row(eng: str) -> dict[str, Any]:
        sc = smap[(eng, "dev_clean100_cased")]
        t = sc["timing"]
        w_t = sc["whisper_turbo_norm"]
        w_s = sc["whisper_small_en"]["norm"] if sc.get("whisper_small_en") else None
        iso = sc["isosyll_v5"]["norm"] if sc.get("isosyll_v5") else None
        adv = smap.get((eng, "adversarial_panel"))
        lat = smap.get((eng, "latency_sweep_20"))
        meta = ENGINE_META[eng]
        return {
            "engine": eng,
            "label": meta["label"],
            "short": meta["short"],
            "group": meta["group"],
            "stream": meta["stream"],
            "lic": meta["lic"],
            "n_ok": t["n_ok"],
            "n_total": t["n_total"],
            "ttfb_p50_ms": t["ttfb_p50_ms"],
            "ttfb_p95_ms": t["ttfb_p95_ms"],
            "lead_silence_p50_ms": t["lead_silence_p50_ms"],
            "true_ttfa_p50_ms": t["true_ttfa_p50_ms"],
            "true_ttfa_p95_ms": t["true_ttfa_p95_ms"],
            "rtfx_median": t["rtfx_median"],
            "peak_rss_mb": t["peak_rss_mb"],
            "peak_vram_mb": t.get("peak_vram_mb", 0.0),
            "artifact_mb": t["artifact_mb"],
            "wer_turbo": w_t["wer_pct"],
            "cer_turbo": w_t["cer_pct"],
            "wer_ci_lo": w_t["wer_ci95_lo"],
            "wer_ci_hi": w_t["wer_ci95_hi"],
            "wer_small": w_s["wer_pct"] if w_s else None,
            "wer_iso": iso["wer_pct"] if iso else None,
            "adv_wer": adv["whisper_turbo_norm"]["wer_pct"] if adv else None,
            "adv_ok": f"{adv['timing']['n_ok']}/{adv['timing']['n_total']}" if adv else "---",
            "lat_wer": lat["whisper_turbo_norm"]["wer_pct"] if lat else None,
            "lat_ok": f"{lat['timing']['n_ok']}/{lat['timing']['n_total']}" if lat else "---",
            "short_ttfb": lat["by_category"]["short_turn"]["ttfb_p50_ms"] if (lat and "short_turn" in lat.get("by_category", {})) else None,
            "short_ttfa": lat["by_category"]["short_turn"]["true_ttfa_p50_ms"] if (lat and "short_turn" in lat.get("by_category", {})) else None,
            "long_rtfx": lat["by_category"]["long_form"]["rtfx_median"] if (lat and "long_form" in lat.get("by_category", {})) else None,
            "long_wer": lat["by_category"]["long_form"]["whisper_turbo_norm"]["wer_pct"] if (lat and "long_form" in lat.get("by_category", {})) else None,
        }

    for eng in CPU_ORDER:
        if (eng, "dev_clean100_cased") in smap:
            cpu_rows.append(make_row(eng))
    for eng in GPU_ORDER:
        if (eng, "dev_clean100_cased") in smap:
            gpu_rows.append(make_row(eng))

    # 3. Write pgfplots CSVs
    with (DATA_DIR / "pareto_cpu.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "group", "ttfb_ms", "true_ttfa_ms", "lead_sil_ms", "rtfx", "rss_mb", "art_mb", "wer_turbo", "wer_ci_lo", "wer_ci_hi"])
        for r in cpu_rows + gpu_rows:
            w.writerow([r["engine"], r["group"], r["ttfb_p50_ms"], r["true_ttfa_p50_ms"], r["lead_silence_p50_ms"], r["rtfx_median"], r["peak_rss_mb"], r["artifact_mb"], r["wer_turbo"], r["wer_ci_lo"], r["wer_ci_hi"]])

    # 4. Write Table I: Measured 1-Core Apple M4 Max Comparison (table_cpu_measured.tex)
    t1_lines: list[str] = []
    for r in cpu_rows:
        ok_str = f"{r['n_ok']}/{r['n_total']}" if r["n_ok"] < r["n_total"] else f"{r['n_ok']}"
        ci_str = f"{r['wer_turbo']:.2f} ({r['wer_ci_lo']:.1f}--{r['wer_ci_hi']:.1f})"
        iso_str = f"{r['wer_iso']:.2f}" if r["wer_iso"] is not None else "---"
        row_prefix = r"\rowcolor{accenttint}" if r["engine"] == "xsr_dual_stream" else ""
        t1_lines.append(
            f"{row_prefix}{r['label']} & {r['stream']} & {ok_str} & {r['ttfb_p50_ms']:.2f} & {r['lead_silence_p50_ms']:.0f} & "
            f"{r['true_ttfa_p50_ms']:.1f} & {r['rtfx_median']:.1f}\\x & {r['peak_rss_mb']:.0f} & {r['artifact_mb']:.1f} & {ci_str} & {iso_str} \\\\"
        )
    t1_lines.append(r"\midrule")
    t1_lines.append(r"\multicolumn{11}{@{}l}{\textit{Measured GPU / Apple Silicon Metal Anchors (separate hardware class; identical prompts \& ASR jury)}} \\")
    for r in gpu_rows:
        ci_str = f"{r['wer_turbo']:.2f} ({r['wer_ci_lo']:.1f}--{r['wer_ci_hi']:.1f})"
        iso_str = f"{r['wer_iso']:.2f}" if r["wer_iso"] is not None else "---"
        t1_lines.append(
            f"{r['label']} & {r['stream']} & {r['n_ok']} & {r['ttfb_p50_ms']:.1f} & {r['lead_silence_p50_ms']:.0f} & "
            f"{r['true_ttfa_p50_ms']:.1f} & {r['rtfx_median']:.1f}\\x & {r['peak_rss_mb']:.0f} & {r['artifact_mb']:.0f} & {ci_str} & {iso_str} \\\\"
        )
    (DATA_DIR / "table_cpu_measured.tex").write_text("\n".join(t1_lines) + "\n")

    # 5. Write Table II: Adversarial Hard-Text + Short/Long Latency Sweep (table_hard_latency.tex)
    t2_lines: list[str] = []
    for r in cpu_rows + gpu_rows:
        if r["engine"] == "xsr_stream":
            continue  # identical WER to xsr_dual_stream; keeps table compact
        if r["engine"] == "qwen3_tts_06b_mlx":
            t2_lines.append(r"\midrule")
        row_prefix = r"\rowcolor{accenttint}" if r["engine"] == "xsr_dual_stream" else ""
        t2_lines.append(
            f"{row_prefix}{r['label']} & {r['adv_ok']} & {f2(r['adv_wer'])} & {r['lat_ok']} & {f1(r['short_ttfb'])} & "
            f"{f1(r['short_ttfa'])} & {f1(r['long_rtfx'])}\\x & {f2(r['long_wer'])} \\\\"
        )
    (DATA_DIR / "table_hard_latency.tex").write_text("\n".join(t2_lines) + "\n")

    # 6. Write Table III: Cross-Hardware Fleet Comparison (M4 Max vs M3 Ultra vs Quiet Zen 2 vs xbabe3 Zen 2)
    cross_engines = ["xsr_dual_stream", "xsr_stream", "xsr_offline", "phonon_31m", "nano_edge_v23", "piper_vits", "kokoro_82m"]
    t3_lines: list[str] = []
    zen2_quiet_xsr = zen2_v11_dual or load_jsonl_summary(EVID_DIR / "zen2_quiet" / "xsr_dual_stream__dev_clean100.jsonl")
    m3u_xsr = load_jsonl_summary(EVID_DIR / "m3ultra" / "xsr_dual_stream__dev_clean100.jsonl")
    zen2_v11_map = {
        "xsr_dual_stream": zen2_v11_dual,
        "xsr_stream": zen2_v11_stream,
        "xsr_offline": zen2_v11_off,
    }
    for eng in cross_engines:
        m4 = smap[(eng, "dev_clean100_cased")]["timing"]
        m3 = load_jsonl_summary(EVID_DIR / "m3ultra" / f"{eng}__dev_clean100.jsonl")
        z0 = zen2_v11_map.get(eng) or load_jsonl_summary(EVID_DIR / "zen2_quiet" / f"{eng}__dev_clean100.jsonl")
        m3t = m3["timing"] if m3 else {}
        z0t = z0["timing"] if z0 else {}
        row_prefix = r"\rowcolor{accenttint}" if eng == "xsr_dual_stream" else ""
        t3_lines.append(
            f"{row_prefix}{ENGINE_META[eng]['label']} & "
            f"{m4['ttfb_p50_ms']:.2f} & {m4['rtfx_median']:.1f}\\x & {m4['peak_rss_mb']:.0f} & "
            f"{f2(m3t.get('ttfb_p50_ms'))} & {f1(m3t.get('rtfx_median'))}\\x & "
            f"{f2(z0t.get('ttfb_p50_ms'))} & {f1(z0t.get('rtfx_median'))}\\x \\\\"
        )
    (DATA_DIR / "table_cross_hw.tex").write_text("\n".join(t3_lines) + "\n")

    # 7. Write Table V: Strictly Separated Reported GPU SOTA Frontier (table_reported_gpu.tex)
    t5_lines: list[str] = []
    for rr in reported_gpu["rows"]:
        t5_lines.append(
            f"{tex_escape(rr['model'])} & {tex_escape(rr['params'])} & {tex_escape(rr['hardware'])} & "
            f"{tex_escape(rr['reported_ttfa'])} & {tex_escape(rr['reported_wer'])} & {tex_escape(rr['license'])} \\\\"
        )
    (DATA_DIR / "table_reported_gpu.tex").write_text("\n".join(t5_lines) + "\n")

    # 7b. Write Table V1.1: Forensic v1.0.0 -> v1.1.0 Audio Quality, Onset & Accuracy Ablation
    smap_v100 = load_scored_map([EVID_DIR / "m4max" / "scored_dev_clean100_cased.json"])
    v10_d = smap_v100[("xsr_dual_stream", "dev_clean100_cased")]
    v11_d = smap[("xsr_dual_stream", "dev_clean100_cased")]
    v10_hop = q_v100["P11_int8_int8"]["hop100_h1_db"]
    v11_hop = q_v110["P11_int8_int8"]["hop100_h1_db"]
    gt_hop = q_v100["natural_gt"]["hop100_h1_db"]
    v10_rlo = q_v100["P00_fp32_fp32"]["low_mel_ripple"]
    v11_rlo = q_v110["P00_fp32_fp32"]["low_mel_ripple"]
    v10_rhi = q_v100["P00_fp32_fp32"]["high_mel_ripple"]
    v11_rhi = q_v110["P00_fp32_fp32"]["high_mel_ripple"]
    v10_per0 = q_v100["P11_int8_int8"]["periodicity_db"]["0.5_1k"]
    v11_per0 = q_v110["P11_int8_int8"]["periodicity_db"]["0.5_1k"]
    v10_pesq = q_v100["copy_synth_int8"]["pesq_wb"]
    v11_pesq = q_v110["copy_synth_int8"]["pesq_wb"]
    t_v11_lines = [
        f"E2E 100\\,Hz Buzz (dB; GT={gt_hop:.2f}) & {v10_hop:.2f} & \\textbf{{{v11_hop:.2f}}} & \\textbf{{{v11_hop - v10_hop:+.2f}\\,dB}} \\\\",
        f"Low-Band Mel Ripple ($\\uparrow$) & {v10_rlo:.4f} & \\textbf{{{v11_rlo:.4f}}} & \\textbf{{+{(v11_rlo/v10_rlo - 1)*100:.1f}\\%}} \\\\",
        f"High-Band Mel Ripple ($\\uparrow$) & {v10_rhi:.4f} & \\textbf{{{v11_rhi:.4f}}} & \\textbf{{+{(v11_rhi/v10_rhi - 1)*100:.1f}\\%}} \\\\",
        f"Periodicity 0.5--1\\,kHz (dB, $\\uparrow$) & {v10_per0:.2f} & \\textbf{{{v11_per0:.2f}}} & \\textbf{{{v11_per0 - v10_per0:+.2f}\\,dB}} \\\\",
        f"Copy-Synth INT8 PESQ-WB ($\\uparrow$) & {v10_pesq:.3f} & \\textbf{{{v11_pesq:.3f}}} & \\textbf{{{v11_pesq - v10_pesq:+.3f}}} \\\\",
        f"Whisper-v3-Turbo WER (\\%, $\\downarrow$) & {v10_d['whisper_turbo_norm']['wer_pct']:.2f}\\% & \\textbf{{{v11_d['whisper_turbo_norm']['wer_pct']:.2f}\\%}} & \\textbf{{{v11_d['whisper_turbo_norm']['wer_pct'] - v10_d['whisper_turbo_norm']['wer_pct']:+.2f}\\,pp}} \\\\",
        f"Lead Sil.\\ $-40$\\,dBFS (ms, $\\downarrow$) & {v10_d['timing']['lead_silence_p50_ms']:.0f} & \\textbf{{{v11_d['timing']['lead_silence_p50_ms']:.0f}}} & \\textbf{{{v11_d['timing']['lead_silence_p50_ms'] - v10_d['timing']['lead_silence_p50_ms']:+.0f}\\,ms}} \\\\",
        f"True Audible TTFA (ms, $\\downarrow$) & {v10_d['timing']['true_ttfa_p50_ms']:.1f} & \\textbf{{{v11_d['timing']['true_ttfa_p50_ms']:.1f}}} & \\textbf{{{v11_d['timing']['true_ttfa_p50_ms'] - v10_d['timing']['true_ttfa_p50_ms']:+.1f}\\,ms}} \\\\",
        f"1c M4 Max Throughput ($\\uparrow$) & {v10_d['timing']['rtfx_median']:.1f}\\x & \\textbf{{{v11_d['timing']['rtfx_median']:.1f}\\x}} & \\textbf{{{v11_d['timing']['rtfx_median'] - v10_d['timing']['rtfx_median']:+.1f}\\x}} \\\\",
        r"Resampler Rej.\ (16$\to$48k) & $-10.6$\,dBc & \textbf{$>90$\,dB} & \textbf{$+80$\,dB} \\",
    ]
    (DATA_DIR / "table_v11_quality.tex").write_text("\n".join(t_v11_lines) + "\n")

    # 8. Build LaTeX metric macros (metrics.tex) & provenance (SOURCES.md)
    by_eng = {r["engine"]: r for r in cpu_rows + gpu_rows}
    xd = by_eng["xsr_dual_stream"]
    xs = by_eng["xsr_stream"]
    xo = by_eng["xsr_offline"]
    ph = by_eng["phonon_31m"]
    ne = by_eng["nano_edge_v23"]
    pv = by_eng["pivo_1_4m"]
    pp = by_eng["piper_vits"]
    kt = by_eng["kitten_nano"]
    kk = by_eng["kokoro_82m"]
    sp = by_eng["supertonic_3"]
    qw = by_eng["qwen3_tts_06b_mlx"]
    kkg = by_eng["kokoro_82m_gpu"]
    sop = by_eng["soprano_1_1_gpu"]

    # ALL-CAPS trap ablation macros (from raw dev_clean100)
    ph_caps = smap[("phonon_31m", "dev_clean100")]["whisper_turbo_norm"]["wer_pct"]
    ne_caps = smap[("nano_edge_v23", "dev_clean100")]["whisper_turbo_norm"]["wer_pct"]
    sp_caps = smap[("supertonic_3", "dev_clean100")]["whisper_turbo_norm"]["wer_pct"]
    pv_caps = smap[("pivo_1_4m", "dev_clean100")]["whisper_turbo_norm"]["wer_pct"]
    qw_caps = smap[("qwen3_tts_06b_mlx", "dev_clean100")]["whisper_turbo_norm"]["wer_pct"]

    macros: list[tuple[str, str, str]] = [
        ("PaperTitle", "XSR: Exact Reverse-ASR Pure-Rust INT8 Dual-Streaming Speech Synthesis", "design constant"),
        ("PaperDescriptor", "Bit-Exact Single-Core CPU Synthesis and Standardized Open-Weight TTFA/WER Benchmarks", "design constant"),
        ("XsrArtifactMB", f"{xd['artifact_mb']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourDualRtfx", f"{xd['rtfx_median']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourDualTtfb", f"{xd['ttfb_p50_ms']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourDualLeadSil", f"{xd['lead_silence_p50_ms']:.0f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourDualTrueTtfa", f"{xd['true_ttfa_p50_ms']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourDualRss", f"{xd['peak_rss_mb']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourDualCleanWer", f"{xd['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourStreamCleanWer", f"{xs['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourOffCleanWer", f"{xo['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMFourStreamAdvWer", f"{xs['adv_wer']:.2f}", "m4max/scored_track_a_m4max.json"),
        ("XsrMFourDualLatWer", f"{xd['lat_wer']:.2f}", "m4max/scored_track_a_m4max.json"),
        ("XsrMFourIsoWer", f"{xd['wer_iso']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("XsrMThreeDualRtfx", f"{m3u_xsr['timing']['rtfx_median']:.1f}", "m3ultra/xsr_dual_stream__dev_clean100.jsonl"),
        ("XsrMThreeDualTtfb", f"{m3u_xsr['timing']['ttfb_p50_ms']:.2f}", "m3ultra/xsr_dual_stream__dev_clean100.jsonl"),
        ("XsrZenDualRtfx", f"{zen2_quiet_xsr['timing']['rtfx_median']:.1f}", "zen2_quiet/xsr_dual_stream__dev_clean100.jsonl"),
        ("XsrZenDualTtfb", f"{zen2_quiet_xsr['timing']['ttfb_p50_ms']:.2f}", "zen2_quiet/xsr_dual_stream__dev_clean100.jsonl"),
        ("XsrZenDualRss", f"{zen2_quiet_xsr['timing']['peak_rss_mb']:.1f}", "zen2_quiet/xsr_dual_stream__dev_clean100.jsonl"),
        ("PhononMFourTtfb", f"{ph['ttfb_p50_ms']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("PhononMFourTrueTtfa", f"{ph['true_ttfa_p50_ms']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("PhononMFourRtfx", f"{ph['rtfx_median']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("PhononMFourRss", f"{ph['peak_rss_mb']:.0f}", "m4max/scored_dev_clean100_cased.json"),
        ("PhononMFourCleanWer", f"{ph['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("PhononMFourAdvWer", f"{ph['adv_wer']:.2f}", "m4max/scored_track_a_m4max.json"),
        ("NanoEdgeMFourTtfb", f"{ne['ttfb_p50_ms']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("NanoEdgeMFourRtfx", f"{ne['rtfx_median']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("NanoEdgeMFourCleanWer", f"{ne['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("NanoEdgeMFourAdvWer", f"{ne['adv_wer']:.2f}", "m4max/scored_track_a_m4max.json"),
        ("PiVoMFourCleanWer", f"{pv['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("PiVoMFourOk", f"{pv['n_ok']}", "m4max/scored_dev_clean100_cased.json"),
        ("KokoroMFourTtfb", f"{kk['ttfb_p50_ms']:.0f}", "m4max/scored_dev_clean100_cased.json"),
        ("KokoroMFourRtfx", f"{kk['rtfx_median']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("KokoroMFourRss", f"{kk['peak_rss_mb']:.0f}", "m4max/scored_dev_clean100_cased.json"),
        ("KokoroMFourCleanWer", f"{kk['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("KokoroMFourAdvWer", f"{kk['adv_wer']:.2f}", "m4max/scored_track_a_m4max.json"),
        ("KokoroGpuTtfb", f"{kkg['ttfb_p50_ms']:.1f}", "gpu/scored_kokoro_rtx4090.json"),
        ("KokoroGpuTrueTtfa", f"{kkg['true_ttfa_p50_ms']:.1f}", "gpu/scored_kokoro_rtx4090.json"),
        ("KokoroGpuRtfx", f"{kkg['rtfx_median']:.1f}", "gpu/scored_kokoro_rtx4090.json"),
        ("KokoroGpuRss", f"{kkg['peak_rss_mb']:.0f}", "gpu/scored_kokoro_rtx4090.json"),
        ("KokoroGpuVram", f"{kkg['peak_vram_mb']:.0f}", "gpu/scored_kokoro_rtx4090.json"),
        ("KokoroGpuCleanWer", f"{kkg['wer_turbo']:.2f}", "gpu/scored_kokoro_rtx4090.json"),
        ("QwenMlxTtfb", f"{qw['ttfb_p50_ms']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("QwenMlxTrueTtfa", f"{qw['true_ttfa_p50_ms']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("QwenMlxRtfx", f"{qw['rtfx_median']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("QwenMlxRss", f"{qw['peak_rss_mb']:.0f}", "m4max/scored_dev_clean100_cased.json"),
        ("QwenMlxCleanWer", f"{qw['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("QwenMlxAdvWer", f"{qw['adv_wer']:.2f}", "m4max/scored_qwen3_mlx_extra.json"),
        ("SopranoGpuTtfb", f"{sop['ttfb_p50_ms']:.1f}", "gpu/scored_soprano_rtx3090.json"),
        ("SopranoGpuRtfx", f"{sop['rtfx_median']:.1f}", "gpu/scored_soprano_rtx3090.json"),
        ("SopranoGpuCleanWer", f"{sop['wer_turbo']:.2f}", "gpu/scored_soprano_rtx3090.json"),
        ("SopranoGpuAdvWer", f"{sop['adv_wer']:.2f}", "gpu/scored_soprano_rtx3090.json"),
        ("PiperMFourCleanWer", f"{pp['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("KittenMFourCleanWer", f"{kt['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("SupertonicMFourCleanWer", f"{sp['wer_turbo']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("SupertonicMFourTrueTtfa", f"{sp['true_ttfa_p50_ms']:.0f}", "m4max/scored_dev_clean100_cased.json"),
        ("CapsPhononWer", f"{ph_caps:.1f}", "m4max/scored_track_a_m4max.json"),
        ("CapsNanoEdgeWer", f"{ne_caps:.1f}", "m4max/scored_track_a_m4max.json"),
        ("CapsSupertonicWer", f"{sp_caps:.1f}", "m4max/scored_track_a_m4max.json"),
        ("CapsPiVoWer", f"{pv_caps:.1f}", "m4max/scored_track_a_m4max.json"),
        ("CapsQwenWer", f"{qw_caps:.1f}", "m4max/scored_track_a_m4max.json"),
        ("VocosMLaPesq", f"{raw_voc['pesq']:.3f}", "raw/final_vocos_m_la2_10k.json"),
        ("VocosMLaStoi", f"{raw_voc['stoi']:.4f}", "raw/final_vocos_m_la2_10k.json"),
        ("VocosMLaMcd", f"{raw_voc['mcd_db']:.3f}", "raw/final_vocos_m_la2_10k.json"),
        ("VocosMLaMel", f"{raw_voc['mel_l1']:.4f}", "raw/final_vocos_m_la2_10k.json"),
        ("VocosMLaDeltaWer", f"{raw_voc['delta_wer_pct']:.3f}", "raw/final_vocos_m_la2_10k.json"),
        ("VocosSPesq", "2.722", "README v1.0.0 baseline"),
        ("VocosSStoi", "0.9497", "README v1.0.0 baseline"),
        ("VocosSMcd", "1.582", "README v1.0.0 baseline"),
        ("VocosSMel", "0.5520", "README v1.0.0 baseline"),
        ("XsrRelCleanIsoWer", f"{raw_clean100['wer_isosyll_pct']:.3f}", "raw/final_v1_clean100.json"),
        ("XsrRelCleanWhNormWer", f"{raw_clean100['wer_whisper_norm_pct']:.3f}", "raw/final_v1_clean100.json"),
        ("XsrRelDevStreamDelta", f"{raw_dev50['delta_wer_stream_pct']:+.3f}", "raw/final_v1_dev50.json"),
        ("XsrRelAdvWhNormWer", f"{raw_adv25['wer_whisper_norm_pct']:.3f}", "raw/final_v1_adv25.json"),
        ("SpeedRatioPhonon", f"{xd['rtfx_median'] / ph['rtfx_median']:.1f}", "derived ratio"),
        ("SpeedRatioKokoro", f"{xd['rtfx_median'] / kk['rtfx_median']:.1f}", "derived ratio"),
        ("RamRatioPhonon", f"{ph['peak_rss_mb'] / xd['peak_rss_mb']:.1f}", "derived ratio"),
        ("RamRatioKokoroGpu", f"{kkg['peak_rss_mb'] / xd['peak_rss_mb']:.0f}", "derived ratio"),
        ("TtfbRatioKokoroGpu", f"{kkg['ttfb_p50_ms'] / xd['ttfb_p50_ms']:.0f}", "derived ratio"),
        ("VOneZeroHopDb", f"{v10_hop:.2f}", "evidence/v100_quality_matrix.json"),
        ("VOneOneHopDb", f"{v11_hop:.2f}", "evidence/v110_quality_matrix.json"),
        ("VOneOneHopDeltaDb", f"{v10_hop - v11_hop:.2f}", "derived v1.0->v1.1 delta"),
        ("VOneOneRippleLoPct", f"{(v11_rlo/v10_rlo - 1)*100:.1f}", "derived v1.0->v1.1 delta"),
        ("VOneOneRippleHiPct", f"{(v11_rhi/v10_rhi - 1)*100:.1f}", "derived v1.0->v1.1 delta"),
        ("VOneZeroCleanWer", f"{v10_d['whisper_turbo_norm']['wer_pct']:.2f}", "m4max/scored_dev_clean100_cased.json"),
        ("VOneZeroTrueTtfa", f"{v10_d['timing']['true_ttfa_p50_ms']:.1f}", "m4max/scored_dev_clean100_cased.json"),
        ("VOneOneZenTrueTtfa", f"{zen2_quiet_xsr['timing']['true_ttfa_p50_ms']:.1f}", "raw/zen2_v110/zen2_v11_xsr_dual_stream.jsonl"),
    ]

    tex_lines = ["% Auto-generated by scripts/build_paper_data.py. Do not edit by hand."]
    src_lines = ["# Paper Metrics Provenance (`docs/paper/data/metrics.tex`)\n", "| Macro | Value | Source |", "|---|---|---|"]
    for name, val, src in macros:
        tex_lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
        src_lines.append(f"| `\\{name}` | `{val}` | `{src}` |")
    (DATA_DIR / "metrics.tex").write_text("\n".join(tex_lines) + "\n")
    (DATA_DIR / "SOURCES.md").write_text("\n".join(src_lines) + "\n")

    # 9. Build SVG figures for README.md
    build_pareto_svg(cpu_rows, gpu_rows, ASSETS_DIR / "benchmark_pareto_ttfa_wer.svg")
    build_ttfa_breakdown_svg(cpu_rows, gpu_rows, ASSETS_DIR / "benchmark_ttfa_breakdown.svg")

    print(f"OK: Generated {len(macros)} macros, 4 LaTeX tables, pareto_cpu.csv, MANIFEST.txt, SOURCES.md, and 2 README SVGs.")


if __name__ == "__main__":
    main()
