#!/usr/bin/env python3
"""Generate publication-grade Retina-sharp SVG loss & Dual-Oracle WER plots for README.md.

Zero third-party plotting dependencies (pure stdlib SVG) reading directly from real XSR
training logs (`metrics.jsonl`) and Dual-Oracle `scoreboard.jsonl` + final bake-off JSONs!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Any


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _smooth(vals: list[float], alpha: float = 0.25) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _polyline(pts: list[tuple[float, float]], color: str, width: float = 2.4, dash: str = "") -> str:
    if len(pts) < 2:
        return ""
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{d} points="{pstr}"/>'


def _panel_frame(
    x0: float, y0: float, w: float, h: float, title: str, xlabel: str, ylabel: str,
    xmin: float, xmax: float, ymin: float, ymax: float, x_ticks: list[float], y_ticks: list[float],
    x_fmt=lambda v: f"{v:g}", y_fmt=lambda v: f"{v:g}",
) -> tuple[str, Any, Any]:
    def sx(v: float) -> float:
        return x0 + w * (v - xmin) / max(1e-9, xmax - xmin)

    def sy(v: float) -> float:
        return y0 + h - h * (v - ymin) / max(1e-9, ymax - ymin)

    parts: list[str] = []
    parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{x0 + 12:.1f}" y="{y0 - 12:.1f}" fill="#f8fafc" font-size="14" font-weight="700">{title}</text>')

    for yt in y_ticks:
        if ymin - 1e-6 <= yt <= ymax + 1e-6:
            yy = sy(yt)
            parts.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + w:.1f}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_fmt(yt)}</text>')

    for xt in x_ticks:
        if xmin - 1e-6 <= xt <= xmax + 1e-6:
            xx = sx(xt)
            parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0 + h:.1f}" stroke="#1e293b" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0 + h + 17:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{x_fmt(xt)}</text>')

    parts.append(f'<text x="{x0 + w / 2:.1f}" y="{y0 + h + 37:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600">{xlabel}</text>')
    parts.append(
        f'<text x="{x0 - 44:.1f}" y="{y0 + h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" '
        f'transform="rotate(-90 {x0 - 44:.1f} {y0 + h / 2:.1f})">{ylabel}</text>'
    )
    return "\n".join(parts), sx, sy


def _legend(x: float, y: float, items: list[tuple[str, str, str]]) -> str:
    out: list[str] = []
    out.append(f'<rect x="{x - 8:.1f}" y="{y - 12:.1f}" width="215" height="{len(items) * 19 + 12:.1f}" rx="6" fill="#020617" fill-opacity="0.78" stroke="#334155" stroke-width="1"/>')
    for i, (label, color, dash) in enumerate(items):
        yy = y + i * 19
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{x:.1f}" y1="{yy:.1f}" x2="{x + 20:.1f}" y2="{yy:.1f}" stroke="{color}" stroke-width="2.6"{d}/>')
        out.append(f'<text x="{x + 28:.1f}" y="{yy + 4:.1f}" fill="#e2e8f0" font-size="11">{label}</text>')
    return "\n".join(out)


def generate_training_loss_svg(
    voc_s_path: str,
    voc_m_path: str,
    cl_stage3a_path: str,
    cl_stage3b_path: str,
    out_svg: str,
) -> None:
    voc_s = [r for r in _load_jsonl(voc_s_path) if "loss_mel" in r]
    voc_m = [r for r in _load_jsonl(voc_m_path) if "loss_mel" in r]
    cl_a = [r for r in _load_jsonl(cl_stage3a_path) if "l1_post" in r]
    cl_b = [r for r in _load_jsonl(cl_stage3b_path) if "l1_post" in r]

    # Combine Stage 3A + Stage 3B into continuous closed-loop trajectory
    cl_steps: list[float] = []
    cl_l1: list[float] = []
    cl_dur: list[float] = []
    cl_feat: list[float] = []
    stage3b_split = 0.0
    for r in cl_a:
        cl_steps.append(float(r["step"]))
        cl_l1.append(float(r["l1_post"]))
        cl_dur.append(float(r["l_dur"]))
        cl_feat.append(float(r.get("l_feat", 0.0)) / 10.0)  # scaled /10 for shared axis clarity
    stage3b_split = cl_steps[-1] if cl_steps else 0.0
    for r in cl_b:
        cl_steps.append(stage3b_split + float(r["step"]))
        cl_l1.append(float(r["l1_post"]))
        cl_dur.append(float(r["l_dur"]))
        cl_feat.append(float(r.get("l_feat", 0.0)) / 10.0)

    W, H = 1120, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; background: #020617; border-radius: 12px;">',
        f'<rect width="{W}" height="{H}" rx="12" fill="#020617"/>',
        '<text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="800">XSR v1.0.0 — Training Loss Convergence (Vocoder &amp; Closed-Loop XSR ⇄ JSR)</text>',
    ]

    # Left panel: Vocoder Mel L1 (VOCOS_S vs VOCOS_M_LA2)
    max_vs = max([r["step"] for r in voc_s] + [r["step"] for r in voc_m] + [10000])
    max_vm = max([r["step"] for r in voc_m] + [10000])
    # Plot both on 0..max_vm*1.05 zoom (and annotate VOCOS_S 72k asymptote!)
    x_max_l = max(10000.0, math.ceil(max_vm / 2000.0) * 2000.0)
    frame_l, sxl, syl = _panel_frame(
        72, 78, 460, 295,
        "Stage 1 Vocoder Mel L1: VOCOS_M_LA2 (20ms LA) vs VOCOS_S",
        "Training Steps (first 10k+ zoom)", "Mel L1 Loss (lower is better)",
        0.0, x_max_l, 0.35, 1.35,
        [i * (x_max_l / 5.0) for i in range(6)],
        [0.4, 0.6, 0.8, 1.0, 1.2],
        x_fmt=lambda v: f"{int(v/1000)}k" if v >= 1000 else "0",
        y_fmt=lambda v: f"{v:.1f}",
    )
    parts.append(frame_l)

    # VOCOS_S 72k asymptote reference line
    vs_tail = [float(r["loss_mel"]) for r in voc_s[-15:]]
    if vs_tail:
        vs_72k = sum(vs_tail) / len(vs_tail)
        y72 = syl(max(0.35, min(1.35, vs_72k)))
        parts.append(f'<line x1="72" y1="{y72:.1f}" x2="532" y2="{y72:.1f}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4"/>')
        parts.append(f'<text x="526" y="{y72 - 6:.1f}" text-anchor="end" fill="#fbbf24" font-size="10.5">VOCOS_S 72k final ({vs_72k:.3f})</text>')

    vs_sub = [r for r in voc_s if r["step"] <= x_max_l and float(r["loss_mel"]) <= 1.35]
    if vs_sub:
        sm = _smooth([float(r["loss_mel"]) for r in vs_sub], 0.25)
        pts = [(sxl(float(r["step"])), syl(max(0.35, min(1.35, v)))) for r, v in zip(vs_sub, sm, strict=True)]
        parts.append(_polyline(pts, "#f59e0b", 2.2, "6,3"))

    vm_sub = [r for r in voc_m if float(r["loss_mel"]) <= 1.35]
    if vm_sub:
        sm = _smooth([float(r["loss_mel"]) for r in vm_sub], 0.30)
        pts = [(sxl(float(r["step"])), syl(max(0.35, min(1.35, v)))) for r, v in zip(vm_sub, sm, strict=True)]
        parts.append(_polyline(pts, "#38bdf8", 2.8))
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4.2" fill="#38bdf8" stroke="#020617" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx - 6:.1f}" y="{ly + 16:.1f}" text-anchor="end" fill="#7dd3fc" font-size="11" font-weight="700">{sm[-1]:.3f} @ {int(vm_sub[-1]["step"])//1000}k</text>')

    parts.append(_legend(305, 102, [
        ("VOCOS_M_LA2 (d=384, MR-STFT)", "#38bdf8", ""),
        ("VOCOS_S (d=256, causal baseline)", "#f59e0b", "6,3"),
    ]))

    # Right panel: Stage 3A -> Stage 3B Closed-Loop Acoustic Losses
    x_max_r = max(1000.0, math.ceil((cl_steps[-1] if cl_steps else 3000.0) / 500.0) * 500.0)
    frame_r, sxr, syr = _panel_frame(
        616, 78, 468, 295,
        "Stage 3A (Closed-Loop TTS-MWER) → Stage 3B (INT8 QAT)",
        "Worker Optimization Steps (xbabe1 RTX 4090, 960h LibriSpeech)", "Loss Value (lower is better)",
        0.0, x_max_r, 0.10, 0.90,
        [i * (x_max_r / 5.0) for i in range(6)],
        [0.15, 0.30, 0.45, 0.60, 0.75, 0.90],
        x_fmt=lambda v: f"{int(v)}",
        y_fmt=lambda v: f"{v:.2f}",
    )
    parts.append(frame_r)

    if stage3b_split > 0 and cl_b:
        xs = sxr(stage3b_split)
        parts.append(f'<line x1="{xs:.1f}" y1="78" x2="{xs:.1f}" y2="373" stroke="#a855f7" stroke-width="1.6" stroke-dasharray="5,4"/>')
        parts.append(f'<text x="{xs + 6:.1f}" y="94" fill="#c084fc" font-size="11" font-weight="700">Stage 3B INT8 QAT →</text>')

    if cl_steps:
        for vals, col, dash in [
            (_smooth(cl_l1, 0.22), "#22c55e", ""),
            (_smooth(cl_dur, 0.22), "#38bdf8", ""),
            (_smooth(cl_feat, 0.22), "#f472b6", "5,3"),
        ]:
            pts = [(sxr(x), syr(max(0.10, min(0.90, v)))) for x, v in zip(cl_steps, vals, strict=True)]
            parts.append(_polyline(pts, col, 2.4, dash))

    parts.append(_legend(854, 102, [
        ("PostNet Mel L1 (l1_post)", "#22c55e", ""),
        ("Duration Loss (l_dur)", "#38bdf8", ""),
        ("JSR Speech LPIPS (÷10)", "#f472b6", "5,3"),
    ]))

    parts.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


def generate_wer_and_vocoder_svg(
    scoreboard_path: str,
    stage2b_baseline_json: str,
    final_eval_json: str,
    out_svg: str,
) -> None:
    sb = _load_jsonl(scoreboard_path)

    # Extract ordered acoustic progression points: Stage 2B baseline -> Stage 3A syncs 100..900 -> Stage 3B QAT -> Final Soup
    ac_pts: list[dict[str, Any]] = []
    if os.path.exists(stage2b_baseline_json):
        d = json.load(open(stage2b_baseline_json, encoding="utf-8"))
        ac_pts.append({
            "label": "S2B",
            "iso": d.get("wer_isosyll_pct"),
            "w_raw": d.get("wer_whisper_pct"),
            "w_norm": d.get("wer_whisper_norm_pct"),
        })

    seen_ck: set[str] = set()
    for r in sb:
        if r.get("mode") != "bundle":
            continue
        run = str(r.get("run", ""))
        ck = str(r.get("ckpt", ""))
        if "closedloop" not in run and "stage3b" not in run:
            continue
        if ck == "hub_sync_0000218.pt":
            continue  # aborted pre-seed artifact
        tag_key = f"{run}:{ck}"
        if tag_key in seen_ck:
            continue
        seen_ck.add(tag_key)
        step_num = "".join(ch for ch in ck if ch.isdigit())
        s_int = int(step_num) if step_num else 0
        prefix = "3B-" if "stage3b" in run else "3A-"
        ac_pts.append({
            "label": f"{prefix}{s_int}",
            "iso": r.get("wer_isosyll_pct"),
            "w_raw": r.get("wer_whisper_pct"),
            "w_norm": r.get("wer_whisper_norm_pct"),
            "v1_pass": bool(r.get("v1_pass", False)),
        })

    if os.path.exists(final_eval_json):
        d = json.load(open(final_eval_json, encoding="utf-8"))
        ac_pts.append({
            "label": "v1.0.0",
            "iso": d.get("wer_isosyll_pct"),
            "w_raw": d.get("wer_whisper_pct"),
            "w_norm": d.get("wer_whisper_norm_pct"),
            "v1_pass": bool(d.get("v1_pass", False)),
            "is_final": True,
        })

    # Vocoder progression (VOCOS_M_LA2 checkpoints from scoreboard)
    voc_m_pts: dict[int, dict[str, Any]] = {}
    voc_s_best = {"step": 72000, "pesq": 2.722, "stoi": 0.9497, "mcd_db": 1.582}
    for r in sb:
        if r.get("mode") != "vocoder":
            continue
        if "vocos_m_la2" in str(r.get("run", "")) or int(r.get("step", 0)) in (4000, 6000, 8000, 10000, 12000):
            st = int(r.get("step", 0))
            if st <= 20000 and r.get("pesq"):
                voc_m_pts[st] = r
    voc_m_sorted = [voc_m_pts[k] for k in sorted(voc_m_pts)]

    W, H = 1120, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; background: #020617; border-radius: 12px;">',
        f'<rect width="{W}" height="{H}" rx="12" fill="#020617"/>',
        '<text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="800">XSR v1.0.0 — Dual-Oracle Streaming WER &amp; VOCOS_M_LA2 Quality Progression</text>',
    ]

    # Left panel: Dual-Oracle WER across 40-Speaker Multi-Voice Streaming (4,8,16)
    n_ac = max(2, len(ac_pts))
    frame_l, sxl, syl = _panel_frame(
        72, 78, 490, 295,
        "40-Speaker Streaming (4,8,16) Dual-Oracle WER (%)",
        "Closed-Loop Checkpoint Progression (Stage 2B → 3A TTS-MWER → 3B QAT → Final)", "Word Error Rate % (lower is better)",
        0.0, float(n_ac - 1), 2.5, 6.5,
        [],
        [2.5, 3.5, 4.5, 5.0, 5.5, 6.5],
        y_fmt=lambda v: f"{v:.1f}%",
    )
    parts.append(frame_l)

    # 5.0% v1.0.0 Release Gate line
    y_gate = syl(5.0)
    parts.append(f'<line x1="72" y1="{y_gate:.1f}" x2="562" y2="{y_gate:.1f}" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="556" y="{y_gate - 6:.1f}" text-anchor="end" fill="#f87171" font-size="10.5" font-weight="700">v1.0.0 Release Gate (≤ 5.0% WER)</text>')

    pts_iso, pts_wn, pts_wr = [], [], []
    step_lbl = max(1, (n_ac + 6) // 7)
    for i, p in enumerate(ac_pts):
        xx = sxl(float(i))
        if i % step_lbl == 0 or i == n_ac - 1:
            parts.append(f'<text x="{xx:.1f}" y="390" text-anchor="middle" fill="#94a3b8" font-size="10">{p["label"]}</text>')
        if p.get("iso") is not None:
            pts_iso.append((xx, syl(max(2.5, min(6.5, float(p["iso"]))))))
        if p.get("w_norm") is not None:
            pts_wn.append((xx, syl(max(2.5, min(6.5, float(p["w_norm"]))))))
        if p.get("w_raw") is not None:
            pts_wr.append((xx, syl(max(2.5, min(6.5, float(p["w_raw"]))))))

    parts.append(_polyline(pts_wr, "#94a3b8", 1.8, "4,3"))
    parts.append(_polyline(pts_wn, "#38bdf8", 2.8))
    parts.append(_polyline(pts_iso, "#22c55e", 2.8))

    for arr, col in [(pts_iso, "#22c55e"), (pts_wn, "#38bdf8")]:
        for idx, (px, py) in enumerate(arr):
            r_sz = 5.0 if idx == len(arr) - 1 else 3.2
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r_sz}" fill="{col}" stroke="#020617" stroke-width="1.3"/>')

    if ac_pts:
        last = ac_pts[-1]
        if last.get("iso") is not None:
            lx, ly = pts_iso[-1]
            parts.append(f'<text x="{lx - 6:.1f}" y="{ly + 16:.1f}" text-anchor="end" fill="#4ade80" font-size="11" font-weight="700">JSR: {last["iso"]:.2f}%</text>')
        if last.get("w_norm") is not None:
            lx, ly = pts_wn[-1]
            parts.append(f'<text x="{lx - 6:.1f}" y="{ly - 9:.1f}" text-anchor="end" fill="#7dd3fc" font-size="11" font-weight="700">Whisper: {last["w_norm"]:.2f}%</text>')

    parts.append(_legend(84, 102, [
        ("Oracle A: isosyll v5.0.0 WER", "#22c55e", ""),
        ("Oracle B: Whisper Norm WER", "#38bdf8", ""),
        ("Oracle B: Whisper Raw WER", "#94a3b8", "4,3"),
    ]))

    # Right panel: VOCOS_M_LA2 PESQ & MCD progression vs 72k VOCOS_S
    max_step = max([int(r["step"]) for r in voc_m_sorted] + [10000])
    frame_r, sxr, syr = _panel_frame(
        636, 78, 448, 295,
        "VOCOS_M_LA2 Wideband PESQ & MCD vs 72k VOCOS_S",
        "VOCOS_M_LA2 Training Steps", "Wideband PESQ (higher is better) / MCD dB",
        2000.0, float(max_step + 500), 1.0, 3.6,
        [2000, 4000, 6000, 8000, 10000, 12000],
        [1.2, 1.8, 2.4, 3.0, 3.6],
        x_fmt=lambda v: f"{int(v/1000)}k",
        y_fmt=lambda v: f"{v:.1f}",
    )
    parts.append(frame_r)

    # VOCOS_S 72k PESQ reference line
    y_vs = syr(voc_s_best["pesq"])
    parts.append(f'<line x1="636" y1="{y_vs:.1f}" x2="1084" y2="{y_vs:.1f}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="1078" y="{y_vs - 6:.1f}" text-anchor="end" fill="#fbbf24" font-size="10.5">VOCOS_S 72k PESQ ({voc_s_best["pesq"]:.2f})</text>')

    pts_pesq = [(sxr(float(r["step"])), syr(float(r["pesq"]))) for r in voc_m_sorted]
    pts_mcd = [(sxr(float(r["step"])), syr(float(r["mcd_db"]))) for r in voc_m_sorted if r.get("mcd_db")]
    parts.append(_polyline(pts_pesq, "#38bdf8", 3.0))
    parts.append(_polyline(pts_mcd, "#a855f7", 2.4, "5,3"))

    for r, (px, py) in zip(voc_m_sorted, pts_pesq, strict=True):
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="#38bdf8" stroke="#020617" stroke-width="1.4"/>')
        parts.append(f'<text x="{px:.1f}" y="{py - 9:.1f}" text-anchor="middle" fill="#7dd3fc" font-size="10.5" font-weight="700">{float(r["pesq"]):.2f}</text>')
    for r, (px, py) in zip(voc_m_sorted, pts_mcd, strict=True):
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="#a855f7" stroke="#020617" stroke-width="1.3"/>')
        parts.append(f'<text x="{px:.1f}" y="{py + 15:.1f}" text-anchor="middle" fill="#d8b4fe" font-size="10">{float(r["mcd_db"]):.2f} dB</text>')

    parts.append(_legend(648, 102, [
        ("VOCOS_M_LA2 PESQ (↑)", "#38bdf8", ""),
        ("VOCOS_M_LA2 MCD dB (↓)", "#a855f7", "5,3"),
        ("VOCOS_S 72k Baseline PESQ", "#f59e0b", "5,4"),
    ]))

    parts.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xsr-data", default="/mnt/xbabe3-external/xsr")
    ap.add_argument("--out-dir", default="/home/ubuntu/xsr/docs/assets")
    ap.add_argument("--stage2b-json", default="/mnt/xbabe3-external/xsr/evals/stage2b_baseline_dev50.json")
    ap.add_argument("--final-json", default="/mnt/xbabe3-external/xsr/evals/final_v1_dev50.json")
    ap.add_argument("--stage3a-metrics", default="/mnt/xbabe3-external/xsr/runs/stage3a_archive/metrics_xbabe1.jsonl")
    ap.add_argument("--stage3b-metrics", default="/mnt/xbabe3-external/xsr/runs/stage3a_archive/metrics_stage3b_xbabe1.jsonl")
    a = ap.parse_args()

    generate_training_loss_svg(
        voc_s_path=os.path.join(a.xsr_data, "runs/vocos_s_libri460/metrics.jsonl"),
        voc_m_path=os.path.join(a.xsr_data, "runs/vocos_m_la2_libri460_v1/metrics.jsonl"),
        cl_stage3a_path=a.stage3a_metrics,
        cl_stage3b_path=a.stage3b_metrics,
        out_svg=os.path.join(a.out_dir, "training_loss_curves.svg"),
    )
    generate_wer_and_vocoder_svg(
        scoreboard_path=os.path.join(a.xsr_data, "evals/scoreboard.jsonl"),
        stage2b_baseline_json=a.stage2b_json,
        final_eval_json=a.final_json,
        out_svg=os.path.join(a.out_dir, "wer_and_vocoder_progression.svg"),
    )
    print(f"[plots] Generated SVG figures in {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
