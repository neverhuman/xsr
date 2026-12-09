#!/usr/bin/env python3
"""XSR v5 hero plot: v5 Super-Loss (human authenticity) vs speed (x real-time).

Reads only benchmarks/v5/summary/leaderboard_v5_superloss.csv (auto-compiled).
Plots ONLY the latest XSR version (older XSR rows are never drawn).
Usage: python3 scripts/plot_v5_hero.py   (also invoked by scripts/generate_v5_plots.py)
Dark PNG for README, light vector PDF for the paper.
"""
import argparse, re, csv, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator

THEMES = {
    "dark":  dict(bg="#0d1117", fg="#e6edf3", sub="#9da7b3", grid="#30363d", comp="#8b949e",
                  band="#a371f7", xsr="#3fb950", lin="#58a6ff"),
    "light": dict(bg="#ffffff", fg="#111827", sub="#4b5563", grid="#e5e7eb", comp="#8b95a3",
                  band="#006d77", xsr="#d9480f", lin="#256abf"),
}
SHORT = {
    "coqui_vits_ljs": "Coqui VITS", "vits_ljs_sherpa": "VITS-LJS", "piper_amy_medium": "Piper Amy",
    "parler_mini_v1": "Parler-TTS Mini", "kokoro_82m": "Kokoro-82M", "matcha_vocos": "Matcha+Vocos",
    "piper_vits": "Piper lessac", "kokoro_v1_sherpa": "Kokoro v0.19", "piper_ryan_high": "Piper Ryan",
    "mms_tts": "MMS-TTS", "vits_vctk_sherpa": "VITS-VCTK", "kokoro_82m_gpu": "Kokoro-82M (GPU)",
    "qwen3_tts_06b_mlx": "Qwen3-TTS (GPU)", "silero_v3": "Silero v3", "soprano_1_1_gpu": "Soprano (GPU)",
    "f5_tts": "F5-TTS", "melotts": "MeloTTS", "pocket_tts": "Pocket-TTS", "phonon_31m": "Phonon-31M",
    "nano_edge_v23": "Nano-Edge", "supertonic_3": "Supertonic 3", "bark_small": "Bark Small",
    "kitten_nano": "KittenTTS", "speecht5": "SpeechT5", "pivo_1_4m": "Pivo 1.4M",
}
LABEL = {"f5_tts", "bark_small", "parler_mini_v1", "kokoro_82m", "piper_vits", "kokoro_82m_gpu",
         "nano_edge_v23", "phonon_31m", "qwen3_tts_06b_mlx", "speecht5", "pivo_1_4m", "matcha_vocos",
         "coqui_vits_ljs"}
OFF = {"f5_tts": (8, -4), "bark_small": (8, -4), "parler_mini_v1": (8, -4), "kokoro_82m": (-7, 6, "right"),
       "piper_vits": (8, -6, "left"), "kokoro_82m_gpu": (6, -14), "nano_edge_v23": (8, 0, "left"),
       "phonon_31m": (-8, 6, "right"), "qwen3_tts_06b_mlx": (8, -3, "left"), "speecht5": (8, -4),
       "pivo_1_4m": (-6, -14, "right"), "matcha_vocos": (-5, -16, "right"), "piper_amy_medium": (-8, 8, "right"),
       "coqui_vits_ljs": (8, 6)}

def load(p):
    rows = list(csv.DictReader(open(p)))
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None
    for r in rows:
        r["x"], r["y"], r["utmos"] = f(r, "rtfx_med"), f(r, "v5_super_loss"), f(r, "utmos22_mean")
    return rows

def latest_xsr_rows(rows):
    """Return only the XSR row(s) with the highest version number parsed from engine_id (e.g. xsr_v5_...)."""
    xs = [r for r in rows if r["category"] == "xsr" and r["x"]]
    ver = lambda r: tuple(int(n) for n in re.findall(r"\d+", r["engine_id"].split("_", 1)[-1])[:3]) or (0,)
    top = max(ver(r) for r in xs)
    return [r for r in xs if ver(r) == top]

def xsr_ver(r):
    return int(re.findall(r"\d+", r["engine_id"].split("_", 1)[-1])[0])

def xsr_note(r):
    """Footnote for the plotted XSR point, derived from its leaderboard row (preview vs shipped)."""
    if "preview" in r["engine_id"]:
        return (f"XSR v{xsr_ver(r)} point = Stage 1B vocoder preview (copy-synthesis, n={r['n_utts']}), "
                f"not the final end-to-end v5 model.")
    return (f"XSR v{xsr_ver(r)} = shipped Pure-Rust INT8 bundle, n={r['n_utts']} dev_clean100_cased prompts, 1 Apple M3 Ultra core.")


def plot(rows, theme, out, dpi=300):
    c = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    fig, ax = plt.subplots(figsize=(12, 7.2) if theme == "dark" else (9, 5.5), facecolor=c["bg"])
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values(): s.set_color(c["grid"])
    ax.tick_params(colors=c["fg"], labelsize=13)
    ax.grid(True, which="major", color=c["grid"], lw=0.8, alpha=0.7)

    humans = [r for r in rows if r["category"] == "real_human"]
    hmax = max(r["y"] for r in humans)
    ax.axhspan(-0.05, hmax, color=c["band"], alpha=0.16, lw=0)
    ax.text(3.6e-3, hmax / 2, f"Real humans ({min(r['y'] for r in humans):.3f}–{hmax:.3f})",
            color=c["band"], fontsize=12.5, fontweight="bold", va="center")

    comp = [r for r in rows if r["category"].startswith("oss") and r["x"]]
    ax.scatter([r["x"] for r in comp], [r["y"] for r in comp], s=70, color=c["comp"], alpha=0.75,
               edgecolor=c["bg"], lw=0.8, zorder=3, label="Open-source TTS (25 systems)")
    lbl_fs = 10.5 if theme == "dark" else 9.2
    for r in comp:
        if r["engine_id"] in LABEL:
            o = OFF.get(r["engine_id"], (8, 4)); ha = o[2] if len(o) > 2 else "left"
            ax.annotate(SHORT[r["engine_id"]], (r["x"], r["y"]), xytext=o[:2], textcoords="offset points",
                        fontsize=lbl_fs, color=c["sub"], ha=ha, va="center")

    # By design: plot ONLY the latest XSR release. Older XSR rows (v3, v4, ...) are never drawn,
    # so re-renders stay latest-version-only even if new XSR rows are added to the leaderboard.
    xsr = latest_xsr_rows(rows)
    if len(xsr) != 1:
        raise SystemExit(f"expected exactly one latest-XSR row, got {[r['engine_id'] for r in xsr]}")
    v5 = xsr[0]
    ax.scatter([v5["x"]], [v5["y"]], s=900 if theme == "dark" else 680, marker="*", color=c["xsr"], edgecolor=c["fg"], lw=1.4, zorder=6,
               label=f"XSR v{xsr_ver(v5)}{' (preview)' if 'preview' in v5['engine_id'] else ''}")
    ax.annotate(f"XSR v{xsr_ver(v5)}\n{v5['x']:.1f}× real-time\nSuper-Loss {v5['y']:.3f}",
                (v5["x"], v5["y"]), xytext=(26, 0) if theme == "dark" else (22, 0), textcoords="offset points", ha="left", va="center",
                fontsize=15 if theme == "dark" else 13.5, fontweight="bold", color=c["xsr"],
                arrowprops=dict(arrowstyle="-", color=c["xsr"], lw=1.6))

    ax.set_xscale("log")
    ax.set_xlim(3e-3, 4000)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.axvline(1, color=c["sub"], lw=1, ls="--", alpha=0.6)
    ax.text(1.08, 1.2, "← slower than\n    real-time", color=c["sub"], fontsize=10.5, ha="left", va="center")
    ax.set_ylim(1.85, -0.05)  # inverted: more human-like is up
    ax.set_xlabel("Speed: × real-time (log scale) — higher is faster →", color=c["fg"], fontsize=14)
    ax.set_ylabel("v5 Super-Loss  (lower = more human) ↑", color=c["fg"], fontsize=14)
    # The paper (light theme) carries title/context in its LaTeX caption; the README (dark) shows them in-image.
    if theme == 'dark':
        fig.suptitle(f"XSR v{xsr_ver(v5)}: the most human-like voice of any system above 10× real-time", color=c["fg"], fontsize=20 if theme == "dark" else 15.5,
                     fontweight="bold", x=0.06, ha="left", y=0.985)
        ax.set_title("v5 Super-Loss (sample-rate-fair human-authenticity loss) vs median throughput · 30-system benchmark",
                     color=c["sub"], fontsize=12, loc="left", pad=10)
    leg = ax.legend(loc="lower left", frameon=True, fontsize=11.5, facecolor=c["bg"], edgecolor=c["grid"],
                    labelcolor=c["fg"], markerscale=0.7)
    if theme == 'dark':
        fig.text(0.06, 0.012,
                 xsr_note(v5) + "\n"
                 "CPU systems: 1 core (Apple M3 Ultra / M4 Max, Threadripper 3995WX); GPU systems at GPU speed.\n"
                 "Source: benchmarks/v5/summary/leaderboard_v5_superloss.csv",
                 color=c["sub"], fontsize=9.5 if theme == "dark" else 8.3, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97) if theme == "dark" else (0, 0, 1, 1))
    fig.savefig(out, dpi=dpi, facecolor=c["bg"])
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmarks/v5/summary/leaderboard_v5_superloss.csv")
    ap.add_argument("--png", default="docs/plots/v5/v5_hero_superloss_speed.png")
    ap.add_argument("--pdf", default="docs/paper/figures/v5_hero_superloss_speed.pdf")
    a = ap.parse_args()
    rows = load(a.csv)
    plot(rows, "dark", a.png)
    plot(rows, "light", a.pdf)
