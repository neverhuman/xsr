#!/usr/bin/env python3
"""Generate Pure-Rust 48 kHz karaoke MP4 videos and lossless A/B WAV samples for XSR v6 Kestrel.

Outputs:
  docs/demo/samples/v6/{studio_narration,semiotic_technical,expressive_dialogue}.{wav,json}
  docs/demo/samples/v5/{studio_narration,semiotic_technical,expressive_dialogue}.{wav,json}
  docs/demo/videos/{studio_narration,semiotic_technical,expressive_dialogue}.mp4

Usage:
  python3 scripts/render_readme_karaoke_demo.py
  python3 scripts/render_readme_karaoke_demo.py --verify
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "docs" / "demo"
SAMPLES_DIR = DEMO_DIR / "samples"
VIDEOS_DIR = DEMO_DIR / "videos"

V6_MODEL = REPO_ROOT / "models" / "xsr-v6.0.0-jenny-48k"
V5_MODEL = REPO_ROOT / "models" / "xsr-v5.0.0-jenny-48k"

WIDTH = 1280
HEIGHT = 420
FPS = 60
MAX_MP4_BYTES = 1_500_000  # 1.5 MB ceiling per README video

HEADER_TEXT = "XSR v6 Kestrel \u00b7 Pure-Rust INT8 \u00b7 48 kHz \u00b7 68\u00d7 RT on 1 core"

SAMPLES: list[dict[str, str]] = [
    {
        "id": "studio_narration",
        "badge": "01 \u00b7 STUDIO NARRATION",
        "title": "Studio Narration",
        "text": (
            "Streaming forty-eight kilohertz studio speech on a single CPU core, "
            "in one hundred percent pure Rust \u2014 sixty-eight times faster than real "
            "time with sub-ten-millisecond latency."
        ),
    },
    {
        "id": "semiotic_technical",
        "badge": "02 \u00b7 SEMIOTIC & TECHNICAL",
        "title": "Semiotic & Technical",
        "text": (
            "In 2026, XSR v6.0.0 shipped at 57.2 MiB, drawing 0.067 joules per "
            "audio second on Apple M3 Ultra \u2014 that is 14,861 hours of speech per "
            "kilowatt-hour."
        ),
    },
    {
        "id": "expressive_dialogue",
        "badge": "03 \u00b7 EXPRESSIVE DIALOGUE",
        "title": "Expressive Dialogue",
        "text": (
            "Listen closely to the pause before a question: can a compact CPU "
            "model sound genuinely human, breath by breath, without a GPU or "
            "cloud API?"
        ),
    },
]

# Palette matching GitHub Dark (#0d1117) + Kestrel Ember (#ff3d00)
BG_OUTER = (13, 17, 23)
BG_CARD = (17, 22, 31)
BORDER_CARD = (33, 40, 54)
DIVIDER_COLOR = (31, 38, 51)
ACCENT_EMBER = (255, 61, 0)
ACCENT_EMBER_SOFT = (255, 109, 58)
ACCENT_GLOW = (92, 30, 18)
TEXT_ACTIVE = (255, 255, 255)
TEXT_SPOKEN = (230, 237, 243)
TEXT_FUTURE = (125, 133, 144)
TEXT_HEADER = (201, 209, 217)
TEXT_MUTED = (139, 148, 158)
WAVE_UNPLAYED = (43, 52, 68)
BADGE_BG = (24, 31, 44)
BADGE_BORDER = (48, 54, 61)


def find_ffmpeg() -> tuple[str, str]:
    local_ffmpeg = Path("/home/ubuntu/.local/bin/ffmpeg")
    local_ffprobe = Path("/home/ubuntu/.local/bin/ffprobe")
    ffmpeg = str(local_ffmpeg) if local_ffmpeg.is_file() else (shutil.which("ffmpeg") or "ffmpeg")
    ffprobe = str(local_ffprobe) if local_ffprobe.is_file() else (shutil.which("ffprobe") or "ffprobe")
    return ffmpeg, ffprobe


def find_xsr_bin(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"--xsr-bin not found: {p}")
    candidates = [
        Path("/dev/shm/xsr_karaoke_target/release/xsr"),
        REPO_ROOT / "target" / "release" / "xsr",
        Path("/dev/shm/xsr_karaoke_target/debug/xsr"),
        REPO_ROOT / "target" / "debug" / "xsr",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "xsr binary not found; build it with `CARGO_TARGET_DIR=/dev/shm/xsr_karaoke_target cargo build --release -p xsr-cli`"
    )


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


SANS_REGULAR_PATHS = [
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-regular.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
]

SANS_BOLD_PATHS = [
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-bold.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
]

MONO_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

MONO_BOLD_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
]


def synthesize_sample(xsr_bin: Path, model_dir: Path, text: str, wav_path: Path, json_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(xsr_bin),
        "speak",
        "--model",
        str(model_dir),
        "--text",
        text,
        "-o",
        str(wav_path),
        "--timestamps-json",
        str(json_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(f"  [xsr] {model_dir.name} -> {wav_path.relative_to(REPO_ROOT)}: {res.stdout.strip()}")


def read_wav_rms_bars(wav_path: Path, n_bars: int = 128) -> tuple[list[float], int, float]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        assert sw == 2 and n_ch == 1, f"Expected mono PCM16 WAV, got ch={n_ch} sw={sw}"
        raw = wf.readframes(n_frames)
    samples = struct.unpack(f"<{n_frames}h", raw)
    duration_s = n_frames / float(sr)
    if n_frames == 0:
        return [0.05] * n_bars, sr, 0.0

    bars: list[float] = []
    for b in range(n_bars):
        i0 = int(b * n_frames / n_bars)
        i1 = max(i0 + 1, int((b + 1) * n_frames / n_bars))
        seg = samples[i0:i1]
        mean_sq = sum(s * s for s in seg) / float(len(seg))
        rms = math.sqrt(mean_sq) / 32768.0
        bars.append(rms)

    peak = max(bars) if bars else 1.0
    if peak < 1e-6:
        peak = 1.0
    # Gentle perceptual compression so breaths/fricatives remain crisp without flattening peaks
    norm_bars = [min(1.0, max(0.06, (v / peak) ** 0.62)) for v in bars]
    return norm_bars, sr, duration_s


def build_display_tokens(text: str, words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair full transcript surface tokens (including static '—') with timed word entries."""
    display_tokens: list[dict[str, Any]] = []
    wi = 0
    for raw_tok in text.split():
        if wi < len(words) and raw_tok == words[wi]["word"]:
            display_tokens.append(
                {
                    "text": raw_tok,
                    "start_ms": float(words[wi]["start_ms"]),
                    "end_ms": float(words[wi]["end_ms"]),
                    "timed": True,
                }
            )
            wi += 1
        else:
            display_tokens.append({"text": raw_tok, "timed": False})
    if wi != len(words):
        # Fallback: use timed words directly if transcript whitespace differed
        display_tokens = [
            {
                "text": str(w["word"]),
                "start_ms": float(w["start_ms"]),
                "end_ms": float(w["end_ms"]),
                "timed": True,
            }
            for w in words
        ]
    return display_tokens


def layout_karaoke_lines(
    draw: ImageDraw.ImageDraw,
    tokens: list[dict[str, Any]],
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
) -> tuple[ImageFont.FreeTypeFont, list[dict[str, Any]], int]:
    """Auto-fit and wrap tokens with fixed zero-jitter coordinates inside the transcript box."""
    for font_size in (31, 29, 27, 25, 23):
        font = load_font(SANS_BOLD_PATHS, font_size)
        space_w = int(round(draw.textlength(" ", font=font))) + 9
        line_h = int(round(font_size * 1.68))

        lines: list[list[tuple[dict[str, Any], float]]] = [[]]
        cur_w = 0.0
        for tok in tokens:
            tw = draw.textlength(tok["text"], font=font)
            need = tw if not lines[-1] else space_w + tw
            if lines[-1] and cur_w + need > box_w:
                lines.append([(tok, tw)])
                cur_w = tw
            else:
                lines[-1].append((tok, tw))
                cur_w += need

        total_h = len(lines) * line_h
        if total_h <= box_h or font_size == 23:
            y0 = box_y + (box_h - total_h) // 2
            placed: list[dict[str, Any]] = []
            # Optical ink bounds from tall + descending glyph pair ("Ag") for centered pill
            bbox = font.getbbox("Ag")
            ink_top = bbox[1]
            ink_bot = bbox[3]
            ink_h = ink_bot - ink_top
            for li, line in enumerate(lines):
                x = float(box_x)
                y = y0 + li * line_h + (line_h - ink_h) // 2 - ink_top
                for tok, tw in line:
                    placed.append(
                        {
                            **tok,
                            "x": int(round(x)),
                            "y": int(round(y)),
                            "w": int(round(tw)),
                            "ink_top": ink_top,
                            "ink_bot": ink_bot,
                        }
                    )
                    x += tw + space_w
            return font, placed, font_size
    raise RuntimeError("Unreachable layout fallback")


def format_timecode(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def lerp_color(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def render_karaoke_mp4(
    ffmpeg_bin: str,
    sample: dict[str, str],
    wav_path: Path,
    json_path: Path,
    mp4_path: Path,
) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    ts_data = json.loads(json_path.read_text(encoding="utf-8"))
    words = ts_data["words"]
    bars, sr, duration_s = read_wav_rms_bars(wav_path, n_bars=128)
    duration_ms = max(float(ts_data.get("duration_ms", duration_s * 1000.0)), duration_s * 1000.0)
    total_frames = max(1, int(round(duration_s * FPS)))

    font_header = load_font(SANS_BOLD_PATHS, 17)
    font_badge = load_font(MONO_BOLD_PATHS, 13)
    font_time = load_font(MONO_BOLD_PATHS, 14)
    font_footer = load_font(SANS_REGULAR_PATHS, 13)

    # Pre-render static background card once for maximum speed and clean H.264 compression
    base = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
    bdraw = ImageDraw.Draw(base)

    # Main editorial card
    bdraw.rounded_rectangle((16, 14, WIDTH - 16, HEIGHT - 14), radius=16, fill=BG_CARD, outline=BORDER_CARD, width=1)

    # Top subtle ember accent bar along left edge of header
    bdraw.ellipse((46, 40, 56, 50), fill=ACCENT_EMBER)
    bdraw.text((68, 34), HEADER_TEXT, font=font_header, fill=TEXT_HEADER)

    # Right sample badge pill
    badge = sample["badge"]
    bw = int(round(bdraw.textlength(badge, font=font_badge)))
    bx2 = WIDTH - 44
    bx1 = bx2 - bw - 24
    bdraw.rounded_rectangle((bx1, 31, bx2, 58), radius=13, fill=BADGE_BG, outline=BADGE_BORDER, width=1)
    bdraw.text((bx1 + 12, 37), badge, font=font_badge, fill=TEXT_MUTED)

    # Subtle header divider
    bdraw.line((44, 72, WIDTH - 44, 72), fill=DIVIDER_COLOR, width=1)

    # Footer right caption
    footer_right = "Pure-Rust Word Timestamps \u00b7 48 kHz Lossless Source \u00b7 Zero Python/ONNX"
    fr_w = int(round(bdraw.textlength(footer_right, font=font_footer)))
    bdraw.text((WIDTH - 46 - fr_w, 375), footer_right, font=font_footer, fill=TEXT_MUTED)

    # Pre-compute fixed karaoke word layout inside y=88..284
    display_tokens = build_display_tokens(sample["text"], words)
    font_karaoke, placed_tokens, _ = layout_karaoke_lines(
        bdraw, display_tokens, box_x=48, box_y=86, box_w=WIDTH - 96, box_h=196
    )

    # Waveform geometry
    wave_x0 = 48
    wave_x1 = WIDTH - 48
    wave_w = wave_x1 - wave_x0
    wave_cy = 327
    wave_max_hh = 29
    n_bars = len(bars)
    bar_step = wave_w / float(n_bars)
    bar_w = max(3, int(round(bar_step * 0.56)))
    total_tc = format_timecode(duration_s)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "21",
        "-tune",
        "animation",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        "-shortest",
        str(mp4_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fi in range(total_frames):
            t_s = fi / float(FPS)
            t_ms = t_s * 1000.0
            frac = min(1.0, max(0.0, t_ms / max(duration_ms, 1.0)))

            frame = base.copy()
            draw = ImageDraw.Draw(frame)

            # Determine active word index (allow tiny 15ms anticipation look-in? Keep exact sync!)
            active_idx: int | None = None
            for idx, tok in enumerate(placed_tokens):
                if tok["timed"] and tok["start_ms"] <= t_ms < tok["end_ms"]:
                    active_idx = idx
                    break

            # Draw active pill glow + pill first so text sits cleanly on top
            if active_idx is not None:
                at = placed_tokens[active_idx]
                px0 = at["x"] - 7
                py0 = at["y"] + at["ink_top"] - 6
                px1 = at["x"] + at["w"] + 7
                py1 = at["y"] + at["ink_bot"] + 6
                draw.rounded_rectangle((px0 - 2, py0 - 2, px1 + 2, py1 + 2), radius=10, fill=ACCENT_GLOW)
                draw.rounded_rectangle((px0, py0, px1, py1), radius=8, fill=ACCENT_EMBER)

            # Draw all words in fixed zero-jitter positions
            for idx, tok in enumerate(placed_tokens):
                if idx == active_idx:
                    color = TEXT_ACTIVE
                elif tok["timed"] and t_ms >= tok["end_ms"]:
                    color = TEXT_SPOKEN
                else:
                    # Static separator '—' turns bright once the word before it has passed
                    if not tok["timed"] and idx > 0 and placed_tokens[idx - 1]["timed"] and t_ms >= placed_tokens[idx - 1]["end_ms"]:
                        color = TEXT_SPOKEN
                    else:
                        color = TEXT_FUTURE
                draw.text((tok["x"], tok["y"]), tok["text"], font=font_karaoke, fill=color)

            # Draw live 48 kHz waveform bars
            playhead_x = wave_x0 + frac * wave_w
            for bi, amp in enumerate(bars):
                bx = int(round(wave_x0 + bi * bar_step))
                bar_center = bx + bar_w * 0.5
                dist_px = abs(bar_center - playhead_x)
                # Subtle live energy lift right under the playhead
                pulse = 1.0 + 0.16 * max(0.0, 1.0 - dist_px / 28.0)
                hh = max(2, min(wave_max_hh, int(round(amp * wave_max_hh * pulse))))
                if bar_center <= playhead_x:
                    grad_t = bi / float(max(n_bars - 1, 1))
                    col = lerp_color(ACCENT_EMBER, ACCENT_EMBER_SOFT, grad_t * 0.55)
                else:
                    col = WAVE_UNPLAYED
                draw.rounded_rectangle(
                    (bx, wave_cy - hh, bx + bar_w, wave_cy + hh),
                    radius=max(1, bar_w // 2),
                    fill=col,
                )

            # Playhead cursor needle
            ph_i = int(round(playhead_x))
            draw.rounded_rectangle((ph_i - 1, wave_cy - wave_max_hh - 3, ph_i + 1, wave_cy + wave_max_hh + 3), radius=1, fill=TEXT_ACTIVE)

            # Live timecode footer
            cur_tc = format_timecode(min(t_s, duration_s))
            draw.text((48, 374), cur_tc, font=font_time, fill=TEXT_SPOKEN)
            cur_w = int(round(draw.textlength(cur_tc, font=font_time)))
            draw.text((48 + cur_w + 6, 374), f"/ {total_tc}", font=font_time, fill=TEXT_MUTED)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} for {mp4_path}")
    size_kb = mp4_path.stat().st_size / 1024.0
    print(f"  [mp4] {mp4_path.relative_to(REPO_ROOT)}: {size_kb:.1f} KB ({total_frames} frames @ {FPS}fps, {duration_s:.2f}s)")


def verify_all(ffprobe_bin: str) -> None:
    print("Verifying lossless 48 kHz WAVs, timestamps JSONs, and karaoke MP4s...")
    for ver in ("v6", "v5"):
        for sample in SAMPLES:
            sid = sample["id"]
            wav_p = SAMPLES_DIR / ver / f"{sid}.wav"
            json_p = SAMPLES_DIR / ver / f"{sid}.json"
            assert wav_p.is_file(), f"Missing WAV: {wav_p}"
            assert json_p.is_file(), f"Missing JSON: {json_p}"
            with wave.open(str(wav_p), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                assert sr == 48000, f"{wav_p}: expected 48000 Hz, got {sr}"
                assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
                wav_dur_ms = n_frames * 1000.0 / sr
            ts = json.loads(json_p.read_text(encoding="utf-8"))
            assert ts["sample_rate"] == 48000
            assert ts["text"] == sample["text"]
            assert abs(ts["duration_ms"] - wav_dur_ms) <= 1.0
            words = ts["words"]
            assert len(words) >= 15, f"{json_p}: too few words ({len(words)})"
            prev_s = 0.0
            for w in words:
                assert w["start_ms"] <= w["end_ms"], f"Inverted word in {json_p}: {w}"
                assert w["start_ms"] >= prev_s, f"Non-monotonic in {json_p}: {w}"
                assert w["end_ms"] <= ts["duration_ms"] + 25.0, f"Out of bounds in {json_p}: {w}"
                prev_s = w["start_ms"]

    for sample in SAMPLES:
        sid = sample["id"]
        mp4_p = VIDEOS_DIR / f"{sid}.mp4"
        assert mp4_p.is_file(), f"Missing MP4: {mp4_p}"
        size_b = mp4_p.stat().st_size
        assert size_b < MAX_MP4_BYTES, f"{mp4_p}: {size_b} B exceeds {MAX_MP4_BYTES} B limit"
        out = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(mp4_p),
            ],
            text=True,
        )
        info = json.loads(out)
        streams = info["streams"]
        v_streams = [s for s in streams if s["codec_type"] == "video"]
        a_streams = [s for s in streams if s["codec_type"] == "audio"]
        assert len(v_streams) == 1, f"{mp4_p}: expected 1 video stream"
        assert len(a_streams) == 1, f"{mp4_p}: expected 1 audio stream"
        vs, aus = v_streams[0], a_streams[0]
        assert vs["codec_name"] == "h264", f"{mp4_p}: expected h264, got {vs['codec_name']}"
        assert vs["pix_fmt"] == "yuv420p", f"{mp4_p}: expected yuv420p, got {vs['pix_fmt']}"
        assert int(vs["width"]) == WIDTH and int(vs["height"]) == HEIGHT
        assert aus["codec_name"] == "aac", f"{mp4_p}: expected aac, got {aus['codec_name']}"
        assert int(aus["sample_rate"]) == 48000, f"{mp4_p}: expected 48000 Hz, got {aus['sample_rate']}"
        v_dur = float(vs.get("duration", info["format"]["duration"]))
        a_dur = float(aus.get("duration", info["format"]["duration"]))
        delta = abs(v_dur - a_dur)
        assert delta <= 0.12, f"{mp4_p}: A/V duration mismatch v={v_dur:.3f}s a={a_dur:.3f}s"
        print(
            f"  [OK] {mp4_p.relative_to(REPO_ROOT)} | h264 yuv420p {WIDTH}x{HEIGHT} + aac 48000Hz | "
            f"v={v_dur:.2f}s a={a_dur:.2f}s (Δ={delta*1000:.1f}ms) | {size_b/1024:.1f} KB"
        )
    print("ALL VERIFICATION CHECKS PASSED.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render XSR v6 Kestrel karaoke MP4 demos and lossless WAV samples.")
    parser.add_argument("--xsr-bin", default=None, help="Path to compiled xsr CLI binary")
    parser.add_argument("--verify", action="store_true", help="Verify existing samples and MP4 videos via ffprobe")
    parser.add_argument("--skip-synth", action="store_true", help="Skip synthesis and re-render videos from existing WAV+JSON")
    args = parser.parse_args()

    ffmpeg_bin, ffprobe_bin = find_ffmpeg()
    if args.verify:
        verify_all(ffprobe_bin)
        return 0

    if not args.skip_synth:
        xsr_bin = find_xsr_bin(args.xsr_bin)
        print(f"Synthesizing showcase samples with {xsr_bin}...")
        for ver, model_dir in (("v6", V6_MODEL), ("v5", V5_MODEL)):
            assert model_dir.is_dir(), f"Missing model dir: {model_dir}"
            for sample in SAMPLES:
                sid = sample["id"]
                synthesize_sample(
                    xsr_bin,
                    model_dir,
                    sample["text"],
                    SAMPLES_DIR / ver / f"{sid}.wav",
                    SAMPLES_DIR / ver / f"{sid}.json",
                )

    print(f"Rendering 60fps 1280x420 karaoke MP4 videos with {ffmpeg_bin}...")
    for sample in SAMPLES:
        sid = sample["id"]
        render_karaoke_mp4(
            ffmpeg_bin,
            sample,
            SAMPLES_DIR / "v6" / f"{sid}.wav",
            SAMPLES_DIR / "v6" / f"{sid}.json",
            VIDEOS_DIR / f"{sid}.mp4",
        )

    verify_all(ffprobe_bin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
