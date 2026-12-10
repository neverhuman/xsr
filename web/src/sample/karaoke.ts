// Karaoke frames for the README speech sample: the transcript with each word lit while it is spoken.
// Input is the `xsr.timings/v1` JSON written by `xsr speak --timestamps-json`; output is one SVG per
// highlight state plus how long each state lasts, so ffmpeg can mux them with the WAV unchanged.
// Deterministic: no Date, no randomness, the same timings give byte-identical SVGs.
import { FailClosedError } from "../loader.ts";
import { FONT_STACK } from "../theme.ts";
import { el, esc, fmt, textWidth } from "../util.ts";

export interface WordTiming {
  readonly text: string;
  readonly startMs: number;
  readonly endMs: number;
}

export interface Timings {
  readonly sampleRate: number;
  readonly audioMs: number;
  readonly words: readonly WordTiming[];
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type J = any;

const num = (v: J, what: string): number => {
  if (typeof v !== "number" || !Number.isFinite(v)) throw new FailClosedError("timings", `${what} must be a finite number`);
  return v;
};

/** Parse and check `xsr.timings/v1`. Words must be non-empty, in order, non-overlapping and inside the audio. */
export function parseTimings(input: string | J): Timings {
  const j: J = typeof input === "string" ? JSON.parse(input) : input;
  if (j?.schema !== "xsr.timings/v1") throw new FailClosedError("timings", `schema must be "xsr.timings/v1", got ${JSON.stringify(j?.schema)}`);
  const sampleRate = num(j.sample_rate, "sample_rate");
  const samples = num(j.audio_samples, "audio_samples");
  if (sampleRate <= 0 || samples <= 0) throw new FailClosedError("timings", "sample_rate and audio_samples must be positive");
  const audioMs = (samples / sampleRate) * 1000;
  if (!Array.isArray(j.words) || j.words.length === 0) throw new FailClosedError("timings", "words must be a non-empty array");
  const words: WordTiming[] = [];
  let prevEnd = 0;
  j.words.forEach((w: J, i: number) => {
    const text = typeof w?.text === "string" ? w.text.trim() : "";
    if (text === "") throw new FailClosedError("timings", `word ${i} has no text`);
    const startMs = num(w.start_ms, `words[${i}].start_ms`);
    const endMs = num(w.end_ms, `words[${i}].end_ms`);
    if (endMs <= startMs) throw new FailClosedError("timings", `word ${i} "${text}" ends (${endMs} ms) before it starts (${startMs} ms)`);
    if (startMs < prevEnd - 1e-6) throw new FailClosedError("timings", `word ${i} "${text}" starts at ${startMs} ms, before the previous word ends (${prevEnd} ms)`);
    // One 10 ms frame of slack: durations are frame counts, the WAV may end mid-frame.
    if (endMs > audioMs + 10) throw new FailClosedError("timings", `word ${i} "${text}" ends at ${endMs} ms, after the audio (${fmt(audioMs)} ms)`);
    words.push({ text, startMs, endMs: Math.min(endMs, audioMs) });
    prevEnd = endMs;
  });
  return { sampleRate, audioMs, words };
}

/** One highlight state: `active` is the lit word, -1 before the first word, words.length after the last. */
export interface Segment {
  readonly active: number;
  readonly startMs: number;
  readonly endMs: number;
}

/**
 * Contiguous segments covering [0, audioMs]. A word stays lit through the pause after it, until the next
 * word starts, so the eye never loses its place; after the last word ends nothing is lit.
 */
export function schedule(t: Timings): Segment[] {
  const segs: Segment[] = [];
  const first = t.words[0] as WordTiming;
  if (first.startMs > 0) segs.push({ active: -1, startMs: 0, endMs: first.startMs });
  t.words.forEach((w, i) => {
    const next = t.words[i + 1];
    segs.push({ active: i, startMs: w.startMs, endMs: next ? next.startMs : w.endMs });
  });
  const last = t.words[t.words.length - 1] as WordTiming;
  if (last.endMs < t.audioMs) segs.push({ active: t.words.length, startMs: last.endMs, endMs: t.audioMs });
  return segs.filter((s) => s.endMs > s.startMs);
}

export interface KaraokeStyle {
  readonly width: number;
  readonly height: number;
  readonly fontPx: number;
  /** Small line above the transcript, e.g. "XSR v6 Kestrel · one CPU core". */
  readonly header: string;
}

export const DEFAULT_STYLE: KaraokeStyle = { width: 1280, height: 720, fontPx: 54, header: "" };

// GitHub-dark background so the video sits well in both README themes; the lit word uses the hero star's orange.
const C = { bg: "#0d1117", spoken: "#f0f3f6", upcoming: "#6e7681", lit: "#ff3d00", litText: "#ffffff", header: "#9198a1", track: "#30363d" };

interface Placed {
  readonly x: number;
  readonly y: number;
  readonly w: number;
}

// textWidth pads its estimate by 4 % so boxes never under-reserve; word placement needs the plain metric,
// or every word drifts right by 4 % of its own width and the gaps look uneven.
const advance = (s: string, px: number): number => textWidth(s, px) / 1.04;

/** Word positions: greedy wrap, each line centred, the block centred vertically. */
export function layout(words: readonly WordTiming[], st: KaraokeStyle): Placed[] {
  const margin = Math.round(st.width * 0.08);
  const maxW = st.width - 2 * margin;
  const space = advance(" ", st.fontPx);
  const lines: number[][] = [[]];
  let lineW = 0;
  words.forEach((w, i) => {
    const ww = advance(w.text, st.fontPx);
    const cur = lines[lines.length - 1] as number[];
    if (cur.length > 0 && lineW + space + ww > maxW) {
      lines.push([i]);
      lineW = ww;
    } else {
      cur.push(i);
      lineW += (cur.length > 1 ? space : 0) + ww;
    }
  });
  const lineH = Math.round(st.fontPx * 1.45);
  if (lines.length * lineH > st.height * 0.72) {
    throw new FailClosedError("layout", `transcript needs ${lines.length} lines at ${st.fontPx}px; shorten it or lower the font size`);
  }
  const top = (st.height - lines.length * lineH) / 2 + st.fontPx * 0.95;
  const placed: Placed[] = new Array(words.length);
  lines.forEach((ln, li) => {
    const widths = ln.map((i) => advance((words[i] as WordTiming).text, st.fontPx));
    const total = widths.reduce((a, b) => a + b, 0) + space * (ln.length - 1);
    let x = (st.width - total) / 2;
    ln.forEach((i, k) => {
      placed[i] = { x, y: top + li * lineH, w: widths[k] as number };
      x += (widths[k] as number) + space;
    });
  });
  return placed;
}

/** One frame. `active` follows Segment.active; `progress` in [0, 1] draws the thin bar at the bottom. */
export function frameSvg(t: Timings, active: number, progress: number, st: KaraokeStyle = DEFAULT_STYLE, footer = ""): string {
  const pos = layout(t.words, st);
  const parts: string[] = [el("rect", { x: 0, y: 0, width: st.width, height: st.height, fill: C.bg })];
  if (st.header) {
    parts.push(el("text", { x: st.width / 2, y: Math.round(st.height * 0.11), "text-anchor": "middle", "font-size": Math.round(st.fontPx * 0.5), fill: C.header }, esc(st.header)));
  }
  t.words.forEach((w, i) => {
    const p = pos[i] as Placed;
    if (i === active) {
      const padX = st.fontPx * 0.16;
      parts.push(el("rect", { x: p.x - padX, y: p.y - st.fontPx * 0.86, width: p.w + 2 * padX, height: st.fontPx * 1.12, rx: st.fontPx * 0.18, fill: C.lit }));
    }
    const fill = i === active ? C.litText : i < active ? C.spoken : C.upcoming;
    parts.push(el("text", { x: p.x, y: p.y, "font-size": st.fontPx, fill }, esc(w.text)));
  });
  const barY = st.height - Math.round(st.height * 0.06);
  const barX = Math.round(st.width * 0.08);
  const barW = st.width - 2 * barX;
  parts.push(el("rect", { x: barX, y: barY, width: barW, height: 6, rx: 3, fill: C.track }));
  const pw = Math.max(0, Math.min(1, progress)) * barW;
  if (pw > 0) parts.push(el("rect", { x: barX, y: barY, width: pw, height: 6, rx: 3, fill: C.lit }));
  if (footer) {
    parts.push(el("text", { x: st.width / 2, y: barY - Math.round(st.fontPx * 0.45), "text-anchor": "middle", "font-size": Math.round(st.fontPx * 0.46), fill: C.header }, esc(footer)));
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${st.width}" height="${st.height}" viewBox="0 0 ${st.width} ${st.height}" font-family="${esc(FONT_STACK)}">${parts.join("")}</svg>\n`;
}

export interface KaraokeFrame {
  readonly svg: string;
  readonly durationS: number;
}

/** Frames in play order with their durations; durations sum to the audio length. */
export function karaokeFrames(t: Timings, st: KaraokeStyle = DEFAULT_STYLE): KaraokeFrame[] {
  return schedule(t).map((s) => ({ svg: frameSvg(t, s.active, s.startMs / t.audioMs, st), durationS: (s.endMs - s.startMs) / 1000 }));
}

/** Still image for the README before the video is uploaded: every word shown, a play hint at the bottom. */
export function posterSvg(t: Timings, st: KaraokeStyle = DEFAULT_STYLE): string {
  return frameSvg(t, t.words.length, 0, st, `▶  Play the ${fmt(Math.round(t.audioMs / 100) / 10)} s sample (with sound)`);
}
