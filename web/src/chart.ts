// Shared SVG drawing: document frame, text, markers, key, scatter panels (axes, band, whiskers,
// frontier, direct labels). Everything is deterministic: coordinates go through fmt().

import type { Row } from "./types.ts";
import type { Box, LabelRequest, PlacedLabel } from "./labels.ts";
import { placeLabels } from "./labels.ts";
import type { Scale } from "./scale.ts";
import { FONT_STACK } from "./theme.ts";
import type { Theme } from "./theme.ts";
import { attrs, el, esc, fmt, textWidth, wrapText } from "./util.ts";

export const SZ = { title: 19, sub: 12.5, tick: 12, label: 12.5, small: 11.5, point: 12 } as const;

export interface DocSpec {
  width: number;
  height: number;
  theme: Theme;
  /** Figure id, used for element ids so inline copies never clash. */
  id: string;
  title: string;
  desc: string;
  defs?: string;
  body: readonly string[];
  /** Standalone files need the namespace; inline HTML copies must not carry it. */
  standalone?: boolean;
}

export function svgDocument(d: DocSpec): string {
  const ns = d.standalone === false ? {} : { xmlns: "http://www.w3.org/2000/svg" };
  const head = el(
    "svg",
    {
      ...ns,
      viewBox: `0 0 ${d.width} ${d.height}`,
      width: d.width,
      height: d.height,
      role: "img",
      "aria-labelledby": `${d.id}-t ${d.id}-d`,
      "font-family": FONT_STACK,
    },
    [
      el("title", { id: `${d.id}-t` }, esc(d.title)),
      el("desc", { id: `${d.id}-d` }, esc(d.desc)),
      d.defs ? el("defs", {}, d.defs) : "",
      el("rect", { width: d.width, height: d.height, fill: d.theme.surface }),
      ...d.body,
    ],
  );
  return `${head}\n`;
}

/** Strip the namespace attribute so the SVG can sit inside an HTML page with no URL-looking string. */
export function toInlineSvg(svg: string): string {
  return svg.replace(' xmlns="http://www.w3.org/2000/svg"', "").trim();
}

export interface TextOpts {
  size?: number;
  bold?: boolean;
  fill: string;
  anchor?: "start" | "middle" | "end";
  opacity?: number;
  rotate?: number;
  italic?: boolean;
}

/** `y` is the vertical centre of the text line (baseline derived: no dominant-baseline reliance). */
export function text(x: number, y: number, s: string, o: TextOpts): string {
  const size = o.size ?? SZ.label;
  const base = y + size * 0.35;
  return el(
    "text",
    {
      x,
      y: base,
      "font-size": size,
      "font-weight": o.bold ? "700" : undefined,
      "font-style": o.italic ? "italic" : undefined,
      "text-anchor": o.anchor && o.anchor !== "start" ? o.anchor : undefined,
      fill: o.fill,
      opacity: o.opacity,
      transform: o.rotate !== undefined ? `rotate(${fmt(o.rotate)} ${fmt(x)} ${fmt(base)})` : undefined,
    },
    esc(s),
  );
}

export function line(x0: number, y0: number, x1: number, y1: number, stroke: string, w = 1, extra: Record<string, string | number> = {}): string {
  return el("line", { x1: x0, y1: y0, x2: x1, y2: y1, stroke, "stroke-width": w, ...extra });
}

export type Shape = "circle" | "square" | "diamond";

export function marker(shape: Shape, cx: number, cy: number, r: number, color: string, hollow: boolean, t: Theme): string {
  const common = hollow
    ? { fill: t.surface, stroke: color, "stroke-width": 2.2 }
    : { fill: color, stroke: t.surface, "stroke-width": 1.6 };
  if (shape === "circle") return el("circle", { cx, cy, r, ...common });
  if (shape === "diamond") {
    const k = r * 1.3;
    return el("path", { d: `M${fmt(cx)} ${fmt(cy - k)}L${fmt(cx + k)} ${fmt(cy)}L${fmt(cx)} ${fmt(cy + k)}L${fmt(cx - k)} ${fmt(cy)}Z`, ...common });
  }
  return el("rect", { x: cx - r * 0.9, y: cy - r * 0.9, width: r * 1.8, height: r * 1.8, rx: 1.5, ...common });
}

// ---------------------------------------------------------------------------------------------
// Key (legend of encodings)

export type KeyItem =
  | { kind: "marker"; shape: Shape; color: string; hollow: boolean; r: number; text: string }
  | { kind: "line"; color: string; text: string; dash?: string; w?: number }
  | { kind: "band"; color: string; text: string }
  | { kind: "whisker"; color: string; text: string }
  | { kind: "swatch"; color: string; text: string; hatch?: string };

/** Flow layout; returns the svg and the height used. */
export function drawKey(items: readonly KeyItem[], x: number, y: number, maxW: number, t: Theme): { svg: string; h: number } {
  const out: string[] = [];
  let cx = x;
  let cy = y + 8;
  const rowH = 20;
  for (const it of items) {
    const iconW = 22;
    const w = iconW + 6 + textWidth(it.text, SZ.small) + 18;
    if (cx + w - 18 > x + maxW && cx > x) {
      cx = x;
      cy += rowH;
    }
    const mid = cx + iconW / 2;
    switch (it.kind) {
      case "marker":
        out.push(marker(it.shape, mid, cy, it.r, it.color, it.hollow, t));
        break;
      case "line":
        out.push(line(cx, cy, cx + iconW, cy, it.color, it.w ?? 1.8, it.dash ? { "stroke-dasharray": it.dash } : {}));
        break;
      case "band":
        out.push(el("rect", { x: cx, y: cy - 6, width: iconW, height: 12, fill: it.color, opacity: 0.2 }));
        out.push(line(cx, cy - 6, cx + iconW, cy - 6, it.color, 1), line(cx, cy + 6, cx + iconW, cy + 6, it.color, 1));
        break;
      case "whisker":
        out.push(line(mid, cy - 7, mid, cy + 7, it.color, 1.5), line(mid - 3, cy - 7, mid + 3, cy - 7, it.color, 1.5), line(mid - 3, cy + 7, mid + 3, cy + 7, it.color, 1.5));
        break;
      case "swatch":
        out.push(el("rect", { x: cx + 2, y: cy - 6, width: iconW - 4, height: 12, rx: 2, fill: it.color }));
        if (it.hatch) out.push(el("rect", { x: cx + 2, y: cy - 6, width: iconW - 4, height: 12, rx: 2, fill: `url(#${it.hatch})` }));
        break;
    }
    out.push(text(cx + iconW + 6, cy, it.text, { size: SZ.small, fill: t.ink2 }));
    cx += w;
  }
  return { svg: out.join(""), h: cy - y + 12 };
}

// ---------------------------------------------------------------------------------------------
// Labels

/** "Kokoro-82M (INT8 ONNX CPU)" -> "Kokoro-82M". Parenthetical qualifiers go to the tooltip. */
export function shortName(r: Pick<Row, "displayName">, max = 26): string {
  // keep a hardware qualifier such as "(GPU)" or "(MLX)": it separates otherwise identical names
  let s = r.displayName
    .replace(/\s*\(([^)]*)\)\s*/g, (_m, inner: string) => (/^(gpu|mlx|cuda|metal)\b/i.test(inner) ? ` (${inner.split(/[\s,]/)[0]}) ` : " "))
    .replace(/\s+/g, " ")
    .trim();
  if (s === "") s = r.displayName;
  const chars = [...s];
  if (chars.length > max) s = `${chars.slice(0, max - 1).join("").trimEnd()}…`;
  return s;
}

/** Unique labels: when two rows shorten to the same text, append the engine id to each. */
export function uniqueLabels(rows: readonly Row[], max = 26): Map<string, string> {
  const counts = new Map<string, number>();
  for (const r of rows) counts.set(shortName(r, max), (counts.get(shortName(r, max)) ?? 0) + 1);
  const out = new Map<string, string>();
  for (const r of rows) {
    const s = shortName(r, max);
    out.set(r.engineId, (counts.get(s) ?? 0) > 1 ? `${s} [${r.engineId}]` : s);
  }
  return out;
}

export function tooltip(r: Row): string {
  const parts = [r.displayName, `engine ${r.engineId}`];
  if (r.composite !== null && r.compositeCi !== null) {
    parts.push(`Super-Loss ${r.composite.toFixed(4)} (95% CI ${r.compositeCi[0].toFixed(4)} to ${r.compositeCi[1].toFixed(4)})`);
  }
  if (r.rtfx !== null) parts.push(`${r.rtfx}x real time (measured)`);
  if (r.energy) parts.push(`${r.energy.jPerAudioS.toFixed(4)} J per audio second (${r.energy.kind})`);
  parts.push(`${r.hardware}, ${(r.nativeSrHz / 1000).toFixed(r.nativeSrHz % 1000 ? 2 : 0)} kHz native`);
  return parts.join("; ");
}

// ---------------------------------------------------------------------------------------------
// Pareto frontier

export interface XY {
  id: string;
  x: number;
  y: number;
}

/**
 * Non-dominated set for "lower y is better" and either "higher x is better" (speed) or
 * "lower x is better" (energy). Returned best-y-first, which is the order the staircase is drawn in.
 */
export function paretoFront<T extends XY>(pts: readonly T[], xHigherBetter: boolean): T[] {
  const sorted = [...pts].sort((a, b) => a.y - b.y || (xHigherBetter ? b.x - a.x : a.x - b.x) || a.id.localeCompare(b.id));
  const front: T[] = [];
  let bestX = xHigherBetter ? -Infinity : Infinity;
  for (const p of sorted) {
    if (xHigherBetter ? p.x > bestX : p.x < bestX) {
      front.push(p);
      bestX = p.x;
    }
  }
  return front;
}

// ---------------------------------------------------------------------------------------------
// Scatter panel

export interface ScatterPt {
  id: string;
  row: Row;
  label: string;
  /** Second, smaller label line (XSR only). */
  sub?: string;
  x: number;
  y: number;
  ylo: number | null;
  yhi: number | null;
  xlo?: number | null;
  xhi?: number | null;
  shape: Shape;
  hollow: boolean;
  emph: boolean;
  onFrontier: boolean;
}

export interface Tick {
  v: number;
  label: string;
}

export interface PanelSpec {
  left: number;
  top: number;
  width: number;
  height: number;
  xs: Scale;
  ys: Scale;
  pts: readonly ScatterPt[];
  xMajor: readonly Tick[];
  xMinor: readonly number[];
  xTitle: string;
  yTicks: readonly Tick[];
  showYLabels: boolean;
  yTitle?: string | undefined;
  /** Staircase through these (best-y-first) with the edge the staircase starts from. */
  frontier?: { pts: readonly ScatterPt[]; startEdge: "left" | "right" } | undefined;
  /** Horizontal human band (y data range) and optional vertical one (x data range). */
  bandY?: { lo: number; hi: number; text: string; side?: "left" | "right" } | undefined;
  bandX?: { lo: number; hi: number } | undefined;
  /** Vertical reference line with a label, e.g. real time at 1x. */
  vref?: { v: number; text: string } | undefined;
  /** Diagonal y = x reference (held-out companion). */
  diagonal?: boolean | undefined;
  header?: string | undefined;
  /** Region labelled "no data" etc. drawn as a dashed frame. */
  dashedFrame?: boolean | undefined;
  /** Extra hard obstacles (px boxes) for labels. */
  reserved?: readonly Box[] | undefined;
  xColorHollowNote?: undefined;
}

export interface PanelResult {
  svg: string;
  unplaced: string[];
  /** Optional labels that did not fit (the marker keeps its tooltip). */
  dropped: string[];
  labelBoxes: Box[];
}

function pxBox(cx: number, cy: number, r: number): Box {
  return { x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r };
}

export function renderPanel(t: Theme, p: PanelSpec, extraBlockers: readonly Box[] = []): PanelResult {
  const out: string[] = [];
  const x0 = p.left;
  const x1 = p.left + p.width;
  const y0 = p.top;
  const y1 = p.top + p.height;
  const clipId = `clip-${t.name}-${Math.round(p.left)}-${Math.round(p.top)}`;

  // grid
  for (const tk of p.yTicks) {
    const y = p.ys(tk.v);
    out.push(line(x0, y, x1, y, t.grid, 1));
    if (p.showYLabels) out.push(text(x0 - 8, y, tk.label, { size: SZ.tick, fill: t.ink2, anchor: "end" }));
  }
  for (const tk of p.xMajor) {
    const x = p.xs(tk.v);
    out.push(line(x, y0, x, y1, t.grid, 1));
    out.push(text(x, y1 + 16, tk.label, { size: SZ.tick, fill: t.ink2, anchor: "middle" }));
  }
  for (const v of p.xMinor) {
    const x = p.xs(v);
    out.push(line(x, y1, x, y1 + 4, t.axis, 1));
  }
  if (p.dashedFrame) out.push(el("rect", { x: x0, y: y0, width: p.width, height: p.height, fill: "none", stroke: t.axis, "stroke-width": 1, "stroke-dasharray": "4 4" }));

  const blockers: Box[] = [...extraBlockers, ...(p.reserved ?? [])];
  const softBlockers: Box[] = [];

  // human band(s)
  if (p.bandY) {
    const ya = p.ys(p.bandY.hi);
    const yb = p.ys(p.bandY.lo);
    const top = Math.min(ya, yb);
    const h = Math.max(Math.abs(yb - ya), 2);
    out.push(el("rect", { x: x0, y: top, width: p.width, height: h, fill: t.human, opacity: 0.16 }));
    out.push(line(x0, top, x1, top, t.human, 1), line(x0, top + h, x1, top + h, t.human, 1));
    softBlockers.push({ x0, y0: top - 1, x1, y1: top + h + 1 });
    if (p.bandY.text !== "") {
      const lw = textWidth(p.bandY.text, SZ.small) + 12;
      const inside0 = h >= 17;
      const ty0 = inside0 ? top + h / 2 : top - 9 > y0 + 6 ? top - 9 : top + h + 10;
      blockers.push(p.bandY.side === "right" ? { x0: x1 - lw, y0: ty0 - 8, x1, y1: ty0 + 8 } : { x0, y0: ty0 - 8, x1: x0 + lw, y1: ty0 + 8 });
    }
  }
  if (p.bandX) {
    const xa = p.xs(p.bandX.lo);
    const xb = p.xs(p.bandX.hi);
    const l = Math.min(xa, xb);
    const w = Math.max(Math.abs(xb - xa), 2);
    out.push(el("rect", { x: l, y: y0, width: w, height: p.height, fill: t.human, opacity: 0.16 }));
    out.push(line(l, y0, l, y1, t.human, 1), line(l + w, y0, l + w, y1, t.human, 1));
    softBlockers.push({ x0: l - 1, y0, x1: l + w + 1, y1 });
  }
  if (p.vref) {
    const x = p.xs(p.vref.v);
    out.push(line(x, y0, x, y1, t.ink2, 1.2, { "stroke-dasharray": "5 4" }));
  }
  if (p.diagonal) {
    const a = Math.max(p.xs.domain[0], p.ys.domain[0]);
    const b = Math.min(p.xs.domain[1], p.ys.domain[1]);
    out.push(line(p.xs(a), p.ys(a), p.xs(b), p.ys(b), t.axis, 1.2, { "stroke-dasharray": "5 4" }));
  }

  // axis break glyph on a broken y scale
  if (p.ys.breakPx !== undefined) {
    const yb = p.ys.breakPx;
    out.push(el("rect", { x: x0 - 1, y: yb - 3, width: p.width + 2, height: 6, fill: t.surface }));
    out.push(line(x0 - 6, yb + 5, x0 + 6, yb - 5, t.ink2, 1.4), line(x0 - 6, yb + 1, x0 + 6, yb - 9, t.ink2, 1.4));
    out.push(text(x1 - 4, yb - 12, "compressed scale above", { size: 10.5, fill: t.ink2, anchor: "end", italic: true }));
    blockers.push({ x0: x1 - 4 - textWidth("compressed scale above", 10.5) - 2, y0: yb - 20, x1, y1: yb - 5 });
  }
  if (p.xs.breakPx !== undefined) {
    const xb = p.xs.breakPx;
    out.push(el("rect", { x: xb - 3, y: y0 - 1, width: 6, height: p.height + 2, fill: t.surface }));
    out.push(line(xb - 5, y1 + 6, xb + 5, y1 - 4, t.ink2, 1.4), line(xb - 1, y1 + 6, xb + 9, y1 - 4, t.ink2, 1.4));
  }

  // axes
  out.push(line(x0, y1, x1, y1, t.axis, 1.2));
  out.push(line(x0, y0, x0, y1, t.axis, 1.2));

  // frontier
  const lineSegs: { x0: number; y0: number; x1: number; y1: number }[] = [];
  if (p.frontier && p.frontier.pts.length > 0) {
    const f = p.frontier.pts;
    const first = f[0] as ScatterPt;
    const startX = p.frontier.startEdge === "left" ? x0 : x1;
    let d = `M${fmt(startX)} ${fmt(p.ys(first.y))}`;
    let cx = p.xs(first.x);
    let cy = p.ys(first.y);
    lineSegs.push({ x0: startX, y0: cy, x1: cx, y1: cy });
    d += `H${fmt(cx)}`;
    for (let i = 1; i < f.length; i++) {
      const q = f[i] as ScatterPt;
      const ny = p.ys(q.y);
      const nx = p.xs(q.x);
      lineSegs.push({ x0: cx, y0: cy, x1: cx, y1: ny }, { x0: cx, y0: ny, x1: nx, y1: ny });
      d += `V${fmt(ny)}H${fmt(nx)}`;
      cx = nx;
      cy = ny;
    }
    out.push(el("path", { d, fill: "none", stroke: t.ink2, "stroke-width": 1.8, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: 0.85 }));
  }

  // whiskers then markers
  const clipOpen = `<g clip-path="url(#${clipId})">`;
  const wh: string[] = [];
  const mk: string[] = [];
  const labelReqs: LabelRequest[] = [];
  const whiskerBoxes: Box[] = [];
  const markerBoxes: { id: string; box: Box }[] = [];
  const meta = new Map<string, ScatterPt>();
  for (const pt of p.pts) {
    const color = pt.emph ? t.xsr : t.oss;
    const cx = p.xs(pt.x);
    const cy = p.ys(pt.y);
    if (pt.ylo !== null && pt.yhi !== null) {
      const a = p.ys(pt.ylo);
      const b = p.ys(pt.yhi);
      wh.push(line(cx, a, cx, b, color, 1.6, { opacity: 0.8 }), line(cx - 3.5, a, cx + 3.5, a, color, 1.6, { opacity: 0.8 }), line(cx - 3.5, b, cx + 3.5, b, color, 1.6, { opacity: 0.8 }));
      whiskerBoxes.push({ x0: cx - 2, y0: Math.min(a, b), x1: cx + 2, y1: Math.max(a, b) });
    }
    if (pt.xlo != null && pt.xhi != null) {
      const a = p.xs(pt.xlo);
      const b = p.xs(pt.xhi);
      wh.push(line(a, cy, b, cy, color, 1.6, { opacity: 0.8 }), line(a, cy - 3.5, a, cy + 3.5, color, 1.6, { opacity: 0.8 }), line(b, cy - 3.5, b, cy + 3.5, color, 1.6, { opacity: 0.8 }));
      whiskerBoxes.push({ x0: Math.min(a, b), y0: cy - 2, x1: Math.max(a, b), y1: cy + 2 });
    }
    const r = pt.emph ? 8 : 5.5;
    mk.push(el("g", {}, [el("title", {}, esc(tooltip(pt.row))), marker(pt.shape, cx, cy, r, color, pt.hollow, t)]));
    blockers.push(pxBox(cx, cy, r + 1.5));
    markerBoxes.push({ id: pt.id, box: pxBox(cx, cy, r + 1) });
    const full = pt.sub ? `${pt.label} (${pt.sub})` : pt.label;
    const w = textWidth(full, pt.emph ? SZ.label : SZ.point, pt.emph) + 2;
    const h = 15;
    labelReqs.push({ id: pt.id, px: cx, py: cy, r, w, h, priority: pt.emph ? 0 : pt.onFrontier ? 1 : 2, required: pt.emph || pt.onFrontier });
    meta.set(pt.id, pt);
  }
  out.push(clipOpen + wh.join("") + "</g>");
  out.push(...mk);

  // crowded points first: they have the fewest free positions
  for (const q of labelReqs) {
    if (q.priority < 1) continue;
    const near = labelReqs.filter((o) => o !== q && Math.hypot(o.px - q.px, o.py - q.py) < 70).length;
    q.priority += 0.9 - Math.min(near, 9) * 0.1;
  }
  const res = placeLabels(labelReqs, {
    bounds: { x0: x0 + 2, y0: y0 + 2, x1: x1 - 2, y1: y1 - 2 },
    obstacles: blockers,
    lines: lineSegs,
    softBoxes: [...whiskerBoxes, ...softBlockers],
    markers: markerBoxes,
  });
  const labelBoxes: Box[] = [];
  const byId = new Map<string, PlacedLabel>(res.placed.map((l) => [l.id, l]));
  for (const pt of p.pts) {
    const l = byId.get(pt.id);
    if (!l) continue;
    labelBoxes.push(l.box);
    if (l.leader) out.push(line(l.leader.x0, l.leader.y0, l.leader.x1, l.leader.y1, t.ink2, 1, { opacity: 0.7 }));
    const anchor = l.anchor;
    out.push(text(l.tx, l.ty, pt.sub ? `${pt.label} (${pt.sub})` : pt.label, { size: pt.emph ? SZ.label : SZ.point, bold: pt.emph, fill: t.ink, anchor }));
  }

  // band label sits in the band's free end, after point labels (it is an obstacle-free strip by construction)
  if (p.bandY) {
    const ya = p.ys(p.bandY.hi);
    const yb = p.ys(p.bandY.lo);
    const top = Math.min(ya, yb);
    const bot = Math.max(ya, yb);
    const inside = bot - top >= 17;
    if (p.bandY.text !== "") {
      const right = p.bandY.side === "right";
      const ty = inside ? (top + bot) / 2 : top - 9 > y0 + 6 ? top - 9 : bot + 10;
      out.push(text(right ? x1 - 6 : x0 + 6, ty, p.bandY.text, { size: SZ.small, fill: t.ink, anchor: right ? "end" : "start" }));
    }
  }
  if (p.vref) {
    out.push(text(p.xs(p.vref.v) + 5, y1 - 10, p.vref.text, { size: SZ.small, fill: t.ink2 }));
  }
  if (p.header) out.push(text(x0, y0 - 10, p.header, { size: SZ.small, fill: t.ink2, bold: true }));
  out.push(text((x0 + x1) / 2, y1 + 36, p.xTitle, { size: SZ.label, fill: t.ink2, anchor: "middle" }));
  if (p.yTitle) out.push(text(x0 - 46, (y0 + y1) / 2, p.yTitle, { size: SZ.label, fill: t.ink2, anchor: "middle", rotate: -90 }));

  const clip = el("clipPath", { id: clipId }, el("rect", { x: x0, y: y0, width: p.width, height: p.height }));
  return { svg: clip + out.join(""), unplaced: res.unplaced, dropped: res.dropped, labelBoxes };
}

export function titleBlock(t: Theme, x: number, title: string, subtitle: readonly string[], synthetic: boolean, _width: number): string {
  const out = [text(x, 26, title, { size: SZ.title, bold: true, fill: t.ink })];
  subtitle.forEach((s, i) => out.push(text(x, 48 + i * 17, s, { size: SZ.sub, fill: t.ink2 })));
  if (synthetic) {
    out.push(text(x, 48 + subtitle.length * 17, "SYNTHETIC FIXTURE DATA - NOT BENCHMARK RESULTS", { size: 12, bold: true, fill: t.xsr }));
  }
  return out.join("");
}

/** Wrapped footnotes; returns the svg and the height used. */
export function noteBlock(t: Theme, x: number, y: number, lines: readonly string[], maxW: number): { svg: string; h: number } {
  const out: string[] = [];
  let n = 0;
  for (const s of lines) {
    for (const part of wrapText(s, maxW, 11)) {
      out.push(text(x, y + n * 15, part, { size: 11, fill: t.ink2 }));
      n++;
    }
  }
  return { svg: out.join(""), h: n * 15 + 10 };
}

export { attrs };
