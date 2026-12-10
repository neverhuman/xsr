// Shared SVG drawing: document frame, text, markers, key, scatter panels (axes, band, whiskers,
// frontier, direct labels). Everything is deterministic: coordinates go through fmt().

import type { Row } from "./types.ts";
import type { Box, LabelRequest, PlaceResult, PlacedLabel } from "./labels.ts";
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
  /** Surface-coloured outline under the glyphs, so text stays legible where a reference line passes behind it. */
  halo?: string;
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
      stroke: o.halo,
      "stroke-width": o.halo ? 4 : undefined,
      "stroke-linejoin": o.halo ? "round" : undefined,
      "paint-order": o.halo ? "stroke" : undefined,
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
export function drawKey(items: readonly KeyItem[], x: number, y: number, maxW: number, t: Theme, k = 1): { svg: string; h: number } {
  const out: string[] = [];
  let cx = x;
  let cy = y + 8;
  const rowH = 20 * k;
  for (const it of items) {
    const iconW = 22;
    const w = iconW + 6 + textWidth(it.text, SZ.small * k) + 18;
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
    out.push(text(cx + iconW + 6, cy, it.text, { size: SZ.small * k, fill: t.ink2 }));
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
  /** Second line of a stacked label (smaller, grey): the speed and machine of an off-axis row. */
  sub2?: string;
  /** Name wrapped onto several lines (narrow columns): replaces `label` when drawing a stacked label. */
  nameLines?: string[];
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
  bandY?: { lo: number; hi: number; text: string; side?: "left" | "right"; x?: number; pos?: "inside" | "above" | "below" } | undefined;
  bandX?: { lo: number; hi: number } | undefined;
  /** Vertical reference line with a label, e.g. real time at 1x. */
  vref?: { v: number; text: string; pos?: "top" | "bottom"; y?: number } | undefined;
  /** Where the axis-break note goes ("below" for inverted axes) or "none". */
  breakNote?: "above" | "below" | "none" | undefined;
  /** Diagonal y = x reference (held-out companion). */
  diagonal?: boolean | undefined;
  header?: string | readonly string[] | undefined;
  /** Region labelled "no data" etc. drawn as a dashed frame. */
  dashedFrame?: boolean | undefined;
  /** Extra hard obstacles (px boxes) for labels. */
  reserved?: readonly Box[] | undefined;
  xColorHollowNote?: undefined;
  /** Multiplies every text size in the panel (the hero is drawn larger so it stays legible at 900 px). */
  fontScale?: number | undefined;
  markerScale?: number | undefined;
  /** Emit data-kind/data-box on labels, markers and CI bars, and treat CI bars as hard label obstacles. */
  audit?: boolean | undefined;
  /** Label every marker (leader lines when displaced) instead of dropping crowded ones. */
  allRequired?: boolean | undefined;
  /** Markers share one x (a score-only column): stack the labels in one vertical list to the right, with leaders. */
  stackLabels?: boolean | undefined;
  /** A marker whose name cannot be placed cleanly gets a number beside it (the caller prints the key). */
  numberFallback?: boolean | undefined;
  /** Longest leader (px) a name label may use before it becomes a number. */
  labelMaxRadius?: number | undefined;
  /** First number handed out in this panel. */
  numberStart?: number | undefined;
  /** Common left edge (px) of stacked labels, when markers are jittered sideways. */
  stackLabelX?: number | undefined;
  /** Longest vertical leader (px) a stacked label may have before it becomes a numbered marker. */
  stackMaxLeader?: number | undefined;
}

export interface PanelResult {
  svg: string;
  unplaced: string[];
  /** Optional labels that did not fit (the marker keeps its tooltip). */
  dropped: string[];
  labelBoxes: Box[];
  /** Markers that carry a number instead of a name (dense panels), in numbering order. */
  numbered: { n: number; id: string; label: string }[];
}

export function boxAttr(b: Box): string {
  return `${fmt(b.x0)} ${fmt(b.y0)} ${fmt(b.x1)} ${fmt(b.y1)}`;
}

function pxBox(cx: number, cy: number, r: number): Box {
  return { x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r };
}

/** Score-only columns: every label right of its marker, spread vertically so none overlap; leader lines when moved. */
export function stackLabels(reqs: readonly LabelRequest[], bounds: Box, gap = 4, labelX?: number, edges: readonly number[] = [], maxLeader = Infinity): PlaceResult {
  const struck = (top: number, h: number): number | undefined => edges.find((e) => top < e + 0.6 && top + h > e - 0.6);
  const layout = (items: readonly LabelRequest[]): number[] => {
    const tops = items.map((q) => q.py - q.h / 2);
    // Labels keep score order (top to bottom), never overlap, and never sit on a band edge line:
    // alternate forward and backward passes until stable.
    for (let pass = 0; pass < 6; pass++) {
      let floor = bounds.y0;
      items.forEach((q, i) => {
        let top = Math.max(tops[i] as number, floor);
        for (let n = 0; n < 8; n++) {
          const e = struck(top, q.h);
          if (e === undefined) break;
          const up = e - q.h - 1;
          const want = q.py - q.h / 2;
          top = up >= floor && Math.abs(up - want) < Math.abs(e + 1 - want) ? up : e + 1;
        }
        tops[i] = top;
        floor = top + q.h + gap;
      });
      let ceil = bounds.y1;
      for (let i = items.length - 1; i >= 0; i--) {
        const q = items[i] as LabelRequest;
        let top = Math.min(tops[i] as number, ceil - q.h);
        for (let n = 0; n < 8; n++) {
          const e = struck(top, q.h);
          if (e === undefined) break;
          top = e - q.h - 1;
        }
        tops[i] = top;
        ceil = top - gap;
      }
    }
    return tops;
  };
  let items = [...reqs].sort((a, b) => a.py - b.py || a.id.localeCompare(b.id));
  const unplaced: string[] = [];
  let tops = layout(items);
  // A label pushed too far from its marker (dense cluster) gives way to a numbered marker instead of a long leader.
  for (;;) {
    let worst = -1;
    let worstD = maxLeader;
    items.forEach((q, i) => {
      const d = Math.abs((tops[i] as number) + q.h / 2 - q.py);
      if (d > worstD) {
        worstD = d;
        worst = i;
      }
    });
    if (worst < 0) break;
    unplaced.push((items[worst] as LabelRequest).id);
    items = items.filter((_, i) => i !== worst);
    tops = layout(items);
  }
  const placed: PlacedLabel[] = [];
  items.forEach((q, i) => {
    const y0 = tops[i] as number;
    const x0 = labelX ?? q.px + q.r + 7;
    const box = { x0, y0, x1: x0 + q.w, y1: y0 + q.h };
    if (y0 < bounds.y0 - 0.01 || box.y1 > bounds.y1 + 0.01 || box.x1 > bounds.x1) {
      unplaced.push(q.id);
      return;
    }
    const ty = y0 + q.h / 2;
    const moved = Math.abs(ty - q.py) > q.h / 2 + 2 || x0 - (q.px + q.r) > 16;
    placed.push({ id: q.id, box, anchor: "start", tx: x0, ty, leader: moved ? { x0: q.px, y0: q.py, x1: x0 - 2, y1: ty } : null });
  });
  return { placed, unplaced, dropped: [] };
}

/** Segments of the frontier staircase exactly as renderPanel draws it (label placement treats them as obstacles). */
export function frontierSegments(f: readonly { x: number; y: number }[], xs: Scale, ys: Scale, startX: number): { x0: number; y0: number; x1: number; y1: number }[] {
  const segs: { x0: number; y0: number; x1: number; y1: number }[] = [];
  const first = f[0];
  if (!first) return segs;
  let cx = xs(first.x);
  let cy = ys(first.y);
  segs.push({ x0: startX, y0: cy, x1: cx, y1: cy });
  for (const q of f.slice(1)) {
    const nx = xs(q.x);
    const ny = ys(q.y);
    segs.push({ x0: cx, y0: cy, x1: cx, y1: ny }, { x0: cx, y0: ny, x1: nx, y1: ny });
    cx = nx;
    cy = ny;
  }
  return segs;
}

export function renderPanel(t: Theme, p: PanelSpec, extraBlockers: readonly Box[] = []): PanelResult {
  const out: string[] = [];
  const k = p.fontScale ?? 1;
  const sz = { tick: SZ.tick * k, label: SZ.label * k, small: SZ.small * k, point: SZ.point * k };
  const audit = p.audit === true;
  const mScale = p.markerScale ?? 1;
  const x0 = p.left;
  const x1 = p.left + p.width;
  const y0 = p.top;
  const y1 = p.top + p.height;
  const clipId = `clip-${t.name}-${Math.round(p.left)}-${Math.round(p.top)}`;

  // grid
  for (const tk of p.yTicks) {
    const y = p.ys(tk.v);
    out.push(line(x0, y, x1, y, t.grid, 1));
    if (p.showYLabels) out.push(text(x0 - 8, y, tk.label, { size: sz.tick, fill: t.ink2, anchor: "end" }));
  }
  for (const tk of p.xMajor) {
    const x = p.xs(tk.v);
    out.push(line(x, y0, x, y1, t.grid, 1));
    out.push(text(x, y1 + 9 + 7 * k, tk.label, { size: sz.tick, fill: t.ink2, anchor: "middle" }));
  }
  for (const v of p.xMinor) {
    const x = p.xs(v);
    out.push(line(x, y1, x, y1 + 4, t.axis, 1));
  }
  if (p.dashedFrame) out.push(el("rect", { x: x0, y: y0, width: p.width, height: p.height, fill: "none", stroke: t.axis, "stroke-width": 1, "stroke-dasharray": "4 4" }));

  const blockers: Box[] = [...extraBlockers, ...(p.reserved ?? [])];
  const softBlockers: Box[] = [];

  const bandTextY = (top: number, bot: number): number => {
    const pos = p.bandY?.pos;
    if (pos === "above") return top - 9 * k;
    if (pos === "below") return bot + 10 * k;
    return bot - top >= 17 * k ? (top + bot) / 2 : top - 9 * k > y0 + 6 ? top - 9 * k : bot + 10 * k;
  };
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
      const lw = textWidth(p.bandY.text, sz.small) + 12;
      const ty0 = bandTextY(top, top + h);
      const bx = p.bandY.x;
      blockers.push(bx !== undefined ? { x0: bx - 16, y0: ty0 - 9 * k, x1: bx + lw + 12, y1: ty0 + 9 * k } : p.bandY.side === "right" ? { x0: x1 - lw, y0: ty0 - 8 * k, x1, y1: ty0 + 8 * k } : { x0, y0: ty0 - 8 * k, x1: x0 + lw, y1: ty0 + 8 * k });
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
  const vrefY = p.vref?.y ?? (p.vref?.pos === "top" ? y0 + 12 * k : y1 - 10);
  if (p.vref) {
    const x = p.xs(p.vref.v);
    out.push(line(x, y0, x, y1, t.ink2, 1.2, { "stroke-dasharray": "5 4" }));
    if (audit) blockers.push({ x0: x + 3, y0: vrefY - 8 * k, x1: x + 8 + textWidth(p.vref.text, sz.small), y1: vrefY + 8 * k });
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
    if (p.breakNote !== "none") {
      // the compressed segment is the one holding the larger values: below on an inverted (lower-is-better) axis
      const word = p.breakNote === "below" ? "below" : "above";
      const ny = p.breakNote === "below" ? yb + 14 * k : yb - 12;
      const nw = textWidth(`compressed scale ${word}`, 10.5 * k);
      out.push(text(x1 - 4, ny, `compressed scale ${word}`, { size: 10.5 * k, fill: t.ink2, anchor: "end", italic: true }));
      blockers.push({ x0: x1 - 4 - nw - 2, y0: ny - 8 * k, x1, y1: ny + 8 * k });
    }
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
  const bandEdges: number[] = [];
  if (audit && p.bandY) {
    for (const v of [p.bandY.lo, p.bandY.hi]) {
      const ey = p.ys(v);
      bandEdges.push(ey);
      lineSegs.push({ x0, y0: ey, x1, y1: ey });
    }
  }
  if (audit && p.vref) {
    const vx = p.xs(p.vref.v);
    lineSegs.push({ x0: vx, y0, x1: vx, y1 });
  }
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
    const whMine: string[] = [];
    let ciBox: Box | null = null;
    if (pt.ylo !== null && pt.yhi !== null) {
      const a = p.ys(pt.ylo);
      const b = p.ys(pt.yhi);
      whMine.push(line(cx, a, cx, b, color, 1.6, { opacity: 0.8 }), line(cx - 3.5, a, cx + 3.5, a, color, 1.6, { opacity: 0.8 }), line(cx - 3.5, b, cx + 3.5, b, color, 1.6, { opacity: 0.8 }));
      ciBox = { x0: cx - 3.5, y0: Math.min(a, b) - 0.8, x1: cx + 3.5, y1: Math.max(a, b) + 0.8 };
      whiskerBoxes.push(audit ? ciBox : { x0: cx - 2, y0: Math.min(a, b), x1: cx + 2, y1: Math.max(a, b) });
    }
    if (pt.xlo != null && pt.xhi != null) {
      const a = p.xs(pt.xlo);
      const b = p.xs(pt.xhi);
      whMine.push(line(a, cy, b, cy, color, 1.6, { opacity: 0.8 }), line(a, cy - 3.5, a, cy + 3.5, color, 1.6, { opacity: 0.8 }), line(b, cy - 3.5, b, cy + 3.5, color, 1.6, { opacity: 0.8 }));
      whiskerBoxes.push({ x0: Math.min(a, b), y0: cy - 2, x1: Math.max(a, b), y1: cy + 2 });
    }
    wh.push(...(audit && ciBox ? [el("g", { "data-kind": "ci", "data-id": pt.id, "data-box": boxAttr(ciBox) }, whMine)] : whMine));
    const r = (pt.emph ? 8 : 5.5) * mScale;
    const ext = (pt.shape === "diamond" ? r * 1.3 : r) + 1;
    mk.push(el("g", audit ? { "data-kind": "marker", "data-id": pt.id, "data-box": boxAttr(pxBox(cx, cy, ext)) } : {}, [el("title", {}, esc(tooltip(pt.row))), marker(pt.shape, cx, cy, r, color, pt.hollow, t)]));
    blockers.push(pxBox(cx, cy, r + 1.5));
    markerBoxes.push({ id: pt.id, box: pxBox(cx, cy, r + 1) });
    const full = pt.sub ? `${pt.label} (${pt.sub})` : pt.label;
    const fs1 = pt.emph ? sz.label : sz.point;
    const nl = pt.nameLines ?? [pt.label];
    const w = Math.max(...nl.map((x) => textWidth(pt.nameLines ? x : full, fs1, pt.emph)), pt.sub2 ? textWidth(pt.sub2, fs1 * 0.84) : 0) + 2;
    const h = pt.sub2 ? nl.length * fs1 * 1.25 + fs1 * 0.84 * 1.2 : pt.nameLines ? nl.length * fs1 * 1.25 : 15 * k;
    labelReqs.push({ id: pt.id, px: cx, py: cy, r, w, h, priority: pt.emph ? 0 : pt.onFrontier ? 1 : 2, required: pt.emph || pt.onFrontier || p.allRequired === true, unbounded: pt.emph });
    meta.set(pt.id, pt);
  }
  if (audit) blockers.push(...whiskerBoxes);
  out.push(clipOpen + wh.join("") + "</g>");
  out.push(...mk);

  // crowded points first: they have the fewest free positions
  for (const q of labelReqs) {
    if (q.priority < 1) continue;
    const near = labelReqs.filter((o) => o !== q && Math.hypot(o.px - q.px, o.py - q.py) < 70).length;
    q.priority += 0.9 - Math.min(near, 9) * 0.1;
  }
  const res = p.stackLabels
    ? stackLabels(labelReqs, { x0: x0 + 2, y0: y0 + 2, x1: x1 - 2, y1: y1 - 2 }, 4, p.stackLabelX, bandEdges, p.stackMaxLeader)
    : placeLabels(labelReqs, {
        bounds: { x0: x0 + 2, y0: y0 + 2, x1: x1 - 2, y1: y1 - 2 },
        obstacles: blockers,
        lines: lineSegs,
        hardLines: audit,
        ...(p.labelMaxRadius !== undefined ? { maxRadius: p.labelMaxRadius } : {}),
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
    const fs1 = pt.emph ? sz.label : sz.point;
    const lines: string[] = [];
    if (pt.sub2 || pt.nameLines) {
      const nl = pt.nameLines ?? [pt.label];
      nl.forEach((x, i) => lines.push(text(l.tx, l.box.y0 + fs1 * 0.62 + i * fs1 * 1.25, x, { size: fs1, bold: pt.emph, fill: t.ink, anchor, ...(audit ? { halo: t.surface } : {}) })));
      if (pt.sub2) lines.push(text(l.tx, l.box.y0 + nl.length * fs1 * 1.25 + fs1 * 0.84 * 0.6, pt.sub2, { size: fs1 * 0.84, fill: t.ink2, anchor, ...(audit ? { halo: t.surface } : {}) }));
    } else lines.push(text(l.tx, l.ty, pt.sub ? `${pt.label} (${pt.sub})` : pt.label, { size: fs1, bold: pt.emph, fill: t.ink, anchor, ...(audit ? { halo: t.surface } : {}) }));
    out.push(audit ? el("g", { "data-kind": "label", "data-id": pt.id, "data-box": boxAttr(l.box) }, lines) : lines.join(""));
  }

  // Numbered fallback: names that could not be placed cleanly become small numbers beside the marker.
  // Numbering is by score (best first), then x, then id: deterministic and independent of input order.
  const numbered: { n: number; id: string; label: string }[] = [];
  let unplacedLeft = res.unplaced;
  let droppedLeft = res.dropped;
  if (p.numberFallback && (res.unplaced.length > 0 || res.dropped.length > 0)) {
    const failed = [...res.unplaced, ...res.dropped].map((id) => meta.get(id) as ScatterPt);
    failed.sort((a, b) => a.y - b.y || a.x - b.x || a.id.localeCompare(b.id));
    const start = p.numberStart ?? 1;
    const fsN = sz.point;
    const reqByPt = new Map(labelReqs.map((q) => [q.id, q]));
    const numReqs: LabelRequest[] = failed.map((pt, i) => {
      const q = reqByPt.get(pt.id) as LabelRequest;
      return { id: pt.id, px: q.px, py: q.py, r: q.r, w: textWidth(String(start + i), fsN, true) + 3, h: 15 * k, priority: i, required: true };
    });
    const res2 = placeLabels(numReqs, {
      bounds: { x0: x0 + 2, y0: y0 + 2, x1: x1 - 2, y1: y1 - 2 },
      obstacles: [...blockers, ...res.placed.map((l) => l.box)],
      lines: lineSegs,
      hardLines: audit,
      softBoxes: [...whiskerBoxes, ...softBlockers],
      markers: markerBoxes,
    });
    // last resort in an extremely dense cluster: a number may touch a reference line (never a marker, CI bar or label)
    const placed2 = [...res2.placed];
    let still = res2.unplaced;
    if (still.length > 0 && audit) {
      const again = placeLabels(numReqs.filter((q) => still.includes(q.id)), {
        bounds: { x0: x0 + 2, y0: y0 + 2, x1: x1 - 2, y1: y1 - 2 },
        obstacles: [...blockers, ...res.placed.map((l) => l.box), ...res2.placed.map((l) => l.box)],
        lines: lineSegs,
        hardLines: false,
        softBoxes: [...whiskerBoxes, ...softBlockers],
        markers: markerBoxes,
      });
      placed2.push(...again.placed);
      still = again.unplaced;
    }
    const nBy = new Map(placed2.map((l) => [l.id, l]));
    failed.forEach((pt, i) => {
      const l = nBy.get(pt.id);
      if (!l) return;
      numbered.push({ n: start + i, id: pt.id, label: pt.sub2 ? `${pt.label} \u00b7 ${pt.sub2}` : pt.label });
      labelBoxes.push(l.box);
      if (l.leader) out.push(line(l.leader.x0, l.leader.y0, l.leader.x1, l.leader.y1, t.ink2, 1, { opacity: 0.7 }));
      const tx = text(l.tx, l.ty, String(start + i), { size: fsN, bold: true, fill: t.ink, anchor: l.anchor, ...(audit ? { halo: t.surface } : {}) });
      out.push(audit ? el("g", { "data-kind": "label", "data-id": pt.id, "data-box": boxAttr(l.box), "data-number": String(start + i) }, [tx]) : tx);
    });
    unplacedLeft = still;
    droppedLeft = [];
  }

  // band label sits in the band's free end, after point labels (it is an obstacle-free strip by construction)
  if (p.bandY) {
    const ya = p.ys(p.bandY.hi);
    const yb = p.ys(p.bandY.lo);
    const top = Math.min(ya, yb);
    const bot = Math.max(ya, yb);
    if (p.bandY.text !== "") {
      const right = p.bandY.side === "right";
      const ty = bandTextY(top, bot);
      const bx = p.bandY.x;
      out.push(text(bx !== undefined ? bx : right ? x1 - 6 : x0 + 6, ty, p.bandY.text, { size: sz.small, fill: t.ink, anchor: bx !== undefined ? "start" : right ? "end" : "start", ...(audit ? { halo: t.surface } : {}) }));
    }
  }
  if (p.vref) {
    out.push(text(p.xs(p.vref.v) + 5, vrefY, p.vref.text, { size: sz.small, fill: t.ink2, ...(audit ? { halo: t.surface } : {}) }));
  }
  if (p.header) {
    const hl = typeof p.header === "string" ? [p.header] : p.header;
    hl.forEach((s, i) => out.push(text(x0, y0 - 10 - (hl.length - 1 - i) * 16 * k, s, { size: sz.small, fill: t.ink2, bold: true })));
  }
  out.push(text((x0 + x1) / 2, y1 + 20 + 16 * k, p.xTitle, { size: sz.label, fill: t.ink2, anchor: "middle" }));
  if (p.yTitle) out.push(text(x0 - (38 + 8 * k), (y0 + y1) / 2, p.yTitle, { size: sz.label, fill: t.ink2, anchor: "middle", rotate: -90 }));

  const clip = el("clipPath", { id: clipId }, el("rect", { x: x0, y: y0, width: p.width, height: p.height }));
  return { svg: clip + out.join(""), unplaced: unplacedLeft, dropped: droppedLeft, labelBoxes, numbered };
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
