// The README / paper hero for XSR v6 "Kestrel": ONE scatter, built to be read in five seconds.
//
//   x = speed on one core of ONE machine (log, faster is right); y = v6 Super-Loss (inverted: up is closer to human).
//   Competitors timed on that machine are small grey dots; at most four of them are named (the best few and the
//   fastest). Human recordings are a soft band. XSR v6 is a large star with a callout that states its rank, score
//   and speed. A "better" arrow points up and right.
//
// Rules carried over from the dense hero, all enforced here:
//   RT-7   only the XSR v6 release row is drawn; earlier releases never appear (the loader removes them).
//   RT-51  only rows timed on the axis machine are drawn; everything else is in the README table.
//   RT-60  the title states a Super-Loss claim only through computeClaim (K = 1, raw non-regression, paired CIs);
//          a speed or frontier claim is computed from the drawn rows; otherwise the title is a neutral question.
//   RT-52/m2  the starred row is the certified release row (selection_decision.json), never an interim checkpoint.

import { assertFigureRows, FailClosedError, isHuman, isXsrV6 } from "../loader.ts";
import { formatTick, linearScale, logScale } from "../scale.ts";
import { pickSpeedAxis } from "../speedhost.ts";
import type { Row } from "../types.ts";
import { line, shortName, svgDocument, text } from "../chart.ts";
import { overlaps, placeLabels } from "../labels.ts";
import type { Box, LabelRequest } from "../labels.ts";
import { el, fmt, textWidth } from "../util.ts";
import { bandOf, figId } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";
import { computeClaim, isInterimXsrRow } from "./claim.ts";

/** The name shown only while no release row exists (preview); a starred row is named by its own display name. */
export const KESTREL_NAME = "XSR v6.1 Kestrel";
export const NEUTRAL_QUESTION = "How close to human speech, and how fast?";
/** Saturated accent for the star and callout (same in both themes, so the README images match). */
const STAR = "#ff3d00";
const OUTLINE = "#1e1e1e";

export interface KestrelResult extends Figure {
  /** The starred release row, or null in a preview. */
  release: Row | null;
  /** 1-based rank of the release row among ranked systems (humans and earlier XSR releases excluded). */
  rank: number | null;
  /** Number of ranked systems the rank is out of (the release row included). */
  rankOf: number;
  /** Which rule produced the title. */
  titleKind: "superloss" | "fastest" | "frontier" | "neutral";
}

/** The README table's rule (readme.ts speedX), so the callout, the figure description and the table print the same number. */
export function fmtSpeed(v: number): string {
  const s = v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v.toFixed(3);
  return s.replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
}

/** The single XSR v6 row the hero stars: the certified selection, else the only non-interim xsr_v6 row. */
export function releaseRow(rows: readonly Row[], inp: Pick<FigureInput, "selectedEngineId" | "interimIds">): Row | null {
  const candidates = rows.filter((r) => isXsrV6(r) && !isHuman(r) && !isInterimXsrRow(r, inp.interimIds ?? null));
  if (inp.selectedEngineId) {
    const sel = candidates.find((r) => r.engineId === inp.selectedEngineId);
    if (!sel) throw new FailClosedError("selection", `selection_decision names ${inp.selectedEngineId}, which is not a ranked, non-interim xsr_v6 row`);
    return sel;
  }
  if (candidates.length > 1) {
    throw new FailClosedError("selection", `${candidates.length} ranked xsr_v6 rows (${candidates.map((r) => r.engineId).join(", ")}): pass --selection-decision to name the release`);
  }
  return candidates[0] ?? null;
}

/** The starred row's display name without its trailing parenthetical ("XSR v6.1 Kestrel (Pure-Rust INT8, 48 kHz)" -> "XSR v6.1 Kestrel"). */
export function releaseName(release: Row | null): string {
  if (release === null) return KESTREL_NAME;
  const name = release.displayName.replace(/\s*\([^()]*\)\s*$/, "").trim();
  if (name === "") throw new FailClosedError("selection", `${release.engineId} has no display name to label the star with`);
  return name;
}

/** Rank among ranked systems: humans, interim checkpoints and (already removed) earlier XSR releases excluded. */
export function rankOf(rows: readonly Row[], release: Row | null, interimIds: ReadonlySet<string> | null): { rank: number | null; of: number } {
  const field = rows.filter((r) => !isHuman(r) && r.composite !== null && !(isXsrV6(r) && r !== release) && !isInterimXsrRow(r, interimIds));
  if (release === null || release.composite === null) return { rank: null, of: field.length + 1 };
  const better = field.filter((r) => r !== release && (r.composite as number) < (release.composite as number)).length;
  return { rank: better + 1, of: field.length };
}

function starPath(cx: number, cy: number, R: number): string {
  const pts: string[] = [];
  for (let i = 0; i < 10; i++) {
    const a = (-90 + i * 36) * (Math.PI / 180);
    const r = i % 2 === 0 ? R : R * 0.46;
    pts.push(`${fmt(cx + r * Math.cos(a))},${fmt(cy + r * Math.sin(a))}`);
  }
  return pts.join(" ");
}

function arrowHead(x0: number, y0: number, x1: number, y1: number, len: number, half: number): string {
  const d = Math.hypot(x1 - x0, y1 - y0) || 1;
  const ux = (x1 - x0) / d;
  const uy = (y1 - y0) / d;
  const bx = x1 - ux * len;
  const by = y1 - uy * len;
  return `${fmt(x1)},${fmt(y1)} ${fmt(bx - uy * half)},${fmt(by + ux * half)} ${fmt(bx + uy * half)},${fmt(by - ux * half)}`;
}

/** Point on the box border nearest to (px, py) (used to start the callout arrow). */
function nearestOnBox(b: Box, px: number, py: number): { x: number; y: number } {
  const x = Math.min(Math.max(px, b.x0), b.x1);
  const y = Math.min(Math.max(py, b.y0), b.y1);
  if (x !== px || y !== py) return { x, y };
  return { x: b.x0, y };
}

export function kestrelHero(inp: FigureInput, paper = false): KestrelResult {
  const t = inp.theme;
  const preview = inp.preview === true;
  const grey = t.name === "light" ? "#8d949e" : "#8b929c";
  const labelInk = t.name === "light" ? "#4f5661" : "#b9bec6";

  assertFigureRows(inp.rows, "hero");
  const release = preview ? null : releaseRow(inp.rows, inp);
  const starName = releaseName(release);
  if (!preview && release === null) throw new FailClosedError("no-release-row", "the Kestrel hero needs the ranked XSR v6 release row (or --preview)");
  if (preview && inp.rows.some((r) => isXsrV6(r) && !isInterimXsrRow(r, inp.interimIds ?? null))) {
    throw new FailClosedError("preview-with-v6", "--preview refused: a ranked xsr_v6 release row exists, so the real figure must be drawn");
  }

  // ---- rows on the axis machine (RT-51). The release row decides the machine when it exists.
  const rowsForAxis = inp.rows.filter((r) => !isXsrV6(r) || r === release);
  const axis = pickSpeedAxis(rowsForAxis, inp.speedHost);
  if (release !== null && !axis.rows.includes(release)) {
    throw new FailClosedError("speed-host", `${release.engineId} has no one-core CPU speed on a recorded machine, so it cannot be placed on the hero's speed axis`);
  }
  const comp = axis.rows.filter((r) => r !== release && !isXsrV6(r));
  if (comp.length < 3) throw new FailClosedError("too-few", `only ${comp.length} systems are timed on ${axis.model}; the hero needs at least 3`);
  const humans = inp.rows.filter(isHuman);
  const band = bandOf(humans, (r) => r.composite);
  const { rank, of } = rankOf(inp.rows, release, inp.interimIds ?? null);

  // ---- title (computed, never asserted)
  let titleKind: KestrelResult["titleKind"] = "neutral";
  let title = NEUTRAL_QUESTION;
  if (release !== null) {
    const claim = computeClaim(axis.rows, {
      selectedEngineId: inp.selectedEngineId ?? null,
      requireSelectionDecision: inp.requireSelectionDecision ?? false,
      interimIds: inp.interimIds ?? null,
      paired: inp.pairedClaim ?? null,
      clipsByEngine: inp.clipsByEngine ?? null,
    });
    const gated = !(inp.requireSelectionDecision ?? false) || (inp.selectedEngineId ?? null) !== null;
    const fastestOther = Math.max(...comp.map((r) => r.rtfx as number));
    const n = comp.length + 1;
    const dominated = comp.some((r) => (r.rtfx as number) >= (release.rtfx as number) && (r.composite as number) <= (release.composite as number));
    if (claim.kind !== "none") {
      titleKind = "superloss";
      title = claim.title.replace(/^XSR v6\.0\.0/, starName);
    } else if (gated && (release.rtfx as number) >= 1.2 * fastestOther) {
      titleKind = "fastest";
      title = `${starName}: the fastest of the ${n} systems timed on one CPU core`;
    } else if (gated && !dominated) {
      titleKind = "frontier";
      title = `${starName} is on the speed–quality frontier of the ${n} systems timed on one CPU core`;
    }
  }

  // ---- geometry
  const W = paper ? 1000 : 1200;
  const left = paper ? 92 : 104;
  const right = paper ? 24 : 36;
  const top = paper ? 22 : preview ? 150 : 122;
  const plotH = paper ? 362 : 500; // paper: aspect 2.2, the height Figure 1 needs to keep its caption on page 1
  const bottomAxis = paper ? 70 : 78;
  const capH = paper ? 0 : 56;
  const H = top + plotH + bottomAxis + capH;
  const x0 = left;
  const x1 = W - right;
  const y0 = top;
  const y1 = top + plotH;
  const fs = paper ? { tick: 17, axis: 18, label: 17, band: 18, call1: 20, call2: 17, better: 20 } : { tick: 17, axis: 18, label: 17, band: 19, call1: 22, call2: 18, better: 22 };

  const xs0 = [...comp.map((r) => r.rtfx as number), ...(release ? [release.rtfx as number] : [])];
  // half a decade of air on each side; the right edge leaves room for the "better" arrow
  const lo = Math.min(...xs0) / 2.2;
  const hi = Math.max(...xs0) * 3.2;
  const xS = logScale(lo, hi, x0 + 10, x1 - 10);
  const ys0 = [...comp.map((r) => r.composite as number), ...(release ? [release.composite as number] : []), ...(band ? [band.hi] : [])];
  const maxY = Math.max(...ys0);
  const needed = Math.max(0.8, release ? Math.ceil(((release.composite as number) + 0.12) * 10) / 10 : 0);
  const yMax = maxY <= needed + 0.1 ? Math.ceil((maxY + 0.05) * 10) / 10 : needed;
  const yS = linearScale(0, yMax, y0 + 8, y1 - 8);
  const yAt = (v: number): number => yS(Math.min(v, yMax));

  const body: string[] = [];
  const obstacles: Box[] = [];

  // ---- frame and grid
  const yTicks: number[] = [];
  for (let v = 0; v <= yMax + 1e-9; v += yMax > 1 ? 0.2 : 0.1) yTicks.push(Math.round(v * 10) / 10);
  for (const v of yTicks) {
    const y = yS(v);
    body.push(line(x0, y, x1, y, t.grid, 1));
    body.push(text(x0 - 10, y, v.toFixed(1), { size: fs.tick, fill: t.ink2, anchor: "end" }));
  }
  const decades: number[] = [];
  for (let e = Math.round(Math.log10(lo)); 10 ** e <= hi * 1.0001; e++) decades.push(10 ** e);
  for (const v of decades) {
    const x = xS(v);
    if (x < x0 || x > x1) continue;
    body.push(line(x, y0, x, y1, t.grid, 1));
    body.push(text(x, y1 + 22, `${formatTick(v)}×`, { size: fs.tick, fill: t.ink2, anchor: "middle" }));
  }
  body.push(line(x0, y1, x1, y1, t.axis, 1.2));
  body.push(line(x0, y0, x0, y1, t.axis, 1.2));
  // real-time reference
  if (lo < 1 && hi > 1) {
    const xr = xS(1);
    body.push(line(xr, y0, xr, y1, t.ink2, 1.2, { "stroke-dasharray": "5 5", opacity: 0.55 }));
    const rt = "real time";
    const w = textWidth(rt, fs.tick - 2);
    body.push(text(xr - 6, y0 + 14, rt, { size: fs.tick - 2, fill: t.ink2, anchor: "end" }));
    obstacles.push({ x0: xr - 8 - w, y0: y0 + 4, x1: xr - 4, y1: y0 + 24 });
  }
  body.push(text((x0 + x1) / 2, y1 + 52, `Speed on one core of an ${axis.model} (× real time, log scale; right is faster)`, { size: fs.axis, fill: t.ink, anchor: "middle" }));
  body.push(text(x0 - 64, (y0 + y1) / 2, "v6 Super-Loss (lower = closer to human)", { size: fs.axis, fill: t.ink, anchor: "middle", rotate: -90 }));

  // ---- human band
  if (band) {
    const ya = yS(band.lo);
    const yb = yS(band.hi);
    body.push(el("rect", { x: x0 + 1, y: ya, width: x1 - x0 - 1, height: Math.max(yb - ya, 3), fill: t.human, opacity: t.name === "light" ? 0.14 : 0.22 }));
    const cap = "Human recordings";
    const cw = textWidth(cap, fs.band, true);
    const cy = (ya + yb) / 2;
    // first free spot along the band from the left
    let cx = x0 + 12;
    const dotsBoxes = comp.map((r) => ({ x0: xS(r.rtfx as number) - 8, y0: yAt(r.composite as number) - 8, x1: xS(r.rtfx as number) + 8, y1: yAt(r.composite as number) + 8 }));
    for (let step = 0; step < 40; step++) {
      const b = { x0: cx - 2, y0: cy - fs.band * 0.6, x1: cx + cw + 2, y1: cy + fs.band * 0.6 };
      if (!dotsBoxes.some((d) => overlaps(b, d))) break;
      cx += 24;
    }
    body.push(text(cx, cy, cap, { size: fs.band, fill: t.human, bold: true, halo: t.surface }));
    obstacles.push({ x0: cx - 2, y0: cy - fs.band * 0.6, x1: cx + cw + 2, y1: cy + fs.band * 0.6 });
  }

  // ---- competitor dots
  const R = 6.5;
  const dotBoxes: { id: string; box: Box }[] = [];
  const offScale: Row[] = [];
  for (const r of comp) {
    const x = xS(r.rtfx as number);
    const v = r.composite as number;
    if (v > yMax) {
      offScale.push(r);
      const y = y1 - 10;
      body.push(el("polygon", { points: `${fmt(x - 7)},${fmt(y - 6)} ${fmt(x + 7)},${fmt(y - 6)} ${fmt(x)},${fmt(y + 6)}`, fill: grey }));
      const s = `${v.toFixed(2)} (off scale)`;
      body.push(text(x + 11, y - 1, s, { size: fs.tick - 3, fill: t.ink2, halo: t.surface }));
      const b = { x0: x - 8, y0: y - 9, x1: x + 14 + textWidth(s, fs.tick - 3), y1: y + 8 };
      obstacles.push(b);
      dotBoxes.push({ id: r.engineId, box: b });
      continue;
    }
    const y = yS(v);
    body.push(el("circle", { cx: x, cy: y, r: R, fill: grey, opacity: 0.9 }));
    const b = { x0: x - R - 1, y0: y - R - 1, x1: x + R + 1, y1: y + R + 1 };
    obstacles.push(b);
    dotBoxes.push({ id: r.engineId, box: b });
  }

  // ---- the star and its callout
  let starBox: Box | null = null;
  let callBox: Box | null = null;
  const SR = paper ? 22 : 26;
  const callout: string[] = [];
  if (release !== null) {
    const sx = xS(release.rtfx as number);
    const sy = yAt(release.composite as number);
    starBox = { x0: sx - SR, y0: sy - SR, x1: sx + SR, y1: sy + SR };
    obstacles.push(starBox);
    const l1 = `${starName} (ours)`;
    const l2 = `rank ${rank} of ${of} · Super-Loss ${(release.composite as number).toFixed(3)} · ${fmtSpeed(release.rtfx as number)}× real time`;
    const bw = Math.max(textWidth(l1, fs.call1, true), textWidth(l2, fs.call2, true)) + 32;
    const bh = fs.call1 + fs.call2 + 34;
    // candidate positions around the star: below-left first (open space under the cluster), then the others
    const cands: [number, number][] = [
      [-bw - 40, 70], [-bw / 2, 90], [-bw - 50, -bh / 2], [-bw / 2, -bh - 80], [40, 80], [-bw - 40, -bh - 60], [40, -bh - 60], [-bw / 2, 160], [-bw - 120, 140],
    ];
    let best: { b: Box; hits: number; i: number } | null = null;
    for (let i = 0; i < cands.length; i++) {
      const [dx, dy] = cands[i] as [number, number];
      let bx = sx + dx;
      let by = sy + dy;
      bx = Math.min(Math.max(bx, x0 + 8), x1 - bw - 8);
      by = Math.min(Math.max(by, y0 + 8), y1 - bh - 8);
      const b = { x0: bx, y0: by, x1: bx + bw, y1: by + bh };
      if (overlaps(b, starBox, 6)) continue;
      const hits = obstacles.filter((o) => overlaps(b, o, 4)).length;
      if (best === null || hits < best.hits) best = { b, hits, i };
      if (hits === 0) break;
    }
    callBox = (best as { b: Box }).b;
    const from = nearestOnBox(callBox, sx, sy);
    const d = Math.hypot(sx - from.x, sy - from.y) || 1;
    const tx = sx - ((sx - from.x) / d) * (SR + 6);
    const ty = sy - ((sy - from.y) / d) * (SR + 6);
    const hx = tx - ((tx - from.x) / d) * 2;
    const hy = ty - ((ty - from.y) / d) * 2;
    callout.push(line(from.x, from.y, hx - ((hx - from.x) / d) * 14, hy - ((hy - from.y) / d) * 14, STAR, 5, { "stroke-linecap": "round" }));
    callout.push(el("polygon", { points: arrowHead(from.x, from.y, tx, ty, 22, 11), fill: STAR }));
    callout.push(el("rect", { x: callBox.x0, y: callBox.y0, width: bw, height: bh, rx: 10, fill: STAR, stroke: OUTLINE, "stroke-width": 2 }));
    callout.push(text(callBox.x0 + 16, callBox.y0 + 14 + fs.call1 / 2, l1, { size: fs.call1, bold: true, fill: "#ffffff" }));
    callout.push(text(callBox.x0 + 16, callBox.y0 + 24 + fs.call1 + fs.call2 / 2, l2, { size: fs.call2, bold: true, fill: "#ffffff" }));
    obstacles.push(callBox);
    // the star itself: dark outline, white edge, saturated fill
    callout.push(el("polygon", { points: starPath(sx, sy, SR), fill: OUTLINE, stroke: OUTLINE, "stroke-width": 9, "stroke-linejoin": "round" }));
    callout.push(el("polygon", { points: starPath(sx, sy, SR), fill: STAR, stroke: "#ffffff", "stroke-width": 3.2, "stroke-linejoin": "round" }));
  } else {
    // preview: a dashed note in open space, no position implied
    const l1 = `${KESTREL_NAME}: being scored now`;
    const l2 = "Its point is added here when its score lands.";
    const bw = Math.max(textWidth(l1, fs.call1, true), textWidth(l2, fs.call2)) + 32;
    const bh = fs.call1 + fs.call2 + 34;
    const bx = x1 - bw - 16;
    const by = y1 - bh - 40;
    callBox = { x0: bx, y0: by, x1: bx + bw, y1: by + bh };
    callout.push(el("rect", { x: bx, y: by, width: bw, height: bh, rx: 10, fill: t.surface, stroke: STAR, "stroke-width": 2.5, "stroke-dasharray": "8 6" }));
    callout.push(text(bx + 16, by + 14 + fs.call1 / 2, l1, { size: fs.call1, bold: true, fill: t.ink }));
    callout.push(text(bx + 16, by + 24 + fs.call1 + fs.call2 / 2, l2, { size: fs.call2, fill: t.ink2 }));
    obstacles.push(callBox);
  }

  // ---- "better" arrow, top right if free, else the free corner nearest it
  {
    const len = 96;
    const tw = textWidth("better", fs.better, true);
    const spots: [number, number][] = [[x1 - 40, y0 + 26], [x1 - 40, y0 + 150], [x1 - 240, y0 + 26], [x1 - 40, y0 + 260], [x1 - 40, y1 - 100], [x1 - 300, y1 - 100]];
    for (const [ex, ey] of spots) {
      const sx = ex - len * 0.8;
      const sy = ey + len * 0.6;
      const b = { x0: sx - tw - 16, y0: ey - 12, x1: ex + 12, y1: sy + 12 };
      if (b.x0 < x0 || obstacles.some((o) => overlaps(b, o, 4))) continue;
      const gc = t.name === "light" ? "#aab1bb" : "#6b727c";
      body.push(line(sx, sy, ex - 0.8 * 18, ey + 0.6 * 18, gc, 10, { "stroke-linecap": "round" }));
      body.push(el("polygon", { points: arrowHead(sx, sy, ex, ey, 30, 17), fill: gc }));
      body.push(text(sx - 8, sy - 6, "better", { size: fs.better, bold: true, fill: gc, anchor: "end" }));
      obstacles.push(b);
      break;
    }
  }

  // ---- name at most four competitors: the three lowest Super-Loss and the fastest
  const byLoss = [...comp].filter((r) => (r.composite as number) <= yMax).sort((a, b) => (a.composite as number) - (b.composite as number));
  const named: Row[] = byLoss.slice(0, 3);
  const fastest = [...comp].sort((a, b) => (b.rtfx as number) - (a.rtfx as number))[0] as Row;
  if (!named.includes(fastest) && (fastest.composite as number) <= yMax) named.push(fastest);
  const reqs: LabelRequest[] = named.map((r, i) => ({
    id: r.engineId,
    px: xS(r.rtfx as number),
    py: yAt(r.composite as number),
    r: R,
    w: textWidth(shortName(r, 24), fs.label) + 6,
    h: fs.label + 6,
    priority: i,
    required: false,
  }));
  const placed = placeLabels(reqs, {
    bounds: { x0: x0 + 2, y0: y0 + 2, x1: x1 - 2, y1: y1 - 2 },
    obstacles,
    maxRadius: 70,
    markers: dotBoxes,
  });
  const labelSvg: string[] = [];
  for (const p of placed.placed) {
    const r = named.find((n) => n.engineId === p.id) as Row;
    if (p.leader) labelSvg.push(line(p.leader.x0, p.leader.y0, p.leader.x1, p.leader.y1, grey, 1.2));
    labelSvg.push(text(p.tx, p.ty, shortName(r, 24), { size: fs.label, fill: labelInk, anchor: p.anchor, halo: t.surface }));
  }

  // ---- header and caption (README only; the paper's LaTeX caption carries these)
  const head: string[] = [];
  if (!paper) {
    let ty = 44;
    if (preview) {
      const badge = `PREVIEW · ${KESTREL_NAME} not yet scored`;
      const bw = textWidth(badge, 16, true) + 28;
      head.push(el("rect", { x: left - 64, y: 14, width: bw, height: 30, rx: 15, fill: STAR }));
      head.push(text(left - 64 + 14, 29, badge, { size: 16, bold: true, fill: "#ffffff" }));
      ty = 74;
    }
    let ts = 31;
    while (ts > 20 && textWidth(title, ts, true) > W - (left - 64) - right) ts -= 0.5;
    head.push(text(left - 64, ty, title, { size: ts, bold: true, fill: t.ink }));
    const sub = `Each grey dot is one open TTS system timed on the same CPU. ${band ? `The green band spans ${humans.length} human recording corpora.` : ""}`.trim();
    head.push(text(left - 64, ty + 34, sub, { size: 17, fill: t.ink2 }));
    const capY = y1 + bottomAxis + 22;
    const cap = `Lower Super-Loss is closer to human speech. Systems timed on GPUs or other CPUs, or not yet timed, are in the table below. Earlier XSR releases are not drawn.`;
    let cs = 15;
    while (cs > 11 && textWidth(cap, cs) > W - (left - 64) - right) cs -= 0.5;
    head.push(text(left - 64, capY, cap, { size: cs, fill: t.ink2 }));
  }

  const descParts = [
    `${title}.`,
    `Super-Loss against one-core speed on ${axis.model}.`,
    release ? `${starName} (${release.engineId}): Super-Loss ${(release.composite as number).toFixed(4)}, ${fmtSpeed(release.rtfx as number)}x real time, rank ${rank} of ${of}.` : `${KESTREL_NAME} is not yet scored.`,
    `Other systems: ${comp.map((r) => `${r.displayName} ${(r.composite as number).toFixed(3)} at ${fmtSpeed(r.rtfx as number)}x`).join("; ")}.`,
    band ? `Human recordings ${band.lo.toFixed(3)} to ${band.hi.toFixed(3)}.` : "",
    offScale.length > 0 ? `Off the bottom of the scale: ${offScale.map((r) => `${r.displayName} ${(r.composite as number).toFixed(2)}`).join("; ")}.` : "",
  ].filter(Boolean);
  const name = paper ? "hero_kestrel_paper" : "hero_kestrel";
  const svg = svgDocument({
    width: W,
    height: H,
    theme: t,
    id: figId(name, t),
    title,
    desc: descParts.join(" "),
    body: [...body, ...labelSvg, ...callout, ...head],
  });
  const unlabelled = comp.filter((r) => !placed.placed.some((p) => p.id === r.engineId)).map((r) => r.engineId);
  const omitted = [...axis.other, ...inp.rows.filter((r) => !isHuman(r) && !axis.rows.includes(r) && !axis.other.includes(r))].map((r) => `${r.engineId}: not timed on ${axis.model}; in the table`);
  return { name, svg, unplaced: [], unlabelled, omitted, release, rank, rankOf: of, titleKind };
}
