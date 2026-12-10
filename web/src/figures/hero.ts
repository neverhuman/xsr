// Hero: Super-Loss (y, lower better, drawn upward) against x real time on ONE CPU core (x, log).
//
// RT-51: the CPU axis holds rows measured on exactly one CPU model. Other one-core machines, GPU/Metal
// systems and rows without a speed sit in their own detached columns (positioned by score only), so no
// x position ever compares speeds taken on different hardware. RT-7: only xsr_v6_* rows of XSR appear.
// The title is computed from the rows (claim.ts); a preview (no ranked xsr_v6 row yet) says so loudly
// and holds its place with a non-data callout that sits outside the plot.

import { FailClosedError, isXsrV6, requireHero } from "../loader.ts";
import { brokenLinearScale, chooseBreak, formatTick, linearScale, logDomain, logScale, logTicks } from "../scale.ts";
import type { Scale } from "../scale.ts";
import { pickSpeedAxis, shortMachine, normalizeCpuModel } from "../speedhost.ts";
import type { Row } from "../types.ts";
import { drawKey, frontierSegments, line, paretoFront, renderPanel, shortName, svgDocument, text, uniqueLabels } from "../chart.ts";
import type { KeyItem, ScatterPt, Tick } from "../chart.ts";
import { segmentHitsBox } from "../labels.ts";
import { el, textWidth, wrapText } from "../util.ts";
import { bandOf, figId, isEmph, prepare, scoreTicks } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";
import { computeClaim, isInterimXsrRow, NEUTRAL_TITLE } from "./claim.ts";

/** Hero canvas width. Drawn at 1160 so that text of 14 to 17 px stays about 11 to 13 px at 900 px on GitHub. */
export const HERO_W = 1160;
const colW = 196; // off-axis column width
const HERO_K = 1.2; // font scale relative to the shared panel sizes
/** Paper variant: 7 in wide at 960 units, aspect 2.2; text is at least 12.6 units = 6.6 pt in print. */
export const PAPER_W = 960;
export const PAPER_H = 436;
const PAPER_K = 1.25;

function pt(r: Row, x: number, label: string, shape: ScatterPt["shape"], sub2?: string): ScatterPt {
  const p: ScatterPt = {
    id: r.engineId,
    row: r,
    label,
    x,
    y: r.composite as number,
    ylo: (r.compositeCi as readonly [number, number])[0],
    yhi: (r.compositeCi as readonly [number, number])[1],
    shape,
    hollow: false,
    emph: isEmph(r),
    onFrontier: false,
  };
  if (sub2 !== undefined) p.sub2 = sub2;
  return p;
}

function xTicks(d: readonly [number, number]): { major: Tick[]; minor: number[] } {
  const t = logTicks(d[0], d[1]);
  return { major: t.major.map((v) => ({ v, label: formatTick(v, "×") })), minor: t.minor };
}

const fmtSpeed = (v: number): string => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toFixed(3)).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");

function deviceOf(r: Row): string {
  const m = r.speedHostCpuModel;
  return m === null ? "device not recorded" : shortMachine(normalizeCpuModel(m));
}

/** "100 clips per system (15 for Kokoro-82M; 153 for X)" from the drawn rows. */
export function clipSummary(rows: readonly Row[]): string {
  const by = new Map<number, Row[]>();
  for (const r of rows) if (r.nClips !== null) by.set(r.nClips, [...(by.get(r.nClips) ?? []), r]);
  if (by.size === 0) return "clip count not recorded";
  const sorted = [...by.entries()].sort((a, b) => b[1].length - a[1].length || a[0] - b[0]);
  const [main, ...rest] = sorted;
  // a human corpus is named without its "Real Human" prefix and in full, so the footer never ends in "…"
  const nm = (r: Row): string => (r.category === "real_human" ? shortName({ displayName: r.displayName.replace(/^Real Human\s+/i, "") }, 40) : shortName(r, 18));
  const names = (rs: Row[]): string => (rs.length <= 3 ? rs.map(nm).join(", ") : `${rs.length} systems`);
  const tail = rest.map(([n, rs]) => `${n} for ${names(rs)}`);
  const missing = rows.filter((r) => r.nClips === null).length;
  return `${(main as [number, Row[]])[0]} clips per system${tail.length > 0 ? ` (${tail.join("; ")})` : ""}${missing > 0 ? `; ${missing} not recorded` : ""}`;
}

/**
 * Names for a narrow column: wrapped at word boundaries onto at most two lines. Only a name that needs three or
 * more lines is shortened, by dropping whole trailing words (never mid-word) and marking the cut with an ellipsis.
 */
export function wrapNames(rows: readonly Row[], maxPx: number, unique = true, k = HERO_K): Map<string, string[]> {
  const size = 12 * k;
  const fits = (v: string): boolean => textWidth(v, size) + 2 <= maxPx;
  const out = new Map<string, string[]>();
  for (const [id, full] of unique ? uniqueLabels(rows, 80) : new Map(rows.map((r) => [r.engineId, shortName(r, 80)] as const))) {
    let lines = wrapText(full, maxPx - 2, size);
    if (lines.length > 2) {
      const first = lines[0] as string;
      const rest = lines.slice(1).join(" ").split(" ");
      while (rest.length > 1 && !fits(`${rest.join(" ")}\u2026`)) rest.pop();
      lines = [first, `${rest.join(" ")}\u2026`];
    }
    out.set(id, lines);
  }
  return out;
}

/**
 * Sideways offsets (px) of the markers in a score-only column. They form a staircase in score order: a better
 * (higher) marker never sits left of a worse one, so the leaders to the label stack run monotonically and cannot
 * cross. Only pairs whose markers or CI bars would touch pay 20 px; the rest share a position.
 */
export function columnOffsets(rows: readonly Row[], ys: Scale): { off: Map<string, number>; maxOff: number } {
  const ext = (r: Row): [number, number] => {
    const ci = r.compositeCi as readonly [number, number];
    const v = [ys(ci[0]), ys(ci[1]), ys(r.composite as number)];
    return [Math.min(...v) - 10, Math.max(...v) + 10];
  };
  const worstFirst = [...rows].sort((a, b) => (b.composite as number) - (a.composite as number) || b.engineId.localeCompare(a.engineId));
  const off = new Map<string, number>();
  const done: { e: [number, number]; x: number }[] = [];
  for (const r of worstFirst) {
    const e = ext(r);
    let x = 0;
    for (const q of done) x = Math.max(x, q.x + (q.e[0] < e[1] && e[0] < q.e[1] ? 20 : 0));
    done.push({ e, x });
    off.set(r.engineId, x);
  }
  return { off, maxOff: Math.max(0, ...off.values()) };
}

export function heroFigure(inp: FigureInput): Figure {
  return heroBuild(inp, false, 0).fig;
}

/**
 * Paper Figure 1: no title, subtitle, badge, callout or footer (the LaTeX caption carries those), aspect 2.2,
 * text sized for a 7 in column. The numbered key sits under the plot; a preview or interim figure keeps one small tag.
 */
export function heroPaperFigure(inp: FigureInput): Figure {
  // the key's row count depends on the plot height and vice versa: iterate to a fixed point (or the roomier layout)
  let rows = 3;
  let last = heroBuild(inp, true, rows);
  for (let i = 0; i < 6 && last.keyRows !== rows; i++) {
    const next = last.keyRows > rows ? last.keyRows : last.keyRows;
    const b = heroBuild(inp, true, next);
    if (b.keyRows <= next) return b.fig;
    rows = next;
    last = b;
  }
  return heroBuild(inp, true, Math.max(rows, last.keyRows)).fig;
}

function heroBuild(inp: FigureInput, paper: boolean, reserveRows: number): { fig: Figure; keyRows: number } {
  const W = paper ? PAPER_W : HERO_W;
  const K = paper ? PAPER_K : HERO_K;
  const preview = inp.preview === true;
  const { humans, systems } = prepare(inp, "hero");
  const hasV6 = inp.rows.some((r) => r.ranked && isXsrV6(r));
  if (preview && hasV6) throw new FailClosedError("preview-with-v6", "hero: --preview refused because a ranked xsr_v6_* row exists");
  if (!preview) requireHero(inp.rows);
  const t = inp.theme;
  const meta = inp.meta;

  // --- speed machines (RT-51)
  const axis = pickSpeedAxis(systems, inp.speedHost);
  const cpu = axis.rows;
  const other = axis.other;
  const gpu = systems.filter((r) => r.hardware !== "cpu_1core" && r.rtfx !== null);
  const nospeed = systems.filter((r) => r.rtfx === null);
  const labels = new Map([...uniqueLabels(cpu, 30), ...uniqueLabels(nospeed, 20)]);
  const label = (r: Row): string => labels.get(r.engineId) as string;
  const claim = preview
    ? { kind: "none" as const, k: null, title: NEUTRAL_TITLE, rival: null, nField: null, rawCheckMode: null }
    : computeClaim(cpu, {
        selectedEngineId: inp.selectedEngineId ?? null,
        requireSelectionDecision: inp.requireSelectionDecision ?? false,
        interimIds: inp.interimIds ?? null,
        paired: inp.pairedClaim ?? null,
        clipsByEngine: inp.clipsByEngine ?? null,
      });
  const title = claim.title;

  // --- geometry
  const left = paper ? 70 : 86;
  const right = paper ? 14 : 28;
  const gap = paper ? 18 : 26;

  // --- header
  // An interim checkpoint row (engine id with "interim") is shown as such, never as the release.
  const v6rows = systems.filter(isXsrV6);
  const interim = !preview && v6rows.length > 0 && v6rows.every((r) => isInterimXsrRow(r, inp.interimIds ?? null));
  const titleY = preview || interim ? 74 : 40;
  const callW = 372;
  const callX = W - right - callW;
  let titleSize = 27;
  const titleMax = preview ? callX - left - 24 : W - left - right;
  while (titleSize > 19 && textWidth(title, titleSize, true) > titleMax) titleSize -= 0.5;
  const nSys = systems.length;
  const scored = nSys + humans.length;
  // counts what is drawn; earlier XSR releases are scored and listed in the README table but never drawn (RT-7)
  void scored;
  const subtitle = `${nSys} ${nSys === 1 ? "system" : "systems"} + ${humans.length} human ${humans.length === 1 ? "corpus" : "corpora"} scored on /v3${preview ? " so far" : ""} · earlier XSR releases not drawn`;
  const subY = titleY + 30;
  const synthY = subY + 22;
  // paper: one small tag (preview / interim / synthetic) above the legend line, nothing else
  const paperTag = paper ? (preview ? "Preview: XSR v6.0.0 not yet scored" : interim ? "Interim: XSR v6 at its Stage 2 checkpoint" : inp.synthetic ? "Synthetic fixture data, not results" : "") : "";
  const tagW = 0;
  const legendY = paper ? 6 : subY + (inp.synthetic ? 50 : 30);

  // --- y scale (shared, inverted: 0 at the top)
  const all = [...systems, ...humans];
  const vals = all.map((r) => r.composite as number);
  const his = all.map((r) => (r.compositeCi as readonly [number, number])[1]);
  const br = chooseBreak(vals, his);
  const band = bandOf(humans, (r) => r.composite);
  const bandTxt = band ? `Human recordings ${band.lo.toFixed(3)}–${band.hi.toFixed(3)} · ${humans.length} ${humans.length === 1 ? "corpus" : "corpora"}` : "";

  // legend first: its height fixes the plot top
  const keyItems: KeyItem[] = [
    ...(hasV6 ? [{ kind: "marker", shape: "circle", color: t.xsr, hollow: false, r: 8, text: "XSR v6" } as KeyItem] : []),
    { kind: "marker", shape: "circle", color: t.oss, hollow: false, r: 6, text: paper ? "axis machine" : "system (axis machine)" },
    ...(other.length > 0 ? [{ kind: "marker", shape: "diamond", color: t.oss, hollow: false, r: 5, text: paper ? "other CPU" : "other machine" } as KeyItem] : []),
    ...(gpu.length > 0 ? [{ kind: "marker", shape: "square", color: t.oss, hollow: false, r: 5.5, text: "GPU / Metal" } as KeyItem] : []),
    { kind: "whisker", color: t.oss, text: "95% CI" },
    { kind: "line", color: t.ink2, text: paper ? "frontier" : "Pareto frontier" },
    { kind: "line", color: t.ink2, dash: "5 4", w: 1.2, text: "1× real time" },
    { kind: "band", color: t.human, text: paper ? "humans" : "human range" },
  ];
  const key = drawKey(keyItems, left, legendY, W - left - right - tagW, t, paper ? 1.1 : K);
  const top = Math.round(legendY + key.h + (paper ? 36 : 46));
  const keyRowH = paper ? 15 : 19;
  const keyBlockH = paper && (reserveRows > 0 || paperTag !== "") ? 20 + reserveRows * keyRowH : 0;
  const ph = paper ? PAPER_H - top - 54 - keyBlockH : 500 + Math.min(200, 9 * Math.max(0, cpu.length - 14));
  const ys: Scale = br.cap === null ? linearScale(0, br.max, top, top + ph) : brokenLinearScale(0, br.cap, br.max, top, top + ph, 0.14);
  const yTicks = scoreTicks(br.cap, br.max);
  const yTitle = paper ? "Super-Loss (up = better)" : "Super-Loss /v3 (lower is better; axis inverted, up = better)";

  // Everything that is not on the CPU axis shares one score-only column (shape tells CPU from GPU).
  const off = [...other, ...gpu];
  const offCol = columnOffsets(off, ys);
  const naCol = columnOffsets(nospeed, ys);
  const offW = off.length > 0 ? (paper ? 178 : colW) + Math.max(0, offCol.maxOff - 40) : 0;
  const naW = nospeed.length > 0 ? (paper ? 138 : 176) + Math.max(0, naCol.maxOff - 40) : 0;
  const nCols = (naW ? 1 : 0) + (offW ? 1 : 0);
  const mainX0 = left + naW + (naW ? gap : 0);
  const mainW = W - left - right - naW - offW - nCols * gap;

  // --- main CPU panel
  const cpuDom = cpu.length > 0 ? logDomain(cpu.map((r) => r.rtfx as number), 1.6, 2.6, 1.6) : ([0.1, 100] as [number, number]);
  const rt = cpuDom[0] < 1 && cpuDom[1] > 1;
  const xs = logScale(cpuDom[0], cpuDom[1], mainX0, mainX0 + mainW);
  const cpuPts = cpu.map((r) =>
    pt(r, r.rtfx as number, label(r), "circle", isEmph(r) ? `${fmtSpeed(r.rtfx as number)}× · loss ${(r.composite as number).toFixed(3)}` : undefined),
  );
  // a long emphasised name is wrapped (at word boundaries) so its label can sit beside the marker
  for (const p of cpuPts) {
    if (p.emph && textWidth(p.label, 12.5 * K, true) > 150) p.nameLines = wrapText(p.label, 150, 12.5 * K, true).slice(0, 3);
  }
  const front = paretoFront(cpuPts, true);
  const frontIds = new Set(front.map((p) => p.id));
  for (const p of cpuPts) p.onFrontier = frontIds.has(p.id);
  const tk = xTicks(cpuDom);

  // The band text and the 1x label go where no marker or CI bar sits under them.
  const bandTop = band ? Math.min(ys(band.lo), ys(band.hi)) : 0;
  const bandBot = band ? Math.max(ys(band.lo), ys(band.hi)) : 0;
  const th = 17 * K;
  const obst = cpuPts.map((p) => {
    const cx = xs(p.x);
    const lo = ys(p.ylo as number);
    const hi = ys(p.yhi as number);
    return { x0: cx - 10, x1: cx + 10, y0: Math.min(lo, hi, ys(p.y)) - 10, y1: Math.max(lo, hi, ys(p.y)) + 10 };
  });
  const hits = (b: { x0: number; x1: number; y0: number; y1: number }): number => obst.filter((o) => o.x0 < b.x1 && b.x0 < o.x1 && o.y0 < b.y1 && b.y0 < o.y1).length;
  // Reference lines are obstacles for captions: the frontier staircase and the 1x line.
  const vx = xs(1);
  const lineObst = [...frontierSegments(front, xs, ys, mainX0), ...(rt ? [{ x0: vx, y0: top, x1: vx, y1: top + ph }] : [])];
  const free = (b: { x0: number; x1: number; y0: number; y1: number }, extra: readonly { x0: number; x1: number; y0: number; y1: number }[] = []): number =>
    hits(b) + lineObst.filter((sg) => segmentHitsBox(sg, b)).length + extra.filter((o) => o.x0 < b.x1 && b.x0 < o.x1 && o.y0 < b.y1 && b.y0 < o.y1).length;
  let bandX = mainX0 + 4;
  let bandPos: "inside" | "above" | "below" = "inside";
  let bandBox = { x0: 0, x1: 0, y0: 0, y1: 0 };
  let bestHits = Infinity;
  let bandShown = bandTxt;
  // caption wording, longest first: a shorter caption is used only when the full one has no clean spot
  const nCorp = `${humans.length} ${humans.length === 1 ? "corpus" : "corpora"}`;
  const rangeTxt = band ? `${band.lo.toFixed(3)}–${band.hi.toFixed(3)}` : "";
  const captions = band ? [bandTxt, `Humans ${rangeTxt} · ${nCorp}`, `Humans ${rangeTxt}`] : [];
  if (band) {
    search: for (const cap of captions) for (const pos of ["inside", "above", "below"] as const) {
      const ctw = textWidth(cap, 11.5 * K) + 14;
      const cy = pos === "inside" ? (bandTop + bandBot) / 2 : pos === "above" ? bandTop - 9 * K : bandBot + 10 * K;
      if (pos === "inside" && bandBot - bandTop < 17 * K + 4) continue; // a band too thin for text takes the caption outside
      if (cy - th / 2 < top + 1 || cy + th / 2 > top + ph - 1) continue; // the caption must lie inside the plot
      for (let bx = mainX0 + 4; bx <= mainX0 + mainW - ctw - 4; bx += 8) {
        const box = { x0: bx - 2, x1: bx + ctw, y0: cy - th / 2 - 4, y1: cy + th / 2 + 4 };
        const h = free(box);
        if (h < bestHits) {
          bestHits = h;
          bandShown = cap;
          bandX = bx;
          bandPos = pos;
          bandBox = box;
          if (h === 0) break search;
        }
      }
    }
  }
  const bandSpec = band ? { ...band, text: bandShown, x: bandX, pos: bandPos } : undefined;
  const bandNoText = band ? { ...band, text: "" } : undefined;
  let vrefY = top + 12 * K;
  if (rt) {
    let best = Infinity;
    for (let y = top + 4; y <= top + ph - th - 4; y += 6) {
      const box = { x0: vx + 3, x1: vx + 12 + textWidth("1× real time", 11.5 * K), y0: y, y1: y + th };
      const h = free(box, band ? [bandBox] : []);
      if (h < best) {
        best = h;
        vrefY = y + th / 2;
        if (h === 0) break;
      }
    }
  }

  const panels: string[] = [];
  const unplaced: string[] = [];
  const dropped: string[] = [];
  const numbered: { n: number; id: string; label: string }[] = [];
  const common = { top, height: ph, ys, yTicks, fontScale: K, markerScale: 1.15, audit: true, breakNote: "none" } as const;
  const run = (spec: Parameters<typeof renderPanel>[1]): void => {
    const r = renderPanel(t, { ...spec, numberFallback: true, numberStart: numbered.length + 1 });
    numbered.push(...r.numbered);
    panels.push(r.svg);
    unplaced.push(...r.unplaced);
    dropped.push(...r.dropped);
  };

  const mainHeader = cpu.length > 0 ? [`One CPU core · ${axis.model}`] : ["One CPU core"];
  run({
    ...common, left: mainX0, width: mainW, xs, pts: cpuPts, xMajor: tk.major, xMinor: tk.minor,
    xTitle: "Speed: median × real time on one CPU core (log scale, faster is right)",
    showYLabels: naW === 0, yTitle: naW === 0 ? yTitle : undefined,
    frontier: { pts: front, startEdge: "left" },
    bandY: bandSpec,
    vref: rt ? { v: 1, text: "1× real time", y: vrefY } : undefined,
    breakNote: "below", header: mainHeader, allRequired: cpuPts.length <= 8, labelMaxRadius: 95,
  });

  // score-only columns: markers may be nudged sideways (staircase in score order); names wrap, never truncate
  let colX = left;
  const scoreColumn = (rows: readonly Row[], header: string[], col: { off: Map<string, number>; maxOff: number }, w: number, opts: { first: boolean; sub2: boolean }): void => {
    const dx = (r: Row): number => 16 + (col.off.get(r.engineId) as number);
    const labelX = colX + 16 + col.maxOff + 20;
    const names = wrapNames(rows, colX + w - labelX - 8, !opts.sub2, K);
    // the key prints the full name even when the column label had to be cut to its first lines
    const full = new Map<string, string>(opts.sub2 ? rows.map((r) => [r.engineId, shortName(r, 80)] as const) : uniqueLabels(rows, 80));
    const cxs = linearScale(0, 1, colX, colX + w);
    const pts = rows.map((r) => {
      const nm = names.get(r.engineId) as string[];
      const shape: ScatterPt["shape"] = opts.sub2 ? (r.hardware === "cpu_1core" ? "diamond" : "square") : "circle";
      const p = pt(r, dx(r) / w, full.get(r.engineId) as string, shape, opts.sub2 ? `${fmtSpeed(r.rtfx as number)}× · ${deviceOf(r)}` : undefined);
      p.nameLines = nm;
      return p;
    });
    run({
      ...common, left: colX, width: w, xs: cxs, pts, xMajor: [], xMinor: [], xTitle: "", showYLabels: opts.first, yTitle: opts.first ? yTitle : undefined,
      bandY: bandNoText, header, dashedFrame: true, allRequired: true, stackLabels: true, stackLabelX: labelX, stackMaxLeader: 70,
    });
    colX += w + gap;
  };
  // the main panel is drawn first (it owns the lowest numbers), so the left column is rendered after it
  if (naW > 0) scoreColumn(nospeed, paper ? ["No speed run"] : ["No speed", "measured yet"], naCol, naW, { first: true, sub2: false });
  colX = mainX0 + mainW + gap;
  if (offW > 0) scoreColumn(off, paper ? ["Other hardware"] : ["Other hardware", "(speed not comparable)"], offCol, offW, { first: false, sub2: true });

  // --- header art
  const head: string[] = [];
  if (paper) {
    if (paperTag !== "") head.push(text(W - right, top + ph + 64, paperTag, { size: 12.6, bold: true, fill: t.xsr, anchor: "end" }));
  } else {
    if (preview) {
      const bt = "PREVIEW — XSR v6.0.0 not yet scored";
      const bw = textWidth(bt, 14.5, true) + 28;
      head.push(el("rect", { x: left, y: 16, width: bw, height: 28, rx: 14, fill: t.xsr }));
      head.push(text(left + 14, 30.5, bt, { size: 14.5, bold: true, fill: t.surface }));
      head.push(el("rect", { x: callX, y: 14, width: callW, height: 66, rx: 6, fill: "none", stroke: t.xsr, "stroke-width": 1.8, "stroke-dasharray": "7 5" }));
      head.push(text(callX + 16, 36, "XSR v6.0.0 is in final training", { size: 16.5, bold: true, fill: t.ink }));
      head.push(text(callX + 16, 60, "Its point appears here once it is scored.", { size: 14, fill: t.ink2 }));
    }
    if (interim) {
      const bt = "INTERIM \u2014 XSR v6 shown at its Stage 2 checkpoint; the release model is still training";
      const bw = textWidth(bt, 14.5, true) + 28;
      head.push(el("rect", { x: left, y: 16, width: bw, height: 28, rx: 14, fill: t.xsr }));
      head.push(text(left + 14, 30.5, bt, { size: 14.5, bold: true, fill: t.surface }));
    }
    head.push(text(left, titleY, title, { size: titleSize, bold: true, fill: t.ink }));
    head.push(text(left, subY, subtitle, { size: 15.5, fill: t.ink2 }));
    if (inp.synthetic) head.push(text(left, synthY, "SYNTHETIC FIXTURE DATA - NOT BENCHMARK RESULTS", { size: 14, bold: true, fill: t.xsr }));
  }

  // --- footer (small provenance) and the numbered-marker key
  const plotBottom = top + ph;
  const drawn = [...humans, ...systems];
  const shas = [...new Set(drawn.map((r) => r.gitSha).filter((s): s is string => s !== null))].sort();
  const protos = [...new Set([...cpu, ...other].map((r) => r.speedProtocol).filter((s): s is string => s !== null))].sort();
  const notes: string[] = paper ? [] : [
    `Formula ${inp.meta?.formulaVersion ?? "xsr.hpl_v6_superloss/v3"}, sha256 ${(inp.meta?.formulaSha256 ?? "").slice(0, 12)} · scorer commit ${shas.length > 0 ? shas.join(", ") : "not recorded"} · ${clipSummary(drawn)}.`,
    `CPU axis: ${axis.model || "no CPU rows"} · speed protocol: ${protos.length > 0 ? protos.join("; ") : "not recorded"}.${other.length > 0 ? " Rows from other machines are placed by score only." : ""}`,
    "Speeds are the median × real time recorded by each system's own receipt run; nothing on this figure is modelled or re-measured.",
    ...(meta && meta.pendingHumans > 0 ? [`${meta.pendingHumans} further human ${meta.pendingHumans === 1 ? "corpus is" : "corpora are"} pending scoring and not drawn.`] : []),
    ...(preview ? ["Preview: the XSR v6.0.0 result is not shown or implied anywhere on this figure."] : []),
    ...(claim.rawCheckMode !== null
      ? [
          `Headline claim (K = ${claim.k ?? 1}×): raw UTMOS/WER/tile non-regression check = ${claim.rawCheckMode} (${
            claim.rawCheckMode === "paired_clips"
              ? "paired clips.json bootstrap draws"
              : claim.rawCheckMode === "point_fallback"
                ? "receipt point-estimate fallback"
                : "missing raw inputs, neutral title"
          }).`,
        ]
      : []),
    ...(nospeed.length > 0 ? ["Systems in the \"No speed measured yet\" column are scored but have no recorded speed run; they are placed by score only."] : []),
  ];
  // numbered-marker key (only when some names could not be placed cleanly), in numbering order = best score first
  const keyOut: string[] = [];
  let keyH = 0;
  let keyRows = 0;
  if (numbered.length > 0) {
    const dupName = (id: string): boolean => {
      const r = systems.find((x) => x.engineId === id) as Row;
      return systems.filter((x) => shortName(x) === shortName(r)).length > 1;
    };
    const items = [...numbered].sort((a, b) => a.n - b.n).map((x) => ({ n: String(x.n), name: paper && !dupName(x.id) ? x.label.split(" \u00b7 ")[0] as string : x.label }));
    const fsK = paper ? 12.6 : 13;
    const numW = paper ? 22 : 22;
    const w = (it: { n: string; name: string }): number => numW + textWidth(it.name, fsK) + (paper ? 18 : 26);
    const avail = W - left - right;
    let cols = Math.max(1, Math.min(4, Math.floor(avail / Math.max(...items.map(w)))));
    let colWs: number[] = [];
    if (paper) {
      // widest column count whose per-column widths still fit (row-major fill)
      for (let c = Math.min(6, items.length); c >= 1; c--) {
        const ws = Array.from({ length: c }, (_, j) => Math.max(0, ...items.filter((_, i) => i % c === j).map(w)));
        if (ws.reduce((a, b) => a + b, 0) <= avail || c === 1) {
          cols = c;
          colWs = ws;
          break;
        }
      }
      const spare = (avail - colWs.reduce((a, b) => a + b, 0)) / Math.max(1, cols);
      colWs = colWs.map((x) => x + Math.max(0, spare));
    }
    const cw = avail / cols;
    const colX0 = (j: number): number => (paper ? colWs.slice(0, j).reduce((a, b) => a + b, 0) : j * cw);
    keyRows = Math.ceil(items.length / cols);
    const hy = plotBottom + (paper ? 64 : 92);
    const ry = plotBottom + (paper ? 82 : 114);
    keyOut.push(text(left, hy, "Numbered markers, best Super-Loss first", { size: paper ? 12.6 : 12.5, bold: true, fill: t.ink2 }));
    items.forEach((it, i) => {
      const cx = left + colX0(i % cols);
      const cy = ry + Math.floor(i / cols) * keyRowH;
      keyOut.push(text(cx, cy, it.n, { size: fsK, bold: true, fill: t.ink }));
      keyOut.push(text(cx + numW, cy, it.name, { size: fsK, fill: t.ink2 }));
    });
    keyH = 40 + keyRows * 19;
  }
  const foot: string[] = [...keyOut];
  let fy = plotBottom + 86 + keyH;
  for (const n of notes) {
    for (const part of wrapText(n, W - left - right, 12.5)) {
      foot.push(text(left, fy, part, { size: 12.5, fill: t.ink2 }));
      fy += 18;
    }
  }
  if (!paper) foot.unshift(line(left, plotBottom + 66, W - right, plotBottom + 66, t.grid, 1));
  const H = paper ? PAPER_H : Math.round(fy + 6);

  const xsrLine = systems.filter(isEmph).map((r) => `${shortName(r)}: ${(r.composite as number).toFixed(3)} at ${r.rtfx === null ? "n/a" : `${r.rtfx}x`}`).join("; ");
  const svg = svgDocument({
    width: W, height: H, theme: t, id: figId(paper ? "heropaper" : "hero", t),
    title: `${title}${preview ? " (preview: XSR v6.0.0 not yet scored)" : ""}`,
    desc: `Scatter of v6 Super-Loss (lower is better) against median times real time on one CPU core (${axis.model || "no machine"}), log scale. ${cpu.length} systems on the axis, ${other.length} one-core systems measured on another machine and ${gpu.length} GPU or Metal systems in detached columns, ${humans.length} human reference recordings as a band. Whiskers are 95 percent bootstrap confidence intervals.${preview ? " Preview: XSR v6.0.0 is not scored yet and is not drawn." : ` ${xsrLine}`}`,
    body: [...head, key.svg, ...panels, ...foot],
  });
  return { fig: { name: paper ? "hero_paper" : "hero_superloss_speed", svg, unplaced, unlabelled: dropped, omitted: [] }, keyRows };
}
