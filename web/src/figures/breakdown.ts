// Per-term breakdown: one horizontal stacked bar per ranked system (humans first), the 11 weighted
// term costs grouped into three pillars. Pillar = hue; term = tone within the hue (2px gaps keep
// neighbours apart); held-out terms carry a hatch. Bars are sorted by composite.

import { FailClosedError } from "../loader.ts";
import { PILLARS, TERMS } from "../types.ts";
import type { Row } from "../types.ts";
import { brokenLinearScale, chooseBreak, linearScale } from "../scale.ts";
import type { Scale } from "../scale.ts";
import { SZ, line, marker, noteBlock, svgDocument, text, titleBlock, uniqueLabels } from "../chart.ts";
import { esc, fmt, textWidth } from "../util.ts";
import { W, blend, figId, dotsDefs, hatchDefs, isEmph, prepare, scoreTicks } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";
import type { Theme } from "../theme.ts";
import { el } from "../util.ts";

const NOTES = [
  "Segments are weighted costs and sum to the Super-Loss; the value at each bar end is the composite. Hover a segment for its term and value.",
  "Hatched terms (tile, UTMOS, WER) form the held-out sub-score. None is a training target; UTMOS is indirectly pressured (SSL-feature matching) and WER is indirectly pressured (in-house CTC).",
  "Within a pillar the segments keep legend order; the six physiology terms are three tones, plain then dotted. Bars end at the composite, not a CI; see the hero figure for CIs.",
];

/** Fill and texture of every term: pillar hue, tone by position, dots on terms 4-6 of a pillar. */
export function termStyles(t: Theme): Map<string, { fill: string; dots: boolean }> {
  const out = new Map<string, { fill: string; dots: boolean }>();
  PILLARS.forEach((pl, p) => {
    const base = t.pillars[p] as string;
    const tones = [base, blend(base, t.surface, 0.42), blend(base, t.ink, 0.28)];
    TERMS.filter((x) => x.pillar === pl.id).forEach((x, k) => out.set(x.id, { fill: tones[k % 3] as string, dots: k >= 3 }));
  });
  return out;
}

export function breakdownFigure(inp: FigureInput): Figure {
  const { humans, systems } = prepare(inp, "breakdown");
  const t = inp.theme;
  const cmp = (a: Row, b: Row): number => (a.composite as number) - (b.composite as number) || a.engineId.localeCompare(b.engineId);
  const hs = [...humans].sort(cmp);
  const ss = [...systems].sort(cmp);
  if (ss.length === 0) throw new FailClosedError("no-data", "breakdown: no ranked systems");
  const labels = uniqueLabels([...hs, ...ss], 34);

  // geometry
  const left = 262, right = 78, pitch = 25, barH = 17;
  const legendTop = 84;
  const legendH = 96;
  const plotTop = legendTop + legendH + 22;
  const nRows = hs.length + ss.length;
  const groupGaps = (hs.length > 0 ? 2 : 1) * 24;
  const ph = nRows * pitch + groupGaps;
  const bottomAxis = plotTop + ph;
  const noteBox = noteBlock(t, 20, bottomAxis + 60, NOTES, W - 40);
  const H = bottomAxis + 60 + noteBox.h + 14;
  const px0 = left;
  const px1 = W - right;

  const all = [...hs, ...ss];
  const br = chooseBreak(all.map((r) => r.composite as number), all.map((r) => r.composite as number));
  const xs: Scale = br.cap === null ? linearScale(0, br.max, px0, px1) : brokenLinearScale(0, br.cap, br.max, px0, px1, 0.1);
  const clipAt = br.cap === null ? Infinity : br.cap;

  const hatchId = `hatch-${t.name}`;
  const dotsId = `dots-${t.name}`;
  const styles = termStyles(t);
  const termColor = new Map([...styles].map(([k, v]) => [k, v.fill]));
  const termDots = new Set([...styles].filter(([, v]) => v.dots).map(([k]) => k));

  const out: string[] = [];
  // legend: per pillar a row of swatches
  let ly = legendTop + 8;
  PILLARS.forEach((pl) => {
    out.push(text(left - 14, ly, `${pl.label} (${(pl.weight * 100).toFixed(0)}%)`, { size: SZ.small, bold: true, fill: t.ink, anchor: "end" }));
    let lx = left;
    for (const term of TERMS.filter((x) => x.pillar === pl.id)) {
      const lab = term.heldout ? `${term.label} (held-out${term.pressure ? `; ${term.pressure}` : ""})` : term.label;
      const w = 22 + textWidth(lab, SZ.small) + 16;
      if (lx + w > W - 20) { lx = left; ly += 20; }
      out.push(el("rect", { x: lx, y: ly - 6, width: 18, height: 12, rx: 2, fill: termColor.get(term.id) as string }));
      if (term.heldout) out.push(el("rect", { x: lx, y: ly - 6, width: 18, height: 12, rx: 2, fill: `url(#${hatchId})` }));
      if (termDots.has(term.id)) out.push(el("rect", { x: lx, y: ly - 6, width: 18, height: 12, rx: 2, fill: `url(#${dotsId})` }));
      out.push(text(lx + 24, ly, lab, { size: SZ.small, fill: t.ink2 }));
      lx += w;
    }
    ly += 26;
  });

  // gridlines + ticks
  const ticks = scoreTicks(br.cap, br.max);
  for (const tk of ticks) {
    const x = xs(tk.v);
    out.push(line(x, plotTop, x, bottomAxis, t.grid, 1));
    out.push(text(x, bottomAxis + 16, tk.label, { size: SZ.tick, fill: t.ink2, anchor: "middle" }));
  }
  if (xs.breakPx !== undefined) {
    const bx = xs.breakPx;
    out.push(el("rect", { x: bx - 3, y: plotTop - 2, width: 6, height: ph + 4, fill: t.surface }));
    out.push(line(bx - 6, bottomAxis + 5, bx + 4, bottomAxis - 5, t.ink2, 1.4), line(bx - 2, bottomAxis + 5, bx + 8, bottomAxis - 5, t.ink2, 1.4));
    out.push(text(bx + 8, plotTop - 10, "compressed scale", { size: 10.5, fill: t.ink2, italic: true }));
  }
  out.push(line(px0, plotTop, px0, bottomAxis, t.axis, 1.2), line(px0, bottomAxis, px1, bottomAxis, t.axis, 1.2));
  out.push(text((px0 + px1) / 2, bottomAxis + 36, "Super-Loss = sum of the 11 weighted term costs (lower is better)", { size: SZ.label, fill: t.ink2, anchor: "middle" }));

  let y = plotTop;
  const drawGroup = (rows: readonly Row[], heading: string): void => {
    out.push(text(px0 - 250 + 20, y + 11, heading, { size: SZ.small, bold: true, fill: t.ink2 }));
    out.push(line(px0 - 250 + 20, y + 20, px1, y + 20, t.axis, 1));
    y += 24;
    for (const r of rows) {
      const cy = y + pitch / 2;
      const emph = isEmph(r);
      const lab = labels.get(r.engineId) as string;
      if (emph) out.push(marker("circle", px0 - 12 - textWidth(lab, SZ.label, true) - 12, cy, 4.5, t.xsr, false, t));
      out.push(text(px0 - 12, cy, lab, { size: SZ.label, bold: emph, fill: t.ink, anchor: "end" }));
      let acc = 0;
      const segs: string[] = [];
      let clipped = false;
      const present = TERMS.filter((x) => (r.terms as Record<string, number>)[x.id] !== 0);
      present.forEach((term, i) => {
        const v = (r.terms as Record<string, number>)[term.id] as number;
        const a = acc;
        acc += v;
        const xa = xs(Math.min(a, clipAt));
        const xb = xs(Math.min(acc, clipAt));
        if (a >= clipAt) { clipped = true; return; }
        if (acc > clipAt) clipped = true;
        const w = xb - xa;
        if (w < 0.4) return;
        const inset = w > 3 ? 1 : 0;
        const x = xa + inset;
        const ww = w - 2 * inset;
        const last = i === present.length - 1 || acc >= clipAt;
        const rr = last && ww > 8 ? 3.5 : 0;
        const d = rr > 0
          ? `M${fmt(x)} ${fmt(cy - barH / 2)}H${fmt(x + ww - rr)}Q${fmt(x + ww)} ${fmt(cy - barH / 2)} ${fmt(x + ww)} ${fmt(cy - barH / 2 + rr)}V${fmt(cy + barH / 2 - rr)}Q${fmt(x + ww)} ${fmt(cy + barH / 2)} ${fmt(x + ww - rr)} ${fmt(cy + barH / 2)}H${fmt(x)}Z`
          : `M${fmt(x)} ${fmt(cy - barH / 2)}H${fmt(x + ww)}V${fmt(cy + barH / 2)}H${fmt(x)}Z`;
        const title = `${r.displayName}: ${term.label} ${v.toFixed(4)} (${term.pillar}${term.heldout ? ", held-out" : ""})`;
        const fill = termColor.get(term.id) as string;
        segs.push(el("g", {}, [el("title", {}, esc(title)), el("path", { d, fill }), term.heldout ? el("path", { d, fill: `url(#${hatchId})` }) : "", termDots.has(term.id) ? el("path", { d, fill: `url(#${dotsId})` }) : ""]));
      });
      out.push(...segs);
      const endX = xs(Math.min(acc, clipAt));
      if (clipped) {
        out.push(line(endX + 3, cy - barH / 2 - 2, endX - 3, cy + barH / 2 + 2, t.surface, 3), line(endX + 3, cy - barH / 2 - 2, endX - 3, cy + barH / 2 + 2, t.ink2, 1.2));
      }
      out.push(text(endX + 8, cy, `${(r.composite as number).toFixed(3)}${clipped ? " (off scale)" : ""}`, { size: SZ.small, fill: t.ink, bold: emph }));
      y += pitch;
    }
    y += 0;
  };
  if (hs.length > 0) drawGroup(hs, "Human recordings (reference)");
  drawGroup(ss, "Systems, ranked by Super-Loss");

  const svg = svgDocument({
    width: W, height: H, theme: t, id: figId("breakdown", t),
    title: "Per-term Super-Loss breakdown",
    desc: `Horizontal stacked bars, one per ranked system, of the 11 weighted Super-Loss term costs in three pillars: vocoder hygiene, physiology, perceptual. ${hs.length} human reference rows first, then ${ss.length} systems sorted by composite.`,
    defs: hatchDefs(t, hatchId) + dotsDefs(t, dotsId),
    body: [
      titleBlock(t, 20, "Where the Super-Loss comes from", [`11 terms in 3 pillars, ${ss.length} systems sorted best first; humans on top as the reference.`], inp.synthetic, W),
      ...out, noteBox.svg,
    ],
  });
  return { name: "superloss_breakdown", svg, unplaced: [], unlabelled: [], omitted: [] };
}
