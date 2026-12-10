// Held-out companion: held-out sub-score (tile + UTMOS + WER, renormalised) against the full composite.
// None of the three is a training target, but UTMOS and WER are indirectly pressured (SSL-feature
// matching, in-house CTC), so this is a consistency check, not an independent one.

import { FailClosedError } from "../loader.ts";
import { brokenLinearScale, chooseBreak, linearScale } from "../scale.ts";
import type { Scale } from "../scale.ts";
import { drawKey, noteBlock, renderPanel, svgDocument, titleBlock, uniqueLabels } from "../chart.ts";
import type { KeyItem, ScatterPt } from "../chart.ts";
import { spearman } from "../util.ts";
import { W, bandOf, figId, isEmph, prepare, scoreTicks } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";

export function heldoutFigure(inp: FigureInput): Figure {
  const { humans, systems } = prepare(inp, "heldout");
  const t = inp.theme;
  const have = systems.filter((r) => r.heldout !== null && r.heldoutCi !== null);
  if (have.length === 0) throw new FailClosedError("no-data", "held-out figure: no ranked row has a held-out score with CI");
  const omitted = systems.filter((r) => !have.includes(r)).map((r) => `${r.engineId}: no held-out score`);
  const labels = uniqueLabels(have);

  const left = 74, right = 30, top = 104, bottom = 150, H = 700;
  const pw = W - left - right;
  const ph = H - top - bottom;

  const hv = [...have, ...humans.filter((r) => r.heldout !== null)];
  const bx = chooseBreak(hv.map((r) => r.composite as number), hv.map((r) => (r.compositeCi as readonly [number, number])[1]));
  const by = chooseBreak(hv.map((r) => r.heldout as number), hv.map((r) => (r.heldoutCi as readonly [number, number])[1]));
  // natural orientation here (0 at bottom-left) so agreement reads as a rising trend
  const xs: Scale = bx.cap === null ? linearScale(0, bx.max, left, left + pw) : brokenLinearScale(0, bx.cap, bx.max, left, left + pw, 0.14);
  const ys: Scale = by.cap === null ? linearScale(0, by.max, top + ph, top) : brokenLinearScale(0, by.cap, by.max, top + ph, top, 0.14);

  const pts: ScatterPt[] = have.map((r) => ({
    id: r.engineId, row: r, label: labels.get(r.engineId) as string,
    x: r.composite as number, y: r.heldout as number,
    ylo: (r.heldoutCi as readonly [number, number])[0], yhi: (r.heldoutCi as readonly [number, number])[1],
    xlo: (r.compositeCi as readonly [number, number])[0], xhi: (r.compositeCi as readonly [number, number])[1],
    shape: r.hardware === "cpu_1core" ? "circle" : "square",
    hollow: false, emph: isEmph(r), onFrontier: false,
  }));
  const bandA = bandOf(humans, (r) => r.composite);
  const bandB = bandOf(humans, (r) => r.heldout);
  const rho = spearman(have.map((r) => r.composite as number), have.map((r) => r.heldout as number));

  const res = renderPanel(t, {
    left, top, width: pw, height: ph, xs, ys, pts,
    xMajor: scoreTicks(bx.cap, bx.max), xMinor: [],
    xTitle: "Full Super-Loss, all 11 terms (lower is better)",
    yTicks: scoreTicks(by.cap, by.max), showYLabels: true, yTitle: "Held-out sub-score: tile + UTMOS + WER (lower is better)",
    bandY: bandB ? { ...bandB, text: "Human recordings (held-out)", side: "right" } : undefined,
    bandX: bandA ?? undefined,
    header: "Lower-left is better on both axes",
  });
  const items: KeyItem[] = [
    { kind: "marker", shape: "circle", color: t.xsr, hollow: false, r: 7, text: "XSR v6" },
    { kind: "marker", shape: "circle", color: t.oss, hollow: false, r: 5, text: "other, one core" },
    { kind: "marker", shape: "square", color: t.oss, hollow: false, r: 5, text: "GPU / Metal" },
    { kind: "whisker", color: t.oss, text: "95% bootstrap CI (both axes)" },
    { kind: "band", color: t.human, text: "human recordings" },
  ];
  const key = drawKey(items, left, H - bottom + 54, pw, t);
  const notes = [
    ...(res.dropped.length > 0 ? [`${res.dropped.length} marker${res.dropped.length === 1 ? " carries" : "s carry"} no label where the plot is too dense; hover a marker (SVG) or see the leaderboard page.`] : []),
    "Held-out sub-score = tile + UTMOS + WER renormalised to 1.00. None is a training target; UTMOS is indirectly pressured (SSL-feature matching) and WER is indirectly pressured (in-house CTC), so agreement here is a consistency check, not independent evidence.",
  ];
  const rhoText = Number.isNaN(rho) ? "rank correlation unavailable (too few systems)" : `Spearman rank correlation of the two scores across ${have.length} systems: rho = ${rho.toFixed(2)}`;
  const noteY = H - bottom + 54 + key.h + 8;
  const nb = noteBlock(t, left, noteY, notes, pw);
  const svg = svgDocument({
    width: W, height: Math.max(H, noteY + nb.h + 6), theme: t, id: figId("heldout", t),
    title: "Held-out sub-score against the full Super-Loss",
    desc: `Scatter of the held-out sub-score (tile, UTMOS, WER) against the full v6 Super-Loss for ${have.length} ranked systems with 95 percent bootstrap intervals on both axes. ${rhoText}.`,
    body: [
      titleBlock(t, left, "Held-out sub-score against full Super-Loss", ["Do the terms that are not training targets rank systems the same way? " + rhoText + "."], inp.synthetic, W),
      res.svg, key.svg, nb.svg,
    ],
  });
  return { name: "heldout_companion", svg, unplaced: res.unplaced, unlabelled: res.dropped, omitted };
}
