// Energy frontier: Super-Loss against energy per second of audio (J/s, log). Measured energy
// (`energy_j_per_audio_s` + a measured `energy_method`) takes precedence over the modelled value
// (assumed platform power / measured speed); modelled points are hollow.

import { FailClosedError, requireHero } from "../loader.ts";
import { brokenLinearScale, chooseBreak, formatTick, linearScale, logDomain, logScale, logTicks } from "../scale.ts";
import type { Scale } from "../scale.ts";
import { drawKey, noteBlock, paretoFront, renderPanel, shortName, svgDocument, titleBlock, uniqueLabels } from "../chart.ts";
import type { KeyItem, ScatterPt } from "../chart.ts";
import { W, bandOf, figId, isEmph, prepare, scoreTicks } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";

export function energyFigure(inp: FigureInput): Figure {
  const { humans, systems } = prepare(inp, "energy");
  requireHero(inp.rows);
  const t = inp.theme;
  const labels = uniqueLabels(systems);
  const have = systems.filter((r) => r.energy !== null);
  if (have.length === 0) throw new FailClosedError("no-energy", "energy figure: no ranked row carries an energy value");
  const omitted = systems.filter((r) => r.energy === null).map((r) => `${r.engineId}: ${r.economicsNote ?? "no energy value (no speed measurement)"}`);

  const left = 74, right = 24, top = 108, bottom = 176, H = 660;
  const ph = H - top - bottom;
  const pw = W - left - right;

  const all = [...have, ...humans];
  const br = chooseBreak(all.map((r) => r.composite as number), all.map((r) => (r.compositeCi as readonly [number, number])[1]));
  const ys: Scale = br.cap === null ? linearScale(0, br.max, top, top + ph) : brokenLinearScale(0, br.cap, br.max, top, top + ph, 0.14);
  const dom = logDomain(have.map((r) => (r.energy?.jPerAudioS as number)), 2.2, 1.6);
  const xs = logScale(dom[0], dom[1], left, left + pw);
  const tk = logTicks(dom[0], dom[1]);

  const pts: ScatterPt[] = have.map((r) => ({
    id: r.engineId, row: r, label: labels.get(r.engineId) as string,
    x: r.energy?.jPerAudioS as number, y: r.composite as number,
    ylo: (r.compositeCi as readonly [number, number])[0], yhi: (r.compositeCi as readonly [number, number])[1],
    shape: r.hardware === "cpu_1core" ? "circle" : "square",
    hollow: r.energy?.kind !== "measured", emph: isEmph(r), onFrontier: false,
  }));
  const front = paretoFront(pts, false);
  const ids = new Set(front.map((p) => p.id));
  for (const p of pts) p.onFrontier = ids.has(p.id);
  const band = bandOf(humans, (r) => r.composite);

  const res = renderPanel(t, {
    left, top, width: pw, height: ph, xs, ys, pts,
    xMajor: tk.major.map((v) => ({ v, label: formatTick(v) })), xMinor: tk.minor,
    xTitle: "Energy per second of generated audio, J/s (log scale, lower is better)",
    yTicks: scoreTicks(br.cap, br.max), showYLabels: true, yTitle: "Super-Loss (lower is better)",
    frontier: { pts: front, startEdge: "right" },
    bandY: band ? { ...band, text: "Human recordings", side: "right" } : undefined,
    header: "CPU and GPU share this axis: it is energy, not speed",
  });

  const xsrLine = have.filter(isEmph).map((r) => `${shortName(r)}: ${(r.composite as number).toFixed(3)} at ${(r.energy?.jPerAudioS as number).toPrecision(2)} J/s (${r.energy?.kind})`).join("; ");
  const anyModelled = have.some((r) => r.energy?.kind !== "measured");
  const anyMeasured = have.some((r) => r.energy?.kind === "measured");
  const items: KeyItem[] = [
    { kind: "marker", shape: "circle", color: t.xsr, hollow: !have.some((r) => isEmph(r) && r.energy?.kind === "measured"), r: 7, text: "XSR v6" },
    { kind: "marker", shape: "circle", color: t.oss, hollow: false, r: 5, text: "other, one core" },
    { kind: "marker", shape: "square", color: t.oss, hollow: false, r: 5, text: "GPU / Metal" },
    ...(anyMeasured ? [{ kind: "marker", shape: "circle", color: t.ink2, hollow: false, r: 5, text: "filled = measured energy" } as KeyItem] : []),
    ...(anyModelled ? [{ kind: "marker", shape: "circle", color: t.ink2, hollow: true, r: 5, text: "hollow = modelled energy" } as KeyItem] : []),
    { kind: "whisker", color: t.oss, text: "95% bootstrap CI (score)" },
    { kind: "line", color: t.ink2, text: "Pareto frontier" },
    { kind: "band", color: t.human, text: `human recordings, ${band ? `${band.lo.toFixed(3)} to ${band.hi.toFixed(3)}` : "n/a"}` },
  ];
  const key = drawKey(items, left, H - bottom + 54, pw, t);
  const notes = [
    anyModelled
      ? "Modelled energy = assumed platform power (modelled_assumed_platform_tdp_w) divided by measured speed; it is not a power measurement, and within one platform it only rescales the speed axis."
      : "All energy values are measured.",
    ...(res.dropped.length > 0 ? [`${res.dropped.length} marker${res.dropped.length === 1 ? " carries" : "s carry"} no label where the plot is too dense; hover a marker (SVG) or see the leaderboard page.`] : []),
    ...(omitted.length > 0 ? [`Not plotted (no energy value): ${omitted.map((s) => s.split(":")[0]).join(", ")}.`] : []),
  ];
  const noteY = H - bottom + 54 + key.h + 8;
  const nb = noteBlock(t, left, noteY, notes, pw);
  const svg = svgDocument({
    width: W, height: Math.max(H, noteY + nb.h + 6), theme: t, id: figId("energy", t),
    title: "XSR v6 Super-Loss against energy per second of audio",
    desc: `Scatter of v6 Super-Loss against joules per second of generated audio on a log axis. ${pts.length} systems; hollow markers are modelled energy, filled markers measured. Human recordings shown as a band.`,
    body: [
      titleBlock(t, left, "Super-Loss against energy per second of audio", [
        `Lower is better on both axes; the score axis is inverted, so up and left is better. ${pts.length} of ${systems.length} systems have an energy value.`,
        xsrLine,
      ], inp.synthetic, W),
      res.svg, key.svg, nb.svg,
    ],
  });
  return { name: "energy_frontier", svg, unplaced: res.unplaced, unlabelled: res.dropped, omitted };
}
