// Hero: Super-Loss (y, lower better, drawn upward) against x real time on one CPU core (x, log).
// GPU/Metal systems live in a detached strip with their own x scale; rows without a speed
// measurement sit in a "no speed" column so their quality is still visible.

import { requireHero } from "../loader.ts";
import { brokenLinearScale, chooseBreak, formatTick, linearScale, logDomain, logScale, logTicks } from "../scale.ts";
import type { Scale } from "../scale.ts";
import type { Row } from "../types.ts";
import { drawKey, noteBlock, paretoFront, renderPanel, shortName, svgDocument, titleBlock, uniqueLabels } from "../chart.ts";
import type { KeyItem, ScatterPt, Tick } from "../chart.ts";
import { W, bandOf, figId, isEmph, prepare, scoreTicks } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";

function pt(r: Row, x: number, label: string, emph: boolean): ScatterPt {
  const hw = r.hardware === "cpu_1core" ? "circle" : "square";
  return {
    id: r.engineId,
    row: r,
    label,
    x,
    y: r.composite as number,
    ylo: (r.compositeCi as readonly [number, number])[0],
    yhi: (r.compositeCi as readonly [number, number])[1],
    shape: hw,
    hollow: false,
    emph,
    onFrontier: false,
  };
}

function xTicks(d: readonly [number, number], suffix: string): { major: Tick[]; minor: number[] } {
  const t = logTicks(d[0], d[1]);
  return { major: t.major.map((v) => ({ v, label: formatTick(v, suffix) })), minor: t.minor };
}

export function heroFigure(inp: FigureInput): Figure {
  const { humans, systems } = prepare(inp, "hero");
  requireHero(inp.rows);
  const t = inp.theme;
  const cpu = systems.filter((r) => r.hardware === "cpu_1core" && r.rtfx !== null);
  const gpu = systems.filter((r) => r.hardware !== "cpu_1core" && r.rtfx !== null);
  const nospeed = systems.filter((r) => r.rtfx === null);
  // labels only need to be unique within their own panel
  const labels = new Map([...uniqueLabels(cpu), ...uniqueLabels(gpu), ...uniqueLabels(nospeed)]);
  const label = (r: Row): string => labels.get(r.engineId) as string;

  // --- geometry
  const left = 74;
  const right = 24;
  const top = 108;
  const bottom = 168;
  const H = 660 + Math.min(200, 8 * Math.max(0, cpu.length - 14));
  const ph = H - top - bottom;
  const gap = 26;
  const naW = nospeed.length > 0 ? 118 : 0;
  const gpuW = gpu.length > 0 ? 230 : 0;
  const mainW = W - left - right - naW - gpuW - (naW ? gap : 0) - (gpuW ? gap : 0);

  // --- shared y scale (inverted: 0 at the top, so better is up)
  const all = [...systems, ...humans];
  const vals = all.map((r) => r.composite as number);
  const his = all.map((r) => (r.compositeCi as readonly [number, number])[1]);
  const br = chooseBreak(vals, his);
  const ys: Scale =
    br.cap === null ? linearScale(0, br.max, top, top + ph) : brokenLinearScale(0, br.cap, br.max, top, top + ph, 0.14);
  const yTicks = scoreTicks(br.cap, br.max);
  const band = bandOf(humans, (r) => r.composite);
  const bandNoText = band ? { ...band, text: "" } : undefined;
  const bandSpec = band ? { ...band, text: "Human recordings" } : undefined;

  // --- main CPU panel
  const cpuDom = cpu.length > 0 ? logDomain(cpu.map((r) => r.rtfx as number)) : ([0.1, 100] as [number, number]);
  const rt = cpuDom[0] < 1 && cpuDom[1] > 1;
  const xs = logScale(cpuDom[0], cpuDom[1], left + naW + (naW ? gap : 0), left + naW + (naW ? gap : 0) + mainW);
  const cpuPts = cpu.map((r) => pt(r, r.rtfx as number, label(r), isEmph(r)));
  const front = paretoFront(cpuPts, true);
  const frontIds = new Set(front.map((p) => p.id));
  for (const p of cpuPts) p.onFrontier = frontIds.has(p.id);
  const tk = xTicks(cpuDom, "x");

  const panels: string[] = [];
  const unplaced: string[] = [];
  const dropped: string[] = [];
  const mainX0 = left + naW + (naW ? gap : 0);

  const main = renderPanel(t, {
    left: mainX0, top, width: mainW, height: ph, xs, ys, pts: cpuPts,
    xMajor: tk.major, xMinor: tk.minor,
    xTitle: "Speed: median x real time, one CPU core (log scale, faster is right)",
    yTicks, showYLabels: naW === 0, yTitle: naW === 0 ? "Super-Loss (lower is better)" : undefined,
    frontier: { pts: front, startEdge: "left" },
    bandY: naW > 0 ? bandNoText : bandSpec,
    vref: rt ? { v: 1, text: "1x real time" } : undefined,
    header: "One CPU core",
  });
  panels.push(main.svg);
  unplaced.push(...main.unplaced);
  dropped.push(...main.dropped);

  // --- no-speed column
  if (naW > 0) {
    const nxs = linearScale(0, 1, left, left + naW);
    const pts = nospeed.map((r) => pt(r, 0.2, label(r), isEmph(r)));
    const res = renderPanel(t, {
      left, top, width: naW, height: ph, xs: nxs, ys, pts, xMajor: [], xMinor: [], xTitle: "",
      yTicks, showYLabels: true, yTitle: "Super-Loss (lower is better)", bandY: bandSpec, header: "No speed measured", dashedFrame: true,
    });
    panels.push(res.svg);
    unplaced.push(...res.unplaced);
    dropped.push(...res.dropped);
  }

  // --- GPU strip
  if (gpuW > 0) {
    const gx0 = mainX0 + mainW + gap;
    const gd = logDomain(gpu.map((r) => r.rtfx as number), 1.8, 2.6, 1.6);
    const gxs = logScale(gd[0], gd[1], gx0, gx0 + gpuW);
    const gt = xTicks(gd, "x");
    const pts = gpu.map((r) => pt(r, r.rtfx as number, label(r), false));
    const res = renderPanel(t, {
      left: gx0, top, width: gpuW, height: ph, xs: gxs, ys, pts, xMajor: gt.major, xMinor: gt.minor,
      xTitle: "x real time on GPU, not comparable", yTicks, showYLabels: false, bandY: bandNoText,
      header: "GPU / Metal (own x scale)", dashedFrame: true,
    });
    panels.push(res.svg);
    unplaced.push(...res.unplaced);
    dropped.push(...res.dropped);
  }

  const keyItems: KeyItem[] = [
    { kind: "marker", shape: "circle", color: t.xsr, hollow: false, r: 7, text: "XSR v6" },
    { kind: "marker", shape: "circle", color: t.oss, hollow: false, r: 5, text: "other system, one core" },
    ...(gpu.length > 0 ? [{ kind: "marker", shape: "square", color: t.oss, hollow: false, r: 5, text: "GPU / Metal" } as KeyItem] : []),
    { kind: "whisker", color: t.oss, text: "95% bootstrap CI" },
    { kind: "line", color: t.ink2, text: "Pareto frontier (point estimates)" },
    { kind: "band", color: t.human, text: `human recordings, ${band ? `${band.lo.toFixed(3)} to ${band.hi.toFixed(3)}` : "n/a"} (a range, not competitors)` },
  ];
  const key = drawKey(keyItems, left, H - bottom + 52, W - left - right, t);
  const notes = [
    "Every value here is measured (speed and score). Modelled energy and cost appear only on the energy figure; filled markers = measured.",
    ...(dropped.length > 0 ? [`${dropped.length} marker${dropped.length === 1 ? " carries" : "s carry"} no label where the plot is too dense; hover any marker for its name (SVG) or see the leaderboard page.`] : []),
    ...(nospeed.length > 0 ? [`No speed measurement: ${nospeed.map(label).join(", ")}.`] : []),
  ];
  const noteY = H - bottom + 52 + key.h + 8;
  const nb = noteBlock(t, left, noteY, notes, W - left - right);

  const nCpu = cpu.length;
  const xsrLine = systems.filter(isEmph).map((r) => `${shortName(r)}: ${(r.composite as number).toFixed(3)} at ${r.rtfx === null ? "n/a" : `${r.rtfx}x`}`).join("; ");
  const svg = svgDocument({
    width: W, height: Math.max(H, noteY + nb.h + 6), theme: t, id: figId("hero", t),
    title: "XSR v6 Super-Loss against speed on one CPU core",
    desc: `Scatter of v6 Super-Loss (lower is better) against median times real time on one CPU core, log scale. ${nCpu} one-core systems, ${gpu.length} GPU or Metal systems in a detached panel, ${humans.length} human reference recordings as a band. Whiskers are 95 percent bootstrap confidence intervals.`,
    body: [
      titleBlock(t, left, "Super-Loss against speed on one CPU core", [
        `v6 Super-Loss (/v3): lower is better; the axis is inverted so higher on the chart is better. ${systems.length} systems; ${humans.length} human reference corpora shown as a band.`,
        xsrLine,
      ], inp.synthetic, W),
      ...panels, key.svg, nb.svg,
    ],
  });
  return { name: "hero_superloss_speed", svg, unplaced, unlabelled: dropped, omitted: [] };
}
