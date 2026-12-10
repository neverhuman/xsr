// First-audio: compute time-to-first-audio vs audible time-to-first-audio (compute + lead silence,
// both from the identical -40 dBFS onset detector). A dumbbell per system, grouped by hardware
// class, sorted by audible TTFA. Both quantities are measured.

import { FailClosedError } from "../loader.ts";
import type { Row } from "../types.ts";
import { formatTick, logDomain, logScale, logTicks } from "../scale.ts";
import { SZ, drawKey, line, marker, noteBlock, svgDocument, text, titleBlock, uniqueLabels } from "../chart.ts";
import type { KeyItem } from "../chart.ts";
import { esc, el } from "../util.ts";
import { W, figId, isEmph, prepare } from "./common.ts";
import type { Figure, FigureInput } from "./common.ts";

export function firstAudioFigure(inp: FigureInput): Figure {
  const { systems } = prepare(inp, "first_audio");
  const t = inp.theme;
  const have = systems.filter((r) => r.audibleTtfaMs !== null);
  if (have.length === 0) throw new FailClosedError("no-data", "first-audio figure: no ranked row has audible_ttfa_ms");
  const omitted = systems.filter((r) => r.audibleTtfaMs === null).map((r) => `${r.engineId}: no audible_ttfa_ms`);
  const labels = uniqueLabels(have, 34);
  const byAud = (a: Row, b: Row): number => (a.audibleTtfaMs as number) - (b.audibleTtfaMs as number) || a.engineId.localeCompare(b.engineId);
  const groups = [
    { name: "One CPU core", rows: have.filter((r) => r.hardware === "cpu_1core").sort(byAud) },
    { name: "GPU / Metal", rows: have.filter((r) => r.hardware !== "cpu_1core").sort(byAud) },
  ].filter((g) => g.rows.length > 0);

  const left = 262, right = 90, pitch = 25;
  const top = 98;
  const nRows = have.length;
  const ph = nRows * pitch + groups.length * 26;
  const bottomAxis = top + ph;
  const H0 = bottomAxis + 130;
  const vals: number[] = [];
  for (const r of have) vals.push(r.audibleTtfaMs as number, ...(r.computeTtfaMs !== null ? [r.computeTtfaMs] : []));
  const dom = logDomain(vals, 1.6, 2.4, 1.5);
  const xs = logScale(dom[0], dom[1], left, W - right);
  const tk = logTicks(dom[0], dom[1]);

  const out: string[] = [];
  for (const v of tk.major) {
    const x = xs(v);
    out.push(line(x, top, x, bottomAxis, t.grid, 1), text(x, bottomAxis + 16, `${formatTick(v)}`, { size: SZ.tick, fill: t.ink2, anchor: "middle" }));
  }
  for (const v of tk.minor) out.push(line(xs(v), bottomAxis, xs(v), bottomAxis + 4, t.axis, 1));
  out.push(line(left, top, left, bottomAxis, t.axis, 1.2), line(left, bottomAxis, W - right, bottomAxis, t.axis, 1.2));
  out.push(text((left + W - right) / 2, bottomAxis + 36, "Time to first audio, ms (log scale, lower is better)", { size: SZ.label, fill: t.ink2, anchor: "middle" }));

  let y = top;
  for (const g of groups) {
    out.push(text(20, y + 11, g.name, { size: SZ.small, bold: true, fill: t.ink2 }), line(20, y + 20, W - right, y + 20, t.axis, 1));
    y += 26;
    for (const r of g.rows) {
      const cy = y + pitch / 2;
      const color = isEmph(r) ? t.xsr : t.oss;
      const emph = isEmph(r);
      out.push(text(left - 12, cy, labels.get(r.engineId) as string, { size: SZ.label, bold: emph, fill: t.ink, anchor: "end" }));
      const aud = xs(r.audibleTtfaMs as number);
      const body: string[] = [];
      if (r.computeTtfaMs !== null) {
        const c = xs(r.computeTtfaMs);
        body.push(line(c, cy, aud, cy, color, 2.2, { opacity: 0.55 }), marker("circle", c, cy, 4.5, color, false, t));
      }
      body.push(marker("diamond", aud, cy, 4.4, color, false, t));
      const tip = `${r.displayName}; audible TTFA ${r.audibleTtfaMs} ms${r.computeTtfaMs !== null ? `; compute TTFA ${r.computeTtfaMs} ms` : "; compute TTFA not recorded"}${r.leadSilenceMs !== null ? `; lead silence ${r.leadSilenceMs} ms` : ""}`;
      out.push(el("g", {}, [el("title", {}, esc(tip)), ...body]));
      out.push(text(aud + 12, cy, `${(r.audibleTtfaMs as number) >= 100 ? Math.round(r.audibleTtfaMs as number).toLocaleString("en-US") : (r.audibleTtfaMs as number).toFixed(1)} ms`, { size: SZ.small, fill: t.ink, bold: emph }));
      y += pitch;
    }
  }
  const items: KeyItem[] = [
    { kind: "marker", shape: "circle", color: t.xsr, hollow: false, r: 5, text: "XSR v6" },
    { kind: "marker", shape: "circle", color: t.oss, hollow: false, r: 5, text: "other system" },
    { kind: "marker", shape: "circle", color: t.ink2, hollow: false, r: 4.5, text: "compute TTFA (circle)" },
    { kind: "marker", shape: "diamond", color: t.ink2, hollow: false, r: 4.4, text: "audible TTFA (diamond) = compute + lead silence" },
  ];
  const key = drawKey(items, 20, bottomAxis + 52, W - 40, t);
  const notes = [
    "Both measured; audible time uses the same -40 dBFS onset detector on every engine. Rows with only a diamond have no recorded compute TTFA.",
    ...(omitted.length > 0 ? [`Not plotted (no audible TTFA): ${omitted.map((s) => s.split(":")[0]).join(", ")}.`] : []),
  ];
  const nb = noteBlock(t, 20, bottomAxis + 52 + key.h + 8, notes, W - 40);
  const H = Math.max(H0, bottomAxis + 52 + key.h + 8 + nb.h + 6);
  const svg = svgDocument({
    width: W, height: H, theme: t, id: figId("first_audio", t),
    title: "Compute and audible time to first audio",
    desc: `Dumbbell chart, log milliseconds, of compute time-to-first-audio and audible time-to-first-audio for ${have.length} ranked systems grouped by hardware class.`,
    body: [
      titleBlock(t, 20, "Time to first audio: compute against audible", [`${have.length} ranked systems; the gap between markers is the lead silence before the first audible sample.`], inp.synthetic, W),
      ...out, key.svg, nb.svg,
    ],
  });
  return { name: "first_audio", svg, unplaced: [], unlabelled: [], omitted };
}
