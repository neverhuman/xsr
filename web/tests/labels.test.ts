import assert from "node:assert/strict";
import { test } from "node:test";
import { overlaps, placeLabels, segmentHitsBox } from "../src/labels.ts";
import type { Box, LabelRequest } from "../src/labels.ts";
import { paretoFront } from "../src/chart.ts";

const bounds: Box = { x0: 0, y0: 0, x1: 600, y1: 400 };

function ring(n: number): LabelRequest[] {
  const out: LabelRequest[] = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    out.push({ id: `p${i}`, px: 300 + 60 * Math.cos(a) * (1 + (i % 3) * 0.2), py: 200 + 50 * Math.sin(a) * (1 + (i % 2) * 0.3), r: 5.5, w: 90, h: 15, priority: i % 4, required: i % 4 < 2 });
  }
  return out;
}

test("placed labels never overlap each other, markers or the bounds", () => {
  const reqs = ring(18);
  const markers = reqs.map((q) => ({ id: q.id, box: { x0: q.px - 6, y0: q.py - 6, x1: q.px + 6, y1: q.py + 6 } }));
  const res = placeLabels(reqs, { bounds, obstacles: markers.map((m) => m.box), markers });
  assert.ok(res.placed.length > 10);
  for (const a of res.placed) {
    assert.ok(a.box.x0 >= 0 && a.box.y0 >= 0 && a.box.x1 <= 600 && a.box.y1 <= 400, "inside bounds");
    for (const m of markers) assert.ok(!overlaps(a.box, m.box), `${a.id} covers a marker`);
    for (const b of res.placed) if (a !== b) assert.ok(!overlaps(a.box, b.box), `${a.id} overlaps ${b.id}`);
  }
});

test("placement is deterministic and order independent", () => {
  const reqs = ring(14);
  const a = placeLabels(reqs, { bounds, obstacles: [] });
  const b = placeLabels([...reqs].reverse(), { bounds, obstacles: [] });
  assert.deepEqual(a.placed.map((p) => [p.id, p.box]).sort(), b.placed.map((p) => [p.id, p.box]).sort());
});

test("optional labels are dropped when no nearby slot is free; required ones reach further", () => {
  const crowded: LabelRequest[] = [];
  for (let i = 0; i < 12; i++) crowded.push({ id: `c${i}`, px: 300, py: 200 + i, r: 5, w: 120, h: 15, priority: i === 0 ? 0 : 3, required: i === 0 });
  const res = placeLabels(crowded, { bounds, obstacles: [] });
  assert.equal(res.unplaced.length, 0);
  assert.ok(res.dropped.length > 0, "dense optional labels are dropped, not stacked");
  assert.ok(res.placed.some((p) => p.id === "c0"));
});

test("a required label that cannot fit is reported, never silently skipped", () => {
  const res = placeLabels([{ id: "x", px: 50, py: 50, r: 5, w: 900, h: 15, priority: 0, required: true }], { bounds, obstacles: [] });
  assert.deepEqual(res.unplaced, ["x"]);
});

test("segmentHitsBox", () => {
  const b: Box = { x0: 10, y0: 10, x1: 20, y1: 20 };
  assert.ok(segmentHitsBox({ x0: 0, y0: 15, x1: 30, y1: 15 }, b));
  assert.ok(!segmentHitsBox({ x0: 0, y0: 5, x1: 30, y1: 5 }, b));
  assert.ok(segmentHitsBox({ x0: 0, y0: 0, x1: 30, y1: 30 }, b));
});

test("pareto front: faster-is-better and lower-is-better variants", () => {
  const pts = [
    { id: "a", x: 1, y: 0.1 },
    { id: "b", x: 10, y: 0.2 },
    { id: "c", x: 5, y: 0.25 }, // dominated by b
    { id: "d", x: 100, y: 0.5 },
    { id: "e", x: 50, y: 0.6 }, // dominated by d
  ];
  assert.deepEqual(paretoFront(pts, true).map((p) => p.id), ["a", "b", "d"]);
  // energy-like: lower x is better; best y first
  const en = [
    { id: "a", x: 5, y: 0.1 },
    { id: "b", x: 1, y: 0.3 },
    { id: "c", x: 3, y: 0.4 }, // dominated by a? a has x 5 > 3, so b(x=1,y=.3) dominates c
    { id: "d", x: 0.2, y: 0.9 },
  ];
  assert.deepEqual(paretoFront(en, false).map((p) => p.id), ["a", "b", "d"]);
});
