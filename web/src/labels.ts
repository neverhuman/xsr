// Deterministic label placement with collision avoidance.
// Greedy by priority: each label takes the nearest candidate position (rings of 12 directions)
// that overlaps no marker, whisker, already placed label or reserved box, and stays in bounds.
// Labels pushed away from their point get a leader line.

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface LabelRequest {
  id: string;
  /** Anchor point (marker centre) in px. */
  px: number;
  py: number;
  /** Marker radius in px. */
  r: number;
  /** Text box size in px. */
  w: number;
  h: number;
  /** Lower value is placed first. */
  priority: number;
  /** Must get a label (XSR, frontier). Optional labels are dropped rather than pushed far away. */
  required: boolean;
  /** Exempt from `maxRadius` (the emphasised system is always named). */
  unbounded?: boolean;
}

export interface PlacedLabel {
  id: string;
  box: Box;
  /** Text start x and baseline-centre y. */
  anchor: "start" | "end" | "middle";
  tx: number;
  ty: number;
  leader: { x0: number; y0: number; x1: number; y1: number } | null;
}

export interface PlaceResult {
  placed: PlacedLabel[];
  /** Required labels that found no position: a build error. */
  unplaced: string[];
  /** Optional labels left off because no position within reach was free. */
  dropped: string[];
}

export function overlaps(a: Box, b: Box, pad = 0): boolean {
  return a.x0 < b.x1 + pad && b.x0 < a.x1 + pad && a.y0 < b.y1 + pad && b.y0 < a.y1 + pad;
}

function inside(b: Box, bounds: Box): boolean {
  return b.x0 >= bounds.x0 && b.y0 >= bounds.y0 && b.x1 <= bounds.x1 && b.y1 <= bounds.y1;
}

/** Does the segment (x0,y0)-(x1,y1) cross the box? (Liang-Barsky.) */
export function segmentHitsBox(s: { x0: number; y0: number; x1: number; y1: number }, b: Box): boolean {
  let t0 = 0;
  let t1 = 1;
  const dx = s.x1 - s.x0;
  const dy = s.y1 - s.y0;
  const p = [-dx, dx, -dy, dy];
  const q = [s.x0 - b.x0, b.x1 - s.x0, s.y0 - b.y0, b.y1 - s.y0];
  for (let i = 0; i < 4; i++) {
    const pi = p[i] as number;
    const qi = q[i] as number;
    if (pi === 0) {
      if (qi < 0) return false;
    } else {
      const t = qi / pi;
      if (pi < 0) {
        if (t > t1) return false;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return false;
        if (t < t1) t1 = t;
      }
    }
  }
  return true;
}

interface Cand {
  box: Box;
  anchor: "start" | "end" | "middle";
  tx: number;
  ty: number;
  dirPenalty: number;
}

function candidates(q: LabelRequest, rad: number): Cand[] {
  const { px, py, w, h } = q;
  const d = rad;
  const dd = rad * 0.72;
  const mk = (x0: number, y0: number, anchor: Cand["anchor"], pen: number): Cand => ({
    box: { x0, y0, x1: x0 + w, y1: y0 + h },
    anchor,
    tx: anchor === "start" ? x0 : anchor === "end" ? x0 + w : x0 + w / 2,
    ty: y0 + h / 2,
    dirPenalty: pen,
  });
  return [
    mk(px + d, py - h / 2, "start", 0), // E
    mk(px - d - w, py - h / 2, "end", 0.5), // W
    mk(px + dd, py - dd - h, "start", 1), // NE
    mk(px + dd, py + dd, "start", 1), // SE
    mk(px - dd - w, py - dd - h, "end", 1.5), // NW
    mk(px - dd - w, py + dd, "end", 1.5), // SW
    mk(px - w / 2, py - d - h, "middle", 1.2), // N
    mk(px - w / 2, py + d, "middle", 1.2), // S
    mk(px + d, py - h * 1.1, "start", 2), // E, raised
    mk(px + d, py + h * 0.1, "start", 2), // E, lowered
    mk(px - d - w, py - h * 1.1, "end", 2.5),
    mk(px - d - w, py + h * 0.1, "end", 2.5),
    mk(px + d, py - h * 1.9, "start", 3),
    mk(px + d, py + h * 0.9, "start", 3),
    mk(px - d - w, py - h * 1.9, "end", 3.5),
    mk(px - d - w, py + h * 0.9, "end", 3.5),
  ];
}

export interface PlaceOptions {
  bounds: Box;
  /** Hard obstacles: markers, whiskers, text blocks, panel furniture. */
  obstacles: readonly Box[];
  /** Soft obstacles (frontier line segments): a crossing costs `lineCost`, never forbids. */
  lines?: readonly { x0: number; y0: number; x1: number; y1: number }[];
  lineCost?: number;
  /** Lines are hard obstacles: a label box may never touch one (leader lines still may cross). */
  hardLines?: boolean;
  /** Furthest ring (px from the marker edge) any label may use; a label needing more is reported unplaced. */
  maxRadius?: number;
  gap?: number;
  /** Boxes a label may cover at a price (error whiskers). */
  softBoxes?: readonly Box[];
  /** Marker boxes by id: a leader line may not pass through another system's marker. */
  markers?: readonly { id: string; box: Box }[];
}

export function placeLabels(reqs: readonly LabelRequest[], opt: PlaceOptions): PlaceResult {
  const gap = opt.gap ?? 2;
  const order = [...reqs].sort((a, b) => a.priority - b.priority || a.id.localeCompare(b.id));
  const placedBoxes: Box[] = [];
  const leaders: { x0: number; y0: number; x1: number; y1: number }[] = [];
  const placed: PlacedLabel[] = [];
  const unplaced: string[] = [];
  const dropped: string[] = [];
  const lines = opt.lines ?? [];
  const lineCost = opt.lineCost ?? 28;

  for (const q of order) {
    let best: { c: Cand; cost: number; rad: number } | null = null;
    for (let k = 0; k < 22 && best === null; k++) {
      const rad = q.r + 4 + k * 8 + (k > 3 ? (k - 3) * 5 : 0);
      if (!q.required && rad > q.r + 30) break;
      if (opt.maxRadius !== undefined && !q.unbounded && rad > q.r + opt.maxRadius) break;
      for (const c of candidates(q, rad)) {
        if (!inside(c.box, opt.bounds)) continue;
        if (placedBoxes.some((b) => overlaps(c.box, b, gap))) continue;
        if (opt.obstacles.some((b) => overlaps(c.box, b, 1))) continue;
        if (opt.hardLines && lines.some((ln) => segmentHitsBox(ln, { x0: c.box.x0 - 1, y0: c.box.y0 - 1, x1: c.box.x1 + 1, y1: c.box.y1 + 1 }))) continue;
        const ax = c.anchor === "start" ? c.box.x0 : c.anchor === "end" ? c.box.x1 : (c.box.x0 + c.box.x1) / 2;
        const lead = { x0: q.px, y0: q.py, x1: ax, y1: c.ty };
        // A leader may not run through another placed label.
        if (rad > q.r + 14) {
          if (placedBoxes.some((b) => segmentHitsBox(lead, b))) continue;
        }
        let cost = rad + c.dirPenalty * 3;
        if (rad > q.r + 14) for (const m of opt.markers ?? []) if (m.id !== q.id && segmentHitsBox(lead, m.box)) cost += 40;
        for (const ln of lines) if (segmentHitsBox(ln, c.box)) cost += lineCost;
        for (const sb of opt.softBoxes ?? []) if (overlaps(c.box, sb, 0)) cost += 22;
        // a label hugging somebody else's marker reads as that marker's label
        for (const m of opt.markers ?? []) if (m.id !== q.id && overlaps(c.box, m.box, 9)) cost += 45;
        for (const l2 of leaders) {
          // crossing leaders read as noise
          const cross = segmentsCross(lead, l2);
          if (cross) cost += 30;
        }
        if (best === null || cost < best.cost) best = { c, cost, rad };
      }
    }
    if (best === null) {
      (q.required ? unplaced : dropped).push(q.id);
      continue;
    }
    const { c, rad } = best;
    const ax = c.anchor === "start" ? c.box.x0 : c.anchor === "end" ? c.box.x1 : (c.box.x0 + c.box.x1) / 2;
    const leader = rad > q.r + 14 ? { x0: q.px, y0: q.py, x1: ax, y1: c.ty } : null;
    placedBoxes.push(c.box);
    if (leader) leaders.push(leader);
    placed.push({ id: q.id, box: c.box, anchor: c.anchor, tx: c.tx, ty: c.ty, leader });
  }
  return { placed, unplaced, dropped };
}

function segmentsCross(
  a: { x0: number; y0: number; x1: number; y1: number },
  b: { x0: number; y0: number; x1: number; y1: number },
): boolean {
  const o = (x0: number, y0: number, x1: number, y1: number, x2: number, y2: number): number =>
    (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
  const o1 = o(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0);
  const o2 = o(a.x0, a.y0, a.x1, a.y1, b.x1, b.y1);
  const o3 = o(b.x0, b.y0, b.x1, b.y1, a.x0, a.y0);
  const o4 = o(b.x0, b.y0, b.x1, b.y1, a.x1, a.y1);
  return o1 * o2 < 0 && o3 * o4 < 0;
}
