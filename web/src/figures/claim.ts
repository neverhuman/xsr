// The hero title is computed from the rows, never asserted. A claim about XSR is made only when the
// numbers on the figure support it; when the 95% CIs overlap the runner-up it says "statistically tied".

import { isXsrV6 } from "../loader.ts";
import type { Row } from "../types.ts";
import { shortName } from "../chart.ts";

export interface Claim {
  kind: "lowest" | "tied" | "none";
  /** Speed threshold K (x real time) the claim is about. */
  k: number | null;
  title: string;
  /** Row the claim compares against (the best other system above K). */
  rival: Row | null;
}

export const NEUTRAL_TITLE = "v6 Super-Loss against speed on one CPU core";

/** 1, 2, 5, 10, 20, 50, 100 ... up to `max`, ascending. */
export function niceThresholds(max: number): number[] {
  const out: number[] = [];
  for (let e = 0; e <= 4; e++) for (const m of [1, 2, 5]) if (m * 10 ** e <= max) out.push(m * 10 ** e);
  return out;
}

const fmtK = (k: number): string => (k < 1 ? String(k) : String(Math.round(k)));

/**
 * `axisRows`: the drawn systems on the single CPU-speed axis (XSR included). Considers every nice
 * threshold K up to the fastest XSR row's speed and keeps the smallest K at which XSR holds the best
 * point estimate among systems faster than K, with at least `minOthers` other systems above K (a
 * claim about an empty field is vacuous). Disjoint 95% CIs -> "lowest"; overlapping -> "tied".
 */
export function computeClaim(axisRows: readonly Row[], minOthers = 2): Claim {
  const none: Claim = { kind: "none", k: null, title: NEUTRAL_TITLE, rival: null };
  const xsrRows = axisRows.filter((r) => isXsrV6(r) && r.rtfx !== null && r.composite !== null && r.compositeCi !== null);
  if (xsrRows.length === 0) return none;
  const xsr = [...xsrRows].sort((a, b) => (a.composite as number) - (b.composite as number))[0] as Row;
  const others = axisRows.filter((r) => !isXsrV6(r) && r.rtfx !== null && r.composite !== null && r.compositeCi !== null);
  const xs = xsr.rtfx as number;
  let tied: Claim | null = null;
  for (const k of niceThresholds(xs)) {
    if (!(xs > k)) continue; // "faster than K": XSR itself must be strictly above it
    const field = others.filter((r) => (r.rtfx as number) > k);
    if (field.length < minOthers) continue;
    const best = [...field].sort((a, b) => (a.composite as number) - (b.composite as number))[0] as Row;
    if ((xsr.composite as number) >= (best.composite as number)) continue;
    const disjoint = (xsr.compositeCi as readonly [number, number])[1] < (best.compositeCi as readonly [number, number])[0];
    if (disjoint) {
      return { kind: "lowest", k, rival: best, title: `XSR v6.0.0: lowest Super-Loss of any system faster than ${fmtK(k)}× real time on one core` };
    }
    tied ??= {
      kind: "tied",
      k,
      rival: best,
      title: `XSR v6.0.0 is statistically tied with ${shortName(best)} for the lowest Super-Loss above ${fmtK(k)}× real time on one core`,
    };
  }
  return tied ?? none;
}
