// Scales and ticks. Pure functions, no dependencies.

export interface Scale {
  /** Map a data value to a pixel coordinate. */
  (v: number): number;
  readonly kind: "linear" | "log";
  readonly domain: readonly [number, number];
  readonly range: readonly [number, number];
  /** Present on a broken (two-segment) linear scale: data value at which the axis is compressed. */
  readonly breakAt?: number;
  /** Pixel coordinate of the break. */
  readonly breakPx?: number;
}

export function linearScale(d0: number, d1: number, r0: number, r1: number): Scale {
  const f = (v: number): number => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  return Object.assign(f, { kind: "linear" as const, domain: [d0, d1] as const, range: [r0, r1] as const });
}

export function logScale(d0: number, d1: number, r0: number, r1: number): Scale {
  if (d0 <= 0 || d1 <= 0) throw new Error("log scale needs a positive domain");
  const l0 = Math.log10(d0);
  const l1 = Math.log10(d1);
  const f = (v: number): number => r0 + ((Math.log10(v) - l0) / (l1 - l0)) * (r1 - r0);
  return Object.assign(f, { kind: "log" as const, domain: [d0, d1] as const, range: [r0, r1] as const });
}

/**
 * Two-segment linear scale: [d0, cap] takes (1 - topFrac) of the range, [cap, d1] the remaining
 * topFrac. Used so a few far outliers do not flatten the region where the systems of interest sit.
 * The caller draws an explicit axis-break mark at `breakPx`.
 */
export function brokenLinearScale(d0: number, cap: number, d1: number, r0: number, r1: number, topFrac: number): Scale {
  const mid = r0 + (r1 - r0) * (1 - topFrac);
  const f = (v: number): number => (v <= cap ? r0 + ((v - d0) / (cap - d0)) * (mid - r0) : mid + ((v - cap) / (d1 - cap)) * (r1 - mid));
  return Object.assign(f, {
    kind: "linear" as const,
    domain: [d0, d1] as const,
    range: [r0, r1] as const,
    breakAt: cap,
    breakPx: mid,
  });
}

/** 1-2-5 "nice" step so that roughly `target` ticks span `span`. */
export function niceStep(span: number, target: number): number {
  if (!(span > 0)) return 1;
  const raw = span / Math.max(1, target);
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / pow;
  const nice = m <= 1.5 ? 1 : m <= 3.5 ? 2 : m <= 7.5 ? 5 : 10;
  return nice * pow;
}

const clean = (v: number): number => Number(v.toPrecision(12));

export function niceCeil(v: number, step?: number): number {
  const s = step ?? niceStep(v, 5);
  return clean(Math.ceil(v / s - 1e-9) * s);
}

/** Linear ticks inside [d0, d1], multiples of a nice step. */
export function linearTicks(d0: number, d1: number, target = 5): number[] {
  const step = niceStep(d1 - d0, target);
  const out: number[] = [];
  for (let i = Math.ceil(d0 / step - 1e-9); i * step <= d1 + step * 1e-9; i++) out.push(clean(i * step));
  return out;
}

export interface LogTicks {
  major: number[];
  minor: number[];
}

/** Decade ticks (labelled) plus 2x and 5x minor ticks (unlabelled), inside [d0, d1]. */
export function logTicks(d0: number, d1: number): LogTicks {
  const major: number[] = [];
  const minor: number[] = [];
  for (let e = Math.floor(Math.log10(d0)) - 1; e <= Math.ceil(Math.log10(d1)) + 1; e++) {
    for (const m of [1, 2, 5]) {
      const v = clean(m * Math.pow(10, e));
      if (v < d0 * (1 - 1e-9) || v > d1 * (1 + 1e-9)) continue;
      (m === 1 ? major : minor).push(v);
    }
  }
  return { major, minor };
}

/** Tick label with no exponent: 0.01, 0.1, 1, 10, 100, 1,000. Optional suffix such as "x". */
export function formatTick(v: number, suffix = ""): string {
  const abs = Math.abs(v);
  let s: string;
  if (abs >= 1000) s = Math.round(v).toLocaleString("en-US");
  else if (abs >= 1) s = String(clean(v));
  else s = String(clean(v));
  return s + suffix;
}

/**
 * Domain for a log axis hugging the data: a little room below the minimum, more room above the
 * maximum for labels. Always spans at least `minDecades`.
 */
export function logDomain(values: readonly number[], padLo = 1.5, padHi = 2.2, minDecades = 1.2): [number, number] {
  const lo = Math.min(...values) / padLo;
  const hi = Math.max(...values) * padHi;
  const span = Math.log10(hi / lo);
  if (span >= minDecades) return [lo, hi];
  const extra = Math.pow(10, (minDecades - span) / 2);
  return [lo / extra, hi * extra];
}

export interface BreakChoice {
  /** Data value where the axis is compressed, or null when no break is needed. */
  cap: number | null;
  max: number;
}

/**
 * Decide whether the score axis needs a compressed upper segment. Scanning the sorted point values
 * from the median upward, the first jump of more than `ratio` x separates the bulk from outliers;
 * the linear segment then ends just above the highest CI bound of the bulk. Continuous spreads get
 * no break (an honest linear axis). `his` are the upper CI bounds, parallel to `values`.
 */
export function chooseBreak(values: readonly number[], his: readonly number[], ratio = 2.5): BreakChoice {
  const maxHi = Math.max(...his, ...values);
  const max = niceCeil(maxHi * 1.04);
  const sorted = [...values].sort((a, b) => a - b);
  for (let i = Math.max(0, (sorted.length >> 1) - 1); i + 1 < sorted.length; i++) {
    const a = sorted[i] as number;
    const b = sorted[i + 1] as number;
    if (a > 0 && b > ratio * a) {
      let coreHi = a;
      values.forEach((v, k) => {
        if (v <= a) coreHi = Math.max(coreHi, his[k] ?? v);
      });
      return { cap: niceCeil(coreHi * 1.05), max };
    }
  }
  return { cap: null, max };
}
