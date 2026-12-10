// Deterministic number formatting and SVG text helpers. No Date, no Math.random anywhere in src/.

/** Round to 2 decimals, strip trailing zeros, never emit "-0" or exponent notation. */
export function fmt(n: number): string {
  if (!Number.isFinite(n)) throw new Error(`non-finite coordinate: ${n}`);
  let s = (Math.round(n * 100) / 100).toFixed(2);
  if (s.includes(".")) s = s.replace(/0+$/, "").replace(/\.$/, "");
  return s === "-0" ? "0" : s;
}

export function esc(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export type Attrs = Record<string, string | number | undefined>;

export function attrs(a: Attrs): string {
  let out = "";
  for (const [k, v] of Object.entries(a)) {
    if (v === undefined) continue;
    out += ` ${k}="${typeof v === "number" ? fmt(v) : esc(v)}"`;
  }
  return out;
}

export function el(tag: string, a: Attrs, children?: string | readonly string[]): string {
  const inner = children === undefined ? undefined : typeof children === "string" ? children : children.join("");
  return inner === undefined ? `<${tag}${attrs(a)}/>` : `<${tag}${attrs(a)}>${inner}</${tag}>`;
}

// Helvetica advance widths (1/1000 em) for ASCII 32..126. The font stack resolves to Helvetica,
// Arial, Liberation Sans or Nimbus Sans on almost every machine; all share these metrics.
const HELV: readonly number[] = [
  278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556,
  556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
  667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556,
  556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];

/** Estimated rendered width in px. Slightly pessimistic (x1.04) so boxes never under-reserve. */
export function textWidth(s: string, sizePx: number, bold = false): number {
  let w = 0;
  for (const ch of s) {
    const c = ch.codePointAt(0) ?? 0;
    w += c >= 32 && c <= 126 ? (HELV[c - 32] ?? 556) : 600;
  }
  return (w / 1000) * sizePx * (bold ? 1.07 : 1) * 1.04;
}

/** Greedy word wrap using the width estimate. */
export function wrapText(s: string, maxPx: number, sizePx: number, bold = false): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of s.split(/\s+/).filter((w) => w.length > 0)) {
    const cand = line === "" ? word : `${line} ${word}`;
    if (line !== "" && textWidth(cand, sizePx, bold) > maxPx) {
      out.push(line);
      line = word;
    } else line = cand;
  }
  if (line !== "") out.push(line);
  return out;
}

export function median(xs: readonly number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  if (s.length === 0) return NaN;
  const m = s.length >> 1;
  return s.length % 2 ? (s[m] as number) : ((s[m - 1] as number) + (s[m] as number)) / 2;
}

/** Average-rank (tie-aware) Spearman correlation. */
export function spearman(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length || a.length < 3) return NaN;
  const rank = (v: readonly number[]): number[] => {
    const idx = v.map((x, i) => [x, i] as const).sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    const r = new Array<number>(v.length).fill(0);
    let i = 0;
    while (i < idx.length) {
      let j = i;
      while (j + 1 < idx.length && (idx[j + 1] as readonly [number, number])[0] === (idx[i] as readonly [number, number])[0]) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) r[(idx[k] as readonly [number, number])[1]] = avg;
      i = j + 1;
    }
    return r;
  };
  const ra = rank(a);
  const rb = rank(b);
  const ma = ra.reduce((s, x) => s + x, 0) / ra.length;
  const mb = rb.reduce((s, x) => s + x, 0) / rb.length;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < ra.length; i++) {
    const x = (ra[i] as number) - ma;
    const y = (rb[i] as number) - mb;
    num += x * y;
    da += x * x;
    db += y * y;
  }
  return da === 0 || db === 0 ? NaN : num / Math.sqrt(da * db);
}
