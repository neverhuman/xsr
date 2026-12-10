// Scoring for blind A/B answers: preference rate with a Wilson interval, an exact two-sided sign
// test, per listener and pooled. "No preference" answers are reported and excluded from the test.

export interface Answer {
  pair: string;
  aOn: "left" | "right";
  /** What the listener picked on screen. */
  choice: "left" | "right" | "none";
}

export interface AnswerFile {
  format: "xsr.listening/v1";
  listener: string;
  seed: string;
  labelA: string;
  labelB: string;
  answers: Answer[];
}

export interface Tally {
  nA: number;
  nB: number;
  nNone: number;
}

export interface Stats extends Tally {
  n: number;
  /** Share of decided trials that preferred A. */
  rateA: number;
  wilson95: [number, number];
  /** Exact two-sided binomial (sign test) p-value against 0.5, decided trials only. */
  pSign: number;
}

export function tally(answers: readonly Answer[]): Tally {
  const t: Tally = { nA: 0, nB: 0, nNone: 0 };
  for (const a of answers) {
    if (a.choice === "none") t.nNone++;
    else if (a.choice === a.aOn) t.nA++;
    else t.nB++;
  }
  return t;
}

export function wilson(k: number, n: number, z = 1.959963984540054): [number, number] {
  if (n === 0) return [0, 1];
  const p = k / n;
  const z2 = z * z;
  const den = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / den;
  const h = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / den;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

function logFact(n: number): number {
  let s = 0;
  for (let i = 2; i <= n; i++) s += Math.log(i);
  return s;
}

/** Exact two-sided binomial test, H0: p = 0.5 (sum of outcomes no more likely than the observed). */
export function signTest(k: number, n: number): number {
  if (n === 0) return 1;
  const lf = logFact(n);
  const logPmf = (i: number): number => lf - logFact(i) - logFact(n - i) - n * Math.LN2;
  const obs = logPmf(k);
  let p = 0;
  for (let i = 0; i <= n; i++) {
    const l = logPmf(i);
    if (l <= obs + 1e-9) p += Math.exp(l);
  }
  return Math.min(1, p);
}

export function stats(t: Tally): Stats {
  const n = t.nA + t.nB;
  return { ...t, n, rateA: n === 0 ? NaN : t.nA / n, wilson95: wilson(t.nA, n), pSign: signTest(t.nA, n) };
}

export interface Report {
  labelA: string;
  labelB: string;
  perListener: { listener: string; stats: Stats }[];
  pooled: Stats;
}

export function score(files: readonly AnswerFile[]): Report {
  if (files.length === 0) throw new Error("no answer files");
  const first = files[0] as AnswerFile;
  const pooled: Tally = { nA: 0, nB: 0, nNone: 0 };
  const perListener = files.map((f) => {
    if (f.format !== "xsr.listening/v1") throw new Error(`${f.listener}: unknown format ${String(f.format)}`);
    if (f.labelA !== first.labelA || f.labelB !== first.labelB) throw new Error(`${f.listener}: A/B labels differ from the first file`);
    const t = tally(f.answers);
    pooled.nA += t.nA;
    pooled.nB += t.nB;
    pooled.nNone += t.nNone;
    return { listener: f.listener, stats: stats(t) };
  });
  return { labelA: first.labelA, labelB: first.labelB, perListener, pooled: stats(pooled) };
}

export function formatReport(r: Report): string {
  const line = (name: string, s: Stats): string =>
    `${name.padEnd(16)} n=${String(s.n).padStart(3)} (+${s.nNone} no pref)  prefers ${r.labelA}: ${(100 * s.rateA).toFixed(1)}%  Wilson 95% [${(100 * s.wilson95[0]).toFixed(1)}, ${(100 * s.wilson95[1]).toFixed(1)}]  sign test p=${s.pSign.toExponential(2)}`;
  return [`A = ${r.labelA}, B = ${r.labelB}`, ...r.perListener.map((p) => line(p.listener, p.stats)), line("POOLED", r.pooled)].join("\n");
}
