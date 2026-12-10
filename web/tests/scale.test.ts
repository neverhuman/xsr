import assert from "node:assert/strict";
import { test } from "node:test";
import { brokenLinearScale, chooseBreak, formatTick, linearScale, linearTicks, logDomain, logScale, logTicks, niceCeil, niceStep } from "../src/scale.ts";
import { fmt, spearman, textWidth, wrapText } from "../src/util.ts";

test("linear and log scale endpoints and midpoints", () => {
  const l = linearScale(0, 10, 100, 200);
  assert.equal(l(0), 100);
  assert.equal(l(5), 150);
  const g = logScale(1, 100, 0, 400);
  assert.equal(g(1), 0);
  assert.ok(Math.abs(g(10) - 200) < 1e-9);
  assert.ok(Math.abs(g(100) - 400) < 1e-9);
  assert.throws(() => logScale(0, 10, 0, 1));
});

test("inverted ranges (y axes) map low values to the top", () => {
  const y = linearScale(0, 1, 50, 450);
  assert.ok(y(0) < y(1));
  const y2 = linearScale(0, 1, 450, 50);
  assert.ok(y2(0) > y2(1));
});

test("niceStep picks 1-2-5 steps", () => {
  assert.equal(niceStep(10, 5), 2);
  assert.equal(niceStep(1.6, 5), 0.2);
  assert.equal(niceStep(100, 5), 20);
  assert.equal(niceStep(0.9, 5), 0.2);
  assert.equal(niceCeil(1.04), 1.2);
});

test("linear ticks are clean multiples without float noise", () => {
  assert.deepEqual(linearTicks(0, 1.6, 8), [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6]);
  assert.deepEqual(linearTicks(0, 0.3, 6), [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]);
});

test("log ticks: decades are major, 2x and 5x are minor", () => {
  const t = logTicks(0.03, 700);
  assert.deepEqual(t.major, [0.1, 1, 10, 100]);
  assert.ok(t.minor.includes(0.05) && t.minor.includes(500) && t.minor.includes(0.2));
  assert.ok(t.major.every((v) => v >= 0.03 && v <= 700));
});

test("tick labels never use exponents", () => {
  assert.equal(formatTick(0.01), "0.01");
  assert.equal(formatTick(0.1, "x"), "0.1x");
  assert.equal(formatTick(1000), "1,000");
  assert.equal(formatTick(100), "100");
});

test("logDomain hugs the data and spans at least the minimum", () => {
  const [lo, hi] = logDomain([0.05, 300]);
  assert.ok(lo < 0.05 && hi > 300);
  const [a, b] = logDomain([5, 6], 1.5, 2.2, 1.5);
  assert.ok(Math.log10(b / a) >= 1.5 - 1e-9);
});

test("broken scale: continuous below the cap, compressed above, break pixel reported", () => {
  const s = brokenLinearScale(0, 0.2, 1.2, 0, 100, 0.2);
  assert.equal(s(0), 0);
  assert.equal(s(0.2), 80);
  assert.equal(s(1.2), 100);
  assert.equal(s.breakPx, 80);
  assert.ok(s(0.1) < s(0.2) && s(0.2) < s(0.7) && s(0.7) < s(1.2));
});

test("chooseBreak: a lone outlier cluster gets a break; a continuous spread does not", () => {
  const v = [0.07, 0.1, 0.1, 0.14, 0.16, 0.18, 0.945, 1.235];
  const b = chooseBreak(v, v.map((x) => x * 1.1));
  assert.ok(b.cap !== null && b.cap >= 0.2 && b.cap < 0.4, String(b.cap));
  assert.ok(b.max >= 1.3);
  const c = chooseBreak([0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1.1], [0.11, 0.16, 0.22, 0.33, 0.5, 0.65, 0.9, 1.2]);
  assert.equal(c.cap, null);
});

test("fmt is deterministic: two decimals, no negative zero, no exponent", () => {
  assert.equal(fmt(1.234), "1.23");
  assert.equal(fmt(-0.001), "0");
  assert.equal(fmt(3), "3");
  assert.equal(fmt(2.5), "2.5");
  assert.equal(fmt(1e-9), "0");
  assert.throws(() => fmt(NaN));
});

test("textWidth is monotone and wrapText respects the limit", () => {
  assert.ok(textWidth("MMMM", 12) > textWidth("iiii", 12));
  assert.ok(textWidth("abc", 12, true) > textWidth("abc", 12));
  const lines = wrapText("the quick brown fox jumps over the lazy dog again and again", 120, 11);
  assert.ok(lines.length > 1 && lines.every((l) => textWidth(l, 11) <= 120 || !l.includes(" ")));
});

test("spearman: perfect, inverse and tie handling", () => {
  assert.ok(Math.abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12);
  assert.ok(Math.abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12);
  assert.ok(Number.isNaN(spearman([1, 1, 1], [1, 2, 3])));
});
