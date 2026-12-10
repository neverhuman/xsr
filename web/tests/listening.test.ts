import assert from "node:assert/strict";
import { test } from "node:test";
import { assignTrials, hashSeed, mulberry32 } from "../src/listening/assign.ts";
import { renderListeningPage } from "../src/listening/kit.ts";
import { score, signTest, tally, wilson } from "../src/listening/score.ts";
import type { Answer, AnswerFile } from "../src/listening/score.ts";

const pairs = Array.from({ length: 40 }, (_, i) => `utt_${String(i).padStart(3, "0")}.wav`);

test("assignment is a deterministic function of the seed and covers every pair once", () => {
  const a = assignTrials("seed-1", pairs);
  assert.deepEqual(a, assignTrials("seed-1", pairs));
  assert.notDeepEqual(a.map((t) => t.pair), assignTrials("seed-2", pairs).map((t) => t.pair));
  assert.deepEqual(a.map((t) => t.pair).sort(), [...pairs].sort());
  const left = a.filter((t) => t.aOn === "left").length;
  assert.ok(left > 8 && left < 32, `side assignment roughly balanced, got ${left}/40`);
});

test("the page embeds the very same assignment code", () => {
  const html = renderListeningPage({ title: "t", dirA: "a", dirB: "b", labelA: "A", labelB: "B", pairs });
  const script = html.match(/<script>([\s\S]*)<\/script>/)?.[1] ?? "";
  const lib = script.slice(0, script.indexOf("var CFG="));
  const fn = new Function(`${lib}; return assignTrials;`)() as typeof assignTrials;
  assert.deepEqual(fn("abc", pairs), assignTrials("abc", pairs));
  assert.equal(typeof hashSeed("x"), "number");
  assert.equal(mulberry32(1)(), mulberry32(1)());
});

test("page makes no network reference, offers no-preference and JSON export", () => {
  const html = renderListeningPage({ title: "t", dirA: "../a", dirB: "../b", labelA: "A", labelB: "B", pairs });
  for (const bad of ["http://", "https://", "//cdn", "fetch(", "XMLHttpRequest"]) assert.ok(!html.includes(bad), bad);
  assert.ok(html.includes("No preference") && html.includes("xsr.listening/v1") && html.includes('type:"application/json"'));
  assert.ok(!html.includes("<audio src"), "no audio is embedded");
});

test("Wilson interval and exact sign test match reference values", () => {
  const [lo, hi] = wilson(8, 10);
  assert.ok(Math.abs(lo - 0.4902) < 5e-4 && Math.abs(hi - 0.9433) < 5e-4, `${lo} ${hi}`);
  assert.ok(Math.abs(signTest(9, 10) - 0.021484375) < 1e-9);
  assert.ok(Math.abs(signTest(8, 10) - 0.109375) < 1e-9);
  assert.equal(signTest(5, 10), 1);
  assert.equal(signTest(0, 0), 1);
  assert.deepEqual(wilson(0, 0), [0, 1]);
});

test("no-preference answers are counted but excluded from the test", () => {
  const ans: Answer[] = [
    { pair: "a", aOn: "left", choice: "left" },
    { pair: "b", aOn: "right", choice: "left" },
    { pair: "c", aOn: "left", choice: "none" },
  ];
  assert.deepEqual(tally(ans), { nA: 1, nB: 1, nNone: 1 });
});

// dry run: two synthetic listeners with a planted preference for A, one with none
function simulate(listener: string, seed: string, pA: number, noPref: number): AnswerFile {
  const rnd = mulberry32(hashSeed(`sim-${listener}`));
  const answers: Answer[] = assignTrials(seed, pairs).map((t) => {
    const r = rnd();
    let choice: Answer["choice"];
    if (r < noPref) choice = "none";
    else {
      const wantA = rnd() < pA;
      choice = wantA === (t.aOn === "left") ? "left" : "right";
    }
    return { pair: t.pair, aOn: t.aOn, choice };
  });
  return { format: "xsr.listening/v1", listener, seed, labelA: "xsr", labelB: "baseline", answers };
}

test("dry run: planted preference for A is recovered, null listener is not significant", () => {
  const l1 = simulate("L1", "s1", 0.85, 0.1);
  const l2 = simulate("L2", "s2", 0.8, 0.05);
  const l3 = simulate("L3", "s3", 0.5, 0.1);
  const rep = score([l1, l2, l3]);
  assert.ok(rep.pooled.rateA > 0.65, `pooled ${rep.pooled.rateA}`);
  assert.ok(rep.pooled.wilson95[0] > 0.5, "pooled CI excludes 0.5");
  assert.ok(rep.pooled.pSign < 0.001, `pooled p ${rep.pooled.pSign}`);
  const [a, b, c] = rep.perListener;
  assert.ok(a && b && c);
  assert.ok(a.stats.rateA > 0.7 && a.stats.pSign < 0.01);
  assert.ok(b.stats.rateA > 0.7 && b.stats.pSign < 0.01);
  assert.ok(c.stats.pSign > 0.05, `null listener p ${c.stats.pSign}`);
  assert.equal(rep.pooled.n + rep.pooled.nNone, 120);
  assert.throws(() => score([l1, { ...l2, labelA: "other" }]));
});
