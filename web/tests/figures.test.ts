import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { test } from "node:test";
import { buildFigures, buildHeroPaper } from "../src/figures/index.ts";
import type { BuiltFigure } from "../src/figures/index.ts";
import { FONT_STACK } from "../src/theme.ts";
import { termStyles } from "../src/figures/breakdown.ts";
import { PILLARS, TERMS } from "../src/types.ts";
import { THEMES } from "../src/theme.ts";
import { renderLeaderboardPage } from "../src/page.ts";
import { dir, FIXTURES, load, webRoot } from "./helpers.ts";

const sha = (s: string): string => createHash("sha256").update(s).digest("hex");

function build(name: (typeof FIXTURES)[number]): BuiltFigure[] {
  return buildFigures(load(name)).figures;
}

test("ten figures per fixture: five forms x light and dark", () => {
  for (const f of FIXTURES) {
    const figs = build(f);
    assert.equal(figs.length, 10);
    assert.deepEqual([...new Set(figs.map((x) => x.name))].sort(), ["energy_frontier", "first_audio", "heldout_companion", "hero_superloss_speed", "superloss_breakdown"]);
  }
});

test("byte-stable: two builds are identical", () => {
  for (const f of FIXTURES) {
    const a = build(f);
    const b = build(f);
    assert.deepEqual(a.map((x) => x.svg), b.map((x) => x.svg));
  }
});

test("golden: SVG hashes match tests/golden/hashes.json (UPDATE_GOLDEN=1 rewrites it)", () => {
  const path = `${dir}golden/hashes.json`;
  const now: Record<string, string> = {};
  for (const f of FIXTURES) for (const fig of [...build(f), buildHeroPaper(load(f))]) now[`${f}/${fig.stem}`] = sha(fig.svg);
  if (process.env["UPDATE_GOLDEN"] === "1" || !existsSync(path)) {
    writeFileSync(path, JSON.stringify(now, null, 1) + "\n");
    return;
  }
  const golden = JSON.parse(readFileSync(path, "utf8")) as Record<string, string>;
  assert.deepEqual(now, golden, "figure output changed: review the render, then UPDATE_GOLDEN=1 node --test tests/figures.test.ts");
});

test("no figure for any fixture contains a forbidden engine id or XSR version", () => {
  const forbidden = [/xsr_v[345]/i, /xsr_v[0-9]+_[0-9]/i, /XSR v[345]\./, /XSR v[345]\b/];
  for (const f of FIXTURES) {
    for (const fig of build(f)) {
      for (const re of forbidden) {
        const m = fig.svg.match(new RegExp(re.source.replace("xsr_v[0-9]+_[0-9]", "xsr_v(?!6_)[0-9]+_[0-9]"), "i"));
        assert.equal(m, null, `${f}/${fig.stem} matches ${re}: ${m?.[0]}`);
      }
    }
  }
  // positive control: the large fixture really does hold legacy rows
  const lb = load("leaderboard_large40");
  assert.ok(lb.rows.some((r) => r.engineId === "xsr_v5_0_0_int8" && r.ranked));
});

test("every figure is well formed and fully labelled", () => {
  for (const f of FIXTURES) {
    for (const fig of build(f)) {
      const s = fig.svg;
      assert.ok(s.startsWith('<svg xmlns="http://www.w3.org/2000/svg"'), "namespace");
      assert.ok(s.trimEnd().endsWith("</svg>"));
      assert.ok(!/NaN|undefined|Infinity|\bnull\b/.test(s), `${fig.stem} has a bad number`);
      assert.deepEqual(fig.unplaced, [], `${fig.stem}: required labels unplaced`);
      assert.match(s, /<title id="[^"]+">/);
      assert.match(s, /<desc id="[^"]+">/);
      assert.ok(s.includes(`font-family="${FONT_STACK}"`), "generic font stack");
      assert.ok(FONT_STACK.endsWith("sans-serif"));
      // balanced tags
      let open = 0;
      let close = 0;
      for (const m of s.matchAll(/<(\/?)([a-zA-Z][a-zA-Z0-9]*)\b[^>]*?(\/?)>/g)) {
        if (m[1] === "/") close++;
        else if (m[3] !== "/") open++;
      }
      assert.equal(open, close, `${fig.stem}: unbalanced tags`);
      // determinism guards: no timestamps or ids derived from time
      assert.ok(!/20\d\d-\d\d-\d\dT/.test(s));
    }
  }
});

test("ids are unique inside one SVG and distinct between the light and dark copies", () => {
  for (const f of FIXTURES) {
    const figs = build(f);
    for (const fig of figs) {
      const ids = [...fig.svg.matchAll(/ id="([^"]+)"/g)].map((m) => m[1] as string);
      assert.equal(new Set(ids).size, ids.length, `${fig.stem} duplicate ids`);
    }
    for (const n of new Set(figs.map((x) => x.name))) {
      const l = new Set([...(figs.find((x) => x.name === n && x.theme === "light")?.svg ?? "").matchAll(/ id="([^"]+)"/g)].map((m) => m[1]));
      const d = [...(figs.find((x) => x.name === n && x.theme === "dark")?.svg ?? "").matchAll(/ id="([^"]+)"/g)].map((m) => m[1]);
      assert.ok(d.every((i) => !l.has(i)), `${n}: ids clash across themes`);
    }
  }
});

test("hero keeps GPU rows off the one-core axis and labels XSR", () => {
  const hero = build("leaderboard_large40").find((x) => x.stem === "v6_hero_superloss_speed_light") as BuiltFigure;
  assert.match(hero.svg, /GPU \/ Metal/);
  assert.match(hero.svg, /speed not comparable/);
  assert.match(hero.svg, /XSR v6\.0\.0 Track A/);
  assert.match(hero.svg, />No speed</);
  assert.match(hero.svg, />measured yet</);
  assert.match(hero.svg, /Pareto frontier/);
  assert.match(hero.svg, /SYNTHETIC FIXTURE DATA/);
  // humans are a band, never a labelled competitor marker
  assert.ok(!/Real Human[^<]*<\/text>/.test(hero.svg.replace(/<title>[^<]*<\/title>/g, "")) || hero.svg.includes("Human recordings"));
});

test("energy figure distinguishes measured (filled) from modelled (hollow) and says so", () => {
  const e = build("leaderboard_large40").find((x) => x.stem === "v6_energy_frontier_light") as BuiltFigure;
  assert.match(e.svg, /hollow = modelled energy/);
  assert.match(e.svg, /filled = measured energy/);
  assert.ok(e.omitted.some((o) => o.startsWith("bark_small")), "rtfx < 0.1 rows are listed as omitted with the reason");
});

test("light and dark variants differ only by colour: same geometry", () => {
  const figs = build("leaderboard_large40");
  const geom = (s: string): string => s.replace(/#[0-9a-fA-F]{6}/g, "#").replace(/-(light|dark)/g, "-T");
  for (const n of new Set(figs.map((x) => x.name))) {
    const l = figs.find((x) => x.name === n && x.theme === "light") as BuiltFigure;
    const d = figs.find((x) => x.name === n && x.theme === "dark") as BuiltFigure;
    assert.notEqual(l.svg, d.svg);
    assert.equal(geom(l.svg), geom(d.svg), `${n}: layout must not depend on the theme`);
  }
});

test("red-team wording: no 'untrained' claims, no sentinel / P(human) marks anywhere", () => {
  const bad = /untrain|never train|strictly held|anti-?goodhart|sentinel|p[_( ]?\(?human|jpc|independent evidence of/i;
  const texts: [string, string][] = [];
  for (const f of FIXTURES) {
    for (const fig of build(f)) texts.push([`${f}/${fig.stem}`, fig.svg]);
    texts.push([`${f}/page`, renderLeaderboardPage(load(f))]);
  }
  texts.push(["README", readFileSync(`${webRoot}README.md`, "utf8").replace(/not an independent one/g, "")]);
  for (const [name, s] of texts) assert.equal(bad.exec(s.replace(/<title>[^<]*<\/title>/g, ""))?.[0], undefined, `${name} has a forbidden claim`);
  const br = build("leaderboard_large40").find((x) => x.stem === "v6_superloss_breakdown_light") as BuiltFigure;
  assert.match(br.svg, /UTMOS22 \(held-out; indirectly pressured \(SSL-feature matching\)\)/);
  assert.match(br.svg, /Whisper WER \(held-out; indirectly pressured \(in-house CTC\)\)/);
  assert.match(br.svg, /form the held-out sub-score\. None is a training target/); // footnote wraps: check its head
  const ho = build("leaderboard_large40").find((x) => x.stem === "v6_heldout_companion_light") as BuiltFigure;
  assert.match(ho.svg, /indirectly pressured/);
});

test("hero y-axis title says plainly that the axis is inverted", () => {
  const h = build("leaderboard_large40").find((x) => x.stem === "v6_hero_superloss_speed_light") as BuiltFigure;
  assert.match(h.svg, /lower is better; axis inverted, up = better/);
  assert.ok(!/lower is better, up is better/.test(h.svg));
});

test("breakdown: every term is identifiable from the legend (unique fill + texture) in both themes", () => {
  for (const th of [THEMES.light, THEMES.dark]) {
    const s = termStyles(th);
    assert.equal(s.size, TERMS.length);
    const keys = new Set([...s.values()].map((v) => `${v.fill}|${v.dots}`));
    assert.equal(keys.size, TERMS.length, `${th.name}: two terms share fill and texture inside one pillar set`);
    for (const pl of PILLARS) {
      const fills = TERMS.filter((x) => x.pillar === pl.id).map((x) => s.get(x.id)?.fill);
      assert.ok(new Set(fills.slice(0, 3)).size === Math.min(3, fills.length), "three distinct tones");
    }
  }
});
