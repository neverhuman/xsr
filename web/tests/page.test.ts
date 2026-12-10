import assert from "node:assert/strict";
import { test } from "node:test";
import { toInlineSvg } from "../src/chart.ts";
import { buildFigures } from "../src/figures/index.ts";
import { renderLeaderboardPage } from "../src/page.ts";
import { esc } from "../src/util.ts";
import { FIXTURES, load } from "./helpers.ts";

function page(name: (typeof FIXTURES)[number], withHero = true): string {
  const lb = load(name);
  const hero = withHero ? buildFigures(lb, ["hero"]).figures : [];
  return renderLeaderboardPage(lb, withHero ? { hero: { light: toInlineSvg(hero[0]?.svg ?? ""), dark: toInlineSvg(hero[1]?.svg ?? "") } } : {});
}

test("the page lists every ranked row and every pending row with its reason", () => {
  for (const f of FIXTURES) {
    const lb = load(f);
    const html = page(f);
    for (const r of lb.rows.filter((x) => x.ranked && !/^xsr_v[345]/.test(x.engineId))) {
      assert.ok(html.includes(`<code>${esc(r.engineId)}</code>`), `${f}: missing ranked ${r.engineId}`);
      assert.ok(html.includes(esc(r.displayName)), `${f}: missing name of ${r.engineId}`);
    }
    for (const r of lb.rows.filter((x) => !x.ranked && !/^xsr_v[345]/.test(x.engineId))) {
      assert.ok(html.includes(`<code>${esc(r.engineId)}</code>`), `${f}: missing pending ${r.engineId}`);
      assert.ok(html.includes(esc(r.pendingReason ?? "?")), `${f}: missing reason for ${r.engineId}`);
    }
  }
});

test("legacy XSR rows are not listed as results", () => {
  const html = page("leaderboard_large40");
  for (const id of ["xsr_v3_0_0", "xsr_v4_0_0", "xsr_v5_0_0_int8"]) assert.ok(!html.includes(id), id);
});

test("no network reference of any kind", () => {
  for (const f of FIXTURES) {
    for (const withHero of [true, false]) {
      const html = page(f, withHero);
      for (const bad of ["http://", "https://", "//cdn", "ftp://", "@import", "xmlns"]) assert.ok(!html.includes(bad), `${f}: contains ${bad}`);
      assert.ok(!/url\((?!#)/.test(html), `${f}: external url()`);
      // no attribute that could fetch anything
      assert.ok(!/\b(src|href|action|poster|srcset|data)\s*=/i.test(html.replace(/\bdata-[a-z-]+=/g, "")), `${f}: has a fetching attribute`);
      assert.ok(!/<(link|iframe|object|embed|img|video|audio|source)\b/i.test(html), `${f}: has a fetching element`);
      assert.ok(!/\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|import\()/.test(html), `${f}: script can reach the network`);
    }
  }
});

test("escaping: hostile display names cannot inject markup", () => {
  const html = page("leaderboard_ranked13");
  assert.ok(html.includes("R&amp;D_100% #1, &quot;quoted&quot; \\ café 😀"));
  assert.ok(!html.includes('"quoted" \\'));
});

test("measured and modelled values are marked in text, not by colour alone", () => {
  const html = page("leaderboard_large40");
  assert.match(html, /class="tag measured"/);
  assert.match(html, /class="tag modelled"/);
  assert.ok(html.includes(">measured<") && html.includes(">modelled<"));
});

test("accessibility hooks: sortable header buttons, labelled filters, theme query, synthetic banner", () => {
  const html = page("leaderboard_large40");
  assert.match(html, /<th scope="col"[^>]*><button type="button"/);
  assert.match(html, /<label>Category<select id="f-cat">/);
  assert.match(html, /prefers-color-scheme:dark/);
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /SYNTHETIC FIXTURE DATA/);
  assert.match(html, /:focus-visible/);
  assert.match(html, /lang="en"/);
});

test("page is byte-stable", () => {
  assert.equal(page("leaderboard_large40"), page("leaderboard_large40"));
});
