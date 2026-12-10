import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { FailClosedError, PINNED_FORMULA_SHA256, PINNED_FORMULA_VERSION, assertFigureRows, isLegacyXsr, parseLeaderboard, requireHero, selectFigureRows } from "../src/loader.ts";
import { buildFigures } from "../src/figures/index.ts";
import { heroFigure } from "../src/figures/hero.ts";
import { THEMES } from "../src/theme.ts";
import { webRoot, load, raw } from "./helpers.ts";
import type { J } from "./helpers.ts";

function rule(fn: () => unknown): string {
  try {
    fn();
  } catch (e) {
    assert.ok(e instanceof FailClosedError, `expected FailClosedError, got ${String(e)}`);
    return e.rule;
  }
  assert.fail("expected the call to throw");
}

test("pins match the frozen /v3 formula", () => {
  assert.equal(PINNED_FORMULA_VERSION, "xsr.hpl_v6_superloss/v3");
  assert.equal(PINNED_FORMULA_SHA256, "2265d628c72a6663f21816614190674dd846212f5d69408c78b64153b34df959");
});

test("fixtures parse", () => {
  assert.equal(load("leaderboard_ranked13").rows.length, 13);
  assert.equal(load("leaderboard_large40").rows.length, 40);
});

test("rule: formula_version other than the pin is refused", () => {
  const j: J = raw("leaderboard_ranked13");
  j.formula_version = "xsr.hpl_v6_superloss/v2";
  assert.equal(rule(() => parseLeaderboard(j)), "formula");
});

test("rule: formula sha other than the pin is refused", () => {
  const j: J = raw("leaderboard_ranked13");
  j.formula_version_sha256 = "0".repeat(64);
  assert.equal(rule(() => parseLeaderboard(j)), "formula");
});

test("rule: weights that differ from the pinned /v3 weights are refused", () => {
  const j: J = raw("leaderboard_ranked13");
  j.formula_weights.term_tile = 0.18;
  assert.equal(rule(() => parseLeaderboard(j)), "formula");
});

test("rule: a ranked row scored under another formula is refused", () => {
  const j: J = raw("leaderboard_ranked13");
  j.entries.find((e: J) => e.rank_status === "ranked" && e.category === "oss_cpu").v6_super_loss.formula_version = "xsr.hpl_v6_superloss/v2";
  assert.equal(rule(() => parseLeaderboard(j)), "formula");
});

test("the committed leaderboard parses under the pin and, with no ranked xsr_v6 row, the hero is refused", () => {
  const p = `${webRoot}../benchmarks/v6/summary/leaderboard_v6_superloss.json`;
  if (!existsSync(p)) return;
  const text = readFileSync(p, "utf8");
  const version = (JSON.parse(text) as J).formula_version;
  if (version !== PINNED_FORMULA_VERSION) return void assert.equal(rule(() => parseLeaderboard(text)), "formula");
  const lb = parseLeaderboard(text);
  if (!lb.rows.some((r) => r.ranked && r.engineId.startsWith("xsr_v6_"))) assert.equal(rule(() => buildFigures(lb)), "no-xsr-v6");
});

test("rule: a ranked row without a CI is refused", () => {
  const j: J = raw("leaderboard_large40");
  const e = j.entries.find((x: J) => x.engine_id === "piper_vits");
  e.v6_super_loss.composite_ci95 = null;
  assert.equal(rule(() => parseLeaderboard(j)), "ranked-ci");
});

test("rule: a ranked row with a held-out score but no held-out CI is refused", () => {
  const j: J = raw("leaderboard_large40");
  j.entries.find((x: J) => x.engine_id === "piper_vits").v6_super_loss.heldout_ci95 = null;
  assert.equal(rule(() => parseLeaderboard(j)), "ranked-ci");
});

test("rule: a ranked row with a missing term is refused (no zero substitution)", () => {
  const j: J = raw("leaderboard_large40");
  delete j.entries.find((x: J) => x.engine_id === "piper_vits").v6_super_loss.term_breakdown.term_wer;
  assert.equal(rule(() => parseLeaderboard(j)), "missing-term");
});

test("rule: ranked requires waveform_measured scoring", () => {
  const j: J = raw("leaderboard_large40");
  j.entries.find((x: J) => x.engine_id === "piper_vits").provenance.scoring_mode = "v5_migrated_pending_wav_rescore";
  assert.equal(rule(() => parseLeaderboard(j)), "ranked-mode");
});

test("pending rows without a CI are fine and stay out of ranked", () => {
  const lb = load("leaderboard_large40");
  const p = lb.rows.find((r) => r.engineId === "openvoice_pending");
  assert.ok(p && !p.ranked && p.compositeCi === null && p.pendingReason?.includes("pending"));
});

test("rule: hero refused when no ranked xsr_v6_* row exists", () => {
  const j: J = raw("leaderboard_ranked13");
  j.entries = j.entries.filter((e: J) => e.category !== "xsr");
  j.n_entries = j.entries.length;
  j.n_ranked = j.entries.filter((e: J) => e.rank_status === "ranked").length;
  const lb = parseLeaderboard(j);
  assert.equal(rule(() => buildFigures(lb)), "no-xsr-v6");
  assert.equal(rule(() => heroFigure({ rows: selectFigureRows(lb).ranked, theme: THEMES.light, synthetic: true })), "no-xsr-v6");
});

test("rule: a pending xsr_v6 row does not satisfy the hero requirement", () => {
  const j: J = raw("leaderboard_ranked13");
  for (const e of j.entries) {
    if (e.category !== "xsr") continue;
    e.rank_status = "pending_rescore";
    e.provenance.scoring_mode = "v5_migrated_pending_wav_rescore";
    e.v6_super_loss.composite_score = null;
    e.v6_super_loss.composite_ci95 = null;
    e.v6_super_loss.heldout_composite_score = null;
    e.v6_super_loss.heldout_ci95 = null;
    e.v6_super_loss.term_breakdown = null;
  }
  j.n_ranked = j.entries.filter((e: J) => e.rank_status === "ranked").length;
  j.n_pending_rescore = j.entries.length - j.n_ranked;
  const lb = parseLeaderboard(j);
  assert.equal(rule(() => requireHero(lb.rows)), "no-xsr-v6");
});

test("rule: xsr_v3/v4/v5 rows never reach a figure", () => {
  const lb = load("leaderboard_large40");
  const sel = selectFigureRows(lb);
  const legacy = lb.rows.filter(isLegacyXsr).map((r) => r.engineId).sort();
  assert.deepEqual(legacy, ["xsr_v3_0_0", "xsr_v4_0_0", "xsr_v5_0_0_int8"]);
  assert.deepEqual(sel.droppedLegacy.map((r) => r.engineId).sort(), legacy);
  assert.ok(sel.ranked.every((r) => !isLegacyXsr(r)));
  // direct attempt: every figure builder refuses a legacy row
  const v5 = lb.rows.find((r) => r.engineId === "xsr_v5_0_0_int8");
  assert.ok(v5 && v5.ranked);
  assert.equal(rule(() => assertFigureRows([v5], "test")), "legacy-xsr");
  for (const theme of [THEMES.light, THEMES.dark]) {
    assert.equal(rule(() => heroFigure({ rows: [...sel.ranked, v5], theme, synthetic: true })), "legacy-xsr");
  }
  for (const id of ["xsr_v3_x", "xsr_v4_0_0", "xsr_v5_0_0", "xsr_v7_0_0"]) {
    assert.equal(isLegacyXsr({ engineId: id, category: "xsr" }), true, id);
  }
  assert.equal(isLegacyXsr({ engineId: "xsr_v6_0_0_int8", category: "xsr" }), false);
  assert.equal(isLegacyXsr({ engineId: "kokoro_82m", category: "oss_cpu" }), false);
});

test("rule: an unranked row on a figure is refused", () => {
  const lb = load("leaderboard_large40");
  const p = lb.rows.find((r) => r.engineId === "chatterbox_pending");
  assert.ok(p);
  assert.equal(rule(() => assertFigureRows([p], "test")), "unranked");
});

test("energy: measured fields take precedence over the modelled value", () => {
  const lb = load("leaderboard_large40");
  const x = lb.rows.find((r) => r.engineId === "xsr_v6_0_0_int8");
  assert.equal(x?.energy?.kind, "measured");
  assert.equal(x?.energy?.jPerAudioS, 0.0412);
  const k = lb.rows.find((r) => r.engineId === "kokoro_82m");
  assert.equal(k?.energy?.kind, "modelled");
  assert.ok(Math.abs((k?.energy?.jPerAudioS ?? 0) - 10 / 4.67) < 0.01);
  // rtfx < 0.1: economics nulls the energy, so there is none to plot
  assert.equal(lb.rows.find((r) => r.engineId === "bark_small")?.energy, null);
});

test("energy: a value without energy_method is refused (unknown provenance)", () => {
  const j: J = raw("leaderboard_large40");
  const e = j.entries.find((x: J) => x.engine_id === "piper_vits");
  e.performance.energy_j_per_audio_s = 0.2;
  assert.equal(rule(() => parseLeaderboard(j)), "energy");
});

test("energy: a method that is not 'measured*' is treated as modelled", () => {
  const j: J = raw("leaderboard_large40");
  const e = j.entries.find((x: J) => x.engine_id === "piper_vits");
  e.economics.energy_j_per_audio_s = 0.2;
  e.economics.energy_method = "estimated_from_tdp";
  assert.equal(parseLeaderboard(j).rows.find((r) => r.engineId === "piper_vits")?.energy?.kind, "modelled");
});

test("duplicate engine ids and count mismatches are refused", () => {
  const j: J = raw("leaderboard_ranked13");
  j.entries.push(structuredClone(j.entries[0]));
  assert.equal(rule(() => parseLeaderboard(j)), "shape");
  const k: J = raw("leaderboard_ranked13");
  k.n_ranked = 99;
  assert.equal(rule(() => parseLeaderboard(k)), "shape");
});
