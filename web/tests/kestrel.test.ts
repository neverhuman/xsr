import assert from "node:assert/strict";
import { test } from "node:test";
import { buildKestrel } from "../src/figures/index.ts";
import { fmtSpeed, KESTREL_NAME, NEUTRAL_QUESTION, rankOf, releaseName } from "../src/figures/kestrel.ts";
import { FailClosedError, parseLeaderboard, selectFigureRows } from "../src/loader.ts";
import { raw } from "./helpers.ts";
import type { J } from "./helpers.ts";

const esc = (x: string): string => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** The starred fixture row is "XSR v6.0.0 (INT8, 1 core)", so the star reads "XSR v6.0.0 (ours)". */
const KN = esc("XSR v6.0.0");
/** A preview has no row, so it uses the release name. */
const PN = esc("XSR v6.1 Kestrel");

/** large40 with a mutation applied; counts kept consistent so the loader accepts it. */
function variant(mut: (j: J) => void) {
  const j = raw("leaderboard_large40");
  mut(j);
  j.n_entries = j.entries.length;
  j.n_ranked = j.entries.filter((e: J) => e.rank_status === "ranked").length;
  if ("n_pending_rescore" in j) j.n_pending_rescore = j.n_entries - j.n_ranked;
  return parseLeaderboard(j);
}
/** Only the release row xsr_v6_0_0_int8 (the track-A row removed). */
const oneRelease = (j: J): void => {
  j.entries = j.entries.filter((e: J) => e.engine_id !== "xsr_v6_0_0_tracka_int8");
};
const noV6 = (j: J): void => {
  j.entries = j.entries.filter((e: J) => !/^xsr_v6_/.test(e.engine_id));
};
const visible = (svg: string): string => svg.replace(/<title[^>]*>[^<]*<\/title>|<desc[^>]*>[^<]*<\/desc>/g, "");
const circles = (svg: string): number => (svg.match(/<circle /g) ?? []).length;
const stars = (svg: string): number => (svg.match(/<polygon points="[^"]*"[^>]*fill="#ff3d00"[^>]*stroke="#ffffff"/g) ?? []).length;

test("kestrel: one star, the callout states the computed rank, score and speed", () => {
  const lb = variant(oneRelease);
  const f = buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8", requireSelectionDecision: true });
  assert.equal(f.release?.engineId, "xsr_v6_0_0_int8");
  assert.equal(stars(f.svg), 1);
  const s = visible(f.svg);
  const r = f.release as NonNullable<typeof f.release>;
  assert.match(s, new RegExp(`${KN} \\(ours\\)`));
  assert.match(s, new RegExp(`rank ${f.rank} of ${f.rankOf} · Super-Loss ${(r.composite as number).toFixed(3)} · ${fmtSpeed(r.rtfx as number)}× real time`));
  // rank counts systems only: humans and earlier XSR releases are not in the field
  const sel = selectFigureRows(lb);
  const field = sel.ranked.filter((x) => x.category !== "real_human");
  assert.equal(f.rankOf, field.length);
  assert.equal(f.rank, 1 + field.filter((x) => x !== r && (x.composite as number) < (r.composite as number)).length);
});

test("kestrel: only systems timed on the axis machine are dots; GPU, other-machine and unmeasured rows are not drawn", () => {
  const lb = variant(oneRelease);
  const f = buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8" });
  const sel = selectFigureRows(lb);
  const onAxis = sel.ranked.filter((r) => r.category !== "real_human" && r.category !== "xsr" && r.hardware === "cpu_1core" && r.rtfx !== null && (r.composite as number) <= 0.8 + 1e-9);
  assert.ok(circles(f.svg) <= onAxis.length && circles(f.svg) >= onAxis.length - 2, `dots ${circles(f.svg)} vs axis rows ${onAxis.length}`);
  for (const r of sel.ranked.filter((x) => x.hardware === "gpu_cuda" || x.hardware === "gpu_metal")) assert.ok(!visible(f.svg).includes(r.displayName), r.engineId);
  assert.ok(!/xsr_v5|XSR v5|XSR v4|XSR v3/.test(f.svg), "earlier XSR releases never appear (RT-7)");
});

test("kestrel: at most four competitors are named", () => {
  const lb = variant(oneRelease);
  const f = buildKestrel(lb, "dark", { selectedEngineId: "xsr_v6_0_0_int8" });
  const sel = selectFigureRows(lb);
  const named = sel.ranked.filter((r) => r.category !== "xsr" && r.category !== "real_human" && visible(f.svg).includes(`>${r.displayName.slice(0, 12)}`));
  assert.ok(named.length <= 4, `named ${named.map((r) => r.engineId).join(", ")}`);
});

test("kestrel: the title claims nothing without the certified selection when one is required (RT-60 m2)", () => {
  const lb = variant(oneRelease);
  const f = buildKestrel(lb, "light", { requireSelectionDecision: true });
  assert.equal(f.titleKind, "neutral");
  assert.match(f.svg, new RegExp(`>${NEUTRAL_QUESTION.replace("?", "\\?")}<`));
});

test("kestrel: with the certified selection the title is the computed claim, never a hard-coded one", () => {
  const lb = variant(oneRelease);
  const f = buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8", requireSelectionDecision: true });
  assert.notEqual(f.titleKind, "neutral");
  if (f.titleKind === "fastest") assert.match(f.svg, new RegExp(`${KN}: the fastest of the \\d+ systems timed on one CPU core`));
  if (f.titleKind === "superloss") assert.match(f.svg, new RegExp(KN));
});

test("kestrel: the speed title needs a clear margin; a slower release gets no speed claim", () => {
  const lb = variant((j) => {
    oneRelease(j);
    const x = j.entries.find((e: J) => e.engine_id === "xsr_v6_0_0_int8");
    x.performance.rtfx_med = 0.5;
    x.v6_super_loss.composite_score = 0.9;
    x.v6_super_loss.composite_ci95 = [0.85, 0.95];
  });
  const f = buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8", requireSelectionDecision: true });
  assert.equal(f.titleKind, "neutral");
});

test("kestrel: two xsr_v6 rows without a selection decision fail closed; an interim row is never starred", () => {
  const lb = variant(() => {});
  assert.throws(() => buildKestrel(lb, "light", {}), (e: unknown) => e instanceof FailClosedError && /selection/.test((e as Error).message));
  const f = buildKestrel(lb, "light", { interimIds: new Set(["xsr_v6_0_0_tracka_int8"]) });
  assert.equal(f.release?.engineId, "xsr_v6_0_0_int8");
  assert.throws(() => buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_tracka_int8", interimIds: new Set(["xsr_v6_0_0_tracka_int8"]) }), FailClosedError);
});

test("kestrel preview: no star, neutral title, a badge, and refused once a release row exists", () => {
  const lb = variant(noV6);
  const f = buildKestrel(lb, "light", { preview: true });
  assert.equal(f.release, null);
  assert.equal(stars(f.svg), 0);
  assert.equal(f.titleKind, "neutral");
  assert.match(visible(f.svg), new RegExp(`PREVIEW · ${PN} not yet scored`));
  assert.match(visible(f.svg), new RegExp(`${PN}: being scored now`));
  assert.ok(!/rank \d+ of/.test(visible(f.svg)));
  assert.throws(() => buildKestrel(variant(oneRelease), "light", { preview: true }), FailClosedError);
});

test("kestrel paper variant: no title, caption or badge text in the figure; byte-stable", () => {
  const lb = variant(oneRelease);
  const a = buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8" }, true);
  const s = visible(a.svg);
  for (const forbidden of [/How close/, /fastest of the/, /PREVIEW/, /Each grey dot/, /Earlier XSR releases/]) assert.ok(!forbidden.test(s), String(forbidden));
  assert.match(s, new RegExp(`${KN} \\(ours\\)`));
  assert.equal(buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8" }, true).svg, a.svg);
});

test("rankOf excludes humans and interim checkpoints", () => {
  const lb = variant(() => {});
  const sel = selectFigureRows(lb);
  const rel = sel.ranked.find((r) => r.engineId === "xsr_v6_0_0_int8") ?? null;
  const a = rankOf(sel.ranked, rel, new Set(["xsr_v6_0_0_tracka_int8"]));
  const field = sel.ranked.filter((r) => r.category !== "real_human" && r.engineId !== "xsr_v6_0_0_tracka_int8");
  assert.equal(a.of, field.length);
});

test("fmtSpeed prints exactly what the README table prints (27.2, 12.5, 9.52, 0.009, 68)", () => {
  assert.deepEqual([27.16, 12.488, 9.524, 0.009, 68.03, 1.5, 226.42].map(fmtSpeed), ["27.2", "12.5", "9.52", "0.009", "68", "1.5", "226"]);
});

test("kestrel: the star is labelled with the starred row's own name, never a hard-coded one", () => {
  assert.equal(KESTREL_NAME, "XSR v6.1 Kestrel");
  const lb = variant((j: J) => {
    oneRelease(j);
    const e = j.entries.find((x: J) => x.engine_id === "xsr_v6_0_0_int8");
    e.display_name = "XSR v6.2 Merlin (Pure-Rust INT8, 48 kHz)";
  });
  const f = buildKestrel(lb, "light", { selectedEngineId: "xsr_v6_0_0_int8", requireSelectionDecision: true });
  assert.equal(releaseName(f.release), "XSR v6.2 Merlin");
  assert.match(visible(f.svg), /XSR v6\.2 Merlin \(ours\)/);
  assert.ok(!visible(f.svg).includes("XSR v6.1 Kestrel"), "no other release name on the figure");
  assert.equal(releaseName(null), "XSR v6.1 Kestrel");
});
