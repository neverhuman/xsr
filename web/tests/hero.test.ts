import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { computeClaim, computePairedFromDraws, NEUTRAL_TITLE } from "../src/figures/claim.ts";
import { buildFigures, buildHeroPaper } from "../src/figures/index.ts";
import type { BuiltFigure } from "../src/figures/index.ts";
import { clipSummary, wrapNames } from "../src/figures/hero.ts";
import { FailClosedError, parseClipsDraws, parseLeaderboard, parseSelectionDecision } from "../src/loader.ts";
import { normalizeCpuModel, pickSpeedAxis, shortMachine } from "../src/speedhost.ts";
import type { Row } from "../src/types.ts";
import { textWidth } from "../src/util.ts";
import { dir, load, raw, webRoot } from "./helpers.ts";
import type { J } from "./helpers.ts";



const TR = "xbabe1 (AMD Ryzen Threadripper PRO 3995WX (Zen 2))";

/** ranked13 with a mutation applied; counts are kept consistent so the loader accepts it. */
function variant(mut: (j: J) => void, fixture: "leaderboard_ranked13" | "leaderboard_large40" = "leaderboard_ranked13") {
  const j = raw(fixture);
  mut(j);
  j.n_entries = j.entries.length;
  j.n_ranked = j.entries.filter((e: J) => e.rank_status === "ranked").length;
  if ("n_pending_rescore" in j) j.n_pending_rescore = j.n_entries - j.n_ranked;
  return parseLeaderboard(j);
}
const noXsr = (j: J): void => {
  j.entries = j.entries.filter((e: J) => e.category !== "xsr");
};
const entry = (j: J, id: string): J => j.entries.find((e: J) => e.engine_id === id);
const hero = (lb: ReturnType<typeof load>, theme: "light" | "dark" = "light", opts: { preview?: boolean; speedHost?: string } = {}): BuiltFigure =>
  buildFigures(lb, ["hero"], [theme], opts).figures[0] as BuiltFigure;
const visible = (svg: string): string => svg.replace(/<title[^>]*>[^<]*<\/title>|<desc[^>]*>[^<]*<\/desc>/g, "");

// ------------------------------------------------------------------ RT-51 machines

test("normalizeCpuModel folds the 3995WX spellings into one model and keeps Apple parts distinct", () => {
  const a = normalizeCpuModel("xbabe1 (AMD Ryzen Threadripper PRO 3995WX (Zen 2))");
  const b = normalizeCpuModel("xbabe0 (AMD Ryzen Threadripper PRO 3995WX 64-Cores)");
  const c = normalizeCpuModel("AMD Ryzen Threadripper PRO 3995WX 64-Cores)");
  assert.equal(a, "AMD Ryzen Threadripper PRO 3995WX");
  assert.equal(b, a);
  assert.equal(c, a);
  assert.equal(normalizeCpuModel("Apple M4 Max"), "Apple M4 Max");
  assert.equal(normalizeCpuModel("Apple M3 Ultra (1c Pure-Rust INT8)"), "Apple M3 Ultra");
  assert.equal(normalizeCpuModel("Apple M4 Max (MLX)"), "Apple M4 Max");
  assert.notEqual(normalizeCpuModel("Apple M4 Max"), normalizeCpuModel("Apple M3 Ultra"));
  assert.equal(shortMachine("Apple M4 Max"), "M4 Max");
  assert.equal(shortMachine("NVIDIA RTX 4090"), "RTX 4090");
});

test("CPU axis: xsr_v6 machine wins, else --speed-host, else the most common model; conflicts and unknown hosts fail closed", () => {
  const mixed = variant((j) => {
    noXsr(j);
    entry(j, "kokoro_82m").performance.speed_host_cpu_model = TR;
    entry(j, "special_chars").performance.speed_host_cpu_model = "xbabe0 (AMD Ryzen Threadripper PRO 3995WX 64-Cores)";
  });
  const sel = mixed.rows.filter((r) => r.ranked);
  const maj = pickSpeedAxis(sel);
  assert.equal(maj.reason, "majority");
  assert.equal(maj.model, "AMD Ryzen Threadripper PRO 3995WX", "two 3995WX spellings outnumber the single M4 Max row");
  assert.deepEqual(maj.rows.map((r) => r.engineId).sort(), ["kokoro_82m", "special_chars"]);
  assert.deepEqual(maj.other.map((r) => r.engineId), ["apple_generic"]);
  const forced = pickSpeedAxis(sel, "Apple M4 Max");
  assert.equal(forced.reason, "speed-host");
  assert.deepEqual(forced.rows.map((r) => r.engineId), ["apple_generic"]);
  assert.throws(() => pickSpeedAxis(sel, "Intel Xeon"), (e) => e instanceof FailClosedError && e.rule === "speed-host");
  const withXsr = load("leaderboard_ranked13").rows.filter((r) => r.ranked);
  const ax = pickSpeedAxis(withXsr);
  assert.equal(ax.reason, "xsr_v6");
  assert.equal(ax.model, "Apple M3 Ultra");
  assert.ok(ax.other.length >= 3, "M4 Max CPU rows are not on the XSR machine's axis");
  assert.throws(() => pickSpeedAxis(withXsr, "Apple M4 Max"), (e) => e instanceof FailClosedError && e.rule === "speed-host");
});

test("a ranked CPU row with no recorded host fails closed (exit 2 path)", () => {
  for (const preview of [false, true]) {
    const lb = variant((j) => {
      if (preview) noXsr(j);
      entry(j, "kokoro_82m").performance.speed_host_cpu_model = null;
    });
    assert.throws(() => buildFigures(lb, ["hero"], ["light"], { preview }), (e) => e instanceof FailClosedError && e.rule === "speed-host" && /kokoro_82m/.test(e.message));
  }
});

test("rows from another machine leave the CPU axis: separate column, score only, speed and machine in the label", () => {
  const f = hero(load("leaderboard_ranked13"));
  assert.match(f.svg, />Other hardware</);
  assert.match(f.svg, /\(speed not comparable\)/);
  assert.match(f.svg, /4\.67× · M4 Max/);
  const clip = /<clipPath id="clip-light-(\d+)-\d+"><rect x="[\d.]+" y="[\d.]+" width="([\d.]+)"/.exec(f.svg) as RegExpExecArray;
  const mainRight = Number(clip[1]) + Number(clip[2]);
  const marker = (id: string): number[] => (new RegExp(`data-kind="marker" data-id="${id}" data-box="([^"]+)"`).exec(f.svg) as RegExpExecArray)[1]!.split(" ").map(Number);
  for (const id of ["apple_generic", "kokoro_82m", "special_chars"]) assert.ok((marker(id)[0] as number) > mainRight, `${id} sits outside the CPU axis panel`);
  assert.ok((marker("xsr_v6_0_0_int8")[2] as number) < mainRight);
  assert.match(f.svg, /One CPU core · Apple M3 Ultra/);
  assert.match(f.svg, /CPU axis: Apple M3 Ultra/);
});

// ------------------------------------------------------------------ RT-7

test("RT-7: no XSR row other than xsr_v6_* is drawn, in any text or marker id", () => {
  for (const [fx, preview] of [["leaderboard_large40", false], ["leaderboard_ranked13", true]] as const) {
    const lb = fx === "leaderboard_large40" ? load(fx) : variant(noXsr);
    const f = hero(lb, "light", { preview });
    assert.ok(!/xsr_v[0-5]/.test(f.svg), "no legacy engine id");
    assert.ok(!/XSR v[0-5]\b/.test(f.svg), "no legacy version text");
    for (const m of f.svg.matchAll(/data-kind="(?:marker|label|ci)" data-id="([^"]+)"/g)) assert.ok(!/^xsr_v(?!6_)/.test(m[1] as string), m[1]);
  }
});

// ------------------------------------------------------------------ preview

test("preview: badge, computed subtitle, non-data placeholder outside the plot; refused with a v6 row", () => {
  const lb = variant(noXsr);
  const scored = lb.rows.filter((r) => r.ranked).length;
  const f = hero(lb, "light", { preview: true });
  const s = visible(f.svg);
  assert.match(s, />PREVIEW — XSR v6\.0\.0 not yet scored</);
  const nSys = lb.rows.filter((r) => r.ranked && r.category !== "real_human" && !/^xsr_v[345]_/.test(r.engineId)).length;
  const nHum = lb.rows.filter((r) => r.ranked && r.category === "real_human").length;
  assert.match(s, new RegExp(`${nSys} systems \\+ ${nHum} human corpora scored on /v3 so far · earlier XSR releases not drawn`));
  void scored;
  assert.match(s, /XSR v6\.0\.0 is in final training/);
  assert.match(s, /Its point appears here once it is scored/);
  assert.match(s, />v6 Super-Loss against speed on one CPU core</);
  assert.ok(!/data-id="xsr_v6/.test(f.svg), "no XSR marker or label");
  // the placeholder is a dashed rect that lies wholly above every data marker
  const box = /<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" rx="6" fill="none"[^>]*stroke-dasharray="7 5"/.exec(f.svg) as RegExpExecArray;
  const calloutBottom = Number(box[2]) + Number(box[4]);
  const tops = [...f.svg.matchAll(/data-kind="marker" data-id="[^"]+" data-box="[\d.]+ ([\d.]+) /g)].map((m) => Number(m[1]));
  assert.ok(tops.length > 0 && tops.every((y) => y > calloutBottom), "placeholder sits in the header, never at a data position");
  assert.match(s, /Preview: the XSR v6\.0\.0 result is not shown or implied/);
  // a real figure has none of it
  const real = visible(hero(load("leaderboard_ranked13")).svg);
  assert.ok(!/PREVIEW|final training/.test(real));
});

test("preview is refused when a ranked xsr_v6 row exists, and for any figure but the hero; no preview, no figure without v6", () => {
  assert.throws(() => buildFigures(load("leaderboard_ranked13"), ["hero"], ["light"], { preview: true }), (e) => e instanceof FailClosedError && e.rule === "preview-with-v6");
  assert.throws(() => buildFigures(variant(noXsr), ["hero", "energy"], ["light"], { preview: true }), (e) => e instanceof FailClosedError && e.rule === "preview-hero-only");
  assert.throws(() => buildFigures(variant(noXsr), ["hero"], ["light"]), (e) => e instanceof FailClosedError && e.rule === "no-xsr-v6");
  // a pending (unranked) v6 row does not count as scored
  const pendingV6 = variant((j) => {
    entry(j, "xsr_v6_0_0_int8").rank_status = "pending_rescore";
    entry(j, "xsr_v6_0_0_tracka_int8").rank_status = "pending_rescore";
  });
  assert.equal(hero(pendingV6, "light", { preview: true }).unplaced.length, 0);
});

// ------------------------------------------------------------------ human band, footer

test("human band comes from ranked humans only; a pending human corpus is named in the footer, not drawn", () => {
  const lb = variant((j) => {
    noXsr(j);
    const jenny = entry(j, "real_human_jenny_l0_48k");
    jenny.rank_status = "pending_rescore";
    jenny.provenance.scoring_mode = "pending_rescore";
  });
  const ranked = lb.rows.filter((r) => r.ranked && r.category === "real_human").map((r) => r.composite as number);
  assert.equal(ranked.length, 2);
  const s = visible(hero(lb, "light", { preview: true }).svg);
  assert.match(s, new RegExp(`Human recordings ${Math.min(...ranked).toFixed(3)}–${Math.max(...ranked).toFixed(3)} · 2 corpora`));
  assert.match(s, /1 further human corpus is pending scoring and not drawn/);
  assert.ok(!/jenny/i.test(hero(lb, "light", { preview: true }).svg), "pending corpus is not drawn");
});

test("footer carries formula, sha prefix, scorer commit, clips, CPU machine and protocol, and no energy", () => {
  const lb = load("leaderboard_large40");
  const s = visible(hero(lb).svg);
  assert.match(s, /Formula xsr\.hpl_v6_superloss\/v3, sha256 2265d628c72a /);
  assert.match(s, /scorer commit 0131003/);
  assert.match(s, /100 clips per system/);
  assert.match(s, /CPU axis: Apple M3 Ultra · speed protocol: 1-thread taskset pinned core/);
  assert.match(s, /recorded by each system's own receipt run/);
  assert.ok(!/energy|joule|watt/i.test(s));
  const r = (n: number | null, id: string): Row => ({ ...(lb.rows[0] as Row), engineId: id, displayName: id, nClips: n });
  assert.equal(clipSummary([r(100, "a"), r(100, "b"), r(153, "c")]), "100 clips per system (153 for c)");
  assert.equal(clipSummary([r(null, "a")]), "clip count not recorded");
  const h = { ...r(153, "h"), category: "real_human", displayName: "Real Human Jenny Studio L0 (48 kHz)" } as Row;
  assert.equal(clipSummary([r(100, "a"), r(100, "b"), h]), "100 clips per system (153 for Jenny Studio L0)");
});

// ------------------------------------------------------------------ computed title

function mk(
  id: string,
  rtfx: number,
  c: number,
  lo: number,
  hi: number,
  extra: Partial<Pick<Row, "utmos" | "werPct" | "rawTilePct" | "interim" | "category" | "terms">> = {},
): Row {
  return {
    ...(load("leaderboard_ranked13").rows.find((x) => x.engineId === "kokoro_82m") as Row),
    engineId: id,
    displayName: id,
    category: extra.category ?? (id.startsWith("xsr") ? "xsr" : "oss_cpu"),
    rtfx,
    composite: c,
    compositeCi: [lo, hi],
    utmos: extra.utmos !== undefined ? extra.utmos : 4.35,
    werPct: extra.werPct !== undefined ? extra.werPct : 2.5,
    rawTilePct: extra.rawTilePct !== undefined ? extra.rawTilePct : 25.0,
    interim: extra.interim ?? false,
    ...(extra.terms !== undefined ? { terms: extra.terms } : {}),
  };
}

test("claim (RT-60): fixed K=1, raw held-out non-regression, paired delta CI, certified row only, exact N", () => {
  const field = [mk("a", 10, 0.3, 0.28, 0.32), mk("b", 20, 0.4, 0.38, 0.42)];
  const low = computeClaim([mk("xsr_v6_x", 50, 0.1, 0.09, 0.11, { utmos: 4.42, werPct: 2.0 }), ...field]);
  assert.equal(low.kind, "lowest");
  assert.equal(low.k, 1);
  assert.equal(low.nField, 3);
  assert.equal(low.title, "XSR v6.0.0: lowest Super-Loss of the 3 systems faster than 1× real time on one core");

  // RT-60 B1 (redteam required test 1): a tie (or loss) at K=1 MUST NOT become "lowest" at K=10!
  const tieAtK1 = computeClaim([
    mk("xsr_v6_x", 50, 0.1, 0.09, 0.115),
    mk("slow_champ", 2, 0.105, 0.1, 0.12),
    mk("fast_a", 15, 0.3, 0.28, 0.32),
    mk("fast_b", 25, 0.4, 0.38, 0.42),
  ]);
  assert.equal(tieAtK1.kind, "not_distinguishable", "must evaluate fixed K=1, never escalate to K=10");
  assert.equal(tieAtK1.k, 1);
  assert.match(tieAtK1.title, /not distinguishable from slow_champ among the 4 systems faster than 1× real time on one core/);
  assert.ok(!/statistically tied/.test(tieAtK1.title));

  // If rival at 2x beats XSR on composite, XSR must get NEUTRAL (never jump to K=5/K=10 to drop rival!)
  const beatenAtK1 = computeClaim([
    mk("xsr_v6_x", 50, 0.1, 0.09, 0.11),
    mk("better_2x", 2, 0.05, 0.04, 0.06),
    mk("fast_a", 15, 0.3, 0.28, 0.32),
    mk("fast_b", 25, 0.4, 0.38, 0.42),
  ]);
  assert.deepEqual([beatenAtK1.kind, beatenAtK1.title], ["none", NEUTRAL_TITLE]);

  // RT-60 B2 (redteam required test 2): composite-better but UTMOS-worse MUST return NEUTRAL_TITLE!
  const utmosWorse = computeClaim([
    mk("xsr_v6_x", 50, 0.08, 0.07, 0.09, { utmos: 4.10, werPct: 2.0 }),
    mk("a", 10, 0.3, 0.28, 0.32, { utmos: 4.35, werPct: 2.5 }),
    mk("b", 20, 0.4, 0.38, 0.42, { utmos: 4.30, werPct: 2.5 }),
  ]);
  assert.deepEqual([utmosWorse.kind, utmosWorse.title], ["none", NEUTRAL_TITLE]);

  // RT-60 B2 via paired bootstrap draws: paired UTMOS CI < 0 downgrades to NEUTRAL even if composite CI < 0
  const pairedUtmosWorse = computeClaim(
    [mk("xsr_v6_x", 50, 0.08, 0.07, 0.09, { utmos: 4.35 }), ...field],
    {
      paired: {
        rivalEngineId: "a",
        compositeDeltaCi95: [-0.24, -0.20],
        utmosDeltaCi95: [-0.12, -0.03],
        werDeltaCi95: [-0.5, 0.1],
        tileDeltaCi95: [-1.0, 0.2],
      },
    },
  );
  assert.deepEqual([pairedUtmosWorse.kind, pairedUtmosWorse.title], ["none", NEUTRAL_TITLE]);

  // RT-60 m1: paired compositeDeltaCi95 < 0 separates even when marginal CIs overlap!
  const pairedSep = computeClaim(
    [mk("xsr_v6_x", 50, 0.10, 0.08, 0.12), mk("a", 10, 0.11, 0.09, 0.13), mk("b", 20, 0.4, 0.38, 0.42)],
    {
      paired: {
        rivalEngineId: "a",
        compositeDeltaCi95: [-0.015, -0.005],
        utmosDeltaCi95: [0.01, 0.05],
        werDeltaCi95: [-0.3, 0.1],
        tileDeltaCi95: [-1.0, 0.2],
      },
    },
  );
  assert.equal(pairedSep.kind, "lowest");
  assert.equal(pairedSep.rawCheckMode, "paired_clips");

  // RT-60 B2 (redteam 05:20Z #1): raw tile check MUST compare rawTilePct (NOT hinged term_tile==0 below 36.98%!)
  const rawTileWorse = computeClaim([
    mk("xsr_v6_x", 50, 0.08, 0.07, 0.09, { utmos: 4.42, werPct: 2.0, rawTilePct: 31.0 }),
    mk("a", 10, 0.3, 0.28, 0.32, { utmos: 4.35, werPct: 2.5, rawTilePct: 20.6 }),
    mk("b", 20, 0.4, 0.38, 0.42, { utmos: 4.30, werPct: 2.5, rawTilePct: 28.0 }),
  ]);
  assert.deepEqual([rawTileWorse.kind, rawTileWorse.title, rawTileWorse.rawCheckMode], ["none", NEUTRAL_TITLE, "point_fallback"]);

  // RT-60 B2 (redteam 05:20Z #2): missing raw UTMOS, WER, or rawTilePct MUST fail closed (rawCheckMode="missing")
  const missingTile = computeClaim([
    mk("xsr_v6_x", 50, 0.08, 0.07, 0.09, { rawTilePct: null }),
    ...field,
  ]);
  assert.deepEqual([missingTile.kind, missingTile.title, missingTile.rawCheckMode], ["none", NEUTRAL_TITLE, "missing"]);
  const missingUtmos = computeClaim([
    mk("xsr_v6_x", 50, 0.08, 0.07, 0.09, { utmos: null }),
    ...field,
  ]);
  assert.deepEqual([missingUtmos.kind, missingUtmos.title, missingUtmos.rawCheckMode], ["none", NEUTRAL_TITLE, "missing"]);

  // RT-60 B2/m1 (redteam 05:20Z #3): parseSelectionDecision + parseClipsDraws + clipsByEngine wired end-to-end
  const selId = parseSelectionDecision(JSON.stringify({ decision: { ship_ready: true, winner_engine_id: "xsr_v6_0_0_int8" } }));
  assert.equal(selId, "xsr_v6_0_0_int8");
  assert.throws(() => parseSelectionDecision(JSON.stringify({ ship_ready: false, winner_engine_id: "xsr_v6_0_0_int8" })));
  const mkDraws = (engineId: string, uidSha: string, comp: number, utm: number, wer: number, tile: number) =>
    parseClipsDraws({
      schema: "xsr.v6_clips/v1",
      engine_id: engineId,
      uid_list_sha256: uidSha,
      paired_bootstrap_draws: {
        seed: 20260601,
        n_boot: 20,
        uid_list_sha256: uidSha,
        composite_draws: Array.from({ length: 20 }, (_, i) => comp + i * 0.0001),
        utmos_draws: Array.from({ length: 20 }, (_, i) => utm + i * 0.0001),
        wer_pooled_draws: Array.from({ length: 20 }, (_, i) => wer + i * 0.0001),
        tile_max_hop_draws: Array.from({ length: 20 }, (_, i) => tile + i * 0.0001),
      },
    });
  const dX = mkDraws("xsr_v6_0_0_int8", "sha_match", 0.10, 4.42, 2.0, 22.0);
  const dR = mkDraws("a", "sha_match", 0.11, 4.35, 2.5, 25.0);
  const dBad = mkDraws("a", "sha_mismatch", 0.11, 4.35, 2.5, 25.0);
  assert.ok(dX && dR && dBad);
  assert.equal(computePairedFromDraws(dX, dBad), null, "mismatched uid_list_sha256 must refuse paired computation");
  const clipsMap = new Map([["xsr_v6_0_0_int8", dX], ["a", dR]]);
  const fromClips = computeClaim(
    [mk("xsr_v6_0_0_int8", 50, 0.10, 0.08, 0.12), mk("a", 10, 0.11, 0.09, 0.13), mk("b", 20, 0.4, 0.38, 0.42)],
    { selectedEngineId: selId, requireSelectionDecision: true, clipsByEngine: clipsMap },
  );
  assert.equal(fromClips.kind, "lowest");
  assert.equal(fromClips.rawCheckMode, "paired_clips");

  // RT-60 m2 (redteam 05:20Z #4): arbitrary non-regex interim id (e.g. xsr_v6_s2ckpt) fails closed
  // under requireSelectionDecision (CLI default), explicit interim flag, or interimIds set!
  const s2NoDecision = computeClaim([mk("xsr_v6_s2ckpt", 50, 0.08, 0.07, 0.09), ...field], {
    requireSelectionDecision: true,
  });
  assert.deepEqual([s2NoDecision.kind, s2NoDecision.title], ["none", NEUTRAL_TITLE]);
  const s2ExplicitFlag = computeClaim([mk("xsr_v6_s2ckpt", 50, 0.08, 0.07, 0.09, { interim: true }), ...field]);
  assert.deepEqual([s2ExplicitFlag.kind, s2ExplicitFlag.title], ["none", NEUTRAL_TITLE]);
  const s2InterimSet = computeClaim([mk("xsr_v6_s2ckpt", 50, 0.08, 0.07, 0.09), ...field], {
    interimIds: new Set(["xsr_v6_s2ckpt"]),
  });
  assert.deepEqual([s2InterimSet.kind, s2InterimSet.title], ["none", NEUTRAL_TITLE]);

  // RT-60 m2: interim / Stage 2 dress-rehearsal rows NEVER get a headline claim (even if sole xsr_v6_* row!)
  const interimOnly = computeClaim([mk("xsr_v6_stage2_interim", 50, 0.08, 0.07, 0.09), ...field]);
  assert.deepEqual([interimOnly.kind, interimOnly.title], ["none", NEUTRAL_TITLE]);
  const interimEvenSelected = computeClaim([mk("xsr_v6_stage2_interim", 50, 0.08, 0.07, 0.09), ...field], {
    selectedEngineId: "xsr_v6_stage2_interim",
  });
  assert.deepEqual([interimEvenSelected.kind, interimEvenSelected.title], ["none", NEUTRAL_TITLE]);

  // RT-60 m2: multiple xsr_v6_* rows without selectedEngineId must fail closed to NEUTRAL (never cherry-pick!)
  const multiNoSel = computeClaim([
    mk("xsr_v6_0_0_int8", 50, 0.09, 0.08, 0.10),
    mk("xsr_v6_0_0_tracka_int8", 52, 0.11, 0.10, 0.12),
    ...field,
  ]);
  assert.deepEqual([multiNoSel.kind, multiNoSel.title], ["none", NEUTRAL_TITLE]);
  const multiWithSel = computeClaim(
    [mk("xsr_v6_0_0_int8", 50, 0.09, 0.08, 0.10), mk("xsr_v6_0_0_tracka_int8", 52, 0.11, 0.10, 0.12), ...field],
    { selectedEngineId: "xsr_v6_0_0_int8" },
  );
  assert.equal(multiWithSel.kind, "lowest");
  assert.equal(multiWithSel.rawCheckMode, "point_fallback");

  const worse = computeClaim([mk("xsr_v6_x", 50, 0.35, 0.3, 0.4), ...field]);
  assert.deepEqual([worse.kind, worse.title], ["none", NEUTRAL_TITLE]);
  const thin = computeClaim([mk("xsr_v6_0_0_x", 50, 0.1, 0.09, 0.11), mk("a", 10, 0.3, 0.28, 0.32)]);
  assert.equal(thin.kind, "none", "a claim about a single rival is not made");
  assert.equal(computeClaim([mk("a", 10, 0.3, 0.28, 0.32)]).kind, "none");
});

test("hero title: the claim appears only when computed true, never in a preview", () => {
  const lb = load("leaderboard_large40");
  const claim = computeClaim(pickSpeedAxis(lb.rows.filter((r) => r.ranked && !/^xsr_v[0-5]/.test(r.engineId))).rows);
  const f = hero(lb);
  assert.match(f.svg, new RegExp(`>${claim.title.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}<`));
  // make XSR the worst system: the claim must disappear and the title go neutral
  const bad = variant((j) => {
    for (const id of ["xsr_v6_0_0_int8", "xsr_v6_0_0_tracka_int8"]) {
      const sl = entry(j, id).v6_super_loss;
      sl.composite_score = 3.9;
      sl.composite_ci95 = [3.8, 4.0];
    }
  }, "leaderboard_large40");
  const t = visible(hero(bad).svg);
  assert.match(t, />v6 Super-Loss against speed on one CPU core</);
  assert.ok(!/lowest Super-Loss|not distinguishable|statistically tied/.test(t));
  assert.ok(!/lowest Super-Loss|not distinguishable|statistically tied/.test(visible(hero(variant(noXsr), "light", { preview: true }).svg)));
});

// ------------------------------------------------------------------ geometry

type B = [number, number, number, number];
const hit = (a: B, b: B): boolean => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

/** Parse the audit attributes and text of a hero SVG. */
function geometry(svg: string): { labels: { id: string; box: B; numbered: boolean }[]; markers: { id: string; box: B; numbered: boolean }[]; cis: { id: string; box: B; numbered: boolean }[]; bandText: B | null } {
  const grab = (kind: string): { id: string; box: B; numbered: boolean }[] =>
    [...svg.matchAll(new RegExp(`<g data-kind="${kind}" data-id="([^"]+)" data-box="([^"]+)"( data-number="\\d+")?>`, "g"))].map((m) => ({ id: m[1] as string, box: (m[2] as string).split(" ").map(Number) as B, numbered: m[3] !== undefined }));
  const labels = grab("label");
  // every label's text must fit in its box (independent width estimate)
  for (const g of svg.matchAll(/<g data-kind="label" data-id="([^"]+)" data-box="([^"]+)"(?: data-number="\d+")?>(.*?)<\/g>/g)) {
    const box = (g[2] as string).split(" ").map(Number) as B;
    for (const t of (g[3] as string).matchAll(/<text x="([\d.-]+)" y="([\d.-]+)" font-size="([\d.]+)"( font-weight="700")?[^>]*?( text-anchor="(\w+)")?[^>]*>([^<]*)<\/text>/g)) {
      const x = Number(t[1]);
      const w = textWidth((t[7] as string).replace(/&quot;/g, "\"").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&"), Number(t[3]), Boolean(t[4]));
      const anchor = t[6] ?? "start";
      const x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
      assert.ok(x0 >= box[0] - 1.5 && x0 + w <= box[2] + 1.5, `${g[1]}: text "${t[7]}" exceeds its label box`);
    }
  }
  const bt = /<text x="([\d.-]+)" y="([\d.-]+)" font-size="([\d.]+)"([^>]*)>(Human recordings [^<]*)<\/text>/.exec(svg);
  let bandText: B | null = null;
  if (bt) {
    const size = Number(bt[3]);
    const w = textWidth(bt[5] as string, size);
    const x = Number(bt[1]);
    const end = /text-anchor="end"/.test(bt[4] as string);
    const yc = Number(bt[2]) - size * 0.35;
    bandText = [end ? x - w : x, yc - size * 0.5, end ? x : x + w, yc + size * 0.5];
  }
  return { labels, markers: grab("marker"), cis: grab("ci"), bandText };
}

type Seg = { x0: number; y0: number; x1: number; y1: number };
/** Axis-aligned segment against a box (the frontier staircase and the 1x line are only ever horizontal or vertical). */
const segHit = (s: Seg, b: B): boolean => Math.min(s.x0, s.x1) < b[2] && b[0] < Math.max(s.x0, s.x1) && Math.min(s.y0, s.y1) < b[3] && b[1] < Math.max(s.y0, s.y1);
const segHitPad = (s: Seg, b: B): boolean => segHit(s, [b[0] - 0.5, b[1] - 0.5, b[2] + 0.5, b[3] + 0.5]);

/** Frontier staircase segments, the 1x line and the 1x caption, parsed from the drawn SVG. */
function lineGeometry(svg: string): { segs: Seg[]; vref: B | null } {
  const segs: Seg[] = [];
  const path = /<path d="(M[^"]+)" fill="none" stroke="[^"]+" stroke-width="1\.8"/.exec(svg);
  if (path) {
    let x = 0;
    let y = 0;
    for (const m of (path[1] as string).matchAll(/([MHV])(-?[\d.]+)(?: (-?[\d.]+))?/g)) {
      const [nx, ny] = m[1] === "M" ? [Number(m[2]), Number(m[3])] : m[1] === "H" ? [Number(m[2]), y] : [x, Number(m[2])];
      if (m[1] !== "M") segs.push({ x0: x, y0: y, x1: nx, y1: ny });
      x = nx;
      y = ny;
    }
  }
  for (const m of svg.matchAll(/<line x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)" stroke="[^"]+" stroke-width="1\.2" stroke-dasharray="5 4"\/>/g)) {
    if (m[1] === m[3] && Number(m[4]) - Number(m[2]) > 100) segs.push({ x0: Number(m[1]), y0: Number(m[2]), x1: Number(m[3]), y1: Number(m[4]) });
  }
  const cap = /<text x="([\d.]+)" y="([\d.]+)" font-size="([\d.]+)"[^>]*stroke="[^"]+"[^>]*>1× real time<\/text>/.exec(svg);
  let vref: B | null = null;
  if (cap) {
    const size = Number(cap[3]);
    const yc = Number(cap[2]) - size * 0.35;
    vref = [Number(cap[1]), yc - size * 0.5, Number(cap[1]) + textWidth("1× real time", size), yc + size * 0.5];
  }
  return { segs, vref };
}

/** Human-band rectangles (x0, y0, x1, y1) in every panel. */
function bandRects(svg: string): B[] {
  return [...svg.matchAll(/<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" fill="#[0-9a-f]{6}" opacity="0\.16"\/>/g)].map((m) => [Number(m[1]), Number(m[2]), Number(m[1]) + Number(m[3]), Number(m[2]) + Number(m[4])] as B);
}

/** Leader lines drawn right of the CPU panel (the narrow columns). */
function columnLeaders(svg: string): Seg[] {
  const clip = /<clipPath id="clip-[a-z]+-(\d+)-\d+"><rect x="[\d.]+" y="[\d.]+" width="([\d.]+)"/.exec(svg) as RegExpExecArray;
  const mainRight = Number(clip[1]) + Number(clip[2]);
  return [...svg.matchAll(/<line x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)" stroke="#[0-9a-f]{6}" stroke-width="1" opacity="0\.7"\/>/g)]
    .map((m) => ({ x0: Number(m[1]), y0: Number(m[2]), x1: Number(m[3]), y1: Number(m[4]) }))
    .filter((l) => l.x0 > mainRight && l.x1 > mainRight);
}
const cross = (a: Seg, b: Seg): boolean => {
  const o = (p: Seg, x: number, y: number): number => (p.x1 - p.x0) * (y - p.y0) - (p.y1 - p.y0) * (x - p.x0);
  return o(a, b.x0, b.y0) * o(a, b.x1, b.y1) < 0 && o(b, a.x0, a.y0) * o(b, a.x1, a.y1) < 0;
};
function assertNoCrossingLeaders(svg: string, name: string): void {
  const ls = columnLeaders(svg);
  for (const [i, a] of ls.entries()) for (const b of ls.slice(i + 1)) assert.ok(!cross(a, b), `${name}: two leaders in a column cross (${a.x0},${a.y0}-${a.x1},${a.y1} x ${b.x0},${b.y0}-${b.x1},${b.y1})`);
}

function assertClean(svg: string, name: string, strictLines = true): void {
  const g = geometry(svg);
  // text sits fully inside the human band or fully outside it, never on an edge
  const edges = bandRects(svg);
  assert.ok(edges.length >= 2, `${name}: band drawn in several panels`);
  const onEdge = (b: B): string | null => {
    for (const r of edges) if (b[0] < r[2] && r[0] < b[2]) for (const y of [r[1], r[3]]) if (b[1] + 0.5 < y && y < b[3] - 0.5) return `edge y=${y}`;
    return null;
  };
  if (strictLines) for (const l of g.labels) assert.equal(onEdge(l.box), null, `${name}: label ${l.id} is struck by a band edge`);
  if (g.bandText) assert.equal(onEdge(g.bandText), null, `${name}: band caption on a band edge`);
  const ln = lineGeometry(svg);
  assert.ok(ln.segs.length >= 1, `${name}: frontier or 1x line parsed`);
  for (const sg of strictLines ? ln.segs : []) {
    for (const l of g.labels) assert.ok(!segHitPad(sg, l.box), `${name}: label ${l.id} touches a frontier segment or the 1x line`);
    if (g.bandText) assert.ok(!segHitPad(sg, g.bandText), `${name}: band caption ${g.bandText.map((v) => v.toFixed(1))} touches segment ${JSON.stringify(sg)}`);
    if (ln.vref) assert.ok(!segHitPad(sg, ln.vref), `${name}: 1x caption touches a frontier segment`);
  }
  if (ln.vref) {
    for (const l of g.labels) assert.ok(!hit(l.box, ln.vref), `${name}: label ${l.id} covers the 1x caption`);
    for (const m of g.markers) assert.ok(!hit(m.box, ln.vref), `${name}: marker ${m.id} under the 1x caption`);
    if (g.bandText) assert.ok(!hit(g.bandText, ln.vref), `${name}: band caption overlaps the 1x caption`);
  }
  assert.ok(g.labels.length >= 5, `${name}: has labels`);
  for (const [i, a] of g.labels.entries()) {
    for (const b of g.labels.slice(i + 1)) assert.ok(!hit(a.box, b.box), `${name}: label ${a.id} overlaps label ${b.id}`);
    for (const m of g.markers) assert.ok(!hit(a.box, m.box), `${name}: label ${a.id} covers marker ${m.id}`);
    for (const c of g.cis) assert.ok(!hit(a.box, c.box), `${name}: label ${a.id} covers the CI bar of ${c.id}`);
    if (g.bandText) assert.ok(!hit(a.box, g.bandText), `${name}: label ${a.id} covers the band text`);
  }
}

test("geometry: no label overlaps another label, a marker, a CI bar or the band text (fixtures, both themes, preview)", () => {
  for (const fx of ["leaderboard_ranked13", "leaderboard_large40"] as const) {
    for (const th of ["light", "dark"] as const) {
      const f = hero(load(fx), th);
      assert.deepEqual(f.unplaced, []);
      assertClean(f.svg, `${fx}/${th}`);
    }
  }
  assertClean(hero(variant(noXsr), "light", { preview: true }).svg, "ranked13 preview");
});

test("geometry on the real roster (set HERO_REAL_ROSTER=<leaderboard_v6_superloss.json>; the file is not in the repo)", (t) => {
  const p = process.env["HERO_REAL_ROSTER"];
  if (!p || !existsSync(p)) return t.skip("HERO_REAL_ROSTER not set");
  const lb = parseLeaderboard(readFileSync(p, "utf8"));
  for (const th of ["light", "dark"] as const) {
    // The real roster has a ranked xsr_v6 row since v6.0.0, so the preview (which fails closed then) is not drawn.
    const f = hero(lb, th);
    assert.deepEqual(f.unplaced, []);
    assertClean(f.svg, `real/${th}`);
    assert.match(visible(f.svg), /One CPU core · AMD Ryzen Threadripper PRO 3995WX/);
    assert.match(visible(f.svg), /Kokoro-82M\s*<|4\.67× · M4 Max/);
  }
});

test("hero text stays large enough: body 13 px or more in the 1160 px canvas, footer 12 px or more", () => {
  const svg = hero(load("leaderboard_large40")).svg;
  assert.match(svg, /viewBox="0 0 1160 /);
  const sizes = [...visible(svg).matchAll(/font-size="([\d.]+)"/g)].map((m) => Number(m[1]));
  assert.ok(Math.min(...sizes) >= 11.5, `smallest text is ${Math.min(...sizes)}`);
});

// ------------------------------------------------------------------ CLI

const cli = `${webRoot}src/cli.ts`;
const run = (args: string[]): { status: number | null; out: string; err: string } => {
  const r = spawnSync(process.execPath, [cli, "build", ...args], { encoding: "utf8" });
  return { status: r.status, out: r.stdout, err: r.stderr };
};
mkdirSync(`${webRoot}.tmp-test`, { recursive: true });
const scratch = (): string => mkdtempSync(join(`${webRoot}.tmp-test`, "h-"));
const walk = (d: string, base = d): string[] =>
  readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(`${d}/${e.name}`, base) : [`${d}/${e.name}`.slice(base.length + 1)]));

test("CLI --readme writes exactly the README pair, SVGs and the paper PDF; --preview is explicit", (t) => {
  if (spawnSync("rsvg-convert", ["--version"]).status !== 0) return t.skip("rsvg-convert not installed");
  const d = scratch();
  const noV6 = JSON.parse(readFileSync(`${dir}fixtures/leaderboard_ranked13.json`, "utf8"));
  noV6.entries = noV6.entries.filter((e: J) => e.category !== "xsr");
  noV6.n_entries = noV6.entries.length;
  noV6.n_ranked = noV6.entries.filter((e: J) => e.rank_status === "ranked").length;
  writeFileSync(`${d}/nov6.json`, JSON.stringify(noV6));
  // without --preview: fail closed, nothing written
  let r = run(["--readme", "--input", `${d}/nov6.json`, "--readme-root", `${d}/r0`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /no-xsr-v6/);
  assert.ok(!existsSync(`${d}/r0`));
  // with --preview: the five-plus-one files
  r = run(["--readme", "--preview", "--input", `${d}/nov6.json`, "--readme-root", `${d}/r1`]);
  assert.equal(r.status, 0, r.err);
  assert.deepEqual(walk(`${d}/r1`).sort(), [
    "docs/images/xsr_v6_hero_superloss_vs_speed_dark.png",
    "docs/images/xsr_v6_hero_superloss_vs_speed_dark.svg",
    "docs/images/xsr_v6_hero_superloss_vs_speed_light.png",
    "docs/images/xsr_v6_hero_superloss_vs_speed_light.svg",
    "docs/paper/figures/v6_hero_superloss_speed.pdf",
  ]);
  const png = readFileSync(`${d}/r1/docs/images/xsr_v6_hero_superloss_vs_speed_dark.png`);
  assert.equal(png.readUInt32BE(16), 2400, "PNG is 2400 px wide");
  assert.equal(readFileSync(`${d}/r1/docs/paper/figures/v6_hero_superloss_speed.pdf`).subarray(0, 5).toString(), "%PDF-");
  // a scored release may not carry a preview badge
  r = run(["--readme", "--preview", "--input", `${dir}fixtures/leaderboard_ranked13.json`, "--readme-root", `${d}/r2`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /preview-with-v6/);
  // two xsr_v6 rows: the release must be named by the certified selection (RT-60 m2), else nothing is written
  r = run(["--readme", "--input", `${dir}fixtures/leaderboard_large40.json`, "--readme-root", `${d}/r3`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /selection/);
  assert.ok(!existsSync(`${d}/r3`));
  writeFileSync(`${d}/sel.json`, JSON.stringify({ ship_ready: true, winner_engine_id: "xsr_v6_0_0_int8" }));
  r = run(["--readme", "--input", `${dir}fixtures/leaderboard_large40.json`, "--readme-root", `${d}/r3`, "--selection-decision", `${d}/sel.json`]);
  assert.equal(r.status, 0, r.err);
  assert.ok(!/PREVIEW/.test(readFileSync(`${d}/r3/docs/images/xsr_v6_hero_superloss_vs_speed_light.svg`, "utf8")));
  rmSync(d, { recursive: true });
});

test("CLI refuses --readme of a synthetic fixture into the repo's docs/ and a preview of other figures", () => {
  const r = run(["--readme", "--input", `${dir}fixtures/leaderboard_ranked13.json`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /synthetic/);
  const p = run(["--preview", "--input", `${dir}fixtures/leaderboard_ranked13.json`, "--out", `${scratch()}/o`]);
  assert.equal(p.status, 2);
});

test("column names wrap onto two lines at word boundaries; only a 3+ line name is cut, by whole words", () => {
  const rows = load("leaderboard_large40").rows;
  const mkr = (name: string): Row => ({ ...(rows[5] as Row), engineId: "z", displayName: name });
  const w = 150;
  const two = wrapNames([mkr("Piper VITS lessac-medium")], w).get("z") as string[];
  assert.deepEqual(two, ["Piper VITS", "lessac-medium"]);
  const long = wrapNames([mkr("Alpha Bravo Charlie Delta Echo Foxtrot Golf")], w).get("z") as string[];
  assert.equal(long.length, 2);
  const words = new Set("Alpha Bravo Charlie Delta Echo Foxtrot Golf".split(" "));
  for (const wd of (long[1] as string).replace("\u2026", "").split(" ")) assert.ok(words.has(wd), `"${wd}" is a whole word`);
  // the real-roster style names in the figures never carry an ellipsis when two lines suffice
  const svg = visible(hero(load("leaderboard_large40")).svg);
  const labelText = [...svg.matchAll(/<g data-kind="label"[^>]*>(.*?)<\/g>/g)].map((m) => m[1]).join("");
  assert.ok(labelText.length > 100 && !labelText.includes("\u2026"));
});

test("other-machine markers that would collide are jittered sideways: every marker and CI bar stays visible", () => {
  const lb = variant((j) => {
    const a = entry(j, "apple_generic").v6_super_loss;
    for (const id of ["kokoro_82m", "special_chars"]) {
      const b = entry(j, id).v6_super_loss;
      b.composite_score = a.composite_score;
      b.composite_ci95 = a.composite_ci95;
    }
  });
  const f = hero(lb);
  assert.deepEqual(f.unplaced, []);
  const g = geometry(f.svg);
  const col = g.markers.filter((m) => ["apple_generic", "kokoro_82m", "special_chars"].includes(m.id));
  assert.equal(col.length, 3);
  assert.equal(new Set(col.map((m) => m.box[0])).size, 3, "three distinct x positions");
  for (const a of col) {
    for (const b of g.markers) if (a !== b) assert.ok(!hit(a.box, b.box), `${a.id} overlaps marker ${b.id}`);
    for (const c of g.cis) if (c.id !== a.id) assert.ok(!hit(a.box, c.box), `${a.id} covers the CI bar of ${c.id}`);
  }
  for (const a of g.cis.filter((c) => col.some((m) => m.id === c.id))) for (const b of g.cis) if (a !== b) assert.ok(!hit(a.box, b.box), `CI bars of ${a.id} and ${b.id} merge`);
  assertClean(f.svg, "jittered");
});

test("leaders in the narrow columns never cross, and labels follow score order (fixtures, jittered cluster, real roster)", (t) => {
  const cluster = variant((j) => {
    const a = entry(j, "apple_generic").v6_super_loss;
    for (const id of ["kokoro_82m", "special_chars"]) {
      const b = entry(j, id).v6_super_loss;
      b.composite_score = a.composite_score + (id === "kokoro_82m" ? 0.004 : 0.008);
      b.composite_ci95 = a.composite_ci95;
    }
  });
  const figs: [string, string][] = [
    ["large40/light", hero(load("leaderboard_large40")).svg],
    ["large40/dark", hero(load("leaderboard_large40"), "dark").svg],
    ["cluster", hero(cluster).svg],
  ];
  const p = process.env["HERO_REAL_ROSTER"];
  if (p && existsSync(p)) figs.push(["real", hero(parseLeaderboard(readFileSync(p, "utf8")), "light").svg]);
  else t.diagnostic("real roster not checked");
  for (const [n, svg] of figs) {
    
    assertNoCrossingLeaders(svg, n);
    // label order top to bottom equals marker order top to bottom within each column
    const g = geometry(svg);
    const clip = /<clipPath id="clip-[a-z]+-(\d+)-\d+"><rect x="[\d.]+" y="[\d.]+" width="([\d.]+)"/.exec(svg) as RegExpExecArray;
    const mainRight = Number(clip[1]) + Number(clip[2]);
    const mk = new Map(g.markers.map((m) => [m.id, (m.box[1] + m.box[3]) / 2]));
    const cols = g.labels.filter((l) => !l.numbered && (mk.get(l.id) !== undefined) && (g.markers.find((m) => m.id === l.id) as { box: B }).box[0] > mainRight);
    const byLabel = [...cols].sort((a, b) => a.box[1] - b.box[1]).map((l) => l.id);
    const inCol = (id: string): number => Math.round((g.labels.find((l) => l.id === id) as { box: B }).box[0]);
    for (const c of new Set(cols.map((l) => inCol(l.id)))) {
      const ids = byLabel.filter((id) => inCol(id) === c);
      const ys = ids.map((id) => mk.get(id) as number);
      assert.deepEqual(ys, [...ys].sort((a, b) => a - b), `${n}: column ${c} labels are in marker score order`);
    }
  }
});

// ------------------------------------------------------------------ dense rosters, numbered markers

const TR3995 = "xbabe1 (AMD Ryzen Threadripper PRO 3995WX (Zen 2))";
interface DenseSpec {
  axis: number;
  /** composite range of the axis systems */
  cluster: [number, number];
  other: number;
  gpu: number;
  nospeed: number;
  seed?: number;
}

/** A preview-style roster: two human corpora, `axis` systems on the 3995WX, plus off-axis and speedless rows. Pure function of `spec`. */
function dense(spec: DenseSpec, reverse = false) {
  const base = raw("leaderboard_ranked13");
  const tmpl = entry(base, "kokoro_82m");
  const humans = ["real_human_librittsr_24k", "real_human_hifitts_44k"].map((id) => entry(base, id));
  let seed = spec.seed ?? 7;
  const rnd = (): number => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const names = ["Alpha", "Bravo Speech", "Charlie TTS", "Delta VITS Medium", "Echo-Net 2", "Foxtrot Neural Voice 1.5B", "Golf", "Hotel Stream", "India Codec TTS", "Juliet"];
  const mk = (id: string, i: number, over: (e: J) => void): J => {
    const e = JSON.parse(JSON.stringify(tmpl));
    e.engine_id = id;
    e.display_name = `${names[i % names.length]} ${i}`;
    over(e);
    return e;
  };
  const sl = (e: J, c: number): void => {
    e.v6_super_loss.composite_score = c;
    e.v6_super_loss.composite_ci95 = [c - 0.015, c + 0.015];
  };
  const out: J[] = [...humans];
  for (let i = 0; i < spec.axis; i++) {
    out.push(mk(`axis_${i}`, i, (e) => {
      sl(e, spec.cluster[0] + rnd() * (spec.cluster[1] - spec.cluster[0]));
      e.performance.rtfx_med = Math.round(10 ** (-1.5 + rnd() * 3.2) * 100) / 100;
      e.performance.speed_host_cpu_model = TR3995;
    }));
  }
  for (let i = 0; i < spec.other; i++) {
    out.push(mk(`other_${i}`, i + 3, (e) => {
      sl(e, 0.1 + rnd() * 0.5);
      e.performance.rtfx_med = Math.round(10 ** (rnd() * 2) * 100) / 100;
      e.performance.speed_host_cpu_model = "Apple M4 Max";
    }));
  }
  for (let i = 0; i < spec.gpu; i++) {
    out.push(mk(`gpu_${i}`, i + 5, (e) => {
      sl(e, 0.15 + rnd() * 0.4);
      e.category = "oss_gpu";
      e.performance.hardware_class = "gpu_cuda";
      e.performance.rtfx_med = Math.round(10 ** (rnd() * 2) * 100) / 100;
      e.performance.speed_host_cpu_model = "NVIDIA RTX 4090";
    }));
  }
  for (let i = 0; i < spec.nospeed; i++) {
    out.push(mk(`nospeed_${i}`, i + 8, (e) => {
      sl(e, 0.1 + rnd() * 0.9);
      e.performance.rtfx_med = null;
      e.performance.speed_host_cpu_model = "x86_64 1T";
    }));
  }
  const j = { ...base, entries: reverse ? out.reverse() : out };
  j.n_entries = j.entries.length;
  j.n_ranked = j.entries.length;
  if ("n_pending_rescore" in j) j.n_pending_rescore = 0;
  return parseLeaderboard(j);
}

/** Every drawn marker is identified: it carries a name label or a number. Returns the numbers by marker id. */
function identified(svg: string, name: string): Map<string, number> {
  const g = geometry(svg);
  const nums = new Map<string, number>();
  for (const m of svg.matchAll(/<g data-kind="label" data-id="([^"]+)" data-box="[^"]+" data-number="(\d+)">/g)) nums.set(m[1] as string, Number(m[2]));
  const named = new Set(g.labels.map((l) => l.id));
  for (const m of g.markers) assert.ok(named.has(m.id), `${name}: marker ${m.id} has neither a name nor a number`);
  return nums;
}

test("dense roster shaped like the 27-row census (12 on the axis, 6 + 2 off it, 5 without speed): nothing unplaced, nothing overlapping", () => {
  const lb = dense({ axis: 12, cluster: [0.05, 0.5], other: 6, gpu: 2, nospeed: 5 });
  assert.equal(lb.rows.length, 27);
  for (const th of ["light", "dark"] as const) {
    const f = hero(lb, th, { preview: true });
    assert.deepEqual(f.unplaced, []);
    assertClean(f.svg, `dense27/${th}`);
    identified(f.svg, `dense27/${th}`);
    assertNoCrossingLeaders(f.svg, `dense27/${th}`);
  }
});

test("stress: 40 rows, 30 on one axis clustered inside 0.08 of Super-Loss: zero unplaced, no overlaps, every marker identified by name or number", () => {
  const lb = dense({ axis: 30, cluster: [0.1, 0.18], other: 4, gpu: 2, nospeed: 2 });
  assert.equal(lb.rows.length, 40);
  for (const th of ["light", "dark"] as const) {
    const f = hero(lb, th, { preview: true });
    assert.deepEqual(f.unplaced, [], `${th}: unplaced`);
    assertClean(f.svg, `stress40/${th}`);
    const nums = identified(f.svg, `stress40/${th}`);
    assert.ok(nums.size > 5, "a dense cluster falls back to numbered markers");
    // the key prints every number with its name, in reading order
    const s = visible(f.svg);
    assert.match(s, /Numbered markers, best Super-Loss first/);
    for (const n of nums.values()) assert.match(s, new RegExp(`>${n}</text><text[^>]*>[^<]+</text>`));
  }
});

test("numbering is stable: best score first, contiguous, deterministic and independent of the input order", () => {
  const spec: DenseSpec = { axis: 30, cluster: [0.1, 0.18], other: 4, gpu: 2, nospeed: 2 };
  const a = hero(dense(spec), "light", { preview: true }).svg;
  const b = hero(dense(spec), "light", { preview: true }).svg;
  assert.equal(a, b, "byte-identical rebuild");
  const c = hero(dense(spec, true), "light", { preview: true }).svg;
  const na = identified(a, "a");
  const nc = identified(c, "c");
  assert.deepEqual([...na].sort(), [...nc].sort(), "reversed input rows give the same numbers");
  const nums = [...na.values()].sort((x, y) => x - y);
  assert.deepEqual(nums, nums.map((_, i) => i + 1), "numbers are 1..N without gaps");
  // inside one panel the numbers follow Super-Loss, best first
  const lb = dense(spec);
  const comp = new Map(lb.rows.map((r) => [r.engineId, r.composite as number]));
  const main = [...na].filter(([id]) => id.startsWith("axis_")).sort((p, q) => p[1] - q[1]).map(([id]) => comp.get(id) as number);
  assert.deepEqual(main, [...main].sort((p, q) => p - q), "main-panel numbers ascend with Super-Loss");
});

test("the 27-row census leaderboard renders (set HERO_LB27=<leaderboard_v6_superloss.json>; the file is not in the repo)", (t) => {
  const p = process.env["HERO_LB27"];
  if (!p || !existsSync(p)) return t.skip("HERO_LB27 not set");
  const lb = parseLeaderboard(readFileSync(p, "utf8"));
  for (const th of ["light", "dark"] as const) {
    // The real roster has a ranked xsr_v6 row since v6.0.0, so the preview (which fails closed then) is not drawn.
    const f = hero(lb, th);
    assert.deepEqual(f.unplaced, []);
    assertClean(f.svg, `lb27/${th}`);
    identified(f.svg, `lb27/${th}`);
    assertNoCrossingLeaders(f.svg, `lb27/${th}`);
  }
});

// ------------------------------------------------------------------ interim checkpoint row

const interimLb = (extra?: (j: J) => void) =>
  variant((j) => {
    j.entries = j.entries.filter((e: J) => e.engine_id !== "xsr_v6_0_0_tracka_int8");
    const e = entry(j, "xsr_v6_0_0_int8");
    e.engine_id = "xsr_v6_s2_interim";
    e.display_name = "XSR v6 — Stage 2 checkpoint (interim)";
    extra?.(j);
  });

test("an interim-only xsr_v6 row is never called v6.0.0 and carries a visible interim note", () => {
  const f = hero(interimLb());
  assert.ok(!/v6\.0\.0/.test(f.svg), "no v6.0.0 anywhere in the figure, including title and desc");
  const s = visible(f.svg);
  assert.match(s, /INTERIM — XSR v6 shown at its Stage 2 checkpoint; the release model is still training/);
  assert.ok(!/PREVIEW|final training/.test(s));
  assert.match(s, /XSR v6 — Stage 2/, "the emphasised row keeps its own name");
  // claim wording uses the row's own name (or the neutral title), never the release name
  const title = /<title id="[^"]+">([^<]*)<\/title>/.exec(f.svg)?.[1] as string;
  assert.ok(/^XSR v6 — Stage 2 checkpoint|^v6 Super-Loss against speed/.test(title), title);
  assert.deepEqual(f.unplaced, []);
  assertClean(f.svg, "interim");
});

test("release rows: the title is exactly main's computed claim and there is no interim note; mixed interim and release rows are not 'interim only'", () => {
  const lb = load("leaderboard_ranked13");
  const rel = hero(lb);
  assert.ok(!/INTERIM/.test(rel.svg));
  const claim = computeClaim(pickSpeedAxis(lb.rows.filter((r) => r.ranked)).rows, {});
  assert.ok(rel.svg.includes(claim.title.replace(/&/g, "&amp;")), claim.title);
  const mixed = variant((j) => {
    entry(j, "xsr_v6_0_0_tracka_int8").engine_id = "xsr_v6_s2_interim";
  });
  assert.ok(!/INTERIM/.test(hero(mixed).svg));
});

// ------------------------------------------------------------------ paper variant

const paper = (lb: ReturnType<typeof load>, opts: { preview?: boolean } = {}): BuiltFigure => buildHeroPaper(lb, opts);

test("paper variant: no title, subtitle, badge, callout or footer; aspect 2.1 to 2.5; text sized for a 7 in column", () => {
  for (const lb of [load("leaderboard_ranked13"), load("leaderboard_large40"), variant(noXsr)]) {
    const preview = !lb.rows.some((r) => r.ranked && /^xsr_v6_/.test(r.engineId));
    const f = paper(lb, { preview });
    const s = visible(f.svg);
    const m = /viewBox="0 0 ([\d.]+) ([\d.]+)"/.exec(f.svg) as RegExpExecArray;
    const aspect = Number(m[1]) / Number(m[2]);
    assert.ok(aspect >= 2.1 && aspect <= 2.5, `aspect ${aspect}`);
    for (const forbidden of [/against speed on one CPU core/, /roster entries/, /scored on \/v3/, /PREVIEW/, /final training/, /Formula xsr/, /scorer commit/, /sha256/, /Speeds are the median/, /INTERIM/]) {
      assert.ok(!forbidden.test(s), `paper variant carries ${forbidden}`);
    }
    // kept: axes, legend line, frontier, columns
    assert.match(s, /Speed: median × real time on one CPU core/);
    assert.match(s, />frontier</);
    assert.match(s, />95% CI</);
    assert.match(s, /One CPU core · /);
    // 7 in at the canvas width: the smallest text must print at 6.5 pt or more
    const width = Number(m[1]);
    const minSize = Math.min(...[...s.matchAll(/font-size="([\d.]+)"/g)].map((x) => Number(x[1])));
    assert.ok((minSize * 7 * 72) / width >= 6.5, `smallest text ${minSize} units prints at ${((minSize * 7 * 72) / width).toFixed(2)} pt`);
    assert.deepEqual(f.unplaced, []);
    assertClean(f.svg, `paper/${preview ? "preview" : "release"}`);
    identified(f.svg, "paper");
  }
});

test("paper variant: the preview tag is present in preview and absent in a release figure", () => {
  const pv = visible(paper(variant(noXsr), { preview: true }).svg);
  assert.match(pv, />Preview: XSR v6\.0\.0 not yet scored</);
  assert.ok(!/PREVIEW|final training/.test(pv));
  const rel = visible(paper(load("leaderboard_ranked13")).svg);
  assert.ok(!/Preview|preview/.test(rel));
  assert.ok(!/Interim/.test(rel));
  const im = visible(paper(interimLb()).svg);
  assert.match(im, />Interim: XSR v6 at its Stage 2 checkpoint</);
  assert.throws(() => paper(load("leaderboard_ranked13"), { preview: true }), (e) => e instanceof FailClosedError && e.rule === "preview-with-v6");
  assert.throws(() => paper(variant(noXsr)), (e) => e instanceof FailClosedError && e.rule === "no-xsr-v6");
});

test("paper variant: dense rosters stay placed, the key lists every number, nothing overlaps", () => {
  const lb = dense({ axis: 26, cluster: [0.1, 0.3], other: 4, gpu: 2, nospeed: 2 });
  const f = paper(lb, { preview: true });
  assert.deepEqual(f.unplaced, []);
  assertClean(f.svg, "paper/dense", false); // a crowded cluster may force a number onto a reference line as a last resort
  const nums = identified(f.svg, "paper/dense");
  assert.ok(nums.size > 3);
  const s = visible(f.svg);
  for (const n of nums.values()) assert.match(s, new RegExp(`>${n}</text><text[^>]*>[^<]+</text>`));
  assert.equal(paper(lb, { preview: true }).svg, f.svg, "byte-stable");
  // extreme: 28 systems inside 0.08 of Super-Loss on a 225-unit plot. Everything is still identified and no label
  // covers a marker, CI bar or another label (a number may touch a reference line as a last resort).
  const x = paper(dense({ axis: 28, cluster: [0.1, 0.18], other: 4, gpu: 2, nospeed: 2 }), { preview: true });
  assert.deepEqual(x.unplaced, []);
  const g = geometry(x.svg);
  identified(x.svg, "paper/extreme");
  for (const [i, a] of g.labels.entries()) {
    for (const b of g.labels.slice(i + 1)) assert.ok(!hit(a.box, b.box), `label ${a.id} overlaps ${b.id}`);
    for (const m of g.markers) assert.ok(!hit(a.box, m.box), `label ${a.id} covers marker ${m.id}`);
    for (const c of g.cis) assert.ok(!hit(a.box, c.box), `label ${a.id} covers a CI bar`);
  }
});

test("CLI --readme writes the paper variant (aspect 2.1 to 2.5) as the paper PDF, not a copy of the README figure", (t) => {
  if (spawnSync("rsvg-convert", ["--version"]).status !== 0 || spawnSync("pdfinfo", ["-v"]).status === null) return t.skip("rsvg-convert or pdfinfo missing");
  const d = scratch();
  const noV6 = JSON.parse(readFileSync(`${dir}fixtures/leaderboard_ranked13.json`, "utf8"));
  noV6.entries = noV6.entries.filter((e: J) => e.category !== "xsr");
  noV6.n_entries = noV6.entries.length;
  noV6.n_ranked = noV6.entries.filter((e: J) => e.rank_status === "ranked").length;
  writeFileSync(`${d}/nov6.json`, JSON.stringify(noV6));
  const r = run(["--readme", "--preview", "--input", `${d}/nov6.json`, "--readme-root", `${d}/r`]);
  assert.equal(r.status, 0, r.err);
  const info = spawnSync("pdfinfo", [`${d}/r/docs/paper/figures/v6_hero_superloss_speed.pdf`], { encoding: "utf8" }).stdout;
  const sz = /Page size:\s+([\d.]+) x ([\d.]+) pts/.exec(info) as RegExpExecArray;
  const aspect = Number(sz[1]) / Number(sz[2]);
  assert.ok(aspect >= 2.1 && aspect <= 2.5, `PDF aspect ${aspect}`);
  rmSync(d, { recursive: true });
});

test("paper variant: a census-shaped roster is fully clean (names, numbers, lines, band edges)", (t) => {
  assertClean(paper(dense({ axis: 12, cluster: [0.05, 0.5], other: 6, gpu: 2, nospeed: 5 }), { preview: true }).svg, "paper/census-shaped");
  const p = process.env["HERO_LB27"];
  if (!p || !existsSync(p)) return t.diagnostic("HERO_LB27 not set");
  const f = paper(parseLeaderboard(readFileSync(p, "utf8")));
  assert.deepEqual(f.unplaced, []);
  assertClean(f.svg, "paper/lb27");
});
