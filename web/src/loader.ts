// Fail-closed loader for benchmarks/v6/summary/leaderboard_v6_superloss.json.
//
// Every rule here exists so that a number or figure can only be published from a leaderboard that
// is internally consistent with the pinned formula. Violations throw FailClosedError; the CLI turns
// that into a non-zero exit with the message printed verbatim.

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Category, ClipsBootstrapDraws, Energy, HardwareClass, Interval, Leaderboard, Row, TermId } from "./types.ts";
import { TERMS, TERM_IDS } from "./types.ts";

export const PINNED_FORMULA_VERSION = "xsr.hpl_v6_superloss/v3";
export const PINNED_FORMULA_SHA256 = "2265d628c72a6663f21816614190674dd846212f5d69408c78b64153b34df959";
export const LEADERBOARD_SCHEMA = "xsr.tts_benchmark_leaderboard/v6";

export class FailClosedError extends Error {
  readonly rule: string;
  constructor(rule: string, message: string) {
    super(`FAIL-CLOSED [${rule}] ${message}`);
    this.name = "FailClosedError";
    this.rule = rule;
  }
}

type Json = Record<string, unknown>;

function isObj(v: unknown): v is Json {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function obj(v: unknown, path: string): Json {
  if (!isObj(v)) throw new FailClosedError("shape", `${path} must be an object`);
  return v;
}

function str(o: Json, k: string, path: string): string {
  const v = o[k];
  if (typeof v !== "string" || v === "") throw new FailClosedError("shape", `${path}.${k} must be a non-empty string`);
  return v;
}

function numOrNull(o: Json, k: string, path: string): number | null {
  const v = o[k];
  if (v === undefined || v === null) return null;
  if (typeof v !== "number" || !Number.isFinite(v)) throw new FailClosedError("shape", `${path}.${k} must be a finite number or null`);
  return v;
}

function strOrNull(o: Json, k: string): string | null {
  const v = o[k];
  return typeof v === "string" && v !== "" ? v : null;
}

function interval(o: Json, k: string, path: string): Interval | null {
  const v = o[k];
  if (v === undefined || v === null) return null;
  if (!Array.isArray(v) || v.length !== 2 || !v.every((x) => typeof x === "number" && Number.isFinite(x))) {
    throw new FailClosedError("shape", `${path}.${k} must be [lo, hi] of finite numbers or null`);
  }
  const [lo, hi] = v as [number, number];
  if (lo > hi) throw new FailClosedError("shape", `${path}.${k} has lo > hi (${lo} > ${hi})`);
  return [lo, hi];
}

const CATEGORIES: readonly string[] = ["real_human", "xsr", "oss_cpu", "oss_gpu", "interim"];
const HARDWARE: readonly string[] = ["ground_truth", "cpu_1core", "gpu_cuda", "gpu_metal"];

/** Does `energy_method` denote a real measurement? Anything not starting with "measured" is treated as modelled. */
export function isMeasuredEnergyMethod(method: string): boolean {
  return /^measured/i.test(method);
}

function pick(sources: readonly Json[], k: string): unknown {
  for (const s of sources) if (s[k] !== undefined && s[k] !== null) return s[k];
  return undefined;
}

function parseEnergy(e: Json, perf: Json, econ: Json | null, path: string): Energy | null {
  // Measured fields may arrive on the row, in `performance` or in `economics`; first hit wins.
  const sources = [perf, ...(econ ? [econ] : []), e];
  const mv = pick(sources, "energy_j_per_audio_s");
  if (mv !== undefined) {
    if (typeof mv !== "number" || !Number.isFinite(mv) || mv < 0) {
      throw new FailClosedError("shape", `${path}.energy_j_per_audio_s must be a finite number >= 0`);
    }
    const method = pick(sources, "energy_method");
    if (typeof method !== "string" || method === "") {
      throw new FailClosedError("energy", `${path} has energy_j_per_audio_s but no energy_method: provenance unknown, refusing to plot it`);
    }
    return {
      jPerAudioS: mv,
      kind: isMeasuredEnergyMethod(method) ? "measured" : "modelled",
      method,
      assumedPowerW: null,
    };
  }
  if (!econ) return null;
  const mj = econ["energy_mj_per_audio_sec"];
  if (mj === undefined || mj === null) return null;
  if (typeof mj !== "number" || !Number.isFinite(mj) || mj < 0) {
    throw new FailClosedError("shape", `${path}.economics.energy_mj_per_audio_sec must be a finite number >= 0`);
  }
  const pw = econ["active_power_profile_w"];
  return {
    jPerAudioS: mj / 1000,
    kind: "modelled",
    method: typeof econ["economics_method"] === "string" ? (econ["economics_method"] as string) : "modelled",
    assumedPowerW: typeof pw === "number" ? pw : null,
  };
}

function parseRow(raw: unknown, idx: number): Row {
  const path = `entries[${idx}]`;
  const e = obj(raw, path);
  const engineId = str(e, "engine_id", path);
  const p = `entries[${engineId}]`;
  const category = str(e, "category", p);
  if (!CATEGORIES.includes(category)) throw new FailClosedError("shape", `${p}.category "${category}" unknown`);
  const perf = obj(e["performance"], `${p}.performance`);
  const hardware = str(perf, "hardware_class", `${p}.performance`);
  if (!HARDWARE.includes(hardware)) throw new FailClosedError("shape", `${p}.performance.hardware_class "${hardware}" unknown`);
  const sl = obj(e["v6_super_loss"], `${p}.v6_super_loss`);
  const prov = obj(e["provenance"], `${p}.provenance`);
  const af = obj(e["audio_format"], `${p}.audio_format`);
  const arch = isObj(e["architecture"]) ? (e["architecture"] as Json) : {};
  const percep = isObj(e["perceptual"]) ? (e["perceptual"] as Json) : {};
  const econ = isObj(e["economics"]) ? (e["economics"] as Json) : null;

  const rankStatus = str(e, "rank_status", p);
  if (rankStatus !== "ranked" && rankStatus !== "pending_rescore") {
    throw new FailClosedError("shape", `${p}.rank_status "${rankStatus}" must be ranked or pending_rescore`);
  }
  const ranked = rankStatus === "ranked";
  const scoringMode = str(prov, "scoring_mode", `${p}.provenance`);
  const composite = numOrNull(sl, "composite_score", `${p}.v6_super_loss`);
  const compositeCi = interval(sl, "composite_ci95", `${p}.v6_super_loss`);
  const heldout = numOrNull(sl, "heldout_composite_score", `${p}.v6_super_loss`);
  const heldoutCi = interval(sl, "heldout_ci95", `${p}.v6_super_loss`);

  let terms: Record<TermId, number> | null = null;
  const tb = sl["term_breakdown"];
  if (isObj(tb)) {
    const t = {} as Record<TermId, number>;
    for (const id of TERM_IDS) {
      const v = tb[id];
      if (typeof v !== "number" || !Number.isFinite(v)) {
        if (ranked) throw new FailClosedError("missing-term", `${p} is ranked but term_breakdown.${id} is missing or non-finite (RT-1)`);
        t[id] = NaN;
      } else t[id] = v;
    }
    terms = t;
  }

  if (ranked) {
    if (scoringMode !== "waveform_measured") {
      throw new FailClosedError("ranked-mode", `${p} is ranked but scoring_mode is "${scoringMode}", not waveform_measured`);
    }
    if (composite === null) throw new FailClosedError("ranked-score", `${p} is ranked but composite_score is null`);
    if (compositeCi === null) {
      throw new FailClosedError("ranked-ci", `${p} is ranked but has no composite_ci95: a ranked row without a confidence interval is not publishable`);
    }
    if (heldout !== null && heldoutCi === null) {
      throw new FailClosedError("ranked-ci", `${p} has heldout_composite_score but no heldout_ci95`);
    }
    if (terms === null) throw new FailClosedError("missing-term", `${p} is ranked but has no term_breakdown`);
    if (sl["formula_version"] !== PINNED_FORMULA_VERSION || sl["formula_version_sha256"] !== PINNED_FORMULA_SHA256) {
      throw new FailClosedError(
        "formula",
        `${p} is ranked under formula "${String(sl["formula_version"])}" (sha ${String(sl["formula_version_sha256"])}), build pins ${PINNED_FORMULA_VERSION}`,
      );
    }
  }

  const notes = typeof prov["notes"] === "string" ? (prov["notes"] as string) : "";
  const pendingReason = ranked ? null : [scoringMode, notes].filter((s) => s !== "").join(": ");
  const rtfx = numOrNull(perf, "rtfx_med", `${p}.performance`);
  if (rtfx !== null && rtfx <= 0) throw new FailClosedError("shape", `${p}.performance.rtfx_med must be > 0`);

  const tab = isObj(sl["tier_a_common_band"]) ? (sl["tier_a_common_band"] as Json) : {};
  const rawTilePct = numOrNull(tab, "max_tile_8pc_hop_sweep_pct", `${p}.v6_super_loss.tier_a_common_band`);
  const interim = category === "interim" || e["interim"] === true || prov["interim"] === true;

  return {
    engineId,
    displayName: str(e, "display_name", p),
    category: category as Category,
    hardware: hardware as HardwareClass,
    ranked,
    pendingReason,
    scoringMode,
    hostDevice: typeof perf["host_device"] === "string" ? (perf["host_device"] as string) : "",
    nativeSrHz: numOrNull(af, "native_sr_hz", `${p}.audio_format`) ?? 0,
    archiveSrHz: numOrNull(af, "archive_sr_hz", `${p}.audio_format`) ?? 0,
    paramsM: numOrNull(arch, "params_m", `${p}.architecture`),
    composite,
    compositeCi,
    heldout,
    heldoutCi,
    terms,
    rtfx,
    speedHostCpuModel: strOrNull(perf, "speed_host_cpu_model"),
    speedProtocol: strOrNull(perf, "speed_protocol"),
    gitSha: strOrNull(prov, "git_sha"),
    nClips: numOrNull(af, "n_utts", `${p}.audio_format`),
    computeTtfaMs: numOrNull(perf, "compute_ttfa_ms", `${p}.performance`),
    audibleTtfaMs: numOrNull(perf, "audible_ttfa_ms", `${p}.performance`),
    leadSilenceMs: numOrNull(perf, "lead_silence_ms_med", `${p}.performance`),
    energy: parseEnergy(e, perf, econ, p),
    costUsdPer1MChars: econ ? numOrNull(econ, "cost_usd_per_1m_chars", `${p}.economics`) : null,
    economicsNote: econ && typeof econ["economics_note"] === "string" ? (econ["economics_note"] as string) : null,
    utmos: numOrNull(percep, "utmos22_mean", `${p}.perceptual`),
    werPct: numOrNull(percep, "wer_pct", `${p}.perceptual`),
    rawTilePct,
    interim,
  };
}

/** Parse and validate a compiled leaderboard. Throws FailClosedError on any violation. */
export function parseLeaderboard(input: string | unknown): Leaderboard {
  let raw: unknown = input;
  if (typeof input === "string") {
    try {
      raw = JSON.parse(input);
    } catch (err) {
      throw new FailClosedError("json", `leaderboard is not valid JSON: ${(err as Error).message}`);
    }
  }
  const lb = obj(raw, "leaderboard");
  if (lb["schema_version"] !== LEADERBOARD_SCHEMA) {
    throw new FailClosedError("schema", `schema_version is "${String(lb["schema_version"])}", expected ${LEADERBOARD_SCHEMA}`);
  }
  if (lb["formula_version"] !== PINNED_FORMULA_VERSION) {
    throw new FailClosedError(
      "formula",
      `leaderboard formula_version is "${String(lb["formula_version"])}", this build pins ${PINNED_FORMULA_VERSION}. Recompile the leaderboard with the /v3 scorer; do not edit the pin to fit.`,
    );
  }
  if (lb["formula_version_sha256"] !== PINNED_FORMULA_SHA256) {
    throw new FailClosedError(
      "formula",
      `leaderboard formula_version_sha256 is "${String(lb["formula_version_sha256"])}", this build pins ${PINNED_FORMULA_SHA256}`,
    );
  }
  const weights = obj(lb["formula_weights"], "formula_weights");
  for (const t of TERMS) {
    const w = weights[t.id];
    if (typeof w !== "number" || Math.abs(w - t.weight) > 1e-9) {
      throw new FailClosedError("formula", `formula_weights.${t.id} is ${String(w)}, build pins ${t.weight}`);
    }
  }
  const entries = lb["entries"];
  if (!Array.isArray(entries)) throw new FailClosedError("shape", "entries must be an array");
  const rows = entries.map((e, i) => parseRow(e, i));

  const seen = new Set<string>();
  for (const r of rows) {
    if (seen.has(r.engineId)) throw new FailClosedError("shape", `duplicate engine_id ${r.engineId}`);
    seen.add(r.engineId);
  }
  const nRanked = rows.filter((r) => r.ranked).length;
  if (lb["n_ranked"] !== undefined && lb["n_ranked"] !== nRanked) {
    throw new FailClosedError("shape", `n_ranked is ${String(lb["n_ranked"])} but entries hold ${nRanked} ranked rows`);
  }
  if (lb["n_entries"] !== undefined && lb["n_entries"] !== rows.length) {
    throw new FailClosedError("shape", `n_entries is ${String(lb["n_entries"])} but entries holds ${rows.length}`);
  }
  return {
    formulaVersion: PINNED_FORMULA_VERSION,
    formulaSha256: PINNED_FORMULA_SHA256,
    synthetic: lb["synthetic_fixture"] === true,
    rows,
  };
}

// ---------------------------------------------------------------------------------------------
// Figure-level rules

/** True for any XSR row that is not a v6 row. v3/v4/v5 (and anything else) never reach a figure. */
export function isLegacyXsr(r: Pick<Row, "engineId" | "category">): boolean {
  if (/^xsr_v[0-9]/.test(r.engineId)) return !/^xsr_v6_/.test(r.engineId);
  return r.category === "xsr" && !/^xsr_v6_/.test(r.engineId);
}

export function isXsrV6(r: Pick<Row, "engineId">): boolean {
  return /^xsr_v6_/.test(r.engineId);
}

export const isHuman = (r: Pick<Row, "category">): boolean => r.category === "real_human";

/** Ranked rows eligible for figures; legacy XSR rows are returned separately and never drawn. */
export function selectFigureRows(lb: Leaderboard): { ranked: Row[]; pending: Row[]; droppedLegacy: Row[] } {
  const droppedLegacy = lb.rows.filter(isLegacyXsr);
  const ok = lb.rows.filter((r) => !isLegacyXsr(r));
  return { ranked: ok.filter((r) => r.ranked), pending: ok.filter((r) => !r.ranked), droppedLegacy };
}

/** Hero/paper figures need at least one ranked xsr_v6_* row. */
export function requireHero(rows: readonly Row[]): void {
  if (!rows.some((r) => r.ranked && isXsrV6(r))) {
    throw new FailClosedError(
      "no-xsr-v6",
      "no ranked xsr_v6_* row in the leaderboard: refusing to draw the hero/paper figures (RT-7). Score the v6 WAVs first.",
    );
  }
}

/** Last line of defence inside every figure builder. */
export function assertFigureRows(rows: readonly Row[], figure: string): void {
  for (const r of rows) {
    if (isLegacyXsr(r)) {
      throw new FailClosedError("legacy-xsr", `${figure}: refusing to place ${r.engineId} (v3/v4/v5 XSR rows never appear on hero or paper figures)`);
    }
    if (!r.ranked) throw new FailClosedError("unranked", `${figure}: ${r.engineId} is not ranked`);
    if (r.compositeCi === null || r.composite === null) {
      throw new FailClosedError("ranked-ci", `${figure}: ${r.engineId} has no composite or no composite_ci95`);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// RT-60 selection_decision.json and <engine>.clips.json paired bootstrap draws

function numArrayOrNull(o: Json, k: string, expectedLen: number): number[] | null {
  const v = o[k];
  if (v === undefined || v === null) return null;
  if (!Array.isArray(v) || v.length !== expectedLen) return null;
  if (!v.every((x) => typeof x === "number" && Number.isFinite(x))) return null;
  return v as number[];
}

/**
 * Parse a `selection_decision.json` (or `certify_v6_release_report.json`) and return the certified
 * `winner_engine_id`. Throws FailClosedError if malformed or `ship_ready !== true`.
 */
export function parseSelectionDecision(input: string | unknown): string {
  let raw: unknown = input;
  if (typeof input === "string") {
    try {
      raw = JSON.parse(input);
    } catch (err) {
      throw new FailClosedError("selection-decision", `selection_decision is not valid JSON: ${(err as Error).message}`);
    }
  }
  const top = obj(raw, "selection_decision");
  const dec = isObj(top["decision"]) ? (top["decision"] as Json) : top;
  if (dec["ship_ready"] !== true) {
    throw new FailClosedError("selection-decision", `selection_decision.ship_ready is ${String(dec["ship_ready"])}, expected true`);
  }
  const winner = dec["winner_engine_id"];
  if (typeof winner !== "string" || winner === "") {
    throw new FailClosedError("selection-decision", "selection_decision.winner_engine_id must be a non-empty string");
  }
  return winner;
}

/** Parse a `<engine>.clips.json` (`xsr.v6_clips/v1`) paired bootstrap draws sidecar. Returns null if unusable. */
export function parseClipsDraws(input: string | unknown, expectedEngineId?: string): ClipsBootstrapDraws | null {
  let raw: unknown = input;
  if (typeof input === "string") {
    try {
      raw = JSON.parse(input);
    } catch {
      return null;
    }
  }
  if (!isObj(raw)) return null;
  if (raw["schema"] !== "xsr.v6_clips/v1") return null;
  const engineId = typeof raw["engine_id"] === "string" ? (raw["engine_id"] as string) : null;
  if (!engineId || (expectedEngineId !== undefined && engineId !== expectedEngineId)) return null;
  const pbd = isObj(raw["paired_bootstrap_draws"]) ? (raw["paired_bootstrap_draws"] as Json) : null;
  if (!pbd) return null;
  const uidListSha256 =
    (typeof pbd["uid_list_sha256"] === "string" && pbd["uid_list_sha256"] !== ""
      ? (pbd["uid_list_sha256"] as string)
      : typeof raw["uid_list_sha256"] === "string" && raw["uid_list_sha256"] !== ""
        ? (raw["uid_list_sha256"] as string)
        : null);
  const seed = typeof pbd["seed"] === "number" && Number.isInteger(pbd["seed"]) ? (pbd["seed"] as number) : null;
  const nBoot = typeof pbd["n_boot"] === "number" && Number.isInteger(pbd["n_boot"]) && (pbd["n_boot"] as number) >= 20 ? (pbd["n_boot"] as number) : null;
  if (!uidListSha256 || seed === null || nBoot === null) return null;
  const compositeDraws = numArrayOrNull(pbd, "composite_draws", nBoot);
  if (!compositeDraws) return null;
  return {
    engineId,
    uidListSha256,
    seed,
    nBoot,
    compositeDraws,
    utmosDraws: numArrayOrNull(pbd, "utmos_draws", nBoot),
    werPooledDraws: numArrayOrNull(pbd, "wer_pooled_draws", nBoot),
    tileMaxHopDraws: numArrayOrNull(pbd, "tile_max_hop_draws", nBoot),
  };
}

/** Load all valid `*.clips.json` sidecars from `dir` into an engine_id -> ClipsBootstrapDraws map. */
export function loadClipsDir(dir: string): Map<string, ClipsBootstrapDraws> {
  const out = new Map<string, ClipsBootstrapDraws>();
  if (!existsSync(dir)) return out;
  for (const name of readdirSync(dir).sort()) {
    if (!name.endsWith(".clips.json")) continue;
    const expectedId = name.slice(0, -".clips.json".length);
    const parsed = parseClipsDraws(readFileSync(join(dir, name), "utf8"), expectedId);
    if (parsed) out.set(parsed.engineId, parsed);
  }
  return out;
}
