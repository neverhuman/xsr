// RT-60: The hero title is computed strictly at a pre-registered speed threshold (K = 1x real time),
// never by scanning K post-hoc to exclude better rivals. Any claim of "lowest" or "not distinguishable"
// requires (a) the certified release row (never best-of-xsr_v6_* cherry-picking, never an interim row),
// (b) raw held-out non-regression vs the rival (UTMOS, WER, raw hop-sweep tile %; fail-closed if missing),
// and (c) paired bootstrap delta CI from `<engine>.clips.json` draws when available.

import { isXsrV6 } from "../loader.ts";
import type { ClipsBootstrapDraws, Interval, Row } from "../types.ts";
import { shortName } from "../chart.ts";

/** Pre-registered speed threshold (x real time on one CPU core) — fixed before any v6 row exists (RT-60 B1). */
export const PREREGISTERED_SPEED_K = 1;

export interface PairedClaimEvidence {
  /** Engine id of the rival that these paired delta CIs (XSR - rival) were computed against. */
  rivalEngineId: string;
  /** 95% paired bootstrap CI of Δ_composite = XSR - rival (strictly < 0 => XSR lower). */
  compositeDeltaCi95: Interval;
  /** 95% paired bootstrap CI of Δ_utmos = XSR - rival (higher is better; hi < 0 => XSR worse). */
  utmosDeltaCi95?: Interval | null;
  /** 95% paired bootstrap CI of Δ_wer = XSR - rival (lower is better; lo > 0 => XSR worse). */
  werDeltaCi95?: Interval | null;
  /** 95% paired bootstrap CI of Δ_tile = XSR - rival (lower is better; lo > 0 => XSR worse). */
  tileDeltaCi95?: Interval | null;
}

export type RawCheckMode = "paired_clips" | "point_fallback" | "missing";

export interface ClaimOptions {
  /** Minimum number of rival systems faster than K required before making any claim (default 2). */
  minOthers?: number;
  /** Certified release row from selection_decision.json (RT-60 m2: never cherry-pick best-of xsr_v6_*). */
  selectedEngineId?: string | null;
  /** When true (CLI default), fail closed to neutral unless `selectedEngineId` is explicitly supplied. */
  requireSelectionDecision?: boolean;
  /** Explicit list/set of interim/non-release engine ids excluded from headline claims. */
  interimIds?: ReadonlySet<string> | null;
  /** Optional paired clip-level bootstrap delta CIs from `<engine>.clips.json` draws (RT-60 m1 & B2). */
  paired?: PairedClaimEvidence | null;
  /** Optional map of engine_id -> `<engine>.clips.json` bootstrap draws to compute paired CIs automatically. */
  clipsByEngine?: ReadonlyMap<string, ClipsBootstrapDraws> | null;
}

export interface Claim {
  kind: "lowest" | "not_distinguishable" | "none";
  /** Pre-registered speed threshold K (x real time) the claim is about. */
  k: number | null;
  title: string;
  /** Row the claim compares against (the best other system faster than K). */
  rival: Row | null;
  /** Number of systems benchmarked faster than K (XSR + rivals). */
  nField: number | null;
  /** How raw UTMOS/WER/tile non-regression was evaluated (printed in provenance footer). */
  rawCheckMode: RawCheckMode | null;
}

export const NEUTRAL_TITLE = "v6 Super-Loss against speed on one CPU core";

/** Interim/preview checkpoints (explicit row flag, explicit interimIds set, or name fallback) never get a claim. */
export function isInterimXsrRow(r: Row, interimIds?: ReadonlySet<string> | null): boolean {
  if (r.interim || r.category === "interim") return true;
  if (interimIds && interimIds.has(r.engineId)) return true;
  return /(?:interim|stage2|s2_|preview)/i.test(r.engineId) || /(?:interim|stage\s*2)/i.test(r.displayName);
}

function quantile(sorted: readonly number[], q: number): number {
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return (sorted[lo] as number) + ((sorted[hi] as number) - (sorted[lo] as number)) * (pos - lo);
}

function pairedDeltaCi95(xsrArr: readonly number[], rivalArr: readonly number[]): Interval {
  const deltas = xsrArr.map((v, i) => v - (rivalArr[i] as number)).sort((a, b) => a - b);
  return [quantile(deltas, 0.025), quantile(deltas, 0.975)];
}

/**
 * Compute paired bootstrap 95% delta CIs (XSR - rival) from two `<engine>.clips.json` sidecars.
 * Returns null if `uid_list_sha256`, `seed`, or `n_boot` do not match strictly.
 */
export function computePairedFromDraws(xsr: ClipsBootstrapDraws, rival: ClipsBootstrapDraws): PairedClaimEvidence | null {
  if (xsr.uidListSha256 !== rival.uidListSha256 || xsr.seed !== rival.seed || xsr.nBoot !== rival.nBoot) {
    return null;
  }
  return {
    rivalEngineId: rival.engineId,
    compositeDeltaCi95: pairedDeltaCi95(xsr.compositeDraws, rival.compositeDraws),
    utmosDeltaCi95: xsr.utmosDraws && rival.utmosDraws ? pairedDeltaCi95(xsr.utmosDraws, rival.utmosDraws) : null,
    werDeltaCi95: xsr.werPooledDraws && rival.werPooledDraws ? pairedDeltaCi95(xsr.werPooledDraws, rival.werPooledDraws) : null,
    tileDeltaCi95: xsr.tileMaxHopDraws && rival.tileMaxHopDraws ? pairedDeltaCi95(xsr.tileMaxHopDraws, rival.tileMaxHopDraws) : null,
  };
}

/**
 * RT-60 B2: Verify XSR is not worse than `rival` on raw held-out inputs (UTMOS, WER, raw hop-sweep tile %).
 * - Uses paired bootstrap delta CIs from `<engine>.clips.json` when available for `rival`; requires all three
 *   raw delta CIs (UTMOS, WER, tile) — missing any fails closed (`mode: "missing"`).
 * - Falls back to raw receipt point estimates (`utmos`, `werPct`, `rawTilePct`, NEVER hinged `term_tile`)
 *   when paired draws are absent; if ANY raw value is null on either row, fails closed (`mode: "missing"`).
 */
function checkRawHeldoutNonRegression(
  xsr: Row,
  rival: Row,
  paired: PairedClaimEvidence | null,
): { ok: boolean; mode: RawCheckMode } {
  if (paired && paired.rivalEngineId === rival.engineId) {
    if (!paired.utmosDeltaCi95 || !paired.werDeltaCi95 || !paired.tileDeltaCi95) {
      return { ok: false, mode: "missing" };
    }
    if (paired.utmosDeltaCi95[1] < 0) return { ok: false, mode: "paired_clips" };
    if (paired.werDeltaCi95[0] > 0) return { ok: false, mode: "paired_clips" };
    if (paired.tileDeltaCi95[0] > 0) return { ok: false, mode: "paired_clips" };
    return { ok: true, mode: "paired_clips" };
  }
  if (
    xsr.utmos === null ||
    rival.utmos === null ||
    xsr.werPct === null ||
    rival.werPct === null ||
    xsr.rawTilePct === null ||
    rival.rawTilePct === null
  ) {
    return { ok: false, mode: "missing" };
  }
  if (xsr.utmos < rival.utmos) return { ok: false, mode: "point_fallback" };
  if (xsr.werPct > rival.werPct) return { ok: false, mode: "point_fallback" };
  if (xsr.rawTilePct > rival.rawTilePct) return { ok: false, mode: "point_fallback" };
  return { ok: true, mode: "point_fallback" };
}

/**
 * Compute the hero headline strictly under RT-60:
 *   - B1: Evaluates ONLY pre-registered `K = PREREGISTERED_SPEED_K` (1x real time).
 *   - B2: Downgrades to `NEUTRAL_TITLE` if XSR regresses on raw UTMOS, WER, or raw hop-sweep tile % vs the rival,
 *         or if any of those raw values is missing (fail-closed, `rawCheckMode: "missing"`).
 *   - m1: Uses paired bootstrap delta CI from `<engine>.clips.json` when available; uses "not distinguishable from"
 *         when CI crosses 0.
 *   - m2: Ranks ONLY `selectedEngineId` (from `selection_decision.json`); fails closed to neutral if >1 certified
 *         `xsr_v6_*` row exists without it, if `requireSelectionDecision` is true without it, or on interim rows.
 *   - m3: Names the exact count `N` of benchmarked systems faster than 1x real time.
 */
export function computeClaim(axisRows: readonly Row[], optsOrMinOthers: number | ClaimOptions = {}): Claim {
  const opts: ClaimOptions = typeof optsOrMinOthers === "number" ? { minOthers: optsOrMinOthers } : optsOrMinOthers;
  const minOthers = opts.minOthers ?? 2;
  const selectedEngineId = opts.selectedEngineId ?? null;
  const requireSelectionDecision = opts.requireSelectionDecision ?? false;
  const interimIds = opts.interimIds ?? null;
  const clipsByEngine = opts.clipsByEngine ?? null;

  const none = (rawCheckMode: RawCheckMode | null = null): Claim => ({
    kind: "none",
    k: null,
    title: NEUTRAL_TITLE,
    rival: null,
    nField: null,
    rawCheckMode,
  });

  if (requireSelectionDecision && selectedEngineId === null) return none();

  const allXsr = axisRows.filter(
    (r) => isXsrV6(r) && !isInterimXsrRow(r, interimIds) && r.rtfx !== null && r.composite !== null && r.compositeCi !== null,
  );
  let xsr: Row | undefined;
  if (selectedEngineId !== null) {
    xsr = allXsr.find((r) => r.engineId === selectedEngineId);
  } else {
    // RT-60 m2: fail closed (neutral) if more than one certified xsr_v6_* row exists without selection_decision.json
    if (allXsr.length !== 1) return none();
    xsr = allXsr[0];
  }
  if (!xsr) return none();

  const k = PREREGISTERED_SPEED_K;
  if (!((xsr.rtfx as number) > k)) return none();

  const others = axisRows.filter((r) => !isXsrV6(r) && r.rtfx !== null && r.composite !== null && r.compositeCi !== null);
  const field = others.filter((r) => (r.rtfx as number) > k);
  if (field.length < minOthers) return none();

  const best = [...field].sort((a, b) => (a.composite as number) - (b.composite as number))[0] as Row;
  if ((xsr.composite as number) >= (best.composite as number)) return none();

  let paired = opts.paired ?? null;
  if (!paired && clipsByEngine) {
    const xDraws = clipsByEngine.get(xsr.engineId);
    const rDraws = clipsByEngine.get(best.engineId);
    if (xDraws && rDraws) paired = computePairedFromDraws(xDraws, rDraws);
  }

  // RT-60 B2: must not regress on raw held-out inputs (UTMOS, WER, raw tile %) vs the rival
  const rawCheck = checkRawHeldoutNonRegression(xsr, best, paired);
  if (!rawCheck.ok) return none(rawCheck.mode);

  const nField = field.length + 1;
  let separated: boolean;
  if (paired && paired.rivalEngineId === best.engineId) {
    separated = paired.compositeDeltaCi95[1] < 0;
  } else {
    separated = (xsr.compositeCi as Interval)[1] < (best.compositeCi as Interval)[0];
  }

  if (separated) {
    return {
      kind: "lowest",
      k,
      rival: best,
      nField,
      rawCheckMode: rawCheck.mode,
      title: `XSR v6.0.0: lowest Super-Loss of the ${nField} systems faster than ${k}× real time on one core`,
    };
  }
  return {
    kind: "not_distinguishable",
    k,
    rival: best,
    nField,
    rawCheckMode: rawCheck.mode,
    title: `XSR v6.0.0 is not distinguishable from ${shortName(best)} among the ${nField} systems faster than ${k}× real time on one core`,
  };
}
