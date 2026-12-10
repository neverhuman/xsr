import { assertFigureRows, isHuman, isXsrV6 } from "../loader.ts";
import type { ClipsBootstrapDraws, Row } from "../types.ts";
import type { Theme } from "../theme.ts";
import { linearTicks } from "../scale.ts";
import type { Tick } from "../chart.ts";

/** Roster-level facts the hero prints; supplied by buildFigures. */
export interface HeroMeta {
  formulaVersion: string;
  formulaSha256: string;
  /** Every entry of the compiled leaderboard (ranked, pending, legacy). */
  rosterTotal: number;
  /** Pending human corpora (named in the footer, never drawn). */
  pendingHumans: number;
}

import type { PairedClaimEvidence } from "./claim.ts";

export interface FigureInput {
  /** Ranked rows only, legacy XSR already removed by selectFigureRows. */
  rows: readonly Row[];
  theme: Theme;
  synthetic: boolean;
  /** Hero only: draw the labelled pre-release preview (no ranked xsr_v6 row allowed). */
  preview?: boolean;
  /** Hero only: CPU model for the speed axis when no xsr_v6 row fixes it. */
  speedHost?: string;
  /** Hero only (RT-60 m2): certified release row id from selection_decision.json. */
  selectedEngineId?: string | null;
  /** Hero only (RT-60 m2): require explicit selection_decision.json before any headline claim. */
  requireSelectionDecision?: boolean;
  /** Hero only (RT-60 m2): explicit interim/non-release engine ids excluded from headline claims. */
  interimIds?: ReadonlySet<string> | null;
  /** Hero only (RT-60 m1/B2): paired clip-level bootstrap delta CIs vs best rival. */
  pairedClaim?: PairedClaimEvidence | null;
  /** Hero only (RT-60 m1/B2): loaded `<engine>.clips.json` draws keyed by engine_id. */
  clipsByEngine?: ReadonlyMap<string, ClipsBootstrapDraws> | null;
  meta?: HeroMeta;
}

export interface Figure {
  name: string;
  svg: string;
  /** Labels the placer could not fit. Must be empty for a release figure. */
  unplaced: string[];
  /** Systems whose label was left off for legibility. */
  unlabelled: string[];
  /** One line per row left out of this figure and why. */
  omitted: string[];
}

export const W = 960;

export function prepare(inp: FigureInput, name: string): { humans: Row[]; systems: Row[] } {
  assertFigureRows(inp.rows, name);
  return { humans: inp.rows.filter(isHuman), systems: inp.rows.filter((r) => !isHuman(r)) };
}

export function figId(name: string, theme: Theme): string {
  return `${name}-${theme.name}`;
}

export const isEmph = (r: Row): boolean => isXsrV6(r);

export function decimalsFor(step: number): number {
  return Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
}

/** Score-axis ticks. With a break: ticks up to the cap plus the axis maximum. */
export function scoreTicks(cap: number | null, max: number): Tick[] {
  const top = cap ?? max;
  const ticks = linearTicks(0, top, 5);
  const step = ticks.length > 1 ? (ticks[1] as number) - (ticks[0] as number) : top;
  const dec = decimalsFor(step);
  const out: Tick[] = ticks.map((v) => ({ v, label: v.toFixed(dec) }));
  if (cap !== null) out.push({ v: max, label: max.toFixed(max < 10 ? Math.max(dec, 1) : 0) });
  return out;
}

export function bandOf(humans: readonly Row[], pick: (r: Row) => number | null): { lo: number; hi: number } | null {
  const v = humans.map(pick).filter((x): x is number => x !== null);
  return v.length === 0 ? null : { lo: Math.min(...v), hi: Math.max(...v) };
}

/** Linear blend of two #rrggbb colours (f = share of b). */
export function blend(a: string, b: string, f: number): string {
  const p = (h: string, i: number): number => parseInt(h.slice(1 + 2 * i, 3 + 2 * i), 16);
  const c = (i: number): string => Math.round(p(a, i) * (1 - f) + p(b, i) * f).toString(16).padStart(2, "0");
  return `#${c(0)}${c(1)}${c(2)}`;
}

export function hatchDefs(theme: Theme, id: string): string {
  return `<pattern id="${id}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" stroke="${theme.surface}" stroke-width="1.6" opacity="0.7"/></pattern>`;
}

/** Dot texture for terms that reuse a tone inside a pillar; clearly different from the 45-degree held-out hatch. */
export function dotsDefs(theme: Theme, id: string): string {
  return `<pattern id="${id}" width="5" height="5" patternUnits="userSpaceOnUse"><circle cx="2.5" cy="2.5" r="1.05" fill="${theme.surface}" opacity="0.85"/></pattern>`;
}
