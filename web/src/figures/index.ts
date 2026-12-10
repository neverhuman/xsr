import { FailClosedError, isHuman, isXsrV6, requireHero, selectFigureRows } from "../loader.ts";
import type { ClipsBootstrapDraws, Leaderboard } from "../types.ts";
import type { PairedClaimEvidence } from "./claim.ts";
import { THEMES } from "../theme.ts";
import type { ThemeName } from "../theme.ts";
import { breakdownFigure } from "./breakdown.ts";
import type { Figure } from "./common.ts";
import { energyFigure } from "./energy.ts";
import { firstAudioFigure } from "./firstaudio.ts";
import { heldoutFigure } from "./heldout.ts";
import { heroFigure, heroPaperFigure } from "./hero.ts";
import { kestrelHero } from "./kestrel.ts";
import type { KestrelResult } from "./kestrel.ts";

export type FigureKey = "hero" | "energy" | "breakdown" | "heldout" | "first_audio";
export const ALL_FIGURES: readonly FigureKey[] = ["hero", "energy", "breakdown", "heldout", "first_audio"];

export interface BuiltFigure extends Figure {
  theme: ThemeName;
  /** File stem, e.g. v6_hero_superloss_speed_light. */
  stem: string;
}

/** Build every requested figure in both themes. Throws FailClosedError before anything is returned. */
export interface BuildOptions {
  /** Pre-release hero preview: allowed only without a ranked xsr_v6 row, and only for the hero. */
  preview?: boolean;
  speedHost?: string;
  selectedEngineId?: string | null;
  requireSelectionDecision?: boolean;
  interimIds?: ReadonlySet<string> | null;
  pairedClaim?: PairedClaimEvidence | null;
  clipsByEngine?: ReadonlyMap<string, ClipsBootstrapDraws> | null;
}

export function buildFigures(lb: Leaderboard, which: readonly FigureKey[] = ALL_FIGURES, themes: readonly ThemeName[] = ["light", "dark"], opts: BuildOptions = {}): { figures: BuiltFigure[]; droppedLegacy: string[] } {
  const sel = selectFigureRows(lb);
  // Every release figure is a hero/paper figure: refuse up front without a ranked xsr_v6_* row.
  if (opts.preview) {
    if (sel.ranked.some(isXsrV6)) {
      throw new FailClosedError("preview-with-v6", "--preview refused: a ranked xsr_v6_* row exists, so the real figure must be drawn (no stale preview badge on a scored release).");
    }
    const other = which.filter((k) => k !== "hero");
    if (other.length > 0) throw new FailClosedError("preview-hero-only", `--preview applies to the hero only; remove ${other.join(", ")}`);
  } else requireHero(sel.ranked);
  const meta = {
    formulaVersion: lb.formulaVersion,
    formulaSha256: lb.formulaSha256,
    rosterTotal: lb.rows.length,
    pendingHumans: sel.pending.filter(isHuman).length,
  };
  const out: BuiltFigure[] = [];
  const fns = { hero: heroFigure, energy: energyFigure, breakdown: breakdownFigure, heldout: heldoutFigure, first_audio: firstAudioFigure };
  for (const key of which) {
    for (const tn of themes) {
      const f = fns[key]({
        rows: sel.ranked,
        theme: THEMES[tn],
        synthetic: lb.synthetic,
        meta,
        preview: opts.preview === true,
        ...(opts.speedHost !== undefined ? { speedHost: opts.speedHost } : {}),
        ...(opts.selectedEngineId !== undefined ? { selectedEngineId: opts.selectedEngineId } : {}),
        ...(opts.requireSelectionDecision !== undefined ? { requireSelectionDecision: opts.requireSelectionDecision } : {}),
        ...(opts.interimIds !== undefined ? { interimIds: opts.interimIds } : {}),
        ...(opts.pairedClaim !== undefined ? { pairedClaim: opts.pairedClaim } : {}),
        ...(opts.clipsByEngine !== undefined ? { clipsByEngine: opts.clipsByEngine } : {}),
      });
      out.push({ ...f, theme: tn, stem: `v6_${f.name}_${tn}` });
    }
  }
  return { figures: out, droppedLegacy: sel.droppedLegacy.map((r) => r.engineId) };
}

/** The paper's Figure 1 (light theme, no title or footer, aspect 2.2). Same gates as the README hero. */
export function buildHeroPaper(lb: Leaderboard, opts: BuildOptions = {}): BuiltFigure {
  const sel = selectFigureRows(lb);
  if (opts.preview) {
    if (sel.ranked.some(isXsrV6)) throw new FailClosedError("preview-with-v6", "--preview refused: a ranked xsr_v6_* row exists, so the real figure must be drawn.");
  } else requireHero(sel.ranked);
  const meta = { formulaVersion: lb.formulaVersion, formulaSha256: lb.formulaSha256, rosterTotal: lb.rows.length, pendingHumans: sel.pending.filter(isHuman).length };
  const f = heroPaperFigure({ rows: sel.ranked, theme: THEMES.light, synthetic: lb.synthetic, meta, preview: opts.preview === true,
    ...(opts.speedHost !== undefined ? { speedHost: opts.speedHost } : {}),
    ...(opts.selectedEngineId !== undefined ? { selectedEngineId: opts.selectedEngineId } : {}),
    ...(opts.requireSelectionDecision !== undefined ? { requireSelectionDecision: opts.requireSelectionDecision } : {}),
    ...(opts.interimIds !== undefined ? { interimIds: opts.interimIds } : {}),
    ...(opts.pairedClaim !== undefined ? { pairedClaim: opts.pairedClaim } : {}),
    ...(opts.clipsByEngine !== undefined ? { clipsByEngine: opts.clipsByEngine } : {}),
  });
  return { ...f, theme: "light", stem: "v6_hero_paper_light" };
}

/** The README / paper hero (XSR v6 Kestrel: one scatter, one star). Same gates as the dense hero. */
export function buildKestrel(lb: Leaderboard, theme: ThemeName, opts: BuildOptions = {}, paper = false): KestrelResult & { theme: ThemeName; stem: string } {
  const sel = selectFigureRows(lb);
  if (!opts.preview) requireHero(sel.ranked);
  const f = kestrelHero(
    {
      rows: sel.ranked,
      theme: THEMES[theme],
      synthetic: lb.synthetic,
      preview: opts.preview === true,
      ...(opts.speedHost !== undefined ? { speedHost: opts.speedHost } : {}),
      ...(opts.selectedEngineId !== undefined ? { selectedEngineId: opts.selectedEngineId } : {}),
      ...(opts.requireSelectionDecision !== undefined ? { requireSelectionDecision: opts.requireSelectionDecision } : {}),
      ...(opts.interimIds !== undefined ? { interimIds: opts.interimIds } : {}),
      ...(opts.pairedClaim !== undefined ? { pairedClaim: opts.pairedClaim } : {}),
      ...(opts.clipsByEngine !== undefined ? { clipsByEngine: opts.clipsByEngine } : {}),
    },
    paper,
  );
  return { ...f, theme, stem: paper ? "v6_hero_kestrel_paper_light" : `v6_hero_kestrel_${theme}` };
}
