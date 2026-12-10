import { requireHero, selectFigureRows } from "../loader.ts";
import type { Leaderboard } from "../types.ts";
import { THEMES } from "../theme.ts";
import type { ThemeName } from "../theme.ts";
import { breakdownFigure } from "./breakdown.ts";
import type { Figure } from "./common.ts";
import { energyFigure } from "./energy.ts";
import { firstAudioFigure } from "./firstaudio.ts";
import { heldoutFigure } from "./heldout.ts";
import { heroFigure } from "./hero.ts";

export type FigureKey = "hero" | "energy" | "breakdown" | "heldout" | "first_audio";
export const ALL_FIGURES: readonly FigureKey[] = ["hero", "energy", "breakdown", "heldout", "first_audio"];

export interface BuiltFigure extends Figure {
  theme: ThemeName;
  /** File stem, e.g. v6_hero_superloss_speed_light. */
  stem: string;
}

/** Build every requested figure in both themes. Throws FailClosedError before anything is returned. */
export function buildFigures(lb: Leaderboard, which: readonly FigureKey[] = ALL_FIGURES, themes: readonly ThemeName[] = ["light", "dark"]): { figures: BuiltFigure[]; droppedLegacy: string[] } {
  const sel = selectFigureRows(lb);
  // Every release figure is a hero/paper figure: refuse up front without a ranked xsr_v6_* row.
  requireHero(sel.ranked);
  const out: BuiltFigure[] = [];
  const fns = { hero: heroFigure, energy: energyFigure, breakdown: breakdownFigure, heldout: heldoutFigure, first_audio: firstAudioFigure };
  for (const key of which) {
    for (const tn of themes) {
      const f = fns[key]({ rows: sel.ranked, theme: THEMES[tn], synthetic: lb.synthetic });
      out.push({ ...f, theme: tn, stem: `v6_${f.name}_${tn}` });
    }
  }
  return { figures: out, droppedLegacy: sel.droppedLegacy.map((r) => r.engineId) };
}
