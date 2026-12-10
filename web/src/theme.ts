// Palette and type for the figures. Hues come from the dataviz skill's validated default palette
// (blue / orange / green / aqua / magenta slots); XSR takes the paper's house orange. Both themes
// were run through validate_palette.js: all CVD and normal-vision separation gates pass.

export type ThemeName = "light" | "dark";

export interface Theme {
  name: ThemeName;
  surface: string;
  ink: string;
  ink2: string;
  grid: string;
  axis: string;
  /** XSR v6 emphasis. */
  xsr: string;
  /** Every other system. */
  oss: string;
  /** Human reference band. */
  human: string;
  /** Pillar hues, in stacking order: vocoder hygiene, physiology, perceptual. */
  pillars: readonly [string, string, string];
}

export const THEMES: Record<ThemeName, Theme> = {
  light: {
    name: "light",
    surface: "#ffffff",
    ink: "#191919",
    ink2: "#595959",
    grid: "#e7e7e7",
    axis: "#b3b3b3",
    xsr: "#d9480f",
    oss: "#257de0",
    human: "#008a17",
    pillars: ["#00b894", "#257de0", "#ee7fac"],
  },
  dark: {
    name: "dark",
    surface: "#191919",
    ink: "#efefef",
    ink2: "#a8a8a8",
    grid: "#303030",
    axis: "#5a5a5a",
    xsr: "#f47230",
    oss: "#338ced",
    human: "#0aac23",
    pillars: ["#00a888", "#338ced", "#e24d8b"],
  },
};

/** Generic stack: no brand font is assumed to be installed. */
export const FONT_STACK = "Helvetica Neue, Helvetica, Arial, Liberation Sans, Nimbus Sans, sans-serif";
