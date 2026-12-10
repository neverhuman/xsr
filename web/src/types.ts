// Shared types for the XSR v6 web tooling. Type-only module: erased by Node's type stripping.

export type Category = "real_human" | "xsr" | "oss_cpu" | "oss_gpu" | "interim";
export type HardwareClass = "ground_truth" | "cpu_1core" | "gpu_cuda" | "gpu_metal";

export const TERM_IDS = [
  "term_tile",
  "term_env_clock",
  "term_cyc_clock",
  "term_glottal_micro",
  "term_onset_sharp",
  "term_pct_bandpass",
  "term_psht",
  "term_midband_sharp",
  "term_frication_air_mod",
  "term_utmos",
  "term_wer",
] as const;
export type TermId = (typeof TERM_IDS)[number];

export type PillarId = "clock" | "physiology" | "perceptual";

export interface TermInfo {
  id: TermId;
  label: string;
  pillar: PillarId;
  /** In the held-out sub-score. Not a training target, but not independent of training either; see `pressure`. */
  heldout: boolean;
  /** How training can still push on a held-out term (red-team ruling): never describe it as "untrained". */
  pressure: string | null;
  /** Pinned weight of the /v3 formula. */
  weight: number;
}

/** Pinned /v3 structure (README: Benchmark Term x hvo6 matrix). Order = stacking order. */
export const TERMS: readonly TermInfo[] = [
  { id: "term_tile", label: "4-7 kHz 8-PC tile", pillar: "clock", heldout: true, pressure: null, weight: 0.1 },
  { id: "term_env_clock", label: "1 ms envelope clock", pillar: "clock", heldout: false, pressure: null, weight: 0.08 },
  { id: "term_cyc_clock", label: "cyclic clock", pillar: "clock", heldout: false, pressure: null, weight: 0.06 },
  { id: "term_glottal_micro", label: "glottal micro-structure", pillar: "physiology", heldout: false, pressure: null, weight: 0.1 },
  { id: "term_onset_sharp", label: "burst onset sharpness", pillar: "physiology", heldout: false, pressure: null, weight: 0.08 },
  { id: "term_pct_bandpass", label: "bandpass PCT manifold", pillar: "physiology", heldout: false, pressure: null, weight: 0.1 },
  { id: "term_psht", label: "2-4 kHz harmonicity", pillar: "physiology", heldout: false, pressure: null, weight: 0.06 },
  { id: "term_midband_sharp", label: "mid-band cepstral sharpness", pillar: "physiology", heldout: false, pressure: null, weight: 0.06 },
  { id: "term_frication_air_mod", label: "frication / air modulation", pillar: "physiology", heldout: false, pressure: null, weight: 0.08 },
  { id: "term_utmos", label: "UTMOS22", pillar: "perceptual", heldout: true, pressure: "indirectly pressured (SSL-feature matching)", weight: 0.14 },
  { id: "term_wer", label: "Whisper WER", pillar: "perceptual", heldout: true, pressure: "indirectly pressured (in-house CTC)", weight: 0.14 },
];

export const PILLARS: readonly { id: PillarId; label: string; weight: number }[] = [
  { id: "clock", label: "Vocoder hygiene", weight: 0.24 },
  { id: "physiology", label: "Physiology", weight: 0.48 },
  { id: "perceptual", label: "Perceptual", weight: 0.28 },
];

export type Interval = readonly [number, number];

export interface Energy {
  /** Joules per second of generated audio. */
  jPerAudioS: number;
  /** measured: from a power meter / counter. modelled: assumed platform power / rtfx. */
  kind: "measured" | "modelled";
  /** `energy_method` for measured values, `economics_method` for modelled ones. */
  method: string;
  /** Assumed platform power (modelled only). */
  assumedPowerW: number | null;
}

export interface Row {
  engineId: string;
  displayName: string;
  category: Category;
  hardware: HardwareClass;
  ranked: boolean;
  /** Why a pending row is not ranked (scoring_mode + provenance note). */
  pendingReason: string | null;
  scoringMode: string;
  hostDevice: string;
  nativeSrHz: number;
  archiveSrHz: number;
  paramsM: number | null;

  composite: number | null;
  compositeCi: Interval | null;
  heldout: number | null;
  heldoutCi: Interval | null;
  terms: Record<TermId, number> | null;

  /** Median x real time on one core (measured). Null when not measured. */
  rtfx: number | null;
  /** Raw `performance.speed_host_cpu_model` (machine the speed was measured on). */
  speedHostCpuModel: string | null;
  speedProtocol: string | null;
  /** `provenance.git_sha` of the scorer run. */
  gitSha: string | null;
  /** `audio_format.n_utts`: clips scored. */
  nClips: number | null;
  computeTtfaMs: number | null;
  audibleTtfaMs: number | null;
  leadSilenceMs: number | null;
  energy: Energy | null;
  /** Modelled cloud cost, USD per 1M characters. */
  costUsdPer1MChars: number | null;
  economicsNote: string | null;

  utmos: number | null;
  werPct: number | null;
  /** Raw corpus-level hop-sweep 8-PC tile energy % from `tier_a_common_band.max_tile_8pc_hop_sweep_pct` (RT-60 B2). */
  rawTilePct: number | null;
  /** Explicit interim/non-release marker (e.g. Stage 2 dress-rehearsal row; never eligible for headline claim). */
  interim: boolean;
}

export interface ClipsBootstrapDraws {
  engineId: string;
  uidListSha256: string;
  seed: number;
  nBoot: number;
  compositeDraws: readonly number[];
  utmosDraws: readonly number[] | null;
  werPooledDraws: readonly number[] | null;
  tileMaxHopDraws: readonly number[] | null;
}

export interface Leaderboard {
  formulaVersion: string;
  formulaSha256: string;
  /** Test fixtures carry `synthetic_fixture: true`; figures from them are watermarked. */
  synthetic: boolean;
  rows: Row[];
}
