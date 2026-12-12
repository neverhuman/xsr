// Usage: node src/cli.ts build [--input FILE] [--out DIR] [--only hero,energy,...] [--pdf] [--png-dir DIR] [--png-width N] [--page FILE | --page-only]
//        node src/cli.ts build --readme [--input FILE] [--preview] [--speed-host MODEL] [--readme-root DIR]
//   --readme writes exactly the release hero files under <root> (default: the repo):
//     docs/images/xsr_v6_hero_superloss_vs_speed_{dark,light}.{svg,png}   (PNG 2400 px wide)
//     docs/paper/figures/v6_hero_superloss_speed.pdf                      (light theme, vector)
//   Both are the Kestrel layout (src/figures/kestrel.ts): one scatter on one machine's speed axis, the release row a
//   starred callout, at most four competitors named. The dense every-system hero stays in `build` (docs/plots/v6).
//   --selection-decision FILE names the certified release row (required before the title makes any claim).
//   --preview draws the pre-release hero (only when no ranked xsr_v6 row exists); --speed-host picks the CPU axis machine.
//        node src/cli.ts readme-table [--input FILE] [--readme FILE] [--selection-decision FILE] [--check]
//   rewrites the ranked leaderboard between the V6_LEADERBOARD markers in README.md; --check only verifies it is current.
// Fails closed (exit 2) before writing anything if any rule is violated.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { FailClosedError, loadClipsDir, parseLeaderboard, parseSelectionDecision } from "./loader.ts";
import { ALL_FIGURES, buildFigures, buildKestrel } from "./figures/index.ts";
import type { BuildOptions, FigureKey } from "./figures/index.ts";
import type { ThemeName } from "./theme.ts";
import { renderLeaderboardPage } from "./page.ts";
import { toInlineSvg } from "./chart.ts";
import { renderReadmeTable, spliceReadme } from "./readme.ts";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

function arg(name: string, argv: readonly string[]): string | undefined {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
}

function rsvg(args: readonly string[], input?: string): void {
  const r = spawnSync("rsvg-convert", args, { env: { ...process.env, SOURCE_DATE_EPOCH: "0" }, encoding: "utf8", ...(input !== undefined ? { input } : {}) });
  if (r.error || r.status !== 0) {
    throw new FailClosedError("rsvg", `rsvg-convert ${args.join(" ")} failed: ${r.error?.message ?? r.stderr}`);
  }
}

function claimBuildOpts(argv: readonly string[], input: string): BuildOptions {
  const speedHost = arg("speed-host", argv);
  const selPath = arg("selection-decision", argv);
  const selectedEngineId = selPath ? parseSelectionDecision(readFileSync(resolve(selPath), "utf8")) : null;
  const interimArg = arg("interim-ids", argv);
  const interimIds = interimArg ? new Set(interimArg.split(",").map((s) => s.trim()).filter(Boolean)) : null;
  const explicitClipsDir = arg("clips-dir", argv);
  const defaultClipsDir = resolve(dirname(input), "../engines");
  const clipsDir = explicitClipsDir ? resolve(explicitClipsDir) : existsSync(defaultClipsDir) ? defaultClipsDir : null;
  const clipsByEngine = clipsDir ? loadClipsDir(clipsDir) : null;
  return {
    preview: argv.includes("--preview"),
    ...(speedHost !== undefined ? { speedHost } : {}),
    selectedEngineId,
    // RT-60 m2: CLI requires explicit --selection-decision before awarding any headline claim to an xsr_v6_* row
    requireSelectionDecision: true,
    ...(interimIds ? { interimIds } : {}),
    ...(clipsByEngine && clipsByEngine.size > 0 ? { clipsByEngine } : {}),
  };
}

function readmeBuild(argv: readonly string[]): void {
  const input = resolve(arg("input", argv) ?? `${repo}/benchmarks/v6/summary/leaderboard_v6_superloss.json`);
  const root = resolve(arg("readme-root", argv) ?? repo);
  const lb = parseLeaderboard(readFileSync(input, "utf8"));
  if (lb.synthetic && !relative(`${repo}/docs`, `${root}/docs`).startsWith("..") && root === repo) {
    throw new FailClosedError("synthetic", "input is a synthetic fixture: refusing to write into docs/. Pass --readme-root elsewhere.");
  }
  const bOpts = claimBuildOpts(argv, input);
  // The README hero and the paper's Figure 1 are the Kestrel layout: one scatter, the release row starred.
  // Build everything in memory first, then write: all-or-nothing.
  const readme = (["dark", "light"] as const).map((th) => buildKestrel(lb, th, bOpts));
  const paper = buildKestrel(lb, "light", bOpts, true);
  const imgDir = `${root}/docs/images`;
  const figDir = `${root}/docs/paper/figures`;
  mkdirSync(imgDir, { recursive: true });
  mkdirSync(figDir, { recursive: true });
  for (const f of readme) {
    const stem = `${imgDir}/xsr_v6_hero_superloss_vs_speed_${f.theme}`;
    writeFileSync(`${stem}.svg`, f.svg);
    rsvg(["-f", "png", "-w", arg("png-width", argv) ?? "2400", "-o", `${stem}.png`, `${stem}.svg`]);
    console.log(`wrote ${stem}.svg and .png`);
  }
  rsvg(["-f", "pdf", "-o", `${figDir}/v6_hero_superloss_speed.pdf`], paper.svg);
  console.log(`wrote ${figDir}/v6_hero_superloss_speed.pdf (paper variant)`);
  const r = readme[0] as (typeof readme)[number];
  console.log(`title (${r.titleKind}): ${r.svg.match(/<title[^>]*>([^<]*)</)?.[1] ?? ""}`);
  console.log(r.release ? `star: ${r.release.engineId} rank ${r.rank} of ${r.rankOf}` : `preview: no release row; ${r.rankOf - 1} ranked systems`);
}

function readmeTable(argv: readonly string[]): void {
  const input = resolve(arg("input", argv) ?? `${repo}/benchmarks/v6/summary/leaderboard_v6_superloss.json`);
  const readmePath = resolve(arg("readme", argv) ?? `${repo}/README.md`);
  const lb = parseLeaderboard(readFileSync(input, "utf8"));
  if (lb.synthetic && readmePath === resolve(`${repo}/README.md`)) {
    throw new FailClosedError("synthetic", "input is a synthetic fixture: refusing to write the repository README. Pass --readme elsewhere.");
  }
  const selPath = arg("selection-decision", argv);
  const releaseEngineId = selPath ? parseSelectionDecision(readFileSync(resolve(selPath), "utf8")) : null;
  const table = renderReadmeTable(lb, { releaseEngineId });
  const before = readFileSync(readmePath, "utf8");
  const after = spliceReadme(before, table.markdown);
  if (argv.includes("--check")) {
    if (after !== before) throw new FailClosedError("readme-stale", `${readmePath}: leaderboard table is not current; run node src/cli.ts readme-table`);
    console.log(`${readmePath}: leaderboard table is current (${table.ranked} ranked systems, ${table.humans} human rows)`);
    return;
  }
  writeFileSync(readmePath, after);
  console.log(`wrote ${table.ranked} ranked systems and ${table.humans} human rows to ${readmePath}; ${table.pending.length} rows still being scored`);
}

function main(argv: readonly string[]): void {
  if (argv[0] === "readme-table") return readmeTable(argv);
  if (argv[0] !== "build") throw new FailClosedError("usage", "usage: node src/cli.ts build [--input F] [--out D] [--only a,b] [--pdf] [--png-dir D] [--png-width N] [--page F|--page-only] | readme-table [--input F] [--readme F] [--selection-decision F] [--check]");
  if (argv.includes("--readme")) return readmeBuild(argv);
  const preview = argv.includes("--preview");
  if (preview && !argv.includes("--only")) throw new FailClosedError("usage", "--preview draws the hero only: pass --only hero (and --page-only is not allowed)");
  const input = resolve(arg("input", argv) ?? `${repo}/benchmarks/v6/summary/leaderboard_v6_superloss.json`);
  const out = resolve(arg("out", argv) ?? `${repo}/docs/plots/v6`);
  const pagePath = resolve(arg("page", argv) ?? `${repo}/docs/leaderboard/index.html`);
  const pageOnly = argv.includes("--page-only");
  const only = (arg("only", argv)?.split(",") ?? ALL_FIGURES) as FigureKey[];
  for (const k of only) if (!ALL_FIGURES.includes(k)) throw new FailClosedError("usage", `unknown figure "${k}"; choose from ${ALL_FIGURES.join(", ")}`);

  const lb = parseLeaderboard(readFileSync(input, "utf8"));
  const inRepoDocs = (p: string): boolean => !relative(`${repo}/docs`, p).startsWith("..");
  if (lb.synthetic && (inRepoDocs(out) || inRepoDocs(pagePath))) {
    throw new FailClosedError("synthetic", "input is a synthetic fixture: refusing to write into docs/. Pass --out and --page elsewhere.");
  }
  // Build everything in memory first: all-or-nothing.
  const themes = (arg("themes", argv)?.split(",") ?? ["light", "dark"]) as ThemeName[];
  const bOpts = claimBuildOpts(argv, input);
  const built = pageOnly ? null : buildFigures(lb, only, themes, bOpts);
  if (preview && pageOnly) throw new FailClosedError("usage", "--preview never writes the leaderboard page");

  // Inline copies of the hero in the page (no namespace attribute: it would be a network-looking string).
  let hero: { light: string; dark: string } | null = null;
  if (built && !preview) {
    const inline = buildFigures(lb, ["hero"], ["light", "dark"], bOpts).figures;
    const pick = (th: string): string => (inline.find((f) => f.theme === th) as { svg: string }).svg;
    hero = { light: toInlineSvg(pick("light")), dark: toInlineSvg(pick("dark")) };
  }
  const page = preview ? "" : renderLeaderboardPage(lb, { hero });

  if (built) {
    for (const f of built.figures) {
      if (f.unplaced.length > 0 && argv.includes("--allow-unplaced") && f.theme === "light") console.log(`warn ${f.name}: unplaced labels: ${f.unplaced.join(", ")}`);
      if (f.unplaced.length > 0 && !argv.includes("--allow-unplaced")) throw new FailClosedError("labels", `${f.stem}: could not place labels for ${f.unplaced.join(", ")}`);
    }
    mkdirSync(out, { recursive: true });
    const pngDir = arg("png-dir", argv);
    if (pngDir) mkdirSync(resolve(pngDir), { recursive: true });
    for (const f of built.figures) {
      const svgPath = `${out}/${f.stem}.svg`;
      writeFileSync(svgPath, f.svg);
      if (argv.includes("--pdf") && f.theme === "light") rsvg(["-f", "pdf", "-o", `${out}/${f.stem}.pdf`, svgPath]);
      if (pngDir) rsvg(["-f", "png", "-w", arg("png-width", argv) ?? "1920", "-o", `${resolve(pngDir)}/${f.stem}.png`, svgPath]);
      for (const o of f.omitted) if (f.theme === "light") console.log(`note ${f.name}: omitted ${o}`);
    }
    if (built.droppedLegacy.length > 0) console.log(`note: kept off figures (legacy XSR): ${built.droppedLegacy.join(", ")}`);
    console.log(`wrote ${built.figures.length} figures to ${out}`);
  }
  if (!preview) {
    mkdirSync(dirname(pagePath), { recursive: true });
    writeFileSync(pagePath, page);
    console.log(`wrote ${pagePath}`);
  }
}

try {
  main(process.argv.slice(2));
} catch (err) {
  if (err instanceof FailClosedError) {
    console.error(`error: ${err.message}`);
    process.exit(2);
  }
  throw err;
}
