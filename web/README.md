# web/ — release figures and the static leaderboard page

TypeScript, no runtime dependencies. Node 26 runs the `.ts` files directly (type stripping), so
there is no build step and no enums, namespaces or parameter properties. `typescript` and
`@types/node` are dev dependencies used only by `tsc --noEmit`.

```
just figures     # leaderboard JSON -> docs/plots/v6/*.svg, *.pdf and docs/leaderboard/index.html
just test-web    # tsc --noEmit + node --test
```

Setup: `web/node_modules` is a symlink to a directory on the external disk (the root disk is
nearly full) and is gitignored. Install with `npm_config_cache=<dir on /mnt> npm install`, then put
the symlink back if npm replaced it with a real directory. The `.bin` shims cannot be created on that
filesystem, so scripts call `node node_modules/typescript/bin/tsc` directly.

## Usage

```
node src/cli.ts build [--input FILE] [--out DIR] [--page FILE | --page-only]
                      [--only hero,energy,breakdown,heldout,first_audio] [--themes light,dark]
                      [--pdf] [--png-dir DIR] [--png-width N] [--allow-unplaced]
```

Defaults: input `benchmarks/v6/summary/leaderboard_v6_superloss.json`, output `docs/plots/v6/`,
page `docs/leaderboard/index.html`. Everything is built in memory first; on any rule violation the
process exits 2 and writes nothing. `--pdf` converts the light SVGs with `rsvg-convert` (PDF output
is byte-reproducible: `SOURCE_DATE_EPOCH=0`). `--png-dir` writes previews. `--allow-unplaced` is for
looking at a figure whose required labels do not fit; never use it for a release.

Output is deterministic: no timestamps, no randomness, coordinates rounded to 2 decimals, fonts
given as a generic stack (`Helvetica Neue, Helvetica, Arial, Liberation Sans, Nimbus Sans, sans-serif`).

## README leaderboard table

```
node src/cli.ts readme-table [--input FILE] [--readme FILE] [--selection-decision FILE] [--check]
```

Rewrites the block between `<!-- V6_LEADERBOARD:BEGIN … -->` and `<!-- V6_LEADERBOARD:END -->` in the
repository `README.md` from the compiled leaderboard: every ranked row sorted by composite, human
corpora listed in place and unnumbered, XSR v6 rows in bold, raw UTMOS and WER beside the held-out
sub-score (RT-58), and each speed with the machine it was measured on (RT-51). Rows still being
scored are named under the table. With `--selection-decision FILE`, only the certified release row is numbered and bold;
other XSR v6 rows print unnumbered as earlier releases. `--check` exits 2 when the README table is stale. A synthetic
fixture is refused as input for the repository README. Tests: `tests/readme.test.ts`.

## Fail-closed rules (each has a test in `tests/loader.test.ts` / `tests/cli.test.ts`)

1. `formula_version` must be `xsr.hpl_v6_superloss/v3` and `formula_version_sha256` must be
   `2265d628...f959`; `formula_weights` must equal the pinned /v3 weights. Ranked rows must carry the same pin.
2. A hero/paper figure needs at least one **ranked** `xsr_v6_*` row.
3. Every ranked row needs `composite_ci95` (and `heldout_ci95` when it has a held-out score), all 11
   terms, and `scoring_mode == waveform_measured`. No zero substitution for missing terms.
4. Rows whose id is `xsr_v3_*`, `xsr_v4_*`, `xsr_v5_*` (or any XSR row that is not `xsr_v6_*`) are
   dropped before drawing, and every figure builder throws if handed one anyway.
5. An energy value without an `energy_method` is refused (unknown provenance).
6. Input with `synthetic_fixture: true` (the test fixtures) is watermarked on every figure and
   refused as input when the output would land in `docs/`.

## Figures (`v6_<name>_<light|dark>.svg`)

Encoding conventions shared by all: lower is better; humans are a shaded **band** (range of the human
corpora), never a marker; XSR v6 is orange, larger and bold-labelled, everything else blue; shape
carries hardware (circle = one CPU core, square = GPU/Metal); **filled = measured, hollow = modelled**;
whiskers are 95 % bootstrap CIs; a stepped line is the Pareto frontier of the point estimates; direct
labels with collision avoidance instead of a legend (required labels: XSR and frontier; others are left
off, never stacked, when the plot is too dense, and the figure says how many). Every marker has an SVG
`<title>` tooltip.

| file stem | what it shows |
|---|---|
| `hero_superloss_speed` | Super-Loss (up = better) against x real time on one core (log). GPU/Metal rows sit in a detached strip with their own x scale; rows without a speed measurement in a "no speed" column. |
| `energy_frontier` | Super-Loss against J per second of audio (log). Measured energy (`energy_j_per_audio_s` with a `measured*` `energy_method`) overrides the modelled value (assumed platform power / speed), which is drawn hollow. CPU and GPU share this axis. |
| `superloss_breakdown` | One stacked bar per ranked system, 11 term costs grouped in 3 pillars (hue = pillar, tone = term (the six physiology terms use three tones, plain then dotted), hatch = held-out term), humans on top, sorted by composite. |
| `heldout_companion` | Held-out sub-score (tile + UTMOS + WER) against the full composite with CIs on both axes, plus Spearman rho. None of the three is a training target, but UTMOS (SSL-feature matching) and WER (in-house CTC) are indirectly pressured, so this is a consistency check, not an independent one. |
| `first_audio` | Compute against audible time to first audio (dumbbell, log ms), grouped by hardware class. |

A score axis gets a marked compressed segment only when a gap of more than 2.5x separates a few
outliers from the bulk; otherwise it stays linear.

## PDF for the paper

`just figures` writes `v6_*_light.pdf` next to the SVGs (vector, fonts embedded). Include with
`\includegraphics[width=\linewidth]{../plots/v6/v6_hero_superloss_speed_light.pdf}`.

## Tests

`node --test tests/*.test.ts`: loader rules, scale/tick/label-placement units, golden hashes of every
fixture figure (`UPDATE_GOLDEN=1 node --test tests/figures.test.ts` after reviewing a render),
forbidden-engine-id and well-formedness checks, page contents and no-network checks, CLI exit codes,
PDF reproducibility. Fixtures in `tests/fixtures/` are **synthetic**; `make-large.ts` regenerates the 40-row one.

## Blind listening kit

```
node src/listening.ts kit --a DIR_A --b DIR_B --label-a xsr --label-b baseline --out listening.html
node src/listening.ts score answers_L1.json answers_L2.json
```

`kit` needs two directories of WAVs with identical file names and writes one static page that
references them by relative path (no audio is committed or embedded). The listener types a seed;
pair order and which side system A is on are derived from it (the page embeds the same
`assignTrials` code the tests exercise), each pair is answered Sample 1 / Sample 2 / no preference,
and the answers download as JSON (`xsr.listening/v1`, including the side mapping). `score` reports per listener and
pooled: share preferring A among decided trials, Wilson 95 % interval, exact two-sided sign test;
"no preference" answers are counted and excluded from the test. `tests/listening.test.ts` runs a dry run with
two planted-preference listeners and one null listener.
