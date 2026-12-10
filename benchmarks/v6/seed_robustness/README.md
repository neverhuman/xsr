# Does v6.0.0 beat v5.0.0 at other seeds?

The release compared XSR v6.0.0 and v5.0.0 on `dev_clean100_cased` with both models rendered at the CLI default seed (no `--seed` flag). This folder repeats that comparison at two more seed sets, using the same prompts, bundles, binary and frozen scorer (`9518967`). `summary.json` holds every number below and the path of the receipt it came from.

| Seed set | Composite v6 / v5 | Held-out v6 / v5 | UTMOS22 v6 / v5 | WER % v6 / v5 | Onset rise20 ms v6 / v5 | 12 kHz air ridge dB v6 / v5 |
|---|---|---|---|---|---|---|
| CLI default (published) | **0.3711** / 0.3914 | **0.1797** / 0.1908 | **3.960** / 3.936 | **3.12** / 3.50 | **5.35** / 5.77 | **11.09** / 13.72 |
| `--seed 4000+i` | **0.3925** / 0.4031 | **0.1828** / 0.2261 | **3.953** / 3.926 | **3.02** / 3.92 | 5.76 / **5.71** | **10.73** / 13.53 |
| `--seed 9000+i` | 0.3993 / **0.3944** | **0.1948** / 0.2129 | **3.927** / 3.888 | 3.39 / **3.28** | 5.80 / **5.70** | **10.88** / 13.49 |
| v6 better in | 2 of 3 (mean −2.2 %) | **3 of 3** (mean −11.5 %) | **3 of 3** (mean +0.03) | 2 of 3 | 1 of 3 | **3 of 3** (mean −2.7 dB) |

Bold marks the better model in each cell; lower is better except for UTMOS22.

- **Held-out sub-score, UTMOS22, tile capture and the 12 kHz air ridge** favour v6.0.0 at every seed set tested.
- **The composite** favours v6.0.0 at two of three seed sets. The published 99.0 % of paired draws resamples clips at one seed, so it does not include seed-to-seed variation, which is about 0.02 composite on 100 clips here.
- **Onset rise20** favours v6.0.0 only at the default seed.

**Reproducing.** `xsr speak --model models/xsr-v{6,5}.0.0-jenny-48k --prec int8 --text "<prompt idx>" --seed <4000|9000>+idx -o <uid>.wav` over `docs/paper/data/prompts/dev_clean100_cased.json` in file order. Omit `--seed` for the default set. On `main` at `31fb739`, all 400 non-default clips and the default-seed clip `84-121123-0001` of both models are bit-identical to the scored audio.
