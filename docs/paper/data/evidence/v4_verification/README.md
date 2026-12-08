# Independent verification of the shipped v4.0.0 bundle

Re-measurement of `models/xsr-v4.0.0-jenny-48k` against `models/xsr-v3.0.0-jenny-48k` and the Jenny
recordings, with one scorer per metric for every column. Summarised in the README section
"Independent verification of the shipped v4.0.0 bundle" and in the white paper
(`sec:v4_verification`, table `tab:v4_verification`).

## How the audio was made

- Binary: release `xsr` CLI built from `09cdac5` (the v4.0.0 code on `main`), x86-64.
- Renderer: `scripts/render_bundle_cli.py` (`--seeds N`, seed of take *s* = `1000*s + n + 1`).
  Sentences use `xsr speak --text`; passages use `xsr speak --stdin` so paragraph breaks reach the front end.
- Inputs (`manifests/`):
  - `manifest_test.jsonl` — test-153 (`seq_id` 18500–18749, recipe text); v4 3 seeds, v3 2 seeds.
  - `manifest_dev.jsonl` — dev-237 (song lyrics, a few recipe lines); v4 1 seed.
  - `manifest_spread.jsonl` / `items_spread.json` — 304 sentences: 38 runs of 8 consecutive sentences spread
    evenly over the corpus (novels, news, legal, transcripts, chat, lyrics, recipes). These sentences are in
    the training split of v3 and v4, so they measure seen text across genres.
  - `manifest_passages.jsonl` / `items_passages.json` — the same 38 runs as two-paragraph passages.

## Scorers

| Metric | Command | Files |
|---|---|---|
| UTMOS22 | `score_dir.py` of the 2026-12-05 gap study | `mos/*.jsonl` |
| WER / CER | `scripts/eval_v4_wer.py` (Whisper-large-v3-turbo, repository normaliser) | `wer_test.json`, `wer_spread.json`, `wer_passages.json`, `*.log` |
| 46 audio descriptors | `scripts/eval_v4_descriptors.py` (`xsr.hsi_v4` descriptors; each system against the recordings of the same item; limit = 95th percentile of recording-vs-recording distances) | `descriptors_test.json`, `descriptors_test.log` |
| Reading suite | `scripts/eval_semiotic_v4.py` (1,099 cases, whole phone sequence, Python and Rust) | `semiotic_v4_main09cdac5.json` |
| Pauses in passages | `scripts/eval_v4_pause_stats.py ROOT v3_passages_stdin v4_passages_stdin` (`THR=45` and `THR=35`) | `pause_stats_passages*.json` |
| Cross-seed F0 correlation | `scripts/eval_v4_seed_corr.py v4=DIR_S0,DIR_S1,DIR_S2 v3=DIR_S0,DIR_S1` | numbers in `summary.json` |
| Speed | `xsr bench`, pinned to one AMD Zen 2 core (core 77), same text, 3 runs per bundle | `bench/` |

`summary.json` collects every number quoted in the README, CHANGELOG and paper, with the file it comes from.

## Not covered

- Apple M3 Ultra speed, TTFA and power, and the cross-ISA hash (no ARM machine was used here).
- INT8-vs-FP32 tax and the DiLoCo numbers (no FP32 v4 bundle is shipped).
- `dev-20` (the receipt's 20-item subset); dev-237 was scored for v4 only.
- Listening tests.
