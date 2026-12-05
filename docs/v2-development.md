# XSR v2 development

The native profile uses mono 24,000 Hz audio, a 256-sample hop, a 1,024-point FFT, a 1,024-sample periodic Hann window, and 100 mel bins. The four-frame acoustic pack runs at 23.4375 Hz and the vocoder runs at 93.75 Hz. `VOCOS_V2_24K` uses eight 320-wide ConvNeXt blocks, one frame of lookahead, and an FP32 complex spectral projection.

## Bundles and playback

A native release bundle uses `xsr.bundle/v2`. The manifest covers the audio geometry, catalog, and any provenance in the bundle. Use a catalog JSON object with a `default` voice ID and a `voices` array. Each entry has a stable `id`, a display `name`, and a `speaker` embedding row. Use `--voice ID` with v2 and `--speaker N` with v1.

```sh
python -m xsr.export --e2e-ckpt pilot.pt --lexicon lexicon.tsv \
  --voice-catalog voices.json --provenance provenance.json --out candidate-fp32
xsr prepare-int8 --in candidate-fp32 --out candidate-int8
xsr verify --model candidate-int8
xsr stream --model candidate-int8 --voice ID --text 'Did you hear that?' -o reply.wav
```

`stream --raw-pcm` emits mono signed 16-bit little-endian samples at the model's native sample rate. Read the rate from `arch.json` under `vocos.sample_rate`, using 16,000 Hz for a legacy bundle that omits the field. `--stdin` treats each line as space-separated text. `--stdin-deltas` accepts one JSON string per line and preserves exact whitespace and split tokens. `--telemetry-stderr` adds a summary with sample rate, time to first committed text, time to first nonempty PCM, and energy-defined onset.

A signed-off v2 release can be installed with `install-release.sh --tag v2.0.0 --with-bin`. The v2 install goes to `~/.local/share/xsr/model-v2`. An unqualified install still selects the published v1.1 release.

## Pilot and measurement

Use the same prompt manifest, seed, corpus selection, chunk schedule, speed, and opening-silence cap across each ablation. Supply the same UID list to cache preparation, acoustic training, vocoder training, and end-to-end training. For native training, run `scripts/audit_studio_24k.py` first and use matching native forced alignments for the selected IDs. Use the training split to compute CMVN. The audit reports SHA-256, decoded duration, transcript availability, exact audio duplicates, and sampled high-frequency energy for local LibriTTS-R shards. Audit the Hi-Fi TTS data and verify cross-corpus overlap before adding it to the training pool.

Use `scripts/freeze_v2_pilot.py` to pin decoded audio hashes, transcripts and split membership. `scripts/prep_v2_pilot_16k.py` resamples just the frozen train IDs, preserves the seed's speaker mapping and computes CMVN from the converted train audio. With `--stage-mfa`, it also emits WAV and LAB pairs for the independent aligner. Pack the resulting MFA JSON with `scripts/check_v2_alignment.py pack-mfa`. Attach the alignment, CMVN, train IDs and conversion receipt to the frozen inventory before launching.

`scripts/run_v2_pilot.py` prepares the three 16 kHz trials from the same named training checkpoint with the released audio geometry. All three preserve punctuation, use voiced F0 supervision and replay the same crop draws. One deterministic prefetch worker preserves batch order. The 48-frame crop and 48-frame history also fit the shortest one-second pilot recordings. The retrained control uses the original vocoder input convolution. The other variants add three conditioning channels, with free-running training enabled for the third. The conditioned models default to reference conditioning for the first 20% of updates, mixed conditioning in the middle, and predicted conditioning in the final 20%. Free-running training uses the production `4,8,16` schedule for waveform adversarial and content losses. Reconstruction, feature matching, and the optional WavLM loss use aligned crops.

The pilot launcher enables QAT and exports verified Rust INT8 bundles at updates 2,000 and 10,000. Use `--dry-run` to validate the pinned input hashes and show the three commands. Select finalists on held-out development data and reserve the locked prompts and blinded listening panel for release measurements.

The optional `--ripple-weight` and `--naturalness-weight` losses use the research snapshot at `491381dfeba207b4fc62cc86bb65d703758e08d4` in `feat/naturalness-exposure` as their starting point. The source `models/acoustic.py` SHA-256 was `9b9a474962cae4732cb51790663cf1fc63ddf1c4295559eec9c748a004efacb0`. The integrated losses measure voiced high-band curvature at the same frequency for both profiles and supervise the relative F0 contour and quiet internal frames.

Build the CPU aligner from `tools/jsr-bridge`. Use `scripts/check_v2_alignment.py stage` to freeze the 200-clip native panel, align it with JSR and independent MFA, then run the `compare` command on both results. On a failure, use the independent phone boundaries for training. The optional JSR target projection requires a passing and reviewed report. It interpolates the frozen encoder targets at native acoustic pack centers using timestamps in seconds and stays in the trainer.

`scripts/diagnose_quality_matrix.py --matched-manifest` reads the exact natural audio, transcripts and speaker rows for the 192-utterance study. Supply `--mfa` for aligned durations, `--hop-strata` for voiced and F0-stratified artifact measurements, and `--rust-bin` with `--rust-bundle` for the actual export. Its report carries all three native and fixed 100/200/300 Hz hop harmonics by stratum. `--out-wavs` saves listening samples for each rendering.

Use `scripts/bench_v2.py` with the locked latency prompts and ten pairs for each whole-text and paced mode. It interleaves the two bundles on the instrumented runtime and optionally invokes the published v1.1 binary alongside them. The older binary provides a rounded throughput and first-poll time. Use `--profile --playback-rate 48000` in a separate run for first-chunk acoustic and vocoder work, spectral projection, iSTFT, and resampling. The JSON wall-onset estimate assumes continuous playback from the first PCM chunk. Device onset requires a timed loopback measurement on the selected route.

Use `scripts/diagnose_delivery.py` to compare whole-text and paced input on a development panel and record phone durations, phrase-final pitch, pauses, and pitch resets. Use `scripts/prepare_v2_listening.py` for randomized, loudness-matched pairs, then `scripts/score_v2_listening.py` for the screened listener votes, separate ratings, and crossed listener/prompt confidence interval. Use `scripts/score_competitor_wer.py --require-complete --primary-revision` with the pinned Whisper Turbo revision for the neutral WER screen.

## Baseline provenance

The published v1.1 archive matches the local `xsr_s_mr_v1_1_0_int8` reference. The source anchor is `491381d`. The published archives were verified against `SHA256SUMS.txt`. The PCM check used speaker 0, speed 1, schedule `4,8,16`, an uncapped opening-silence setting, and “Wait, really? I thought you said forty-two.” It produced WAV SHA-256 `ea4ff4d39c23879448d5a484edd521e6804ca62d221a0b1d219500252669dacb` on Zen 2 and M3 Ultra using both the release binary and the rebuilt runtime. [Published v1.1 assets](https://github.com/neverhuman/xsr/releases/expanded_assets/v1.1.0)

Re-exporting `e2e_v11_soup.pt` produced acoustic and vocoder INT8 SHA-256 values starting `218ffdd55cb465c4` and `37f2413aa8c4774e`. The published tensors start `3f2159cd41753c05` and `b70c079c8180e7b`. Use the official INT8 bundle as the release reference. Identify experiments with the soup checkpoint by its actual name.

The 320-wide profiling fixture has untrained native spectral weights. Its PCM hash matched across AVX2, scalar, and NEON for the fixed prompt. Use the fixture for runtime checks and profiling only. The training, listening, M4 Max, and device-loopback gates require a trained candidate and the corresponding test resources.

The small matched-identity diagnostic on three recordings from speaker 374 measured a 7.13 dB mean worst-hop line on the recordings and 16.39 dB on the official INT8 synthesis. Copy synthesis from the named soup checkpoint scored 13.97 dB in FP32 and 14.00 dB in simulated INT8. The recordings came from one training chapter.

On xbabe0, the instrumented runtime ran two paired trials per published latency prompt. The 320-wide profiling fixture delivered 34.93× pooled throughput on short turns versus 30.24× for the incumbent bundle. Short-turn p95 compute TTFB moved from 8.01 ms to 8.26 ms. Long-form pooled throughput moved from 26.73× to 30.97×. The short-turn result leaves the onset gate open.

The M3 Ultra experiment kept the runtime's existing `sdot` path. An experimental `smmla` path with in-kernel repacking produced identical PCM for the fixed prompt and took more median CPU time for both test widths across short replies, questions, and paragraphs.

## Integration receipts

- The three release archives passed the published checksums. The rebuilt Linux and M3 Ultra runtimes reproduced the v1.1 golden WAV byte for byte. The 320-wide native fixture produced the same WAV hash on scalar, AVX2, and NEON. The separately identified `e2e_v11_soup.pt` development seed has SHA-256 `7c1badf904a4179583dfe6b2f3c69800625108805fc025f593452b6898e17222`.
- The 16 kHz pilot contains 12,391 clips from 1,086 speakers and 72,000.4 seconds of source audio. The original audit's ID lists were applied to the replica on xbabe4 after the original storage copy returned a different shard hash. The replica receipt records its shard hashes and the decoded audio hash of every selected clip. Training, held-out chapters, and held-out speakers are disjoint by the audited split rules. The converted data has train-only CMVN and independently forced phone alignments for all 12,391 clips. MFA 3.4.5 used the English US ARPA dictionary and acoustic model, with a wider-beam retry for 11 utterances. [Frozen manifest](/tmp/xsr-v2-integration/pilot-16k/training-manifest.json)
- On xbabe0, the Rust aligner produced output for all 200 native clips. MFA produced 200 independent alignments. Only 34 clips had the same phone sequence. Their median boundary disagreement was 2.38 native frames and p95 was 8.40. Inspection of the five largest differences found several JSR phone ends inside sustained vowels or frication. The pilot uses MFA alignments and the JSR encoder target ablation remains gated. [Alignment receipt](/tmp/xsr-v2-integration/native-alignment/report-xbabe0-mfa.json) · [Boundary plots](/tmp/xsr-v2-integration/native-alignment/largest-boundaries.png)
- In the 192-utterance matched ablation, mean worst-hop prominence was 8.32 dB for natural speech, 15.21 dB for soup FP32 with reference-mel copy synthesis, 19.90 dB for soup FP32 with reference durations, 20.61 dB for free-running soup FP32, and 17.90 dB for the published Rust INT8 bundle. Reference mel recovered part of the deficit and the copy synthesis still had prominent hop lines. The recipe therefore prioritizes the vocoder in the first matched pilot. [Matched diagnostic](/tmp/xsr-v2-integration/matched-partitions/summary.json)
- Raw streaming now reuses its PCM serialization buffer and measures onset with a bounded PCM buffer. On the 24 kHz fixture, the 213-second run with raw output and telemetry used 73,576 KiB peak RSS, down from 84,840 KiB. The WAV export path retained the full utterance and reached 95,468 KiB in the smoke check. [Raw streaming receipt](/tmp/xsr-v2-integration/parity/raw-telemetry-rss.json)
- A balanced 24-speaker native dev panel gave the 2,000-update harmonic-source copy synthesis 0.610 high-band mel ripple versus 0.676 for the reference. Mean worst-hop prominence was 8.00 versus 6.15 dB. The experiment used reference mel and F0. The LibriTTS-R-only run resumed from update 4,000 after a loader failure and reached update 4,800 before stopping again. The clean checkpoints at updates 2,000, 3,000 and 4,000 are preserved on xbabe4. The subsequent xbabe4 experiments include Expresso and are outside the pilot and release lineage. [Copy-synthesis receipt](/tmp/xsr-v2-integration/hns-copy/eval_summary.json)
