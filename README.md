# XSR v6.2 ("Kestrel") — Physiological-True Living Speech (Pure-Rust 48 kHz TTS)

**XSR v6.2.0 "Kestrel"** is a streaming text-to-speech system that runs native 48 kHz studio speech on one CPU core in 100% pure Rust (zero Python, ONNX, or BLAS runtime dependencies). Version 6 introduced an eight-family differentiable speech-production objective (`hvo6`) with a zero-gradient anti-Goodhart sentinel partition, and a sample-rate-fair benchmark calibrated on 40 held-out human speakers (`v6 Super-Loss`). v6.2.0 ships [`models/xsr-v6.2.0-jenny-48k`](models/xsr-v6.2.0-jenny-48k/): v6.1.0's networks, unchanged and with no new training, with the vocoder re-gridded from one 40 ms window per 10 ms frame to a 30 ms window and two 5 ms sub-hops. On the benchmark's 100 sentences it is lower than v6.1.0 at all three seed sets tested, on both the composite (mean `0.3429` vs `0.3660`) and the held-out sub-score (mean `0.1205` vs `0.1335`), with about the same UTMOS22 (mean `4.09` vs `4.07`) and lower WER (mean `3.07%` vs `3.30%`). It is slower: in paired sessions it ran at 0.863× (M3 Ultra) and 0.915× (3995WX) the speed of v6.1.0, which is still 61× and 27× real time on one core. On the 153-clip locked test, read once after selection, UTMOS22 is `4.134` (v6.1.0 `4.111`) and WER `4.00%` (v6.1.0 `4.09%`). On the 118-clip model-selection split it did not meet the rule fixed in advance (composite `0.4007` vs `0.3975`, inside the 95% interval; held-out `0.2091` vs `0.1609`; WER `5.05%` vs `4.30%`); it shipped under a non-inferiority rule the project owner adopted after seeing that result, which [is disclosed below](#what-is-new-in-v62). *(Naming note: "Kestrel" is the v6 model name for XSR; independent open-source projects also use the name Kestrel, including `mchen04/kestrel-tts` and Moondream Kestrel.)*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/xsr_v6_hero_superloss_vs_speed_dark.png">
  <img alt="v6 Super-Loss (up is closer to human speech) against speed on one core of an AMD Ryzen Threadripper PRO 3995WX. Grey dots are the open TTS systems timed on that CPU; a green band marks human recordings; XSR v6.2 Kestrel is the orange star at 27 times real time, rank 18 of 31 on Super-Loss." src="docs/images/xsr_v6_hero_superloss_vs_speed_light.png" width="900">
</picture>

*Lower Super-Loss is closer to human speech; farther right is faster. Speed is one core of one CPU (AMD Ryzen Threadripper PRO 3995WX, RT-51): Kestrel runs at **27.0× real time** there, 2.2× the next-fastest system timed on that CPU (Matcha-TTS, 12.5×), and at **61.4× real time** (9.65 ms compute TTFA, 0.0799 J per audio second) on one Apple M3 Ultra core. Systems timed on GPUs or other CPUs, or not timed, are in the [leaderboard](#the-v6-super-loss-leaderboard). Only the current XSR release is drawn (RT-7). The title and the rank are computed from the leaderboard; the figure is built by [`web/`](web/) (`cd web && node src/cli.ts build --readme --selection-decision ../benchmarks/v6/release/v6.2.0/selection_decision.json`).*

**Listen** (8 s, spoken at 1.25×, with sound; each word lights up as it is spoken):

https://github.com/user-attachments/assets/32cb2dd0-10b6-4efe-9a94-428d19d44575

> *"It's 6:45 on a rainy Tuesday morning, and the 7:10 train to Boston is running about twelve minutes late. Would you like me to read the next three stops?"*

The player above is an earlier release, XSR v6.0 Kestrel. The same sentence spoken by v6.2.0 is [`docs/samples/kestrel.mp4`](docs/samples/kestrel.mp4) (with its [frame](docs/samples/kestrel.png)). Both are from that text at `--speed 1.25`, on one CPU core, with no recording or editing. `xsr speak --model models/xsr-v6.2.0-jenny-48k --prec int8 --seed 1234 --speed 1.25 --text "$(cat docs/samples/kestrel.txt)" -o kestrel.wav --timestamps-json kestrel.json` reproduces the audio bit-exactly; `cd web && node src/sample.ts render --wav ../kestrel.wav --timings ../kestrel.json --out-dir ../docs/samples --name kestrel` draws the video from the word timings (`docs/samples/kestrel.mp4`).

**White paper:** [`docs/xsr-whitepaper.pdf`](docs/xsr-whitepaper.pdf) (built from [`docs/paper/`](docs/paper/) with `XSR_PAPER_FINAL=1 ./docs/paper/build.sh`).

---

## Results

### Final v6.2.0 ("Kestrel") scores

| Metric | **XSR v6.2.0 "Kestrel"** | XSR v6.1.0 | Human narrator, 48 kHz (153 other sentences†) |
| :--- | ---: | ---: | ---: |
| `v6 Super-Loss`, composite (lower is closer to human) | **0.3417** [0.3315, 0.3671] | 0.3669 [0.3591, 0.4011] | 0.0891 [0.0749, 0.1389] |
| Held-out sub-score (tile + UTMOS + WER) | **0.1102** [0.0931, 0.1534] | 0.1189 [0.1024, 0.1676] | 0.0011 [0, 0.0715] |
| UTMOS22 | **4.1107** | 4.0919 | 4.3718 |
| WER, Whisper-large-v3-turbo | **3.019%** | 3.125% | 3.515% |
| Onset `rise20` (detected stop releases / closure floor) | **5.08 ms** (162 / −61.0 dB) | 5.50 ms (161 / −60.7 dB) | 2.83 ms (253 / −64.3 dB) |
| `maxTile` 4–7 kHz | **23.82%** | 24.25% | 18.05% |
| 48 kHz Air 12 kHz ridge (outside composite) | 9.31 dB | **8.91 dB** | 4.62 dB |
| Locked test (`test_153`, read once after selection): UTMOS22 / WER | 4.134 / 3.996% | 4.111 / 4.092% | n/a |
| Speed, 1 core Apple M3 Ultra / 1 core 3995WX (paired sessions) | 61.4× RT / 27.0× RT | **71.2× RT / 29.5× RT** | n/a |
| Compute TTFA / audible TTFA, same sitting (M3 Ultra · 3995WX) | 9.65 / 59.0 ms · 22.17 / 70.8 ms | 9.54 / 59.9 ms · 21.77 / 74.7 ms | n/a |
| Measured energy (M3 Ultra `proc_pid_rusage` · 3995WX MSR) | 0.0799 J/s (12,516 h/kWh) · 0.3179 J/s (3,146 h/kWh) | **0.0667 J/s** · **0.2812 J/s** | n/a |
| Bundle size & 0-ULP parity (`AVX2=Scalar=Stream` on x86-64 glibc and musl, `NEON=Scalar=Stream` on M3 Ultra) | 58.2 MiB (10-sentence digest list `376ab226d11a…`, [eight runs](benchmarks/v6/release/v6.2.0/parity/parity.json)) | **57.2 MiB** (`73f4244ba9b8…`) | n/a |

Rendered at the CLI default seed. At seeds `4000+i` and `9000+i` v6.2.0 scores composite 0.3417 and 0.3453 (v6.1.0: 0.3690 and 0.3620), held-out 0.1291 and 0.1223 (0.1470 and 0.1345), UTMOS22 4.070 and 4.084 (4.056 and 4.058), and WER 3.125% and 3.072% (3.655% and 3.125%) ([three-seed table](benchmarks/v6/release/v6.2.0/selection_decision.json)). Speed and energy for both versions come from one A-B-A-B-A-B sitting per machine, counting only the sessions the harness marked valid ([receipts](benchmarks/v6/release/v6.2.0/speed/g4_summary.json)); the v6.1.0 column is that sitting, so it differs from v6.1.0's published 76.3× / 29.3×, measured on 2026-12-11. Audible TTFA is compute TTFA plus the median lead silence the scorer measured on these clips (51.4 ms; v6.1.0 53.8 ms), and the closure floor is the RT-46 companion of the rise time ([method](benchmarks/v6/release/v6.2.0/onset_companions.json)). The v6.1.0 row of the leaderboard keeps its published speed and TTFA (29.3×, 21.78 / 75.6 ms).

### The v6 Super-Loss leaderboard

Every row was scored by the frozen `/v3` scorer (commits `1b7d49e` and `9518967`, byte-equal on every scored field, RT-62; formula `xsr.hpl_v6_superloss/v3`, sha `2265d628c72a`). Systems read the same 100 LibriTTS-R `dev-clean` sentences. The Rust scorer (`xsr-score composite`) reproduces every composite exactly, and `--strict --require-ranked-humans` passes in both Python and Rust. Lower is closer to human speech; the interval is a clip-level 95% bootstrap. A held-out score of 0.000 means tile, UTMOS and WER are each at or beyond the three human anchors, so it does not rank systems against each other; the raw UTMOS, WER and tile columns are beside it. Speeds name the machine they were measured on and are not comparable across machines (RT-51). Earlier XSR releases are listed for reference and never drawn on the hero (RT-7); `xsr_v3_0_0` and `xsr_v4_0_0` are unscored.

<!-- V6_LEADERBOARD:BEGIN generated by web/src/readme.ts from benchmarks/v6/summary/leaderboard_v6_superloss.json; edit the generator, not this table -->
| # | System | v6 Super-Loss ↓ (95% CI) | Held-out ↓ | UTMOS22 ↑ | WER % ↓ | Tile % ↓ | Output | Speed, × real time (machine) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | Piper en_US-amy-medium (VITS, 22.05 kHz) | 0.059 (0.055–0.098) | 0.004 | 4.44 | 3.55 | 22.43 | 22.05 kHz | 9.52× (3995WX, 1 core) |
| 2 | Piper VITS lessac-medium (ONNX) | 0.086 (0.076–0.116) | 0.015 | 4.32 | 3.39 | 34.07 | 22.05 kHz | 18.4× (M4 Max, 1 core) |
|  | *Human recording: Jenny Studio L0 (48 kHz)* † | 0.089 (0.075–0.139) | 0.001 | 4.37 | 3.52 | 18.05 | 48 kHz | n/a |
| 3 | Spark-TTS 0.5B (BiCodec, 16 kHz) | 0.107 (0.080–0.138) | 0.016 | 4.32 | 2.81 | 23.71 | 16 kHz | not measured |
|  | *Human recording: HiFi-TTS test-clean (44.1 kHz)* | 0.115 (0.092–0.156) | 0.130 | 4.07 | 1.60 | 19.46 | 44.1 kHz | n/a |
| 4 | Coqui VITS-LJSpeech (22.05 kHz) | 0.120 (0.116–0.141) | 0.000 | 4.37 | 3.18 | 21.15 | 22.05 kHz | 1.52× (3995WX, 1 core) |
| 5 | Qwen3-TTS 0.6B (MLX Metal) | 0.128 (0.098–0.174) | 0.102 | 4.24 | 3.44 | 40.86 | 24 kHz | 4.41× (M4 Max, GPU) |
| 6 | Parler-TTS Mini v1 (DAC Codec, 44.1 kHz) | 0.133 (0.124–0.160) | 0.072 | 4.19 | 3.18 | 23.81 | 44.1 kHz | 0.009× (3995WX, 1 core) |
|  | *Human recording: LibriTTS-R dev-clean (24 kHz)* | 0.153 (0.142–0.178) | 0.042 | 4.26 | 1.55 | 22.03 | 24 kHz | n/a |
| 7 | VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz) | 0.157 (0.124–0.198) | 0.099 | 4.35 | 4.82 | 21.96 | 22.05 kHz | 1.28× (3995WX, 1 core) |
| 8 | Chatterbox 0.5B (Resemble AI, 24 kHz) | 0.162 (0.137–0.194) | 0.000 | 4.39 | 2.70 | 35.22 | 24 kHz | not measured |
| 9 | Piper en_US-ryan-high (VITS, 22.05 kHz) | 0.166 (0.110–0.269) | 0.165 | 4.31 | 5.46 | 29.59 | 22.05 kHz | 1.56× (3995WX, 1 core) |
| 10 | Kokoro-82M (INT8 ONNX CPU) | 0.220 (0.207–0.237) | 0.000 | 4.48 | 2.65 | 23.75 | 24 kHz | 4.67× (M4 Max, 1 core) |
| 11 | StyleTTS 2 (LJSpeech, 24 kHz) | 0.225 (0.212–0.240) | 0.000 | 4.45 | 2.54 | 24.14 | 24 kHz | not measured |
| 12 | Supertone Supertonic 3 (ONNX, 16k archive) | 0.257 (0.239–0.275) | 0.000 | 4.44 | 2.28 | 24.91 | 44.1 kHz | 3.19× (M4 Max, 1 core) |
| 13 | Phonon-31M (Q8 GGUF) | 0.260 (0.239–0.281) | 0.000 | 4.43 | 3.02 | 33.39 | 24 kHz | 35.9× (M4 Max, 1 core) |
| 14 | Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz) | 0.263 (0.252–0.289) | 0.257 | 3.79 | 3.39 | 20.58 | 22.05 kHz | 12.5× (3995WX, 1 core) |
| 15 | Kokoro-82M (FP32 RTX 4090 GPU) | 0.265 (0.250–0.295) | 0.000 | 4.51 | 2.60 | 28.83 | 24 kHz | 67.1× (RTX 4090, GPU) |
| 16 | Microsoft SpeechT5 + HiFi-GAN (16 kHz) | 0.283 (0.261–0.311) | 0.052 | 4.24 | 2.33 | 27.94 | 16 kHz | 0.74× (3995WX, 1 core) |
| 17 | Kokoro v1.0 Multi-Lang FP32 (Sherpa-ONNX, 24 kHz) | 0.333 (0.312–0.365) | 0.137 | 4.10 | 3.81 | 27.69 | 24 kHz | 1.13× (3995WX, 1 core) |
| 18 | **XSR v6.2 Kestrel (Pure-Rust INT8, 48 kHz)** | **0.342 (0.332–0.367)** | 0.110 | 4.11 | 3.02 | 23.82 | 48 kHz | 27× (3995WX, 1 core) |
| 19 | Zonos v0.1 transformer (Zyphra, 44.1 kHz) | 0.346 (0.307–0.394) | 0.225 | 4.03 | 4.55 | 25.20 | 44.1 kHz | not measured |
| 20 | Silero TTS v3_en (48 kHz) | 0.359 (0.344–0.396) | 0.374 | 3.59 | 3.44 | 38.87 | 48 kHz | 2.93× (3995WX, 1 core) |
|  | XSR v6.1 Kestrel (Pure-Rust INT8, 48 kHz) *(earlier XSR release: unnumbered, not drawn on the hero, RT-7)* | 0.367 (0.359–0.401) | 0.119 | 4.09 | 3.13 | 24.25 | 48 kHz | 29.3× (3995WX, 1 core) |
|  | XSR v6.0 Kestrel (Pure-Rust INT8, 48 kHz) *(earlier XSR release: unnumbered, not drawn on the hero, RT-7)* | 0.371 (0.359–0.394) | 0.180 | 3.96 | 3.13 | 24.11 | 48 kHz | 27.2× (3995WX, 1 core) |
|  | XSR v5.0.0 (Pure-Rust INT8, 48 kHz) *(earlier XSR release: unnumbered, not drawn on the hero, RT-7)* | 0.391 (0.383–0.415) | 0.191 | 3.94 | 3.50 | 24.56 | 48 kHz | 72× (M3 Ultra, 1 core) |
| 21 | Nano-Edge v23 (ONNX) | 0.393 (0.376–0.417) | 0.000 | 4.46 | 2.44 | 27.65 | 24 kHz | 226× (M4 Max, 1 core) |
| 22 | Facebook MMS-TTS eng (VITS, 16 kHz) | 0.410 (0.368–0.480) | 0.390 | 4.10 | 7.26 | 22.73 | 16 kHz | 1.79× (3995WX, 1 core) |
| 23 | VITS-VCTK (Sherpa-ONNX, 22.05 kHz) | 0.414 (0.376–0.470) | 0.424 | 4.06 | 7.47 | 33.21 | 22.05 kHz | 1.57× (3995WX, 1 core) |
| 24 | Kyutai Pocket-TTS (100M, 24 kHz) | 0.450 (0.426–0.482) | 0.000 | 4.36 | 2.33 | 30.27 | 24 kHz | 1.6× (3995WX, 1 core) |
| 25 | F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz) | 0.478 (0.457–0.500) | 0.000 | 4.38 | 2.54 | 19.73 | 24 kHz | 0.006× (3995WX, 1 core) |
| 26 | Soprano 1.1 80M (RTX 3090 GPU) | 0.479 (0.456–0.522) | 0.074 | 4.20 | 3.60 | 32.58 | 32 kHz | 2.91× (RTX 3090, GPU) |
| 27 | KittenTTS Nano 0.1 (ONNX) | 0.524 (0.503–0.547) | 0.294 | 3.81 | 2.97 | 40.38 | 24 kHz | 20.5× (M4 Max, 1 core) |
| 28 | Suno Bark Small (EnCodec LLM, 24 kHz) | 0.724 (0.670–0.786) | 0.768 | 3.48 | 8.47 | 32.54 | 24 kHz | 0.019× (3995WX, 1 core) |
| 29 | Pivo 1.4M (ONNX, 16 kHz) | 0.789 (0.754–0.813) | 0.369 | 4.32 | 2.38 | 64.05 | 16 kHz | 39.6× (M4 Max, 1 core) |
| 30 | eSpeak NG 1.52 (formant, 22.05 kHz) | 1.003 (0.973–1.043) | 1.254 | 1.96 | 5.56 | 27.09 | 22.05 kHz | not measured |
| 31 | MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz) | 1.348 (1.243–1.460) | 3.069 | 2.92 | 36.23 | 30.64 | 44.1 kHz | 1.08× (3995WX, 1 core) |

Being scored now, and added to this table when their receipts land: XSR v3.0.0 (Pure-Rust INT8, 48 kHz); XSR v4.0.0 (Pure-Rust INT8, 48 kHz).
<!-- V6_LEADERBOARD:END -->

> † *Human narrator Jenny (48 kHz) is scored on 153 in-domain recordings (`jenny_test153_48k`) with different sentences from the 100-sentence `dev_clean100_cased` benchmark — reference only, not ranked against systems on the same text. Her Whisper WER (3.515%) sits at the 3.5% hinge, showing the ASR judge floor for this voice lies at the knee.*

### How v6.2.0 was measured

| What | Value | Source and caveat |
| :--- | :--- | :--- |
| Speed (release floor: at least 20× on one 3995WX core and 50× on one M3 Ultra core) | **61.4×** on one M3 Ultra core (v6.1.0 71.2× in the same sitting, ratio 0.863), **27.0×** on one 3995WX core (29.5×, ratio 0.915). Valid sessions: 2 of 3 for v6.2.0 and 3 of 3 for v6.1.0 on each machine. The vocoder synthesises two 5 ms sub-hops per 10 ms frame, so it does more work per second of audio; energy per audio second rises by a similar amount (M3 Ultra 0.0799 vs 0.0667 J/s, 3995WX 0.318 vs 0.281 J/s) | One A-B-A-B-A-B sitting per machine, `xsr-bench` Bucket M, frozen `speed_v1` prompts ([receipts](benchmarks/v6/release/v6.2.0/speed/)). The harness marks a session invalid when more than 30 % of its trials are rejected: v6.2.0's third session failed on the M3 Ultra by the canary-timing check (388 of 1,200 trials) and on the shared 3995WX mostly because a neighbouring core was busy (242 of 550). Invalid sessions are kept in the receipts and not counted. |
| Bit-exactness (gate G3) | 10 sentences give SHA-256-identical 48 kHz output in eight runs: x86-64 AVX2, scalar and streaming; a static x86-64 musl build, AVX2 and scalar; M3 Ultra NEON, scalar and streaming. `xsr verify` passes; the acoustic model, lexicon and OOV model are byte-identical to v6.1.0 | Release-candidate binaries built from `main` before the version bump ([parity.json](benchmarks/v6/release/v6.2.0/parity/parity.json)). `xsr 6.2.0`, built from a clean `git archive` of the release commit and run from its release tarball, reproduces the same 10 digests on Linux (AVX2, scalar, streaming) and macOS (NEON, scalar, streaming). |
| Reproducible weights | [`scripts/warmstart_v62_vocoder.py`](scripts/warmstart_v62_vocoder.py) and the exporter rebuild the shipped `vocos.int8.safetensors` byte for byte, on CPU, from v6.1.0's source checkpoint | Command and hashes in `selection_decision.json` (`vocoder_recipe`). |
| Census receipt | The release bundle's 100 benchmark WAVs are byte-identical to the ones gate G2 scored | [`xsr_v6_2_0_int8.json`](benchmarks/v6/engines/xsr_v6_2_0_int8.json) |
| Benchmark judge statistics | see [the sentinel table](#an-independent-classifier-and-its-limits) | From the classifier's training receipt. |
| Architecture pilot | see [below](#pilot-one-objective-two-vocoder-graphs) | Single seed per arm; not a proof. |

---

## What is new in v6.2

**Same networks, a finer synthesis grid.** v6.2.0 keeps v6.1.0's acoustic model, lexicon and OOV model byte for byte, and no network was trained for it. Only the vocoder's synthesis grid changed. v6.1.0 synthesises each 10 ms frame through one 40 ms window (`NSF_VOCOS_48K_V5`, W1920); v6.2.0 synthesises it as two 5 ms sub-hops through a 30 ms window (`NSF_VOCOS_48K_V6_2_KESTREL_W1440`). The weights are v6.1.0's vocoder mapped onto that grid by `warmstart_vocos_v6_from_v5`: harmonic filter rows interpolated to the new bin spacing, the 96 noise-band rows of the output head remapped from v6.1.0's hybrid ERB band layout to the smooth ERB layout the sub-hop vocoder uses, and the two sub-hop heads identical, so the two halves of a frame cannot drift apart. (The 96-entry room-floor table is copied by index, not remapped; see the noise-floor note below.) That drift, a 100 Hz frame-clock ripple, is what sank the trained variants below. The shorter window smears less across stop releases: the median 20 % rise time falls from 5.50 to 5.08 ms (162 detected releases, closure floor −61.0 dB), and the composite falls at all three seed sets. The 12 kHz air ridge, outside the composite, is 0.4 dB higher than v6.1.0's (9.31 vs 8.91 dB).

**A one-line bug fix made it work** ([PR #85](https://github.com/neverhuman/xsr/pull/85)). The warm-start subtracted a fixed 0.7 from the noise-band bias whenever the window was at least 720 samples, a calibration tuned for a 15 ms window. At 30 ms that cut the noise path by about 7 dB and left the untrained vocoder 4–5 dB too dark above 4 kHz. The offset now applies only below 960 samples. Without it the long-term spectrum matches v6.1.0's within 0.11 dB below 12 kHz (+0.47 dB at 12–20 kHz) on the 118 model-selection clips, and within 0.14 dB (+0.55 dB) on the benchmark's 100 sentences ([diagnostic](benchmarks/v6/release/v6.2.0/diagnostics/)).

**Pauses are noisier.** The same diagnostic finds that v6.2.0's quietest frames are louder than v6.1.0's. In frames more than 50 dB below the clip's peak, the median level is −55.6 dB re peak against v6.1.0's −63.7 dB on the benchmark's 100 sentences, and −52.7 dB against −55.2 dB on the 118 model-selection clips; the share of samples below one 16-bit step falls from 1.07 % to 0.41 %. Inside speech the closure floor of stop consonants is unchanged (−61.0 dB vs −60.7 dB). On the locked test, the receipt's own pause-floor gate (median pause level) reads −64.2 dB against v6.1.0's −65.8 dB, inside the gate's band of −68 to −44 dB. We have not tested the cause; the first suspect is the vocoder's 96-entry room-floor table (`room_floor_log`), which the warm-start copies by index instead of remapping it to the new band layout.

**Rebuilt from code, on CPU.** [`scripts/warmstart_v62_vocoder.py`](scripts/warmstart_v62_vocoder.py) rebuilds the vocoder checkpoint from v6.1.0's source checkpoint, and the exporter turns it into the shipped `vocos.int8.safetensors` byte for byte. The candidate first scored had been built on a GPU; it differed from the CPU rebuild only by float rounding (at most 1 LSB of 16-bit audio), and every gate was re-run on the CPU rebuild's bytes. The bundle's `provenance.json` names the base preset (`vocoder_preset: NSF_VOCOS_48K_V5`, `preset_match: false`) and records the W1440 grid in `preset_diffs` and `user.vocoder_preset_v62`; `arch.json` carries the grid the runtime uses (`win_samples` 1440, `stft_sub_hops` 2).

**The cost is speed.** With two sub-hops per frame the vocoder does more work per second of audio. One core runs v6.2.0 at 61.4× real time on an M3 Ultra (v6.1.0: 71.2× in the same sitting) and 27.0× on a 3995WX (29.5×), and energy per audio second rises 13–20 %. The bundle is 1 MiB larger (58.2 MiB).

**How it was chosen, and the rule we changed.** On 2026-12-12 at 20:53 UTC, before any v6.2 candidate touched the locked test, the selection rule and G5's rule were posted to the project's coordination log, which is not public. Earlier that evening the project owner had replaced a planned absolute target (composite ≤ 0.3475) with "beat v6.1 everywhere", which that rule encodes. A candidate had to pass:

- **G1, model-selection split (118 clips):** composite below v6.1.0's 0.3975, held-out ≤ 0.1609, WER ≤ 4.80%.
- **G2, the benchmark's 100 sentences at three seed sets:** at all three, composite lower than v6.1.0's, held-out no worse, WER at most 0.5 pp higher.
- **G3** bit-exactness, and **G4** the speed floor (≥ 20× on one 3995WX core, ≥ 50× on one M3 Ultra core).
- **G5, the 153-clip locked test, read once after the decision was written:** the 23 receipt gates v6.1.0 passes still pass, UTMOS22 ≥ 4.081, WER ≤ 4.592%.
- **G6:** review of the final commit by a fresh reviewer with no part in building the release, as for v6.1.0.

The rule's candidate pool was the Stage 1 vocoder fine-tunes on the 20 ms and 30 ms grids. None passed G1: they scored 0.471–0.482, with a 100 Hz ripple between sub-hops and lower UTMOS22. From 20:56 UTC we also scored the untrained grids, which were outside that pool. The untrained 30 ms vocoder passed G2 at all three seed sets, but on the model-selection split it failed all three G1 clauses. Its composite was 0.4007 against v6.1.0's 0.3975, inside the 95% interval [0.355, 0.491]. Its held-out was 0.2091 vs 0.1609, and its WER 5.05% vs 4.30%, a few words in 118 clips.

**After seeing those results**, at about 22:00 UTC the project owner replaced G1 with non-inferiority (composite ≤ v6.1.0 + 0.005 = 0.4025), with held-out and WER judged at G2's three census seed sets instead, and admitted the untrained grids to the candidate pool. No other gate changed. A rule changed after its result is weaker evidence than one fixed in advance. The decision, the amendment and every receipt are in [`selection_decision.json`](benchmarks/v6/release/v6.2.0/selection_decision.json).

The census prompts are also G2's selection set, so the v6.2.0 census row is not independent of the decision to ship it. G5 is the comparison no selection step saw: all 23 of the 23 receipt gates v6.1.0 passes still pass; outside those, `v6.d3_stop_rise20_ms` FAIL → PASS; UTMOS22 is `4.134` (v6.1.0 `4.111`, floor `4.081`) and WER `3.996%` (v6.1.0 `4.092%`, ceiling `4.592%`), a change of +0.023 and -0.096 pp ([evaluation](benchmarks/v6/release/v6.2.0/g5_locked_test.json)). The receipt's own fail-closed verdict stays false, as it was for v6.1.0, because it also holds absolute gates that neither release passes, among them its own UTMOS22, WER and one-core speed thresholds (v6.2.0: 24 PASS, 13 FAIL, 3 MISSING; v6.1.0: 23, 14, 3); G5's rule is relative to v6.1.0. G3 and G5 ran a binary built from `main` before the version bump (engine code identical, but it prints `xsr 6.1.0`). **G6:** before merging, a fresh read-only reviewer with no part in building the release reviewed the exact commit that was merged ([PR #86](https://github.com/neverhuman/xsr/pull/86)), as for v6.1.0. The agent that co-produced the candidate also reviewed it; that review is recorded but not counted as independent.

**What did not ship:**
- the two Stage 1 vocoder fine-tunes (composite 0.471–0.482);
- a 15 ms grid, retired earlier;
- the untrained grids with the old 0.7 offset, too dark above 4 kHz;
- the untrained 20 ms grid. Its model-selection composite was 0.3711, but its held-out was 0.2093, and it was worse than v6.1.0 on held-out at all three census seed sets.

A Stage 3 joint fine-tune on the 20 ms grid was stopped at step 500 and has not been scored for v6.2.

**Versioned binaries.** The [v6.2.0 GitHub release](https://github.com/neverhuman/xsr/releases/tag/v6.2.0) carries `xsr 6.2.0` prebuilt for Linux x86-64 (glibc) and macOS arm64, the model bundle, the white paper, and `SHA256SUMS.txt`.

---

## What is new in v6.1

**New weights, same engine.** A Stage 3 fine-tune of v6.0.0 (both networks, with a discriminator on WavLM features and the coupled-dynamics sub-terms held out of the loss) improved the held-out judges on the 118-clip model-selection split (held-out 0.1847 vs 0.2298, UTMOS22 4.18 vs 4.05) but lost speech-production physiology ([diagnostics](benchmarks/v6/release/v6.1.0/diagnostics/summary.json)): its vocoder worsened the LP-residual and glottal-pulse terms, and its acoustic model made cycle jitter and shimmer steadier than a human voice. No single-module graft and no sampling temperature recovered them. v6.1.0 is the tensor-by-tensor average of v6.0.0 and that fine-tune at α = 0.5 (the WiSE-FT recipe), exported to INT8 the same way. It keeps most of the held-out gain. On the screening split at the default seed it removes about three quarters of the fine-tune's physiology loss (physiology terms +0.0085 above v6.0.0, against +0.0324 for the fine-tune alone; +0.0109 at seed set 4000+i, where the fine-tune was not screened). Jitter and shimmer remain steadier than v6.0.0's (0.088% and 0.040 dB vs 0.099% and 0.045 dB). The discriminator reads WavLM features and UTMOS22 is built on such features, so part of the UTMOS22 gain is indirect pressure on a held-out judge; no second MOS judge has been run. The graph, tensor layout, tokenizer and runtime are unchanged.

**How it was chosen, including two rules we changed.** Six gates were posted to the project's coordination log, G1–G4 and G6 on 2026-12-11 at 02:34 UTC and G5's exact rule at 14:51 UTC, before any Stage 3 or weight-averaged candidate was scored (one earlier vocoder candidate, `zt`, had been scored at 01:38 UTC and was rejected at composite 0.6326). This candidate's G1 result was posted at 17:03 UTC. The owner amended G1 at 21:37 UTC, after the alternatives tried in between (a regularized Stage 3b, module grafts, a v6.0.0-vocoder family and Stage 3c) had failed their screens. The owner's decisions are recorded in that log, which is not public; the decision, the amendment and every receipt are in [`selection_decision.json`](benchmarks/v6/release/v6.1.0/selection_decision.json):

- **G1, model-selection split (118 clips).** The pre-registered rule required a composite strictly below v6.0.0's 0.3966. v6.1.0 scored 0.3975, 0.0009 above it and inside both 95% intervals, with a better held-out sub-score (0.1609 vs 0.2298), UTMOS22 (4.128 vs 4.047) and WER (4.30% vs 4.73%). **After seeing that result**, the project owner replaced the clause with non-inferiority (composite ≤ v6.0.0 + 0.005, held-out ≤ v6.0.0, WER ≤ v6.0.0 + 0.5 pp). A rule changed after its result is weaker evidence than one fixed in advance; the amendment, its time and its reason are in the decision file. No other gate was changed.
- **G2, the benchmark's 100 sentences at three seed sets.** Lower composite than v6.0.0 at three of three (required: two of three with a lower mean), held-out lower at all three. These are the census prompts, so the v6.1.0 census row is not independent of the decision to ship it.
- **G3 bit-exactness and G4 speed** (≥ 0.98× v6.0.0, paired, both machines) passed ([receipts](benchmarks/v6/release/v6.1.0/)).
- **G5, the 153-clip locked test, read once after the decision was written.** Every one of the 23 receipt gates v6.0.0 passes still passes, and UTMOS22 rose from 4.006 to 4.111. WER rose from 3.611% to 4.092%, +0.48 pp against a pre-registered allowance of 0.5 pp: on clips no selection step saw, v6.1.0 is judged more natural and is slightly less intelligible ([evaluation](benchmarks/v6/release/v6.1.0/g5_locked_test.json)).
- **G6, independent review** of the exact commit merged, by a reviewer who did not build it, recorded on [PR #81](https://github.com/neverhuman/xsr/pull/81). The pre-registered reviewers (`xsr_grok` or the red team) had been inactive since 2026-12-10, so the project owner chose a fresh read-only reviewer agent with no part in building the release instead. This is the second rule change, made before the review and not after its result.

**What did not ship.** The Stage 3 fine-tune itself (composite 0.4145) and its step-500 checkpoint (0.4189); a minimum-phase harmonic vocoder (`hilbert_logm_v1`) that met the human jitter, shimmer and phase bands in copy-synthesis but lost about 0.8 UTMOS22 in real synthesis (composite 0.6326); the fine-tuned acoustic model with the v6.0.0 vocoder; and a Stage 3 run with the vocoder frozen, which kept physiology but regressed onsets.

**Binaries.** The [v6.1.0 GitHub release](https://github.com/neverhuman/xsr/releases/tag/v6.1.0) carries `xsr 6.1.0` and the v6.1.0 bundle.

---

## What is new in v6

**A training objective with an audit built in (`hvo6`).** Eight differentiable loss families follow the path from the glottis to the lips: F1 glottal source, F2 frication and air, F3 stop-release transients, F4 vocal tract, F5 coupled dynamics across those stages, F6 phase, F7 breath, F8 residual frame-clock excess. Of 46 sub-terms, 32 are trained and 14 are *sentinels* with weight exactly zero. Sentinels are measured on a held-out controller set. A family's share of each update shrinks when its trained terms improve and its sentinels do not, and the total auxiliary step is capped at 15% of the core gradient norm and projected so that it cannot oppose the reconstruction loss. The objective is training-only and adds nothing to inference.

**A benchmark calibrated on held-out speakers (`v6 Super-Loss`, formula `xsr.hpl_v6_superloss/v3`).** Eleven terms in three pillars. The nine signal-level terms are zero inside quantile ranges of 40 human speakers who are not the training voice. A missing measurement leaves a system unranked instead of scoring zero. Details and limits are [below](#the-v6-super-loss-benchmark).

**A source that varies from cycle to cycle.** The v6 vocoder (5.65 M parameters; v5: 3.91 M) adds cycle-level jitter and shimmer to its harmonic oscillator, gates 4–16 kHz noise once per pitch period, and replaces the v5 noise-band layout, whose stacked 12 kHz edges produced a spectral ridge, with 128 smoothly spaced bands. The acoustic model learns how each class of pause shrinks with speaking rate and draws a separate timbre for each breath.

**The same bit-exact runtime.** The v6 graph runs through the existing pure-Rust engine with exact integer kernels on every instruction set.

**What the releases ship.** The v6 vocoder above is implemented, trained and tested, but no release uses it yet: the v6.0.0, v6.1.0 and v6.2.0 bundles all run the v5 graph (`XSR_V5_48K_STUDIO` with the `NSF_VOCOS_48K_V5` vocoder), trained with the v6 objective; v6.2.0 runs that vocoder on a finer synthesis grid (30 ms window, two 5 ms sub-hops per frame). Their gains come from `hvo6` training, Stage 3, weight averaging and the re-gridded vocoder, not from the v6 vocoder.

---

## Pure-Rust SafeTensors architecture

```text
Text (batch, --stdin, or incremental UTF-8 stream)
  -> xsr-text      semiotic normalizer (currencies, dates, units, IDs, heteronyms) + 199,908-entry lexicon + neural OOV G2P
  -> TextEnc       causal chunked RoPE Conformer -> clause encoder -> clause-plan flow
  -> Flows         duration flow with learned per-class rate exponents (--speed) + prosody flow + breath-timbre latent
  -> Acoustic      multirate (25 <-> 12.5 Hz) RoPE Conformer -> anti-checkerboard upsampling stem -> 2-step flow refiner (128-bin mel)
  -> Vocoder v6    NSF_VOCOS_48K_V6: ConvNeXt trunk -> harmonic source with AR(1) jitter/shimmer
                   + pitch-synchronous 4-16 kHz noise gate + 128-band noise envelope + analytic stop bursts
                   (released bundles use the v5 vocoder, NSF_VOCOS_48K_V5; v6.2.0 with a 1440-sample window)
  -> iSTFT + DSP   2048-point inverse FFT (480-sample hop; v6.2.0: two 240-sample sub-hops) -> 68 Hz high-pass -> -16 LUFS gain -> true-peak limiter -> TPDF dither
  -> 48 kHz PCM16  SHA-256-identical on x86-64 AVX2, AArch64 NEON, scalar, and streaming
```

- **Inference is Rust only.** Six crates (`xsr-core`, `xsr-kernels`, `xsr-audio`, `xsr-text`, `xsr-engine`, `xsr-cli`) load `.safetensors` weights through the reader in [`crates/xsr-core/src/safetensors.rs`](crates/xsr-core/src/safetensors.rs). There is no Python, PyTorch, ONNX Runtime, or BLAS in the process. The numeric crates use no third-party numeric library; the library's external dependencies are `serde`, `serde_json`, `sha2`, and `thiserror`, and the CLI adds a terminal UI and a ring buffer.
- **Python is training only.** [`python/xsr/`](python/xsr/) holds the PyTorch models, the `hvo6` losses ([`python/xsr/xsr/hvo6/`](python/xsr/xsr/hvo6/)), and the exporter that writes the weights Rust reads.
- **Bundles are verified.** A bundle is a directory with a manifest of SHA-256 digests (`xsr.bundle/v6`); `xsr verify` checks it before loading, and bundles of every earlier schema still load.
- **Quantization.** Acoustic and vocoder trunks run in per-channel INT8 with exact integer accumulation; audible output heads stay in FP32.

---

## The `v6 Super-Loss` benchmark

All terms are computed on a copy resampled to at most 16 kHz, and the clock, tiling, and frication terms use the 4–7 kHz band, so a 16 kHz engine is not penalized for content it cannot have and a 48 kHz engine gets no credit for it. Lower is closer to human speech.

| Pillar | Weight | Terms |
| :--- | :---: | :--- |
| Clock and tiling hygiene | 0.24 | frication tile capture (0.10), envelope clock (0.08), cyclic clock (0.06) |
| Speech-production physiology | 0.48 | glottal micro-structure (0.10), stop-release onset sharpness (0.08), coupled dynamics (0.10), 2–4 kHz harmonic periodicity (0.06), 2–4 kHz cepstral sharpness (0.06), frication and air modulation (0.08) |
| Perceptual judges | 0.28 | UTMOS22-strong (0.14), Whisper-large-v3-turbo WER (0.14) |

- **Calibration.** The zero-loss region of each signal term is a quantile range over 40 speakers (37 LibriTTS-R `dev-clean`, 3 HiFi-TTS). The training narrator is not among them. The weights, the scales of several terms, and the two perceptual anchors (UTMOS 4.35, WER 3.5%) are constants we chose; all are in the hashed formula specification (SHA-256 prefix `2265d628c72a`).
- **Missing means unranked.** The formula has 13 required inputs. If one is missing, the row gets no score.
- **Pinned judges.** `faster-whisper` 1.2.1 with `large-v3-turbo` at a fixed revision, and `UTMOS22-strong` at a fixed release. The scorer refuses to start on other resampler or numeric library versions.
- **Intervals.** Every ranked row carries a clip-level 95% bootstrap interval for the composite and for the held-out sub-score.

Full definition: [`benchmarks/v6/README.md`](benchmarks/v6/README.md) and the white paper. Validate and recompile with `python3 benchmarks/v6/validate_benchmarks.py --strict`.

### Which benchmark terms the objective trains

The objective and the benchmark come from the same forensic findings, so the composite is partly in-sample for the XSR v6 releases (v6.0.0, v6.1.0 and v6.2.0) and for no other system. This table matches [`benchmarks/v6/README.md`](benchmarks/v6/README.md) (`enforce_sentinel_split=True`, sentinel weight `0.0`), with the two "indirectly pressured" labels our red team required.

| `v6 Super-Loss` term | Pillar | Weight | In held-out sub-score? | Trained by `hvo6`? | `hvo6` family: trained vs sentinel (`w = 0.0`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `term_tile` (4–7 kHz 8-PC tile capture) | Clock/Tile | `0.10` | **Yes** (26.3%) | **No** | None. Non-differentiable principal-component test. |
| `term_env_clock` (4–7 kHz 1 ms envelope prominence) | Clock/Tile | `0.08` | No | No (sentinel) | `F8/prominence` is a sentinel. Kept out of the held-out sub-score because F8 trains the neighboring clock score. |
| `term_cyc_clock` (4–7 kHz cyclic clock) | Clock/Tile | `0.06` | No | **Yes** | `F8/clock/{240,480,960,1920}` trained. |
| `term_glottal_micro` (LP-residual, phase variance, pulse asymmetry, jitter/shimmer) | Physiology | `0.10` | No | Partly | Trained: `F1/lpc_phase_var`, `F1/glottal_asym`, `F1/cycle`. Sentinel: `F1/kurtosis`, `F1/cpp`. |
| `term_onset_sharp` (burst rise time, pre-echo) | Physiology | `0.08` | No | **Yes** | Trained: `F3/onset_slope`, `F3/transport_ms`, `F3/vot_microjerk`. Sentinel: `F3/lag`. |
| `term_pct_bandpass` (slow/fast coupled dynamics) | Physiology | `0.10` | No | Partly | Sentinel: `F5/pct`, `F5/cov`. Trained: `F5/lagged`, `F5/swd`. |
| `term_psht` (2–4 kHz harmonic periodicity) | Physiology | `0.06` | No | **Yes** | Trained: `F1/psht`, `F1/harmonic`. |
| `term_midband_sharp` (2–4 kHz cepstral sharpness) | Physiology | `0.06` | No | **Yes** | Trained: `F4/envelope`, `F4/delta`, `F4/velo`. Sentinel: `F4/delta2`, `F4/subglottal`. |
| `term_frication_air_mod` (4–7 kHz frication, modulation share) | Physiology | `0.08` | No | Partly (see note) | Trained: `F2/profile/{s,sh,breath}`, `F2/air/comod`. Sentinel: `F2/profile/diffuse`, `F2/air/air_slope_db_oct`, `F2/air/scint`. |
| `term_utmos` (UTMOS22-strong) | Perceptual | `0.14` | **Yes** (36.8%) | No; **indirectly pressured** | The core loss matches features of a frozen WavLM-base+, a self-supervised model of the same kind the judge is built on. |
| `term_wer` (Whisper-large-v3-turbo) | Perceptual | `0.14` | **Yes** (36.8%) | No; **indirectly pressured** | A CTC loss through an in-house recognizer trained on LibriSpeech only; it shares no weights or training data with Whisper. |
| `anti_goodhart_sentinel` (`sentinel_common_v6`) | Audit | `0.00` | Separate column | No | Excluded from training and from the composite. |

Note on F2: at the freeze commit, two F2 sentinels (`air_slope_db_oct`, `scint`) received gradient through the two-draw texture embedding. F2 transfer ratios from runs with that embedding are not valid evidence; closing the leak is a release requirement.

**Held-out sub-score.** Because of the overlap above, every composite is published with a sub-score made only of the three terms no training loss computes:

```text
heldout = (0.10 * term_tile + 0.14 * term_utmos + 0.14 * term_wer) / 0.38      # raw weight 0.38, renormalized to 1.00
```

Two of those three are indirectly pressured, as the table says; only the tile term is untouched by any loss. A claim that v6 beats v5 on MOS additionally needs a second judge that is not built on self-supervised features, agreeing in sign.

### An independent classifier and its limits

`sentinel_common_v6.joblib` is a human-versus-TTS classifier on 30 common-band features. It never enters training or the composite, and it was trained with no clip of the XSR narrator and no clip of any XSR release. Each score is out of sample: an engine in its training set is scored by the fold model that held that engine out, and a human clip by the model that held out its whole corpus.

| Statistic (from the training receipt) | Value |
| :--- | ---: |
| Training clips: human / TTS | 907 / 1,150 |
| Grouped 5-fold out-of-fold AUC | `0.8365` |
| Leave-one-corpus-out (LOCO) out-of-fold AUC | `0.6690` |
| LOCO mean fold accuracy (`loco_mean_fold_acc`) | `0.5826` |
| LOCO mean P(human) on the held-out **human** corpus (`loco_mean_human_p`) | `0.3817` |
| Unseen recordings of the narrator, mean P(human) | `0.381` |
| Unseen XSR v5.0.0, mean P(human) | `0.076` |

Read these as limits. With a whole human corpus held out, the classifier barely separates human from synthetic clips, and real human recordings average 0.38, below one half. Its output is not a probability that a clip is human. It can show that an engine sits far from the human rows; it cannot certify one that sits near them.

### Latency, energy, cost, and hardware

- **Two latencies, always both.** `compute_ttfa_ms` is the time until the first audio buffer returns. `audible_ttfa_ms = compute_ttfa_ms + lead_silence_ms_med` adds the median leading silence found by the same −40 dBFS onset detector on every engine. For v5.0.0 these were 9.78 ms and 61.1 ms; earlier XSR reports gave only the first.
- **Measured energy and modelled cost are different quantities.** Measured energy is joules per audio second (`J / audio-s`) read from hardware counters during synthesis: the per-core energy MSR on the AMD host, and `proc_pid_rusage` on macOS. The power and `$ / 1M chars` columns of the census are a *model*: an assumed platform draw (10 W per x86-64 server core, 5.5 W per M3 performance core, 4.5 W per M4 performance core, 28 W for an Apple GPU, 190–210 W for a discrete GPU) divided by measured speed, and on-demand list prices (`c7g.large` $0.0363/h, `c7i.large` $0.0445/h, `g5.xlarge` $1.006/h) at 950 characters per minute. The model assumes one stream occupying the whole instance and is left blank for engines slower than 0.1× real time.
- **Hardware labels.** The x86-64 reference is an **AMD Ryzen Threadripper PRO 3995WX (Zen 2)**; the ARM reference is an Apple M3 Ultra. CPU engines run in one process on one core with all thread pools set to one thread. A speed measured on a busy machine is labeled as such. Speeds are compared only between engines measured on the same machine: at the freeze commit the one-core receipts come from three CPU models (the 3995WX, the M3 Ultra, and an Apple M4 Max), so the hero's speed axis is drawn from one machine and XSR's speed is not quoted next to a competitor's from another.
- **Bit-exactness and what is not covered.** Four paths produce SHA-256-identical audio: `AVX2 == NEON == Scalar == Streaming`. An AVX-512 VNNI kernel exists but is off unless `XSR_ENABLE_VNNI=1` is set, has never been executed on our hardware (the Zen 2 hosts have no AVX-512), and is not part of the parity claim.

### Pilot: one objective, two vocoder graphs

Two vocoder runs started from the same v5.0.0 weights and trained with the `hvo6` objective for 1,500 steps: one on the unchanged v5 graph, one on the v6 graph.

| At step 1,500, 24 controller-set utterances | v5 graph | v6 graph |
| :--- | ---: | ---: |
| Dev mel-L1 | 0.1121 | 0.1121 |
| Consonant transport W1 | 18.31 ms | **15.93 ms** |
| 12 kHz ridge measure | −4.18 dB | −4.33 dB |
| Sentinel transfer ratio $T$ & trust counts | invalid (pre-RT-45 leak + FIFO audit drift) | invalid (pre-RT-45 leak + FIFO audit drift) |
| Passes the 0.50 gate that lets the auxiliary budget grow | no | no |

This is one seed per arm. The arms also differ in back-end (CUDA and MPS), parameter count (+44.5% for v6), starting point (the mapped v6 network is worse than v5 at step 0 and partly just recovers), and sentinel partition. Both ran before the F2 sentinel leak was closed, both took their trained/sentinel labels from the reference bank (which did not match what the loss trains), and both used the no-bank audit path before its training-time FIFO bank drift was fixed (a later audit showed `F5/cov` shifting by +5.38 across two training forwards at fixed weights), so the pilot's sentinel transfer ratios are invalid as a model measurement and are omitted above. Only dev mel-L1, consonant transport W1, and the 12 kHz ridge (none of which depend on those banks) are retained. Neither passed the gate. The result is consistent with the reason the v6 graph was built and does not establish it; a matched multi-seed comparison with a capacity control is required before that claim is made.

### Erratum to the v5.0.0 benchmark

The SpeechT5 row published with v5.0.0 (UTMOS22 2.85, WER 9.16%, v5 composite 0.857) is wrong. When the speaker-embedding dataset failed to load, the v5 evaluation script substituted a seeded random vector without reporting it, so that row measured SpeechT5 driven by a random speaker embedding. In v6 the script stops if the embedding is unavailable and uses a pinned x-vector of CMU ARCTIC speaker `slt` (`speaker_xvec_sha256 = 765a81443360e3b508a020f32792900332fc067b885c1f9773efc25346fec049`). The v6 row is a new measurement. Earlier XSR releases and the v5 leaderboard are otherwise history: see [`CHANGELOG.md`](CHANGELOG.md) and [`benchmarks/v5/`](benchmarks/v5/).

---

## Try it

The certified **XSR v6.2.0 "Kestrel"** Pure-Rust SafeTensors INT8 bundle ships directly in [`models/xsr-v6.2.0-jenny-48k/`](models/xsr-v6.2.0-jenny-48k/) (`58.2 MiB`, Apache-2.0, zero Python/ONNX/BLAS runtime dependencies). Earlier releases stay in [`models/xsr-v6.1.0-jenny-48k/`](models/xsr-v6.1.0-jenny-48k/) and [`models/xsr-v6.0.0-jenny-48k/`](models/xsr-v6.0.0-jenny-48k/); a project that pins a release should pin the tag (`v6.2.0`) and the bundle directory together.

Prebuilt `xsr 6.2.0` (Linux x86-64 or macOS arm64) from the [v6.2.0 release](https://github.com/neverhuman/xsr/releases/tag/v6.2.0):

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
curl -LO https://github.com/neverhuman/xsr/releases/download/v6.2.0/xsr-v6.2.0-linux-x86_64.tar.gz   # or xsr-v6.2.0-macos-arm64.tar.gz
curl -LO https://github.com/neverhuman/xsr/releases/download/v6.2.0/SHA256SUMS.txt
sha256sum --check --ignore-missing SHA256SUMS.txt                                                     # macOS: shasum -a 256 -c --ignore-missing SHA256SUMS.txt
tar xzf xsr-v6.2.0-linux-x86_64.tar.gz && ./xsr-v6.2.0-linux-x86_64/xsr --version                    # xsr 6.2.0
```

Or build from source:

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli
./target/release/xsr verify --model models/xsr-v6.2.0-jenny-48k
./target/release/xsr stream --model models/xsr-v6.2.0-jenny-48k --voice jenny --seed 42 \
  --text "Streaming forty-eight kilohertz speech on one CPU core, in pure Rust." -o xsr.wav
```

| File (`models/xsr-v6.2.0-jenny-48k/`) | Size | SHA-256 |
| :--- | ---: | :--- |
| `acoustic.int8.safetensors` (identical to v6.1.0) | 48.9 MB | `646dad4755b8652148bf17ee40e35e789fa6abd6905846e7806be0101a316ba9` |
| `vocos.int8.safetensors` | 6.53 MB | `59a4f899662a42884a51469bab265378744bea348000655210bce65b14b6b6c2` |
| `lexicon.tsv` (identical to v6.1.0) | 5.37 MB | `4adc19cd93cc784af96805d7d893e0fbae75e2accb81ea7e91a45aa952335c65` |
| `oov_g2p.safetensors` (identical to v6.1.0) | 218 KB | `dd8cab3f781858ffbeb57f7e526b37aebe0dd90958c91cea88b2920ee9c5db0c` |
| `arch.json` | 3.1 KB | `9677acb526cf1bb26ba6076759de156aa555c2c22402aef801369cfc8599c409` |
| `provenance.json` | 1.6 KB | `a9002ec199714fc5c03f1ef686d26db5018b92a86b118a60e759498b2581a88f` |
| `MANIFEST.json` | 910 B | `b1abc3613542c1092e136113f477c3094894648e248209d658a78664830f63c5` |
| `hsi_v6_receipt.json` (locked-test receipt; not loaded at runtime) | 13.5 KB | `15f0b185613a439da14cfadfb5f66f43dcbb04b1ef9bb995288d190049dcf122` |

- `--speed 0.80..1.50`, `--seed`, and `--prosody-temp` control rate and variation; `--stdin` produces the same bytes as `--text`.
- `xsr bench --model <bundle> --prec int8 --iters 15 --json` with `RAYON_NUM_THREADS=1` measures one-core throughput and compute TTFA.

## Developer commands

```bash
cargo test --workspace                                   # Rust unit and parity tests
python3 benchmarks/v6/validate_benchmarks.py --strict --require-ranked-humans
cargo run -p xsr-score -- validate --strict --require-ranked-humans --check
(cd web && node src/cli.ts build --readme --selection-decision ../benchmarks/v6/release/v6.2.0/selection_decision.json)   # hero PNG/SVG + paper Fig 1 PDF
XSR_PAPER_FINAL=1 ./docs/paper/build.sh                  # release white paper build (fails if any pending marker remains)
```

## Limitations

- No listening test has been run. All quality numbers come from signal measures, a MOS predictor, or a recognizer.
- We designed the benchmark and trained against losses that resemble most of its signal terms. Read the held-out sub-score, and the raw UTMOS and WER columns, before the composite.
- 37 of the 40 anchor speakers come from LibriTTS-R, a corpus whose audio was processed by a speech-restoration model.
- The onset-sharpness term depends on the noise floor in stop closures; a rise time should be read with that floor.
- UTMOS22 is the only MOS judge. v6.1.0's Stage 3 fine-tune used a discriminator on WavLM features, and UTMOS22 is built on such features, so part of v6.1.0's UTMOS22 gain is indirect pressure on that judge. v6.2.0 inherits those networks and adds no training.
- v6.2.0, like v6.1.0, shipped under a selection rule changed after its result was seen (G1, [disclosed above](#what-is-new-in-v62)), and its G2 gate used the census prompts, so its census row is not independent of the decision to ship it. On the 118-clip model-selection split its held-out sub-score and WER are worse than v6.1.0's. The locked test (G5) is the comparison no selection step saw.
- v6.2.0 is 9–14 % slower than v6.1.0 on one core and uses 13–20 % more energy per second of audio.
- One English narrator, read speech. No voice cloning and no other languages.

## Citation

```bibtex
@misc{taylor2026xsrv6,
  author       = {Taylor, Jepson and Butler, Ricky Ray and Morrow, Jordan and Alexander, Alton and Hildebrandt, Jordan and Jirongo, Besterlyne},
  title        = {{XSR v6.2}: Physiological-True Living Speech at 48\,{kHz} in Pure Rust},
  year         = {2026},
  howpublished = {NEVERHUMAN Research Technical Report, \url{https://github.com/neverhuman/xsr}}
}
```
