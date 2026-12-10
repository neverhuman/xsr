# XSR v6.0.0 ("Kestrel") — Physiological-True Living Speech (Pure-Rust 48 kHz TTS)

**XSR v6.0.0 "Kestrel"** is a streaming text-to-speech system that runs native 48 kHz studio speech on one CPU core in 100% pure Rust (zero Python, ONNX, or BLAS runtime dependencies). Version 6 introduces an eight-family differentiable speech-production objective (`hvo6`) with a zero-gradient anti-Goodhart sentinel partition, a sample-rate-fair benchmark calibrated on 40 held-out human speakers (`v6 Super-Loss`), and certified `models/xsr-v6.0.0-jenny-48k` weights that statistically significantly outperform `v5.0.0` on canonical `dev_clean100_cased` (`0.3711` vs `0.3914`, `99.0%` of paired bootstrap draws better; held-out `-5.8%`, WER `-0.37 pp`, 48 kHz air ridge `-2.63 dB`). *(Naming note: "Kestrel" is the v6 model name for XSR; independent open-source projects also use the name Kestrel, including `mchen04/kestrel-tts` and Moondream Kestrel.)*

![XSR v6 Kestrel: fastest 1-core 48 kHz CPU speech model against v6 Super-Loss](docs/images/xsr_v6_hero_superloss_vs_speed.png)

*XSR v6 Kestrel (48 kHz Pure-Rust INT8) on the 31-system non-legacy ranked census (`n = 35` ranked rows including 3 human reference corpora and legacy `v5.0.0`, which is excluded from the hero per RT-7). The horizontal axis is strictly one core of one reference CPU (AMD Ryzen Threadripper PRO 3995WX, RT-51): Kestrel runs at **27.2× real-time** on 1 core of 3995WX (**2.2× faster** than the fastest open-source competitor measured on 3995WX, Matcha-TTS at 12.5×) and **68.0× real-time** (**9.97 ms** compute TTFA, **0.0673 J/audio-s**) on 1 Apple M3 Ultra core. Scorer `1b7d49e` / `9518967` (byte-equal, RT-62), formula `xsr.hpl_v6_superloss/v3`, sha `2265d628c72a`. A held-out score of 0 means tile, UTMOS, and WER are each at or beyond the three human anchors; raw UTMOS, WER, and tile are beside it in the table.*

**White paper:** [`docs/xsr-whitepaper.pdf`](docs/xsr-whitepaper.pdf) (built from [`docs/paper/`](docs/paper/) with `XSR_PAPER_FINAL=1 ./docs/paper/build.sh`).

---

## Listen (48 kHz Pure-Rust Karaoke Samples)

Every sample below is synthesized directly on CPU in **100% pure Rust** (`xsr speak --timestamps-json`) with exact frame-aligned word timestamps derived from the acoustic duration trace (0-ULP bit-identical WAV bytes with or without `--timestamps-json`).

<!-- Note: GitHub strips <audio>/<script> in README.md. Click the card below to open the live zero-dependency lossless 48 kHz HTML5 karaoke player (word-by-word highlighting, click-any-word-to-seek, and instant v6/v5 A/B toggle). To embed an inline GitHub <video> player directly in this README, drag-and-drop docs/demo/videos/studio_narration.mp4 in the GitHub web editor to obtain a user-attachments asset URL. -->

[![Play XSR v6.0.0 Kestrel 48 kHz Live Karaoke Demo](docs/demo/preview_studio_narration.png)](https://neverhuman.github.io/xsr/demo/?sample=studio_narration)

**[Open Live Lossless 48 kHz Interactive Karaoke Player →](https://neverhuman.github.io/xsr/demo/)** *(zero-dependency [`docs/demo/index.html`](docs/demo/index.html) · word-by-word highlighting · click any word to seek · instant v6.0.0 ↔ v5.0.0 A/B toggle)*

| Sample | Transcript Excerpt | Interactive Karaoke | 60fps Karaoke Video | Lossless 48 kHz WAV | Timestamps JSON |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01 · Studio Narration** *(11.3s)* | *"Streaming forty-eight kilohertz studio speech on a single CPU core, in one hundred percent pure Rust..."* | [▶ Play Live](https://neverhuman.github.io/xsr/demo/?sample=studio_narration) | [MP4 (545 KB)](docs/demo/videos/studio_narration.mp4) | [v6 WAV](docs/demo/samples/v6/studio_narration.wav) · [v5 WAV](docs/demo/samples/v5/studio_narration.wav) | [JSON](docs/demo/samples/v6/studio_narration.json) |
| **02 · Semiotic & Technical** *(17.4s)* | *"In 2026, XSR v6.0.0 shipped at 57.2 MiB, drawing 0.067 joules per audio second on Apple M3 Ultra..."* | [▶ Play Live](https://neverhuman.github.io/xsr/demo/?sample=semiotic_technical) | [MP4 (808 KB)](docs/demo/videos/semiotic_technical.mp4) | [v6 WAV](docs/demo/samples/v6/semiotic_technical.wav) · [v5 WAV](docs/demo/samples/v5/semiotic_technical.wav) | [JSON](docs/demo/samples/v6/semiotic_technical.json) |
| **03 · Expressive Dialogue** *(9.8s)* | *"Listen closely to the pause before a question: can a compact CPU model sound genuinely human..."* | [▶ Play Live](https://neverhuman.github.io/xsr/demo/?sample=expressive_dialogue) | [MP4 (480 KB)](docs/demo/videos/expressive_dialogue.mp4) | [v6 WAV](docs/demo/samples/v6/expressive_dialogue.wav) · [v5 WAV](docs/demo/samples/v5/expressive_dialogue.wav) | [JSON](docs/demo/samples/v6/expressive_dialogue.json) |

Generate word-synced audio + timestamps locally in one Pure-Rust command:

```bash
cargo run --release --bin xsr -- speak \
  --model models/xsr-v6.0.0-jenny-48k \
  --text "Hello from pure-Rust 48 kHz XSR." \
  --out hello.wav --timestamps-json hello.json
```

---

## Results

### Final v6.0.0 ("Kestrel") scores

| Metric | **XSR v6.0.0 "Kestrel"** | Human narrator, 48 kHz |
| :--- | ---: | ---: |
| `v6 Super-Loss`, composite (lower is closer to human) | **0.3711** [0.3593, 0.3943] | **0.0891** [0.0749, 0.1389] |
| Held-out sub-score (tile + UTMOS + WER) | **0.1797** [0.1604, 0.2417] | 0.0011 [0, 0.0715] |
| UTMOS22 | **3.9599** | 4.3718 |
| WER, Whisper-large-v3-turbo | **3.125%** | 3.515% |
| Onset `rise20` (detected stop releases / closure floor) | **5.35 ms** (163 / −59.5 dB) | 2.17 ms (−64.5 dB) |
| 48 kHz Air 12 kHz ridge (outside composite) | **11.09 dB** (−2.63 dB vs v5) | 4.6 dB |
| Speed, 1 core Apple M3 Ultra / 1 core 3995WX | **68.0× RT** / **27.2× RT** | n/a |
| Compute TTFA / audible TTFA (M3 Ultra · 3995WX) | **9.97 / 69.5 ms** · **24.9 / 83.9 ms** | n/a |
| Measured energy (M3 Ultra `proc_pid_rusage` · 3995WX MSR) | **0.0673 J/s** (14,861 h/kWh) · **0.2686 J/s** (3,722 h/kWh) | n/a |
| Bundle size & 4-way 0-ULP parity (`AVX2=Scalar=Stream=NEON`) | **57.2 MiB** (`9a061a7bcda1…`) | n/a |

Ranked `/v3` rows at the freeze scorers `1b7d49e` / `9518967` (proven byte-equal on all scored fields, RT-62), formula `xsr.hpl_v6_superloss/v3` (`2265d628c72a`). Lower `v6 Super-Loss` is closer to human speech. All 3 real-human reference corpora (Jenny 48 kHz, HiFi-TTS 44.1 kHz, LibriTTS-R 24 kHz), all open-source systems, and **XSR v6.0.0 Kestrel** are ranked (`--strict --require-ranked-humans` passes in both Python and Rust `xsr-score`). The hero draws only non-legacy rows whose speed was measured on one 3995WX core (RT-7, RT-51). Legacy releases `xsr_v3_0_0` and `xsr_v4_0_0` are left unranked. The compiled leaderboard is [`benchmarks/v6/summary/`](benchmarks/v6/summary/).

| System | v6 Super-Loss | 95% CI | Held-out | UTMOS | WER % | Tile % | Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Piper en_US-amy-medium (VITS, 22.05 kHz) | 0.0588 | [0.0552, 0.0983] | 0.0036 | 4.4428 | 3.549 | 22.43 | 9.524× · 3995WX |
| Piper VITS lessac-medium (ONNX) | 0.0862 | [0.0761, 0.116] | 0.0146 | 4.3182 | 3.39 | 34.07 | 18.36× · Apple M4 Max |
| Real Human Jenny Studio L0 (48 kHz)† | 0.0891 | [0.0749, 0.1389] | 0.0011 | 4.3718 | 3.515 | 18.05 | — |
| Spark-TTS 0.5B (BiCodec, 16 kHz) | 0.1075 | [0.0798, 0.1379] | 0.016 | 4.3152 | 2.807 | 23.71 | — |
| Real Human HiFi-TTS test-clean (44.1 kHz) | 0.1152 | [0.0919, 0.1557] | 0.1299 | 4.0679 | 1.6 | 19.46 | — |
| Coqui VITS-LJSpeech (22.05 kHz) | 0.1204 | [0.1162, 0.1414] | 0 | 4.372 | 3.178 | 21.15 | 1.525× · 3995WX |
| Qwen3-TTS 0.6B (MLX Metal) | 0.1276 | [0.0979, 0.1744] | 0.1022 | 4.239 | 3.443 | 40.86 | 4.41× · Apple M4 Max |
| Parler-TTS Mini v1 (DAC Codec, 44.1 kHz) | 0.1334 | [0.1237, 0.1597] | 0.0721 | 4.1935 | 3.178 | 23.81 | 0.009× · 3995WX |
| Real Human LibriTTS-R dev-clean (24 kHz) | 0.1531 | [0.1416, 0.1784] | 0.0424 | 4.2579 | 1.55 | 22.03 | — |
| VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz) | 0.1572 | [0.1244, 0.1978] | 0.099 | 4.3462 | 4.82 | 21.96 | 1.278× · 3995WX |
| Chatterbox 0.5B (Resemble AI, 24 kHz) | 0.1621 | [0.1367, 0.1943] | 0 | 4.3933 | 2.701 | 35.22 | — |
| Piper en_US-ryan-high (VITS, 22.05 kHz) | 0.166 | [0.1097, 0.2694] | 0.1646 | 4.3056 | 5.456 | 29.59 | 1.556× · 3995WX |
| Kokoro-82M (INT8 ONNX CPU) | 0.2195 | [0.2066, 0.2373] | 0 | 4.4827 | 2.648 | 23.75 | 4.67× · Apple M4 Max |
| StyleTTS 2 (LJSpeech, 24 kHz) | 0.2248 | [0.2117, 0.2399] | 0 | 4.4521 | 2.542 | 24.14 | — |
| Supertone Supertonic 3 (ONNX, 16k archive) | 0.2565 | [0.2387, 0.2751] | 0 | 4.4432 | 2.278 | 24.91 | 3.19× · Apple M4 Max |
| Phonon-31M (Q8 GGUF) | 0.26 | [0.2386, 0.2809] | 0 | 4.4275 | 3.019 | 33.39 | 35.85× · Apple M4 Max |
| Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz) | 0.2627 | [0.2523, 0.289] | 0.2565 | 3.7931 | 3.39 | 20.58 | 12.488× · 3995WX |
| Kokoro-82M (FP32 RTX 4090 GPU) | 0.265 | [0.2499, 0.2946] | 0 | 4.5099 | 2.595 | 28.83 | 67.13× · NVIDIA RTX 4090 |
| Microsoft SpeechT5 + HiFi-GAN (16 kHz) | 0.283 | [0.2609, 0.3108] | 0.0524 | 4.2363 | 2.331 | 27.94 | 0.744× · 3995WX |
| Kokoro v1.0 Multi-Lang FP32 (Sherpa-ONNX, 24 kHz) | 0.3329 | [0.3116, 0.3649] | 0.1371 | 4.1025 | 3.814 | 27.69 | 1.129× · 3995WX |
| Zonos v0.1 transformer (Zyphra, 44.1 kHz) | 0.3464 | [0.307, 0.394] | 0.2248 | 4.0306 | 4.555 | 25.2 | — |
| Silero TTS v3_en (48 kHz) | 0.3591 | [0.3436, 0.3964] | 0.3741 | 3.5916 | 3.443 | 38.87 | 2.932× · 3995WX |
| **XSR v6 Kestrel (Pure-Rust INT8, 48 kHz)** | **0.3711** | **[0.3593, 0.3943]** | **0.1797** | **3.9599** | **3.125** | **24.13** | **27.16× · 3995WX** *(68.0× M3 Ultra)* |
| XSR v5.0.0 (Pure-Rust INT8, 48 kHz) *(legacy v5; off hero per RT-7)* | 0.3914 | [0.3832, 0.4152] | 0.1908 | 3.9357 | 3.496 | 24.56 | 72.01× · Apple M3 Ultra |
| Nano-Edge v23 (ONNX) | 0.3933 | [0.3758, 0.4167] | 0 | 4.4648 | 2.436 | 27.65 | 226.42× · Apple M4 Max |
| Facebook MMS-TTS eng (VITS, 16 kHz) | 0.4099 | [0.3681, 0.4802] | 0.3902 | 4.1036 | 7.256 | 22.73 | 1.792× · 3995WX |
| VITS-VCTK (Sherpa-ONNX, 22.05 kHz) | 0.4143 | [0.3755, 0.4699] | 0.4239 | 4.0644 | 7.468 | 33.21 | 1.575× · 3995WX |
| Kyutai Pocket-TTS (100M, 24 kHz) | 0.4495 | [0.4261, 0.4822] | 0 | 4.3618 | 2.331 | 30.27 | 1.603× · 3995WX |
| F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz) | 0.4781 | [0.4565, 0.4998] | 0 | 4.3802 | 2.542 | 19.73 | 0.006× · 3995WX |
| Soprano 1.1 80M (RTX 3090 GPU) | 0.4794 | [0.4556, 0.5225] | 0.0744 | 4.2048 | 3.602 | 32.58 | 2.91× · NVIDIA RTX 3090 |
| KittenTTS Nano 0.1 (ONNX) | 0.5242 | [0.5035, 0.5473] | 0.294 | 3.8087 | 2.966 | 40.38 | 20.54× · Apple M4 Max |
| Suno Bark Small (EnCodec LLM, 24 kHz) | 0.7236 | [0.67, 0.786] | 0.7684 | 3.4774 | 8.475 | 32.54 | 0.019× · 3995WX |
| Pivo 1.4M (ONNX, 16 kHz) | 0.7888 | [0.7536, 0.8133] | 0.3693 | 4.3215 | 2.383 | 64.05 | 39.58× · Apple M4 Max |
| eSpeak NG 1.52 (formant, 22.05 kHz) | 1.0029 | [0.9725, 1.0429] | 1.2544 | 1.9559 | 5.561 | 27.09 | — |
| MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz) | 1.3479 | [1.2431, 1.4604] | 3.0692 | 2.9221 | 36.229 | 30.64 | 1.083× · 3995WX |

> † *Human narrator Jenny (48 kHz) is scored on 153 in-domain recordings (`jenny_test153_48k`) with different sentences from the 100-sentence `dev_clean100_cased` benchmark — reference only, not ranked against systems on the same text. Her Whisper WER (3.515%) sits at the 3.5% hinge, showing the ASR judge floor for this voice lies at the knee.*

### Measured today

| What | Value | Source and caveat |
| :--- | :--- | :--- |
| v6 graph speed, one Apple M3 Ultra core | **74.8× real time**, 9.09 ms compute TTFA | Measured on a v6-graph test bundle, not the release weights. The v5.0.0 bundle in the same build: 74.4×. |
| v6 graph speed, one core of AMD Ryzen Threadripper PRO 3995WX (Zen 2) | 18.8× real time (v5.0.0: 17.6×) | Measured while the machine's other cores were busy. A like-for-like ratio, not a quiet-core figure. |
| Bit-exactness | SHA-256-identical 48 kHz output on AVX2, NEON, scalar, and streaming | Verified on the shipped v5.0.0 bundle and on a v6-graph test bundle. The released v6.0.0 bundle is re-verified at release. |
| Benchmark judge statistics | see [the sentinel table](#an-independent-classifier-and-its-limits) | From the classifier's training receipt. |
| Architecture pilot | see [below](#pilot-one-objective-two-vocoder-graphs) | Single seed per arm; not a proof. |

---

## What is new in v6

**A training objective with an audit built in (`hvo6`).** Eight differentiable loss families follow the path from the glottis to the lips: F1 glottal source, F2 frication and air, F3 stop-release transients, F4 vocal tract, F5 coupled dynamics across those stages, F6 phase, F7 breath, F8 residual frame-clock excess. Of 45 sub-terms, 31 are trained and 14 are *sentinels* with weight exactly zero. Sentinels are measured on a held-out controller set. A family's share of each update shrinks when its trained terms improve and its sentinels do not, and the total auxiliary step is capped at 15% of the core gradient norm and projected so that it cannot oppose the reconstruction loss. The objective is training-only and adds nothing to inference.

**A benchmark calibrated on held-out speakers (`v6 Super-Loss`, formula `xsr.hpl_v6_superloss/v3`).** Eleven terms in three pillars. The nine signal-level terms are zero inside quantile ranges of 40 human speakers who are not the training voice. A missing measurement leaves a system unranked instead of scoring zero. Details and limits are [below](#the-v6-super-loss-benchmark).

**A source that varies from cycle to cycle.** The v6 vocoder (5.65 M parameters; v5: 3.91 M) adds cycle-level jitter and shimmer to its harmonic oscillator, gates 4–16 kHz noise once per pitch period, and replaces the v5 noise-band layout, whose stacked 12 kHz edges produced a spectral ridge, with 128 smoothly spaced bands. The acoustic model learns how each class of pause shrinks with speaking rate and draws a separate timbre for each breath.

**The same bit-exact runtime.** The v6 graph runs through the existing pure-Rust engine with exact integer kernels on every instruction set.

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
  -> iSTFT + DSP   2048-point inverse FFT (480-sample hop) -> 68 Hz high-pass -> -16 LUFS gain -> true-peak limiter -> TPDF dither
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

The objective and the benchmark come from the same forensic findings, so the composite is partly in-sample for XSR v6.0.0 and for no other system. This table matches [`benchmarks/v6/README.md`](benchmarks/v6/README.md) (`enforce_sentinel_split=True`, sentinel weight `0.0`), with the two "indirectly pressured" labels our red team required.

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

The certified **XSR v6.0.0 "Kestrel"** Pure-Rust SafeTensors INT8 bundle ships directly in [`models/xsr-v6.0.0-jenny-48k/`](models/xsr-v6.0.0-jenny-48k/) (`57.2 MiB`, Apache-2.0, zero Python/ONNX/BLAS runtime dependencies):

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli
./target/release/xsr verify --model models/xsr-v6.0.0-jenny-48k
./target/release/xsr stream --model models/xsr-v6.0.0-jenny-48k --voice jenny --seed 42 \
  --text "Streaming forty-eight kilohertz speech on one CPU core, in pure Rust." -o xsr.wav
```

| File (`models/xsr-v6.0.0-jenny-48k/`) | Size | SHA-256 |
| :--- | ---: | :--- |
| `acoustic.int8.safetensors` | 48.9 MB | `00edf6d666da472af8f7699a843b24b5fed142eed96d94389dcbbd76deccbf2c` |
| `vocos.int8.safetensors` | 5.56 MB | `df686261ad1e0b1e14bc29b859766d18994f40952cba83d97c1010f26742e9eb` |
| `lexicon.tsv` | 5.37 MB | `4adc19cd93cc784af96805d7d893e0fbae75e2accb81ea7e91a45aa952335c65` |
| `oov_g2p.safetensors` | 218 KB | `dd8cab3f781858ffbeb57f7e526b37aebe0dd90958c91cea88b2920ee9c5db0c` |
| `arch.json` | 3.1 KB | `673d81919975d5fe4e608fdec43a44246588a3a647dad3ed85d64b83b79481e6` |
| `provenance.json` | 1.2 KB | `20b80441c0d16ed6f169c850ad3a3f85f913024801fd2081dd62c2119d686db3` |
| `MANIFEST.json` | 910 B | `8a04c7d03779b7725aa347df6515e482c0465177c6807fe547c95edfbcabc532` |

- `--speed 0.80..1.50`, `--seed`, and `--prosody-temp` control rate and variation; `--stdin` produces the same bytes as `--text`.
- `xsr bench --model <bundle> --prec int8 --iters 15 --json` with `RAYON_NUM_THREADS=1` measures one-core throughput and compute TTFA.

## Developer commands

```bash
cargo test --workspace                                   # Rust unit and parity tests
python3 benchmarks/v6/validate_benchmarks.py --strict --require-ranked-humans
cargo run -p xsr-score -- validate --strict --require-ranked-humans --check
python3 scripts/plot_hero_kestrel.py                     # render Kestrel hero PNG + paper Fig 1 PDF
XSR_PAPER_FINAL=1 ./docs/paper/build.sh                  # release white paper build (fails if any pending marker remains)
```

## Limitations

- No listening test has been run. All quality numbers come from signal measures, a MOS predictor, or a recognizer.
- We designed the benchmark and trained against losses that resemble most of its signal terms. Read the held-out sub-score, and the raw UTMOS and WER columns, before the composite.
- 37 of the 40 anchor speakers come from LibriTTS-R, a corpus whose audio was processed by a speech-restoration model.
- The onset-sharpness term depends on the noise floor in stop closures; a rise time should be read with that floor.
- One English narrator, read speech. No voice cloning and no other languages.

## Citation

```bibtex
@misc{taylor2026xsrv6,
  author       = {Taylor, Jepson and Butler, Ricky Ray and Morrow, Jordan and Alexander, Alton and Hildebrandt, Jordan and Jirongo, Besterlyne},
  title        = {{XSR v6.0}: Physiological-True Living Speech at 48\,{kHz} in Pure Rust},
  year         = {2026},
  howpublished = {NEVERHUMAN Research Technical Report, \url{https://github.com/neverhuman/xsr}}
}
```
