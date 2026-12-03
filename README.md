# XSR — Ultra-Fast Pure-Rust INT8 Streaming TTS

**Exact Architectural Reverse of [JSR / Isosyll](https://github.com/neverhuman/jsr) ASR**

XSR inverts every stage of JSR's 31.5× real-time single-core CPU speech recognizer into a single-pass, streaming-capable, pure-Rust INT8 Text-to-Speech engine with zero Python, PyTorch, ONNX Runtime, or external BLAS dependencies at inference time.

## Exact Reverse Architecture

```text
Text
  → [xsr-text]   Deterministic normalizer + MFA-derived English lexicon + OOV G2P (70 ARPAbet + pauses)
  → [TextEnc]    Lightweight RoPE Conformer (INT8 PackedI8) + Speaker Embedding
  → [VarAdaptor] Duration (100 Hz) + Sub-Frame 4:1 Pack (100 Hz → 25 Hz) + Pitch (F0/VUV) + Energy
  → [Acoustic]   Exact JSR Chunked/Multirate (25 ↔ 12.5 Hz) RoPE Conformer (INT8 AVX2 / AVX-512 / NEON)
  → [UpStem]     Exact inverse of CausalStem: 25 Hz → 50 Hz → 100 Hz Sub-Pixel + Causal DW-Conv + InvCMVN
  → [XsrVocos]   Causal 100 Hz INT8 ConvNeXt → 257 complex STFT → 512-pt 0-ULP IRFFT + 400w/160h Hann OLA
  → 16 kHz PCM16
```

## Key Properties

- **100% JSR Building Blocks:** Reuses JSR's exact 80-bin HTK log-mel (`16 kHz`, `400`-win / `160`-hop, `512`-pt FFT), `GlobalCMVN`, `25 ↔ 12.5 Hz` Multirate RoPE Conformer, causal depthwise convolutions, per-row centered zero-saturation INT8 GEMM (`|x_q|, |w_q| ≤ 127`), and 0-ULP portable FFT math.
- **No 16 kHz Neural Convolutions:** The heavy Conformer trunk runs at **25 Hz** (and **12.5 Hz** in multirate mid blocks), and the neural vocoder (`XsrVocos`) runs strictly at **100 Hz** before a lossless 512-pt iSTFT + periodic squared-Hann OLA (`w² ∈ [0.853, 1.018]`).
- **One Weight Bundle, Streaming & Offline:** Multi-chunk training (`chunk ∈ {0, 4, 8}`) lets the same ~10–22 MB INT8 safetensors bundle run in **160 ms streaming mode** or full-utterance offline batch mode.
- **Same English ASR Training Corpora:** Trains directly on LibriSpeech 460h/960h parquet shards and prebuilt 33.3M MFA phone alignments (`/mnt/xbabe3-external/jsr`) with automated round-trip `isosyll` ASR WER verification.

## Quick Commands

```bash
just test-py          # Python feature parity, causality, MFA, & export tests
just test-rust        # Pure-Rust kernel, IRFFT/OLA, text, & engine parity tests
just prep-cache       # Build GlobalCMVN, lexicon, & F0/energy caches on /mnt/xbabe3-external/xsr
just train-d0         # 1-speaker D0 overfit verification gate (<15 min on RTX 3090)
just train-vocos      # Stage 1: Causal 100 Hz XsrVocos GAN pretraining
just train-acoustic   # Stage 2: 460h clean multi-speaker XSR-S-MR acoustic pretraining
just train-e2e        # Stage 3: Joint Acoustic + Vocos adversarial fine-tuning
```
