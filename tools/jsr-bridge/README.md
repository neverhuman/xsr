# Forward JSR tools

Build the bridge with `cargo test --manifest-path tools/jsr-bridge/Cargo.toml --locked`. The separate Cargo workspace uses a sibling `jsr` checkout at `5b69bf1a92507140e4d40baa68c5b431c9d26a1e`. The bridge is used for alignment, offline corpus review, and teacher features.

The source snapshot came from `xbabe0:~/xsr_v2_prep/build/xsr/tools/jsr-bridge`. The upstream snapshot has no Git metadata. The entries below identify the imported files before adapting the XSR text API.

| File | Source SHA-256 |
| --- | --- |
| `src/lib.rs` | `600c6ac3e5ff9e602e43cd93c044f12220cc5cf9ddcc78b0a8462b392cf09917` |
| `src/bin/xsr_jsr_align.rs` | `e8b0a2317ced543fd502cdfe74f5c081a27e7be4b37822cf7064698c3c9bb863` |
| `src/bin/xsr_roundtrip.rs` | `fdcc1d1ac1e487d90a1c4cf3099e81b7138cb1e13e1e30a5415e53cff3ccd78e` |

`xsr_jsr_align` reads a tab-separated manifest with utterance ID, audio path, original sample rate, optional comma-separated XSR phone IDs, and reference text. Supply `--lexicon` when the phone ID field is empty. `--dump-latents` writes 25 Hz Q10 signed little-endian encoder states and a TSV index of frame offsets and counts. Pin the alignment head, encoder bundle, lexicon, and timestamp origin in the training receipt.
