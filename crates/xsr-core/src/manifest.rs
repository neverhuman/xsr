//! `xsr.bundle/v1` architecture schema & SHA-256 manifest verification.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::XsrError;

pub const BUNDLE_SCHEMA: &str = "xsr.bundle/v1";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ConformerArch {
    pub d_model: usize,
    pub n_heads: usize,
    pub kv_heads: usize,
    pub ffn_mult: usize,
    pub ffn_act: String,
    pub conv_kernel: usize,
    pub chunk: usize,
    pub left_context: usize,
    pub dropout: f32,
    pub norm_affine: bool,
    pub qk_rmsnorm: bool,
    pub layer_scale_init: f32,
    pub family: String,
    pub n_blocks: usize,
    pub lower_blocks: usize,
    pub middle_blocks: usize,
    pub final_blocks: usize,
    pub d_spk: usize,
}

impl ConformerArch {
    pub fn effective_kv_heads(&self) -> usize {
        if self.kv_heads == 0 {
            self.n_heads
        } else {
            self.kv_heads
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AcousticArch {
    pub vocab_size: usize,
    pub num_speakers: usize,
    pub d_spk: usize,
    pub n_mels: usize,
    pub d_up: usize,
    pub d_post: usize,
    pub postnet_layers: usize,
    #[serde(default)]
    pub causal_dur_pred: bool,
    pub text_enc: ConformerArch,
    pub decoder: ConformerArch,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VocosArch {
    pub n_mels: usize,
    pub d_model: usize,
    pub ffn_mult: usize,
    pub n_blocks: usize,
    pub conv_kernel: usize,
    pub layer_scale_init: f32,
    pub n_bins: usize,
    #[serde(default)]
    pub lookahead: usize,
    /// Output sample rate in Hz (`0` -> legacy default `16_000`; `24_000` for studio v2.0).
    #[serde(default)]
    pub sample_rate: u32,
    /// STFT hop in samples (`0` -> legacy default `160`; `256` for 24 kHz 93.75 fps).
    #[serde(default)]
    pub hop_samples: usize,
    /// STFT window length in samples (`0` -> legacy default `400`; `480` for 16k COLA; `1024` for 24k COLA).
    #[serde(default)]
    pub win_samples: usize,
    /// FFT size (`0` -> derived from `(n_bins - 1) * 2`, e.g. `512` or `1024`).
    #[serde(default)]
    pub fft_size: usize,
    /// Use exact-COLA periodic Hann window (`false` for legacy v1.0.0; `true` for v1.1/v2.0).
    #[serde(default)]
    pub periodic_hann: bool,
    /// Use zero-trig Soft-Cubic complex STFT head `Z = (a^2 + b^2 + 1e-3)(a + jb)` (v2.0).
    #[serde(default)]
    pub soft_cubic_head: bool,
}

impl VocosArch {
    pub fn effective_sample_rate(&self) -> u32 {
        if self.sample_rate == 0 {
            16_000
        } else {
            self.sample_rate
        }
    }

    pub fn effective_hop_samples(&self) -> usize {
        if self.hop_samples == 0 {
            160
        } else {
            self.hop_samples
        }
    }

    pub fn effective_win_samples(&self) -> usize {
        if self.win_samples == 0 {
            400
        } else {
            self.win_samples
        }
    }

    pub fn effective_fft_size(&self) -> usize {
        if self.fft_size == 0 {
            self.n_bins.saturating_sub(1) * 2
        } else {
            self.fft_size
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ArchConfig {
    pub schema: String,
    pub folded_layerscale: bool,
    pub acoustic: AcousticArch,
    pub vocos: VocosArch,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FileEntry {
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BundleManifest {
    pub schema: String,
    pub precision: String,
    pub files: BTreeMap<String, FileEntry>,
}

pub fn sha256_file(path: &Path) -> Result<(u64, String), XsrError> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok((total, hex))
}

pub fn verify_manifest(dir: &Path) -> Result<BundleManifest, XsrError> {
    let mp = dir.join("MANIFEST.json");
    let raw = std::fs::read(&mp)?;
    let manifest: BundleManifest = serde_json::from_slice(&raw)
        .map_err(|e| XsrError::Format(format!("MANIFEST.json: {e}")))?;
    if manifest.schema != BUNDLE_SCHEMA {
        return Err(XsrError::Format(format!(
            "unsupported bundle schema {}, expected {BUNDLE_SCHEMA}",
            manifest.schema
        )));
    }
    for (name, entry) in &manifest.files {
        let p = dir.join(name);
        let (bytes, sha) = sha256_file(&p)?;
        if bytes != entry.bytes || sha != entry.sha256 {
            return Err(XsrError::Checksum {
                file: name.clone(),
                expected: entry.sha256.clone(),
                actual: sha,
            });
        }
    }
    Ok(manifest)
}

pub fn load_arch(dir: &Path) -> Result<ArchConfig, XsrError> {
    let raw = std::fs::read(dir.join("arch.json"))?;
    let arch: ArchConfig =
        serde_json::from_slice(&raw).map_err(|e| XsrError::Format(format!("arch.json: {e}")))?;
    if arch.schema != BUNDLE_SCHEMA {
        return Err(XsrError::Format(format!(
            "unsupported arch schema {}",
            arch.schema
        )));
    }
    Ok(arch)
}
