//! Architecture schemas and SHA-256 bundle verification.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::XsrError;

pub const BUNDLE_SCHEMA: &str = "xsr.bundle/v1";
pub const BUNDLE_SCHEMA_V2: &str = "xsr.bundle/v2";
pub const BUNDLE_SCHEMA_V3: &str = "xsr.bundle/v3";
pub const BUNDLE_SCHEMA_V4: &str = "xsr.bundle/v4";
pub const BUNDLE_SCHEMA_V5: &str = "xsr.bundle/v5";
pub const BUNDLE_SCHEMA_V6: &str = "xsr.bundle/v6";

fn supported_schema(schema: &str) -> bool {
    matches!(
        schema,
        BUNDLE_SCHEMA
            | BUNDLE_SCHEMA_V2
            | BUNDLE_SCHEMA_V3
            | BUNDLE_SCHEMA_V4
            | BUNDLE_SCHEMA_V5
            | BUNDLE_SCHEMA_V6
    )
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProsodyWhiteningArch {
    pub log_f0_mean: f32,
    pub log_f0_std: f32,
    pub log_e_mean: f32,
    pub log_e_std: f32,
    pub vuv_logit_mean: f32,
    pub vuv_logit_std: f32,
    pub ap_logit_mean: [f32; 4],
    pub ap_logit_std: [f32; 4],
}

impl Default for ProsodyWhiteningArch {
    fn default() -> Self {
        Self {
            log_f0_mean: 5.0,
            log_f0_std: 0.5,
            log_e_mean: -2.9378,
            log_e_std: 1.6344,
            vuv_logit_mean: 0.0,
            vuv_logit_std: 1.0,
            ap_logit_mean: [0.0; 4],
            ap_logit_std: [1.0; 4],
        }
    }
}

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
    #[serde(default)]
    pub punctuation_prosody: bool,
    #[serde(default)]
    pub use_flow_refiner: bool,
    #[serde(default)]
    pub flow_steps: usize,
    #[serde(default)]
    pub flow_dim: usize,
    #[serde(default)]
    pub flow_layers: usize,
    #[serde(default)]
    pub v3_textplan: bool,
    #[serde(default)]
    pub anti_checkerboard: bool,
    #[serde(default)]
    pub use_prosody_flow: bool,
    #[serde(default)]
    pub prosody_flow_steps: usize,
    #[serde(default)]
    pub prosody_flow_dim: usize,
    #[serde(default)]
    pub predict_ap_4band: bool,
    #[serde(default)]
    pub stochastic_flow_sigma: f32,
    #[serde(default)]
    pub v4_textplan: bool,
    #[serde(default)]
    pub use_bidir_clause_enc: bool,
    #[serde(default)]
    pub bidir_clause_dim: usize,
    #[serde(default)]
    pub bidir_clause_layers: usize,
    #[serde(default)]
    pub use_clause_plan_flow: bool,
    #[serde(default)]
    pub clause_plan_dim: usize,
    #[serde(default)]
    pub use_shortcut_flow: bool,
    #[serde(default)]
    pub use_acoustic_film: bool,
    #[serde(default)]
    pub retire_dur_pred: bool,
    #[serde(default)]
    pub rate_aware_elastic: bool,
    #[serde(default)]
    pub refiner_lookahead: usize,
    #[serde(default)]
    pub learned_rate_elastic: bool,
    #[serde(default)]
    pub breath_timbre_dim: usize,
    #[serde(default)]
    pub rate_pause_exponents: Option<Vec<f32>>,
    #[serde(default)]
    pub d_style: usize,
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
    /// Output sample rate in Hz (`0` -> legacy default `16_000`; `24_000` or `48_000` for studio v2.0).
    #[serde(default)]
    pub sample_rate: u32,
    /// STFT hop in samples (`0` -> legacy `160`; `240`/`256` @ 24k; `480` @ 48k).
    #[serde(default)]
    pub hop_samples: usize,
    /// STFT window length in samples (`0` -> legacy `400`; `480` @ 16k; `960`/`1024` @ 24k; `1920` @ 48k).
    #[serde(default)]
    pub win_samples: usize,
    /// FFT size (`0` -> derived from `(n_bins - 1) * 2`, e.g. `512`, `1024`, or `2048`).
    #[serde(default)]
    pub fft_size: usize,
    /// Use exact-COLA periodic Hann window (`false` for legacy v1.0.0; `true` for v1.1/v2.0).
    #[serde(default)]
    pub periodic_hann: bool,
    /// Use zero-trig Soft-Cubic complex STFT head `Z = (a^2 + b^2 + 1e-3)(a + jb)` (v2.0).
    #[serde(default)]
    pub soft_cubic_head: bool,
    /// Append log-F0, voiced probability and log-energy to each normalized mel frame.
    #[serde(default)]
    pub prosody_conditioning: bool,
    /// Enable Chebyshev Nyquist-capped Causal Harmonic-Plus-Noise Source (NSF-Vocos).
    #[serde(default)]
    pub use_hns: bool,
    /// Maximum harmonics synthesized by HNS (48 for v2.0 studio; 8 for legacy preview).
    #[serde(default)]
    pub hns_harmonics: usize,
    /// Inject STFT(exc) via learned complex harmonic spectral mask before iSTFT.
    #[serde(default)]
    pub hns_spectral_residual: bool,
    /// Enable XSR v3.0.0 3-component causal vocoder (H_h * E_harm + G_n(80-ERB) * E_noise + T).
    #[serde(default)]
    pub three_comp_v3: bool,
    /// Enable XSR v4.0.0 4-component LivingVoice causal vocoder (LF-HNS K=88 + Glottal 96-ERB + Unclamped H_h + Post-iSTFT Bursts).
    #[serde(default)]
    pub four_comp_v4: bool,
    /// Enable XSR v5.0.0 Source-True causal vocoder (K=48 LF-HNS <=10 kHz, 427 harm_bins,
    /// per-band energy-normalized 96-ERB pre-STFT glottal+burst noise, ZERO T, ZERO burst_head).
    #[serde(default)]
    pub source_true_v5: bool,
    /// Enable XSR v6.0.0 Source-True studio vocoder (d_model=320, 128 smooth tempered-ERB bands,
    /// 10-ch source_ctrl_head wiring AR(1) jit/shim + 4-16 kHz HF noise gate, strided exc_in/mid).
    #[serde(default)]
    pub source_true_v6: bool,
    /// Disable 3-tap quiet-frame ERB gain smoothing (always disabled in v5/v6; optional ablation in v4).
    #[serde(default)]
    pub no_quiet_smooth: bool,
    /// Number of harmonic/transient FFT bins (`683` v3, `768` v4, `427` v5/v6 = ~10 kHz).
    #[serde(default)]
    pub harm_bins: usize,
    /// Number of ERB noise-gain bands (`80` v3, `96` v4/v5, `128` smooth ERB in v6).
    #[serde(default)]
    pub n_erb_noise: usize,
    /// Number of early ConvNeXt blocks receiving 1-frame right lookahead within total `lookahead` budget (v6: 2).
    #[serde(default)]
    pub lookahead_blocks: usize,
    /// Temporal decimation stride for `exc_in` / `exc_mid` projections (`0` or `1` -> full hop; `4` -> 480->120 in v6).
    #[serde(default)]
    pub exc_stride: usize,
    /// Append 4-band aperiodicity features to each vocoder input frame.
    #[serde(default)]
    pub ap_conditioning: bool,
    /// Hard-zero STFT DC bin 0 and taper bin 1 (0.25x) before IRFFT to prevent infrasonic wander.
    #[serde(default)]
    pub zero_dc_bin: bool,
    /// Keep vocoder weights in FP32 even when acoustic backbone is INT8 (recommended for studio v2.0).
    #[serde(default)]
    pub fp32_weights: bool,
    /// Enable v6.1 4-subframe (2.5 ms) continuous post-iSTFT amplitude gate (`sub_env_head`).
    #[serde(default)]
    pub sub_frame_gate: bool,
    /// Enable v6.1 sparse post-iSTFT 16-tap plosive burst synthesizer (`burst_head`) on `source_true_v6`.
    #[serde(default)]
    pub use_burst_head: bool,
    /// Use periodic sqrt(Hann) = sin(pi*n/W) analysis/synthesis window (0.000 dB 100 Hz ripple at 50% overlap).
    #[serde(default)]
    pub sqrt_hann: bool,
    /// Sample-level linear voicing/shimmer ramp across each hop (eliminates 10 ms voicing brick-wall).
    #[serde(default)]
    pub smooth_gv_ramp: bool,
    /// Number of causal minimum-phase cepstral orders predicted per STFT sub-frame (`0` = complex `(m_re, m_im)`; `64` = v6.1).
    #[serde(default)]
    pub cepstral_orders: usize,
    /// Number of STFT synthesis sub-hops per 100 Hz vocoder backbone frame (`0`/`1` = 100 Hz; `2` = 200 Hz K=4 COLA on win=960).
    #[serde(default)]
    pub stft_sub_hops: usize,
    /// Explicit harmonic filter mode ID (`""`/`"legacy"` for `cepstral_orders == 0`;
    /// `"hilbert_logm_v1"` or `"cepstral_flat_v1"` required when `cepstral_orders > 0`, fail-closed).
    #[serde(default)]
    pub harm_filter_mode: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PostArch {
    /// 4th-order Butterworth HPF cutoff in Hz (`0.0` disables; `68.0` for studio v2.0).
    #[serde(default)]
    pub hpf_hz: f32,
    /// Offline-calibrated static voice gain in dB to hit `-16.0 LUFS` without per-chunk AGC.
    #[serde(default)]
    pub voice_gain_db: f32,
    /// 4x oversampled true-peak lookahead limiter ceiling in dBTP (`-1.5` for studio v2.0).
    #[serde(default = "default_limiter_ceiling")]
    pub limiter_ceiling_dbtp: f32,
    /// Raised-cosine fade-in duration in ms (`6.0` default).
    #[serde(default = "default_fade_in_ms")]
    pub fade_in_ms: f32,
    /// Raised-cosine fade-out duration in ms (`25.0` default).
    #[serde(default = "default_fade_out_ms")]
    pub fade_out_ms: f32,
    /// Deterministic TPDF dither on PCM16 conversion.
    #[serde(default = "default_true")]
    pub tpdf_dither: bool,
}

fn default_limiter_ceiling() -> f32 {
    -1.5
}
fn default_fade_in_ms() -> f32 {
    6.0
}
fn default_fade_out_ms() -> f32 {
    25.0
}
fn default_true() -> bool {
    true
}

impl Default for PostArch {
    fn default() -> Self {
        Self {
            hpf_hz: 0.0,
            voice_gain_db: 0.0,
            limiter_ceiling_dbtp: -1.5,
            fade_in_ms: 0.0,
            fade_out_ms: 0.0,
            tpdf_dither: false,
        }
    }
}

impl VocosArch {
    #[inline]
    pub fn is_source_true_v6(&self) -> bool {
        self.use_hns && self.source_true_v6
    }

    #[inline]
    pub fn has_sub_frame_gate(&self) -> bool {
        self.is_source_true_v6() && self.sub_frame_gate
    }

    #[inline]
    pub fn has_v6_burst_head(&self) -> bool {
        self.is_source_true_v6() && self.use_burst_head
    }

    #[inline]
    pub fn effective_cepstral_orders(&self) -> usize {
        if self.is_source_true_v6() {
            self.cepstral_orders
        } else {
            0
        }
    }

    #[inline]
    pub fn is_hilbert_logm_v1(&self) -> bool {
        self.is_source_true_v6()
            && self.cepstral_orders > 0
            && self.harm_filter_mode == "hilbert_logm_v1"
    }

    #[inline]
    pub fn is_cepstral_flat_v1(&self) -> bool {
        self.is_source_true_v6()
            && self.cepstral_orders > 0
            && self.harm_filter_mode == "cepstral_flat_v1"
    }

    #[inline]
    pub fn effective_stft_sub_hops(&self) -> usize {
        if (self.effective_cepstral_orders() > 0 || self.is_source_true_v5())
            && self.stft_sub_hops > 1
        {
            self.stft_sub_hops
        } else {
            1
        }
    }

    #[inline]
    pub fn effective_istft_hop(&self) -> usize {
        self.effective_hop_samples() / self.effective_stft_sub_hops()
    }

    /// Output dimension of the 100 Hz linear projection `head` (`[head_out_dim, d_model]`).
    #[inline]
    pub fn head_out_dim(&self) -> usize {
        if self.is_hilbert_logm_v1() {
            self.effective_harm_bins() + self.effective_n_erb_noise()
        } else {
            self.effective_stft_sub_hops() * self.spec_sub_stride()
        }
    }

    /// Per-iSTFT-sub-hop spectral row stride stored in `v3_pending_specs_flat`.
    #[inline]
    pub fn spec_sub_stride(&self) -> usize {
        if self.is_hilbert_logm_v1() {
            2 * self.effective_harm_bins() + self.effective_n_erb_noise()
        } else if self.effective_cepstral_orders() > 0 {
            self.effective_cepstral_orders() + self.effective_n_erb_noise()
        } else if self.is_source_true_v5() {
            2 * self.effective_harm_bins() + self.effective_n_erb_noise()
        } else if self.is_three_comp_v3() || self.is_four_comp_v4() {
            4 * self.effective_harm_bins() + self.effective_n_erb_noise()
        } else if self.is_hns_spectral_residual() {
            4 * self.n_bins
        } else {
            2 * self.n_bins
        }
    }

    #[inline]
    pub fn is_source_true_v5(&self) -> bool {
        self.use_hns && (self.source_true_v5 || self.source_true_v6)
    }

    #[inline]
    pub fn is_four_comp_v4(&self) -> bool {
        self.use_hns && self.four_comp_v4 && !self.is_source_true_v5()
    }

    #[inline]
    pub fn is_three_comp_v3(&self) -> bool {
        self.use_hns && self.three_comp_v3 && !self.four_comp_v4 && !self.is_source_true_v5()
    }

    #[inline]
    pub fn is_hns_spectral_residual(&self) -> bool {
        self.use_hns
            && self.hns_spectral_residual
            && !self.three_comp_v3
            && !self.four_comp_v4
            && !self.is_source_true_v5()
    }

    #[inline]
    pub fn effective_lookahead_blocks(&self) -> usize {
        self.lookahead_blocks.min(self.n_blocks).min(self.lookahead)
    }

    #[inline]
    pub fn effective_in_conv_lookahead(&self) -> usize {
        self.lookahead
            .saturating_sub(self.effective_lookahead_blocks())
    }

    #[inline]
    pub fn effective_exc_stride(&self) -> usize {
        self.exc_stride.max(1)
    }

    pub fn input_channels(&self) -> usize {
        self.n_mels
            + if self.prosody_conditioning { 3 } else { 0 }
            + if self.ap_conditioning { 4 } else { 0 }
    }

    pub fn effective_harm_bins(&self) -> usize {
        if self.harm_bins == 0 {
            if self.source_true_v5 || self.source_true_v6 {
                let default_hb = if self.effective_fft_size() <= 1024 {
                    214
                } else {
                    427
                };
                self.n_bins.min(default_hb)
            } else {
                self.n_bins.min(683)
            }
        } else {
            self.harm_bins.min(self.n_bins)
        }
    }

    pub fn effective_n_erb_noise(&self) -> usize {
        if self.n_erb_noise == 0 {
            if self.source_true_v6 {
                128
            } else if self.source_true_v5 {
                96
            } else {
                80
            }
        } else {
            self.n_erb_noise
        }
    }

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
pub struct Voice {
    pub id: String,
    pub name: String,
    pub speaker: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceCatalog {
    pub default: String,
    pub voices: Vec<Voice>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ArchConfig {
    pub schema: String,
    pub folded_layerscale: bool,
    pub acoustic: AcousticArch,
    pub vocos: VocosArch,
    /// The catalog shares the manifest checksum of arch.json.
    #[serde(default)]
    pub voice_catalog: Option<VoiceCatalog>,
    /// Optional Tier-0 broadcast post-processing parameters (studio v2.0).
    #[serde(default)]
    pub post: Option<PostArch>,
    /// Per-voice Jenny prosody whitening stats (XSR v4.0.0 — replaces hardcoded 5.0 / 0.5!).
    #[serde(default)]
    pub prosody_whitening: Option<ProsodyWhiteningArch>,
}

impl ArchConfig {
    pub fn validate(&self) -> Result<(), XsrError> {
        let v = &self.vocos;
        let fft = v.effective_fft_size();
        let win = v.effective_win_samples();
        let hop = v.effective_hop_samples();
        let exc_stride = v.effective_exc_stride();
        let sub_hops = v.effective_stft_sub_hops();
        let istft_hop = hop / sub_hops;
        if self.acoustic.n_mels != v.n_mels
            || v.n_mels == 0
            || !matches!(fft, 512 | 1024 | 2048)
            || v.n_bins != fft / 2 + 1
            || hop == 0
            || hop % sub_hops != 0
            || !(1..win).contains(&istft_hop)
            || win > fft
            || v.lookahead >= v.conv_kernel
            || (v.use_hns && hop % exc_stride != 0)
            || v.effective_cepstral_orders() > fft / 2
        {
            return Err(XsrError::Format(
                "incompatible acoustic/vocoder geometry".into(),
            ));
        }
        let cep_orders = v.effective_cepstral_orders();
        if cep_orders > 0 {
            match v.harm_filter_mode.as_str() {
                "hilbert_logm_v1" => {
                    if cep_orders < 2 || v.effective_harm_bins() < 2 || !matches!(sub_hops, 1 | 2) {
                        return Err(XsrError::Format(
                            "invalid hilbert_logm_v1 vocoder configuration".into(),
                        ));
                    }
                }
                "cepstral_flat_v1" => {}
                other => {
                    return Err(XsrError::Format(format!(
                        "source_true_v6 with cepstral_orders > 0 requires explicit harm_filter_mode ('hilbert_logm_v1' or 'cepstral_flat_v1'), got {:?}",
                        other
                    )));
                }
            }
        } else if !v.harm_filter_mode.is_empty() && v.harm_filter_mode != "legacy" {
            return Err(XsrError::Format(format!(
                "unexpected harm_filter_mode {:?} when cepstral_orders == 0",
                v.harm_filter_mode
            )));
        }
        if matches!(
            self.schema.as_str(),
            BUNDLE_SCHEMA_V2
                | BUNDLE_SCHEMA_V3
                | BUNDLE_SCHEMA_V4
                | BUNDLE_SCHEMA_V5
                | BUNDLE_SCHEMA_V6
        ) {
            let geom = (
                v.sample_rate,
                v.hop_samples,
                v.fft_size,
                v.win_samples,
                v.n_mels,
            );
            let valid_v2_geom = matches!(
                geom,
                (24_000, 256, 1024, 1024, 100)
                    | (24_000, 240, 1024, 960, 100)
                    | (48_000, 480, 2048, 1920, 128)
                    | (48_000, 480, 2048, 1440, 128)
                    | (48_000, 480, 1024, 960, 128)
                    | (48_000, 480, 1024, 720, 128)
                    | (48_000, 480, 512, 480, 128)
            );
            if !valid_v2_geom || !v.periodic_hann || !v.soft_cubic_head || !self.folded_layerscale {
                return Err(XsrError::Format("invalid v2 native audio profile".into()));
            }
            let catalog = self
                .voice_catalog
                .as_ref()
                .ok_or_else(|| XsrError::Format("v2 requires a voice catalog".into()))?;
            let mut ids = std::collections::BTreeSet::new();
            let mut speakers = std::collections::BTreeSet::new();
            for voice in &catalog.voices {
                if voice.id.is_empty()
                    || !voice
                        .id
                        .bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
                    || voice.name.trim().is_empty()
                    || voice.speaker >= self.acoustic.num_speakers
                    || !ids.insert(voice.id.as_str())
                    || !speakers.insert(voice.speaker)
                {
                    return Err(XsrError::Format(format!(
                        "invalid or duplicate voice {}",
                        voice.id
                    )));
                }
            }
            if !ids.contains(catalog.default.as_str()) {
                return Err(XsrError::Format(
                    "catalog default must name a voice ID".into(),
                ));
            }
        } else if self.voice_catalog.is_some() {
            return Err(XsrError::Format("voice catalogs require bundle v2".into()));
        }
        Ok(())
    }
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
    if !supported_schema(&manifest.schema) {
        return Err(XsrError::Format(format!(
            "unsupported bundle schema {}",
            manifest.schema
        )));
    }
    if matches!(
        manifest.schema.as_str(),
        BUNDLE_SCHEMA_V2
            | BUNDLE_SCHEMA_V3
            | BUNDLE_SCHEMA_V4
            | BUNDLE_SCHEMA_V5
            | BUNDLE_SCHEMA_V6
    ) {
        if !matches!(manifest.precision.as_str(), "fp32" | "int8") {
            return Err(XsrError::Format(
                "invalid v2/v3/v4/v5/v6 bundle precision".into(),
            ));
        }
        for name in [
            "arch.json".to_owned(),
            format!("acoustic.{}.safetensors", manifest.precision),
        ] {
            if !manifest.files.contains_key(&name) {
                return Err(XsrError::Format(format!("manifest lacks {name}")));
            }
        }
        let voc_exact = format!("vocos.{}.safetensors", manifest.precision);
        let has_vocoder = manifest.files.contains_key(&voc_exact)
            || (manifest.precision == "int8"
                && manifest.files.contains_key("vocos.fp32.safetensors"));
        if !has_vocoder {
            return Err(XsrError::Format(format!("manifest lacks {voc_exact}")));
        }
        if dir.join("lexicon.tsv").exists() && !manifest.files.contains_key("lexicon.tsv") {
            return Err(XsrError::Format("manifest lacks lexicon.tsv".into()));
        }
        if dir.join("oov_g2p.safetensors").exists()
            && !manifest.files.contains_key("oov_g2p.safetensors")
        {
            return Err(XsrError::Format(
                "manifest lacks oov_g2p.safetensors".into(),
            ));
        }
    }
    for (name, entry) in &manifest.files {
        let name_path = Path::new(name);
        if name_path.file_name().and_then(|s| s.to_str()) != Some(name) {
            return Err(XsrError::Format(format!(
                "invalid manifest filename {name}"
            )));
        }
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
    let arch = load_arch(dir)?;
    if arch.schema != manifest.schema {
        return Err(XsrError::Format(
            "architecture and manifest schemas differ".into(),
        ));
    }
    Ok(manifest)
}

pub fn load_arch(dir: &Path) -> Result<ArchConfig, XsrError> {
    let raw = std::fs::read(dir.join("arch.json"))?;
    let arch: ArchConfig =
        serde_json::from_slice(&raw).map_err(|e| XsrError::Format(format!("arch.json: {e}")))?;
    if !supported_schema(&arch.schema) {
        return Err(XsrError::Format(format!(
            "unsupported arch schema {}",
            arch.schema
        )));
    }
    arch.validate()?;
    Ok(arch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_schema_and_vocos_defaults_parse_and_validate() {
        assert!(supported_schema(BUNDLE_SCHEMA));
        assert!(supported_schema(BUNDLE_SCHEMA_V2));
        assert!(supported_schema(BUNDLE_SCHEMA_V3));
        assert!(supported_schema(BUNDLE_SCHEMA_V4));
        assert!(supported_schema(BUNDLE_SCHEMA_V5));
        assert!(supported_schema(BUNDLE_SCHEMA_V6));
        assert!(!supported_schema("xsr.bundle/v99"));

        let v4_vocos_json = r#"{
            "n_mels": 128, "d_model": 256, "ffn_mult": 3, "n_blocks": 8,
            "conv_kernel": 7, "layer_scale_init": 0.1, "n_bins": 1025,
            "lookahead": 2, "sample_rate": 48000, "hop_samples": 480,
            "win_samples": 1920, "fft_size": 2048, "periodic_hann": true,
            "soft_cubic_head": true, "prosody_conditioning": true,
            "ap_conditioning": true, "use_hns": true, "hns_harmonics": 88,
            "four_comp_v4": true, "harm_bins": 768, "n_erb_noise": 96,
            "zero_dc_bin": true
        }"#;
        let v4: VocosArch = serde_json::from_str(v4_vocos_json).expect("parse v4 vocos");
        assert!(!v4.source_true_v5);
        assert!(!v4.no_quiet_smooth);
        assert!(v4.is_four_comp_v4());
        assert!(!v4.is_source_true_v5());
        assert_eq!(v4.effective_harm_bins(), 768);
        assert_eq!(v4.effective_n_erb_noise(), 96);

        let v5_vocos_json = r#"{
            "n_mels": 128, "d_model": 256, "ffn_mult": 3, "n_blocks": 8,
            "conv_kernel": 7, "layer_scale_init": 0.1, "n_bins": 1025,
            "lookahead": 2, "sample_rate": 48000, "hop_samples": 480,
            "win_samples": 1920, "fft_size": 2048, "periodic_hann": true,
            "soft_cubic_head": true, "prosody_conditioning": true,
            "ap_conditioning": true, "use_hns": true, "hns_harmonics": 48,
            "source_true_v5": true, "no_quiet_smooth": true,
            "harm_bins": 427, "n_erb_noise": 96, "zero_dc_bin": true
        }"#;
        let v5: VocosArch = serde_json::from_str(v5_vocos_json).expect("parse v5 vocos");
        assert!(v5.source_true_v5);
        assert!(v5.no_quiet_smooth);
        assert!(v5.is_source_true_v5());
        assert!(!v5.is_four_comp_v4());
        assert_eq!(v5.effective_harm_bins(), 427);
        assert_eq!(v5.effective_n_erb_noise(), 96);

        let v6_vocos_json = r#"{
            "n_mels": 128, "d_model": 320, "ffn_mult": 3, "n_blocks": 8,
            "conv_kernel": 7, "layer_scale_init": 0.1, "n_bins": 1025,
            "lookahead": 2, "lookahead_blocks": 2, "exc_stride": 4,
            "sample_rate": 48000, "hop_samples": 480,
            "win_samples": 1920, "fft_size": 2048, "periodic_hann": true,
            "soft_cubic_head": true, "prosody_conditioning": true,
            "ap_conditioning": true, "use_hns": true, "hns_harmonics": 48,
            "source_true_v5": true, "source_true_v6": true, "no_quiet_smooth": true,
            "harm_bins": 427, "n_erb_noise": 128, "zero_dc_bin": true
        }"#;
        let v6: VocosArch = serde_json::from_str(v6_vocos_json).expect("parse v6 vocos");
        assert!(v6.is_source_true_v6());
        assert!(v6.is_source_true_v5());
        assert_eq!(v6.d_model, 320);
        assert_eq!(v6.effective_n_erb_noise(), 128);
        assert_eq!(v6.effective_lookahead_blocks(), 2);
        assert_eq!(v6.effective_in_conv_lookahead(), 0);
        assert_eq!(v6.effective_exc_stride(), 4);
    }

    #[test]
    fn v6_1_harm_filter_mode_validates_fail_closed() {
        let make_arch = |mode_field: &str, cep: usize, sub: usize| -> ArchConfig {
            let json = format!(
                r#"{{
                    "schema": "xsr.bundle/v6",
                    "folded_layerscale": true,
                    "voice_catalog": {{
                        "default": "jenny",
                        "voices": [{{ "id": "jenny", "name": "Jenny", "speaker": 0 }}]
                    }},
                    "acoustic": {{
                        "vocab_size": 128, "num_speakers": 1, "d_spk": 64, "n_mels": 128,
                        "d_up": 256, "d_post": 256, "postnet_layers": 0,
                        "text_enc": {{
                            "d_model": 256, "n_heads": 4, "kv_heads": 4, "ffn_mult": 4,
                            "ffn_act": "silu", "conv_kernel": 7, "chunk": 8, "left_context": 32,
                            "dropout": 0.0, "norm_affine": true, "qk_rmsnorm": true,
                            "layer_scale_init": 0.1, "family": "conformer", "n_blocks": 4,
                            "lower_blocks": 0, "middle_blocks": 0, "final_blocks": 0, "d_spk": 64
                        }},
                        "decoder": {{
                            "d_model": 256, "n_heads": 4, "kv_heads": 4, "ffn_mult": 4,
                            "ffn_act": "silu", "conv_kernel": 7, "chunk": 8, "left_context": 32,
                            "dropout": 0.0, "norm_affine": true, "qk_rmsnorm": true,
                            "layer_scale_init": 0.1, "family": "conformer", "n_blocks": 4,
                            "lower_blocks": 0, "middle_blocks": 0, "final_blocks": 0, "d_spk": 64
                        }}
                    }},
                    "vocos": {{
                        "n_mels": 128, "d_model": 256, "ffn_mult": 3, "n_blocks": 8,
                        "conv_kernel": 7, "layer_scale_init": 0.1, "n_bins": 513,
                        "lookahead": 2, "lookahead_blocks": 2, "exc_stride": 4,
                        "sample_rate": 48000, "hop_samples": 480,
                        "win_samples": 960, "fft_size": 1024, "periodic_hann": true,
                        "soft_cubic_head": true, "prosody_conditioning": true,
                        "ap_conditioning": true, "use_hns": true, "hns_harmonics": 48,
                        "source_true_v5": true, "source_true_v6": true, "no_quiet_smooth": true,
                        "harm_bins": 214, "n_erb_noise": 128, "zero_dc_bin": true,
                        "sub_frame_gate": true, "smooth_gv_ramp": true,
                        "cepstral_orders": {cep}, "stft_sub_hops": {sub}{mode_field}
                    }}
                }}"#
            );
            serde_json::from_str(&json).expect("parse arch json")
        };

        // Fail-closed: missing harm_filter_mode with cepstral_orders > 0 MUST be rejected
        assert!(make_arch("", 64, 2).validate().is_err());
        // Fail-closed: unknown harm_filter_mode MUST be rejected
        assert!(
            make_arch(r#", "harm_filter_mode": "cepstral_legacy_v0""#, 64, 2)
                .validate()
                .is_err()
        );
        // Valid hilbert_logm_v1: 100 Hz head = 214 + 128 = 342, sub-hop stride = 2*214 + 128 = 556
        let h = make_arch(r#", "harm_filter_mode": "hilbert_logm_v1""#, 64, 2);
        h.validate().expect("hilbert_logm_v1 valid");
        assert!(h.vocos.is_hilbert_logm_v1());
        assert_eq!(h.vocos.head_out_dim(), 342);
        assert_eq!(h.vocos.spec_sub_stride(), 556);
        assert_eq!(h.vocos.effective_istft_hop(), 240);
        // Valid cepstral_flat_v1: 200 Hz head = 2 * (64 + 128) = 384
        let c = make_arch(r#", "harm_filter_mode": "cepstral_flat_v1""#, 64, 2);
        c.validate().expect("cepstral_flat_v1 valid");
        assert!(c.vocos.is_cepstral_flat_v1());
        assert_eq!(c.vocos.head_out_dim(), 384);
        assert_eq!(c.vocos.spec_sub_stride(), 192);

        // Valid v6.2 Kestrel W480 (source_true_v5 + win=480/fft=512/hop=480/sub=2/sqrt_hann)
        let mut kw = c.clone();
        kw.schema = BUNDLE_SCHEMA_V5.to_string();
        kw.vocos.source_true_v6 = false;
        kw.vocos.cepstral_orders = 0;
        kw.vocos.harm_filter_mode.clear();
        kw.vocos.win_samples = 480;
        kw.vocos.fft_size = 512;
        kw.vocos.n_bins = 257;
        kw.vocos.harm_bins = 108;
        kw.vocos.n_erb_noise = 96;
        kw.vocos.stft_sub_hops = 2;
        kw.vocos.sqrt_hann = true;
        kw.vocos.exc_stride = 1;
        kw.validate().expect("kestrel_w480 valid");
        assert_eq!(kw.vocos.effective_stft_sub_hops(), 2);
        assert_eq!(kw.vocos.effective_istft_hop(), 240);
        assert_eq!(kw.vocos.spec_sub_stride(), 312);
        assert_eq!(kw.vocos.head_out_dim(), 624);
    }
}
