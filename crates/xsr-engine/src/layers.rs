//! Weight structures, safetensors loader (FP32 and prepared INT8), and offline INT8 packer.

use std::collections::BTreeMap;
use std::path::Path;

use xsr_core::manifest::{
    load_arch, sha256_file, verify_manifest, ArchConfig, BundleManifest, ConformerArch, FileEntry,
    BUNDLE_SCHEMA_V2, BUNDLE_SCHEMA_V3,
};
use xsr_core::safetensors::{write_safetensors, LazyTensors, OwnedTensor};
use xsr_core::XsrError;
use xsr_kernels::{Linear, PackedI8, Precision};

#[derive(Debug, Clone)]
pub struct Norm {
    pub g: Option<Vec<f32>>,
    pub b: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct DwConv1d {
    pub w: Vec<f32>, // [d * k]
    pub b: Vec<f32>, // [d]
    pub d: usize,
    pub k: usize,
}

#[derive(Debug, Clone)]
pub struct Conv1d {
    pub lin: Linear, // (c_out, c_in * k)
    pub c_in: usize,
    pub c_out: usize,
    pub k: usize,
}

#[derive(Debug, Clone)]
pub struct ConformerBlockW {
    pub ff1_norm: Norm,
    pub ff1_w1: Linear,
    pub ff1_w2: Linear,
    pub att_norm: Norm,
    pub qkv: Linear,
    pub q_scale: Option<Vec<f32>>,
    pub k_scale: Option<Vec<f32>>,
    pub att_out: Linear,
    pub conv_norm: Norm,
    pub pw1: Linear,
    pub dw: DwConv1d,
    pub dnorm: Norm,
    pub pw2: Linear,
    pub ff2_norm: Norm,
    pub ff2_w1: Linear,
    pub ff2_w2: Linear,
}

#[derive(Debug, Clone)]
pub struct ConformerTrunkW {
    pub cfg: ConformerArch,
    pub spk_film: Option<Linear>,
    pub lower: Vec<ConformerBlockW>,
    pub pair: Option<Linear>,
    pub mid: Vec<ConformerBlockW>,
    pub restore: Option<Linear>,
    pub final_blocks: Vec<ConformerBlockW>,
    pub final_norm: Norm,
}

#[derive(Debug, Clone)]
pub struct DurationPredW {
    pub c1: Conv1d,
    pub n1: Norm,
    pub c2: Conv1d,
    pub n2: Norm,
    pub out: Linear,
}

#[derive(Debug, Clone)]
pub struct ProsodyPredW {
    pub c1: DwConv1d,
    pub pw1: Linear,
    pub n1: Norm,
    pub c2: DwConv1d,
    pub pw2: Linear,
    pub n2: Norm,
    pub out: Linear,
}

#[derive(Debug, Clone)]
pub struct UpsamplingStemW {
    pub up1: Linear,
    pub dw1: DwConv1d,
    pub n1: Norm,
    pub up2: Linear,
    pub dw2: DwConv1d,
    pub n2: Norm,
    pub mel_proj: Linear,
}

#[derive(Debug, Clone)]
pub struct PostNetW {
    pub convs: Vec<Conv1d>,
    pub norms: Vec<Option<Norm>>,
}

#[derive(Debug, Clone)]
pub struct FlowBlockW {
    pub dw: DwConv1d,
    pub norm: Norm,
    pub pw1: Linear,
    pub pw2: Linear,
}

#[derive(Debug, Clone)]
pub struct FlowRefinerW {
    pub flow_steps: usize,
    pub d_flow: usize,
    pub cond_proj: Linear,
    pub in_proj: Linear,
    pub blocks: Vec<FlowBlockW>,
    pub final_norm: Norm,
    pub out_proj: Linear,
}

#[derive(Debug, Clone)]
pub struct TokenDurationFlowW {
    pub steps: usize,
    pub d_flow: usize,
    pub cond_proj: Linear,
    pub in_proj: Linear,
    pub blk1: FlowBlockW,
    pub blk2: FlowBlockW,
    pub norm: Norm,
    pub out_proj: Linear,
}

#[derive(Debug, Clone)]
pub struct PackProsodyFlowW {
    pub steps: usize,
    pub d_flow: usize,
    pub out_dim: usize,
    pub cond_proj: Linear,
    pub in_proj: Linear,
    pub blocks: Vec<FlowBlockW>,
    pub norm: Norm,
    pub out_proj: Linear,
}

#[derive(Debug, Clone)]
pub struct ConvNeXtBlockW {
    pub dw: DwConv1d,
    pub norm: Norm,
    pub pw1: Linear,
    pub pw2: Linear,
}

#[derive(Debug, Clone)]
pub struct VocosW {
    pub cmvn_mean: Vec<f32>,
    pub cmvn_istd: Vec<f32>,
    pub in_conv: Conv1d,
    pub exc_in: Option<Linear>,
    pub exc_mid: Option<Linear>,
    pub in_norm: Norm,
    pub blocks: Vec<ConvNeXtBlockW>,
    pub final_norm: Norm,
    pub head: Linear, // FP32 (2 * n_bins or 4 * n_bins, d_voc)
}

#[derive(Debug, Clone)]
pub struct XsrModel {
    pub arch: ArchConfig,
    pub inv_cmvn_mean: Vec<f32>,
    pub inv_cmvn_std: Vec<f32>,
    pub phone_emb: Vec<f32>,
    pub spk_emb: Vec<f32>,
    pub text_enc: ConformerTrunkW,
    pub dur_pred: DurationPredW,
    pub dur_flow: Option<TokenDurationFlowW>,
    pub lr_pack: Linear,
    pub prosody_pred: ProsodyPredW,
    pub prosody_flow: Option<PackProsodyFlowW>,
    pub prosody_proj: Linear,
    pub decoder: ConformerTrunkW,
    pub up_stem: UpsamplingStemW,
    pub flow_refiner: Option<FlowRefinerW>,
    pub postnet: Option<PostNetW>,
    pub vocos: VocosW,
}

fn load_norm(st: &LazyTensors, prefix: &str, d: usize, affine: bool) -> Result<Norm, XsrError> {
    if !affine {
        return Ok(Norm { g: None, b: None });
    }
    let g = st.f32(&format!("{prefix}.weight"), &[d])?;
    let b = st.f32(&format!("{prefix}.bias"), &[d])?;
    Ok(Norm {
        g: Some(g),
        b: Some(b),
    })
}

fn load_dw(st: &LazyTensors, prefix: &str, d: usize, k: usize) -> Result<DwConv1d, XsrError> {
    let w_raw = st.f32(&format!("{prefix}.weight"), &[d, 1, k])?;
    let b = st.f32(&format!("{prefix}.bias"), &[d])?;
    // Repack from PyTorch `[d][k]` to tap-major `[k][d]` for contiguous SIMD FMA sweeps.
    let mut w = vec![0.0f32; k * d];
    for c in 0..d {
        for tap in 0..k {
            w[tap * d + c] = w_raw[c * k + tap];
        }
    }
    Ok(DwConv1d { w, b, d, k })
}

fn load_linear(
    st: &LazyTensors,
    prefix: &str,
    n: usize,
    k: usize,
    prec: Precision,
    allow_i8: bool,
) -> Result<Linear, XsrError> {
    let q_key = format!("{prefix}.q");
    if st.contains(&q_key) {
        if prec == Precision::F32 {
            return Err(XsrError::Unsupported(format!(
                "FP32 requested on prepared INT8 bundle ({q_key})"
            )));
        }
        let kp = k.div_ceil(xsr_kernels::KG) * xsr_kernels::KG;
        let panels = n.div_ceil(xsr_kernels::NR);
        let data = st.i8(&q_key, &[panels * kp * xsr_kernels::NR])?;
        let scale = st.f32(&format!("{prefix}.scale"), &[panels * xsr_kernels::NR])?;
        let wsum = st.f32(&format!("{prefix}.wsum"), &[panels * xsr_kernels::NR])?;
        let bias = st.f32(&format!("{prefix}.bias"), &[n])?;
        return Ok(Linear::from_i8(PackedI8::from_parts(
            n, k, data, scale, wsum, &bias,
        )?));
    }
    let w = st.f32(&format!("{prefix}.weight"), &[n, k])?;
    let b = st.f32(&format!("{prefix}.bias"), &[n])?;
    Ok(Linear::from_f32(
        &w,
        n,
        k,
        Some(&b),
        prec == Precision::Int8 && allow_i8,
    ))
}

fn load_conv1d(
    st: &LazyTensors,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
    prec: Precision,
    allow_i8: bool,
) -> Result<Conv1d, XsrError> {
    let q_key = format!("{prefix}.q");
    if st.contains(&q_key) {
        let lin = load_linear(st, prefix, c_out, c_in * k, prec, allow_i8)?;
        return Ok(Conv1d {
            lin,
            c_in,
            c_out,
            k,
        });
    }
    let w = st.f32(&format!("{prefix}.weight"), &[c_out, c_in, k])?;
    let b = st.f32(&format!("{prefix}.bias"), &[c_out])?;
    let lin = Linear::from_f32(
        &w,
        c_out,
        c_in * k,
        Some(&b),
        prec == Precision::Int8 && allow_i8,
    );
    Ok(Conv1d {
        lin,
        c_in,
        c_out,
        k,
    })
}

fn load_block(
    st: &LazyTensors,
    prefix: &str,
    c: &ConformerArch,
    prec: Precision,
) -> Result<ConformerBlockW, XsrError> {
    let d = c.d_model;
    let ffn_d = d * c.ffn_mult;
    let kvh = c.effective_kv_heads();
    let dh = c.head_dim();
    let qkv_out = (c.n_heads + 2 * kvh) * dh;
    let q_scale = if c.qk_rmsnorm {
        Some(st.f32(&format!("{prefix}.att.q_scale"), &[1, c.n_heads, 1, dh])?)
    } else {
        None
    };
    let k_scale = if c.qk_rmsnorm {
        Some(st.f32(&format!("{prefix}.att.k_scale"), &[1, kvh, 1, dh])?)
    } else {
        None
    };
    Ok(ConformerBlockW {
        ff1_norm: load_norm(st, &format!("{prefix}.ff1.norm"), d, c.norm_affine)?,
        ff1_w1: load_linear(st, &format!("{prefix}.ff1.w1"), ffn_d, d, prec, true)?,
        ff1_w2: load_linear(st, &format!("{prefix}.ff1.w2"), d, ffn_d, prec, true)?,
        att_norm: load_norm(st, &format!("{prefix}.att.norm"), d, c.norm_affine)?,
        qkv: load_linear(st, &format!("{prefix}.att.qkv"), qkv_out, d, prec, true)?,
        q_scale,
        k_scale,
        att_out: load_linear(st, &format!("{prefix}.att.out"), d, d, prec, true)?,
        conv_norm: load_norm(st, &format!("{prefix}.conv.norm"), d, c.norm_affine)?,
        pw1: load_linear(st, &format!("{prefix}.conv.pw1"), 2 * d, d, prec, true)?,
        dw: load_dw(st, &format!("{prefix}.conv.dw"), d, c.conv_kernel)?,
        dnorm: load_norm(st, &format!("{prefix}.conv.dnorm"), d, true)?,
        pw2: load_linear(st, &format!("{prefix}.conv.pw2"), d, d, prec, true)?,
        ff2_norm: load_norm(st, &format!("{prefix}.ff2.norm"), d, c.norm_affine)?,
        ff2_w1: load_linear(st, &format!("{prefix}.ff2.w1"), ffn_d, d, prec, true)?,
        ff2_w2: load_linear(st, &format!("{prefix}.ff2.w2"), d, ffn_d, prec, true)?,
    })
}

fn load_trunk(
    st: &LazyTensors,
    prefix: &str,
    c: &ConformerArch,
    prec: Precision,
) -> Result<ConformerTrunkW, XsrError> {
    let spk_film = if c.d_spk > 0 {
        Some(load_linear(
            st,
            &format!("{prefix}.spk_film"),
            2 * c.d_model,
            c.d_spk,
            prec,
            false,
        )?)
    } else {
        None
    };
    let mut lower = Vec::new();
    let mut mid = Vec::new();
    let mut final_blocks = Vec::new();
    let (pair, restore) = if c.family == "dense" {
        for i in 0..c.n_blocks {
            lower.push(load_block(st, &format!("{prefix}.blocks.{i}"), c, prec)?);
        }
        (None, None)
    } else if c.family == "multirate" {
        for i in 0..c.lower_blocks {
            lower.push(load_block(st, &format!("{prefix}.blocks.{i}"), c, prec)?);
        }
        let p = load_linear(
            st,
            &format!("{prefix}.pair"),
            c.d_model,
            2 * c.d_model,
            prec,
            true,
        )?;
        for i in 0..c.middle_blocks {
            mid.push(load_block(
                st,
                &format!("{prefix}.mid_blocks.{i}"),
                c,
                prec,
            )?);
        }
        let r = load_linear(
            st,
            &format!("{prefix}.restore"),
            2 * c.d_model,
            c.d_model,
            prec,
            true,
        )?;
        for i in 0..c.final_blocks {
            final_blocks.push(load_block(
                st,
                &format!("{prefix}.final_blocks.{i}"),
                c,
                prec,
            )?);
        }
        (Some(p), Some(r))
    } else {
        return Err(XsrError::Unsupported(format!(
            "unknown family {}",
            c.family
        )));
    };
    let final_norm = load_norm(st, &format!("{prefix}.final_norm"), c.d_model, true)?;
    Ok(ConformerTrunkW {
        cfg: c.clone(),
        spk_film,
        lower,
        pair,
        mid,
        restore,
        final_blocks,
        final_norm,
    })
}

impl XsrModel {
    pub fn load(dir: &Path, prec: Precision, verify: bool) -> Result<Self, XsrError> {
        let manifest = if verify {
            Some(verify_manifest(dir)?)
        } else {
            None
        };
        let arch = load_arch(dir)?;
        let use_prepared = match manifest.as_ref() {
            Some(m) if m.schema == BUNDLE_SCHEMA_V2 || m.schema == BUNDLE_SCHEMA_V3 => {
                m.precision == "int8"
            }
            _ => {
                manifest.as_ref().is_some_and(|m| m.precision == "int8")
                    || dir.join("acoustic.int8.safetensors").exists()
            }
        };
        if (arch.schema == BUNDLE_SCHEMA_V2 || arch.schema == BUNDLE_SCHEMA_V3)
            && use_prepared
            && prec == Precision::F32
        {
            return Err(XsrError::Format(
                "v2/v3 INT8 bundle has no FP32 weights".into(),
            ));
        }
        let voc_fp32_forced = arch.vocos.fp32_weights || dir.join("vocos.fp32.safetensors").exists() && !dir.join("vocos.int8.safetensors").exists();
        let voc_prec = if voc_fp32_forced { Precision::F32 } else { prec };
        let ac_path = if use_prepared && prec == Precision::Int8 {
            dir.join("acoustic.int8.safetensors")
        } else {
            dir.join("acoustic.fp32.safetensors")
        };
        let voc_path = if use_prepared && voc_prec == Precision::Int8 {
            dir.join("vocos.int8.safetensors")
        } else {
            dir.join("vocos.fp32.safetensors")
        };
        let ac_st = LazyTensors::open(&ac_path)?;
        let voc_st = LazyTensors::open(&voc_path)?;

        let ac = &arch.acoustic;
        let d_txt = ac.text_enc.d_model;
        let d_dec = ac.decoder.d_model;

        let inv_cmvn_mean = ac_st.f32("inv_cmvn.mean", &[ac.n_mels])?;
        let inv_cmvn_std = ac_st.f32("inv_cmvn.std", &[ac.n_mels])?;
        let phone_emb = ac_st.f32("phone_emb.weight", &[ac.vocab_size, d_txt])?;
        let spk_emb = ac_st.f32("spk_emb.weight", &[ac.num_speakers, ac.d_spk])?;

        let text_enc = load_trunk(&ac_st, "text_encoder", &ac.text_enc, prec)?;
        let dur_pred = DurationPredW {
            c1: load_conv1d(&ac_st, "dur_pred.c1", d_txt, d_txt, 3, prec, true)?,
            n1: load_norm(&ac_st, "dur_pred.n1", d_txt, true)?,
            c2: load_conv1d(&ac_st, "dur_pred.c2", d_txt, d_txt, 3, prec, true)?,
            n2: load_norm(&ac_st, "dur_pred.n2", d_txt, true)?,
            out: load_linear(&ac_st, "dur_pred.out", 1, d_txt, prec, false)?,
        };
        let dur_flow = if ac.use_prosody_flow {
            let df = ac.prosody_flow_dim.max(128);
            let load_fb = |pfx: &str, k: usize| -> Result<FlowBlockW, XsrError> {
                Ok(FlowBlockW {
                    dw: load_dw(&ac_st, &format!("{pfx}.dw"), df, k)?,
                    norm: load_norm(&ac_st, &format!("{pfx}.norm"), df, true)?,
                    pw1: load_linear(&ac_st, &format!("{pfx}.pw1"), 2 * df, df, Precision::F32, false)?,
                    pw2: load_linear(&ac_st, &format!("{pfx}.pw2"), df, 2 * df, Precision::F32, false)?,
                })
            };
            Some(TokenDurationFlowW {
                steps: ac.prosody_flow_steps.max(1),
                d_flow: df,
                cond_proj: load_linear(&ac_st, "dur_flow.cond_proj", df, d_txt, Precision::F32, false)?,
                in_proj: load_linear(&ac_st, "dur_flow.in_proj", df, 3, Precision::F32, false)?,
                blk1: load_fb("dur_flow.blk1", 3)?,
                blk2: load_fb("dur_flow.blk2", 3)?,
                norm: load_norm(&ac_st, "dur_flow.norm", df, true)?,
                out_proj: load_linear(&ac_st, "dur_flow.out_proj", 1, df, Precision::F32, false)?,
            })
        } else {
            None
        };
        let lr_pack = load_linear(&ac_st, "lr.pack", d_dec, 4 * (d_txt + 2), prec, true)?;
        let prosody_pred = ProsodyPredW {
            c1: load_dw(&ac_st, "prosody_pred.c1", d_dec, 5)?,
            pw1: load_linear(&ac_st, "prosody_pred.pw1", d_dec, d_dec, prec, true)?,
            n1: load_norm(&ac_st, "prosody_pred.n1", d_dec, true)?,
            c2: load_dw(&ac_st, "prosody_pred.c2", d_dec, 5)?,
            pw2: load_linear(&ac_st, "prosody_pred.pw2", d_dec, d_dec, prec, true)?,
            n2: load_norm(&ac_st, "prosody_pred.n2", d_dec, true)?,
            out: load_linear(&ac_st, "prosody_pred.out", 12, d_dec, prec, false)?,
        };
        let pros_pack_dim = if ac.predict_ap_4band { 28 } else { 12 };
        let prosody_flow = if ac.use_prosody_flow {
            let df = ac.prosody_flow_dim.max(128);
            let mut pblocks = Vec::with_capacity(3);
            for i in 0..3 {
                let pfx = format!("prosody_flow.blocks.{i}");
                pblocks.push(FlowBlockW {
                    dw: load_dw(&ac_st, &format!("{pfx}.dw"), df, 5)?,
                    norm: load_norm(&ac_st, &format!("{pfx}.norm"), df, true)?,
                    pw1: load_linear(&ac_st, &format!("{pfx}.pw1"), 2 * df, df, Precision::F32, false)?,
                    pw2: load_linear(&ac_st, &format!("{pfx}.pw2"), df, 2 * df, Precision::F32, false)?,
                });
            }
            Some(PackProsodyFlowW {
                steps: ac.prosody_flow_steps.max(1),
                d_flow: df,
                out_dim: pros_pack_dim,
                cond_proj: load_linear(&ac_st, "prosody_flow.cond_proj", df, d_dec, Precision::F32, false)?,
                in_proj: load_linear(&ac_st, "prosody_flow.in_proj", df, pros_pack_dim + 2, Precision::F32, false)?,
                blocks: pblocks,
                norm: load_norm(&ac_st, "prosody_flow.norm", df, true)?,
                out_proj: load_linear(&ac_st, "prosody_flow.out_proj", pros_pack_dim, df, Precision::F32, false)?,
            })
        } else {
            None
        };
        let prosody_proj = load_linear(&ac_st, "prosody_proj", d_dec, pros_pack_dim, prec, false)?;
        let decoder = load_trunk(&ac_st, "decoder", &ac.decoder, prec)?;
        let up_out = if ac.anti_checkerboard { ac.d_up } else { 2 * ac.d_up };
        let up_stem = UpsamplingStemW {
            up1: load_linear(&ac_st, "up_stem.up1", up_out, d_dec, prec, true)?,
            dw1: load_dw(&ac_st, "up_stem.dw1", ac.d_up, 5)?,
            n1: load_norm(&ac_st, "up_stem.n1", ac.d_up, true)?,
            up2: load_linear(&ac_st, "up_stem.up2", up_out, ac.d_up, prec, true)?,
            dw2: load_dw(&ac_st, "up_stem.dw2", ac.d_up, 5)?,
            n2: load_norm(&ac_st, "up_stem.n2", ac.d_up, true)?,
            mel_proj: load_linear(&ac_st, "up_stem.mel_proj", ac.n_mels, ac.d_up, prec, false)?,
        };
        let flow_refiner = if ac.use_flow_refiner && ac.flow_dim > 0 && ac.flow_layers > 0 {
            let df = ac.flow_dim;
            let mut fblocks = Vec::with_capacity(ac.flow_layers);
            for i in 0..ac.flow_layers {
                fblocks.push(FlowBlockW {
                    dw: load_dw(&ac_st, &format!("flow_refiner.blocks.{i}.dw"), df, 5)?,
                    norm: load_norm(&ac_st, &format!("flow_refiner.blocks.{i}.norm"), df, true)?,
                    pw1: load_linear(
                        &ac_st,
                        &format!("flow_refiner.blocks.{i}.pw1"),
                        2 * df,
                        df,
                        prec,
                        true,
                    )?,
                    pw2: load_linear(
                        &ac_st,
                        &format!("flow_refiner.blocks.{i}.pw2"),
                        df,
                        2 * df,
                        prec,
                        true,
                    )?,
                });
            }
            Some(FlowRefinerW {
                flow_steps: ac.flow_steps.max(1),
                d_flow: df,
                cond_proj: load_linear(&ac_st, "flow_refiner.cond_proj", df, ac.d_up, prec, true)?,
                in_proj: load_linear(&ac_st, "flow_refiner.in_proj", df, ac.n_mels + 2, prec, true)?,
                blocks: fblocks,
                final_norm: load_norm(&ac_st, "flow_refiner.final_norm", df, true)?,
                out_proj: load_linear(&ac_st, "flow_refiner.out_proj", ac.n_mels, df, prec, false)?,
            })
        } else {
            None
        };
        let postnet = if ac.postnet_layers > 0 && flow_refiner.is_none() {
            let mut convs = Vec::with_capacity(ac.postnet_layers);
            let mut norms = Vec::with_capacity(ac.postnet_layers);
            for i in 0..ac.postnet_layers {
                let c_in = if i == 0 { ac.n_mels } else { ac.d_post };
                let c_out = if i + 1 == ac.postnet_layers {
                    ac.n_mels
                } else {
                    ac.d_post
                };
                let is_last = i + 1 == ac.postnet_layers;
                convs.push(load_conv1d(
                    &ac_st,
                    &format!("postnet.convs.{i}"),
                    c_out,
                    c_in,
                    5,
                    prec,
                    !is_last,
                )?);
                norms.push(if is_last {
                    None
                } else {
                    Some(load_norm(
                        &ac_st,
                        &format!("postnet.norms.{i}"),
                        c_out,
                        true,
                    )?)
                });
            }
            Some(PostNetW { convs, norms })
        } else {
            None
        };

        let vc = &arch.vocos;
        let hop = vc.effective_hop_samples();
        let exc_in = if vc.use_hns {
            Some(load_linear(&voc_st, "exc_in", vc.d_model, hop, voc_prec, false)?)
        } else {
            None
        };
        let exc_mid = if vc.use_hns {
            Some(load_linear(&voc_st, "exc_mid", vc.d_model, hop, voc_prec, false)?)
        } else {
            None
        };
        let mut vblocks = Vec::with_capacity(vc.n_blocks);
        for i in 0..vc.n_blocks {
            vblocks.push(ConvNeXtBlockW {
                dw: load_dw(
                    &voc_st,
                    &format!("blocks.{i}.dw"),
                    vc.d_model,
                    vc.conv_kernel,
                )?,
                norm: load_norm(&voc_st, &format!("blocks.{i}.norm"), vc.d_model, true)?,
                pw1: load_linear(
                    &voc_st,
                    &format!("blocks.{i}.pw1"),
                    vc.d_model * vc.ffn_mult,
                    vc.d_model,
                    voc_prec,
                    !voc_fp32_forced,
                )?,
                pw2: load_linear(
                    &voc_st,
                    &format!("blocks.{i}.pw2"),
                    vc.d_model,
                    vc.d_model * vc.ffn_mult,
                    voc_prec,
                    !voc_fp32_forced,
                )?,
            });
        }
        let head_out = if vc.use_hns && vc.three_comp_v3 {
            4 * vc.effective_harm_bins() + vc.effective_n_erb_noise()
        } else if vc.use_hns && vc.hns_spectral_residual {
            4 * vc.n_bins
        } else {
            2 * vc.n_bins
        };
        let vocos = VocosW {
            cmvn_mean: voc_st.f32("cmvn.mean", &[vc.n_mels])?,
            cmvn_istd: voc_st.f32("cmvn.istd", &[vc.n_mels])?,
            in_conv: load_conv1d(
                &voc_st,
                "in_conv",
                vc.d_model,
                vc.input_channels(),
                vc.conv_kernel,
                voc_prec,
                !voc_fp32_forced,
            )?,
            exc_in,
            exc_mid,
            in_norm: load_norm(&voc_st, "in_norm", vc.d_model, true)?,
            blocks: vblocks,
            final_norm: load_norm(&voc_st, "final_norm", vc.d_model, true)?,
            head: load_linear(&voc_st, "head", head_out, vc.d_model, voc_prec, false)?,
        };

        Ok(Self {
            arch,
            inv_cmvn_mean,
            inv_cmvn_std,
            phone_emb,
            spk_emb,
            text_enc,
            dur_pred,
            dur_flow,
            lr_pack,
            prosody_pred,
            prosody_flow,
            prosody_proj,
            decoder,
            up_stem,
            flow_refiner,
            postnet,
            vocos,
        })
    }
}

fn should_quantize_key(prefix: &str, is_vocos: bool, postnet_layers: usize) -> bool {
    if is_vocos {
        return prefix != "head" && prefix != "exc_in" && prefix != "exc_mid";
    }
    if prefix.ends_with(".spk_film")
        || prefix == "dur_pred.out"
        || prefix == "prosody_pred.out"
        || prefix == "prosody_proj"
        || prefix == "up_stem.mel_proj"
        || prefix == "flow_refiner.out_proj"
        || prefix.starts_with("dur_flow.")
        || prefix.starts_with("prosody_flow.")
    {
        return false;
    }
    if postnet_layers > 0 && prefix == format!("postnet.convs.{}", postnet_layers - 1) {
        return false;
    }
    true
}

fn pack_file_to_int8(
    in_path: &Path,
    out_path: &Path,
    is_vocos: bool,
    postnet_layers: usize,
) -> Result<(), XsrError> {
    let st = LazyTensors::open(in_path)?;
    let keys: Vec<String> = st.keys().map(String::from).collect();
    let mut out: BTreeMap<String, OwnedTensor> = BTreeMap::new();
    let mut handled: BTreeMap<String, bool> = BTreeMap::new();

    for key in &keys {
        if handled.contains_key(key) {
            continue;
        }
        if let Some(prefix) = key.strip_suffix(".weight") {
            let bias_key = format!("{prefix}.bias");
            let sh = st.shape(key).unwrap_or(&[]);
            let is_2d_linear = sh.len() == 2 && prefix != "phone_emb" && prefix != "spk_emb";
            let is_3d_conv = sh.len() == 3 && sh[1] > 1; // exclude depthwise (c, 1, k)
            if (is_2d_linear || is_3d_conv)
                && st.contains(&bias_key)
                && should_quantize_key(prefix, is_vocos, postnet_layers)
            {
                let (n, k) = if is_2d_linear {
                    (sh[0], sh[1])
                } else {
                    (sh[0], sh[1] * sh[2])
                };
                let w = st.f32(key, sh)?;
                let b = st.f32(&bias_key, &[n])?;
                let q = PackedI8::quantize(&w, n, k, Some(&b));
                out.insert(
                    format!("{prefix}.q"),
                    OwnedTensor::I8(vec![q.data().len()], q.data().to_vec()),
                );
                out.insert(
                    format!("{prefix}.scale"),
                    OwnedTensor::F32(vec![q.scale().len()], q.scale().to_vec()),
                );
                out.insert(
                    format!("{prefix}.wsum"),
                    OwnedTensor::F32(vec![q.wsum().len()], q.wsum().to_vec()),
                );
                out.insert(bias_key.clone(), OwnedTensor::F32(vec![n], b));
                handled.insert(key.clone(), true);
                handled.insert(bias_key, true);
                continue;
            }
        }
        let (sh, data) = st.f32_any(key)?;
        out.insert(key.clone(), OwnedTensor::F32(sh, data));
        handled.insert(key.clone(), true);
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "xsr.packed_i8/v1".into());
    write_safetensors(out_path, &out, &meta)
}

/// Offline conversion of an FP32 bundle directory to a compact prepared INT8 bundle.
pub fn prepare_int8_bundle(in_dir: &Path, out_dir: &Path) -> Result<BundleManifest, XsrError> {
    let source = verify_manifest(in_dir)?;
    if source.precision != "fp32" {
        return Err(XsrError::Format(
            "prepare-int8 requires an FP32 bundle".into(),
        ));
    }
    let arch = load_arch(in_dir)?;
    std::fs::create_dir_all(out_dir)?;
    std::fs::copy(in_dir.join("arch.json"), out_dir.join("arch.json"))?;

    pack_file_to_int8(
        &in_dir.join("acoustic.fp32.safetensors"),
        &out_dir.join("acoustic.int8.safetensors"),
        false,
        arch.acoustic.postnet_layers,
    )?;
    let voc_file_name = if arch.vocos.fp32_weights {
        std::fs::copy(
            in_dir.join("vocos.fp32.safetensors"),
            out_dir.join("vocos.fp32.safetensors"),
        )?;
        "vocos.fp32.safetensors".to_string()
    } else {
        pack_file_to_int8(
            &in_dir.join("vocos.fp32.safetensors"),
            &out_dir.join("vocos.int8.safetensors"),
            true,
            0,
        )?;
        "vocos.int8.safetensors".to_string()
    };

    let mut file_names = vec![
        "arch.json".to_string(),
        "acoustic.int8.safetensors".to_string(),
        voc_file_name,
    ];
    for name in ["lexicon.tsv", "provenance.json"] {
        if source.files.contains_key(name) || (name == "lexicon.tsv" && in_dir.join(name).exists())
        {
            std::fs::copy(in_dir.join(name), out_dir.join(name))?;
            file_names.push(name.to_owned());
        }
    }

    let mut files = BTreeMap::new();
    for fn_name in file_names {
        let (bytes, sha256) = sha256_file(&out_dir.join(&fn_name))?;
        files.insert(fn_name, FileEntry { bytes, sha256 });
    }
    let manifest = BundleManifest {
        schema: arch.schema,
        precision: "int8".to_string(),
        files,
    };
    let json = serde_json::to_vec_pretty(&manifest).map_err(|e| XsrError::Format(e.to_string()))?;
    std::fs::write(out_dir.join("MANIFEST.json"), json)?;
    Ok(manifest)
}
