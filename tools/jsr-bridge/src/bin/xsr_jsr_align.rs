//! Pure-Rust 4-Phase 100 Hz Forward-JSR Forced Phoneme Aligner, 25 Hz Latent Extractor & Corpus QC.
//!
//! Replaces ~0.9 utts/s Python `MMS_FA` orthographic character alignment with **~800-1,000x RT**
//! Pure-Rust INT8 `ultra-engine` + `phone_head.safetensors` (71-class MFA ARPAbet) CTC Viterbi
//! forced alignment across all CPU cores, simultaneously dumping frozen 25 Hz JSR Conformer latents
//! `z_jsr [T_25, 384]` (Q10 `i16`) for Reverse-JSR representation inversion!

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ultra_engine::{Engine, Isa, Model, Precision, Workspace};
use xsr_jsr_bridge::{
    assert_vocab_bijection, ctc_viterbi_force_align, edit_distance, extract_multiphase_jsr,
    extract_multiphase_jsr_zerolag, hmm_viterbi_force_align, load_audio_mono_f32, normalize_words,
    resample_to_16k_i16, spans_to_xsr_durations, xsr_to_jsr_phone_id, FrameAlignHeadFp32,
    PhoneHeadFp32, JSR_PHONE_VOCAB,
};
use xsr_text::LexiconG2P;

struct Job {
    utt_id: String,
    audio_path: PathBuf,
    fallback_sr: u32,
    xsr_ids: Vec<usize>,
    ref_text: String,
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        jsr_model: PathBuf::new(),
        phone_head: None,
        frame_align_head: None,
        manifest: PathBuf::new(),
        out_dir: PathBuf::new(),
        lexicon: None,
        target_sr: 24_000,
        target_win: 1024,
        target_hop: 256,
        phases: 4,
        chunk: 32,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(16),
        dump_latents: false,
    };
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1usize;
    while i < args.len() {
        let k = args[i].as_str();
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {k}"))
        };
        match k {
            "--jsr-model" => cfg.jsr_model = PathBuf::from(next(&mut i)?),
            "--phone-head" => cfg.phone_head = Some(PathBuf::from(next(&mut i)?)),
            "--frame-align-head" => cfg.frame_align_head = Some(PathBuf::from(next(&mut i)?)),
            "--manifest" => cfg.manifest = PathBuf::from(next(&mut i)?),
            "--out-dir" => cfg.out_dir = PathBuf::from(next(&mut i)?),
            "--lexicon" => cfg.lexicon = Some(PathBuf::from(next(&mut i)?)),
            "--target-sr" => {
                cfg.target_sr = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --target-sr".to_string())?;
            }
            "--target-win" => {
                cfg.target_win = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --target-win".to_string())?;
            }
            "--target-hop" => {
                cfg.target_hop = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --target-hop".to_string())?;
            }
            "--phases" => {
                cfg.phases = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --phases".to_string())?;
            }
            "--chunk" => {
                cfg.chunk = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --chunk".to_string())?;
            }
            "--threads" => {
                cfg.threads = next(&mut i)?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads".to_string())?
                    .max(1);
            }
            "--dump-latents" => cfg.dump_latents = true,
            "-h" | "--help" => {
                eprintln!(
                    "Usage: xsr_jsr_align --jsr-model <dir> --manifest <tsv> --out-dir <dir> \
                     [--phone-head <path>] [--lexicon <tsv>] [--target-sr 24000] [--target-hop 256] \
                     [--phases 4] [--threads N] [--dump-latents]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }
    if cfg.jsr_model.as_os_str().is_empty()
        || cfg.manifest.as_os_str().is_empty()
        || cfg.out_dir.as_os_str().is_empty()
    {
        return Err("required: --jsr-model, --manifest, --out-dir".into());
    }
    Ok(cfg)
}

struct Config {
    jsr_model: PathBuf,
    phone_head: Option<PathBuf>,
    frame_align_head: Option<PathBuf>,
    manifest: PathBuf,
    out_dir: PathBuf,
    lexicon: Option<PathBuf>,
    target_sr: u32,
    target_win: usize,
    target_hop: usize,
    phases: usize,
    chunk: usize,
    threads: usize,
    dump_latents: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    assert_vocab_bijection();
    let cfg = parse_args()?;
    fs::create_dir_all(&cfg.out_dir)?;

    let t0 = Instant::now();
    let model = Arc::new(Model::load(&cfg.jsr_model, false)?);
    let d_model = model.arch.d;
    let tap_layer = model.arch.n_blocks + 1;
    let phone_path = cfg
        .phone_head
        .clone()
        .unwrap_or_else(|| cfg.jsr_model.join("phone_head.safetensors"));
    let phone_head = Arc::new(PhoneHeadFp32::load(&phone_path, d_model)?);
    let align_head = match &cfg.frame_align_head {
        Some(p) => Some(Arc::new(FrameAlignHeadFp32::load(p, d_model)?)),
        None => None,
    };
    let mut eng = Engine::new(model, Isa::detect(), Precision::Int8)?.with_gemm_threads(1);
    if cfg.chunk > 0 {
        eng = eng.with_chunk(cfg.chunk)?;
    }
    let engine = Arc::new(eng);

    let g2p = match &cfg.lexicon {
        Some(p) => Some(Arc::new(
            LexiconG2P::from_tsv(p)?.with_punctuation_prosody(true),
        )),
        None => None,
    };

    // Manifest TSV: utt_id \t audio_path \t sample_rate \t xsr_ids_csv(optional) \t ref_text
    let mut jobs: Vec<Job> = Vec::new();
    for line in BufReader::new(File::open(&cfg.manifest)?).lines() {
        let line = line?;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 5 {
            continue;
        }
        let utt_id = cols[0].trim().to_string();
        let audio_path = PathBuf::from(cols[1].trim());
        let fallback_sr: u32 = cols[2].trim().parse().unwrap_or(cfg.target_sr);
        let ids_str = cols[3].trim();
        let ref_text = cols[4].trim().to_string();
        let xsr_ids: Vec<usize> = if !ids_str.is_empty() {
            ids_str
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect()
        } else if let Some(ref lex) = g2p {
            lex.encode(&ref_text, true)
        } else {
            continue;
        };
        if !xsr_ids.is_empty() {
            jobs.push(Job {
                utt_id,
                audio_path,
                fallback_sr,
                xsr_ids,
                ref_text,
            });
        }
    }

    let total = jobs.len();
    eprintln!(
        "[xsr_jsr_align] loaded JSR d_model={d_model} tap={tap_layer} phases={} threads={} jobs={total} dump_latents={}",
        cfg.phases, cfg.threads, cfg.dump_latents
    );

    let jobs = Arc::new(jobs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let kept = Arc::new(AtomicUsize::new(0));
    let skipped = Arc::new(AtomicUsize::new(0));
    let total_audio_ms = Arc::new(AtomicUsize::new(0));

    let aln_writer = Arc::new(Mutex::new(BufWriter::with_capacity(
        4 << 20,
        File::create(cfg.out_dir.join("alignments.tsv"))?,
    )));
    {
        let mut w = aln_writer.lock().unwrap();
        writeln!(
            w,
            "utt_id\tn_target_frames\tphone_ids_csv\tdurs_csv\tfree_per\tfree_wer\tctc_ll\tbpe_text\tfree_phones"
        )?;
    }

    let lat_writer = if cfg.dump_latents {
        Some(Arc::new(Mutex::new((
            BufWriter::with_capacity(
                8 << 20,
                File::create(cfg.out_dir.join("jsr_latents_i16.bin"))?,
            ),
            BufWriter::new(File::create(cfg.out_dir.join("jsr_latents_index.tsv"))?),
            0u64,
        ))))
    } else {
        None
    };

    let mut handles = Vec::with_capacity(cfg.threads);
    for _ in 0..cfg.threads {
        let eng = Arc::clone(&engine);
        let ph = Arc::clone(&phone_head);
        let ah = align_head.clone();
        let jobs = Arc::clone(&jobs);
        let next_idx = Arc::clone(&next_idx);
        let done = Arc::clone(&done);
        let kept = Arc::clone(&kept);
        let skipped = Arc::clone(&skipped);
        let total_audio_ms = Arc::clone(&total_audio_ms);
        let aln_writer = Arc::clone(&aln_writer);
        let lat_writer = lat_writer.clone();
        let phases = cfg.phases;
        let target_sr = cfg.target_sr;
        let target_win = cfg.target_win;
        let target_hop = cfg.target_hop;

        handles.push(std::thread::spawn(move || -> Result<(), String> {
            let mut ws = Workspace::default();
            let mut q_buf: Vec<u8> = Vec::with_capacity(1024 * d_model * 2);
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let job = &jobs[idx];
                let (sr, wav_f32) = match load_audio_mono_f32(&job.audio_path, job.fallback_sr) {
                    Ok(v) => v,
                    Err(_) => {
                        skipped.fetch_add(1, Ordering::Relaxed);
                        done.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                if wav_f32.len() < (sr as usize) / 4 {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    done.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let audio_ms = (wav_f32.len() as u64 * 1000 / u64::from(sr)) as usize;
                total_audio_ms.fetch_add(audio_ms, Ordering::Relaxed);

                // Exact uncentered STFT frame count matching `LogMelConfigurable` (`1 + (N - win) / hop`)
                let target_samples = if sr == target_sr {
                    wav_f32.len()
                } else {
                    ((wav_f32.len() as u64) * u64::from(target_sr) / u64::from(sr)) as usize
                };
                if target_samples < target_win {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    done.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let n_target_frames = 1 + (target_samples - target_win) / target_hop;

                let pcm_16k = resample_to_16k_i16(&wav_f32, sr);
                let feat = match if let Some(ref align_h) = ah {
                    extract_multiphase_jsr_zerolag(
                        &eng,
                        &mut ws,
                        &ph,
                        align_h,
                        &pcm_16k,
                        tap_layer,
                        d_model,
                        phases,
                    )
                } else {
                    extract_multiphase_jsr(
                        &eng,
                        &mut ws,
                        &ph,
                        &pcm_16k,
                        tap_layer,
                        d_model,
                        phases,
                    )
                } {
                    Ok(f) => f,
                    Err(_) => {
                        skipped.fetch_add(1, Ordering::Relaxed);
                        done.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };

                let target_jsr_phones: Vec<usize> = job
                    .xsr_ids
                    .iter()
                    .filter_map(|&id| xsr_to_jsr_phone_id(id))
                    .collect();

                let aligned = if ah.is_some() {
                    hmm_viterbi_force_align(
                        &feat.phone_log_probs,
                        feat.n_frames_lp,
                        ph.n_out,
                        &target_jsr_phones,
                    )
                } else {
                    ctc_viterbi_force_align(
                        &feat.phone_log_probs,
                        feat.n_frames_lp,
                        ph.n_out,
                        &target_jsr_phones,
                    )
                };
                let Some((ctc_ll, spans)) = aligned else {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    done.fetch_add(1, Ordering::Relaxed);
                    continue;
                };

                let Some(durs) = spans_to_xsr_durations(
                    &job.xsr_ids,
                    &spans,
                    feat.n_frames_lp,
                    n_target_frames,
                ) else {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    done.fetch_add(1, Ordering::Relaxed);
                    continue;
                };

                // Acoustic QC metrics: free-decode PER + free-decode BPE WER
                let per_ed = edit_distance(&target_jsr_phones, &feat.free_phones);
                let free_per = 100.0 * (per_ed as f64) / (target_jsr_phones.len().max(1) as f64);
                let ref_w = normalize_words(&job.ref_text);
                let hyp_w = normalize_words(&feat.bpe_text);
                let wer_ed = edit_distance(&ref_w, &hyp_w);
                let free_wer = 100.0 * (wer_ed as f64) / (ref_w.len().max(1) as f64);

                let pids_csv = job
                    .xsr_ids
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let durs_csv = durs
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let free_phones_str = feat
                    .free_phones
                    .iter()
                    .map(|&p| JSR_PHONE_VOCAB[p])
                    .collect::<Vec<_>>()
                    .join(" ");
                let bpe_clean = feat.bpe_text.replace(['\t', '\n', '\r'], " ");

                {
                    let mut w = aln_writer.lock().unwrap();
                    writeln!(
                        w,
                        "{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.4}\t{}\t{}",
                        job.utt_id,
                        n_target_frames,
                        pids_csv,
                        durs_csv,
                        free_per,
                        free_wer,
                        ctc_ll,
                        bpe_clean,
                        free_phones_str
                    )
                    .map_err(|e| e.to_string())?;
                }

                if let Some(ref lw) = lat_writer {
                    q_buf.clear();
                    for &v in &feat.enc_25hz {
                        let q = (v * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
                        q_buf.extend_from_slice(&q.to_le_bytes());
                    }
                    let mut guard = lw.lock().unwrap();
                    let off = guard.2;
                    guard.0.write_all(&q_buf).map_err(|e| e.to_string())?;
                    writeln!(guard.1, "{}\t{}\t{}", job.utt_id, off, feat.n_frames_25hz)
                        .map_err(|e| e.to_string())?;
                    guard.2 += feat.n_frames_25hz as u64;
                }

                kept.fetch_add(1, Ordering::Relaxed);
                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 500 == 0 || c == jobs.len() {
                    let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
                    let audio_s = (total_audio_ms.load(Ordering::Relaxed) as f64) / 1000.0;
                    eprintln!(
                        "[xsr_jsr_align] {c}/{total} kept={} skipped={} rate={:.1} utts/s speed={:.1}x RT",
                        kept.load(Ordering::Relaxed),
                        skipped.load(Ordering::Relaxed),
                        (c as f64) / elapsed,
                        audio_s / elapsed
                    );
                }
            }
            Ok(())
        }));
    }

    for h in handles {
        h.join().map_err(|_| "worker panicked")??;
    }
    aln_writer.lock().unwrap().flush()?;
    if let Some(lw) = lat_writer {
        let mut guard = lw.lock().unwrap();
        guard.0.flush()?;
        guard.1.flush()?;
        eprintln!(
            "[xsr_jsr_align] dumped {} total 25Hz frames (d_model={d_model})",
            guard.2
        );
    }
    let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
    let audio_s = (total_audio_ms.load(Ordering::Relaxed) as f64) / 1000.0;
    eprintln!(
        "[xsr_jsr_align] DONE kept={} skipped={} audio={:.1}s wall={:.2}s speed={:.1}x RT",
        kept.load(Ordering::Relaxed),
        skipped.load(Ordering::Relaxed),
        audio_s,
        elapsed,
        audio_s / elapsed
    );
    Ok(())
}
