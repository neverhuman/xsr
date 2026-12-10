//! `xsr` CLI: pure-Rust INT8 dual-streaming & offline TTS synthesizer, INT8 packer, and benchmarker.

mod serve_bench;
mod tui;

use std::fs::File;
use std::io::{self, BufRead, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use xsr_audio::{energy_onset_ms, wav::wav_pcm16_header, write_wav_pcm16, StreamingOnset};
use xsr_core::manifest::verify_manifest;
use xsr_engine::{
    prepare_int8_bundle, speed_to_dur_scale, ChunkSchedule, Isa, Precision, XsrEngine, MAX_SPEED,
    MIN_SPEED,
};

fn parse_isa(s: &str) -> Result<Isa, String> {
    match s {
        "auto" => Ok(Isa::detect()),
        "scalar" => Ok(Isa::Scalar),
        "avx2" | "avx2fma" => Ok(Isa::Avx2Fma),
        "neon" => Ok(Isa::Neon),
        other => Err(format!("unknown --isa {other}")),
    }
}

fn parse_prec(s: &str) -> Result<Precision, String> {
    match s {
        "int8" => Ok(Precision::Int8),
        "fp32" => Ok(Precision::F32),
        other => Err(format!("unknown --prec {other}")),
    }
}

fn resolve_speaker(
    engine: &XsrEngine,
    voice: Option<String>,
    speaker: Option<String>,
) -> Result<usize, String> {
    match &engine.model.arch.voice_catalog {
        Some(catalog) => {
            if speaker.is_some() {
                return Err("use --voice <id> with a v2 bundle".into());
            }
            let id = voice.as_deref().unwrap_or(&catalog.default);
            catalog
                .voices
                .iter()
                .find(|v| v.id == id)
                .map(|v| v.speaker)
                .ok_or_else(|| {
                    format!(
                        "unknown voice '{id}'. Available voices: {}",
                        catalog
                            .voices
                            .iter()
                            .map(|v| v.id.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
        }
        None => {
            if voice.is_some() {
                return Err("use --speaker <index> with a v1 bundle".into());
            }
            speaker
                .as_deref()
                .unwrap_or("0")
                .parse()
                .map_err(|e| format!("--speaker: {e}"))
        }
    }
}

fn parse_speed_to_dur_scale(
    get_opt: &dyn Fn(&str) -> Option<String>,
) -> Result<(f32, f32), String> {
    let speed_opt = get_opt("--speed");
    let dur_opt = get_opt("--dur-scale");
    if speed_opt.is_some() && dur_opt.is_some() {
        return Err("pass either --speed or --dur-scale, not both".into());
    }
    if let Some(s) = speed_opt {
        let speed: f32 = s.parse().map_err(|e| format!("--speed: {e}"))?;
        let dur_scale = speed_to_dur_scale(speed).map_err(|e| format!("--speed: {e}"))?;
        return Ok((speed, dur_scale));
    }
    if let Some(d) = dur_opt {
        let dur_scale: f32 = d.parse().map_err(|e| format!("--dur-scale: {e}"))?;
        if !dur_scale.is_finite() || dur_scale <= 0.0 {
            return Err(format!(
                "--dur-scale must be finite and > 0, got {dur_scale}"
            ));
        }
        return Ok((1.0 / dur_scale, dur_scale));
    }
    if let Ok(env_s) = std::env::var("XSR_SPEED") {
        let trimmed = env_s.trim();
        if !trimmed.is_empty() {
            let speed: f32 = trimmed
                .parse()
                .map_err(|e| format!("XSR_SPEED='{trimmed}': {e}"))?;
            let dur_scale = speed_to_dur_scale(speed).map_err(|e| format!("XSR_SPEED: {e}"))?;
            return Ok((speed, dur_scale));
        }
    }
    Ok((1.0, 1.0))
}

fn parse_max_lead_sil_ms(
    get_opt: &dyn Fn(&str) -> Option<String>,
    default_ms: usize,
) -> Result<usize, String> {
    if let Some(v) = get_opt("--max-lead-sil-ms") {
        return v
            .parse::<usize>()
            .map_err(|e| format!("--max-lead-sil-ms: {e}"));
    }
    if let Ok(env_v) = std::env::var("XSR_MAX_LEAD_SIL_MS") {
        let trimmed = env_v.trim();
        if !trimmed.is_empty() {
            return trimmed
                .parse::<usize>()
                .map_err(|e| format!("XSR_MAX_LEAD_SIL_MS='{trimmed}': {e}"));
        }
    }
    Ok(default_ms)
}

fn usage() {
    eprintln!(
        "xsr — ultra-fast pure-Rust INT8 dual-streaming TTS (exact reverse of JSR/Isosyll)\n\n\
         Commands:\n  \
           xsr tui    --model DIR [--speaker N | --voice ID] [--speed 1.0] [--chunk-schedule 4,8,16] [--theme obsidian|ember|phosphor|paper|high-contrast] [--no-audio]\n  \
           xsr speak  --model DIR --text TEXT [-o out.wav] [--timestamps-json PATH] [--speaker N | --voice ID] [--speed 1.0] [--seed U32] [--prosody-temp F] [--breath-rate F] [--chunk 4 | --chunk-schedule 4,8,16] [--prec int8|fp32] [--isa auto|avx2|neon|scalar]\n  \
           xsr stream --model DIR (--text TEXT | --stdin | --stdin-deltas) [--speed 1.0] [--seed U32] [--prosody-temp F] [--breath-rate F] [--chunk-schedule 4,8,16] [--raw-pcm] [-o out.wav] [--telemetry-stderr]\n  \
           xsr prepare-int8 --in FP32_DIR --out INT8_DIR\n  \
           xsr bench  --model DIR [--text TEXT] [--speed 1.0] [--seed U32] [--chunk 4 | --chunk-schedule 4,8,16] [--dual-stream] [--token-delay-ms N] [--iters 15] [--json] [--profile] [--playback-rate HZ] [--prec int8|fp32] [--isa auto|avx2|neon|scalar]\n  \
           xsr serve-bench --model DIR [--speaker N | --voice ID] [--speed 1.0] [--chunk-schedule 4,8,16] [--max-lead-sil-ms N] [--prec int8|fp32] [--isa auto|avx2|neon|scalar]   (xsr.bench_adapter/v1: JSON lines on stdin/stdout, PCM16LE on fd 3)\n  \
           xsr verify --model DIR\n\n\
         Speed & prosody tuning:\n  \
           --speed F         speaking speed multiplier [{MIN_SPEED:.2}..{MAX_SPEED:.2}] (e.g. 1.25 = 25% faster; default 1.0 or $XSR_SPEED)\n  \
           --dur-scale F     legacy inverse duration scale (dur_scale = 1.0 / speed)\n  \
           --seed U32        deterministic PRNG seed for v3/v4 OT-CFM prosody & stochastic flow (0-ULP portable)\n  \
           --prosody-temp F  v3/v4 prosody flow sampling temperature [0.0..1.5] (default 0.78)\n  \
           --breath-rate F   v4 natural breath insertion rate [0.0..2.5] (default 1.0; 0.0 disables)"
    );
}

#[cfg(unix)]
fn thread_cpu_ms() -> Option<f64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // CLOCK_THREAD_CPUTIME_ID measures this synthesis thread, excluding descheduling.
    (unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0)
        .then(|| t.tv_sec as f64 * 1000.0 + t.tv_nsec as f64 / 1_000_000.0)
}

#[cfg(not(unix))]
fn thread_cpu_ms() -> Option<f64> {
    None
}

/// Linear-interpolation quantile of an ascending slice; `None` when it is empty.
fn quantile_sorted(sorted: &[f64], q: f64) -> Option<f64> {
    let last = sorted.len().checked_sub(1)?;
    let pos = q.clamp(0.0, 1.0) * last as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    Some(sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64))
}

/// True median of an ascending slice: the mean of the two middle values when the count is even.
fn median_sorted(sorted: &[f64]) -> Option<f64> {
    quantile_sorted(sorted, 0.5)
}

/// Playback-deadline margin of every chunk after the first, in milliseconds.
///
/// With playback starting when the first PCM arrives, chunk `i` is due at
/// `first arrival + audio delivered before it`; the margin is that deadline minus the chunk's
/// own arrival.  Negative means the listener would have heard a gap.
fn chunk_deadline_margins(chunks: &[(f64, usize)], sr: u32) -> Vec<f64> {
    let Some(&(first_ms, _)) = chunks.first() else {
        return Vec::new();
    };
    let mut delivered = 0usize;
    let mut margins = Vec::with_capacity(chunks.len().saturating_sub(1));
    for (i, &(arrival_ms, n)) in chunks.iter().enumerate() {
        if i > 0 {
            margins.push(first_ms + delivered as f64 * 1000.0 / f64::from(sr) - arrival_ms);
        }
        delivered += n;
    }
    margins
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return Ok(());
    }
    if args[0] == "-V" || args[0] == "--version" || args[0] == "version" {
        println!("xsr {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];

    let get_opt = |flag: &str| -> Option<String> {
        rest.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| -> bool { rest.iter().any(|a| a == flag) };

    let parse_schedule = |default_sched: ChunkSchedule| -> Result<ChunkSchedule, String> {
        if let Some(spec) = get_opt("--chunk-schedule") {
            ChunkSchedule::parse(&spec)
        } else if let Some(ch) = get_opt("--chunk") {
            let c: usize = ch.parse().map_err(|e| format!("--chunk: {e}"))?;
            Ok(ChunkSchedule::fixed(c))
        } else {
            Ok(default_sched)
        }
    };

    let select_speaker = |engine: &XsrEngine| {
        let (voice, speaker) = (get_opt("--voice"), get_opt("--speaker"));
        if has_flag("--voice") && has_flag("--speaker") {
            return Err("choose one of --voice and --speaker".into());
        }
        if has_flag("--voice") && voice.as_ref().is_none_or(|s| s.starts_with("--")) {
            return Err("--voice requires an ID".into());
        }
        if has_flag("--speaker") && speaker.as_ref().is_none_or(|s| s.starts_with("--")) {
            return Err("--speaker requires an index".into());
        }
        resolve_speaker(engine, voice, speaker)
    };

    match cmd {
        "tui" => {
            if has_flag("-h") || has_flag("--help") {
                println!(
                    "xsr tui — interactive colorful streaming TTS studio\n\n\
                     USAGE:\n  \
                       xsr tui --model DIR [OPTIONS]\n\n\
                     OPTIONS:\n  \
                       --model DIR              INT8 or FP32 xsr.bundle/v1 or v2 directory\n  \
                       --speaker N              initial speaker index for v1 (default 0)\n  \
                       --voice ID               catalog voice ID for v2 (default from bundle)\n  \
                       --chunk-schedule S       acoustic chunk schedule (default 4,8,16)\n  \
                       --speed F                speaking speed multiplier [{MIN_SPEED:.2}..{MAX_SPEED:.2}] (e.g. 1.25 = faster; default 1.0 or $XSR_SPEED)\n  \
                       --dur-scale F            legacy inverse duration multiplier (1.0 / speed)\n  \
                       --max-lead-sil-ms N      cap opening silence in ms (default 30 for snappy onset; 0 = uncapped)\n  \
                       --out-dir DIR            WAV export directory (default ./exports or $XSR_OUT_DIR)\n  \
                       --auto-save              auto-export every utterance to WAV + xsr_latest.wav (or $XSR_AUTO_SAVE=1)\n  \
                       --theme NAME             obsidian|ember|phosphor|paper|high-contrast\n  \
                       --prec int8|fp32         weight precision (default int8)\n  \
                       --isa auto|avx2|neon|scalar\n  \
                       --no-audio               visual-only mode (no speaker output)\n  \
                       --smoke-render           render 5 themes to TestBackend and exit"
                );
                return Ok(());
            }
            let dir = PathBuf::from(get_opt("--model").ok_or("--model required")?);
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (speed, _dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let max_lead_sil_ms = parse_max_lead_sil_ms(&get_opt, 30)?;
            let theme = tui::theme::ThemeKind::parse(
                &get_opt("--theme").unwrap_or_else(|| "obsidian".into()),
            )?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;
            let no_audio = has_flag("--no-audio");
            let smoke_render = has_flag("--smoke-render");
            let out_dir = get_opt("--out-dir")
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("XSR_OUT_DIR")
                        .filter(|v| !v.is_empty())
                        .map(PathBuf::from)
                })
                .unwrap_or_else(|| {
                    std::env::current_dir()
                        .map(|d| d.join("exports"))
                        .unwrap_or_else(|_| std::env::temp_dir().join("xsr-exports"))
                });
            let auto_save = has_flag("--auto-save")
                || std::env::var("XSR_AUTO_SAVE")
                    .map(|v| {
                        matches!(
                            v.trim().to_ascii_lowercase().as_str(),
                            "1" | "true" | "yes" | "on"
                        )
                    })
                    .unwrap_or(false);

            let engine =
                Arc::new(XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?);
            let speaker = select_speaker(&engine)?;
            tui::run_tui(
                engine,
                tui::TuiConfig {
                    model_dir: dir,
                    speaker,
                    schedule,
                    speed: speed.clamp(MIN_SPEED, MAX_SPEED),
                    theme,
                    no_audio,
                    smoke_render,
                    out_dir,
                    auto_save,
                    max_lead_sil_ms,
                },
            )
        }
        "verify" => {
            let dir = PathBuf::from(get_opt("--model").ok_or("--model required")?);
            let m = verify_manifest(&dir).map_err(|e| e.to_string())?;
            println!(
                "OK: {} ({}, {} files verified)",
                m.schema,
                m.precision,
                m.files.len()
            );
            Ok(())
        }
        "prepare-int8" => {
            let in_dir = PathBuf::from(get_opt("--in").ok_or("--in required")?);
            let out_dir = PathBuf::from(get_opt("--out").ok_or("--out required")?);
            let m = prepare_int8_bundle(&in_dir, &out_dir).map_err(|e| e.to_string())?;
            println!("Prepared INT8 bundle -> {}", out_dir.display());
            for (k, v) in &m.files {
                println!("  {k:32} {:10} B  sha256={}...", v.bytes, &v.sha256[..16]);
            }
            Ok(())
        }
        "speak" => {
            let dir = PathBuf::from(get_opt("--model").ok_or("--model required")?);
            let text = get_opt("--text").ok_or("--text required")?;
            let out = PathBuf::from(
                get_opt("-o")
                    .or_else(|| get_opt("--out"))
                    .unwrap_or_else(|| "out.wav".into()),
            );
            let timestamps_json = if has_flag("--timestamps-json") {
                let p = get_opt("--timestamps-json")
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or("--timestamps-json requires a file path")?;
                Some(PathBuf::from(p))
            } else {
                None
            };
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let max_lead_sil_ms = parse_max_lead_sil_ms(&get_opt, 0)?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;

            let engine = XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?;
            let speaker = select_speaker(&engine)?;
            let sr = engine.sample_rate();
            let mut stream = engine
                .create_stream(speaker, schedule, dur_scale)
                .map_err(|e| e.to_string())?;
            if let Some(s) = get_opt("--seed") {
                let seed: u32 = s.parse().map_err(|e| format!("--seed: {e}"))?;
                stream.set_seed(seed);
            }
            if let Some(t) = get_opt("--prosody-temp") {
                let temp: f32 = t.parse().map_err(|e| format!("--prosody-temp: {e}"))?;
                stream.set_prosody_temp(temp);
            }
            if let Some(br) = get_opt("--breath-rate") {
                let rate: f32 = br.parse().map_err(|e| format!("--breath-rate: {e}"))?;
                stream.set_breath_rate(rate);
            }
            if max_lead_sil_ms > 0 {
                stream.set_max_lead_sil_ms(max_lead_sil_ms);
            }
            if timestamps_json.is_some() {
                stream.enable_duration_trace();
            }
            let t0_all = Instant::now();
            stream.push_text(&text).map_err(|e| e.to_string())?;
            stream.finish_text().map_err(|e| e.to_string())?;
            let mut pcm = Vec::new();
            let mut ac_ms = 0.0;
            let mut voc_ms = 0.0;
            let mut is_ms = 0.0;
            let mut ttfa_ms = None;
            while let Some(ch) = stream.poll_chunk() {
                ac_ms += ch.acoustic_ms;
                voc_ms += ch.vocos_ms;
                is_ms += ch.istft_ms;
                if ttfa_ms.is_none() && !ch.pcm.is_empty() {
                    ttfa_ms = Some(stream.text_ms + ac_ms + voc_ms + is_ms);
                }
                pcm.extend_from_slice(&ch.pcm);
            }
            let total_ms = t0_all.elapsed().as_secs_f64() * 1000.0;
            let audio_s = pcm.len() as f64 / f64::from(sr);
            let rtf_speed = if total_ms > 0.0 {
                audio_s / (total_ms / 1000.0)
            } else {
                0.0
            };
            write_wav_pcm16(&out, sr, &pcm).map_err(|e| e.to_string())?;
            if let Some(ts_path) = timestamps_json {
                if let Some(parent) = ts_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let ts = stream
                    .word_timestamps(&text, &pcm)
                    .map_err(|e| e.to_string())?;
                let json = serde_json::to_string_pretty(&ts).map_err(|e| e.to_string())?;
                std::fs::write(&ts_path, format!("{json}\n")).map_err(|e| e.to_string())?;
            }
            println!(
                "Wrote {} ({:.2}s @ {} kHz, speed={:.2}x) | {:.1}x RT | total={:.2}ms (text={:.2}, ac={:.2}, voc={:.2}, istft={:.2}) | TTFA={:.2}ms",
                out.display(),
                audio_s,
                sr / 1000,
                speed,
                rtf_speed,
                total_ms,
                stream.text_ms,
                ac_ms,
                voc_ms,
                is_ms,
                ttfa_ms.unwrap_or(total_ms),
            );
            Ok(())
        }
        "stream" => {
            let dir = PathBuf::from(get_opt("--model").ok_or("--model required")?);
            let use_stdin = has_flag("--stdin");
            let use_deltas = has_flag("--stdin-deltas");
            let text_opt = get_opt("--text");
            if usize::from(use_stdin) + usize::from(use_deltas) + usize::from(text_opt.is_some())
                != 1
            {
                return Err("pass one of --text TEXT, --stdin or --stdin-deltas".into());
            }
            let raw_pcm = has_flag("--raw-pcm");
            let telemetry = has_flag("--telemetry-stderr");
            let out_wav = get_opt("-o")
                .or_else(|| get_opt("--out"))
                .map(PathBuf::from);
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (_speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let max_lead_sil_ms = parse_max_lead_sil_ms(&get_opt, 0)?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;

            let engine = XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?;
            let speaker = select_speaker(&engine)?;
            let sr = engine.sample_rate();
            let mut stream = engine
                .create_stream(speaker, schedule.clone(), dur_scale)
                .map_err(|e| e.to_string())?;
            if let Some(s) = get_opt("--seed") {
                let seed: u32 = s.parse().map_err(|e| format!("--seed: {e}"))?;
                stream.set_seed(seed);
            }
            if let Some(t) = get_opt("--prosody-temp") {
                let temp: f32 = t.parse().map_err(|e| format!("--prosody-temp: {e}"))?;
                stream.set_prosody_temp(temp);
            }
            if let Some(br) = get_opt("--breath-rate") {
                let rate: f32 = br.parse().map_err(|e| format!("--breath-rate: {e}"))?;
                stream.set_breath_rate(rate);
            }
            if max_lead_sil_ms > 0 {
                stream.set_max_lead_sil_ms(max_lead_sil_ms);
            }
            if has_flag("--trace-durations") {
                if !telemetry {
                    return Err("--trace-durations requires --telemetry-stderr".into());
                }
                stream.enable_duration_trace();
            }

            let mut stdout = io::stdout().lock();
            // Keep the destination unopened until synthesis completes, as with offline export.
            let mut wav_pcm = out_wav
                .as_ref()
                .map(|path| {
                    let parent = path
                        .parent()
                        .filter(|parent| !parent.as_os_str().is_empty())
                        .unwrap_or(Path::new("."));
                    tempfile::tempfile_in(parent).or_else(|_| tempfile::tempfile())
                })
                .transpose()
                .map_err(|e| e.to_string())?;
            let vc = &engine.model.arch.vocos;
            let frames = schedule.max_step() * 4;
            let mut pcm_tmp = Vec::with_capacity(
                frames * vc.effective_hop_samples() + vc.effective_win_samples(),
            );
            let mut pcm_bytes = Vec::new();
            if raw_pcm || wav_pcm.is_some() {
                pcm_bytes.reserve(pcm_tmp.capacity() * 2);
            }
            let mut mel_tmp = Vec::with_capacity(frames * vc.n_mels);
            let mut total_audio_ms = 0.0f64;
            let mut sample_count = 0;
            let mut onset = StreamingOnset::default();
            let mut total_compute_ms = 0.0f64;
            let mut ttfa_ms: Option<f64> = None;
            let origin = Instant::now();
            let mut first_pcm_ms = None;
            let mut prev_text_ms = 0.0f64;

            let mut drain = |st: &mut xsr_engine::XsrStream| -> Result<(), String> {
                while let Some((ci, n25, ac, voc, is)) =
                    st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                {
                    let delta_txt = st.text_ms - prev_text_ms;
                    prev_text_ms = st.text_ms;
                    let comp_ms = delta_txt + ac + voc + is;
                    let aud_ms = pcm_tmp.len() as f64 / (f64::from(sr) / 1000.0);
                    total_compute_ms += comp_ms;
                    if ttfa_ms.is_none() && !pcm_tmp.is_empty() {
                        ttfa_ms = Some(total_compute_ms);
                        first_pcm_ms = Some(origin.elapsed().as_secs_f64() * 1000.0);
                    }
                    let headroom_ms = total_audio_ms - total_compute_ms;
                    total_audio_ms += aud_ms;
                    sample_count += pcm_tmp.len();
                    if raw_pcm || wav_pcm.is_some() {
                        pcm_bytes.clear();
                        for &s in &pcm_tmp {
                            pcm_bytes.extend_from_slice(&s.to_le_bytes());
                        }
                        if raw_pcm {
                            stdout.write_all(&pcm_bytes).map_err(|e| e.to_string())?;
                            stdout.flush().map_err(|e| e.to_string())?;
                        }
                        if let Some(file) = &mut wav_pcm {
                            file.write_all(&pcm_bytes).map_err(|e| e.to_string())?;
                        }
                    }
                    if telemetry {
                        onset.push(&pcm_tmp, sr);
                        eprintln!(
                            "{{\"chunk_idx\":{ci},\"frames_25\":{n25},\"audio_ms\":{aud_ms:.2},\"compute_ms\":{comp_ms:.2},\"headroom_ms\":{headroom_ms:.2},\"underrun\":{}}}",
                            ci > 0 && headroom_ms < 0.0
                        );
                    }
                }
                Ok(())
            };

            if use_stdin || use_deltas {
                if use_deltas && telemetry {
                    eprintln!(
                        "{}",
                        serde_json::json!({"event": "ready", "sample_rate_hz": sr})
                    );
                }
                let stdin = io::stdin();
                for line in stdin.lock().lines() {
                    let mut l = line.map_err(|e| e.to_string())?;
                    if use_deltas {
                        l = serde_json::from_str(&l)
                            .map_err(|e| format!("invalid JSON text delta: {e}"))?;
                    } else {
                        l.push('\n');
                    }
                    stream.push_text(&l).map_err(|e| e.to_string())?;
                    drain(&mut stream)?;
                }
            } else if let Some(text) = text_opt {
                for word in text.split_inclusive(char::is_whitespace) {
                    stream.push_text(word).map_err(|e| e.to_string())?;
                    drain(&mut stream)?;
                }
            }
            stream.finish_text().map_err(|e| e.to_string())?;
            drain(&mut stream)?;

            if telemetry {
                let lead_ms = onset.milliseconds(sr);
                let energy_ms = lead_ms.zip(ttfa_ms).map(|(lead, compute)| lead + compute);
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "event": "summary",
                        "sample_rate_hz": sr,
                        "samples": sample_count,
                        "first_commit_ms": stream.first_commit_at().map(|t| (t - origin).as_secs_f64() * 1000.0),
                        "first_pcm_ms": first_pcm_ms,
                        "compute_ttfb_ms": ttfa_ms,
                        "leading_silence_ms": lead_ms,
                        "energy_onset_ms": energy_ms,
                    "phone_durations_frames": stream.duration_trace(),
                    })
                );
            }

            if let (Some(path), Some(mut pcm)) = (out_wav, wav_pcm) {
                let header = wav_pcm16_header(sr, sample_count).map_err(|e| e.to_string())?;
                pcm.rewind().map_err(|e| e.to_string())?;
                let mut wav = File::create(path).map_err(|e| e.to_string())?;
                wav.write_all(&header).map_err(|e| e.to_string())?;
                io::copy(&mut pcm, &mut wav).map_err(|e| e.to_string())?;
                wav.flush().map_err(|e| e.to_string())?;
            }
            if !raw_pcm {
                let rtf = if total_compute_ms > 0.0 {
                    total_audio_ms / total_compute_ms
                } else {
                    0.0
                };
                println!(
                    "Streamed {:.2}s @ {} kHz | {:.1}x RT | TTFA={:.2}ms | compute={:.2}ms",
                    total_audio_ms / 1000.0,
                    sr / 1000,
                    rtf,
                    ttfa_ms.unwrap_or(0.0),
                    total_compute_ms,
                );
            }
            Ok(())
        }
        "bench" => {
            let dir = PathBuf::from(get_opt("--model").ok_or("--model required")?);
            let text = get_opt("--text").unwrap_or_else(|| {
                "The quick brown fox jumps over the lazy dog, while our pure Rust engine synthesizes speech at blazing speed.".into()
            });
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let dual_stream = has_flag("--dual-stream");
            let token_delay_ms: u64 = get_opt("--token-delay-ms")
                .as_deref()
                .unwrap_or("0")
                .parse()
                .map_err(|e| format!("--token-delay-ms: {e}"))?;
            if token_delay_ms > 0 && !dual_stream {
                return Err("--token-delay-ms requires --dual-stream".into());
            }
            let iters: usize = get_opt("--iters")
                .unwrap_or_else(|| "15".into())
                .parse()
                .map_err(|e| format!("--iters: {e}"))?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;

            let engine = XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?;
            let speaker = select_speaker(&engine)?;
            let sr = engine.sample_rate();
            if iters == 0 {
                return Err("--iters must be positive".into());
            }
            let seed = get_opt("--seed")
                .map(|s| s.parse::<u32>())
                .transpose()
                .map_err(|e| format!("--seed: {e}"))?;

            let mut speeds = Vec::with_capacity(iters);
            let mut ttfas = Vec::with_capacity(iters);
            let (mut s_text, mut s_ac, mut s_voc, mut s_is, mut s_aud) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut s_voc_pack, mut s_voc_trunk, mut s_voc_head) = (0.0, 0.0, 0.0);
            let vc = &engine.model.arch.vocos;
            let frames = schedule.max_step() * 4;
            let mut pcm_tmp = Vec::with_capacity(
                frames * vc.effective_hop_samples() + vc.effective_win_samples(),
            );
            let mut mel_tmp = Vec::with_capacity(frames * vc.n_mels);

            let mut pcm = Vec::new();
            let mut cpu_times = Vec::with_capacity(iters);
            let mut onsets = Vec::with_capacity(iters);
            let mut total_ms = 0.0;
            let lead_cap = parse_max_lead_sil_ms(&get_opt, 0)?;
            let playback_rate = get_opt("--playback-rate")
                .map(|s| s.parse::<u32>())
                .transpose()
                .map_err(|e| format!("--playback-rate: {e}"))?;
            if playback_rate.is_some_and(|r| !(8_000..=192_000).contains(&r)) {
                return Err("--playback-rate must be within 8000..192000 Hz".into());
            }
            let mut resampler =
                playback_rate.map(|rate| xsr_audio::PolyphaseSincResampler::new(sr, rate));
            let mut resampling_input = Vec::new();
            let mut resampling_output = Vec::new();
            let profile = has_flag("--profile");
            // Warm-up through the same streaming path the timed iterations use; discarded.
            {
                let mut st = engine
                    .create_stream(speaker, schedule.clone(), dur_scale)
                    .map_err(|e| e.to_string())?;
                st.set_max_lead_sil_ms(lead_cap);
                if let Some(seed) = seed {
                    st.set_seed(seed);
                }
                st.push_text(&text).map_err(|e| e.to_string())?;
                st.finish_text().map_err(|e| e.to_string())?;
                while st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp).is_some() {}
            }
            let mut wall_speeds = Vec::with_capacity(iters);
            let mut all_margins: Vec<f64> = Vec::new();
            let mut total_underruns = 0usize;
            for iteration in 0..iters {
                pcm.clear();
                let t_wall = Instant::now();
                let t_cpu = thread_cpu_ms();
                let mut st = engine
                    .create_stream(speaker, schedule.clone(), dur_scale)
                    .map_err(|e| e.to_string())?;
                st.set_max_lead_sil_ms(lead_cap);
                if let Some(seed) = seed {
                    st.set_seed(seed);
                }
                if profile {
                    st.enable_profiling();
                }
                if let Some(resampler) = &mut resampler {
                    resampler.reset();
                }
                let mut resampling_ms = 0.0;
                let mut first_pcm = None;
                let mut first_compute = None;
                let mut first_stages = None;
                let (mut ac_ms, mut voc_ms, mut is_ms) = (0.0, 0.0, 0.0);
                // Wall-clock arrival and size of every non-empty chunk.
                let mut chunk_log: Vec<(f64, usize)> = Vec::new();
                let mut drain = |st: &mut xsr_engine::XsrStream| {
                    while let Some((_, _, a, v, i)) = st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                    {
                        ac_ms += a;
                        voc_ms += v;
                        is_ms += i;
                        if !pcm_tmp.is_empty() {
                            let arrival_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                            chunk_log.push((arrival_ms, pcm_tmp.len()));
                            if first_pcm.is_none() {
                                first_pcm = Some(arrival_ms);
                                first_compute = Some(st.text_ms + ac_ms + voc_ms + is_ms);
                                if profile {
                                    let voc = st.vocoder_profile();
                                    first_stages = Some(serde_json::json!({
                                        "text_ms": st.text_ms, "acoustic_ms": ac_ms,
                                        "vocoder_ms": voc_ms, "istft_ms": is_ms,
                                        "vocoder_input_pack_ms": voc.map(|p| p.input_pack_ms),
                                        "vocoder_spectral_head_ms": voc.map(|p| p.spectral_head_ms),
                                    }));
                                }
                            }
                            if let Some(resampler) = &mut resampler {
                                let started = Instant::now();
                                resampler.resample_i16(
                                    &pcm_tmp,
                                    &mut resampling_input,
                                    &mut resampling_output,
                                );
                                resampling_ms += started.elapsed().as_secs_f64() * 1000.0;
                            }
                            pcm.extend_from_slice(&pcm_tmp);
                        }
                    }
                };
                if dual_stream {
                    let mut next_arrival = Instant::now();
                    let interval = std::time::Duration::from_millis(token_delay_ms);
                    for (i, word) in text.split_inclusive(char::is_whitespace).enumerate() {
                        if i > 0 && token_delay_ms > 0 {
                            next_arrival = next_arrival
                                .checked_add(interval)
                                .ok_or("token delay overflow")?;
                            std::thread::sleep(
                                next_arrival.saturating_duration_since(Instant::now()),
                            );
                        }
                        st.push_text(word).map_err(|e| e.to_string())?;
                        drain(&mut st);
                    }
                } else {
                    st.push_text(&text).map_err(|e| e.to_string())?;
                }
                st.finish_text().map_err(|e| e.to_string())?;
                drain(&mut st);
                // Wall clock from stream creation to the last sample: what a caller waits for.
                let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                let cpu = t_cpu.zip(thread_cpu_ms()).map(|(a, b)| b - a);
                if let Some(ms) = cpu {
                    cpu_times.push(ms);
                }

                let compute = st.text_ms + ac_ms + voc_ms + is_ms;
                let aud_s = pcm.len() as f64 / f64::from(sr);
                let speed = if compute > 0.0 {
                    aud_s * 1000.0 / compute
                } else {
                    0.0
                };
                speeds.push(speed);
                let rtfx_wall = if wall_ms > 0.0 {
                    aud_s * 1000.0 / wall_ms
                } else {
                    0.0
                };
                wall_speeds.push(rtfx_wall);
                let mut margins = chunk_deadline_margins(&chunk_log, sr);
                let underruns = margins.iter().filter(|m| **m < 0.0).count();
                total_underruns += underruns;
                all_margins.extend_from_slice(&margins);
                margins.sort_by(f64::total_cmp);
                if let Some(ms) = first_compute {
                    ttfas.push(ms);
                }
                let lead_ms = energy_onset_ms(&pcm, sr);
                let onset = lead_ms.zip(first_compute).map(|(a, b)| a + b);
                if let Some(ms) = onset {
                    onsets.push(ms);
                }
                total_ms += compute;
                s_text += st.text_ms;
                s_ac += ac_ms;
                s_voc += voc_ms;
                s_is += is_ms;
                s_aud += aud_s;
                let voc_profile = st.vocoder_profile();
                if let Some(vp) = voc_profile {
                    s_voc_pack += vp.input_pack_ms;
                    s_voc_head += vp.spectral_head_ms;
                    s_voc_trunk += (voc_ms - vp.input_pack_ms - vp.spectral_head_ms).max(0.0);
                }
                if has_flag("--json") {
                    println!(
                        "{}",
                        serde_json::json!({
                            "iteration": iteration, "sample_rate_hz": sr,
                            "acoustic_frame_rate_hz": f64::from(sr) / (4 * vc.effective_hop_samples()) as f64,
                            "samples": pcm.len(), "rtfx": speed, "compute_ms": compute,
                            // `rtfx`, `compute_ms`, `ttfb_ms` and `compute_ttfb_ms` are sums of
                            // stage timers; the `*_compute` / `compute_sum_*` names say so.
                            "rtfx_compute": speed, "compute_sum_ms": compute,
                            "compute_sum_ttfb_ms": first_compute,
                            // Wall clock, stream creation to last sample.
                            "wall_ms": wall_ms, "rtfx_wall": rtfx_wall,
                            "rtf_wall": if aud_s > 0.0 { Some(wall_ms / 1000.0 / aud_s) } else { None },
                            "seed": seed,
                            "chunks": chunk_log.iter().enumerate().map(|(i, &(at, n))| serde_json::json!({
                                "seq": i, "n_samples": n, "wall_ms": at,
                            })).collect::<Vec<_>>(),
                            "chunk_margin_ms": {
                                "n": margins.len(),
                                "min": margins.first(),
                                "p05": quantile_sorted(&margins, 0.05),
                                "p50": median_sorted(&margins),
                            },
                            "underruns": underruns,
                            "first_commit_ms": st.first_commit_at().map(|t| (t - t_wall).as_secs_f64() * 1000.0),
                            "first_pcm_ms": first_pcm,
                            "ttfb_ms": first_compute,
                            "compute_ttfb_ms": first_compute, "energy_onset_ms": onset,
                            "wall_energy_onset_ms": lead_ms.zip(first_pcm).map(|(a, b)| a + b),
                            "first_pcm_stages": first_stages,
                            "cpu_ms": cpu, "text_ms": st.text_ms, "acoustic_ms": ac_ms,
                            "vocoder_ms": voc_ms, "istft_ms": is_ms, "istft_post_ms": is_ms,
                            "vocoder_input_pack_ms": voc_profile.map(|p| p.input_pack_ms),
                            "vocoder_spectral_head_ms": voc_profile.map(|p| p.spectral_head_ms),
                            "vocoder_trunk_ms": voc_profile.map(|p| (voc_ms - p.input_pack_ms - p.spectral_head_ms).max(0.0)),
                            "playback_rate_hz": playback_rate,
                            "resampling_ms": playback_rate.map(|_| resampling_ms),
                        })
                    );
                }
            }
            if has_flag("--json") {
                return Ok(());
            }
            speeds.sort_by(|a, b| a.total_cmp(b));
            ttfas.sort_by(|a, b| a.total_cmp(b));
            wall_speeds.sort_by(f64::total_cmp);
            all_margins.sort_by(f64::total_cmp);
            let med_speed = median_sorted(&speeds).unwrap_or(0.0);
            let med_wall = median_sorted(&wall_speeds).unwrap_or(0.0);
            let med_ttfa = median_sorted(&ttfas).unwrap_or(0.0);
            cpu_times.sort_by(f64::total_cmp);
            onsets.sort_by(f64::total_cmp);
            let med_cpu = median_sorted(&cpu_times);
            let med_onset = median_sorted(&onsets);
            let margin_p05 = quantile_sorted(&all_margins, 0.05);
            let margin_min = all_margins.first().copied();
            let pooled_rtfx = s_aud * 1000.0 / total_ms.max(f64::EPSILON);
            let n = iters as f64;
            println!(
                "XSR BENCH | isa={} prec={:?} sched={:?} dual={} speed={:.2}x | audio={:.2}s | median={:.1}x RT | TTFA={:.2}ms | pooled={pooled_rtfx:.1}x RT | CPU p50={med_cpu:?} ms | energy onset p50={med_onset:?} ms | mean_ms: text={:.2} ac={:.2} voc={:.2} istft={:.2} | wall median={med_wall:.1}x RT | chunk margin p05={margin_p05:?} min={margin_min:?} ms | underruns={total_underruns}",
                isa.name(),
                prec,
                schedule.steps,
                dual_stream,
                speed,
                s_aud / n,
                med_speed,
                med_ttfa,
                s_text / n,
                s_ac / n,
                s_voc / n,
                s_is / n,
            );
            if profile {
                let mean_total = total_ms / n;
                println!(
                    "XSR PROFILE | text_ms={:.2} ({:.1}%) acoustic_ms={:.2} ({:.1}%) vocoder_ms={:.2} ({:.1}%; pack={:.2} trunk={:.2} head={:.2}) istft_post_ms={:.2} ({:.1}%) | ttfb_ms={:.2} rtfx={:.1}x",
                    s_text / n,
                    100.0 * (s_text / n) / mean_total.max(f64::EPSILON),
                    s_ac / n,
                    100.0 * (s_ac / n) / mean_total.max(f64::EPSILON),
                    s_voc / n,
                    100.0 * (s_voc / n) / mean_total.max(f64::EPSILON),
                    s_voc_pack / n,
                    s_voc_trunk / n,
                    s_voc_head / n,
                    s_is / n,
                    100.0 * (s_is / n) / mean_total.max(f64::EPSILON),
                    med_ttfa,
                    med_speed,
                );
            }
            Ok(())
        }
        "serve-bench" => {
            let (speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let cfg = serve_bench::ServeConfig {
                dir: PathBuf::from(get_opt("--model").ok_or("--model required")?),
                schedule: parse_schedule(ChunkSchedule::adaptive_default())?,
                speed,
                dur_scale,
                max_lead_sil_ms: parse_max_lead_sil_ms(&get_opt, 0)?,
                isa: parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?,
                prec: parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?,
            };
            serve_bench_on_fd3(&cfg, &select_speaker)
        }
        other => Err(format!("unknown subcommand {other}")),
    }
}

/// Run the pipe protocol on stdin/stdout with PCM on fd 3, which the harness provides.
#[cfg(unix)]
fn serve_bench_on_fd3(
    cfg: &serve_bench::ServeConfig,
    select_speaker: &dyn Fn(&XsrEngine) -> Result<usize, String>,
) -> Result<(), String> {
    use std::os::unix::io::FromRawFd;
    // SAFETY: F_GETFD only inspects the descriptor table.
    if unsafe { libc::fcntl(3, libc::F_GETFD) } < 0 {
        return Err("serve-bench: fd 3 is not open; the harness passes the PCM pipe there".into());
    }
    // SAFETY: fd 3 is open (checked above), was handed to this process for PCM output, and
    // nothing else in this process owns it.
    let mut pcm = unsafe { File::from_raw_fd(3) };
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut events = io::stdout().lock();
    serve_bench::serve(cfg, select_speaker, &mut input, &mut events, &mut pcm)
}

#[cfg(not(unix))]
fn serve_bench_on_fd3(
    _cfg: &serve_bench::ServeConfig,
    _select_speaker: &dyn Fn(&XsrEngine) -> Result<usize, String>,
) -> Result<(), String> {
    Err("serve-bench needs a Unix host (PCM is delivered on fd 3)".into())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_is_the_true_median() {
        assert_eq!(median_sorted(&[]), None);
        assert_eq!(median_sorted(&[7.0]), Some(7.0));
        assert_eq!(median_sorted(&[1.0, 2.0, 3.0]), Some(2.0));
        // The previous `v[n / 2]` shortcut reported 3.0 here.
        assert_eq!(median_sorted(&[1.0, 2.0, 3.0, 4.0]), Some(2.5));
        assert_eq!(quantile_sorted(&[10.0, 20.0], 0.25), Some(12.5));
    }

    #[test]
    fn chunk_margins_follow_the_playback_deadline() {
        // 48 kHz; 100 ms chunks arriving at 10, 20 and 260 ms.
        let chunks = [(10.0, 4800), (20.0, 4800), (260.0, 4800)];
        // Deadlines: 10 + 100 = 110 ms and 10 + 200 = 210 ms.
        assert_eq!(chunk_deadline_margins(&chunks, 48_000), vec![90.0, -50.0]);
        assert!(chunk_deadline_margins(&[], 48_000).is_empty());
        assert!(chunk_deadline_margins(&[(5.0, 480)], 48_000).is_empty());
    }

    #[test]
    fn speak_timestamps_json_matches_schema_and_keeps_wav_bit_exact() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/xsr-v6.0.0-jenny-48k");
        if !model_dir.join("MANIFEST.json").is_file() {
            return;
        }
        let text = "In 2026, XSR v6.0.0 shipped at 57.2 MiB on Apple M3 Ultra.";
        let eng = XsrEngine::load(&model_dir, Isa::detect(), Precision::Int8, true)
            .expect("load verified v6 model");
        let sr = eng.sample_rate();
        let sched = ChunkSchedule::adaptive_default();

        let synth = |with_trace: bool| -> (Vec<u8>, Option<xsr_engine::SpeechTimestamps>) {
            let mut st = eng
                .create_stream(0, sched.clone(), 1.0)
                .expect("create stream");
            if with_trace {
                st.enable_duration_trace();
            }
            st.push_text(text).expect("push");
            st.finish_text().expect("finish");
            let mut pcm = Vec::new();
            while let Some(ch) = st.poll_chunk() {
                pcm.extend_from_slice(&ch.pcm);
            }
            let tmp = tempfile::NamedTempFile::new().expect("temp wav");
            write_wav_pcm16(tmp.path(), sr, &pcm).expect("write wav");
            let wav_bytes = std::fs::read(tmp.path()).expect("read wav");
            let ts = with_trace.then(|| st.word_timestamps(text, &pcm).expect("timestamps"));
            (wav_bytes, ts)
        };

        let (wav_no_ts, _) = synth(false);
        let (wav_with_ts, ts_opt) = synth(true);
        assert_eq!(
            wav_no_ts, wav_with_ts,
            "WAV bytes must be bit-exact with and without --timestamps-json"
        );
        let ts = ts_opt.expect("timestamps produced");
        let val: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&ts).expect("serialize")).expect("parse");
        assert_eq!(val["text"].as_str(), Some(text));
        assert_eq!(val["sample_rate"].as_u64(), Some(48_000));
        assert!(val["duration_ms"].as_f64().is_some_and(|d| d > 500.0));
        assert!(val["lead_silence_ms"].as_f64().is_some_and(|l| l >= 0.0));
        let words = val["words"].as_array().expect("words array");
        assert_eq!(words.len(), 12);
        assert_eq!(words[0]["word"].as_str(), Some("In"));
        assert_eq!(words[1]["word"].as_str(), Some("2026,"));
        assert_eq!(words[3]["word"].as_str(), Some("v6.0.0"));
        assert_eq!(words[6]["word"].as_str(), Some("57.2"));
        assert_eq!(words[7]["word"].as_str(), Some("MiB"));
        assert_eq!(words[10]["word"].as_str(), Some("M3"));
        assert_eq!(words[11]["word"].as_str(), Some("Ultra."));
        let dur_ms = val["duration_ms"].as_f64().expect("duration_ms");
        let mut prev_start = 0.0f64;
        for w in words {
            let s = w["start_ms"].as_f64().expect("start_ms");
            let e = w["end_ms"].as_f64().expect("end_ms");
            assert!(s <= e, "start_ms > end_ms: {w}");
            assert!(s >= prev_start, "non-monotonic: {w}");
            assert!(e <= dur_ms + 25.0, "end_ms > duration_ms + 25: {w}");
            prev_start = s;
        }
    }
}
