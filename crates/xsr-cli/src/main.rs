//! `xsr` CLI: pure-Rust INT8 dual-streaming & offline TTS synthesizer, INT8 packer, and benchmarker.

mod tui;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use xsr_audio::{write_wav_pcm16, SAMPLE_RATE};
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
           xsr tui    --model DIR [--speaker 0] [--speed 1.0] [--chunk-schedule 4,8,16] [--theme obsidian|ember|phosphor|paper|high-contrast] [--no-audio]\n  \
           xsr speak  --model DIR --text TEXT [-o out.wav] [--speaker 0] [--speed 1.0] [--chunk 4 | --chunk-schedule 4,8,16] [--prec int8|fp32] [--isa auto|avx2|neon|scalar]\n  \
           xsr stream --model DIR (--text TEXT | --stdin) [--speed 1.0] [--chunk-schedule 4,8,16] [--raw-pcm] [-o out.wav] [--telemetry-stderr]\n  \
           xsr prepare-int8 --in FP32_DIR --out INT8_DIR\n  \
           xsr bench  --model DIR [--speed 1.0] [--chunk 4 | --chunk-schedule 4,8,16] [--dual-stream] [--iters 15] [--prec int8|fp32] [--isa auto|avx2|neon|scalar]\n  \
           xsr verify --model DIR\n\n\
         Speed tuning:\n  \
           --speed F  speaking speed multiplier [{MIN_SPEED:.2}..{MAX_SPEED:.2}] (e.g. 1.25 = 25% faster; default 1.0 or $XSR_SPEED)\n  \
           --dur-scale F  legacy inverse duration scale (dur_scale = 1.0 / speed)"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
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

    match cmd {
        "tui" => {
            if has_flag("-h") || has_flag("--help") {
                println!(
                    "xsr tui — interactive colorful streaming TTS studio\n\n\
                     USAGE:\n  \
                       xsr tui --model DIR [OPTIONS]\n\n\
                     OPTIONS:\n  \
                       --model DIR              INT8 or FP32 xsr.bundle/v1 directory\n  \
                       --speaker N              initial speaker index (default 0)\n  \
                       --chunk-schedule S       25 Hz ramp schedule (default 4,8,16)\n  \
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
            let speaker: usize = get_opt("--speaker")
                .unwrap_or_else(|| "0".into())
                .parse()
                .map_err(|e| format!("--speaker: {e}"))?;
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
            let speaker: usize = get_opt("--speaker")
                .unwrap_or_else(|| "0".into())
                .parse()
                .map_err(|e| format!("--speaker: {e}"))?;
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let max_lead_sil_ms = parse_max_lead_sil_ms(&get_opt, 0)?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;

            let engine = XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?;
            let sr = engine.sample_rate();
            let res = engine
                .synthesize_scheduled_with_lead_sil(
                    &text,
                    speaker,
                    schedule,
                    dur_scale,
                    max_lead_sil_ms,
                )
                .map_err(|e| e.to_string())?;
            write_wav_pcm16(&out, sr, &res.pcm).map_err(|e| e.to_string())?;
            let t = &res.timings;
            println!(
                "Wrote {} ({:.2}s @ {} kHz, speed={:.2}x) | {:.1}x RT | total={:.2}ms (text={:.2}, ac={:.2}, voc={:.2}, istft={:.2}) | TTFA={:.2}ms",
                out.display(),
                t.audio_s,
                sr / 1000,
                speed,
                t.rtf_speed,
                t.total_ms,
                t.text_ms,
                t.acoustic_ms,
                t.vocos_ms,
                t.istft_ms,
                t.ttfa_ms,
            );
            Ok(())
        }
        "stream" => {
            let dir = PathBuf::from(get_opt("--model").ok_or("--model required")?);
            let use_stdin = has_flag("--stdin");
            let text_opt = get_opt("--text");
            if !use_stdin && text_opt.is_none() {
                return Err("pass either --text TEXT or --stdin".into());
            }
            let raw_pcm = has_flag("--raw-pcm");
            let telemetry = has_flag("--telemetry-stderr");
            let out_wav = get_opt("-o")
                .or_else(|| get_opt("--out"))
                .map(PathBuf::from);
            let speaker: usize = get_opt("--speaker")
                .unwrap_or_else(|| "0".into())
                .parse()
                .map_err(|e| format!("--speaker: {e}"))?;
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (_speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let max_lead_sil_ms = parse_max_lead_sil_ms(&get_opt, 0)?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;

            let engine = XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?;
            let sr = engine.sample_rate();
            let mut stream = engine
                .create_stream(speaker, schedule, dur_scale)
                .map_err(|e| e.to_string())?;
            if max_lead_sil_ms > 0 {
                stream.set_max_lead_sil_ms(max_lead_sil_ms);
            }

            let mut stdout = io::stdout().lock();
            let mut all_pcm = Vec::new();
            let mut pcm_tmp = Vec::with_capacity(16 * 4 * 160 + 256);
            let mut mel_tmp = Vec::with_capacity(16 * 4 * 80);
            let mut total_audio_ms = 0.0f64;
            let mut total_compute_ms = 0.0f64;
            let mut ttfa_ms: Option<f64> = None;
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
                    if ttfa_ms.is_none() {
                        ttfa_ms = Some(total_compute_ms);
                    }
                    let headroom_ms = total_audio_ms - total_compute_ms;
                    total_audio_ms += aud_ms;
                    if raw_pcm {
                        let mut bytes = Vec::with_capacity(pcm_tmp.len() * 2);
                        for &s in &pcm_tmp {
                            bytes.extend_from_slice(&s.to_le_bytes());
                        }
                        stdout.write_all(&bytes).map_err(|e| e.to_string())?;
                        stdout.flush().map_err(|e| e.to_string())?;
                    }
                    if out_wav.is_some() {
                        all_pcm.extend_from_slice(&pcm_tmp);
                    }
                    if telemetry {
                        eprintln!(
                            "{{\"chunk_idx\":{ci},\"frames_25\":{n25},\"audio_ms\":{aud_ms:.2},\"compute_ms\":{comp_ms:.2},\"headroom_ms\":{headroom_ms:.2},\"underrun\":{}}}",
                            ci > 0 && headroom_ms < 0.0
                        );
                    }
                }
                Ok(())
            };

            if use_stdin {
                let stdin = io::stdin();
                for line in stdin.lock().lines() {
                    let mut l = line.map_err(|e| e.to_string())?;
                    l.push(' ');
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

            if let Some(p) = out_wav {
                write_wav_pcm16(&p, sr, &all_pcm).map_err(|e| e.to_string())?;
            }
            if !raw_pcm {
                let rtf = if total_compute_ms > 0.0 {
                    total_audio_ms / total_compute_ms
                } else {
                    0.0
                };
                println!(
                    "Streamed {:.2}s @ 16 kHz | {:.1}x RT | TTFA={:.2}ms | compute={:.2}ms",
                    total_audio_ms / 1000.0,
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
            let speaker: usize = get_opt("--speaker")
                .unwrap_or_else(|| "0".into())
                .parse()
                .map_err(|e| format!("--speaker: {e}"))?;
            let schedule = parse_schedule(ChunkSchedule::adaptive_default())?;
            let (speed, dur_scale) = parse_speed_to_dur_scale(&get_opt)?;
            let dual_stream = has_flag("--dual-stream");
            let iters: usize = get_opt("--iters")
                .unwrap_or_else(|| "15".into())
                .parse()
                .map_err(|e| format!("--iters: {e}"))?;
            let isa = parse_isa(&get_opt("--isa").unwrap_or_else(|| "auto".into()))?;
            let prec = parse_prec(&get_opt("--prec").unwrap_or_else(|| "int8".into()))?;

            let engine = XsrEngine::load(&dir, isa, prec, true).map_err(|e| e.to_string())?;
            // Warmup
            let _ = engine
                .synthesize_scheduled(&text, speaker, schedule.clone(), dur_scale)
                .map_err(|e| e.to_string())?;

            let mut speeds = Vec::with_capacity(iters);
            let mut ttfas = Vec::with_capacity(iters);
            let (mut s_text, mut s_ac, mut s_voc, mut s_is, mut s_aud) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut pcm_tmp = Vec::with_capacity(16 * 4 * 160 + 256);
            let mut mel_tmp = Vec::with_capacity(16 * 4 * 80);

            for _ in 0..iters {
                if dual_stream {
                    let t_wall = Instant::now();
                    let mut st = engine
                        .create_stream(speaker, schedule.clone(), dur_scale)
                        .map_err(|e| e.to_string())?;
                    let (mut ac_ms, mut voc_ms, mut is_ms) = (0.0, 0.0, 0.0);
                    let mut total_samples = 0usize;
                    let mut ttfa = None;
                    for word in text.split_inclusive(char::is_whitespace) {
                        st.push_text(word).map_err(|e| e.to_string())?;
                        while let Some((_ci, _n25, a, v, i)) =
                            st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                        {
                            if ttfa.is_none() {
                                ttfa = Some(t_wall.elapsed().as_secs_f64() * 1000.0);
                            }
                            total_samples += pcm_tmp.len();
                            ac_ms += a;
                            voc_ms += v;
                            is_ms += i;
                        }
                    }
                    st.finish_text().map_err(|e| e.to_string())?;
                    while let Some((_ci, _n25, a, v, i)) =
                        st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                    {
                        if ttfa.is_none() {
                            ttfa = Some(t_wall.elapsed().as_secs_f64() * 1000.0);
                        }
                        total_samples += pcm_tmp.len();
                        ac_ms += a;
                        voc_ms += v;
                        is_ms += i;
                    }
                    let tot_ms = st.text_ms + ac_ms + voc_ms + is_ms;
                    let aud_s = total_samples as f64 / f64::from(SAMPLE_RATE);
                    speeds.push(aud_s / (tot_ms / 1000.0));
                    ttfas.push(ttfa.unwrap_or(tot_ms));
                    s_text += st.text_ms;
                    s_ac += ac_ms;
                    s_voc += voc_ms;
                    s_is += is_ms;
                    s_aud += aud_s;
                } else {
                    let res = engine
                        .synthesize_scheduled(&text, speaker, schedule.clone(), dur_scale)
                        .map_err(|e| e.to_string())?;
                    speeds.push(res.timings.rtf_speed);
                    ttfas.push(res.timings.ttfa_ms);
                    s_text += res.timings.text_ms;
                    s_ac += res.timings.acoustic_ms;
                    s_voc += res.timings.vocos_ms;
                    s_is += res.timings.istft_ms;
                    s_aud += res.timings.audio_s;
                }
            }
            speeds.sort_by(|a, b| a.total_cmp(b));
            ttfas.sort_by(|a, b| a.total_cmp(b));
            let med_speed = speeds[speeds.len() / 2];
            let med_ttfa = ttfas[ttfas.len() / 2];
            let n = iters as f64;
            println!(
                "XSR BENCH | isa={} prec={:?} sched={:?} dual={} speed={:.2}x | audio={:.2}s | median={:.1}x RT | TTFA={:.2}ms | mean_ms: text={:.2} ac={:.2} voc={:.2} istft={:.2}",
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
            Ok(())
        }
        other => Err(format!("unknown subcommand {other}")),
    }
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
