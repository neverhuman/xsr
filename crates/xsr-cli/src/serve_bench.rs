//! `xsr serve-bench`: XSR behind the `xsr.bench_adapter/v1` pipe protocol.
//!
//! The same protocol every competitor is measured through (see `crates/xsr-bench`):
//! JSON lines in on stdin (`hello`, `load`, `synth`, `shutdown`), JSON lines out on stdout
//! (`imports_done`, `ready`, `chunk`, `done`, `error`), raw mono PCM16LE on fd 3.
//!
//! This mode adds no synthesis path of its own: every utterance is one ordinary stream
//! (`create_stream` → `push_text` → `finish_text` → `poll_chunk_into`), the path `xsr stream`
//! uses.  All headline timings are taken by the harness; the stage times reported here are
//! diagnostics.

use std::fmt::Write as _;
use std::io::{BufRead, Write};
use std::path::PathBuf;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use xsr_core::manifest::sha256_file;
use xsr_engine::{ChunkSchedule, Isa, Precision, XsrEngine};

pub const PROTOCOL: &str = "xsr.bench_adapter/v1";

pub struct ServeConfig {
    pub dir: PathBuf,
    pub schedule: ChunkSchedule,
    pub speed: f32,
    pub dur_scale: f32,
    pub max_lead_sil_ms: usize,
    pub isa: Isa,
    pub prec: Precision,
}

#[cfg(unix)]
fn monotonic_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec for clock_gettime to fill.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

#[cfg(not(unix))]
fn monotonic_ns() -> u64 {
    0
}

fn emit(out: &mut dyn Write, event: &Value) -> Result<(), String> {
    writeln!(out, "{event}")
        .and_then(|()| out.flush())
        .map_err(|e| format!("stdout: {e}"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// The synthesis configuration that must match between a speed receipt and a quality receipt.
fn config_json(cfg: &ServeConfig, manifest_sha256: &str, speaker: usize) -> Value {
    json!({
        "engine": "xsr",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "bundle_manifest_sha256": manifest_sha256,
        "isa": cfg.isa.name(),
        "precision": format!("{:?}", cfg.prec),
        "chunk_schedule": cfg.schedule.steps,
        "speed": cfg.speed,
        "dur_scale": cfg.dur_scale,
        "max_lead_sil_ms": cfg.max_lead_sil_ms,
        "speaker": speaker,
    })
}

/// Serve requests from `input` until `shutdown` or end of input.
pub fn serve(
    cfg: &ServeConfig,
    select_speaker: &dyn Fn(&XsrEngine) -> Result<usize, String>,
    input: &mut dyn BufRead,
    events: &mut dyn Write,
    pcm_out: &mut dyn Write,
) -> Result<(), String> {
    emit(
        events,
        &json!({ "ev": "imports_done", "t_ns": monotonic_ns() }),
    )?;
    let mut loaded: Option<(XsrEngine, usize)> = None;
    let mut pcm_tmp: Vec<i16> = Vec::new();
    let mut mel_tmp: Vec<f32> = Vec::new();
    let mut bytes: Vec<u8> = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if input
            .read_line(&mut line)
            .map_err(|e| format!("stdin: {e}"))?
            == 0
        {
            return Ok(());
        }
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                emit(
                    events,
                    &json!({ "ev": "error", "message": format!("bad request: {e}") }),
                )?;
                continue;
            }
        };
        match req["op"].as_str() {
            Some("hello") => {
                if let Some(p) = req["protocol"].as_str() {
                    if p != PROTOCOL {
                        emit(
                            events,
                            &json!({ "ev": "error", "message": format!("protocol {p} is not {PROTOCOL}") }),
                        )?;
                    }
                }
            }
            Some("load") => {
                let engine = match XsrEngine::load(&cfg.dir, cfg.isa, cfg.prec, true) {
                    Ok(e) => e,
                    Err(e) => {
                        emit(
                            events,
                            &json!({ "ev": "error", "message": format!("load: {e}") }),
                        )?;
                        continue;
                    }
                };
                let speaker = select_speaker(&engine)?;
                let (_, manifest_sha) =
                    sha256_file(&cfg.dir.join("MANIFEST.json")).map_err(|e| e.to_string())?;
                let config = config_json(cfg, &manifest_sha, speaker);
                let mut model_files: Vec<String> = std::fs::read_dir(&cfg.dir)
                    .map_err(|e| e.to_string())?
                    .flatten()
                    .filter_map(|e| e.file_name().into_string().ok())
                    .collect();
                model_files.sort();
                emit(
                    events,
                    &json!({
                        "ev": "ready",
                        "sample_rate": engine.sample_rate(),
                        "streaming": true,
                        "first_chunk_granularity": "frame_chunk",
                        "config_sha256": sha256_hex(config.to_string().as_bytes()),
                        "model_files": model_files,
                        "config": config,
                        "t_ns": monotonic_ns(),
                    }),
                )?;
                let vc = &engine.model.arch.vocos;
                let frames = cfg.schedule.max_step() * 4;
                pcm_tmp.reserve(frames * vc.effective_hop_samples() + vc.effective_win_samples());
                mel_tmp.reserve(frames * vc.n_mels);
                loaded = Some((engine, speaker));
            }
            Some("synth") => {
                let id = req["id"].as_str().unwrap_or("").to_string();
                let Some((engine, speaker)) = &loaded else {
                    emit(
                        events,
                        &json!({ "ev": "error", "id": id, "message": "synth before load" }),
                    )?;
                    continue;
                };
                let Some(text) = req["text"].as_str() else {
                    emit(
                        events,
                        &json!({ "ev": "error", "id": id, "message": "synth needs text" }),
                    )?;
                    continue;
                };
                let seed = req["seed"].as_u64().unwrap_or(0) as u32;
                let t_cpu = crate::thread_cpu_ms();
                let mut st =
                    match engine.create_stream(*speaker, cfg.schedule.clone(), cfg.dur_scale) {
                        Ok(s) => s,
                        Err(e) => {
                            emit(
                                events,
                                &json!({ "ev": "error", "id": id, "message": e.to_string() }),
                            )?;
                            continue;
                        }
                    };
                st.set_seed(seed);
                st.set_max_lead_sil_ms(cfg.max_lead_sil_ms);
                if let Err(e) = st.push_text(text).and_then(|()| st.finish_text()) {
                    emit(
                        events,
                        &json!({ "ev": "error", "id": id, "message": e.to_string() }),
                    )?;
                    continue;
                }
                let (mut ac_ms, mut voc_ms, mut is_ms) = (0.0, 0.0, 0.0);
                let (mut seq, mut total) = (0u32, 0u64);
                let mut compute_ttfb_ms = None;
                while let Some((_, _, a, v, i)) = st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp) {
                    ac_ms += a;
                    voc_ms += v;
                    is_ms += i;
                    if pcm_tmp.is_empty() {
                        continue;
                    }
                    if compute_ttfb_ms.is_none() {
                        compute_ttfb_ms = Some(st.text_ms + ac_ms + voc_ms + is_ms);
                    }
                    bytes.clear();
                    for s in &pcm_tmp {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    pcm_out
                        .write_all(&bytes)
                        .and_then(|()| pcm_out.flush())
                        .map_err(|e| format!("pcm (fd 3): {e}"))?;
                    emit(
                        events,
                        &json!({
                            "ev": "chunk", "id": id, "seq": seq, "n_samples": pcm_tmp.len(),
                            "t_ns": monotonic_ns(),
                            "acoustic_ms": a, "vocoder_ms": v, "istft_ms": i,
                        }),
                    )?;
                    seq += 1;
                    total += pcm_tmp.len() as u64;
                }
                let cpu_ms = t_cpu.zip(crate::thread_cpu_ms()).map(|(a, b)| b - a);
                emit(
                    events,
                    &json!({
                        "ev": "done", "id": id, "n_samples_total": total,
                        "compute_ms": st.text_ms + ac_ms + voc_ms + is_ms,
                        "compute_ttfb_ms": compute_ttfb_ms,
                        "text_ms": st.text_ms, "acoustic_ms": ac_ms,
                        "vocoder_ms": voc_ms, "istft_ms": is_ms,
                        "cpu_ms": cpu_ms, "seed": seed,
                    }),
                )?;
            }
            Some("shutdown") => return Ok(()),
            other => {
                emit(
                    events,
                    &json!({ "ev": "error", "message": format!("unknown op {other:?}") }),
                )?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn bundle() -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/xsr-v5.0.0-jenny-48k");
        let weights = dir.join("acoustic.int8.safetensors");
        // Skip when the bundle is absent or only a pointer file.
        std::fs::metadata(weights)
            .ok()
            .filter(|m| m.len() > 1_000_000)
            .map(|_| dir)
    }

    fn config(dir: PathBuf) -> ServeConfig {
        ServeConfig {
            dir,
            schedule: ChunkSchedule::adaptive_default(),
            speed: 1.0,
            dur_scale: 1.0,
            max_lead_sil_ms: 0,
            isa: Isa::detect(),
            prec: Precision::Int8,
        }
    }

    fn run(cfg: &ServeConfig, requests: &str) -> (Vec<Value>, Vec<u8>) {
        let mut input = std::io::Cursor::new(requests.as_bytes().to_vec());
        let (mut events, mut pcm) = (Vec::new(), Vec::new());
        serve(cfg, &|_| Ok(0), &mut input, &mut events, &mut pcm).expect("serve");
        let events = String::from_utf8(events)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("event json"))
            .collect();
        (events, pcm)
    }

    #[test]
    fn protocol_errors_do_not_need_a_model() {
        let cfg = config(PathBuf::from("/nonexistent"));
        let (events, pcm) = run(
            &cfg,
            "{\"op\":\"hello\",\"protocol\":\"xsr.bench_adapter/v1\"}\nnot json\n{\"op\":\"synth\",\"id\":\"a\",\"text\":\"hi\"}\n{\"op\":\"nope\"}\n{\"op\":\"shutdown\"}\n{\"op\":\"synth\",\"id\":\"late\",\"text\":\"hi\"}\n",
        );
        assert!(pcm.is_empty());
        let kinds: Vec<&str> = events.iter().filter_map(|e| e["ev"].as_str()).collect();
        assert_eq!(kinds, ["imports_done", "error", "error", "error"]);
        assert_eq!(events[2]["message"], "synth before load");
        assert_eq!(events[2]["id"], "a");
    }

    #[test]
    fn pipe_output_is_the_ordinary_stream_output() {
        let Some(dir) = bundle() else {
            eprintln!("skipped: v5 bundle weights not present");
            return;
        };
        let cfg = config(dir.clone());
        let text = "Got it, one second.";
        let (events, pcm) = run(
            &cfg,
            &format!(
                "{}\n{}\n{}\n{}\n",
                json!({ "op": "hello", "protocol": PROTOCOL }),
                json!({ "op": "load" }),
                json!({ "op": "synth", "id": "t1", "text": text, "seed": 7 }),
                json!({ "op": "shutdown" }),
            ),
        );
        let kinds: Vec<&str> = events.iter().filter_map(|e| e["ev"].as_str()).collect();
        assert_eq!(kinds[..2], ["imports_done", "ready"]);
        assert_eq!(kinds.last(), Some(&"done"));
        let ready = &events[1];
        assert_eq!(ready["sample_rate"], 48_000);
        assert_eq!(ready["streaming"], true);
        assert_eq!(ready["config_sha256"].as_str().map(str::len), Some(64));
        let chunks: Vec<&Value> = events.iter().filter(|e| e["ev"] == "chunk").collect();
        assert!(
            chunks.len() >= 2,
            "streaming must deliver more than one chunk"
        );
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c["seq"], i);
            assert_eq!(c["id"], "t1");
        }
        let announced: u64 = chunks.iter().filter_map(|c| c["n_samples"].as_u64()).sum();
        let done = events.last().expect("done");
        assert_eq!(done["n_samples_total"], announced);
        assert_eq!(pcm.len() as u64, announced * 2);

        // Same text, same seed, through the plain streaming API: identical samples.
        let engine = XsrEngine::load(&dir, cfg.isa, cfg.prec, true).expect("load");
        let mut st = engine
            .create_stream(0, cfg.schedule.clone(), cfg.dur_scale)
            .expect("stream");
        st.set_seed(7);
        st.set_max_lead_sil_ms(0);
        st.push_text(text).expect("push");
        st.finish_text().expect("finish");
        let mut reference: Vec<u8> = Vec::new();
        while let Some(ch) = st.poll_chunk() {
            for s in &ch.pcm {
                reference.extend_from_slice(&s.to_le_bytes());
            }
        }
        assert!(
            pcm == reference,
            "serve-bench PCM differs from the stream API"
        );
    }
}
