//! Interactive colorful pure-Rust TUI for `xsr` — type text, hear instant streaming speech
//! playback, and watch live waveform, VU meter, `× RT` speed sparklines, TTFA, stage timings,
//! ARPAbet phonemes, and streaming chunk headroom.

pub mod audio_out;
pub mod theme;

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Sparkline, Wrap};
use ratatui::{Frame, Terminal};

use xsr_audio::write_wav_pcm16;
use xsr_core::manifest::VoiceCatalog;
use xsr_engine::{ChunkSchedule, XsrEngine, MAX_SPEED, MIN_SPEED};
use xsr_text::phone_symbol;

use self::audio_out::{AudioSink, AudioTelemetry};
use self::theme::{Palette, ThemeKind};

const DEMO_PROMPTS: [&str; 4] = [
    "The quick brown fox jumps over the lazy dog, while our pure Rust engine speaks at blazing speed.",
    "XSR reverses our ultra fast speech recognizer into a bit exact streaming voice synthesizer.",
    "Streaming audio begins in under four milliseconds on a single CPU core with zero underruns.",
    "In nineteen eighty four, twenty five machines processed one hundred files in crystal clarity.",
];

const SCHEDULES: [(&str, &str); 3] = [
    ("Adaptive [4,8,16]", "4,8,16"),
    ("Ultra-Low [4]", "4"),
    ("Offline [0]", "0"),
];

pub struct TuiConfig {
    pub model_dir: PathBuf,
    pub speaker: usize,
    pub schedule: ChunkSchedule,
    pub speed: f32,
    pub theme: ThemeKind,
    pub no_audio: bool,
    pub smoke_render: bool,
    pub out_dir: PathBuf,
    pub auto_save: bool,
    pub max_lead_sil_ms: usize,
}

#[derive(Debug, Clone)]
struct ChunkRow {
    idx: usize,
    frames_25: usize,
    audio_ms: f64,
    compute_ms: f64,
    headroom_ms: f64,
    underrun: bool,
}

#[derive(Debug, Clone)]
struct UtteranceRecord {
    text: String,
    rtf: f64,
    ttfa_ms: f64,
    audio_s: f64,
    speaker: usize,
    saved_wav: Option<PathBuf>,
}

enum SynthCmd {
    Speak {
        gen: u64,
        text: String,
        speaker: usize,
        schedule: ChunkSchedule,
        dur_scale: f32,
    },
    LiveDelta {
        gen: u64,
        delta: String,
        speaker: usize,
        schedule: ChunkSchedule,
        dur_scale: f32,
    },
    LiveFinish,
    Shutdown,
}

enum SynthMsg {
    Started {
        text: String,
        speaker: usize,
    },
    Chunk {
        row: ChunkRow,
        text_ms: f64,
        ac_ms: f64,
        voc_ms: f64,
        istft_ms: f64,
        pcm: Vec<i16>,
        is_live: bool,
    },
    LiveFinished {
        speaker: usize,
        audio_s: f64,
        total_ms: f64,
    },
    Finished {
        text: String,
        speaker: usize,
        rtf: f64,
        ttfa_ms: f64,
        audio_s: f64,
        total_ms: f64,
        text_ms: f64,
        ac_ms: f64,
        voc_ms: f64,
        istft_ms: f64,
        pcm_all: Vec<i16>,
    },
    Error(String),
}

struct AppState {
    model_name: String,
    bundle_mb: f64,
    isa_label: String,
    prec_label: String,
    num_speakers: usize,
    sample_rate: u32,
    voice_catalog: Option<VoiceCatalog>,
    speaker: usize,
    sched_idx: usize,
    speed: f32,
    theme: ThemeKind,
    live_type: bool,

    input: String,
    cursor: usize,
    live_sent_len: usize,
    phoneme_preview: String,
    history: VecDeque<UtteranceRecord>,
    hist_browse: Option<usize>,

    synthesizing: bool,
    status_note: String,
    last_rtf: f64,
    last_ttfa_ms: f64,
    last_audio_s: f64,
    last_compute_ms: f64,
    last_text_ms: f64,
    last_ac_ms: f64,
    last_voc_ms: f64,
    last_istft_ms: f64,
    underruns: usize,
    rtf_spark: Vec<u64>,
    chunks: VecDeque<ChunkRow>,
    last_pcm: Vec<i16>,
    last_text: String,
    last_speaker: usize,
    out_dir: PathBuf,
    auto_save: bool,
    last_saved_wav: Option<PathBuf>,
    save_counter: usize,
}

impl AppState {
    fn new(engine: &XsrEngine, cfg: &TuiConfig) -> Self {
        let model_name = cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("xsr-bundle")
            .to_string();
        let bundle_mb = dir_size_mb(&cfg.model_dir);
        let num_speakers = engine.model.arch.acoustic.num_speakers.max(1);
        let sched_idx = if cfg.schedule.is_offline() {
            2
        } else if cfg.schedule.steps == [4] {
            1
        } else {
            0
        };
        Self {
            model_name,
            bundle_mb,
            isa_label: engine.isa.name().to_ascii_uppercase(),
            prec_label: format!("{:?}", engine.precision).to_ascii_uppercase(),
            num_speakers,
            sample_rate: engine.sample_rate(),
            voice_catalog: engine.model.arch.voice_catalog.clone(),
            speaker: cfg.speaker % num_speakers,
            sched_idx,
            speed: cfg.speed.clamp(MIN_SPEED, MAX_SPEED),
            theme: cfg.theme,
            live_type: false,
            input: String::new(),
            cursor: 0,
            live_sent_len: 0,
            phoneme_preview: String::new(),
            history: VecDeque::with_capacity(32),
            hist_browse: None,
            synthesizing: false,
            status_note: "Type a sentence and press Enter (or F5-F8 for instant demos)".into(),
            last_rtf: 0.0,
            last_ttfa_ms: 0.0,
            last_audio_s: 0.0,
            last_compute_ms: 0.0,
            last_text_ms: 0.0,
            last_ac_ms: 0.0,
            last_voc_ms: 0.0,
            last_istft_ms: 0.0,
            underruns: 0,
            rtf_spark: Vec::with_capacity(48),
            chunks: VecDeque::with_capacity(16),
            last_pcm: Vec::new(),
            last_text: String::new(),
            last_speaker: cfg.speaker % num_speakers,
            out_dir: cfg.out_dir.clone(),
            auto_save: cfg.auto_save,
            last_saved_wav: None,
            save_counter: 0,
        }
    }

    fn voice_label(&self, speaker: usize) -> String {
        self.voice_catalog
            .as_ref()
            .and_then(|c| c.voices.iter().find(|v| v.speaker == speaker))
            .map_or_else(|| format!("Speaker #{speaker}"), |v| v.name.clone())
    }

    fn cycle_voice(&mut self, step: isize) {
        if let Some(catalog) = &self.voice_catalog {
            let index = catalog
                .voices
                .iter()
                .position(|v| v.speaker == self.speaker)
                .unwrap_or(0);
            let next = (index as isize + step).rem_euclid(catalog.voices.len() as isize) as usize;
            self.speaker = catalog.voices[next].speaker;
        } else {
            self.speaker =
                (self.speaker as isize + step).rem_euclid(self.num_speakers as isize) as usize;
        }
        self.status_note = format!("Selected {}", self.voice_label(self.speaker));
    }

    fn current_schedule(&self) -> ChunkSchedule {
        ChunkSchedule::parse(SCHEDULES[self.sched_idx].1)
            .unwrap_or_else(|_| ChunkSchedule::adaptive_default())
    }

    #[inline]
    fn current_dur_scale(&self) -> f32 {
        1.0 / self.speed.clamp(MIN_SPEED, MAX_SPEED)
    }

    fn adjust_speed(&mut self, delta: f32) {
        // Round to nearest 0.05 step to prevent float drift across repeated presses.
        let next = ((self.speed + delta) * 20.0).round() / 20.0;
        self.speed = next.clamp(MIN_SPEED, MAX_SPEED);
        let dir = if delta > 0.0 { "faster" } else { "slower" };
        self.status_note = format!("Speed -> {:.2}× ({dir})", self.speed);
    }

    fn update_phonemes(&mut self, engine: &XsrEngine) {
        if self.input.trim().is_empty() {
            self.phoneme_preview.clear();
            return;
        }
        let ids = engine.g2p.encode(&self.input, false);
        let mut s = String::new();
        for &id in ids.iter().take(48) {
            if let Some(symbol) = phone_symbol(id).filter(|_| id >= 6) {
                if !s.is_empty() {
                    s.push(' ');
                }
                s.push_str(symbol);
            }
        }
        if ids.len() > 48 {
            s.push_str(" ...");
        }
        self.phoneme_preview = s;
    }
}

fn dir_size_mb(dir: &PathBuf) -> f64 {
    let mut tot = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if let Ok(m) = e.metadata() {
                if m.is_file() {
                    tot += m.len();
                }
            }
        }
    }
    tot as f64 / (1024.0 * 1024.0)
}

struct LiveStreamState {
    st: xsr_engine::XsrStream,
    gen: u64,
    speaker: usize,
    dur_scale: f32,
    tot_a: f64,
    tot_c: f64,
    s_ac: f64,
    s_voc: f64,
    s_is: f64,
}

fn spawn_synth_worker(
    engine: Arc<XsrEngine>,
    audio: AudioSink,
    max_lead_sil_ms: usize,
    rx: mpsc::Receiver<SynthCmd>,
    tx: mpsc::Sender<SynthMsg>,
) {
    std::thread::spawn(move || {
        let sr = engine.sample_rate();
        let vc = &engine.model.arch.vocos;
        let mut pcm_tmp =
            Vec::with_capacity(16 * 4 * vc.effective_hop_samples() + vc.effective_win_samples());
        let mut mel_tmp = Vec::with_capacity(16 * 4 * vc.n_mels);
        let mut live_stream: Option<LiveStreamState> = None;

        while let Ok(cmd) = rx.recv() {
            match cmd {
                SynthCmd::Shutdown => break,
                SynthCmd::LiveFinish => {
                    if let Some(LiveStreamState {
                        mut st,
                        gen,
                        speaker: spk,
                        dur_scale: _,
                        mut tot_a,
                        mut tot_c,
                        mut s_ac,
                        mut s_voc,
                        mut s_is,
                    }) = live_stream.take()
                    {
                        let _ = st.finish_text();
                        let mut prev_txt = st.text_ms;
                        while let Some((ci, n25, ac, voc, is)) =
                            st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                        {
                            let d_txt = st.text_ms - prev_txt;
                            prev_txt = st.text_ms;
                            let comp_ms = d_txt + ac + voc + is;
                            let aud_ms = pcm_tmp.len() as f64 / (f64::from(sr) / 1000.0);
                            tot_c += comp_ms;
                            let headroom_ms = tot_a - tot_c;
                            tot_a += aud_ms;
                            s_ac += ac;
                            s_voc += voc;
                            s_is += is;
                            // Push directly to AudioSink (bypasses 16 ms UI render-loop jitter!)
                            audio.push_pcm_gen(gen, pcm_tmp.clone());
                            let _ = tx.send(SynthMsg::Chunk {
                                row: ChunkRow {
                                    idx: ci,
                                    frames_25: n25,
                                    audio_ms: aud_ms,
                                    compute_ms: comp_ms,
                                    headroom_ms,
                                    underrun: ci > 0 && headroom_ms < 0.0,
                                },
                                text_ms: st.text_ms,
                                ac_ms: s_ac,
                                voc_ms: s_voc,
                                istft_ms: s_is,
                                pcm: pcm_tmp.clone(),
                                is_live: true,
                            });
                        }
                        let _ = tx.send(SynthMsg::LiveFinished {
                            speaker: spk,
                            audio_s: tot_a / 1000.0,
                            total_ms: tot_c,
                        });
                    }
                }
                SynthCmd::LiveDelta {
                    gen,
                    delta,
                    speaker,
                    schedule,
                    dur_scale,
                } => {
                    if delta.is_empty() {
                        continue;
                    }
                    if live_stream.as_ref().is_none_or(|ls| {
                        ls.speaker != speaker
                            || ls.gen != gen
                            || (ls.dur_scale - dur_scale).abs() > 1e-4
                    }) {
                        match engine.create_stream(speaker, schedule, dur_scale) {
                            Ok(mut st) => {
                                if max_lead_sil_ms > 0 {
                                    st.set_max_lead_sil_ms(max_lead_sil_ms);
                                }
                                live_stream = Some(LiveStreamState {
                                    st,
                                    gen,
                                    speaker,
                                    dur_scale,
                                    tot_a: 0.0,
                                    tot_c: 0.0,
                                    s_ac: 0.0,
                                    s_voc: 0.0,
                                    s_is: 0.0,
                                });
                            }
                            Err(e) => {
                                let _ = tx.send(SynthMsg::Error(e.to_string()));
                                continue;
                            }
                        }
                    }
                    if let Some(ls) = live_stream.as_mut() {
                        let prev_txt = ls.st.text_ms;
                        if let Err(e) = ls.st.push_text(&delta) {
                            let _ = tx.send(SynthMsg::Error(e.to_string()));
                            live_stream = None;
                            continue;
                        }
                        let mut ptxt = prev_txt;
                        while let Some((ci, n25, ac, voc, is)) =
                            ls.st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                        {
                            let d_txt = ls.st.text_ms - ptxt;
                            ptxt = ls.st.text_ms;
                            let comp_ms = d_txt + ac + voc + is;
                            let aud_ms = pcm_tmp.len() as f64 / (f64::from(sr) / 1000.0);
                            ls.tot_c += comp_ms;
                            let headroom_ms = ls.tot_a - ls.tot_c;
                            ls.tot_a += aud_ms;
                            ls.s_ac += ac;
                            ls.s_voc += voc;
                            ls.s_is += is;
                            audio.push_pcm_gen(ls.gen, pcm_tmp.clone());
                            let _ = tx.send(SynthMsg::Chunk {
                                row: ChunkRow {
                                    idx: ci,
                                    frames_25: n25,
                                    audio_ms: aud_ms,
                                    compute_ms: comp_ms,
                                    headroom_ms,
                                    underrun: ci > 0 && headroom_ms < 0.0,
                                },
                                text_ms: ls.st.text_ms,
                                ac_ms: ls.s_ac,
                                voc_ms: ls.s_voc,
                                istft_ms: ls.s_is,
                                pcm: pcm_tmp.clone(),
                                is_live: true,
                            });
                        }
                    }
                }
                SynthCmd::Speak {
                    gen,
                    text,
                    speaker,
                    schedule,
                    dur_scale,
                } => {
                    live_stream = None;
                    if text.trim().is_empty() {
                        continue;
                    }
                    let _ = tx.send(SynthMsg::Started {
                        text: text.clone(),
                        speaker,
                    });
                    let t_wall = Instant::now();
                    let mut st = match engine.create_stream(speaker, schedule, dur_scale) {
                        Ok(mut s) => {
                            if max_lead_sil_ms > 0 {
                                s.set_max_lead_sil_ms(max_lead_sil_ms);
                            }
                            s
                        }
                        Err(e) => {
                            let _ = tx.send(SynthMsg::Error(e.to_string()));
                            continue;
                        }
                    };
                    let mut all_pcm = Vec::new();
                    let mut total_audio_ms = 0.0f64;
                    let mut total_compute_ms = 0.0f64;
                    let mut sum_ac = 0.0f64;
                    let mut sum_voc = 0.0f64;
                    let mut sum_is = 0.0f64;
                    let mut prev_txt = 0.0f64;
                    let mut ttfa_ms: Option<f64> = None;

                    let mut drain = |st: &mut xsr_engine::XsrStream| {
                        while let Some((ci, n25, ac, voc, is)) =
                            st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                        {
                            let d_txt = st.text_ms - prev_txt;
                            prev_txt = st.text_ms;
                            let comp_ms = d_txt + ac + voc + is;
                            let aud_ms = pcm_tmp.len() as f64 / (f64::from(sr) / 1000.0);
                            total_compute_ms += comp_ms;
                            if ttfa_ms.is_none() {
                                ttfa_ms = Some(t_wall.elapsed().as_secs_f64() * 1000.0);
                            }
                            let headroom_ms = total_audio_ms - total_compute_ms;
                            total_audio_ms += aud_ms;
                            sum_ac += ac;
                            sum_voc += voc;
                            sum_is += is;
                            all_pcm.extend_from_slice(&pcm_tmp);
                            // Push directly to AudioSink with generation barrier (0 UI-poll jitter!)
                            audio.push_pcm_gen(gen, pcm_tmp.clone());
                            let _ = tx.send(SynthMsg::Chunk {
                                row: ChunkRow {
                                    idx: ci,
                                    frames_25: n25,
                                    audio_ms: aud_ms,
                                    compute_ms: comp_ms,
                                    headroom_ms,
                                    underrun: ci > 0 && headroom_ms < 0.0,
                                },
                                text_ms: st.text_ms,
                                ac_ms: sum_ac,
                                voc_ms: sum_voc,
                                istft_ms: sum_is,
                                pcm: Vec::new(),
                                is_live: false,
                            });
                        }
                    };

                    for word in text.split_inclusive(char::is_whitespace) {
                        if let Err(e) = st.push_text(word) {
                            let _ = tx.send(SynthMsg::Error(e.to_string()));
                            break;
                        }
                        drain(&mut st);
                    }
                    if let Err(e) = st.finish_text() {
                        let _ = tx.send(SynthMsg::Error(e.to_string()));
                        continue;
                    }
                    drain(&mut st);

                    let rtf = if total_compute_ms > 0.0 {
                        total_audio_ms / total_compute_ms
                    } else {
                        0.0
                    };
                    let _ = tx.send(SynthMsg::Finished {
                        text,
                        speaker,
                        rtf,
                        ttfa_ms: ttfa_ms.unwrap_or(total_compute_ms),
                        audio_s: total_audio_ms / 1000.0,
                        total_ms: total_compute_ms,
                        text_ms: st.text_ms,
                        ac_ms: sum_ac,
                        voc_ms: sum_voc,
                        istft_ms: sum_is,
                        pcm_all: all_pcm,
                    });
                }
            }
        }
    });
}

pub fn run_tui(engine: Arc<XsrEngine>, cfg: TuiConfig) -> Result<(), String> {
    if cfg.smoke_render {
        return run_smoke_render(&engine, &cfg);
    }

    let audio = AudioSink::open(cfg.no_audio, engine.sample_rate());
    let mut app = AppState::new(&engine, &cfg);
    let (cmd_tx, cmd_rx) = mpsc::channel::<SynthCmd>();
    let (msg_tx, msg_rx) = mpsc::channel::<SynthMsg>();
    spawn_synth_worker(
        Arc::clone(&engine),
        audio.clone(),
        cfg.max_lead_sil_ms,
        cmd_rx,
        msg_tx,
    );

    enable_raw_mode().map_err(|e| format!("raw mode: {e}"))?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen).map_err(|e| format!("alt screen: {e}"))?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).map_err(|e| format!("terminal: {e}"))?;

    let loop_res = run_event_loop(&mut terminal, &engine, &audio, &mut app, &cmd_tx, &msg_rx);

    let _ = cmd_tx.send(SynthCmd::Shutdown);
    audio.shutdown();
    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
    loop_res
}

fn run_smoke_render(engine: &XsrEngine, cfg: &TuiConfig) -> Result<(), String> {
    use ratatui::backend::TestBackend;
    let mut app = AppState::new(engine, cfg);
    app.input = DEMO_PROMPTS[0].into();
    app.cursor = app.input.len();
    app.update_phonemes(engine);
    app.last_rtf = 74.9;
    app.last_ttfa_ms = 3.80;
    app.last_audio_s = 3.42;
    app.last_compute_ms = 45.6;
    app.last_text_ms = 2.1;
    app.last_ac_ms = 26.4;
    app.last_voc_ms = 14.8;
    app.last_istft_ms = 2.3;
    app.rtf_spark = vec![68, 72, 75, 74, 78];
    let audio_tel = AudioTelemetry {
        rms_dbfs: -14.2,
        peak_dbfs: -3.1,
        playing: true,
        played_s: 1.25,
        backend: "SmokeBackend".into(),
        waveform: (0..audio_out::WAVEFORM_BINS)
            .map(|i| ((i as f32 * 0.25).sin().abs() * 0.85).min(1.0))
            .collect(),
    };
    let backend = TestBackend::new(120, 34);
    let mut term = Terminal::new(backend).map_err(|e| e.to_string())?;
    for &t in &ThemeKind::ALL {
        app.theme = t;
        term.draw(|f| draw_ui(f, &app, &audio_tel))
            .map_err(|e| e.to_string())?;
    }
    println!(
        "OK: xsr tui smoke-render passed across all 5 themes ({}x{})",
        120, 34
    );
    Ok(())
}

fn run_event_loop<B: Backend>(
    terminal: &mut Terminal<B>,
    engine: &XsrEngine,
    audio: &AudioSink,
    app: &mut AppState,
    cmd_tx: &mpsc::Sender<SynthCmd>,
    msg_rx: &mpsc::Receiver<SynthMsg>,
) -> Result<(), String> {
    loop {
        // 1. Drain worker messages
        while let Ok(msg) = msg_rx.try_recv() {
            match msg {
                SynthMsg::Started { text, speaker } => {
                    app.synthesizing = true;
                    app.chunks.clear();
                    app.underruns = 0;
                    audio.reset_played_counter();
                    app.status_note = format!(
                        "Streaming {}: \"{}\"",
                        app.voice_label(speaker),
                        truncate(&text, 44)
                    );
                }
                SynthMsg::Chunk {
                    row,
                    text_ms,
                    ac_ms,
                    voc_ms,
                    istft_ms,
                    pcm,
                    is_live,
                } => {
                    if row.underrun {
                        app.underruns += 1;
                    }
                    app.last_text_ms = text_ms;
                    app.last_ac_ms = ac_ms;
                    app.last_voc_ms = voc_ms;
                    app.last_istft_ms = istft_ms;
                    if is_live {
                        if row.idx == 0 {
                            app.last_pcm.clear();
                        }
                        app.last_pcm.extend_from_slice(&pcm);
                        app.last_audio_s = app.last_pcm.len() as f64 / f64::from(app.sample_rate);
                    }
                    if app.chunks.len() >= 10 {
                        app.chunks.pop_front();
                    }
                    app.chunks.push_back(row);
                    // Audio is already pushed directly by the synth worker with generation barrier!
                }
                SynthMsg::LiveFinished {
                    speaker,
                    audio_s,
                    total_ms,
                } => {
                    app.synthesizing = false;
                    app.last_speaker = speaker;
                    app.last_audio_s = audio_s;
                    app.last_compute_ms = total_ms;
                    if app.auto_save && !app.last_pcm.is_empty() {
                        match export_last_wav(app) {
                            Ok(path) => {
                                app.status_note = format!(
                                    "Live done ({:.2}s) | Auto-saved -> {} (+ xsr_latest.wav)",
                                    audio_s,
                                    path.display()
                                );
                            }
                            Err(e) => app.status_note = format!("Auto-save failed: {e}"),
                        }
                    } else if !app.last_pcm.is_empty() {
                        app.status_note = format!(
                            "Live done ({:.2}s) — press Ctrl+S (or F4) to save WAV",
                            audio_s
                        );
                    }
                }
                SynthMsg::Finished {
                    text,
                    speaker,
                    rtf,
                    ttfa_ms,
                    audio_s,
                    total_ms,
                    text_ms,
                    ac_ms,
                    voc_ms,
                    istft_ms,
                    pcm_all,
                } => {
                    app.synthesizing = false;
                    app.last_rtf = rtf;
                    app.last_ttfa_ms = ttfa_ms;
                    app.last_audio_s = audio_s;
                    app.last_compute_ms = total_ms;
                    app.last_text_ms = text_ms;
                    app.last_ac_ms = ac_ms;
                    app.last_voc_ms = voc_ms;
                    app.last_istft_ms = istft_ms;
                    app.last_pcm = pcm_all;
                    app.last_text = text.clone();
                    app.last_speaker = speaker;
                    if app.rtf_spark.len() >= 40 {
                        app.rtf_spark.remove(0);
                    }
                    app.rtf_spark.push(rtf.round().max(1.0) as u64);
                    if app.history.len() >= 24 {
                        app.history.pop_back();
                    }
                    app.history.push_front(UtteranceRecord {
                        text,
                        rtf,
                        ttfa_ms,
                        audio_s,
                        speaker,
                        saved_wav: None,
                    });
                    if app.auto_save {
                        match export_last_wav(app) {
                            Ok(path) => {
                                app.status_note = format!(
                                    "Done ({:.2}s, {:.1}x RT) | Auto-saved -> {} (+ xsr_latest.wav)",
                                    audio_s,
                                    rtf,
                                    path.display()
                                );
                            }
                            Err(e) => app.status_note = format!("Auto-save failed: {e}"),
                        }
                    } else {
                        app.status_note = format!(
                            "Done: {:.2}s in {:.1}ms ({:.1}x RT, TTFA {:.2}ms) — Ctrl+S to save WAV",
                            audio_s, total_ms, rtf, ttfa_ms
                        );
                    }
                }
                SynthMsg::Error(err) => {
                    app.synthesizing = false;
                    app.status_note = format!("Synthesis error: {err}");
                }
            }
        }

        // 2. Draw frame at ~60 FPS
        let audio_tel = audio.telemetry();
        terminal
            .draw(|f| draw_ui(f, app, &audio_tel))
            .map_err(|e| format!("draw: {e}"))?;

        // 3. Handle keyboard input
        if event::poll(Duration::from_millis(16)).map_err(|e| format!("poll: {e}"))? {
            if let Event::Key(key) = event::read().map_err(|e| format!("read: {e}"))? {
                if handle_key(key, engine, audio, app, cmd_tx) {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Export `app.last_pcm` to a numbered `.wav` file, update the stable `xsr_latest.wav` pointer,
/// and write AI-readable JSON metadata sidecars (`<stem>.json` + `xsr_latest.json`).
fn export_last_wav(app: &mut AppState) -> Result<PathBuf, String> {
    if app.last_pcm.is_empty() {
        return Err("No audio synthesized yet to save.".into());
    }
    std::fs::create_dir_all(&app.out_dir)
        .map_err(|e| format!("create export dir '{}': {e}", app.out_dir.display()))?;
    app.save_counter += 1;
    let stem = format!(
        "xsr_tui_{:03}_spk{}_{:.2}x",
        app.save_counter, app.last_speaker, app.speed
    );
    let out_path = app.out_dir.join(format!("{stem}.wav"));
    let latest_wav = app.out_dir.join("xsr_latest.wav");
    write_wav_pcm16(&out_path, app.sample_rate, &app.last_pcm).map_err(|e| e.to_string())?;
    write_wav_pcm16(&latest_wav, app.sample_rate, &app.last_pcm).map_err(|e| e.to_string())?;

    let audio_s = app.last_pcm.len() as f64 / f64::from(app.sample_rate);
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let meta_json = format!(
        "{{\n  \"wav_path\": \"{}\",\n  \"latest_wav\": \"{}\",\n  \"text\": \"{}\",\n  \"speaker\": {},\n  \"speed\": {:.2},\n  \"schedule\": \"{}\",\n  \"sample_rate_hz\": {},\n  \"samples\": {},\n  \"audio_s\": {:.4},\n  \"rtf\": {:.2},\n  \"ttfa_ms\": {:.2},\n  \"timestamp_unix\": {}\n}}\n",
        json_escape(&out_path.display().to_string()),
        json_escape(&latest_wav.display().to_string()),
        json_escape(&app.last_text),
        app.last_speaker,
        app.speed,
        json_escape(SCHEDULES[app.sched_idx].0),
        app.sample_rate,
        app.last_pcm.len(),
        audio_s,
        app.last_rtf,
        app.last_ttfa_ms,
        ts_unix,
    );
    let _ = std::fs::write(app.out_dir.join(format!("{stem}.json")), &meta_json);
    let _ = std::fs::write(app.out_dir.join("xsr_latest.json"), &meta_json);

    app.last_saved_wav = Some(out_path.clone());
    if let Some(first) = app.history.front_mut() {
        if first.saved_wav.is_none() {
            first.saved_wav = Some(out_path.clone());
        }
    }
    Ok(out_path)
}

fn trigger_speak(
    app: &mut AppState,
    audio: &AudioSink,
    cmd_tx: &mpsc::Sender<SynthCmd>,
    text: String,
) {
    if text.trim().is_empty() {
        return;
    }
    let gen = audio.stop();
    let _ = cmd_tx.send(SynthCmd::Speak {
        gen,
        text,
        speaker: app.speaker,
        schedule: app.current_schedule(),
        dur_scale: app.current_dur_scale(),
    });
}

fn handle_key(
    key: KeyEvent,
    engine: &XsrEngine,
    audio: &AudioSink,
    app: &mut AppState,
    cmd_tx: &mpsc::Sender<SynthCmd>,
) -> bool {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    match key.code {
        KeyCode::Char('q') | KeyCode::Char('c') if ctrl => return true,
        KeyCode::Char('l') if ctrl => {
            app.live_type = !app.live_type;
            app.live_sent_len = app.input.len();
            if !app.live_type {
                let _ = cmd_tx.send(SynthCmd::LiveFinish);
            }
            app.status_note = if app.live_type {
                "Live-Type Mode ON: streams incrementally word-by-word via XsrStream::push_text!"
                    .into()
            } else {
                "Live-Type Mode OFF: press Enter to synthesize full line.".into()
            };
        }
        KeyCode::Char('u') if ctrl => {
            app.input.clear();
            app.cursor = 0;
            app.live_sent_len = 0;
            app.update_phonemes(engine);
        }
        KeyCode::Esc => {
            audio.stop();
            app.status_note = "Playback stopped.".into();
        }
        KeyCode::F(2) => {
            app.theme = app.theme.next();
            app.status_note = format!("Theme -> {}", app.theme.label());
        }
        KeyCode::F(3) => {
            app.sched_idx = (app.sched_idx + 1) % SCHEDULES.len();
            app.status_note = format!("Chunk schedule -> {}", SCHEDULES[app.sched_idx].0);
        }
        KeyCode::Char('s') if ctrl => match export_last_wav(app) {
            Ok(path) => {
                app.status_note = format!("Saved WAV -> {} (+ xsr_latest.wav)", path.display());
            }
            Err(e) => app.status_note = e,
        },
        KeyCode::Char('e') if ctrl => {
            app.auto_save = !app.auto_save;
            app.status_note = if app.auto_save {
                format!(
                    "Auto-Export WAV ON -> {} (writes xsr_latest.wav after each utterance)",
                    app.out_dir.display()
                )
            } else {
                "Auto-Export WAV OFF (press Ctrl+S or F4 to save manually)".into()
            };
        }
        KeyCode::F(4) => match export_last_wav(app) {
            Ok(path) => {
                app.status_note = format!("Saved WAV -> {} (+ xsr_latest.wav)", path.display());
            }
            Err(e) => app.status_note = e,
        },
        KeyCode::F(9) => app.adjust_speed(-0.05),
        KeyCode::F(10) => app.adjust_speed(0.05),
        KeyCode::Char('[') if ctrl => app.adjust_speed(-0.05),
        KeyCode::Char(']') if ctrl => app.adjust_speed(0.05),
        KeyCode::Left if alt => app.adjust_speed(-0.05),
        KeyCode::Right if alt => app.adjust_speed(0.05),
        KeyCode::Char('0') if ctrl => {
            app.speed = 1.0;
            app.status_note = "Speed -> 1.00× (reset)".into();
        }
        KeyCode::F(n @ 5..=8) => {
            let demo = DEMO_PROMPTS[(n - 5) as usize].to_string();
            app.input = demo.clone();
            app.cursor = app.input.len();
            app.live_sent_len = app.input.len();
            app.update_phonemes(engine);
            trigger_speak(app, audio, cmd_tx, demo);
        }
        KeyCode::Tab => {
            app.cycle_voice(1);
        }
        KeyCode::BackTab => {
            app.cycle_voice(-1);
        }
        KeyCode::Enter => {
            let text = app.input.trim().to_string();
            if !text.is_empty() {
                trigger_speak(app, audio, cmd_tx, text);
                app.input.clear();
                app.cursor = 0;
                app.live_sent_len = 0;
                app.hist_browse = None;
                app.update_phonemes(engine);
            }
        }
        KeyCode::Up if !app.history.is_empty() => {
            let next = match app.hist_browse {
                None => 0,
                Some(i) => (i + 1).min(app.history.len() - 1),
            };
            app.hist_browse = Some(next);
            app.input = app.history[next].text.clone();
            app.cursor = app.input.len();
            app.update_phonemes(engine);
        }
        KeyCode::Down => {
            if let Some(i) = app.hist_browse {
                if i == 0 {
                    app.hist_browse = None;
                    app.input.clear();
                } else {
                    app.hist_browse = Some(i - 1);
                    app.input = app.history[i - 1].text.clone();
                }
                app.cursor = app.input.len();
                app.update_phonemes(engine);
            }
        }
        KeyCode::Left if app.cursor > 0 => {
            app.cursor = prev_char_boundary(&app.input, app.cursor);
        }
        KeyCode::Right if app.cursor < app.input.len() => {
            app.cursor = next_char_boundary(&app.input, app.cursor);
        }
        KeyCode::Home => app.cursor = 0,
        KeyCode::End => app.cursor = app.input.len(),
        KeyCode::Backspace if app.cursor > 0 => {
            let prev = prev_char_boundary(&app.input, app.cursor);
            app.input.replace_range(prev..app.cursor, "");
            app.cursor = prev;
            if app.live_sent_len > app.input.len() || !app.input.is_char_boundary(app.live_sent_len)
            {
                app.live_sent_len = prev_char_boundary(&app.input, app.input.len());
            }
            app.update_phonemes(engine);
        }
        KeyCode::Char(c) if !ctrl && !alt => {
            app.input.insert(app.cursor, c);
            app.cursor += c.len_utf8();
            app.update_phonemes(engine);
            if app.live_type && c.is_whitespace() {
                let start = if app.live_sent_len <= app.input.len()
                    && app.input.is_char_boundary(app.live_sent_len)
                {
                    app.live_sent_len
                } else {
                    0
                };
                let delta = app.input[start..].to_string();
                if !delta.trim().is_empty() {
                    app.live_sent_len = app.input.len();
                    app.last_text = app.input.trim().to_string();
                    app.last_speaker = app.speaker;
                    let _ = cmd_tx.send(SynthCmd::LiveDelta {
                        gen: audio.current_gen(),
                        delta,
                        speaker: app.speaker,
                        schedule: app.current_schedule(),
                        dur_scale: app.current_dur_scale(),
                    });
                }
            }
        }
        _ => {}
    }
    false
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.saturating_sub(1);
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = (idx + 1).min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

fn draw_ui(f: &mut Frame, app: &AppState, audio: &AudioTelemetry) {
    let p = app.theme.palette();
    let area = f.area();
    f.render_widget(Block::default().style(Style::default().bg(p.bg)), area);

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Header bar
            Constraint::Length(5), // Live Waveform + VU Meter
            Constraint::Min(12),   // Main Split (Composer/History | Telemetry Dashboard)
            Constraint::Length(2), // Status + Keybinds Footer
        ])
        .split(area);

    draw_header(f, root[0], app, audio, &p);
    draw_waveform_panel(f, root[1], audio, &p, app.sample_rate);

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(root[2]);

    draw_left_column(f, cols[0], app, &p);
    draw_right_telemetry(f, cols[1], app, &p);
    draw_footer(f, root[3], app, &p);
}

fn draw_header(f: &mut Frame, area: Rect, app: &AppState, audio: &AudioTelemetry, p: &Palette) {
    let (status_txt, status_col) = if app.synthesizing {
        (" ▶ STREAMING ", p.warn)
    } else if audio.playing {
        (" ♫ PLAYING ", p.ok)
    } else {
        (" ● READY ", p.accent)
    };
    let line = Line::from(vec![
        Span::styled(
            " ⚡ XSR ",
            Style::default()
                .fg(p.bg)
                .bg(p.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            format!(
                "{} ({:.1} MB {})",
                app.model_name, app.bundle_mb, app.prec_label
            ),
            Style::default().fg(p.fg).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  │  ", Style::default().fg(p.border)),
        Span::styled(
            format!("ISA: {}", app.isa_label),
            Style::default().fg(p.accent2).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  │  ", Style::default().fg(p.border)),
        Span::styled(
            format!("Audio: {}", audio.backend),
            Style::default().fg(p.muted),
        ),
        Span::styled("  │  ", Style::default().fg(p.border)),
        Span::styled(
            status_txt,
            Style::default()
                .fg(p.bg)
                .bg(status_col)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(if app.auto_save { " " } else { "" }),
        Span::styled(
            if app.auto_save { " AUTO-WAV " } else { "" },
            Style::default()
                .fg(p.bg)
                .bg(p.ok)
                .add_modifier(Modifier::BOLD),
        ),
    ]);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(Paragraph::new(line).block(block), area);
}

fn draw_waveform_panel(
    f: &mut Frame,
    area: Rect,
    audio: &AudioTelemetry,
    p: &Palette,
    sample_rate: u32,
) {
    let blocks = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let inner_w = area.width.saturating_sub(4) as usize;
    let wave_w = inner_w
        .saturating_sub(34)
        .clamp(16, audio_out::WAVEFORM_BINS);
    let skip = audio.waveform.len().saturating_sub(wave_w);

    let mut wave_spans: Vec<Span> = Vec::with_capacity(wave_w + 8);
    wave_spans.push(Span::raw(" "));
    for &amp in audio.waveform.iter().skip(skip) {
        let lvl = ((amp * 7.5).round() as usize).min(7);
        let col = if amp > 0.72 {
            p.wave_hi
        } else if amp > 0.30 {
            p.wave_mid
        } else {
            p.wave_lo
        };
        wave_spans.push(Span::styled(
            blocks[lvl].to_string(),
            Style::default().fg(col),
        ));
    }

    // VU meter bar (-60 dBFS .. 0 dBFS)
    let norm = ((audio.rms_dbfs + 60.0) / 60.0).clamp(0.0, 1.0);
    let vu_cells = 18usize;
    let filled = (norm * vu_cells as f32).round() as usize;
    wave_spans.push(Span::styled("   VU [", Style::default().fg(p.muted)));
    for i in 0..vu_cells {
        if i < filled {
            let col = if i > 14 {
                p.err
            } else if i > 10 {
                p.warn
            } else {
                p.ok
            };
            wave_spans.push(Span::styled("█", Style::default().fg(col)));
        } else {
            wave_spans.push(Span::styled("░", Style::default().fg(p.border)));
        }
    }
    wave_spans.push(Span::styled(
        format!("] {:5.1} dB", audio.rms_dbfs),
        Style::default().fg(p.fg),
    ));

    let sub = Line::from(vec![
        Span::styled(" Peak: ", Style::default().fg(p.muted)),
        Span::styled(
            format!("{:5.1} dBFS", audio.peak_dbfs),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled("   │   Played: ", Style::default().fg(p.muted)),
        Span::styled(
            format!("{:.2}s @ {} kHz PCM16", audio.played_s, sample_rate / 1000),
            Style::default().fg(p.fg),
        ),
    ]);

    let block = Block::default()
        .title(Span::styled(
            " LIVE WAVEFORM & OUTPUT MONITOR ",
            p.title_style(),
        ))
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(
        Paragraph::new(vec![Line::from(wave_spans), sub]).block(block),
        area,
    );
}

fn draw_left_column(f: &mut Frame, area: Rect, app: &AppState, p: &Palette) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5), // Text Composer
            Constraint::Length(4), // Live Phonemes
            Constraint::Min(5),    // Utterance History
        ])
        .split(area);

    // 1. Composer
    let mode_tag = if app.live_type {
        " LIVE-TYPE ON "
    } else {
        " ENTER TO SPEAK "
    };
    let before = &app.input[..app.cursor];
    let after = &app.input[app.cursor..];
    let composer_line = Line::from(vec![
        Span::styled(
            " > ",
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(before, Style::default().fg(p.fg)),
        Span::styled("█", Style::default().fg(p.accent)),
        Span::styled(after, Style::default().fg(p.fg)),
    ]);
    let comp_block = Block::default()
        .title(Span::styled(
            format!(" TEXT COMPOSER  [{mode_tag}] "),
            p.title_style(),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.accent))
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(
        Paragraph::new(composer_line)
            .wrap(Wrap { trim: false })
            .block(comp_block),
        rows[0],
    );

    // 2. Live ARPAbet Phoneme Preview
    let ph_text = if app.phoneme_preview.is_empty() {
        Span::styled(
            " (ARPAbet MFA phones appear live as you type...)",
            Style::default().fg(p.muted),
        )
    } else {
        Span::styled(
            format!(" {}", app.phoneme_preview),
            Style::default().fg(p.accent2),
        )
    };
    let ph_block = Block::default()
        .title(Span::styled(" LIVE PHONEMES (xsr-text) ", p.title_style()))
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(
        Paragraph::new(Line::from(ph_text))
            .wrap(Wrap { trim: false })
            .block(ph_block),
        rows[1],
    );

    // 3. History
    let mut hlines: Vec<Line> = Vec::new();
    if app.history.is_empty() {
        hlines.push(Line::from(Span::styled(
            " No utterances yet. Type above or press F5-F8 for instant demos!",
            Style::default().fg(p.muted),
        )));
    } else {
        for (i, rec) in app.history.iter().take(12).enumerate() {
            hlines.push(Line::from(vec![
                Span::styled(format!(" {:2}. ", i + 1), Style::default().fg(p.muted)),
                Span::styled(
                    format!("[{:5.1}x ", rec.rtf),
                    Style::default()
                        .fg(p.rtf_color(rec.rtf))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{:4.1}ms {:.1}s ", rec.ttfa_ms, rec.audio_s),
                    Style::default().fg(p.ttfa_color(rec.ttfa_ms)),
                ),
                Span::styled(
                    format!("{}] ", app.voice_label(rec.speaker)),
                    Style::default().fg(p.accent2),
                ),
                Span::styled(
                    if rec.saved_wav.is_some() {
                        "[WAV] "
                    } else {
                        ""
                    },
                    Style::default().fg(p.ok).add_modifier(Modifier::BOLD),
                ),
                Span::styled(truncate(&rec.text, 40), Style::default().fg(p.fg)),
            ]));
        }
    }
    let hist_block = Block::default()
        .title(Span::styled(
            " RECENT UTTERANCES (↑/↓ Recall) ",
            p.title_style(),
        ))
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(Paragraph::new(hlines).block(hist_block), rows[2]);
}

fn draw_right_telemetry(f: &mut Frame, area: Rect, app: &AppState, p: &Palette) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(10), // Speed / TTFA / Settings / Stage bar / WAV export
            Constraint::Length(4),  // RTF Sparkline
            Constraint::Min(5),     // Chunk Telemetry Table
        ])
        .split(area);

    // 1. Key Metrics & Pipeline Breakdown
    let tot = app.last_compute_ms.max(0.001);
    let stage_w = 24usize;
    let w_ac = ((app.last_ac_ms / tot) * stage_w as f64).round() as usize;
    let w_voc = ((app.last_voc_ms / tot) * stage_w as f64).round() as usize;
    let w_txt = ((app.last_text_ms / tot) * stage_w as f64).round() as usize;
    let w_is = stage_w.saturating_sub(w_ac + w_voc + w_txt);

    let kpis = vec![
        Line::from(vec![
            Span::styled(" Speed    : ", Style::default().fg(p.muted)),
            Span::styled(
                format!("{:6.1}× RT", app.last_rtf),
                Style::default()
                    .fg(p.rtf_color(app.last_rtf))
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "   ({:.2}s / {:.1}ms)",
                    app.last_audio_s, app.last_compute_ms
                ),
                Style::default().fg(p.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled(" TTFA     : ", Style::default().fg(p.muted)),
            Span::styled(
                format!("{:6.2} ms", app.last_ttfa_ms),
                Style::default()
                    .fg(p.ttfa_color(app.last_ttfa_ms))
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("   Underruns: ", Style::default().fg(p.muted)),
            Span::styled(
                format!("{}", app.underruns),
                Style::default()
                    .fg(if app.underruns == 0 { p.ok } else { p.err })
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled(" Stages   : ", Style::default().fg(p.muted)),
            Span::styled("█".repeat(w_txt.max(1)), Style::default().fg(p.accent2)),
            Span::styled("█".repeat(w_ac.max(1)), Style::default().fg(p.accent)),
            Span::styled("█".repeat(w_voc.max(1)), Style::default().fg(p.ok)),
            Span::styled("█".repeat(w_is), Style::default().fg(p.warn)),
        ]),
        Line::from(vec![
            Span::styled("  ms      : ", Style::default().fg(p.muted)),
            Span::styled(
                format!("Txt {:.1} ", app.last_text_ms),
                Style::default().fg(p.accent2),
            ),
            Span::styled(
                format!("Ac {:.1} ", app.last_ac_ms),
                Style::default().fg(p.accent),
            ),
            Span::styled(
                format!("Voc {:.1} ", app.last_voc_ms),
                Style::default().fg(p.ok),
            ),
            Span::styled(
                format!("iS {:.1}", app.last_istft_ms),
                Style::default().fg(p.warn),
            ),
        ]),
        Line::from(vec![
            Span::styled(" Voice    : ", Style::default().fg(p.muted)),
            Span::styled(
                app.voice_label(app.speaker),
                Style::default().fg(p.fg).add_modifier(Modifier::BOLD),
            ),
            Span::styled("   Schedule: ", Style::default().fg(p.muted)),
            Span::styled(SCHEDULES[app.sched_idx].0, Style::default().fg(p.accent)),
        ]),
        Line::from(vec![
            Span::styled(" Theme    : ", Style::default().fg(p.muted)),
            Span::styled(app.theme.label(), Style::default().fg(p.accent2)),
            Span::styled("   Speed: ", Style::default().fg(p.muted)),
            Span::styled(
                format!("{:.2}×", app.speed),
                Style::default().fg(if (app.speed - 1.0).abs() > 1e-3 {
                    p.accent
                } else {
                    p.fg
                }),
            ),
        ]),
        Line::from(vec![
            Span::styled(" WAV Out  : ", Style::default().fg(p.muted)),
            Span::styled(
                if app.auto_save { "AUTO ON" } else { "Manual" },
                Style::default()
                    .fg(if app.auto_save { p.ok } else { p.muted })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                match &app.last_saved_wav {
                    Some(wp) => format!(
                        "  ({})",
                        wp.file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("saved.wav")
                    ),
                    None => format!(
                        "  ({})",
                        app.out_dir
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("exports")
                    ),
                },
                Style::default().fg(p.fg),
            ),
        ]),
    ];
    let kpi_block = Block::default()
        .title(Span::styled(" PERFORMANCE DASHBOARD ", p.title_style()))
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(Paragraph::new(kpis).block(kpi_block), rows[0]);

    // 2. RTF Sparkline
    let spark_block = Block::default()
        .title(Span::styled(" SPEED HISTORY (× RT) ", p.title_style()))
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    let spark = Sparkline::default()
        .block(spark_block)
        .data(&app.rtf_spark)
        .style(Style::default().fg(p.ok));
    f.render_widget(spark, rows[1]);

    // 3. Chunk Stream Table
    let mut clines = vec![Line::from(Span::styled(
        "  #  f25   aud_ms  cpu_ms   headroom",
        Style::default().fg(p.muted).add_modifier(Modifier::BOLD),
    ))];
    for c in app.chunks.iter().rev().take(6) {
        let h_col = if c.underrun { p.err } else { p.ok };
        clines.push(Line::from(vec![
            Span::styled(
                format!(
                    " {:2}  {:3}  {:6.1}  {:6.2}  ",
                    c.idx, c.frames_25, c.audio_ms, c.compute_ms
                ),
                Style::default().fg(p.fg),
            ),
            Span::styled(
                format!("{:+8.1}ms", c.headroom_ms),
                Style::default().fg(h_col),
            ),
        ]));
    }
    let ch_block = Block::default()
        .title(Span::styled(" STREAMING CHUNK TELEMETRY ", p.title_style()))
        .borders(Borders::ALL)
        .border_style(p.border_style())
        .style(Style::default().bg(p.panel_bg));
    f.render_widget(Paragraph::new(clines).block(ch_block), rows[2]);
}

fn draw_footer(f: &mut Frame, area: Rect, app: &AppState, p: &Palette) {
    let status = Line::from(vec![
        Span::styled(
            " Status: ",
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(&app.status_note, Style::default().fg(p.fg)),
    ]);
    let pill = |k: &str, v: &str| -> Vec<Span> {
        vec![
            Span::styled(
                format!(" {k} "),
                Style::default()
                    .fg(p.bg)
                    .bg(p.accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" {v}  "), Style::default().fg(p.muted)),
        ]
    };
    let mut keys: Vec<Span> = vec![Span::raw(" ")];
    keys.extend(pill("Enter", "Speak"));
    keys.extend(pill("Esc", "Stop"));
    keys.extend(pill("Tab", "Voice"));
    keys.extend(pill("^[/]", "Speed"));
    keys.extend(pill("F2", "Theme"));
    keys.extend(pill("F3", "Sched"));
    keys.extend(pill("^S", "Save WAV"));
    keys.extend(pill("^E", "Auto-WAV"));
    keys.extend(pill("F5-F8", "Demos"));
    keys.extend(pill("^L", "Live"));
    keys.extend(pill("^Q", "Quit"));
    f.render_widget(
        Paragraph::new(vec![status, Line::from(keys)]).style(Style::default().bg(p.bg)),
        area,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    #[test]
    fn render_all_five_themes_no_panic() {
        let mut app = AppState {
            model_name: "xsr-s-mr-int8".into(),
            bundle_mb: 47.0,
            isa_label: "NEON".into(),
            prec_label: "INT8".into(),
            num_speakers: 1172,
            sample_rate: 24_000,
            voice_catalog: None,
            speaker: 0,
            sched_idx: 0,
            speed: 1.0,
            theme: ThemeKind::Obsidian,
            live_type: false,
            input: "Hello world from XSR!".into(),
            cursor: 21,
            live_sent_len: 0,
            phoneme_preview: "HH AH0 L OW1 W ER1 L D".into(),
            history: VecDeque::from([UtteranceRecord {
                text: "Hello world!".into(),
                rtf: 74.9,
                ttfa_ms: 3.8,
                audio_s: 1.25,
                speaker: 0,
                saved_wav: Some(PathBuf::from("/tmp/xsr_tui_001_spk0_1.00x.wav")),
            }]),
            hist_browse: None,
            synthesizing: false,
            status_note: "Ready".into(),
            last_rtf: 74.9,
            last_ttfa_ms: 3.8,
            last_audio_s: 1.25,
            last_compute_ms: 16.7,
            last_text_ms: 1.2,
            last_ac_ms: 9.8,
            last_voc_ms: 4.9,
            last_istft_ms: 0.8,
            underruns: 0,
            rtf_spark: vec![65, 70, 74, 75],
            chunks: VecDeque::from([ChunkRow {
                idx: 0,
                frames_25: 4,
                audio_ms: 160.0,
                compute_ms: 3.8,
                headroom_ms: -3.8,
                underrun: false,
            }]),
            last_pcm: Vec::new(),
            last_text: "Hello world!".into(),
            last_speaker: 0,
            out_dir: std::env::temp_dir().join("xsr_test_exports"),
            auto_save: true,
            last_saved_wav: Some(PathBuf::from("/tmp/xsr_tui_001_spk0_1.00x.wav")),
            save_counter: 1,
        };
        let audio = AudioTelemetry {
            rms_dbfs: -12.0,
            peak_dbfs: -2.5,
            playing: true,
            played_s: 0.64,
            backend: "CoreAudio (48000Hz)".into(),
            waveform: vec![0.4; audio_out::WAVEFORM_BINS],
        };
        for (w, h) in [(80u16, 24u16), (140, 42)] {
            let mut term = Terminal::new(TestBackend::new(w, h)).expect("test backend");
            for &t in &ThemeKind::ALL {
                app.theme = t;
                term.draw(|f| draw_ui(f, &app, &audio)).expect("draw frame");
            }
        }
    }

    #[test]
    fn export_last_wav_writes_numbered_latest_and_json_sidecar() {
        let dir =
            std::env::temp_dir().join(format!("xsr_tui_wav_export_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = AppState {
            model_name: "xsr-s-mr".into(),
            bundle_mb: 52.5,
            isa_label: "NEON".into(),
            prec_label: "INT8".into(),
            num_speakers: 2338,
            sample_rate: 24_000,
            voice_catalog: None,
            speaker: 0,
            sched_idx: 0,
            speed: 1.25,
            theme: ThemeKind::Obsidian,
            live_type: false,
            input: String::new(),
            cursor: 0,
            live_sent_len: 0,
            phoneme_preview: String::new(),
            history: VecDeque::from([UtteranceRecord {
                text: "Testing WAV export for AI listening.".into(),
                rtf: 77.0,
                ttfa_ms: 3.4,
                audio_s: 0.2,
                speaker: 7,
                saved_wav: None,
            }]),
            hist_browse: None,
            synthesizing: false,
            status_note: String::new(),
            last_rtf: 77.0,
            last_ttfa_ms: 3.4,
            last_audio_s: 0.2,
            last_compute_ms: 2.6,
            last_text_ms: 0.2,
            last_ac_ms: 1.4,
            last_voc_ms: 0.8,
            last_istft_ms: 0.2,
            underruns: 0,
            rtf_spark: vec![77],
            chunks: VecDeque::new(),
            last_pcm: vec![0, 1200, -1200, 3400, -3400, 0],
            last_text: "Testing WAV export for AI listening.".into(),
            last_speaker: 7,
            out_dir: dir.clone(),
            auto_save: false,
            last_saved_wav: None,
            save_counter: 0,
        };

        let saved = export_last_wav(&mut app).expect("export wav");
        assert!(saved.is_file(), "numbered wav missing");
        let latest_wav = dir.join("xsr_latest.wav");
        let latest_json = dir.join("xsr_latest.json");
        assert!(latest_wav.is_file(), "xsr_latest.wav missing");
        assert!(latest_json.is_file(), "xsr_latest.json missing");

        let b1 = std::fs::read(&saved).expect("read numbered wav");
        let b2 = std::fs::read(&latest_wav).expect("read latest wav");
        assert_eq!(&b1[..4], b"RIFF");
        assert_eq!(&b1[8..12], b"WAVE");
        assert_eq!(
            u32::from_le_bytes(b1[24..28].try_into().expect("4-byte slice")),
            24_000
        );
        assert_eq!(
            b1, b2,
            "xsr_latest.wav must match numbered wav byte-for-byte"
        );

        let meta = std::fs::read_to_string(&latest_json).expect("read latest json");
        assert!(meta.contains("Testing WAV export for AI listening."));
        assert!(meta.contains("\"speaker\": 7"));
        assert!(meta.contains("\"sample_rate_hz\": 24000"));
        assert!(meta.contains("\"speed\": 1.25"));
        assert_eq!(app.history[0].saved_wav.as_ref(), Some(&saved));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
