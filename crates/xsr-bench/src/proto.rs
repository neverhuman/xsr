//! The adapter protocol (`xsr.bench_adapter/v1`).
//!
//! One persistent child process per engine, so model load is outside every warm timing.
//!
//! * harness → child, JSON lines on **stdin**: `hello`, `load`, `synth`, `shutdown`.
//! * child → harness, JSON lines on **stdout**: `imports_done`, `ready`, `chunk`, `done`, `error`.
//! * child → harness, raw mono PCM16LE on **fd 3**, in the order of the `chunk` events.
//!
//! The harness stamps every arrival itself on `CLOCK_MONOTONIC`; a child's own `t_ns` values are
//! kept only as diagnostics.  An adapter contains no timing logic, metrics, resampling or file
//! output — it loads a model and turns text into PCM.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const PROTOCOL: &str = "xsr.bench_adapter/v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    Hello {
        protocol: String,
    },
    Load {
        #[serde(default)]
        params: Value,
    },
    Synth {
        id: String,
        text: String,
        #[serde(default)]
        seed: u32,
    },
    Shutdown,
}

impl Request {
    /// One JSON line, newline-terminated.
    pub fn to_line(&self) -> String {
        let mut s = serde_json::to_string(self).unwrap_or_else(|_| "{}".into());
        s.push('\n');
        s
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "ev", rename_all = "snake_case")]
pub enum Event {
    /// Interpreter and libraries are loaded; model load has not started.
    ImportsDone {
        #[serde(default)]
        t_ns: Option<u64>,
    },
    /// Model is loaded and the adapter accepts `synth`.
    Ready {
        sample_rate: u32,
        streaming: bool,
        /// `frame_chunk`, `sentence` or `utterance`.
        #[serde(default)]
        first_chunk_granularity: Option<String>,
        /// Hash over model files, package versions and synthesis parameters; must equal the
        /// quality receipt's.
        #[serde(default)]
        config_sha256: Option<String>,
        #[serde(default)]
        model_files: Vec<String>,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    /// `n_samples` PCM16 samples have just been written to fd 3.
    Chunk {
        id: String,
        seq: u32,
        n_samples: u64,
        #[serde(default)]
        t_ns: Option<u64>,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    Done {
        id: String,
        n_samples_total: u64,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    Error {
        #[serde(default)]
        id: Option<String>,
        message: String,
    },
}

impl Event {
    pub fn parse(line: &str) -> Result<Self, String> {
        serde_json::from_str(line.trim()).map_err(|e| format!("bad adapter event: {e}: {line}"))
    }

    pub fn to_line(&self) -> String {
        let mut s = serde_json::to_string(self).unwrap_or_else(|_| "{}".into());
        s.push('\n');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_round_trip() {
        let r = Request::Synth {
            id: "S01#3".into(),
            text: "Got it, one second.".into(),
            seed: 1234,
        };
        let line = r.to_line();
        assert!(line.ends_with('\n'));
        assert!(line.contains("\"op\":\"synth\""));
        let back: Request = serde_json::from_str(line.trim()).expect("parse");
        assert_eq!(back, r);
        let shut: Request = serde_json::from_str("{\"op\":\"shutdown\"}").expect("parse");
        assert_eq!(shut, Request::Shutdown);
    }

    #[test]
    fn ready_keeps_unknown_fields_as_extra() {
        let e = Event::parse(
            r#"{"ev":"ready","sample_rate":48000,"streaming":true,"first_chunk_granularity":"frame_chunk","engine":"xsr","isa":"avx2"}"#,
        )
        .expect("parse");
        match e {
            Event::Ready {
                sample_rate,
                streaming,
                first_chunk_granularity,
                config_sha256,
                extra,
                ..
            } => {
                assert_eq!(sample_rate, 48_000);
                assert!(streaming);
                assert_eq!(first_chunk_granularity.as_deref(), Some("frame_chunk"));
                assert_eq!(config_sha256, None);
                assert_eq!(extra.get("isa").and_then(Value::as_str), Some("avx2"));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn chunk_done_error() {
        let c = Event::parse(
            r#"{"ev":"chunk","id":"a","seq":2,"n_samples":7680,"t_ns":99,"acoustic_ms":1.5}"#,
        )
        .expect("parse");
        assert!(matches!(
            c,
            Event::Chunk {
                seq: 2,
                n_samples: 7680,
                t_ns: Some(99),
                ..
            }
        ));
        let d = Event::parse(r#"{"ev":"done","id":"a","n_samples_total":15360}"#).expect("parse");
        assert!(matches!(
            d,
            Event::Done {
                n_samples_total: 15360,
                ..
            }
        ));
        let e = Event::parse(r#"{"ev":"error","message":"boom"}"#).expect("parse");
        assert!(matches!(e, Event::Error { id: None, .. }));
        assert!(Event::parse("{\"ev\":\"nope\"}").is_err());
        assert!(Event::parse("not json").is_err());
    }
}
