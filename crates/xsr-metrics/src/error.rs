//! Error and drop-reason types.

use std::path::PathBuf;

/// Hard failures (I/O, malformed input, unusable configuration).
#[derive(Debug, thiserror::Error)]
pub enum MetricsError {
    #[error("i/o error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("audio decode error: {0}")]
    Decode(String),
    #[error("anchor bank error: {0}")]
    Anchors(String),
    #[error("no usable clips: {0}")]
    NoClips(String),
    #[error("{0}")]
    Other(String),
}

/// Why a clip was excluded from an engine's statistics.  The Python oracle
/// returns `None` for all of these without a message (`_analyze_clip_v6_worker`
/// swallows read errors with a bare `except Exception`); the Rust port records
/// each one.
#[derive(Debug, Clone, PartialEq)]
pub enum DropReason {
    /// File could not be opened/decoded (oracle: `except Exception: return None`).
    Unreadable(String),
    /// Shorter than 0.20 s at the native rate.
    TooShort { samples: usize, sr: u32 },
    /// Raw RMS below 1e-5 (digital silence).
    Silent,
}

impl std::fmt::Display for DropReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DropReason::Unreadable(e) => write!(f, "unreadable: {e}"),
            DropReason::TooShort { samples, sr } => {
                write!(f, "too short: {samples} samples at {sr} Hz")
            }
            DropReason::Silent => write!(f, "silent (rms < 1e-5)"),
        }
    }
}

/// A clip that was dropped, with the reason.
#[derive(Debug, Clone, PartialEq)]
pub struct Dropped {
    pub uid: String,
    pub reason: DropReason,
}
