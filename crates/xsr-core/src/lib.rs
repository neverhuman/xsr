//! Core errors, safetensors F32/I8 I/O, architecture schema, and SHA-256 bundle manifest.

pub mod manifest;
pub mod safetensors;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum XsrError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("format error: {0}")]
    Format(String),
    #[error("shape error: {0}")]
    Shape(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("checksum mismatch for {file}: expected {expected}, got {actual}")]
    Checksum {
        file: String,
        expected: String,
        actual: String,
    },
}
