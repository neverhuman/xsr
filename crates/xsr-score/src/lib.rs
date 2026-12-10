//! The v6 Super-Loss benchmark outside of training: the formula, receipt
//! validation and leaderboard compilation.
//!
//! This crate replaces `benchmarks/v6/validate_benchmarks.py`. While both
//! exist, the Rust side must reproduce the Python output byte for byte;
//! `tests/python_parity.rs` holds the frozen comparisons.
//!
//! * [`formula`] — a formula version as hashed data, and its evaluator.
//! * [`validate`] — schema and cross-field rules for one receipt and for a roster.
//! * [`leaderboard`] — master JSON, CSV, Markdown and LaTeX outputs.
//! * [`economics`] — the modelled (not measured) power and cost columns.
//! * [`json`], [`pyfmt`] — CPython-compatible JSON and number formatting.
//! * [`schema`] — the JSON Schema subset the receipt schema uses.

pub mod economics;
pub mod formula;
pub mod json;
pub mod leaderboard;
pub mod pyfmt;
pub mod schema;
pub mod validate;

/// `YYYY-MM-DDTHH:MM:SSZ` for a Unix timestamp (proleptic Gregorian, UTC).
#[must_use]
pub fn utc_timestamp(unix_seconds: u64) -> String {
    let days = (unix_seconds / 86_400) as i64;
    let secs = unix_seconds % 86_400;
    // Days-to-civil conversion over 400-year eras, with years starting in March.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3_600,
        secs % 3_600 / 60,
        secs % 60
    )
}

#[cfg(test)]
mod tests {
    use super::utc_timestamp;

    #[test]
    fn formats_utc_timestamps() {
        assert_eq!(utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_timestamp(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_timestamp(1_796_857_199), "2026-12-09T22:59:59Z");
        assert_eq!(utc_timestamp(4_102_444_800), "2100-01-01T00:00:00Z");
    }
}
