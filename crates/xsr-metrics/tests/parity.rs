//! Single integration-test binary (one link step) holding every parity test.
//! Tests that need external audio/goldens skip cleanly and are named `*_external`.

#[path = "parity/common/mod.rs"]
mod common;

#[path = "parity/anchor_sha.rs"]
mod anchor_sha;
#[path = "parity/bootstrap_external.rs"]
mod bootstrap_external;
#[path = "parity/clips_external.rs"]
mod clips_external;
#[path = "parity/engine_external.rs"]
mod engine_external;
#[path = "parity/resample_external.rs"]
mod resample_external;
#[path = "parity/rng.rs"]
mod rng;
#[path = "parity/synthetic.rs"]
mod synthetic;
