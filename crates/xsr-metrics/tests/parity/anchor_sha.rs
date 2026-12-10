//! The anchor-set hashes (Python `json.dumps(..., sort_keys=True,
//! separators=(",", ":"))` of the selected speakers) are reproduced.
//! Skips cleanly when the external anchor bank is absent.

use super::common::EXTERNAL_ROOT;
use std::path::PathBuf;
use xsr_metrics::anchors::AnchorBank;

const BANK_FILE_SHA: &str = "130edad77290ea9b1d545bff4acabf47276ddac770a3e1ca319053f428ef2411";

#[test]
fn external_anchor_bank_sha256_values() {
    let p = PathBuf::from(EXTERNAL_ROOT).join("refbank/human_ref_profiles_v6.json");
    if !p.is_file() {
        eprintln!(
            "SKIP external_anchor_bank_sha256_values: {} absent",
            p.display()
        );
        return;
    }
    let bank = AnchorBank::load_pinned(&p).expect("pinned bank (RT-41 hashes)");
    assert_eq!(bank.file_sha256, BANK_FILE_SHA);
    assert_eq!(bank.speakers.len(), 40);
    assert_eq!(
        bank.anchor_set_sha256(None),
        "c1618c0f64b862d8fa7ebbc831b1244a95d8fbc10390eb162555b3bf6f8e3df2"
    );
    // Python: speakers not starting with "hifitts:" (HiFi-TTS left out)
    assert_eq!(
        bank.anchor_set_sha256(Some("hifitts")),
        "c46f599ce30ee0a38c2fb8e9efdecc6c49cdc4fcf5ae2aca909c47f1d4f74749"
    );
    assert_eq!(
        bank.anchor_set_sha256(Some("librittsr")),
        "27d865acfd5bea3a522ef8462428f5df61048e86e697270757cf79898ca4427d"
    );
}
