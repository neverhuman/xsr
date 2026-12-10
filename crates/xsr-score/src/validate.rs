//! Receipt validation: schema, cross-field rules and directory-level rules.
//!
//! A port of `validate_entry` and `validate_directory` from
//! `benchmarks/v6/validate_benchmarks.py`. Rule identifiers (`RT-n`) and the
//! text of every cross-field message are kept identical so that the two
//! implementations can be compared mechanically while both exist.

use std::collections::BTreeSet;
use std::path::Path;

use crate::formula::Formula;
use crate::json::{self, Value};
use crate::pyfmt::{float_repr, fmt_fixed};
use crate::schema::{json_equal, Schema};

/// The receipt schema this build was compiled with.
pub const ENTRY_SCHEMA_JSON: &str =
    include_str!("../../../benchmarks/v6/schema/tts_benchmark_entry.v6.schema.json");

/// Scoring mode of a receipt whose numbers were measured on waveforms with the pinned judges.
pub const MODE_MEASURED: &str = "waveform_measured";

/// Clip count required of a measured receipt (the Jenny reference uses the sealed 153-clip test set).
const JENNY_REFERENCE_ID: &str = "real_human_jenny_l0_48k";

/// Ceiling on the composite of a human recording scored against the other human corpora.
const HUMAN_COMPOSITE_CEILING: f64 = 0.20;
/// Ceiling on a human recording's envelope prominence, in dB.
const HUMAN_ENV_PROM_CEILING_DB: f64 = 3.5;

/// `^[a-f0-9]{64}$`
#[must_use]
pub fn is_sha256_hex(v: &Value) -> bool {
    v.as_str()
        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Python's `isinstance(v, (int, float))` for values the schema admits.
fn number(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// A member that must be an object to be inspected; anything else behaves as empty.
fn section<'a>(v: &'a Value, key: &str) -> &'a Value {
    static EMPTY: Value = Value::Object(Vec::new());
    match v.get(key) {
        Some(o @ Value::Object(_)) => o,
        _ => &EMPTY,
    }
}

fn check_finite(v: &Value, path: &str, errs: &mut Vec<String>) {
    match v {
        Value::Float(f) if !f.is_finite() => {
            errs.push(format!("{path}: non-finite float {}", float_repr(*f)))
        }
        Value::Object(members) => {
            for (k, item) in members {
                check_finite(item, &format!("{path}.{k}"), errs);
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                check_finite(item, &format!("{path}[{i}]"), errs);
            }
        }
        _ => {}
    }
}

/// Whether a receipt counts as ranked: measured, with a composite recorded.
#[must_use]
pub fn is_ranked(entry: &Value) -> bool {
    entry.path(&["provenance", "scoring_mode"]).as_str() == Some(MODE_MEASURED)
        && !entry.path(&["v6_super_loss", "composite_score"]).is_null()
}

/// Every problem with one receipt. Empty means valid.
///
/// Messages that start `"{filename}:{path}: "` come from the schema; the rest
/// are cross-field rules.
#[must_use]
pub fn validate_entry(
    data: &Value,
    filename: &str,
    schema: &Schema,
    formula: &Formula,
) -> Vec<String> {
    let mut errs = Vec::new();
    check_finite(data, filename, &mut errs);

    for v in schema.validate(data) {
        errs.push(format!("{filename}:{}: {}", v.path, v.message));
    }
    if !data.is_object() {
        // Nothing below can be evaluated; the schema violation above already fails the receipt.
        return errs;
    }

    let eid = data
        .get("engine_id")
        .map_or_else(String::new, Value::py_str);
    if filename != format!("{eid}.json") {
        errs.push(format!(
            "{filename}: filename must equal '<engine_id>.json' (expected {eid}.json)"
        ));
    }

    let af = section(data, "audio_format");
    // The effective rate gates the full-band tier. Only JSON integers count, as in the original.
    let native_sr = af.get("native_sr_hz").map_or(Some(0), Value::as_int);
    let archive_sr = match af.get("archive_sr_hz") {
        Some(v) => v.as_int(),
        None => native_sr,
    };
    let eff_sr = match (native_sr, archive_sr) {
        (Some(n), Some(a)) => n.min(a),
        _ => 0,
    };

    let sl = section(data, "v6_super_loss");
    let ta = section(sl, "tier_a_common_band");
    let tb = sl.at("tier_b_studio_fullband");
    let sent = data.at("anti_goodhart_sentinel");
    let pc = section(data, "perceptual");
    let prov = section(data, "provenance");
    let mode = prov.at("scoring_mode").as_str();
    let measured = mode == Some(MODE_MEASURED);

    // RT-31: audible first-audio = compute first-audio + leading silence.
    let perf = section(data, "performance");
    let (c_ttfa, ls_ms, a_ttfa) = (
        perf.at("compute_ttfa_ms"),
        perf.at("lead_silence_ms_med"),
        perf.at("audible_ttfa_ms"),
    );
    if let (Some(c), Some(ls), Some(a)) = (number(c_ttfa), number(ls_ms), number(a_ttfa)) {
        if (a - (c + ls)).abs() > 0.5 {
            errs.push(format!(
                "{filename}: RT-31: audible_ttfa_ms={} != compute_ttfa_ms({}) + lead_silence_ms_med({})",
                a_ttfa.py_str(),
                c_ttfa.py_str(),
                ls_ms.py_str()
            ));
        }
    }

    // RT-8: receipts must not point into /tmp.
    for key in ["source_receipt_path", "clip_manifest_path"] {
        if let Some(p) = prov.at(key).as_str() {
            if p.starts_with("/tmp/") {
                errs.push(format!(
                    "{filename}: RT-8 violation: provenance.{key} must not point to /tmp/ ({p})"
                ));
            }
        }
    }

    // RT-9: the effective sample rate gates the full-band tier and the JPC sentinel.
    if eff_sr > 0 {
        if eff_sr < 32000 && !tb.is_null() {
            errs.push(format!(
                "{filename}: RT-9: tier_b_studio_fullband MUST be null when effective_sr_hz ({eff_sr}) < 32000"
            ));
        }
        if eff_sr < 44100 && tb.is_object() && !tb.at("tile_8pc_12_16k_pct").is_null() {
            errs.push(format!(
                "{filename}: RT-9: tile_8pc_12_16k_pct MUST be null when effective_sr_hz ({eff_sr}) < 44100"
            ));
        }
        if eff_sr < 44100
            && sent.is_object()
            && (!sent.at("jpc_frozen_p_human_mean").is_null()
                || !sent.at("jpc_frozen_p_human_median").is_null())
        {
            errs.push(format!(
                "{filename}: RT-9: jpc_frozen_p_human_* MUST be null when effective_sr_hz ({eff_sr}) < 44100"
            ));
        }
        if eff_sr >= 32000 && measured && (!tb.is_object() || tb.at("air_12khz_ridge_db").is_null())
        {
            errs.push(format!(
                "{filename}: waveform_measured system with effective_sr_hz={eff_sr} >= 32000 must populate air_12khz_ridge_db"
            ));
        }
    }

    // The sentinel must be declared outside the training target.
    if !sent.is_object() || sent.at("excluded_from_training_target") != &Value::Bool(true) {
        errs.push(format!(
            "{filename}: anti_goodhart_sentinel.excluded_from_training_target MUST be true"
        ));
    }

    for key in ["tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct"] {
        let v = ta.at(key);
        if number(v).is_some_and(|n| !(0.0..=100.0).contains(&n)) {
            errs.push(format!("{filename}: {key}={} out of [0, 100]", v.py_str()));
        }
    }

    // RT-26: a ranked receipt must name the pinned formula and its hash. A receipt still waiting
    // for its rescore may instead name a superseded version, with exactly the hash it was frozen at.
    let fv = sl.at("formula_version");
    let fsha = sl.at("formula_version_sha256");
    if measured {
        if fv.as_str() != Some(formula.version()) {
            errs.push(format!(
                "{filename}: RT-26: v6_super_loss.formula_version={} != pinned {}",
                fv.py_repr(),
                json::py_repr_str(formula.version())
            ));
        }
        if fsha.as_str() != Some(formula.sha256()) {
            errs.push(format!(
                "{filename}: RT-26: v6_super_loss.formula_version_sha256={} != pinned {}",
                fsha.py_repr(),
                formula.sha256()
            ));
        }
    } else {
        // Both fields must be strings here. The Python rule compared a dictionary lookup with the
        // recorded hash, so an unknown version next to a null hash satisfied it; the schema rejects
        // that receipt either way, and this check does not rely on the schema.
        let names =
            |f: &Formula| fv.as_str() == Some(f.version()) && fsha.as_str() == Some(f.sha256());
        if !(names(formula) || Formula::legacy_pending().into_iter().any(names)) {
            errs.push(format!(
                "{filename}: RT-26: pending v6_super_loss (formula_version={}, sha={}) does not match pinned {} ({}) or pinned legacy pending hash",
                fv.py_repr(),
                fsha.py_repr(),
                json::py_repr_str(formula.version()),
                formula.sha256()
            ));
        }
    }

    // RT-22: canonical clip counts and bootstrap intervals.
    if measured {
        let n_utts = af.at("n_utts");
        let expected_n: i64 = if eid == JENNY_REFERENCE_ID { 153 } else { 100 };
        if !json_equal(n_utts, &Value::Int(expected_n)) {
            errs.push(format!(
                "{filename}: RT-22: waveform_measured n_utts={} != required {expected_n}",
                n_utts.py_str()
            ));
        }
        for key in ["composite_ci95", "heldout_ci95"] {
            let ci = sl.at(key);
            let ok = match ci.as_array() {
                Some([lo, hi]) => {
                    matches!((number(lo), number(hi)), (Some(lo), Some(hi)) if 0.0 <= lo && lo <= hi)
                }
                _ => false,
            };
            if !ok {
                errs.push(format!(
                    "{filename}: RT-22: waveform_measured requires valid [lo, hi] {key} (got {})",
                    ci.py_repr()
                ));
            }
        }
    } else {
        for key in ["composite_ci95", "heldout_ci95"] {
            if !sl.at(key).is_null() {
                errs.push(format!(
                    "{filename}: RT-22: pending_rescore MUST have {key}=null"
                ));
            }
        }
    }

    // RT-1, RT-3, RT-5: recompute the composite; a pending row stays unranked.
    let ta_ok = sl.get("tier_a_common_band").is_none_or(Value::is_object);
    let pc_ok = data.get("perceptual").is_none_or(Value::is_object);
    if ta_ok && pc_ok {
        let metrics = Value::Object(vec![
            ("tier_a_common_band".to_owned(), ta.clone()),
            ("perceptual".to_owned(), pc.clone()),
        ]);
        let recorded = sl.at("composite_score");
        let recorded_heldout = sl.at("heldout_composite_score");
        let breakdown = sl.at("term_breakdown");

        if measured {
            match (formula.composite(&metrics), formula.heldout(&metrics)) {
                (Some(expected), Some(expected_heldout)) => {
                    let differs = |got: &Value, want: f64| number(got).is_none_or(|g| (g - want).abs() > 1e-3);
                    if differs(recorded, expected.score) {
                        errs.push(format!(
                            "{filename}: v6_super_loss.composite_score={} != canonical compute_v6_super_loss={}",
                            recorded.py_repr(),
                            fmt_fixed(expected.score, 4)
                        ));
                    }
                    if differs(recorded_heldout, expected_heldout) {
                        errs.push(format!(
                            "{filename}: RT-13: v6_super_loss.heldout_composite_score={} != canonical {}",
                            recorded_heldout.py_repr(),
                            fmt_fixed(expected_heldout, 4)
                        ));
                    }
                    if breakdown.is_object() {
                        for (term, want) in &expected.terms {
                            let got = breakdown.at(term);
                            if differs(got, *want) {
                                errs.push(format!(
                                    "{filename}: term_breakdown.{term}={} != expected {}",
                                    got.py_str(),
                                    fmt_fixed(*want, 4)
                                ));
                            }
                        }
                    } else {
                        errs.push(format!("{filename}: waveform_measured entry must include non-null term_breakdown"));
                    }
                }
                _ => errs.push(format!(
                    "{filename}: RT-1: waveform_measured entry has missing required super-loss input(s); composite cannot be ranked"
                )),
            }

            // RT-3: one pinned judge each for WER and UTMOS.
            for (field, pin) in [
                ("wer_judge", "pinned_wer_judge"),
                ("utmos_judge", "pinned_utmos_judge"),
            ] {
                let pinned = formula.spec().at(pin);
                if !json_equal(pc.at(field), pinned) || pinned.is_null() {
                    errs.push(format!(
                        "{filename}: RT-3: waveform_measured {field}={} != pinned {}",
                        pc.at(field).py_repr(),
                        pinned.py_repr()
                    ));
                }
            }
            if !is_sha256_hex(prov.at("uid_list_sha256")) {
                errs.push(format!("{filename}: RT-10: waveform_measured entry requires 64-hex provenance.uid_list_sha256"));
            }
            // RT-5, RT-11: multi-speaker anchors, Jenny excluded, leave-one-corpus-out for the human rows.
            if !is_sha256_hex(prov.at("anchor_set_sha256")) {
                errs.push(format!("{filename}: RT-5: waveform_measured entry requires 64-hex provenance.anchor_set_sha256"));
            }
            let anchors = prov.at("anchor_corpus_ids");
            match anchors.as_array() {
                Some(ids) if !ids.is_empty() => {
                    let listed = anchors.py_repr();
                    let any_contains = |needle: &str| ids.iter().any(|a| a.py_str().to_lowercase().contains(needle));
                    if any_contains("jenny") {
                        errs.push(format!(
                            "{filename}: RT-11 violation: Jenny MUST be excluded from anchor_corpus_ids ({listed})"
                        ));
                    }
                    if eid == "real_human_librittsr_24k" && any_contains("libri") {
                        errs.push(format!(
                            "{filename}: RT-11 LOCO violation: LibriTTS-R must exclude librittsr from its anchors ({listed})"
                        ));
                    }
                    if eid == "real_human_hifitts_44k" && any_contains("hifi") {
                        errs.push(format!(
                            "{filename}: RT-11 LOCO violation: HiFi-TTS must exclude hifitts from its anchors ({listed})"
                        ));
                    }
                    if data.at("category").as_str() == Some("real_human") && ids.iter().any(|a| a.as_str() == Some(&eid))
                    {
                        errs.push(format!(
                            "{filename}: RT-5 LOCO violation: real_human {eid} must NOT appear in its own anchor_corpus_ids ({listed})"
                        ));
                    }
                }
                _ => errs.push(format!(
                    "{filename}: RT-11: waveform_measured entry requires non-empty provenance.anchor_corpus_ids"
                )),
            }
            let n_speakers = prov.at("n_anchor_speakers");
            if n_speakers.as_int().is_none_or(|n| n < 3) {
                errs.push(format!(
                    "{filename}: RT-11: waveform_measured entry requires provenance.n_anchor_speakers >= 3 (got {})",
                    n_speakers.py_str()
                ));
            }
        } else {
            if !recorded.is_null() {
                errs.push(format!(
                    "{filename}: RT-1: pending_rescore entry MUST have composite_score=null (got {})",
                    recorded.py_str()
                ));
            }
            if !recorded_heldout.is_null() {
                errs.push(format!(
                    "{filename}: RT-13: pending_rescore entry MUST have heldout_composite_score=null (got {})",
                    recorded_heldout.py_str()
                ));
            }
            if !breakdown.is_null() {
                errs.push(format!(
                    "{filename}: RT-1: pending_rescore entry MUST have term_breakdown=null"
                ));
            }
        }
    }

    errs
}

/// Options for validating a roster of receipts.
#[derive(Debug, Clone, Default)]
pub struct RosterOptions<'a> {
    /// Also enforce the roster-level rules (human references, calibration bounds, no dropped systems).
    pub strict: bool,
    /// Require every human reference to be measured even before any system is ranked.
    pub require_ranked_humans: bool,
    /// Engine ids of an earlier roster; in strict mode each must still be present.
    pub earlier_roster: Option<&'a [String]>,
}

/// RT-62: Exact two-commit frozen scorer allowlist (`1b7d49e` frozen /v3 + `9518967` verified output-only superset).
pub const ALLOWED_SCORER_COMMITS: &[&str] = &["1b7d49e", "9518967"];

/// `*.json` file names in `dir`, sorted (skipping RT-61 sidecar `*.clips.json`). A missing directory is empty.
fn json_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| {
                    n.ends_with(".json") && !n.ends_with(".clips.json") && n.len() > ".json".len()
                })
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// Engine ids (`<id>.json` file stems) present in `dir`, sorted.
#[must_use]
pub fn roster_ids(dir: &Path) -> Vec<String> {
    json_files(dir)
        .iter()
        .map(|n| n.strip_suffix(".json").unwrap_or(n).to_owned())
        .collect()
}

/// Validate every receipt in `engines_dir`. Returns the valid receipts (in
/// file-name order) and every error found.
#[must_use]
pub fn validate_directory(
    engines_dir: &Path,
    schema: &Schema,
    formula: &Formula,
    opts: &RosterOptions<'_>,
) -> (Vec<Value>, Vec<String>) {
    let files: Vec<(String, Result<String, String>)> = json_files(engines_dir)
        .into_iter()
        .map(|name| {
            let text = std::fs::read_to_string(engines_dir.join(&name)).map_err(|e| e.to_string());
            (name, text)
        })
        .collect();
    if files.is_empty() {
        let errors = if opts.strict {
            vec![format!(
                "No engine JSONs found in {}",
                engines_dir.display()
            )]
        } else {
            Vec::new()
        };
        return (Vec::new(), errors);
    }
    let (entries, mut errors) = validate_receipts(&files, schema, formula, opts);
    if opts.strict && engines_dir.ends_with(Path::new("benchmarks/v6/engines")) {
        for e in &entries {
            if e.path(&["provenance", "scoring_mode"]).as_str() == Some(MODE_MEASURED) {
                let gsha = e
                    .path(&["provenance", "git_sha"])
                    .as_str()
                    .unwrap_or("")
                    .trim();
                if !ALLOWED_SCORER_COMMITS.contains(&gsha) {
                    let eid = e.at("engine_id").py_str();
                    errors.push(format!(
                        "{eid}.json: RT-62: provenance.git_sha='{gsha}' not in allowed frozen scorer commits ['1b7d49e', '9518967']"
                    ));
                }
            }
        }
    }
    (entries, errors)
}

/// Validate receipts given as `(file name, contents or read error)`, in the
/// order given (callers pass file-name order). Returns the valid receipts and
/// every error found.
#[must_use]
pub fn validate_receipts(
    files: &[(String, Result<String, String>)],
    schema: &Schema,
    formula: &Formula,
    opts: &RosterOptions<'_>,
) -> (Vec<Value>, Vec<String>) {
    let mut errors = Vec::new();
    let mut entries: Vec<Value> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (name, text) in files {
        let parsed = match text {
            Ok(t) => json::parse(t).map_err(|e| e.to_string()),
            Err(e) => Err(e.clone()),
        };
        let data = match parsed {
            Ok(d) => d,
            Err(e) => {
                errors.push(format!("{name}: JSON parse error: {e}"));
                continue;
            }
        };
        let errs = validate_entry(&data, name, schema, formula);
        if !errs.is_empty() {
            errors.extend(errs);
            continue;
        }
        let eid = data.at("engine_id").py_str();
        if !seen.insert(eid.clone()) {
            errors.push(format!("{name}: duplicate engine_id {eid}"));
            continue;
        }
        entries.push(data);
    }

    if opts.strict {
        let humans: Vec<&Value> = entries
            .iter()
            .filter(|e| e.at("category").as_str() == Some("real_human"))
            .collect();
        let any_ranked = entries.iter().any(is_ranked);
        if humans.len() < 2 {
            errors.push(format!(
                "strict: at least 2 real_human calibration entries required (found {})",
                humans.len()
            ));
        }
        for h in &humans {
            let id = h.at("engine_id").py_str();
            let ta = h.path(&["v6_super_loss", "tier_a_common_band"]);
            let prov = h.at("provenance");
            if ta.at("pct_joint_coupling_dist").is_null()
                || !is_sha256_hex(prov.at("anchor_set_sha256"))
            {
                errors.push(format!("strict: real_human {id} must have measured v6 waveform physics & anchor_set_sha256"));
            }
            match number(ta.at("max_env_prom_db_60_250hz")) {
                Some(db) if db > HUMAN_ENV_PROM_CEILING_DB => errors.push(format!(
                    "strict: real_human {id} has unexpected max_env_prom_db_60_250hz={} > 3.5 dB",
                    fmt_fixed(db, 2)
                )),
                Some(_) => {}
                // The original raised a TypeError here; a human row without the measurement cannot calibrate anything.
                None => errors.push(format!(
                    "strict: real_human {id} has no max_env_prom_db_60_250hz"
                )),
            }
            // --require-ranked-humans still demands every human. Once any row is
            // ranked, a measured human is ceiling-checked, and an explicitly
            // unranked human may stay pending if two others are measured.
            let measured = prov.at("scoring_mode").as_str() == Some(MODE_MEASURED);
            if opts.require_ranked_humans || (any_ranked && measured) {
                if !measured {
                    errors.push(format!("strict: real_human {id} must be waveform_measured once any entry is ranked"));
                    continue;
                }
                let cs = h.path(&["v6_super_loss", "composite_score"]);
                if number(cs).is_none_or(|v| v > HUMAN_COMPOSITE_CEILING) {
                    errors.push(format!(
                        "strict: real_human {id} has LOCO composite_score={} > 0.20 human floor ceiling",
                        cs.py_str()
                    ));
                }
            }
        }
        if any_ranked && !opts.require_ranked_humans {
            let n_measured = humans
                .iter()
                .filter(|h| {
                    let measured =
                        h.at("provenance").at("scoring_mode").as_str() == Some(MODE_MEASURED);
                    let cs = h.path(&["v6_super_loss", "composite_score"]);
                    measured && number(cs).is_some()
                })
                .count();
            if n_measured < 2 {
                errors.push(format!(
                    "strict: a ranked roster needs at least 2 waveform-measured human references (found {n_measured})"
                ));
            }
        }
        if let Some(roster) = opts.earlier_roster {
            let mut missing: Vec<&String> =
                roster.iter().filter(|id| !seen.contains(*id)).collect();
            missing.sort();
            missing.dedup();
            if !missing.is_empty() {
                let listed = Value::Array(missing.into_iter().cloned().map(Value::Str).collect());
                errors.push(format!(
                    "strict: silent roster drops vs benchmarks/v5/engines: {}",
                    listed.py_repr()
                ));
            }
        }
    }
    (entries, errors)
}
