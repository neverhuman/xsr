//! Rust port of `scripts/eval_semiotic_1000.py` (1,000 exact phone-sequence cases, mode v4, v5
//! Jenny lexicon) against `fixtures/semiotic_1000.tsv`. No Python at test time.
//!
//! Pass for a case (all that apply, exactly as the script), on the symbols of
//! `encode(text, add_edge_sil = true)`:
//! * `must_phones` (if non-empty) occurs as a contiguous run;
//! * `forbid_phones` (if non-empty) does NOT occur as a contiguous run;
//! * every id in `expect_ids` occurs in the id sequence.
//!
//! Rust == Python: the encoded ids equal the ids Python produced (what `encode_jsonl` compared).

mod common;

use common::*;

const PER_CAT: &[(&str, usize)] = &[
    ("time_meridiem", 120),
    ("currency", 120),
    ("ratio", 80),
    ("calendar_ordinal", 100),
    ("alnum_id", 80),
    ("units_attr_pred", 100),
    ("tech_acronym_lex", 120),
    ("heteronym_morph", 100),
    ("struct_quote_colon_list", 20),
    ("struct_yn_q", 25),
    ("struct_wh_q", 25),
    ("struct_para", 25),
    ("struct_ellipsis", 25),
    ("complex_stress", 60),
];

fn check(c: &Case) -> Result<(), String> {
    let ids = g2p_v4().encode(&c.text, true);
    let s = syms(&ids);
    let must = c.words("must_phones");
    let forbid = c.words("forbid_phones");
    let expect_ids = if c.get("expect_ids").is_some() {
        c.ids("expect_ids")
    } else {
        Vec::new()
    };
    let mut why = Vec::new();
    if !must.is_empty() && !contains_run(&s, &must) {
        why.push(format!("must_phones {must:?} not found"));
    }
    if !forbid.is_empty() && contains_run(&s, &forbid) {
        why.push(format!("forbid_phones {forbid:?} found"));
    }
    if !expect_ids.is_empty() {
        assert_eq!(
            syms(&expect_ids),
            c.words("expect_names"),
            "{}: id->symbol table drifted",
            c.id
        );
    }
    for e in &expect_ids {
        if !ids.contains(e) {
            why.push(format!("id {e} ({}) missing", sym(*e)));
        }
    }
    if why.is_empty() {
        return Ok(());
    }
    Err(format!(
        "FAIL {} [{}] input={:?}\n    expected: must_phones={must:?} forbid_phones={forbid:?} expect_ids={expect_ids:?}\n    got: {s:?}\n    why: {}",
        c.id,
        c.cat,
        c.text,
        why.join("; ")
    ))
}

#[test]
fn semiotic_1000_expectations() {
    let cases = load_cases("semiotic_1000.tsv");
    assert_counts(&cases, 1000, PER_CAT);
    let failures: Vec<String> = cases.iter().filter_map(|c| check(c).err()).collect();
    report("semiotic_1000", cases.len(), &failures);
}

#[test]
fn semiotic_1000_rust_equals_python() {
    let cases = load_cases("semiotic_1000.tsv");
    assert_counts(&cases, 1000, PER_CAT);
    let mut failures = Vec::new();
    for c in &cases {
        let rust = g2p_v4().encode(&c.text, true);
        let py = c.ids("py_ids");
        if rust != py {
            failures.push(format!(
                "MISMATCH {} [{}] input={:?}\n    python: {:?}\n    rust:   {:?}",
                c.id,
                c.cat,
                c.text,
                syms(&py),
                syms(&rust)
            ));
        }
    }
    report("semiotic_1000 rust==python", cases.len(), &failures);
}
