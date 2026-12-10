//! Rust port of `scripts/eval_semiotic_v4.py` (1,099 reading cases, mode v4, v5 Jenny lexicon)
//! against `fixtures/semiotic_v4.tsv`. No Python at test time.
//!
//! Pass for a case (both must hold), on `encode(text, add_edge_sil = false)`:
//! * the PHONE sequence (ids 6..76) equals, in full, one of the `spoken` alternatives. A spoken
//!   string is a word list; each word is looked up in the raw lexicon file (plus a small
//!   function-word table of acceptable variants); `=P.H.O.N.E|ALT.ERNATIVE` pins phones (with `|`
//!   alternatives); a leading `~` ignores stress digits. Backtracking, whole-sequence match.
//! * if `struct` is given: the non-phone, non-`<pt_*>` symbols (edge silences excluded because
//!   they are not requested) equal it exactly.
//!
//! A word that is neither pinned nor in the lexicon is an oracle error and fails the suite.
//!
//! Rust == Python: encoded ids equal the frozen Python ids, with and without edge silences.

mod common;

use common::*;
use std::collections::{BTreeSet, HashMap};

const PER_CAT: &[(&str, usize)] = &[
    ("abbreviation", 9),
    ("acronym_list", 1),
    ("acronym_spelled", 47),
    ("acronym_word", 6),
    ("cardinal", 23),
    ("cardinal_commas", 12),
    ("currency", 58),
    ("currency_iso", 19),
    ("currency_scaled", 5),
    ("date_abbrev", 88),
    ("date_iso", 48),
    ("date_month_day", 96),
    ("date_of", 92),
    ("date_slash", 48),
    ("decade", 4),
    ("decimal", 9),
    ("heteronym", 45),
    ("identifier", 20),
    ("lexicon_word", 18),
    ("lowercase_not_acronym", 4),
    ("negative", 3),
    ("number_misc", 13),
    ("ordinal", 21),
    ("passage", 2),
    ("ratio", 40),
    ("struct_colon", 3),
    ("struct_ellipsis", 3),
    ("struct_excl", 1),
    ("struct_hyphen", 3),
    ("struct_list", 5),
    ("struct_paragraph", 3),
    ("struct_quote", 3),
    ("struct_semi", 1),
    ("time_meridiem", 125),
    ("unit_attributive", 55),
    ("unit_attributive_nodet", 55),
    ("unit_decimal", 11),
    ("unit_misc", 17),
    ("unit_one", 11),
    ("unit_predicative", 55),
    ("verb_am", 4),
    ("year", 13),
];

const FIRST_PHONE: usize = 6;
const VOCAB: usize = 76;

const FUNCTION_WORD_ALTS: &[(&str, &[&[&str]])] = &[
    (
        "THE",
        &[
            &["DH", "AH0"],
            &["DH", "IY0"],
            &["DH", "IY1"],
            &["DH", "AH1"],
        ],
    ),
    ("A", &[&["AH0"], &["EY1"]]),
    ("AN", &[&["AE1", "N"], &["AH0", "N"]]),
    (
        "TO",
        &[&["T", "UW1"], &["T", "AH0"], &["T", "UW0"], &["T", "IH0"]],
    ),
    ("AND", &[&["AE1", "N", "D"], &["AH0", "N", "D"]]),
    ("OF", &[&["AH1", "V"], &["AH0", "V"]]),
    ("AT", &[&["AE1", "T"], &["AH0", "T"]]),
    ("FOR", &[&["F", "AO1", "R"], &["F", "ER0"]]),
    ("IT", &[&["IH1", "T"], &["IH0", "T"]]),
    ("IS", &[&["IH1", "Z"], &["IH0", "Z"]]),
    (
        "WAS",
        &[&["W", "AA1", "Z"], &["W", "AH1", "Z"], &["W", "AH0", "Z"]],
    ),
    ("OR", &[&["AO1", "R"], &["ER0"]]),
    ("IN", &[&["IH1", "N"], &["IH0", "N"]]),
    ("ON", &[&["AA1", "N"], &["AO1", "N"]]),
    (
        "WITH",
        &[
            &["W", "IH1", "DH"],
            &["W", "IH1", "TH"],
            &["W", "IH0", "DH"],
            &["W", "IH0", "TH"],
        ],
    ),
    ("I", &[&["AY1"]]),
    ("D", &[&["D", "IY1"]]),
    ("B", &[&["B", "IY1"]]),
];

type Phones = Vec<String>;
/// (alternative phone lists, stress-insensitive)
type Item = (Vec<Phones>, bool);

struct Oracle {
    lex: HashMap<String, Phones>,
    extra: HashMap<&'static str, Vec<Phones>>,
}

impl Oracle {
    fn load() -> Self {
        let path = lexicon_path();
        let body = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let mut lex = HashMap::new();
        for line in body.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() == 2 && !parts[0].is_empty() && !parts[0].starts_with('#') {
                lex.insert(parts[0].to_string(), split_words(parts[1]));
            }
        }
        let extra = FUNCTION_WORD_ALTS
            .iter()
            .map(|(w, alts)| {
                (
                    *w,
                    alts.iter()
                        .map(|a| a.iter().map(|p| p.to_string()).collect())
                        .collect(),
                )
            })
            .collect();
        Oracle { lex, extra }
    }

    fn item(&self, tok: &str, missing: &mut BTreeSet<String>) -> Item {
        let (loose, tok) = match tok.strip_prefix('~') {
            Some(rest) => (true, rest),
            None => (false, tok),
        };
        if let Some(pinned) = tok.strip_prefix('=') {
            let alts = pinned
                .split('|')
                .map(|a| a.split('.').map(str::to_string).collect())
                .collect();
            return (alts, loose);
        }
        let mut alts: Vec<Phones> = Vec::new();
        if let Some(p) = self.lex.get(tok) {
            alts.push(p.clone());
        }
        if let Some(e) = self.extra.get(tok) {
            alts.extend(e.iter().cloned());
        }
        if alts.is_empty() {
            missing.insert(tok.to_string());
        }
        (alts, loose)
    }
}

fn strip_stress(p: &str) -> &str {
    match p.chars().last() {
        Some('0' | '1' | '2') => &p[..p.len() - 1],
        _ => p,
    }
}

/// Backtracking whole-sequence match; returns (ok, furthest item index reached).
fn matches(seq: &[String], items: &[Item]) -> (bool, usize) {
    fn rec(seq: &[String], items: &[Item], i: usize, k: usize, far: &mut usize) -> bool {
        *far = (*far).max(k);
        if k == items.len() {
            return i == seq.len();
        }
        let (alts, loose) = &items[k];
        for alt in alts {
            let n = alt.len();
            if i + n > seq.len() {
                continue;
            }
            let got = &seq[i..i + n];
            let same = got == alt.as_slice()
                || (*loose
                    && got
                        .iter()
                        .zip(alt)
                        .all(|(a, b)| strip_stress(a) == strip_stress(b)));
            if same && rec(seq, items, i + n, k + 1, far) {
                return true;
            }
        }
        false
    }
    let mut far = 0;
    let ok = rec(seq, items, 0, 0, &mut far);
    (ok, far)
}

/// Phone symbols and structure symbols of an id sequence, as the suite splits them.
fn split_ids(ids: &[usize]) -> (Phones, Phones) {
    let phones = ids
        .iter()
        .filter(|&&i| (FIRST_PHONE..VOCAB).contains(&i))
        .map(|&i| sym(i))
        .collect();
    let structure = ids
        .iter()
        .filter(|&&i| !(FIRST_PHONE..VOCAB).contains(&i) && !sym(i).starts_with("<pt_"))
        .map(|&i| sym(i))
        .collect();
    (phones, structure)
}

fn check(c: &Case, oracle: &Oracle, missing: &mut BTreeSet<String>) -> Result<(), String> {
    let ids = g2p_v4().encode(&c.text, false);
    let (phones, structure) = split_ids(&ids);
    let spoken = c.all("spoken");
    assert!(
        !spoken.is_empty(),
        "{}: no spoken alternative in fixture",
        c.id
    );
    let mut ok_phones = false;
    let mut stuck: (isize, String) = (-1, String::new());
    for alt in &spoken {
        let toks: Vec<&str> = alt.split_whitespace().collect();
        let items: Vec<Item> = toks.iter().map(|t| oracle.item(t, missing)).collect();
        if items.iter().any(|(a, _)| a.is_empty()) {
            continue;
        }
        let (ok, far) = matches(&phones, &items);
        if ok {
            ok_phones = true;
            break;
        }
        if far as isize > stuck.0 {
            stuck = (
                far as isize,
                toks.get(far).map_or("<end>", |t| t).to_string(),
            );
        }
    }
    let want_struct = c.get("struct").map(split_words);
    let ok_struct = want_struct.as_ref().is_none_or(|w| *w == structure);
    if ok_phones && ok_struct {
        return Ok(());
    }
    let why = if ok_phones {
        format!("struct {structure:?} != {want_struct:?}")
    } else {
        format!("phones: stuck at word {:?}", stuck.1)
    };
    Err(format!(
        "FAIL {} [{}] input={:?}\n    expected spoken: {spoken:?}{}\n    got phones: {}\n    got struct: {structure:?}\n    why: {why}",
        c.id,
        c.cat,
        c.text,
        want_struct.map(|w| format!("\n    expected struct: {w:?}")).unwrap_or_default(),
        phones.join(" ")
    ))
}

#[test]
fn semiotic_v4_expectations() {
    let cases = load_cases("semiotic_v4.tsv");
    assert_counts(&cases, 1099, PER_CAT);
    let texts: BTreeSet<&str> = cases.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts.len(), 1099, "every text is unique (suite contract)");
    let oracle = Oracle::load();
    let mut missing = BTreeSet::new();
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|c| check(c, &oracle, &mut missing).err())
        .collect();
    assert!(
        missing.is_empty(),
        "ORACLE ERROR: words neither in the lexicon nor pinned: {missing:?}"
    );
    report("semiotic_v4", cases.len(), &failures);
}

#[test]
fn semiotic_v4_rust_equals_python() {
    let cases = load_cases("semiotic_v4.tsv");
    assert_counts(&cases, 1099, PER_CAT);
    let mut failures = Vec::new();
    for c in &cases {
        for (key, edge) in [("py_ids", true), ("py_ids_noedge", false)] {
            let rust = g2p_v4().encode(&c.text, edge);
            let py = c.ids(key);
            if rust != py {
                failures.push(format!(
                    "MISMATCH {} [{}] input={:?} (add_edge_sil={edge})\n    python: {:?}\n    rust:   {:?}",
                    c.id,
                    c.cat,
                    c.text,
                    syms(&py),
                    syms(&rust)
                ));
            }
        }
    }
    report("semiotic_v4 rust==python", cases.len(), &failures);
}
