//! Shared helpers for the frozen text-front-end suites (replacements of the Python
//! `scripts/eval_semiotic_{500,1000,v4}.py`). Fixtures live in `tests/fixtures/*.tsv`, one case per
//! line: `id TAB category TAB mode TAB text TAB key=value ...` with `\\ \t \n \r` escapes; see
//! `tests/fixtures/gen_from_python_suites.py` (temporary) for how they are produced.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use xsr_text::{phone_symbol, LexiconG2P};

pub struct Case {
    pub id: String,
    pub cat: String,
    pub mode: String,
    pub text: String,
    pub kv: Vec<(String, String)>,
}

impl Case {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.kv
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn all(&self, key: &str) -> Vec<&str> {
        self.kv
            .iter()
            .filter(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .collect()
    }

    pub fn req(&self, key: &str) -> &str {
        self.get(key)
            .unwrap_or_else(|| panic!("{}: fixture key `{key}` missing", self.id))
    }

    /// Space-separated words (empty value gives an empty list).
    pub fn words(&self, key: &str) -> Vec<String> {
        self.get(key).map(split_words).unwrap_or_default()
    }

    /// Space-separated integers.
    pub fn ids(&self, key: &str) -> Vec<usize> {
        self.req(key)
            .split_whitespace()
            .map(|t| {
                t.parse()
                    .unwrap_or_else(|_| panic!("{}: bad id `{t}` in `{key}`", self.id))
            })
            .collect()
    }
}

pub fn split_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            other => panic!("bad escape `\\{other:?}` in fixture field {s:?}"),
        }
    }
    out
}

pub fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

pub fn load_cases(name: &str) -> Vec<Case> {
    let path = fixture_path(name);
    let body =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut cases = Vec::new();
    for (n, line) in body.lines().enumerate() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert!(cols.len() >= 4, "{name}:{}: need at least 4 columns", n + 1);
        let kv = cols[4..]
            .iter()
            .map(|c| {
                let (k, v) = c
                    .split_once('=')
                    .unwrap_or_else(|| panic!("{name}:{}: column without `=`: {c}", n + 1));
                (k.to_string(), unescape(v))
            })
            .collect();
        cases.push(Case {
            id: unescape(cols[0]),
            cat: unescape(cols[1]),
            mode: unescape(cols[2]),
            text: unescape(cols[3]),
            kv,
        });
    }
    cases
}

/// The lexicon the Python suites are run against (README: v5 Jenny bundle; tracked in git).
pub fn lexicon_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/xsr-v5.0.0-jenny-48k/lexicon.tsv")
}

/// `LexiconG2P::from_tsv(v5 lexicon).with_v4_textplan(true)`, i.e. `encode_jsonl <lexicon> v4`.
pub fn g2p_v4() -> &'static LexiconG2P {
    static G: OnceLock<LexiconG2P> = OnceLock::new();
    G.get_or_init(|| {
        LexiconG2P::from_tsv(&lexicon_path())
            .expect("load tracked v5 lexicon")
            .with_v4_textplan(true)
    })
}

/// `LexiconG2P::default().with_v3_textplan(true)`: the 500-suite's empty lexicon.
pub fn g2p_v3_empty() -> LexiconG2P {
    LexiconG2P::default().with_v3_textplan(true)
}

pub fn sym(id: usize) -> String {
    phone_symbol(id).unwrap_or("<out-of-vocab>").to_string()
}

pub fn syms(ids: &[usize]) -> Vec<String> {
    ids.iter().map(|&i| sym(i)).collect()
}

/// Contiguous sub-sequence test (the Python `_contains_subseq`).
pub fn contains_run(seq: &[String], sub: &[String]) -> bool {
    sub.is_empty() || seq.windows(sub.len()).any(|w| w == sub)
}

/// Fails unless the fixture has exactly `total` cases and exactly these per-category counts.
pub fn assert_counts(cases: &[Case], total: usize, per_cat: &[(&str, usize)]) {
    assert_eq!(cases.len(), total, "fixture case count");
    let mut got: BTreeMap<&str, usize> = BTreeMap::new();
    for c in cases {
        *got.entry(c.cat.as_str()).or_default() += 1;
    }
    let want: BTreeMap<&str, usize> = per_cat.iter().copied().collect();
    assert_eq!(got, want, "per-category case counts");
    let mut ids: Vec<&str> = cases.iter().map(|c| c.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), total, "case ids must be unique");
}

/// Panics listing every failure (first 25 in full) when `failures` is not empty.
pub fn report(suite: &str, total: usize, failures: &[String]) {
    if failures.is_empty() {
        return;
    }
    let shown: Vec<&str> = failures.iter().take(25).map(String::as_str).collect();
    panic!(
        "{suite}: {}/{total} cases FAILED (first {} shown)\n{}",
        failures.len(),
        shown.len(),
        shown.join("\n")
    );
}
