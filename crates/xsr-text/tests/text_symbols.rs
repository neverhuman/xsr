//! The Rust id->symbol table must equal the Python `xsr.g2p.ID_TO_SYM` (frozen in
//! `fixtures/symbols.tsv`), because the frozen suites state expectations in symbols.

mod common;

use common::*;

#[test]
fn symbol_table_equals_python_id_to_sym() {
    let body = std::fs::read_to_string(fixture_path("symbols.tsv")).expect("read symbols.tsv");
    let mut n = 0usize;
    for line in body
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let (id, want) = line.split_once('\t').expect("id TAB symbol");
        let id: usize = id.parse().expect("numeric id");
        assert_eq!(id, n, "symbols.tsv ids must be consecutive");
        assert_eq!(sym(id), want, "symbol for id {id}");
        n += 1;
    }
    assert_eq!(
        n,
        xsr_text::V4_VOCAB_SIZE,
        "symbols.tsv must cover every id"
    );
    assert_eq!(
        xsr_text::phone_symbol(n),
        None,
        "Rust table must not define ids beyond Python's"
    );
}
