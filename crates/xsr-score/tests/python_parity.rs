//! Parity with the Python oracle (`benchmarks/v6/validate_benchmarks.py`).
//!
//! Every expectation in `tests/fixtures/` was produced by running the Python
//! implementation (see `fixtures/gen_from_python_oracle.py`). These tests
//! require the Rust implementation to return the same composites, the same
//! validation verdicts and messages, and byte-identical leaderboard files.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use xsr_score::formula::Formula;
use xsr_score::json::{self, Value};
use xsr_score::leaderboard;
use xsr_score::schema::Schema;
use xsr_score::validate::{self, RosterOptions};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn load(path: &Path) -> Value {
    json::parse(&read(path)).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn schema() -> Schema {
    let doc = json::parse(validate::ENTRY_SCHEMA_JSON).expect("embedded schema parses");
    Schema::compile(&doc).expect("embedded schema uses supported keywords only")
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap_or(&[])
        .iter()
        .map(Value::py_str)
        .collect()
}

/// A receipt named `ranked/<file>` (a fixture) or `real/<file>` (a committed receipt).
fn base_receipt(name: &str) -> Value {
    match name.split_once('/') {
        Some(("ranked", file)) => load(&fixtures().join("ranked/engines").join(file)),
        Some(("real", file)) => load(&repo_root().join("benchmarks/v6/engines").join(file)),
        _ => panic!("unknown base {name}"),
    }
}

/// Apply the generator's edit operations: `set` or `del` at an object path.
fn apply_ops(mut data: Value, ops: &Value) -> Value {
    for op in ops.as_array().unwrap_or(&[]) {
        let path = strings(op.at("path"));
        let (last, parents) = path.split_last().expect("non-empty path");
        let mut node = &mut data;
        for key in parents {
            node = node
                .get_mut(key)
                .unwrap_or_else(|| panic!("path {path:?} does not exist"));
        }
        match op.at("op").as_str() {
            Some("set") => node.set(last, op.at("value").clone()),
            Some("del") => {
                node.remove(last);
            }
            other => panic!("unknown op {other:?}"),
        }
    }
    data
}

#[test]
fn composites_match_python_on_random_inputs() {
    let doc = load(&fixtures().join("composite_cases.json"));
    let formula = Formula::current();
    assert_eq!(
        doc.at("formula_version_sha256").as_str(),
        Some(formula.sha256()),
        "fixtures are for another formula"
    );
    let ta_keys = strings(doc.at("tier_a_keys"));
    let pc_keys = strings(doc.at("perceptual_keys"));
    let term_keys = strings(doc.at("term_keys"));
    assert_eq!(term_keys, formula.term_names().collect::<Vec<_>>());

    let cases = doc.at("cases").as_array().expect("cases");
    let (mut ranked, mut unranked) = (0, 0);
    for (i, case) in cases.iter().enumerate() {
        let [inputs, want_score, want_heldout, want_terms] = case.as_array().expect("case") else {
            panic!("case {i} has the wrong shape");
        };
        let inputs = inputs.as_array().expect("inputs");
        let section = |keys: &[String], values: &[Value]| {
            Value::Object(keys.iter().cloned().zip(values.iter().cloned()).collect())
        };
        let metrics = Value::Object(vec![
            (
                "tier_a_common_band".to_owned(),
                section(&ta_keys, &inputs[..ta_keys.len()]),
            ),
            (
                "perceptual".to_owned(),
                section(&pc_keys, &inputs[ta_keys.len()..]),
            ),
        ]);

        let got = formula.composite(&metrics);
        assert_eq!(
            got.as_ref().map(|c| c.score),
            want_score.as_f64(),
            "case {i}: composite for {inputs:?}"
        );
        assert_eq!(
            formula.heldout(&metrics),
            want_heldout.as_f64(),
            "case {i}: held-out for {inputs:?}"
        );
        match (&got, want_terms.as_array()) {
            (Some(c), Some(want)) => {
                ranked += 1;
                let got_terms: Vec<f64> = c.terms.iter().map(|(_, v)| *v).collect();
                let want: Vec<f64> = want.iter().filter_map(Value::as_f64).collect();
                assert_eq!(got_terms, want, "case {i}: term breakdown");
            }
            (None, None) => unranked += 1,
            _ => panic!("case {i}: one side ranked the row and the other did not"),
        }
    }
    assert!(
        ranked >= 100 && unranked >= 100,
        "fixture must exercise both paths ({ranked} / {unranked})"
    );
}

fn assert_same(label: &str, got: &str, want: &str) {
    if got != want {
        let line = got.lines().zip(want.lines()).position(|(a, b)| a != b);
        let (g, w) = match line {
            Some(n) => (
                got.lines().nth(n).unwrap_or(""),
                want.lines().nth(n).unwrap_or(""),
            ),
            None => ("<length differs>", "<length differs>"),
        };
        panic!(
            "{label} differs from the Python output at line {:?}\n  rust:   {g}\n  python: {w}",
            line.map(|n| n + 1)
        );
    }
}

#[test]
fn ranked_roster_compiles_byte_identically() {
    let dir = fixtures().join("ranked");
    let formula = Formula::current();
    let opts = RosterOptions {
        strict: true,
        require_ranked_humans: true,
        earlier_roster: None,
    };
    let (entries, errors) =
        validate::validate_directory(&dir.join("engines"), &schema(), formula, &opts);
    assert_eq!(errors, Vec::<String>::new());
    assert_eq!(entries.len(), 13);

    let stamp = read(&dir.join("expected/COMPILED_UTC"));
    let out = leaderboard::compile(&entries, formula, stamp.trim());
    assert_eq!(
        (
            out.count("n_ranked"),
            out.count("n_pending_rescore"),
            out.count("n_real_human")
        ),
        (12, 1, 3)
    );
    for (file, got) in [
        ("leaderboard_v6_superloss.json", &out.json),
        ("leaderboard_v6_superloss.csv", &out.csv),
        ("leaderboard_v6_superloss.md", &out.markdown),
        ("v6_superloss_table.tex", &out.tex_table),
        ("v6_economics_table.tex", &out.tex_economics),
        ("v6_superloss_macros.tex", &out.tex_macros),
    ] {
        assert_same(file, got, &read(&dir.join("expected").join(file)));
    }
}

#[test]
fn committed_receipts_validate_and_the_committed_summary_is_current() {
    let root = repo_root();
    let formula = Formula::current();
    let earlier = validate::roster_ids(&root.join("benchmarks/v5/engines"));
    assert!(
        !earlier.is_empty(),
        "benchmarks/v5/engines should list the earlier roster"
    );
    let opts = RosterOptions {
        strict: true,
        require_ranked_humans: false,
        earlier_roster: Some(&earlier),
    };
    let (entries, errors) = validate::validate_directory(
        &root.join("benchmarks/v6/engines"),
        &schema(),
        formula,
        &opts,
    );
    assert_eq!(errors, Vec::<String>::new());

    let summary = root.join("benchmarks/v6/summary");
    let committed = load(&summary.join("leaderboard_v6_superloss.json"));
    let out = leaderboard::compile(&entries, formula, &committed.at("compiled_utc").py_str());
    assert_same(
        "leaderboard_v6_superloss.json",
        &out.json,
        &read(&summary.join("leaderboard_v6_superloss.json")),
    );
    assert_same(
        "leaderboard_v6_superloss.csv",
        &out.csv,
        &read(&summary.join("leaderboard_v6_superloss.csv")),
    );
    assert_same(
        "leaderboard_v6_superloss.md",
        &out.markdown,
        &read(&summary.join("leaderboard_v6_superloss.md")),
    );
}

/// Split one receipt's errors into (non-finite, schema paths, cross-field rules).
fn classify(errors: &[String], filename: &str) -> (Vec<String>, BTreeSet<String>, Vec<String>) {
    let (mut finite, mut schema_paths, mut rules) = (Vec::new(), BTreeSet::new(), Vec::new());
    let schema_prefix = format!("{filename}:");
    let rule_prefix = format!("{filename}: ");
    for e in errors {
        if e.contains(": non-finite float ") {
            finite.push(e.clone());
        } else if e.starts_with(&rule_prefix) {
            rules.push(e.clone());
        } else if let Some(rest) = e.strip_prefix(&schema_prefix) {
            schema_paths.insert(
                rest.split_once(": ")
                    .map_or(rest, |(path, _)| path)
                    .to_owned(),
            );
        } else {
            panic!("unclassifiable error {e:?}");
        }
    }
    (finite, schema_paths, rules)
}

#[test]
fn entry_validation_matches_python_on_mutated_receipts() {
    let doc = load(&fixtures().join("mutations.json"));
    let (schema, formula) = (schema(), Formula::current());
    let cases = doc.at("cases").as_array().expect("cases");
    assert!(cases.len() > 1000);

    let mut failures = Vec::new();
    let (mut exact, mut schema_only, mut crashed) = (0, 0, 0);
    let mut cache: Vec<(String, Value)> = Vec::new();
    for case in cases {
        let name = case.at("name").py_str();
        let base = case.at("base").py_str();
        if !cache.iter().any(|(k, _)| *k == base) {
            cache.push((base.clone(), base_receipt(&base)));
        }
        let receipt = cache
            .iter()
            .find(|(k, _)| *k == base)
            .map(|(_, v)| v.clone())
            .expect("cached");
        let data = apply_ops(receipt, case.at("ops"));
        let filename = case.at("filename").py_str();
        let errors = validate::validate_entry(&data, &filename, &schema, formula);
        let (finite, schema_paths, rules) = classify(&errors, &filename);
        let py = case.at("python");

        if py.get("crash").is_some() {
            // The oracle raised on a badly typed section; the port must still reject the receipt.
            crashed += 1;
            if errors.is_empty() {
                failures.push(format!(
                    "{name}: Python raised {}, Rust accepted",
                    py.at("crash").py_str()
                ));
            }
            continue;
        }
        if finite != strings(py.at("finite")) {
            failures.push(format!(
                "{name}: non-finite errors {finite:?} != {:?}",
                strings(py.at("finite"))
            ));
        }
        let want_paths: BTreeSet<String> = strings(py.at("schema_paths")).into_iter().collect();
        if schema_paths != want_paths {
            failures.push(format!(
                "{name}: schema violations at {schema_paths:?}, Python at {want_paths:?}"
            ));
        }
        if want_paths.is_empty() {
            // A schema-valid receipt: the cross-field messages must be identical, in order.
            exact += 1;
            let want = strings(py.at("rules"));
            if rules != want {
                failures.push(format!(
                    "{name}:\n    rust:   {rules:?}\n    python: {want:?}"
                ));
            }
        } else {
            schema_only += 1;
        }
    }
    assert!(
        exact >= 300 && schema_only >= 300 && crashed >= 10,
        "{exact} / {schema_only} / {crashed}"
    );
    assert!(
        failures.is_empty(),
        "{} of {} mutated receipts disagree with Python:\n{}",
        failures.len(),
        cases.len(),
        failures
            .iter()
            .take(25)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn roster_validation_matches_python() {
    let doc = load(&fixtures().join("directory_cases.json"));
    let (schema, formula) = (schema(), Formula::current());
    let cases = doc.at("cases").as_array().expect("cases");
    assert!(cases.len() >= 20);
    for case in cases {
        let name = case.at("name").py_str();
        let mut files: Vec<(String, Result<String, String>)> = case
            .at("files")
            .as_object()
            .expect("files")
            .iter()
            .map(|(file, spec)| {
                let text = match spec.get("text") {
                    Some(raw) => raw.py_str(),
                    None => apply_ops(base_receipt(&spec.at("base").py_str()), spec.at("ops"))
                        .dumps_indent2(),
                };
                (file.clone(), Ok(text))
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let roster = case.get("roster").filter(|r| !r.is_null()).map(strings);
        let opts = RosterOptions {
            strict: case.at("strict") == &Value::Bool(true),
            require_ranked_humans: case.at("require_ranked_humans") == &Value::Bool(true),
            earlier_roster: roster.as_deref(),
        };
        let py = case.at("python");
        let want_errors = strings(py.at("errors"));

        if files.is_empty() {
            // The "nothing to validate" message belongs to the directory wrapper.
            let missing = fixtures().join("no-such-directory");
            let (entries, errors) = validate::validate_directory(&missing, &schema, formula, &opts);
            let errors: Vec<String> = errors
                .iter()
                .map(|e| e.replace(&missing.display().to_string(), "<ENGINES_DIR>"))
                .collect();
            assert!(entries.is_empty(), "{name}");
            assert_eq!(errors, want_errors, "{name}");
            continue;
        }
        let (entries, errors) = validate::validate_receipts(&files, &schema, formula, &opts);
        let ids: Vec<String> = entries.iter().map(|e| e.at("engine_id").py_str()).collect();
        assert_eq!(ids, strings(py.at("valid_ids")), "{name}: valid receipts");
        // Parse-error text is implementation specific; the fixture keeps the stable prefix only.
        let errors: Vec<String> = errors
            .iter()
            .map(|e| match e.split_once("JSON parse error:") {
                Some((prefix, _)) => format!("{prefix}JSON parse error:"),
                None => e.clone(),
            })
            .collect();
        assert_eq!(errors, want_errors, "{name}: errors");
    }
}
