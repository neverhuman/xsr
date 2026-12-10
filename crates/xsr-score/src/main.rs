//! `xsr-score` — validate v6 benchmark receipts and compile the leaderboard.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use xsr_score::formula::Formula;
use xsr_score::json::{self, Value};
use xsr_score::schema::Schema;
use xsr_score::validate::{self, RosterOptions};
use xsr_score::{leaderboard, utc_timestamp};

const USAGE: &str = "\
xsr-score — v6 Super-Loss receipts and leaderboard

USAGE:
  xsr-score validate [OPTIONS]     validate every receipt, then compile the leaderboard
  xsr-score composite [--formula <FORMULA.json>] <FILE>
                                   print the composite for a receipt, a metrics object,
                                   or an array of them; --formula scores with another
                                   hash-verified formula file instead of the pinned one
  xsr-score formula                print the pinned formula version and hashes

OPTIONS for `validate`:
  --strict                   also enforce roster rules (>= 2 human references, calibration
                             bounds, no system dropped since benchmarks/v5/engines)
  --require-ranked-humans    require human references to be measured and under the human ceiling
  --engines-dir <DIR>        receipts to read            [default: <repo>/benchmarks/v6/engines]
  --summary-dir <DIR>        where JSON/CSV/MD are written [default: <repo>/benchmarks/v6/summary]
  --paper-data-dir <DIR>     where LaTeX is written      [default: <repo>/docs/paper/data]
  --skip-paper-tex           do not write LaTeX
  --roster-dir <DIR>         earlier roster for the no-drop rule (strict mode)
                             [default: <repo>/benchmarks/v5/engines when --engines-dir is the default]
  --schema <FILE>            receipt schema              [default: the schema compiled into this binary]
  --compiled-utc <STAMP>     timestamp to record (YYYY-MM-DDTHH:MM:SSZ) [default: now]
  --check                    write nothing; fail if the files on disk differ from what would be
                             written (the recorded timestamp is taken from the existing JSON)
  --repo-root <DIR>          repository root             [default: found from the current directory]
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("validate") => cmd_validate(&args[1..]),
        Some("composite") => cmd_composite(&args[1..]),
        Some("formula") => cmd_formula(),
        Some("-h" | "--help" | "help") | None => {
            emit(USAGE);
            Ok(ExitCode::SUCCESS)
        }
        Some(other) => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    };
    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("xsr-score: {message}");
            ExitCode::from(2)
        }
    }
}

/// Print to stdout; a reader that hung up (`| head`) is not an error.
fn emit(text: &str) {
    use std::io::Write as _;
    let _ = std::io::stdout().lock().write_all(text.as_bytes());
}

fn cmd_formula() -> Result<ExitCode, String> {
    let f = Formula::current();
    let mut out = format!(
        "formula_version         {}\nformula_version_sha256  {}\nterm_graph_sha256       {}\n",
        f.version(),
        f.sha256(),
        f.graph_sha256()
    );
    for term in f.term_names() {
        let weight = xsr_score::pyfmt::float_repr(f.weight(term).unwrap_or(f64::NAN));
        out.push_str(&format!("  {term:<24} weight {weight}\n"));
    }
    emit(&out);
    Ok(ExitCode::SUCCESS)
}

/// The composite of one metrics object, as the fields a receipt records.
fn composite_report(f: &Formula, doc: &Value) -> Value {
    // Accept a full receipt (metrics under v6_super_loss + perceptual) or a bare metrics object.
    let metrics = if doc.get("v6_super_loss").is_some() {
        let tier_a = doc.path(&["v6_super_loss", "tier_a_common_band"]).clone();
        Value::Object(vec![
            ("tier_a_common_band".to_owned(), tier_a),
            ("perceptual".to_owned(), doc.at("perceptual").clone()),
        ])
    } else {
        doc.clone()
    };
    let composite = f.composite(&metrics);
    let score = composite
        .as_ref()
        .map_or(Value::Null, |c| Value::Float(c.score));
    let heldout = f.heldout(&metrics).map_or(Value::Null, Value::Float);
    let terms = composite.map_or(Value::Null, |c| {
        Value::Object(
            c.terms
                .into_iter()
                .map(|(k, v)| (k, Value::Float(v)))
                .collect(),
        )
    });
    Value::Object(vec![
        (
            "formula_version".to_owned(),
            Value::Str(f.version().to_owned()),
        ),
        (
            "formula_version_sha256".to_owned(),
            Value::Str(f.sha256().to_owned()),
        ),
        ("composite_score".to_owned(), score),
        ("heldout_composite_score".to_owned(), heldout),
        ("term_breakdown".to_owned(), terms),
    ])
}

fn cmd_composite(args: &[String]) -> Result<ExitCode, String> {
    let (formula_file, file) = match args {
        [file] => (None, file),
        [flag, formula, file] if flag == "--formula" => (Some(formula), file),
        _ => return Err("usage: xsr-score composite [--formula <FORMULA.json>] <FILE>".into()),
    };
    let loaded;
    let f = match formula_file {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            loaded = Formula::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
            &loaded
        }
        None => Formula::current(),
    };
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let doc = json::parse(&text).map_err(|e| format!("{file}: {e}"))?;
    // An array is scored element by element.
    let out = match doc.as_array() {
        Some(items) => Value::Array(items.iter().map(|d| composite_report(f, d)).collect()),
        None => composite_report(f, &doc),
    };
    emit(&(out.dumps_indent2() + "\n"));
    Ok(ExitCode::SUCCESS)
}

/// The nearest ancestor of the current directory that holds `benchmarks/v6/schema`.
fn find_repo_root() -> Result<PathBuf, String> {
    let cwd =
        std::env::current_dir().map_err(|e| format!("cannot read the current directory: {e}"))?;
    cwd.ancestors()
        .find(|d| d.join("benchmarks/v6/schema").is_dir())
        .map(Path::to_path_buf)
        .ok_or_else(|| {
            "not inside the repository; pass --repo-root or explicit directories".to_owned()
        })
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn cmd_validate(args: &[String]) -> Result<ExitCode, String> {
    let (mut strict, mut require_ranked_humans, mut skip_tex, mut check) =
        (false, false, false, false);
    let mut paths: [Option<PathBuf>; 6] = Default::default();
    let mut compiled_utc: Option<String> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let slot = match arg.as_str() {
            "--strict" => {
                strict = true;
                continue;
            }
            "--require-ranked-humans" => {
                require_ranked_humans = true;
                continue;
            }
            "--skip-paper-tex" => {
                skip_tex = true;
                continue;
            }
            "--check" => {
                check = true;
                continue;
            }
            "--compiled-utc" => {
                compiled_utc = Some(it.next().ok_or("--compiled-utc needs a value")?.clone());
                continue;
            }
            "--engines-dir" => 0,
            "--summary-dir" => 1,
            "--paper-data-dir" => 2,
            "--roster-dir" => 3,
            "--schema" => 4,
            "--repo-root" => 5,
            other => return Err(format!("unknown option {other:?}\n\n{USAGE}")),
        };
        paths[slot] = Some(PathBuf::from(
            it.next().ok_or_else(|| format!("{arg} needs a value"))?,
        ));
    }
    let [engines_dir, summary_dir, paper_dir, roster_dir, schema_path, repo_root] = paths;

    let root = match repo_root {
        Some(r) => Some(r),
        None => find_repo_root().ok(),
    };
    let under_root = |rel: &str, given: Option<PathBuf>, what: &str| match (given, &root) {
        (Some(p), _) => Ok(p),
        (None, Some(r)) => Ok(r.join(rel)),
        (None, None) => Err(format!("{what} is required outside the repository")),
    };
    let default_engines = root.as_ref().map(|r| r.join("benchmarks/v6/engines"));
    let engines_dir = under_root("benchmarks/v6/engines", engines_dir, "--engines-dir")?;
    let summary_dir = under_root("benchmarks/v6/summary", summary_dir, "--summary-dir")?;
    let paper_dir = if skip_tex {
        None
    } else {
        Some(under_root(
            "docs/paper/data",
            paper_dir,
            "--paper-data-dir",
        )?)
    };
    // The no-drop rule applies to the canonical roster only, unless a roster is named explicitly.
    let roster_dir = roster_dir.or_else(|| {
        let canonical = default_engines
            .as_ref()
            .is_some_and(|d| same_dir(d, &engines_dir));
        root.as_ref()
            .map(|r| r.join("benchmarks/v5/engines"))
            .filter(|d| canonical && d.is_dir())
    });

    let schema_text = match &schema_path {
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?,
        None => validate::ENTRY_SCHEMA_JSON.to_owned(),
    };
    let schema_doc = json::parse(&schema_text).map_err(|e| format!("receipt schema: {e}"))?;
    let schema = Schema::compile(&schema_doc)?;
    let formula = Formula::current();

    let earlier = roster_dir.as_deref().map(validate::roster_ids);
    let opts = RosterOptions {
        strict,
        require_ranked_humans,
        earlier_roster: earlier.as_deref(),
    };
    let (entries, errors) = validate::validate_directory(&engines_dir, &schema, formula, &opts);
    if !errors.is_empty() {
        eprintln!("[validate_benchmarks_v6] FAIL ({} errors):", errors.len());
        for e in &errors {
            eprintln!("  - {e}");
        }
        return Ok(ExitCode::from(1));
    }
    if entries.is_empty() {
        println!(
            "[validate_benchmarks_v6] No engine JSONs found in {}",
            engines_dir.display()
        );
        return Ok(ExitCode::SUCCESS);
    }

    let json_path = summary_dir.join("leaderboard_v6_superloss.json");
    let stamp = match compiled_utc {
        Some(s) => s,
        None if check => {
            let existing = std::fs::read_to_string(&json_path)
                .map_err(|e| format!("{}: {e}", json_path.display()))?;
            let doc =
                json::parse(&existing).map_err(|e| format!("{}: {e}", json_path.display()))?;
            doc.at("compiled_utc").py_str()
        }
        None => utc_timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        ),
    };
    let out = leaderboard::compile(&entries, formula, &stamp);
    let summary = format!(
        "{} entries ({} ranked, {} pending_rescore, {} real_human)",
        out.count("n_entries"),
        out.count("n_ranked"),
        out.count("n_pending_rescore"),
        out.count("n_real_human")
    );

    if check {
        let mut files = vec![
            (json_path, &out.json),
            (summary_dir.join("leaderboard_v6_superloss.csv"), &out.csv),
            (
                summary_dir.join("leaderboard_v6_superloss.md"),
                &out.markdown,
            ),
        ];
        if let Some(dir) = &paper_dir {
            files.push((dir.join("v6_superloss_table.tex"), &out.tex_table));
            files.push((dir.join("v6_economics_table.tex"), &out.tex_economics));
            files.push((dir.join("v6_superloss_macros.tex"), &out.tex_macros));
        }
        let stale: Vec<String> = files
            .iter()
            .filter(|(path, want)| std::fs::read_to_string(path).ok().as_ref() != Some(*want))
            .map(|(path, _)| path.display().to_string())
            .collect();
        if !stale.is_empty() {
            eprintln!("[validate_benchmarks_v6] FAIL: compiled outputs are out of date:");
            for path in &stale {
                eprintln!("  - {path}");
            }
            return Ok(ExitCode::from(1));
        }
        println!(
            "[validate_benchmarks_v6] PASS: validated {summary}; compiled outputs are up to date."
        );
        return Ok(ExitCode::SUCCESS);
    }

    out.write(&summary_dir, paper_dir.as_deref())
        .map_err(|e| format!("writing outputs: {e}"))?;
    let tex = if paper_dir.is_some() {
        " + LaTeX (VSix)"
    } else {
        " (paper TeX skipped)"
    };
    println!("[validate_benchmarks_v6] PASS: validated {summary} & compiled JSON/CSV/MD{tex}.");
    Ok(ExitCode::SUCCESS)
}
