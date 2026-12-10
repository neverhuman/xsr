//! The v6 Super-Loss formula as hashed data.
//!
//! A formula version is one JSON file under `benchmarks/v6/formula/`. It holds
//! two hashed parts:
//!
//! * `spec` — weights, anchors, pinned judges and the required inputs, exactly
//!   the dictionary the original Python validator hashed. Its SHA-256 is the
//!   `formula_version_sha256` that every receipt records.
//! * `graph` — how each term is computed from the inputs and anchors, and how
//!   terms combine. Its SHA-256 (`term_graph_sha256`) binds the arithmetic,
//!   which the spec hash alone does not.
//!
//! The evaluator below knows five operations and nothing about any particular
//! version, so a new formula version is a new data file, not new code. Loading
//! fails closed on any mismatch between the file, its hashes and the operations
//! this build implements.

use std::sync::OnceLock;

use sha2::{Digest, Sha256};

use crate::json::{self, Value};
use crate::pyfmt;

/// Formula file layout version understood by this build.
pub const FORMULA_FILE_SCHEMA: &str = "xsr.superloss_formula/v1";

/// `xsr.hpl_v6_superloss/v2`, embedded so the binary cannot drift from the repository copy.
pub const V2_JSON: &str =
    include_str!("../../../benchmarks/v6/formula/xsr.hpl_v6_superloss.v2.json");
/// Spec hash of `/v2` as frozen by `benchmarks/v6/validate_benchmarks.py` at `6b87cd3`.
pub const V2_SPEC_SHA256: &str = "a6197d19ef238a59cd0e8ad5881e53b83268f0513442f8c730aa33c027408b2e";
/// Term-graph hash of `/v2`.
pub const V2_GRAPH_SHA256: &str =
    "c2af3177d0f8728042109917ee25843b50ef990258dc2478063229c4b04b0af4";

/// `xsr.hpl_v6_superloss/v3`, embedded like `/v2`.
pub const V3_JSON: &str =
    include_str!("../../../benchmarks/v6/formula/xsr.hpl_v6_superloss.v3.json");
/// Spec hash of `/v3` as frozen by `benchmarks/v6/validate_benchmarks.py`.
pub const V3_SPEC_SHA256: &str = "2265d628c72a6663f21816614190674dd846212f5d69408c78b64153b34df959";
/// Term-graph hash of `/v3`.
pub const V3_GRAPH_SHA256: &str =
    "2f893dab1cd4e40dc2a2682e043cc4a065c93daae9065b57c680244b97af8ca8";

const ARITHMETIC: &str = "ieee754_binary64_operations_in_written_order";
const COMPOSITE_SUM: &str = "neumaier_compensated_cpython312_builtin_sum_in_term_order";
const COMPOSITE_ROUNDING: &str = "correctly_rounded_half_even_cpython_round";
const COMPOSITE_RAW_TERM: &str = "weights[term] * expr";
const HELDOUT_SUM: &str = "left_fold_in_listed_order";
const HELDOUT_DIVISOR: &str = "neumaier_sum_of_listed_term_weights";

/// The operations this build implements, with the definition each formula file must repeat verbatim.
const OPS: &[(&str, &str)] = &[
    ("hinge_above", "max(0.0, (x - floor) / scale)"),
    ("hinge_below", "max(0.0, (ceiling - x) / scale)"),
    ("band", "(max(0.0, lo - x) + max(0.0, x - hi)) / scale"),
    ("relu", "max(0.0, x)"),
    ("mix", "w1 * e1 + w2 * e2 + ..., left to right"),
];

/// Why a formula file was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormulaError(pub String);

impl std::fmt::Display for FormulaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "formula: {}", self.0)
    }
}

impl std::error::Error for FormulaError {}

fn bad<T>(message: impl Into<String>) -> Result<T, FormulaError> {
    Err(FormulaError(message.into()))
}

/// Lower-case hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Python's `max(0.0, y)`: `y` only when it is strictly greater than zero.
fn clamp0(y: f64) -> f64 {
    if y > 0.0 {
        y
    } else {
        0.0
    }
}

/// One measured input, addressed as `<receipt section>.<field>`.
#[derive(Debug, Clone, PartialEq)]
struct Input {
    section: String,
    key: String,
}

#[derive(Debug, Clone, PartialEq)]
enum Expr {
    HingeAbove {
        x: Input,
        floor: f64,
        scale: f64,
    },
    HingeBelow {
        x: Input,
        ceiling: f64,
        scale: f64,
    },
    Band {
        x: Input,
        lo: f64,
        hi: f64,
        scale: f64,
    },
    Relu {
        x: Input,
    },
    Mix(Vec<(f64, Expr)>),
}

impl Expr {
    fn inputs<'a>(&'a self, out: &mut Vec<&'a Input>) {
        match self {
            Expr::HingeAbove { x, .. }
            | Expr::HingeBelow { x, .. }
            | Expr::Band { x, .. }
            | Expr::Relu { x } => {
                out.push(x);
            }
            Expr::Mix(parts) => parts.iter().for_each(|(_, e)| e.inputs(out)),
        }
    }

    /// `None` when an input is missing, not a number, or not finite.
    fn eval(&self, metrics: &Value) -> Option<f64> {
        Some(match self {
            Expr::HingeAbove { x, floor, scale } => {
                clamp0((read_input(metrics, x)? - floor) / scale)
            }
            Expr::HingeBelow { x, ceiling, scale } => {
                clamp0((ceiling - read_input(metrics, x)?) / scale)
            }
            Expr::Band { x, lo, hi, scale } => {
                let v = read_input(metrics, x)?;
                (clamp0(lo - v) + clamp0(v - hi)) / scale
            }
            Expr::Relu { x } => clamp0(read_input(metrics, x)?),
            Expr::Mix(parts) => {
                let mut acc: Option<f64> = None;
                for (weight, expr) in parts {
                    let part = weight * expr.eval(metrics)?;
                    acc = Some(match acc {
                        Some(a) => a + part,
                        None => part,
                    });
                }
                acc?
            }
        })
    }
}

/// `metrics.get(section, metrics).get(key)` as a finite float.
///
/// Stricter than the Python original in one respect: only JSON numbers count.
/// Python's `float(v)` would also take `true` or the string `"3.5"`; the
/// receipt schema rejects both, and a second implementation should not score them.
fn read_input(metrics: &Value, input: &Input) -> Option<f64> {
    let section = metrics.get(&input.section).unwrap_or(metrics);
    section.get(&input.key)?.as_f64().filter(|v| v.is_finite())
}

#[derive(Debug, Clone, PartialEq)]
struct Term {
    name: String,
    weight: f64,
    expr: Expr,
}

/// The composite and its per-term breakdown, already rounded as receipts store them.
#[derive(Debug, Clone, PartialEq)]
pub struct Composite {
    pub score: f64,
    /// `(term name, rounded weighted term)` in formula order.
    pub terms: Vec<(String, f64)>,
}

/// A loaded, hash-verified formula version.
#[derive(Debug, Clone, PartialEq)]
pub struct Formula {
    version: String,
    spec_sha256: String,
    graph_sha256: String,
    spec: Value,
    terms: Vec<Term>,
    round_ndigits: usize,
    term_round_ndigits: usize,
    heldout: Vec<usize>,
    heldout_divisor: f64,
    heldout_round_ndigits: usize,
}

impl Formula {
    /// Parse and verify a formula file.
    pub fn from_json(text: &str) -> Result<Self, FormulaError> {
        let doc = json::parse(text).map_err(|e| FormulaError(format!("not valid JSON: {e}")))?;
        if doc.at("schema_version").as_str() != Some(FORMULA_FILE_SCHEMA) {
            return bad(format!("schema_version must be {FORMULA_FILE_SCHEMA:?}"));
        }
        let version = req_str(&doc, "formula_version")?;
        let spec = doc.at("spec").clone();
        let graph = doc.at("graph");
        if !spec.is_object() || !graph.is_object() {
            return bad("`spec` and `graph` must be objects");
        }

        let spec_sha256 = sha256_hex(spec.dumps_canonical().as_bytes());
        if doc.at("formula_version_sha256").as_str() != Some(&spec_sha256) {
            return bad(format!(
                "formula_version_sha256 does not match the spec (computed {spec_sha256})"
            ));
        }
        let graph_sha256 = sha256_hex(graph.dumps_canonical().as_bytes());
        if doc.at("term_graph_sha256").as_str() != Some(&graph_sha256) {
            return bad(format!(
                "term_graph_sha256 does not match the graph (computed {graph_sha256})"
            ));
        }
        if spec.at("formula_version").as_str() != Some(&version) {
            return bad("spec.formula_version differs from formula_version");
        }

        if graph.at("arithmetic").as_str() != Some(ARITHMETIC) {
            return bad("unsupported graph.arithmetic");
        }
        let ops = graph
            .at("ops")
            .as_object()
            .ok_or_else(|| FormulaError("graph.ops must be an object".into()))?;
        for (name, definition) in ops {
            let known = OPS.iter().find(|(n, _)| n == name).map(|(_, d)| *d);
            if known.is_none() || definition.as_str() != known {
                return bad(format!(
                    "graph.ops.{name} is not an operation this build implements"
                ));
            }
        }

        let anchors = spec.at("anchors");
        let weights = spec
            .at("weights")
            .as_object()
            .ok_or_else(|| FormulaError("spec.weights must be an object".into()))?;
        let term_nodes = graph
            .at("terms")
            .as_array()
            .ok_or_else(|| FormulaError("graph.terms must be an array".into()))?;
        if term_nodes.len() != weights.len() {
            return bad("graph.terms and spec.weights list different terms");
        }
        let mut terms = Vec::with_capacity(weights.len());
        for ((name, weight), node) in weights.iter().zip(term_nodes) {
            // The composite sums terms in `spec.weights` order, so the graph must list them identically.
            if node.at("term").as_str() != Some(name) {
                return bad(format!("graph.terms is out of order at {name}"));
            }
            let weight = weight.as_f64().filter(|w| w.is_finite() && *w >= 0.0);
            let weight = weight
                .ok_or_else(|| FormulaError(format!("weight of {name} must be a number >= 0")))?;
            let expr = parse_expr(node.at("expr"), anchors, ops, 0)?;
            terms.push(Term {
                name: name.clone(),
                weight,
                expr,
            });
        }

        // Every input the graph reads must be declared in the spec, and vice versa.
        let mut used: Vec<&Input> = Vec::new();
        terms.iter().for_each(|t| t.expr.inputs(&mut used));
        let mut used_keys: Vec<&str> = used.iter().map(|i| i.key.as_str()).collect();
        used_keys.sort_unstable();
        used_keys.dedup();
        let mut declared: Vec<&str> = spec
            .at("required_inputs")
            .as_array()
            .ok_or_else(|| FormulaError("spec.required_inputs must be an array".into()))?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        declared.sort_unstable();
        if used_keys != declared {
            return bad("graph inputs differ from spec.required_inputs");
        }

        let composite = graph.at("composite");
        if composite.at("raw_term").as_str() != Some(COMPOSITE_RAW_TERM)
            || composite.at("sum").as_str() != Some(COMPOSITE_SUM)
            || composite.at("rounding").as_str() != Some(COMPOSITE_ROUNDING)
            || composite.at("clamp_min").as_f64() != Some(0.0)
        {
            return bad("unsupported graph.composite rule");
        }
        let round_ndigits = req_ndigits(composite, "round_ndigits")?;
        let term_round_ndigits = req_ndigits(composite, "term_breakdown_round_ndigits")?;

        let held = graph.at("heldout");
        if held.at("sum").as_str() != Some(HELDOUT_SUM)
            || held.at("divisor").as_str() != Some(HELDOUT_DIVISOR)
            || held.at("clamp_min").as_f64() != Some(0.0)
        {
            return bad("unsupported graph.heldout rule");
        }
        if held.at("terms") != spec.at("heldout_terms") {
            return bad("graph.heldout.terms differs from spec.heldout_terms");
        }
        let mut heldout = Vec::new();
        for name in held.at("terms").as_array().unwrap_or(&[]) {
            let idx = terms
                .iter()
                .position(|t| Some(t.name.as_str()) == name.as_str());
            heldout.push(
                idx.ok_or_else(|| FormulaError("heldout term is not a formula term".into()))?,
            );
        }
        if heldout.is_empty() {
            return bad("graph.heldout.terms is empty");
        }
        let heldout_divisor = pyfmt::sum(heldout.iter().map(|&i| terms[i].weight));
        if heldout_divisor.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return bad("held-out weights sum to zero");
        }
        let heldout_round_ndigits = req_ndigits(held, "round_ndigits")?;

        Ok(Self {
            version,
            spec_sha256,
            graph_sha256,
            spec,
            terms,
            round_ndigits,
            term_round_ndigits,
            heldout,
            heldout_divisor,
            heldout_round_ndigits,
        })
    }

    /// Load an embedded formula file and hold it to the hashes pinned in this source file.
    fn embedded(text: &str, spec_sha256: &str, graph_sha256: &str) -> Formula {
        match Formula::from_json(text) {
            Ok(f) if f.spec_sha256 == spec_sha256 && f.graph_sha256 == graph_sha256 => f,
            Ok(f) => panic!(
                "embedded formula {} does not match its pinned hashes",
                f.version
            ),
            Err(e) => panic!("embedded formula is invalid: {e}"),
        }
    }

    /// The embedded `/v2` formula. Superseded by `/v3`; kept because receipts that have not been
    /// rescored yet still name it (see [`Formula::legacy_pending`]).
    ///
    /// # Panics
    /// Only if the embedded file is corrupt, which the crate's tests rule out.
    #[must_use]
    pub fn v2() -> &'static Formula {
        static CELL: OnceLock<Formula> = OnceLock::new();
        CELL.get_or_init(|| Self::embedded(V2_JSON, V2_SPEC_SHA256, V2_GRAPH_SHA256))
    }

    /// The embedded `/v3` formula.
    ///
    /// # Panics
    /// Only if the embedded file is corrupt, which the crate's tests rule out.
    #[must_use]
    pub fn v3() -> &'static Formula {
        static CELL: OnceLock<Formula> = OnceLock::new();
        CELL.get_or_init(|| Self::embedded(V3_JSON, V3_SPEC_SHA256, V3_GRAPH_SHA256))
    }

    /// The formula version new receipts must carry.
    #[must_use]
    pub fn current() -> &'static Formula {
        Self::v3()
    }

    /// Superseded versions that a receipt still waiting for its rescore may name, with the exact
    /// hash each was frozen at. A ranked receipt may never name one of these.
    #[must_use]
    pub fn legacy_pending() -> [&'static Formula; 1] {
        [Self::v2()]
    }

    /// For example `xsr.hpl_v6_superloss/v2`.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// SHA-256 of the canonical spec: the value receipts record as `formula_version_sha256`.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.spec_sha256
    }

    /// SHA-256 of the canonical term graph.
    #[must_use]
    pub fn graph_sha256(&self) -> &str {
        &self.graph_sha256
    }

    /// The hashed spec object, in its original key order.
    #[must_use]
    pub fn spec(&self) -> &Value {
        &self.spec
    }

    /// Term names in formula order.
    pub fn term_names(&self) -> impl Iterator<Item = &str> {
        self.terms.iter().map(|t| t.name.as_str())
    }

    /// Weight of a term, if it exists.
    #[must_use]
    pub fn weight(&self, term: &str) -> Option<f64> {
        self.terms.iter().find(|t| t.name == term).map(|t| t.weight)
    }

    /// The composite and term breakdown, or `None` when any required input is
    /// missing or non-finite. An unmeasured term is never scored as zero.
    ///
    /// `metrics` is either a receipt's `v6_super_loss`-style object holding
    /// `tier_a_common_band` and `perceptual` sections, or a flat object.
    #[must_use]
    pub fn composite(&self, metrics: &Value) -> Option<Composite> {
        let mut raw = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            raw.push(term.weight * term.expr.eval(metrics)?);
        }
        let score =
            pyfmt::round_ndigits(clamp0(pyfmt::sum(raw.iter().copied())), self.round_ndigits);
        let terms = self
            .terms
            .iter()
            .zip(&raw)
            .map(|(t, v)| {
                (
                    t.name.clone(),
                    pyfmt::round_ndigits(clamp0(*v), self.term_round_ndigits),
                )
            })
            .collect();
        Some(Composite { score, terms })
    }

    /// The held-out sub-score: the listed terms only, renormalised by their
    /// weights. Needs only those terms' inputs.
    #[must_use]
    pub fn heldout(&self, metrics: &Value) -> Option<f64> {
        let mut acc: Option<f64> = None;
        for &i in &self.heldout {
            let term = &self.terms[i];
            let part = term.weight * term.expr.eval(metrics)?;
            acc = Some(match acc {
                Some(a) => a + part,
                None => part,
            });
        }
        Some(pyfmt::round_ndigits(
            clamp0(acc? / self.heldout_divisor),
            self.heldout_round_ndigits,
        ))
    }
}

fn req_str(v: &Value, key: &str) -> Result<String, FormulaError> {
    v.at(key)
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| FormulaError(format!("{key} must be a string")))
}

fn req_ndigits(v: &Value, key: &str) -> Result<usize, FormulaError> {
    match v.at(key).as_int() {
        Some(n @ 0..=15) => Ok(n as usize),
        _ => bad(format!("{key} must be an integer in 0..=15")),
    }
}

/// A constant: `{"anchor": "<name>"}` resolved against `spec.anchors`.
fn constant(node: &Value, anchors: &Value) -> Result<f64, FormulaError> {
    let name = node
        .at("anchor")
        .as_str()
        .ok_or_else(|| FormulaError("constant must be {\"anchor\": name}".into()))?;
    anchors
        .at(name)
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| FormulaError(format!("spec.anchors.{name} must be a finite number")))
}

/// A positive divisor.
fn scale(node: &Value, anchors: &Value) -> Result<f64, FormulaError> {
    let v = constant(node, anchors)?;
    if v > 0.0 {
        Ok(v)
    } else {
        bad("a scale must be greater than zero")
    }
}

fn input(node: &Value) -> Result<Input, FormulaError> {
    let name = node
        .at("input")
        .as_str()
        .ok_or_else(|| FormulaError("x must be {\"input\": name}".into()))?;
    match name.split_once('.') {
        Some((section, key)) if !section.is_empty() && !key.is_empty() && !key.contains('.') => {
            Ok(Input {
                section: section.to_owned(),
                key: key.to_owned(),
            })
        }
        _ => bad(format!("input {name:?} must be <section>.<field>")),
    }
}

fn parse_expr(
    node: &Value,
    anchors: &Value,
    ops: &[(String, Value)],
    depth: usize,
) -> Result<Expr, FormulaError> {
    if depth > 4 {
        return bad("expression nested too deeply");
    }
    let op = node
        .at("op")
        .as_str()
        .ok_or_else(|| FormulaError("expression needs an `op`".into()))?;
    if !ops.iter().any(|(name, _)| name == op) {
        return bad(format!("operation {op:?} is not declared in graph.ops"));
    }
    Ok(match op {
        "hinge_above" => Expr::HingeAbove {
            x: input(node.at("x"))?,
            floor: constant(node.at("floor"), anchors)?,
            scale: scale(node.at("scale"), anchors)?,
        },
        "hinge_below" => Expr::HingeBelow {
            x: input(node.at("x"))?,
            ceiling: constant(node.at("ceiling"), anchors)?,
            scale: scale(node.at("scale"), anchors)?,
        },
        "band" => {
            let (lo, hi) = (
                constant(node.at("lo"), anchors)?,
                constant(node.at("hi"), anchors)?,
            );
            if lo > hi {
                return bad("band has lo > hi");
            }
            Expr::Band {
                x: input(node.at("x"))?,
                lo,
                hi,
                scale: scale(node.at("scale"), anchors)?,
            }
        }
        "relu" => Expr::Relu {
            x: input(node.at("x"))?,
        },
        "mix" => {
            let parts = node.at("parts").as_array().filter(|p| !p.is_empty());
            let parts =
                parts.ok_or_else(|| FormulaError("mix needs a non-empty `parts` array".into()))?;
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                out.push((
                    constant(part.at("weight"), anchors)?,
                    parse_expr(part.at("expr"), anchors, ops, depth + 1)?,
                ));
            }
            Expr::Mix(out)
        }
        other => return bad(format!("operation {other:?} is not implemented")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics(pairs: &[(&str, &str, f64)]) -> Value {
        let mut ta = Value::Object(Vec::new());
        let mut pc = Value::Object(Vec::new());
        for (section, key, v) in pairs {
            let target = if *section == "tier_a_common_band" {
                &mut ta
            } else {
                &mut pc
            };
            target.set(key, Value::Float(*v));
        }
        Value::Object(vec![
            ("tier_a_common_band".into(), ta),
            ("perceptual".into(), pc),
        ])
    }

    const TA: &str = "tier_a_common_band";
    const PC: &str = "perceptual";

    fn human_like() -> Vec<(&'static str, &'static str, f64)> {
        vec![
            (TA, "max_tile_8pc_hop_sweep_pct", 30.0),
            (TA, "max_env_prom_db_60_250hz", 1.5),
            (TA, "max_clock_s_hop_sweep", 0.02),
            (TA, "pct_joint_coupling_dist", 0.0),
            (TA, "psht_periodicity_2_4k", 0.30),
            (TA, "midband_cepstral_sharpness", 4.0),
            (TA, "glottal_lpr_kurtosis_dist", 0.0),
            (TA, "fric_erb_dist", 0.0),
            (TA, "tract_slope_dist", 0.0),
            (PC, "utmos22_mean", 4.4),
            (PC, "wer_pct", 2.0),
        ]
    }

    #[test]
    fn embedded_v2_matches_the_frozen_python_hash() {
        let f = Formula::v2();
        assert_eq!(f.version(), "xsr.hpl_v6_superloss/v2");
        assert_eq!(f.sha256(), V2_SPEC_SHA256);
        assert_eq!(f.graph_sha256(), V2_GRAPH_SHA256);
        // Python hashed a 2,100-byte canonical string.
        assert_eq!(f.spec().dumps_canonical().len(), 2100);
        assert_eq!(f.term_names().count(), 10);
        let total = pyfmt::sum(f.term_names().filter_map(|t| f.weight(t)));
        assert!((total - 1.0).abs() < 1e-12, "weights sum to {total}");
        assert_eq!(
            f.heldout_divisor.to_bits(),
            0.410_000_000_000_000_03_f64.to_bits()
        );
    }

    #[test]
    fn embedded_v3_matches_the_frozen_python_hash() {
        let f = Formula::v3();
        assert_eq!(f.version(), "xsr.hpl_v6_superloss/v3");
        assert_eq!(f.sha256(), V3_SPEC_SHA256);
        assert_eq!(f.graph_sha256(), V3_GRAPH_SHA256);
        assert_eq!(f.term_names().count(), 11);
        let total = pyfmt::sum(f.term_names().filter_map(|t| f.weight(t)));
        assert!((total - 1.0).abs() < 1e-12, "weights sum to {total}");
        assert_eq!(f.heldout_divisor.to_bits(), 0.38_f64.to_bits());
        assert_eq!(Formula::current().sha256(), V3_SPEC_SHA256);
        assert!(Formula::legacy_pending()
            .iter()
            .all(|old| old.sha256() != Formula::current().sha256()));
    }

    #[test]
    fn v3_scores_each_pillar_as_written() {
        let f = Formula::v3();
        let human = [
            (TA, "max_tile_8pc_hop_sweep_pct", 30.0),
            (TA, "max_env_prom_db_60_250hz", 1.5),
            (TA, "max_clock_s_hop_sweep", 0.02),
            (TA, "glottal_micro_dist", 0.0),
            (TA, "onset_rise20_ms_med", 2.0),
            (TA, "onset_pre_echo_db_med", -0.5),
            (TA, "pct_bandpass_dist", 0.0),
            (TA, "psht_periodicity_2_4k", 0.3),
            (TA, "midband_cepstral_sharpness", 4.0),
            (TA, "fric_erb_dist", 0.0),
            (TA, "mod_gt_12_5hz_share", 0.11),
            (PC, "utmos22_mean", 4.4),
            (PC, "wer_pct", 2.0),
        ];
        let c = f.composite(&metrics(&human)).expect("all inputs present");
        assert_eq!(c.score, 0.0);
        assert_eq!(f.heldout(&metrics(&human)), Some(0.0));

        // One scale above each onset ceiling: 0.08 * (0.60 * 1 + 0.40 * 1).
        let mut slow = human;
        slow[4].2 = 2.5003 + 0.9732;
        slow[5].2 = 1.1357 + 1.6069;
        let c = f.composite(&metrics(&slow)).expect("all inputs present");
        assert_eq!(c.score, 0.08);
        // The onset term is not part of the held-out sub-score.
        assert_eq!(f.heldout(&metrics(&slow)), Some(0.0));

        // Modulation share one band-width below the band: 0.08 * 0.45 * 1.
        let mut flat = human;
        flat[10].2 = 0.0883 - 0.0519;
        let c = f.composite(&metrics(&flat)).expect("all inputs present");
        assert_eq!(c.score, 0.036);

        // WER one scale above its floor: 0.14 in the composite, 0.14 / 0.38 held out.
        let mut garbled = human;
        garbled[12].2 = 8.5;
        let c = f.composite(&metrics(&garbled)).expect("all inputs present");
        assert_eq!(c.score, 0.14);
        assert_eq!(f.heldout(&metrics(&garbled)), Some(0.3684));
    }

    #[test]
    fn inside_every_human_band_scores_zero() {
        let f = Formula::v2();
        let m = metrics(&human_like());
        let c = f.composite(&m).expect("all inputs present");
        assert_eq!(c.score, 0.0);
        assert!(c.terms.iter().all(|(_, v)| *v == 0.0));
        assert_eq!(f.heldout(&m), Some(0.0));
    }

    #[test]
    fn missing_or_non_finite_input_is_never_scored() {
        let f = Formula::v2();
        let full = human_like();
        for skip in 0..full.len() {
            let mut partial = full.clone();
            let (_, key, _) = partial.remove(skip);
            let m = metrics(&partial);
            assert!(
                f.composite(&m).is_none(),
                "missing {key} must not be ranked"
            );
            let in_heldout = matches!(
                key,
                "max_tile_8pc_hop_sweep_pct" | "utmos22_mean" | "wer_pct"
            );
            assert_eq!(
                f.heldout(&m).is_none(),
                in_heldout,
                "held-out with {key} missing"
            );
        }
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut m = full.clone();
            m[3].2 = poison;
            assert!(f.composite(&metrics(&m)).is_none());
        }
        // null, a string or a boolean in place of a number is "missing", not zero.
        let mut m = metrics(&full);
        if let Value::Object(sections) = &mut m {
            sections[1].1.set("wer_pct", Value::Str("2.0".into()));
        }
        assert!(f.composite(&m).is_none());
    }

    #[test]
    fn each_term_matches_its_python_expression() {
        let f = Formula::v2();
        let mut m = human_like();
        m[0].2 = 46.98; // tile: (46.98 - 36.98) / 20 = 0.5 -> 0.18 * 0.5
        m[9].2 = 3.55; // utmos: (4.35 - 3.55) / 0.8 = 1.0 -> 0.09
        m[10].2 = 8.5; // wer: (8.5 - 3.5) / 5 = 1.0 -> 0.14
        m[4].2 = 0.45; // psht above the band: 0.55 * (0.45 - 0.39) / 0.2
        m[5].2 = 2.70; // sharpness below the floor: 0.45 * (3.4 - 2.7) / 1.4
        let c = f.composite(&metrics(&m)).expect("scored");
        let term = |name: &str| c.terms.iter().find(|(n, _)| n == name).map(|(_, v)| *v);
        assert_eq!(term("term_tile"), Some(0.09));
        assert_eq!(term("term_utmos"), Some(0.09));
        assert_eq!(term("term_wer"), Some(0.14));
        assert_eq!(term("term_midband_clarity"), Some(0.0273));
        assert_eq!(c.score, 0.3473);
        // (0.09 + 0.09 + 0.14) / 0.41000000000000003
        assert_eq!(f.heldout(&metrics(&m)), Some(0.7805));
    }

    #[test]
    fn flat_metrics_are_accepted_like_the_python_fallback() {
        let f = Formula::v2();
        let mut flat = Value::Object(Vec::new());
        for (_, key, v) in human_like() {
            flat.set(key, Value::Float(v));
        }
        flat.set("wer_pct", Value::Int(9)); // integers are numbers too
        let c = f.composite(&flat).expect("scored");
        assert_eq!(c.score, 0.154);
    }

    #[test]
    fn tampering_is_refused() {
        // A changed weight breaks the spec hash.
        let edited = V2_JSON.replace("\"term_wer\": 0.14", "\"term_wer\": 0.15");
        assert_ne!(edited, V2_JSON);
        assert!(Formula::from_json(&edited).is_err());
        // A changed operation breaks the graph hash.
        let edited = V2_JSON.replacen("\"op\": \"hinge_above\"", "\"op\": \"relu\"", 1);
        assert_ne!(edited, V2_JSON);
        assert!(Formula::from_json(&edited).is_err());
        // Re-hashing a graph that uses an unknown operation still fails: the build must implement it.
        let mut doc = json::parse(V2_JSON).expect("parse");
        let mut graph = doc.at("graph").clone();
        let mut ops = graph.at("ops").clone();
        ops.set("square", Value::Str("x * x".into()));
        graph.set("ops", ops);
        doc.set(
            "term_graph_sha256",
            Value::Str(sha256_hex(graph.dumps_canonical().as_bytes())),
        );
        doc.set("graph", graph);
        let err = Formula::from_json(&doc.dumps_indent2()).expect_err("unknown op");
        assert!(err.0.contains("square"), "{err}");
    }
}
