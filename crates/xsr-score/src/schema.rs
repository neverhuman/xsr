//! A small JSON Schema (draft 2020-12) validator for the receipt schema.
//!
//! It implements exactly the keywords `benchmarks/v6/schema/*.schema.json`
//! uses. Compiling a schema that contains any other keyword is an error: a
//! constraint this code does not understand must never be silently skipped.

use crate::json::{py_repr_str, Value};

/// Keywords that carry no constraint.
const ANNOTATIONS: &[&str] = &[
    "$schema",
    "$id",
    "title",
    "description",
    "$comment",
    "examples",
    "default",
];

/// One violation: where (dotted path, `<root>` for the document) and what.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaViolation {
    pub path: String,
    pub message: String,
}

/// A compiled schema node.
#[derive(Debug, Clone)]
pub struct Schema {
    types: Option<Vec<String>>,
    required: Vec<String>,
    properties: Vec<(String, Schema)>,
    additional_properties: Option<bool>,
    enumeration: Option<Vec<Value>>,
    constant: Option<Value>,
    pattern: Option<Pattern>,
    minimum: Option<f64>,
    maximum: Option<f64>,
    exclusive_minimum: Option<f64>,
    items: Option<Box<Schema>>,
    min_items: Option<usize>,
    max_items: Option<usize>,
    min_length: Option<usize>,
}

fn err<T>(at: &str, message: &str) -> Result<T, String> {
    Err(format!("schema {at}: {message}"))
}

impl Schema {
    /// Compile a schema document. Fails on any unsupported keyword or malformed constraint.
    pub fn compile(doc: &Value) -> Result<Self, String> {
        Self::compile_at(doc, "#")
    }

    fn compile_at(doc: &Value, at: &str) -> Result<Self, String> {
        let Some(members) = doc.as_object() else {
            return err(at, "a schema must be an object");
        };
        let mut s = Schema {
            types: None,
            required: Vec::new(),
            properties: Vec::new(),
            additional_properties: None,
            enumeration: None,
            constant: None,
            pattern: None,
            minimum: None,
            maximum: None,
            exclusive_minimum: None,
            items: None,
            min_items: None,
            max_items: None,
            min_length: None,
        };
        for (key, v) in members {
            let here = format!("{at}/{key}");
            match key.as_str() {
                k if ANNOTATIONS.contains(&k) => {}
                "type" => {
                    let names: Vec<String> = match v {
                        Value::Str(one) => vec![one.clone()],
                        Value::Array(many) => many
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect(),
                        _ => return err(&here, "must be a string or an array of strings"),
                    };
                    for n in &names {
                        if ![
                            "object", "array", "string", "number", "integer", "boolean", "null",
                        ]
                        .contains(&n.as_str())
                        {
                            return err(&here, "unknown type name");
                        }
                    }
                    if names.is_empty() {
                        return err(&here, "must name at least one type");
                    }
                    s.types = Some(names);
                }
                "required" => {
                    let Some(items) = v.as_array() else {
                        return err(&here, "must be an array");
                    };
                    s.required = items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect();
                    if s.required.len() != items.len() {
                        return err(&here, "must hold strings only");
                    }
                }
                "properties" => {
                    let Some(props) = v.as_object() else {
                        return err(&here, "must be an object");
                    };
                    for (name, sub) in props {
                        s.properties.push((
                            name.clone(),
                            Self::compile_at(sub, &format!("{here}/{name}"))?,
                        ));
                    }
                }
                "additionalProperties" => match v {
                    Value::Bool(b) => s.additional_properties = Some(*b),
                    _ => return err(&here, "only true/false is supported"),
                },
                "enum" => match v.as_array() {
                    Some(items) => s.enumeration = Some(items.to_vec()),
                    None => return err(&here, "must be an array"),
                },
                "const" => s.constant = Some(v.clone()),
                "pattern" => match v.as_str() {
                    Some(src) => {
                        s.pattern =
                            Some(Pattern::compile(src).map_err(|e| format!("schema {here}: {e}"))?)
                    }
                    None => return err(&here, "must be a string"),
                },
                "minimum" | "maximum" | "exclusiveMinimum" => {
                    let Some(n) = v.as_f64() else {
                        return err(&here, "must be a number");
                    };
                    match key.as_str() {
                        "minimum" => s.minimum = Some(n),
                        "maximum" => s.maximum = Some(n),
                        _ => s.exclusive_minimum = Some(n),
                    }
                }
                "items" => s.items = Some(Box::new(Self::compile_at(v, &here)?)),
                "minItems" | "maxItems" | "minLength" => {
                    let n = match v.as_int() {
                        Some(n) if n >= 0 => n as usize,
                        _ => return err(&here, "must be a non-negative integer"),
                    };
                    match key.as_str() {
                        "minItems" => s.min_items = Some(n),
                        "maxItems" => s.max_items = Some(n),
                        _ => s.min_length = Some(n),
                    }
                }
                _ => return err(&here, "keyword is not supported by this validator"),
            }
        }
        Ok(s)
    }

    /// Names of the properties declared at this node.
    pub fn property_names(&self) -> impl Iterator<Item = &str> {
        self.properties.iter().map(|(k, _)| k.as_str())
    }

    /// All violations in `instance`, in document order.
    #[must_use]
    pub fn validate(&self, instance: &Value) -> Vec<SchemaViolation> {
        let mut out = Vec::new();
        self.check(instance, &mut Vec::new(), &mut out);
        out
    }

    fn check(&self, v: &Value, path: &mut Vec<String>, out: &mut Vec<SchemaViolation>) {
        let mut report = |message: String| {
            let path = if path.is_empty() {
                "<root>".to_owned()
            } else {
                path.join(".")
            };
            out.push(SchemaViolation { path, message });
        };

        if let Some(types) = &self.types {
            if !types.iter().any(|t| has_type(v, t)) {
                let names: Vec<String> = types.iter().map(|t| py_repr_str(t)).collect();
                report(format!(
                    "{} is not of type {}",
                    v.py_repr(),
                    names.join(", ")
                ));
            }
        }
        if let Some(options) = &self.enumeration {
            if !options.iter().any(|o| json_equal(o, v)) {
                report(format!(
                    "{} is not one of {}",
                    v.py_repr(),
                    Value::Array(options.clone()).py_repr()
                ));
            }
        }
        if let Some(constant) = &self.constant {
            if !json_equal(constant, v) {
                report(format!("{} was expected", constant.py_repr()));
            }
        }
        if let Some(n) = v.as_f64() {
            // Comparisons are written so that NaN violates none of them, as in the reference validator;
            // non-finite numbers are rejected separately, with the field named.
            if self.minimum.is_some_and(|m| n < m) {
                report(format!(
                    "{} is less than the minimum of {}",
                    v.py_repr(),
                    num_repr(self.minimum)
                ));
            }
            if self.maximum.is_some_and(|m| n > m) {
                report(format!(
                    "{} is greater than the maximum of {}",
                    v.py_repr(),
                    num_repr(self.maximum)
                ));
            }
            if self.exclusive_minimum.is_some_and(|m| n <= m) {
                report(format!(
                    "{} is less than or equal to the minimum of {}",
                    v.py_repr(),
                    num_repr(self.exclusive_minimum)
                ));
            }
        }
        if let Value::Str(text) = v {
            if self.min_length.is_some_and(|m| text.chars().count() < m) {
                report(format!("{} is too short", v.py_repr()));
            }
            if let Some(p) = &self.pattern {
                if !p.is_match(text) {
                    report(format!(
                        "{} does not match {}",
                        v.py_repr(),
                        py_repr_str(&p.source)
                    ));
                }
            }
        }
        if let Value::Array(items) = v {
            if self.min_items.is_some_and(|m| items.len() < m) {
                report(format!("{} is too short", v.py_repr()));
            }
            if self.max_items.is_some_and(|m| items.len() > m) {
                report(format!("{} is too long", v.py_repr()));
            }
        }
        if let Value::Object(members) = v {
            for key in &self.required {
                if !members.iter().any(|(k, _)| k == key) {
                    report(format!("{} is a required property", py_repr_str(key)));
                }
            }
            if self.additional_properties == Some(false) {
                let mut extra: Vec<&str> = members
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .filter(|k| !self.properties.iter().any(|(p, _)| p == k))
                    .collect();
                if !extra.is_empty() {
                    extra.sort_unstable();
                    let names: Vec<String> = extra.iter().map(|k| py_repr_str(k)).collect();
                    let verb = if extra.len() == 1 { "was" } else { "were" };
                    report(format!(
                        "Additional properties are not allowed ({} {verb} unexpected)",
                        names.join(", ")
                    ));
                }
            }
        }

        // Children last, so a node's own violations precede those of its members.
        if let (Value::Array(items), Some(schema)) = (v, &self.items) {
            for (i, item) in items.iter().enumerate() {
                path.push(i.to_string());
                schema.check(item, path, out);
                path.pop();
            }
        }
        if let Value::Object(members) = v {
            for (key, schema) in &self.properties {
                if let Some((_, member)) = members.iter().find(|(k, _)| k == key) {
                    path.push(key.clone());
                    schema.check(member, path, out);
                    path.pop();
                }
            }
        }
    }
}

fn num_repr(n: Option<f64>) -> String {
    match n {
        Some(n) if n.fract() == 0.0 && n.abs() < 1e15 => format!("{}", n as i64),
        Some(n) => crate::pyfmt::float_repr(n),
        None => String::new(),
    }
}

fn has_type(v: &Value, name: &str) -> bool {
    match name {
        "object" => matches!(v, Value::Object(_)),
        "array" => matches!(v, Value::Array(_)),
        "string" => matches!(v, Value::Str(_)),
        "boolean" => matches!(v, Value::Bool(_)),
        "null" => matches!(v, Value::Null),
        "number" => matches!(v, Value::Int(_) | Value::Float(_)),
        // Since draft 6 a float with a zero fractional part is an integer.
        "integer" => match v {
            Value::Int(_) => true,
            Value::Float(f) => f.is_finite() && f.fract() == 0.0,
            _ => false,
        },
        _ => false,
    }
}

/// JSON Schema equality: numbers compare by value, booleans are not numbers,
/// object key order is irrelevant.
#[must_use]
pub fn json_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => {
            a.as_f64() == b.as_f64()
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_equal(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, p)| b.get(k).is_some_and(|q| json_equal(p, q)))
        }
        _ => false,
    }
}

/// The regular-expression subset the receipt schema needs: optional `^`, a
/// sequence of literals and character classes with `+ * ? {n} {n,} {n,m}`,
/// optional `$`. Anything else is a compile error.
///
/// `$` matches only at the very end of the string. (Python's `re`, which the
/// original validator used, also lets `$` match before one trailing newline;
/// an identifier or digest that ends in a newline is not one, so this
/// implementation refuses it.)
#[derive(Debug, Clone)]
pub struct Pattern {
    source: String,
    anchored_start: bool,
    anchored_end: bool,
    atoms: Vec<Atom>,
}

#[derive(Debug, Clone)]
struct Atom {
    set: CharSet,
    min: usize,
    max: Option<usize>,
}

#[derive(Debug, Clone)]
struct CharSet {
    negated: bool,
    ranges: Vec<(char, char)>,
}

impl CharSet {
    fn contains(&self, c: char) -> bool {
        self.ranges.iter().any(|(lo, hi)| *lo <= c && c <= *hi) != self.negated
    }
}

impl Pattern {
    /// Compile `source`, refusing syntax outside the supported subset.
    pub fn compile(source: &str) -> Result<Self, String> {
        let chars: Vec<char> = source.chars().collect();
        let mut i = 0;
        let anchored_start = chars.first() == Some(&'^');
        if anchored_start {
            i = 1;
        }
        let mut end = chars.len();
        let anchored_end = end > i && chars[end - 1] == '$' && (end < 2 || chars[end - 2] != '\\');
        if anchored_end {
            end -= 1;
        }
        let unsupported = |what: char| format!("pattern {source:?}: unsupported syntax {what:?}");
        let mut atoms = Vec::new();
        while i < end {
            let set = match chars[i] {
                '[' => {
                    i += 1;
                    let negated = i < end && chars[i] == '^';
                    if negated {
                        i += 1;
                    }
                    let mut ranges = Vec::new();
                    let mut closed = false;
                    while i < end {
                        let mut c = chars[i];
                        if c == ']' && !ranges.is_empty() {
                            closed = true;
                            i += 1;
                            break;
                        }
                        if c == '\\' {
                            i += 1;
                            c = *chars
                                .get(i)
                                .filter(|_| i < end)
                                .ok_or_else(|| unsupported('\\'))?;
                            if c.is_ascii_alphanumeric() {
                                return Err(unsupported(c));
                            }
                        }
                        if i + 2 < end && chars[i + 1] == '-' && chars[i + 2] != ']' {
                            let hi = chars[i + 2];
                            if hi == '\\' || hi < c {
                                return Err(unsupported('-'));
                            }
                            ranges.push((c, hi));
                            i += 3;
                        } else {
                            ranges.push((c, c));
                            i += 1;
                        }
                    }
                    if !closed {
                        return Err(unsupported('['));
                    }
                    CharSet { negated, ranges }
                }
                '\\' => {
                    i += 1;
                    let c = *chars
                        .get(i)
                        .filter(|_| i < end)
                        .ok_or_else(|| unsupported('\\'))?;
                    if c.is_ascii_alphanumeric() {
                        return Err(unsupported(c));
                    }
                    i += 1;
                    CharSet {
                        negated: false,
                        ranges: vec![(c, c)],
                    }
                }
                c @ ('(' | ')' | '|' | '.' | '^' | '$' | '+' | '*' | '?' | '{' | '}' | ']') => {
                    return Err(unsupported(c));
                }
                c => {
                    i += 1;
                    CharSet {
                        negated: false,
                        ranges: vec![(c, c)],
                    }
                }
            };
            let (mut min, mut max) = (1, Some(1));
            if i < end {
                match chars[i] {
                    '+' => {
                        (min, max) = (1, None);
                        i += 1;
                    }
                    '*' => {
                        (min, max) = (0, None);
                        i += 1;
                    }
                    '?' => {
                        (min, max) = (0, Some(1));
                        i += 1;
                    }
                    '{' => {
                        let close = (i..end)
                            .find(|&j| chars[j] == '}')
                            .ok_or_else(|| unsupported('{'))?;
                        let body: String = chars[i + 1..close].iter().collect();
                        let parse = |t: &str| t.parse::<usize>().map_err(|_| unsupported('{'));
                        (min, max) = match body.split_once(',') {
                            None => {
                                let n = parse(&body)?;
                                (n, Some(n))
                            }
                            Some((lo, "")) => (parse(lo)?, None),
                            Some((lo, hi)) => (parse(lo)?, Some(parse(hi)?)),
                        };
                        if max.is_some_and(|m| m < min) {
                            return Err(unsupported('{'));
                        }
                        i = close + 1;
                    }
                    _ => {}
                }
                if i < end && matches!(chars[i], '?' | '+') {
                    return Err(unsupported(chars[i]));
                }
            }
            atoms.push(Atom { set, min, max });
        }
        Ok(Self {
            source: source.to_owned(),
            anchored_start,
            anchored_end,
            atoms,
        })
    }

    /// `re.search(pattern, text) is not None`, with the `$` rule described on the type.
    #[must_use]
    pub fn is_match(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        let last_start = if self.anchored_start { 0 } else { chars.len() };
        (0..=last_start).any(|start| self.match_from(&chars, start, 0))
    }

    fn match_from(&self, text: &[char], pos: usize, atom: usize) -> bool {
        let Some(a) = self.atoms.get(atom) else {
            return !self.anchored_end || pos == text.len();
        };
        let mut count = 0;
        while a.max.is_none_or(|m| count < m)
            && text.get(pos + count).is_some_and(|c| a.set.contains(*c))
        {
            count += 1;
        }
        // Greedy with backtracking; the patterns involved are short and unambiguous.
        (a.min..=count)
            .rev()
            .any(|taken| self.match_from(text, pos + taken, atom + 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;

    #[test]
    fn patterns_used_by_the_receipt_schema() {
        let id = Pattern::compile("^[a-z0-9_]+$").expect("compile");
        assert!(id.is_match("kokoro_82m"));
        for bad in ["", "Kokoro", "a-b", "a b", "a\n", "é"] {
            assert!(!id.is_match(bad), "{bad:?}");
        }
        let sha = Pattern::compile("^[a-f0-9]{64}$").expect("compile");
        assert!(sha.is_match(&"a1".repeat(32)));
        assert!(!sha.is_match(&"a1".repeat(31)));
        assert!(!sha.is_match(&"a1".repeat(33)));
        assert!(!sha.is_match(&"A1".repeat(32)));
        // Unanchored patterns search, as JSON Schema specifies.
        assert!(Pattern::compile("b{2,3}c?")
            .expect("compile")
            .is_match("abbbd"));
        assert!(!Pattern::compile("^b+$").expect("compile").is_match("abb"));
        for unsupported in ["(a|b)", "a.b", "\\d+", "[a-", "a{2", "a+?", "a{3,1}"] {
            assert!(
                Pattern::compile(unsupported).is_err(),
                "{unsupported:?} must be refused"
            );
        }
    }

    #[test]
    fn unsupported_keywords_fail_closed() {
        let doc =
            parse(r#"{"type": "object", "properties": {"a": {"anyOf": [{"type": "string"}]}}}"#)
                .expect("parse");
        let e = Schema::compile(&doc).expect_err("anyOf is not implemented");
        assert!(e.contains("#/properties/a/anyOf"), "{e}");
    }

    #[test]
    fn reports_each_kind_of_violation_with_its_path() {
        let schema = parse(
            r#"{"type": "object", "additionalProperties": false, "required": ["id", "n", "tags"],
                "properties": {
                  "id": {"type": "string", "pattern": "^[a-z]+$", "minLength": 2},
                  "n": {"type": "integer", "minimum": 1, "maximum": 10},
                  "x": {"type": ["number", "null"], "exclusiveMinimum": 0},
                  "kind": {"enum": ["a", "b"]},
                  "flag": {"const": true},
                  "tags": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}}"#,
        )
        .expect("parse");
        let schema = Schema::compile(&schema).expect("compile");

        let good = parse(
            r#"{"id": "ab", "n": 3.0, "x": null, "kind": "b", "flag": true, "tags": [1, 2.5]}"#,
        )
        .expect("parse");
        assert_eq!(schema.validate(&good), vec![]);

        let bad = parse(
            r#"{"id": "A", "n": 11, "x": 0, "kind": "c", "flag": 1, "tags": [1, "t", 3], "extra": 0, "more": 0}"#,
        )
        .expect("parse");
        let got: Vec<(String, String)> = schema
            .validate(&bad)
            .into_iter()
            .map(|v| (v.path, v.message))
            .collect();
        let want = [
            (
                "<root>",
                "Additional properties are not allowed ('extra', 'more' were unexpected)",
            ),
            ("id", "'A' is too short"),
            ("id", "'A' does not match '^[a-z]+$'"),
            ("n", "11 is greater than the maximum of 10"),
            ("x", "0 is less than or equal to the minimum of 0"),
            ("kind", "'c' is not one of ['a', 'b']"),
            ("flag", "True was expected"),
            ("tags", "[1, 't', 3] is too long"),
            ("tags.1", "'t' is not of type 'number'"),
        ];
        let want: Vec<(String, String)> = want
            .iter()
            .map(|(p, m)| ((*p).to_owned(), (*m).to_owned()))
            .collect();
        assert_eq!(got, want);

        let missing = parse(r#"{"n": true}"#).expect("parse");
        let got: Vec<String> = schema
            .validate(&missing)
            .into_iter()
            .map(|v| format!("{}: {}", v.path, v.message))
            .collect();
        assert_eq!(
            got,
            [
                "<root>: 'id' is a required property",
                "<root>: 'tags' is a required property",
                "n: True is not of type 'integer'",
            ]
        );
    }
}
