//! An order-preserving JSON value with CPython-compatible reading and writing.
//!
//! Receipts and the leaderboard are compared byte for byte against files the
//! Python tooling wrote, so this module keeps what Python's `json` keeps:
//! integer versus float identity, key insertion order, `repr(float)` number
//! text, `ensure_ascii` escapes, and the exact `indent=2` layout.

use std::fmt::Write as _;

use crate::pyfmt::float_repr;

/// A JSON value. Objects keep insertion order, like a Python `dict`.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

/// Shared `null`, returned by lookups that miss.
pub static NULL: Value = Value::Null;

impl Value {
    /// `dict.get(key)`: the member, or `None` when absent or when `self` is not an object.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Member lookup that treats "absent" and "not an object" as `null`.
    #[must_use]
    pub fn at(&self, key: &str) -> &Value {
        self.get(key).unwrap_or(&NULL)
    }

    /// Nested lookup, `null` on any miss.
    #[must_use]
    pub fn path(&self, keys: &[&str]) -> &Value {
        keys.iter().fold(self, |v, k| v.at(k))
    }

    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    #[must_use]
    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(members) => Some(members),
            _ => None,
        }
    }

    /// The value as an `i64` when it is a JSON integer (Python `int`, not `bool`).
    #[must_use]
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// The value as `f64` when it is a JSON number. Booleans are not numbers here.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Mutable member lookup.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        match self {
            Value::Object(members) => members.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// `del dict[key]`: remove a member, returning it if it existed.
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        match self {
            Value::Object(members) => {
                let idx = members.iter().position(|(k, _)| k == key)?;
                Some(members.remove(idx).1)
            }
            _ => None,
        }
    }

    /// `dict[key] = value`: replace in place when the key exists, append otherwise.
    pub fn set(&mut self, key: &str, value: Value) {
        if let Value::Object(members) = self {
            if let Some(slot) = members.iter_mut().find(|(k, _)| k == key) {
                slot.1 = value;
            } else {
                members.push((key.to_owned(), value));
            }
        }
    }

    /// `json.dumps(v, sort_keys=True, separators=(",", ":"))`.
    #[must_use]
    pub fn dumps_canonical(&self) -> String {
        let mut out = String::new();
        write_value(&mut out, self, Layout::Compact { sort_keys: true }, 0);
        out
    }

    /// `json.dumps(v, indent=2)`.
    #[must_use]
    pub fn dumps_indent2(&self) -> String {
        let mut out = String::new();
        write_value(&mut out, self, Layout::Indent(2), 0);
        out
    }

    /// `str(v)` as an f-string renders it: strings bare, everything else as `repr`.
    #[must_use]
    pub fn py_str(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            other => other.py_repr(),
        }
    }

    /// `repr(v)` of the Python object `json.loads` would have produced.
    #[must_use]
    pub fn py_repr(&self) -> String {
        match self {
            Value::Null => "None".to_owned(),
            Value::Bool(true) => "True".to_owned(),
            Value::Bool(false) => "False".to_owned(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => float_repr(*f),
            Value::Str(s) => py_repr_str(s),
            Value::Array(items) => {
                let parts: Vec<String> = items.iter().map(Value::py_repr).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Object(members) => {
                let parts: Vec<String> = members
                    .iter()
                    .map(|(k, v)| format!("{}: {}", py_repr_str(k), v.py_repr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
}

/// `repr(s)` for a Python `str`.
#[must_use]
pub fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[derive(Clone, Copy)]
enum Layout {
    Compact { sort_keys: bool },
    Indent(usize),
}

fn write_value(out: &mut String, v: &Value, layout: Layout, depth: usize) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) => {
            if f.is_nan() {
                out.push_str("NaN");
            } else if f.is_infinite() {
                out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" });
            } else {
                out.push_str(&float_repr(*f));
            }
        }
        Value::Str(s) => write_string(out, s),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                separator(out, layout, depth + 1, i == 0);
                write_value(out, item, layout, depth + 1);
            }
            closer(out, layout, depth);
            out.push(']');
        }
        Value::Object(members) => {
            if members.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut order: Vec<&(String, Value)> = members.iter().collect();
            if matches!(layout, Layout::Compact { sort_keys: true }) {
                order.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (i, (k, item)) in order.into_iter().enumerate() {
                separator(out, layout, depth + 1, i == 0);
                write_string(out, k);
                out.push_str(match layout {
                    Layout::Compact { .. } => ":",
                    Layout::Indent(_) => ": ",
                });
                write_value(out, item, layout, depth + 1);
            }
            closer(out, layout, depth);
            out.push('}');
        }
    }
}

fn separator(out: &mut String, layout: Layout, depth: usize, first: bool) {
    if !first {
        out.push(',');
    }
    if let Layout::Indent(width) = layout {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', width * depth));
    }
}

fn closer(out: &mut String, layout: Layout, depth: usize) {
    if let Layout::Indent(width) = layout {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', width * depth));
    }
}

/// A JSON string literal with `ensure_ascii=True` escaping.
fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e && (c as u32) != 0x7f => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A parse failure with the byte offset where it was detected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub offset: usize,
    pub message: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (byte {})", self.message, self.offset)
    }
}

impl std::error::Error for ParseError {}

/// Parse a JSON document the way `json.loads` does, including the non-standard
/// `NaN`, `Infinity` and `-Infinity` literals (the validator rejects those
/// values itself, with a message that names the field).
pub fn parse(text: &str) -> Result<Value, ParseError> {
    let mut p = Parser {
        src: text.as_bytes(),
        pos: 0,
        depth: 0,
    };
    p.skip_ws();
    let v = p.value()?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(p.err("extra data after the JSON document"));
    }
    Ok(v)
}

const MAX_DEPTH: usize = 128;

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    fn err(&self, message: &str) -> ParseError {
        ParseError {
            offset: self.pos,
            message: message.to_owned(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, literal: &str) -> bool {
        if self.src[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<Value, ParseError> {
        match self.peek() {
            None => Err(self.err("unexpected end of input")),
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.string().map(Value::Str),
            Some(b'n') if self.eat("null") => Ok(Value::Null),
            Some(b't') if self.eat("true") => Ok(Value::Bool(true)),
            Some(b'f') if self.eat("false") => Ok(Value::Bool(false)),
            Some(b'N') if self.eat("NaN") => Ok(Value::Float(f64::NAN)),
            Some(b'I') if self.eat("Infinity") => Ok(Value::Float(f64::INFINITY)),
            Some(b'-') if self.eat("-Infinity") => Ok(Value::Float(f64::NEG_INFINITY)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(self.err("unexpected character")),
        }
    }

    fn nested<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("nesting too deep"));
        }
        let out = f(self);
        self.depth -= 1;
        out
    }

    fn object(&mut self) -> Result<Value, ParseError> {
        self.nested(|p| {
            p.pos += 1;
            let mut out = Value::Object(Vec::new());
            p.skip_ws();
            if p.peek() == Some(b'}') {
                p.pos += 1;
                return Ok(out);
            }
            loop {
                p.skip_ws();
                if p.peek() != Some(b'"') {
                    return Err(p.err("expected a string key"));
                }
                let key = p.string()?;
                p.skip_ws();
                if p.peek() != Some(b':') {
                    return Err(p.err("expected ':'"));
                }
                p.pos += 1;
                p.skip_ws();
                let v = p.value()?;
                // A repeated key keeps its first position and its last value, as a dict does.
                out.set(&key, v);
                p.skip_ws();
                match p.peek() {
                    Some(b',') => p.pos += 1,
                    Some(b'}') => {
                        p.pos += 1;
                        return Ok(out);
                    }
                    _ => return Err(p.err("expected ',' or '}'")),
                }
            }
        })
    }

    fn array(&mut self) -> Result<Value, ParseError> {
        self.nested(|p| {
            p.pos += 1;
            let mut items = Vec::new();
            p.skip_ws();
            if p.peek() == Some(b']') {
                p.pos += 1;
                return Ok(Value::Array(items));
            }
            loop {
                p.skip_ws();
                items.push(p.value()?);
                p.skip_ws();
                match p.peek() {
                    Some(b',') => p.pos += 1,
                    Some(b']') => {
                        p.pos += 1;
                        return Ok(Value::Array(items));
                    }
                    _ => return Err(p.err("expected ',' or ']'")),
                }
            }
        })
    }

    fn hex4(&mut self) -> Result<u32, ParseError> {
        let digits = self
            .src
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.err("truncated \\u escape"))?;
        let text = std::str::from_utf8(digits).map_err(|_| self.err("invalid \\u escape"))?;
        if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(self.err("invalid \\u escape"));
        }
        let code = u32::from_str_radix(text, 16).map_err(|_| self.err("invalid \\u escape"))?;
        self.pos += 4;
        Ok(code)
    }

    fn string(&mut self) -> Result<String, ParseError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            // The input is a `&str`, and the scan only stops on ASCII bytes, so this slice is valid UTF-8.
            out.push_str(
                std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| self.err("invalid UTF-8"))?,
            );
            match self.peek() {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code) && self.eat("\\u") {
                                let low = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&low) {
                                    return Err(self.err("unpaired surrogate in \\u escape"));
                                }
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            }
                            out.push(
                                char::from_u32(code)
                                    .ok_or_else(|| self.err("unpaired surrogate in \\u escape"))?,
                            );
                        }
                        _ => return Err(self.err("invalid escape")),
                    }
                }
                Some(_) => return Err(self.err("control character in string")),
            }
        }
    }

    fn number(&mut self) -> Result<Value, ParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid number"))?;
        if is_float {
            text.parse()
                .map(Value::Float)
                .map_err(|_| self.err("invalid number"))
        } else {
            // Python keeps arbitrary-precision integers; no receipt field needs more than 64 bits.
            text.parse()
                .map(Value::Int)
                .map_err(|_| self.err("integer does not fit in 64 bits"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_like_python() {
        let src = r#"{"b": 1, "a": [1.0, 2, -0.0, 1e-05, 1e+16, true, null], "s": "é\n\"/\u0007\ud83d\ude00", "o": {}, "l": []}"#;
        let v = parse(src).expect("parse");
        // json.dumps(json.loads(src), sort_keys=True, separators=(",", ":")) in CPython 3.12.
        assert_eq!(
            v.dumps_canonical(),
            r#"{"a":[1.0,2,-0.0,1e-05,1e+16,true,null],"b":1,"l":[],"o":{},"s":"\u00e9\n\"/\u0007\ud83d\ude00"}"#
        );
        // json.dumps(json.loads(src), indent=2)
        let want = "{\n  \"b\": 1,\n  \"a\": [\n    1.0,\n    2,\n    -0.0,\n    1e-05,\n    1e+16,\n    true,\n    null\n  ],\n  \"s\": \"\\u00e9\\n\\\"/\\u0007\\ud83d\\ude00\",\n  \"o\": {},\n  \"l\": []\n}";
        assert_eq!(v.dumps_indent2(), want);
    }

    #[test]
    fn keeps_int_float_identity_and_key_order() {
        let v = parse(r#"{"z": 100, "y": 100.0, "z": 3}"#).expect("parse");
        assert_eq!(v.at("z"), &Value::Int(3));
        assert_eq!(v.at("y"), &Value::Float(100.0));
        assert_eq!(v.dumps_canonical(), r#"{"y":100.0,"z":3}"#);
        assert_eq!(v.dumps_indent2(), "{\n  \"z\": 3,\n  \"y\": 100.0\n}");
    }

    #[test]
    fn accepts_python_non_finite_literals_and_rejects_garbage() {
        let v = parse("[NaN, Infinity, -Infinity]").expect("parse");
        let items = v.as_array().expect("array");
        assert!(items[0].as_f64().is_some_and(f64::is_nan));
        assert_eq!(items[1].as_f64(), Some(f64::INFINITY));
        assert_eq!(items[2].as_f64(), Some(f64::NEG_INFINITY));
        for bad in [
            "",
            "{",
            "[1,]",
            "{\"a\":1,}",
            "01",
            "1.",
            "\"a\nb\"",
            "nul",
            "[1] 2",
            "{'a': 1}",
            "\"\\ud800\"",
        ] {
            assert!(parse(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn python_repr_of_values() {
        let v = parse(r#"{"a": ["x", "it's", 1, 2.5, null, true], "b": "q\"'"}"#).expect("parse");
        assert_eq!(
            v.py_repr(),
            r#"{'a': ['x', "it's", 1, 2.5, None, True], 'b': 'q"\''}"#
        );
        assert_eq!(Value::Str("plain".into()).py_str(), "plain");
        assert_eq!(Value::Float(3.0).py_str(), "3.0");
    }
}
