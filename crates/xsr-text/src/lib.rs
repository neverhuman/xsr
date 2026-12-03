//! Pure-Rust deterministic English text normalizer & MFA-lexicon + rule fallback G2P.
//! 100% parity with `python/xsr/xsr/g2p.py`.

use std::collections::HashMap;
use std::path::Path;

use xsr_core::XsrError;

pub const PAD_ID: usize = 0;
pub const SIL_ID: usize = 1;
pub const SP_SHORT_ID: usize = 2;
pub const SP_LONG_ID: usize = 3;
pub const BOS_ID: usize = 4;
pub const EOS_ID: usize = 5;
pub const VOCAB_SIZE: usize = 76;

pub const SYMBOLS: [&str; VOCAB_SIZE] = [
    "<pad>",
    "<sil>",
    "<sp_short>",
    "<sp_long>",
    "<bos>",
    "<eos>",
    "AA0",
    "AA1",
    "AA2",
    "AE0",
    "AE1",
    "AE2",
    "AH0",
    "AH1",
    "AH2",
    "AO0",
    "AO1",
    "AO2",
    "AW0",
    "AW1",
    "AW2",
    "AY0",
    "AY1",
    "AY2",
    "B",
    "CH",
    "D",
    "DH",
    "EH0",
    "EH1",
    "EH2",
    "ER0",
    "ER1",
    "ER2",
    "EY0",
    "EY1",
    "EY2",
    "F",
    "G",
    "HH",
    "IH0",
    "IH1",
    "IH2",
    "IY0",
    "IY1",
    "IY2",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW0",
    "OW1",
    "OW2",
    "OY0",
    "OY1",
    "OY2",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH0",
    "UH1",
    "UH2",
    "UW0",
    "UW1",
    "UW2",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
    "spn",
];

const ONES: [&str; 20] = [
    "ZERO",
    "ONE",
    "TWO",
    "THREE",
    "FOUR",
    "FIVE",
    "SIX",
    "SEVEN",
    "EIGHT",
    "NINE",
    "TEN",
    "ELEVEN",
    "TWELVE",
    "THIRTEEN",
    "FOURTEEN",
    "FIFTEEN",
    "SIXTEEN",
    "SEVENTEEN",
    "EIGHTEEN",
    "NINETEEN",
];
const TENS: [&str; 10] = [
    "", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY",
];

fn sym_id(s: &str) -> Option<usize> {
    SYMBOLS.iter().position(|&x| x == s)
}

pub fn int_to_words(n: u64) -> String {
    if n < 20 {
        ONES[n as usize].to_string()
    } else if n < 100 {
        let (t, r) = (n / 10, n % 10);
        if r == 0 {
            TENS[t as usize].to_string()
        } else {
            format!("{} {}", TENS[t as usize], ONES[r as usize])
        }
    } else if n < 1000 {
        let (h, r) = (n / 100, n % 100);
        if r == 0 {
            format!("{} HUNDRED", ONES[h as usize])
        } else {
            format!("{} HUNDRED {}", ONES[h as usize], int_to_words(r))
        }
    } else if n < 1_000_000 {
        let (th, r) = (n / 1000, n % 1000);
        if r == 0 {
            format!("{} THOUSAND", int_to_words(th))
        } else {
            format!("{} THOUSAND {}", int_to_words(th), int_to_words(r))
        }
    } else if n < 1_000_000_000 {
        let (m, r) = (n / 1_000_000, n % 1_000_000);
        if r == 0 {
            format!("{} MILLION", int_to_words(m))
        } else {
            format!("{} MILLION {}", int_to_words(m), int_to_words(r))
        }
    } else {
        n.to_string()
            .chars()
            .filter_map(|c| c.to_digit(10).map(|d| ONES[d as usize]))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn expand_abbrev(u: &str) -> Option<&'static str> {
    match u {
        "MR" => Some("MISTER"),
        "MRS" => Some("MISSUS"),
        "MS" => Some("MIZ"),
        "DR" => Some("DOCTOR"),
        "ST" => Some("SAINT"),
        "JR" => Some("JUNIOR"),
        "SR" => Some("SENIOR"),
        "PROF" => Some("PROFESSOR"),
        "VS" => Some("VERSUS"),
        "ETC" => Some("ET CETERA"),
        _ => None,
    }
}

pub fn normalize_text_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < n && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            if i + 1 < n && chars[i] == '\'' && chars[i + 1].is_ascii_alphabetic() {
                i += 1;
                while i < n && chars[i].is_ascii_alphabetic() {
                    i += 1;
                }
            }
            let word: String = chars[start..i]
                .iter()
                .collect::<String>()
                .to_ascii_uppercase();
            if let Some(exp) = expand_abbrev(&word) {
                for p in exp.split_whitespace() {
                    out.push(p.to_string());
                }
            } else {
                out.push(word);
            }
        } else if c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            if let Ok(v) = s.parse::<u64>() {
                for p in int_to_words(v).split_whitespace() {
                    out.push(p.to_string());
                }
            }
        } else if matches!(c, '.' | '!' | '?') {
            out.push(".".to_string());
            i += 1;
        } else if matches!(c, ',' | ';' | ':' | '-' | '—') {
            out.push(",".to_string());
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

const DIGRAPHS: [(&str, &[&str]); 29] = [
    ("TION", &["SH", "AH0", "N"]),
    ("SION", &["ZH", "AH0", "N"]),
    ("IGHT", &["AY1", "T"]),
    ("OUGH", &["OW1"]),
    ("TCH", &["CH"]),
    ("DGE", &["JH"]),
    ("SH", &["SH"]),
    ("CH", &["CH"]),
    ("TH", &["TH"]),
    ("PH", &["F"]),
    ("WH", &["W"]),
    ("NG", &["NG"]),
    ("CK", &["K"]),
    ("QU", &["K", "W"]),
    ("EE", &["IY1"]),
    ("EA", &["IY1"]),
    ("OO", &["UW1"]),
    ("AI", &["EY1"]),
    ("AY", &["EY1"]),
    ("OI", &["OY1"]),
    ("OY", &["OY1"]),
    ("OU", &["AW1"]),
    ("OW", &["OW1"]),
    ("AU", &["AO1"]),
    ("AW", &["AO1"]),
    ("AR", &["AA1", "R"]),
    ("ER", &["ER0"]),
    ("IR", &["ER1"]),
    ("OR", &["AO1", "R"]),
];

fn char_phones(c: u8) -> &'static [&'static str] {
    match c {
        b'A' => &["AE1"],
        b'B' => &["B"],
        b'C' => &["K"],
        b'D' => &["D"],
        b'E' => &["EH1"],
        b'F' => &["F"],
        b'G' => &["G"],
        b'H' => &["HH"],
        b'I' => &["IH1"],
        b'J' => &["JH"],
        b'K' => &["K"],
        b'L' => &["L"],
        b'M' => &["M"],
        b'N' => &["N"],
        b'O' => &["AA1"],
        b'P' => &["P"],
        b'Q' => &["K"],
        b'R' => &["R"],
        b'S' => &["S"],
        b'T' => &["T"],
        b'U' => &["AH1"],
        b'V' => &["V"],
        b'W' => &["W"],
        b'X' => &["K", "S"],
        b'Y' => &["Y"],
        b'Z' => &["Z"],
        _ => &[],
    }
}

pub fn fallback_g2p_word(word: &str) -> Vec<usize> {
    let clean: String = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    let b = clean.as_bytes();
    let n = b.len();
    let mut phones: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < n {
        if i == n - 1 && b[i] == b'E' && n > 2 && !phones.is_empty() {
            i += 1;
            continue;
        }
        let rest = &clean[i..];
        let mut matched = false;
        if rest.starts_with("UR") {
            phones.push("ER1");
            i += 2;
            matched = true;
        } else {
            for &(pat, ps) in &DIGRAPHS {
                if rest.starts_with(pat) {
                    phones.extend_from_slice(ps);
                    i += pat.len();
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            if i + 1 < n && b[i] == b[i + 1] && !matches!(b[i], b'A' | b'E' | b'I' | b'O' | b'U') {
                i += 1;
                continue;
            }
            phones.extend_from_slice(char_phones(b[i]));
            i += 1;
        }
    }
    phones.into_iter().filter_map(sym_id).collect()
}

#[derive(Debug, Clone, Default)]
pub struct LexiconG2P {
    lex: HashMap<String, Vec<usize>>,
}

impl LexiconG2P {
    pub fn from_tsv(path: &Path) -> Result<Self, XsrError> {
        let mut lex = HashMap::new();
        if path.exists() {
            let content = std::fs::read_to_string(path)?;
            for line in content.lines() {
                let l = line.trim();
                if l.is_empty() || l.starts_with('#') {
                    continue;
                }
                if let Some((word, pstr)) = l.split_once('\t') {
                    let ids: Vec<usize> = pstr.split_whitespace().filter_map(sym_id).collect();
                    if !ids.is_empty() {
                        lex.insert(word.to_string(), ids);
                    }
                }
            }
        }
        Ok(Self { lex })
    }

    pub fn len(&self) -> usize {
        self.lex.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lex.is_empty()
    }

    pub fn encode(&self, text: &str, add_edge_sil: bool) -> Vec<usize> {
        let toks = normalize_text_tokens(text);
        let mut out = Vec::new();
        if add_edge_sil {
            out.push(SIL_ID);
        }
        for tok in toks {
            if tok == "," {
                if !matches!(
                    out.last(),
                    None | Some(&SIL_ID) | Some(&SP_SHORT_ID) | Some(&SP_LONG_ID)
                ) {
                    out.push(SP_SHORT_ID);
                }
            } else if tok == "." {
                if !matches!(
                    out.last(),
                    None | Some(&SIL_ID) | Some(&SP_SHORT_ID) | Some(&SP_LONG_ID)
                ) {
                    out.push(SP_LONG_ID);
                }
            } else if let Some(ids) = self.lex.get(&tok) {
                out.extend_from_slice(ids);
            } else {
                out.extend(fallback_g2p_word(&tok));
            }
        }
        if add_edge_sil && out.last() != Some(&SIL_ID) {
            out.push(SIL_ID);
        }
        out
    }

    pub fn encode_token(&self, tok: &str, out: &mut Vec<usize>, last: &mut Option<usize>) {
        if tok == "," {
            if !matches!(
                *last,
                None | Some(SIL_ID) | Some(SP_SHORT_ID) | Some(SP_LONG_ID)
            ) {
                out.push(SP_SHORT_ID);
                *last = Some(SP_SHORT_ID);
            }
        } else if tok == "." {
            if !matches!(
                *last,
                None | Some(SIL_ID) | Some(SP_SHORT_ID) | Some(SP_LONG_ID)
            ) {
                out.push(SP_LONG_ID);
                *last = Some(SP_LONG_ID);
            }
        } else if let Some(ids) = self.lex.get(tok) {
            out.extend_from_slice(ids);
            if let Some(&l) = ids.last() {
                *last = Some(l);
            }
        } else {
            let ids = fallback_g2p_word(tok);
            out.extend_from_slice(&ids);
            if let Some(&l) = ids.last() {
                *last = Some(l);
            }
        }
    }
}

/// Incremental UTF-8 text buffer for true LLM token-by-token streaming.
///
/// Guarantees 100% token-for-token equivalence with batch `LexiconG2P::encode(full_text, true)`
/// regardless of how arbitrarily the input text is sliced across `push()` calls.
#[derive(Debug, Clone, Default)]
pub struct IncrementalTextBuffer {
    pending: String,
    emitted_open_sil: bool,
    last_emitted: Option<usize>,
    finished: bool,
}

impl IncrementalTextBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a streaming text delta and return newly committed phoneme token IDs.
    pub fn push(&mut self, delta: &str, g2p: &LexiconG2P) -> Vec<usize> {
        if self.finished || delta.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(delta);
        let mut split_at = 0usize;
        for (idx, ch) in self.pending.char_indices() {
            if !ch.is_ascii_alphanumeric() && ch != '\'' {
                split_at = idx + ch.len_utf8();
            }
        }
        if split_at == 0 {
            return Vec::new();
        }
        let committed: String = self.pending.drain(..split_at).collect();
        let mut out = Vec::new();
        if !self.emitted_open_sil {
            out.push(SIL_ID);
            self.emitted_open_sil = true;
            self.last_emitted = Some(SIL_ID);
        }
        for tok in normalize_text_tokens(&committed) {
            g2p.encode_token(&tok, &mut out, &mut self.last_emitted);
        }
        out
    }

    /// Flush any remaining trailing word and emit closing `<sil>`.
    pub fn finish(&mut self, g2p: &LexiconG2P) -> Vec<usize> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.emitted_open_sil {
            out.push(SIL_ID);
            self.emitted_open_sil = true;
            self.last_emitted = Some(SIL_ID);
        }
        if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            for tok in normalize_text_tokens(&rem) {
                g2p.encode_token(&tok, &mut out, &mut self.last_emitted);
            }
        }
        if self.last_emitted != Some(SIL_ID) {
            out.push(SIL_ID);
            self.last_emitted = Some(SIL_ID);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_matches_python_spec() {
        let toks = normalize_text_tokens("Dr. Smith paid 42 dollars, then left!");
        assert_eq!(
            toks,
            vec![
                "DOCTOR", ".", "SMITH", "PAID", "FORTY", "TWO", "DOLLARS", ",", "THEN", "LEFT", "."
            ]
        );
        let g2p = LexiconG2P::default();
        let ids = g2p.encode("Hello, world!", true);
        assert_eq!(ids[0], SIL_ID);
        assert_eq!(ids.last().copied(), Some(SIL_ID));
        assert!(ids.contains(&SP_SHORT_ID));
        assert!(ids.contains(&SP_LONG_ID));
    }

    #[test]
    fn incremental_text_buffer_matches_batch_for_any_slice_size() {
        let g2p = LexiconG2P::default();
        let text = "Dr. Smith paid 42 dollars, didn't he? Yes, in 2026!";
        let expected = g2p.encode(text, true);
        for step in [1usize, 2, 3, 5, 7, 13, 64] {
            let mut buf = IncrementalTextBuffer::new();
            let mut got = Vec::new();
            for ch in text.as_bytes().chunks(step) {
                let s = std::str::from_utf8(ch).expect("ascii");
                got.extend(buf.push(s, &g2p));
            }
            got.extend(buf.finish(&g2p));
            assert_eq!(got, expected, "mismatch for slice step={step}");
        }
    }
}
