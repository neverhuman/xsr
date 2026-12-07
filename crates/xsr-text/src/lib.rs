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
pub const QUESTION_ID: usize = VOCAB_SIZE;
pub const EXCLAMATION_ID: usize = VOCAB_SIZE + 1;
pub const PROSODY_VOCAB_SIZE: usize = VOCAB_SIZE + 2;

pub fn phone_symbol(id: usize) -> Option<&'static str> {
    match id {
        QUESTION_ID => Some("<question>"),
        EXCLAMATION_ID => Some("<exclamation>"),
        _ => SYMBOLS.get(id).copied(),
    }
}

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
const ORD_ONES: [&str; 20] = [
    "ZEROTH",
    "FIRST",
    "SECOND",
    "THIRD",
    "FOURTH",
    "FIFTH",
    "SIXTH",
    "SEVENTH",
    "EIGHTH",
    "NINTH",
    "TENTH",
    "ELEVENTH",
    "TWELFTH",
    "THIRTEENTH",
    "FOURTEENTH",
    "FIFTEENTH",
    "SIXTEENTH",
    "SEVENTEENTH",
    "EIGHTEENTH",
    "NINETEENTH",
];
const TENS: [&str; 10] = [
    "", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY",
];
const ORD_TENS: [&str; 10] = [
    "",
    "",
    "TWENTIETH",
    "THIRTIETH",
    "FORTIETH",
    "FIFTIETH",
    "SIXTIETH",
    "SEVENTIETH",
    "EIGHTIETH",
    "NINETIETH",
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

pub fn ordinal_to_words(n: u64) -> String {
    if n < 20 {
        ORD_ONES[n as usize].to_string()
    } else if n < 100 {
        let (t, r) = (n / 10, n % 10);
        if r == 0 {
            ORD_TENS[t as usize].to_string()
        } else {
            format!("{} {}", TENS[t as usize], ORD_ONES[r as usize])
        }
    } else if n < 1000 {
        let (h, r) = (n / 100, n % 100);
        if r == 0 {
            format!("{} HUNDREDTH", ONES[h as usize])
        } else {
            format!("{} HUNDRED {}", ONES[h as usize], ordinal_to_words(r))
        }
    } else {
        int_to_words(n)
    }
}

pub fn year_to_words(y: u64) -> String {
    let (hi, lo) = (y / 100, y % 100);
    if lo == 0 {
        int_to_words(y)
    } else if y >= 2000 && lo < 10 {
        format!("TWO THOUSAND {}", ONES[lo as usize])
    } else if lo < 10 {
        format!("{} OH {}", int_to_words(hi), ONES[lo as usize])
    } else {
        format!("{} {}", int_to_words(hi), int_to_words(lo))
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

fn parse_int_with_commas(chars: &[char], mut i: usize) -> (u64, usize, bool) {
    let n = chars.len();
    let mut digits = String::new();
    let mut has_comma = false;
    while i < n {
        if chars[i].is_ascii_digit() {
            digits.push(chars[i]);
            i += 1;
        } else if chars[i] == ','
            && i + 3 < n
            && chars[i + 1].is_ascii_digit()
            && chars[i + 2].is_ascii_digit()
            && chars[i + 3].is_ascii_digit()
        {
            has_comma = true;
            i += 1;
        } else {
            break;
        }
    }
    let v = digits.parse::<u64>().unwrap_or(0);
    (v, i, has_comma)
}

pub fn normalize_text_tokens(text: &str) -> Vec<String> {
    normalize(text, false)
}

fn normalize(text: &str, punctuation_prosody: bool) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text
        .chars()
        .map(|c| {
            if matches!(c, '\u{2019}' | '\u{2018}') {
                '\''
            } else {
                c
            }
        })
        .collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        // Currency: $42 or $1,250.50
        if c == '$' && i + 1 < n && chars[i + 1].is_ascii_digit() {
            i += 1;
            let (dollars, next_i, _) = parse_int_with_commas(&chars, i);
            i = next_i;
            for p in int_to_words(dollars).split_whitespace() {
                out.push(p.to_string());
            }
            out.push(if dollars == 1 { "DOLLAR" } else { "DOLLARS" }.to_string());
            if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                let fstart = i;
                while i < n && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let fstr: String = chars[fstart..i].iter().collect();
                if fstr.len() <= 2 {
                    let padded = if fstr.len() == 1 {
                        format!("{fstr}0")
                    } else {
                        fstr
                    };
                    let cents = padded.parse::<u64>().unwrap_or(0);
                    if cents > 0 {
                        out.push("AND".to_string());
                        for p in int_to_words(cents).split_whitespace() {
                            out.push(p.to_string());
                        }
                        out.push(if cents == 1 { "CENT" } else { "CENTS" }.to_string());
                    }
                } else {
                    out.push("POINT".to_string());
                    for dch in fstr.chars() {
                        if let Some(d) = dch.to_digit(10) {
                            out.push(ONES[d as usize].to_string());
                        }
                    }
                }
            }
            continue;
        }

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
            // v2 studio: handle version tags like "v2" / "v2.0" cleanly ("VEE TWO ...")
            if punctuation_prosody
                && word == "V"
                && i < n
                && chars[i].is_ascii_digit()
            {
                if out.last().is_some_and(|prev| is_known_acronym(prev)) {
                    out.push(",".to_string());
                }
                out.push("VEE".to_string());
            } else if let Some(exp) = expand_abbrev(&word) {
                for p in exp.split_whitespace() {
                    out.push(p.to_string());
                }
                if i < n && chars[i] == '.' && word != "ETC" {
                    i += 1;
                }
            } else {
                out.push(word);
            }
        } else if c.is_ascii_digit() {
            let (val, next_i, has_comma) = parse_int_with_commas(&chars, i);
            i = next_i;
            if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                let fstart = i;
                while i < n && chars[i].is_ascii_digit() {
                    i += 1;
                }
                for p in int_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
                out.push("POINT".to_string());
                for &dch in &chars[fstart..i] {
                    if let Some(d) = dch.to_digit(10) {
                        out.push(ONES[d as usize].to_string());
                    }
                }
            } else if i + 2 <= n
                && matches!(
                    (
                        chars[i].to_ascii_uppercase(),
                        chars[i + 1].to_ascii_uppercase()
                    ),
                    ('S', 'T') | ('N', 'D') | ('R', 'D') | ('T', 'H')
                )
                && (i + 2 == n || !chars[i + 2].is_ascii_alphabetic())
            {
                i += 2;
                for p in ordinal_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
            } else if !has_comma && (1900..=2099).contains(&val) {
                for p in year_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
            } else {
                for p in int_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
            }
            if i < n && chars[i] == '%' {
                i += 1;
                out.push("PERCENT".to_string());
            }
        } else if c == '-' {
            let prev_alpha = i > 0 && chars[i - 1].is_ascii_alphabetic();
            let next_alpha = i + 1 < n && chars[i + 1].is_ascii_alphabetic();
            if !(prev_alpha && next_alpha) {
                out.push(",".to_string());
            }
            i += 1;
        } else if matches!(c, '.' | '!' | '?') {
            out.push(if punctuation_prosody { c } else { '.' }.to_string());
            i += 1;
        } else if matches!(c, ',' | ';' | ':' | '\u{2014}' | '\u{2013}') {
            out.push(",".to_string());
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

const DIGRAPHS: [(&str, &[&str]); 30] = [
    ("TION", &["SH", "AH0", "N"]),
    ("SION", &["ZH", "AH0", "N"]),
    ("IGHT", &["AY1", "T"]),
    ("OUGH", &["OW1"]),
    ("OUS", &["AH0", "S"]),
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

fn letter_phones(c: u8) -> &'static [&'static str] {
    match c {
        b'A' => &["EY1"],
        b'B' => &["B", "IY1"],
        b'C' => &["S", "IY1"],
        b'D' => &["D", "IY1"],
        b'E' => &["IY1"],
        b'F' => &["EH1", "F"],
        b'G' => &["JH", "IY1"],
        b'H' => &["EY1", "CH"],
        b'I' => &["AY1"],
        b'J' => &["JH", "EY1"],
        b'K' => &["K", "EY1"],
        b'L' => &["EH1", "L"],
        b'M' => &["EH1", "M"],
        b'N' => &["EH1", "N"],
        b'O' => &["OW1"],
        b'P' => &["P", "IY1"],
        b'Q' => &["K", "Y", "UW1"],
        b'R' => &["AA1", "R"],
        b'S' => &["EH1", "S"],
        b'T' => &["T", "IY1"],
        b'U' => &["Y", "UW1"],
        b'V' => &["V", "IY1"],
        b'W' => &["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
        b'X' => &["EH1", "K", "S"],
        b'Y' => &["W", "AY1"],
        b'Z' => &["Z", "IY1"],
        _ => &[],
    }
}

fn is_known_acronym(w: &str) -> bool {
    matches!(
        w,
        "CPU"
            | "GPU"
            | "API"
            | "TTS"
            | "ASR"
            | "XSR"
            | "JSR"
            | "SSH"
            | "TCP"
            | "UDP"
            | "HTTP"
            | "HTTPS"
            | "JSON"
            | "RAM"
            | "VRAM"
            | "SQL"
            | "URL"
            | "CLI"
            | "TUI"
            | "LLM"
            | "MFA"
            | "PCM"
            | "WAV"
            | "ISA"
            | "SIMD"
            | "AVX"
            | "NEON"
            | "UI"
            | "OS"
            | "IO"
            | "AI"
            | "ML"
            | "PR"
            | "ID"
            | "VIP"
            | "USA"
            | "UK"
    )
}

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
    if clean.is_empty() {
        return Vec::new();
    }
    if is_known_acronym(&clean) {
        let mut ps: Vec<&str> = Vec::new();
        for &ch in clean.as_bytes() {
            ps.extend_from_slice(letter_phones(ch));
        }
        return ps.into_iter().filter_map(sym_id).collect();
    }

    let b = clean.as_bytes();
    let n = b.len();
    let mut phones: Vec<&str> = Vec::new();
    let mut i = 0;
    if clean.starts_with("KN") && n > 2 {
        phones.push("N");
        i = 2;
    } else if clean.starts_with("WR") && n > 2 {
        phones.push("R");
        i = 2;
    } else if clean.starts_with("GN") && n > 2 {
        phones.push("N");
        i = 2;
    } else if clean.starts_with("PS") && n > 2 {
        phones.push("S");
        i = 2;
    }

    while i < n {
        if i == n - 1 && b[i] == b'E' && n > 2 && !phones.is_empty() {
            i += 1;
            continue;
        }
        if i == n - 1 && b[i] == b'B' && i > 0 && b[i - 1] == b'M' {
            i += 1;
            continue;
        }
        let rest = &clean[i..];
        if rest.starts_with("GH") && i > 0 && matches!(b[i - 1], b'A' | b'E' | b'I' | b'O' | b'U') {
            i += 2;
            continue;
        }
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
            let nxt = if i + 1 < n { b[i + 1] } else { 0 };
            if b[i] == b'C' && matches!(nxt, b'E' | b'I' | b'Y') {
                phones.push("S");
            } else if b[i] == b'G' && matches!(nxt, b'E' | b'I' | b'Y') {
                phones.push("JH");
            } else if b[i] == b'Y' && i == n - 1 && n > 2 {
                phones.push("IY0");
            } else {
                phones.extend_from_slice(char_phones(b[i]));
            }
            i += 1;
        }
    }
    phones.into_iter().filter_map(sym_id).collect()
}

#[derive(Debug, Clone, Default)]
pub struct LexiconG2P {
    punctuation_prosody: bool,
    lex: HashMap<String, Vec<usize>>,
}

const BRIT_TO_US: [(&str, &str); 7] = [
    ("ISATION", "IZATION"),
    ("ISED", "IZED"),
    ("ISING", "IZING"),
    ("ISE", "IZE"),
    ("OURS", "ORS"),
    ("OUR", "OR"),
    ("TRE", "TER"),
];

const MORPH_SUFFIXES: [(&str, &[&str]); 15] = [
    ("IZATION", &["AH0", "Z", "EY1", "SH", "AH0", "N"]),
    ("ISATION", &["AH0", "Z", "EY1", "SH", "AH0", "N"]),
    ("ENCY", &["AH0", "N", "S", "IY0"]),
    ("ANCY", &["AH0", "N", "S", "IY0"]),
    ("NESS", &["N", "AH0", "S"]),
    ("MENT", &["M", "AH0", "N", "T"]),
    ("ABLE", &["AH0", "B", "AH0", "L"]),
    ("LESS", &["L", "AH0", "S"]),
    ("FUL", &["F", "AH0", "L"]),
    ("ITY", &["IH0", "T", "IY0"]),
    ("IVE", &["IH0", "V"]),
    ("ING", &["IH0", "NG"]),
    ("EST", &["IH0", "S", "T"]),
    ("LY", &["L", "IY0"]),
    ("ER", &["ER0"]),
];

fn is_voiceless_phone(id: usize) -> bool {
    matches!(
        SYMBOLS.get(id).copied(),
        Some("P" | "T" | "K" | "F" | "TH" | "S" | "SH" | "CH")
    )
}

fn is_sibilant_phone(id: usize) -> bool {
    matches!(
        SYMBOLS.get(id).copied(),
        Some("S" | "Z" | "SH" | "ZH" | "CH" | "JH")
    )
}

fn is_td_phone(id: usize) -> bool {
    matches!(SYMBOLS.get(id).copied(), Some("T" | "D"))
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
        Ok(Self {
            lex,
            punctuation_prosody: false,
        })
    }

    pub fn with_punctuation_prosody(mut self, enabled: bool) -> Self {
        self.punctuation_prosody = enabled;
        self
    }

    pub fn lookup_with_morphology(&self, tok: &str) -> Option<Vec<usize>> {
        if let Some(ids) = self.lex.get(tok) {
            return Some(ids.clone());
        }
        // 1. British -> American spelling variant
        for &(brit, us) in &BRIT_TO_US {
            if tok.len() > brit.len() + 2 && tok.ends_with(brit) {
                let cand = format!("{}{}", &tok[..tok.len() - brit.len()], us);
                if let Some(ids) = self.lex.get(&cand) {
                    return Some(ids.clone());
                }
            }
        }
        // 2. Possessive / past-tense / plural inflections
        if tok.len() > 3 && tok.ends_with("'S") {
            if let Some(stem) = self.lex.get(&tok[..tok.len() - 2]) {
                let mut out = stem.clone();
                if let Some(&last) = stem.last() {
                    if is_sibilant_phone(last) {
                        out.extend(sym_id("IH0"));
                        out.extend(sym_id("Z"));
                    } else if is_voiceless_phone(last) {
                        out.extend(sym_id("S"));
                    } else {
                        out.extend(sym_id("Z"));
                    }
                }
                return Some(out);
            }
        }
        if tok.len() > 4 && tok.ends_with("ED") {
            for st in [&tok[..tok.len() - 2], &tok[..tok.len() - 1]] {
                if let Some(stem) = self.lex.get(st) {
                    let mut out = stem.clone();
                    if let Some(&last) = stem.last() {
                        if is_td_phone(last) {
                            out.extend(sym_id("IH0"));
                            out.extend(sym_id("D"));
                        } else if is_voiceless_phone(last) {
                            out.extend(sym_id("T"));
                        } else {
                            out.extend(sym_id("D"));
                        }
                    }
                    return Some(out);
                }
            }
        }
        if tok.len() > 3 && tok.ends_with('S') {
            if let Some(stem) = self.lex.get(&tok[..tok.len() - 1]) {
                let mut out = stem.clone();
                if let Some(&last) = stem.last() {
                    if is_sibilant_phone(last) {
                        out.extend(sym_id("IH0"));
                        out.extend(sym_id("Z"));
                    } else if is_voiceless_phone(last) {
                        out.extend(sym_id("S"));
                    } else {
                        out.extend(sym_id("Z"));
                    }
                }
                return Some(out);
            }
        }
        // 3. Productive derivational suffixes (e.g. INSISTENCY -> INSIST + ENCY, IDEALISATION -> IDEAL + IZATION)
        for &(suf, phs) in &MORPH_SUFFIXES {
            if tok.len() > suf.len() + 2 && tok.ends_with(suf) {
                let base = &tok[..tok.len() - suf.len()];
                let base_e = format!("{base}E");
                for cand in [base, base_e.as_str()] {
                    if let Some(stem) = self.lex.get(cand) {
                        let mut out = stem.clone();
                        for &p in phs {
                            if let Some(id) = sym_id(p) {
                                out.push(id);
                            }
                        }
                        return Some(out);
                    }
                }
            }
        }
        // 4. Compound-word lexicon split (e.g. HOMECOMING -> HOME + COMING, BREAKTHROUGH -> BREAK + THROUGH)
        if tok.len() >= 7 && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
            for k in (3..=tok.len() - 3).rev() {
                if let (Some(l), Some(r)) = (self.lex.get(&tok[..k]), self.lex.get(&tok[k..])) {
                    let mut out = Vec::with_capacity(l.len() + r.len());
                    out.extend_from_slice(l);
                    out.extend_from_slice(r);
                    return Some(out);
                }
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.lex.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lex.is_empty()
    }

    pub fn encode(&self, text: &str, add_edge_sil: bool) -> Vec<usize> {
        let mut out = Vec::new();
        let mut last = None;
        if add_edge_sil {
            out.push(SIL_ID);
            last = Some(SIL_ID);
        }
        for tok in normalize(text, self.punctuation_prosody) {
            self.encode_token(&tok, &mut out, &mut last);
        }
        if add_edge_sil && out.last() != Some(&SIL_ID) {
            out.push(SIL_ID);
        }
        out
    }

    pub fn encode_token(&self, tok: &str, out: &mut Vec<usize>, last: &mut Option<usize>) {
        let pause = match tok {
            "," => Some(SP_SHORT_ID),
            "." => Some(SP_LONG_ID),
            "?" => Some(QUESTION_ID),
            "!" => Some(EXCLAMATION_ID),
            _ => None,
        };
        if let Some(id) = pause {
            if !matches!(
                *last,
                None | Some(SIL_ID | SP_SHORT_ID | SP_LONG_ID | QUESTION_ID | EXCLAMATION_ID)
            ) {
                out.push(id);
                *last = Some(id);
            }
        } else if let Some(ids) = self.lookup_with_morphology(tok) {
            out.extend_from_slice(&ids);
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
    /// Commits at whitespace boundaries so compound tokens (`$42.50`, `3.14`, `real-time`, `Dr.`)
    /// stay 100% intact across arbitrary byte/token splits.
    pub fn push(&mut self, delta: &str, g2p: &LexiconG2P) -> Vec<usize> {
        if self.finished || delta.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(delta);
        let mut split_at = 0usize;
        for (idx, ch) in self.pending.char_indices() {
            if ch.is_whitespace() {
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
        for tok in normalize(&committed, g2p.punctuation_prosody) {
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
            for tok in normalize(&rem, g2p.punctuation_prosody) {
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
        let toks = normalize_text_tokens("Dr. Smith paid $42.50 in 2026 for 99.5% real-time, 1st!");
        assert_eq!(
            toks,
            vec![
                "DOCTOR", "SMITH", "PAID", "FORTY", "TWO", "DOLLARS", "AND", "FIFTY", "CENTS",
                "IN", "TWENTY", "TWENTY", "SIX", "FOR", "NINETY", "NINE", "POINT", "FIVE",
                "PERCENT", "REAL", "TIME", ",", "FIRST", "."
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
    fn context_sensitive_oov_and_morphology() {
        // Soft C before Y/I/E -> S (NOT K!), acronym CPU spelled out
        let ins = fallback_g2p_word("INSISTENCY");
        let syms: Vec<&str> = ins.iter().map(|&i| SYMBOLS[i]).collect();
        assert!(
            !syms.contains(&"K"),
            "INSISTENCY must not pronounce C as K: {syms:?}"
        );
        assert!(
            syms.ends_with(&["S", "IY0"]),
            "expected trailing S IY0: {syms:?}"
        );

        let cpu: Vec<&str> = fallback_g2p_word("CPU")
            .iter()
            .map(|&i| SYMBOLS[i])
            .collect();
        assert_eq!(cpu, vec!["S", "IY1", "P", "IY1", "Y", "UW1"]);
    }

    #[test]
    fn incremental_text_buffer_matches_batch_for_any_slice_size() {
        let g2p = LexiconG2P::default();
        let text = "Dr. Smith paid $42.50 in 2026 for 99.5% real-time, didn't he? Yes, 1st & 21st!";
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
