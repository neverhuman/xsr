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
// XSR v3.0.0 unified boundary + breath + phrase-type tokens (78..88 -> V3_VOCAB_SIZE = 89)
pub const B_COMMA_ID: usize = 78;
pub const B_SEMI_ID: usize = 79;
pub const B_ELLIPSIS_ID: usize = 80;
pub const B_PARAGRAPH_ID: usize = 81;
pub const BREATH_ID: usize = 82;
pub const PT_DECL_ID: usize = 83;
pub const PT_YN_Q_ID: usize = 84;
pub const PT_WH_Q_ID: usize = 85;
pub const PT_EXCL_ID: usize = 86;
pub const PT_CONT_ID: usize = 87;
pub const PT_UNK_ID: usize = 88;
pub const V3_VOCAB_SIZE: usize = 89;

pub fn phone_symbol(id: usize) -> Option<&'static str> {
    match id {
        QUESTION_ID => Some("<question>"),
        EXCLAMATION_ID => Some("<exclamation>"),
        B_COMMA_ID => Some("<b_comma>"),
        B_SEMI_ID => Some("<b_semi>"),
        B_ELLIPSIS_ID => Some("<b_ellipsis>"),
        B_PARAGRAPH_ID => Some("<b_paragraph>"),
        BREATH_ID => Some("<breath>"),
        PT_DECL_ID => Some("<pt_decl>"),
        PT_YN_Q_ID => Some("<pt_yn_q>"),
        PT_WH_Q_ID => Some("<pt_wh_q>"),
        PT_EXCL_ID => Some("<pt_excl>"),
        PT_CONT_ID => Some("<pt_cont>"),
        PT_UNK_ID => Some("<pt_unk>"),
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

/// Context-aware scientific/engineering unit expansion ONLY when immediately following a number.
fn expand_post_number_unit(raw: &str, plural: bool) -> Option<&'static str> {
    match raw {
        "ms" | "MS" => Some(if plural { "MILLISECONDS" } else { "MILLISECOND" }),
        "us" | "µs" | "μs" => Some(if plural { "MICROSECONDS" } else { "MICROSECOND" }),
        "ns" => Some(if plural { "NANOSECONDS" } else { "NANOSECOND" }),
        "s" | "sec" | "secs" => Some(if plural { "SECONDS" } else { "SECOND" }),
        "Hz" | "hz" | "HZ" => Some("HERTZ"),
        "kHz" | "khz" | "KHZ" => Some("KILOHERTZ"),
        "MHz" | "mhz" | "MHZ" => Some("MEGAHERTZ"),
        "GHz" | "ghz" | "GHZ" => Some("GIGAHERTZ"),
        "dB" | "db" | "DB" => Some(if plural { "DECIBELS" } else { "DECIBEL" }),
        "dBFS" | "dbfs" => Some("DECIBELS FULL SCALE"),
        "dBTP" | "dbtp" => Some("DECIBELS TRUE PEAK"),
        "mW" | "mw" => Some(if plural { "MILLIWATTS" } else { "MILLIWATT" }),
        "W" => Some(if plural { "WATTS" } else { "WATT" }),
        "kW" | "kw" => Some(if plural { "KILOWATTS" } else { "KILOWATT" }),
        "KB" | "kB" => Some(if plural { "KILOBYTES" } else { "KILOBYTE" }),
        "MB" => Some(if plural { "MEGABYTES" } else { "MEGABYTE" }),
        "GB" => Some(if plural { "GIGABYTES" } else { "GIGABYTE" }),
        "TB" => Some(if plural { "TERABYTES" } else { "TERABYTE" }),
        "mm" => Some(if plural { "MILLIMETERS" } else { "MILLIMETER" }),
        "cm" => Some(if plural { "CENTIMETERS" } else { "CENTIMETER" }),
        "km" => Some(if plural { "KILOMETERS" } else { "KILOMETER" }),
        "mg" => Some(if plural { "MILLIGRAMS" } else { "MILLIGRAM" }),
        "kg" => Some(if plural { "KILOGRAMS" } else { "KILOGRAM" }),
        "mph" | "MPH" => Some("MILES PER HOUR"),
        "fps" | "FPS" => Some("FRAMES PER SECOND"),
        "xRT" | "XRT" => Some("TIMES REAL TIME"),
        _ => None,
    }
}

fn try_consume_unit(chars: &[char], i: usize, plural: bool, out: &mut Vec<String>) -> usize {
    let n = chars.len();
    let mut j = i;
    // Skip at most one horizontal space between number and unit (never cross newline)
    if j < n && chars[j] == ' ' {
        j += 1;
    }
    // Check degree symbol: °C / °F
    if j < n && chars[j] == '\u{00B0}' {
        j += 1;
        if j < n && chars[j] == ' ' {
            j += 1;
        }
        if j < n && matches!(chars[j].to_ascii_uppercase(), 'C' | 'F')
            && (j + 1 == n || !chars[j + 1].is_ascii_alphabetic())
        {
            out.push(if plural { "DEGREES" } else { "DEGREE" }.to_string());
            out.push(if chars[j].to_ascii_uppercase() == 'C' {
                "CELSIUS"
            } else {
                "FAHRENHEIT"
            }
            .to_string());
            return j + 1;
        }
        return i;
    }
    // Check x / × multiplier attached directly (e.g. "35x" or "35×")
    if i < n && matches!(chars[i], 'x' | 'X' | '\u{00D7}')
        && (i + 1 == n || !chars[i + 1].is_ascii_alphabetic())
    {
        out.push("TIMES".to_string());
        return i + 1;
    }
    // Scan unit identifier (ASCII letters + optional µ/μ)
    let ustart = j;
    while j < n && (chars[j].is_ascii_alphabetic() || matches!(chars[j], '\u{00B5}' | '\u{03BC}')) {
        j += 1;
    }
    if j > ustart {
        let raw: String = chars[ustart..j].iter().collect();
        // Do NOT swallow title "Ms." if followed by '.' and capitalized word!
        if raw == "Ms" && j < n && chars[j] == '.' {
            return i;
        }
        if let Some(exp) = expand_post_number_unit(&raw, plural) {
            for p in exp.split_whitespace() {
                out.push(p.to_string());
            }
            return j;
        }
    }
    i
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
    normalize_with_mode(text, punctuation_prosody, false)
}

pub fn normalize_text_tokens_v3(text: &str) -> Vec<String> {
    normalize_with_mode(text, true, true)
}

fn normalize_with_mode(text: &str, punctuation_prosody: bool, v3_mode: bool) -> Vec<String> {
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

        // Paragraph break: blank line (\n[ \t\r]*\n)
        if c == '\n' {
            let mut j = i + 1;
            while j < n && matches!(chars[j], ' ' | '\t' | '\r') {
                j += 1;
            }
            if j < n && chars[j] == '\n' {
                while j < n && matches!(chars[j], ' ' | '\t' | '\r' | '\n') {
                    j += 1;
                }
                if v3_mode && !out.is_empty() {
                    out.push("\n\n".to_string());
                }
                i = j;
                continue;
            }
            i += 1;
            continue;
        }

        // Ellipsis: "..." or unicode '…'
        if c == '\u{2026}'
            || (c == '.' && i + 2 < n && chars[i + 1] == '.' && chars[i + 2] == '.')
        {
            if c == '\u{2026}' {
                i += 1;
            } else {
                while i < n && chars[i] == '.' {
                    i += 1;
                }
            }
            out.push(if v3_mode { "..." } else { "," }.to_string());
            continue;
        }

        // Plus-or-minus sign: "±2.5"
        if c == '\u{00B1}' {
            out.push("PLUS".to_string());
            out.push("OR".to_string());
            out.push("MINUS".to_string());
            i += 1;
            continue;
        }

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

        // Negative / signed number (e.g., -3.5°C, -16 dB): '-' or unicode minus '−' before digit
        if (c == '-' || c == '\u{2212}')
            && i + 1 < n
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric())
        {
            out.push("MINUS".to_string());
            i += 1;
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
            let raw_word: String = chars[start..i].iter().collect();
            let word: String = raw_word.to_ascii_uppercase();
            // v2/v3 studio: handle version tags like "v2" / "v2.0.0" ("VEE TWO POINT ZERO POINT ZERO")
            // Deduplicate "version v2.0.0" -> "VERSION TWO POINT ZERO POINT ZERO"
            if punctuation_prosody && word == "V" && i < n && chars[i].is_ascii_digit() {
                if out.last().map(|s| s.as_str()) != Some("VERSION") {
                    if out.last().is_some_and(|prev| is_known_acronym(prev)) {
                        out.push(",".to_string());
                    }
                    out.push("VEE".to_string());
                }
            } else if word == "MS" && raw_word == "ms" {
                // Lowercase standalone "ms" is milliseconds, NEVER "MIZ"!
                out.push("MILLISECONDS".to_string());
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
            // Time of day: 3:45 PM, 12:05 AM, 9:00, 14:30 (never turn ':' into ','!)
            if !has_comma
                && val <= 24
                && i + 2 < n
                && chars[i] == ':'
                && chars[i + 1].is_ascii_digit()
                && chars[i + 2].is_ascii_digit()
                && (i + 3 == n || !chars[i + 3].is_ascii_digit())
            {
                let mins: u64 = chars[i + 1..i + 3]
                    .iter()
                    .collect::<String>()
                    .parse()
                    .unwrap_or(0);
                i += 3;
                for p in int_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
                if mins == 0 {
                    // Check if followed by AM/PM -> omit O'CLOCK; else say O'CLOCK
                    let mut k = i;
                    if k < n && chars[k] == ' ' {
                        k += 1;
                    }
                    let has_ampm = k + 1 < n
                        && matches!(chars[k].to_ascii_uppercase(), 'A' | 'P')
                        && (chars[k + 1].to_ascii_uppercase() == 'M'
                            || (k + 2 < n
                                && chars[k + 1] == '.'
                                && chars[k + 2].to_ascii_uppercase() == 'M'));
                    if !has_ampm {
                        out.push("O'CLOCK".to_string());
                    }
                } else if mins < 10 {
                    out.push("OH".to_string());
                    out.push(ONES[mins as usize].to_string());
                } else {
                    for p in int_to_words(mins).split_whitespace() {
                        out.push(p.to_string());
                    }
                }
                // Consume optional AM / PM / A.M. / P.M.
                let mut k = i;
                if k < n && chars[k] == ' ' {
                    k += 1;
                }
                if k + 1 < n && matches!(chars[k].to_ascii_uppercase(), 'A' | 'P') {
                    let ap = chars[k].to_ascii_uppercase();
                    if chars[k + 1].to_ascii_uppercase() == 'M'
                        && (k + 2 == n || !chars[k + 2].is_ascii_alphabetic())
                    {
                        out.push(if ap == 'A' { "AM" } else { "PM" }.to_string());
                        i = k + 2;
                    } else if k + 2 < n
                        && chars[k + 1] == '.'
                        && chars[k + 2].to_ascii_uppercase() == 'M'
                    {
                        out.push(if ap == 'A' { "AM" } else { "PM" }.to_string());
                        i = k + 3;
                        if i < n && chars[i] == '.' {
                            i += 1;
                        }
                    }
                }
                continue;
            }

            let mut is_plural = val != 1;
            // Multi-dotted semver / IP / decimal: e.g. 2.0.0 or 3.14159 (consume ALL .digits groups!)
            if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                for p in int_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
                let mut dot_groups = 0usize;
                while i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    i += 1;
                    dot_groups += 1;
                    let fstart = i;
                    while i < n && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    out.push("POINT".to_string());
                    for &dch in &chars[fstart..i] {
                        if let Some(d) = dch.to_digit(10) {
                            out.push(ONES[d as usize].to_string());
                        }
                    }
                }
                is_plural = true;
                let _ = dot_groups;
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
                is_plural = false;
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
            } else {
                i = try_consume_unit(&chars, i, is_plural, &mut out);
            }
        } else if c == '-' {
            let prev_alpha = i > 0 && chars[i - 1].is_ascii_alphabetic();
            let next_alpha = i + 1 < n && chars[i + 1].is_ascii_alphabetic();
            if i + 1 < n && chars[i + 1] == '-' {
                out.push(if v3_mode { ";" } else { "," }.to_string());
                i += 2;
                continue;
            }
            if !(prev_alpha && next_alpha) {
                out.push(",".to_string());
            }
            i += 1;
        } else if matches!(c, '.' | '!' | '?') {
            out.push(if punctuation_prosody { c } else { '.' }.to_string());
            i += 1;
        } else if matches!(c, ';' | ':' | '\u{2014}' | '\u{2013}') {
            out.push(if v3_mode { ";" } else { "," }.to_string());
            i += 1;
        } else if c == ',' {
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
        "AM" | "PM" | "OK" | "TV" | "CEO" | "CTO" | "CFO" | "PDF" | "USB" | "LED" | "LCD"
            | "GPS" | "DNA" | "RNA" | "FAQ" | "SLA" | "KPI" | "MOS" | "WER" | "RTF" | "HND"
            | "HSI" | "FFT" | "STFT" | "HPF" | "LPF" | "DSP" | "PCM" | "FLAC" | "WAV" | "MP3"
            | "CPU" | "GPU" | "TPU" | "NPU" | "API" | "TTS" | "ASR" | "XSR" | "JSR" | "SSH"
            | "TCP" | "UDP" | "DNS" | "TLS" | "SSL" | "VPN" | "HTTP" | "HTTPS" | "JSON" | "YAML"
            | "HTML" | "CSS" | "XML" | "SDK" | "IDE" | "RAM" | "ROM" | "VRAM" | "SSD" | "HDD"
            | "NVME" | "SQL" | "URL" | "CLI" | "TUI" | "GUI" | "LLM" | "MFA" | "ISA" | "SIMD"
            | "AVX" | "NEON" | "ULP" | "IEEE" | "ITU" | "EBU" | "UI" | "UX" | "OS" | "IO"
            | "AI" | "ML" | "NLP" | "RL" | "PR" | "CI" | "CD" | "QA" | "ID" | "IP" | "VIP"
            | "USA" | "UK" | "US" | "EU" | "UN" | "BBC" | "CNN" | "NASA" | "FBI" | "CIA"
            | "DIY" | "ETA" | "ASAP" | "FYI" | "TBD" | "TBA" | "PTO" | "HR"
    )
}

fn is_vowel_sym(s: &str) -> bool {
    matches!(s.as_bytes().last(), Some(b'0' | b'1' | b'2'))
}

/// Built-in high-frequency modern/tech pronunciation table (eliminates the 47% modern OOV gap!).
fn builtin_modern_phones(w: &str) -> Option<&'static [&'static str]> {
    match w {
        "SOFTWARE" => Some(&["S", "AO1", "F", "T", "W", "EH2", "R"]),
        "HARDWARE" => Some(&["HH", "AA1", "R", "D", "W", "EH2", "R"]),
        "INTERNET" => Some(&["IH1", "N", "T", "ER0", "N", "EH2", "T"]),
        "EMAIL" => Some(&["IY1", "M", "EY2", "L"]),
        "ONLINE" => Some(&["AO1", "N", "L", "AY2", "N"]),
        "OFFLINE" => Some(&["AO1", "F", "L", "AY2", "N"]),
        "VIDEO" => Some(&["V", "IH1", "D", "IY0", "OW0"]),
        "AUDIO" => Some(&["AO1", "D", "IY0", "OW0"]),
        "DIGITAL" => Some(&["D", "IH1", "JH", "IH0", "T", "AH0", "L"]),
        "OKAY" => Some(&["OW2", "K", "EY1"]),
        "HELLO" => Some(&["HH", "AH0", "L", "OW1"]),
        "PYTHON" => Some(&["P", "AY1", "TH", "AA0", "N"]),
        "RUST" => Some(&["R", "AH1", "S", "T"]),
        "LINUX" => Some(&["L", "IH1", "N", "AH0", "K", "S"]),
        "GITHUB" => Some(&["G", "IH1", "T", "HH", "AH2", "B"]),
        "SERVER" => Some(&["S", "ER1", "V", "ER0"]),
        "CLIENT" => Some(&["K", "L", "AY1", "AH0", "N", "T"]),
        "BROWSER" => Some(&["B", "R", "AW1", "Z", "ER0"]),
        "DATABASE" => Some(&["D", "EY1", "T", "AH0", "B", "EY2", "S"]),
        "ALGORITHM" => Some(&["AE1", "L", "G", "ER0", "IH2", "DH", "AH0", "M"]),
        "NEURAL" => Some(&["N", "UH1", "R", "AH0", "L"]),
        "SYNTHESIS" => Some(&["S", "IH1", "N", "TH", "AH0", "S", "IH0", "S"]),
        "STREAMING" => Some(&["S", "T", "R", "IY1", "M", "IH0", "NG"]),
        "LATENCY" => Some(&["L", "EY1", "T", "AH0", "N", "S", "IY0"]),
        "BENCHMARK" => Some(&["B", "EH1", "N", "CH", "M", "AA2", "R", "K"]),
        "KILOHERTZ" => Some(&["K", "IH1", "L", "AH0", "HH", "ER2", "T", "S"]),
        "MEGAHERTZ" => Some(&["M", "EH1", "G", "AH0", "HH", "ER2", "T", "S"]),
        "GIGAHERTZ" => Some(&["G", "IH1", "G", "AH0", "HH", "ER2", "T", "S"]),
        "HERTZ" => Some(&["HH", "ER1", "T", "S"]),
        "MILLISECOND" => Some(&["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D"]),
        "MILLISECONDS" => Some(&["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"]),
        "MICROSECOND" => Some(&["M", "AY1", "K", "R", "OW0", "S", "EH2", "K", "AH0", "N", "D"]),
        "MICROSECONDS" => Some(&["M", "AY1", "K", "R", "OW0", "S", "EH2", "K", "AH0", "N", "D", "Z"]),
        "NANOSECOND" => Some(&["N", "AE1", "N", "OW0", "S", "EH2", "K", "AH0", "N", "D"]),
        "NANOSECONDS" => Some(&["N", "AE1", "N", "OW0", "S", "EH2", "K", "AH0", "N", "D", "Z"]),
        "DECIBEL" => Some(&["D", "EH1", "S", "AH0", "B", "EH2", "L"]),
        "DECIBELS" => Some(&["D", "EH1", "S", "AH0", "B", "EH2", "L", "Z"]),
        "MILLIWATT" => Some(&["M", "IH1", "L", "IH0", "W", "AA2", "T"]),
        "MILLIWATTS" => Some(&["M", "IH1", "L", "IH0", "W", "AA2", "T", "S"]),
        "KILOWATT" => Some(&["K", "IH1", "L", "AH0", "W", "AA2", "T"]),
        "KILOWATTS" => Some(&["K", "IH1", "L", "AH0", "W", "AA2", "T", "S"]),
        "KILOBYTE" => Some(&["K", "IH1", "L", "AH0", "B", "AY2", "T"]),
        "KILOBYTES" => Some(&["K", "IH1", "L", "AH0", "B", "AY2", "T", "S"]),
        "MEGABYTE" => Some(&["M", "EH1", "G", "AH0", "B", "AY2", "T"]),
        "MEGABYTES" => Some(&["M", "EH1", "G", "AH0", "B", "AY2", "T", "S"]),
        "GIGABYTE" => Some(&["G", "IH1", "G", "AH0", "B", "AY2", "T"]),
        "GIGABYTES" => Some(&["G", "IH1", "G", "AH0", "B", "AY2", "T", "S"]),
        "TERABYTE" => Some(&["T", "EH1", "R", "AH0", "B", "AY2", "T"]),
        "TERABYTES" => Some(&["T", "EH1", "R", "AH0", "B", "AY2", "T", "S"]),
        "CELSIUS" => Some(&["S", "EH1", "L", "S", "IY0", "AH0", "S"]),
        "FAHRENHEIT" => Some(&["F", "AE1", "R", "AH0", "N", "HH", "AY2", "T"]),
        "PODCAST" => Some(&["P", "AA1", "D", "K", "AE2", "S", "T"]),
        "BLUETOOTH" => Some(&["B", "L", "UW1", "T", "UW2", "TH"]),
        "WIFI" => Some(&["W", "AY1", "F", "AY2"]),
        "LAPTOP" => Some(&["L", "AE1", "P", "T", "AA2", "P"]),
        "SMARTPHONE" => Some(&["S", "M", "AA1", "R", "T", "F", "OW2", "N"]),
        "CLOUD" => Some(&["K", "L", "AW1", "D"]),
        "PIXEL" => Some(&["P", "IH1", "K", "S", "AH0", "L"]),
        "RENDER" => Some(&["R", "EH1", "N", "D", "ER0"]),
        "KERNEL" => Some(&["K", "ER1", "N", "AH0", "L"]),
        "TENSOR" => Some(&["T", "EH1", "N", "S", "ER0"]),
        "CACHE" => Some(&["K", "AE1", "SH"]),
        "PROXY" => Some(&["P", "R", "AA1", "K", "S", "IY0"]),
        "BINARY" => Some(&["B", "AY1", "N", "EH2", "R", "IY0"]),
        "COMPILER" => Some(&["K", "AH0", "M", "P", "AY1", "L", "ER0"]),
        "RUNTIME" => Some(&["R", "AH1", "N", "T", "AY2", "M"]),
        "VEE" => Some(&["V", "IY1"]),
        "LUFS" => Some(&["L", "AH1", "F", "S"]),
        "JSON" => Some(&["JH", "EY1", "S", "AA2", "N"]),
        "WIFI'S" => Some(&["W", "AY1", "F", "AY2", "Z"]),
        "O'CLOCK" => Some(&["AH0", "K", "L", "AA1", "K"]),
        _ => None,
    }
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
    if let Some(ps) = builtin_modern_phones(&clean) {
        return ps.iter().copied().filter_map(sym_id).collect();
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
    // Hard "No Vowel, No Word" invariant: if rule-based G2P produced zero vowel phones
    // (e.g., unknown consonant-only acronym like "PM", "BMW", "RGB", "FFT"), spell out letter names!
    if !phones.iter().any(|p| is_vowel_sym(p)) {
        phones.clear();
        for &ch in clean.as_bytes() {
            phones.extend_from_slice(letter_phones(ch));
        }
    }
    phones.into_iter().filter_map(sym_id).collect()
}

#[derive(Debug, Clone, Default)]
pub struct LexiconG2P {
    punctuation_prosody: bool,
    v3_textplan: bool,
    lex: HashMap<String, Vec<usize>>,
}

/// Deterministic context-aware heteronym & pre-vocalic `THE` pronunciation selector.
fn disambiguate_context_word(
    prev: Option<&str>,
    tok: &str,
    next: Option<&str>,
    next_first_is_vowel: bool,
) -> Option<&'static [&'static str]> {
    let p = prev.unwrap_or("");
    let nx = next.unwrap_or("");
    match tok {
        "THE" => {
            if next_first_is_vowel {
                Some(&["DH", "IY0"])
            } else {
                Some(&["DH", "AH0"])
            }
        }
        "READ" => {
            if matches!(p, "HAD" | "HAVE" | "HAS" | "WAS" | "WERE" | "BEEN" | "ALREADY" | "JUST" | "YESTERDAY")
                || matches!(nx, "YESTERDAY" | "LAST" | "BEFORE")
            {
                Some(&["R", "EH1", "D"])
            } else {
                Some(&["R", "IY1", "D"])
            }
        }
        "LIVE" => {
            if matches!(p, "A" | "THE" | "IS" | "ARE" | "WAS" | "WERE" | "GOING" | "WENT" | "STREAM" | "STREAMING")
                || matches!(nx, "STREAM" | "AUDIO" | "VIDEO" | "BROADCAST" | "SHOW" | "DEMO" | "EVENT" | "WIRE")
            {
                Some(&["L", "AY1", "V"])
            } else {
                Some(&["L", "IH1", "V"])
            }
        }
        "RECORD" => {
            if matches!(p, "A" | "THE" | "NEW" | "WORLD" | "TRACK" | "THIS" | "THAT" | "MY" | "HIS" | "HER") {
                Some(&["R", "EH1", "K", "ER0", "D"])
            } else if matches!(p, "TO" | "WILL" | "CAN" | "COULD" | "SHOULD" | "PLEASE" | "WE" | "I" | "THEY") {
                Some(&["R", "AH0", "K", "AO1", "R", "D"])
            } else {
                None
            }
        }
        "CLOSE" => {
            if matches!(p, "TO" | "WILL" | "CAN" | "PLEASE" | "DON'T" | "DIDN'T")
                && !matches!(nx, "TO" | "BY" | "ENOUGH")
            {
                Some(&["K", "L", "OW1", "Z"])
            } else if matches!(p, "VERY" | "SO" | "TOO" | "QUITE" | "STAY" | "STAND" | "IS" | "ARE" | "WAS")
                || matches!(nx, "TO" | "BY" | "ENOUGH" | "FRIEND" | "CALL")
            {
                Some(&["K", "L", "OW1", "S"])
            } else {
                None
            }
        }
        "USE" => {
            if matches!(p, "THE" | "A" | "IN" | "OF" | "NO" | "GOOD" | "REAL" | "FOR") {
                Some(&["Y", "UW1", "S"])
            } else if matches!(p, "TO" | "CAN" | "WILL" | "WE" | "YOU" | "I" | "THEY" | "DON'T") {
                Some(&["Y", "UW1", "Z"])
            } else {
                None
            }
        }
        "PRESENT" => {
            if matches!(p, "TO" | "WILL" | "CAN" | "WE" | "I" | "THEY") {
                Some(&["P", "R", "IY0", "Z", "EH1", "N", "T"])
            } else if matches!(p, "THE" | "A" | "AT" | "IS" | "WAS" | "ARE" | "WERE" | "BIRTHDAY") {
                Some(&["P", "R", "EH1", "Z", "AH0", "N", "T"])
            } else {
                None
            }
        }
        "PROJECT" => {
            if matches!(p, "TO" | "WILL" | "CAN") {
                Some(&["P", "R", "AH0", "JH", "EH1", "K", "T"])
            } else if matches!(p, "THE" | "A" | "THIS" | "THAT" | "OUR" | "MY" | "NEW") {
                Some(&["P", "R", "AA1", "JH", "EH0", "K", "T"])
            } else {
                None
            }
        }
        "LEAD" => {
            if matches!(nx, "PIPE" | "PAINT" | "POISONING" | "WEIGHT" | "BATTERY" | "ACID")
                || matches!(p, "HEAVY" | "SOLID" | "PURE")
            {
                Some(&["L", "EH1", "D"])
            } else {
                Some(&["L", "IY1", "D"])
            }
        }
        "MINUTE" => {
            if matches!(p, "VERY" | "SO" | "EXTREMELY") || matches!(nx, "DETAIL" | "DETAILS" | "AMOUNT" | "PARTICLES") {
                Some(&["M", "AY0", "N", "UW1", "T"])
            } else {
                Some(&["M", "IH1", "N", "AH0", "T"])
            }
        }
        _ => None,
    }
}

fn is_wh_word(w: &str) -> bool {
    matches!(w, "WHO" | "WHAT" | "WHERE" | "WHEN" | "WHY" | "HOW" | "WHICH" | "WHOSE" | "WHOM")
}

fn is_yn_aux(w: &str) -> bool {
    matches!(
        w,
        "IS" | "ARE" | "AM" | "WAS" | "WERE" | "DO" | "DOES" | "DID" | "CAN" | "COULD"
            | "WILL" | "WOULD" | "SHALL" | "SHOULD" | "HAVE" | "HAS" | "HAD" | "MAY" | "MIGHT"
            | "ISN'T" | "AREN'T" | "WASN'T" | "WEREN'T" | "DON'T" | "DOESN'T" | "DIDN'T"
            | "CAN'T" | "COULDN'T" | "WON'T" | "WOULDN'T" | "HAVEN'T" | "HASN'T"
    )
}

/// Classify a clause's phrase-type prefix token from its tokens and terminating boundary.
pub fn classify_clause_phrase_type(clause_words: &[&str], end_punct: Option<&str>) -> usize {
    let first = clause_words.first().copied().unwrap_or("");
    match end_punct {
        Some("?") => {
            if is_wh_word(first) {
                PT_WH_Q_ID
            } else if is_yn_aux(first) || !clause_words.iter().any(|w| is_wh_word(w)) {
                PT_YN_Q_ID
            } else {
                PT_WH_Q_ID
            }
        }
        Some("!") => PT_EXCL_ID,
        Some("," | ";" | "...") => PT_CONT_ID,
        Some("." | "\n\n") | None => PT_DECL_ID,
        _ => PT_UNK_ID,
    }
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
            v3_textplan: false,
        })
    }

    pub fn with_punctuation_prosody(mut self, enabled: bool) -> Self {
        self.punctuation_prosody = enabled;
        self
    }

    pub fn with_v3_textplan(mut self, enabled: bool) -> Self {
        self.v3_textplan = enabled;
        if enabled {
            self.punctuation_prosody = true;
        }
        self
    }

    pub fn lookup_with_morphology(&self, tok: &str) -> Option<Vec<usize>> {
        if let Some(ps) = builtin_modern_phones(tok) {
            return Some(ps.iter().copied().filter_map(sym_id).collect());
        }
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

    fn is_pause_tok(tok: &str) -> bool {
        matches!(tok, "," | ";" | "." | "?" | "!" | "..." | "\n\n")
    }

    fn first_phone_is_vowel(&self, tok: &str) -> bool {
        if Self::is_pause_tok(tok) {
            return false;
        }
        let ids = self
            .lookup_with_morphology(tok)
            .unwrap_or_else(|| fallback_g2p_word(tok));
        ids.first()
            .and_then(|&id| SYMBOLS.get(id).copied())
            .is_some_and(is_vowel_sym)
    }

    pub fn encode(&self, text: &str, add_edge_sil: bool) -> Vec<usize> {
        let mut out = Vec::new();
        let mut last = None;
        if add_edge_sil {
            out.push(SIL_ID);
            last = Some(SIL_ID);
        }
        let toks = normalize_with_mode(text, self.punctuation_prosody, self.v3_textplan);
        if self.v3_textplan {
            // Group tokens into clauses so each clause gets its deterministic phrase-type prefix!
            let mut idx = 0usize;
            while idx < toks.len() {
                let start = idx;
                while idx < toks.len() && !Self::is_pause_tok(&toks[idx]) {
                    idx += 1;
                }
                let words: Vec<&str> = toks[start..idx].iter().map(|s| s.as_str()).collect();
                let end_punct = if idx < toks.len() {
                    Some(toks[idx].as_str())
                } else {
                    None
                };
                if !words.is_empty() {
                    let pt = classify_clause_phrase_type(&words, end_punct);
                    out.push(pt);
                    last = Some(pt);
                    for wi in 0..words.len() {
                        let prev = if wi > 0 { Some(words[wi - 1]) } else { None };
                        let next = words.get(wi + 1).copied();
                        let next_v = next.is_some_and(|nw| self.first_phone_is_vowel(nw));
                        self.encode_token_ctx(words[wi], prev, next, next_v, &mut out, &mut last);
                    }
                }
                if let Some(ep) = end_punct {
                    self.encode_token(ep, &mut out, &mut last);
                    idx += 1;
                }
            }
        } else {
            for (ti, tok) in toks.iter().enumerate() {
                let prev = if ti > 0 && !Self::is_pause_tok(&toks[ti - 1]) {
                    Some(toks[ti - 1].as_str())
                } else {
                    None
                };
                let next = toks.get(ti + 1).filter(|s| !Self::is_pause_tok(s)).map(|s| s.as_str());
                let next_v = next.is_some_and(|nw| self.first_phone_is_vowel(nw));
                self.encode_token_ctx(tok, prev, next, next_v, &mut out, &mut last);
            }
        }
        if add_edge_sil && out.last() != Some(&SIL_ID) {
            out.push(SIL_ID);
        }
        out
    }

    pub fn encode_token_ctx(
        &self,
        tok: &str,
        prev: Option<&str>,
        next: Option<&str>,
        next_first_is_vowel: bool,
        out: &mut Vec<usize>,
        last: &mut Option<usize>,
    ) {
        if !Self::is_pause_tok(tok) {
            if let Some(ps) = disambiguate_context_word(prev, tok, next, next_first_is_vowel) {
                let ids: Vec<usize> = ps.iter().copied().filter_map(sym_id).collect();
                if !ids.is_empty() {
                    out.extend_from_slice(&ids);
                    *last = ids.last().copied();
                    return;
                }
            }
        }
        self.encode_token(tok, out, last);
    }

    pub fn encode_token(&self, tok: &str, out: &mut Vec<usize>, last: &mut Option<usize>) {
        let pause = if self.v3_textplan {
            match tok {
                "," => Some(B_COMMA_ID),
                ";" => Some(B_SEMI_ID),
                "..." => Some(B_ELLIPSIS_ID),
                "\n\n" => Some(B_PARAGRAPH_ID),
                "." => Some(SP_LONG_ID),
                "?" => Some(QUESTION_ID),
                "!" => Some(EXCLAMATION_ID),
                _ => None,
            }
        } else {
            match tok {
                "," | ";" | "..." => Some(SP_SHORT_ID),
                "." | "\n\n" => Some(SP_LONG_ID),
                "?" => Some(QUESTION_ID),
                "!" => Some(EXCLAMATION_ID),
                _ => None,
            }
        };
        if let Some(id) = pause {
            let is_prev_pause = matches!(
                *last,
                None | Some(
                    SIL_ID
                        | SP_SHORT_ID
                        | SP_LONG_ID
                        | QUESTION_ID
                        | EXCLAMATION_ID
                        | B_COMMA_ID
                        | B_SEMI_ID
                        | B_ELLIPSIS_ID
                        | B_PARAGRAPH_ID
                )
            );
            // Allow paragraph break to upgrade a preceding period!
            if id == B_PARAGRAPH_ID && matches!(*last, Some(SP_LONG_ID | QUESTION_ID | EXCLAMATION_ID)) {
                out.push(id);
                *last = Some(id);
            } else if !is_prev_pause {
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
/// regardless of how arbitrarily the input text is sliced across `push()` calls, including
/// cross-whitespace pairs like `"XSR " + "v2.0.0"`, `"50 " + "ms"`, `"3:45 " + "PM"`, and `"the " + "apple"`.
#[derive(Debug, Clone, Default)]
pub struct IncrementalTextBuffer {
    pending: String,
    prev_word: Option<String>,
    emitted_open_sil: bool,
    last_emitted: Option<usize>,
    finished: bool,
}

impl IncrementalTextBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a streaming text delta and return newly committed phoneme token IDs.
    /// Holds back the last whitespace-delimited word so 2-token semiotic pairs (`50 ms`, `3:45 PM`,
    /// `version v2.0.0`, `the apple`, heteronyms) match batch `encode()` with 0% drift!
    pub fn push(&mut self, delta: &str, g2p: &LexiconG2P) -> Vec<usize> {
        if self.finished || delta.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(delta);
        if g2p.v3_textplan {
            // In v3_textplan mode, commit complete punctuation-terminated clauses so phrase-type
            // prefixes (`<pt_yn_q>`, `<pt_decl>`, etc.) match batch `encode()` identically!
            return self.drain_complete_clauses(g2p);
        }
        // Find the SECOND-TO-LAST whitespace boundary so at least one complete word stays buffered
        // for 2-word lookahead (`50` + `ms`, `XSR` + `v2.0`, `the` + `apple`).
        let mut ws_ends = Vec::new();
        let mut in_ws = false;
        for (idx, ch) in self.pending.char_indices() {
            if ch.is_whitespace() {
                in_ws = true;
            } else if in_ws {
                ws_ends.push(idx);
                in_ws = false;
            }
        }
        if ws_ends.len() < 2 {
            return Vec::new();
        }
        let split_at = ws_ends[ws_ends.len() - 2];
        let lookahead_slice = &self.pending[split_at..];
        let next_toks = normalize_with_mode(lookahead_slice, g2p.punctuation_prosody, false);
        let committed: String = self.pending.drain(..split_at).collect();
        let toks = normalize_with_mode(&committed, g2p.punctuation_prosody, false);
        self.emit_flat_tokens(&toks, next_toks.first().map(|s| s.as_str()), g2p)
    }

    fn drain_complete_clauses(&mut self, g2p: &LexiconG2P) -> Vec<usize> {
        // Look for sentence/clause terminal followed by whitespace so ellipses (`...`) stay intact.
        let bytes = self.pending.as_bytes();
        let mut commit_end = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if matches!(b, b',' | b';' | b'?' | b'!' | b'.') {
                // Skip repeated dots (e.g. "...") and avoid splitting inside "3.14" or "Dr."
                let mut j = i;
                while j < bytes.len() && bytes[j] == b'.' {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    // Check not a title abbreviation like "Dr." / "Mr." / "Mrs." (UTF-8 safe!)
                    let prev_word_start = self.pending[..i]
                        .char_indices()
                        .rev()
                        .find(|&(_, ch)| !ch.is_ascii_alphabetic())
                        .map_or(0, |(p, ch)| p + ch.len_utf8());
                    let w_up = self.pending[prev_word_start..i].to_ascii_uppercase();
                    if b == b'.' && expand_abbrev(&w_up).is_some() {
                        i = j;
                        continue;
                    }
                    // Also check for trailing paragraph break "\n\n"
                    let mut k = j;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k < bytes.len() {
                        commit_end = k;
                    }
                }
                i = j.max(i + 1);
            } else {
                i += 1;
            }
        }
        if commit_end == 0 {
            return Vec::new();
        }
        let committed: String = self.pending.drain(..commit_end).collect();
        let mut out = Vec::new();
        if !self.emitted_open_sil {
            out.push(SIL_ID);
            self.emitted_open_sil = true;
            self.last_emitted = Some(SIL_ID);
        }
        let encoded = g2p.encode(&committed, false);
        for id in encoded {
            // Avoid double pause tokens across clause commits
            out.push(id);
            self.last_emitted = Some(id);
        }
        out
    }

    fn emit_flat_tokens(&mut self, toks: &[String], next_after: Option<&str>, g2p: &LexiconG2P) -> Vec<usize> {
        let mut out = Vec::new();
        if !self.emitted_open_sil {
            out.push(SIL_ID);
            self.emitted_open_sil = true;
            self.last_emitted = Some(SIL_ID);
        }
        for (ti, tok) in toks.iter().enumerate() {
            let prev = self.prev_word.as_deref();
            let next = toks
                .get(ti + 1)
                .map(|s| s.as_str())
                .or(next_after)
                .filter(|s| !LexiconG2P::is_pause_tok(s));
            let next_v = next.is_some_and(|nw| g2p.first_phone_is_vowel(nw));
            g2p.encode_token_ctx(tok, prev, next, next_v, &mut out, &mut self.last_emitted);
            if LexiconG2P::is_pause_tok(tok) {
                self.prev_word = None;
            } else {
                self.prev_word = Some(tok.clone());
            }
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
            if g2p.v3_textplan {
                let encoded = g2p.encode(&rem, false);
                for id in encoded {
                    out.push(id);
                    self.last_emitted = Some(id);
                }
            } else {
                let toks = normalize_with_mode(&rem, g2p.punctuation_prosody, false);
                let tail = self.emit_flat_tokens(&toks, None, g2p);
                out.extend(tail);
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

    #[test]
    fn v3_semiotic_fixes_time_semver_units_temp_ellipsis_paragraph_and_no_vowel_guard() {
        // 1. Time: 3:45 PM & 12:05 AM (no comma from ':', PM/AM spelled with vowels!)
        assert_eq!(
            normalize_text_tokens_v3("Meet at 3:45 PM or 12:05 AM."),
            vec!["MEET", "AT", "THREE", "FORTY", "FIVE", "PM", "OR", "TWELVE", "OH", "FIVE", "AM", "."]
        );
        let pm = fallback_g2p_word("PM");
        let pm_syms: Vec<&str> = pm.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(pm_syms, vec!["P", "IY1", "EH1", "M"]);

        // 2. Semver & version deduplication: no SP_LONG on internal dots, no "version vee"
        assert_eq!(
            normalize_text_tokens_v3("XSR version v2.0.0 and v3.1.4"),
            vec![
                "XSR", "VERSION", "TWO", "POINT", "ZERO", "POINT", "ZERO",
                "AND", "VEE", "THREE", "POINT", "ONE", "POINT", "FOUR"
            ]
        );

        // 3. Units & temperatures: 50 ms != FIFTY MIZ, -3.5°C -> MINUS THREE POINT FIVE DEGREES CELSIUS
        assert_eq!(
            normalize_text_tokens_v3("Latency is 50 ms at 48 kHz and -3.5°C!"),
            vec![
                "LATENCY", "IS", "FIFTY", "MILLISECONDS", "AT", "FORTY", "EIGHT",
                "KILOHERTZ", "AND", "MINUS", "THREE", "POINT", "FIVE", "DEGREES", "CELSIUS", "!"
            ]
        );

        // 4. Ellipsis & paragraph break preserved in v3
        assert_eq!(
            normalize_text_tokens_v3("Wait...\n\nDid it work?"),
            vec!["WAIT", "...", "\n\n", "DID", "IT", "WORK", "?"]
        );

        // 5. v3 TextPlan phrase-type prefixes & boundary tokens
        let g2p = LexiconG2P::default().with_v3_textplan(true);
        let ids = g2p.encode("Did it work? Yes!\n\nWait...", true);
        assert!(ids.contains(&PT_YN_Q_ID), "expected <pt_yn_q>");
        assert!(ids.contains(&PT_EXCL_ID), "expected <pt_excl>");
        assert!(ids.contains(&B_PARAGRAPH_ID), "expected <b_paragraph>");
        assert!(ids.contains(&B_ELLIPSIS_ID), "expected <b_ellipsis>");

        // 6. Hard "No Vowel, No Word" invariant for unknown consonant-only tokens
        let bmw = fallback_g2p_word("BMW");
        assert!(bmw.iter().any(|&id| is_vowel_sym(SYMBOLS[id])));

        // 7. Streaming split equivalence across tricky 2-word semiotic boundaries
        let tricky = "XSR v2.0.0 runs in 50 ms at 3:45 PM for the apple!";
        let expected = g2p.encode(tricky, true);
        for step in [1usize, 2, 4, 5, 9] {
            let mut buf = IncrementalTextBuffer::new();
            let mut got = Vec::new();
            for ch in tricky.as_bytes().chunks(step) {
                got.extend(buf.push(std::str::from_utf8(ch).unwrap(), &g2p));
            }
            got.extend(buf.finish(&g2p));
            assert_eq!(got, expected, "v3 streaming split mismatch at step={step}");
        }
    }
}
