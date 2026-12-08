//! Pure-Rust deterministic English text normalizer & MFA-lexicon + rule fallback G2P.
//! 100% parity with `python/xsr/xsr/g2p.py`.

use std::collections::HashMap;
use std::path::Path;

use xsr_core::XsrError;

pub mod neural_g2p;
use neural_g2p::NeuralOovG2P;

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
// XSR v4.0.0 structural prosody + breath tokens (89..95 -> V4_VOCAB_SIZE = 96; preserves 0..88!)
pub const QUOTE_OPEN_ID: usize = 89;
pub const QUOTE_CLOSE_ID: usize = 90;
pub const B_COLON_ID: usize = 91;
pub const LIST_ITEM_ID: usize = 92;
pub const EMPH_ID: usize = 93;
pub const CONTRAST_ID: usize = 94;
pub const BREATH_SOFT_ID: usize = 95;
pub const V4_VOCAB_SIZE: usize = 96;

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
        QUOTE_OPEN_ID => Some("<quote_open>"),
        QUOTE_CLOSE_ID => Some("<quote_close>"),
        B_COLON_ID => Some("<b_colon>"),
        LIST_ITEM_ID => Some("<list_item>"),
        EMPH_ID => Some("<emph>"),
        CONTRAST_ID => Some("<contrast>"),
        BREATH_SOFT_ID => Some("<breath_soft>"),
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
        "g" => Some(if plural { "GRAMS" } else { "GRAM" }),
        "mL" | "ml" => Some(if plural { "MILLILITERS" } else { "MILLILITER" }),
        "ft" => Some(if plural { "FEET" } else { "FOOT" }),
        "lb" | "lbs" => Some(if plural { "POUNDS" } else { "POUND" }),
        "oz" => Some(if plural { "OUNCES" } else { "OUNCE" }),
        "mph" | "MPH" => Some("MILES PER HOUR"),
        "fps" | "FPS" => Some("FRAMES PER SECOND"),
        "xRT" | "XRT" => Some("TIMES REAL TIME"),
        _ => None,
    }
}

fn is_determiner_before_num(tok: &str) -> bool {
    matches!(
        tok,
        "A" | "AN" | "THE" | "THIS" | "THAT" | "EACH" | "EVERY" | "OUR" | "ITS"
            | "MY" | "YOUR" | "HIS" | "HER" | "ANOTHER" | "ONE"
    )
}

fn is_predicative_stopword(w: &str) -> bool {
    matches!(
        w,
        "AND" | "OR" | "OF" | "IN" | "ON" | "AT" | "TO" | "FOR" | "WITH" | "BY" | "FROM"
            | "IS" | "ARE" | "WAS" | "WERE" | "BE" | "BEEN" | "THAT" | "WHICH" | "WHO"
            | "AS" | "THAN" | "PER" | "CLEANLY" | "TOTAL" | "ONLY" | "TOO" | "SO"
            | "BUT" | "YET" | "NOR" | "WHEN" | "WHILE" | "IF" | "THEN" | "HERE" | "THERE"
            | "NOW" | "ABOVE" | "BELOW" | "OVER" | "UNDER" | "AROUND" | "ABOUT" | "INTO"
            | "ONTO" | "OFF" | "OUT" | "UP" | "DOWN" | "NOT" | "ACROSS" | "DURING"
    )
}

fn peek_next_alpha_word(chars: &[char], mut k: usize) -> Option<String> {
    let n = chars.len();
    while k < n && matches!(chars[k], ' ' | '\t' | '-') {
        k += 1;
    }
    let start = k;
    while k < n && chars[k].is_ascii_alphabetic() {
        k += 1;
    }
    if k > start {
        Some(chars[start..k].iter().map(|c| c.to_ascii_uppercase()).collect())
    } else {
        None
    }
}

fn try_consume_unit(
    chars: &[char],
    i: usize,
    plural: bool,
    preceded_by_det: bool,
    out: &mut Vec<String>,
) -> usize {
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
        // Attributive/prenominal unit singularization: e.g., "a 10 ms analysis hop", "the 1.5 kg parcel"
        let next_w = peek_next_alpha_word(chars, j);
        let attributive = preceded_by_det
            && next_w
                .as_deref()
                .is_some_and(|w| !is_predicative_stopword(w));
        let eff_plural = plural && !attributive;
        if let Some(exp) = expand_post_number_unit(&raw, eff_plural) {
            for p in exp.split_whitespace() {
                out.push(p.to_string());
            }
            return j;
        }
    }
    i
}

#[derive(Copy, Clone)]
struct CurrencySpec {
    major_sg: &'static str,
    major_pl: &'static str,
    minor_sg: Option<&'static str>,
    minor_pl: Option<&'static str>,
}

fn currency_from_char(c: char) -> Option<CurrencySpec> {
    match c {
        '$' => Some(CurrencySpec {
            major_sg: "DOLLAR",
            major_pl: "DOLLARS",
            minor_sg: Some("CENT"),
            minor_pl: Some("CENTS"),
        }),
        '\u{20AC}' => Some(CurrencySpec {
            major_sg: "EURO",
            major_pl: "EUROS",
            minor_sg: Some("CENT"),
            minor_pl: Some("CENTS"),
        }),
        '\u{00A3}' => Some(CurrencySpec {
            major_sg: "POUND",
            major_pl: "POUNDS",
            minor_sg: Some("PENNY"),
            minor_pl: Some("PENCE"),
        }),
        '\u{00A5}' => Some(CurrencySpec {
            major_sg: "YEN",
            major_pl: "YEN",
            minor_sg: None,
            minor_pl: None,
        }),
        _ => None,
    }
}

fn currency_from_iso(code: &str) -> Option<CurrencySpec> {
    match code {
        "USD" => currency_from_char('$'),
        "EUR" => currency_from_char('\u{20AC}'),
        "GBP" => currency_from_char('\u{00A3}'),
        "JPY" => currency_from_char('\u{00A5}'),
        "CHF" => Some(CurrencySpec {
            major_sg: "SWISS FRANC",
            major_pl: "SWISS FRANCS",
            minor_sg: Some("RAPPEN"),
            minor_pl: Some("RAPPEN"),
        }),
        _ => None,
    }
}

fn expand_currency_amount(
    chars: &[char],
    mut i: usize,
    spec: CurrencySpec,
    out: &mut Vec<String>,
) -> usize {
    let n = chars.len();
    let (major, next_i, _) = parse_int_with_commas(chars, i);
    i = next_i;
    for p in int_to_words(major).split_whitespace() {
        out.push(p.to_string());
    }
    let maj_w = if major == 1 { spec.major_sg } else { spec.major_pl };
    for p in maj_w.split_whitespace() {
        out.push(p.to_string());
    }
    if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
        i += 1;
        let fstart = i;
        while i < n && chars[i].is_ascii_digit() {
            i += 1;
        }
        let fstr: String = chars[fstart..i].iter().collect();
        if let (Some(min_sg), Some(min_pl)) = (spec.minor_sg, spec.minor_pl) {
            if fstr.len() <= 2 {
                let padded = if fstr.len() == 1 {
                    format!("{fstr}0")
                } else {
                    fstr
                };
                let minor = padded.parse::<u64>().unwrap_or(0);
                if minor > 0 {
                    out.push("AND".to_string());
                    for p in int_to_words(minor).split_whitespace() {
                        out.push(p.to_string());
                    }
                    out.push(if minor == 1 { min_sg } else { min_pl }.to_string());
                }
                return i;
            }
        }
        out.push("POINT".to_string());
        for dch in fstr.chars() {
            if let Some(d) = dch.to_digit(10) {
                out.push(ONES[d as usize].to_string());
            }
        }
    }
    i
}

fn is_full_month(w: &str) -> bool {
    matches!(
        w,
        "JANUARY" | "FEBRUARY" | "MARCH" | "APRIL" | "MAY" | "JUNE"
            | "JULY" | "AUGUST" | "SEPTEMBER" | "OCTOBER" | "NOVEMBER" | "DECEMBER"
    )
}

fn expand_month_abbrev(w: &str) -> Option<&'static str> {
    match w {
        "JAN" => Some("JANUARY"),
        "FEB" => Some("FEBRUARY"),
        "MAR" => Some("MARCH"),
        "APR" => Some("APRIL"),
        "JUN" => Some("JUNE"),
        "JUL" => Some("JULY"),
        "AUG" => Some("AUGUST"),
        "SEP" | "SEPT" => Some("SEPTEMBER"),
        "OCT" => Some("OCTOBER"),
        "NOV" => Some("NOVEMBER"),
        "DEC" => Some("DECEMBER"),
        _ => None,
    }
}

fn is_ratio_cue(w: &str) -> bool {
    matches!(
        w,
        "RATIO" | "ASPECT" | "SCALE" | "ODDS" | "SCORE" | "VERSUS"
            | "PROPORTION" | "CONTRAST" | "MIX" | "GEAR"
    )
}

fn peek_day_1_to_31(chars: &[char], mut k: usize) -> bool {
    let n = chars.len();
    if k < n && chars[k] == '.' {
        k += 1;
    }
    while k < n && chars[k] == ' ' {
        k += 1;
    }
    let start = k;
    while k < n && chars[k].is_ascii_digit() {
        k += 1;
    }
    if k == start || k - start > 2 {
        return false;
    }
    // Make sure it's not a decimal, time, or percentage (allow sentence-ending period!)
    if k < n
        && (matches!(chars[k], ':' | '%')
            || (chars[k] == '.' && k + 1 < n && chars[k + 1].is_ascii_digit()))
    {
        return false;
    }
    let v: u64 = chars[start..k].iter().collect::<String>().parse().unwrap_or(0);
    (1..=31).contains(&v)
}

fn peek_of_month(chars: &[char], mut k: usize) -> bool {
    let n = chars.len();
    while k < n && chars[k] == ' ' {
        k += 1;
    }
    let s0 = k;
    while k < n && chars[k].is_ascii_alphabetic() {
        k += 1;
    }
    let w0: String = chars[s0..k].iter().map(|c| c.to_ascii_uppercase()).collect();
    if w0 != "OF" {
        return false;
    }
    while k < n && chars[k] == ' ' {
        k += 1;
    }
    let s1 = k;
    while k < n && chars[k].is_ascii_alphabetic() {
        k += 1;
    }
    let w1: String = chars[s1..k].iter().map(|c| c.to_ascii_uppercase()).collect();
    is_full_month(&w1) || expand_month_abbrev(&w1).is_some()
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

pub fn normalize_text_tokens_v4(text: &str) -> Vec<String> {
    normalize_with_mode_ex(text, true, true, true)
}

fn normalize_with_mode(text: &str, punctuation_prosody: bool, v3_mode: bool) -> Vec<String> {
    normalize_with_mode_ex(text, punctuation_prosody, v3_mode, false)
}

fn normalize_with_mode_ex(
    text: &str,
    punctuation_prosody: bool,
    v3_mode: bool,
    v4_mode: bool,
) -> Vec<String> {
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
    let mut in_ascii_quote = false;
    while i < n {
        let c = chars[i];

        // Quotes (v4 structural framing)
        if c == '\u{201C}' {
            if v4_mode {
                out.push("<quote_open>".to_string());
            }
            i += 1;
            continue;
        }
        if c == '\u{201D}' {
            if v4_mode {
                out.push("<quote_close>".to_string());
            }
            i += 1;
            continue;
        }
        if c == '"' {
            if v4_mode {
                out.push(if in_ascii_quote { "<quote_close>" } else { "<quote_open>" }.to_string());
                in_ascii_quote = !in_ascii_quote;
            }
            i += 1;
            continue;
        }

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
                if (v3_mode || v4_mode) && !out.is_empty() {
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
            out.push(if v3_mode || v4_mode { "..." } else { "," }.to_string());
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

        // Multi-currency symbols: $, €, £, ¥ followed by digit
        if let Some(spec) = currency_from_char(c) {
            if i + 1 < n && chars[i + 1].is_ascii_digit() {
                i = expand_currency_amount(&chars, i + 1, spec, &mut out);
                continue;
            }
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
            let is_all_upper = raw_word.len() >= 2
                && raw_word.bytes().all(|b| b.is_ascii_uppercase());

            // ISO currency prefix before number: e.g., "EUR 240.50", "GBP 75.25", "USD 42"
            if is_all_upper {
                if let Some(spec) = currency_from_iso(&word) {
                    let mut k = i;
                    if k < n && chars[k] == ' ' {
                        k += 1;
                    }
                    if k < n && chars[k].is_ascii_digit() {
                        i = expand_currency_amount(&chars, k, spec, &mut out);
                        continue;
                    }
                }
            }

            // Version tags: "v2" / "v2.0.0" ("VEE TWO POINT ZERO POINT ZERO")
            // Deduplicate "version v2.0.0" -> "VERSION TWO POINT ZERO POINT ZERO"
            if punctuation_prosody && word == "V" && i < n && chars[i].is_ascii_digit() {
                if out.last().map(|s| s.as_str()) != Some("VERSION") {
                    if out.last().is_some_and(|prev| is_known_acronym(prev)) {
                        out.push(",".to_string());
                    }
                    out.push("VEE".to_string());
                }
            } else if raw_word.len() <= 3
                && raw_word.bytes().all(|b| b.is_ascii_alphabetic())
                && i < n
                && chars[i].is_ascii_digit()
            {
                // Alphanumeric IDs: A12 -> LET_A TWELVE (EY1 T W EH1 L V), F3 -> LET_F THREE, H100 -> LET_H ONE HUNDRED
                for ch in word.chars() {
                    out.push(format!("LET_{ch}"));
                }
            } else if word == "MS" && raw_word == "ms" {
                // Lowercase standalone "ms" is milliseconds, NEVER "MIZ"!
                out.push("MILLISECONDS".to_string());
            } else if raw_word == "AM" {
                out.push("A_M".to_string());
            } else if raw_word == "PM" {
                out.push("P_M".to_string());
            } else if raw_word == "ID" {
                out.push("I_D".to_string());
            } else if let Some(full_m) = expand_month_abbrev(&word) {
                if peek_day_1_to_31(&chars, i) {
                    out.push(full_m.to_string());
                    if i < n && chars[i] == '.' {
                        i += 1;
                    }
                } else {
                    out.push(word);
                }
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
            let preceded_by_det = out
                .last()
                .map(|s| s.as_str())
                .is_some_and(is_determiner_before_num);
            let prev_tok = out.last().cloned();
            let (val, next_i, has_comma) = parse_int_with_commas(&chars, i);
            i = next_i;

            // Colon after integer: Ratio/Aspect (3:2, 16:9, ratio 12:10) vs Time of Day (3:45 PM, 12:05 AM)
            if !has_comma && i + 1 < n && chars[i] == ':' && chars[i + 1].is_ascii_digit() {
                let rstart = i + 1;
                let mut rend = rstart;
                while rend < n && chars[rend].is_ascii_digit() {
                    rend += 1;
                }
                let rstr: String = chars[rstart..rend].iter().collect();
                let rval: u64 = rstr.parse().unwrap_or(0);
                let is_ratio = prev_tok.as_deref().is_some_and(is_ratio_cue)
                    || rstr.len() != 2
                    || val > 24
                    || rval >= 60;
                if is_ratio {
                    i = rend;
                    for p in int_to_words(val).split_whitespace() {
                        out.push(p.to_string());
                    }
                    out.push("TO".to_string());
                    for p in int_to_words(rval).split_whitespace() {
                        out.push(p.to_string());
                    }
                    continue;
                } else {
                    // Time of day: 3:45 PM, 12:05 AM, 9:00, 14:30
                    i = rend;
                    for p in int_to_words(val).split_whitespace() {
                        out.push(p.to_string());
                    }
                    if rval == 0 {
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
                    } else if rval < 10 {
                        out.push("OH".to_string());
                        out.push(ONES[rval as usize].to_string());
                    } else {
                        for p in int_to_words(rval).split_whitespace() {
                            out.push(p.to_string());
                        }
                    }
                    // Consume optional AM / PM / A.M. / P.M. -> emit explicit A_M / P_M!
                    let mut k = i;
                    if k < n && chars[k] == ' ' {
                        k += 1;
                    }
                    if k + 1 < n && matches!(chars[k].to_ascii_uppercase(), 'A' | 'P') {
                        let ap = chars[k].to_ascii_uppercase();
                        if chars[k + 1].to_ascii_uppercase() == 'M'
                            && (k + 2 == n || !chars[k + 2].is_ascii_alphabetic())
                        {
                            out.push(if ap == 'A' { "A_M" } else { "P_M" }.to_string());
                            i = k + 2;
                        } else if k + 2 < n
                            && chars[k + 1] == '.'
                            && chars[k + 2].to_ascii_uppercase() == 'M'
                        {
                            out.push(if ap == 'A' { "A_M" } else { "P_M" }.to_string());
                            i = k + 3;
                            if i < n && chars[i] == '.' {
                                i += 1;
                            }
                        }
                    }
                    continue;
                }
            }

            let mut is_plural = val != 1;
            // Multi-dotted semver / IP / decimal: e.g. 2.0.0 or 3.14159 (consume ALL .digits groups!)
            if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                for p in int_to_words(val).split_whitespace() {
                    out.push(p.to_string());
                }
                while i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    i += 1;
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
            } else if !has_comma
                && (1..=31).contains(&val)
                && (prev_tok.as_deref().is_some_and(is_full_month)
                    || (prev_tok.as_deref() == Some("THE") && peek_of_month(&chars, i)))
            {
                // Calendar Date Ordinals: "December 7, 2026" -> "DECEMBER SEVENTH ...", "the 7 of December"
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
                i = try_consume_unit(&chars, i, is_plural, preceded_by_det, &mut out);
            }
        } else if c == '-' {
            let prev_alpha = i > 0 && chars[i - 1].is_ascii_alphabetic();
            let next_alpha = i + 1 < n && chars[i + 1].is_ascii_alphabetic();
            if i + 1 < n && chars[i + 1] == '-' {
                out.push(if v3_mode || v4_mode { ";" } else { "," }.to_string());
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
        } else if c == ':' {
            out.push(if v4_mode { ":" } else if v3_mode { ";" } else { "," }.to_string());
            i += 1;
        } else if matches!(c, ';' | '\u{2014}' | '\u{2013}') {
            out.push(if v3_mode || v4_mode { ";" } else { "," }.to_string());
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
        "A_M" | "P_M" | "U_S" | "I_D" | "TV" | "CEO" | "CTO" | "CFO" | "PDF" | "USB" | "LED"
            | "LCD" | "GPS" | "DNA" | "RNA" | "FAQ" | "SLA" | "KPI" | "MOS" | "WER" | "RTF"
            | "HND" | "HSI" | "FFT" | "STFT" | "HPF" | "LPF" | "DSP" | "PCM" | "FLAC" | "MP3"
            | "CPU" | "GPU" | "TPU" | "NPU" | "API" | "TTS" | "ASR" | "XSR" | "JSR" | "SSH"
            | "TCP" | "UDP" | "DNS" | "TLS" | "SSL" | "VPN" | "HTTP" | "HTTPS" | "HTML"
            | "CSS" | "XML" | "SDK" | "IDE" | "VRAM" | "SSD" | "HDD" | "NVME" | "SQL" | "URL"
            | "CLI" | "TUI" | "GUI" | "LLM" | "MFA" | "ISA" | "AVX" | "ULP" | "IEEE" | "ITU"
            | "EBU" | "UI" | "UX" | "OS" | "IO" | "AI" | "ML" | "NLP" | "RL" | "PR" | "CI"
            | "CD" | "QA" | "IP" | "VIP" | "USA" | "UK" | "EU" | "UN" | "BBC" | "CNN" | "FBI"
            | "CIA" | "DIY" | "ETA" | "ASAP" | "FYI" | "TBD" | "TBA" | "PTO" | "HR" | "BMW"
            | "RGB"
    )
}

fn is_vowel_sym(s: &str) -> bool {
    matches!(s.as_bytes().last(), Some(b'0' | b'1' | b'2'))
}

/// Built-in high-frequency modern/tech, currency, letter-name & lexicon-override pronunciation table.
fn builtin_modern_phones(w: &str) -> Option<&'static [&'static str]> {
    if let Some(rest) = w.strip_prefix("LET_") {
        if rest.len() == 1 {
            let ps = letter_phones(rest.as_bytes()[0]);
            if !ps.is_empty() {
                return Some(ps);
            }
        }
    }
    match w {
        "A_M" => Some(&["EY1", "EH1", "M"]),
        "P_M" => Some(&["P", "IY1", "EH1", "M"]),
        "U_S" => Some(&["Y", "UW1", "EH1", "S"]),
        "I_D" => Some(&["AY1", "D", "IY1"]),
        "AS" => Some(&["AE1", "Z"]),
        "API" => Some(&["EY1", "P", "IY1", "AY1"]),
        "WAV" => Some(&["W", "EY1", "V"]),
        "JSON" => Some(&["JH", "EY1", "S", "AA2", "N"]),
        "SIMD" => Some(&["S", "IH1", "M", "D"]),
        "CUDA" => Some(&["K", "UW1", "D", "AH0"]),
        "NEON" => Some(&["N", "IY1", "AA0", "N"]),
        "YAML" => Some(&["Y", "AE1", "M", "AH0", "L"]),
        "NASA" => Some(&["N", "AE1", "S", "AH0"]),
        "NATO" => Some(&["N", "EY1", "T", "OW0"]),
        "OK" => Some(&["OW1", "K", "EY1"]),
        "EURO" => Some(&["Y", "UH1", "R", "OW0"]),
        "EUROS" => Some(&["Y", "UH1", "R", "OW0", "Z"]),
        "PENCE" => Some(&["P", "EH1", "N", "S"]),
        "FRANC" => Some(&["F", "R", "AE1", "NG", "K"]),
        "FRANCS" => Some(&["F", "R", "AE1", "NG", "K", "S"]),
        "YEN" => Some(&["Y", "EH1", "N"]),
        "RAPPEN" => Some(&["R", "AE1", "P", "AH0", "N"]),
        "ARCHIVE" => Some(&["AA1", "R", "K", "AY2", "V"]),
        "ARCHIVED" => Some(&["AA1", "R", "K", "AY2", "V", "D"]),
        "IDENTIFIER" => Some(&["AY0", "D", "EH1", "N", "T", "AH0", "F", "AY2", "ER0"]),
        "IDENTIFIERS" => Some(&["AY0", "D", "EH1", "N", "T", "AH0", "F", "AY2", "ER0", "Z"]),
        "CHECKSUM" => Some(&["CH", "EH1", "K", "S", "AH2", "M"]),
        "CHECKSUMS" => Some(&["CH", "EH1", "K", "S", "AH2", "M", "Z"]),
        "LOOKAHEAD" => Some(&["L", "UH1", "K", "AH0", "HH", "EH2", "D"]),
        "SUBFRAME" => Some(&["S", "AH1", "B", "F", "R", "EY2", "M"]),
        "SUBFRAMES" => Some(&["S", "AH1", "B", "F", "R", "EY2", "M", "Z"]),
        "VOCODER" => Some(&["V", "OW0", "K", "OW1", "D", "ER0"]),
        "VOCODERS" => Some(&["V", "OW0", "K", "OW1", "D", "ER0", "Z"]),
        "CONFORMER" => Some(&["K", "AH0", "N", "F", "AO1", "R", "M", "ER0"]),
        "KILOGRAM" => Some(&["K", "IH1", "L", "AH0", "G", "R", "AE2", "M"]),
        "KILOGRAMS" => Some(&["K", "IH1", "L", "AH0", "G", "R", "AE2", "M", "Z"]),
        "MILLIGRAM" => Some(&["M", "IH1", "L", "IH0", "G", "R", "AE2", "M"]),
        "MILLIGRAMS" => Some(&["M", "IH1", "L", "IH0", "G", "R", "AE2", "M", "Z"]),
        "GRAM" => Some(&["G", "R", "AE1", "M"]),
        "GRAMS" => Some(&["G", "R", "AE1", "M", "Z"]),
        "MILLIMETER" => Some(&["M", "IH1", "L", "IH0", "M", "IY2", "T", "ER0"]),
        "MILLIMETERS" => Some(&["M", "IH1", "L", "IH0", "M", "IY2", "T", "ER0", "Z"]),
        "CENTIMETER" => Some(&["S", "EH1", "N", "T", "AH0", "M", "IY2", "T", "ER0"]),
        "CENTIMETERS" => Some(&["S", "EH1", "N", "T", "AH0", "M", "IY2", "T", "ER0", "Z"]),
        "KILOMETER" => Some(&["K", "IH0", "L", "AA1", "M", "AH0", "T", "ER0"]),
        "KILOMETERS" => Some(&["K", "IH0", "L", "AA1", "M", "AH0", "T", "ER0", "Z"]),
        "MILLILITER" => Some(&["M", "IH1", "L", "IH0", "L", "IY2", "T", "ER0"]),
        "MILLILITERS" => Some(&["M", "IH1", "L", "IH0", "L", "IY2", "T", "ER0", "Z"]),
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
    let up = word.to_ascii_uppercase();
    if let Some(ps) = builtin_modern_phones(&up) {
        return ps.iter().copied().filter_map(sym_id).collect();
    }
    let clean: String = up
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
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

#[derive(Debug, Clone)]
pub struct LexiconG2P {
    punctuation_prosody: bool,
    v3_textplan: bool,
    v4_textplan: bool,
    breath_rate: f32,
    lex: HashMap<String, Vec<usize>>,
    oov_model: Option<NeuralOovG2P>,
}

impl Default for LexiconG2P {
    fn default() -> Self {
        Self {
            punctuation_prosody: false,
            v3_textplan: false,
            v4_textplan: false,
            breath_rate: 1.0,
            lex: HashMap::new(),
            oov_model: None,
        }
    }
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
            } else if matches!(p, "TO" | "WILL" | "CAN" | "COULD" | "SHOULD" | "PLEASE" | "WE" | "I" | "THEY" | "AND" | "THEN")
                || (p.is_empty() && matches!(nx, "THE" | "A" | "AN" | "THIS" | "THAT" | "EVERY" | "ALL" | "EACH" | "YOUR" | "OUR" | "ITS" | "MY"))
            {
                Some(&["R", "IH0", "K", "AO1", "R", "D"])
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
        "WIND" => {
            if matches!(p, "TO" | "WILL" | "CAN" | "MUST" | "PLEASE")
                || matches!(nx, "UP" | "DOWN" | "AROUND" | "THE")
            {
                Some(&["W", "AY1", "N", "D"])
            } else {
                Some(&["W", "IH1", "N", "D"])
            }
        }
        "OBJECT" => {
            if matches!(p, "TO" | "WILL" | "CAN" | "WE" | "I" | "THEY" | "DON'T") {
                Some(&["AH0", "B", "JH", "EH1", "K", "T"])
            } else if matches!(p, "THE" | "A" | "AN" | "THIS" | "THAT" | "EACH" | "EVERY") {
                Some(&["AA1", "B", "JH", "EH0", "K", "T"])
            } else {
                None
            }
        }
        "PRODUCE" => {
            if matches!(p, "FRESH" | "LOCAL" | "ORGANIC" | "FARM") {
                Some(&["P", "R", "OW1", "D", "UW0", "S"])
            } else if matches!(p, "TO" | "WILL" | "CAN" | "MAY" | "WE" | "THEY") {
                Some(&["P", "R", "AH0", "D", "UW1", "S"])
            } else {
                None
            }
        }
        "CONTRACT" => {
            if matches!(p, "THE" | "A" | "THIS" | "THAT" | "OUR" | "NEW" | "SIGNED") {
                Some(&["K", "AA1", "N", "T", "R", "AE0", "K", "T"])
            } else if matches!(p, "TO" | "WILL" | "CAN" | "MAY") {
                Some(&["K", "AH0", "N", "T", "R", "AE1", "K", "T"])
            } else {
                None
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

fn is_forbidden_compound_part(w: &str) -> bool {
    matches!(
        w,
        "OF" | "IN" | "AT" | "OR" | "TO" | "BY" | "AN" | "AS" | "IS" | "IT"
            | "ON" | "UP" | "BE" | "DO" | "GO" | "NO" | "SO" | "WE" | "HE"
            | "ME" | "MY" | "US" | "AM" | "IF" | "ED" | "ER" | "ING" | "THE"
            | "AND" | "FOR" | "NOT" | "ARE" | "BUT" | "HAS" | "HAD" | "WAS"
    )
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
        let oov_model = path
            .parent()
            .map(|p| p.join("oov_g2p.safetensors"))
            .filter(|p| p.exists())
            .and_then(|p| NeuralOovG2P::load(&p).ok());
        Ok(Self {
            lex,
            punctuation_prosody: false,
            v3_textplan: false,
            v4_textplan: false,
            breath_rate: 1.0,
            oov_model,
        })
    }

    pub fn with_oov_model(mut self, path: &Path) -> Result<Self, XsrError> {
        self.oov_model = Some(NeuralOovG2P::load(path)?);
        Ok(self)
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

    pub fn with_v4_textplan(mut self, enabled: bool) -> Self {
        self.v4_textplan = enabled;
        if enabled {
            self.v3_textplan = true;
            self.punctuation_prosody = true;
        }
        self
    }

    pub fn with_breath_rate(mut self, rate: f32) -> Self {
        self.breath_rate = rate.clamp(0.0, 2.5);
        self
    }

    pub fn lookup_with_morphology(&self, tok: &str) -> Option<Vec<usize>> {
        // 0. Built-in modern/currency/letter overrides AND known spelling acronyms run BEFORE self.lex
        // so corrupted lexicon entries (e.g., API -> "appy", AS -> "EH1 Z") can never win!
        if let Some(ps) = builtin_modern_phones(tok) {
            return Some(ps.iter().copied().filter_map(sym_id).collect());
        }
        if is_known_acronym(tok) {
            let mut ps: Vec<&str> = Vec::new();
            for &ch in tok.as_bytes() {
                ps.extend_from_slice(letter_phones(ch));
            }
            return Some(ps.into_iter().filter_map(sym_id).collect());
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
            // Longest-stem-first: ARCHIVE before ARCHIV, plus -IED -> -Y and doubled consonant (SHIPPED -> SHIP)
            let mut cands: Vec<String> = Vec::with_capacity(4);
            cands.push(tok[..tok.len() - 1].to_string());
            cands.push(tok[..tok.len() - 2].to_string());
            if tok.ends_with("IED") && tok.len() > 4 {
                cands.push(format!("{}Y", &tok[..tok.len() - 3]));
            }
            let b = tok.as_bytes();
            if tok.len() > 5 && b[tok.len() - 3] == b[tok.len() - 4] {
                cands.push(tok[..tok.len() - 3].to_string());
            }
            for st in &cands {
                if let Some(stem) = self.lex.get(st.as_str()) {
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
        if tok.len() > 4 && tok.ends_with("IES") {
            let y_stem = format!("{}Y", &tok[..tok.len() - 3]);
            if let Some(stem) = self.lex.get(y_stem.as_str()) {
                let mut out = stem.clone();
                out.extend(sym_id("Z"));
                return Some(out);
            }
        }
        if tok.len() > 4 && tok.ends_with("IER") {
            let y_stem = format!("{}Y", &tok[..tok.len() - 3]);
            if let Some(stem) = self.lex.get(y_stem.as_str()) {
                let mut out = stem.clone();
                out.extend(sym_id("ER0"));
                return Some(out);
            }
        }
        if tok.len() > 3 && tok.ends_with('S') {
            let s1 = &tok[..tok.len() - 1];
            let s2 = if tok.ends_with("ES") && tok.len() > 4 {
                Some(&tok[..tok.len() - 2])
            } else {
                None
            };
            for st in [Some(s1), s2].into_iter().flatten() {
                if let Some(stem) = self.lex.get(st) {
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
        }
        // 3. Productive derivational suffixes (including doubled consonant for -ING/-ER, e.g., SHIPPING -> SHIP)
        for &(suf, phs) in &MORPH_SUFFIXES {
            if tok.len() > suf.len() + 2 && tok.ends_with(suf) {
                let base = &tok[..tok.len() - suf.len()];
                let base_e = format!("{base}E");
                let mut cands: Vec<&str> = vec![base, base_e.as_str()];
                let bb = base.as_bytes();
                if bb.len() >= 3 && bb[bb.len() - 1] == bb[bb.len() - 2] {
                    cands.push(&base[..base.len() - 1]);
                }
                for cand in cands {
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
        // 4. Compound-word lexicon split with strict guardrails: both halves >= 4 chars, no function words!
        if tok.len() >= 8 && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
            for k in (4..=tok.len() - 4).rev() {
                let l_str = &tok[..k];
                let r_str = &tok[k..];
                if is_forbidden_compound_part(l_str) || is_forbidden_compound_part(r_str) {
                    continue;
                }
                if let (Some(l), Some(r)) = (self.lex.get(l_str), self.lex.get(r_str)) {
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
        matches!(tok, "," | ";" | ":" | "." | "?" | "!" | "..." | "\n\n")
    }

    fn is_meta_tok(tok: &str) -> bool {
        matches!(tok, "<quote_open>" | "<quote_close>")
    }

    fn first_phone_is_vowel(&self, tok: &str) -> bool {
        if Self::is_pause_tok(tok) || Self::is_meta_tok(tok) {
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
        self.encode_with_breath_rate(text, add_edge_sil, self.breath_rate)
    }

    pub fn encode_with_breath_rate(
        &self,
        text: &str,
        add_edge_sil: bool,
        breath_rate: f32,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        let mut last = None;
        if add_edge_sil {
            out.push(SIL_ID);
            last = Some(SIL_ID);
        }
        let toks = normalize_with_mode_ex(
            text,
            self.punctuation_prosody,
            self.v3_textplan,
            self.v4_textplan,
        );
        if self.v3_textplan || self.v4_textplan {
            // Group tokens into clauses so each clause gets its deterministic phrase-type prefix!
            let mut idx = 0usize;
            let mut words_since_breath = 0usize;
            let br = breath_rate.clamp(0.0, 2.5);
            let breath_thresh: usize = if br > 0.05 {
                (18.0 / br).round().clamp(8.0, 48.0) as usize
            } else {
                usize::MAX
            };
            while idx < toks.len() {
                // Emit quote open/close tags cleanly
                if toks[idx] == "<quote_open>" {
                    if self.v4_textplan {
                        out.push(QUOTE_OPEN_ID);
                        last = Some(QUOTE_OPEN_ID);
                    }
                    idx += 1;
                    continue;
                }
                if toks[idx] == "<quote_close>" {
                    if self.v4_textplan {
                        out.push(QUOTE_CLOSE_ID);
                        last = Some(QUOTE_CLOSE_ID);
                    }
                    idx += 1;
                    continue;
                }
                let start = idx;
                while idx < toks.len()
                    && !Self::is_pause_tok(&toks[idx])
                    && !Self::is_meta_tok(&toks[idx])
                {
                    idx += 1;
                }
                let words: Vec<&str> = toks[start..idx].iter().map(|s| s.as_str()).collect();
                let end_punct = if idx < toks.len() && Self::is_pause_tok(&toks[idx]) {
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
                    words_since_breath += words.len();
                }
                if let Some(ep) = end_punct {
                    // Detect short list-item continuation comma in v4_textplan (e.g. "CPU, GPU, USB, ...")
                    let is_list_comma = self.v4_textplan
                        && ep == ","
                        && words.len() <= 3
                        && idx + 2 < toks.len()
                        && (toks.get(idx + 2).map(|s| s.as_str()) == Some(",")
                            || toks.get(idx + 3).map(|s| s.as_str()) == Some(",")
                            || toks.get(idx + 1).map(|s| s.as_str()) == Some("AND")
                            || toks.get(idx + 1).map(|s| s.as_str()) == Some("OR"));
                    if is_list_comma {
                        out.push(LIST_ITEM_ID);
                        last = Some(LIST_ITEM_ID);
                    } else {
                        self.encode_token(ep, &mut out, &mut last);
                    }
                    // Seeded natural breath insertion in v4_textplan at sentence/paragraph/long-clause boundaries
                    let has_more_words = toks[idx + 1..]
                        .iter()
                        .any(|t| !Self::is_pause_tok(t) && !Self::is_meta_tok(t));
                    if self.v4_textplan
                        && has_more_words
                        && words_since_breath >= breath_thresh
                        && matches!(ep, "." | "?" | "!" | "\n\n" | ";" | ":")
                    {
                        let btok = if matches!(ep, "\n\n" | "." | "?" | "!") {
                            BREATH_ID
                        } else {
                            BREATH_SOFT_ID
                        };
                        out.push(btok);
                        last = Some(btok);
                        words_since_breath = 0;
                    }
                    idx += 1;
                }
            }
        } else {
            for (ti, tok) in toks.iter().enumerate() {
                if Self::is_meta_tok(tok) {
                    continue;
                }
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
        if !Self::is_pause_tok(tok) && !Self::is_meta_tok(tok) {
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
        let pause = if self.v4_textplan {
            match tok {
                "," => Some(B_COMMA_ID),
                ";" => Some(B_SEMI_ID),
                ":" => Some(B_COLON_ID),
                "..." => Some(B_ELLIPSIS_ID),
                "\n\n" => Some(B_PARAGRAPH_ID),
                "." => Some(SP_LONG_ID),
                "?" => Some(QUESTION_ID),
                "!" => Some(EXCLAMATION_ID),
                _ => None,
            }
        } else if self.v3_textplan {
            match tok {
                "," => Some(B_COMMA_ID),
                ";" | ":" => Some(B_SEMI_ID),
                "..." => Some(B_ELLIPSIS_ID),
                "\n\n" => Some(B_PARAGRAPH_ID),
                "." => Some(SP_LONG_ID),
                "?" => Some(QUESTION_ID),
                "!" => Some(EXCLAMATION_ID),
                _ => None,
            }
        } else {
            match tok {
                "," | ";" | ":" | "..." => Some(SP_SHORT_ID),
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
                        | B_COLON_ID
                        | B_ELLIPSIS_ID
                        | B_PARAGRAPH_ID
                        | LIST_ITEM_ID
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
            let ids = self
                .oov_model
                .as_ref()
                .map(|m| m.predict_word(tok))
                .filter(|v| {
                    !v.is_empty()
                        && v.iter()
                            .any(|&id| SYMBOLS.get(id).copied().is_some_and(is_vowel_sym))
                })
                .unwrap_or_else(|| fallback_g2p_word(tok));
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
    breath_rate_override: Option<f32>,
}

impl IncrementalTextBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_breath_rate(&mut self, rate: f32) {
        if rate.is_finite() {
            self.breath_rate_override = Some(rate.clamp(0.0, 2.5));
        }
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
        // Commit ONE complete sentence/clause at a time (exempting abbreviations, months, a.m./p.m.,
        // open quotes, and unresolved comma lists) so `--text`, `--stdin`, and `--stdin-deltas`
        // emit the EXACT same clause sequence and preserve `\n\n` paragraph breaks bit-identically!
        let mut out = Vec::new();
        loop {
            let bytes = self.pending.as_bytes();
            let mut commit_end = 0usize;
            let mut in_quote = false;
            let mut i = 0usize;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'"' {
                    in_quote = !in_quote;
                    i += 1;
                    continue;
                }
                if !in_quote && matches!(b, b';' | b'?' | b'!' | b'.') {
                    // Skip repeated dots (e.g. "...") and avoid splitting inside "3.14", "Dr.", "Dec. 7", "a.m."/"p.m."
                    let mut j = i;
                    while j < bytes.len() && bytes[j] == b'.' {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        if b == b'.' && j == i + 1 {
                            let prev_word_start = self.pending[..i]
                                .char_indices()
                                .rev()
                                .find(|&(_, ch)| !ch.is_ascii_alphabetic())
                                .map_or(0, |(p, ch)| p + ch.len_utf8());
                            let w_up = self.pending[prev_word_start..i].to_ascii_uppercase();
                            // Exempt titles (Dr./Mr.), months (Dec./Jan.), and single-letter abbrevs (a.m./p.m./U.S.)
                            if expand_abbrev(&w_up).is_some()
                                || expand_month_abbrev(&w_up).is_some()
                                || w_up.len() == 1
                            {
                                i = j;
                                continue;
                            }
                        }
                        let mut k = j;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < bytes.len() {
                            commit_end = k;
                            break;
                        }
                    }
                    i = j.max(i + 1);
                } else {
                    i += 1;
                }
            }
            if commit_end == 0 {
                break;
            }
            let committed: String = self.pending.drain(..commit_end).collect();
            if !self.emitted_open_sil {
                out.push(SIL_ID);
                self.emitted_open_sil = true;
                self.last_emitted = Some(SIL_ID);
            }
            let encoded = match self.breath_rate_override {
                Some(br) => g2p.encode_with_breath_rate(&committed, false, br),
                None => g2p.encode(&committed, false),
            };
            for id in encoded {
                out.push(id);
                self.last_emitted = Some(id);
            }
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
            if g2p.v3_textplan || g2p.v4_textplan {
                let encoded = match self.breath_rate_override {
                    Some(br) => g2p.encode_with_breath_rate(&rem, false, br),
                    None => g2p.encode(&rem, false),
                };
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
        // 1. Time: 3:45 PM & 12:05 AM (explicit A_M / P_M -> EY1 EH1 M / P IY1 EH1 M, never verb "am"!)
        assert_eq!(
            normalize_text_tokens_v3("Meet at 3:45 PM or 12:05 AM."),
            vec!["MEET", "AT", "THREE", "FORTY", "FIVE", "P_M", "OR", "TWELVE", "OH", "FIVE", "A_M", "."]
        );
        let pm = fallback_g2p_word("P_M");
        let pm_syms: Vec<&str> = pm.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(pm_syms, vec!["P", "IY1", "EH1", "M"]);
        let am = fallback_g2p_word("A_M");
        let am_syms: Vec<&str> = am.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(am_syms, vec!["EY1", "EH1", "M"]);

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

    #[test]
    fn v4_semiotic_fixes_all_10_classes() {
        // 1. Multi-currency: €, £, ¥, ISO EUR/GBP
        assert_eq!(
            normalize_text_tokens_v4("Paid €240.50 and £75.25 plus ¥500."),
            vec![
                "PAID", "TWO", "HUNDRED", "FORTY", "EUROS", "AND", "FIFTY", "CENTS",
                "AND", "SEVENTY", "FIVE", "POUNDS", "AND", "TWENTY", "FIVE", "PENCE",
                "PLUS", "FIVE", "HUNDRED", "YEN", "."
            ]
        );
        // 2. Ratio vs time
        assert_eq!(
            normalize_text_tokens_v4("Ratio 3:2 and 16:9 at 12:05 AM."),
            vec!["RATIO", "THREE", "TO", "TWO", "AND", "SIXTEEN", "TO", "NINE", "AT", "TWELVE", "OH", "FIVE", "A_M", "."]
        );
        // 3. Calendar date ordinals
        assert_eq!(
            normalize_text_tokens_v4("December 7, 2026 and Dec 3."),
            vec!["DECEMBER", "SEVENTH", ",", "TWENTY", "TWENTY", "SIX", "AND", "DECEMBER", "THIRD", "."]
        );
        // 4. Alphanumeric IDs -> stressed letter names (LET_A -> EY1)
        assert_eq!(
            normalize_text_tokens_v4("Identifier A12 and M3."),
            vec!["IDENTIFIER", "LET_A", "TWELVE", "AND", "LET_M", "THREE", "."]
        );
        // 5. Attributive/prenominal unit singularization vs predicative plural
        assert_eq!(
            normalize_text_tokens_v4("Use a 10 ms analysis hop and the 1.5 kg parcel; latency is 10 ms."),
            vec![
                "USE", "A", "TEN", "MILLISECOND", "ANALYSIS", "HOP", "AND", "THE",
                "ONE", "POINT", "FIVE", "KILOGRAM", "PARCEL", ";", "LATENCY", "IS",
                "TEN", "MILLISECONDS", "."
            ]
        );
        // 6. Acronym & lexicon overrides beat corrupted lexicon entries!
        let mut lex = HashMap::new();
        lex.insert("API".into(), vec![sym_id("AE1").unwrap(), sym_id("P").unwrap(), sym_id("IY0").unwrap()]);
        lex.insert("AS".into(), vec![sym_id("EH1").unwrap(), sym_id("Z").unwrap()]);
        lex.insert("AM".into(), vec![sym_id("AE1").unwrap(), sym_id("M").unwrap()]);
        let g2p = LexiconG2P {
            lex,
            punctuation_prosody: true,
            v3_textplan: true,
            v4_textplan: true,
            breath_rate: 1.0,
            oov_model: None,
        };
        let api_ids = g2p.lookup_with_morphology("API").unwrap();
        let api_syms: Vec<&str> = api_ids.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(api_syms, vec!["EY1", "P", "IY1", "AY1"]);
        let as_ids = g2p.lookup_with_morphology("AS").unwrap();
        let as_syms: Vec<&str> = as_ids.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(as_syms, vec!["AE1", "Z"]);
        let wav_ids = g2p.lookup_with_morphology("WAV").unwrap();
        let wav_syms: Vec<&str> = wav_ids.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(wav_syms, vec!["W", "EY1", "V"]);
        let arch_ids = g2p.lookup_with_morphology("ARCHIVED").unwrap();
        let arch_syms: Vec<&str> = arch_ids.iter().map(|&i| SYMBOLS[i]).collect();
        assert_eq!(arch_syms, vec!["AA1", "R", "K", "AY2", "V", "D"]);

        // 7. Clause-initial RECORD imperative verb + v4 structural tokens (quote, colon, list_item)
        let enc = g2p.encode("Note: \"Record the seed, CPU, GPU, and WAV.\"", true);
        assert!(enc.contains(&B_COLON_ID), "expected <b_colon>");
        assert!(enc.contains(&QUOTE_OPEN_ID), "expected <quote_open>");
        assert!(enc.contains(&QUOTE_CLOSE_ID), "expected <quote_close>");
        assert!(enc.contains(&LIST_ITEM_ID), "expected <list_item>");
    }
}
