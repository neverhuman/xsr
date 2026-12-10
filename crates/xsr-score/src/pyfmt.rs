//! Number formatting and summation that reproduce CPython 3.12 exactly.
//!
//! The v6 Super-Loss formula was frozen as Python code. Its hash is taken over
//! `json.dumps(spec, sort_keys=True, separators=(",", ":"))`, its composite is
//! `round(max(0.0, sum(terms)), 4)`, and its leaderboard files are written with
//! `repr(float)` and `format(x, ".Nf")`. A second implementation only agrees
//! with it byte for byte if these four primitives agree, so they live here and
//! nothing else in the crate formats or rounds a float by hand.

/// `repr(x)` for a Python `float`.
///
/// Shortest digit string that round-trips, in fixed notation when the decimal
/// point position `decpt` satisfies `-4 < decpt <= 16`, otherwise scientific
/// with a sign and at least two exponent digits (`1e-05`, `1e+16`).
#[must_use]
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_owned();
    }
    // `{:e}` without a precision prints the shortest round-trip digits.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let decpt = exponent + 1;

    let mut out = String::with_capacity(digits.len() + 8);
    if x < 0.0 {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.unsigned_abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        let decpt = decpt as usize;
        if decpt >= digits.len() {
            out.push_str(&digits);
            for _ in 0..(decpt - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt]);
            out.push('.');
            out.push_str(&digits[decpt..]);
        }
    }
    out
}

/// `format(x, ".{ndigits}f")`: correctly rounded fixed notation.
#[must_use]
pub fn fmt_fixed(x: f64, ndigits: usize) -> String {
    format!("{x:.ndigits$}")
}

/// `round(x, ndigits)` for a Python `float`.
///
/// CPython rounds the exact binary value correctly (ties to even on the exact
/// decimal expansion) and converts the result back to the nearest double, which
/// is what formatting to `ndigits` places and re-parsing does.
#[must_use]
pub fn round_ndigits(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    fmt_fixed(x, ndigits).parse().unwrap_or(x)
}

/// The builtin `sum()` over floats as implemented since CPython 3.12
/// (Neumaier compensated summation, compensation added once at the end).
#[must_use]
pub fn sum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    for x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            comp += (total - t) + x;
        } else {
            comp += (x - t) + total;
        }
        total = t;
    }
    // CPython only applies the compensation when it is non-zero and finite, so
    // an overflowed sum stays infinite instead of turning into NaN.
    if comp != 0.0 && comp.is_finite() {
        total += comp;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_matches_cpython() {
        // Values and expected strings taken from CPython 3.12 `repr`.
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-1.5, "-1.5"),
            (0.1, "0.1"),
            (0.18, "0.18"),
            (36.98, "36.98"),
            (4000.0, "4000.0"),
            (0.03207, "0.03207"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (-6e-5, "-6e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (123456.789, "123456.789"),
            (0.41000000000000003, "0.41000000000000003"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (2.5e-100, "2.5e-100"),
            (100.0, "100.0"),
            (0.30000000000000004, "0.30000000000000004"),
        ];
        for (x, want) in cases {
            assert_eq!(float_repr(*x), *want, "repr({x:e})");
        }
        assert_eq!(float_repr(f64::NAN), "nan");
        assert_eq!(float_repr(f64::INFINITY), "inf");
        assert_eq!(float_repr(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn round_matches_cpython() {
        // `round(x, n)` in CPython 3.12.
        let cases: &[(f64, usize, f64)] = &[
            (0.5, 0, 0.0),
            (1.5, 0, 2.0),
            (2.5, 0, 2.0),
            (2.675, 2, 2.67),
            (1.005, 2, 1.0),
            (0.12345, 4, 0.1235),
            (0.00005, 4, 0.0001),
            (0.00015, 4, 0.0001),
            (0.125, 2, 0.12),
            (0.375, 2, 0.38),
            (1234.56785, 4, 1234.5678),
            (-0.00004, 4, -0.0),
            (17.543859649122805, 4, 17.5439),
        ];
        for (x, n, want) in cases {
            let got = round_ndigits(*x, *n);
            assert_eq!(got.to_bits(), want.to_bits(), "round({x}, {n}) = {got}");
        }
    }

    #[test]
    fn fixed_matches_cpython() {
        assert_eq!(fmt_fixed(0.125, 2), "0.12");
        assert_eq!(fmt_fixed(2.5, 0), "2");
        assert_eq!(fmt_fixed(3.5, 0), "4");
        assert_eq!(fmt_fixed(-0.0001, 2), "-0.00");
        assert_eq!(fmt_fixed(44.1, 1), "44.1");
        assert_eq!(fmt_fixed(1999.999, 2), "2000.00");
    }

    #[test]
    fn sum_is_compensated_like_cpython_312() {
        // sum([0.18, 0.09, 0.14]) == 0.41000000000000003 and
        // sum([0.1] * 10) == 1.0 in CPython 3.12 (0.9999999999999999 before).
        assert_eq!(
            sum([0.18, 0.09, 0.14]).to_bits(),
            0.410_000_000_000_000_03_f64.to_bits()
        );
        assert_eq!(sum([0.1; 10]), 1.0);
        assert_eq!(sum([1e16, 1.0, -1e16]), 1.0);
        assert_eq!(sum(std::iter::empty()), 0.0);
        assert!(sum([f64::MAX, f64::MAX]).is_infinite());
    }
}
