//! Vectorized Spark `DateTimeFormatter` parsing and formatting kernels:
//! - `spark.parse_dt_pattern@1` (`to_timestamp`, `try_to_timestamp`, `to_date` 2-arg, `unix_timestamp`, `to_unix_timestamp`)
//! - `spark.date_format@1` (`date_format`, `to_char` / `to_varchar` for date/timestamp)

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder, Vector};
use serde::{Deserialize, Serialize};
use tonic::Status;

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::cast::{
    SparkZone, ZoneConvError, days_in_month_civil, is_leap_civil, resolve_spark_zone,
};
use super::datetime::{civil_from_days, days_from_civil};
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

const DOCROOT: &str = "https://spark.apache.org/docs/latest";
const LEGACY_POLICY_CONF: &str = "\"spark.sql.legacy.timeParserPolicy\"";
pub(super) const MAX_PATTERN_DEPTH: usize = 32;
pub(super) const MAX_PATTERN_LEN: usize = 4096;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkParseDtPatternUdf))?;
    builder.register_scalar(Arc::new(SparkDateFormatUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Spark DateTimeFormatter pattern AST, validator, parser, and formatter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternElem {
    Literal(String),
    Field(char, usize),
    Optional(Vec<PatternElem>),
}

#[derive(Debug, Clone)]
pub struct CompiledPattern {
    pub elems: Vec<PatternElem>,
    pub has_zone: bool,
    pub has_zone_name: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PatternError {
    UpgradeRecognition(String),
    WeekBased(char),
    Length(String),
    IllegalChar(char, String),
    Unrecognized(String),
    UnsupportedLength,
}

impl PatternError {
    /// Returns a copy with any embedded pattern string truncated to at most 64 Unicode chars
    /// so deferred runtime error payloads stay well below GooseDB's 4,096-byte payload limit.
    pub fn truncated(self) -> Self {
        let trunc = |s: String| -> String {
            if s.chars().count() > 64 {
                s.chars().take(64).collect()
            } else {
                s
            }
        };
        match self {
            Self::UpgradeRecognition(p) => Self::UpgradeRecognition(trunc(p)),
            Self::WeekBased(c) => Self::WeekBased(c),
            Self::Length(style) => Self::Length(trunc(style)),
            Self::IllegalChar(c, p) => Self::IllegalChar(c, trunc(p)),
            Self::Unrecognized(p) => Self::Unrecognized(trunc(p)),
            Self::UnsupportedLength => Self::UnsupportedLength,
        }
    }

    pub fn into_status(self) -> Status {
        match self {
            PatternError::UpgradeRecognition(pat) => SparkErrorSite::new(
                "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
                SparkExceptionKind::SparkUpgrade,
            )
            .error(vec![format!("'{pat}'"), LEGACY_POLICY_CONF.into(), DOCROOT.into()])
            .into_status(),
            PatternError::WeekBased(c) => SparkErrorSite::new(
                "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN",
                SparkExceptionKind::SparkIllegalArgument,
            )
            .error(vec![c.to_string()])
            .into_status(),
            PatternError::Length(style) => SparkErrorSite::new(
                "INVALID_DATETIME_PATTERN.LENGTH",
                SparkExceptionKind::SparkIllegalArgument,
            )
            .error(vec![style])
            .into_status(),
            PatternError::IllegalChar(c, pat) => SparkErrorSite::new(
                "INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER",
                SparkExceptionKind::SparkIllegalArgument,
            )
            .error(vec![c.to_string(), pat])
            .into_status(),
            PatternError::Unrecognized(pat) => SparkErrorSite::new(
                "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
                SparkExceptionKind::Runtime,
            )
            .error(vec![format!("'{pat}'"), DOCROOT.into()])
            .into_status(),
            PatternError::UnsupportedLength => crate::reject::unsupported(
                "datetime-pattern",
                "datetime pattern length exceeds 4096 bytes",
            ),
        }
    }
}

/// Checks whether Java's legacy `SimpleDateFormat` would accept `pattern` in O(N) time and O(1) space.
fn accepted_by_simple_date_format(pattern: &str) -> bool {
    let mut it = pattern.chars().peekable();
    let mut in_quote = false;
    while let Some(ch) = it.next() {
        if ch == '\'' {
            if it.peek() == Some(&'\'') {
                it.next();
                continue;
            }
            in_quote = !in_quote;
            continue;
        }
        if !in_quote && ch.is_ascii_alphabetic() {
            let mut run = 1usize;
            while it.peek() == Some(&ch) {
                it.next();
                run += 1;
            }
            let ok = match ch {
                'G' | 'y' | 'Y' | 'M' | 'L' | 'w' | 'W' | 'D' | 'd' | 'F' | 'E' | 'u' | 'a'
                | 'H' | 'k' | 'K' | 'h' | 'm' | 's' | 'S' | 'z' | 'Z' => true,
                'X' => run <= 3,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    !in_quote
}

/// Non-recursive O(N) quote-aware port of Spark `DateTimeFormatterHelper.convertIncompatiblePattern`.
/// Runs before length/depth caps and `DateTimeFormatterBuilder` parsing, matching Spark's exact
/// 3-pass priority within each unquoted segment: (1) week-based letters, (2) illegal characters,
/// (3) unsupported run lengths in Spark's fixed style order (`G, M, L, E, Q, q` >= 5, `y` >= 7).
fn check_spark_incompatible_pattern(
    pattern: &str,
    is_parsing: bool,
    sdf_ok: bool,
) -> Result<(), PatternError> {
    let preview = || -> String {
        if pattern.len() > MAX_PATTERN_LEN {
            pattern.chars().take(64).collect()
        } else {
            pattern.into()
        }
    };
    for (idx, part) in pattern.split('\'').enumerate() {
        if idx % 2 != 0 {
            continue;
        }
        // Pass 1: week-based letters
        for ch in part.chars() {
            if matches!(ch, 'Y' | 'W' | 'w' | 'u' | 'e' | 'c') {
                return Err(if sdf_ok {
                    PatternError::UpgradeRecognition(preview())
                } else {
                    PatternError::WeekBased(ch)
                });
            }
        }
        // Pass 2: illegal letters (and parsing-disallowed letters)
        for ch in part.chars() {
            if matches!(ch, 'A' | 'B' | 'n' | 'N' | 'p')
                || (is_parsing && matches!(ch, 'E' | 'F' | 'q' | 'Q'))
            {
                return Err(if sdf_ok {
                    PatternError::UpgradeRecognition(preview())
                } else {
                    PatternError::IllegalChar(ch, preview())
                });
            }
        }
        // Pass 3: unsupported pattern lengths in Spark 4.3.0's exact Set iteration order
        for style in ["QQQQQ", "EEEEE", "yyyyyyy", "MMMMM", "LLLLL", "GGGGG", "qqqqq"] {
            if part.contains(style) {
                return Err(if sdf_ok {
                    PatternError::UpgradeRecognition(preview())
                } else {
                    PatternError::Length(style.into())
                });
            }
        }
    }
    Ok(())
}

/// Validates and compiles a Spark Java `DateTimeFormatter` pattern.
pub fn compile_dt_pattern(pattern: &str, is_parsing: bool) -> Result<CompiledPattern, PatternError> {
    let sdf_ok = accepted_by_simple_date_format(pattern);
    // 1. Run Spark's `convertIncompatiblePattern` checks first (non-recursive O(N)).
    check_spark_incompatible_pattern(pattern, is_parsing, sdf_ok)?;
    // 2. O(N) quote-aware bracket & depth pre-scan (no recursion):
    // - Java DateTimeFormatterBuilder auto-closes unclosed `[` at end-of-pattern, whereas a
    //   stray `]` or unclosed `'` is a syntax error (UpgradeRecognition / Unrecognized).
    // - Syntactically valid patterns exceeding our 4096-byte length or 32-level depth cap ->
    //   UnsupportedLength (U-datetime-pattern).
    {
        let mut depth = 0usize;
        let mut max_depth = 0usize;
        let mut in_quote = false;
        let mut unmatched_close = false;
        let mut it = pattern.chars().peekable();
        while let Some(c) = it.next() {
            if c == '\'' {
                if it.peek() == Some(&'\'') {
                    it.next();
                } else {
                    in_quote = !in_quote;
                }
            } else if !in_quote {
                if c == '[' {
                    depth += 1;
                    if depth > max_depth {
                        max_depth = depth;
                    }
                } else if c == ']' {
                    if depth == 0 {
                        unmatched_close = true;
                    } else {
                        depth -= 1;
                    }
                }
            }
        }
        let syntax_ok = !in_quote && !unmatched_close;
        if pattern.len() > MAX_PATTERN_LEN || max_depth > MAX_PATTERN_DEPTH {
            if syntax_ok {
                return Err(PatternError::UnsupportedLength);
            }
            let preview: String = pattern.chars().take(64).collect();
            return Err(if sdf_ok {
                PatternError::UpgradeRecognition(preview)
            } else {
                PatternError::Unrecognized(preview)
            });
        }
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut pos = 0usize;
    let mut has_zone = false;
    let mut has_zone_name = false;

    #[allow(clippy::too_many_arguments)]
    fn parse_seq(
        chars: &[char],
        pos: &mut usize,
        depth: usize,
        stop_bracket: bool,
        pattern: &str,
        is_parsing: bool,
        sdf_ok: bool,
        has_zone: &mut bool,
        has_zone_name: &mut bool,
    ) -> Result<Vec<PatternElem>, PatternError> {
        let mut out = Vec::new();
        while *pos < chars.len() {
            let ch = chars[*pos];
            if ch == ']' {
                if stop_bracket {
                    *pos += 1;
                    return Ok(out);
                } else {
                    return Err(if sdf_ok {
                        PatternError::UpgradeRecognition(pattern.into())
                    } else {
                        PatternError::Unrecognized(pattern.into())
                    });
                }
            }
            if ch == '[' {
                if depth >= MAX_PATTERN_DEPTH {
                    return Err(PatternError::Unrecognized(pattern.chars().take(64).collect()));
                }
                *pos += 1;
                let inner = parse_seq(
                    chars,
                    pos,
                    depth + 1,
                    true,
                    pattern,
                    is_parsing,
                    sdf_ok,
                    has_zone,
                    has_zone_name,
                )?;
                out.push(PatternElem::Optional(inner));
                continue;
            }
            // JDK DateTimeFormatterBuilder reserves '{', '}', '#' unquoted.
            if matches!(ch, '{' | '}' | '#') {
                return Err(if sdf_ok {
                    PatternError::UpgradeRecognition(pattern.into())
                } else {
                    PatternError::Unrecognized(pattern.into())
                });
            }
            if ch == '\'' {
                *pos += 1;
                if *pos < chars.len() && chars[*pos] == '\'' {
                    *pos += 1;
                    out.push(PatternElem::Literal("'".into()));
                    continue;
                }
                let mut lit = String::new();
                let mut closed = false;
                while *pos < chars.len() {
                    if chars[*pos] == '\'' {
                        if *pos + 1 < chars.len() && chars[*pos + 1] == '\'' {
                            lit.push('\'');
                            *pos += 2;
                        } else {
                            *pos += 1;
                            closed = true;
                            break;
                        }
                    } else {
                        lit.push(chars[*pos]);
                        *pos += 1;
                    }
                }
                if !closed {
                    return Err(PatternError::Unrecognized(pattern.into()));
                }
                out.push(PatternElem::Literal(lit));
                continue;
            }
            if ch.is_ascii_alphabetic() {
                let mut run = 1usize;
                while *pos + run < chars.len() && chars[*pos + run] == ch {
                    run += 1;
                }
                *pos += run;

                // 1. Spark DateTimeFormatterHelper.convertIncompatiblePattern checks.
                if matches!(ch, 'Y' | 'W' | 'w' | 'u' | 'e' | 'c') {
                    return Err(if sdf_ok {
                        PatternError::UpgradeRecognition(pattern.into())
                    } else {
                        PatternError::WeekBased(ch)
                    });
                }
                if matches!(ch, 'A' | 'B' | 'n' | 'N' | 'p')
                    || (is_parsing && matches!(ch, 'E' | 'F' | 'q' | 'Q'))
                {
                    return Err(if sdf_ok {
                        PatternError::UpgradeRecognition(pattern.into())
                    } else {
                        PatternError::IllegalChar(ch, pattern.into())
                    });
                }
                if (matches!(ch, 'G' | 'M' | 'L' | 'E' | 'Q' | 'q') && run >= 5)
                    || (ch == 'y' && run >= 7)
                {
                    let style: String = std::iter::repeat_n(ch, if ch == 'y' { 7 } else { 5 }).collect();
                    return Err(if sdf_ok {
                        PatternError::UpgradeRecognition(pattern.into())
                    } else {
                        PatternError::Length(style)
                    });
                }

                // 2. JDK 17 DateTimeFormatterBuilder.appendPattern field length rules.
                let valid_dtf = match ch {
                    'G' => run <= 4,
                    'y' => run <= 6,
                    'M' | 'L' => run <= 4,
                    'd' => run <= 2,
                    'D' => run <= 3,
                    'g' => run <= 19,
                    'E' => run <= 4,
                    'F' => run == 1,
                    'q' | 'Q' => run <= 4,
                    'a' => run == 1,
                    'H' | 'h' | 'k' | 'K' | 'm' | 's' => run <= 2,
                    'S' => run <= 9,
                    'z' => {
                        *has_zone = true;
                        *has_zone_name = true;
                        run <= 4
                    }
                    'v' => {
                        *has_zone = true;
                        *has_zone_name = true;
                        run == 1 || run == 4
                    }
                    'Z' => {
                        *has_zone = true;
                        run <= 5
                    }
                    'X' | 'x' => {
                        *has_zone = true;
                        run <= 5
                    }
                    'O' => {
                        *has_zone = true;
                        run == 1 || run == 4
                    }
                    'V' => {
                        *has_zone = true;
                        run == 2
                    }
                    _ => false,
                };
                if !valid_dtf {
                    return Err(if sdf_ok {
                        PatternError::UpgradeRecognition(pattern.into())
                    } else {
                        PatternError::Unrecognized(pattern.into())
                    });
                }
                out.push(PatternElem::Field(ch, run));
            } else {
                let mut lit = String::new();
                while *pos < chars.len()
                    && !chars[*pos].is_ascii_alphabetic()
                    && !matches!(chars[*pos], '\'' | '[' | ']' | '{' | '}' | '#')
                {
                    lit.push(chars[*pos]);
                    *pos += 1;
                }
                out.push(PatternElem::Literal(lit));
            }
        }
        // Java DateTimeFormatterBuilder auto-closes any open `[` optional section at end-of-pattern.
        Ok(out)
    }

    let elems = parse_seq(
        &chars,
        &mut pos,
        0,
        false,
        pattern,
        is_parsing,
        sdf_ok,
        &mut has_zone,
        &mut has_zone_name,
    )?;
    Ok(CompiledPattern { elems, has_zone, has_zone_name })
}

/// Returns true if `compiled` contains valid JDK 17 pattern fields (`'g'` Modified Julian Day or
/// `'v'` generic non-location time zone) that are recognized by Java `DateTimeFormatter` but not
/// yet implemented by our datetime parser/formatter, so callers fail closed with `U-datetime-pattern`.
pub fn has_unsupported_dt_field(compiled: &CompiledPattern) -> bool {
    fn walk(elems: &[PatternElem]) -> bool {
        elems.iter().any(|e| match e {
            PatternElem::Field('g' | 'v', _) => true,
            PatternElem::Optional(inner) => walk(inner),
            _ => false,
        })
    }
    walk(&compiled.elems)
}

// ---------------------------------------------------------------------------
// Parsing engine
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct ParseState {
    era_bc: Option<bool>,
    year: Option<i64>,
    // The numeric fields hold the number as it was read, in or out of range, one slot per
    // Java field: `H`, `k`, `K` and `h` are four different fields that only meet when the
    // parsed fields are resolved.
    month: Option<i64>,
    day: Option<i64>,
    doy: Option<i64>,
    hour_of_day: Option<i64>,
    clock_hour_of_day: Option<i64>,
    hour_of_ampm: Option<i64>,
    clock_hour_of_ampm: Option<i64>,
    is_pm: Option<bool>,
    min: Option<i64>,
    sec: Option<i64>,
    micro: Option<u32>,
    zone: Option<SparkZone>,
    /// A year Java would read with more than six digits was seen at some point of the
    /// match. Sticky across optional-section backtracking.
    wide_year: bool,
    /// A numeric field matched a number outside its range. See `set_ranged`.
    out_of_range: bool,
    /// How many optional sections enclose the element being matched.
    optional_depth: u32,
}

fn set_field<T: PartialEq>(slot: &mut Option<T>, val: T) -> bool {
    match slot {
        Some(prev) => *prev == val,
        None => {
            *slot = Some(val);
            true
        }
    }
}

fn parse_uint_range(bytes: &[u8], pos: &mut usize, min_d: usize, max_d: usize) -> Option<i64> {
    let start = *pos;
    let mut val = 0i64;
    let mut count = 0usize;
    while *pos < bytes.len() && count < max_d && bytes[*pos].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add(i64::from(bytes[*pos] - b'0'))?;
        *pos += 1;
        count += 1;
    }
    if count < min_d {
        *pos = start;
        return None;
    }
    Some(val)
}

const SHORT_MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const FULL_MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
];
const SHORT_DAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const FULL_DAYS: [&str; 7] = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
];

fn fixed_numeric_width(elem: &PatternElem) -> Option<usize> {
    match elem {
        PatternElem::Field('y', 2) => Some(2),
        PatternElem::Field('M' | 'L' | 'd' | 'H' | 'k' | 'h' | 'K' | 'm' | 's', 2) => Some(2),
        PatternElem::Field('D', 3) => Some(3),
        // Spark builds `S...S` as a fraction of 1..=n digits: only a single `S` has a fixed
        // width. 'DD' (2..=3 digits) is not a fixed-width follower either.
        PatternElem::Field('S', 1) => Some(1),
        _ => None,
    }
}

/// How many digits a numeric field of `min..=max` digits reads, as Java's
/// `NumberPrinterParser` decides it: all it can get, less what the fixed-width fields right
/// after it reserve, but never fewer than its minimum.
fn numeric_field_width(min: usize, max: usize, sub_fixed: usize, rest: &[u8]) -> usize {
    if sub_fixed == 0 {
        return max;
    }
    let avail = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    avail.min(max + sub_fixed).saturating_sub(sub_fixed).max(min)
}

/// The width bounds of the numeric fields that share Java's `appendValue` rules: a one-letter
/// field reads up to 19 digits, leading zeros included, and a two-letter field exactly two.
/// The day of year differs: `DD` reads two or three digits and `DDD` exactly three.
fn numeric_field_bounds(ch: char, len: usize) -> (usize, usize) {
    match (ch, len) {
        (_, 1) => (1, 19),
        ('D', _) => (len, 3),
        _ => (len, len),
    }
}

/// Stores a parsed number. A second, different number for the same field is a match failure
/// whatever the range. The range itself Java checks only when it resolves the parsed fields,
/// after matching: a number out of range still matches, so an optional section that read it
/// is not retried, and the parse fails as a whole.
fn set_ranged(slot: &mut Option<i64>, out_of_range: &mut bool, in_range: bool, raw: i64) -> bool {
    if !set_field(slot, raw) {
        return false;
    }
    *out_of_range |= !in_range;
    true
}

/// Computes the total fixed digits reserved by contiguous subsequent numeric fields
/// (JDK `DateTimeFormatterBuilder` adjacent value parsing).
fn subsequent_fixed_digits(elems: &[PatternElem]) -> usize {
    let mut sum = 0usize;
    for elem in elems {
        if let Some(w) = fixed_numeric_width(elem) {
            sum += w;
        } else {
            break;
        }
    }
    sum
}

/// Checks whether a byte slice starts with an ASCII string (case-insensitive) without ever slicing
/// across UTF-8 character boundaries.
#[inline]
fn starts_with_ascii_ci(bytes: &[u8], needle: &[u8]) -> bool {
    bytes.len() >= needle.len() && bytes[..needle.len()].eq_ignore_ascii_case(needle)
}

fn parse_offset_strict(
    bytes: &[u8],
    pos: &mut usize,
    allow_z: bool,
    allow_hh_only: bool,
    require_colon: bool,
    allow_seconds: bool,
) -> Option<SparkZone> {
    let rest = &bytes[*pos..];
    if rest.is_empty() {
        return None;
    }
    if allow_z && matches!(rest[0], b'Z' | b'z') {
        *pos += 1;
        return Some(SparkZone::Fixed(0));
    }
    let sign = match rest[0] {
        b'+' => 1i32,
        b'-' => -1i32,
        _ => return None,
    };
    if rest.len() < 3 || !rest[1].is_ascii_digit() || !rest[2].is_ascii_digit() {
        return None;
    }
    let h = i32::from(rest[1] - b'0') * 10 + i32::from(rest[2] - b'0');
    let mut consumed = 3usize;
    let mut m = 0i32;
    let mut sec = 0i32;
    if require_colon {
        if rest.len() < 6 || rest[3] != b':' || !rest[4].is_ascii_digit() || !rest[5].is_ascii_digit() {
            return None;
        }
        m = i32::from(rest[4] - b'0') * 10 + i32::from(rest[5] - b'0');
        consumed = 6;
        if allow_seconds
            && rest.len() >= 9
            && rest[6] == b':'
            && rest[7].is_ascii_digit()
            && rest[8].is_ascii_digit()
        {
            sec = i32::from(rest[7] - b'0') * 10 + i32::from(rest[8] - b'0');
            consumed = 9;
        }
    } else if rest.len() >= 5 && rest[3].is_ascii_digit() && rest[4].is_ascii_digit() {
        m = i32::from(rest[3] - b'0') * 10 + i32::from(rest[4] - b'0');
        consumed = 5;
        if allow_seconds && rest.len() >= 7 && rest[5].is_ascii_digit() && rest[6].is_ascii_digit() {
            sec = i32::from(rest[5] - b'0') * 10 + i32::from(rest[6] - b'0');
            consumed = 7;
        }
    } else if !allow_hh_only {
        return None;
    }
    if h > 18 || m > 59 || sec > 59 || h * 3600 + m * 60 + sec > 18 * 3600 {
        return None;
    }
    *pos += consumed;
    Some(SparkZone::Fixed(sign * (h * 3600 + m * 60 + sec)))
}

/// Exact non-slash zone IDs accepted by JDK 17 `ZoneId.of` (`ZoneId.getAvailableZoneIds()`
/// plus `"UT"` and `"Z"`). Excludes legacy 3-letter `SHORT_IDS` (`EST`, `HST`, `MST`, `PST`,
/// `CST`, etc.) and aliases absent from JDK 17's tzdb (such as `ROC`).
const JDK17_NON_SLASH_ZONE_IDS: &[&str] = &[
    "CET", "CST6CDT", "Cuba", "EET", "EST5EDT", "Egypt", "Eire", "GB", "GB-Eire", "GMT", "GMT0",
    "Greenwich", "Hongkong", "Iceland", "Iran", "Israel", "Jamaica", "Japan", "Kwajalein",
    "Libya", "MET", "MST7MDT", "NZ", "NZ-CHAT", "Navajo", "PRC", "PST8PDT", "Poland", "Portugal",
    "ROK", "Singapore", "Turkey", "UCT", "UT", "UTC", "Universal", "W-SU", "WET", "Z", "Zulu",
];

/// Strict JDK 17 `ZoneId.of` parser for `VV` (case-insensitive per Spark's
/// `DateTimeFormatterBuilder.parseCaseInsensitive()`, while rejecting legacy short IDs like
/// `PST`/`EST` and colonless offsets like `+0800`/`+08`/`UTC+0800`/`UTC+08`).
fn parse_strict_zone_id(zstr: &str) -> Option<SparkZone> {
    if ["Z", "UTC", "GMT", "UT", "GMT0", "Greenwich", "UCT", "Universal", "Zulu"]
        .iter()
        .any(|id| zstr.eq_ignore_ascii_case(id))
    {
        return Some(SparkZone::Fixed(0));
    }
    if zstr.starts_with('+') || zstr.starts_with('-') {
        let b = zstr.as_bytes();
        let mut tmp = 0usize;
        let z = parse_offset_strict(b, &mut tmp, false, false, true, true)?;
        return (tmp == b.len()).then_some(z);
    }
    for prefix in ["UTC", "GMT", "UT"] {
        if zstr.len() > prefix.len()
            && zstr.is_char_boundary(prefix.len())
            && zstr[..prefix.len()].eq_ignore_ascii_case(prefix)
        {
            let rest = &zstr[prefix.len()..];
            if rest.starts_with('+') || rest.starts_with('-') {
                let b = rest.as_bytes();
                let mut tmp = 0usize;
                let z = parse_offset_strict(b, &mut tmp, false, false, true, true)?;
                return (tmp == b.len()).then_some(z);
            }
            return None;
        }
    }
    if zstr.contains('/') {
        if let Ok(tz) = zstr.parse::<chrono_tz::Tz>() {
            return Some(SparkZone::Iana(tz));
        }
        return chrono_tz::TZ_VARIANTS
            .iter()
            .find(|tz| tz.name().eq_ignore_ascii_case(zstr))
            .copied()
            .map(SparkZone::Iana);
    }
    if let Some(&canonical) = JDK17_NON_SLASH_ZONE_IDS
        .iter()
        .find(|&&id| id.eq_ignore_ascii_case(zstr))
    {
        return canonical.parse::<chrono_tz::Tz>().ok().map(SparkZone::Iana);
    }
    None
}

fn parse_zone_token(ch: char, len: usize, bytes: &[u8], pos: &mut usize) -> Option<SparkZone> {
    let start = *pos;
    match ch {
        'X' | 'x' => {
            let allow_z = ch == 'X';
            match len {
                1 => parse_offset_strict(bytes, pos, allow_z, true, false, false),
                2 => parse_offset_strict(bytes, pos, allow_z, false, false, false),
                3 => parse_offset_strict(bytes, pos, allow_z, false, true, false),
                4 => parse_offset_strict(bytes, pos, allow_z, false, false, true),
                5 => parse_offset_strict(bytes, pos, allow_z, false, true, true),
                _ => None,
            }
        }
        'Z' => match len {
            1..=3 => parse_offset_strict(bytes, pos, false, false, false, false),
            4 => {
                if !starts_with_ascii_ci(&bytes[*pos..], b"GMT") {
                    return None;
                }
                *pos += 3;
                if *pos < bytes.len() && matches!(bytes[*pos], b'+' | b'-') {
                    parse_offset_strict(bytes, pos, false, false, true, true).or_else(|| {
                        *pos = start;
                        None
                    })
                } else {
                    Some(SparkZone::Fixed(0))
                }
            }
            5 => parse_offset_strict(bytes, pos, true, false, true, true),
            _ => None,
        },
        'O' => {
            if !starts_with_ascii_ci(&bytes[*pos..], b"GMT") {
                return None;
            }
            *pos += 3;
            if *pos < bytes.len() && matches!(bytes[*pos], b'+' | b'-') {
                let sign_start = *pos;
                let mut end = sign_start + 1;
                while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b':') {
                    end += 1;
                }
                let s = std::str::from_utf8(&bytes[sign_start..end]).ok()?;
                if len == 4 && !s.contains(':') {
                    *pos = start;
                    return None;
                }
                let z = resolve_spark_zone(s).or_else(|| {
                    *pos = start;
                    None
                })?;
                *pos = end;
                Some(z)
            } else {
                Some(SparkZone::Fixed(0))
            }
        }
        'z' | 'V' => {
            while *pos < bytes.len()
                && (bytes[*pos].is_ascii_alphanumeric()
                    || matches!(bytes[*pos], b'+' | b'-' | b':' | b'/' | b'_'))
            {
                *pos += 1;
            }
            if *pos == start {
                return None;
            }
            let zstr = std::str::from_utf8(&bytes[start..*pos]).ok()?;
            // 'z' expects a zone name (letters), not a bare numeric offset like +08:00.
            if ch == 'z' && matches!(zstr.as_bytes()[0], b'+' | b'-') {
                *pos = start;
                return None;
            }
            // 'V' uses strict JDK 17 `ZoneId.of` rules (rejecting `PST`, `UTC+0800`, `+0800`, `+08`, `+8:3`).
            if ch == 'V' {
                let Some(z) = parse_strict_zone_id(zstr) else {
                    *pos = start;
                    return None;
                };
                return Some(z);
            }
            let Some(z) = resolve_spark_zone(zstr) else {
                *pos = start;
                return None;
            };
            Some(z)
        }
        _ => None,
    }
}

/// Decodes a single UTF-8 scalar value starting at `bytes[cur]` in O(1) time without scanning
/// the rest of the slice.
#[inline]
pub(super) fn next_utf8_char(bytes: &[u8], cur: usize) -> Option<(char, usize)> {
    let first = *bytes.get(cur)?;
    if first < 0x80 {
        return Some((first as char, 1));
    }
    let width = if (first & 0xE0) == 0xC0 {
        2
    } else if (first & 0xF0) == 0xE0 {
        3
    } else if (first & 0xF8) == 0xF0 {
        4
    } else {
        return None;
    };
    let slice = bytes.get(cur..cur + width)?;
    let ch = std::str::from_utf8(slice).ok()?.chars().next()?;
    Some((ch, width))
}

#[inline]
fn java_char_to_upper(c: char) -> char {
    if (c as u32) > 0xFFFF {
        return c;
    }
    match c {
        // Exhaustively verified against JDK 17 `Character.toUpperCase(char)` across all 63,488
        // BMP scalar values (Unicode 13.0 Simple_Uppercase_Mapping overrides vs Rust 1.101).
        '\u{1F80}'..='\u{1F87}' | '\u{1F90}'..='\u{1F97}' | '\u{1FA0}'..='\u{1FA7}' => {
            char::from_u32(c as u32 + 8).unwrap_or(c)
        }
        '\u{1FB3}' => '\u{1FBC}',
        '\u{1FC3}' => '\u{1FCC}',
        '\u{1FF3}' => '\u{1FFC}',
        '\u{019B}' | '\u{0264}' | '\u{0277}' | '\u{027C}' | '\u{1C8A}' | '\u{2C5F}'
        | '\u{A7C1}' | '\u{A7CD}' | '\u{A7CF}' | '\u{A7D1}' | '\u{A7D3}' | '\u{A7D5}'
        | '\u{A7D7}' | '\u{A7D9}' | '\u{A7DB}' | '\u{AB4B}' | '\u{AB4C}' => c,
        _ => {
            let mut it = c.to_uppercase();
            match (it.next(), it.next()) {
                (Some(u), None) => u,
                _ => c,
            }
        }
    }
}

#[inline]
fn java_char_to_lower(c: char) -> char {
    if (c as u32) > 0xFFFF {
        return c;
    }
    match c {
        // Exhaustively verified against JDK 17 `Character.toLowerCase(char)` across all 63,488
        // BMP scalar values (Unicode 13.0 Simple_Lowercase_Mapping overrides vs Rust 1.101).
        '\u{0130}' => 'i',
        '\u{1C89}' | '\u{2C2F}' | '\u{A7C0}' | '\u{A7CB}' | '\u{A7CC}' | '\u{A7CE}'
        | '\u{A7D0}' | '\u{A7D2}' | '\u{A7D4}' | '\u{A7D6}' | '\u{A7D8}' | '\u{A7DA}'
        | '\u{A7DC}' | '\u{A7DD}' | '\u{A7E2}' | '\u{AB6C}' | '\u{AB6D}' => c,
        _ => {
            let mut it = c.to_lowercase();
            match (it.next(), it.next()) {
                (Some(l), None) => l,
                _ => c,
            }
        }
    }
}

/// Exact JDK 17 `DateTimeParseContext.charEqualsIgnoreCase` (1-to-1 BMP `Character.toUpperCase` /
/// `Character.toLowerCase`, matching `'K'` == `'K'` while rejecting multi-char ligature collisions
/// such as U+FB05 `'ﬅ'` vs U+FB06 `'ﬆ'`).
#[inline]
pub(super) fn char_eq_java_ci(a: char, b: char) -> bool {
    a == b
        || java_char_to_upper(a) == java_char_to_upper(b)
        || java_char_to_lower(a) == java_char_to_lower(b)
}

/// Java reads a year this engine cannot hold and goes on at `after`. When the rest of the
/// section matches from there, or meets another such year, Java may produce a result this
/// parser cannot represent, and the parse is marked to be refused; when it does not, Java
/// fails at the same place and nothing is lost.
fn note_wide_year(rest: &[PatternElem], bytes: &[u8], after: usize, st: &mut ParseState) {
    // Outside every optional section nothing read so far can be taken back: with a number
    // already out of range, Java fails when it resolves the fields, whatever the year is.
    if st.out_of_range && st.optional_depth == 0 {
        return;
    }
    let mut pos = after;
    let mut probe = st.clone();
    if match_elems(rest, bytes, &mut pos, &mut probe) || probe.wide_year {
        st.wide_year = true;
    }
}

fn match_elems(elems: &[PatternElem], bytes: &[u8], pos: &mut usize, st: &mut ParseState) -> bool {
    for (idx, elem) in elems.iter().enumerate() {
        match elem {
            PatternElem::Literal(lit) => {
                // Spark DateTimeFormatterBuilder enables `parseCaseInsensitive()`.
                // Take the ASCII fast path ONLY when both literal AND input prefix are ASCII, so
                // cross-script matches like `'K'` vs U+212A `'K'` run through `char_eq_java_ci`.
                let lb = lit.as_bytes();
                if lit.is_ascii()
                    && bytes.len().saturating_sub(*pos) >= lb.len()
                    && bytes[*pos..*pos + lb.len()].is_ascii()
                {
                    if !bytes[*pos..*pos + lb.len()].eq_ignore_ascii_case(lb) {
                        return false;
                    }
                    *pos += lb.len();
                } else {
                    let mut cur = *pos;
                    for lc in lit.chars() {
                        let Some((ic, width)) = next_utf8_char(bytes, cur) else {
                            return false;
                        };
                        if !char_eq_java_ci(ic, lc) {
                            return false;
                        }
                        cur += width;
                    }
                    *pos = cur;
                }
            }
            PatternElem::Optional(inner) => {
                let saved_pos = *pos;
                let saved_st = st.clone();
                st.optional_depth += 1;
                if match_elems(inner, bytes, pos, st) {
                    st.optional_depth -= 1;
                } else {
                    let wide_year = st.wide_year;
                    *pos = saved_pos;
                    *st = saved_st;
                    st.wide_year = wide_year;
                }
            }
            PatternElem::Field(ch, len) => match ch {
                'G' => {
                    let rest = &bytes[*pos..];
                    let matched = if starts_with_ascii_ci(rest, b"Anno Domini") {
                        *pos += 11;
                        Some(false)
                    } else if starts_with_ascii_ci(rest, b"Before Christ") {
                        *pos += 13;
                        Some(true)
                    } else if starts_with_ascii_ci(rest, b"AD") {
                        *pos += 2;
                        Some(false)
                    } else if starts_with_ascii_ci(rest, b"BC") {
                        *pos += 2;
                        Some(true)
                    } else {
                        None
                    };
                    let Some(bc) = matched else { return false };
                    if !set_field(&mut st.era_bc, bc) {
                        return false;
                    }
                }
                'y' => {
                    if *len == 2 {
                        let Some(v) = parse_uint_range(bytes, pos, 2, 2) else { return false };
                        if !set_field(&mut st.year, 2000 + v) {
                            return false;
                        }
                    } else {
                        let mut sign = 1i64;
                        let mut explicit_plus = false;
                        let mut explicit_minus = false;
                        if *pos < bytes.len() && bytes[*pos] == b'-' {
                            sign = -1;
                            explicit_minus = true;
                            *pos += 1;
                        } else if *pos < bytes.len() && bytes[*pos] == b'+' {
                            explicit_plus = true;
                            *pos += 1;
                        }
                        let digit_start = *pos;
                        let sub_fixed = subsequent_fixed_digits(&elems[idx + 1..]);
                        let min_d = *len;
                        // Java reads up to 19 year digits where the sign style allows them
                        // (see below); this engine stops at six.
                        let java_wide =
                            if *len < 4 { !explicit_plus } else { explicit_plus || explicit_minus };
                        let max_d = if sub_fixed > 0 {
                            let avail = bytes[*pos..]
                                .iter()
                                .take_while(|b| b.is_ascii_digit())
                                .count();
                            let take = avail.saturating_sub(sub_fixed);
                            if take > 6 {
                                if java_wide {
                                    note_wide_year(&elems[idx + 1..], bytes, digit_start + take, st);
                                }
                                return false;
                            }
                            if take < min_d {
                                return false;
                            }
                            take
                        } else {
                            6
                        };
                        let Some(v) = parse_uint_range(bytes, pos, min_d, max_d) else {
                            return false;
                        };
                        let digits_taken = *pos - digit_start;
                        // Java's greedy year would also take the next digits, 19 at most.
                        if sub_fixed == 0 && bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                            if java_wide {
                                let run = bytes[digit_start..]
                                    .iter()
                                    .take_while(|b| b.is_ascii_digit())
                                    .count();
                                note_wide_year(&elems[idx + 1..], bytes, digit_start + run.min(19), st);
                            }
                            return false;
                        }
                        // JDK DateTimeFormatter rejects negative zero (`-0000`).
                        if explicit_minus && v == 0 {
                            return false;
                        }
                        // JDK SignStyle:
                        // - len < 4 (`y`, `yyy`): SignStyle.NORMAL rejects leading '+'.
                        // - len >= 4 (`yyyy`, ...): SignStyle.EXCEEDS_PAD requires '+' iff digits_taken > len.
                        if *len < 4 {
                            if explicit_plus {
                                return false;
                            }
                        } else {
                            if explicit_plus && digits_taken <= *len {
                                return false;
                            }
                            if !explicit_plus && !explicit_minus && digits_taken > *len {
                                return false;
                            }
                        }
                        if !set_field(&mut st.year, sign * v) {
                            return false;
                        }
                    }
                }
                'M' | 'L' if *len > 2 => {
                    let rest = &bytes[*pos..];
                    let table = if *len == 3 { &SHORT_MONTHS } else { &FULL_MONTHS };
                    let Some(m_idx) =
                        table.iter().position(|name| starts_with_ascii_ci(rest, name.as_bytes()))
                    else {
                        return false;
                    };
                    *pos += table[m_idx].len();
                    if !set_field(&mut st.month, (m_idx + 1) as i64) {
                        return false;
                    }
                }
                'M' | 'L' | 'd' | 'D' | 'H' | 'k' | 'h' | 'K' | 'm' | 's' => {
                    let sub_fixed = subsequent_fixed_digits(&elems[idx + 1..]);
                    let (min_d, max_d) = numeric_field_bounds(*ch, *len);
                    let take = numeric_field_width(min_d, max_d, sub_fixed, &bytes[*pos..]);
                    let Some(v) = parse_uint_range(bytes, pos, min_d, take) else { return false };
                    let (slot, range) = match ch {
                        'M' | 'L' => (&mut st.month, 1..=12),
                        'd' => (&mut st.day, 1..=31),
                        'D' => (&mut st.doy, 1..=366),
                        'H' => (&mut st.hour_of_day, 0..=23),
                        'k' => (&mut st.clock_hour_of_day, 1..=24),
                        'h' => (&mut st.clock_hour_of_ampm, 1..=12),
                        'K' => (&mut st.hour_of_ampm, 0..=11),
                        'm' => (&mut st.min, 0..=59),
                        's' => (&mut st.sec, 0..=59),
                        _ => unreachable!(),
                    };
                    if !set_ranged(slot, &mut st.out_of_range, range.contains(&v), v) {
                        return false;
                    }
                }
                'a' => {
                    let rest = &bytes[*pos..];
                    let pm = if starts_with_ascii_ci(rest, b"AM") {
                        *pos += 2;
                        false
                    } else if starts_with_ascii_ci(rest, b"PM") {
                        *pos += 2;
                        true
                    } else {
                        return false;
                    };
                    if !set_field(&mut st.is_pm, pm) {
                        return false;
                    }
                }
                'S' => {
                    // Spark Iso8601TimestampFormatter enables variable-length fractional seconds
                    // 1..=len (greedy, left-aligned to microseconds).
                    let start = *pos;
                    let mut count = 0usize;
                    let mut micros = 0u32;
                    while *pos < bytes.len() && count < *len && bytes[*pos].is_ascii_digit() {
                        if count < 6 {
                            micros = micros * 10 + u32::from(bytes[*pos] - b'0');
                        }
                        *pos += 1;
                        count += 1;
                    }
                    if count == 0 {
                        *pos = start;
                        return false;
                    }
                    let mut pad = count.min(6);
                    while pad < 6 {
                        micros *= 10;
                        pad += 1;
                    }
                    if !set_field(&mut st.micro, micros) {
                        return false;
                    }
                }
                'z' | 'Z' | 'X' | 'x' | 'O' | 'V' => {
                    let Some(z) = parse_zone_token(*ch, *len, bytes, pos) else {
                        return false;
                    };
                    if !set_field(&mut st.zone, z) {
                        return false;
                    }
                }
                _ => return false,
            },
        }
    }
    true
}

#[derive(Debug)]
pub(super) enum ParseDtErr {
    CannotParse(String),
    ArithmeticOverflow,
    /// Only produced when the caller asks for the time zone horizon check.
    ZoneHorizon,
    /// Only produced when the caller asks for the wide year check: Java reads a year of
    /// more than six digits here, which this engine cannot represent.
    YearTooWide,
}

pub(super) fn parse_with_compiled(
    input: &str,
    compiled: &CompiledPattern,
    session_zone: SparkZone,
) -> Result<(i64, i32), ParseDtErr> {
    let (year, month, day, hour, min, sec, micro, parsed_zone) =
        parse_local_fields(input, compiled, false)?;
    let utc_micros = parsed_zone
        .unwrap_or(session_zone)
        .local_to_utc_micros(year, month, day, hour, min, sec, micro)
        .ok_or(ParseDtErr::ArithmeticOverflow)?;
    let epoch_days = i32::try_from(days_from_civil(year, month, day))
        .map_err(|_| ParseDtErr::ArithmeticOverflow)?;
    Ok((utc_micros, epoch_days))
}

/// Like [`parse_with_compiled`], additionally reporting whether the input carried a zone and
/// refusing a year wider than six digits with `ParseDtErr::YearTooWide`. With `check_horizon`, a local time for which the effective zone has no transition rules
/// is `ParseDtErr::ZoneHorizon` instead of a guessed offset.
pub(super) fn parse_with_compiled_zoned(
    input: &str,
    compiled: &CompiledPattern,
    session_zone: SparkZone,
    check_horizon: bool,
) -> Result<(i64, i32, bool), ParseDtErr> {
    let (year, month, day, hour, min, sec, micro, parsed_zone) =
        parse_local_fields(input, compiled, true)?;
    let zone = parsed_zone.unwrap_or(session_zone);
    if check_horizon
        && zone.local_to_utc_micros_checked(year, month, day, hour, min, sec, micro)
            == Err(ZoneConvError::UnsupportedIanaRange)
    {
        return Err(ParseDtErr::ZoneHorizon);
    }
    let utc_micros = zone
        .local_to_utc_micros(year, month, day, hour, min, sec, micro)
        .ok_or(ParseDtErr::ArithmeticOverflow)?;
    let epoch_days = i32::try_from(days_from_civil(year, month, day))
        .map_err(|_| ParseDtErr::ArithmeticOverflow)?;
    Ok((utc_micros, epoch_days, parsed_zone.is_some()))
}

/// `DateFormatter.parse`: the local date alone, as epoch days. No instant is computed, so a
/// date whose midnight does not fit in microseconds still parses.
pub(super) fn parse_date_with_compiled(
    input: &str,
    compiled: &CompiledPattern,
) -> Result<i32, ParseDtErr> {
    let (year, month, day, ..) = parse_local_fields(input, compiled, true)?;
    i32::try_from(days_from_civil(year, month, day)).map_err(|_| ParseDtErr::ArithmeticOverflow)
}

type LocalFields = (i64, u32, u32, u32, u32, u32, u32, Option<SparkZone>);

fn parse_local_fields(
    input: &str,
    compiled: &CompiledPattern,
    check_wide_year: bool,
) -> Result<LocalFields, ParseDtErr> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut st = ParseState::default();
    let matched = match_elems(&compiled.elems, bytes, &mut pos, &mut st);
    if check_wide_year && st.wide_year {
        return Err(ParseDtErr::YearTooWide);
    }
    if !matched || pos != bytes.len() || st.out_of_range {
        return Err(ParseDtErr::CannotParse(format!(
            "Text '{input}' could not be parsed at index {pos}"
        )));
    }
    // Every number is in range from here on.
    let narrow = |v: Option<i64>| v.map(|v| v as u32);
    let (in_month, in_day, in_doy) = (narrow(st.month), narrow(st.day), narrow(st.doy));
    let (in_min, in_sec) = (narrow(st.min), narrow(st.sec));
    let mut year = st.year.unwrap_or(1970);
    if st.era_bc == Some(true) {
        year = 1 - year;
    }
    let (month, day) = if let Some(doy) = in_doy {
        let max_doy = if is_leap_civil(year) { 366 } else { 365 };
        if doy > max_doy {
            return Err(ParseDtErr::CannotParse(format!(
                "Invalid date 'DayOfYear {doy}' as '{year}' is not a leap year"
            )));
        }
        let jan1 = days_from_civil(year, 1, 1);
        let (_, cm, cd) = civil_from_days(jan1 + i64::from(doy) - 1);
        if let Some(m) = in_month
            && m != cm
        {
            return Err(ParseDtErr::CannotParse(format!(
                "Conflict found: Field MonthOfYear {m} differs from {cm}"
            )));
        }
        if let Some(d) = in_day
            && d != cd
        {
            return Err(ParseDtErr::CannotParse(format!(
                "Conflict found: Field DayOfMonth {d} differs from {cd}"
            )));
        }
        (cm, cd)
    } else {
        let m = in_month.unwrap_or(1);
        let d = in_day.unwrap_or(1);
        let max_d = days_in_month_civil(year, m);
        if d > max_d {
            return Err(ParseDtErr::CannotParse(format!(
                "Invalid date '{m}-{d}' for year '{year}'"
            )));
        }
        (m, d)
    };
    // `k` and `h` resolve to the hour fields (24 and 12 become 0), where a different number
    // from `H` or `K` is a conflict.
    let merge = |a: Option<u32>, b: Option<u32>| match (a, b) {
        (Some(a), Some(b)) if a != b => Err(ParseDtErr::CannotParse("Conflict in hour fields".into())),
        _ => Ok(a.or(b)),
    };
    let hour24 = merge(narrow(st.hour_of_day), narrow(st.clock_hour_of_day.map(|v| v % 24)))?;
    let hour12 = merge(narrow(st.hour_of_ampm), narrow(st.clock_hour_of_ampm.map(|v| v % 12)))?;
    let hour = match (hour24, hour12, st.is_pm) {
        (Some(h24), Some(h12), pm) => {
            // Without AM/PM Java only checks the hour of the half-day against the time.
            let consistent = match pm {
                Some(pm) => h24 == h12 + if pm { 12 } else { 0 },
                None => h24 % 12 == h12,
            };
            if !consistent {
                return Err(ParseDtErr::CannotParse("Conflict in hour fields".into()));
            }
            h24
        }
        (Some(h24), None, Some(pm)) => {
            if (h24 >= 12) != pm {
                return Err(ParseDtErr::CannotParse("Conflict in AM/PM and hour".into()));
            }
            h24
        }
        (Some(h24), None, None) => h24,
        (None, Some(h12), Some(true)) => h12 + 12,
        (None, Some(h12), _) => h12,
        (None, None, Some(true)) => 12,
        (None, None, _) => 0,
    };
    let min = in_min.unwrap_or(0);
    let sec = in_sec.unwrap_or(0);
    let micro = st.micro.unwrap_or(0);
    Ok((year, month, day, hour, min, sec, micro, st.zone))
}

// ---------------------------------------------------------------------------
// Formatting engine
// ---------------------------------------------------------------------------

pub(super) fn pattern_has_era(elems: &[PatternElem]) -> bool {
    elems.iter().any(|e| match e {
        PatternElem::Field('G', _) => true,
        PatternElem::Optional(inner) => pattern_has_era(inner),
        _ => false,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_elems(
    elems: &[PatternElem],
    has_era: bool,
    y: i64,
    m: u32,
    d: u32,
    h: u32,
    min: u32,
    s: u32,
    micro: u32,
    out: &mut String,
) {
    format_elems_with_zone(elems, has_era, y, m, d, h, min, s, micro, None, out);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_elems_with_zone(
    elems: &[PatternElem],
    has_era: bool,
    y: i64,
    m: u32,
    d: u32,
    h: u32,
    min: u32,
    s: u32,
    micro: u32,
    offset_secs: Option<i32>,
    out: &mut String,
) {
    use std::fmt::Write;
    for elem in elems {
        match elem {
            PatternElem::Literal(lit) => out.push_str(lit),
            PatternElem::Optional(inner) => format_elems_with_zone(
                inner,
                has_era,
                y,
                m,
                d,
                h,
                min,
                s,
                micro,
                offset_secs,
                out,
            ),
            PatternElem::Field(ch, len) => match ch {
                'G' => {
                    let s = if y > 0 {
                        if *len == 4 { "Anno Domini" } else { "AD" }
                    } else if *len == 4 {
                        "Before Christ"
                    } else {
                        "BC"
                    };
                    out.push_str(s);
                }
                'y' => {
                    // Spark converts `y` -> `u` (proleptic year) when `G` is absent, and keeps
                    // year-of-era (`y > 0 ? y : 1 - y`) when `G` is present.
                    let display_y = if has_era {
                        if y > 0 { y } else { 1 - y }
                    } else {
                        y
                    };
                    if *len == 2 {
                        // Java's reduced printer prints `abs(year) % 100`.
                        let _ = write!(out, "{:02}", display_y.unsigned_abs() % 100);
                    } else if *len == 1 {
                        let _ = write!(out, "{display_y}");
                    } else {
                        let abs_y = display_y.unsigned_abs();
                        let digits = abs_y.to_string();
                        if display_y < 0 {
                            out.push('-');
                        } else if *len >= 4 && digits.len() > *len {
                            // JDK SignStyle.EXCEEDS_PAD applies for pattern width >= 4 (both y and u).
                            out.push('+');
                        }
                        let _ = write!(out, "{abs_y:0width$}", width = *len);
                    }
                }
                'M' | 'L' => match len {
                    1 => {
                        let _ = write!(out, "{m}");
                    }
                    2 => {
                        let _ = write!(out, "{m:02}");
                    }
                    3 => out.push_str(SHORT_MONTHS[(m - 1) as usize]),
                    4 => out.push_str(FULL_MONTHS[(m - 1) as usize]),
                    _ => {}
                },
                'd' => {
                    if *len == 1 {
                        let _ = write!(out, "{d}");
                    } else {
                        let _ = write!(out, "{d:02}");
                    }
                }
                'D' => {
                    let doy = days_from_civil(y, m, d) - days_from_civil(y, 1, 1) + 1;
                    let _ = write!(out, "{doy:0width$}", width = *len);
                }
                'E' => {
                    let dow = (days_from_civil(y, m, d) + 3).rem_euclid(7) as usize;
                    out.push_str(if *len == 4 { FULL_DAYS[dow] } else { SHORT_DAYS[dow] });
                }
                'F' => {
                    // JDK ChronoField.ALIGNED_DAY_OF_WEEK_IN_MONTH: ((dayOfMonth - 1) % 7) + 1.
                    let _ = write!(out, "{}", ((d - 1) % 7) + 1);
                }
                'q' | 'Q' => {
                    let q = (m - 1) / 3 + 1;
                    match len {
                        1 => {
                            let _ = write!(out, "{q}");
                        }
                        2 => {
                            let _ = write!(out, "{q:02}");
                        }
                        3 => {
                            let _ = write!(out, "Q{q}");
                        }
                        4 => {
                            let ord = ["1st", "2nd", "3rd", "4th"][(q - 1) as usize];
                            let _ = write!(out, "{ord} quarter");
                        }
                        _ => {}
                    }
                }
                'H' => {
                    if *len == 1 {
                        let _ = write!(out, "{h}");
                    } else {
                        let _ = write!(out, "{h:02}");
                    }
                }
                'k' => {
                    let k = if h == 0 { 24 } else { h };
                    if *len == 1 {
                        let _ = write!(out, "{k}");
                    } else {
                        let _ = write!(out, "{k:02}");
                    }
                }
                'h' => {
                    let h12 = if h % 12 == 0 { 12 } else { h % 12 };
                    if *len == 1 {
                        let _ = write!(out, "{h12}");
                    } else {
                        let _ = write!(out, "{h12:02}");
                    }
                }
                'K' => {
                    let k12 = h % 12;
                    if *len == 1 {
                        let _ = write!(out, "{k12}");
                    } else {
                        let _ = write!(out, "{k12:02}");
                    }
                }
                'a' => out.push_str(if h < 12 { "AM" } else { "PM" }),
                'm' => {
                    if *len == 1 {
                        let _ = write!(out, "{min}");
                    } else {
                        let _ = write!(out, "{min:02}");
                    }
                }
                's' => {
                    if *len == 1 {
                        let _ = write!(out, "{s}");
                    } else {
                        let _ = write!(out, "{s:02}");
                    }
                }
                'S' => {
                    let full = format!("{micro:06}000");
                    out.push_str(&full[..(*len).min(9)]);
                }
                'X' | 'x' => {
                    if let Some(off) = offset_secs {
                        if *ch == 'X' && off == 0 {
                            out.push('Z');
                        } else {
                            let sign = if off < 0 { '-' } else { '+' };
                            let abs = off.unsigned_abs();
                            let oh = abs / 3600;
                            let om = (abs / 60) % 60;
                            let os = abs % 60;
                            match *len {
                                1 => {
                                    if om == 0 {
                                        let _ = write!(out, "{sign}{oh:02}");
                                    } else {
                                        let _ = write!(out, "{sign}{oh:02}{om:02}");
                                    }
                                }
                                2 => {
                                    let _ = write!(out, "{sign}{oh:02}{om:02}");
                                }
                                3 => {
                                    let _ = write!(out, "{sign}{oh:02}:{om:02}");
                                }
                                4 => {
                                    if os == 0 {
                                        let _ = write!(out, "{sign}{oh:02}{om:02}");
                                    } else {
                                        let _ = write!(out, "{sign}{oh:02}{om:02}{os:02}");
                                    }
                                }
                                _ => {
                                    if os == 0 {
                                        let _ = write!(out, "{sign}{oh:02}:{om:02}");
                                    } else {
                                        let _ = write!(out, "{sign}{oh:02}:{om:02}:{os:02}");
                                    }
                                }
                            }
                        }
                    }
                }
                'Z' => {
                    if let Some(off) = offset_secs {
                        let sign = if off < 0 { '-' } else { '+' };
                        let abs = off.unsigned_abs();
                        let oh = abs / 3600;
                        let om = (abs / 60) % 60;
                        let os = abs % 60;
                        match *len {
                            1..=3 => {
                                let _ = write!(out, "{sign}{oh:02}{om:02}");
                            }
                            4 => {
                                if off == 0 {
                                    out.push_str("GMT");
                                } else if os == 0 {
                                    let _ = write!(out, "GMT{sign}{oh:02}:{om:02}");
                                } else {
                                    let _ = write!(out, "GMT{sign}{oh:02}:{om:02}:{os:02}");
                                }
                            }
                            _ => {
                                if off == 0 {
                                    out.push('Z');
                                } else if os == 0 {
                                    let _ = write!(out, "{sign}{oh:02}:{om:02}");
                                } else {
                                    let _ = write!(out, "{sign}{oh:02}:{om:02}:{os:02}");
                                }
                            }
                        }
                    }
                }
                'O' => {
                    if let Some(off) = offset_secs {
                        if off == 0 {
                            out.push_str("GMT");
                        } else {
                            let sign = if off < 0 { '-' } else { '+' };
                            let abs = off.unsigned_abs();
                            let oh = abs / 3600;
                            let om = (abs / 60) % 60;
                            let os = abs % 60;
                            if *len == 1 {
                                if os != 0 {
                                    let _ = write!(out, "GMT{sign}{oh}:{om:02}:{os:02}");
                                } else if om != 0 {
                                    let _ = write!(out, "GMT{sign}{oh}:{om:02}");
                                } else {
                                    let _ = write!(out, "GMT{sign}{oh}");
                                }
                            } else if os != 0 {
                                let _ = write!(out, "GMT{sign}{oh:02}:{om:02}:{os:02}");
                            } else {
                                let _ = write!(out, "GMT{sign}{oh:02}:{om:02}");
                            }
                        }
                    }
                }
                _ => {}
            },
        }
    }
}

// ---------------------------------------------------------------------------
// 1. spark.parse_dt_pattern@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParseDtReturnKind {
    Timestamp,
    Date,
    UnixSeconds,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParseDtPatternPayload {
    #[serde(rename = "p", alias = "pattern")]
    pub pattern: String,
    #[serde(rename = "a", alias = "ansi")]
    pub ansi: bool,
    #[serde(rename = "t", alias = "is_try")]
    pub is_try: bool,
    #[serde(rename = "z", alias = "tz")]
    pub tz: String,
    #[serde(rename = "k", alias = "return_kind")]
    pub return_kind: ParseDtReturnKind,
    #[serde(rename = "s", alias = "suggestion_func")]
    pub suggestion_func: String,
}

impl ParseDtPatternPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize parse_dt_pattern payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid parse_dt_pattern payload: {e}"))
    }
}

struct SparkParseDtPatternUdf;

impl ScalarUdf for SparkParseDtPatternUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "parse_dt_pattern", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("parse_dt_pattern expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8] {
            return Err(UdfFatalError::InvalidPayload("parse_dt_pattern expects (Utf8)".into()).into());
        }
        let cfg = ParseDtPatternPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let compiled = compile_dt_pattern(&cfg.pattern, true)
            .map_err(|_| UdfError::Fatal(UdfFatalError::InvalidPayload("invalid pattern".into())))?;
        if has_unsupported_dt_field(&compiled) {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "unsupported datetime pattern field".into(),
            )));
        }
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
        })?;
        let return_type = match cfg.return_kind {
            ParseDtReturnKind::Timestamp => DataType::TimestampMicros,
            ParseDtReturnKind::Date => DataType::Date32,
            ParseDtReturnKind::UnixSeconds => DataType::Int64,
        };
        Ok((
            UdfFacts {
                return_type,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkParseDtPatternBound {
                compiled,
                ansi: cfg.ansi,
                is_try: cfg.is_try,
                zone,
                return_kind: cfg.return_kind,
                suggestion_func: cfg.suggestion_func,
            }),
        ))
    }
}

struct SparkParseDtPatternBound {
    compiled: CompiledPattern,
    ansi: bool,
    is_try: bool,
    zone: SparkZone,
    return_kind: ParseDtReturnKind,
    suggestion_func: String,
}
impl BoundUdf for SparkParseDtPatternBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkParseDtPatternState {
            compiled: self.compiled.clone(),
            ansi: self.ansi,
            is_try: self.is_try,
            zone: self.zone,
            return_kind: self.return_kind,
            suggestion_func: self.suggestion_func.clone(),
        }))
    }
}
struct SparkParseDtPatternState {
    compiled: CompiledPattern,
    ansi: bool,
    is_try: bool,
    zone: SparkZone,
    return_kind: ParseDtReturnKind,
    suggestion_func: String,
}

fn cannot_parse_ts_error(msg: String, func: &str) -> UdfValueError {
    let spark = SparkErrorSite::new("CANNOT_PARSE_TIMESTAMP", SparkExceptionKind::DateTime)
        .error(vec![msg, func.to_string()]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "CANNOT_PARSE_TIMESTAMP".into(),
            sqlstate: Some("22007".into()),
            exception_kind: Some(SparkExceptionKind::DateTime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

pub(super) fn plain_arith_overflow_error() -> UdfValueError {
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: "long overflow".into(),
        detail: UserErrorDetail {
            error_class: String::new(),
            sqlstate: None,
            exception_kind: Some(SparkExceptionKind::PlainArithmetic.wire_name().into()),
            parameters: Vec::new(),
        },
    }
}

impl UdfState for SparkParseDtPatternState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("parse_dt_pattern expected Utf8".into()).into());
        };
        let mut nulls: Option<MutableBitmap> = None;
        match self.return_kind {
            ParseDtReturnKind::Date => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                for i in 0..n {
                    if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let s = views[i].as_str(buffers);
                    match parse_with_compiled(s, &self.compiled, self.zone) {
                        Ok((_, days)) => out.push(days),
                        Err(ParseDtErr::ArithmeticOverflow) if !self.is_try => {
                            return Err(plain_arith_overflow_error().into());
                        }
                        Err(ParseDtErr::CannotParse(msg)) if self.ansi => {
                            return Err(cannot_parse_ts_error(msg, &self.suggestion_func).into());
                        }
                        Err(_) => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Date32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            ParseDtReturnKind::Timestamp | ParseDtReturnKind::UnixSeconds => {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                for i in 0..n {
                    if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let s = views[i].as_str(buffers);
                    match parse_with_compiled(s, &self.compiled, self.zone) {
                        Ok((us, _)) => {
                            let v = if self.return_kind == ParseDtReturnKind::UnixSeconds {
                                // Spark DateTimeUtils.microsToSeconds truncates toward zero (Java `/`).
                                us / 1_000_000
                            } else {
                                us
                            };
                            out.push(v);
                        }
                        Err(ParseDtErr::ArithmeticOverflow) if !self.is_try => {
                            return Err(plain_arith_overflow_error().into());
                        }
                        Err(ParseDtErr::CannotParse(msg)) if self.ansi => {
                            return Err(cannot_parse_ts_error(msg, &self.suggestion_func).into());
                        }
                        Err(_) => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                    }
                }
                if self.return_kind == ParseDtReturnKind::UnixSeconds {
                    Ok(Vector::Flat(FlatVector::Int64 {
                        values: out.freeze(),
                        nulls: nulls.map(MutableBitmap::freeze),
                    }))
                } else {
                    Ok(Vector::Flat(FlatVector::TimestampMicros {
                        values: out.freeze(),
                        nulls: nulls.map(MutableBitmap::freeze),
                    }))
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. spark.date_format@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DateFormatPayload {
    pub pattern: String,
    pub tz: String,
    pub ntz: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub err: Option<PatternError>,
}

impl DateFormatPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize date_format payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid date_format payload: {e}"))
    }
}

struct SparkDateFormatUdf;

impl ScalarUdf for SparkDateFormatUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "date_format", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("date_format expects 1 arg".into()).into());
        };
        if !matches!(arg, DataType::TimestampMicros | DataType::Date32) {
            return Err(UdfValueError::InvalidArgument(format!(
                "date_format expects TimestampMicros or Date32, got {arg}"
            ))
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload("date_format expects 1 arg".into()).into());
        };
        if !matches!(arg, DataType::TimestampMicros | DataType::Date32) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "date_format expects TimestampMicros or Date32, got {arg}"
            ))
            .into());
        }
        let cfg = DateFormatPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let compiled = if let Some(err) = cfg.err {
            Err(err)
        } else {
            let c = compile_dt_pattern(&cfg.pattern, false);
            if c.as_ref().is_ok_and(|pat| pat.has_zone || has_unsupported_dt_field(pat)) {
                return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                    "date_format does not support timezone or unsupported pattern specifiers".into(),
                )));
            }
            c
        };
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
        })?;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: if compiled.is_ok() { Fallibility::Infallible } else { Fallibility::Fallible },
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkDateFormatBound { compiled, zone, ntz: cfg.ntz }),
        ))
    }
}

pub(super) fn pattern_error_to_udf(err: &PatternError) -> UdfValueError {
    if matches!(err, PatternError::UnsupportedLength) {
        return UdfValueError::Structured {
            code: ErrorCode::UserError,
            message: "UNIMPLEMENTED [U-datetime-pattern]: datetime pattern length exceeds 4096 bytes".into(),
            detail: UserErrorDetail {
                error_class: "U-datetime-pattern".into(),
                sqlstate: None,
                exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
                parameters: Vec::new(),
            },
        };
    }
    let (cond, kind, sqlstate, params) = match err {
        PatternError::UnsupportedLength => unreachable!(),
        PatternError::UpgradeRecognition(pat) => (
            "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
            SparkExceptionKind::SparkUpgrade,
            "42K0B",
            vec![format!("'{pat}'"), LEGACY_POLICY_CONF.into(), DOCROOT.into()],
        ),
        PatternError::WeekBased(c) => (
            "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN",
            SparkExceptionKind::SparkIllegalArgument,
            "42K0B",
            vec![c.to_string()],
        ),
        PatternError::Length(style) => (
            "INVALID_DATETIME_PATTERN.LENGTH",
            SparkExceptionKind::SparkIllegalArgument,
            "22007",
            vec![style.clone()],
        ),
        PatternError::IllegalChar(c, pat) => (
            "INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER",
            SparkExceptionKind::SparkIllegalArgument,
            "22007",
            vec![c.to_string(), pat.clone()],
        ),
        PatternError::Unrecognized(pat) => (
            "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
            SparkExceptionKind::Runtime,
            "22007",
            vec![format!("'{pat}'"), DOCROOT.into()],
        ),
    };
    let spark = SparkErrorSite::new(cond, kind).error(params);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: cond.into(),
            sqlstate: Some(sqlstate.into()),
            exception_kind: Some(kind.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

struct SparkDateFormatBound {
    compiled: Result<CompiledPattern, PatternError>,
    zone: SparkZone,
    ntz: bool,
}
impl BoundUdf for SparkDateFormatBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkDateFormatState {
            compiled: self.compiled.clone(),
            zone: self.zone,
            ntz: self.ntz,
        }))
    }
}
struct SparkDateFormatState {
    compiled: Result<CompiledPattern, PatternError>,
    zone: SparkZone,
    ntz: bool,
}
impl UdfState for SparkDateFormatState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let compiled = match &self.compiled {
            Ok(c) => c,
            Err(e) => return Err(pattern_error_to_udf(e).into()),
        };
        let has_era = pattern_has_era(&compiled.elems);
        let n = batch.len();
        let mut out = StringViewBuilder::with_capacity(n);
        let mut buf = String::with_capacity(64);
        match &batch.args()[0] {
            Vector::Flat(FlatVector::TimestampMicros { values, nulls }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                        continue;
                    }
                    // Spark DateFormatClass casts TIMESTAMP_NTZ to TIMESTAMP in session zone first,
                    // which shifts DST-gap local times forward before formatting.
                    let utc_us = if self.ntz {
                        self.zone.convert_ntz_ltz(values[i], false).ok_or_else(plain_arith_overflow_error)?
                    } else {
                        values[i]
                    };
                    let (y, m, d, h, min, s, micro) = self.zone.utc_micros_to_local(utc_us);
                    buf.clear();
                    format_elems(&compiled.elems, has_era, y, m, d, h, min, s, micro, &mut buf);
                    out.try_append_str(&buf)
                        .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                }
            }
            Vector::Flat(FlatVector::Date32 { values, nulls }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                        continue;
                    }
                    let (y, m, d) = civil_from_days(i64::from(values[i]));
                    buf.clear();
                    format_elems(&compiled.elems, has_era, y, m, d, 0, 0, 0, 0, &mut buf);
                    out.try_append_str(&buf)
                        .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                }
            }
            other => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "date_format unsupported input {}",
                    other.data_type()
                ))
                .into());
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}
