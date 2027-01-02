//! Spark 4.3.0 ANSI INTERVAL (`YearMonthInterval` & `DayTimeInterval`) parsers,
//! truncation helpers, and vectorized scalar UDF kernels:
//! - `spark.make_ym_interval@1`
//! - `spark.make_dt_interval@1`
//! - `spark.negate_ym_interval@1`
//! - `spark.negate_dt_interval@1`
//! - `spark.cast_ym_to_ym@1`
//! - `spark.cast_dt_to_dt@1`
//! - `spark.cast_ym_to_str@1`
//! - `spark.cast_dt_to_str@1`
//! - `spark.cast_str_to_ym@1`
//! - `spark.cast_str_to_dt@1`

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

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::vec_util::flat_decimal_slice;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum YearMonthField {
    Year = 0,
    Month = 1,
}

impl YearMonthField {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Year),
            1 => Some(Self::Month),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Month => "month",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum DayTimeField {
    Day = 0,
    Hour = 1,
    Minute = 2,
    Second = 3,
}

impl DayTimeField {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Day),
            1 => Some(Self::Hour),
            2 => Some(Self::Minute),
            3 => Some(Self::Second),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Hour => "hour",
            Self::Minute => "minute",
            Self::Second => "second",
        }
    }
}

fn format_ym_ansi(months: i32, start: YearMonthField, end: YearMonthField) -> String {
    let sign = if months < 0 { "-" } else { "" };
    let abs = months.unsigned_abs();
    match (start, end) {
        (YearMonthField::Year, YearMonthField::Year) => {
            format!("INTERVAL '{sign}{}' YEAR", abs / 12)
        }
        (YearMonthField::Month, YearMonthField::Month) => {
            format!("INTERVAL '{months}' MONTH")
        }
        _ => format!("INTERVAL '{sign}{}-{}' YEAR TO MONTH", abs / 12, abs % 12),
    }
}

fn format_dt_ansi(micros: i64, start: DayTimeField, end: DayTimeField) -> String {
    const US_PER_SEC: u64 = 1_000_000;
    const US_PER_MIN: u64 = 60 * US_PER_SEC;
    const US_PER_HOUR: u64 = 60 * US_PER_MIN;
    const US_PER_DAY: u64 = 24 * US_PER_HOUR;

    let sign = if micros < 0 { "-" } else { "" };
    let mut rest = micros.unsigned_abs();
    let mut body = String::from(sign);
    let fmt_sec = |us: u64| -> String {
        let secs = us / US_PER_SEC;
        let frac = us % US_PER_SEC;
        if frac == 0 {
            format!("{secs:02}")
        } else {
            let f = format!("{frac:06}");
            format!("{secs:02}.{}", f.trim_end_matches('0'))
        }
    };
    match start {
        DayTimeField::Day => {
            body.push_str(&(rest / US_PER_DAY).to_string());
            rest %= US_PER_DAY;
        }
        DayTimeField::Hour => {
            body.push_str(&format!("{:02}", rest / US_PER_HOUR));
            rest %= US_PER_HOUR;
        }
        DayTimeField::Minute => {
            body.push_str(&format!("{:02}", rest / US_PER_MIN));
            rest %= US_PER_MIN;
        }
        DayTimeField::Second => {
            body.push_str(&fmt_sec(rest));
            rest = 0;
        }
    }
    if start < DayTimeField::Hour && DayTimeField::Hour <= end {
        body.push_str(&format!(" {:02}", rest / US_PER_HOUR));
        rest %= US_PER_HOUR;
    }
    if start < DayTimeField::Minute && DayTimeField::Minute <= end {
        body.push_str(&format!(":{:02}", rest / US_PER_MIN));
        rest %= US_PER_MIN;
    }
    if start < DayTimeField::Second && DayTimeField::Second <= end {
        body.push(':');
        body.push_str(&fmt_sec(rest));
    }
    let from = start.as_str().to_ascii_uppercase();
    let to = end.as_str().to_ascii_uppercase();
    let suffix = if start == end { from } else { format!("{from} TO {to}") };
    format!("INTERVAL '{body}' {suffix}")
}

pub const MONTHS_PER_YEAR: i64 = 12;
pub const DAYS_PER_WEEK: i64 = 7;
pub const MICROS_PER_MILLIS: i64 = 1_000;
pub const MICROS_PER_SECOND: i64 = 1_000_000;
pub const MICROS_PER_MINUTE: i64 = 60 * MICROS_PER_SECOND;
pub const MICROS_PER_HOUR: i64 = 60 * MICROS_PER_MINUTE;
pub const MICROS_PER_DAY: i64 = 24 * MICROS_PER_HOUR;
pub const NANOS_PER_MICROS: i64 = 1_000;
pub const NANOS_PER_SECOND: i64 = 1_000_000_000;

pub const MAX_DAY: i64 = i64::MAX / MICROS_PER_DAY; // 106_751_991
pub const MAX_HOUR: i64 = i64::MAX / MICROS_PER_HOUR; // 2_562_047_788
pub const MAX_MINUTE: i64 = i64::MAX / MICROS_PER_MINUTE; // 153_722_867_280
pub const MAX_SECOND: i64 = i64::MAX / MICROS_PER_SECOND; // 9_223_372_036_854
pub const MIN_SECOND: i64 = i64::MIN / MICROS_PER_SECOND; // -9_223_372_036_854

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkMakeYmIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkMakeDtIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkNegateYmIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkNegateDtIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkCastYmToYmUdf))?;
    builder.register_scalar(Arc::new(SparkCastDtToDtUdf))?;
    builder.register_scalar(Arc::new(SparkCastYmToStrUdf))?;
    builder.register_scalar(Arc::new(SparkCastDtToStrUdf))?;
    builder.register_scalar(Arc::new(SparkCastStrToYmUdf))?;
    builder.register_scalar(Arc::new(SparkCastStrToDtUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Spark 4.3.0 pure-Rust interval parsers & truncation helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalendarInterval {
    pub months: i32,
    pub days: i32,
    pub micros: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntervalParseErr {
    /// Spark `SparkIllegalArgumentException` with `INVALID_INTERVAL_FORMAT.*`.
    SparkIllegalArgument {
        condition: &'static str,
        params: Vec<String>,
    },
    /// Plain `java.lang.IllegalArgumentException` (e.g., `require(...)` in `toLongWithRange`).
    IllegalArgument(String),
    /// `INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION` (`SparkArithmeticException`).
    Overflow,
    /// Plain `java.lang.ArithmeticException` (e.g., `Math.addExact` in `toDTInterval`).
    PlainArithmetic(String),
}

impl IntervalParseErr {
    pub fn into_udf_error(self) -> UdfValueError {
        match self {
            Self::SparkIllegalArgument { condition, params } => {
                let spark =
                    SparkErrorSite::new(condition, SparkExceptionKind::SparkIllegalArgument)
                        .error(params);
                UdfValueError::Structured {
                    code: ErrorCode::UserError,
                    message: spark.to_string(),
                    detail: UserErrorDetail {
                        error_class: condition.into(),
                        sqlstate: spark.sql_state.map(Into::into),
                        exception_kind: Some(
                            SparkExceptionKind::SparkIllegalArgument.wire_name().into(),
                        ),
                        parameters: spark
                            .params
                            .into_iter()
                            .map(|(k, v)| (k.into_owned(), v))
                            .collect(),
                    },
                }
            }
            Self::IllegalArgument(msg) => UdfValueError::Structured {
                code: ErrorCode::UserError,
                message: msg,
                detail: UserErrorDetail {
                    error_class: String::new(),
                    sqlstate: None,
                    exception_kind: Some(
                        SparkExceptionKind::PlainIllegalArgument.wire_name().into(),
                    ),
                    parameters: Vec::new(),
                },
            },
            Self::Overflow => interval_overflow_error(),
            Self::PlainArithmetic(msg) => UdfValueError::Structured {
                code: ErrorCode::Overflow,
                message: msg,
                detail: UserErrorDetail {
                    error_class: String::new(),
                    sqlstate: None,
                    exception_kind: Some(SparkExceptionKind::PlainArithmetic.wire_name().into()),
                    parameters: Vec::new(),
                },
            },
        }
    }
}

/// Exact Spark 4.3.0 `IntervalUtils.makeYearMonthInterval`: uses 32-bit checked
/// multiplication (`Math.multiplyExact(year: Int, MONTHS_PER_YEAR: Int)`) followed
/// by 32-bit checked addition (`Math.addExact(month: Int, ...)`).
#[inline]
pub fn make_ym_interval_checked(years: i32, months: i32) -> Option<i32> {
    years.checked_mul(12).and_then(|y| y.checked_add(months))
}

/// Truncate signed months toward zero to `end` field (`SparkIntervalUtils.periodToMonths`).
/// Safe on `i32::MIN` (`-2147483648 - (-8) = -2147483640`).
#[inline]
pub fn truncate_ym(months: i32, end: YearMonthField) -> i32 {
    match end {
        YearMonthField::Year => months - (months % 12),
        YearMonthField::Month => months,
    }
}

/// Truncate signed microseconds toward zero to `end` field (`SparkIntervalUtils.durationToMicros`).
/// Safe on `i64::MIN` because `unit >= 60_000_000` (never `-1`) and `v - v % unit` moves toward 0.
#[inline]
pub fn truncate_dt(micros: i64, end: DayTimeField) -> i64 {
    match end {
        DayTimeField::Day => micros - (micros % MICROS_PER_DAY),
        DayTimeField::Hour => micros - (micros % MICROS_PER_HOUR),
        DayTimeField::Minute => micros - (micros % MICROS_PER_MINUTE),
        DayTimeField::Second => micros,
    }
}

/// Exact port of `UTF8String.trimAll()` (trims ASCII whitespace and ISO control bytes: `<= 0x20` or `0x7F`).
fn trim_all_ascii(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = 0;
    while start < bytes.len() && (bytes[start] <= 0x20 || bytes[start] == 0x7F) {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && (bytes[end - 1] <= 0x20 || bytes[end - 1] == 0x7F) {
        end -= 1;
    }
    &s[start..end]
}

/// Java `Character.isWhitespace(byte)` for signed byte values in Spark's UTF-8 byte loop.
#[inline]
fn is_java_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r' | 0x1C..=0x1F)
}

/// Java regex `\s` (ASCII whitespace: `[ \t\n\x0B\f\r]`).
#[inline]
fn is_java_regex_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r')
}

/// Zero-allocation, UTF-8-safe port of Spark's `currentWord` error helper using Java regex `\s`.
/// When `pos` points at whitespace (e.g. `INTERVAL '.' SECOND` failing on the space after `.`),
/// Java's `substring(pos).split("\\s+")` emits a leading empty token and selects the word
/// immediately preceding the whitespace.
fn current_word_at(trimmed: &str, pos: usize) -> String {
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return String::new();
    }
    let idx = pos.min(bytes.len() - 1);
    if is_java_regex_ws(bytes[idx]) {
        let mut end = idx;
        while end > 0 && is_java_regex_ws(bytes[end - 1]) {
            end -= 1;
        }
        if end > 0 {
            let mut start = end;
            while start > 0 && !is_java_regex_ws(bytes[start - 1]) {
                start -= 1;
            }
            return trimmed[start..end].to_owned();
        }
        // Only leading whitespace before `idx`: return the first word.
        let mut start = idx;
        while start < bytes.len() && is_java_regex_ws(bytes[start]) {
            start += 1;
        }
        let mut w_end = start;
        while w_end < bytes.len() && !is_java_regex_ws(bytes[w_end]) {
            w_end += 1;
        }
        return trimmed[start..w_end].to_owned();
    }
    let mut start = idx;
    while start > 0 && !is_java_regex_ws(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = idx;
    while end < bytes.len() && !is_java_regex_ws(bytes[end]) {
        end += 1;
    }
    // Both `start` and `end` are guaranteed UTF-8 char boundaries because we only
    // stop at 0, `bytes.len()`, or an ASCII whitespace byte (`< 0x80`).
    trimmed[start..end].to_owned()
}

/// Exact port of `SparkIntervalUtils.stringToInterval` (Spark 4.3.0).
pub fn string_to_interval(input: &str) -> Result<CalendarInterval, IntervalParseErr> {
    string_to_interval_with_units(input).map(|(cal, _)| cal)
}

/// Exact port of `SparkIntervalUtils.stringToInterval` (Spark 4.3.0) that also returns the
/// exact normalized unit names parsed by the state machine, guaranteeing value parsing and
/// unit extraction always operate on the same `trim_all_ascii` input.
pub fn string_to_interval_with_units(
    input: &str,
) -> Result<(CalendarInterval, Vec<&'static str>), IntervalParseErr> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Prefix,
        TrimBeforeSign,
        Sign,
        TrimBeforeValue,
        Value,
        ValueFractionalPart,
        TrimBeforeUnit,
        UnitBegin,
        UnitSuffix,
        UnitEnd,
    }

    let trimmed = trim_all_ascii(input).to_ascii_lowercase();
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return Err(IntervalParseErr::SparkIllegalArgument {
            condition: "INVALID_INTERVAL_FORMAT.INPUT_IS_EMPTY",
            params: vec![input.to_owned()],
        });
    }

    let current_word = |pos: usize| -> String { current_word_at(&trimmed, pos) };

    let mut state = State::Prefix;
    let mut i: usize = 0;
    let mut current_value: i64 = 0;
    let mut is_negative = false;
    let mut months: i32 = 0;
    let mut days: i32 = 0;
    let mut microseconds: i64 = 0;
    let mut fraction_scale: i32 = 0;
    const INITIAL_FRACTION_SCALE: i32 = (NANOS_PER_SECOND / 10) as i32; // 100_000_000
    let mut fraction: i32 = 0;
    let mut point_prefixed = false;
    let mut parsed_units: Vec<&'static str> = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        match state {
            State::Prefix => {
                if bytes.starts_with(b"interval") {
                    if bytes.len() == 8 {
                        return Err(IntervalParseErr::SparkIllegalArgument {
                            condition: "INVALID_INTERVAL_FORMAT.INPUT_IS_EMPTY",
                            params: vec![input.to_owned()],
                        });
                    } else if !is_java_ws_byte(bytes[i + 8]) {
                        return Err(IntervalParseErr::SparkIllegalArgument {
                            condition: "INVALID_INTERVAL_FORMAT.INVALID_PREFIX",
                            params: vec![input.to_owned(), current_word(i)],
                        });
                    } else {
                        i += 9;
                    }
                }
                state = State::TrimBeforeSign;
            }
            State::TrimBeforeSign => {
                if is_java_ws_byte(b) {
                    i += 1;
                } else {
                    state = State::Sign;
                }
            }
            State::Sign => {
                current_value = 0;
                fraction = 0;
                state = State::TrimBeforeValue;
                fraction_scale = -1;
                point_prefixed = false;
                match b {
                    b'-' => {
                        is_negative = true;
                        i += 1;
                    }
                    b'+' => {
                        is_negative = false;
                        i += 1;
                    }
                    b'0'..=b'9' => {
                        is_negative = false;
                    }
                    b'.' => {
                        is_negative = false;
                        fraction_scale = INITIAL_FRACTION_SCALE;
                        point_prefixed = true;
                        i += 1;
                        state = State::ValueFractionalPart;
                    }
                    _ => {
                        return Err(IntervalParseErr::SparkIllegalArgument {
                            condition: "INVALID_INTERVAL_FORMAT.UNRECOGNIZED_NUMBER",
                            params: vec![input.to_owned(), current_word(i)],
                        });
                    }
                }
            }
            State::TrimBeforeValue => {
                if is_java_ws_byte(b) {
                    i += 1;
                } else {
                    state = State::Value;
                }
            }
            State::Value => {
                match b {
                    b'0'..=b'9' => {
                        current_value = current_value
                            .checked_mul(10)
                            .and_then(|v| v.checked_add(i64::from(b - b'0')))
                            .ok_or_else(|| IntervalParseErr::SparkIllegalArgument {
                                condition: "INVALID_INTERVAL_FORMAT.ARITHMETIC_EXCEPTION",
                                params: vec![input.to_owned()],
                            })?;
                    }
                    _ if is_java_ws_byte(b) => state = State::TrimBeforeUnit,
                    b'.' => {
                        fraction_scale = INITIAL_FRACTION_SCALE;
                        state = State::ValueFractionalPart;
                    }
                    _ => {
                        return Err(IntervalParseErr::SparkIllegalArgument {
                            condition: "INVALID_INTERVAL_FORMAT.INVALID_VALUE",
                            params: vec![input.to_owned(), current_word(i)],
                        });
                    }
                }
                i += 1;
            }
            State::ValueFractionalPart => {
                if b.is_ascii_digit() && fraction_scale > 0 {
                    fraction += i32::from(b - b'0') * fraction_scale;
                    fraction_scale /= 10;
                } else if is_java_ws_byte(b)
                    && (!point_prefixed || fraction_scale < INITIAL_FRACTION_SCALE)
                {
                    fraction /= NANOS_PER_MICROS as i32;
                    state = State::TrimBeforeUnit;
                } else if b.is_ascii_digit() {
                    return Err(IntervalParseErr::SparkIllegalArgument {
                        condition: "INVALID_INTERVAL_FORMAT.INVALID_PRECISION",
                        params: vec![input.to_owned(), current_word(i)],
                    });
                } else {
                    return Err(IntervalParseErr::SparkIllegalArgument {
                        condition: "INVALID_INTERVAL_FORMAT.INVALID_VALUE",
                        params: vec![input.to_owned(), current_word(i)],
                    });
                }
                i += 1;
            }
            State::TrimBeforeUnit => {
                if is_java_ws_byte(b) {
                    i += 1;
                } else {
                    state = State::UnitBegin;
                }
            }
            State::UnitBegin => {
                if b != b's' && fraction_scale >= 0 {
                    return Err(IntervalParseErr::SparkIllegalArgument {
                        condition: "INVALID_INTERVAL_FORMAT.INVALID_FRACTION",
                        params: vec![input.to_owned(), current_word(i)],
                    });
                }
                if is_negative {
                    current_value = -current_value;
                    fraction = -fraction;
                }
                let arith_err = || IntervalParseErr::SparkIllegalArgument {
                    condition: "INVALID_INTERVAL_FORMAT.ARITHMETIC_EXCEPTION",
                    params: vec![input.to_owned()],
                };
                let rest = &bytes[i..];
                if rest.starts_with(b"year") {
                    let months_in_years = MONTHS_PER_YEAR
                        .checked_mul(current_value)
                        .ok_or_else(arith_err)?;
                    months = i64::from(months)
                        .checked_add(months_in_years)
                        .and_then(|v| i32::try_from(v).ok())
                        .ok_or_else(arith_err)?;
                    parsed_units.push("year");
                    i += 4;
                } else if rest.starts_with(b"week") {
                    let days_in_weeks = DAYS_PER_WEEK
                        .checked_mul(current_value)
                        .ok_or_else(arith_err)?;
                    days = i64::from(days)
                        .checked_add(days_in_weeks)
                        .and_then(|v| i32::try_from(v).ok())
                        .ok_or_else(arith_err)?;
                    parsed_units.push("week");
                    i += 4;
                } else if rest.starts_with(b"day") {
                    let d = i32::try_from(current_value).map_err(|_| arith_err())?;
                    days = days.checked_add(d).ok_or_else(arith_err)?;
                    parsed_units.push("day");
                    i += 3;
                } else if rest.starts_with(b"hour") {
                    let hours_us = current_value
                        .checked_mul(MICROS_PER_HOUR)
                        .ok_or_else(arith_err)?;
                    microseconds = microseconds.checked_add(hours_us).ok_or_else(arith_err)?;
                    parsed_units.push("hour");
                    i += 4;
                } else if rest.starts_with(b"second") {
                    let seconds_us = current_value
                        .checked_mul(MICROS_PER_SECOND)
                        .ok_or_else(arith_err)?;
                    microseconds = microseconds
                        .checked_add(seconds_us)
                        .and_then(|v| v.checked_add(i64::from(fraction)))
                        .ok_or_else(arith_err)?;
                    parsed_units.push("second");
                    i += 6;
                } else if rest.starts_with(b"month") {
                    let m = i32::try_from(current_value).map_err(|_| arith_err())?;
                    months = months.checked_add(m).ok_or_else(arith_err)?;
                    parsed_units.push("month");
                    i += 5;
                } else if rest.starts_with(b"minute") {
                    let mins_us = current_value
                        .checked_mul(MICROS_PER_MINUTE)
                        .ok_or_else(arith_err)?;
                    microseconds = microseconds.checked_add(mins_us).ok_or_else(arith_err)?;
                    parsed_units.push("minute");
                    i += 6;
                } else if rest.starts_with(b"millisecond") {
                    let millis_us = current_value
                        .checked_mul(MICROS_PER_MILLIS)
                        .ok_or_else(arith_err)?;
                    microseconds = microseconds.checked_add(millis_us).ok_or_else(arith_err)?;
                    parsed_units.push("millisecond");
                    i += 11;
                } else if rest.starts_with(b"microsecond") {
                    microseconds = microseconds
                        .checked_add(current_value)
                        .ok_or_else(arith_err)?;
                    parsed_units.push("microsecond");
                    i += 11;
                } else {
                    return Err(IntervalParseErr::SparkIllegalArgument {
                        condition: "INVALID_INTERVAL_FORMAT.INVALID_UNIT",
                        params: vec![input.to_owned(), current_word(i)],
                    });
                }
                state = State::UnitSuffix;
            }
            State::UnitSuffix => {
                match b {
                    b's' => state = State::UnitEnd,
                    _ if is_java_ws_byte(b) => state = State::TrimBeforeSign,
                    _ => {
                        return Err(IntervalParseErr::SparkIllegalArgument {
                            condition: "INVALID_INTERVAL_FORMAT.INVALID_UNIT",
                            params: vec![input.to_owned(), current_word(i)],
                        });
                    }
                }
                i += 1;
            }
            State::UnitEnd => {
                if is_java_ws_byte(b) {
                    i += 1;
                    state = State::TrimBeforeSign;
                } else {
                    return Err(IntervalParseErr::SparkIllegalArgument {
                        condition: "INVALID_INTERVAL_FORMAT.INVALID_UNIT",
                        params: vec![input.to_owned(), current_word(i)],
                    });
                }
            }
        }
    }

    match state {
        State::UnitSuffix | State::UnitEnd | State::TrimBeforeSign => Ok((
            CalendarInterval {
                months,
                days,
                micros: microseconds,
            },
            parsed_units,
        )),
        State::TrimBeforeValue => Err(IntervalParseErr::SparkIllegalArgument {
            condition: "INVALID_INTERVAL_FORMAT.MISSING_NUMBER",
            params: vec![input.to_owned(), current_word(bytes.len().saturating_sub(1))],
        }),
        State::Value | State::ValueFractionalPart => Err(IntervalParseErr::SparkIllegalArgument {
            condition: "INVALID_INTERVAL_FORMAT.MISSING_UNIT",
            params: vec![input.to_owned(), current_word(bytes.len().saturating_sub(1))],
        }),
        _ => Err(IntervalParseErr::SparkIllegalArgument {
            condition: "INVALID_INTERVAL_FORMAT.UNKNOWN_PARSING_ERROR",
            params: vec![input.to_owned(), current_word(bytes.len().saturating_sub(1))],
        }),
    }
}

/// Exact port of `IntervalUtils.getDuration(cal, TimeUnit.MICROSECONDS)` for day-time intervals
/// (`months == 0`). Rejects non-zero `months` defensively so a mixed-family interval can never
/// silently drop its year-month component. Throws `Overflow` on i64 overflow.
pub fn get_duration_micros(cal: CalendarInterval) -> Result<i64, IntervalParseErr> {
    if cal.months != 0 {
        return Err(IntervalParseErr::IllegalArgument(
            "cannot convert mixed year-month and day-time interval to day-time duration".into(),
        ));
    }
    let days_us = i64::from(cal.days)
        .checked_mul(MICROS_PER_DAY)
        .ok_or(IntervalParseErr::Overflow)?;
    cal.micros.checked_add(days_us).ok_or(IntervalParseErr::Overflow)
}

fn supported_ym_format(start: YearMonthField, end: YearMonthField) -> &'static str {
    match (start, end) {
        (YearMonthField::Year, YearMonthField::Month) => {
            "`[+|-]y-m`, `INTERVAL [+|-]'[+|-]y-m' YEAR TO MONTH`"
        }
        (YearMonthField::Year, YearMonthField::Year) => "`[+|-]y`, `INTERVAL [+|-]'[+|-]y' YEAR`",
        (YearMonthField::Month, YearMonthField::Month) => {
            "`[+|-]m`, `INTERVAL [+|-]'[+|-]m' MONTH`"
        }
        _ => "",
    }
}

fn supported_dt_format(start: DayTimeField, end: DayTimeField) -> &'static str {
    use DayTimeField::*;
    match (start, end) {
        (Day, Day) => "`[+|-]d`, `INTERVAL [+|-]'[+|-]d' DAY`",
        (Day, Hour) => "`[+|-]d h`, `INTERVAL [+|-]'[+|-]d h' DAY TO HOUR`",
        (Day, Minute) => "`[+|-]d h:m`, `INTERVAL [+|-]'[+|-]d h:m' DAY TO MINUTE`",
        (Day, Second) => "`[+|-]d h:m:s.n`, `INTERVAL [+|-]'[+|-]d h:m:s.n' DAY TO SECOND`",
        (Hour, Hour) => "`[+|-]h`, `INTERVAL [+|-]'[+|-]h' HOUR`",
        (Hour, Minute) => "`[+|-]h:m`, `INTERVAL [+|-]'[+|-]h:m' HOUR TO MINUTE`",
        (Hour, Second) => "`[+|-]h:m:s.n`, `INTERVAL [+|-]'[+|-]h:m:s.n' HOUR TO SECOND`",
        (Minute, Minute) => "`[+|-]m`, `INTERVAL [+|-]'[+|-]m' MINUTE`",
        (Minute, Second) => "`[+|-]m:s.n`, `INTERVAL [+|-]'[+|-]m:s.n' MINUTE TO SECOND`",
        (Second, Second) => "`[+|-]s.n`, `INTERVAL [+|-]'[+|-]s.n' SECOND`",
        _ => "",
    }
}

fn ym_type_name(start: YearMonthField, end: YearMonthField) -> String {
    if start == end {
        format!("interval {}", start.as_str())
    } else {
        format!("interval {} to {}", start.as_str(), end.as_str())
    }
}

fn dt_type_name(start: DayTimeField, end: DayTimeField) -> String {
    if start == end {
        format!("interval {}", start.as_str())
    } else {
        format!("interval {} to {}", start.as_str(), end.as_str())
    }
}

fn unmatched_ym_err(input: &str, start: YearMonthField, end: YearMonthField) -> IntervalParseErr {
    IntervalParseErr::SparkIllegalArgument {
        condition: "INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING",
        params: vec![
            input.to_owned(),
            "year-month".into(),
            supported_ym_format(start, end).into(),
            ym_type_name(start, end),
        ],
    }
}

fn unmatched_dt_err(input: &str, start: DayTimeField, end: DayTimeField) -> IntervalParseErr {
    IntervalParseErr::SparkIllegalArgument {
        condition: "INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING_WITH_NOTICE",
        params: vec![
            input.to_owned(),
            "day-time".into(),
            supported_dt_format(start, end).into(),
            dt_type_name(start, end),
        ],
    }
}

/// Strip optional `INTERVAL [+|-]'<body>' <TAIL>` wrapper (case-insensitive, Java regex `\s+` ASCII separators).
/// Returns `Some((outer_sign, inner_body, tail_words, word_count))` if it matches the `INTERVAL ... '...' ...` shape
/// with 1..=3 trailing ASCII whitespace-separated words (zero heap allocation, UTF-8 safe).
fn split_interval_wrapper(trimmed: &str) -> Option<(Option<char>, &str, [&str; 3], usize)> {
    if !trimmed
        .as_bytes()
        .get(..8)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"interval"))
    {
        return None;
    }
    // Safe: bytes `0..8` are verified ASCII `"interval"`.
    let after_kw = &trimmed[8..];
    if !after_kw.as_bytes().first().is_some_and(|&b| is_java_regex_ws(b)) {
        return None;
    }
    let rest = after_kw.trim_start_matches(|c: char| c.is_ascii() && is_java_regex_ws(c as u8));
    let (outer_sign, rest) = match rest.as_bytes().first() {
        Some(b'+') => (Some('+'), &rest[1..]),
        Some(b'-') => (Some('-'), &rest[1..]),
        _ => (None, rest),
    };
    let rest = rest.strip_prefix('\'')?;
    let end_quote = rest.find('\'')?;
    let body = &rest[..end_quote];
    let after_quote = &rest[end_quote + 1..];
    if !after_quote.as_bytes().first().is_some_and(|&b| is_java_regex_ws(b)) {
        return None;
    }
    let mut words = [""; 3];
    let mut count = 0usize;
    let ab = after_quote.as_bytes();
    let mut i = 0usize;
    while i < ab.len() {
        while i < ab.len() && is_java_regex_ws(ab[i]) {
            i += 1;
        }
        if i == ab.len() {
            break;
        }
        let start = i;
        while i < ab.len() && !is_java_regex_ws(ab[i]) {
            i += 1;
        }
        if count == 3 {
            return None;
        }
        words[count] = &after_quote[start..i];
        count += 1;
    }
    if count == 0 {
        return None;
    }
    Some((outer_sign, body, words, count))
}

#[inline]
fn split_three_colons(s: &str) -> Option<(&str, &str, &str)> {
    let (a, rest) = s.split_once(':')?;
    let (b, c) = rest.split_once(':')?;
    // Reject extra colons in O(1) for valid lengths; caller also validates length of `c`.
    if c.len() > 16 || c.contains(':') {
        return None;
    }
    Some((a, b, c))
}

#[inline]
fn final_sign(first: Option<char>, second: Option<char>) -> i64 {
    match (first, second) {
        (Some('-'), Some('-')) => 1,
        (Some('-'), _) | (_, Some('-')) => -1,
        _ => 1,
    }
}

#[inline]
fn strip_sign(s: &str) -> (Option<char>, &str) {
    match s.as_bytes().first() {
        Some(b'+') => (Some('+'), &s[1..]),
        Some(b'-') => (Some('-'), &s[1..]),
        _ => (None, s),
    }
}

#[inline]
fn is_digits_range(s: &str, min_len: usize, max_len: usize) -> bool {
    (min_len..=max_len).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

/// Exact port of `IntervalUtils.castStringToYMInterval` (Spark 4.3.0).
pub fn cast_string_to_ym_interval(
    input: &str,
    start: YearMonthField,
    end: YearMonthField,
) -> Result<i32, IntervalParseErr> {
    cast_string_to_ym_interval_inner(input, start, end, false)
}

/// Fast-path `TRY_CAST` helper that avoids allocating/cloning input strings on error.
pub fn try_cast_string_to_ym_interval(
    input: &str,
    start: YearMonthField,
    end: YearMonthField,
) -> Option<i32> {
    cast_string_to_ym_interval_inner(input, start, end, true).ok()
}

fn cast_string_to_ym_interval_inner(
    input: &str,
    start: YearMonthField,
    end: YearMonthField,
    try_mode: bool,
) -> Result<i32, IntervalParseErr> {
    let trimmed = trim_all_ascii(input);
    let parsing_err = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::SparkIllegalArgument {
                condition: "INVALID_INTERVAL_FORMAT.INTERVAL_PARSING",
                params: vec![trimmed.to_owned(), "year-month".into()],
            }
        }
    };
    let unmatched = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            unmatched_ym_err(input, start, end)
        }
    };

    let (outer_sign, body, expected_unit): (Option<char>, &str, Option<(YearMonthField, YearMonthField)>) =
        if let Some((os, b, words, wlen)) = split_interval_wrapper(trimmed) {
            let unit = match &words[..wlen] {
                [y, t, m]
                    if y.eq_ignore_ascii_case("year")
                        && t.eq_ignore_ascii_case("to")
                        && m.eq_ignore_ascii_case("month") =>
                {
                    (YearMonthField::Year, YearMonthField::Month)
                }
                [u] if u.eq_ignore_ascii_case("year") => {
                    (YearMonthField::Year, YearMonthField::Year)
                }
                [u] if u.eq_ignore_ascii_case("month") => {
                    (YearMonthField::Month, YearMonthField::Month)
                }
                _ => return Err(unmatched()),
            };
            (os, b, Some(unit))
        } else {
            (None, trimmed, None)
        };

    if let Some(u) = expected_unit
        && u != (start, end)
    {
        return Err(unmatched());
    }

    let (inner_sign, rest) = strip_sign(body);
    let sign = final_sign(outer_sign, inner_sign);

    // `y-m` form
    if let Some((ys, ms)) = rest.split_once('-') {
        if (start, end) != (YearMonthField::Year, YearMonthField::Month)
            || ys.is_empty()
            || ms.is_empty()
            || !ys.bytes().all(|b| b.is_ascii_digit())
            || !ms.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(unmatched());
        }
        let years: i64 = ys.parse().map_err(|_| parsing_err())?;
        let months: i64 = ms.parse().map_err(|_| parsing_err())?;
        if years > i64::from(i32::MAX) / MONTHS_PER_YEAR || months > 11 {
            return Err(parsing_err());
        }
        let total = sign * (years * MONTHS_PER_YEAR + months);
        return i32::try_from(total).map_err(|_| parsing_err());
    }

    // Individual `y` or `m` form
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return Err(unmatched());
    }
    match (start, end) {
        (YearMonthField::Year, YearMonthField::Year) => {
            let v: i64 = rest.parse().map_err(|_| parsing_err())?;
            let m = v
                .checked_mul(MONTHS_PER_YEAR)
                .and_then(|x| i32::try_from(x).ok())
                .and_then(|x| (sign as i32).checked_mul(x))
                .ok_or_else(parsing_err)?;
            Ok(m)
        }
        (YearMonthField::Month, YearMonthField::Month) => {
            let v: i64 = rest.parse().map_err(|_| parsing_err())?;
            let m = sign
                .checked_mul(v)
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(parsing_err)?;
            Ok(m)
        }
        _ => Err(unmatched()),
    }
}

fn to_long_with_range(
    field_name: &str,
    s: &str,
    min_val: i64,
    max_val: i64,
    try_mode: bool,
) -> Result<i64, IntervalParseErr> {
    let v: i64 = s.parse().map_err(|_| {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::IllegalArgument(format!(
                "requirement failed: {field_name} {s} outside range [{min_val}, {max_val}]"
            ))
        }
    })?;
    if v < min_val || v > max_val {
        return Err(if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::IllegalArgument(format!(
                "requirement failed: {field_name} {v} outside range [{min_val}, {max_val}]"
            ))
        });
    }
    Ok(v)
}

fn parse_nanos(nanos: &str, is_negative: bool, try_mode: bool) -> Result<i64, IntervalParseErr> {
    if nanos.len() > 9 {
        return Err(if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::IllegalArgument(format!(
                "requirement failed: nanosecond {nanos} outside range [0, 999999999]"
            ))
        });
    }
    let mut aligned = [b'0'; 9];
    aligned[..nanos.len()].copy_from_slice(nanos.as_bytes());
    let aligned_str = std::str::from_utf8(&aligned).map_err(|_| IntervalParseErr::Overflow)?;
    let ns = to_long_with_range("nanosecond", aligned_str, 0, 999_999_999, try_mode)?;
    let us = ns / NANOS_PER_MICROS;
    Ok(if is_negative { -us } else { us })
}

fn parse_second_nano(
    sec_str: &str,
    frac_opt: Option<&str>,
    min_sec: i64,
    max_sec: i64,
    try_mode: bool,
) -> Result<i64, IntervalParseErr> {
    let sec_val = to_long_with_range("second", sec_str, min_sec, max_sec, try_mode)?;
    let seconds = sec_val * MICROS_PER_SECOND;
    match frac_opt {
        None => Ok(seconds),
        Some(frac) => {
            // Intentional contract-over-artifact divergence from Spark 4.3.0
            // `IntervalUtils.scala:573-574` (which checks `seconds < 0`, dropping the minus sign
            // on `CAST('-0.5' AS INTERVAL SECOND)` and returning `+0.5s`): check the leading `'-'`
            // on `sec_str` so `-0.5` consistently produces `-500_000` us (matching
            // `INTERVAL '-0.5' SECOND` and `CAST('-0 00:00:00.5' AS INTERVAL DAY TO SECOND)`).
            let ns = parse_nanos(frac, sec_str.starts_with('-'), try_mode)?;
            seconds.checked_add(ns).ok_or_else(|| {
                if try_mode {
                    IntervalParseErr::Overflow
                } else {
                    IntervalParseErr::PlainArithmetic("long overflow".into())
                }
            })
        }
    }
}

fn to_dt_day(
    day: &str,
    hour: &str,
    minute: &str,
    second: &str,
    frac: Option<&str>,
    sign: i64,
    try_mode: bool,
) -> Result<i64, IntervalParseErr> {
    let arith = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::PlainArithmetic("long overflow".into())
        }
    };
    let mut micros: i64 = 0;
    let days = to_long_with_range("day", day, 0, MAX_DAY, try_mode)?;
    micros = micros
        .checked_add(sign * days * MICROS_PER_DAY)
        .ok_or_else(arith)?;
    let hours = to_long_with_range("hour", hour, 0, 23, try_mode)?;
    micros = micros
        .checked_add(sign * hours * MICROS_PER_HOUR)
        .ok_or_else(arith)?;
    let minutes = to_long_with_range("minute", minute, 0, 59, try_mode)?;
    micros = micros
        .checked_add(sign * minutes * MICROS_PER_MINUTE)
        .ok_or_else(arith)?;
    let sec_us = parse_second_nano(second, frac, 0, 59, try_mode)?;
    micros = micros.checked_add(sign * sec_us).ok_or_else(arith)?;
    Ok(micros)
}

fn to_dt_hour(
    hour: &str,
    minute: &str,
    second: &str,
    frac: Option<&str>,
    sign: i64,
    try_mode: bool,
) -> Result<i64, IntervalParseErr> {
    let arith = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::PlainArithmetic("long overflow".into())
        }
    };
    let mut micros: i64 = 0;
    let hours = to_long_with_range("hour", hour, 0, MAX_HOUR, try_mode)?;
    micros = micros
        .checked_add(sign * hours * MICROS_PER_HOUR)
        .ok_or_else(arith)?;
    let minutes = to_long_with_range("minute", minute, 0, 59, try_mode)?;
    micros = micros
        .checked_add(sign * minutes * MICROS_PER_MINUTE)
        .ok_or_else(arith)?;
    let sec_us = parse_second_nano(second, frac, 0, 59, try_mode)?;
    micros = micros.checked_add(sign * sec_us).ok_or_else(arith)?;
    Ok(micros)
}

fn to_dt_minute(
    minute: &str,
    second: &str,
    frac: Option<&str>,
    sign: i64,
    try_mode: bool,
) -> Result<i64, IntervalParseErr> {
    let arith = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::PlainArithmetic("long overflow".into())
        }
    };
    let mut micros: i64 = 0;
    let minutes = to_long_with_range("minute", minute, 0, MAX_MINUTE, try_mode)?;
    micros = micros
        .checked_add(sign * minutes * MICROS_PER_MINUTE)
        .ok_or_else(arith)?;
    let sec_us = parse_second_nano(second, frac, 0, 59, try_mode)?;
    micros = micros.checked_add(sign * sec_us).ok_or_else(arith)?;
    Ok(micros)
}

/// Split `ss` or `ss.nnnnnnnnn` where `ss` has `[1, max_sec_digits]` digits and `.nnnnnnnnn` has `[1, 9]` digits.
fn split_sec_frac(s: &str, max_sec_digits: usize) -> Option<(&str, Option<&str>)> {
    if let Some((sec, frac)) = s.split_once('.') {
        if is_digits_range(sec, 1, max_sec_digits) && is_digits_range(frac, 1, 9) {
            Some((sec, Some(frac)))
        } else {
            None
        }
    } else if is_digits_range(s, 1, max_sec_digits) {
        Some((s, None))
    } else {
        None
    }
}

/// Exact port of `IntervalUtils.castStringToDTInterval` (Spark 4.3.0).
pub fn cast_string_to_dt_interval(
    input: &str,
    start: DayTimeField,
    end: DayTimeField,
) -> Result<i64, IntervalParseErr> {
    cast_string_to_dt_interval_inner(input, start, end, false)
}

/// Fast-path `TRY_CAST` helper that avoids allocating/cloning input strings on error.
pub fn try_cast_string_to_dt_interval(
    input: &str,
    start: DayTimeField,
    end: DayTimeField,
) -> Option<i64> {
    cast_string_to_dt_interval_inner(input, start, end, true).ok()
}

fn cast_string_to_dt_interval_inner(
    input: &str,
    start: DayTimeField,
    end: DayTimeField,
    try_mode: bool,
) -> Result<i64, IntervalParseErr> {
    use DayTimeField::*;
    let trimmed = trim_all_ascii(input);
    let parsing_err = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            IntervalParseErr::SparkIllegalArgument {
                condition: "INVALID_INTERVAL_FORMAT.INTERVAL_PARSING",
                params: vec![trimmed.to_owned(), "day-time".into()],
            }
        }
    };
    let unmatched = || {
        if try_mode {
            IntervalParseErr::Overflow
        } else {
            unmatched_dt_err(input, start, end)
        }
    };

    let (outer_sign, body, expected_unit): (Option<char>, &str, Option<(DayTimeField, DayTimeField)>) =
        if let Some((os, b, words, wlen)) = split_interval_wrapper(trimmed) {
            let parse_dt_word = |w: &str| -> Option<DayTimeField> {
                if w.eq_ignore_ascii_case("day") {
                    Some(Day)
                } else if w.eq_ignore_ascii_case("hour") {
                    Some(Hour)
                } else if w.eq_ignore_ascii_case("minute") {
                    Some(Minute)
                } else if w.eq_ignore_ascii_case("second") {
                    Some(Second)
                } else {
                    None
                }
            };
            let unit = match &words[..wlen] {
                [f, t, to] if t.eq_ignore_ascii_case("to") => {
                    let Some(sf) = parse_dt_word(f) else {
                        return Err(unmatched());
                    };
                    let Some(ef) = parse_dt_word(to) else {
                        return Err(unmatched());
                    };
                    if sf >= ef {
                        return Err(unmatched());
                    }
                    (sf, ef)
                }
                [u] => {
                    let Some(f) = parse_dt_word(u) else {
                        return Err(unmatched());
                    };
                    (f, f)
                }
                _ => return Err(unmatched()),
            };
            (os, b, Some(unit))
        } else {
            (None, trimmed, None)
        };

    if let Some(u) = expected_unit
        && u != (start, end)
    {
        return Err(unmatched());
    }

    let (inner_sign, rest) = strip_sign(body);
    let sign = final_sign(outer_sign, inner_sign);

    match (start, end) {
        (Day, Hour) => {
            let Some((d, h)) = rest.split_once(' ') else {
                return Err(unmatched());
            };
            if !is_digits_range(d, 1, 9) || !is_digits_range(h, 1, 2) {
                return Err(unmatched());
            }
            to_dt_day(d, h, "0", "0", None, sign, try_mode)
        }
        (Day, Minute) => {
            let Some((d, hm)) = rest.split_once(' ') else {
                return Err(unmatched());
            };
            let Some((h, m)) = hm.split_once(':') else {
                return Err(unmatched());
            };
            if !is_digits_range(d, 1, 9) || !is_digits_range(h, 1, 2) || !is_digits_range(m, 1, 2) {
                return Err(unmatched());
            }
            to_dt_day(d, h, m, "0", None, sign, try_mode)
        }
        (Day, Second) => {
            let Some((d, hms)) = rest.split_once(' ') else {
                return Err(unmatched());
            };
            let Some((h, m, sf)) = split_three_colons(hms) else {
                return Err(unmatched());
            };
            if !is_digits_range(d, 1, 9) || !is_digits_range(h, 1, 2) || !is_digits_range(m, 1, 2) {
                return Err(unmatched());
            }
            let Some((s, frac)) = split_sec_frac(sf, 2) else {
                return Err(unmatched());
            };
            to_dt_day(d, h, m, s, frac, sign, try_mode)
        }
        (Hour, Minute) => {
            let Some((h, m)) = rest.split_once(':') else {
                return Err(unmatched());
            };
            if !is_digits_range(h, 1, 10) || !is_digits_range(m, 1, 2) {
                return Err(unmatched());
            }
            to_dt_hour(h, m, "0", None, sign, try_mode)
        }
        (Hour, Second) => {
            let Some((h, m, sf)) = split_three_colons(rest) else {
                return Err(unmatched());
            };
            if !is_digits_range(h, 1, 10) || !is_digits_range(m, 1, 2) {
                return Err(unmatched());
            }
            let Some((s, frac)) = split_sec_frac(sf, 2) else {
                return Err(unmatched());
            };
            to_dt_hour(h, m, s, frac, sign, try_mode)
        }
        (Minute, Second) => {
            let Some((m, sf)) = rest.split_once(':') else {
                return Err(unmatched());
            };
            if !is_digits_range(m, 1, 12) {
                return Err(unmatched());
            }
            let Some((s, frac)) = split_sec_frac(sf, 2) else {
                return Err(unmatched());
            };
            to_dt_minute(m, s, frac, sign, try_mode)
        }
        (Day, Day) => {
            if !is_digits_range(rest, 1, 9) {
                return Err(unmatched());
            }
            let v: i64 = rest.parse().map_err(|_| parsing_err())?;
            if v > MAX_DAY {
                return Err(parsing_err());
            }
            Ok(sign * v * MICROS_PER_DAY)
        }
        (Hour, Hour) => {
            if !is_digits_range(rest, 1, 10) {
                return Err(unmatched());
            }
            let v: i64 = rest.parse().map_err(|_| parsing_err())?;
            if v > MAX_HOUR {
                return Err(parsing_err());
            }
            Ok(sign * v * MICROS_PER_HOUR)
        }
        (Minute, Minute) => {
            if !is_digits_range(rest, 1, 12) {
                return Err(unmatched());
            }
            let v: i64 = rest.parse().map_err(|_| parsing_err())?;
            if v > MAX_MINUTE {
                return Err(parsing_err());
            }
            Ok(sign * v * MICROS_PER_MINUTE)
        }
        (Second, Second) => {
            let Some((s, frac)) = split_sec_frac(rest, 13) else {
                return Err(unmatched());
            };
            let mut buf = [0u8; 16];
            let signed_sec = if sign < 0 {
                buf[0] = b'-';
                buf[1..1 + s.len()].copy_from_slice(s.as_bytes());
                std::str::from_utf8(&buf[..1 + s.len()]).expect("ascii digits")
            } else {
                s
            };
            // Inside `safeToInterval("day-time", trimmed)` in Spark's castStringToDTInterval:
            parse_second_nano(signed_sec, frac, MIN_SECOND, MAX_SECOND, try_mode)
                .map_err(|_| parsing_err())
        }
        _ => Err(unmatched()),
    }
}

// ---------------------------------------------------------------------------
// Structured Spark errors for interval kernels
// ---------------------------------------------------------------------------

fn interval_overflow_error() -> UdfValueError {
    let spark = SparkErrorSite::new(
        "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
        SparkExceptionKind::Arithmetic,
    )
    .error(vec![]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION".into(),
            sqlstate: Some("22015".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: Vec::new(),
        },
    }
}

fn require_empty_payload(name: &str, payload: &[u8]) -> Result<(), UdfError> {
    if !payload.is_empty() {
        return Err(UdfFatalError::InvalidPayload(format!(
            "{name} expects empty payload, got {} bytes",
            payload.len()
        ))
        .into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Payloads (strictly validated in `restore()`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntervalEndPayload {
    pub end: u8,
}

impl IntervalEndPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize interval end payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("deserialize interval end payload: {e}"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntervalRangePayload {
    pub start: u8,
    pub end: u8,
}

impl IntervalRangePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize interval range payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes)
            .map_err(|e| format!("deserialize interval range payload: {e}"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastStrIntervalPayload {
    pub start: u8,
    pub end: u8,
    pub try_mode: bool,
}

impl CastStrIntervalPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize cast str interval payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes)
            .map_err(|e| format!("deserialize cast str interval payload: {e}"))
    }
}

fn validate_ym_range(start: u8, end: u8) -> Result<(YearMonthField, YearMonthField), UdfError> {
    let s = YearMonthField::from_u8(start).ok_or_else(|| {
        UdfFatalError::InvalidPayload(format!("invalid YearMonth start field: {start}"))
    })?;
    let e = YearMonthField::from_u8(end).ok_or_else(|| {
        UdfFatalError::InvalidPayload(format!("invalid YearMonth end field: {end}"))
    })?;
    if s > e {
        return Err(UdfFatalError::InvalidPayload(format!(
            "YearMonth start field {start} > end field {end}"
        ))
        .into());
    }
    Ok((s, e))
}

fn validate_dt_range(start: u8, end: u8) -> Result<(DayTimeField, DayTimeField), UdfError> {
    let s = DayTimeField::from_u8(start).ok_or_else(|| {
        UdfFatalError::InvalidPayload(format!("invalid DayTime start field: {start}"))
    })?;
    let e = DayTimeField::from_u8(end).ok_or_else(|| {
        UdfFatalError::InvalidPayload(format!("invalid DayTime end field: {end}"))
    })?;
    if s > e {
        return Err(UdfFatalError::InvalidPayload(format!(
            "DayTime start field {start} > end field {end}"
        ))
        .into());
    }
    Ok((s, e))
}

// ---------------------------------------------------------------------------
// 1. spark.make_ym_interval@1
// ---------------------------------------------------------------------------

struct SparkMakeYmIntervalUdf;

impl ScalarUdf for SparkMakeYmIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_ym_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(
                UdfValueError::InvalidArgument("make_ym_interval expects 2 args".into()).into(),
            );
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Int32, DataType::Int32],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        require_empty_payload("make_ym_interval", payload)?;
        if arg_types != [DataType::Int32, DataType::Int32] {
            return Err(UdfFatalError::ContractViolation(
                "make_ym_interval expects (Int32, Int32)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkMakeYmIntervalBound),
        ))
    }
}

struct SparkMakeYmIntervalBound;
impl BoundUdf for SparkMakeYmIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeYmIntervalState))
    }
}

struct SparkMakeYmIntervalState;
impl UdfState for SparkMakeYmIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values: years, nulls: yn }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("make_ym_interval expected Int32 years".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: months, nulls: mn }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("make_ym_interval expected Int32 months".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if yn.as_ref().is_some_and(|b| !b.is_set(i))
                || mn.as_ref().is_some_and(|b| !b.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let total = make_ym_interval_checked(years[i], months[i])
                .ok_or_else(interval_overflow_error)?;
            out.push(total);
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.make_dt_interval@1
// ---------------------------------------------------------------------------

struct SparkMakeDtIntervalUdf;

impl ScalarUdf for SparkMakeDtIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_dt_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 4 {
            return Err(
                UdfValueError::InvalidArgument("make_dt_interval expects 4 args".into()).into(),
            );
        }
        Ok(ResolvedSignature {
            argument_types: vec![
                DataType::Int32,
                DataType::Int32,
                DataType::Int32,
                DataType::Decimal(18, 6),
            ],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        require_empty_payload("make_dt_interval", payload)?;
        if arg_types.len() != 4
            || arg_types[0] != DataType::Int32
            || arg_types[1] != DataType::Int32
            || arg_types[2] != DataType::Int32
            || !matches!(arg_types[3], DataType::Decimal(18, 6))
        {
            return Err(UdfFatalError::ContractViolation(
                "make_dt_interval expects (Int32, Int32, Int32, Decimal(18, 6))".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkMakeDtIntervalBound),
        ))
    }
}

struct SparkMakeDtIntervalBound;
impl BoundUdf for SparkMakeDtIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeDtIntervalState))
    }
}

struct SparkMakeDtIntervalState;
impl UdfState for SparkMakeDtIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values: days, nulls: dn }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("make_dt_interval expected Int32 days".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: hours, nulls: hn }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("make_dt_interval expected Int32 hours".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: mins, nulls: mn }) = &batch.args()[2] else {
            return Err(UdfFatalError::ContractViolation("make_dt_interval expected Int32 mins".into()).into());
        };
        let secs = flat_decimal_slice(&batch.args()[3], n)?;
        let sn = match &batch.args()[3] {
            Vector::Flat(f) => f.nulls(),
            _ => None,
        };

        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if dn.as_ref().is_some_and(|b| !b.is_set(i))
                || hn.as_ref().is_some_and(|b| !b.is_set(i))
                || mn.as_ref().is_some_and(|b| !b.is_set(i))
                || sn.is_some_and(|b| !b.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            // Exact Spark `IntervalUtils.makeDayTimeInterval` addition order:
            // secs -> + days -> + hours -> + mins.
            let mut micros =
                i64::try_from(secs.get(i)).map_err(|_| interval_overflow_error())?;
            let d_us = i64::from(days[i])
                .checked_mul(MICROS_PER_DAY)
                .ok_or_else(interval_overflow_error)?;
            micros = micros.checked_add(d_us).ok_or_else(interval_overflow_error)?;
            let h_us = i64::from(hours[i])
                .checked_mul(MICROS_PER_HOUR)
                .ok_or_else(interval_overflow_error)?;
            micros = micros.checked_add(h_us).ok_or_else(interval_overflow_error)?;
            let m_us = i64::from(mins[i])
                .checked_mul(MICROS_PER_MINUTE)
                .ok_or_else(interval_overflow_error)?;
            micros = micros.checked_add(m_us).ok_or_else(interval_overflow_error)?;
            out.push(micros);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 3 & 4. spark.negate_ym_interval@1 & spark.negate_dt_interval@1
// ---------------------------------------------------------------------------

struct SparkNegateYmIntervalUdf;
impl ScalarUdf for SparkNegateYmIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "negate_ym_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("negate_ym_interval expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int32] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        require_empty_payload("negate_ym_interval", payload)?;
        if arg_types != [DataType::Int32] {
            return Err(UdfFatalError::ContractViolation("negate_ym_interval expects Int32".into()).into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkNegateYmIntervalBound),
        ))
    }
}
struct SparkNegateYmIntervalBound;
impl BoundUdf for SparkNegateYmIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkNegateYmIntervalState))
    }
}
struct SparkNegateYmIntervalState;
impl UdfState for SparkNegateYmIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("negate_ym_interval expected Int32".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.push(0);
            } else {
                out.push(values[i].checked_neg().ok_or_else(interval_overflow_error)?);
            }
        }
        Ok(Vector::Flat(FlatVector::Int32 { values: out.freeze(), nulls: nulls.clone() }))
    }
}

struct SparkNegateDtIntervalUdf;
impl ScalarUdf for SparkNegateDtIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "negate_dt_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("negate_dt_interval expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        require_empty_payload("negate_dt_interval", payload)?;
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("negate_dt_interval expects Int64".into()).into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkNegateDtIntervalBound),
        ))
    }
}
struct SparkNegateDtIntervalBound;
impl BoundUdf for SparkNegateDtIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkNegateDtIntervalState))
    }
}
struct SparkNegateDtIntervalState;
impl UdfState for SparkNegateDtIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int64 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("negate_dt_interval expected Int64".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.push(0);
            } else {
                out.push(values[i].checked_neg().ok_or_else(interval_overflow_error)?);
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 { values: out.freeze(), nulls: nulls.clone() }))
    }
}

// ---------------------------------------------------------------------------
// 5 & 6. spark.cast_ym_to_ym@1 & spark.cast_dt_to_dt@1 (endField truncation)
// ---------------------------------------------------------------------------

struct SparkCastYmToYmUdf;
impl ScalarUdf for SparkCastYmToYmUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_ym_to_ym", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_ym_to_ym expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int32] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int32] {
            return Err(UdfFatalError::ContractViolation("cast_ym_to_ym expects Int32".into()).into());
        }
        let cfg = IntervalEndPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let end = YearMonthField::from_u8(cfg.end).ok_or_else(|| {
            UdfFatalError::InvalidPayload(format!("invalid YearMonth end field: {}", cfg.end))
        })?;
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastYmToYmBound { end }),
        ))
    }
}
struct SparkCastYmToYmBound {
    end: YearMonthField,
}
impl BoundUdf for SparkCastYmToYmBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastYmToYmState { end: self.end }))
    }
}
struct SparkCastYmToYmState {
    end: YearMonthField,
}
impl UdfState for SparkCastYmToYmState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("cast_ym_to_ym expected Int32".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.push(0);
            } else {
                out.push(truncate_ym(values[i], self.end));
            }
        }
        Ok(Vector::Flat(FlatVector::Int32 { values: out.freeze(), nulls: nulls.clone() }))
    }
}

struct SparkCastDtToDtUdf;
impl ScalarUdf for SparkCastDtToDtUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_dt_to_dt", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_dt_to_dt expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("cast_dt_to_dt expects Int64".into()).into());
        }
        let cfg = IntervalEndPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let end = DayTimeField::from_u8(cfg.end).ok_or_else(|| {
            UdfFatalError::InvalidPayload(format!("invalid DayTime end field: {}", cfg.end))
        })?;
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastDtToDtBound { end }),
        ))
    }
}
struct SparkCastDtToDtBound {
    end: DayTimeField,
}
impl BoundUdf for SparkCastDtToDtBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastDtToDtState { end: self.end }))
    }
}
struct SparkCastDtToDtState {
    end: DayTimeField,
}
impl UdfState for SparkCastDtToDtState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int64 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("cast_dt_to_dt expected Int64".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.push(0);
            } else {
                out.push(truncate_dt(values[i], self.end));
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 { values: out.freeze(), nulls: nulls.clone() }))
    }
}

// ---------------------------------------------------------------------------
// 7 & 8. spark.cast_ym_to_str@1 & spark.cast_dt_to_str@1
// ---------------------------------------------------------------------------

struct SparkCastYmToStrUdf;
impl ScalarUdf for SparkCastYmToStrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_ym_to_str", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_ym_to_str expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int32] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int32] {
            return Err(UdfFatalError::ContractViolation("cast_ym_to_str expects Int32".into()).into());
        }
        let cfg = IntervalRangePayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let (start, end) = validate_ym_range(cfg.start, cfg.end)?;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastYmToStrBound { start, end }),
        ))
    }
}
struct SparkCastYmToStrBound {
    start: YearMonthField,
    end: YearMonthField,
}
impl BoundUdf for SparkCastYmToStrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastYmToStrState { start: self.start, end: self.end }))
    }
}
struct SparkCastYmToStrState {
    start: YearMonthField,
    end: YearMonthField,
}
impl UdfState for SparkCastYmToStrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("cast_ym_to_str expected Int32".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.append_null();
            } else {
                let s = format_ym_ansi(values[i], self.start, self.end);
                out.try_append_str(&s)
                    .map_err(|e| UdfFatalError::ResourceExhausted(format!("{e:?}")))?;
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

struct SparkCastDtToStrUdf;
impl ScalarUdf for SparkCastDtToStrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_dt_to_str", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_dt_to_str expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("cast_dt_to_str expects Int64".into()).into());
        }
        let cfg = IntervalRangePayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let (start, end) = validate_dt_range(cfg.start, cfg.end)?;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastDtToStrBound { start, end }),
        ))
    }
}
struct SparkCastDtToStrBound {
    start: DayTimeField,
    end: DayTimeField,
}
impl BoundUdf for SparkCastDtToStrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastDtToStrState { start: self.start, end: self.end }))
    }
}
struct SparkCastDtToStrState {
    start: DayTimeField,
    end: DayTimeField,
}
impl UdfState for SparkCastDtToStrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int64 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("cast_dt_to_str expected Int64".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.append_null();
            } else {
                let s = format_dt_ansi(values[i], self.start, self.end);
                out.try_append_str(&s)
                    .map_err(|e| UdfFatalError::ResourceExhausted(format!("{e:?}")))?;
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 9 & 10. spark.cast_str_to_ym@1 & spark.cast_str_to_dt@1
// ---------------------------------------------------------------------------

struct SparkCastStrToYmUdf;
impl ScalarUdf for SparkCastStrToYmUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_ym", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_str_to_ym expects 1 arg".into()).into());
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
            return Err(UdfFatalError::ContractViolation("cast_str_to_ym expects Utf8".into()).into());
        }
        let cfg = CastStrIntervalPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let (start, end) = validate_ym_range(cfg.start, cfg.end)?;
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastStrToYmBound {
                start,
                end,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}
struct SparkCastStrToYmBound {
    start: YearMonthField,
    end: YearMonthField,
    try_mode: bool,
}
impl BoundUdf for SparkCastStrToYmBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToYmState {
            start: self.start,
            end: self.end,
            try_mode: self.try_mode,
        }))
    }
}
struct SparkCastStrToYmState {
    start: YearMonthField,
    end: YearMonthField,
    try_mode: bool,
}
impl UdfState for SparkCastStrToYmState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("cast_str_to_ym expected flat Utf8".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = views[i].as_str(buffers);
            if self.try_mode {
                match try_cast_string_to_ym_interval(s, self.start, self.end) {
                    Some(m) => out.push(m),
                    None => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                }
            } else {
                match cast_string_to_ym_interval(s, self.start, self.end) {
                    Ok(m) => out.push(m),
                    Err(e) => return Err(e.into_udf_error().into()),
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

struct SparkCastStrToDtUdf;
impl ScalarUdf for SparkCastStrToDtUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_dt", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_str_to_dt expects 1 arg".into()).into());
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
            return Err(UdfFatalError::ContractViolation("cast_str_to_dt expects Utf8".into()).into());
        }
        let cfg = CastStrIntervalPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let (start, end) = validate_dt_range(cfg.start, cfg.end)?;
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastStrToDtBound {
                start,
                end,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}
struct SparkCastStrToDtBound {
    start: DayTimeField,
    end: DayTimeField,
    try_mode: bool,
}
impl BoundUdf for SparkCastStrToDtBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToDtState {
            start: self.start,
            end: self.end,
            try_mode: self.try_mode,
        }))
    }
}
struct SparkCastStrToDtState {
    start: DayTimeField,
    end: DayTimeField,
    try_mode: bool,
}
impl UdfState for SparkCastStrToDtState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("cast_str_to_dt expected flat Utf8".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = views[i].as_str(buffers);
            if self.try_mode {
                match try_cast_string_to_dt_interval(s, self.start, self.end) {
                    Some(us) => out.push(us),
                    None => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                }
            } else {
                match cast_string_to_dt_interval(s, self.start, self.end) {
                    Ok(us) => out.push(us),
                    Err(e) => return Err(e.into_udf_error().into()),
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_validation_rejects_corrupt_and_inverted_fields() {
        let u = SparkCastYmToStrUdf;
        assert!(u.restore(&[DataType::Int32], b"not-json").is_err());
        let bad_ym = IntervalRangePayload { start: 1, end: 0 }.encode().unwrap();
        assert!(u.restore(&[DataType::Int32], &bad_ym).is_err());
        let oob_ym = IntervalRangePayload { start: 0, end: 2 }.encode().unwrap();
        assert!(u.restore(&[DataType::Int32], &oob_ym).is_err());

        let d = SparkCastDtToStrUdf;
        let bad_dt = IntervalRangePayload { start: 3, end: 1 }.encode().unwrap();
        assert!(d.restore(&[DataType::Int64], &bad_dt).is_err());
        let oob_dt = IntervalRangePayload { start: 0, end: 4 }.encode().unwrap();
        assert!(d.restore(&[DataType::Int64], &oob_dt).is_err());

        let m = SparkMakeYmIntervalUdf;
        assert!(m.restore(&[DataType::Int32, DataType::Int32], b"junk").is_err());
    }

    #[test]
    fn truncate_handles_min_boundaries() {
        assert_eq!(truncate_ym(i32::MIN, YearMonthField::Year), -2_147_483_640);
        assert_eq!(truncate_ym(-17, YearMonthField::Year), -12);
        assert_eq!(truncate_ym(17, YearMonthField::Year), 12);
        assert_eq!(truncate_dt(i64::MIN, DayTimeField::Day), -106_751_991 * MICROS_PER_DAY);
        assert_eq!(truncate_dt(-90_000_000, DayTimeField::Minute), -60_000_000);
    }

    #[test]
    fn string_to_interval_extremes() {
        let c = string_to_interval(" -2147483648 months").unwrap();
        assert_eq!(c.months, i32::MIN);
        let c2 = string_to_interval("interval 2 weeks 2 days 1 hour 3 minutes 2 seconds 100 millisecond 200 microseconds").unwrap();
        assert_eq!(get_duration_micros(c2).unwrap(), 16 * MICROS_PER_DAY + MICROS_PER_HOUR + 3 * MICROS_PER_MINUTE + 2 * MICROS_PER_SECOND + 100_200);
        assert!(matches!(
            string_to_interval(" 10 nanoseconds"),
            Err(IntervalParseErr::SparkIllegalArgument { condition: "INVALID_INTERVAL_FORMAT.INVALID_UNIT", .. })
        ));
    }

    #[test]
    fn make_ym_checked_matches_spark_i32_intermediate_overflow() {
        assert_eq!(make_ym_interval_checked(178_956_971, -5), None);
        assert_eq!(make_ym_interval_checked(-178_956_971, 4), None);
        assert_eq!(make_ym_interval_checked(178_956_971, -11), None);
        assert_eq!(make_ym_interval_checked(178_956_970, 7), Some(i32::MAX));
        assert_eq!(make_ym_interval_checked(-178_956_970, -8), Some(i32::MIN));
    }

    #[test]
    fn utf8_multibyte_boundaries_never_panic() {
        for s in ["1234567€", "12345678€", "€123456789", "interval€", "1 €", "1€", "€"] {
            assert_eq!(try_cast_string_to_ym_interval(s, YearMonthField::Month, YearMonthField::Month), None);
            assert_eq!(try_cast_string_to_dt_interval(s, DayTimeField::Day, DayTimeField::Day), None);
            assert!(cast_string_to_ym_interval(s, YearMonthField::Month, YearMonthField::Month).is_err());
            assert!(cast_string_to_dt_interval(s, DayTimeField::Day, DayTimeField::Day).is_err());
            assert!(string_to_interval(s).is_err());
        }
    }

    #[test]
    fn malformed_long_strings_bounded_without_oom() {
        let colons = ":".repeat(100_000);
        assert_eq!(try_cast_string_to_dt_interval(&colons, DayTimeField::Hour, DayTimeField::Second), None);
        let day_colons = format!("1 {colons}");
        assert_eq!(try_cast_string_to_dt_interval(&day_colons, DayTimeField::Day, DayTimeField::Second), None);
        let words = format!("INTERVAL '1' {}", "a ".repeat(100_000));
        assert_eq!(try_cast_string_to_ym_interval(&words, YearMonthField::Year, YearMonthField::Month), None);
        assert_eq!(try_cast_string_to_dt_interval(&words, DayTimeField::Day, DayTimeField::Second), None);
    }

    #[test]
    fn whitespace_del_nbsp_and_negative_subsecond() {
        assert_eq!(
            cast_string_to_ym_interval("1-2\x7f", YearMonthField::Year, YearMonthField::Month).unwrap(),
            14
        );
        assert_eq!(
            try_cast_string_to_dt_interval("INTERVAL\u{00a0}'1'\u{00a0}DAY", DayTimeField::Day, DayTimeField::Day),
            None
        );
        assert_eq!(
            cast_string_to_dt_interval("-0.5", DayTimeField::Second, DayTimeField::Second).unwrap(),
            -500_000
        );
    }
}
