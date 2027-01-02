//! Spark 4.3.0 ANSI INTERVAL (`YearMonthInterval` & `DayTimeInterval`) parsers,
//! truncation helpers, vectorized scalar UDF kernels, and aggregate UDAFs:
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
//! - `spark.interval_add@1`
//! - `spark.interval_sub@1`
//! - `spark.interval_mul@1`
//! - `spark.interval_div@1`
//! - `spark.interval_int_div@1`
//! - `spark.interval_abs@1`
//! - `spark.cast_num_to_interval@1`
//! - `spark.cast_interval_to_num@1`
//! - `spark.interval_sum@1` (ExternalAggregate)
//! - `spark.interval_avg@1` (ExternalAggregate)

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    AggregateFacts, AggregateUdf, BoundAggregate, BoundUdf, DriverContext, EvalContext,
    FunctionError, FunctionId, GroupsAccumulator, NullHandling, ResolveRequest, ResolvedSignature,
    ScalarBatch, ScalarUdf, StateField, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{ExternalScalarRef, Fallibility, Volatility};
use goose_types::DataType;
use goose_value::ScalarValue;
use goose_vector::{
    AlignedBuffer, FlatVector, MutableBitmap, MutableBuffer, SelectivityVector, StringViewBuilder,
    Vector,
};
use serde::{Deserialize, Serialize};

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::agg::SparkAggMode;
use super::decimal::{MAX_DECIMAL_U128, U512};
use super::raise_error::decimal_str_param;
use super::vec_util::{bool_flat_vector, flat_decimal_slice};
use super::{KERNEL_VERSION, SPARK_NAMESPACE, float_name};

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

pub(super) fn format_ym_ansi(months: i32, start: YearMonthField, end: YearMonthField) -> String {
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

pub(super) fn format_dt_ansi(micros: i64, start: DayTimeField, end: DayTimeField) -> String {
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
    builder.register_scalar(Arc::new(SparkIntervalAddUdf))?;
    builder.register_scalar(Arc::new(SparkIntervalSubUdf))?;
    builder.register_scalar(Arc::new(SparkIntervalMulUdf))?;
    builder.register_scalar(Arc::new(SparkIntervalDivUdf))?;
    builder.register_scalar(Arc::new(SparkIntervalIntDivUdf))?;
    builder.register_scalar(Arc::new(SparkIntervalAbsUdf))?;
    builder.register_scalar(Arc::new(SparkCastNumToIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkCastIntervalToNumUdf))?;
    builder.register_aggregate(Arc::new(SparkIntervalSumUdf))?;
    builder.register_aggregate(Arc::new(SparkIntervalAvgUdf))?;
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

    // `UTF8String.toLowerCase` is Java's Unicode `String.toLowerCase` once the text is not
    // pure ASCII: KELVIN SIGN (U+212A) becomes `k`, so `1 wee\u{212A}` is a week, while
    // U+0130 becomes `i` plus a combining dot and matches no unit.
    let trimmed = trim_all_ascii(input).to_lowercase();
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

pub(super) fn interval_overflow_error() -> UdfValueError {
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

// ---------------------------------------------------------------------------
// ANSI INTERVAL Arithmetic, Cast & Aggregate Payloads, Math Helpers & Kernels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalFamily {
    YearMonth,
    DayTime,
}

impl IntervalFamily {
    #[inline]
    fn phys_type(self) -> DataType {
        match self {
            Self::YearMonth => DataType::Int32,
            Self::DayTime => DataType::Int64,
        }
    }
}

pub(super) fn encode_bounded<T: Serialize>(v: &T, label: &str) -> Result<Vec<u8>, String> {
    let bytes = serde_json::to_vec(v).map_err(|e| format!("serialize {label}: {e}"))?;
    if bytes.len() > ExternalScalarRef::MAX_PAYLOAD_BYTES {
        return Err(format!(
            "{label} size {} exceeds maximum {}",
            bytes.len(),
            ExternalScalarRef::MAX_PAYLOAD_BYTES
        ));
    }
    Ok(bytes)
}

pub(super) fn decode_bounded<T: for<'de> Deserialize<'de>>(bytes: &[u8], label: &str) -> Result<T, UdfError> {
    if bytes.len() > ExternalScalarRef::MAX_PAYLOAD_BYTES {
        return Err(UdfFatalError::InvalidPayload(format!(
            "{label} size {} exceeds maximum {}",
            bytes.len(),
            ExternalScalarRef::MAX_PAYLOAD_BYTES
        ))
        .into());
    }
    serde_json::from_slice(bytes)
        .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(format!("invalid {label}: {e}"))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalArithPayload {
    pub family: IntervalFamily,
    pub try_mode: bool,
}

impl IntervalArithPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "interval arith payload")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalIntDivPayload {
    pub family: IntervalFamily,
    pub ansi: bool,
}

impl IntervalIntDivPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "interval int div payload")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalFamilyPayload {
    pub family: IntervalFamily,
}

impl IntervalFamilyPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "interval family payload")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CastNumToIntervalPayload {
    pub family: IntervalFamily,
    pub start: u8,
    pub end: u8,
    pub try_mode: bool,
}

impl CastNumToIntervalPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "cast num to interval payload")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum IntervalNumTarget {
    // Empty struct variants (not unit variants): serde's internally tagged unit
    // visitor ignores extra map entries, defeating `deny_unknown_fields`.
    Byte {},
    Short {},
    Int {},
    Long {},
    Decimal { precision: u8, scale: i8 },
}

impl IntervalNumTarget {
    fn phys_type(self) -> DataType {
        match self {
            Self::Byte {} => DataType::Int8,
            Self::Short {} => DataType::Int16,
            Self::Int {} => DataType::Int32,
            Self::Long {} => DataType::Int64,
            Self::Decimal { precision, scale } => DataType::Decimal(precision, scale),
        }
    }

    fn sql_type(self) -> String {
        match self {
            Self::Byte {} => "\"TINYINT\"".into(),
            Self::Short {} => "\"SMALLINT\"".into(),
            Self::Int {} => "\"INT\"".into(),
            Self::Long {} => "\"BIGINT\"".into(),
            Self::Decimal { precision, scale } => format!("\"DECIMAL({precision},{scale})\""),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CastIntervalToNumPayload {
    pub family: IntervalFamily,
    pub start: u8,
    pub end: u8,
    pub target: IntervalNumTarget,
    pub try_mode: bool,
}

impl CastIntervalToNumPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "cast interval to num payload")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkIntervalAggPayload {
    pub mode: SparkAggMode,
    pub family: IntervalFamily,
}

impl SparkIntervalAggPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "interval agg payload")
    }
}

// ---------------------------------------------------------------------------
// Spark 4.3.0 structured error helpers for interval arithmetic/casts/aggregates
// ---------------------------------------------------------------------------

fn spark_structured_err(
    code: ErrorCode,
    condition: &'static str,
    kind: SparkExceptionKind,
    params: Vec<String>,
) -> UdfValueError {
    let spark = SparkErrorSite::new(condition, kind).error(params);
    UdfValueError::Structured {
        code,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: condition.into(),
            sqlstate: spark.sql_state.map(Into::into),
            exception_kind: Some(kind.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn interval_overflow_with_suggestion(function_name: &str) -> UdfValueError {
    spark_structured_err(
        ErrorCode::Overflow,
        "INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION",
        SparkExceptionKind::Arithmetic,
        vec![function_name.into()],
    )
}

fn interval_divided_by_zero_error() -> UdfValueError {
    spark_structured_err(
        ErrorCode::DivisionByZero,
        "INTERVAL_DIVIDED_BY_ZERO",
        SparkExceptionKind::Arithmetic,
        vec![],
    )
}

fn divide_by_zero_error() -> UdfValueError {
    spark_structured_err(
        ErrorCode::DivisionByZero,
        "DIVIDE_BY_ZERO",
        SparkExceptionKind::Arithmetic,
        vec![ANSI.into()],
    )
}

fn interval_div_overflow_error() -> UdfValueError {
    spark_structured_err(
        ErrorCode::Overflow,
        "ARITHMETIC_OVERFLOW",
        SparkExceptionKind::Arithmetic,
        vec![
            "Overflow in integral divide".into(),
            " Use 'try_divide' to tolerate overflow and return NULL instead.".into(),
            ANSI.into(),
        ],
    )
}

pub(super) fn plain_arithmetic_error(msg: impl Into<String>) -> UdfValueError {
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: msg.into(),
        detail: UserErrorDetail {
            error_class: String::new(),
            sqlstate: None,
            exception_kind: Some(SparkExceptionKind::PlainArithmetic.wire_name().into()),
            parameters: Vec::new(),
        },
    }
}

fn abs_overflow_error() -> UdfValueError {
    spark_structured_err(
        ErrorCode::Overflow,
        "ARITHMETIC_OVERFLOW",
        SparkExceptionKind::Arithmetic,
        vec!["overflow".into(), String::new(), ANSI.into()],
    )
}

fn avg_count_overflow_error() -> UdfValueError {
    spark_structured_err(
        ErrorCode::Overflow,
        "ARITHMETIC_OVERFLOW",
        SparkExceptionKind::Arithmetic,
        vec![
            "long overflow".into(),
            " Use 'try_add' to tolerate overflow and return NULL instead.".into(),
            ANSI.into(),
        ],
    )
}

fn cast_overflow_error(value: String, source_type: String, target_type: String) -> UdfValueError {
    spark_structured_err(
        ErrorCode::Overflow,
        "CAST_OVERFLOW",
        SparkExceptionKind::Arithmetic,
        vec![value, source_type, target_type, ANSI.into()],
    )
}

fn numeric_out_of_range_error(value: String, precision: u8, scale: i8) -> UdfValueError {
    spark_structured_err(
        ErrorCode::Overflow,
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        SparkExceptionKind::Arithmetic,
        vec![value, precision.to_string(), scale.to_string(), ANSI.into()],
    )
}

fn ym_sql_type_quoted(start: YearMonthField, end: YearMonthField) -> String {
    let s = start.as_str().to_ascii_uppercase();
    let e = end.as_str().to_ascii_uppercase();
    if start == end {
        format!("\"INTERVAL {s}\"")
    } else {
        format!("\"INTERVAL {s} TO {e}\"")
    }
}

fn dt_sql_type_quoted(start: DayTimeField, end: DayTimeField) -> String {
    let s = start.as_str().to_ascii_uppercase();
    let e = end.as_str().to_ascii_uppercase();
    if start == end {
        format!("\"INTERVAL {s}\"")
    } else {
        format!("\"INTERVAL {s} TO {e}\"")
    }
}

#[inline]
fn dt_unit_micros(end: DayTimeField) -> i64 {
    match end {
        DayTimeField::Day => MICROS_PER_DAY,
        DayTimeField::Hour => MICROS_PER_HOUR,
        DayTimeField::Minute => MICROS_PER_MINUTE,
        DayTimeField::Second => MICROS_PER_SECOND,
    }
}

// ---------------------------------------------------------------------------
// Shared pure math & rounding primitives (Spark 4.3.0 exact contracts)
// ---------------------------------------------------------------------------

/// Exact signed integer division `num / den` with `RoundingMode.HALF_UP` (half away from zero).
/// Precondition: `den != 0`. Shared by `DivideYMInterval`, `DivideDTInterval`, and interval `AVG`.
#[inline]
pub fn div_i128_half_up(num: i128, den: i128) -> i128 {
    debug_assert!(den != 0);
    let a = num.unsigned_abs();
    let b = den.unsigned_abs();
    let mut q = a / b;
    let r = a % b;
    // Equivalent to `2 * r >= b` without risking u128 overflow.
    if r >= b - r {
        q += 1;
    }
    if q == 0 {
        0
    } else if (num < 0) ^ (den < 0) {
        -(q as i128)
    } else {
        q as i128
    }
}

/// Exact Guava `DoubleMath.roundToInt(x, RoundingMode.HALF_UP)`.
#[inline]
pub fn guava_round_to_i32_half_up(x: f64) -> Result<i32, UdfValueError> {
    if !x.is_finite() {
        return Err(plain_arithmetic_error("input is infinite or NaN"));
    }
    let z = x.round_ties_even();
    let rounded = if (x - z).abs() == 0.5 {
        x + 0.5_f64.copysign(x)
    } else {
        z
    };
    const MIN_I32: f64 = -2_147_483_648.0;
    const MAX_I32: f64 = 2_147_483_647.0;
    if (MIN_I32..=MAX_I32).contains(&rounded) {
        Ok(rounded as i32)
    } else {
        Err(plain_arithmetic_error(format!(
            "rounded value is out of range for input {} and rounding mode HALF_UP",
            float_name(x, format!("{x:?}"), format!("{x:e}"))
        )))
    }
}

/// Exact Guava `DoubleMath.roundToLong(x, RoundingMode.HALF_UP)`.
#[inline]
pub fn guava_round_to_i64_half_up(x: f64) -> Result<i64, UdfValueError> {
    if !x.is_finite() {
        return Err(plain_arithmetic_error("input is infinite or NaN"));
    }
    let z = x.round_ties_even();
    let rounded = if (x - z).abs() == 0.5 {
        x + 0.5_f64.copysign(x)
    } else {
        z
    };
    const MIN_I64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact in f64)
    const MAX_I64_EXCL: f64 = 9_223_372_036_854_775_808.0; // +2^63 (exact in f64)
    if (MIN_I64..MAX_I64_EXCL).contains(&rounded) {
        Ok(rounded as i64)
    } else {
        Err(plain_arithmetic_error(format!(
            "rounded value is out of range for input {} and rounding mode HALF_UP",
            float_name(x, format!("{x:?}"), format!("{x:e}"))
        )))
    }
}

#[inline]
fn signed_u128_to_i32(mag: u128, neg: bool) -> Option<i32> {
    if neg {
        if mag == (1u128 << 31) {
            Some(i32::MIN)
        } else if mag < (1u128 << 31) {
            Some(-(mag as i32))
        } else {
            None
        }
    } else if mag <= i32::MAX as u128 {
        Some(mag as i32)
    } else {
        None
    }
}

#[inline]
fn signed_u128_to_i64(mag: u128, neg: bool) -> Option<i64> {
    if neg {
        if mag == (1u128 << 63) {
            Some(i64::MIN)
        } else if mag < (1u128 << 63) {
            Some(-(mag as i64))
        } else {
            None
        }
    } else if mag <= i64::MAX as u128 {
        Some(mag as i64)
    } else {
        None
    }
}

/// Exact `iv * (d_unscaled * 10^-scale)` rounded with `HALF_UP` to integer magnitude.
/// Matches Spark `((new Decimal).set(iv) * num).toJavaBigDecimal.setScale(0, HALF_UP)`.
pub fn interval_mul_decimal_to_signed_u128(
    iv: i64,
    d_unscaled: i128,
    scale: i8,
) -> (bool, Option<u128>) {
    if iv == 0 || d_unscaled == 0 {
        return (false, Some(0));
    }
    let neg = (iv < 0) ^ (d_unscaled < 0);
    let prod = U512::from_u128(u128::from(iv.unsigned_abs())).mul_u128(d_unscaled.unsigned_abs());
    let mag = if scale > 0 {
        U512::div_round_half_up(prod, U512::pow10(scale as u32))
    } else if scale < 0 {
        prod.mul_pow10((-scale) as u32)
    } else {
        prod
    };
    (neg, mag.to_u128())
}

/// Exact `iv / (d_unscaled * 10^-scale)` rounded with `HALF_UP` to integer magnitude.
/// Precondition: `d_unscaled != 0`.
pub fn interval_div_decimal_to_signed_u128(
    iv: i64,
    d_unscaled: i128,
    scale: i8,
) -> (bool, Option<u128>) {
    debug_assert!(d_unscaled != 0);
    if iv == 0 {
        return (false, Some(0));
    }
    let neg = (iv < 0) ^ (d_unscaled < 0);
    let (num, den) = if scale >= 0 {
        (
            U512::from_u128(u128::from(iv.unsigned_abs())).mul_pow10(scale as u32),
            U512::from_u128(d_unscaled.unsigned_abs()),
        )
    } else {
        (
            U512::from_u128(u128::from(iv.unsigned_abs())),
            U512::from_u128(d_unscaled.unsigned_abs()).mul_pow10((-scale) as u32),
        )
    };
    let mag = U512::div_round_half_up(num, den);
    (neg, mag.to_u128())
}

/// Exact Scala `BigDecimal(DECIMAL128)` multiplication by `unit` (34-digit `HALF_EVEN`)
/// followed by `setScale(0, HALF_UP)`, matching Spark `IntervalUtils.decimalToYearMonthInterval`
/// and `decimalToDayTimeInterval`.
pub fn decimal128_mul_then_half_up_to_signed_u128(
    d_unscaled: i128,
    scale: i8,
    unit: u64,
) -> (bool, Option<u128>) {
    if d_unscaled == 0 {
        return (false, Some(0));
    }
    let neg = d_unscaled < 0;
    let mut eff_s = i32::from(scale);
    let mut val = U512::from_u128(d_unscaled.unsigned_abs());
    if unit > 1 {
        val = val.mul_u64(unit);
        let digits = val.decimal_digits();
        if digits > 34 {
            let drop = digits - 34;
            val = U512::div_round_half_even(val, U512::pow10(drop));
            eff_s -= drop as i32;
            if val.decimal_digits() > 34 {
                let (q, _) = val.div_rem_u64(10);
                val = q;
                eff_s -= 1;
            }
        }
    }
    let mag = if eff_s > 0 {
        if eff_s > 80 {
            U512::ZERO
        } else {
            U512::div_round_half_up(val, U512::pow10(eff_s as u32))
        }
    } else if eff_s < 0 {
        if -eff_s > 38 {
            return (neg, None);
        }
        val.mul_pow10((-eff_s) as u32)
    } else {
        val
    };
    (neg, mag.to_u128())
}

/// Rescales an intermediate signed decimal `(raw, src_scale)` to `Decimal(out_p, out_s)`
/// with `HALF_UP` rounding and range checking.
fn rescale_decimal_half_up(raw: i128, src_scale: i8, out_p: u8, out_s: i8) -> Option<i128> {
    if out_p == 0 || out_p > 38 || out_s < 0 || out_s > out_p as i8 {
        return None;
    }
    if raw == 0 {
        return Some(0);
    }
    let neg = raw < 0;
    let limit = MAX_DECIMAL_U128[usize::from(out_p)];
    let shift = i32::from(out_s) - i32::from(src_scale);
    let mag = if shift >= 0 {
        if shift > 38 {
            return None;
        }
        U512::from_u128(raw.unsigned_abs()).mul_pow10(shift as u32)
    } else {
        U512::div_round_half_up(
            U512::from_u128(raw.unsigned_abs()),
            U512::pow10((-shift) as u32),
        )
    };
    let u = mag.to_u128()?;
    if u > limit {
        return None;
    }
    let v = u as i128;
    Some(if neg && v != 0 { -v } else { v })
}

fn validate_decimal_type(p: u8, s: i8) -> Result<(), UdfError> {
    if !(1..=38).contains(&p) || s < -38 || s > p as i8 {
        return Err(UdfFatalError::InvalidPayload(format!(
            "invalid Decimal({p}, {s}) in interval kernel"
        ))
        .into());
    }
    Ok(())
}

fn is_supported_scale_rhs(dt: &DataType) -> Result<(), UdfError> {
    match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Float32
        | DataType::Float64 => Ok(()),
        DataType::Decimal(p, s) => validate_decimal_type(*p, *s),
        other => Err(UdfFatalError::ContractViolation(format!(
            "interval mul/div unsupported numeric operand type {other}"
        ))
        .into()),
    }
}

fn decimal_nulls(v: &Vector) -> Option<&goose_vector::Bitmap> {
    match v {
        Vector::Flat(FlatVector::Decimal128 { nulls, .. })
        | Vector::Flat(FlatVector::Int64 { nulls, .. }) => nulls.as_ref(),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 11 & 12. spark.interval_add@1 & spark.interval_sub@1
// ---------------------------------------------------------------------------

struct SparkIntervalAddUdf;
impl ScalarUdf for SparkIntervalAddUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_add", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("interval_add expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: IntervalArithPayload = decode_bounded(payload, "interval_add payload")?;
        let phys = cfg.family.phys_type();
        if arg_types != [phys.clone(), phys.clone()] {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_add {:?} expects ({phys}, {phys}), got {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: phys,
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkIntervalAddSubBound {
                family: cfg.family,
                is_sub: false,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}

struct SparkIntervalSubUdf;
impl ScalarUdf for SparkIntervalSubUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_sub", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("interval_sub expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: IntervalArithPayload = decode_bounded(payload, "interval_sub payload")?;
        let phys = cfg.family.phys_type();
        if arg_types != [phys.clone(), phys.clone()] {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_sub {:?} expects ({phys}, {phys}), got {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: phys,
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkIntervalAddSubBound {
                family: cfg.family,
                is_sub: true,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}

struct SparkIntervalAddSubBound {
    family: IntervalFamily,
    is_sub: bool,
    try_mode: bool,
}
impl BoundUdf for SparkIntervalAddSubBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkIntervalAddSubState {
            family: self.family,
            is_sub: self.is_sub,
            try_mode: self.try_mode,
        }))
    }
}
struct SparkIntervalAddSubState {
    family: IntervalFamily,
    is_sub: bool,
    try_mode: bool,
}
impl UdfState for SparkIntervalAddSubState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let suggest = if self.is_sub { "`try_subtract`" } else { "`try_add`" };
        match self.family {
            IntervalFamily::YearMonth => {
                let (
                    Vector::Flat(FlatVector::Int32 { values: lv, nulls: ln }),
                    Vector::Flat(FlatVector::Int32 { values: rv, nulls: rn }),
                ) = (&batch.args()[0], &batch.args()[1])
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval add/sub YM expects flat Int32".into(),
                    )
                    .into());
                };
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    if ln.as_ref().is_some_and(|b| !b.is_set(i))
                        || rn.as_ref().is_some_and(|b| !b.is_set(i))
                    {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let res = if self.is_sub {
                        lv[i].checked_sub(rv[i])
                    } else {
                        lv[i].checked_add(rv[i])
                    };
                    match res {
                        Some(v) => out.push(v),
                        None if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        None => return Err(interval_overflow_with_suggestion(suggest).into()),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalFamily::DayTime => {
                let (
                    Vector::Flat(FlatVector::Int64 { values: lv, nulls: ln }),
                    Vector::Flat(FlatVector::Int64 { values: rv, nulls: rn }),
                ) = (&batch.args()[0], &batch.args()[1])
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval add/sub DT expects flat Int64".into(),
                    )
                    .into());
                };
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    if ln.as_ref().is_some_and(|b| !b.is_set(i))
                        || rn.as_ref().is_some_and(|b| !b.is_set(i))
                    {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let res = if self.is_sub {
                        lv[i].checked_sub(rv[i])
                    } else {
                        lv[i].checked_add(rv[i])
                    };
                    match res {
                        Some(v) => out.push(v),
                        None if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        None => return Err(interval_overflow_with_suggestion(suggest).into()),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 13 & 14. spark.interval_mul@1 & spark.interval_div@1
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum ScaleRhsKind {
    Int8,
    Int16,
    Int32,
    Int64,
    Float32,
    Float64,
    Decimal { scale: i8 },
}

impl ScaleRhsKind {
    fn from_data_type(dt: &DataType) -> Result<Self, UdfError> {
        is_supported_scale_rhs(dt)?;
        Ok(match dt {
            DataType::Int8 => Self::Int8,
            DataType::Int16 => Self::Int16,
            DataType::Int32 => Self::Int32,
            DataType::Int64 => Self::Int64,
            DataType::Float32 => Self::Float32,
            DataType::Float64 => Self::Float64,
            DataType::Decimal(_, s) => Self::Decimal { scale: *s },
            _ => unreachable!(),
        })
    }
}

struct SparkIntervalMulUdf;
impl ScalarUdf for SparkIntervalMulUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_mul", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("interval_mul expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: IntervalArithPayload = decode_bounded(payload, "interval_mul payload")?;
        if arg_types.len() != 2 || arg_types[0] != cfg.family.phys_type() {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_mul {:?} unexpected arg types {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        let rhs = ScaleRhsKind::from_data_type(&arg_types[1])?;
        Ok((
            UdfFacts {
                return_type: cfg.family.phys_type(),
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkIntervalScaleBound {
                family: cfg.family,
                rhs,
                is_div: false,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}

struct SparkIntervalDivUdf;
impl ScalarUdf for SparkIntervalDivUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_div", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("interval_div expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: IntervalArithPayload = decode_bounded(payload, "interval_div payload")?;
        if arg_types.len() != 2 || arg_types[0] != cfg.family.phys_type() {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_div {:?} unexpected arg types {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        let rhs = ScaleRhsKind::from_data_type(&arg_types[1])?;
        Ok((
            UdfFacts {
                return_type: cfg.family.phys_type(),
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkIntervalScaleBound {
                family: cfg.family,
                rhs,
                is_div: true,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}

struct SparkIntervalScaleBound {
    family: IntervalFamily,
    rhs: ScaleRhsKind,
    is_div: bool,
    try_mode: bool,
}
impl BoundUdf for SparkIntervalScaleBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkIntervalScaleState {
            family: self.family,
            rhs: self.rhs,
            is_div: self.is_div,
            try_mode: self.try_mode,
        }))
    }
}
struct SparkIntervalScaleState {
    family: IntervalFamily,
    rhs: ScaleRhsKind,
    is_div: bool,
    try_mode: bool,
}

#[inline]
fn eval_ym_scale(
    months: i32,
    rhs: ScaleRhsKind,
    is_div: bool,
    num_int: i64,
    num_f64: f64,
    num_dec: i128,
) -> Result<i32, UdfValueError> {
    if !is_div {
        match rhs {
            ScaleRhsKind::Int8 | ScaleRhsKind::Int16 | ScaleRhsKind::Int32 => months
                .checked_mul(num_int as i32)
                .ok_or_else(|| plain_arithmetic_error("integer overflow")),
            ScaleRhsKind::Int64 => i64::from(months)
                .checked_mul(num_int)
                .ok_or_else(|| plain_arithmetic_error("long overflow"))
                .and_then(|v| {
                    i32::try_from(v).map_err(|_| plain_arithmetic_error("integer overflow"))
                }),
            ScaleRhsKind::Float32 | ScaleRhsKind::Float64 => {
                guava_round_to_i32_half_up(f64::from(months) * num_f64)
            }
            ScaleRhsKind::Decimal { scale } => {
                let (neg, mag) = interval_mul_decimal_to_signed_u128(i64::from(months), num_dec, scale);
                mag.and_then(|m| signed_u128_to_i32(m, neg))
                    .ok_or_else(|| plain_arithmetic_error("Overflow"))
            }
        }
    } else {
        match rhs {
            ScaleRhsKind::Int8 | ScaleRhsKind::Int16 | ScaleRhsKind::Int32 | ScaleRhsKind::Int64 => {
                if num_int == 0 {
                    return Err(interval_divided_by_zero_error());
                }
                if months == i32::MIN && num_int == -1 {
                    return Err(interval_overflow_with_suggestion("`try_divide`"));
                }
                Ok(div_i128_half_up(i128::from(months), i128::from(num_int)) as i32)
            }
            ScaleRhsKind::Float32 | ScaleRhsKind::Float64 => {
                if num_f64 == 0.0 {
                    return Err(interval_divided_by_zero_error());
                }
                guava_round_to_i32_half_up(f64::from(months) / num_f64)
            }
            ScaleRhsKind::Decimal { scale } => {
                if num_dec == 0 {
                    return Err(interval_divided_by_zero_error());
                }
                let (neg, mag) = interval_div_decimal_to_signed_u128(i64::from(months), num_dec, scale);
                mag.and_then(|m| signed_u128_to_i32(m, neg))
                    .ok_or_else(|| plain_arithmetic_error("Overflow"))
            }
        }
    }
}

#[inline]
fn eval_dt_scale(
    micros: i64,
    rhs: ScaleRhsKind,
    is_div: bool,
    num_int: i64,
    num_f64: f64,
    num_dec: i128,
) -> Result<i64, UdfValueError> {
    if !is_div {
        match rhs {
            ScaleRhsKind::Int8 | ScaleRhsKind::Int16 | ScaleRhsKind::Int32 | ScaleRhsKind::Int64 => {
                micros
                    .checked_mul(num_int)
                    .ok_or_else(|| plain_arithmetic_error("long overflow"))
            }
            ScaleRhsKind::Float32 | ScaleRhsKind::Float64 => {
                guava_round_to_i64_half_up((micros as f64) * num_f64)
            }
            ScaleRhsKind::Decimal { scale } => {
                let (neg, mag) = interval_mul_decimal_to_signed_u128(micros, num_dec, scale);
                mag.and_then(|m| signed_u128_to_i64(m, neg))
                    .ok_or_else(|| plain_arithmetic_error("Overflow"))
            }
        }
    } else {
        match rhs {
            ScaleRhsKind::Int8 | ScaleRhsKind::Int16 | ScaleRhsKind::Int32 | ScaleRhsKind::Int64 => {
                if num_int == 0 {
                    return Err(interval_divided_by_zero_error());
                }
                if micros == i64::MIN && num_int == -1 {
                    return Err(interval_overflow_with_suggestion("`try_divide`"));
                }
                Ok(div_i128_half_up(i128::from(micros), i128::from(num_int)) as i64)
            }
            ScaleRhsKind::Float32 | ScaleRhsKind::Float64 => {
                if num_f64 == 0.0 {
                    return Err(interval_divided_by_zero_error());
                }
                guava_round_to_i64_half_up((micros as f64) / num_f64)
            }
            ScaleRhsKind::Decimal { scale } => {
                if num_dec == 0 {
                    return Err(interval_divided_by_zero_error());
                }
                let (neg, mag) = interval_div_decimal_to_signed_u128(micros, num_dec, scale);
                mag.and_then(|m| signed_u128_to_i64(m, neg))
                    .ok_or_else(|| plain_arithmetic_error("Overflow"))
            }
        }
    }
}

enum RhsReader<'a> {
    Int8(&'a [i8], Option<&'a goose_vector::Bitmap>),
    Int16(&'a [i16], Option<&'a goose_vector::Bitmap>),
    Int32(&'a [i32], Option<&'a goose_vector::Bitmap>),
    Int64(&'a [i64], Option<&'a goose_vector::Bitmap>),
    Float32(&'a [f32], Option<&'a goose_vector::Bitmap>),
    Float64(&'a [f64], Option<&'a goose_vector::Bitmap>),
    Decimal(super::vec_util::DecimalSlice<'a>, Option<&'a goose_vector::Bitmap>),
}

impl<'a> RhsReader<'a> {
    fn from_vec(v: &'a Vector, kind: ScaleRhsKind, n: usize) -> Result<Self, UdfError> {
        match (kind, v) {
            (ScaleRhsKind::Int8, Vector::Flat(FlatVector::Int8 { values, nulls })) => {
                Ok(Self::Int8(&values[..n], nulls.as_ref()))
            }
            (ScaleRhsKind::Int16, Vector::Flat(FlatVector::Int16 { values, nulls })) => {
                Ok(Self::Int16(&values[..n], nulls.as_ref()))
            }
            (ScaleRhsKind::Int32, Vector::Flat(FlatVector::Int32 { values, nulls })) => {
                Ok(Self::Int32(&values[..n], nulls.as_ref()))
            }
            (ScaleRhsKind::Int64, Vector::Flat(FlatVector::Int64 { values, nulls })) => {
                Ok(Self::Int64(&values[..n], nulls.as_ref()))
            }
            (ScaleRhsKind::Float32, Vector::Flat(FlatVector::Float32 { values, nulls })) => {
                Ok(Self::Float32(&values[..n], nulls.as_ref()))
            }
            (ScaleRhsKind::Float64, Vector::Flat(FlatVector::Float64 { values, nulls })) => {
                Ok(Self::Float64(&values[..n], nulls.as_ref()))
            }
            (ScaleRhsKind::Decimal { .. }, _) => {
                let slice = flat_decimal_slice(v, n)?;
                Ok(Self::Decimal(slice, decimal_nulls(v)))
            }
            _ => Err(UdfFatalError::ContractViolation(format!(
                "interval scale rhs type mismatch: expected {kind:?}, got {}",
                v.data_type()
            ))
            .into()),
        }
    }

    #[inline]
    fn is_null(&self, i: usize) -> bool {
        let nulls = match self {
            Self::Int8(_, n)
            | Self::Int16(_, n)
            | Self::Int32(_, n)
            | Self::Int64(_, n)
            | Self::Float32(_, n)
            | Self::Float64(_, n)
            | Self::Decimal(_, n) => *n,
        };
        nulls.is_some_and(|b| !b.is_set(i))
    }

    #[inline]
    fn get(&self, i: usize) -> (i64, f64, i128) {
        match self {
            Self::Int8(s, _) => (i64::from(s[i]), 0.0, 0),
            Self::Int16(s, _) => (i64::from(s[i]), 0.0, 0),
            Self::Int32(s, _) => (i64::from(s[i]), 0.0, 0),
            Self::Int64(s, _) => (s[i], 0.0, 0),
            Self::Float32(s, _) => (0, f64::from(s[i]), 0),
            Self::Float64(s, _) => (0, s[i], 0),
            Self::Decimal(s, _) => (0, 0.0, s.get(i)),
        }
    }
}

impl UdfState for SparkIntervalScaleState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let reader = RhsReader::from_vec(&batch.args()[1], self.rhs, n)?;
        match self.family {
            IntervalFamily::YearMonth => {
                let Vector::Flat(FlatVector::Int32 { values: lv, nulls: ln }) = &batch.args()[0]
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval scale YM expects flat Int32".into(),
                    )
                    .into());
                };
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    if ln.as_ref().is_some_and(|b| !b.is_set(i)) || reader.is_null(i) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let (ni, nf, nd) = reader.get(i);
                    match eval_ym_scale(lv[i], self.rhs, self.is_div, ni, nf, nd) {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalFamily::DayTime => {
                let Vector::Flat(FlatVector::Int64 { values: lv, nulls: ln }) = &batch.args()[0]
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval scale DT expects flat Int64".into(),
                    )
                    .into());
                };
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    if ln.as_ref().is_some_and(|b| !b.is_set(i)) || reader.is_null(i) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let (ni, nf, nd) = reader.get(i);
                    match eval_dt_scale(lv[i], self.rhs, self.is_div, ni, nf, nd) {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 15. spark.interval_int_div@1 (`YM DIV YM`, `DT DIV DT`)
// ---------------------------------------------------------------------------

struct SparkIntervalIntDivUdf;
impl ScalarUdf for SparkIntervalIntDivUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_int_div", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(
                UdfValueError::InvalidArgument("interval_int_div expects 2 args".into()).into(),
            );
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: IntervalIntDivPayload = decode_bounded(payload, "interval_int_div payload")?;
        let phys = cfg.family.phys_type();
        if arg_types != [phys.clone(), phys] {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_int_div {:?} unexpected arg types {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: !cfg.ansi,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkIntervalIntDivBound {
                family: cfg.family,
                ansi: cfg.ansi,
            }),
        ))
    }
}
struct SparkIntervalIntDivBound {
    family: IntervalFamily,
    ansi: bool,
}
impl BoundUdf for SparkIntervalIntDivBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkIntervalIntDivState {
            family: self.family,
            ansi: self.ansi,
        }))
    }
}
struct SparkIntervalIntDivState {
    family: IntervalFamily,
    ansi: bool,
}
impl UdfState for SparkIntervalIntDivState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        match self.family {
            IntervalFamily::YearMonth => {
                let (
                    Vector::Flat(FlatVector::Int32 { values: lv, nulls: ln }),
                    Vector::Flat(FlatVector::Int32 { values: rv, nulls: rn }),
                ) = (&batch.args()[0], &batch.args()[1])
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval_int_div YM expects flat Int32".into(),
                    )
                    .into());
                };
                for i in 0..n {
                    if ln.as_ref().is_some_and(|b| !b.is_set(i))
                        || rn.as_ref().is_some_and(|b| !b.is_set(i))
                    {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let (a, b) = (lv[i], rv[i]);
                    if b == 0 {
                        if self.ansi {
                            return Err(divide_by_zero_error().into());
                        }
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    if a == i32::MIN && b == -1 {
                        return Err(interval_div_overflow_error().into());
                    }
                    out.push(i64::from(a / b));
                }
            }
            IntervalFamily::DayTime => {
                let (
                    Vector::Flat(FlatVector::Int64 { values: lv, nulls: ln }),
                    Vector::Flat(FlatVector::Int64 { values: rv, nulls: rn }),
                ) = (&batch.args()[0], &batch.args()[1])
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval_int_div DT expects flat Int64".into(),
                    )
                    .into());
                };
                for i in 0..n {
                    if ln.as_ref().is_some_and(|b| !b.is_set(i))
                        || rn.as_ref().is_some_and(|b| !b.is_set(i))
                    {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let (a, b) = (lv[i], rv[i]);
                    if b == 0 {
                        if self.ansi {
                            return Err(divide_by_zero_error().into());
                        }
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    if a == i64::MIN && b == -1 {
                        return Err(interval_div_overflow_error().into());
                    }
                    out.push(a / b);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 16. spark.interval_abs@1 (`ABS(YM)`, `ABS(DT)`)
// ---------------------------------------------------------------------------

struct SparkIntervalAbsUdf;
impl ScalarUdf for SparkIntervalAbsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_abs", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("interval_abs expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: IntervalFamilyPayload = decode_bounded(payload, "interval_abs payload")?;
        let phys = cfg.family.phys_type();
        if arg_types != [phys.clone()] {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_abs {:?} unexpected arg types {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: phys,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkIntervalAbsBound { family: cfg.family }),
        ))
    }
}
struct SparkIntervalAbsBound {
    family: IntervalFamily,
}
impl BoundUdf for SparkIntervalAbsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkIntervalAbsState { family: self.family }))
    }
}
struct SparkIntervalAbsState {
    family: IntervalFamily,
}
impl UdfState for SparkIntervalAbsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        match self.family {
            IntervalFamily::YearMonth => {
                let Vector::Flat(FlatVector::Int32 { values, nulls }) = &batch.args()[0] else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval_abs YM expects flat Int32".into(),
                    )
                    .into());
                };
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                        out.push(0);
                    } else {
                        out.push(values[i].checked_abs().ok_or_else(abs_overflow_error)?);
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.clone(),
                }))
            }
            IntervalFamily::DayTime => {
                let Vector::Flat(FlatVector::Int64 { values, nulls }) = &batch.args()[0] else {
                    return Err(UdfFatalError::ContractViolation(
                        "interval_abs DT expects flat Int64".into(),
                    )
                    .into());
                };
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                        out.push(0);
                    } else {
                        out.push(values[i].checked_abs().ok_or_else(abs_overflow_error)?);
                    }
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: nulls.clone(),
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 17. spark.cast_num_to_interval@1 (Integral/Decimal -> YM/DT)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum CastNumSrc {
    Byte,
    Short,
    Int,
    Long,
    Decimal { precision: u8, scale: i8 },
}

impl CastNumSrc {
    fn from_data_type(dt: &DataType) -> Result<Self, UdfError> {
        match dt {
            DataType::Int8 => Ok(Self::Byte),
            DataType::Int16 => Ok(Self::Short),
            DataType::Int32 => Ok(Self::Int),
            DataType::Int64 => Ok(Self::Long),
            DataType::Decimal(p, s) => {
                validate_decimal_type(*p, *s)?;
                Ok(Self::Decimal {
                    precision: *p,
                    scale: *s,
                })
            }
            other => Err(UdfFatalError::ContractViolation(format!(
                "cast_num_to_interval unsupported source type {other}"
            ))
            .into()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum IntervalSpec {
    Ym(YearMonthField, YearMonthField),
    Dt(DayTimeField, DayTimeField),
}

struct SparkCastNumToIntervalUdf;
impl ScalarUdf for SparkCastNumToIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_num_to_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "cast_num_to_interval expects 1 arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: CastNumToIntervalPayload =
            decode_bounded(payload, "cast_num_to_interval payload")?;
        if arg_types.len() != 1 {
            return Err(UdfFatalError::ContractViolation(
                "cast_num_to_interval expects 1 arg".into(),
            )
            .into());
        }
        let src = CastNumSrc::from_data_type(&arg_types[0])?;
        let spec = match cfg.family {
            IntervalFamily::YearMonth => {
                let (s, e) = validate_ym_range(cfg.start, cfg.end)?;
                IntervalSpec::Ym(s, e)
            }
            IntervalFamily::DayTime => {
                let (s, e) = validate_dt_range(cfg.start, cfg.end)?;
                IntervalSpec::Dt(s, e)
            }
        };
        Ok((
            UdfFacts {
                return_type: cfg.family.phys_type(),
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastNumToIntervalBound {
                src,
                spec,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}
struct SparkCastNumToIntervalBound {
    src: CastNumSrc,
    spec: IntervalSpec,
    try_mode: bool,
}
impl BoundUdf for SparkCastNumToIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastNumToIntervalState {
            src: self.src,
            spec: self.spec,
            try_mode: self.try_mode,
        }))
    }
}
struct SparkCastNumToIntervalState {
    src: CastNumSrc,
    spec: IntervalSpec,
    try_mode: bool,
}

impl SparkCastNumToIntervalState {
    fn convert_int_to_ym(
        &self,
        v: i64,
        start: YearMonthField,
        end: YearMonthField,
    ) -> Result<i32, UdfValueError> {
        // Match Spark `IntervalUtils.intToYearMonthInterval`: narrow `BIGINT -> INT` first
        // (reporting `"BIGINT"` with `L` suffix if out of `i32`), then multiply by 12 in `INT`
        // (reporting `"INT"` without `L` suffix if `vi * 12` overflows `i32`).
        let vi = i32::try_from(v).map_err(|_| {
            cast_overflow_error(
                format!("{v}L"),
                "\"BIGINT\"".into(),
                ym_sql_type_quoted(start, end),
            )
        })?;
        match end {
            YearMonthField::Year => vi.checked_mul(12).ok_or_else(|| {
                cast_overflow_error(
                    vi.to_string(),
                    "\"INT\"".into(),
                    ym_sql_type_quoted(start, end),
                )
            }),
            YearMonthField::Month => Ok(vi),
        }
    }

    fn convert_int_to_dt(
        &self,
        v: i64,
        start: DayTimeField,
        end: DayTimeField,
    ) -> Result<i64, UdfValueError> {
        v.checked_mul(dt_unit_micros(end)).ok_or_else(|| {
            let (val_str, src_ty) = match self.src {
                CastNumSrc::Long => (format!("{v}L"), "\"BIGINT\"".into()),
                _ => (v.to_string(), "\"INT\"".into()),
            };
            cast_overflow_error(val_str, src_ty, dt_sql_type_quoted(start, end))
        })
    }

    fn convert_dec_to_ym(
        &self,
        raw: i128,
        p: u8,
        s: i8,
        start: YearMonthField,
        end: YearMonthField,
    ) -> Result<i32, UdfValueError> {
        let unit = match end {
            YearMonthField::Year => 12u64,
            YearMonthField::Month => 1u64,
        };
        let (neg, mag) = decimal128_mul_then_half_up_to_signed_u128(raw, s, unit);
        mag.and_then(|m| signed_u128_to_i32(m, neg)).ok_or_else(|| {
            cast_overflow_error(
                format!("{}BD", decimal_str_param(raw, s)),
                format!("\"DECIMAL({p},{s})\""),
                ym_sql_type_quoted(start, end),
            )
        })
    }

    fn convert_dec_to_dt(
        &self,
        raw: i128,
        p: u8,
        s: i8,
        start: DayTimeField,
        end: DayTimeField,
    ) -> Result<i64, UdfValueError> {
        let unit = dt_unit_micros(end) as u64;
        let (neg, mag) = decimal128_mul_then_half_up_to_signed_u128(raw, s, unit);
        mag.and_then(|m| signed_u128_to_i64(m, neg)).ok_or_else(|| {
            cast_overflow_error(
                format!("{}BD", decimal_str_param(raw, s)),
                format!("\"DECIMAL({p},{s})\""),
                dt_sql_type_quoted(start, end),
            )
        })
    }
}

impl UdfState for SparkCastNumToIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let rhs_kind = match self.src {
            CastNumSrc::Byte => ScaleRhsKind::Int8,
            CastNumSrc::Short => ScaleRhsKind::Int16,
            CastNumSrc::Int => ScaleRhsKind::Int32,
            CastNumSrc::Long => ScaleRhsKind::Int64,
            CastNumSrc::Decimal { scale, .. } => ScaleRhsKind::Decimal { scale },
        };
        let reader = RhsReader::from_vec(arg, rhs_kind, n)?;
        match self.spec {
            IntervalSpec::Ym(start, end) => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    if reader.is_null(i) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let (ni, _, nd) = reader.get(i);
                    let res = match self.src {
                        CastNumSrc::Decimal { precision, scale } => {
                            self.convert_dec_to_ym(nd, precision, scale, start, end)
                        }
                        _ => self.convert_int_to_ym(ni, start, end),
                    };
                    match res {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalSpec::Dt(start, end) => {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    if reader.is_null(i) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let (ni, _, nd) = reader.get(i);
                    let res = match self.src {
                        CastNumSrc::Decimal { precision, scale } => {
                            self.convert_dec_to_dt(nd, precision, scale, start, end)
                        }
                        _ => self.convert_int_to_dt(ni, start, end),
                    };
                    match res {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 18. spark.cast_interval_to_num@1 (YM/DT -> Integral/Decimal)
// ---------------------------------------------------------------------------

struct SparkCastIntervalToNumUdf;
impl ScalarUdf for SparkCastIntervalToNumUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_interval_to_num", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "cast_interval_to_num expects 1 arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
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
        let cfg: CastIntervalToNumPayload =
            decode_bounded(payload, "cast_interval_to_num payload")?;
        if arg_types != [cfg.family.phys_type()] {
            return Err(UdfFatalError::ContractViolation(format!(
                "cast_interval_to_num {:?} unexpected arg types {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        let spec = match cfg.family {
            IntervalFamily::YearMonth => {
                let (s, e) = validate_ym_range(cfg.start, cfg.end)?;
                IntervalSpec::Ym(s, e)
            }
            IntervalFamily::DayTime => {
                let (s, e) = validate_dt_range(cfg.start, cfg.end)?;
                IntervalSpec::Dt(s, e)
            }
        };
        if let IntervalNumTarget::Decimal { precision, scale } = cfg.target {
            if !(1..=38).contains(&precision) || scale < 0 || scale > precision as i8 {
                return Err(UdfFatalError::InvalidPayload(format!(
                    "cast_interval_to_num invalid target Decimal({precision}, {scale})"
                ))
                .into());
            }
        }
        Ok((
            UdfFacts {
                return_type: cfg.target.phys_type(),
                volatility: Volatility::Immutable,
                // Interval -> BIGINT never overflows (matches the logical cast facts).
                fallibility: if cfg.try_mode || matches!(cfg.target, IntervalNumTarget::Long {}) {
                    Fallibility::Infallible
                } else {
                    Fallibility::Fallible
                },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastIntervalToNumBound {
                spec,
                target: cfg.target,
                try_mode: cfg.try_mode,
            }),
        ))
    }
}
struct SparkCastIntervalToNumBound {
    spec: IntervalSpec,
    target: IntervalNumTarget,
    try_mode: bool,
}
impl BoundUdf for SparkCastIntervalToNumBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastIntervalToNumState {
            spec: self.spec,
            target: self.target,
            try_mode: self.try_mode,
        }))
    }
}
struct SparkCastIntervalToNumState {
    spec: IntervalSpec,
    target: IntervalNumTarget,
    try_mode: bool,
}

impl SparkCastIntervalToNumState {
    fn format_src_err(&self, raw: i64) -> (String, String) {
        match self.spec {
            IntervalSpec::Ym(s, e) => (format_ym_ansi(raw as i32, s, e), ym_sql_type_quoted(s, e)),
            IntervalSpec::Dt(s, e) => (format_dt_ansi(raw, s, e), dt_sql_type_quoted(s, e)),
        }
    }

    #[inline]
    fn to_unit_i64(&self, raw: i64) -> i64 {
        match self.spec {
            IntervalSpec::Ym(_, YearMonthField::Year) => (raw as i32 / 12) as i64,
            IntervalSpec::Ym(_, YearMonthField::Month) => (raw as i32) as i64,
            IntervalSpec::Dt(_, end) => raw / dt_unit_micros(end),
        }
    }

    #[inline]
    fn to_intermediate_decimal(&self, raw: i64) -> (i128, i8) {
        match self.spec {
            IntervalSpec::Dt(_, DayTimeField::Second) => (i128::from(raw), 6),
            _ => (i128::from(self.to_unit_i64(raw)), 0),
        }
    }
}

impl UdfState for SparkCastIntervalToNumState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        enum SrcVals<'a> {
            I32(&'a [i32], Option<&'a goose_vector::Bitmap>),
            I64(&'a [i64], Option<&'a goose_vector::Bitmap>),
        }
        let src = match (self.spec, &batch.args()[0]) {
            (IntervalSpec::Ym(..), Vector::Flat(FlatVector::Int32 { values, nulls })) => {
                SrcVals::I32(&values[..n], nulls.as_ref())
            }
            (IntervalSpec::Dt(..), Vector::Flat(FlatVector::Int64 { values, nulls })) => {
                SrcVals::I64(&values[..n], nulls.as_ref())
            }
            _ => {
                return Err(UdfFatalError::ContractViolation(
                    "cast_interval_to_num input vector mismatch".into(),
                )
                .into());
            }
        };
        let get_row = |i: usize| -> Option<i64> {
            match src {
                SrcVals::I32(vals, nulls) => {
                    if nulls.is_some_and(|b| !b.is_set(i)) {
                        None
                    } else {
                        Some(i64::from(vals[i]))
                    }
                }
                SrcVals::I64(vals, nulls) => {
                    if nulls.is_some_and(|b| !b.is_set(i)) {
                        None
                    } else {
                        Some(vals[i])
                    }
                }
            }
        };
        let target_sql = self.target.sql_type();
        match self.target {
            IntervalNumTarget::Byte {} => {
                let mut out = MutableBuffer::<i8>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(raw) = get_row(i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    match i8::try_from(self.to_unit_i64(raw)) {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(_) => {
                            let (vs, st) = self.format_src_err(raw);
                            return Err(cast_overflow_error(vs, st, target_sql).into());
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Int8 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalNumTarget::Short {} => {
                let mut out = MutableBuffer::<i16>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(raw) = get_row(i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    match i16::try_from(self.to_unit_i64(raw)) {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(_) => {
                            let (vs, st) = self.format_src_err(raw);
                            return Err(cast_overflow_error(vs, st, target_sql).into());
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Int16 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalNumTarget::Int {} => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(raw) = get_row(i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    match i32::try_from(self.to_unit_i64(raw)) {
                        Ok(v) => out.push(v),
                        Err(_) if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        Err(_) => {
                            let (vs, st) = self.format_src_err(raw);
                            return Err(cast_overflow_error(vs, st, target_sql).into());
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalNumTarget::Long {} => {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(raw) = get_row(i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    out.push(self.to_unit_i64(raw));
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            IntervalNumTarget::Decimal { precision, scale } => {
                let mut out = MutableBuffer::<i128>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(raw) = get_row(i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let (dec_raw, src_s) = self.to_intermediate_decimal(raw);
                    match rescale_decimal_half_up(dec_raw, src_s, precision, scale) {
                        Some(v) => out.push(v),
                        None if self.try_mode => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                        None => {
                            return Err(numeric_out_of_range_error(
                                decimal_str_param(dec_raw, src_s),
                                precision,
                                scale,
                            )
                            .into());
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Decimal128 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                    precision,
                    scale,
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 19 & 20. spark.interval_sum@1 & spark.interval_avg@1 (ExternalAggregate)
// ---------------------------------------------------------------------------

trait CheckedIntervalInt: Copy + Default + Send + Sync + 'static {
    const ZERO: Self;
    fn checked_add(self, rhs: Self) -> Option<Self>;
    fn to_i128(self) -> i128;
    fn from_i128(v: i128) -> Self;
    fn read_at(v: &Vector, row: usize) -> Result<Option<Self>, UdfError>;
    fn read_non_null_at(v: &Vector, row: usize) -> Result<Self, UdfError> {
        Self::read_at(v, row)?.ok_or_else(|| {
            UdfFatalError::ContractViolation(
                "unexpected NULL in non-nullable interval aggregate state vector".into(),
            )
            .into()
        })
    }
    fn build_flat(vals: &[Self], nulls: Option<goose_vector::Bitmap>) -> Vector;
    fn build_from_buf(vals: MutableBuffer<Self>, nulls: Option<goose_vector::Bitmap>) -> Vector;
}

#[inline]
fn read_state_bool_at(v: &Vector, row: usize) -> Result<bool, UdfError> {
    match v {
        Vector::Flat(FlatVector::Boolean { values, nulls }) => {
            if nulls.as_ref().is_some_and(|b| !b.is_set(row)) {
                return Err(UdfFatalError::ContractViolation(
                    "unexpected NULL in non-nullable interval aggregate boolean state".into(),
                )
                .into());
            }
            Ok(values.is_set(row))
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Boolean(b) => Ok(b),
            other => Err(UdfFatalError::ContractViolation(format!(
                "interval aggregate state expected Boolean, got {other:?}"
            ))
            .into()),
        },
    }
}

impl CheckedIntervalInt for i32 {
    const ZERO: Self = 0;
    #[inline]
    fn checked_add(self, rhs: Self) -> Option<Self> {
        i32::checked_add(self, rhs)
    }
    #[inline]
    fn to_i128(self) -> i128 {
        i128::from(self)
    }
    #[inline]
    fn from_i128(v: i128) -> Self {
        v as i32
    }
    #[inline]
    fn read_at(v: &Vector, row: usize) -> Result<Option<Self>, UdfError> {
        match v {
            Vector::Flat(FlatVector::Int32 { values, nulls }) => {
                if nulls.as_ref().is_some_and(|b| !b.is_set(row)) {
                    Ok(None)
                } else {
                    Ok(Some(values[row]))
                }
            }
            _ => match v.get_scalar(row) {
                ScalarValue::Int32(x) => Ok(Some(x)),
                ScalarValue::Null(_) => Ok(None),
                other => Err(UdfFatalError::ContractViolation(format!(
                    "interval aggregate expected Int32, got {other:?}"
                ))
                .into()),
            },
        }
    }
    fn build_flat(vals: &[Self], nulls: Option<goose_vector::Bitmap>) -> Vector {
        Vector::Flat(FlatVector::Int32 {
            values: AlignedBuffer::from_slice(vals),
            nulls,
        })
    }
    fn build_from_buf(vals: MutableBuffer<Self>, nulls: Option<goose_vector::Bitmap>) -> Vector {
        Vector::Flat(FlatVector::Int32 {
            values: vals.freeze(),
            nulls,
        })
    }
}

impl CheckedIntervalInt for i64 {
    const ZERO: Self = 0;
    #[inline]
    fn checked_add(self, rhs: Self) -> Option<Self> {
        i64::checked_add(self, rhs)
    }
    #[inline]
    fn to_i128(self) -> i128 {
        i128::from(self)
    }
    #[inline]
    fn from_i128(v: i128) -> Self {
        v as i64
    }
    #[inline]
    fn read_at(v: &Vector, row: usize) -> Result<Option<Self>, UdfError> {
        match v {
            Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                if nulls.as_ref().is_some_and(|b| !b.is_set(row)) {
                    Ok(None)
                } else {
                    Ok(Some(values[row]))
                }
            }
            _ => match v.get_scalar(row) {
                ScalarValue::Int64(x) => Ok(Some(x)),
                ScalarValue::Null(_) => Ok(None),
                other => Err(UdfFatalError::ContractViolation(format!(
                    "interval aggregate expected Int64, got {other:?}"
                ))
                .into()),
            },
        }
    }
    fn build_flat(vals: &[Self], nulls: Option<goose_vector::Bitmap>) -> Vector {
        Vector::Flat(FlatVector::Int64 {
            values: AlignedBuffer::from_slice(vals),
            nulls,
        })
    }
    fn build_from_buf(vals: MutableBuffer<Self>, nulls: Option<goose_vector::Bitmap>) -> Vector {
        Vector::Flat(FlatVector::Int64 {
            values: vals.freeze(),
            nulls,
        })
    }
}

struct SparkIntervalSumUdf;
impl AggregateUdf for SparkIntervalSumUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_sum", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.interval_sum expects 1 arg, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        if !matches!(arg, DataType::Int32 | DataType::Int64) {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.interval_sum unsupported arg type {arg}"
            ))
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![arg.clone()],
        })
    }
    fn bind(&self, args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let family = match args.first().map(|a| &a.data_type) {
            Some(DataType::Int32) => IntervalFamily::YearMonth,
            Some(DataType::Int64) => IntervalFamily::DayTime,
            other => {
                return Err(UdfFatalError::InvalidPayload(format!(
                    "spark.interval_sum unsupported bind type {other:?}"
                ))
                .into());
            }
        };
        SparkIntervalAggPayload {
            mode: SparkAggMode::Ansi,
            family,
        }
        .encode()
        .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        let cfg: SparkIntervalAggPayload = decode_bounded(payload, "interval_sum payload")?;
        let phys = cfg.family.phys_type();
        if arg_types != [phys.clone()] {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.interval_sum {:?} expects [{phys}], got {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        let mut state_fields = vec![
            StateField {
                name: "sum".into(),
                data_type: phys.clone(),
                nullable: false,
            },
            StateField {
                name: "has_val".into(),
                data_type: DataType::Boolean,
                nullable: false,
            },
        ];
        if cfg.mode == SparkAggMode::Try {
            state_fields.push(StateField {
                name: "overflowed".into(),
                data_type: DataType::Boolean,
                nullable: false,
            });
        }
        let facts = AggregateFacts {
            return_type: phys,
            nullable: true,
            state_fields,
            bytes_per_group: 16,
        };
        let bound: Arc<dyn BoundAggregate> = match cfg.family {
            IntervalFamily::YearMonth => Arc::new(IntervalSumBound::<i32> {
                try_mode: cfg.mode == SparkAggMode::Try,
                _marker: std::marker::PhantomData,
            }),
            IntervalFamily::DayTime => Arc::new(IntervalSumBound::<i64> {
                try_mode: cfg.mode == SparkAggMode::Try,
                _marker: std::marker::PhantomData,
            }),
        };
        Ok((facts, bound))
    }
}

struct IntervalSumBound<T: CheckedIntervalInt> {
    try_mode: bool,
    _marker: std::marker::PhantomData<T>,
}
impl<T: CheckedIntervalInt> BoundAggregate for IntervalSumBound<T> {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(IntervalSumAcc::<T> {
            try_mode: self.try_mode,
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct IntervalSumAcc<T: CheckedIntervalInt> {
    try_mode: bool,
    sums: Vec<T>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}
impl<T: CheckedIntervalInt> IntervalSumAcc<T> {
    #[inline]
    fn add_one(&mut self, g: usize, v: T) -> Result<(), UdfError> {
        if self.try_mode && self.overflowed[g] {
            self.has_val[g] = true;
            return Ok(());
        }
        if self.has_val[g] {
            match self.sums[g].checked_add(v) {
                Some(s) => self.sums[g] = s,
                None if self.try_mode => {
                    self.overflowed[g] = true;
                    self.sums[g] = T::ZERO;
                }
                None => return Err(interval_overflow_with_suggestion("`try_add`").into()),
            }
        } else {
            self.sums[g] = v;
            self.has_val[g] = true;
        }
        Ok(())
    }
}
impl<T: CheckedIntervalInt> GroupsAccumulator for IntervalSumAcc<T> {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, T::ZERO);
        self.has_val.resize(total_groups, false);
        if self.try_mode {
            self.overflowed.resize(total_groups, false);
        }
    }
    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let [input] = args else {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_sum update_batch expects 1 arg, got {}",
                args.len()
            ))
            .into());
        };
        if let Some(mask) = active {
            for row in mask.iter_selected() {
                if let Some(v) = T::read_at(input, row)? {
                    self.add_one(group_ids[row] as usize, v)?;
                }
            }
        } else {
            for (row, &gid) in group_ids.iter().enumerate() {
                if let Some(v) = T::read_at(input, row)? {
                    self.add_one(gid as usize, v)?;
                }
            }
        }
        Ok(())
    }
    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let expected = if self.try_mode { 3 } else { 2 };
        if states.len() != expected {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_sum merge_batch expects {expected} state vectors, got {}",
                states.len()
            ))
            .into());
        }
        let sums = states[0];
        let has_vals = states[1];
        let overflows = self.try_mode.then(|| states[2]);
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            // Validate every non-nullable state field, even for empty/overflowed partials.
            let s = T::read_non_null_at(sums, row)?;
            let hv = read_state_bool_at(has_vals, row)?;
            let ov = match overflows {
                Some(o) => read_state_bool_at(o, row)?,
                None => false,
            };
            if !hv && !ov {
                continue;
            }
            let g = gid as usize;
            if ov {
                self.has_val[g] = true;
                self.overflowed[g] = true;
                self.sums[g] = T::ZERO;
            } else {
                self.add_one(g, s)?;
            }
        }
        Ok(())
    }
    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        let mut out = vec![T::build_flat(&self.sums, None), bool_flat_vector(&self.has_val)];
        if self.try_mode {
            out.push(bool_flat_vector(&self.overflowed));
        }
        Ok(out)
    }
    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let is_null = !self.has_val[i] || (self.try_mode && self.overflowed[i]);
            if is_null {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(T::build_flat(&self.sums, nulls.map(MutableBitmap::freeze)))
    }
    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<T>()
            + self.has_val.capacity()
            + self.overflowed.capacity()
    }
}

struct SparkIntervalAvgUdf;
impl AggregateUdf for SparkIntervalAvgUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "interval_avg", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.interval_avg expects 1 arg, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        if !matches!(arg, DataType::Int32 | DataType::Int64) {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.interval_avg unsupported arg type {arg}"
            ))
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![arg.clone()],
        })
    }
    fn bind(&self, args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let family = match args.first().map(|a| &a.data_type) {
            Some(DataType::Int32) => IntervalFamily::YearMonth,
            Some(DataType::Int64) => IntervalFamily::DayTime,
            other => {
                return Err(UdfFatalError::InvalidPayload(format!(
                    "spark.interval_avg unsupported bind type {other:?}"
                ))
                .into());
            }
        };
        SparkIntervalAggPayload {
            mode: SparkAggMode::Ansi,
            family,
        }
        .encode()
        .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        let cfg: SparkIntervalAggPayload = decode_bounded(payload, "interval_avg payload")?;
        let phys = cfg.family.phys_type();
        if arg_types != [phys.clone()] {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.interval_avg {:?} expects [{phys}], got {arg_types:?}",
                cfg.family
            ))
            .into());
        }
        let mut state_fields = vec![
            StateField {
                name: "sum".into(),
                data_type: phys.clone(),
                nullable: false,
            },
            StateField {
                name: "count".into(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ];
        if cfg.mode == SparkAggMode::Try {
            state_fields.push(StateField {
                name: "overflowed".into(),
                data_type: DataType::Boolean,
                nullable: false,
            });
        }
        let facts = AggregateFacts {
            return_type: phys,
            nullable: true,
            state_fields,
            bytes_per_group: 24,
        };
        let bound: Arc<dyn BoundAggregate> = match cfg.family {
            IntervalFamily::YearMonth => Arc::new(IntervalAvgBound::<i32> {
                try_mode: cfg.mode == SparkAggMode::Try,
                _marker: std::marker::PhantomData,
            }),
            IntervalFamily::DayTime => Arc::new(IntervalAvgBound::<i64> {
                try_mode: cfg.mode == SparkAggMode::Try,
                _marker: std::marker::PhantomData,
            }),
        };
        Ok((facts, bound))
    }
}

struct IntervalAvgBound<T: CheckedIntervalInt> {
    try_mode: bool,
    _marker: std::marker::PhantomData<T>,
}
impl<T: CheckedIntervalInt> BoundAggregate for IntervalAvgBound<T> {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(IntervalAvgAcc::<T> {
            try_mode: self.try_mode,
            sums: Vec::new(),
            counts: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct IntervalAvgAcc<T: CheckedIntervalInt> {
    try_mode: bool,
    sums: Vec<T>,
    counts: Vec<i64>,
    overflowed: Vec<bool>,
}
impl<T: CheckedIntervalInt> IntervalAvgAcc<T> {
    #[inline]
    fn add_partial(&mut self, g: usize, v: T, cnt: i64) -> Result<(), UdfError> {
        if self.try_mode && self.overflowed[g] {
            self.counts[g] = self.counts[g].checked_add(cnt).unwrap_or(1);
            return Ok(());
        }
        match self.sums[g].checked_add(v) {
            Some(s) => match self.counts[g].checked_add(cnt) {
                Some(c) => {
                    self.sums[g] = s;
                    self.counts[g] = c;
                }
                None if self.try_mode => {
                    self.overflowed[g] = true;
                    self.sums[g] = T::ZERO;
                    self.counts[g] = 1;
                }
                // Spark's `count + 1L` is an ANSI Long Add. Unreachable in practice (2^63 rows).
                None => return Err(avg_count_overflow_error().into()),
            },
            None if self.try_mode => {
                self.overflowed[g] = true;
                self.sums[g] = T::ZERO;
                self.counts[g] = self.counts[g].checked_add(cnt).unwrap_or(1);
            }
            None => return Err(interval_overflow_with_suggestion("`try_add`").into()),
        }
        Ok(())
    }
}
impl<T: CheckedIntervalInt> GroupsAccumulator for IntervalAvgAcc<T> {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, T::ZERO);
        self.counts.resize(total_groups, 0);
        if self.try_mode {
            self.overflowed.resize(total_groups, false);
        }
    }
    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let [input] = args else {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_avg update_batch expects 1 arg, got {}",
                args.len()
            ))
            .into());
        };
        if let Some(mask) = active {
            for row in mask.iter_selected() {
                if let Some(v) = T::read_at(input, row)? {
                    self.add_partial(group_ids[row] as usize, v, 1)?;
                }
            }
        } else {
            for (row, &gid) in group_ids.iter().enumerate() {
                if let Some(v) = T::read_at(input, row)? {
                    self.add_partial(gid as usize, v, 1)?;
                }
            }
        }
        Ok(())
    }
    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let expected = if self.try_mode { 3 } else { 2 };
        if states.len() != expected {
            return Err(UdfFatalError::ContractViolation(format!(
                "interval_avg merge_batch expects {expected} state vectors, got {}",
                states.len()
            ))
            .into());
        }
        let sums = states[0];
        let counts = states[1];
        let overflows = self.try_mode.then(|| states[2]);
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            // Validate every non-nullable state field, even for empty/overflowed partials.
            let s = T::read_non_null_at(sums, row)?;
            let cnt = i64::read_non_null_at(counts, row)?;
            let ov = match overflows {
                Some(o) => read_state_bool_at(o, row)?,
                None => false,
            };
            if cnt == 0 && !ov {
                continue;
            }
            let g = gid as usize;
            if ov {
                self.overflowed[g] = true;
                self.sums[g] = T::ZERO;
                self.counts[g] = self.counts[g].checked_add(cnt.max(1)).unwrap_or(1);
            } else {
                self.add_partial(g, s, cnt)?;
            }
        }
        Ok(())
    }
    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        let mut out = vec![
            T::build_flat(&self.sums, None),
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.counts),
                nulls: None,
            }),
        ];
        if self.try_mode {
            out.push(bool_flat_vector(&self.overflowed));
        }
        Ok(out)
    }
    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut out = MutableBuffer::<T>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if self.counts[i] == 0 || (self.try_mode && self.overflowed[i]) {
                out.push(T::ZERO);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            } else {
                let q = div_i128_half_up(self.sums[i].to_i128(), i128::from(self.counts[i]));
                out.push(T::from_i128(q));
            }
        }
        Ok(T::build_from_buf(out, nulls.map(MutableBitmap::freeze)))
    }
    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<T>()
            + self.counts.capacity() * size_of::<i64>()
            + self.overflowed.capacity()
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
