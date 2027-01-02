//! Vectorized Spark 4.3.0 `TIME(0..9)` scalar kernels, parser, and formatter:
//! - `spark.cast_str_to_time@1` (`CAST(STRING AS TIME(p))`, `TRY_CAST`, `time(str)`)
//! - `spark.cast_time_to_str@1` (`CAST(TIME(p) AS STRING)`)
//! - `spark.cast_time_to_int@1` (`CAST(TIME(p) AS TINYINT|SMALLINT|INT|BIGINT)`)
//! - `spark.cast_time_to_decimal@1` (`CAST(TIME(p) AS DECIMAL(prec, scale))`)
//! - `spark.cast_ts_to_time@1` (`CAST(TIMESTAMP|TIMESTAMP_NTZ AS TIME(p))`)
//! - `spark.cast_time_to_ts@1` (`CAST(TIME(p) AS TIMESTAMP|TIMESTAMP_NTZ)`)
//! - `spark.make_time@1` (`make_time(hour, min, sec)`)
//! - `spark.time_trunc@1` (`time_trunc(unit, time)`)
//! - `spark.time_diff@1` (`time_diff(unit, start, end)`)
//! - `spark.time_from_units@1` (`time_from_seconds`, `time_from_millis`, `time_from_micros`)
//! - `spark.time_to_seconds@1` (`time_to_seconds(t)`)
//! - `spark.time_to_units@1` (`time_to_millis(t)`, `time_to_micros(t)`)
//! - `spark.to_time@1` (`to_time(str[, fmt])`, `try_to_time(str[, fmt])`)
//! - `spark.time_part@1` (`hour(t)`, `minute(t)`, `second(t)`, `extract(field FROM t)`)
//! - `spark.time_format@1` (`date_format` / `to_char` / `to_varchar` on `TIME`)
//! - `spark.subtract_times@1` (`TIME - TIME` / `try_subtract(TIME, TIME)`)
//! - `spark.make_timestamp_date_time@1` (`make_timestamp(date, time[, tz])`, `try_make_timestamp`)

use std::fmt::Write as _;
use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_value::ScalarValue;
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder, Vector};
use serde::{Deserialize, Serialize};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::cast::{
    DecimalParseError, SparkZone, ZoneConvError, is_unverified_zone_id, parse_spark_decimal_str,
    resolve_spark_zone, resolve_spark_zone_exact,
};
use super::datetime::civil_from_days;
use super::decimal::decimal_cast;
use super::dt_format::{
    CompiledPattern, PatternElem, PatternError, char_eq_java_ci, compile_dt_pattern,
    next_utf8_char, plain_arith_overflow_error,
};
use super::string::spark_sql_string_param;
use super::timestamp::invalid_timezone_error;
use super::vec_util::{read_decimal_at, read_f64_at, read_i64_at};
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub const NANOS_PER_MICROS: i64 = 1_000;
pub const NANOS_PER_MILLIS: i64 = 1_000_000;
pub const NANOS_PER_SECOND: i64 = 1_000_000_000;
pub const NANOS_PER_MINUTE: i64 = 60 * NANOS_PER_SECOND;
pub const NANOS_PER_HOUR: i64 = 3_600 * NANOS_PER_SECOND;
pub const NANOS_PER_DAY: i64 = 86_400 * NANOS_PER_SECOND;

const MICROS_PER_SECOND: i64 = 1_000_000;
const MICROS_PER_DAY: i64 = 86_400_000_000;
const ANSI_CONF: &str = "\"spark.sql.ansi.enabled\"";
const DEFAULT_TIME_FMT: &str = "HH:mm:ss.SSSSSS";
const DOCROOT: &str = "https://spark.apache.org/docs/latest";
const MIN_SAFE_DATE_DAYS: i32 = -106_751_991;
const MAX_SAFE_DATE_DAYS: i32 = 106_751_990;
/// Maximum UTF-8 byte length for the `pattern` parameter in `INVALID_DATETIME_PATTERN` so the
/// complete GooseDB `UserErrorDetail` (keys + values + docroot) always fits strictly below the
/// 4096-byte detail limit.
const MAX_ERROR_PATTERN_BYTES: usize = 3072;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkCastStrToTimeUdf))?;
    builder.register_scalar(Arc::new(SparkCastTimeToStrUdf))?;
    builder.register_scalar(Arc::new(SparkCastTimeToIntUdf))?;
    builder.register_scalar(Arc::new(SparkCastTimeToDecimalUdf))?;
    builder.register_scalar(Arc::new(SparkCastTsToTimeUdf))?;
    builder.register_scalar(Arc::new(SparkCastTimeToTsUdf))?;
    builder.register_scalar(Arc::new(SparkMakeTimeUdf))?;
    builder.register_scalar(Arc::new(SparkTimeTruncUdf))?;
    builder.register_scalar(Arc::new(SparkTimeDiffUdf))?;
    builder.register_scalar(Arc::new(SparkTimeFromUnitsUdf))?;
    builder.register_scalar(Arc::new(SparkTimeToSecondsUdf))?;
    builder.register_scalar(Arc::new(SparkTimeToUnitsUdf))?;
    builder.register_scalar(Arc::new(SparkToTimeUdf))?;
    builder.register_scalar(Arc::new(SparkTimePartUdf))?;
    builder.register_scalar(Arc::new(SparkTimeFormatUdf))?;
    builder.register_scalar(Arc::new(SparkSubtractTimesUdf))?;
    builder.register_scalar(Arc::new(SparkMakeTimestampDateTimeUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure Spark 4.3.0 TIME parsing, truncation, and formatting utilities
// ---------------------------------------------------------------------------

/// Truncates `nanos` (in `[0, NANOS_PER_DAY)`) to `precision` fractional digits (`0..=9`).
#[inline]
pub fn truncate_time_to_precision(nanos: i64, precision: u8) -> i64 {
    debug_assert!(precision <= 9);
    if precision >= 9 {
        return nanos;
    }
    let factor = 10_i64.pow(u32::from(9 - precision));
    (nanos / factor) * factor
}

/// Exact port of Spark `SparkDateTimeUtils.fractionalSecondsDigits`.
pub fn fractional_seconds_digits(s: &str) -> usize {
    match s.find('.') {
        None => 0,
        Some(dot) => s.as_bytes()[dot + 1..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count(),
    }
}

/// Formats `nanos` since midnight for Spark SQL literal display (`Literal.sql` / `toSQLValue`).
/// Matches Spark `literals.scala:694-698`: for `precision > 6`, truncates and pads fractional
/// digits to exactly `precision`; for `precision <= 6`, uses `FractionTimeFormatter` (trailing
/// fractional zeros stripped).
pub fn format_time_sql_literal(nanos: i64, precision: u8) -> String {
    if precision > 6 {
        let truncated = truncate_time_to_precision(nanos, precision);
        let h = truncated / NANOS_PER_HOUR;
        let rem = truncated % NANOS_PER_HOUR;
        let m = rem / NANOS_PER_MINUTE;
        let rem = rem % NANOS_PER_MINUTE;
        let s = rem / NANOS_PER_SECOND;
        let frac = rem % NANOS_PER_SECOND;
        let fstr = format!("{frac:09}");
        let digits = &fstr[..usize::from(precision)];
        format!("{h:02}:{m:02}:{s:02}.{digits}")
    } else {
        format_time_nanos(nanos)
    }
}

/// Formats `nanos` since midnight using Spark's `FractionTimeFormatter` (`HH:mm:ss[.f+]`,
/// stripping trailing fractional zeros).
pub fn format_time_nanos(nanos: i64) -> String {
    let h = nanos / NANOS_PER_HOUR;
    let rem = nanos % NANOS_PER_HOUR;
    let m = rem / NANOS_PER_MINUTE;
    let rem = rem % NANOS_PER_MINUTE;
    let s = rem / NANOS_PER_SECOND;
    let frac = rem % NANOS_PER_SECOND;
    if frac == 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        let fstr = format!("{frac:09}");
        let trimmed = fstr.trim_end_matches('0');
        format!("{h:02}:{m:02}:{s:02}.{trimmed}")
    }
}

#[inline]
fn is_spark_ws_or_iso_control(b: u8) -> bool {
    // Matches Java `UTF8String.isWhitespaceOrISOControl(byte)` where `byte` is signed:
    // ASCII 0x00..=0x20 and 0x7F are whitespace or ISO control; bytes >= 0x80 sign-extend
    // to negative ints in Java and return false.
    b <= 0x20 || b == 0x7f
}

/// Exact port of Spark 4.3.0 `SparkDateTimeUtils.stringToTime` + `parseTimestampString`
/// for time-only strings (`justTime == true && zoneIdOpt.isEmpty`).
pub fn parse_spark_time_str(s: &str) -> Option<i64> {
    // Step 1: UTF8String.trimRight strips ASCII space (0x20) only.
    let trimmed = s.trim_end_matches(' ');
    let bytes = trimmed.as_bytes();
    let num_chars = trimmed.chars().count();
    let mut is_am = false;
    let mut has_suffix = false;
    if num_chars > 2 && bytes.len() >= 2 {
        let lc = bytes[bytes.len() - 1];
        if lc == b'M' || lc == b'm' {
            let slc = bytes[bytes.len() - 2];
            is_am = slc == b'A' || slc == b'a';
            let is_pm = slc == b'P' || slc == b'p';
            has_suffix = is_am || is_pm;
        }
    }
    let time_bytes = if has_suffix {
        &bytes[..bytes.len() - 2]
    } else {
        bytes
    };

    // Step 2: Spark `parseTimestampString` restricted to time-only strings.
    let mut j = 0usize;
    while j < time_bytes.len() && is_spark_ws_or_iso_control(time_bytes[j]) {
        j += 1;
    }
    let mut end = time_bytes.len();
    while end > j && is_spark_ws_or_iso_control(time_bytes[end - 1]) {
        end -= 1;
    }
    if j == end {
        return None;
    }

    // `parseTimestampString` rejects leading +/- for `justTime` (`yearSign.isEmpty` required at `:`
    // and `j == 0 && b == 'T'`).
    if time_bytes[j] == b'-' || time_bytes[j] == b'+' {
        return None;
    }

    let is_valid_digits = |segment: usize, digits: usize| -> bool {
        segment == 6 || (segment != 0 && segment != 6 && segment != 7 && digits > 0 && digits <= 2)
    };

    let mut segments = [0i32; 10];
    let mut i = 0usize;
    let mut cur_val = 0i32;
    let mut cur_digits = 0usize;
    let mut digits_milli = 0usize;
    let mut nanos_within_micro = 0i32;
    let mut just_time = false;

    while j < end {
        let b = time_bytes[j];
        if !b.is_ascii_digit() {
            if j == 0 && b == b'T' {
                just_time = true;
                i += 3;
            } else if i == 0 && b == b':' {
                just_time = true;
                if !is_valid_digits(3, cur_digits) {
                    return None;
                }
                segments[3] = cur_val;
                cur_val = 0;
                cur_digits = 0;
                i = 4;
            } else if i == 3 || i == 4 {
                if b == b':' {
                    if !is_valid_digits(i, cur_digits) {
                        return None;
                    }
                    segments[i] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i += 1;
                } else {
                    return None;
                }
            } else if i == 5 && b == b'.' {
                if !is_valid_digits(i, cur_digits) {
                    return None;
                }
                segments[i] = cur_val;
                cur_val = 0;
                cur_digits = 0;
                i = 6;
            } else {
                // Any trailing text in segments 5/6 would be parsed as a timezone in Spark,
                // which `stringToTime` rejects (`zoneIdOpt.isDefined`).
                return None;
            }
        } else {
            let d = i32::from(b - b'0');
            if i == 6 {
                digits_milli += 1;
            }
            if i != 6 || cur_digits < 6 {
                cur_val = cur_val.checked_mul(10)?.checked_add(d)?;
            } else if cur_digits < 9 {
                nanos_within_micro = nanos_within_micro * 10 + d;
            }
            cur_digits += 1;
        }
        j += 1;
    }

    if !just_time || !is_valid_digits(i, cur_digits) {
        return None;
    }
    segments[i] = cur_val;

    while digits_milli < 6 {
        segments[6] *= 10;
        digits_milli += 1;
    }
    let mut sub_micro_digits = digits_milli.min(9).saturating_sub(6);
    while sub_micro_digits < 3 {
        nanos_within_micro *= 10;
        sub_micro_digits += 1;
    }
    segments[9] = nanos_within_micro;

    let mut hr = segments[3];
    let min = segments[4];
    let sec = segments[5];
    let micros = segments[6];
    let sub_nanos = segments[9];

    if !has_suffix {
        if !(0..=23).contains(&hr) {
            return None;
        }
    } else {
        if !(1..=12).contains(&hr) {
            return None;
        }
        if is_am {
            if hr == 12 {
                hr = 0;
            }
        } else if hr != 12 {
            hr += 12;
        }
    }
    if !(0..=59).contains(&min) || !(0..=59).contains(&sec) {
        return None;
    }
    let nano_of_sec = i64::from(micros) * NANOS_PER_MICROS + i64::from(sub_nanos);
    if !(0..NANOS_PER_SECOND).contains(&nano_of_sec) {
        return None;
    }
    Some(
        i64::from(hr) * NANOS_PER_HOUR
            + i64::from(min) * NANOS_PER_MINUTE
            + i64::from(sec) * NANOS_PER_SECOND
            + nano_of_sec,
    )
}

/// Checks whether every pattern field in `compiled` is supported for `to_time` / `time_format`.
pub fn time_pattern_supported(compiled: &CompiledPattern) -> bool {
    fn check(elems: &[PatternElem]) -> bool {
        for el in elems {
            match el {
                PatternElem::Literal(_) => {}
                PatternElem::Field(ch, count) => {
                    let ok = match ch {
                        'H' | 'h' | 'k' | 'K' | 'm' | 's' => *count <= 2,
                        'S' => (1..=9).contains(count),
                        'a' => *count == 1,
                        _ => false,
                    };
                    if !ok {
                        return false;
                    }
                }
                PatternElem::Optional(inner) => {
                    if !check(inner) {
                        return false;
                    }
                }
            }
        }
        true
    }
    !compiled.has_zone && check(&compiled.elems)
}

#[derive(Default, Clone, Copy)]
struct ParsedTimeFields {
    hour24: Option<i64>,
    hour12: Option<i64>,   // `h` (resolved to 1..=12)
    hour0_11: Option<i64>, // `K` (resolved to 0..=11)
    hour1_24: Option<i64>, // `k` (resolved to 1..=24)
    ampm: Option<bool>,    // false = AM, true = PM
    minute: Option<i64>,
    second: Option<i64>,
    nanos: Option<u32>,
}

impl ParsedTimeFields {
    /// Matches JDK 17 `DateTimeParseContext.setParsedField`: assigning a conflicting value to an
    /// already-populated field fails immediately in the parse phase (allowing optional sections to
    /// rewind), while range checks are deferred to `resolve_parsed_time`.
    #[inline]
    fn record_i64(slot: &mut Option<i64>, val: i64) -> bool {
        if let Some(prev) = *slot {
            prev == val
        } else {
            *slot = Some(val);
            true
        }
    }
}

fn fixed_time_width(elem: &PatternElem) -> Option<usize> {
    match elem {
        PatternElem::Field('H' | 'k' | 'h' | 'K' | 'm' | 's', 2) => Some(2),
        // JDK 17 `DateTimeFormatterBuilder.appendFraction(NANO_OF_SECOND, 1, 1, false)` uses
        // `appendValue` when `minWidth == maxWidth == 1`, participating in adjacent value parsing.
        PatternElem::Field('S', 1) => Some(1),
        _ => None,
    }
}

/// Total fixed digits reserved by contiguous subsequent fixed-width numeric fields in the same
/// sequence (JDK `DateTimeFormatterBuilder` adjacent value parsing).
/// Called ONLY on width-1 variable-width fields and stops at the first non-fixed element, so
/// total work across the entire pattern is strictly O(P).
fn subsequent_fixed_time_digits(elems: &[PatternElem]) -> usize {
    let mut sum = 0usize;
    for elem in elems {
        if let Some(w) = fixed_time_width(elem) {
            sum += w;
        } else {
            break;
        }
    }
    sum
}

/// Parses `min_d..=max_d` ASCII digits (with optional leading `'-'` already consumed when
/// `negative` is true), matching JDK 17 `NumberPrinterParser.parse`:
/// - `SignStyle.NORMAL` strict mode rejects negative zero (`-0`, `-00`) in the parse phase.
/// - If a 19th digit would overflow signed 64-bit `i64`, stops at 18 digits (matching JDK's
///   `BigInteger.bitLength() > 63` back-off).
fn parse_time_int_range(
    bytes: &[u8],
    pos: &mut usize,
    min_d: usize,
    max_d: usize,
    negative: bool,
) -> Option<i64> {
    let start = *pos;
    let limit: u64 = if negative { i64::MIN.unsigned_abs() } else { i64::MAX as u64 };
    let mut val = 0u64;
    let mut count = 0usize;
    while *pos < bytes.len() && count < max_d && bytes[*pos].is_ascii_digit() {
        let d = u64::from(bytes[*pos] - b'0');
        let Some(next) = val.checked_mul(10).and_then(|v| v.checked_add(d)) else {
            break;
        };
        if next > limit {
            break;
        }
        val = next;
        *pos += 1;
        count += 1;
    }
    if count < min_d {
        *pos = start;
        return None;
    }
    if negative {
        if val == 0 {
            *pos = start;
            return None;
        }
        let signed = if val == i64::MIN.unsigned_abs() { i64::MIN } else { -(val as i64) };
        Some(signed)
    } else {
        Some(val as i64)
    }
}

/// Deterministic O(P + N) cursor parser matching JDK 17 `DateTimeFormatterBuilder` parse phase:
/// - Syntactic digit consumption ONLY: value range checks and cross-field consistency are deferred
///   to `resolve_parsed_time` so optional `[...]` sections commit on syntactic digit matches (e.g.
///   `to_time('45', '[HH]mm')` commits `[HH]=45` and fails rather than rewinding to `00:45:00`).
/// - Adjacent numeric fields reserve fixed widths of contiguous following fixed-width fields, with
///   digit lookahead capped at `20 + sub_fixed` (JDK `DateTimeFormatterBuilder.java:2862-2890`).
/// - Fractional `'S'` greedily consumes `1..=width` digits (Spark variable-length fraction mode).
fn match_time_elems(
    elems: &[PatternElem],
    bytes: &[u8],
    pos: &mut usize,
    fields: &mut ParsedTimeFields,
) -> bool {
    for (idx, elem) in elems.iter().enumerate() {
        match elem {
            PatternElem::Literal(lit) => {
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
                let saved_fields = *fields;
                if !match_time_elems(inner, bytes, pos, fields) {
                    *pos = saved_pos;
                    *fields = saved_fields;
                }
            }
            PatternElem::Field('a', _) => {
                if bytes.len().saturating_sub(*pos) < 2 {
                    return false;
                }
                let pair = &bytes[*pos..*pos + 2];
                let pm = if pair.eq_ignore_ascii_case(b"AM") {
                    false
                } else if pair.eq_ignore_ascii_case(b"PM") {
                    true
                } else {
                    return false;
                };
                if let Some(prev) = fields.ampm {
                    if prev != pm {
                        return false;
                    }
                } else {
                    fields.ampm = Some(pm);
                }
                *pos += 2;
            }
            PatternElem::Field('S', width) => {
                // Spark DateTimeFormatterHelper.isParsing: appendFraction(NANO_OF_SECOND, 1, width, false).
                let start = *pos;
                let mut count = 0usize;
                let mut val = 0u32;
                while *pos < bytes.len() && count < *width && bytes[*pos].is_ascii_digit() {
                    val = val * 10 + u32::from(bytes[*pos] - b'0');
                    *pos += 1;
                    count += 1;
                }
                if count == 0 {
                    *pos = start;
                    return false;
                }
                let nanos = val * 10_u32.pow((9 - count) as u32);
                if let Some(prev) = fields.nanos {
                    if prev != nanos {
                        *pos = start;
                        return false;
                    }
                } else {
                    fields.nanos = Some(nanos);
                }
            }
            PatternElem::Field(ch @ ('H' | 'h' | 'k' | 'K' | 'm' | 's'), width) => {
                let start = *pos;
                // JDK 17 DateTimeFormatterBuilder.java:401,2009-2019: single-width numeric fields
                // use `SignStyle.NORMAL` (accepting a leading `'-'` in the parse phase, while
                // rejecting `'-0'` strictly); double-width fields are fixed-width unsigned.
                let negative = if *width == 1 && bytes.get(*pos) == Some(&b'-') {
                    *pos += 1;
                    true
                } else {
                    false
                };
                let max_d = if *width == 2 {
                    2
                } else {
                    let sub_fixed = subsequent_fixed_time_digits(&elems[idx + 1..]);
                    if sub_fixed > 0 {
                        // Exact JDK 17 DateTimeFormatterBuilder.java:2862-2893: scan at most
                        // `19 + sub_fixed` digits, then consume `avail - sub_fixed` (<= 19) digits,
                        // leaving any trailing digits beyond `19 + sub_fixed` for subsequent groups.
                        let avail = bytes[*pos..]
                            .iter()
                            .take(19 + sub_fixed)
                            .take_while(|b| b.is_ascii_digit())
                            .count();
                        let take = avail.saturating_sub(sub_fixed);
                        if take == 0 {
                            *pos = start;
                            return false;
                        }
                        take
                    } else {
                        19
                    }
                };
                let Some(raw) = parse_time_int_range(bytes, pos, *width, max_d, negative) else {
                    *pos = start;
                    return false;
                };
                let ok = match ch {
                    'H' => ParsedTimeFields::record_i64(&mut fields.hour24, raw),
                    'h' => ParsedTimeFields::record_i64(&mut fields.hour12, raw),
                    'k' => ParsedTimeFields::record_i64(&mut fields.hour1_24, raw),
                    'K' => ParsedTimeFields::record_i64(&mut fields.hour0_11, raw),
                    'm' => ParsedTimeFields::record_i64(&mut fields.minute, raw),
                    's' => ParsedTimeFields::record_i64(&mut fields.second, raw),
                    _ => false,
                };
                if !ok {
                    *pos = start;
                    return false;
                }
            }
            PatternElem::Field(_, _) => return false,
        }
    }
    true
}

/// JDK 17 `Parsed.resolveTimeFields` + `resolveTimeLenient` (STRICT) + Spark
/// `DateTimeFormatterHelper.toLocalTime`: validates all field ranges, resolves same-family fields,
/// and cross-checks remaining 12h/AM-PM fields against `HOUR_OF_DAY` iff JDK constructs a complete
/// `LocalTime` (i.e. `hod` is present with no gaps in `(minute, second, nanos)`).
fn resolve_parsed_time(f: ParsedTimeFields) -> Option<i64> {
    // 1. Validate HOUR_OF_DAY (`H`) and CLOCK_HOUR_OF_DAY (`k`).
    let mut hod: Option<u32> = None;
    if let Some(h24) = f.hour24 {
        if !(0..=23).contains(&h24) {
            return None;
        }
        hod = Some(h24 as u32);
    }
    if let Some(k) = f.hour1_24 {
        if !(1..=24).contains(&k) {
            return None;
        }
        let h24 = if k == 24 { 0 } else { k as u32 };
        if let Some(prev) = hod
            && prev != h24
        {
            return None;
        }
        hod = Some(h24);
    }

    // 2. Validate CLOCK_HOUR_OF_AMPM (`h`) and reconcile with HOUR_OF_AMPM (`K`).
    //    JDK `Parsed.resolveTimeFields` always validates `h` (1..=12) and checks conflict with `K`,
    //    and validates `K` (0..=11) when combining with `AMPM_OF_DAY` (`a`). However, when `K` is
    //    orphaned alongside `hod` without `h`/`a` and JDK does NOT build a complete `LocalTime`
    //    (gap in minute/second/nanos), JDK skips validating `K` and Spark `toLocalTime` ignores it.
    let mut hap_raw: Option<i64> = None;
    if let Some(h12) = f.hour12 {
        if !(1..=12).contains(&h12) {
            return None;
        }
        hap_raw = Some(h12 % 12);
    }
    if let Some(k0) = f.hour0_11 {
        if let Some(prev) = hap_raw
            && prev != k0
        {
            return None;
        }
        hap_raw = Some(k0);
    }

    // When BOTH `ampm` and `hap` are present, JDK always resolves them to `HOUR_OF_DAY` in
    // `resolveTimeFields` (before `resolveTimeLenient`), validating `HOUR_OF_AMPM` in 0..=11.
    if let (Some(pm), Some(a_raw)) = (f.ampm, hap_raw) {
        if !(0..=11).contains(&a_raw) {
            return None;
        }
        let derived = (a_raw as u32) + if pm { 12 } else { 0 };
        if let Some(prev) = hod
            && prev != derived
        {
            return None;
        }
        hod = Some(derived);
    }

    // 3. JDK `resolveTimeLenient` + `crossCheck(LocalTime)` runs ONLY when `hod` is present and
    //    there are no gaps in the `(minute, second, nanos)` prefix; otherwise `LocalTime` is null
    //    and Spark `DateTimeFormatterHelper.toLocalTime` picks `hod` directly without cross-checking
    //    orphaned `ampm` or `K` fields.
    let jdk_builds_local_time = hod.is_some()
        && !(f.second.is_some() && f.minute.is_none())
        && !(f.nanos.is_some() && (f.minute.is_none() || f.second.is_none()));
    if jdk_builds_local_time && let Some(h) = hod {
        if let Some(pm) = f.ampm
            && (h >= 12) != pm
        {
            return None;
        }
        if let Some(a_raw) = hap_raw
            && (!(0..=11).contains(&a_raw) || (h % 12) != a_raw as u32)
        {
            return None;
        }
    }

    let hour = match hod {
        Some(h) => h,
        None => match hap_raw {
            Some(a_raw) => {
                if !(0..=11).contains(&a_raw) {
                    return None;
                }
                a_raw as u32
            }
            None => if f.ampm == Some(true) { 12 } else { 0 },
        },
    };
    let minute = match f.minute {
        Some(m) if (0..=59).contains(&m) => m as u32,
        Some(_) => return None,
        None => 0,
    };
    let second = match f.second {
        Some(s) if (0..=59).contains(&s) => s as u32,
        Some(_) => return None,
        None => 0,
    };
    let nanos = f.nanos.unwrap_or(0);
    if hour > 23 || nanos >= 1_000_000_000 {
        return None;
    }
    Some(
        i64::from(hour) * NANOS_PER_HOUR
            + i64::from(minute) * NANOS_PER_MINUTE
            + i64::from(second) * NANOS_PER_SECOND
            + i64::from(nanos),
    )
}

/// Parses `input` against a compiled time-only `DateTimeFormatter` pattern, matching
/// Spark `Iso8601TimeFormatter.parse` -> `LocalTime` -> nanoseconds since midnight.
pub fn parse_time_with_pattern(input: &str, compiled: &CompiledPattern) -> Option<i64> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut f = ParsedTimeFields::default();
    if !match_time_elems(&compiled.elems, bytes, &mut pos, &mut f) || pos != bytes.len() {
        return None;
    }
    resolve_parsed_time(f)
}

pub(super) fn format_time_elems(elems: &[PatternElem], nanos: i64, buf: &mut String) {
    let h = (nanos / NANOS_PER_HOUR) as u32;
    let rem = nanos % NANOS_PER_HOUR;
    let m = (rem / NANOS_PER_MINUTE) as u32;
    let rem = rem % NANOS_PER_MINUTE;
    let s = (rem / NANOS_PER_SECOND) as u32;
    let ns = (rem % NANOS_PER_SECOND) as u32;
    for el in elems {
        match el {
            PatternElem::Literal(lit) => buf.push_str(lit),
            PatternElem::Optional(inner) => format_time_elems(inner, nanos, buf),
            PatternElem::Field(ch, count) => match ch {
                'H' => {
                    if *count >= 2 {
                        let _ = write!(buf, "{h:02}");
                    } else {
                        let _ = write!(buf, "{h}");
                    }
                }
                'k' => {
                    let k = if h == 0 { 24 } else { h };
                    if *count >= 2 {
                        let _ = write!(buf, "{k:02}");
                    } else {
                        let _ = write!(buf, "{k}");
                    }
                }
                'h' => {
                    let h12 = if h % 12 == 0 { 12 } else { h % 12 };
                    if *count >= 2 {
                        let _ = write!(buf, "{h12:02}");
                    } else {
                        let _ = write!(buf, "{h12}");
                    }
                }
                'K' => {
                    let k0 = h % 12;
                    if *count >= 2 {
                        let _ = write!(buf, "{k0:02}");
                    } else {
                        let _ = write!(buf, "{k0}");
                    }
                }
                'm' => {
                    if *count >= 2 {
                        let _ = write!(buf, "{m:02}");
                    } else {
                        let _ = write!(buf, "{m}");
                    }
                }
                's' => {
                    if *count >= 2 {
                        let _ = write!(buf, "{s:02}");
                    } else {
                        let _ = write!(buf, "{s}");
                    }
                }
                'S' => {
                    let full = format!("{ns:09}");
                    let w = (*count).min(9);
                    buf.push_str(&full[..w]);
                }
                'a' => buf.push_str(if h < 12 { "AM" } else { "PM" }),
                _ => {}
            },
        }
    }
}

/// Formats `nanos` (scale 9) as a Spark Decimal(14, 9) string (e.g. `60.000000000`).
fn format_nanos_decimal_9(nanos: i64) -> String {
    let whole = nanos / NANOS_PER_SECOND;
    let frac = nanos % NANOS_PER_SECOND;
    format!("{whole}.{frac:09}")
}

// ---------------------------------------------------------------------------
// Structured Spark error helpers
// ---------------------------------------------------------------------------

fn spark_udf_err(
    code: ErrorCode,
    condition: &'static str,
    sqlstate: &'static str,
    kind: SparkExceptionKind,
    params: Vec<String>,
) -> UdfValueError {
    let spark = SparkErrorSite::new(condition, kind).error(params);
    UdfValueError::Structured {
        code,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: condition.into(),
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

fn cast_invalid_time_err(raw: &str, precision: u8) -> UdfValueError {
    spark_udf_err(
        ErrorCode::UserError,
        "CAST_INVALID_INPUT",
        "22018",
        SparkExceptionKind::DateTime,
        vec![
            spark_sql_string_param(raw),
            "\"STRING\"".into(),
            format!("\"TIME({precision})\""),
            ANSI_CONF.into(),
        ],
    )
}

fn cast_time_overflow_err(nanos: i64, src_precision: u8, target_sql: &str) -> UdfValueError {
    spark_udf_err(
        ErrorCode::Overflow,
        "CAST_OVERFLOW",
        "22003",
        SparkExceptionKind::Arithmetic,
        vec![
            format!("TIME '{}'", format_time_sql_literal(nanos, src_precision)),
            format!("\"TIME({src_precision})\""),
            format!("\"{target_sql}\""),
            ANSI_CONF.into(),
        ],
    )
}

fn cast_time_decimal_overflow_err(nanos: i64, precision: u8, scale: i8) -> UdfValueError {
    spark_udf_err(
        ErrorCode::Overflow,
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        "22003",
        SparkExceptionKind::Arithmetic,
        vec![
            format_nanos_decimal_9(nanos),
            precision.to_string(),
            scale.to_string(),
            ANSI_CONF.into(),
        ],
    )
}

fn datetime_out_of_bounds_err(msg: String) -> UdfValueError {
    spark_udf_err(
        ErrorCode::UserError,
        "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION",
        "22023",
        SparkExceptionKind::DateTime,
        vec![msg],
    )
}

fn invalid_time_unit_err(fn_name: &str, unit: &str) -> UdfValueError {
    spark_udf_err(
        ErrorCode::UserError,
        "INVALID_PARAMETER_VALUE.TIME_UNIT",
        "22023",
        SparkExceptionKind::SparkIllegalArgument,
        vec![
            format!("`{fn_name}`"),
            spark_sql_string_param(unit),
            "`unit`".into(),
        ],
    )
}

fn cannot_parse_time_err(input: &str, fmt: Option<&str>) -> UdfValueError {
    spark_udf_err(
        ErrorCode::UserError,
        "CANNOT_PARSE_TIME",
        "22010",
        SparkExceptionKind::DateTime,
        vec![
            spark_sql_string_param(input),
            spark_sql_string_param(fmt.unwrap_or(DEFAULT_TIME_FMT)),
        ],
    )
}

fn refusal_error(id: &'static str, msg: &str) -> UdfValueError {
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: format!("UNIMPLEMENTED [{id}]: {msg}"),
        detail: UserErrorDetail {
            error_class: id.into(),
            sqlstate: None,
            exception_kind: None,
            parameters: vec![],
        },
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Maps a pattern compilation error on `TIME` (`to_time` / `date_format(TIME, ...)`) to Spark
/// 4.3.0's `Iso8601TimeFormatter.validatePatternString()` error (`INVALID_DATETIME_PATTERN.WITH_SUGGESTION`,
/// SQLSTATE `22007`), while keeping implementation limits (`UnsupportedLength`) as structured
/// `U-datetime-pattern` refusals.
fn time_pattern_error_to_udf(pattern: &str, err: &PatternError) -> UdfValueError {
    if matches!(err, PatternError::UnsupportedLength) {
        return refusal_error("U-datetime-pattern", "datetime pattern exceeds limits");
    }
    let preview = truncate_utf8_bytes(pattern, MAX_ERROR_PATTERN_BYTES);
    spark_udf_err(
        ErrorCode::UserError,
        "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
        "22007",
        SparkExceptionKind::Runtime,
        vec![format!("'{preview}'"), DOCROOT.into()],
    )
}

fn check_empty_payload(payload: &[u8], name: &str) -> Result<(), UdfError> {
    if !payload.is_empty() {
        return Err(UdfFatalError::ContractViolation(format!("{name} expects empty payload")).into());
    }
    Ok(())
}

fn read_str_at<'a>(v: &'a Vector, row: usize) -> Option<std::borrow::Cow<'a, str>> {
    match v {
        Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) => {
            if nulls.as_ref().is_some_and(|bm| !bm.is_set(row)) {
                None
            } else {
                Some(std::borrow::Cow::Borrowed(views[row].as_str(buffers)))
            }
        }
        Vector::Constant(c) => match c.value() {
            ScalarValue::Utf8(s) => Some(std::borrow::Cow::Borrowed(s.as_str())),
            ScalarValue::Null(_) => None,
            _ => None,
        },
        _ => match v.get_scalar(row) {
            ScalarValue::Utf8(s) => Some(std::borrow::Cow::Owned(s)),
            _ => None,
        },
    }
}

fn parse_time_unit_nanos(unit: &str) -> Option<i64> {
    // Spark TimeTrunc/TimeDiff normalize units with `Locale.ROOT` Unicode `.toUpperCase`.
    match unit.to_uppercase().as_str() {
        "HOUR" => Some(NANOS_PER_HOUR),
        "MINUTE" => Some(NANOS_PER_MINUTE),
        "SECOND" => Some(NANOS_PER_SECOND),
        "MILLISECOND" => Some(NANOS_PER_MILLIS),
        "MICROSECOND" => Some(NANOS_PER_MICROS),
        _ => None,
    }
}

fn validate_nanos_range(nanos: i64) -> Result<i64, UdfValueError> {
    if (0..NANOS_PER_DAY).contains(&nanos) {
        Ok(nanos)
    } else {
        Err(datetime_out_of_bounds_err(format!(
            "Invalid TIME value: must be between 00:00:00 and 23:59:59.999999999, but got {nanos} nanoseconds"
        )))
    }
}

// ---------------------------------------------------------------------------
// 1. spark.cast_str_to_time@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CastStrTimePayload {
    pub ansi: bool,
    pub precision: u8,
}

impl CastStrTimePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkCastStrToTimeUdf;

impl ScalarUdf for SparkCastStrToTimeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_time", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_str_to_time expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("cast_str_to_time requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8] {
            return Err(UdfFatalError::ContractViolation("cast_str_to_time expected Utf8".into()).into());
        }
        let cfg = CastStrTimePayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad CastStrTimePayload: {e}")))?;
        if cfg.precision > 9 {
            return Err(UdfFatalError::ContractViolation(format!(
                "cast_str_to_time invalid precision {}",
                cfg.precision
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastStrToTimeBound { cfg }),
        ))
    }
}

struct SparkCastStrToTimeBound {
    cfg: CastStrTimePayload,
}
impl BoundUdf for SparkCastStrToTimeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToTimeState { cfg: self.cfg.clone() }))
    }
}
struct SparkCastStrToTimeState {
    cfg: CastStrTimePayload,
}
impl UdfState for SparkCastStrToTimeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(s) = read_str_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            match parse_spark_time_str(&s) {
                Some(nanos) => out.push(truncate_time_to_precision(nanos, self.cfg.precision)),
                None if self.cfg.ansi => {
                    return Err(cast_invalid_time_err(&s, self.cfg.precision).into());
                }
                None => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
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
// 2. spark.cast_time_to_str@1
// ---------------------------------------------------------------------------

struct SparkCastTimeToStrUdf;

impl ScalarUdf for SparkCastTimeToStrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_time_to_str", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_time_to_str expects 1 arg".into()).into());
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
        check_empty_payload(payload, "cast_time_to_str")?;
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("cast_time_to_str expected Int64".into()).into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastTimeToStrBound),
        ))
    }
}

struct SparkCastTimeToStrBound;
impl BoundUdf for SparkCastTimeToStrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastTimeToStrState))
    }
}
struct SparkCastTimeToStrState;
impl UdfState for SparkCastTimeToStrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = StringViewBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for i in 0..n {
            let Some(nanos) = read_i64_at(arg, i) else {
                out.append_null();
                continue;
            };
            let s = format_time_nanos(nanos);
            out.try_append_str(&s)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.cast_time_to_int@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CastTimeIntPayload {
    pub ansi: bool,
    pub src_precision: u8,
    pub target_bits: u8,
}

impl CastTimeIntPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkCastTimeToIntUdf;

impl ScalarUdf for SparkCastTimeToIntUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_time_to_int", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_time_to_int expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("cast_time_to_int requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("cast_time_to_int expected Int64".into()).into());
        }
        let cfg = CastTimeIntPayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad CastTimeIntPayload: {e}")))?;
        if cfg.src_precision > 9 {
            return Err(UdfFatalError::ContractViolation("invalid src_precision".into()).into());
        }
        let return_type = match cfg.target_bits {
            8 => DataType::Int8,
            16 => DataType::Int16,
            32 => DataType::Int32,
            64 => DataType::Int64,
            other => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "cast_time_to_int invalid target_bits {other}"
                ))
                .into());
            }
        };
        let can_overflow = matches!(cfg.target_bits, 8 | 16);
        Ok((
            UdfFacts {
                return_type,
                volatility: Volatility::Immutable,
                fallibility: if cfg.ansi && can_overflow {
                    Fallibility::Fallible
                } else {
                    Fallibility::Infallible
                },
                nullable: can_overflow,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastTimeToIntBound { cfg }),
        ))
    }
}

struct SparkCastTimeToIntBound {
    cfg: CastTimeIntPayload,
}
impl BoundUdf for SparkCastTimeToIntBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastTimeToIntState { cfg: self.cfg.clone() }))
    }
}
struct SparkCastTimeToIntState {
    cfg: CastTimeIntPayload,
}
impl UdfState for SparkCastTimeToIntState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut nulls: Option<MutableBitmap> = None;
        match self.cfg.target_bits {
            8 => {
                let mut out = MutableBuffer::<i8>::with_capacity(n);
                for i in 0..n {
                    let Some(nanos) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let secs = nanos.div_euclid(NANOS_PER_SECOND);
                    if let Ok(v) = i8::try_from(secs) {
                        out.push(v);
                    } else if self.cfg.ansi {
                        return Err(
                            cast_time_overflow_err(nanos, self.cfg.src_precision, "TINYINT").into(),
                        );
                    } else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                }
                Ok(Vector::Flat(FlatVector::Int8 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            16 => {
                let mut out = MutableBuffer::<i16>::with_capacity(n);
                for i in 0..n {
                    let Some(nanos) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let secs = nanos.div_euclid(NANOS_PER_SECOND);
                    if let Ok(v) = i16::try_from(secs) {
                        out.push(v);
                    } else if self.cfg.ansi {
                        return Err(
                            cast_time_overflow_err(nanos, self.cfg.src_precision, "SMALLINT").into(),
                        );
                    } else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                }
                Ok(Vector::Flat(FlatVector::Int16 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            32 => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                for i in 0..n {
                    let Some(nanos) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    out.push(nanos.div_euclid(NANOS_PER_SECOND) as i32);
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            64 => {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                for i in 0..n {
                    let Some(nanos) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    out.push(nanos.div_euclid(NANOS_PER_SECOND));
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            _ => Err(UdfFatalError::ContractViolation("unreachable target_bits".into()).into()),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. spark.cast_time_to_decimal@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CastTimeDecimalPayload {
    pub ansi: bool,
    pub precision: u8,
    pub scale: i8,
}

impl CastTimeDecimalPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkCastTimeToDecimalUdf;

impl ScalarUdf for SparkCastTimeToDecimalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_time_to_decimal", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(
                UdfValueError::InvalidArgument("cast_time_to_decimal expects 1 arg".into()).into(),
            );
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation(
            "cast_time_to_decimal requires explicit payload".into(),
        )
        .into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(
                UdfFatalError::ContractViolation("cast_time_to_decimal expected Int64".into()).into(),
            );
        }
        let cfg = CastTimeDecimalPayload::decode(payload).map_err(|e| {
            UdfFatalError::ContractViolation(format!("bad CastTimeDecimalPayload: {e}"))
        })?;
        if !(1..=38).contains(&cfg.precision) || cfg.scale < 0 || cfg.scale > cfg.precision as i8 {
            return Err(UdfFatalError::ContractViolation(format!(
                "cast_time_to_decimal invalid decimal({}, {})",
                cfg.precision, cfg.scale
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Decimal(cfg.precision, cfg.scale),
                volatility: Volatility::Immutable,
                fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastTimeToDecimalBound { cfg }),
        ))
    }
}

struct SparkCastTimeToDecimalBound {
    cfg: CastTimeDecimalPayload,
}
impl BoundUdf for SparkCastTimeToDecimalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastTimeToDecimalState { cfg: self.cfg.clone() }))
    }
}
struct SparkCastTimeToDecimalState {
    cfg: CastTimeDecimalPayload,
}
impl UdfState for SparkCastTimeToDecimalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i128>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(nanos) = read_i64_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            match decimal_cast(i128::from(nanos), 9, self.cfg.precision, self.cfg.scale) {
                Some(v) => out.push(v),
                None if self.cfg.ansi => {
                    return Err(cast_time_decimal_overflow_err(
                        nanos,
                        self.cfg.precision,
                        self.cfg.scale,
                    )
                    .into());
                }
                None => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: out.freeze(),
            precision: self.cfg.precision,
            scale: self.cfg.scale,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.cast_ts_to_time@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CastTsTimePayload {
    pub tz: String,
    pub ntz: bool,
    pub precision: u8,
}

impl CastTsTimePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkCastTsToTimeUdf;

impl ScalarUdf for SparkCastTsToTimeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_ts_to_time", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_ts_to_time expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::TimestampMicros] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("cast_ts_to_time requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::TimestampMicros] {
            return Err(UdfFatalError::ContractViolation(
                "cast_ts_to_time expected TimestampMicros".into(),
            )
            .into());
        }
        let cfg = CastTsTimePayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad CastTsTimePayload: {e}")))?;
        if cfg.precision > 9 {
            return Err(UdfFatalError::ContractViolation("invalid precision".into()).into());
        }
        let zone = if cfg.ntz {
            SparkZone::Fixed(0)
        } else {
            resolve_spark_zone(&cfg.tz).ok_or_else(|| {
                UdfFatalError::ContractViolation(format!("invalid timezone {}", cfg.tz))
            })?
        };
        let fallible = !cfg.ntz && matches!(zone, SparkZone::Iana(_));
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: if fallible {
                    Fallibility::Fallible
                } else {
                    Fallibility::Infallible
                },
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastTsToTimeBound {
                zone,
                ntz: cfg.ntz,
                precision: cfg.precision,
            }),
        ))
    }
}

struct SparkCastTsToTimeBound {
    zone: SparkZone,
    ntz: bool,
    precision: u8,
}
impl BoundUdf for SparkCastTsToTimeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastTsToTimeState {
            zone: self.zone,
            ntz: self.ntz,
            precision: self.precision,
        }))
    }
}
struct SparkCastTsToTimeState {
    zone: SparkZone,
    ntz: bool,
    precision: u8,
}
impl UdfState for SparkCastTsToTimeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::TimestampMicros { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation(
                "cast_ts_to_time expected TimestampMicros".into(),
            )
            .into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                continue;
            }
            let nanos = if self.ntz {
                values[i].rem_euclid(MICROS_PER_DAY) * NANOS_PER_MICROS
            } else {
                let (_, _, _, h, m, s, us) = self
                    .zone
                    .utc_micros_to_local_checked(values[i])
                    .map_err(|_| {
                        refusal_error(
                            "U-literal-zone",
                            "IANA timezone date outside supported transition horizon",
                        )
                    })?;
                i64::from(h) * NANOS_PER_HOUR
                    + i64::from(m) * NANOS_PER_MINUTE
                    + i64::from(s) * NANOS_PER_SECOND
                    + i64::from(us) * NANOS_PER_MICROS
            };
            out.push(truncate_time_to_precision(nanos, self.precision));
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.clone(),
        }))
    }
}

// ---------------------------------------------------------------------------
// 6. spark.cast_time_to_ts@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CastTimeTsPayload {
    pub tz: String,
    pub ntz: bool,
    pub current_date_days: i32,
}

impl CastTimeTsPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkCastTimeToTsUdf;

impl ScalarUdf for SparkCastTimeToTsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_time_to_ts", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_time_to_ts expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("cast_time_to_ts requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("cast_time_to_ts expected Int64".into()).into());
        }
        let cfg = CastTimeTsPayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad CastTimeTsPayload: {e}")))?;
        let parsed_zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfFatalError::ContractViolation(format!("invalid timezone {}", cfg.tz))
        })?;
        if !(MIN_SAFE_DATE_DAYS..=MAX_SAFE_DATE_DAYS).contains(&cfg.current_date_days) {
            return Err(UdfFatalError::ContractViolation(format!(
                "cast_time_to_ts current_date_days {} out of range",
                cfg.current_date_days
            ))
            .into());
        }
        let zone = if cfg.ntz { SparkZone::Fixed(0) } else { parsed_zone };
        if !cfg.ntz {
            // Verify BOTH endpoints of the day fit safely under `zone` (rejecting extreme fixed
            // offsets like +18:00 on -106751991 as well as IANA years past transition horizon) so
            // `invoke()` stays genuinely Infallible.
            let (y, mo, d) = civil_from_days(i64::from(cfg.current_date_days));
            zone.local_to_utc_micros_checked(y, mo, d, 0, 0, 0, 0).map_err(|_| {
                UdfFatalError::ContractViolation(format!(
                    "cast_time_to_ts current_date_days {} unsafe for tz {}",
                    cfg.current_date_days, cfg.tz
                ))
            })?;
            zone.local_to_utc_micros_checked(y, mo, d, 23, 59, 59, 999_999)
                .map_err(|_| {
                    UdfFatalError::ContractViolation(format!(
                        "cast_time_to_ts current_date_days {} unsafe for tz {}",
                        cfg.current_date_days, cfg.tz
                    ))
                })?;
        }
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastTimeToTsBound {
                zone,
                ntz: cfg.ntz,
                current_date_days: cfg.current_date_days,
            }),
        ))
    }
}

struct SparkCastTimeToTsBound {
    zone: SparkZone,
    ntz: bool,
    current_date_days: i32,
}
impl BoundUdf for SparkCastTimeToTsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastTimeToTsState {
            zone: self.zone,
            ntz: self.ntz,
            current_date_days: self.current_date_days,
        }))
    }
}
struct SparkCastTimeToTsState {
    zone: SparkZone,
    ntz: bool,
    current_date_days: i32,
}
impl UdfState for SparkCastTimeToTsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let (y, mo, d) = civil_from_days(i64::from(self.current_date_days));
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(nanos) = read_i64_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let micros_of_day = nanos.div_euclid(NANOS_PER_MICROS);
            let ts = if self.ntz {
                let total_us = i128::from(self.current_date_days) * i128::from(MICROS_PER_DAY)
                    + i128::from(micros_of_day);
                i64::try_from(total_us).map_err(|_| {
                    UdfFatalError::ContractViolation("current_date + time overflow".into())
                })?
            } else {
                let h = (micros_of_day / 3_600_000_000) as u32;
                let rem = micros_of_day % 3_600_000_000;
                let min = (rem / 60_000_000) as u32;
                let rem = rem % 60_000_000;
                let s = (rem / MICROS_PER_SECOND) as u32;
                let us = (rem % MICROS_PER_SECOND) as u32;
                self.zone
                    .local_to_utc_micros_checked(y, mo, d, h, min, s, us)
                    .map_err(|_| {
                        UdfFatalError::ContractViolation("current_date + time overflow".into())
                    })?
            };
            out.push(ts);
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 7. spark.make_time@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MakeTimePayload {
    pub ansi: bool,
}

impl MakeTimePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkMakeTimeUdf;

impl ScalarUdf for SparkMakeTimeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_time", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("make_time expects 3 args".into()).into());
        }
        let sec_ty = match &req.argument_types[2] {
            DataType::Float64 | DataType::Float32 => DataType::Float64,
            _ => DataType::Decimal(16, 6),
        };
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Int32, DataType::Int32, sec_ty],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("make_time requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = MakeTimePayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad MakeTimePayload: {e}")))?;
        if arg_types.len() != 3
            || arg_types[0] != DataType::Int32
            || arg_types[1] != DataType::Int32
            || !matches!(
                arg_types[2],
                DataType::Decimal(16, 6) | DataType::Float64
            )
        {
            return Err(UdfFatalError::ContractViolation(format!(
                "make_time unexpected arg_types {arg_types:?}"
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkMakeTimeBound {
                sec_is_float: arg_types[2] == DataType::Float64,
                ansi: cfg.ansi,
            }),
        ))
    }
}

struct SparkMakeTimeBound {
    sec_is_float: bool,
    ansi: bool,
}
impl BoundUdf for SparkMakeTimeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeTimeState {
            sec_is_float: self.sec_is_float,
            ansi: self.ansi,
        }))
    }
}
struct SparkMakeTimeState {
    sec_is_float: bool,
    ansi: bool,
}

fn eval_make_time_unscaled(hour: i32, minute: i32, unscaled_micros: i128) -> Result<i64, UdfValueError> {
    // Exact port of Spark `DateTimeUtils.makeTime(hours, minutes, secsAndMicros: Decimal(16, 6))`.
    let full_secs = unscaled_micros.div_euclid(i128::from(MICROS_PER_SECOND));
    if full_secs < 0 || full_secs > i128::from(i32::MAX) {
        let trunc_secs = unscaled_micros / i128::from(MICROS_PER_SECOND);
        return Err(datetime_out_of_bounds_err(format!(
            "Invalid value for SecondOfMinute (valid values 0 - 59): {trunc_secs}"
        )));
    }
    if !(0..=23).contains(&hour) {
        return Err(datetime_out_of_bounds_err(format!(
            "Invalid value for HourOfDay (valid values 0 - 23): {hour}"
        )));
    }
    if !(0..=59).contains(&minute) {
        return Err(datetime_out_of_bounds_err(format!(
            "Invalid value for MinuteOfHour (valid values 0 - 59): {minute}"
        )));
    }
    if full_secs > 59 {
        return Err(datetime_out_of_bounds_err(format!(
            "Invalid value for SecondOfMinute (valid values 0 - 59): {full_secs}"
        )));
    }
    let micros_rem = unscaled_micros.rem_euclid(i128::from(MICROS_PER_SECOND)) as i64;
    Ok(i64::from(hour) * NANOS_PER_HOUR
        + i64::from(minute) * NANOS_PER_MINUTE
        + (full_secs as i64) * NANOS_PER_SECOND
        + micros_rem * NANOS_PER_MICROS)
}

impl UdfState for SparkMakeTimeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let h_vec = &batch.args()[0];
        let m_vec = &batch.args()[1];
        let s_vec = &batch.args()[2];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        let mut sci_buf = String::with_capacity(32);
        for i in 0..n {
            let (Some(h), Some(m)) = (read_i64_at(h_vec, i), read_i64_at(m_vec, i)) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let unscaled = if self.sec_is_float {
                let Some(f) = read_f64_at(s_vec, i) else {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    continue;
                };
                if !f.is_finite() {
                    // Spark Cast.scala:1404 catches NumberFormatException on NaN/Inf -> NULL
                    // in both ANSI and Legacy modes.
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    continue;
                }
                // Exact port of Spark `changePrecision(Decimal(f), DecimalType(16, 6))`:
                // shortest round-trip IEEE-754 decimal representation + HALF_UP to (16, 6).
                sci_buf.clear();
                let _ = write!(&mut sci_buf, "{f:e}");
                match parse_spark_decimal_str(&sci_buf, 16, 6) {
                    Ok(v) => v,
                    Err(DecimalParseError::Overflow) if !self.ansi => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    Err(DecimalParseError::Overflow) => {
                        return Err(spark_udf_err(
                            ErrorCode::Overflow,
                            "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
                            "22003",
                            SparkExceptionKind::Arithmetic,
                            vec![format!("{f}"), "16".into(), "6".into(), ANSI_CONF.into()],
                        )
                        .into());
                    }
                    Err(DecimalParseError::InvalidInput) => {
                        return Err(UdfFatalError::ContractViolation(format!(
                            "unexpected float formatting {sci_buf:?}"
                        ))
                        .into());
                    }
                }
            } else {
                let Some(d) = read_decimal_at(s_vec, i) else {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    continue;
                };
                d
            };
            out.push(eval_make_time_unscaled(h as i32, m as i32, unscaled)?);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 8. spark.time_trunc@1
// ---------------------------------------------------------------------------

struct SparkTimeTruncUdf;

impl ScalarUdf for SparkTimeTruncUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_trunc", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("time_trunc expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Int64],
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
        check_empty_payload(payload, "time_trunc")?;
        if arg_types != [DataType::Utf8, DataType::Int64] {
            return Err(
                UdfFatalError::ContractViolation("time_trunc expected (Utf8, Int64)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimeTruncBound),
        ))
    }
}

struct SparkTimeTruncBound;
impl BoundUdf for SparkTimeTruncBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimeTruncState))
    }
}
struct SparkTimeTruncState;
impl UdfState for SparkTimeTruncState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let unit_vec = &batch.args()[0];
        let time_vec = &batch.args()[1];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let (Some(unit), Some(nanos)) = (read_str_at(unit_vec, i), read_i64_at(time_vec, i)) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let Some(unit_ns) = parse_time_unit_nanos(&unit) else {
                return Err(invalid_time_unit_err("time_trunc", &unit).into());
            };
            out.push((nanos / unit_ns) * unit_ns);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 9. spark.time_diff@1
// ---------------------------------------------------------------------------

struct SparkTimeDiffUdf;

impl ScalarUdf for SparkTimeDiffUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_diff", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("time_diff expects 3 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Int64, DataType::Int64],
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
        check_empty_payload(payload, "time_diff")?;
        if arg_types != [DataType::Utf8, DataType::Int64, DataType::Int64] {
            return Err(UdfFatalError::ContractViolation(
                "time_diff expected (Utf8, Int64, Int64)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimeDiffBound),
        ))
    }
}

struct SparkTimeDiffBound;
impl BoundUdf for SparkTimeDiffBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimeDiffState))
    }
}
struct SparkTimeDiffState;
impl UdfState for SparkTimeDiffState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let unit_vec = &batch.args()[0];
        let start_vec = &batch.args()[1];
        let end_vec = &batch.args()[2];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let (Some(unit), Some(start_ns), Some(end_ns)) = (
                read_str_at(unit_vec, i),
                read_i64_at(start_vec, i),
                read_i64_at(end_vec, i),
            ) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let Some(unit_ns) = parse_time_unit_nanos(&unit) else {
                return Err(invalid_time_unit_err("time_diff", &unit).into());
            };
            out.push((end_ns - start_ns) / unit_ns);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 10. spark.time_from_units@1 (`time_from_seconds`, `time_from_millis`, `time_from_micros`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeFromUnit {
    Seconds,
    Millis,
    Micros,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeFromUnitsPayload {
    pub unit: TimeFromUnit,
}

impl TimeFromUnitsPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkTimeFromUnitsUdf;

impl ScalarUdf for SparkTimeFromUnitsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_from_units", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("time_from_units expects 1 arg".into()).into());
        }
        let arg_ty = match &req.argument_types[0] {
            DataType::Decimal(precision, scale) => DataType::Decimal(*precision, *scale),
            DataType::Float64 | DataType::Float32 => DataType::Float64,
            _ => DataType::Int64,
        };
        Ok(ResolvedSignature { argument_types: vec![arg_ty] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("time_from_units requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types.len() != 1 {
            return Err(UdfFatalError::ContractViolation("time_from_units expects 1 arg".into()).into());
        }
        let cfg = TimeFromUnitsPayload::decode(payload).map_err(|e| {
            UdfFatalError::ContractViolation(format!("bad TimeFromUnitsPayload: {e}"))
        })?;
        let input_kind = match (&arg_types[0], cfg.unit) {
            (DataType::Int64, _) => TimeFromInputKind::Int64,
            (DataType::Float64, TimeFromUnit::Seconds) => TimeFromInputKind::Float64,
            (DataType::Decimal(_, scale), TimeFromUnit::Seconds) => {
                if *scale < 0 || *scale > 38 {
                    return Err(UdfFatalError::ContractViolation("invalid decimal scale".into()).into());
                }
                TimeFromInputKind::Decimal(*scale)
            }
            _ => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "time_from_units invalid input {:?} for {:?}",
                    arg_types[0], cfg.unit
                ))
                .into());
            }
        };
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimeFromUnitsBound {
                unit: cfg.unit,
                input_kind,
            }),
        ))
    }
}

#[derive(Clone, Copy)]
enum TimeFromInputKind {
    Int64,
    Float64,
    Decimal(i8),
}

struct SparkTimeFromUnitsBound {
    unit: TimeFromUnit,
    input_kind: TimeFromInputKind,
}
impl BoundUdf for SparkTimeFromUnitsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimeFromUnitsState {
            unit: self.unit,
            input_kind: self.input_kind,
        }))
    }
}
struct SparkTimeFromUnitsState {
    unit: TimeFromUnit,
    input_kind: TimeFromInputKind,
}

fn decimal_seconds_to_nanos_exact(unscaled: i128, scale: i8) -> Result<i64, UdfValueError> {
    // Exact port of `seconds.toJavaBigDecimal.multiply(BigDecimal(1_000_000_000)).longValueExact()`.
    let overflow_err = || datetime_out_of_bounds_err("Overflow in TIME conversion".into());
    let nanos_128 = if scale <= 9 {
        let factor = 10_i128.pow((9 - scale) as u32);
        unscaled.checked_mul(factor).ok_or_else(overflow_err)?
    } else {
        let divisor = 10_i128.pow((scale - 9) as u32);
        if unscaled % divisor != 0 {
            return Err(overflow_err());
        }
        unscaled / divisor
    };
    let nanos = i64::try_from(nanos_128).map_err(|_| overflow_err())?;
    validate_nanos_range(nanos)
}

impl UdfState for SparkTimeFromUnitsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let nanos = match self.input_kind {
                TimeFromInputKind::Int64 => {
                    let Some(v) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let mult = match self.unit {
                        TimeFromUnit::Seconds => NANOS_PER_SECOND,
                        TimeFromUnit::Millis => NANOS_PER_MILLIS,
                        TimeFromUnit::Micros => NANOS_PER_MICROS,
                    };
                    let prod = v.checked_mul(mult).ok_or_else(|| {
                        datetime_out_of_bounds_err("Overflow in TIME conversion".into())
                    })?;
                    validate_nanos_range(prod)?
                }
                TimeFromInputKind::Float64 => {
                    let Some(v) = read_f64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    if v.is_nan() || v.is_infinite() {
                        return Err(datetime_out_of_bounds_err(
                            "Cannot convert NaN or Infinite value to TIME".into(),
                        )
                        .into());
                    }
                    let ns = (v * (NANOS_PER_SECOND as f64)) as i64;
                    validate_nanos_range(ns)?
                }
                TimeFromInputKind::Decimal(scale) => {
                    let Some(v) = read_decimal_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    decimal_seconds_to_nanos_exact(v, scale)?
                }
            };
            out.push(nanos);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 11. spark.time_to_seconds@1
// ---------------------------------------------------------------------------

struct SparkTimeToSecondsUdf;

impl ScalarUdf for SparkTimeToSecondsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_to_seconds", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("time_to_seconds expects 1 arg".into()).into());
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
        check_empty_payload(payload, "time_to_seconds")?;
        if arg_types != [DataType::Int64] {
            return Err(
                UdfFatalError::ContractViolation("time_to_seconds expected Int64".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Decimal(14, 6),
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimeToSecondsBound),
        ))
    }
}

struct SparkTimeToSecondsBound;
impl BoundUdf for SparkTimeToSecondsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimeToSecondsState))
    }
}
struct SparkTimeToSecondsState;
impl UdfState for SparkTimeToSecondsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i128>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(nanos) = read_i64_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            // Exact port of `Decimal(nanos) / Decimal(1_000_000_000)` with `changePrecision(14, 6)`
            // (HALF_UP rounding from scale 9 to scale 6).
            let rounded = decimal_cast(i128::from(nanos), 9, 14, 6).unwrap_or(0);
            out.push(rounded);
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: out.freeze(),
            precision: 14,
            scale: 6,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 12. spark.time_to_units@1 (`time_to_millis`, `time_to_micros`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeToUnit {
    Millis,
    Micros,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeToUnitsPayload {
    pub unit: TimeToUnit,
}

impl TimeToUnitsPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkTimeToUnitsUdf;

impl ScalarUdf for SparkTimeToUnitsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_to_units", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("time_to_units expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("time_to_units requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("time_to_units expected Int64".into()).into());
        }
        let cfg = TimeToUnitsPayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad TimeToUnitsPayload: {e}")))?;
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimeToUnitsBound { unit: cfg.unit }),
        ))
    }
}

struct SparkTimeToUnitsBound {
    unit: TimeToUnit,
}
impl BoundUdf for SparkTimeToUnitsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimeToUnitsState { unit: self.unit }))
    }
}
struct SparkTimeToUnitsState {
    unit: TimeToUnit,
}
impl UdfState for SparkTimeToUnitsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let divisor = match self.unit {
            TimeToUnit::Millis => NANOS_PER_MILLIS,
            TimeToUnit::Micros => NANOS_PER_MICROS,
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(nanos) = read_i64_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            out.push(nanos.div_euclid(divisor));
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 13. spark.to_time@1 (`to_time(str[, fmt])`, `try_to_time(str[, fmt])`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToTimePayload {
    pub pattern: Option<String>,
    pub is_try: bool,
}

impl ToTimePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkToTimeUdf;

impl ScalarUdf for SparkToTimeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "to_time", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        match req.argument_types.len() {
            1 => Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] }),
            2 => Ok(ResolvedSignature {
                argument_types: vec![DataType::Utf8, DataType::Utf8],
            }),
            _ => Err(UdfValueError::InvalidArgument("to_time expects 1 or 2 args".into()).into()),
        }
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("to_time requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if !(arg_types == [DataType::Utf8] || arg_types == [DataType::Utf8, DataType::Utf8]) {
            return Err(UdfFatalError::ContractViolation("to_time expected Utf8 arg(s)".into()).into());
        }
        let cfg = ToTimePayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad ToTimePayload: {e}")))?;
        if arg_types.len() == 2 && cfg.pattern.is_some() {
            return Err(UdfFatalError::ContractViolation(
                "to_time 2-arg form cannot have static pattern".into(),
            )
            .into());
        }
        let compiled = match &cfg.pattern {
            None => None,
            Some(pat) => match compile_dt_pattern(pat, true) {
                Ok(c) if time_pattern_supported(&c) => Some(Ok(c)),
                Ok(_) => {
                    return Err(UdfFatalError::ContractViolation(format!(
                        "unsupported to_time pattern in payload: {pat}"
                    ))
                    .into());
                }
                Err(PatternError::UnsupportedLength) => {
                    return Err(UdfFatalError::ContractViolation(
                        "oversized to_time pattern in payload".into(),
                    )
                    .into());
                }
                Err(e) => Some(Err(e)),
            },
        };
        let dynamic_fmt = arg_types.len() == 2;
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: if dynamic_fmt || !cfg.is_try {
                    Fallibility::Fallible
                } else {
                    Fallibility::Infallible
                },
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkToTimeBound {
                pattern: cfg.pattern,
                compiled,
                is_try: cfg.is_try,
                dynamic_fmt,
            }),
        ))
    }
}

struct SparkToTimeBound {
    pattern: Option<String>,
    compiled: Option<Result<CompiledPattern, PatternError>>,
    is_try: bool,
    dynamic_fmt: bool,
}
impl BoundUdf for SparkToTimeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkToTimeState {
            pattern: self.pattern.clone(),
            compiled: self.compiled.clone(),
            is_try: self.is_try,
            dynamic_fmt: self.dynamic_fmt,
            cached_fmt: None,
        }))
    }
}
struct SparkToTimeState {
    pattern: Option<String>,
    compiled: Option<Result<CompiledPattern, PatternError>>,
    is_try: bool,
    dynamic_fmt: bool,
    cached_fmt: Option<(String, CompiledPattern)>,
}
impl UdfState for SparkToTimeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let str_vec = &batch.args()[0];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;

        if self.dynamic_fmt {
            let fmt_vec = &batch.args()[1];
            for i in 0..n {
                let (Some(s), Some(fmt)) = (read_str_at(str_vec, i), read_str_at(fmt_vec, i)) else {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    continue;
                };
                let hit = self
                    .cached_fmt
                    .as_ref()
                    .is_some_and(|(prev, _)| prev.as_str() == fmt.as_ref());
                if !hit {
                    match compile_dt_pattern(&fmt, true) {
                        Ok(c) if time_pattern_supported(&c) => {
                            // `compile_dt_pattern` already guarantees `fmt.len() <= MAX_PATTERN_LEN`.
                            self.cached_fmt = Some((fmt.into_owned(), c));
                        }
                        Ok(_) => {
                            return Err(refusal_error(
                                "U-datetime-pattern",
                                "unsupported dynamic to_time pattern",
                            )
                            .into());
                        }
                        Err(PatternError::UnsupportedLength) => {
                            return Err(refusal_error(
                                "U-datetime-pattern",
                                "dynamic to_time pattern exceeds limits",
                            )
                            .into());
                        }
                        Err(_) if self.is_try => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                            continue;
                        }
                        Err(e) => return Err(time_pattern_error_to_udf(&fmt, &e).into()),
                    }
                }
                let (pat_str, compiled) = self.cached_fmt.as_ref().unwrap();
                match parse_time_with_pattern(&s, compiled) {
                    Some(nanos) => out.push(nanos),
                    None if self.is_try => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    None => return Err(cannot_parse_time_err(&s, Some(pat_str)).into()),
                }
            }
        } else {
            for i in 0..n {
                let Some(s) = read_str_at(str_vec, i) else {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    continue;
                };
                let parsed = match &self.compiled {
                    None => parse_spark_time_str(&s),
                    Some(Ok(compiled)) => parse_time_with_pattern(&s, compiled),
                    Some(Err(_)) if self.is_try => None,
                    Some(Err(e)) => {
                        return Err(time_pattern_error_to_udf(
                            self.pattern.as_deref().unwrap_or(""),
                            e,
                        )
                        .into());
                    }
                };
                match parsed {
                    Some(nanos) => out.push(nanos),
                    None if self.is_try => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    None => return Err(cannot_parse_time_err(&s, self.pattern.as_deref()).into()),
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
// 14. spark.time_part@1 (`hour`, `minute`, `second`, `extract(field FROM time)`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimePartField {
    Hour,
    Minute,
    Second,
    SecondWithFraction(u8),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimePartPayload {
    pub field: TimePartField,
}

impl TimePartPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkTimePartUdf;

impl ScalarUdf for SparkTimePartUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_part", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("time_part expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("time_part requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("time_part expected Int64".into()).into());
        }
        let cfg = TimePartPayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad TimePartPayload: {e}")))?;
        let return_type = match cfg.field {
            TimePartField::Hour | TimePartField::Minute | TimePartField::Second => DataType::Int32,
            TimePartField::SecondWithFraction(p) => {
                if p > 9 {
                    return Err(UdfFatalError::ContractViolation("invalid precision".into()).into());
                }
                DataType::Decimal(2 + p, p as i8)
            }
        };
        Ok((
            UdfFacts {
                return_type,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimePartBound { field: cfg.field }),
        ))
    }
}

struct SparkTimePartBound {
    field: TimePartField,
}
impl BoundUdf for SparkTimePartBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimePartState { field: self.field }))
    }
}
struct SparkTimePartState {
    field: TimePartField,
}
impl UdfState for SparkTimePartState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut nulls: Option<MutableBitmap> = None;
        match self.field {
            TimePartField::SecondWithFraction(p) => {
                let scale_factor = 10_i128.pow(u32::from(p));
                let div_factor = 10_i64.pow(u32::from(9 - p));
                let mut out = MutableBuffer::<i128>::with_capacity(n);
                for i in 0..n {
                    let Some(nanos) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let secs = (nanos / NANOS_PER_SECOND) % 60;
                    let frac_scaled = (nanos % NANOS_PER_SECOND) / div_factor;
                    out.push(i128::from(secs) * scale_factor + i128::from(frac_scaled));
                }
                Ok(Vector::Flat(FlatVector::Decimal128 {
                    values: out.freeze(),
                    precision: 2 + p,
                    scale: p as i8,
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            field => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                for i in 0..n {
                    let Some(nanos) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let v = match field {
                        TimePartField::Hour => (nanos / NANOS_PER_HOUR) as i32,
                        TimePartField::Minute => ((nanos % NANOS_PER_HOUR) / NANOS_PER_MINUTE) as i32,
                        TimePartField::Second => {
                            ((nanos % NANOS_PER_MINUTE) / NANOS_PER_SECOND) as i32
                        }
                        TimePartField::SecondWithFraction(_) => unreachable!(),
                    };
                    out.push(v);
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 15. spark.time_format@1 (`date_format` / `to_char` / `to_varchar` on TIME)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeFormatPayload {
    pub pattern: String,
    pub err: Option<PatternError>,
}

impl TimeFormatPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkTimeFormatUdf;

impl ScalarUdf for SparkTimeFormatUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "time_format", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("time_format expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int64] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("time_format requires explicit payload".into()).into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Int64] {
            return Err(UdfFatalError::ContractViolation("time_format expected Int64".into()).into());
        }
        let cfg = TimeFormatPayload::decode(payload)
            .map_err(|e| UdfFatalError::ContractViolation(format!("bad TimeFormatPayload: {e}")))?;
        let compiled = match cfg.err {
            Some(e) => Err(e),
            None => {
                let c = compile_dt_pattern(&cfg.pattern, false).map_err(|e| {
                    UdfFatalError::ContractViolation(format!("bad time_format pattern: {e:?}"))
                })?;
                if !time_pattern_supported(&c) {
                    return Err(UdfFatalError::ContractViolation(format!(
                        "unsupported time_format pattern: {}",
                        cfg.pattern
                    ))
                    .into());
                }
                Ok(c)
            }
        };
        let fallible = compiled.is_err();
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: if fallible {
                    Fallibility::Fallible
                } else {
                    Fallibility::Infallible
                },
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimeFormatBound {
                pattern: cfg.pattern,
                compiled,
            }),
        ))
    }
}

struct SparkTimeFormatBound {
    pattern: String,
    compiled: Result<CompiledPattern, PatternError>,
}
impl BoundUdf for SparkTimeFormatBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimeFormatState {
            pattern: self.pattern.clone(),
            compiled: self.compiled.clone(),
        }))
    }
}
struct SparkTimeFormatState {
    pattern: String,
    compiled: Result<CompiledPattern, PatternError>,
}
impl UdfState for SparkTimeFormatState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let compiled = match &self.compiled {
            Ok(c) => c,
            Err(e) => return Err(time_pattern_error_to_udf(&self.pattern, e).into()),
        };
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = StringViewBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut buf = String::with_capacity(32);
        for i in 0..n {
            let Some(nanos) = read_i64_at(arg, i) else {
                out.append_null();
                continue;
            };
            buf.clear();
            format_time_elems(&compiled.elems, nanos, &mut buf);
            out.try_append_str(&buf)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 16. spark.subtract_times@1 (`TIME - TIME`, `try_subtract(TIME, TIME)`)
// ---------------------------------------------------------------------------

struct SparkSubtractTimesUdf;

impl ScalarUdf for SparkSubtractTimesUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "subtract_times", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("subtract_times expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Int64, DataType::Int64],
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
        check_empty_payload(payload, "subtract_times")?;
        if arg_types != [DataType::Int64, DataType::Int64] {
            return Err(
                UdfFatalError::ContractViolation("subtract_times expected (Int64, Int64)".into())
                    .into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkSubtractTimesBound),
        ))
    }
}

struct SparkSubtractTimesBound;
impl BoundUdf for SparkSubtractTimesBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkSubtractTimesState))
    }
}
struct SparkSubtractTimesState;
impl UdfState for SparkSubtractTimesState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let lhs = &batch.args()[0];
        let rhs = &batch.args()[1];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let (Some(a), Some(b)) = (read_i64_at(lhs, i), read_i64_at(rhs, i)) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            // Exact port of `DateTimeUtils.subtractTimes(endNanos, startNanos)`:
            // `(endNanos - startNanos) / NANOS_PER_MICROS` (truncating toward zero).
            let diff = a
                .checked_sub(b)
                .ok_or_else(|| UdfFatalError::ContractViolation("subtract_times overflow".into()))?;
            out.push(diff / NANOS_PER_MICROS);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 17. spark.make_timestamp_date_time@1 (`make_timestamp(date, time)`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MakeTimestampDateTimePayload {
    pub tz: String,
}

impl MakeTimestampDateTimePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkMakeTimestampDateTimeUdf;

impl ScalarUdf for SparkMakeTimestampDateTimeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_timestamp_date_time", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let mut argument_types = vec![DataType::Date32, DataType::Int64];
        match req.argument_types.len() {
            2 => {}
            3 => argument_types.push(DataType::Utf8),
            _ => {
                return Err(UdfValueError::InvalidArgument(
                    "make_timestamp_date_time expects 2 or 3 args".into(),
                )
                .into());
            }
        }
        Ok(ResolvedSignature { argument_types })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation(
            "make_timestamp_date_time requires explicit payload".into(),
        )
        .into())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if !matches!(arg_types, [DataType::Date32, DataType::Int64] | [DataType::Date32, DataType::Int64, DataType::Utf8]) {
            return Err(UdfFatalError::ContractViolation(format!(
                "make_timestamp_date_time unexpected arg_types {arg_types:?}"
            ))
            .into());
        }
        let cfg = MakeTimestampDateTimePayload::decode(payload).map_err(|e| {
            UdfFatalError::ContractViolation(format!("bad MakeTimestampDateTimePayload: {e}"))
        })?;
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfFatalError::ContractViolation(format!("invalid session tz {}", cfg.tz))
        })?;
        // Both `make_timestamp(date, time[, zone])` and `try_make_timestamp(date, time[, zone])`
        // delegate to `MakeTimestampFromDateTime` in Spark 4.3.0 (datetimeExpressions.scala:4360,
        // `DateTimeUtils.makeTimestamp` at DateTimeUtils.scala:1198-1215), which throws
        // `INVALID_TIMEZONE` and `ArithmeticException: long overflow` and never produces NULL
        // from non-null inputs.
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkMakeTimestampDateTimeBound { zone, has_tz_arg: arg_types.len() == 3 }),
        ))
    }
}

struct SparkMakeTimestampDateTimeBound {
    zone: SparkZone,
    has_tz_arg: bool,
}
impl BoundUdf for SparkMakeTimestampDateTimeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeTimestampDateTimeState {
            zone: self.zone,
            has_tz_arg: self.has_tz_arg,
        }))
    }
}
struct SparkMakeTimestampDateTimeState {
    zone: SparkZone,
    has_tz_arg: bool,
}
impl UdfState for SparkMakeTimestampDateTimeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 {
            values: dates,
            nulls: date_nulls,
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "make_timestamp_date_time expected Date32".into(),
            )
            .into());
        };
        let time_vec = &batch.args()[1];
        let tz_vec = match batch.args().get(2) {
            Some(Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. })) if self.has_tz_arg => {
                Some((views, buffers, nulls))
            }
            None if !self.has_tz_arg => None,
            _ => {
                return Err(UdfFatalError::ContractViolation(
                    "make_timestamp_date_time expected Utf8 zone".into(),
                )
                .into());
            }
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if date_nulls.as_ref().is_some_and(|bm| !bm.is_set(i))
                || tz_vec.is_some_and(|(_, _, tn)| tn.as_ref().is_some_and(|bm| !bm.is_set(i)))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let Some(nanos) = read_i64_at(time_vec, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            // `DateTimeUtils.makeTimestamp(days, nanos, UTF8String)` resolves the zone first.
            let zone = match tz_vec {
                Some((views, buffers, _)) => {
                    let tz = views[i].as_str(buffers);
                    if is_unverified_zone_id(tz) {
                        return Err(refusal_error("U-literal-zone", "zone ID unverified against the JDK").into());
                    }
                    resolve_spark_zone_exact(tz).ok_or_else(|| invalid_timezone_error(tz))?
                }
                None => self.zone,
            };
            let (y, mo, d) = civil_from_days(i64::from(dates[i]));
            let micros_of_day = nanos.div_euclid(NANOS_PER_MICROS);
            let h = (micros_of_day / 3_600_000_000) as u32;
            let rem = micros_of_day % 3_600_000_000;
            let min = (rem / 60_000_000) as u32;
            let rem = rem % 60_000_000;
            let s = (rem / MICROS_PER_SECOND) as u32;
            let us = (rem % MICROS_PER_SECOND) as u32;
            match zone.local_to_utc_micros_checked(y, mo, d, h, min, s, us) {
                Ok(ts) => out.push(ts),
                Err(ZoneConvError::Overflow) => return Err(plain_arith_overflow_error().into()),
                Err(ZoneConvError::UnsupportedIanaRange) => {
                    return Err(refusal_error(
                        "U-literal-zone",
                        "IANA timezone date outside supported transition horizon",
                    )
                    .into());
                }
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}
