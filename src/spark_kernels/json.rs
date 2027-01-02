//! Vectorized Spark 4.3.0 JSON scalar kernels:
//! - `spark.json_array_length@1` (`json_array_length(string) -> int`)
//! - `spark.json_object_keys@1` (`json_object_keys(string) -> array<string>`)
//! - `spark.to_json@1` (`to_json(variant[, options]) -> string`)
//! - `spark.from_json@1` (`from_json(string, schema[, options]) -> variant`)
//! - `spark.schema_of_json@1` (`schema_of_json(string[, options]) -> string`)
//!
//! `json_array_length` and `json_object_keys` match Spark 4.3.0 `JsonExpressionUtils.java`
//! backed by `SharedFactory.jsonFactory()` (`ALLOW_UNESCAPED_CONTROL_CHARS` and
//! `ALLOW_SINGLE_QUOTES`).
//!
//! `to_json`, `from_json`, and `schema_of_json` match Spark 4.3.0 `StructsToJson`,
//! `JsonToStructs`, `SchemaOfJson`, `JacksonGenerator`, `JacksonParser`, `FailureSafeParser`,
//! and `JsonInferSchema`.

use std::cmp::Ordering;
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
use goose_variant::{VariantBuilder, VariantRef};
use goose_vector::{
    FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder, VariantVectorBuilder, Vector,
};
use serde::{Deserialize, Serialize};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::cast::{
    SparkZone, is_unverified_zone_id, names_unverified_zone, parse_spark_date_str, parse_spark_decimal_str,
    parse_spark_timestamp_ntz_str_without_zone, parse_spark_timestamp_str_checked,
    resolve_spark_zone_exact,
};
use super::complex::{float_name, float32_name, refusal_error};
use super::datetime::civil_from_days;
use super::dt_format::{
    CompiledPattern, ParseDtErr, PatternElem, PatternError, compile_dt_pattern, format_elems_with_zone,
    has_unsupported_dt_field, parse_date_with_compiled, parse_with_compiled_zoned,
    pattern_error_to_udf, pattern_has_era,
};
use super::interval::{
    DayTimeField, IntervalParseErr, YearMonthField, cast_string_to_dt_interval,
    cast_string_to_ym_interval, format_dt_ansi, format_ym_ansi,
};
use super::string::encode_base64_spark;
use super::time::{
    NANOS_PER_DAY, format_time_elems, format_time_nanos, parse_spark_time_str,
    parse_time_with_pattern, time_pattern_supported, truncate_time_to_precision,
};
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

/// Jackson 2.21 `StreamReadConstraints` defaults used by Spark 4.3.0.
const MAX_JSON_DEPTH: usize = 1000;
const MAX_JSON_NUMBER_LEN: usize = 1000;
const MAX_JSON_NAME_LEN: usize = 50_000;
const MAX_JSON_ROW_BYTES: usize = 16 * 1024 * 1024;
const MAX_JSON_BATCH_BYTES: usize = 64 * 1024 * 1024;
/// Logical nesting limit for JSON schemas. The compact payload encoding spends three JSON
/// levels per schema level, and `serde_json` refuses documents deeper than 128 levels.
pub const MAX_SCHEMA_DEPTH: usize = 32;
/// Bound for the recursive walkers that follow input nesting rather than schema nesting.
const MAX_SAFE_RECURSION_DEPTH: usize = 128;

const DEFAULT_DATE_FORMAT: &str = "yyyy-MM-dd";
const DEFAULT_TIMESTAMP_FORMAT: &str = "yyyy-MM-dd'T'HH:mm:ss[.SSS][XXXXX]";
const DEFAULT_TIMESTAMP_NTZ_FORMAT: &str = "yyyy-MM-dd'T'HH:mm:ss[.SSS]";
/// `TimeFormatter.defaultPattern`.
const DEFAULT_TIME_FORMAT: &str = "HH:mm:ss";

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkJsonArrayLengthUdf))?;
    builder.register_scalar(Arc::new(SparkJsonObjectKeysUdf))?;
    builder.register_scalar(Arc::new(SparkToJsonUdf))?;
    builder.register_scalar(Arc::new(SparkFromJsonUdf))?;
    builder.register_scalar(Arc::new(SparkSchemaOfJsonUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Compact logical schema tree for JSON UDF payloads (<= 4096 bytes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum JsonTypeNode {
    #[serde(rename = "n")]
    Null,
    #[serde(rename = "b")]
    Boolean,
    #[serde(rename = "i1")]
    Byte,
    #[serde(rename = "i2")]
    Short,
    #[serde(rename = "i4")]
    Int,
    #[serde(rename = "i8")]
    Long,
    #[serde(rename = "f4")]
    Float,
    #[serde(rename = "f8")]
    Double,
    #[serde(rename = "dc")]
    Decimal(u8, i8),
    #[serde(rename = "s")]
    String,
    #[serde(rename = "bin")]
    Binary,
    #[serde(rename = "d")]
    Date,
    #[serde(rename = "ts")]
    Timestamp,
    #[serde(rename = "tn")]
    TimestampNtz,
    /// `TIME(p)`: nanoseconds of day.
    #[serde(rename = "tm")]
    Time {
        #[serde(rename = "p")]
        precision: u8,
    },
    /// ANSI year-month interval: months, with `YearMonthField` codes for its qualifier.
    #[serde(rename = "ym")]
    YearMonthInterval {
        #[serde(rename = "s")]
        start: u8,
        #[serde(rename = "e")]
        end: u8,
    },
    /// ANSI day-time interval: microseconds, with `DayTimeField` codes for its qualifier.
    #[serde(rename = "dt")]
    DayTimeInterval {
        #[serde(rename = "s")]
        start: u8,
        #[serde(rename = "e")]
        end: u8,
    },
    #[serde(rename = "a")]
    Array(Box<JsonTypeNode>),
    #[serde(rename = "m")]
    Map(Box<JsonTypeNode>, Box<JsonTypeNode>),
    #[serde(rename = "st")]
    Struct(Vec<(String, JsonTypeNode)>),
}

impl JsonTypeNode {
    pub fn validate(&self, depth: usize, require_string_map_keys: bool) -> Result<(), String> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err("JSON schema nesting depth exceeds limit".into());
        }
        match self {
            Self::Decimal(p, s) => {
                if *p == 0 || *p > 38 || *s < 0 || i16::from(*s) > i16::from(*p) {
                    return Err(format!("invalid decimal precision/scale ({p}, {s})"));
                }
            }
            Self::Time { precision } => {
                if *precision > 9 {
                    return Err(format!("invalid TIME precision {precision}"));
                }
            }
            Self::YearMonthInterval { start, end } => {
                ym_fields(*start, *end)?;
            }
            Self::DayTimeInterval { start, end } => {
                dt_fields(*start, *end)?;
            }
            Self::Array(e) => e.validate(depth + 1, require_string_map_keys)?,
            Self::Map(k, v) => {
                if require_string_map_keys && !matches!(k.as_ref(), Self::String) {
                    return Err("from_json MAP key must be STRING".into());
                }
                k.validate(depth + 1, require_string_map_keys)?;
                v.validate(depth + 1, require_string_map_keys)?;
            }
            Self::Struct(fields) => {
                for (_, fty) in fields {
                    fty.validate(depth + 1, require_string_map_keys)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Whether some MAP key type holds a BINARY or a MAP, neither of which `to_json` can
    /// render as a key (Spark allows no MAP inside a map key at all).
    pub fn contains_unrenderable_map_key(&self) -> bool {
        fn unrenderable(t: &JsonTypeNode) -> bool {
            match t {
                JsonTypeNode::Binary | JsonTypeNode::Map(..) => true,
                JsonTypeNode::Array(e) => unrenderable(e),
                JsonTypeNode::Struct(fs) => fs.iter().any(|(_, ft)| unrenderable(ft)),
                _ => false,
            }
        }
        match self {
            Self::Array(e) => e.contains_unrenderable_map_key(),
            Self::Map(k, v) => unrenderable(k) || v.contains_unrenderable_map_key(),
            Self::Struct(fs) => fs.iter().any(|(_, ft)| ft.contains_unrenderable_map_key()),
            _ => false,
        }
    }
}

/// Decodes a `to_json` or `from_json` payload. The schema nodes with named fields (`tm`, `ym`
/// and `dt`) travel as objects; serde alone would also take their fields as a positional array.
fn decode_payload<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, serde_json::Error> {
    fn named_nodes_are_objects(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Array(items) => items.iter().all(named_nodes_are_objects),
            // Field names sit in arrays, so every object key in a schema tree is a node tag.
            serde_json::Value::Object(members) => members.iter().all(|(tag, inner)| {
                !(matches!(tag.as_str(), "tm" | "ym" | "dt") && inner.is_array())
                    && named_nodes_are_objects(inner)
            }),
            _ => true,
        }
    }
    if !named_nodes_are_objects(&serde_json::from_slice(bytes)?) {
        return Err(serde::de::Error::custom("schema node fields written as an array"));
    }
    serde_json::from_slice(bytes)
}

/// The three year-month qualifiers: `YEAR`, `MONTH`, `YEAR TO MONTH`.
fn ym_fields(start: u8, end: u8) -> Result<(YearMonthField, YearMonthField), String> {
    match (YearMonthField::from_u8(start), YearMonthField::from_u8(end)) {
        (Some(s), Some(e)) if s <= e => Ok((s, e)),
        _ => Err(format!("invalid year-month interval fields ({start}, {end})")),
    }
}

/// The ten day-time qualifiers: every `start TO end` with `start <= end`.
fn dt_fields(start: u8, end: u8) -> Result<(DayTimeField, DayTimeField), String> {
    match (DayTimeField::from_u8(start), DayTimeField::from_u8(end)) {
        (Some(s), Some(e)) if s <= e => Ok((s, e)),
        _ => Err(format!("invalid day-time interval fields ({start}, {end})")),
    }
}

// ---------------------------------------------------------------------------
// Parameterized Jackson-compatible streaming JSON scanner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonScannerOpts {
    #[serde(default = "default_true", rename = "sq")]
    pub allow_single_quotes: bool,
    #[serde(default, rename = "cc")]
    pub allow_unquoted_control_chars: bool,
    #[serde(default, rename = "lz")]
    pub allow_numeric_leading_zeros: bool,
    #[serde(default = "default_true", rename = "nn")]
    pub allow_non_numeric_numbers: bool,
    #[serde(default, rename = "cm")]
    pub allow_comments: bool,
    #[serde(default, rename = "uf")]
    pub allow_unquoted_field_names: bool,
    #[serde(default, rename = "bs")]
    pub allow_backslash_escaping_any_char: bool,
}

fn default_true() -> bool {
    true
}

impl Default for JsonScannerOpts {
    fn default() -> Self {
        Self::spark_json_default()
    }
}

impl JsonScannerOpts {
    /// Spark `SharedFactory.jsonFactory()` settings used by `json_array_length` and
    /// `json_object_keys` (allows single quotes and unescaped control chars).
    pub const fn shared_factory() -> Self {
        Self {
            allow_single_quotes: true,
            allow_unquoted_control_chars: true,
            allow_numeric_leading_zeros: false,
            allow_non_numeric_numbers: false,
            allow_comments: false,
            allow_unquoted_field_names: false,
            allow_backslash_escaping_any_char: false,
        }
    }

    /// Spark `JSONOptions.scala` defaults used by `from_json` and `schema_of_json`.
    pub const fn spark_json_default() -> Self {
        Self {
            allow_single_quotes: true,
            allow_unquoted_control_chars: false,
            allow_numeric_leading_zeros: false,
            allow_non_numeric_numbers: true,
            allow_comments: false,
            allow_unquoted_field_names: false,
            allow_backslash_escaping_any_char: false,
        }
    }
}

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    opts: JsonScannerOpts,
    /// Set when a scan stopped on input this scanner refuses rather than on a syntax error.
    refusal: Option<ScanRefusal>,
    /// Bytes `read_value_as_json_string` may produce before it refuses with `RowBudget`.
    out_limit: usize,
    /// Set when `parse_string` replaced an unpaired UTF-16 surrogate escape with `?`.
    lone_surrogate: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanRefusal {
    RowBudget,
    Depth,
    UnquotedName,
    Subnormal,
    LoneSurrogate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumKind {
    Int,
    Float,
    NonFinite(NonFiniteVal),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonFiniteVal {
    NaN,
    PosInf,
    NegInf,
}

impl<'a> JsonScanner<'a> {
    fn new(s: &'a str, opts: JsonScannerOpts) -> Self {
        Self { bytes: s.as_bytes(), pos: 0, opts, refusal: None, out_limit: MAX_JSON_ROW_BYTES, lone_surrogate: false }
    }

    /// Skips JSON whitespace (and C/C++ comments when `allow_comments` is enabled).
    /// Returns `false` if an unclosed `/*` block comment is encountered.
    fn skip_ws(&mut self) -> bool {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                b'/' if self.opts.allow_comments && self.pos + 1 < self.bytes.len() => {
                    match self.bytes[self.pos + 1] {
                        b'/' => {
                            self.pos += 2;
                            while self.pos < self.bytes.len()
                                && self.bytes[self.pos] != b'\n'
                                && self.bytes[self.pos] != b'\r'
                            {
                                self.pos += 1;
                            }
                        }
                        b'*' => {
                            self.pos += 2;
                            let mut closed = false;
                            while self.pos + 1 < self.bytes.len() {
                                if self.bytes[self.pos] == b'*'
                                    && self.bytes[self.pos + 1] == b'/'
                                {
                                    self.pos += 2;
                                    closed = true;
                                    break;
                                }
                                self.pos += 1;
                            }
                            if !closed {
                                return false;
                            }
                        }
                        _ => break,
                    }
                }
                _ => break,
            }
        }
        true
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Parses a JSON string (double-quoted, or single-quoted when `allow_single_quotes`).
    fn parse_string(&mut self, mut out: Option<&mut String>, max_units: Option<usize>) -> bool {
        let Some(quote) = self.peek() else {
            return false;
        };
        if quote != b'"' && !(quote == b'\'' && self.opts.allow_single_quotes) {
            return false;
        }
        self.pos += 1;
        let mut units = 0usize;
        let mut add_units = |n: usize| -> bool {
            units = units.saturating_add(n);
            max_units.is_none_or(|limit| units <= limit)
        };
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return true;
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return false;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('"');
                        }
                    }
                    b'\'' if self.opts.allow_single_quotes || self.opts.allow_backslash_escaping_any_char => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\'');
                        }
                    }
                    b'\\' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\\');
                        }
                    }
                    b'/' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('/');
                        }
                    }
                    b'b' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\u{0008}');
                        }
                    }
                    b'f' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\u{000C}');
                        }
                    }
                    b'n' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\n');
                        }
                    }
                    b'r' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\r');
                        }
                    }
                    b't' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\t');
                        }
                    }
                    b'u' => {
                        let Some(cu) = self.read_hex4() else {
                            return false;
                        };
                        if (0xD800..=0xDBFF).contains(&cu) {
                            if self.pos + 6 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                let save = self.pos;
                                self.pos += 2;
                                if let Some(low) = self.read_hex4()
                                    && (0xDC00..=0xDFFF).contains(&low)
                                {
                                    if !add_units(2) {
                                        return false;
                                    }
                                    let cp = 0x10000
                                        + ((u32::from(cu - 0xD800) << 10) | u32::from(low - 0xDC00));
                                    if let Some(c) = char::from_u32(cp)
                                        && let Some(buf) = out.as_deref_mut()
                                    {
                                        buf.push(c);
                                    }
                                    continue;
                                }
                                self.pos = save;
                            }
                            if !add_units(1) {
                                return false;
                            }
                            self.lone_surrogate = true;
                            if let Some(buf) = out.as_deref_mut() {
                                buf.push('?');
                            }
                        } else if (0xDC00..=0xDFFF).contains(&cu) {
                            if !add_units(1) {
                                return false;
                            }
                            self.lone_surrogate = true;
                            if let Some(buf) = out.as_deref_mut() {
                                buf.push('?');
                            }
                        } else if let Some(c) = char::from_u32(u32::from(cu)) {
                            if !add_units(1) {
                                return false;
                            }
                            if let Some(buf) = out.as_deref_mut() {
                                buf.push(c);
                            }
                        }
                    }
                    _ if self.opts.allow_backslash_escaping_any_char => {
                        // Advance back 1 byte to decode full UTF-8 scalar value.
                        self.pos -= 1;
                        let start = self.pos;
                        self.pos += 1;
                        while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                            self.pos += 1;
                        }
                        let utf16_units = if self.pos - start == 4 { 2 } else { 1 };
                        if !add_units(utf16_units) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut()
                            && let Ok(chunk) = std::str::from_utf8(&self.bytes[start..self.pos])
                        {
                            buf.push_str(chunk);
                        }
                    }
                    _ => return false,
                }
            } else {
                if b < 0x20 && !self.opts.allow_unquoted_control_chars {
                    return false;
                }
                let start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                    self.pos += 1;
                }
                let utf16_units = if self.pos - start == 4 { 2 } else { 1 };
                if !add_units(utf16_units) {
                    return false;
                }
                if let Some(buf) = out.as_deref_mut()
                    && let Ok(chunk) = std::str::from_utf8(&self.bytes[start..self.pos])
                {
                    buf.push_str(chunk);
                }
            }
        }
        false
    }

    /// A quoted field name. Java keeps an unpaired surrogate escape as its own UTF-16 unit,
    /// distinct from every real character; a decoded name would turn it into `?` and could
    /// then match or merge with a field it must not, so such a name is refused. A name that
    /// is only skipped is not decoded and passes.
    fn parse_quoted_name(&mut self, out: Option<&mut String>, max_units: Option<usize>) -> bool {
        let decoded = out.is_some();
        if !self.parse_string(out, max_units) {
            return false;
        }
        if decoded && self.lone_surrogate {
            self.refusal = Some(ScanRefusal::LoneSurrogate);
            return false;
        }
        true
    }

    /// Parses a JSON object field name (quoted, or unquoted when `allow_unquoted_field_names`).
    fn parse_field_name(&mut self, mut out: Option<&mut String>, max_units: Option<usize>) -> bool {
        // Whatever an earlier token left behind says nothing about this name.
        self.lone_surrogate = false;
        match self.peek() {
            Some(b'"') => self.parse_quoted_name(out, max_units),
            Some(b'\'') if self.opts.allow_single_quotes => self.parse_quoted_name(out, max_units),
            Some(_) if self.opts.allow_unquoted_field_names => {
                // Jackson `_handleOddName`: one rule for every position of the name.
                let start = self.pos;
                while self.pos < self.bytes.len() && is_unquoted_name_byte(self.bytes[self.pos]) {
                    self.pos += 1;
                }
                // Jackson accepts non-ASCII name characters through a code-point table that is
                // not reproduced here.
                if self.peek().is_some_and(|b| b >= 0x80) {
                    self.refusal = Some(ScanRefusal::UnquotedName);
                    return false;
                }
                let slice = &self.bytes[start..self.pos];
                if slice.is_empty() || max_units.is_some_and(|limit| slice.len() > limit) {
                    return false;
                }
                if let Some(buf) = out.as_deref_mut()
                    && let Ok(s) = std::str::from_utf8(slice)
                {
                    buf.push_str(s);
                }
                true
            }
            _ => false,
        }
    }

    /// Consumes `name :` of an object member, leaving the scanner before the value.
    fn skip_member_name(&mut self, out: Option<&mut String>) -> bool {
        if !self.skip_ws()
            || !self.parse_field_name(out, Some(MAX_JSON_NAME_LEN))
            || !self.skip_ws()
            || self.peek() != Some(b':')
        {
            return false;
        }
        self.pos += 1;
        true
    }

    fn read_hex4(&mut self) -> Option<u16> {
        if self.pos + 4 > self.bytes.len() {
            return None;
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return None,
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Some(val)
    }

    /// Scans a JSON number (or non-numeric token when `allow_non_numeric_numbers` is enabled).
    /// Returns `(raw_slice, NumKind)` on success.
    fn scan_number(&mut self) -> Option<(&'a str, NumKind)> {
        let start = self.pos;
        if self.opts.allow_non_numeric_numbers {
            let rest = &self.bytes[self.pos..];
            let candidates: &[(&[u8], NonFiniteVal)] = &[
                (b"NaN", NonFiniteVal::NaN),
                (b"Infinity", NonFiniteVal::PosInf),
                (b"+Infinity", NonFiniteVal::PosInf),
                (b"-Infinity", NonFiniteVal::NegInf),
                (b"+INF", NonFiniteVal::PosInf),
                (b"-INF", NonFiniteVal::NegInf),
            ];
            for &(lit, val) in candidates {
                if rest.starts_with(lit) {
                    let after = self.pos + lit.len();
                    let next_is_delim = self.bytes.get(after).is_none_or(|b| {
                        matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'/')
                    });
                    if next_is_delim {
                        self.pos = after;
                        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                        return Some((s, NumKind::NonFinite(val)));
                    }
                }
            }
        }
        let mut digits = 0usize;
        let mut is_float = false;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                digits += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    if !self.opts.allow_numeric_leading_zeros {
                        self.pos = start;
                        return None;
                    }
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                        digits += 1;
                    }
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                digits += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                    digits += 1;
                }
            }
            _ => {
                self.pos = start;
                return None;
            }
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos = start;
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
                digits += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos = start;
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
                digits += 1;
            }
        }
        if digits > MAX_JSON_NUMBER_LEN {
            self.pos = start;
            return None;
        }
        // Reject trailing identifier/number characters (e.g. `1abc` or `1.2.3`).
        if let Some(b) = self.peek()
            && !matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'/' | b':')
        {
            self.pos = start;
            return None;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        Some((s, if is_float { NumKind::Float } else { NumKind::Int }))
    }

    fn skip_literal(&mut self, lit: &[u8]) -> bool {
        if self.bytes[self.pos..].starts_with(lit) {
            let after = self.pos + lit.len();
            let ok = self.bytes.get(after).is_none_or(|b| {
                matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'/' | b':')
            });
            if ok {
                self.pos = after;
                return true;
            }
        }
        false
    }

    /// Skips one complete JSON value. Iterative, so input nesting cannot exhaust the stack.
    fn skip_value(&mut self, depth: usize) -> bool {
        self.skip_nested(depth, Vec::new(), false)
    }

    /// Skips the remainder of a container whose elements live at `depth`, through its closing
    /// byte. The scanner must stand right after a complete element.
    fn skip_container_rest(&mut self, close: u8, depth: usize) -> bool {
        self.skip_nested(depth.saturating_sub(1), vec![close], true)
    }

    /// `open` holds the closing byte of every container entered so far; `after_value` tells
    /// whether the scanner stands after a complete value (as opposed to before one).
    fn skip_nested(&mut self, depth: usize, mut open: Vec<u8>, mut after_value: bool) -> bool {
        loop {
            if after_value && open.is_empty() {
                return true;
            }
            if !self.skip_ws() {
                return false;
            }
            if after_value {
                let close = open[open.len() - 1];
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                        after_value = false;
                        if close == b'}' && !self.skip_member_name(None) {
                            return false;
                        }
                    }
                    Some(b) if b == close => {
                        self.pos += 1;
                        open.pop();
                    }
                    _ => return false,
                }
                continue;
            }
            match self.peek() {
                Some(b @ (b'[' | b'{')) => {
                    if depth + open.len() >= MAX_JSON_DEPTH {
                        return false;
                    }
                    self.pos += 1;
                    let close = if b == b'[' { b']' } else { b'}' };
                    if !self.skip_ws() {
                        return false;
                    }
                    if self.peek() == Some(close) {
                        self.pos += 1;
                        after_value = true;
                    } else {
                        open.push(close);
                        if close == b'}' && !self.skip_member_name(None) {
                            return false;
                        }
                    }
                    continue;
                }
                Some(b'"') => after_value = self.parse_string(None, None),
                Some(b'\'') if self.opts.allow_single_quotes => {
                    after_value = self.parse_string(None, None);
                }
                Some(b'-' | b'+' | b'0'..=b'9' | b'N' | b'I') => {
                    after_value = self.scan_number().is_some();
                }
                Some(b't') => after_value = self.skip_literal(b"true"),
                Some(b'f') => after_value = self.skip_literal(b"false"),
                Some(b'n') => after_value = self.skip_literal(b"null"),
                _ => return false,
            }
            if !after_value {
                return false;
            }
        }
    }

    /// Copies the string token the scanner stands on into `out` as escaped JSON text. The
    /// token is measured before it is decoded: every decoded UTF-16 unit costs at least one
    /// output byte, so a token with more units than the room left cannot fit. The escaped
    /// text, which can be several times longer, is checked against `out_limit` as it grows.
    fn copy_string_value(&mut self, out: &mut String) -> bool {
        let start = self.pos;
        let room = self.out_limit.saturating_sub(out.len());
        if !self.parse_string(None, Some(room)) {
            // Tell an oversized token from a malformed one.
            self.pos = start;
            if self.parse_string(None, None) {
                self.refusal = Some(ScanRefusal::RowBudget);
            }
            return false;
        }
        self.pos = start;
        self.lone_surrogate = false;
        let mut tmp = String::new();
        self.parse_string(Some(&mut tmp), None) && self.copy_escaped(&tmp, out)
    }

    /// Escapes `s` into `out` in bounded pieces. Jackson copies an unpaired surrogate escape
    /// through unchanged, which a Rust string cannot hold: such text is refused.
    fn copy_escaped(&mut self, s: &str, out: &mut String) -> bool {
        if self.lone_surrogate {
            self.refusal = Some(ScanRefusal::LoneSurrogate);
            return false;
        }
        out.push('"');
        let mut rest = s;
        while !rest.is_empty() {
            let mut cut = rest.len().min(4096);
            while !rest.is_char_boundary(cut) {
                cut += 1;
            }
            write_json_escaped_body(&rest[..cut], ESCAPE_SUPPLEMENTARY, out);
            if out.len() > self.out_limit {
                self.refusal = Some(ScanRefusal::RowBudget);
                return false;
            }
            rest = &rest[cut..];
        }
        out.push('"');
        true
    }

    /// Re-serializes any JSON token (other than string) into Spark's compact JSON text
    /// representation (matching Jackson `JsonGenerator.copyCurrentStructure` used when a
    /// `STRING` field in `from_json` receives a non-string JSON token).
    fn read_value_as_json_string(&mut self, depth: usize, out: &mut String) -> bool {
        if !self.skip_ws() {
            return false;
        }
        if out.len() > self.out_limit {
            self.refusal = Some(ScanRefusal::RowBudget);
            return false;
        }
        match self.peek() {
            Some(b'"') => self.copy_string_value(out),
            Some(b'\'') if self.opts.allow_single_quotes => self.copy_string_value(out),
            Some(b'-' | b'+' | b'0'..=b'9' | b'N' | b'I') => {
                let Some((raw, kind)) = self.scan_number() else {
                    return false;
                };
                // Jackson writes non-finite doubles as quoted strings (`QUOTE_NON_NUMERIC_NUMBERS`).
                let non_finite = |neg: bool| if neg { "\"-Infinity\"" } else { "\"Infinity\"" };
                match kind {
                    NumKind::Int => {
                        if let Ok(v) = raw.parse::<i64>() {
                            let _ = write!(out, "{v}");
                        } else {
                            // Strip leading zeros if any (e.g. allowNumericLeadingZeros).
                            let neg = raw.starts_with('-');
                            let digits = raw.trim_start_matches('-').trim_start_matches('0');
                            if digits.is_empty() {
                                out.push('0');
                            } else {
                                if neg {
                                    out.push('-');
                                }
                                out.push_str(digits);
                            }
                        }
                    }
                    NumKind::Float => match raw.parse::<f64>() {
                        Ok(v) if v.is_subnormal() => {
                            self.refusal = Some(ScanRefusal::Subnormal);
                            return false;
                        }
                        Ok(v) if v.is_finite() => {
                            out.push_str(&float_name(v, format!("{v:?}"), format!("{v:e}")));
                        }
                        Ok(v) => out.push_str(non_finite(v.is_sign_negative())),
                        Err(_) => return false,
                    },
                    NumKind::NonFinite(NonFiniteVal::NaN) => out.push_str("\"NaN\""),
                    NumKind::NonFinite(NonFiniteVal::PosInf) => out.push_str(non_finite(false)),
                    NumKind::NonFinite(NonFiniteVal::NegInf) => out.push_str(non_finite(true)),
                }
                true
            }
            Some(b't') if self.skip_literal(b"true") => {
                out.push_str("true");
                true
            }
            Some(b'f') if self.skip_literal(b"false") => {
                out.push_str("false");
                true
            }
            Some(b'n') if self.skip_literal(b"null") => {
                out.push_str("null");
                true
            }
            Some(open @ (b'[' | b'{')) => {
                // ponytail: recursive copy capped at 128 levels and refused beyond; make it
                // iterative if deeper raw JSON in STRING fields ever matters.
                if depth >= MAX_SAFE_RECURSION_DEPTH {
                    self.refusal = Some(ScanRefusal::Depth);
                    return false;
                }
                let is_object = open == b'{';
                let close = if is_object { b'}' } else { b']' };
                self.pos += 1;
                out.push(open as char);
                if !self.skip_ws() {
                    return false;
                }
                if self.peek() == Some(close) {
                    self.pos += 1;
                    out.push(close as char);
                    return true;
                }
                let mut first = true;
                let mut kbuf = String::new();
                loop {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    if is_object {
                        kbuf.clear();
                        if !self.skip_member_name(Some(&mut kbuf)) {
                            return false;
                        }
                        if !self.copy_escaped(&kbuf, out) {
                            return false;
                        }
                        out.push(':');
                    }
                    if !self.read_value_as_json_string(depth + 1, out) || !self.skip_ws() {
                        return false;
                    }
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b) if b == close => {
                            self.pos += 1;
                            out.push(close as char);
                            return true;
                        }
                        _ => return false,
                    }
                }
            }
            _ => false,
        }
    }
}

/// Jackson `CharTypes.getInputCodeUtf8JsNames`: ASCII bytes allowed in an unquoted field name.
fn is_unquoted_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'@' | b'#' | b'*' | b'-' | b'+' | 0x7F)
}

pub(crate) fn eval_json_array_length(s: &str) -> Option<i32> {
    let mut sc = JsonScanner::new(s, JsonScannerOpts::shared_factory());
    sc.skip_ws();
    if sc.peek() != Some(b'[') {
        return None;
    }
    sc.pos += 1;
    sc.skip_ws();
    if sc.peek() == Some(b']') {
        return Some(0);
    }
    let mut count: i32 = 0;
    loop {
        if !sc.skip_value(1) {
            return None;
        }
        count = count.checked_add(1)?;
        sc.skip_ws();
        match sc.peek() {
            Some(b',') => sc.pos += 1,
            Some(b']') => return Some(count),
            _ => return None,
        }
    }
}

/// Streams top-level JSON object keys directly into `builder` (zero intermediate `Vec<String>`),
/// enforcing Jackson 2.21 `StreamReadConstraints` and explicit per-row / per-batch memory budgets.
fn stream_json_object_keys(
    s: &str,
    key_buf: &mut String,
    builder: &mut VariantBuilder,
    remaining_batch: usize,
) -> Result<Option<usize>, UdfFatalError> {
    let mut sc = JsonScanner::new(s, JsonScannerOpts::shared_factory());
    sc.skip_ws();
    if sc.peek() != Some(b'{') {
        return Ok(None);
    }
    sc.pos += 1;
    sc.skip_ws();
    let row_cap = MAX_JSON_ROW_BYTES.min(remaining_batch);
    if row_cap < 16 {
        return Err(UdfFatalError::ResourceExhausted(
            "json_object_keys output exceeded memory budget".into(),
        ));
    }
    builder.clear();
    builder.begin_array();
    if sc.peek() == Some(b'}') {
        builder
            .end_array()
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        return Ok(Some(16));
    }
    let mut row_bytes = 16usize;
    loop {
        sc.skip_ws();
        key_buf.clear();
        if !sc.parse_string(Some(key_buf), Some(MAX_JSON_NAME_LEN)) {
            return Ok(None);
        }
        sc.skip_ws();
        if sc.peek() != Some(b':') {
            return Ok(None);
        }
        sc.pos += 1;
        if !sc.skip_value(1) {
            return Ok(None);
        }
        row_bytes = row_bytes.saturating_add(key_buf.len().saturating_add(12));
        if row_bytes > row_cap {
            return Err(UdfFatalError::ResourceExhausted(
                "json_object_keys output exceeded memory budget".into(),
            ));
        }
        builder
            .add_string(key_buf)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        sc.skip_ws();
        match sc.peek() {
            Some(b',') => sc.pos += 1,
            Some(b'}') => {
                builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                return Ok(Some(row_bytes));
            }
            _ => return Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. spark.json_array_length@1
// ---------------------------------------------------------------------------

struct SparkJsonArrayLengthUdf;

impl ScalarUdf for SparkJsonArrayLengthUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "json_array_length", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "json_array_length expects 1 argument".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8] {
            return Err(
                UdfFatalError::InvalidPayload("json_array_length expects (Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkJsonArrayLengthBound),
        ))
    }
}

struct SparkJsonArrayLengthBound;
impl BoundUdf for SparkJsonArrayLengthBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkJsonArrayLengthState))
    }
}
struct SparkJsonArrayLengthState;
impl UdfState for SparkJsonArrayLengthState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "json_array_length expected flat Utf8".into(),
            )
            .into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            match eval_json_array_length(views[i].as_str(buffers)) {
                Some(len) => out.push(len),
                None => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.json_object_keys@1
// ---------------------------------------------------------------------------

struct SparkJsonObjectKeysUdf;

impl ScalarUdf for SparkJsonObjectKeysUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "json_object_keys", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "json_object_keys expects 1 argument".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8] {
            return Err(
                UdfFatalError::InvalidPayload("json_object_keys expects (Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Variant,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkJsonObjectKeysBound),
        ))
    }
}

struct SparkJsonObjectKeysBound;
impl BoundUdf for SparkJsonObjectKeysBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkJsonObjectKeysState))
    }
}
struct SparkJsonObjectKeysState;
impl UdfState for SparkJsonObjectKeysState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "json_object_keys expected flat Utf8".into(),
            )
            .into());
        };
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut builder = VariantBuilder::new();
        let mut key_buf = String::new();
        let mut batch_bytes = 0usize;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            let remaining = MAX_JSON_BATCH_BYTES.saturating_sub(batch_bytes);
            match stream_json_object_keys(
                views[i].as_str(buffers),
                &mut key_buf,
                &mut builder,
                remaining,
            )? {
                Some(row_bytes) => {
                    batch_bytes = batch_bytes.saturating_add(row_bytes);
                    out.try_append_builder(&mut builder)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                None => out.append_null(),
            }
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 3. Shared JSON formatting helpers (`to_json` / `JacksonGenerator`)
// ---------------------------------------------------------------------------

fn write_json_escaped_str(s: &str, escape_non_ascii: bool, out: &mut String) {
    write_json_escaped(s, if escape_non_ascii { 0x7F } else { u32::MAX }, out);
}

/// Jackson's byte-based generator, which copies raw JSON into a STRING field, writes every
/// character outside the Basic Multilingual Plane as a pair of `\uXXXX` surrogate escapes.
const ESCAPE_SUPPLEMENTARY: u32 = 0xFFFF;

/// Writes a JSON string literal, escaping every character above `escape_above` as UTF-16 units.
fn write_json_escaped(s: &str, escape_above: u32, out: &mut String) {
    out.push('"');
    write_json_escaped_body(s, escape_above, out);
    out.push('"');
}

fn write_json_escaped_body(s: &str, escape_above: u32, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c if (c as u32) > escape_above => {
                let mut u16buf = [0u16; 2];
                for unit in c.encode_utf16(&mut u16buf) {
                    let _ = write!(out, "\\u{:04X}", *unit);
                }
            }
            c => out.push(c),
        }
    }
}

/// Exact port of `java.math.BigDecimal.toString()` (`layoutChars(true)`).
fn java_big_decimal_to_string(unscaled: i128, scale: i8) -> String {
    let neg = unscaled < 0;
    let digits = unscaled.unsigned_abs().to_string();
    let adjusted = (digits.len() as i64 - 1) - i64::from(scale);
    let mut out = String::with_capacity(digits.len() + 8);
    if neg {
        out.push('-');
    }
    if scale >= 0 && adjusted >= -6 {
        let s = scale as usize;
        if s == 0 {
            out.push_str(&digits);
        } else if digits.len() > s {
            let split = digits.len() - s;
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
        } else {
            out.push_str("0.");
            for _ in 0..(s - digits.len()) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        out.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('E');
        if adjusted >= 0 {
            out.push('+');
        }
        let _ = write!(out, "{adjusted}");
    }
    out
}

/// Renders a Catalyst map key via its `.toString` representation (matching Spark
/// `JacksonGenerator.scala:237` `key.toString` / `GenericInternalRow.toString`).
fn catalyst_key_to_string(
    vref: VariantRef<'_>,
    ty: &JsonTypeNode,
    out: &mut String,
) -> Result<(), UdfError> {
    if matches!(vref, VariantRef::JsonNull) {
        out.push_str("null");
        return Ok(());
    }
    match (ty, vref) {
        (JsonTypeNode::String, VariantRef::String(s)) => out.push_str(s),
        (JsonTypeNode::Boolean, VariantRef::Boolean(b)) => out.push_str(if b { "true" } else { "false" }),
        (
            JsonTypeNode::Byte | JsonTypeNode::Short | JsonTypeNode::Int | JsonTypeNode::Long,
            VariantRef::Int(i),
        ) => {
            let _ = write!(out, "{i}");
        }
        (JsonTypeNode::Float, VariantRef::Float(v)) => {
            let f = v as f32;
            if f.is_nan() {
                out.push_str("NaN");
            } else if f.is_infinite() {
                out.push_str(if f.is_sign_negative() { "-Infinity" } else { "Infinity" });
            } else {
                out.push_str(&float32_name(f));
            }
        }
        (JsonTypeNode::Double, VariantRef::Float(v)) => {
            if v.is_nan() {
                out.push_str("NaN");
            } else if v.is_infinite() {
                out.push_str(if v.is_sign_negative() { "-Infinity" } else { "Infinity" });
            } else {
                refuse_subnormal(v)?;
                out.push_str(&float_name(v, format!("{v:?}"), format!("{v:e}")));
            }
        }
        (JsonTypeNode::Decimal(_, scale), VariantRef::Decimal(u, _)) => {
            out.push_str(&java_big_decimal_to_string(u, *scale));
        }
        (JsonTypeNode::Date, VariantRef::Date32(d)) => {
            let _ = write!(out, "{d}");
        }
        (JsonTypeNode::Timestamp | JsonTypeNode::TimestampNtz, VariantRef::TimestampMicros(us)) => {
            let _ = write!(out, "{us}");
        }
        // Nanoseconds, months and microseconds: the Catalyst value, whatever `timeFormat`
        // says, under the range checks of the same types written as values.
        (JsonTypeNode::Time { .. }, VariantRef::Int(nanos)) => {
            if !(0..NANOS_PER_DAY).contains(&nanos) {
                return Err(json_value_refusal("TIME value outside the day range"));
            }
            let _ = write!(out, "{nanos}");
        }
        (JsonTypeNode::YearMonthInterval { .. }, VariantRef::Int(months)) => {
            let months = i32::try_from(months).map_err(|_| {
                UdfFatalError::ContractViolation("to_json year-month interval out of range".into())
            })?;
            let _ = write!(out, "{months}");
        }
        (JsonTypeNode::DayTimeInterval { .. }, VariantRef::Int(micros)) => {
            let _ = write!(out, "{micros}");
        }
        (JsonTypeNode::Struct(fields), VariantRef::Array(arr)) => {
            out.push('[');
            for (idx, (_, fty)) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let elem = arr.get(idx).ok_or_else(|| {
                    UdfFatalError::ContractViolation("to_json struct key index out of range".into())
                })?;
                catalyst_key_to_string(elem, fty, out)?;
            }
            out.push(']');
        }
        (JsonTypeNode::Array(elem_ty), VariantRef::Array(arr)) => {
            out.push('[');
            for idx in 0..arr.len() {
                if idx > 0 {
                    out.push(',');
                }
                let elem = arr.get(idx).ok_or_else(|| {
                    UdfFatalError::ContractViolation("to_json array key index out of range".into())
                })?;
                catalyst_key_to_string(elem, elem_ty, out)?;
            }
            out.push(']');
        }
        _ => {
            return Err(UdfFatalError::ContractViolation(
                "to_json map key variant mismatch".into(),
            )
            .into());
        }
    }
    Ok(())
}

/// Errors Spark raises when `JsonToStructsEvaluator` first builds its parser, i.e. on the first
/// non-NULL input row rather than during analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DeferredJsonError {
    UnverifiedZone,
    InvalidTimezone(String),
    ParseModeUnsupported(String),
    InvalidCorruptRecordType { column: String, actual: String },
}

impl DeferredJsonError {
    fn to_udf(&self) -> UdfError {
        match self {
            Self::UnverifiedZone => {
                refusal_error("U-literal-zone", "JSON timeZone option unverified against the JDK").into()
            }
            Self::InvalidTimezone(tz) => {
                spark_udf_error("INVALID_TIMEZONE", SparkExceptionKind::DateTime, vec![tz.clone()])
            }
            Self::ParseModeUnsupported(mode) => spark_udf_error(
                "PARSE_MODE_UNSUPPORTED",
                SparkExceptionKind::PlainAnalysis,
                vec!["`from_json`".into(), mode.clone()],
            ),
            Self::InvalidCorruptRecordType { column, actual } => spark_udf_error(
                "INVALID_CORRUPT_RECORD_TYPE",
                SparkExceptionKind::PlainAnalysis,
                vec![format!("`{column}`"), actual.clone()],
            ),
        }
    }
}

fn spark_udf_error(
    condition: &'static str,
    kind: SparkExceptionKind,
    params: Vec<String>,
) -> UdfError {
    let spark = SparkErrorSite::new(condition, kind).error(params);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: condition.into(),
            sqlstate: spark.sql_state.as_ref().map(|s| s.to_string()),
            exception_kind: Some(kind.wire_name().into()),
            parameters: spark.params.into_iter().map(|(k, v)| (k.into_owned(), v)).collect(),
        },
    }
    .into()
}

/// `DateTimeUtils.getZoneId` on the `timeZone` option: unlike a session zone, the text is
/// not trimmed. A zone ID whose validity depends on the JDK (`SystemV/*`, `America/Coyhaique`)
/// is refused like any other explicit zone argument; an ID JDK 17 rejects is `INVALID_TIMEZONE`.
/// Both surface where Spark builds its `JSONOptions`, on the first non-NULL row.
fn resolve_json_zone(name: &str) -> Result<SparkZone, DeferredJsonError> {
    if is_unverified_zone_id(name) {
        return Err(DeferredJsonError::UnverifiedZone);
    }
    resolve_spark_zone_exact(name).ok_or_else(|| DeferredJsonError::InvalidTimezone(name.into()))
}

fn json_value_refusal(msg: &str) -> UdfError {
    refusal_error("U-json-value", msg).into()
}

// ---------------------------------------------------------------------------
// 4. spark.to_json@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToJsonPayload {
    #[serde(rename = "t")]
    pub ty: JsonTypeNode,
    #[serde(rename = "z")]
    pub tz: String,
    #[serde(default = "default_true", rename = "in")]
    pub ignore_null_fields: bool,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "df")]
    pub date_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "tf")]
    pub timestamp_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "nf")]
    pub timestamp_ntz_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "mf")]
    pub time_format: Option<String>,
    #[serde(default, rename = "p")]
    pub pretty: bool,
    #[serde(default, rename = "na")]
    pub escape_non_ascii: bool,
}

impl ToJsonPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize to_json payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        decode_payload(bytes).map_err(|e| format!("invalid to_json payload: {e}"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonFormatterKind {
    Date,
    Timestamp,
    TimestampNtz,
}

fn pattern_has_field(elems: &[PatternElem], pred: fn(char) -> bool) -> bool {
    elems.iter().any(|e| match e {
        PatternElem::Field(c, _) => pred(*c),
        PatternElem::Optional(inner) => pattern_has_field(inner, pred),
        PatternElem::Literal(_) => false,
    })
}

/// Compiles one `to_json` formatter the way `JacksonGenerator` builds it.
fn compile_to_json_formatter(
    pattern: &str,
    kind: JsonFormatterKind,
) -> Result<CompiledPattern, UdfError> {
    let compiled = compile_dt_pattern(pattern, false).map_err(|err| {
        // The TIMESTAMP_NTZ formatter is validated with `checkLegacy = false`, so every
        // rejected pattern surfaces as `INVALID_DATETIME_PATTERN.WITH_SUGGESTION`.
        let err = match err {
            PatternError::UnsupportedLength => err,
            _ if kind == JsonFormatterKind::TimestampNtz => {
                PatternError::Unrecognized(pattern.to_owned())
            }
            _ => err,
        };
        UdfError::from(pattern_error_to_udf(&err))
    })?;
    // Fields the formatting engine would silently drop or print from data the value does not
    // have (Spark skips such optional sections or raises a raw Java exception).
    let unsupported = has_unsupported_dt_field(&compiled)
        || match kind {
            JsonFormatterKind::Timestamp => {
                pattern_has_field(&compiled.elems, |c| matches!(c, 'V' | 'z'))
            }
            JsonFormatterKind::TimestampNtz => compiled.has_zone,
            JsonFormatterKind::Date => {
                compiled.has_zone
                    || pattern_has_field(&compiled.elems, |c| {
                        matches!(c, 'H' | 'h' | 'k' | 'K' | 'm' | 's' | 'S' | 'a' | 'n' | 'N' | 'A')
                    })
            }
        };
    if unsupported {
        return Err(
            refusal_error("U-datetime-pattern", "unsupported datetime pattern field").into()
        );
    }
    Ok(compiled)
}

/// `JacksonGenerator.timeFormatter`.
enum TimeWriteFormat {
    /// No `timeFormat`, or exactly `HH:mm:ss`: `FractionTimeFormatter`.
    Fraction,
    Pattern(CompiledPattern),
    /// A pattern Java accepts but that names a field a TIME does not have. Spark fails on the
    /// first TIME value with a raw `DateTimeException`, or prints an optional section short.
    Unsupported,
}

struct ToJsonFormatters {
    zone: SparkZone,
    date: CompiledPattern,
    ts: CompiledPattern,
    ntz: CompiledPattern,
    time: TimeWriteFormat,
}

/// JDK 17 `Double.toString` is not shortest-repr for subnormal doubles (`5e-323` prints as
/// `4.9E-323`); refuse them rather than reproduce or diverge from that output.
fn refuse_subnormal(v: f64) -> Result<(), UdfError> {
    if v.is_subnormal() {
        return Err(json_value_refusal("subnormal DOUBLE in JSON output"));
    }
    Ok(())
}

struct SparkToJsonUdf;

impl ScalarUdf for SparkToJsonUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "to_json", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("to_json expects 1 argument".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Variant] {
            return Err(UdfFatalError::InvalidPayload("to_json expects (Variant)".into()).into());
        }
        let cfg = ToJsonPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if !matches!(
            cfg.ty,
            JsonTypeNode::Struct(_) | JsonTypeNode::Array(_) | JsonTypeNode::Map(_, _)
        ) {
            return Err(UdfFatalError::InvalidPayload(
                "to_json root type must be STRUCT, ARRAY, or MAP".into(),
            )
            .into());
        }
        cfg.ty
            .validate(0, false)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if cfg.ty.contains_unrenderable_map_key() {
            return Err(UdfFatalError::InvalidPayload(
                "to_json MAP key must not contain BINARY or MAP".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                // Option and value errors surface on the first non-NULL row.
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkToJsonBound { cfg }),
        ))
    }
}

struct SparkToJsonBound {
    cfg: ToJsonPayload,
}

impl BoundUdf for SparkToJsonBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkToJsonState {
            cfg: self.cfg.clone(),
            ignore_null_fields: self.cfg.ignore_null_fields,
            pretty: self.cfg.pretty,
            escape_non_ascii: self.cfg.escape_non_ascii,
            fmt: None,
        }))
    }
}

struct SparkToJsonState {
    cfg: ToJsonPayload,
    ignore_null_fields: bool,
    pretty: bool,
    escape_non_ascii: bool,
    /// Built on the first non-NULL row, like Spark's lazily created generator.
    fmt: Option<ToJsonFormatters>,
}

impl SparkToJsonState {
    /// `JSONOptions` (time zone) first, then the generator's timestamp, TIMESTAMP_NTZ, date and
    /// time formatters, in Spark's construction order.
    fn build_formatters(&self) -> Result<ToJsonFormatters, UdfError> {
        let cfg = &self.cfg;
        let zone = resolve_json_zone(&cfg.tz).map_err(|e| e.to_udf())?;
        let ts = compile_to_json_formatter(
            cfg.timestamp_format.as_deref().unwrap_or(DEFAULT_TIMESTAMP_FORMAT),
            JsonFormatterKind::Timestamp,
        )?;
        let ntz = compile_to_json_formatter(
            cfg.timestamp_ntz_format.as_deref().unwrap_or(DEFAULT_TIMESTAMP_NTZ_FORMAT),
            JsonFormatterKind::TimestampNtz,
        )?;
        let date = compile_to_json_formatter(
            cfg.date_format.as_deref().unwrap_or(DEFAULT_DATE_FORMAT),
            JsonFormatterKind::Date,
        )?;
        // `TimeFormatter(pattern, isParsing = false)` reports every pattern Java rejects as
        // `INVALID_DATETIME_PATTERN.WITH_SUGGESTION`, even when no TIME value is written.
        let time = match cfg.time_format.as_deref() {
            None | Some(DEFAULT_TIME_FORMAT) => TimeWriteFormat::Fraction,
            Some(pattern) => match compile_dt_pattern(pattern, false) {
                Ok(compiled) if time_pattern_supported(&compiled) => {
                    TimeWriteFormat::Pattern(compiled)
                }
                Ok(_) => TimeWriteFormat::Unsupported,
                Err(PatternError::UnsupportedLength) => {
                    return Err(pattern_error_to_udf(&PatternError::UnsupportedLength).into());
                }
                Err(_) => {
                    let err = PatternError::Unrecognized(pattern.to_owned());
                    return Err(pattern_error_to_udf(&err).into());
                }
            },
        };
        Ok(ToJsonFormatters { zone, date, ts, ntz, time })
    }

    fn formatters(&self) -> Result<&ToJsonFormatters, UdfError> {
        self.fmt.as_ref().ok_or_else(|| {
            UdfFatalError::ContractViolation("to_json formatters not initialized".into()).into()
        })
    }

    fn write_indent(&self, depth: usize, out: &mut String) {
        out.push('\n');
        for _ in 0..(depth * 2) {
            out.push(' ');
        }
    }

    fn write_value(
        &self,
        vref: VariantRef<'_>,
        ty: &JsonTypeNode,
        depth: usize,
        out: &mut String,
    ) -> Result<(), UdfError> {
        if out.len() > MAX_JSON_ROW_BYTES {
            return Err(UdfFatalError::ResourceExhausted(
                "to_json output exceeded per-row memory budget".into(),
            )
            .into());
        }
        if matches!(vref, VariantRef::JsonNull) {
            out.push_str("null");
            return Ok(());
        }
        match (ty, vref) {
            (JsonTypeNode::Null, _) => out.push_str("null"),
            (JsonTypeNode::Boolean, VariantRef::Boolean(b)) => {
                out.push_str(if b { "true" } else { "false" });
            }
            (
                JsonTypeNode::Byte | JsonTypeNode::Short | JsonTypeNode::Int | JsonTypeNode::Long,
                VariantRef::Int(i),
            ) => {
                let _ = write!(out, "{i}");
            }
            (JsonTypeNode::Float, VariantRef::Float(v)) => {
                let f = v as f32;
                if f.is_nan() {
                    out.push_str("\"NaN\"");
                } else if f.is_infinite() {
                    out.push_str(if f.is_sign_negative() { "\"-Infinity\"" } else { "\"Infinity\"" });
                } else {
                    out.push_str(&float32_name(f));
                }
            }
            (JsonTypeNode::Double, VariantRef::Float(v)) => {
                if v.is_nan() {
                    out.push_str("\"NaN\"");
                } else if v.is_infinite() {
                    out.push_str(if v.is_sign_negative() { "\"-Infinity\"" } else { "\"Infinity\"" });
                } else {
                    refuse_subnormal(v)?;
                    out.push_str(&float_name(v, format!("{v:?}"), format!("{v:e}")));
                }
            }
            (JsonTypeNode::Decimal(_, scale), VariantRef::Decimal(u, _)) => {
                out.push_str(&java_big_decimal_to_string(u, *scale));
            }
            (JsonTypeNode::String, VariantRef::String(s)) => {
                write_json_escaped_str(s, self.escape_non_ascii, out);
            }
            (JsonTypeNode::Binary, VariantRef::Binary(bytes)) => {
                out.push('"');
                out.push_str(&encode_base64_spark(bytes));
                out.push('"');
            }
            (JsonTypeNode::Date, VariantRef::Date32(days)) => {
                let compiled = &self.formatters()?.date;
                let has_era = pattern_has_era(&compiled.elems);
                let (y, m, d) = civil_from_days(i64::from(days));
                let mut tmp = String::with_capacity(32);
                format_elems_with_zone(
                    &compiled.elems,
                    has_era,
                    y,
                    m,
                    d,
                    0,
                    0,
                    0,
                    0,
                    None,
                    &mut tmp,
                );
                write_json_escaped_str(&tmp, self.escape_non_ascii, out);
            }
            (JsonTypeNode::Timestamp, VariantRef::TimestampMicros(us)) => {
                let fmt = self.formatters()?;
                let compiled = &fmt.ts;
                let has_era = pattern_has_era(&compiled.elems);
                // The zone database has no transition rules past its horizon; refuse instead
                // of printing a guessed offset.
                let (y, m, d, h, min, s, micro) =
                    fmt.zone.utc_micros_to_local_checked(us).map_err(|_| {
                        json_value_refusal("TIMESTAMP outside the supported time zone range")
                    })?;
                let off = fmt.zone.utc_micros_offset_secs(us);
                let mut tmp = String::with_capacity(48);
                format_elems_with_zone(
                    &compiled.elems,
                    has_era,
                    y,
                    m,
                    d,
                    h,
                    min,
                    s,
                    micro,
                    Some(off),
                    &mut tmp,
                );
                write_json_escaped_str(&tmp, self.escape_non_ascii, out);
            }
            (JsonTypeNode::TimestampNtz, VariantRef::TimestampMicros(us)) => {
                let compiled = &self.formatters()?.ntz;
                let has_era = pattern_has_era(&compiled.elems);
                let (y, m, d, h, min, s, micro) = SparkZone::Fixed(0).utc_micros_to_local(us);
                let mut tmp = String::with_capacity(48);
                format_elems_with_zone(
                    &compiled.elems,
                    has_era,
                    y,
                    m,
                    d,
                    h,
                    min,
                    s,
                    micro,
                    None,
                    &mut tmp,
                );
                write_json_escaped_str(&tmp, self.escape_non_ascii, out);
            }
            (JsonTypeNode::Time { .. }, VariantRef::Int(nanos)) => {
                if !(0..NANOS_PER_DAY).contains(&nanos) {
                    return Err(json_value_refusal("TIME value outside the day range"));
                }
                let mut tmp = String::with_capacity(32);
                match &self.formatters()?.time {
                    TimeWriteFormat::Fraction => tmp.push_str(&format_time_nanos(nanos)),
                    TimeWriteFormat::Pattern(compiled) => {
                        format_time_elems(&compiled.elems, nanos, &mut tmp);
                    }
                    TimeWriteFormat::Unsupported => {
                        return Err(refusal_error(
                            "U-datetime-pattern",
                            "timeFormat with a field a TIME value does not have",
                        )
                        .into());
                    }
                }
                write_json_escaped_str(&tmp, self.escape_non_ascii, out);
            }
            // `IntervalUtils.toYearMonthIntervalString` / `toDayTimeIntervalString` in ANSI
            // style: the literal keeps the declared qualifier and the sign of the value.
            (JsonTypeNode::YearMonthInterval { start, end }, VariantRef::Int(months)) => {
                let (start, end) = ym_fields(*start, *end).map_err(UdfFatalError::ContractViolation)?;
                let months = i32::try_from(months).map_err(|_| {
                    UdfFatalError::ContractViolation("to_json year-month interval out of range".into())
                })?;
                out.push('"');
                out.push_str(&format_ym_ansi(months, start, end));
                out.push('"');
            }
            (JsonTypeNode::DayTimeInterval { start, end }, VariantRef::Int(micros)) => {
                let (start, end) = dt_fields(*start, *end).map_err(UdfFatalError::ContractViolation)?;
                out.push('"');
                out.push_str(&format_dt_ansi(micros, start, end));
                out.push('"');
            }
            (JsonTypeNode::Array(elem_ty), VariantRef::Array(arr)) => {
                let len = arr.len();
                if len == 0 {
                    out.push_str(if self.pretty { "[ ]" } else { "[]" });
                    return Ok(());
                }
                out.push_str(if self.pretty { "[ " } else { "[" });
                for idx in 0..len {
                    if idx > 0 {
                        out.push_str(if self.pretty { ", " } else { "," });
                    }
                    let elem = arr.get(idx).ok_or_else(|| {
                        UdfFatalError::ContractViolation("to_json array index out of range".into())
                    })?;
                    // Jackson's pretty printer does not indent inside arrays.
                    self.write_value(elem, elem_ty, depth, out)?;
                }
                out.push_str(if self.pretty { " ]" } else { "]" });
            }
            (JsonTypeNode::Struct(fields), VariantRef::Array(arr)) => {
                let mut written = 0usize;
                out.push('{');
                for (idx, (fname, fty)) in fields.iter().enumerate() {
                    let elem = arr.get(idx).ok_or_else(|| {
                        UdfFatalError::ContractViolation("to_json struct index out of range".into())
                    })?;
                    if self.ignore_null_fields && matches!(elem, VariantRef::JsonNull) {
                        continue;
                    }
                    if written > 0 {
                        out.push(',');
                    }
                    if self.pretty {
                        self.write_indent(depth + 1, out);
                    }
                    write_json_escaped_str(fname, self.escape_non_ascii, out);
                    out.push_str(if self.pretty { " : " } else { ":" });
                    self.write_value(elem, fty, depth + 1, out)?;
                    written += 1;
                }
                if self.pretty {
                    if written > 0 {
                        self.write_indent(depth, out);
                    } else {
                        out.push(' ');
                    }
                }
                out.push('}');
            }
            (JsonTypeNode::Map(kty, vty), VariantRef::Array(arr)) => {
                let len = arr.len();
                out.push('{');
                let mut key_str = String::new();
                for idx in 0..len {
                    let pair = arr.get(idx).ok_or_else(|| {
                        UdfFatalError::ContractViolation("to_json map pair index out of range".into())
                    })?;
                    let VariantRef::Array(p_arr) = pair else {
                        return Err(UdfFatalError::ContractViolation(
                            "to_json expected 2-element map pair".into(),
                        )
                        .into());
                    };
                    let k = p_arr.get(0).ok_or_else(|| {
                        UdfFatalError::ContractViolation("to_json map key missing".into())
                    })?;
                    let v = p_arr.get(1).ok_or_else(|| {
                        UdfFatalError::ContractViolation("to_json map val missing".into())
                    })?;
                    if idx > 0 {
                        out.push(',');
                    }
                    if self.pretty {
                        self.write_indent(depth + 1, out);
                    }
                    key_str.clear();
                    catalyst_key_to_string(k, kty, &mut key_str)?;
                    write_json_escaped_str(&key_str, self.escape_non_ascii, out);
                    out.push_str(if self.pretty { " : " } else { ":" });
                    self.write_value(v, vty, depth + 1, out)?;
                }
                if self.pretty {
                    if len > 0 {
                        self.write_indent(depth, out);
                    } else {
                        out.push(' ');
                    }
                }
                out.push('}');
            }
            _ => {
                return Err(UdfFatalError::ContractViolation(
                    "to_json variant/schema mismatch".into(),
                )
                .into());
            }
        }
        Ok(())
    }
}

impl UdfState for SparkToJsonState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        if !matches!(arg, Vector::Flat(FlatVector::Variant { .. })) {
            return Err(
                UdfFatalError::ContractViolation("to_json expected flat Variant".into()).into(),
            );
        }
        let mut out = StringViewBuilder::with_capacity(n);
        let mut buf = String::with_capacity(128);
        let mut batch_bytes = 0usize;
        for i in 0..n {
            let Some(vref) = arg.variant_at(i) else {
                out.append_null();
                continue;
            };
            if matches!(vref, VariantRef::JsonNull) {
                out.append_null();
                continue;
            }
            if self.fmt.is_none() {
                self.fmt = Some(self.build_formatters()?);
            }
            buf.clear();
            self.write_value(vref, &self.cfg.ty, 0, &mut buf)?;
            if buf.len() > MAX_JSON_ROW_BYTES {
                return Err(UdfFatalError::ResourceExhausted(
                    "to_json output exceeded per-row memory budget".into(),
                )
                .into());
            }
            batch_bytes = batch_bytes.saturating_add(buf.len());
            if batch_bytes > MAX_JSON_BATCH_BYTES {
                return Err(UdfFatalError::ResourceExhausted(
                    "to_json output exceeded batch memory budget".into(),
                )
                .into());
            }
            out.try_append_str(&buf)
                .map_err(|e| UdfFatalError::ResourceExhausted(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.from_json@1 (`JsonToStructs` / `JacksonParser` + `FailureSafeParser`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FromJsonPayload {
    #[serde(rename = "s")]
    pub schema: JsonTypeNode,
    #[serde(rename = "z")]
    pub tz: String,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "df")]
    pub date_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "tf")]
    pub timestamp_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "nf")]
    pub timestamp_ntz_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "mf")]
    pub time_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "cc")]
    pub corrupt_col: Option<String>,
    #[serde(default, rename = "o")]
    pub scanner: JsonScannerOpts,
    /// Session "now" in UTC microseconds, the date Spark gives time-only TIMESTAMP strings.
    #[serde(rename = "nw")]
    pub now_micros: i64,
    /// A parse mode `from_json` rejects (`PARSE_MODE_UNSUPPORTED`), raised on the first row.
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "um")]
    pub unsupported_mode: Option<String>,
    /// SQL type of a non-STRING corrupt-record column (`INVALID_CORRUPT_RECORD_TYPE`).
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "ct")]
    pub corrupt_type_error: Option<String>,
}

impl FromJsonPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize from_json payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        decode_payload(bytes).map_err(|e| format!("invalid from_json payload: {e}"))
    }
}

/// Intermediate parsed value before emitting into `VariantBuilder`.
/// Needed so `from_json` can overwrite duplicate struct keys, handle partial field failures
/// without corrupting `VariantBuilder` state, and discard malformed arrays/maps cleanly.
enum ParsedVal {
    Null,
    Bool(bool),
    Int(i64),
    Float32(f32),
    Float64(f64),
    Decimal(i128, i8),
    String(String),
    Binary(Vec<u8>),
    Date32(i32),
    TimestampMicros(i64),
    Array(Vec<ParsedVal>),
    Map(Vec<(String, ParsedVal)>),
}

impl ParsedVal {
    fn write_to_builder(&self, b: &mut VariantBuilder) -> Result<(), UdfError> {
        match self {
            Self::Null => b.add_json_null(),
            Self::Bool(v) => b.add_bool(*v),
            Self::Int(v) => b.add_i64(*v),
            Self::Float32(v) => {
                if *v == 0.0 && v.is_sign_negative() {
                    return Err(refusal_error("U-signed-zero", "negative zero in from_json").into());
                }
                b.add_f32(*v);
            }
            Self::Float64(v) => {
                if *v == 0.0 && v.is_sign_negative() {
                    return Err(refusal_error("U-signed-zero", "negative zero in from_json").into());
                }
                b.add_f64(*v);
            }
            Self::Decimal(u, s) => {
                b.add_decimal128(*u, *s);
            }
            Self::String(s) => {
                b.add_string(s)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            Self::Binary(bytes) => {
                b.add_binary(bytes)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            Self::Date32(d) => b.add_date32(*d),
            Self::TimestampMicros(us) => b.add_timestamp_micros(*us),
            Self::Array(elems) => {
                b.begin_array();
                for e in elems {
                    e.write_to_builder(b)?;
                }
                b.end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            Self::Map(entries) => {
                b.begin_array();
                for (k, v) in entries {
                    b.begin_array();
                    b.add_string(k)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                    v.write_to_builder(b)?;
                    b.end_array()
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                b.end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
        }
        Ok(())
    }
}

enum FieldParseErr {
    /// Value did not match target type, but the scanner consumed a well-formed JSON value
    /// cleanly (so surrounding struct can keep remaining fields as partial results!).
    ConversionFailed,
    /// Malformed JSON syntax (truncation, bad escape, unclosed brace/bracket, etc.).
    SyntaxError,
    /// Hard runtime error that must propagate (e.g. `SparkUpgradeException` on datetime pattern,
    /// `U-signed-zero`, or resource limit).
    Fatal(UdfError),
    /// `SparkUpgradeException` from building a DATE or TIMESTAMP formatter. It stops the query
    /// unless a MAP encloses the value: `convertMap` catches it like any other failure. The
    /// second field lists the closing bytes of the arrays it has left so far, innermost first,
    /// or `None` once it has left a STRUCT.
    Upgrade(UdfError, Option<Vec<u8>>),
}

struct LazyParseFormatter {
    pattern: Option<String>,
    /// TIMESTAMP_NTZ formatters are validated without the legacy-formatter hint.
    ntz: bool,
    compiled: Option<Result<CompiledPattern, PatternError>>,
}

impl LazyParseFormatter {
    fn new(pattern: Option<String>, ntz: bool) -> Self {
        Self { pattern, ntz, compiled: None }
    }

    /// `JacksonParser` builds its formatters lazily inside the field converter, whose
    /// `NonFatal` handler lets only `SparkUpgradeException` escape: any other pattern error
    /// is an ordinary field conversion failure.
    fn get(&mut self) -> Result<Option<&CompiledPattern>, FieldParseErr> {
        let Some(ref pat_str) = self.pattern else {
            return Ok(None);
        };
        if self.compiled.is_none() {
            let res = compile_dt_pattern(pat_str, true).map_err(|err| match err {
                PatternError::UnsupportedLength => err,
                _ if self.ntz => PatternError::Unrecognized(pat_str.clone()),
                _ => err,
            });
            if let Ok(ref pat) = res
                && (has_unsupported_dt_field(pat) || unverified_parse_pattern(&pat.elems))
            {
                return Err(FieldParseErr::Fatal(
                    refusal_error("U-datetime-pattern", "unsupported datetime pattern field")
                        .into(),
                ));
            }
            self.compiled = Some(res);
        }
        match self.compiled.as_ref().unwrap() {
            Ok(pat) => Ok(Some(pat)),
            Err(err @ PatternError::UpgradeRecognition(_)) => {
                Err(FieldParseErr::Upgrade(pattern_error_to_udf(err).into(), Some(Vec::new())))
            }
            Err(err @ PatternError::UnsupportedLength) => {
                Err(FieldParseErr::Fatal(pattern_error_to_udf(err).into()))
            }
            Err(_) => Err(FieldParseErr::ConversionFailed),
        }
    }
}

/// `JacksonParser.timeFormatter`, built when the first non-empty TIME string is read.
struct LazyTimeParseFormatter {
    pattern: Option<String>,
    /// `Some(None)`: Java rejects the pattern, so every TIME string fails to convert.
    compiled: Option<Option<CompiledPattern>>,
}

impl LazyTimeParseFormatter {
    /// `Ok(None)` without a `timeFormat`: the string is read like `CAST(... AS TIME)`.
    /// `TimeFormatter` raises no `SparkUpgradeException`, so a rejected pattern is an
    /// ordinary field conversion failure.
    fn get(&mut self) -> Result<Option<&CompiledPattern>, FieldParseErr> {
        let Some(pattern) = &self.pattern else {
            return Ok(None);
        };
        if self.compiled.is_none() {
            // A parsing pattern with an `S` anywhere in it is built by Spark's
            // `createBuilderWithVarLengthSecondFraction`, which splits the pattern on
            // every `'` instead of reading quotes the way Java does (a trailing `''` is
            // dropped, and an unclosed quote can be accepted) and matches the pieces with
            // a regex that stops at a line break. Neither is modeled, so this is checked
            // before the pattern is compiled the way Java reads it.
            if pattern.contains('S') && pattern.contains(['\'', '\n', '\r']) {
                return Err(FieldParseErr::Fatal(
                    refusal_error(
                        "U-datetime-pattern",
                        "timeFormat with a fraction field and a quote or line break",
                    )
                    .into(),
                ));
            }
            self.compiled = Some(match compile_dt_pattern(pattern, true) {
                Ok(compiled) if time_pattern_supported(&compiled) => Some(compiled),
                // Java parses a TIME out of a pattern with date or zone fields as well.
                Ok(_) | Err(PatternError::UnsupportedLength) => {
                    return Err(FieldParseErr::Fatal(
                        refusal_error("U-datetime-pattern", "unsupported timeFormat pattern")
                            .into(),
                    ));
                }
                Err(_) => None,
            });
        }
        match self.compiled.as_ref() {
            Some(Some(compiled)) => Ok(Some(compiled)),
            _ => Err(FieldParseErr::ConversionFailed),
        }
    }
}

/// Parse patterns whose Java behavior is not modeled:
/// - a zone-name field (`z`) resolves short names such as `EST` through locale tables;
/// - a localized offset (`O`) accepts only Java's `GMT+H[:mm[:ss]]` spellings;
/// - an offset field next to a zone-id field lets Java reconcile two zones;
/// - an era (`G`) changes how Java resolves the year-of-era, down to text width and year 0.
fn unverified_parse_pattern(elems: &[PatternElem]) -> bool {
    pattern_has_field(elems, |c| matches!(c, 'z' | 'O' | 'G'))
        || (pattern_has_field(elems, |c| matches!(c, 'X' | 'x' | 'Z'))
            && pattern_has_field(elems, |c| c == 'V'))
}

/// Whether a DATE or TIMESTAMP sits in a STRUCT nested in a MAP value: `(date, timestamp)`.
fn datetime_in_struct_in_map(node: &JsonTypeNode, in_map: bool, in_struct: bool) -> (bool, bool) {
    let merge = |a: (bool, bool), b: (bool, bool)| (a.0 || b.0, a.1 || b.1);
    match node {
        JsonTypeNode::Date => (in_struct, false),
        JsonTypeNode::Timestamp => (false, in_struct),
        JsonTypeNode::Array(elem) => datetime_in_struct_in_map(elem, in_map, in_struct),
        JsonTypeNode::Map(_, value) => datetime_in_struct_in_map(value, true, in_struct),
        JsonTypeNode::Struct(fields) => fields.iter().fold((false, false), |acc, (_, f)| {
            merge(acc, datetime_in_struct_in_map(f, in_map, in_map))
        }),
        _ => (false, false),
    }
}

struct SparkFromJsonUdf;

impl ScalarUdf for SparkFromJsonUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "from_json", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(
                UdfValueError::InvalidArgument("from_json expects 1 argument".into()).into(),
            );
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
        let invalid = |msg: String| UdfError::Fatal(UdfFatalError::InvalidPayload(msg));
        if arg_types != [DataType::Utf8] {
            return Err(invalid("from_json expects (Utf8)".into()));
        }
        let cfg = FromJsonPayload::decode(payload).map_err(invalid)?;
        if !matches!(
            cfg.schema,
            JsonTypeNode::Struct(_) | JsonTypeNode::Array(_) | JsonTypeNode::Map(_, _)
        ) {
            return Err(invalid("from_json root schema must be STRUCT, ARRAY, or MAP".into()));
        }
        cfg.schema.validate(0, true).map_err(invalid)?;
        if !matches!(cfg.schema, JsonTypeNode::Struct(_)) && cfg.corrupt_col.as_deref() == Some("value") {
            return Err(invalid(
                "from_json corrupt record column 'value' needs a STRUCT root schema".into(),
            ));
        }
        // Spark's last same-named field is the corrupt-record column (`StructType.getFieldIndex`).
        let corrupt_idx = match (&cfg.schema, &cfg.corrupt_col) {
            (JsonTypeNode::Struct(fields), Some(cc)) => fields.iter().rposition(|(n, _)| n == cc),
            _ => None,
        };
        let corrupt_is_string = match (&cfg.schema, corrupt_idx) {
            (JsonTypeNode::Struct(fields), Some(idx)) => {
                matches!(fields[idx].1, JsonTypeNode::String)
            }
            _ => true,
        };
        // A non-STRING corrupt-record column is only legal together with the deferred
        // `INVALID_CORRUPT_RECORD_TYPE` error that the analyzer attaches for it.
        if corrupt_is_string != cfg.corrupt_type_error.is_none() {
            return Err(invalid(
                "from_json corrupt record column must be STRING exactly when no type error is deferred"
                    .into(),
            ));
        }
        // The analyzer defers exactly one parse mode error.
        if cfg.unsupported_mode.as_deref().is_some_and(|mode| mode != "DROPMALFORMED") {
            return Err(invalid("from_json deferred parse mode must be DROPMALFORMED".into()));
        }
        // Order of `JsonToStructsEvaluator.parser`: JSONOptions (time zone), mode, corrupt column.
        let zone = resolve_json_zone(&cfg.tz);
        let deferred = if let Err(e) = &zone {
            Some(e.clone())
        } else if let Some(mode) = &cfg.unsupported_mode {
            Some(DeferredJsonError::ParseModeUnsupported(mode.clone()))
        } else {
            cfg.corrupt_type_error.as_ref().map(|actual| DeferredJsonError::InvalidCorruptRecordType {
                column: cfg.corrupt_col.clone().unwrap_or_default(),
                actual: actual.clone(),
            })
        };
        Ok((
            UdfFacts {
                return_type: DataType::Variant,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkFromJsonBound {
                schema: Arc::new(cfg.schema.clone()),
                cfg,
                zone: zone.unwrap_or(SparkZone::Fixed(0)),
                corrupt_idx,
                deferred,
            }),
        ))
    }
}

struct SparkFromJsonBound {
    cfg: FromJsonPayload,
    schema: Arc<JsonTypeNode>,
    zone: SparkZone,
    corrupt_idx: Option<usize>,
    deferred: Option<DeferredJsonError>,
}

impl BoundUdf for SparkFromJsonBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkFromJsonState {
            schema: Arc::clone(&self.schema),
            zone: self.zone,
            scanner_opts: self.cfg.scanner,
            corrupt_col: self.cfg.corrupt_col.clone(),
            corrupt_idx: self.corrupt_idx,
            deferred: self.deferred.clone(),
            now_micros: self.cfg.now_micros,
            date_fmt: LazyParseFormatter::new(self.cfg.date_format.clone(), false),
            ts_fmt: LazyParseFormatter::new(self.cfg.timestamp_format.clone(), false),
            ntz_fmt: LazyParseFormatter::new(self.cfg.timestamp_ntz_format.clone(), true),
            time_fmt: LazyTimeParseFormatter {
                pattern: self.cfg.time_format.clone(),
                compiled: None,
            },
            map_struct_checked: false,
            budget: 0,
            batch_budget: 0,
        }))
    }
}

struct SparkFromJsonState {
    schema: Arc<JsonTypeNode>,
    zone: SparkZone,
    scanner_opts: JsonScannerOpts,
    corrupt_col: Option<String>,
    corrupt_idx: Option<usize>,
    deferred: Option<DeferredJsonError>,
    now_micros: i64,
    date_fmt: LazyParseFormatter,
    ts_fmt: LazyParseFormatter,
    ntz_fmt: LazyParseFormatter,
    time_fmt: LazyTimeParseFormatter,
    map_struct_checked: bool,
    /// Bytes the current row may still allocate for parsed values.
    budget: usize,
    /// Bytes the rows of the current batch may still allocate together.
    batch_budget: usize,
}

/// A parsed value plus whether a nested struct field below it failed to convert
/// (Spark's `PartialValueException`: the value is kept and the record is flagged corrupt).
type Parsed = (ParsedVal, bool);

const PARSED_SLOT_BYTES: usize = std::mem::size_of::<ParsedVal>();

/// 1582-10-15, the first day `RebaseDateTime.rebaseJulianToGregorianDays` leaves unchanged.
const GREGORIAN_CUTOVER_DAY: i32 = -141_427;

/// `DateTimeUtils.cleanLegacyTimestampStr`: `2000-01-01T00:00GMT+01:00` -> `...T00:00+01:00`.
fn clean_legacy_timestamp_str(s: &str) -> Option<String> {
    s.find("GMT").map(|at| format!("{}{}", &s[..at], &s[at + 3..]))
}

/// Jackson `Base64Variants.MIME_NO_LINEFEEDS` decoding as used by `JsonParser.getBinaryValue`:
/// padding is mandatory and whitespace is only skipped between four-character groups.
fn decode_base64_jackson(s: &str) -> Option<Vec<u8>> {
    fn sextet(b: u8) -> Option<u32> {
        Some(u32::from(match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    let mut i = 0usize;
    loop {
        while i < b.len() && b[i] <= b' ' {
            i += 1;
        }
        if i == b.len() {
            return Some(out);
        }
        let quad = b.get(i..i + 4)?;
        i += 4;
        let bits = (sextet(quad[0])? << 18) | (sextet(quad[1])? << 12);
        match (quad[2], quad[3]) {
            (b'=', b'=') => out.push((bits >> 16) as u8),
            (b'=', _) => return None,
            (c, b'=') => {
                let bits = bits | (sextet(c)? << 6);
                out.extend_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8]);
            }
            (c, d) => {
                let bits = bits | (sextet(c)? << 6) | sextet(d)?;
                out.extend_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8, bits as u8]);
            }
        }
    }
}

impl SparkFromJsonState {
    /// Charges the row budget before the matching allocation happens, so an oversized row
    /// fails with a resource error instead of first materializing its whole value tree.
    fn charge(&mut self, bytes: usize) -> Result<(), FieldParseErr> {
        self.check_room(bytes)?;
        self.budget -= bytes;
        self.batch_budget -= bytes;
        Ok(())
    }

    /// Fails when `bytes` more would not fit, without reserving them: used ahead of a copy
    /// whose exact size is charged once it is known.
    fn check_room(&self, bytes: usize) -> Result<(), FieldParseErr> {
        if bytes <= self.budget.min(self.batch_budget) {
            return Ok(());
        }
        Err(self.exhausted(bytes > self.budget))
    }

    fn exhausted(&self, row: bool) -> FieldParseErr {
        let scope = if row { "row" } else { "batch" };
        FieldParseErr::Fatal(
            UdfFatalError::ResourceExhausted(format!("from_json {scope} exceeded memory budget"))
                .into(),
        )
    }

    /// A scanner failure is a JSON syntax error unless the scanner refused the input.
    fn scan_err(&self, sc: &mut JsonScanner<'_>) -> FieldParseErr {
        match sc.refusal.take() {
            None => FieldParseErr::SyntaxError,
            Some(ScanRefusal::RowBudget) => self.exhausted(self.budget <= self.batch_budget),
            Some(ScanRefusal::Depth) => FieldParseErr::Fatal(json_value_refusal(
                "JSON nesting deeper than 128 levels in a STRING field",
            )),
            Some(ScanRefusal::UnquotedName) => {
                FieldParseErr::Fatal(json_value_refusal("non-ASCII unquoted JSON field name"))
            }
            Some(ScanRefusal::Subnormal) => FieldParseErr::Fatal(json_value_refusal(
                "subnormal DOUBLE copied into a STRING field",
            )),
            Some(ScanRefusal::LoneSurrogate) => FieldParseErr::Fatal(json_value_refusal(
                "unpaired UTF-16 surrogate escape in a field name or copied into a STRING field",
            )),
        }
    }

    /// The token does not fit the target type: consume it whole so the caller can go on.
    fn mismatch(&self, sc: &mut JsonScanner<'_>, depth: usize) -> FieldParseErr {
        if sc.skip_value(depth) { FieldParseErr::ConversionFailed } else { self.scan_err(sc) }
    }

    fn at_string(sc: &JsonScanner<'_>) -> bool {
        matches!(sc.peek(), Some(b'"')) || (sc.peek() == Some(b'\'') && sc.opts.allow_single_quotes)
    }

    fn at_number(sc: &JsonScanner<'_>) -> bool {
        matches!(sc.peek(), Some(b'-' | b'+' | b'0'..=b'9' | b'N' | b'I'))
    }

    /// Checks that the string token the scanner stands on fits the budget before anything
    /// copies it: its decoded text is never longer than its raw form.
    fn check_string_token(&self, sc: &mut JsonScanner<'_>) -> Result<(), FieldParseErr> {
        let start = sc.pos;
        if !sc.parse_string(None, None) {
            return Err(self.scan_err(sc));
        }
        let raw_len = sc.pos - start;
        sc.pos = start;
        self.check_room(raw_len)
    }

    fn read_text(&mut self, sc: &mut JsonScanner<'_>) -> Result<String, FieldParseErr> {
        // Whatever an earlier token left behind says nothing about this string.
        sc.lone_surrogate = false;
        self.check_string_token(sc)?;
        let mut s = String::new();
        if !sc.parse_string(Some(&mut s), None) {
            return Err(self.scan_err(sc));
        }
        Ok(s)
    }

    /// Java keeps an unpaired surrogate escape as its own UTF-16 unit, which no pattern
    /// literal matches; the text `read_text` decoded holds a `?` in its place, which a
    /// literal `?` would match. Checked once a `dateFormat`, `timestampFormat`,
    /// `timestampNTZFormat` or `timeFormat` pattern is about to parse that text.
    fn check_pattern_text(sc: &JsonScanner<'_>) -> Result<(), FieldParseErr> {
        if sc.lone_surrogate {
            return Err(FieldParseErr::Fatal(json_value_refusal(
                "unpaired UTF-16 surrogate escape in a string read with a datetime pattern",
            )));
        }
        Ok(())
    }

    /// Spark's bad-record row: every field NULL except the corrupt-record column.
    fn bad_record(&mut self, raw: &str) -> Result<Option<ParsedVal>, UdfError> {
        // Whatever the failed parse had built is gone; the row now holds only this record.
        self.batch_budget += MAX_JSON_ROW_BYTES - self.budget;
        self.budget = MAX_JSON_ROW_BYTES;
        let schema = Arc::clone(&self.schema);
        let JsonTypeNode::Struct(fields) = schema.as_ref() else {
            return Ok(None);
        };
        let mut vals: Vec<ParsedVal> = fields.iter().map(|_| ParsedVal::Null).collect();
        if let Some(idx) = self.corrupt_idx {
            vals[idx] = ParsedVal::String(self.corrupt_record(raw)?);
        }
        Ok(Some(ParsedVal::Array(vals)))
    }

    /// The raw input for the corrupt-record column, charged before it is copied.
    fn corrupt_record(&mut self, raw: &str) -> Result<String, UdfError> {
        match self.charge(raw.len()) {
            Ok(()) => Ok(raw.to_owned()),
            Err(FieldParseErr::Fatal(e) | FieldParseErr::Upgrade(e, _)) => Err(e),
            Err(FieldParseErr::SyntaxError | FieldParseErr::ConversionFailed) => {
                Err(UdfFatalError::ContractViolation("unexpected budget failure kind".into()).into())
            }
        }
    }

    fn parse_root(&mut self, input: &str) -> Result<Option<ParsedVal>, UdfError> {
        let mut sc = JsonScanner::new(input, self.scanner_opts);
        if !sc.skip_ws() {
            // Unclosed comment in non-empty input -> syntax error.
            return self.bad_record(input);
        }
        if sc.peek().is_none() {
            // Empty or whitespace-only input -> SQL NULL for all root types.
            return Ok(None);
        }
        let schema = Arc::clone(&self.schema);
        if !self.map_struct_checked {
            self.map_struct_checked = true;
            // A legacy pattern failure that crosses a STRUCT inside a MAP leaves Spark's parser
            // out of step with the input, and whether a row reaches it depends on the entries
            // before it: such a schema is refused with the first parsed row.
            let (date, ts) = datetime_in_struct_in_map(&schema, false, false);
            if (date && matches!(self.date_fmt.get(), Err(FieldParseErr::Upgrade(..))))
                || (ts && matches!(self.ts_fmt.get(), Err(FieldParseErr::Upgrade(..))))
            {
                return Err(json_value_refusal(
                    "legacy datetime pattern for a STRUCT nested in a MAP",
                ));
            }
        }
        let parsed = match (schema.as_ref(), sc.peek()) {
            (JsonTypeNode::Struct(fields), Some(b'{')) => {
                match self.parse_struct(&mut sc, fields, 0, true) {
                    // A partial result keeps its converted fields and records the raw input.
                    Ok((mut val, true)) => {
                        if let (Some(idx), ParsedVal::Array(vals)) = (self.corrupt_idx, &mut val) {
                            vals[idx] = ParsedVal::String(self.corrupt_record(input)?);
                        }
                        Ok(val)
                    }
                    Ok((val, false)) => Ok(val),
                    Err(e) => Err(e),
                }
            }
            (JsonTypeNode::Array(elem_ty), Some(b'{')) => match elem_ty.as_ref() {
                // A lone JSON object for `ARRAY<STRUCT<...>>` becomes a one-element array.
                JsonTypeNode::Struct(fields) => self
                    .parse_struct(&mut sc, fields, 1, false)
                    .map(|(val, _)| ParsedVal::Array(vec![val])),
                _ => return Ok(None),
            },
            (JsonTypeNode::Array(elem_ty), Some(b'[')) => {
                self.parse_array(&mut sc, elem_ty, 0).map(|(val, _)| val)
            }
            (JsonTypeNode::Map(_, val_ty), Some(b'{')) => {
                self.parse_map(&mut sc, val_ty, 0).map(|(val, _)| val)
            }
            // JSON `null`, a primitive, or the wrong container kind.
            (JsonTypeNode::Struct(_) | JsonTypeNode::Array(_) | JsonTypeNode::Map(_, _), _) => {
                return self.bad_record(input);
            }
            _ => {
                return Err(
                    UdfFatalError::ContractViolation("from_json invalid root schema".into()).into()
                );
            }
        };
        match parsed {
            Ok(val) => Ok(Some(val)),
            Err(FieldParseErr::Fatal(e) | FieldParseErr::Upgrade(e, _)) => Err(e),
            Err(FieldParseErr::SyntaxError | FieldParseErr::ConversionFailed) => {
                self.bad_record(input)
            }
        }
    }

    /// `JacksonParser.convertObject`. `root` excludes the corrupt-record column from matching,
    /// as Spark parses with a schema that does not contain it.
    fn parse_struct(
        &mut self,
        sc: &mut JsonScanner<'_>,
        fields: &[(String, JsonTypeNode)],
        depth: usize,
        root: bool,
    ) -> Result<Parsed, FieldParseErr> {
        if depth >= MAX_JSON_DEPTH || sc.peek() != Some(b'{') {
            return Err(FieldParseErr::SyntaxError);
        }
        sc.pos += 1;
        self.charge((fields.len() + 1) * PARSED_SLOT_BYTES)?;
        let mut vals: Vec<ParsedVal> = fields.iter().map(|_| ParsedVal::Null).collect();
        let mut partial = false;
        if !sc.skip_ws() {
            return Err(self.scan_err(sc));
        }
        if sc.peek() == Some(b'}') {
            sc.pos += 1;
            return Ok((ParsedVal::Array(vals), false));
        }
        let mut key = String::new();
        loop {
            key.clear();
            if !sc.skip_member_name(Some(&mut key)) {
                return Err(self.scan_err(sc));
            }
            let skipped = root && self.corrupt_col.as_deref() == Some(key.as_str());
            match fields.iter().rposition(|(name, _)| name == &key).filter(|_| !skipped) {
                Some(idx) => match self.parse_value(sc, &fields[idx].1, depth + 1) {
                    Ok((val, p)) => {
                        vals[idx] = val;
                        partial |= p;
                    }
                    // Spark skips `row.update`, so an earlier duplicate key keeps its value.
                    Err(FieldParseErr::ConversionFailed) => partial = true,
                    Err(FieldParseErr::Upgrade(e, _)) => {
                        return Err(FieldParseErr::Upgrade(e, None));
                    }
                    Err(e) => return Err(e),
                },
                None => {
                    if !sc.skip_value(depth + 1) {
                        return Err(self.scan_err(sc));
                    }
                }
            }
            if !sc.skip_ws() {
                return Err(self.scan_err(sc));
            }
            match sc.peek() {
                Some(b',') => sc.pos += 1,
                Some(b'}') => {
                    sc.pos += 1;
                    return Ok((ParsedVal::Array(vals), partial));
                }
                _ => return Err(FieldParseErr::SyntaxError),
            }
        }
    }

    /// `JacksonParser.convertArray`: a failed element fails the whole array, a partial element
    /// is kept. On failure the rest of the array is consumed through its `]` so the enclosing
    /// object resumes at its own next member.
    fn parse_array(
        &mut self,
        sc: &mut JsonScanner<'_>,
        elem_ty: &JsonTypeNode,
        depth: usize,
    ) -> Result<Parsed, FieldParseErr> {
        if depth >= MAX_JSON_DEPTH || sc.peek() != Some(b'[') {
            return Err(FieldParseErr::SyntaxError);
        }
        sc.pos += 1;
        if !sc.skip_ws() {
            return Err(self.scan_err(sc));
        }
        let mut elems = Vec::new();
        let mut partial = false;
        if sc.peek() == Some(b']') {
            sc.pos += 1;
            return Ok((ParsedVal::Array(elems), false));
        }
        loop {
            self.charge(PARSED_SLOT_BYTES)?;
            match self.parse_value(sc, elem_ty, depth + 1) {
                Ok((val, p)) => {
                    elems.push(val);
                    partial |= p;
                }
                Err(FieldParseErr::ConversionFailed) => {
                    return Err(if sc.skip_container_rest(b']', depth + 1) {
                        FieldParseErr::ConversionFailed
                    } else {
                        self.scan_err(sc)
                    });
                }
                Err(FieldParseErr::Upgrade(e, open)) => {
                    return Err(FieldParseErr::Upgrade(
                        e,
                        open.map(|mut open| {
                            open.push(b']');
                            open
                        }),
                    ));
                }
                Err(e) => return Err(e),
            }
            if !sc.skip_ws() {
                return Err(self.scan_err(sc));
            }
            match sc.peek() {
                Some(b',') => sc.pos += 1,
                Some(b']') => {
                    sc.pos += 1;
                    return Ok((ParsedVal::Array(elems), partial));
                }
                _ => return Err(FieldParseErr::SyntaxError),
            }
        }
    }

    /// `JacksonParser.convertMap`: a failed value leaves keys and values unbalanced, which
    /// Spark rejects for the whole map; the rest of the object is consumed through its `}`.
    fn parse_map(
        &mut self,
        sc: &mut JsonScanner<'_>,
        val_ty: &JsonTypeNode,
        depth: usize,
    ) -> Result<Parsed, FieldParseErr> {
        if depth >= MAX_JSON_DEPTH || sc.peek() != Some(b'{') {
            return Err(FieldParseErr::SyntaxError);
        }
        sc.pos += 1;
        if !sc.skip_ws() {
            return Err(self.scan_err(sc));
        }
        let mut entries = Vec::new();
        let mut partial = false;
        if sc.peek() == Some(b'}') {
            sc.pos += 1;
            return Ok((ParsedVal::Map(entries), false));
        }
        loop {
            let mut key = String::new();
            if !sc.skip_member_name(Some(&mut key)) {
                return Err(self.scan_err(sc));
            }
            self.charge(PARSED_SLOT_BYTES + std::mem::size_of::<String>() + key.len())?;
            match self.parse_value(sc, val_ty, depth + 1) {
                Ok((val, p)) => {
                    entries.push((key, val));
                    partial |= p;
                }
                Err(FieldParseErr::ConversionFailed) => {
                    return Err(if sc.skip_container_rest(b'}', depth + 1) {
                        FieldParseErr::ConversionFailed
                    } else {
                        self.scan_err(sc)
                    });
                }
                // `convertMap` catches the upgrade error as a failed value. The scanner
                // stands after the offending string, inside the arrays it was read from.
                Err(FieldParseErr::Upgrade(_, Some(arrays))) => {
                    let mut open = vec![b'}'];
                    open.extend(arrays.iter().rev());
                    return Err(if sc.skip_nested(depth, open, true) {
                        FieldParseErr::ConversionFailed
                    } else {
                        self.scan_err(sc)
                    });
                }
                // Spark catches the error in the middle of the nested object and resumes
                // with its parser out of step with the input.
                Err(FieldParseErr::Upgrade(_, None)) => {
                    return Err(FieldParseErr::Fatal(json_value_refusal(
                        "legacy datetime pattern failure inside a STRUCT nested in a MAP",
                    )));
                }
                Err(e) => return Err(e),
            }
            if !sc.skip_ws() {
                return Err(self.scan_err(sc));
            }
            match sc.peek() {
                Some(b',') => sc.pos += 1,
                Some(b'}') => {
                    sc.pos += 1;
                    return Ok((ParsedVal::Map(entries), partial));
                }
                _ => return Err(FieldParseErr::SyntaxError),
            }
        }
    }

    /// Default (`dateFormat` unset) DATE parsing with Spark's legacy fallbacks.
    fn parse_default_date(s: &str) -> Result<i32, FieldParseErr> {
        if let Some(days) = parse_spark_date_str(s) {
            return Ok(days);
        }
        if let Some(days) = clean_legacy_timestamp_str(s).and_then(|c| parse_spark_date_str(&c)) {
            return Ok(days);
        }
        // Spark 1.5 stored dates as day numbers; `rebaseJulianToGregorianDays(text.toInt)`.
        match s.parse::<i32>() {
            Ok(days) if days >= GREGORIAN_CUTOVER_DAY => Ok(days),
            Ok(_) => Err(FieldParseErr::Fatal(json_value_refusal(
                "legacy day-number date before the Gregorian cutover",
            ))),
            // `text.toInt` also reads non-ASCII decimal digits, which are not modeled.
            Err(_) if s.chars().any(|c| !c.is_ascii() && c.is_numeric()) => Err(
                FieldParseErr::Fatal(json_value_refusal("legacy day-number date with non-ASCII digits")),
            ),
            Err(_) => Err(FieldParseErr::ConversionFailed),
        }
    }

    /// The zone database has no transition rules past its horizon; such a local time is
    /// refused instead of being shifted by a guessed offset.
    fn zone_horizon_refusal() -> FieldParseErr {
        FieldParseErr::Fatal(json_value_refusal("TIMESTAMP outside the supported time zone range"))
    }

    /// Java reads a year of up to 19 digits; the pattern engine stops at six.
    fn wide_year_refusal() -> FieldParseErr {
        FieldParseErr::Fatal(json_value_refusal(
            "year with more than six digits under a datetime pattern",
        ))
    }

    /// Zone text whose reading depends on the JDK's zone IDs: `SystemV/*`, `America/Coyhaique`,
    /// or a `z` short name outside the verified ones.
    fn zone_text_refusal() -> FieldParseErr {
        FieldParseErr::Fatal(refusal_error("U-literal-zone", "JSON timestamp zone text unverified against the JDK").into())
    }

    fn parse_default_timestamp(&self, s: &str) -> Result<i64, FieldParseErr> {
        let parse = |s: &str| {
            if names_unverified_zone(s) {
                return Err(Self::zone_text_refusal());
            }
            parse_spark_timestamp_str_checked(s, self.zone, Ok(self.now_micros))
                .map_err(|_| Self::zone_horizon_refusal())
        };
        if let Some(us) = parse(s)? {
            return Ok(us);
        }
        match clean_legacy_timestamp_str(s) {
            Some(cleaned) => parse(&cleaned)?.ok_or(FieldParseErr::ConversionFailed),
            None => Err(FieldParseErr::ConversionFailed),
        }
    }

    /// `Cast(Literal(text), intervalType)`. A string Spark's cast rejects is an ordinary
    /// conversion failure. Two shapes are refused instead, because Spark's cast accepts them
    /// by accident:
    /// - a `|` in a sign position, which the `[+|-]` class of Spark's patterns reads as a plus
    ///   sign; a `|` anywhere else fails to match in Spark as well;
    /// - a single-field value whose unchecked multiplication wraps, which `wraps` reports for
    ///   a string the native cast rejected as out of range.
    fn cast_interval<T>(
        s: &str,
        cast: impl Fn(&str) -> Result<T, IntervalParseErr>,
        wraps: impl Fn(&str) -> bool,
    ) -> Result<T, FieldParseErr> {
        let refusal = || {
            FieldParseErr::Fatal(json_value_refusal(
                "interval string outside the verified cast rules",
            ))
        };
        let err = match cast(s) {
            Ok(value) => return Ok(value),
            Err(err) => err,
        };
        // What Spark reads: only a `|` standing where a sign may stand survives as a `+`.
        let (text, err) = if s.contains('|') {
            let text = s.replace('|', "+");
            match cast(&text) {
                Ok(_) => return Err(refusal()),
                Err(err) => (text, err),
            }
        } else {
            (s.to_owned(), err)
        };
        let out_of_range = matches!(
            err,
            IntervalParseErr::SparkIllegalArgument {
                condition: "INVALID_INTERVAL_FORMAT.INTERVAL_PARSING",
                ..
            }
        );
        Err(if out_of_range && wraps(&text) { refusal() } else { FieldParseErr::ConversionFailed })
    }

    /// `INTERVAL YEAR` runs `Math.toIntExact(value.toLong * MONTHS_PER_YEAR)`: the product
    /// wraps before it is range-checked, so a value past `Long.MaxValue / 12` can come out as
    /// a small interval. `INTERVAL MONTH` has no multiplication. `text` has passed the shape
    /// check of a single-field value, so its digits are the value.
    fn year_months_wrap(text: &str) -> bool {
        let digits: String = text.chars().filter(char::is_ascii_digit).collect();
        digits.parse::<i64>().is_ok_and(|years| years.checked_mul(12).is_none())
    }

    /// `JacksonParser.makeConverter`. `Err(ConversionFailed)` means the scanner stands right
    /// after the complete offending value.
    fn parse_value(
        &mut self,
        sc: &mut JsonScanner<'_>,
        ty: &JsonTypeNode,
        depth: usize,
    ) -> Result<Parsed, FieldParseErr> {
        const FAIL: FieldParseErr = FieldParseErr::ConversionFailed;
        if !sc.skip_ws() {
            return Err(self.scan_err(sc));
        }
        if sc.peek() == Some(b'n') && sc.skip_literal(b"null") {
            return Ok((ParsedVal::Null, false));
        }
        let val = match ty {
            JsonTypeNode::Null => {
                // Spark maps every token to NULL but does not skip a container's children, so
                // the children leak into the enclosing loop; refuse that shape.
                if matches!(sc.peek(), Some(b'[' | b'{')) {
                    return Err(FieldParseErr::Fatal(json_value_refusal(
                        "JSON array or object for a VOID field",
                    )));
                }
                if !sc.skip_value(depth) {
                    return Err(self.scan_err(sc));
                }
                ParsedVal::Null
            }
            JsonTypeNode::Boolean => match sc.peek() {
                Some(b't') if sc.skip_literal(b"true") => ParsedVal::Bool(true),
                Some(b'f') if sc.skip_literal(b"false") => ParsedVal::Bool(false),
                _ => return Err(self.mismatch(sc, depth)),
            },
            JsonTypeNode::Byte | JsonTypeNode::Short | JsonTypeNode::Int | JsonTypeNode::Long => {
                if !Self::at_number(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let Some((raw, kind)) = sc.scan_number() else {
                    return Err(self.scan_err(sc));
                };
                if kind != NumKind::Int {
                    return Err(FAIL);
                }
                let v = parse_int_allowing_leading_zeros(raw).map_err(|()| FAIL)?;
                let v = match ty {
                    // Jackson `JsonParser.getByteValue` accepts [-128, 255] and casts to i8.
                    JsonTypeNode::Byte if (-128..=255).contains(&v) => i64::from(v as i8),
                    JsonTypeNode::Short => i64::from(i16::try_from(v).map_err(|_| FAIL)?),
                    JsonTypeNode::Int => i64::from(i32::try_from(v).map_err(|_| FAIL)?),
                    JsonTypeNode::Long => v,
                    _ => return Err(FAIL),
                };
                ParsedVal::Int(v)
            }
            JsonTypeNode::Float | JsonTypeNode::Double => {
                let is_f32 = matches!(ty, JsonTypeNode::Float);
                let non_finite = if Self::at_number(sc) {
                    let Some((raw, kind)) = sc.scan_number() else {
                        return Err(self.scan_err(sc));
                    };
                    match kind {
                        NumKind::NonFinite(nf) => nf,
                        // Jackson converts integer tokens through `long`, so `-0` is `+0.0`;
                        // everything else is parsed straight to the target width (no
                        // double rounding through `f64` for FLOAT).
                        NumKind::Int | NumKind::Float => {
                            let int = (kind == NumKind::Int)
                                .then(|| parse_int_allowing_leading_zeros(raw).ok())
                                .flatten();
                            let parsed = if is_f32 {
                                let f = match int {
                                    Some(i) => i as f32,
                                    None => raw.parse::<f32>().map_err(|_| FAIL)?,
                                };
                                (f == 0.0 && f.is_sign_negative(), ParsedVal::Float32(f))
                            } else {
                                let f = match int {
                                    Some(i) => i as f64,
                                    None => raw.parse::<f64>().map_err(|_| FAIL)?,
                                };
                                (f == 0.0 && f.is_sign_negative(), ParsedVal::Float64(f))
                            };
                            if parsed.0 {
                                return Err(FieldParseErr::Fatal(
                                    refusal_error("U-signed-zero", "negative zero in from_json")
                                        .into(),
                                ));
                            }
                            return Ok((parsed.1, false));
                        }
                    }
                } else if Self::at_string(sc) {
                    let s = self.read_text(sc)?;
                    // Quoted spellings Spark accepts; note that `"INF"` is not among them.
                    match s.as_str() {
                        _ if !self.scanner_opts.allow_non_numeric_numbers => return Err(FAIL),
                        "NaN" => NonFiniteVal::NaN,
                        "Infinity" | "+Infinity" | "+INF" => NonFiniteVal::PosInf,
                        "-Infinity" | "-INF" => NonFiniteVal::NegInf,
                        _ => return Err(FAIL),
                    }
                } else {
                    return Err(self.mismatch(sc, depth));
                };
                let f = match non_finite {
                    NonFiniteVal::NaN => f64::NAN,
                    NonFiniteVal::PosInf => f64::INFINITY,
                    NonFiniteVal::NegInf => f64::NEG_INFINITY,
                };
                if is_f32 { ParsedVal::Float32(f as f32) } else { ParsedVal::Float64(f) }
            }
            JsonTypeNode::Decimal(p, s) => {
                let unscaled = if Self::at_number(sc) {
                    let Some((raw, kind)) = sc.scan_number() else {
                        return Err(self.scan_err(sc));
                    };
                    if matches!(kind, NumKind::NonFinite(_)) {
                        return Err(FAIL);
                    }
                    parse_spark_decimal_str(raw, *p, *s)
                } else if Self::at_string(sc) {
                    // `new BigDecimal(text.replaceAll(",", ""))`: grouping commas are dropped
                    // and, unlike CAST, surrounding whitespace is not trimmed.
                    let text = self.read_text(sc)?.replace(',', "");
                    if text.chars().next().is_none_or(|c| c <= ' ')
                        || text.chars().next_back().is_some_and(|c| c <= ' ')
                    {
                        return Err(FAIL);
                    }
                    parse_spark_decimal_str(&text, *p, *s)
                } else {
                    return Err(self.mismatch(sc, depth));
                };
                ParsedVal::Decimal(unscaled.map_err(|_| FAIL)?, *s)
            }
            JsonTypeNode::String => {
                let mut s = String::new();
                let ok = if Self::at_string(sc) {
                    self.check_string_token(sc)?;
                    sc.parse_string(Some(&mut s), None)
                } else {
                    // The re-serialized text may outgrow its source; cap it as it is written.
                    sc.out_limit = self.budget.min(self.batch_budget);
                    sc.read_value_as_json_string(depth, &mut s)
                };
                if !ok {
                    return Err(self.scan_err(sc));
                }
                self.charge(s.len())?;
                ParsedVal::String(s)
            }
            JsonTypeNode::Binary => {
                if !Self::at_string(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let text = self.read_text(sc)?;
                // Decoded bytes never exceed the encoded text.
                self.check_room(text.len())?;
                let bytes = decode_base64_jackson(&text).ok_or(FAIL)?;
                self.charge(bytes.len())?;
                ParsedVal::Binary(bytes)
            }
            JsonTypeNode::Date => {
                if !Self::at_string(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let s = self.read_text(sc)?;
                if s.is_empty() {
                    return Err(FAIL);
                }
                let days = match self.date_fmt.get()? {
                    Some(compiled) => {
                        Self::check_pattern_text(sc)?;
                        match parse_date_with_compiled(&s, compiled) {
                            Ok(days) => days,
                            Err(ParseDtErr::YearTooWide) => {
                                return Err(Self::wide_year_refusal());
                            }
                            Err(ParseDtErr::ZoneText) => return Err(Self::zone_text_refusal()),
                            Err(_) => return Err(FAIL),
                        }
                    }
                    None => Self::parse_default_date(&s)?,
                };
                ParsedVal::Date32(days)
            }
            JsonTypeNode::Timestamp => {
                let us = if Self::at_string(sc) {
                    let s = self.read_text(sc)?;
                    if s.is_empty() {
                        return Err(FAIL);
                    }
                    match self.ts_fmt.get()? {
                        Some(compiled) => {
                            Self::check_pattern_text(sc)?;
                            match parse_with_compiled_zoned(&s, compiled, self.zone, true) {
                                Ok((us, _, _)) => us,
                                Err(ParseDtErr::ZoneHorizon) => {
                                    return Err(Self::zone_horizon_refusal());
                                }
                                Err(ParseDtErr::YearTooWide) => {
                                    return Err(Self::wide_year_refusal());
                                }
                                Err(ParseDtErr::ZoneText) => return Err(Self::zone_text_refusal()),
                                Err(_) => return Err(FAIL),
                            }
                        }
                        None => self.parse_default_timestamp(&s)?,
                    }
                } else if Self::at_number(sc) {
                    let Some((raw, kind)) = sc.scan_number() else {
                        return Err(self.scan_err(sc));
                    };
                    if kind != NumKind::Int {
                        return Err(FAIL);
                    }
                    let secs = parse_int_allowing_leading_zeros(raw).map_err(|()| FAIL)?;
                    // Spark's `getLongValue * 1000000L` wraps silently; refuse instead.
                    secs.checked_mul(1_000_000).ok_or_else(|| {
                        FieldParseErr::Fatal(json_value_refusal(
                            "epoch-second TIMESTAMP overflows microseconds",
                        ))
                    })?
                } else {
                    return Err(self.mismatch(sc, depth));
                };
                ParsedVal::TimestampMicros(us)
            }
            JsonTypeNode::TimestampNtz => {
                if !Self::at_string(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let s = self.read_text(sc)?;
                if s.is_empty() {
                    return Err(FAIL);
                }
                // `parseWithoutTimeZone(text, allowTimeZone = false)`: input that carries a
                // zone is rejected, while an optional zone section may simply stay unused.
                let us = match self.ntz_fmt.get()? {
                    Some(compiled) => {
                        Self::check_pattern_text(sc)?;
                        match parse_with_compiled_zoned(&s, compiled, SparkZone::Fixed(0), false) {
                            Ok((us, _, false)) => us,
                            Err(ParseDtErr::YearTooWide) => return Err(Self::wide_year_refusal()),
                            _ => return Err(FAIL),
                        }
                    }
                    None => parse_spark_timestamp_ntz_str_without_zone(&s).ok_or(FAIL)?,
                };
                ParsedVal::TimestampMicros(us)
            }
            JsonTypeNode::Time { precision } => {
                if !Self::at_string(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let s = self.read_text(sc)?;
                if s.is_empty() {
                    return Err(FAIL);
                }
                let nanos = match self.time_fmt.get()? {
                    Some(compiled) => {
                        Self::check_pattern_text(sc)?;
                        parse_time_with_pattern(&s, compiled)
                    }
                    None => parse_spark_time_str(&s),
                }
                .ok_or(FAIL)?;
                // Spark stores the digits past the declared precision as they were read.
                if nanos != truncate_time_to_precision(nanos, *precision) {
                    return Err(FieldParseErr::Fatal(json_value_refusal(
                        "TIME string with non-zero fractional digits beyond its declared precision",
                    )));
                }
                ParsedVal::Int(nanos)
            }
            // `Cast(Literal(text), intervalType)`: a bare value or a whole ANSI literal.
            JsonTypeNode::YearMonthInterval { start, end } => {
                if !Self::at_string(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let s = self.read_text(sc)?;
                let (start, end) = ym_fields(*start, *end).map_err(|e| {
                    FieldParseErr::Fatal(UdfFatalError::ContractViolation(e).into())
                })?;
                let months = Self::cast_interval(
                    &s,
                    |text| cast_string_to_ym_interval(text, start, end),
                    |text| end == YearMonthField::Year && Self::year_months_wrap(text),
                )?;
                ParsedVal::Int(i64::from(months))
            }
            JsonTypeNode::DayTimeInterval { start, end } => {
                if !Self::at_string(sc) {
                    return Err(self.mismatch(sc, depth));
                }
                let s = self.read_text(sc)?;
                let (start, end) = dt_fields(*start, *end).map_err(|e| {
                    FieldParseErr::Fatal(UdfFatalError::ContractViolation(e).into())
                })?;
                // `DAY`, `HOUR` and `MINUTE` multiply their value unchecked; no other
                // out-of-range failure exists for them.
                let micros = Self::cast_interval(
                    &s,
                    |text| cast_string_to_dt_interval(text, start, end),
                    |_| start == end && end != DayTimeField::Second,
                )?;
                // Spark's `parseSecondNano` drops the sign of a negative `SECOND` value
                // below one second.
                if (start, end) == (DayTimeField::Second, DayTimeField::Second)
                    && (-999_999..0).contains(&micros)
                {
                    return Err(FieldParseErr::Fatal(json_value_refusal(
                        "negative INTERVAL SECOND string below one second",
                    )));
                }
                ParsedVal::Int(micros)
            }
            JsonTypeNode::Struct(fields) => {
                if sc.peek() != Some(b'{') {
                    return Err(self.mismatch(sc, depth));
                }
                return self.parse_struct(sc, fields, depth, false);
            }
            JsonTypeNode::Array(elem_ty) => {
                if sc.peek() != Some(b'[') {
                    return Err(self.mismatch(sc, depth));
                }
                return self.parse_array(sc, elem_ty, depth);
            }
            JsonTypeNode::Map(_, val_ty) => {
                if sc.peek() != Some(b'{') {
                    return Err(self.mismatch(sc, depth));
                }
                return self.parse_map(sc, val_ty, depth);
            }
        };
        Ok((val, false))
    }
}

fn parse_int_allowing_leading_zeros(raw: &str) -> Result<i64, ()> {
    if let Ok(v) = raw.parse::<i64>() {
        return Ok(v);
    }
    let neg = raw.starts_with('-');
    let digits = raw.trim_start_matches('-').trim_start_matches('0');
    if digits.is_empty() {
        return Ok(0);
    }
    if neg {
        format!("-{digits}").parse::<i64>().map_err(|_| ())
    } else {
        digits.parse::<i64>().map_err(|_| ())
    }
}

impl UdfState for SparkFromJsonState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(
                UdfFatalError::ContractViolation("from_json expected flat Utf8".into()).into(),
            );
        };
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut builder = VariantBuilder::new();
        self.batch_budget = MAX_JSON_BATCH_BYTES;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            // Spark builds its parser on the first non-NULL input.
            if let Some(err) = &self.deferred {
                return Err(err.to_udf());
            }
            let s = views[i].as_str(buffers);
            self.budget = MAX_JSON_ROW_BYTES;
            match self.parse_root(s)? {
                Some(parsed) => {
                    builder.clear();
                    parsed.write_to_builder(&mut builder)?;
                    out.try_append_builder(&mut builder)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                None => out.append_null(),
            }
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 6. Pure JSON schema inference + `spark.schema_of_json@1`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct JsonInferOptions {
    #[serde(default, rename = "ps")]
    pub primitives_as_string: bool,
    #[serde(default, rename = "pd")]
    pub prefers_decimal: bool,
    #[serde(default, rename = "df")]
    pub drop_field_if_all_null: bool,
    #[serde(default, rename = "o")]
    pub scanner: JsonScannerOpts,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum InferredType {
    Null,
    Boolean,
    Long,
    Double,
    Decimal(u8, i8),
    String,
    Array(Box<InferredType>),
    Struct(Vec<(String, InferredType)>),
}

/// Why `schema_of_json` could not produce a schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonInferError {
    Malformed,
    /// `prefersDecimal` met a number token whose `BigDecimal` scale is negative
    /// (Spark raises `NEGATIVE_SCALE_DISALLOWED` from the `DecimalType` constructor).
    NegativeScale(i64),
    /// Valid Spark input outside the verified inference range; fails closed.
    Unsupported(&'static str),
}

impl JsonInferError {
    pub fn message(&self) -> String {
        match self {
            Self::Malformed => "malformed JSON input".into(),
            Self::NegativeScale(scale) => format!("negative decimal scale {scale}"),
            Self::Unsupported(what) => (*what).into(),
        }
    }
}

pub const NEGATIVE_SCALE_CONF: &str = "\"spark.sql.legacy.allowNegativeScaleOfDecimal\"";

fn utf16_cmp(a: &str, b: &str) -> Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

/// Whether `java_eq_ignore_case` cannot vouch for `c`. Java folds one UTF-16 unit with its
/// simple case mapping: a character whose full mapping has several characters (`U+0130`
/// lowercases to plain `i` in Java) is not modeled, and outside the long-stable Latin, Greek,
/// Cyrillic and Armenian blocks the two Unicode versions may disagree on what has a case.
/// Since JDK 16 Java also folds supplementary characters by code point, so a cased one (such
/// as Deseret `U+10400`) is not vouched for either.
fn has_unverified_case_mapping(c: char) -> bool {
    if c.is_ascii() {
        return false;
    }
    let (mut up, mut lo) = (c.to_uppercase(), c.to_lowercase());
    let (u, l) = (up.next(), lo.next());
    let multi = up.next().is_some() || lo.next().is_some();
    multi || ((u != Some(c) || l != Some(c)) && c >= '\u{590}')
}

/// `java.lang.String.equalsIgnoreCase` for names `has_unverified_case_mapping` lets through:
/// only BMP characters fold here, a cased supplementary character never reaches this.
fn java_eq_ignore_case(a: &str, b: &str) -> bool {
    let fold = |c: char, upper: bool| -> char {
        if (c as u32) > 0xFFFF {
            return c;
        }
        let mut it: Box<dyn Iterator<Item = char>> =
            if upper { Box::new(c.to_uppercase()) } else { Box::new(c.to_lowercase()) };
        match (it.next(), it.next()) {
            (Some(x), None) => x,
            _ => c,
        }
    };
    let (mut x, mut y) = (a.chars(), b.chars());
    loop {
        match (x.next(), y.next()) {
            (None, None) => return true,
            (Some(p), Some(q)) => {
                if p != q
                    && fold(p, true) != fold(q, true)
                    && fold(fold(p, true), false) != fold(fold(q, true), false)
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// `(precision, scale)` of `new java.math.BigDecimal(s)` for ASCII input, or `None` where Java
/// throws `NumberFormatException`. The scale is negative for inputs such as `1E3`.
fn java_big_decimal_precision_scale(s: &str) -> Option<(i64, i64)> {
    let b = s.as_bytes();
    let mut i = 0usize;
    if matches!(b.first(), Some(b'+' | b'-')) {
        i += 1;
    }
    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let int_part = &s[int_start..i];
    let mut frac_part = "";
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        frac_part = &s[frac_start..i];
    }
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    let mut exp: i64 = 0;
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        let exp_start = i;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        if i == b.len() || !b[i..].iter().all(u8::is_ascii_digit) {
            return None;
        }
        // Java limits the exponent to an `int`.
        exp = i64::from(s[exp_start..].trim_start_matches('+').parse::<i32>().ok()?);
        i = b.len();
    }
    if i != b.len() {
        return None;
    }
    // The unscaled value drops leading zeros; zero itself has precision 1.
    let zeros = int_part.len() - int_part.trim_start_matches('0').len();
    let significant = if zeros == int_part.len() {
        frac_part.trim_start_matches('0').len()
    } else {
        int_part.len() - zeros + frac_part.len()
    };
    let scale = (frac_part.len() as i64).checked_sub(exp)?;
    i32::try_from(scale).ok()?;
    Some((significant.max(1) as i64, scale))
}

/// `JsonInferSchema.inferField` for a non-empty `VALUE_STRING`.
fn infer_string(s: &str, opts: JsonInferOptions) -> Result<InferredType, JsonInferError> {
    if s.is_empty() {
        // Spark treats empty strings like nulls until all values are merged.
        return Ok(InferredType::Null);
    }
    if !opts.prefers_decimal {
        return Ok(InferredType::String);
    }
    if s.chars().any(|c| !c.is_ascii() && c.is_numeric()) {
        // ponytail: `BigDecimal(String)` also accepts non-ASCII decimal digits; refuse rather
        // than guess. Any other non-ASCII text cannot be a number and stays a STRING below.
        return Err(JsonInferError::Unsupported(
            "prefersDecimal with non-ASCII digits in a string value",
        ));
    }
    // `ExprUtils.getDecimalParser(Locale.US)` removes grouping commas, then `DecimalType(p, s)`
    // must construct (0 <= scale <= precision <= 38) or the value stays a STRING.
    Ok(match java_big_decimal_precision_scale(&s.replace(',', "")) {
        Some((p, scale)) if (0..=p).contains(&scale) && p <= 38 => {
            InferredType::Decimal(p as u8, scale as i8)
        }
        _ => InferredType::String,
    })
}

/// `DecimalType(max(precision, scale), scale)` or `DoubleType`, as for Jackson number tokens.
fn infer_number_as_decimal(raw: &str) -> Result<InferredType, JsonInferError> {
    // A number token always has BigDecimal's syntax, so only its exponent can be rejected;
    // Spark then fails with Jackson's raw conversion error.
    let Some((p, scale)) = java_big_decimal_precision_scale(raw) else {
        return Err(JsonInferError::Unsupported(
            "prefersDecimal with a number whose exponent exceeds BigDecimal's range",
        ));
    };
    if p.max(scale) > 38 {
        return Ok(InferredType::Double);
    }
    if scale < 0 {
        return Err(JsonInferError::NegativeScale(scale));
    }
    Ok(InferredType::Decimal(p.max(scale) as u8, scale as i8))
}

fn infer_value(
    sc: &mut JsonScanner<'_>,
    opts: JsonInferOptions,
    depth: usize,
) -> Result<InferredType, JsonInferError> {
    const BAD: JsonInferError = JsonInferError::Malformed;
    let literal = |ok: bool, ty: InferredType| if ok { Ok(ty) } else { Err(BAD) };
    let bool_ty =
        if opts.primitives_as_string { InferredType::String } else { InferredType::Boolean };
    if !sc.skip_ws() {
        return Err(BAD);
    }
    match sc.peek().ok_or(BAD)? {
        b'n' => literal(sc.skip_literal(b"null"), InferredType::Null),
        b't' => literal(sc.skip_literal(b"true"), bool_ty),
        b'f' => literal(sc.skip_literal(b"false"), bool_ty),
        q if q == b'"' || (q == b'\'' && opts.scanner.allow_single_quotes) => {
            let mut s = String::new();
            if !sc.parse_string(Some(&mut s), None) {
                return Err(BAD);
            }
            infer_string(&s, opts)
        }
        b'-' | b'+' | b'0'..=b'9' | b'N' | b'I' => {
            let (raw, kind) = sc.scan_number().ok_or(BAD)?;
            if opts.primitives_as_string {
                return Ok(InferredType::String);
            }
            match kind {
                NumKind::Int if parse_int_allowing_leading_zeros(raw).is_ok() => {
                    Ok(InferredType::Long)
                }
                NumKind::Int => infer_number_as_decimal(raw),
                NumKind::Float if opts.prefers_decimal => infer_number_as_decimal(raw),
                NumKind::Float => Ok(InferredType::Double),
                // Spark surfaces a raw `NumberFormatException` from `getDecimalValue` here.
                NumKind::NonFinite(_) if opts.prefers_decimal => Err(JsonInferError::Unsupported(
                    "prefersDecimal with a non-finite number token",
                )),
                NumKind::NonFinite(_) => Ok(InferredType::Double),
            }
        }
        open @ (b'[' | b'{') => {
            if depth >= MAX_SAFE_RECURSION_DEPTH {
                // ponytail: recursive walker; Jackson allows 1000 levels, an explicit stack
                // lifts this ceiling if deeply nested documents ever matter.
                return Err(JsonInferError::Unsupported("JSON nesting deeper than 128 levels"));
            }
            sc.pos += 1;
            if !sc.skip_ws() {
                return Err(BAD);
            }
            if open == b'[' {
                let mut elem_ty = InferredType::Null;
                if sc.peek() == Some(b']') {
                    sc.pos += 1;
                    return Ok(InferredType::Array(Box::new(elem_ty)));
                }
                loop {
                    let next_ty = infer_value(sc, opts, depth + 1)?;
                    elem_ty = compatible_inferred_type(elem_ty, next_ty);
                    if !sc.skip_ws() {
                        return Err(BAD);
                    }
                    match sc.peek() {
                        Some(b',') => sc.pos += 1,
                        Some(b']') => {
                            sc.pos += 1;
                            return Ok(InferredType::Array(Box::new(elem_ty)));
                        }
                        _ => return Err(BAD),
                    }
                }
            }
            let mut fields: Vec<(String, InferredType)> = Vec::new();
            if sc.peek() == Some(b'}') {
                sc.pos += 1;
                return Ok(InferredType::Struct(fields));
            }
            loop {
                let mut key = String::new();
                if !sc.skip_ws()
                    || !sc.parse_field_name(Some(&mut key), Some(MAX_JSON_NAME_LEN))
                    || !sc.skip_ws()
                    || sc.peek() != Some(b':')
                {
                    if sc.refusal == Some(ScanRefusal::LoneSurrogate) {
                        return Err(JsonInferError::Unsupported(
                            "unpaired UTF-16 surrogate escape in a field name",
                        ));
                    }
                    return Err(BAD);
                }
                sc.pos += 1;
                if key.chars().any(has_unverified_case_mapping) {
                    return Err(JsonInferError::Unsupported(
                        "field name with a letter case mapping outside the verified range",
                    ));
                }
                // Spark keeps duplicate keys as separate fields (`builder +=`).
                fields.push((key, infer_value(sc, opts, depth + 1)?));
                if !sc.skip_ws() {
                    return Err(BAD);
                }
                match sc.peek() {
                    Some(b',') => sc.pos += 1,
                    Some(b'}') => {
                        sc.pos += 1;
                        // Stable, like `java.util.Arrays.sort` on objects.
                        fields.sort_by(|(a, _), (b, _)| utf16_cmp(a, b));
                        return Ok(InferredType::Struct(fields));
                    }
                    _ => return Err(BAD),
                }
            }
        }
        _ => Err(BAD),
    }
}

/// `TypeCoercion.findTightestCommonType` restricted to the types inference produces.
fn tightest_common_type(a: &InferredType, b: &InferredType) -> Option<InferredType> {
    use InferredType::*;
    Some(match (a, b) {
        _ if a == b => a.clone(),
        (Null, t) | (t, Null) => t.clone(),
        (Long, Double) | (Double, Long) => Double,
        // `DecimalType.isWiderThan(LongType)`: at least 20 integral digits.
        (Long, Decimal(p, s)) | (Decimal(p, s), Long) if i16::from(*p) - i16::from(*s) >= 20 => {
            Decimal(*p, *s)
        }
        (Array(x), Array(y)) => Array(Box::new(tightest_common_type(x, y)?)),
        // Same-shaped structs resolve pairwise with the case-insensitive resolver and keep the
        // left field names.
        (Struct(f1), Struct(f2)) if f1.len() == f2.len() => {
            let mut out = Vec::with_capacity(f1.len());
            for ((n1, t1), (n2, t2)) in f1.iter().zip(f2) {
                if !java_eq_ignore_case(n1, n2) {
                    return None;
                }
                out.push((n1.clone(), tightest_common_type(t1, t2)?));
            }
            Struct(out)
        }
        _ => return None,
    })
}

/// `JsonInferSchema.compatibleType`.
fn compatible_inferred_type(a: InferredType, b: InferredType) -> InferredType {
    use InferredType::*;
    if let Some(t) = tightest_common_type(&a, &b) {
        return t;
    }
    let widen = |p1: u8, s1: i8, p2: u8, s2: i8| {
        let scale = s1.max(s2);
        let range = (i16::from(p1) - i16::from(s1)).max(i16::from(p2) - i16::from(s2));
        if range + i16::from(scale) > 38 {
            Double
        } else {
            Decimal((range + i16::from(scale)) as u8, scale)
        }
    };
    match (a, b) {
        (Decimal(_, _), Double) | (Double, Decimal(_, _)) => Double,
        (Decimal(p1, s1), Decimal(p2, s2)) => widen(p1, s1, p2, s2),
        // `DecimalType.forType(LongType)` is DECIMAL(20,0).
        (Long, Decimal(p, s)) | (Decimal(p, s), Long) => widen(20, 0, p, s),
        (Array(x), Array(y)) => Array(Box::new(compatible_inferred_type(*x, *y))),
        (Struct(f1), Struct(f2)) => {
            // Both sides are sorted, so a linear merge pairs equal names in order; surplus
            // duplicates on either side are kept, as in Spark.
            let mut out = Vec::with_capacity(f1.len().max(f2.len()));
            let (mut i1, mut i2) = (f1.into_iter().peekable(), f2.into_iter().peekable());
            loop {
                let order = match (i1.peek(), i2.peek()) {
                    (Some((n1, _)), Some((n2, _))) => utf16_cmp(n1, n2),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => break,
                };
                match order {
                    Ordering::Less => out.extend(i1.next()),
                    Ordering::Greater => out.extend(i2.next()),
                    Ordering::Equal => {
                        if let (Some((name, t1)), Some((_, t2))) = (i1.next(), i2.next()) {
                            out.push((name, compatible_inferred_type(t1, t2)));
                        }
                    }
                }
            }
            Struct(out)
        }
        _ => String,
    }
}

/// `JsonInferSchema.canonicalizeType`: drops empty-named fields and empty structs, and turns
/// `NullType` into `STRING` (or drops it under `dropFieldIfAllNull`).
fn canonicalize_inferred(ty: InferredType, drop_nulls: bool) -> Option<InferredType> {
    match ty {
        InferredType::Null => (!drop_nulls).then_some(InferredType::String),
        InferredType::Array(e) => {
            canonicalize_inferred(*e, drop_nulls).map(|t| InferredType::Array(Box::new(t)))
        }
        InferredType::Struct(fields) => {
            let out: Vec<_> = fields
                .into_iter()
                .filter(|(name, _)| !name.is_empty())
                .filter_map(|(name, t)| canonicalize_inferred(t, drop_nulls).map(|t| (name, t)))
                .collect();
            (!out.is_empty()).then_some(InferredType::Struct(out))
        }
        other => Some(other),
    }
}

fn quote_ddl_field_name(name: &str) -> String {
    let valid_bare = !name.is_empty()
        && name.bytes().enumerate().all(|(i, b)| {
            if i == 0 {
                b.is_ascii_alphabetic() || b == b'_'
            } else {
                b.is_ascii_alphanumeric() || b == b'_'
            }
        });
    if valid_bare {
        name.to_owned()
    } else {
        format!("`{}`", name.replace('`', "``"))
    }
}

fn format_inferred_ddl(ty: &InferredType, out: &mut String) {
    match ty {
        InferredType::Null | InferredType::String => out.push_str("STRING"),
        InferredType::Boolean => out.push_str("BOOLEAN"),
        InferredType::Long => out.push_str("BIGINT"),
        InferredType::Double => out.push_str("DOUBLE"),
        InferredType::Decimal(p, s) => {
            let _ = write!(out, "DECIMAL({p},{s})");
        }
        InferredType::Array(e) => {
            out.push_str("ARRAY<");
            format_inferred_ddl(e, out);
            out.push('>');
        }
        InferredType::Struct(fields) => {
            out.push_str("STRUCT<");
            for (idx, (k, v)) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&quote_ddl_field_name(k));
                out.push_str(": ");
                format_inferred_ddl(v, out);
            }
            out.push('>');
        }
    }
}

/// Shared pure Spark `JsonInferSchema` evaluator used both by `spark.schema_of_json@1`
/// and by `from_json(..., schema_of_json(...))` at analysis time
/// (`SchemaOfJsonEvaluator.evaluate`).
pub fn infer_json_schema(json: &str, opts: JsonInferOptions) -> Result<String, JsonInferError> {
    let mut sc = JsonScanner::new(json, opts.scanner);
    if !sc.skip_ws() {
        return Err(JsonInferError::Malformed);
    }
    let inferred = if sc.peek().is_none() {
        InferredType::Null
    } else {
        infer_value(&mut sc, opts, 0)?
    };
    let drop_nulls = opts.drop_field_if_all_null;
    let empty = || InferredType::Struct(Vec::new());
    let canon = match inferred {
        st @ InferredType::Struct(_) => canonicalize_inferred(st, drop_nulls).unwrap_or_else(empty),
        InferredType::Array(e) if matches!(*e, InferredType::Struct(_)) => InferredType::Array(
            Box::new(canonicalize_inferred(*e, drop_nulls).unwrap_or_else(empty)),
        ),
        other => canonicalize_inferred(other, drop_nulls).unwrap_or(InferredType::String),
    };
    let mut out = String::new();
    format_inferred_ddl(&canon, &mut out);
    Ok(out)
}

fn infer_error_to_udf(err: &JsonInferError) -> UdfError {
    match err {
        JsonInferError::NegativeScale(scale) => spark_udf_error(
            "NEGATIVE_SCALE_DISALLOWED",
            SparkExceptionKind::PlainAnalysis,
            vec![scale.to_string(), NEGATIVE_SCALE_CONF.into()],
        ),
        _ => refusal_error("U-json-schema", &err.message()).into(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaOfJsonPayload {
    #[serde(rename = "o")]
    pub opts: JsonInferOptions,
}

impl SchemaOfJsonPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize schema_of_json payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid schema_of_json payload: {e}"))
    }
}

struct SparkSchemaOfJsonUdf;

impl ScalarUdf for SparkSchemaOfJsonUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "schema_of_json", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(
                UdfValueError::InvalidArgument("schema_of_json expects 1 argument".into()).into(),
            );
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
            return Err(
                UdfFatalError::InvalidPayload("schema_of_json expects (Utf8)".into()).into(),
            );
        }
        let cfg = SchemaOfJsonPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                // NULL rows must reach `invoke`, which refuses them: the result is non-nullable.
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(SparkSchemaOfJsonBound { opts: cfg.opts }),
        ))
    }
}

struct SparkSchemaOfJsonBound {
    opts: JsonInferOptions,
}

impl BoundUdf for SparkSchemaOfJsonBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkSchemaOfJsonState { opts: self.opts }))
    }
}

struct SparkSchemaOfJsonState {
    opts: JsonInferOptions,
}

impl UdfState for SparkSchemaOfJsonState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "schema_of_json expected flat Utf8".into(),
            )
            .into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                // The result is declared non-nullable. Spark rejects a NULL input during
                // analysis; one that only shows up here is refused instead of leaking.
                return Err(infer_error_to_udf(&JsonInferError::Unsupported(
                    "schema_of_json input evaluated to NULL",
                )));
            }
            let s = views[i].as_str(buffers);
            match infer_json_schema(s, self.opts) {
                Ok(ddl) => {
                    out.try_append_str(&ddl)
                        .map_err(|e| UdfFatalError::ResourceExhausted(format!("{e:?}")))?;
                }
                Err(err) => return Err(infer_error_to_udf(&err)),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

/// Test hook: copies the JSON value in `input` the way a STRING field receives nested JSON,
/// under an output limit. Returns whether the copy succeeded, the refusal if any, and the
/// capacity the output reached. The library has no test target of its own, so the scanner
/// is exercised from the binary's tests through this function.
#[doc(hidden)]
pub fn raw_json_copy_probe(input: &str, limit: usize) -> (bool, Option<String>, usize) {
    let mut sc = JsonScanner::new(input, JsonScannerOpts::spark_json_default());
    sc.out_limit = limit;
    let mut out = String::new();
    let ok = sc.read_value_as_json_string(0, &mut out);
    (ok, sc.refusal.map(|r| format!("{r:?}")), out.capacity())
}
