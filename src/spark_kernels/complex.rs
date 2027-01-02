//! Vectorized Spark complex-type (`ARRAY`, `STRUCT`, `MAP`) scalar kernels:
//! - `spark.guard_signed_zero@1` (rejects IEEE `-0.0` before entering `VariantBuilder`)
//! - `spark.create_map@1` (builds insertion-order `[[k, v], ...]` enforcing `NULL_MAP_KEY` & dedup policy)
//! - `spark.array_extract@1` (`arr[idx]`, `get(arr, idx)`, `element_at(arr, idx)`, `try_element_at(arr, idx)`)
//! - `spark.map_extract@1` (`map[key]`, `element_at(map, key)`, `try_element_at(map, key)`, `map.field`)
//! - `spark.struct_extract@1` (`s.field` by ordinal on positional `Variant::Array`)
//! - `spark.array_struct_extract@1` (`arr_of_struct.field` -> `ARRAY<field>`)
//! - `spark.collection_size@1` (`size`, `cardinality`, `array_size` on `ARRAY` and `MAP`)

use std::collections::HashMap;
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
    BinaryViewBuilder, FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder,
    VariantVectorBuilder, Vector,
};
use serde::{Deserialize, Serialize};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkGuardSignedZeroUdf))?;
    builder.register_scalar(Arc::new(SparkCreateMapUdf))?;
    builder.register_scalar(Arc::new(SparkArrayExtractUdf))?;
    builder.register_scalar(Arc::new(SparkMapExtractUdf))?;
    builder.register_scalar(Arc::new(SparkStructExtractUdf))?;
    builder.register_scalar(Arc::new(SparkArrayStructExtractUdf))?;
    builder.register_scalar(Arc::new(SparkCollectionSizeUdf))?;
    builder.register_scalar(Arc::new(SparkMapSortUdf))?;
    builder.register_scalar(Arc::new(SparkComplexWidenUdf))?;
    builder.register_scalar(Arc::new(SparkMapContainsKeyUdf))?;
    builder.register_scalar(Arc::new(SparkMapKeysUdf))?;
    builder.register_scalar(Arc::new(SparkMapValuesUdf))?;
    builder.register_scalar(Arc::new(SparkArrayContainsUdf))?;
    builder.register_scalar(Arc::new(SparkArrayConcatUdf))?;
    builder.register_scalar(Arc::new(SparkReverseUdf))?;
    builder.register_scalar(Arc::new(SparkSortArrayUdf))?;
    builder.register_scalar(Arc::new(SparkSliceUdf))?;
    builder.register_scalar(Arc::new(SparkArrayInsertUdf))?;
    builder.register_scalar(Arc::new(SparkArraysZipUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared payload types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysTypeTag {
    Null,
    Boolean,
    Int8,
    Int16,
    Int32,
    Int64,
    Float32,
    Float64,
    Decimal(u8, i8),
    Utf8,
    Binary,
    Date32,
    TimestampMicros,
    Variant,
}

impl PhysTypeTag {
    pub fn to_data_type(self) -> DataType {
        match self {
            Self::Null | Self::Int32 => DataType::Int32,
            Self::Boolean => DataType::Boolean,
            Self::Int8 => DataType::Int8,
            Self::Int16 => DataType::Int16,
            Self::Int64 => DataType::Int64,
            Self::Float32 => DataType::Float32,
            Self::Float64 => DataType::Float64,
            Self::Decimal(p, s) => DataType::Decimal(p, s),
            Self::Utf8 => DataType::Utf8,
            Self::Binary => DataType::Binary,
            Self::Date32 => DataType::Date32,
            Self::TimestampMicros => DataType::TimestampMicros,
            Self::Variant => DataType::Variant,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateMapPayload {
    pub last_win: bool,
    #[serde(default)]
    pub key_is_float32: bool,
}

impl CreateMapPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArrayExtractMode {
    Subscript,
    Get,
    ElementAt,
    TryElementAt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayExtractPayload {
    pub mode: ArrayExtractMode,
    pub ansi: bool,
    pub ret_type: PhysTypeTag,
}

impl ArrayExtractPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapExtractPayload {
    pub ret_type: PhysTypeTag,
}

impl MapExtractPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructExtractPayload {
    pub ordinal: usize,
    pub ret_type: PhysTypeTag,
}

impl StructExtractPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayStructExtractPayload {
    pub ordinal: usize,
}

impl ArrayStructExtractPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionSizePayload {
    pub null_as_minus_one: bool,
}

impl CollectionSizePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Spark structured runtime error helpers
// ---------------------------------------------------------------------------

fn spark_user_error(
    condition: &'static str,
    kind: SparkExceptionKind,
    args: Vec<String>,
) -> UdfValueError {
    let spark = SparkErrorSite::new(condition, kind).error(args);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: spark.condition.into_owned(),
            sqlstate: spark.sql_state.map(std::borrow::Cow::into_owned),
            exception_kind: Some(kind.wire_name().into()),
            parameters: spark.params.into_iter().map(|(k, v)| (k.into_owned(), v)).collect(),
        },
    }
}

pub(super) fn refusal_error(id: &'static str, msg: &str) -> UdfValueError {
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

/// Returns `true` iff `val` fits within `Decimal(precision, _)`.
pub fn is_valid_decimal_precision(val: i128, precision: u8) -> bool {
    if precision == 0 || precision > 38 {
        return false;
    }
    let abs = val.unsigned_abs();
    if precision == 38 {
        abs <= 99_999_999_999_999_999_999_999_999_999_999_999_999u128
    } else {
        abs < 10u128.pow(u32::from(precision))
    }
}

fn integer_scientific(value: f64, power: i32, precision: i32) -> String {
    let unit = 10u64.pow((1u64 << (power - precision - 1).max(0)).ilog10());
    let digits = (((value.abs() as u64 + unit / 2) / unit) * unit).to_string();
    let rest = digits[1..].trim_end_matches('0');
    format!(
        "{}{}.{}E{}",
        if value < 0.0 { "-" } else { "" },
        &digits[..1],
        if rest.is_empty() { "0" } else { rest },
        digits.len() - 1
    )
}

// Spark 4.3 on JDK 17 uses FloatingDecimal. Its integer shortcut and open
// rounding interval can require more digits than a shortest round trip.
pub fn float32_name(v: f32) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() { "-Infinity" } else { "Infinity" }.into();
    }
    if v.is_nan() || v == 0.0 {
        return format!("{v:?}");
    }
    let bits = v.abs().to_bits();
    let power = (bits >> 23) as i32 - 127;
    let plain = (1e-3..1e7).contains(&v.abs());
    if !plain && (23..=62).contains(&power) {
        return integer_scientific(v.into(), power, 24);
    }

    // |v| = significand * 2^binary. Subnormals have no implicit leading 1.
    let significand = (bits & 0x7fffff) | (u32::from(power >= -126) << 23);
    let binary = power.max(-126) - 23;
    let mut exp = if plain {
        0
    } else {
        // Start at the JVM's decimal digit estimate. The starting position
        // matters when the interval straddles a power of ten (e.g. bits 71).
        let leading = significand.ilog2();
        let fraction = f64::from(significand) / f64::from(1u32 << leading);
        let log = (fraction - 1.5) * 0.289529654 + 0.176091259;
        (log + f64::from(binary + leading as i32) * std::f64::consts::LOG10_2).floor() as i32
    };

    // Scale both value and half-ULP by 10^-exp with a common denominator.
    // JDK 17 halves the margin again at powers of two. For binary32 the
    // scaled integers and ten times the denominator all fit in u128.
    let shift = 1 + i32::from(significand.is_power_of_two());
    let scale = binary - shift - exp;
    let mut margin = 5u128.pow((-exp).max(0) as u32) << scale.max(0);
    let den = 5u128.pow(exp.max(0) as u32) << (-scale).max(0);
    let mut num = (u128::from(significand) << shift) * margin;
    if !plain && num + margin <= den {
        num *= 10;
        margin *= 10;
        exp -= 1;
    }

    // Emit at least one fractional digit. Stop at the first acceptable
    // decimal, choosing the nearer neighbor and breaking exact ties to even.
    let mut digits = num / den;
    let mut precision = 0;
    loop {
        precision += 1;
        num = (num % den) * 10;
        margin *= 10;
        digits = digits * 10 + num / den;
        let rest = num % den;
        // FloatingDecimal tests 10 * (rest + margin) in signed long
        // arithmetic when 10 * den fits. Overflow suppresses rounding up.
        let max = i64::MAX as u128 / 10;
        let overflow = den <= max && margin <= max && rest + margin > max;
        let high = den - rest < margin && !overflow;
        if rest < margin || high {
            if high && (rest * 2 > den || (rest * 2 == den && digits % 2 != 0)) {
                digits += 1;
            }
            break;
        }
    }
    let unit = 10u128.pow(precision);
    if !plain && digits == 10 * unit {
        digits /= 10;
        exp += 1;
    }
    let sign = if v.is_sign_negative() { "-" } else { "" };
    let mut text = format!("{sign}{}.{:0width$}", digits / unit, digits % unit, width = precision as usize);
    if !plain {
        text.push('E');
        text.push_str(&exp.to_string());
    }
    text
}

pub fn float_name(value: f64, plain: String, scientific: String) -> String {
    if value.is_infinite() {
        return if value.is_sign_negative() { "-Infinity" } else { "Infinity" }.into();
    }
    if value != 0.0
        && !(1e-3..1e7).contains(&value.abs())
        && let Some((mantissa, exponent)) = scientific.split_once('e')
    {
        // Java 17 prints at least two significant digits and excludes
        // decimal strings exactly halfway to either neighboring double.
        if !mantissa.contains('.') && value.abs() == f64::from_bits(1) {
            return format!("{value:.1E}");
        }
        // FloatingDecimal's exact-integer fast path drops insignificant
        // low decimal digits before formatting the significand.
        let power = ((value.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        if (52..=62).contains(&power) {
            return integer_scientific(value, power, 53);
        }
        if let Ok(n @ 16..=37) = exponent.parse::<u32>()
            && let Ok(m) = mantissa.replace('.', "").parse::<i128>()
            && let Some(shift) = n.checked_sub(mantissa.split_once('.').map_or(0, |(_, d)| d.len() as u32))
            && let Some(decimal) = m.checked_mul(10i128.pow(shift))
        {
            let distance = decimal.abs_diff(value as i128);
            let half_ulp = (value.abs().next_up() - value.abs()) / 2.0;
            if distance > 0 && distance as f64 == half_ulp {
                let short = format!("{value:.15E}");
                let (digits, _) = short.split_once('E').unwrap();
                if digits.trim_end_matches('0').trim_end_matches('.') != mantissa
                    && short.parse::<f64>() == Ok(value)
                {
                    return short;
                }
                return format!("{value:.16E}");
            }
        }
        let suffix = if mantissa.contains('.') { "" } else { ".0" };
        return format!("{mantissa}{suffix}E{exponent}");
    }
    plain
}

fn format_spark_key(v: VariantRef<'_>, key_is_float32: bool) -> String {
    match v {
        VariantRef::JsonNull => "null".into(),
        VariantRef::Boolean(b) => b.to_string(),
        VariantRef::Int(i) => i.to_string(),
        VariantRef::UInt(u) => u.to_string(),
        VariantRef::Float(f) => {
            if key_is_float32 {
                float32_name(f as f32)
            } else if f.is_nan() {
                "NaN".into()
            } else if f == 0.0 {
                "0.0".into()
            } else {
                float_name(f, format!("{f:?}"), format!("{f:e}"))
            }
        }
        VariantRef::Decimal(val, scale) => {
            // Exact Java BigDecimal.toString() formatting.
            let sign = if val < 0 { "-" } else { "" };
            let unscaled = val.unsigned_abs().to_string();
            let adjusted = (unscaled.len() as i64 - 1) - i64::from(scale);
            if scale == 0 {
                format!("{sign}{unscaled}")
            } else if scale > 0 && adjusted >= -6 {
                let s = scale as usize;
                let digits = format!("{unscaled:0>width$}", width = s + 1);
                let (i, f) = digits.split_at(digits.len() - s);
                format!("{sign}{i}.{f}")
            } else {
                let exp = if adjusted >= 0 {
                    format!("+{adjusted}")
                } else {
                    adjusted.to_string()
                };
                if unscaled.len() == 1 {
                    format!("{sign}{unscaled}E{exp}")
                } else {
                    let (first, rest) = unscaled.split_at(1);
                    format!("{sign}{first}.{rest}E{exp}")
                }
            }
        }
        VariantRef::Date32(d) => d.to_string(),
        VariantRef::TimestampMicros(us) => us.to_string(),
        VariantRef::String(s) => s.to_owned(),
        _ => v.to_json_string(),
    }
}

// ---------------------------------------------------------------------------
// Conversion helpers between VariantRef and GooseDB Vector
// ---------------------------------------------------------------------------

fn variant_refs_to_vector(
    values: &[Option<VariantRef<'_>>],
    tag: PhysTypeTag,
) -> Result<Vector, UdfError> {
    let n = values.len();
    let contract = |msg: String| UdfError::Fatal(UdfFatalError::ContractViolation(msg));
    match tag {
        PhysTypeTag::Null => {
            for v in values {
                if !matches!(v, None | Some(VariantRef::JsonNull)) {
                    return Err(contract("expected JsonNull for Null/Void result".into()));
                }
            }
            let mut out = MutableBuffer::<i32>::with_capacity(n);
            for _ in 0..n {
                out.push(0);
            }
            let nulls = MutableBitmap::new_all_unset(n);
            Ok(Vector::Flat(FlatVector::Int32 {
                values: out.freeze(),
                nulls: Some(nulls.freeze()),
            }))
        }
        PhysTypeTag::Boolean => {
            let mut out = MutableBitmap::new_all_unset(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Boolean(b)) => {
                        if *b {
                            out.set(i);
                        }
                    }
                    Some(_) => return Err(contract("expected VariantRef::Boolean".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Boolean {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Int8 => {
            let mut out = MutableBuffer::<i8>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Int(x)) => {
                        let x = i8::try_from(*x)
                            .map_err(|_| contract(format!("Int8 overflow in Variant: {x}")))?;
                        out.push(x);
                    }
                    Some(_) => return Err(contract("expected VariantRef::Int for Int8".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Int8 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Int16 => {
            let mut out = MutableBuffer::<i16>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Int(x)) => {
                        let x = i16::try_from(*x)
                            .map_err(|_| contract(format!("Int16 overflow in Variant: {x}")))?;
                        out.push(x);
                    }
                    Some(_) => return Err(contract("expected VariantRef::Int for Int16".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Int16 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Int32 => {
            let mut out = MutableBuffer::<i32>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Int(x)) => {
                        let x = i32::try_from(*x)
                            .map_err(|_| contract(format!("Int32 overflow in Variant: {x}")))?;
                        out.push(x);
                    }
                    Some(_) => return Err(contract("expected VariantRef::Int for Int32".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Int32 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Int64 => {
            let mut out = MutableBuffer::<i64>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Int(x)) => out.push(*x),
                    Some(_) => return Err(contract("expected VariantRef::Int for Int64".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Int64 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Float32 => {
            let mut out = MutableBuffer::<f32>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0.0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Float(x)) => {
                        let f = *x as f32;
                        if x.is_finite() && f64::from(f) != *x {
                            return Err(contract(format!("Float32 lossy/overflow conversion: {x}")));
                        }
                        out.push(f);
                    }
                    Some(_) => return Err(contract("expected VariantRef::Float for Float32".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Float32 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Float64 => {
            let mut out = MutableBuffer::<f64>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0.0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Float(x)) => out.push(*x),
                    Some(_) => return Err(contract("expected VariantRef::Float for Float64".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Float64 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Decimal(precision, scale) => {
            let mut out = MutableBuffer::<i128>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Decimal(x, s)) => {
                        if *s != scale {
                            return Err(contract(format!(
                                "Decimal scale mismatch: got {s}, expected {scale}"
                            )));
                        }
                        if !is_valid_decimal_precision(*x, precision) {
                            return Err(contract(format!(
                                "Decimal value {x} exceeds precision {precision}"
                            )));
                        }
                        out.push(*x);
                    }
                    Some(_) => return Err(contract("expected VariantRef::Decimal".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Decimal128 {
                values: out.freeze(),
                precision,
                scale,
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Utf8 => {
            let mut out = StringViewBuilder::with_capacity(n);
            for v in values {
                match v {
                    None | Some(VariantRef::JsonNull) => out.append_null(),
                    Some(VariantRef::String(s)) => out.append_str(s),
                    Some(_) => return Err(contract("expected VariantRef::String".into())),
                }
            }
            Ok(Vector::Flat(out.finish()))
        }
        PhysTypeTag::Binary => {
            let mut out = BinaryViewBuilder::with_capacity(n);
            for v in values {
                match v {
                    None | Some(VariantRef::JsonNull) => out.append_null(),
                    Some(VariantRef::Binary(b)) => out
                        .try_append(b)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
                    Some(_) => return Err(contract("expected VariantRef::Binary".into())),
                }
            }
            Ok(Vector::Flat(out.finish()))
        }
        PhysTypeTag::Date32 => {
            let mut out = MutableBuffer::<i32>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::Date32(d)) => out.push(*d),
                    Some(_) => return Err(contract("expected VariantRef::Date32".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::Date32 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::TimestampMicros => {
            let mut out = MutableBuffer::<i64>::with_capacity(n);
            let mut nulls: Option<MutableBitmap> = None;
            for (i, v) in values.iter().enumerate() {
                match v {
                    None | Some(VariantRef::JsonNull) => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    Some(VariantRef::TimestampMicros(us)) => out.push(*us),
                    Some(_) => return Err(contract("expected VariantRef::TimestampMicros".into())),
                }
            }
            Ok(Vector::Flat(FlatVector::TimestampMicros {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }))
        }
        PhysTypeTag::Variant => {
            let mut out = VariantVectorBuilder::try_with_capacity(n)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            for v in values {
                match v {
                    None | Some(VariantRef::JsonNull) => out.append_null(),
                    Some(vref) => out
                        .try_append_variant(*vref)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
                }
            }
            Ok(Vector::Flat(
                out.try_finish()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
            ))
        }
    }
}

/// Appends row `row` of `vec` into `builder` (returning `false` if the row is SQL NULL).
fn encode_lookup_key(vec: &Vector, row: usize, builder: &mut VariantBuilder) -> Result<bool, UdfError> {
    builder.clear();
    if vec.is_null(row) {
        return Ok(false);
    }
    let Vector::Flat(flat) = vec else {
        return Err(UdfFatalError::ContractViolation("expected flat key vector".into()).into());
    };
    let is_null = |nulls: &Option<goose_vector::Bitmap>| {
        nulls.as_ref().is_some_and(|bm| !bm.is_set(row))
    };
    match flat {
        FlatVector::Boolean { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_bool(values.is_set(row));
        }
        FlatVector::Int8 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_i64(i64::from(values[row]));
        }
        FlatVector::Int16 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_i64(i64::from(values[row]));
        }
        FlatVector::Int32 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_i64(i64::from(values[row]));
        }
        FlatVector::Int64 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_i64(values[row]);
        }
        FlatVector::Float32 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_f32(values[row]);
        }
        FlatVector::Float64 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_f64(values[row]);
        }
        FlatVector::Decimal128 { values, scale, nulls, .. } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_decimal128(values[row], *scale);
        }
        FlatVector::Date32 { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_date32(values[row]);
        }
        FlatVector::TimestampMicros { values, nulls } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder.add_timestamp_micros(values[row]);
        }
        FlatVector::Utf8 { views, buffers, nulls, .. } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder
                .add_string(views[row].as_str(buffers))
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        FlatVector::Binary { views, buffers, nulls, .. } => {
            if is_null(nulls) {
                return Ok(false);
            }
            builder
                .add_binary(views[row].0.as_bytes(buffers))
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        FlatVector::Variant { .. } => {
            let Some(vref) = flat.variant_at(row) else {
                return Ok(false);
            };
            builder
                .add_value(vref)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        other => {
            return Err(UdfFatalError::ContractViolation(format!(
                "unsupported map lookup key vector type {}",
                other.data_type()
            ))
            .into());
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// 1. spark.guard_signed_zero@1
// ---------------------------------------------------------------------------

struct SparkGuardSignedZeroUdf;

impl ScalarUdf for SparkGuardSignedZeroUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "guard_signed_zero", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1
            || !matches!(req.argument_types[0], DataType::Float32 | DataType::Float64)
        {
            return Err(UdfValueError::InvalidArgument(
                "guard_signed_zero expects 1 Float32 or Float64 arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let ty = arg_types
            .first()
            .cloned()
            .filter(|t| matches!(t, DataType::Float32 | DataType::Float64))
            .ok_or_else(|| {
                UdfError::Fatal(UdfFatalError::InvalidPayload(
                    "guard_signed_zero requires Float32 or Float64".into(),
                ))
            })?;
        let facts = UdfFacts {
            return_type: ty.clone(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkGuardSignedZeroBound { ty })))
    }
}

struct SparkGuardSignedZeroBound {
    ty: DataType,
}

impl BoundUdf for SparkGuardSignedZeroBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkGuardSignedZeroState { ty: self.ty.clone() }))
    }
}

struct SparkGuardSignedZeroState {
    ty: DataType,
}

impl UdfState for SparkGuardSignedZeroState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        match (&self.ty, &batch.args()[0]) {
            (DataType::Float32, Vector::Flat(FlatVector::Float32 { values, nulls })) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        continue;
                    }
                    let v = values[i];
                    if v == 0.0 && v.is_sign_negative() {
                        return Err(refusal_error("U-signed-zero", "signed zero in nested value").into());
                    }
                }
                Ok(batch.args()[0].clone())
            }
            (DataType::Float64, Vector::Flat(FlatVector::Float64 { values, nulls })) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        continue;
                    }
                    let v = values[i];
                    if v == 0.0 && v.is_sign_negative() {
                        return Err(refusal_error("U-signed-zero", "signed zero in nested value").into());
                    }
                }
                Ok(batch.args()[0].clone())
            }
            (_, other) => Err(UdfFatalError::ContractViolation(format!(
                "guard_signed_zero expected flat {}, got {}",
                self.ty,
                other.data_type()
            ))
            .into()),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. spark.create_map@1
// ---------------------------------------------------------------------------

struct SparkCreateMapUdf;

impl ScalarUdf for SparkCreateMapUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "create_map", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(
                UdfValueError::InvalidArgument("create_map expects 2 Variant args".into()).into(),
            );
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant, DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = CreateMapPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkCreateMapBound {
                last_win: cfg.last_win,
                key_is_float32: cfg.key_is_float32,
            }),
        ))
    }
}

struct SparkCreateMapBound {
    last_win: bool,
    key_is_float32: bool,
}

impl BoundUdf for SparkCreateMapBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCreateMapState {
            last_win: self.last_win,
            key_is_float32: self.key_is_float32,
        }))
    }
}

struct SparkCreateMapState {
    last_win: bool,
    key_is_float32: bool,
}

impl UdfState for SparkCreateMapState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let keys_vec = &batch.args()[0];
        let vals_vec = &batch.args()[1];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut builder = VariantBuilder::new();
        for row in 0..n {
            let (Some(k_var), Some(v_var)) = (keys_vec.variant_at(row), vals_vec.variant_at(row)) else {
                out.append_null();
                continue;
            };
            let (VariantRef::Array(keys), VariantRef::Array(vals)) = (k_var, v_var) else {
                return Err(UdfFatalError::ContractViolation(
                    "create_map expected Variant::Array inputs".into(),
                )
                .into());
            };
            if keys.len() != vals.len() {
                return Err(UdfFatalError::ContractViolation(
                    "create_map key/value array length mismatch".into(),
                )
                .into());
            }
            let len = keys.len();
            let mut entries: Vec<(VariantRef<'_>, VariantRef<'_>)> = Vec::with_capacity(len);
            let mut seen: HashMap<VariantRef<'_>, usize> = HashMap::with_capacity(len);
            for i in 0..len {
                let k = keys.get_checked(i).map_err(|e| {
                    UdfFatalError::ContractViolation(format!("corrupt map key at {i}: {e}"))
                })?;
                let v = vals.get_checked(i).map_err(|e| {
                    UdfFatalError::ContractViolation(format!("corrupt map value at {i}: {e}"))
                })?;
                if matches!(k, VariantRef::JsonNull) {
                    return Err(spark_user_error(
                        "NULL_MAP_KEY",
                        SparkExceptionKind::Runtime,
                        vec![],
                    )
                    .into());
                }
                if let Some(&existing_idx) = seen.get(&k) {
                    if self.last_win {
                        entries[existing_idx].1 = v;
                    } else {
                        return Err(spark_user_error(
                            "DUPLICATED_MAP_KEY",
                            SparkExceptionKind::Runtime,
                            vec![
                                format_spark_key(k, self.key_is_float32),
                                "\"spark.sql.mapKeyDedupPolicy\"".into(),
                            ],
                        )
                        .into());
                    }
                } else {
                    seen.insert(k, entries.len());
                    entries.push((k, v));
                }
            }
            builder.clear();
            builder.begin_array();
            for (k, v) in entries {
                builder.begin_array();
                builder
                    .add_value(k)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                builder
                    .add_value(v)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.array_extract@1
// ---------------------------------------------------------------------------

struct SparkArrayExtractUdf;

impl ScalarUdf for SparkArrayExtractUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "array_extract", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2
            || req.argument_types[0] != DataType::Variant
            || !matches!(req.argument_types[1], DataType::Int32 | DataType::Int64)
        {
            return Err(UdfValueError::InvalidArgument(
                "array_extract expects (Variant, Int32|Int64)".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = ArrayExtractPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let fallible = match cfg.mode {
            ArrayExtractMode::Get => false,
            ArrayExtractMode::Subscript => cfg.ansi,
            ArrayExtractMode::ElementAt | ArrayExtractMode::TryElementAt => true,
        };
        let facts = UdfFacts {
            return_type: cfg.ret_type.to_data_type(),
            volatility: Volatility::Immutable,
            fallibility: if fallible { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkArrayExtractBound { cfg })))
    }
}

struct SparkArrayExtractBound {
    cfg: ArrayExtractPayload,
}

impl BoundUdf for SparkArrayExtractBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArrayExtractState { cfg: self.cfg }))
    }
}

struct SparkArrayExtractState {
    cfg: ArrayExtractPayload,
}

impl UdfState for SparkArrayExtractState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arr_vec = &batch.args()[0];
        let idx_vec = &batch.args()[1];
        let mut results: Vec<Option<VariantRef<'_>>> = Vec::with_capacity(n);
        for row in 0..n {
            let Some(vref) = arr_vec.variant_at(row) else {
                results.push(None);
                continue;
            };
            let idx_i32: i32 = match idx_vec {
                Vector::Flat(FlatVector::Int32 { values, nulls }) => {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(row)) {
                        results.push(None);
                        continue;
                    }
                    values[row]
                }
                Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(row)) {
                        results.push(None);
                        continue;
                    }
                    // Spark GetArrayItem / Get cast Long index via `ordinal.toInt` (truncating low 32 bits).
                    values[row] as i32
                }
                other => {
                    return Err(UdfFatalError::ContractViolation(format!(
                        "array_extract expected Int32/Int64 index, got {}",
                        other.data_type()
                    ))
                    .into());
                }
            };
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "array_extract expected Variant::Array".into(),
                )
                .into());
            };
            let len = arr.len() as i64;
            match self.cfg.mode {
                ArrayExtractMode::Subscript => {
                    let i = i64::from(idx_i32);
                    if i < 0 || i >= len {
                        if self.cfg.ansi {
                            return Err(spark_user_error(
                                "INVALID_ARRAY_INDEX",
                                SparkExceptionKind::ArrayIndexOutOfBounds,
                                vec![idx_i32.to_string(), len.to_string()],
                            )
                            .into());
                        }
                        results.push(None);
                    } else {
                        let elem = arr.get_checked(i as usize).map_err(|e| {
                            UdfFatalError::ContractViolation(format!(
                                "corrupt array element at {i}: {e}"
                            ))
                        })?;
                        results.push(Some(elem));
                    }
                }
                ArrayExtractMode::Get => {
                    let i = i64::from(idx_i32);
                    if i < 0 || i >= len {
                        results.push(None);
                    } else {
                        let elem = arr.get_checked(i as usize).map_err(|e| {
                            UdfFatalError::ContractViolation(format!(
                                "corrupt array element at {i}: {e}"
                            ))
                        })?;
                        results.push(Some(elem));
                    }
                }
                ArrayExtractMode::ElementAt | ArrayExtractMode::TryElementAt => {
                    if idx_i32 == 0 {
                        return Err(spark_user_error(
                            "INVALID_INDEX_OF_ZERO",
                            SparkExceptionKind::Runtime,
                            vec![],
                        )
                        .into());
                    }
                    let i = i64::from(idx_i32);
                    let abs_i = i.abs();
                    if abs_i > len {
                        if self.cfg.mode == ArrayExtractMode::ElementAt && self.cfg.ansi {
                            return Err(spark_user_error(
                                "INVALID_ARRAY_INDEX_IN_ELEMENT_AT",
                                SparkExceptionKind::ArrayIndexOutOfBounds,
                                vec![idx_i32.to_string(), len.to_string()],
                            )
                            .into());
                        }
                        results.push(None);
                    } else {
                        let pos = if i > 0 { (i - 1) as usize } else { (len + i) as usize };
                        let elem = arr.get_checked(pos).map_err(|e| {
                            UdfFatalError::ContractViolation(format!(
                                "corrupt array element at {pos}: {e}"
                            ))
                        })?;
                        results.push(Some(elem));
                    }
                }
            }
        }
        variant_refs_to_vector(&results, self.cfg.ret_type)
    }
}

// ---------------------------------------------------------------------------
// 4. spark.map_extract@1
// ---------------------------------------------------------------------------

struct SparkMapExtractUdf;

impl ScalarUdf for SparkMapExtractUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "map_extract", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "map_extract expects (Variant, key)".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = MapExtractPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: cfg.ret_type.to_data_type(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkMapExtractBound { ret_type: cfg.ret_type })))
    }
}

struct SparkMapExtractBound {
    ret_type: PhysTypeTag,
}

impl BoundUdf for SparkMapExtractBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMapExtractState { ret_type: self.ret_type }))
    }
}

struct SparkMapExtractState {
    ret_type: PhysTypeTag,
}

impl UdfState for SparkMapExtractState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let map_vec = &batch.args()[0];
        let key_vec = &batch.args()[1];
        let mut key_builder = VariantBuilder::new();
        let mut results: Vec<Option<VariantRef<'_>>> = Vec::with_capacity(n);
        for row in 0..n {
            let Some(mref) = map_vec.variant_at(row) else {
                results.push(None);
                continue;
            };
            let VariantRef::Array(entries) = mref else {
                return Err(UdfFatalError::ContractViolation(
                    "map_extract expected Variant::Array of [k, v] pairs".into(),
                )
                .into());
            };
            if !encode_lookup_key(key_vec, row, &mut key_builder)? {
                results.push(None);
                continue;
            }
            let key_bytes = key_builder
                .finish_into_vec()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            let lookup = VariantRef::from_trusted_bytes(&key_bytes);
            let mut found = None;
            for idx in 0..entries.len() {
                let entry = entries.get_checked(idx).map_err(|e| {
                    UdfFatalError::ContractViolation(format!("corrupt map entry at {idx}: {e}"))
                })?;
                let VariantRef::Array(pair) = entry else {
                    return Err(UdfFatalError::ContractViolation(
                        "map_extract entry must be [k, v] pair".into(),
                    )
                    .into());
                };
                if pair.len() != 2 {
                    return Err(UdfFatalError::ContractViolation(
                        "map_extract entry pair must have length 2".into(),
                    )
                    .into());
                }
                let k = pair.get_checked(0).map_err(|e| {
                    UdfFatalError::ContractViolation(format!("corrupt map key at {idx}: {e}"))
                })?;
                if k == lookup {
                    let v = pair.get_checked(1).map_err(|e| {
                        UdfFatalError::ContractViolation(format!("corrupt map value at {idx}: {e}"))
                    })?;
                    found = Some(v);
                    break;
                }
            }
            results.push(found);
        }
        variant_refs_to_vector(&results, self.ret_type)
    }
}

// ---------------------------------------------------------------------------
// 5. spark.struct_extract@1
// ---------------------------------------------------------------------------

struct SparkStructExtractUdf;

impl ScalarUdf for SparkStructExtractUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "struct_extract", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "struct_extract expects 1 Variant arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = StructExtractPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: cfg.ret_type.to_data_type(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkStructExtractBound { cfg })))
    }
}

struct SparkStructExtractBound {
    cfg: StructExtractPayload,
}

impl BoundUdf for SparkStructExtractBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkStructExtractState { cfg: self.cfg }))
    }
}

struct SparkStructExtractState {
    cfg: StructExtractPayload,
}

impl UdfState for SparkStructExtractState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        let mut results: Vec<Option<VariantRef<'_>>> = Vec::with_capacity(n);
        for row in 0..n {
            let Some(vref) = vec.variant_at(row) else {
                results.push(None);
                continue;
            };
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "struct_extract expected positional Variant::Array".into(),
                )
                .into());
            };
            let val = arr.get_checked(self.cfg.ordinal).map_err(|e| {
                UdfFatalError::ContractViolation(format!(
                    "struct_extract ordinal {} failed (len {}): {e}",
                    self.cfg.ordinal,
                    arr.len()
                ))
            })?;
            results.push(Some(val));
        }
        variant_refs_to_vector(&results, self.cfg.ret_type)
    }
}

// ---------------------------------------------------------------------------
// 6. spark.array_struct_extract@1
// ---------------------------------------------------------------------------

struct SparkArrayStructExtractUdf;

impl ScalarUdf for SparkArrayStructExtractUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "array_struct_extract", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "array_struct_extract expects 1 Variant arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = ArrayStructExtractPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkArrayStructExtractBound { ordinal: cfg.ordinal })))
    }
}

struct SparkArrayStructExtractBound {
    ordinal: usize,
}

impl BoundUdf for SparkArrayStructExtractBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArrayStructExtractState { ordinal: self.ordinal }))
    }
}

struct SparkArrayStructExtractState {
    ordinal: usize,
}

impl UdfState for SparkArrayStructExtractState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut builder = VariantBuilder::new();
        for row in 0..n {
            let Some(vref) = vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "array_struct_extract expected Variant::Array".into(),
                )
                .into());
            };
            builder.clear();
            builder.begin_array();
            for idx in 0..arr.len() {
                let elem = arr.get_checked(idx).map_err(|e| {
                    UdfFatalError::ContractViolation(format!(
                        "corrupt array_struct_extract element at {idx}: {e}"
                    ))
                })?;
                match elem {
                    VariantRef::JsonNull => builder.add_json_null(),
                    VariantRef::Array(s) => {
                        let fval = s.get_checked(self.ordinal).map_err(|e| {
                            UdfFatalError::ContractViolation(format!(
                                "array_struct_extract ordinal {} failed (len {}): {e}",
                                self.ordinal,
                                s.len()
                            ))
                        })?;
                        builder
                            .add_value(fval)
                            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                    }
                    _ => {
                        return Err(UdfFatalError::ContractViolation(
                            "array_struct_extract expected positional struct Variant::Array".into(),
                        )
                        .into());
                    }
                }
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 7. spark.collection_size@1
// ---------------------------------------------------------------------------

struct SparkCollectionSizeUdf;

impl ScalarUdf for SparkCollectionSizeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "collection_size", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1
            || !matches!(req.argument_types[0], DataType::Variant | DataType::Int32)
        {
            return Err(UdfValueError::InvalidArgument(
                "collection_size expects 1 Variant or Null/Int32 arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = CollectionSizePayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Int32,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: !cfg.null_as_minus_one,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((
            facts,
            Arc::new(SparkCollectionSizeBound { null_as_minus_one: cfg.null_as_minus_one }),
        ))
    }
}

struct SparkCollectionSizeBound {
    null_as_minus_one: bool,
}

impl BoundUdf for SparkCollectionSizeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCollectionSizeState { null_as_minus_one: self.null_as_minus_one }))
    }
}

struct SparkCollectionSizeState {
    null_as_minus_one: bool,
}

impl UdfState for SparkCollectionSizeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        if vec.data_type() != DataType::Variant {
            // Untyped VOID/NULL input (e.g. `array_size(raise_error('boom'))`).
            // Any non-null row is a contract violation.
            for row in 0..n {
                if !vec.is_null(row) {
                    return Err(UdfFatalError::ContractViolation(format!(
                        "collection_size expected NULL for non-Variant type {}",
                        vec.data_type()
                    ))
                    .into());
                }
                if self.null_as_minus_one {
                    out.push(-1);
                } else {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
                }
            }
            return Ok(Vector::Flat(FlatVector::Int32 {
                values: out.freeze(),
                nulls: nulls.map(MutableBitmap::freeze),
            }));
        }
        for row in 0..n {
            match vec.variant_at(row) {
                None => {
                    if self.null_as_minus_one {
                        out.push(-1);
                    } else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
                    }
                }
                Some(VariantRef::Array(arr)) => {
                    let len = i32::try_from(arr.len()).map_err(|_| {
                        UdfFatalError::ResourceExhausted("collection size exceeds i32::MAX".into())
                    })?;
                    out.push(len);
                }
                Some(_) => {
                    return Err(UdfFatalError::ContractViolation(
                        "collection_size expected Variant::Array".into(),
                    )
                    .into());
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
// Shared Batch 1B payload definitions & helpers
// ---------------------------------------------------------------------------

const MAX_SPARK_ARRAY_LEN: i64 = 2_147_483_632; // ByteArrayMethods.MAX_ROUNDED_ARRAY_LENGTH
const MAX_LOCAL_ARRAY_LEN: usize = 16_777_216;

fn collection_size_limit_error(func: &str, count: i64) -> UdfValueError {
    spark_user_error(
        "COLLECTION_SIZE_LIMIT_EXCEEDED.FUNCTION",
        SparkExceptionKind::Runtime,
        vec![
            count.to_string(),
            MAX_SPARK_ARRAY_LEN.to_string(),
            format!("`{func}`"),
        ],
    )
}

fn append_vector_value_to_builder(
    vec: &Vector,
    row: usize,
    builder: &mut VariantBuilder,
) -> Result<(), UdfError> {
    if vec.is_null(row) {
        builder.add_json_null();
        return Ok(());
    }
    let Vector::Flat(flat) = vec else {
        return Err(UdfFatalError::ContractViolation("expected flat value vector".into()).into());
    };
    match flat {
        FlatVector::Boolean { values, .. } => builder.add_bool(values.is_set(row)),
        FlatVector::Int8 { values, .. } => builder.add_i64(i64::from(values[row])),
        FlatVector::Int16 { values, .. } => builder.add_i64(i64::from(values[row])),
        FlatVector::Int32 { values, .. } => builder.add_i64(i64::from(values[row])),
        FlatVector::Int64 { values, .. } => builder.add_i64(values[row]),
        FlatVector::Float32 { values, .. } => {
            let f = values[row];
            if f == 0.0 && f.is_sign_negative() {
                return Err(refusal_error("U-signed-zero", "negative zero in nested Variant value").into());
            }
            builder.add_f32(f);
        }
        FlatVector::Float64 { values, .. } => {
            let f = values[row];
            if f == 0.0 && f.is_sign_negative() {
                return Err(refusal_error("U-signed-zero", "negative zero in nested Variant value").into());
            }
            builder.add_f64(f);
        }
        FlatVector::Decimal128 { values, scale, .. } => builder.add_decimal128(values[row], *scale),
        FlatVector::Date32 { values, .. } => builder.add_date32(values[row]),
        FlatVector::TimestampMicros { values, .. } => builder.add_timestamp_micros(values[row]),
        FlatVector::Utf8 { views, buffers, .. } => builder
            .add_string(views[row].as_str(buffers))
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        FlatVector::Binary { views, buffers, .. } => builder
            .add_binary(views[row].0.as_bytes(buffers))
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        FlatVector::Variant { .. } => {
            let Some(vref) = flat.variant_at(row) else {
                builder.add_json_null();
                return Ok(());
            };
            builder
                .add_value(vref)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        other => {
            return Err(UdfFatalError::ContractViolation(format!(
                "unsupported vector type {} for Variant element insertion",
                other.data_type()
            ))
            .into());
        }
    }
    Ok(())
}

fn read_i32_at(vec: &Vector, row: usize) -> Result<Option<i32>, UdfError> {
    if vec.is_null(row) {
        return Ok(None);
    }
    let Vector::Flat(flat) = vec else {
        return Err(UdfFatalError::ContractViolation("expected flat int32 vector".into()).into());
    };
    match flat {
        FlatVector::Int32 { values, .. } => Ok(Some(values[row])),
        FlatVector::Int16 { values, .. } => Ok(Some(i32::from(values[row]))),
        FlatVector::Int8 { values, .. } => Ok(Some(i32::from(values[row]))),
        other => Err(UdfFatalError::ContractViolation(format!(
            "expected Int32 vector, got {}",
            other.data_type()
        ))
        .into()),
    }
}

// ---------------------------------------------------------------------------
// 8. spark.map_sort@1 (recursive MapSort for GROUP BY & DISTINCT aggs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MapSortNode {
    Pass,
    Array(Box<MapSortNode>),
    Struct(Vec<MapSortNode>),
    Map { value: Box<MapSortNode> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapSortPayload {
    pub tree: MapSortNode,
}

impl MapSortPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

const MAX_COMPLEX_TREE_DEPTH: usize = 64;

fn validate_map_sort_node(node: &MapSortNode, depth: usize) -> Result<(), String> {
    if depth > MAX_COMPLEX_TREE_DEPTH {
        return Err(format!("map_sort tree depth exceeds {MAX_COMPLEX_TREE_DEPTH}"));
    }
    match node {
        MapSortNode::Pass => Ok(()),
        MapSortNode::Array(e) => validate_map_sort_node(e, depth + 1),
        MapSortNode::Struct(fs) => {
            for f in fs {
                validate_map_sort_node(f, depth + 1)?;
            }
            Ok(())
        }
        MapSortNode::Map { value } => validate_map_sort_node(value, depth + 1),
    }
}

// A truncating or rounding node inside a map key could merge two keys into one (DECIMAL
// 9007199254740992 and 9007199254740993 are the same DOUBLE), so a payload that carries one
// there is refused, however deep the key nests.
fn validate_complex_widen_node(
    node: &ComplexWidenNode,
    depth: usize,
    in_map_key: bool,
) -> Result<(), String> {
    if depth > MAX_COMPLEX_TREE_DEPTH {
        return Err(format!("complex_widen tree depth exceeds {MAX_COMPLEX_TREE_DEPTH}"));
    }
    if in_map_key
        && matches!(
            node,
            ComplexWidenNode::TimeTruncate(_)
                | ComplexWidenNode::YmTruncateToYear
                | ComplexWidenNode::DtTruncate(_)
                | ComplexWidenNode::DecimalToFloat64
        )
    {
        return Err("complex_widen lossy conversion inside a map key".into());
    }
    match node {
        ComplexWidenNode::Pass
        | ComplexWidenNode::IntToFloat32
        | ComplexWidenNode::IntToFloat64
        | ComplexWidenNode::DecimalToFloat64
        | ComplexWidenNode::YmTruncateToYear => Ok(()),
        ComplexWidenNode::DtTruncate(end) => {
            if *end > 2 {
                return Err(format!("invalid DtTruncate end field {end}"));
            }
            Ok(())
        }
        ComplexWidenNode::TimeTruncate(p) => {
            if *p > 9 {
                return Err(format!("invalid TimeTruncate precision {p}"));
            }
            Ok(())
        }
        ComplexWidenNode::IntToDecimal(s) => {
            if !(0..=38).contains(s) {
                return Err(format!("invalid IntToDecimal scale {s}"));
            }
            Ok(())
        }
        ComplexWidenNode::DecimalToDecimal { from_scale, to_scale } => {
            if !(0..=38).contains(from_scale) || !(0..=38).contains(to_scale) || to_scale < from_scale
            {
                return Err(format!(
                    "invalid DecimalToDecimal scale transition {from_scale} -> {to_scale}"
                ));
            }
            Ok(())
        }
        ComplexWidenNode::Array(e) => validate_complex_widen_node(e, depth + 1, in_map_key),
        ComplexWidenNode::Struct(fs) => {
            for f in fs {
                validate_complex_widen_node(f, depth + 1, in_map_key)?;
            }
            Ok(())
        }
        ComplexWidenNode::Map { key, value } => {
            validate_complex_widen_node(key, depth + 1, true)?;
            validate_complex_widen_node(value, depth + 1, in_map_key)
        }
    }
}

fn estimate_item_bytes(vec: &Vector, row: usize) -> usize {
    if vec.is_null(row) {
        return 2;
    }
    match vec {
        Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) => {
            views[row].as_str(buffers).len().saturating_add(8)
        }
        Vector::Flat(FlatVector::Binary { views, buffers, .. }) => {
            views[row].0.as_bytes(buffers).len().saturating_add(8)
        }
        Vector::Flat(FlatVector::Variant { .. }) => vec
            .variant_at(row)
            .map_or(2, |v| v.encoded_size_upper_bound()),
        _ => 24,
    }
}

fn map_sort_variant(
    vref: VariantRef<'_>,
    node: &MapSortNode,
    builder: &mut VariantBuilder,
) -> Result<(), UdfError> {
    if matches!(vref, VariantRef::JsonNull) {
        builder.add_json_null();
        return Ok(());
    }
    match node {
        MapSortNode::Pass => {
            builder
                .add_value(vref)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
        MapSortNode::Array(elem_node) => {
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "map_sort expected Variant::Array for ARRAY".into(),
                )
                .into());
            };
            builder.begin_array();
            for elem in arr.iter() {
                map_sort_variant(elem, elem_node, builder)?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
        MapSortNode::Struct(field_nodes) => {
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "map_sort expected Variant::Array for STRUCT".into(),
                )
                .into());
            };
            if arr.len() != field_nodes.len() {
                return Err(UdfFatalError::ContractViolation(format!(
                    "map_sort struct arity mismatch: {} vs {}",
                    arr.len(),
                    field_nodes.len()
                ))
                .into());
            }
            builder.begin_array();
            for (elem, fnode) in arr.iter().zip(field_nodes) {
                map_sort_variant(elem, fnode, builder)?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
        MapSortNode::Map { value: val_node } => {
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "map_sort expected Variant::Array for MAP".into(),
                )
                .into());
            };
            let mut entries: Vec<(VariantRef<'_>, VariantRef<'_>)> = Vec::with_capacity(arr.len());
            for entry in arr.iter() {
                let VariantRef::Array(pair) = entry else {
                    return Err(UdfFatalError::ContractViolation(
                        "map_sort expected [k, v] pair inside MAP".into(),
                    )
                    .into());
                };
                if pair.len() != 2 {
                    return Err(UdfFatalError::ContractViolation(
                        "map_sort expected 2-element [k, v] pair inside MAP".into(),
                    )
                    .into());
                }
                entries.push((pair.get(0).unwrap(), pair.get(1).unwrap()));
            }
            entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            builder.begin_array();
            for (k, v) in entries {
                builder.begin_array();
                builder
                    .add_value(k)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                map_sort_variant(v, val_node, builder)?;
                builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
    }
}

struct SparkMapSortUdf;

impl ScalarUdf for SparkMapSortUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "map_sort", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument("map_sort expects 1 Variant arg".into()).into());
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
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "map_sort expects 1 Variant arg".into(),
            )));
        }
        let cfg = MapSortPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        validate_map_sort_node(&cfg.tree, 0)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkMapSortBound { tree: cfg.tree })))
    }
}

struct SparkMapSortBound {
    tree: MapSortNode,
}

impl BoundUdf for SparkMapSortBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMapSortState {
            tree: self.tree.clone(),
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkMapSortState {
    tree: MapSortNode,
    builder: VariantBuilder,
}

impl UdfState for SparkMapSortState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for row in 0..n {
            let Some(vref) = vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let est_bytes = vref.encoded_size_upper_bound();
            let est_entries = match vref {
                VariantRef::Array(a) => a.len().saturating_add(1),
                _ => 1,
            };
            // Account for output VariantBuilder + sort scratch vector entries.
            let scratch_bytes = est_entries.saturating_mul(std::mem::size_of::<(VariantRef<'_>, VariantRef<'_>)>());
            out.try_reserve_row(est_bytes.saturating_add(scratch_bytes), est_entries)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            map_sort_variant(vref, &self.tree, &mut self.builder)?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 9. spark.complex_widen@1 (recursive safe numeric widening inside Variant)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ComplexWidenNode {
    Pass,
    IntToFloat32,
    IntToFloat64,
    IntToDecimal(i8),
    DecimalToDecimal { from_scale: i8, to_scale: i8 },
    DecimalToFloat64,
    /// `TIME(p1) -> TIME(p)` with `p < 9`: Spark's cast truncates to `p` fractional digits.
    TimeTruncate(u8),
    /// Year-month interval to a qualifier ending in `YEAR`: truncates to whole years.
    YmTruncateToYear,
    /// Day-time interval to a qualifier ending in this field (`0` day, `1` hour, `2` minute):
    /// truncates to it.
    DtTruncate(u8),
    Array(Box<ComplexWidenNode>),
    Struct(Vec<ComplexWidenNode>),
    Map {
        key: Box<ComplexWidenNode>,
        value: Box<ComplexWidenNode>,
    },
}

impl ComplexWidenNode {
    /// Rewrites one value the way the kernel rewrites each row, after the checks the kernel
    /// applies to a restored payload.
    pub fn widen(&self, value: VariantRef<'_>, out: &mut VariantBuilder) -> Result<(), String> {
        validate_complex_widen_node(self, 0, false)?;
        widen_variant(value, self, false, out).map_err(|e| format!("{e:?}"))
    }

    pub fn is_noop(&self) -> bool {
        match self {
            Self::Pass => true,
            Self::Array(e) => e.is_noop(),
            Self::Struct(fs) => fs.iter().all(Self::is_noop),
            Self::Map { key, value } => key.is_noop() && value.is_noop(),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComplexWidenPayload {
    pub tree: ComplexWidenNode,
}

impl ComplexWidenPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

fn decimal_to_f64(val: i128, scale: i8) -> f64 {
    let text = if scale <= 0 {
        if val == 0 {
            "0".into()
        } else {
            format!("{val}{}", "0".repeat(scale.unsigned_abs() as usize))
        }
    } else {
        let neg = val < 0;
        let digits = val.unsigned_abs().to_string();
        let s = scale as usize;
        let digits = format!("{digits:0>width$}", width = s + 1);
        let (i, f) = digits.split_at(digits.len() - s);
        format!("{}{i}.{f}", if neg { "-" } else { "" })
    };
    text.parse::<f64>().unwrap_or(val as f64 / 10f64.powi(i32::from(scale)))
}

// Every integer up to 2^24 is an exact FLOAT and every one up to 2^53 an exact DOUBLE. Past
// that two integer map keys can round to the same float (16777216 and 16777217), so a key
// outside the range is refused rather than merged, even one that happens to be exact itself
// (a larger power of two such as `i64::MIN`).
fn exact_float_map_key(i: i64, bits: u32, in_map_key: bool) -> Result<(), UdfError> {
    if in_map_key && i.unsigned_abs() > 1u64 << bits {
        return Err(UdfFatalError::ContractViolation(format!(
            "complex_widen map key {i} is outside the guaranteed-exact float range"
        ))
        .into());
    }
    Ok(())
}

fn widen_variant(
    vref: VariantRef<'_>,
    node: &ComplexWidenNode,
    in_map_key: bool,
    builder: &mut VariantBuilder,
) -> Result<(), UdfError> {
    if matches!(vref, VariantRef::JsonNull) {
        builder.add_json_null();
        return Ok(());
    }
    match node {
        ComplexWidenNode::Pass => {
            builder
                .add_value(vref)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
        ComplexWidenNode::IntToFloat32 => {
            let VariantRef::Int(i) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen IntToFloat32 expected Variant::Int".into(),
                )
                .into());
            };
            exact_float_map_key(i, 24, in_map_key)?;
            builder.add_f32(i as f32);
            Ok(())
        }
        ComplexWidenNode::IntToFloat64 => {
            let VariantRef::Int(i) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen IntToFloat64 expected Variant::Int".into(),
                )
                .into());
            };
            exact_float_map_key(i, 53, in_map_key)?;
            builder.add_f64(i as f64);
            Ok(())
        }
        ComplexWidenNode::IntToDecimal(scale) => {
            let VariantRef::Int(i) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen IntToDecimal expected Variant::Int".into(),
                )
                .into());
            };
            let exp = u32::try_from(*scale).map_err(|_| {
                UdfFatalError::ContractViolation("complex_widen negative IntToDecimal scale".into())
            })?;
            let factor = 10i128.checked_pow(exp).ok_or_else(|| {
                UdfFatalError::ContractViolation("complex_widen IntToDecimal pow overflow".into())
            })?;
            let scaled = i128::from(i).checked_mul(factor).ok_or_else(|| {
                UdfFatalError::ContractViolation("complex_widen IntToDecimal overflow".into())
            })?;
            builder.add_decimal128(scaled, *scale);
            Ok(())
        }
        ComplexWidenNode::DecimalToDecimal { from_scale, to_scale } => {
            let VariantRef::Decimal(v, s) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen DecimalToDecimal expected Variant::Decimal".into(),
                )
                .into());
            };
            if s != *from_scale || *to_scale < s {
                return Err(UdfFatalError::ContractViolation(format!(
                    "complex_widen DecimalToDecimal scale mismatch: got {s}, expected {from_scale} -> {to_scale}"
                ))
                .into());
            }
            let diff = u32::try_from(i32::from(*to_scale) - i32::from(s)).map_err(|_| {
                UdfFatalError::ContractViolation("complex_widen negative scale diff".into())
            })?;
            let factor = 10i128.checked_pow(diff).ok_or_else(|| {
                UdfFatalError::ContractViolation("complex_widen DecimalToDecimal pow overflow".into())
            })?;
            let scaled = v.checked_mul(factor).ok_or_else(|| {
                UdfFatalError::ContractViolation("complex_widen DecimalToDecimal overflow".into())
            })?;
            builder.add_decimal128(scaled, *to_scale);
            Ok(())
        }
        ComplexWidenNode::DecimalToFloat64 => {
            let VariantRef::Decimal(v, s) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen DecimalToFloat64 expected Variant::Decimal".into(),
                )
                .into());
            };
            builder.add_f64(decimal_to_f64(v, s));
            Ok(())
        }
        ComplexWidenNode::TimeTruncate(_)
        | ComplexWidenNode::YmTruncateToYear
        | ComplexWidenNode::DtTruncate(_) => {
            let VariantRef::Int(i) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen temporal truncation expected Variant::Int".into(),
                )
                .into());
            };
            let out = match node {
                ComplexWidenNode::TimeTruncate(p) => {
                    // Checked before truncating: integer division would turn a negative
                    // value into a valid midnight.
                    if !(0..super::time::NANOS_PER_DAY).contains(&i) {
                        return Err(UdfFatalError::ContractViolation(format!(
                            "complex_widen TIME nanos of day out of range: {i}"
                        ))
                        .into());
                    }
                    super::time::truncate_time_to_precision(i, *p)
                }
                ComplexWidenNode::YmTruncateToYear => {
                    let months = i32::try_from(i).map_err(|_| {
                        UdfFatalError::ContractViolation(
                            "complex_widen year-month interval outside Int32".into(),
                        )
                    })?;
                    i64::from(super::interval::truncate_ym(
                        months,
                        super::interval::YearMonthField::Year,
                    ))
                }
                ComplexWidenNode::DtTruncate(end) => {
                    let end = super::interval::DayTimeField::from_u8(*end).ok_or_else(|| {
                        UdfFatalError::ContractViolation(
                            "complex_widen invalid day-time end field".into(),
                        )
                    })?;
                    super::interval::truncate_dt(i, end)
                }
                _ => unreachable!(),
            };
            builder.add_i64(out);
            Ok(())
        }
        ComplexWidenNode::Array(elem_node) => {
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen expected Variant::Array".into(),
                )
                .into());
            };
            builder.begin_array();
            for elem in arr.iter() {
                widen_variant(elem, elem_node, in_map_key, builder)?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
        ComplexWidenNode::Struct(field_nodes) => {
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen expected Variant::Array for STRUCT".into(),
                )
                .into());
            };
            if arr.len() != field_nodes.len() {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen struct arity mismatch".into(),
                )
                .into());
            }
            builder.begin_array();
            for (elem, fnode) in arr.iter().zip(field_nodes) {
                widen_variant(elem, fnode, in_map_key, builder)?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
        ComplexWidenNode::Map { key: knode, value: vnode } => {
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "complex_widen expected Variant::Array for MAP".into(),
                )
                .into());
            };
            builder.begin_array();
            for entry in arr.iter() {
                let VariantRef::Array(pair) = entry else {
                    return Err(UdfFatalError::ContractViolation(
                        "complex_widen expected [k, v] pair inside MAP".into(),
                    )
                    .into());
                };
                if pair.len() != 2 {
                    return Err(UdfFatalError::ContractViolation(
                        "complex_widen expected 2-element [k, v] pair inside MAP".into(),
                    )
                    .into());
                }
                builder.begin_array();
                widen_variant(pair.get(0).unwrap(), knode, true, builder)?;
                widen_variant(pair.get(1).unwrap(), vnode, in_map_key, builder)?;
                builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            Ok(())
        }
    }
}

struct SparkComplexWidenUdf;

impl ScalarUdf for SparkComplexWidenUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "complex_widen", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(
                UdfValueError::InvalidArgument("complex_widen expects 1 Variant arg".into()).into(),
            );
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
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "complex_widen expects 1 Variant arg".into(),
            )));
        }
        let cfg = ComplexWidenPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        validate_complex_widen_node(&cfg.tree, 0, false)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkComplexWidenBound { tree: cfg.tree })))
    }
}

struct SparkComplexWidenBound {
    tree: ComplexWidenNode,
}

impl BoundUdf for SparkComplexWidenBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkComplexWidenState {
            tree: self.tree.clone(),
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkComplexWidenState {
    tree: ComplexWidenNode,
    builder: VariantBuilder,
}

impl UdfState for SparkComplexWidenState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for row in 0..n {
            let Some(vref) = vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let est_entries = match vref {
                VariantRef::Array(a) => a.len().saturating_add(1),
                _ => 1,
            };
            // Widening Int -> Decimal128/Float64 can expand payload up to ~3x.
            let est_bytes = vref.encoded_size_upper_bound().saturating_mul(3);
            out.try_reserve_row(est_bytes, est_entries)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            widen_variant(vref, &self.tree, false, &mut self.builder)?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 10. spark.map_contains_key@1
// ---------------------------------------------------------------------------

struct SparkMapContainsKeyUdf;

impl ScalarUdf for SparkMapContainsKeyUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "map_contains_key", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "map_contains_key expects (Variant, key)".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Boolean,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((facts, Arc::new(SparkMapContainsKeyBound)))
    }
}

struct SparkMapContainsKeyBound;

impl BoundUdf for SparkMapContainsKeyBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMapContainsKeyState {
            key_builder: VariantBuilder::new(),
        }))
    }
}

struct SparkMapContainsKeyState {
    key_builder: VariantBuilder,
}

impl UdfState for SparkMapContainsKeyState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let map_vec = &batch.args()[0];
        let key_vec = &batch.args()[1];
        let mut out = MutableBitmap::new_all_unset(n);
        let mut nulls: Option<MutableBitmap> = None;
        for row in 0..n {
            let Some(mref) = map_vec.variant_at(row) else {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
                continue;
            };
            let VariantRef::Array(entries) = mref else {
                return Err(UdfFatalError::ContractViolation(
                    "map_contains_key expected Variant::Array for MAP".into(),
                )
                .into());
            };
            if !encode_lookup_key(key_vec, row, &mut self.key_builder)? {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
                continue;
            }
            let target_bytes = self
                .key_builder
                .finish_into_vec()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            let target = VariantRef::from_trusted_bytes(&target_bytes);
            let mut found = false;
            for entry in entries.iter() {
                let VariantRef::Array(pair) = entry else {
                    return Err(UdfFatalError::ContractViolation(
                        "map_contains_key expected [k, v] pair".into(),
                    )
                    .into());
                };
                if pair.len() != 2 {
                    return Err(UdfFatalError::ContractViolation(
                        "map_contains_key expected 2-element [k, v] pair".into(),
                    )
                    .into());
                }
                if pair.get(0).unwrap() == target {
                    found = true;
                    break;
                }
            }
            if found {
                out.set(row);
            }
        }
        Ok(Vector::Flat(FlatVector::Boolean {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 11. spark.map_keys@1 & 12. spark.map_values@1
// ---------------------------------------------------------------------------

struct SparkMapKeysUdf;

impl ScalarUdf for SparkMapKeysUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "map_keys", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument("map_keys expects 1 Variant arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkMapProjectBound { pair_idx: 0 })))
    }
}

struct SparkMapValuesUdf;

impl ScalarUdf for SparkMapValuesUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "map_values", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument("map_values expects 1 Variant arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkMapProjectBound { pair_idx: 1 })))
    }
}

struct SparkMapProjectBound {
    pair_idx: usize,
}

impl BoundUdf for SparkMapProjectBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMapProjectState {
            pair_idx: self.pair_idx,
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkMapProjectState {
    pair_idx: usize,
    builder: VariantBuilder,
}

impl UdfState for SparkMapProjectState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let map_vec = &batch.args()[0];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for row in 0..n {
            let Some(mref) = map_vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let VariantRef::Array(entries) = mref else {
                return Err(UdfFatalError::ContractViolation(
                    "map_keys/map_values expected Variant::Array for MAP".into(),
                )
                .into());
            };
            out.try_reserve_row(mref.encoded_size_upper_bound(), entries.len().saturating_add(1))
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            self.builder.begin_array();
            for entry in entries.iter() {
                let VariantRef::Array(pair) = entry else {
                    return Err(UdfFatalError::ContractViolation(
                        "map_keys/map_values expected [k, v] pair".into(),
                    )
                    .into());
                };
                let Some(val) = pair.get(self.pair_idx) else {
                    return Err(UdfFatalError::ContractViolation(
                        "map_keys/map_values expected 2-element [k, v] pair".into(),
                    )
                    .into());
                };
                self.builder
                    .add_value(val)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            self.builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 13. spark.array_contains@1 (exact Spark 3-valued NULL semantics)
// ---------------------------------------------------------------------------

struct SparkArrayContainsUdf;

impl ScalarUdf for SparkArrayContainsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "array_contains", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "array_contains expects (Variant, value)".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Boolean,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((facts, Arc::new(SparkArrayContainsBound)))
    }
}

struct SparkArrayContainsBound;

impl BoundUdf for SparkArrayContainsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArrayContainsState {
            val_builder: VariantBuilder::new(),
        }))
    }
}

struct SparkArrayContainsState {
    val_builder: VariantBuilder,
}

impl UdfState for SparkArrayContainsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arr_vec = &batch.args()[0];
        let val_vec = &batch.args()[1];
        let mut out = MutableBitmap::new_all_unset(n);
        let mut nulls: Option<MutableBitmap> = None;
        for row in 0..n {
            let Some(aref) = arr_vec.variant_at(row) else {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
                continue;
            };
            let VariantRef::Array(elems) = aref else {
                return Err(UdfFatalError::ContractViolation(
                    "array_contains expected Variant::Array".into(),
                )
                .into());
            };
            if !encode_lookup_key(val_vec, row, &mut self.val_builder)? {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
                continue;
            }
            let target_bytes = self
                .val_builder
                .finish_into_vec()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            let target = VariantRef::from_trusted_bytes(&target_bytes);
            let mut found = false;
            let mut has_null = false;
            for elem in elems.iter() {
                if matches!(elem, VariantRef::JsonNull) {
                    has_null = true;
                } else if elem == target {
                    found = true;
                    break;
                }
            }
            if found {
                out.set(row);
            } else if has_null {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(row);
            }
        }
        Ok(Vector::Flat(FlatVector::Boolean {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 14. spark.array_concat@1
// ---------------------------------------------------------------------------

struct SparkArrayConcatUdf;

impl ScalarUdf for SparkArrayConcatUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "array_concat", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.is_empty()
            || req.argument_types.iter().any(|t| *t != DataType::Variant)
        {
            return Err(UdfValueError::InvalidArgument(
                "array_concat expects 1+ Variant args".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkArrayConcatBound)))
    }
}

struct SparkArrayConcatBound;

impl BoundUdf for SparkArrayConcatBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArrayConcatState {
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkArrayConcatState {
    builder: VariantBuilder,
}

impl UdfState for SparkArrayConcatState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let args = batch.args();
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut row_arrs = Vec::with_capacity(args.len());
        for row in 0..n {
            row_arrs.clear();
            let mut any_null = false;
            let mut total_len: i64 = 0;
            for vec in args {
                let Some(vref) = vec.variant_at(row) else {
                    any_null = true;
                    break;
                };
                let VariantRef::Array(arr) = vref else {
                    return Err(UdfFatalError::ContractViolation(
                        "array_concat expected Variant::Array".into(),
                    )
                    .into());
                };
                total_len = total_len.saturating_add(arr.len() as i64);
                row_arrs.push(arr);
            }
            if any_null {
                out.append_null();
                continue;
            }
            if total_len > MAX_SPARK_ARRAY_LEN {
                return Err(collection_size_limit_error("concat", total_len).into());
            }
            if total_len as usize > MAX_LOCAL_ARRAY_LEN {
                return Err(UdfFatalError::ResourceExhausted(format!(
                    "concat result length {total_len} exceeds memory cap"
                ))
                .into());
            }
            let est_bytes: usize = row_arrs
                .iter()
                .fold(0usize, |acc, a| acc.saturating_add(VariantRef::Array(*a).encoded_size_upper_bound()));
            out.try_reserve_row(est_bytes, (total_len as usize).saturating_add(1))
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            self.builder.begin_array();
            for arr in &row_arrs {
                for elem in arr.iter() {
                    self.builder
                        .add_value(elem)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
            }
            self.builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 15. spark.reverse@1 (ARRAY, STRING, BINARY)
// ---------------------------------------------------------------------------

struct SparkReverseUdf;

impl ScalarUdf for SparkReverseUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "reverse", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1
            || !matches!(
                req.argument_types[0],
                DataType::Variant | DataType::Utf8 | DataType::Binary
            )
        {
            return Err(UdfValueError::InvalidArgument(
                "reverse expects 1 Variant, Utf8, or Binary arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let ty = arg_types
            .first()
            .cloned()
            .filter(|t| matches!(t, DataType::Variant | DataType::Utf8 | DataType::Binary))
            .ok_or_else(|| {
                UdfError::Fatal(UdfFatalError::InvalidPayload(
                    "reverse requires Variant, Utf8, or Binary".into(),
                ))
            })?;
        let facts = UdfFacts {
            return_type: ty.clone(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkReverseBound { ty })))
    }
}

struct SparkReverseBound {
    ty: DataType,
}

impl BoundUdf for SparkReverseBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkReverseState {
            ty: self.ty.clone(),
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkReverseState {
    ty: DataType,
    builder: VariantBuilder,
}

impl UdfState for SparkReverseState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        match self.ty {
            DataType::Variant => {
                let mut out = VariantVectorBuilder::try_with_capacity(n)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                for row in 0..n {
                    let Some(vref) = vec.variant_at(row) else {
                        out.append_null();
                        continue;
                    };
                    let VariantRef::Array(arr) = vref else {
                        return Err(UdfFatalError::ContractViolation(
                            "reverse expected Variant::Array".into(),
                        )
                        .into());
                    };
                    out.try_reserve_row(vref.encoded_size_upper_bound(), arr.len().saturating_add(1))
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                    self.builder.clear();
                    self.builder.begin_array();
                    for i in (0..arr.len()).rev() {
                        self.builder
                            .add_value(arr.get(i).unwrap())
                            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                    }
                    self.builder
                        .end_array()
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                    out.try_append_builder(&mut self.builder)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                Ok(Vector::Flat(
                    out.try_finish()
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
                ))
            }
            DataType::Utf8 => {
                let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) = vec else {
                    return Err(UdfFatalError::ContractViolation("expected flat Utf8".into()).into());
                };
                let mut out = StringViewBuilder::with_capacity(n);
                let mut scratch = String::new();
                for row in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(row)) {
                        out.append_null();
                        continue;
                    }
                    scratch.clear();
                    for ch in views[row].as_str(buffers).chars().rev() {
                        scratch.push(ch);
                    }
                    out.append_str(&scratch);
                }
                Ok(Vector::Flat(out.finish()))
            }
            DataType::Binary => {
                let Vector::Flat(FlatVector::Binary { views, buffers, nulls, .. }) = vec else {
                    return Err(UdfFatalError::ContractViolation("expected flat Binary".into()).into());
                };
                let mut out = BinaryViewBuilder::with_capacity(n);
                let mut scratch = Vec::new();
                for row in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(row)) {
                        out.append_null();
                        continue;
                    }
                    scratch.clear();
                    let bytes = views[row].0.as_bytes(buffers);
                    scratch.extend(bytes.iter().rev().copied());
                    out.try_append(&scratch)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                Ok(Vector::Flat(out.finish()))
            }
            _ => Err(UdfFatalError::ContractViolation("unexpected reverse type".into()).into()),
        }
    }
}

// ---------------------------------------------------------------------------
// 16. spark.sort_array@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SortArrayPayload {
    pub asc: bool,
}

impl SortArrayPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkSortArrayUdf;

impl ScalarUdf for SparkSortArrayUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "sort_array", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument("sort_array expects 1 Variant arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Variant] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = SortArrayPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkSortArrayBound { asc: cfg.asc })))
    }
}

struct SparkSortArrayBound {
    asc: bool,
}

impl BoundUdf for SparkSortArrayBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkSortArrayState {
            asc: self.asc,
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkSortArrayState {
    asc: bool,
    builder: VariantBuilder,
}

impl UdfState for SparkSortArrayState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec = &batch.args()[0];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for row in 0..n {
            let Some(vref) = vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let VariantRef::Array(arr) = vref else {
                return Err(UdfFatalError::ContractViolation(
                    "sort_array expected Variant::Array".into(),
                )
                .into());
            };
            let scratch_bytes = arr.len().saturating_mul(std::mem::size_of::<VariantRef<'_>>());
            out.try_reserve_row(
                vref.encoded_size_upper_bound().saturating_add(scratch_bytes),
                arr.len().saturating_add(1),
            )
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            let mut elems: Vec<VariantRef<'_>> = arr.iter().collect();
            if self.asc {
                elems.sort_by(|a, b| a.cmp(b));
            } else {
                elems.sort_by(|a, b| b.cmp(a));
            }
            self.builder.clear();
            self.builder.begin_array();
            for elem in elems {
                self.builder
                    .add_value(elem)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            self.builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 17. spark.slice@1
// ---------------------------------------------------------------------------

struct SparkSliceUdf;

impl ScalarUdf for SparkSliceUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "slice", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "slice expects (Variant, Int32, Int32)".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Variant, DataType::Int32, DataType::Int32],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((facts, Arc::new(SparkSliceBound)))
    }
}

struct SparkSliceBound;

impl BoundUdf for SparkSliceBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkSliceState {
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkSliceState {
    builder: VariantBuilder,
}

impl UdfState for SparkSliceState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arr_vec = &batch.args()[0];
        let start_vec = &batch.args()[1];
        let len_vec = &batch.args()[2];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for row in 0..n {
            let Some(aref) = arr_vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let Some(start) = read_i32_at(start_vec, row)? else {
                out.append_null();
                continue;
            };
            let Some(length) = read_i32_at(len_vec, row)? else {
                out.append_null();
                continue;
            };
            let VariantRef::Array(arr) = aref else {
                return Err(UdfFatalError::ContractViolation(
                    "slice expected Variant::Array".into(),
                )
                .into());
            };
            if start == 0 {
                return Err(spark_user_error(
                    "INVALID_PARAMETER_VALUE.START",
                    SparkExceptionKind::Runtime,
                    vec!["`start`".into(), "`slice`".into()],
                )
                .into());
            }
            if length < 0 {
                return Err(spark_user_error(
                    "INVALID_PARAMETER_VALUE.LENGTH",
                    SparkExceptionKind::Runtime,
                    vec!["`length`".into(), length.to_string(), "`slice`".into()],
                )
                .into());
            }
            let num = arr.len() as i64;
            let start_idx = if start > 0 {
                i64::from(start) - 1
            } else {
                i64::from(start) + num
            };
            let res_len = if start_idx >= 0 && start_idx < num && length > 0 {
                i64::from(length).min(num - start_idx) as usize
            } else {
                0
            };
            out.try_reserve_row(aref.encoded_size_upper_bound(), res_len.saturating_add(1))
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            self.builder.begin_array();
            if res_len > 0 {
                let s = start_idx as usize;
                for i in s..(s + res_len) {
                    self.builder
                        .add_value(arr.get(i).unwrap())
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
            }
            self.builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 18. spark.array_insert@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayInsertPayload {
    pub legacy_negative_index: bool,
}

impl ArrayInsertPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

struct SparkArrayInsertUdf;

impl ScalarUdf for SparkArrayInsertUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "array_insert", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 || req.argument_types[0] != DataType::Variant {
            return Err(UdfValueError::InvalidArgument(
                "array_insert expects (Variant, Int32, item)".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![
                DataType::Variant,
                DataType::Int32,
                req.argument_types[2].clone(),
            ],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = ArrayInsertPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((
            facts,
            Arc::new(SparkArrayInsertBound {
                legacy_negative_index: cfg.legacy_negative_index,
            }),
        ))
    }
}

struct SparkArrayInsertBound {
    legacy_negative_index: bool,
}

impl BoundUdf for SparkArrayInsertBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArrayInsertState {
            legacy_negative_index: self.legacy_negative_index,
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkArrayInsertState {
    legacy_negative_index: bool,
    builder: VariantBuilder,
}

impl UdfState for SparkArrayInsertState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arr_vec = &batch.args()[0];
        let pos_vec = &batch.args()[1];
        let item_vec = &batch.args()[2];
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        for row in 0..n {
            let Some(aref) = arr_vec.variant_at(row) else {
                out.append_null();
                continue;
            };
            let Some(pos) = read_i32_at(pos_vec, row)? else {
                out.append_null();
                continue;
            };
            let VariantRef::Array(arr) = aref else {
                return Err(UdfFatalError::ContractViolation(
                    "array_insert expected Variant::Array".into(),
                )
                .into());
            };
            let pos_long = i64::from(pos);
            if pos_long == 0 {
                return Err(spark_user_error(
                    "INVALID_INDEX_OF_ZERO",
                    SparkExceptionKind::Runtime,
                    vec![],
                )
                .into());
            }
            let num = arr.len() as i64;
            let new_len: i64 = if pos_long > 0 {
                (num + 1).max(pos_long)
            } else if -pos_long > num {
                let base_offset: i64 = if self.legacy_negative_index { 1 } else { 0 };
                -pos_long + base_offset
            } else {
                num + 1
            };
            if new_len > MAX_SPARK_ARRAY_LEN {
                return Err(collection_size_limit_error("array_insert", new_len).into());
            }
            if new_len as usize > MAX_LOCAL_ARRAY_LEN {
                return Err(UdfFatalError::ResourceExhausted(format!(
                    "array_insert result length {new_len} exceeds memory cap"
                ))
                .into());
            }
            let pad_count = (new_len - num - 1).max(0) as usize;
            let est_bytes = aref
                .encoded_size_upper_bound()
                .saturating_add(estimate_item_bytes(item_vec, row))
                .saturating_add(pad_count.saturating_mul(8));
            out.try_reserve_row(est_bytes, (new_len as usize).saturating_add(1))
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            self.builder.begin_array();
            if pos_long > 0 {
                let pos_idx = (pos_long - 1) as usize;
                let prefix = pos_idx.min(arr.len());
                for i in 0..prefix {
                    self.builder
                        .add_value(arr.get(i).unwrap())
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                if pos_idx > arr.len() {
                    for _ in arr.len()..pos_idx {
                        self.builder.add_json_null();
                    }
                }
                append_vector_value_to_builder(item_vec, row, &mut self.builder)?;
                for i in prefix..arr.len() {
                    self.builder
                        .add_value(arr.get(i).unwrap())
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
            } else if -pos_long > num {
                let pad_nulls = (new_len - num - 1) as usize;
                append_vector_value_to_builder(item_vec, row, &mut self.builder)?;
                for _ in 0..pad_nulls {
                    self.builder.add_json_null();
                }
                for elem in arr.iter() {
                    self.builder
                        .add_value(elem)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
            } else {
                let pos_idx =
                    (pos_long + num + if self.legacy_negative_index { 0 } else { 1 }) as usize;
                for i in 0..pos_idx {
                    self.builder
                        .add_value(arr.get(i).unwrap())
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                append_vector_value_to_builder(item_vec, row, &mut self.builder)?;
                for i in pos_idx..arr.len() {
                    self.builder
                        .add_value(arr.get(i).unwrap())
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
            }
            self.builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 19. spark.arrays_zip@1
// ---------------------------------------------------------------------------

struct SparkArraysZipUdf;

impl ScalarUdf for SparkArraysZipUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "arrays_zip", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.iter().any(|t| *t != DataType::Variant) {
            return Err(UdfValueError::InvalidArgument(
                "arrays_zip expects Variant args".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((facts, Arc::new(SparkArraysZipBound)))
    }
}

struct SparkArraysZipBound;

impl BoundUdf for SparkArraysZipBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArraysZipState {
            builder: VariantBuilder::new(),
        }))
    }
}

struct SparkArraysZipState {
    builder: VariantBuilder,
}

impl UdfState for SparkArraysZipState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let args = batch.args();
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        if args.is_empty() {
            for _ in 0..n {
                out.try_reserve_row(16, 1)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                self.builder.clear();
                self.builder.begin_array();
                self.builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                out.try_append_builder(&mut self.builder)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            return Ok(Vector::Flat(
                out.try_finish()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
            ));
        }
        let mut row_arrs = Vec::with_capacity(args.len());
        for row in 0..n {
            row_arrs.clear();
            let mut any_null = false;
            let mut max_len = 0usize;
            let mut input_bytes = 0usize;
            for vec in args {
                let Some(vref) = vec.variant_at(row) else {
                    any_null = true;
                    break;
                };
                let VariantRef::Array(arr) = vref else {
                    return Err(UdfFatalError::ContractViolation(
                        "arrays_zip expected Variant::Array".into(),
                    )
                    .into());
                };
                input_bytes = input_bytes.saturating_add(vref.encoded_size_upper_bound());
                max_len = max_len.max(arr.len());
                row_arrs.push(arr);
            }
            if any_null {
                out.append_null();
                continue;
            }
            let total_entries = max_len.saturating_mul(row_arrs.len().saturating_add(1)).saturating_add(1);
            let est_bytes = input_bytes.saturating_add(total_entries.saturating_mul(8));
            out.try_reserve_row(est_bytes, total_entries)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            self.builder.clear();
            self.builder.begin_array();
            for i in 0..max_len {
                self.builder.begin_array();
                for arr in &row_arrs {
                    if let Some(elem) = arr.get(i) {
                        self.builder
                            .add_value(elem)
                            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                    } else {
                        self.builder.add_json_null();
                    }
                }
                self.builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            }
            self.builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut self.builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}
