//! Vectorized Spark math scalar kernels:
//! - `spark.bround@1` (`bround(x[, scale])`)
//! - `spark.ceil@1` (`ceil` / `ceiling`, 1-arg and 2-arg with scale)
//! - `spark.floor@1` (`floor`, 1-arg and 2-arg with scale)
//! - `spark.bin@1` (`bin(x)`)
//! - `spark.conv@1` (`conv(num, fromBase, toBase)`)
//! - `spark.width_bucket@1` (`width_bucket(v, min, max, numBucket)`)
//! - `spark.sec@1`, `spark.csc@1`, `spark.cot@1`

use std::cmp::Ordering;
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

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::decimal::{MAX_DECIMAL_U128, POW10_I128};
use super::vec_util::flat_decimal_slice;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkBRoundUdf))?;
    builder.register_scalar(Arc::new(SparkCeilFloorUdf { is_ceil: true }))?;
    builder.register_scalar(Arc::new(SparkCeilFloorUdf { is_ceil: false }))?;
    builder.register_scalar(Arc::new(SparkBinUdf))?;
    builder.register_scalar(Arc::new(SparkConvUdf))?;
    builder.register_scalar(Arc::new(SparkWidthBucketUdf))?;
    builder.register_scalar(Arc::new(SparkSignumUdf))?;
    builder.register_scalar(Arc::new(SparkTrigRecipUdf { kind: TrigRecipKind::Sec }))?;
    builder.register_scalar(Arc::new(SparkTrigRecipUdf { kind: TrigRecipKind::Csc }))?;
    builder.register_scalar(Arc::new(SparkTrigRecipUdf { kind: TrigRecipKind::Cot }))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared error & rounding helpers
// ---------------------------------------------------------------------------

fn arithmetic_overflow_error(message: &str) -> UdfValueError {
    let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
        .error(vec![message.into(), String::new(), ANSI.into()]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "ARITHMETIC_OVERFLOW".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn numeric_value_out_of_range_without_suggestion(
    rounded_value: String,
    original_value: String,
    precision: u8,
    scale: i8,
) -> UdfValueError {
    let spark = SparkErrorSite::new(
        "NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION",
        SparkExceptionKind::Arithmetic,
    )
    .error(vec![
        rounded_value,
        original_value,
        precision.to_string(),
        scale.to_string(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn numeric_value_out_of_range_with_suggestion(
    value: String,
    precision: u8,
    scale: i8,
) -> UdfValueError {
    let spark = SparkErrorSite::new(
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        SparkExceptionKind::Arithmetic,
    )
    .error(vec![
        value,
        precision.to_string(),
        scale.to_string(),
        ANSI.into(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundMode {
    HalfEven,
    Ceiling,
    Floor,
}

/// Formats an overflowing negative-scale rounded decimal value for Spark's
/// `NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION` error parameters without
/// allocating unbounded strings for extreme negative scales.
fn format_overflow_decimal(q: i128, shift_up: i64) -> (String, String) {
    let orig = format!("{q}E+{shift_up}");
    let rounded = if shift_up > 0 && shift_up <= 64 {
        format!("{q}{}", "0".repeat(shift_up as usize))
    } else {
        orig.clone()
    };
    (rounded, orig)
}

/// Rounds an `i128` decimal value at scale `in_s` to `scale` decimal places
/// (where negative `scale` rounds to `10^(-scale)`), producing an unscaled
/// `i128` at `out_s` bounded by `MAX_DECIMAL_U128[out_p]`.
///
/// Matches Spark `RoundBase`:
/// - `scale >= 0` calls `toPrecision(p, s, mode, nullOnOverflow = true)` -> `Ok(None)` on overflow.
/// - `scale < 0` calls `Decimal(bd.setScale(scale, mode), p, s)` -> throws
///   `NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION` (`22003`) in both ANSI and legacy modes.
fn round_decimal_i128(
    val: i128,
    in_s: i8,
    scale: i32,
    out_p: u8,
    out_s: i8,
    mode: RoundMode,
) -> Result<Option<i128>, UdfValueError> {
    let shift_down = i64::from(in_s) - i64::from(scale);
    let shift_up = i64::from(out_s) - i64::from(scale);
    let limit = MAX_DECIMAL_U128[out_p as usize];

    if shift_down <= 0 {
        let up = (-shift_down) + shift_up;
        let scaled = if up == 0 {
            Some(val)
        } else if up <= 38 {
            val.checked_mul(POW10_I128[up as usize])
        } else if val == 0 {
            Some(0)
        } else {
            None
        };
        return match scaled {
            Some(v) if v.unsigned_abs() <= limit => Ok(Some(v)),
            _ if scale < 0 => {
                let (rv, ov) = format_overflow_decimal(val, up);
                Err(numeric_value_out_of_range_without_suggestion(
                    rv, ov, out_p, out_s,
                ))
            }
            _ => Ok(None),
        };
    }

    let q: i128 = if shift_down > 38 {
        match mode {
            RoundMode::HalfEven => 0,
            RoundMode::Ceiling => i128::from(val > 0),
            RoundMode::Floor => -i128::from(val < 0),
        }
    } else {
        let d = POW10_I128[shift_down as usize];
        let q0 = val / d;
        let r = val % d;
        match mode {
            RoundMode::Ceiling => {
                if r > 0 {
                    q0 + 1
                } else {
                    q0
                }
            }
            RoundMode::Floor => {
                if r < 0 {
                    q0 - 1
                } else {
                    q0
                }
            }
            RoundMode::HalfEven => {
                let abs_r = r.unsigned_abs();
                let du = d as u128;
                let half = du / 2;
                match abs_r.cmp(&half) {
                    Ordering::Greater => {
                        if val >= 0 {
                            q0 + 1
                        } else {
                            q0 - 1
                        }
                    }
                    Ordering::Equal if q0 % 2 != 0 => {
                        if val >= 0 {
                            q0 + 1
                        } else {
                            q0 - 1
                        }
                    }
                    _ => q0,
                }
            }
        }
    };

    let res = if shift_up == 0 {
        Some(q)
    } else if shift_up > 0 && shift_up <= 38 {
        q.checked_mul(POW10_I128[shift_up as usize])
    } else if q == 0 {
        Some(0)
    } else {
        None
    };
    match res {
        Some(v) if v.unsigned_abs() <= limit => Ok(Some(v)),
        _ if scale < 0 => {
            let (rv, ov) = format_overflow_decimal(q, shift_up);
            Err(numeric_value_out_of_range_without_suggestion(
                rv, ov, out_p, out_s,
            ))
        }
        _ => Ok(None),
    }
}

/// Half-even rounding of an integer `val` at `scale` (returns full exact `i128`).
fn bround_integral_i128(val: i128, scale: i32) -> i128 {
    if scale >= 0 || val == 0 {
        return val;
    }
    let neg_s = i64::from(scale).unsigned_abs();
    if neg_s >= 20 {
        return 0;
    }
    let d = POW10_I128[neg_s as usize];
    let q0 = val / d;
    let r = val % d;
    let abs_r = r.unsigned_abs();
    let half = (d as u128) / 2;
    let q = match abs_r.cmp(&half) {
        Ordering::Greater => {
            if val >= 0 {
                q0 + 1
            } else {
                q0 - 1
            }
        }
        Ordering::Equal if q0 % 2 != 0 => {
            if val >= 0 {
                q0 + 1
            } else {
                q0 - 1
            }
        }
        _ => q0,
    };
    q * d
}

/// Parses Java 17 `Double.toString` of a finite non-zero `f64` (the digits of Scala
/// `BigDecimal(double)`, which are not always the shortest: `1e23` is `9.999999999999999E22`)
/// into `(is_negative, significant_digits, exp10)` where
/// `|v| = digits[0].digits[1..] * 10^exp10`.
fn f64_to_sci_digits(v: f64) -> (bool, Vec<u8>, i64) {
    let neg = v.is_sign_negative();
    let a = v.abs();
    let java = super::float_name(a);
    let (mant, exp) = java.split_once('E').unwrap_or((&java, "0"));
    let exp: i64 = exp.parse().expect("valid f64 exponent");
    let int_len = mant.find('.').unwrap_or(mant.len()) as i64;
    let all: Vec<u8> = mant.bytes().filter(|&b| b != b'.').map(|b| b - b'0').collect();
    let lead = all.iter().position(|&d| d != 0).expect("non-zero value");
    let mut digits = all[lead..].to_vec();
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    (neg, digits, exp + int_len - 1 - lead as i64)
}

/// Exact decimal HALF_EVEN rounding of a finite `f64`, matching Spark
/// `BigDecimal(d).setScale(scale, HALF_EVEN).toDouble` (including `-0.0` -> `+0.0`,
/// no binary `v * 10^scale` distortion or intermediate overflow).
fn bround_f64(v: f64, scale: i32) -> f64 {
    if !v.is_finite() {
        return v;
    }
    if v == 0.0 {
        return 0.0;
    }
    let (neg, digits, mut exp10) = f64_to_sci_digits(v);
    let keep = exp10 + i64::from(scale) + 1;
    if keep >= digits.len() as i64 {
        return v;
    }
    if keep < 0 {
        return 0.0;
    }
    let mut kept: Vec<u8>;
    if keep == 0 {
        // Leading digit is at 10^(-scale - 1); integer part before rounding point is 0 (even).
        let round_up = digits[0] > 5 || (digits[0] == 5 && digits[1..].iter().any(|&d| d != 0));
        if !round_up {
            return 0.0;
        }
        kept = vec![1];
        exp10 += 1;
    } else {
        let idx = keep as usize;
        kept = digits[..idx].to_vec();
        let next = digits[idx];
        let tail_nonzero = digits[idx + 1..].iter().any(|&d| d != 0);
        let round_up = next > 5
            || (next == 5 && (tail_nonzero || (kept[idx - 1] % 2) == 1));
        if round_up {
            let mut carry = 1u8;
            for d in kept.iter_mut().rev() {
                let sum = *d + carry;
                if sum == 10 {
                    *d = 0;
                    carry = 1;
                } else {
                    *d = sum;
                    carry = 0;
                    break;
                }
            }
            if carry != 0 {
                kept.insert(0, 1);
                exp10 += 1;
            }
        }
    }
    let mut buf = String::with_capacity(kept.len() + 12);
    if neg {
        buf.push('-');
    }
    buf.push((b'0' + kept[0]) as char);
    if kept.len() > 1 {
        buf.push('.');
        for &d in &kept[1..] {
            buf.push((b'0' + d) as char);
        }
    }
    buf.push('e');
    buf.push_str(&exp10.to_string());
    let res = buf.parse::<f64>().unwrap_or(0.0);
    if res == 0.0 { 0.0 } else { res }
}

/// Spark `Cast(DOUBLE, DECIMAL(p, s))` without an overflow error: `Decimal(double)`
/// (`Double.toString` digits) then HALF_UP `changePrecision`. `None` for NaN, +/-Infinity
/// or overflow.
pub(super) fn f64_to_decimal_half_up(v: f64, p: u8, s: i8) -> Option<i128> {
    // With `ansi = false` the conversion reports overflow as `Ok(None)` and never errors.
    f64_to_decimal_i128(v, p, s, false).ok().flatten()
}

/// Converts a `Double` (or widened `Float`) to `Decimal(p, s)` with HALF_UP rounding,
/// matching Spark `Cast(Double/Float, DecimalType.forType)` for 2-arg `ceil`/`floor`:
/// - `NaN` / `±Infinity` -> `Ok(None)` (NULL even in ANSI mode).
/// - Range overflow -> ANSI throws `NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION`, legacy returns `Ok(None)`.
fn f64_to_decimal_i128(
    v: f64,
    p: u8,
    s: i8,
    ansi: bool,
) -> Result<Option<i128>, UdfValueError> {
    if !v.is_finite() {
        return Ok(None);
    }
    if v == 0.0 {
        return Ok(Some(0));
    }
    let (neg, digits, exp10) = f64_to_sci_digits(v);
    let keep = exp10 + i64::from(s) + 1;
    if keep < 0 {
        return Ok(Some(0));
    }
    // `keep` digits before rounding: more than `p` overflows, and keeping at most 38
    // digits bounds the `u128` accumulator below 10^38.
    if keep > i64::from(p) {
        return if ansi {
            Err(numeric_value_out_of_range_with_suggestion(
                format!("{v}"),
                p,
                s,
            ))
        } else {
            Ok(None)
        };
    }
    let unscaled_abs: u128 = if keep == 0 {
        u128::from(digits[0] >= 5)
    } else {
        let k = keep as usize;
        let mut acc: u128 = 0;
        for i in 0..k {
            let d = digits.get(i).copied().unwrap_or(0);
            acc = acc * 10 + u128::from(d);
        }
        // Spark `Decimal.set` uses ROUND_HALF_UP.
        if digits.get(k).copied().unwrap_or(0) >= 5 {
            acc += 1;
        }
        acc
    };
    if unscaled_abs > MAX_DECIMAL_U128[p as usize] {
        return if ansi {
            Err(numeric_value_out_of_range_with_suggestion(
                format!("{v}"),
                p,
                s,
            ))
        } else {
            Ok(None)
        };
    }
    let signed = if neg {
        -(unscaled_abs as i128)
    } else {
        unscaled_abs as i128
    };
    Ok(Some(signed))
}

// ---------------------------------------------------------------------------
// spark.bround@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BRoundPayload {
    pub scale: i32,
    pub ansi: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_p: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_s: Option<i8>,
}

impl BRoundPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize bround payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid bround payload: {e}"))
    }
}

struct SparkBRoundUdf;

impl ScalarUdf for SparkBRoundUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "bround", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.bround expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        Ok(ResolvedSignature {
            argument_types: vec![arg.clone()],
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
        let [arg] = arg_types else {
            return Err(
                UdfFatalError::InvalidPayload("spark.bround expects 1 argument".into()).into(),
            );
        };
        let cfg = BRoundPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let return_type = match (arg, cfg.out_p, cfg.out_s) {
            (DataType::Decimal(..), Some(p), Some(s)) => DataType::Decimal(p, s),
            (
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Float32
                | DataType::Float64,
                _,
                _,
            ) => arg.clone(),
            other => {
                return Err(UdfFatalError::InvalidPayload(format!(
                    "spark.bround unsupported input type ({other:?})"
                ))
                .into());
            }
        };
        let fallibility = if (matches!(arg, DataType::Decimal(..)) && cfg.scale < 0)
            || (cfg.ansi
                && matches!(
                    arg,
                    DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
                )
                && cfg.scale < 0)
        {
            Fallibility::Fallible
        } else {
            Fallibility::Infallible
        };
        let facts = UdfFacts {
            return_type: return_type.clone(),
            volatility: Volatility::Immutable,
            fallibility,
            nullable: matches!(return_type, DataType::Decimal(..)),
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkBRoundBound {
                input_type: arg.clone(),
                cfg,
            }),
        ))
    }
}

struct SparkBRoundBound {
    input_type: DataType,
    cfg: BRoundPayload,
}

impl BoundUdf for SparkBRoundBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkBRoundState {
            input_type: self.input_type.clone(),
            cfg: self.cfg.clone(),
        }))
    }
}

struct SparkBRoundState {
    input_type: DataType,
    cfg: BRoundPayload,
}

impl UdfState for SparkBRoundState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let scale = self.cfg.scale;
        let ansi = self.cfg.ansi;
        match (&self.input_type, &batch.args()[0]) {
            (DataType::Int8, Vector::Flat(FlatVector::Int8 { values, .. })) => {
                let mut out = MutableBuffer::<i8>::with_capacity(n);
                for &v in &values[..n] {
                    let r = bround_integral_i128(i128::from(v), scale);
                    match i8::try_from(r) {
                        Ok(ok) => out.push(ok),
                        Err(_) if ansi => {
                            return Err(arithmetic_overflow_error("Byte overflow").into());
                        }
                        Err(_) => out.push(r as i8),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int8 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Int16, Vector::Flat(FlatVector::Int16 { values, .. })) => {
                let mut out = MutableBuffer::<i16>::with_capacity(n);
                for &v in &values[..n] {
                    let r = bround_integral_i128(i128::from(v), scale);
                    match i16::try_from(r) {
                        Ok(ok) => out.push(ok),
                        Err(_) if ansi => {
                            return Err(arithmetic_overflow_error("Short overflow").into());
                        }
                        Err(_) => out.push(r as i16),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int16 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Int32, Vector::Flat(FlatVector::Int32 { values, .. })) => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                for &v in &values[..n] {
                    let r = bround_integral_i128(i128::from(v), scale);
                    match i32::try_from(r) {
                        Ok(ok) => out.push(ok),
                        Err(_) if ansi => {
                            return Err(arithmetic_overflow_error("Integer overflow").into());
                        }
                        Err(_) => out.push(r as i32),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Int64, Vector::Flat(FlatVector::Int64 { values, .. })) => {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                for &v in &values[..n] {
                    let r = bround_integral_i128(i128::from(v), scale);
                    match i64::try_from(r) {
                        Ok(ok) => out.push(ok),
                        Err(_) if ansi => {
                            return Err(arithmetic_overflow_error("Long overflow").into());
                        }
                        Err(_) => out.push(r as i64),
                    }
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Float32, Vector::Flat(FlatVector::Float32 { values, .. })) => {
                let mut out = MutableBuffer::<f32>::with_capacity(n);
                for &v in &values[..n] {
                    out.push(bround_f64(f64::from(v), scale) as f32);
                }
                Ok(Vector::Flat(FlatVector::Float32 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Float64, Vector::Flat(FlatVector::Float64 { values, .. })) => {
                let mut out = MutableBuffer::<f64>::with_capacity(n);
                for &v in &values[..n] {
                    out.push(bround_f64(v, scale));
                }
                Ok(Vector::Flat(FlatVector::Float64 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Decimal(_, in_s), arg) => {
                let slice = flat_decimal_slice(arg, n)?;
                let out_p = self.cfg.out_p.unwrap_or(38);
                let out_s = self.cfg.out_s.unwrap_or(*in_s);
                let mut out = MutableBuffer::<i128>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    match round_decimal_i128(
                        slice.get(i),
                        *in_s,
                        scale,
                        out_p,
                        out_s,
                        RoundMode::HalfEven,
                    )? {
                        Some(v) => out.push(v),
                        None => {
                            out.push(0);
                            nulls
                                .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                                .unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Decimal128 {
                    values: out.freeze(),
                    precision: out_p,
                    scale: out_s,
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            (_, other) => Err(UdfFatalError::ContractViolation(format!(
                "spark.bround expected flat {:?}, got {}",
                self.input_type,
                other.data_type()
            ))
            .into()),
        }
    }
}

// ---------------------------------------------------------------------------
// spark.ceil@1 and spark.floor@1 (1-arg and 2-arg with scale)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CeilFloorPayload {
    pub scale: Option<i32>,
    pub ansi: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_p: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_s: Option<i8>,
}

impl CeilFloorPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize ceil/floor payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid ceil/floor payload: {e}"))
    }
}

struct SparkCeilFloorUdf {
    is_ceil: bool,
}

impl ScalarUdf for SparkCeilFloorUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(
            SPARK_NAMESPACE,
            if self.is_ceil { "ceil" } else { "floor" },
            KERNEL_VERSION,
        )
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.ceil/floor expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        Ok(ResolvedSignature {
            argument_types: vec![arg.clone()],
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
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(
                "spark.ceil/floor expects 1 argument".into(),
            )
            .into());
        };
        let cfg = CeilFloorPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let return_type = match (arg, cfg.out_p, cfg.out_s) {
            (
                DataType::Decimal(..) | DataType::Float32 | DataType::Float64,
                Some(p),
                Some(s),
            ) => DataType::Decimal(p, s),
            (DataType::Float64 | DataType::Int64, None, None) => DataType::Int64,
            other => {
                return Err(UdfFatalError::InvalidPayload(format!(
                    "spark.ceil/floor unsupported ({other:?})"
                ))
                .into());
            }
        };
        let fallible = (cfg.ansi && matches!(arg, DataType::Float64) && cfg.out_p.is_none())
            || (cfg.out_p.is_some() && cfg.scale.is_some_and(|s| s < 0))
            || (cfg.ansi && cfg.out_p.is_some() && matches!(arg, DataType::Float32 | DataType::Float64));
        let facts = UdfFacts {
            return_type: return_type.clone(),
            volatility: Volatility::Immutable,
            fallibility: if fallible {
                Fallibility::Fallible
            } else {
                Fallibility::Infallible
            },
            nullable: matches!(return_type, DataType::Decimal(..)),
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkCeilFloorBound {
                is_ceil: self.is_ceil,
                input_type: arg.clone(),
                cfg,
            }),
        ))
    }
}

struct SparkCeilFloorBound {
    is_ceil: bool,
    input_type: DataType,
    cfg: CeilFloorPayload,
}

impl BoundUdf for SparkCeilFloorBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCeilFloorState {
            is_ceil: self.is_ceil,
            input_type: self.input_type.clone(),
            cfg: self.cfg.clone(),
        }))
    }
}

struct SparkCeilFloorState {
    is_ceil: bool,
    input_type: DataType,
    cfg: CeilFloorPayload,
}

impl UdfState for SparkCeilFloorState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mode = if self.is_ceil {
            RoundMode::Ceiling
        } else {
            RoundMode::Floor
        };
        let scale = self.cfg.scale.unwrap_or(0);
        match (&self.input_type, &batch.args()[0]) {
            (DataType::Int64, Vector::Flat(FlatVector::Int64 { values, .. }))
                if self.cfg.out_p.is_none() =>
            {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                out.extend_from_slice(&values[..n]);
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Float64, Vector::Flat(FlatVector::Float64 { values, .. }))
                if self.cfg.out_p.is_none() =>
            {
                let mut out = MutableBuffer::<i64>::with_capacity(n);
                for &v in &values[..n] {
                    let rounded = if self.is_ceil { v.ceil() } else { v.floor() };
                    if self.cfg.ansi {
                        // Exact port of Spark 4.3.0 `MathUtils.doubleToLong`:
                        // throws ARITHMETIC_OVERFLOW ("overflow") if non-NaN and outside
                        // [Long.MinValue.toDouble, Long.MaxValue.toDouble), while NaN -> 0.
                        if !rounded.is_nan()
                            && (rounded < (i64::MIN as f64) || rounded >= (i64::MAX as f64))
                        {
                            return Err(arithmetic_overflow_error("overflow").into());
                        }
                        out.push(if rounded.is_nan() { 0 } else { rounded as i64 });
                    } else if rounded.is_nan() {
                        out.push(0);
                    } else if rounded >= (i64::MAX as f64) {
                        out.push(i64::MAX);
                    } else if rounded <= (i64::MIN as f64) {
                        out.push(i64::MIN);
                    } else {
                        out.push(rounded as i64);
                    }
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: out.freeze(),
                    nulls: None,
                }))
            }
            (DataType::Float32, Vector::Flat(FlatVector::Float32 { values, .. }))
                if self.cfg.out_p.is_some() =>
            {
                let out_p = self.cfg.out_p.unwrap();
                let out_s = self.cfg.out_s.unwrap_or(0);
                let mut out = MutableBuffer::<i128>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(dec) = f64_to_decimal_i128(f64::from(values[i]), 14, 7, self.cfg.ansi)?
                    else {
                        out.push(0);
                        nulls
                            .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                            .unset(i);
                        continue;
                    };
                    match round_decimal_i128(dec, 7, scale, out_p, out_s, mode)? {
                        Some(v) => out.push(v),
                        None => {
                            out.push(0);
                            nulls
                                .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                                .unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Decimal128 {
                    values: out.freeze(),
                    precision: out_p,
                    scale: out_s,
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            (DataType::Float64, Vector::Flat(FlatVector::Float64 { values, .. }))
                if self.cfg.out_p.is_some() =>
            {
                let out_p = self.cfg.out_p.unwrap();
                let out_s = self.cfg.out_s.unwrap_or(0);
                let mut out = MutableBuffer::<i128>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    let Some(dec) = f64_to_decimal_i128(values[i], 30, 15, self.cfg.ansi)? else {
                        out.push(0);
                        nulls
                            .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                            .unset(i);
                        continue;
                    };
                    match round_decimal_i128(dec, 15, scale, out_p, out_s, mode)? {
                        Some(v) => out.push(v),
                        None => {
                            out.push(0);
                            nulls
                                .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                                .unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Decimal128 {
                    values: out.freeze(),
                    precision: out_p,
                    scale: out_s,
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            (DataType::Decimal(_, in_s), arg) => {
                let slice = flat_decimal_slice(arg, n)?;
                let out_p = self.cfg.out_p.unwrap_or(38);
                let out_s = self.cfg.out_s.unwrap_or(0);
                let mut out = MutableBuffer::<i128>::with_capacity(n);
                let mut nulls: Option<MutableBitmap> = None;
                for i in 0..n {
                    match round_decimal_i128(slice.get(i), *in_s, scale, out_p, out_s, mode)? {
                        Some(v) => out.push(v),
                        None => {
                            out.push(0);
                            nulls
                                .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                                .unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Decimal128 {
                    values: out.freeze(),
                    precision: out_p,
                    scale: out_s,
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            (_, other) => Err(UdfFatalError::ContractViolation(format!(
                "spark.ceil/floor expected flat {:?}, got {}",
                self.input_type,
                other.data_type()
            ))
            .into()),
        }
    }
}

// ---------------------------------------------------------------------------
// spark.bin@1
// ---------------------------------------------------------------------------

struct SparkBinUdf;

impl ScalarUdf for SparkBinUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "bin", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.bin expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let resolved = match arg {
            DataType::Int64 | DataType::Float32 | DataType::Float64 | DataType::Decimal(..) => {
                arg.clone()
            }
            _ => DataType::Int64,
        };
        Ok(ResolvedSignature {
            argument_types: vec![resolved],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload("spark.bin expects 1 argument".into()).into());
        };
        if !matches!(
            arg,
            DataType::Int64 | DataType::Float32 | DataType::Float64 | DataType::Decimal(..)
        ) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.bin unsupported input type ({arg:?})"
            ))
            .into());
        }
        let facts = UdfFacts {
            return_type: DataType::Utf8,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkBinBound {
                input_type: arg.clone(),
            }),
        ))
    }
}

struct SparkBinBound {
    input_type: DataType,
}

impl BoundUdf for SparkBinBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkBinState {
            input_type: self.input_type.clone(),
        }))
    }
}

struct SparkBinState {
    input_type: DataType,
}

impl UdfState for SparkBinState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = StringViewBuilder::with_capacity(n);
        let mut push_val = |v: i64| {
            let s = format!("{:b}", v as u64);
            out.append_str(&s);
        };
        match (&self.input_type, &batch.args()[0]) {
            (DataType::Int64, Vector::Flat(FlatVector::Int64 { values, .. })) => {
                for &v in &values[..n] {
                    push_val(v);
                }
            }
            (DataType::Float32, Vector::Flat(FlatVector::Float32 { values, .. })) => {
                for &v in &values[..n] {
                    push_val(v as i64);
                }
            }
            (DataType::Float64, Vector::Flat(FlatVector::Float64 { values, .. })) => {
                for &v in &values[..n] {
                    push_val(v as i64);
                }
            }
            (DataType::Decimal(_, s), arg) => {
                let slice = flat_decimal_slice(arg, n)?;
                let div = POW10_I128[(*s).max(0) as usize];
                for i in 0..n {
                    push_val((slice.get(i) / div) as i64);
                }
            }
            (_, other) => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "spark.bin expected flat {:?}, got {}",
                    self.input_type,
                    other.data_type()
                ))
                .into());
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.conv@1 — exact port of Spark NumberConverter.convert
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvPayload {
    pub ansi: bool,
}

impl ConvPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize conv payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self { ansi: true });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid conv payload: {e}"))
    }
}

fn spark_conv(
    input: &str,
    from_base: i32,
    to_base: i32,
    ansi: bool,
) -> Result<Option<String>, UdfValueError> {
    if !(2..=36).contains(&from_base) {
        return Ok(None);
    }
    let abs_to = to_base.unsigned_abs();
    if !(2..=36).contains(&abs_to) {
        return Ok(None);
    }
    // Spark UTF8String.trim() strips ASCII space (0x20).
    let trimmed = input.trim_matches(' ').as_bytes();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let (mut negative, first) = if trimmed[0] == b'-' {
        (true, 1usize)
    } else {
        (false, 0usize)
    };

    let radix = from_base as u64;
    let mut v: u64 = 0;
    let mut overflowed = false;
    for &b in &trimmed[first..] {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'z' => (b - b'a' + 10) as u32,
            b'A'..=b'Z' => (b - b'A' + 10) as u32,
            _ => break,
        };
        if digit >= from_base as u32 {
            break;
        }
        let d = u64::from(digit);
        // Exact equivalent of Spark NumberConverter.encode unsigned 64-bit overflow check:
        // triggers if `v > (u64::MAX - d) / radix` OR if `(v as i64) < 0` before multiplying.
        if (v as i64) < 0 || v > (u64::MAX - d) / radix {
            if ansi {
                return Err(arithmetic_overflow_error("Overflow in function conv()"));
            }
            v = u64::MAX; // -1L unsigned
            overflowed = true;
            break;
        }
        v = v * radix + d;
    }
    let _ = overflowed;

    let mut signed_v = v as i64;
    if negative && to_base > 0 {
        if signed_v < 0 {
            signed_v = -1;
        } else {
            signed_v = signed_v.wrapping_neg();
        }
    }
    if to_base < 0 && signed_v < 0 {
        signed_v = signed_v.wrapping_neg();
        negative = true;
    }

    let mut tmp = signed_v as u64;
    let to_radix = u64::from(abs_to);
    let mut buf = [0u8; 66];
    let mut idx = buf.len();
    if tmp == 0 {
        idx -= 1;
        buf[idx] = b'0';
    } else {
        while tmp != 0 {
            let rem = (tmp % to_radix) as u8;
            idx -= 1;
            buf[idx] = if rem < 10 {
                b'0' + rem
            } else {
                b'A' + (rem - 10)
            };
            tmp /= to_radix;
        }
    }
    if negative && to_base < 0 {
        idx -= 1;
        buf[idx] = b'-';
    }
    let s = std::str::from_utf8(&buf[idx..]).unwrap_or_default().to_owned();
    Ok(Some(s))
}

struct SparkConvUdf;

impl ScalarUdf for SparkConvUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "conv", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [s, from, to] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.conv expects 3 arguments, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let _ = (s, from, to);
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Int32, DataType::Int32],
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
        let cfg = ConvPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Utf8,
            volatility: Volatility::Immutable,
            fallibility: if cfg.ansi {
                Fallibility::Fallible
            } else {
                Fallibility::Infallible
            },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkConvBound { ansi: cfg.ansi })))
    }
}

struct SparkConvBound {
    ansi: bool,
}

impl BoundUdf for SparkConvBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkConvState { ansi: self.ansi }))
    }
}

struct SparkConvState {
    ansi: bool,
}

impl UdfState for SparkConvState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 {
            views, buffers, ..
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "spark.conv expected flat Utf8".into(),
            )
            .into());
        };
        let Vector::Flat(FlatVector::Int32 {
            values: from_vals, ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation(
                "spark.conv expected flat Int32 fromBase".into(),
            )
            .into());
        };
        let Vector::Flat(FlatVector::Int32 {
            values: to_vals, ..
        }) = &batch.args()[2]
        else {
            return Err(UdfFatalError::ContractViolation(
                "spark.conv expected flat Int32 toBase".into(),
            )
            .into());
        };

        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            let s = views[i].as_str(buffers);
            match spark_conv(s, from_vals[i], to_vals[i], self.ansi)? {
                Some(res) => out.append_str(&res),
                None => out.append_null(),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.width_bucket@1
// ---------------------------------------------------------------------------

struct SparkWidthBucketUdf;

impl ScalarUdf for SparkWidthBucketUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "width_bucket", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        width_bucket_signature(req.argument_types).map_err(UdfValueError::InvalidArgument)?;
        Ok(ResolvedSignature { argument_types: req.argument_types.to_vec() })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let interval =
            width_bucket_signature(arg_types).map_err(UdfFatalError::InvalidPayload)?;
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload(
                "spark.width_bucket expects empty payload".into(),
            )
            .into());
        }
        let facts = UdfFacts {
            return_type: DataType::Int64,
            volatility: Volatility::Immutable,
            // Only the interval form refuses a row (see `width_bucket`).
            fallibility: if interval { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkWidthBucketBound { interval })))
    }
}

/// The one accepted physical signature: the value and both bounds share one type, DOUBLE or an
/// interval's months (`Int32`) or microseconds (`Int64`), and the bucket count is `Int64`.
/// Spark reads an interval operand through `Number.doubleValue()`, so the kernel takes the
/// physical integers as they are. Returns whether the operands are intervals.
fn width_bucket_signature(arg_types: &[DataType]) -> Result<bool, String> {
    match arg_types {
        [v @ (DataType::Float64 | DataType::Int32 | DataType::Int64), min, max, DataType::Int64]
            if v == min && v == max =>
        {
            Ok(*v != DataType::Float64)
        }
        _ => Err(format!(
            "spark.width_bucket expects three DOUBLE or same-family interval operands and a \
             BIGINT bucket count, got {arg_types:?}"
        )),
    }
}

/// Spark `WidthBucket.computeBucketNumber`. `Ok(None)` is SQL NULL.
///
/// `(numBucket.toDouble * ratio).toLong + 1` wraps to `Long.MinValue` once the product
/// reaches 2^63, which binary64 rounding can produce for an in-range interval. Spark returns
/// that negative bucket; the DOUBLE form reproduces it, and the interval form refuses the row.
fn width_bucket(v: f64, min: f64, max: f64, nb: i64, interval: bool) -> Result<Option<i64>, UdfError> {
    if nb <= 0 || nb == i64::MAX || v.is_nan() || min == max || !min.is_finite() || !max.is_finite() {
        return Ok(None);
    }
    let lower = min.min(max);
    let upper = min.max(max);
    let scaled = if min < max {
        if v < lower {
            return Ok(Some(0));
        } else if v >= upper {
            return Ok(Some(nb.wrapping_add(1)));
        }
        ((nb as f64) * (v - lower) / (upper - lower)) as i64
    } else {
        if v > upper {
            return Ok(Some(0));
        } else if v <= lower {
            return Ok(Some(nb.wrapping_add(1)));
        }
        ((nb as f64) * (upper - v) / (upper - lower)) as i64
    };
    if interval {
        scaled.checked_add(1).map(Some).ok_or_else(|| {
            super::complex::refusal_error("U-overflow", "width_bucket on interval overflows BIGINT").into()
        })
    } else {
        Ok(Some(scaled.wrapping_add(1)))
    }
}

struct SparkWidthBucketBound {
    interval: bool,
}

impl BoundUdf for SparkWidthBucketBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkWidthBucketState { interval: self.interval }))
    }
}

struct SparkWidthBucketState {
    interval: bool,
}

impl UdfState for SparkWidthBucketState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vals = DoubleOperand::new(&batch.args()[0]).ok_or_else(|| DoubleOperand::bad("spark.width_bucket value"))?;
        let mins = DoubleOperand::new(&batch.args()[1]).ok_or_else(|| DoubleOperand::bad("spark.width_bucket min"))?;
        let maxs = DoubleOperand::new(&batch.args()[2]).ok_or_else(|| DoubleOperand::bad("spark.width_bucket max"))?;
        let Vector::Flat(FlatVector::Int64 { values: nbuck, .. }) = &batch.args()[3] else {
            return Err(UdfFatalError::ContractViolation(
                "spark.width_bucket expected Int64 numBucket".into(),
            )
            .into());
        };

        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            match width_bucket(vals.get(i), mins.get(i), maxs.get(i), nbuck[i], self.interval)? {
                Some(b) => out.push(b),
                None => {
                    out.push(0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

/// A DOUBLE operand, or an interval's physical months (`Int32`) or microseconds (`Int64`)
/// read the way Java's `Number.doubleValue()` reads them (round to nearest, ties to even).
enum DoubleOperand<'a> {
    F64(&'a [f64]),
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl<'a> DoubleOperand<'a> {
    fn new(v: &'a Vector) -> Option<Self> {
        match v {
            Vector::Flat(FlatVector::Float64 { values, .. }) => Some(Self::F64(values)),
            Vector::Flat(FlatVector::Int32 { values, .. }) => Some(Self::I32(values)),
            Vector::Flat(FlatVector::Int64 { values, .. }) => Some(Self::I64(values)),
            _ => None,
        }
    }

    fn bad(what: &str) -> UdfError {
        UdfFatalError::ContractViolation(format!("{what} expected flat Float64, Int32 or Int64")).into()
    }

    #[inline]
    fn get(&self, i: usize) -> f64 {
        match self {
            Self::F64(v) => v[i],
            Self::I32(v) => f64::from(v[i]),
            Self::I64(v) => v[i] as f64,
        }
    }
}

// ---------------------------------------------------------------------------
// spark.signum@1
// ---------------------------------------------------------------------------

/// Java `Math.signum(double)`: NaN and either zero come back unchanged. Rust's `f64::signum`
/// differs on zero, where it returns `±1.0`.
#[inline]
pub fn java_signum(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        v
    }
}

struct SparkSignumUdf;

impl ScalarUdf for SparkSignumUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "signum", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        match req.argument_types {
            [ty @ (DataType::Float64 | DataType::Int32 | DataType::Int64)] => {
                Ok(ResolvedSignature { argument_types: vec![ty.clone()] })
            }
            _ => Err(UdfValueError::InvalidArgument(
                "spark.signum expects 1 DOUBLE or interval argument".into(),
            )
            .into()),
        }
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if !matches!(arg_types, [DataType::Float64 | DataType::Int32 | DataType::Int64]) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.signum expects 1 DOUBLE or interval argument, got {arg_types:?}"
            ))
            .into());
        }
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload("spark.signum expects empty payload".into()).into());
        }
        let facts = UdfFacts {
            return_type: DataType::Float64,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkSignumBound)))
    }
}

struct SparkSignumBound;

impl BoundUdf for SparkSignumBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkSignumState))
    }
}

struct SparkSignumState;

impl UdfState for SparkSignumState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let input = DoubleOperand::new(&batch.args()[0]).ok_or_else(|| DoubleOperand::bad("spark.signum"))?;
        let mut out = MutableBuffer::<f64>::with_capacity(n);
        for i in 0..n {
            out.push(java_signum(input.get(i)));
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.sec@1 / spark.csc@1 / spark.cot@1
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrigRecipKind {
    Sec,
    Csc,
    Cot,
}

impl TrigRecipKind {
    fn name(self) -> &'static str {
        match self {
            Self::Sec => "sec",
            Self::Csc => "csc",
            Self::Cot => "cot",
        }
    }
}

struct SparkTrigRecipUdf {
    kind: TrigRecipKind,
}

impl ScalarUdf for SparkTrigRecipUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, self.kind.name(), KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.{} expects 1 argument, got {}",
                self.kind.name(),
                req.argument_types.len()
            ))
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Float64],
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
        let name = self.kind.name();
        if arg_types != [DataType::Float64] {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{name} expects 1 DOUBLE argument, got {arg_types:?}"
            ))
            .into());
        }
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload(format!("spark.{name} expects empty payload")).into());
        }
        let facts = UdfFacts {
            return_type: DataType::Float64,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkTrigRecipBound { kind: self.kind })))
    }
}

struct SparkTrigRecipBound {
    kind: TrigRecipKind,
}

impl BoundUdf for SparkTrigRecipBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTrigRecipState { kind: self.kind }))
    }
}

struct SparkTrigRecipState {
    kind: TrigRecipKind,
}

/// Sun fdlibm `__kernel_tan` on `|x| <= pi/4`, matching Java `StrictMath.tan` bit-for-bit.
fn fdlibm_k_tan(mut x: f64, mut y: f64, odd: i32) -> f64 {
    const T: [f64; 13] = [
        3.33333333333334091986e-01,
        1.33333333333201242699e-01,
        5.39682539762260521377e-02,
        2.18694882948595424599e-02,
        8.86323982359930005737e-03,
        3.59207910759131235356e-03,
        1.45620945432529025516e-03,
        5.88041240820264096874e-04,
        2.46463134818469906812e-04,
        7.81794442939557092300e-05,
        7.14072491382608190305e-05,
        -1.85586374855275456654e-05,
        2.59073051863633712884e-05,
    ];
    const PIO4: f64 = 7.85398163397448278999e-01;
    const PIO4_LO: f64 = 3.06161699786838301793e-17;
    let hx = (x.to_bits() >> 32) as u32;
    let big = (hx & 0x7fff_ffff) >= 0x3FE5_9428;
    if big {
        let sign = hx >> 31;
        if sign != 0 {
            x = -x;
            y = -y;
        }
        x = (PIO4 - x) + (PIO4_LO - y);
        y = 0.0;
    }
    let z = x * x;
    let w = z * z;
    let r = T[1] + w * (T[3] + w * (T[5] + w * (T[7] + w * (T[9] + w * T[11]))));
    let v = z * (T[2] + w * (T[4] + w * (T[6] + w * (T[8] + w * (T[10] + w * T[12])))));
    let s = z * x;
    let r = y + z * (s * (r + v) + y) + s * T[0];
    let w = x + r;
    if big {
        let sign = hx >> 31;
        let s = 1.0 - 2.0 * f64::from(odd);
        let v = s - 2.0 * (x + (r - w * w / (w + s)));
        return if sign != 0 { -v } else { v };
    }
    if odd == 0 {
        return w;
    }
    let zero_low = |v: f64| f64::from_bits(v.to_bits() & 0xFFFF_FFFF_0000_0000);
    let w0 = zero_low(w);
    let v = r - (w0 - x);
    let a = -1.0 / w;
    let a0 = zero_low(a);
    a0 + a * (1.0 + a0 * w0 + a0 * v)
}

fn fdlibm_tan(x: f64) -> f64 {
    const PIO4: f64 = 7.85398163397448278999e-01;
    const PIO2_1: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
    const PIO2_1T: f64 = f64::from_bits(0x3DD0_B461_1A62_6331);
    const PIO2_2: f64 = f64::from_bits(0x3DD0_B461_1A60_0000);
    const PIO2_2T: f64 = f64::from_bits(0x3BA3_198A_2E03_7073);
    const PIO2_3: f64 = f64::from_bits(0x3BA3_198A_2E00_0000);
    const PIO2_3T: f64 = f64::from_bits(0x397B_839A_2520_49C1);
    let ax = x.abs();
    if ax == 0.0 || !ax.is_finite() {
        return x.tan();
    }
    if ax <= PIO4 {
        fdlibm_k_tan(x, 0.0, 0)
    } else if ax <= 3.0 * PIO4 {
        // Exact fdlibm `__ieee754_rem_pio2` 3-piece reduction near pi/2.
        let hx = (ax.to_bits() >> 32) as u32;
        let z = ax - PIO2_1;
        let (y0, y1) = if (hx & 0x000f_ffff) != 0x0009_21fb {
            let y0 = z - PIO2_1T;
            let y1 = (z - y0) - PIO2_1T;
            (y0, y1)
        } else {
            let z = z - PIO2_2;
            let y0 = z - PIO2_2T;
            let y1 = (z - y0) - PIO2_2T;
            if ((y0.to_bits() >> 32) as u32 & 0x7fff_ffff) < 0x3C90_0000 {
                let z = z - PIO2_3;
                let y0 = z - PIO2_3T;
                let y1 = (z - y0) - PIO2_3T;
                (y0, y1)
            } else {
                (y0, y1)
            }
        };
        let t = fdlibm_k_tan(y0, y1, 1);
        if x.is_sign_negative() { -t } else { t }
    } else {
        x.tan()
    }
}

impl UdfState for SparkTrigRecipState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Float64 { values, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation(format!(
                "spark.{} expected flat Float64",
                self.kind.name()
            ))
            .into());
        };
        let mut out = MutableBuffer::<f64>::with_capacity(n);
        match self.kind {
            TrigRecipKind::Sec => {
                for &v in &values[..n] {
                    out.push(1.0 / v.cos());
                }
            }
            TrigRecipKind::Csc => {
                for &v in &values[..n] {
                    out.push(1.0 / v.sin());
                }
            }
            TrigRecipKind::Cot => {
                for &v in &values[..n] {
                    out.push(1.0 / fdlibm_tan(v));
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}
