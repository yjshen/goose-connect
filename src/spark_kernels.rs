//! Startup-loaded native Rust Spark scalar kernels and aggregate UDAFs
//! registered with GooseDB's [`UdfRegistryBuilder`].
//!
//! All kernels are vectorized over dense flat batches, carry zero SQL template
//! or `DECIMAL(38,0)` widening overhead, and surface exact Spark error metadata
//! through GooseDB's structured [`UserErrorDetail`] channel.

use std::cmp::Ordering;
use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    AggregateFacts, AggregateUdf, BoundAggregate, BoundUdf, DriverContext, EvalContext,
    FunctionError, FunctionId, GroupsAccumulator, NullHandling, ResolveRequest, ResolvedSignature,
    ScalarBatch, ScalarUdf, StateField, UdfArg, UdfError, UdfFacts, UdfFatalError, UdfRegistry,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{ExternalScalarRef, Fallibility, Volatility};
use goose_plan::PlanType;
use goose_types::DataType;
use goose_value::ScalarValue;
use goose_vector::{
    AlignedBuffer, FlatVector, MutableBitmap, MutableBuffer, SelectivityVector, Vector,
};
use serde::{Deserialize, Serialize};

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind, substitute_template};

/// Namespace shared by all Spark scalar kernels and UDAFs.
pub const SPARK_NAMESPACE: &str = "spark";

/// Wire version of all Gate P0/P1 Spark kernels.
pub const KERNEL_VERSION: u32 = 1;

/// Maximum unscaled magnitude `10^p - 1` for `Decimal(p, s)` with `p` in `0..=38`.
const MAX_DECIMAL_U128: [u128; 39] = {
    let mut table = [0u128; 39];
    let mut pow = 1u128;
    let mut i = 1;
    while i <= 38 {
        pow *= 10;
        table[i] = pow - 1;
        i += 1;
    }
    table
};

/// Powers of 10 `10^k` for `k` in `0..=38`.
const POW10_I128: [i128; 39] = {
    let mut table = [1i128; 39];
    let mut pow = 1i128;
    let mut i = 1;
    while i <= 38 {
        pow *= 10;
        table[i] = pow;
        i += 1;
    }
    table
};

/// Serializable payload for `spark.raise_error@1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaiseErrorPayload {
    pub error_class: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sqlstate: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception_kind: Option<String>,
    pub message: String,
    #[serde(default)]
    pub parameters: Vec<(String, String)>,
    /// Positional parameter names populated from runtime arguments on active row 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dynamic_param_names: Vec<String>,
    /// Return type requested by the enclosing expression (for example inside `CASE`).
    /// Defaults to `PlanType::Int64` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_type: Option<PlanType>,
}

impl RaiseErrorPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let bytes =
            serde_json::to_vec(self).map_err(|e| format!("serialize raise_error payload: {e}"))?;
        if bytes.len() > ExternalScalarRef::MAX_PAYLOAD_BYTES {
            return Err(format!(
                "raise_error payload size {} exceeds maximum {}",
                bytes.len(),
                ExternalScalarRef::MAX_PAYLOAD_BYTES
            ));
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid raise_error payload: {e}"))
    }
}

/// Evaluation mode carried in `spark.sum@1` and `spark.avg@1` aggregate payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparkAggMode {
    Ansi,
    Legacy,
    Try,
}

/// Serializable payload for `spark.sum@1` and `spark.avg@1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkAggPayload {
    pub mode: SparkAggMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_precision: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_scale: Option<i8>,
}

impl SparkAggPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let bytes = serde_json::to_vec(self).map_err(|e| format!("serialize agg payload: {e}"))?;
        if bytes.len() > ExternalScalarRef::MAX_PAYLOAD_BYTES {
            return Err(format!(
                "aggregate payload size {} exceeds maximum {}",
                bytes.len(),
                ExternalScalarRef::MAX_PAYLOAD_BYTES
            ));
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self {
                mode: SparkAggMode::Ansi,
                out_precision: None,
                out_scale: None,
            });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid aggregate payload: {e}"))
    }
}

/// Registers all Gate P0/P1 Spark scalar kernels and UDAFs on `builder`.
pub fn register_spark_kernels(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(RaiseErrorUdf))?;
    builder.register_scalar(Arc::new(SparkNegUdf))?;

    for kind in [
        ArithKind::Add,
        ArithKind::Sub,
        ArithKind::Mul,
        ArithKind::Div,
        ArithKind::IntDiv,
        ArithKind::Mod,
        ArithKind::TryAdd,
        ArithKind::TrySub,
        ArithKind::TryMul,
        ArithKind::TryDiv,
        ArithKind::TryIntDiv,
        ArithKind::TryMod,
    ] {
        builder.register_scalar(Arc::new(SparkArithUdf { kind }))?;
    }

    builder.register_aggregate(Arc::new(SparkSumUdf))?;
    builder.register_aggregate(Arc::new(SparkAvgUdf))?;
    Ok(())
}

/// Builds an immutable startup [`UdfRegistry`] preloaded with all Spark kernels and UDAFs.
pub fn spark_udf_registry() -> Arc<UdfRegistry> {
    let mut builder = UdfRegistry::builder();
    register_spark_kernels(&mut builder).expect("Spark kernel registration must succeed");
    Arc::new(builder.build())
}

// ---------------------------------------------------------------------------
// Exact 512-bit unsigned integer helpers for Spark Decimal arithmetic
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct U512([u64; 8]);

impl U512 {
    const ZERO: Self = Self([0; 8]);
    const ONE: Self = Self([1, 0, 0, 0, 0, 0, 0, 0]);

    #[inline]
    fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0, 0, 0, 0, 0, 0])
    }

    #[inline]
    fn to_u128(self) -> Option<u128> {
        if self.0[2..].iter().any(|&w| w != 0) {
            return None;
        }
        Some(u128::from(self.0[0]) | (u128::from(self.0[1]) << 64))
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    fn cmp_val(self, other: Self) -> Ordering {
        for i in (0..8).rev() {
            match self.0[i].cmp(&other.0[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn add(self, other: Self) -> Self {
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..8 {
            let sum = u128::from(self.0[i]) + u128::from(other.0[i]) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        Self(out)
    }

    fn sub(self, other: Self) -> Self {
        let mut out = [0u64; 8];
        let mut borrow = 0u128;
        for i in 0..8 {
            let a = u128::from(self.0[i]);
            let b = u128::from(other.0[i]) + borrow;
            if a >= b {
                out[i] = (a - b) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + a - b) as u64;
                borrow = 1;
            }
        }
        Self(out)
    }

    fn mul_u64(self, rhs: u64) -> Self {
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        let rhs = u128::from(rhs);
        for i in 0..8 {
            let prod = u128::from(self.0[i]) * rhs + carry;
            out[i] = prod as u64;
            carry = prod >> 64;
        }
        Self(out)
    }

    fn mul_u128(self, rhs: u128) -> Self {
        let lo = rhs as u64;
        let hi = (rhs >> 64) as u64;
        let p_lo = self.mul_u64(lo);
        if hi == 0 {
            return p_lo;
        }
        let p_hi = self.mul_u64(hi);
        let mut shifted = [0u64; 8];
        shifted[1..8].copy_from_slice(&p_hi.0[0..7]);
        p_lo.add(Self(shifted))
    }

    fn mul_pow10(mut self, mut exp: u32) -> Self {
        const TEN_19: u64 = 10_000_000_000_000_000_000;
        while exp >= 19 {
            self = self.mul_u64(TEN_19);
            exp -= 19;
        }
        if exp > 0 {
            self = self.mul_u64(10u64.pow(exp));
        }
        self
    }

    fn pow10(exp: u32) -> Self {
        Self::ONE.mul_pow10(exp)
    }

    #[inline]
    fn bit_len(self) -> usize {
        for i in (0..8).rev() {
            if self.0[i] != 0 {
                return i * 64 + (64 - self.0[i].leading_zeros() as usize);
            }
        }
        0
    }

    #[inline]
    fn bit(self, idx: usize) -> u64 {
        (self.0[idx / 64] >> (idx % 64)) & 1
    }

    #[inline]
    fn set_bit(&mut self, idx: usize) {
        self.0[idx / 64] |= 1u64 << (idx % 64);
    }

    #[inline]
    fn shl1(self) -> Self {
        let mut out = [0u64; 8];
        let mut carry = 0u64;
        for i in 0..8 {
            out[i] = (self.0[i] << 1) | carry;
            carry = self.0[i] >> 63;
        }
        Self(out)
    }

    fn div_rem(self, divisor: Self) -> (Self, Self) {
        debug_assert!(!divisor.is_zero());
        if self.cmp_val(divisor) == Ordering::Less {
            return (Self::ZERO, self);
        }
        let mut q = Self::ZERO;
        let mut r = Self::ZERO;
        let bits = self.bit_len();
        for bit_idx in (0..bits).rev() {
            r = r.shl1();
            r.0[0] |= self.bit(bit_idx);
            if r.cmp_val(divisor) != Ordering::Less {
                r = r.sub(divisor);
                q.set_bit(bit_idx);
            }
        }
        (q, r)
    }

    /// Exact unsigned quotient `num / den` with Java `RoundingMode.HALF_UP`
    /// (round away from zero on exact half ties: `2 * rem >= den`).
    fn div_round_half_up(num: Self, den: Self) -> Self {
        let (q, r) = num.div_rem(den);
        if r.shl1().cmp_val(den) != Ordering::Less {
            q.add(Self::ONE)
        } else {
            q
        }
    }

    fn to_decimal_string(mut self, neg: bool, scale: i8) -> String {
        if self.is_zero() {
            return decimal_str_param(0, scale);
        }
        let base = Self::from_u128(1_000_000_000);
        let mut chunks = Vec::new();
        while !self.is_zero() {
            let (q, r) = self.div_rem(base);
            chunks.push(r.to_u128().expect("remainder < 1e9") as u32);
            self = q;
        }
        let mut digits = String::new();
        if let Some(&top) = chunks.last() {
            digits.push_str(&top.to_string());
            for &chunk in chunks[..chunks.len() - 1].iter().rev() {
                use std::fmt::Write;
                let _ = write!(&mut digits, "{chunk:09}");
            }
        }
        if scale <= 0 {
            let zeros = "0".repeat(scale.unsigned_abs() as usize);
            return format!("{}{digits}{zeros}", if neg { "-" } else { "" });
        }
        let s = scale as usize;
        if digits.len() <= s {
            let pad = "0".repeat(s + 1 - digits.len());
            digits = format!("{pad}{digits}");
        }
        let (i, f) = digits.split_at(digits.len() - s);
        format!("{}{i}.{f}", if neg { "-" } else { "" })
    }
}

/// Spark `DecimalPrecision.adjustPrecisionScale` with `allowPrecisionLoss = true`.
#[inline]
fn adjust_precision_scale(p: i32, s: i32) -> (u8, i8) {
    if p <= 38 {
        (p as u8, s as i8)
    } else {
        let int_digits = p - s;
        let min_scale = s.min(6);
        (38, (38 - int_digits).max(min_scale) as i8)
    }
}

fn decimal_arith_output_type(kind: ArithKind, p1: u8, s1: i8, p2: u8, s2: i8) -> Option<(u8, i8)> {
    let (p1, s1, p2, s2) = (i32::from(p1), i32::from(s1), i32::from(p2), i32::from(s2));
    match kind {
        ArithKind::Add | ArithKind::TryAdd | ArithKind::Sub | ArithKind::TrySub => {
            let s = s1.max(s2);
            let p = (p1 - s1).max(p2 - s2) + s + 1;
            Some(adjust_precision_scale(p, s))
        }
        ArithKind::Mul | ArithKind::TryMul => Some(adjust_precision_scale(p1 + p2 + 1, s1 + s2)),
        ArithKind::Div | ArithKind::TryDiv => {
            let s = 6.max(s1 + p2 + 1);
            let p = p1 - s1 + s2 + s;
            Some(adjust_precision_scale(p, s))
        }
        ArithKind::Mod | ArithKind::TryMod => {
            let s = s1.max(s2);
            let p = (p1 - s1).min(p2 - s2) + s;
            Some(adjust_precision_scale(p, s))
        }
        ArithKind::IntDiv | ArithKind::TryIntDiv => None,
    }
}

#[inline]
fn apply_sign_checked(mag: u128, neg: bool, limit: u128) -> Option<i128> {
    if mag > limit {
        return None;
    }
    let val = mag as i128;
    Some(if neg && val != 0 { -val } else { val })
}

#[inline]
fn decimal_add_sub(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    is_sub: bool,
    out_p: u8,
    out_s: i8,
) -> Option<i128> {
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let max_s = s1.max(s2);

    // Fast path: no rounding down and operands fit in i128 at common scale.
    if out_s == max_s {
        let sa = if max_s == s1 {
            Some(a)
        } else {
            a.checked_mul(POW10_I128[(max_s - s1) as usize])
        };
        let sb = if max_s == s2 {
            Some(b)
        } else {
            b.checked_mul(POW10_I128[(max_s - s2) as usize])
        };
        if let (Some(la), Some(rb)) = (sa, sb) {
            let res = if is_sub {
                la.checked_sub(rb)
            } else {
                la.checked_add(rb)
            };
            if let Some(v) = res {
                return (v.unsigned_abs() <= limit).then_some(v);
            }
            return None;
        }
    }

    // General exact path in U512 (handles precision loss rounding and wide scaling).
    let a_neg = a < 0;
    let b_neg = if is_sub { b > 0 } else { b < 0 };
    let a_mag = U512::from_u128(a.unsigned_abs()).mul_pow10((max_s - s1) as u32);
    let b_mag = U512::from_u128(b.unsigned_abs()).mul_pow10((max_s - s2) as u32);
    let (res_neg, mut res_mag) = if a_neg == b_neg {
        (a_neg, a_mag.add(b_mag))
    } else {
        match a_mag.cmp_val(b_mag) {
            Ordering::Equal => return Some(0),
            Ordering::Greater => (a_neg, a_mag.sub(b_mag)),
            Ordering::Less => (b_neg, b_mag.sub(a_mag)),
        }
    };
    if max_s > out_s {
        let den = U512::pow10((max_s - out_s) as u32);
        res_mag = U512::div_round_half_up(res_mag, den);
    } else if out_s > max_s {
        res_mag = res_mag.mul_pow10((out_s - max_s) as u32);
    }
    let mag = res_mag.to_u128()?;
    apply_sign_checked(mag, res_neg, limit)
}

#[inline]
fn decimal_mul(a: i128, s1: i8, b: i128, s2: i8, out_p: u8, out_s: i8) -> Option<i128> {
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let raw_s = i32::from(s1) + i32::from(s2);
    let target_s = i32::from(out_s);

    // Hot path (covers all TPC-H Q1/Q6 multiplications): zero scale reduction.
    if raw_s == target_s {
        let prod = a.checked_mul(b)?;
        return (prod.unsigned_abs() <= limit).then_some(prod);
    }

    if a == 0 || b == 0 {
        return Some(0);
    }
    let neg = (a < 0) ^ (b < 0);
    let prod = U512::from_u128(a.unsigned_abs()).mul_u128(b.unsigned_abs());
    let scaled = if raw_s > target_s {
        let den = U512::pow10((raw_s - target_s) as u32);
        U512::div_round_half_up(prod, den)
    } else {
        prod.mul_pow10((target_s - raw_s) as u32)
    };
    let mag = scaled.to_u128()?;
    apply_sign_checked(mag, neg, limit)
}

#[inline]
fn decimal_div(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    out_p: u8,
    out_s: i8,
) -> Result<Option<i128>, ()> {
    if b == 0 {
        return Err(());
    }
    if a == 0 {
        return Ok(Some(0));
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let neg = (a < 0) ^ (b < 0);
    let shift = i32::from(out_s) + i32::from(s2) - i32::from(s1);
    let (num, den) = if shift >= 0 {
        (
            U512::from_u128(a.unsigned_abs()).mul_pow10(shift as u32),
            U512::from_u128(b.unsigned_abs()),
        )
    } else {
        (
            U512::from_u128(a.unsigned_abs()),
            U512::from_u128(b.unsigned_abs()).mul_pow10((-shift) as u32),
        )
    };
    let q = U512::div_round_half_up(num, den);
    Ok(q.to_u128()
        .and_then(|mag| apply_sign_checked(mag, neg, limit)))
}

#[inline]
fn decimal_mod(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    out_p: u8,
    out_s: i8,
) -> Result<Option<i128>, ()> {
    if b == 0 {
        return Err(());
    }
    if a == 0 {
        return Ok(Some(0));
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let max_s = s1.max(s2);
    let a_mag = U512::from_u128(a.unsigned_abs()).mul_pow10((max_s - s1) as u32);
    let b_mag = U512::from_u128(b.unsigned_abs()).mul_pow10((max_s - s2) as u32);
    let (_, mut rem) = a_mag.div_rem(b_mag);
    if max_s > out_s {
        rem = U512::div_round_half_up(rem, U512::pow10((max_s - out_s) as u32));
    }
    Ok(rem
        .to_u128()
        .and_then(|mag| apply_sign_checked(mag, a < 0, limit)))
}

/// Exact `Decimal` division `(sum * 10^scale_diff) / count` with `HALF_UP` rounding
/// for `spark.avg` over `Decimal(p, s)`.
#[inline]
fn decimal_avg_div(sum: i128, count: i64, scale_diff: u32, out_p: u8) -> Option<i128> {
    debug_assert!(count > 0);
    if sum == 0 {
        return Some(0);
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let neg = sum < 0;
    let abs_sum = sum.unsigned_abs();
    let count_u128 = count as u128;

    // Fast path when `abs_sum * 10^scale_diff` fits in u128.
    let scale_mul = 10u128.pow(scale_diff);
    if let Some(scaled) = abs_sum.checked_mul(scale_mul) {
        let mut q = scaled / count_u128;
        let r = scaled % count_u128;
        if r >= count_u128 - r {
            q += 1;
        }
        return apply_sign_checked(q, neg, limit);
    }

    let num = U512::from_u128(abs_sum).mul_pow10(scale_diff);
    let den = U512::from_u128(count_u128);
    let q = U512::div_round_half_up(num, den).to_u128()?;
    apply_sign_checked(q, neg, limit)
}

// ---------------------------------------------------------------------------
// Spark structured overflow error builders
// ---------------------------------------------------------------------------

fn spark_agg_overflow_error(alternative_func: &str) -> UdfValueError {
    let alt = format!(" Use '{alternative_func}' to tolerate overflow and return NULL instead.");
    let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
        .error(vec!["overflow".into(), alt, ANSI.into()]);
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

// ---------------------------------------------------------------------------
// Vector extraction helpers (handles Flat Decimal128, Flat Int64 narrow
// decimal, Constant, and Dictionary layouts cleanly)
// ---------------------------------------------------------------------------

fn flat_decimal_slice<'a>(v: &'a Vector, n: usize) -> Result<DecimalSlice<'a>, UdfError> {
    match v {
        Vector::Flat(FlatVector::Decimal128 { values, .. }) => Ok(DecimalSlice::I128(&values[..n])),
        Vector::Flat(FlatVector::Int64 { values, .. }) => Ok(DecimalSlice::I64(&values[..n])),
        _ => Err(UdfFatalError::ContractViolation(format!(
            "expected flat Decimal128 or narrow Int64 argument, got {}",
            v.data_type()
        ))
        .into()),
    }
}

enum DecimalSlice<'a> {
    I128(&'a [i128]),
    I64(&'a [i64]),
}

impl DecimalSlice<'_> {
    #[inline(always)]
    fn get(&self, i: usize) -> i128 {
        match self {
            Self::I128(s) => s[i],
            Self::I64(s) => i128::from(s[i]),
        }
    }
}

#[inline]
fn bool_flat_vector(vals: &[bool]) -> Vector {
    let mut bm = MutableBitmap::new_all_unset(vals.len());
    for (i, &b) in vals.iter().enumerate() {
        if b {
            bm.set(i);
        }
    }
    Vector::Flat(FlatVector::Boolean {
        values: bm.freeze(),
        nulls: None,
    })
}

#[inline]
fn read_bool_at(v: &Vector, row: usize) -> bool {
    match v {
        Vector::Flat(FlatVector::Boolean { values, .. }) => values.is_set(row),
        Vector::Constant(c) => matches!(c.value(), ScalarValue::Boolean(true)),
        _ => matches!(v.get_scalar(row), ScalarValue::Boolean(true)),
    }
}

#[inline]
fn read_i64_at(v: &Vector, row: usize) -> Option<i64> {
    match v {
        Vector::Flat(FlatVector::Int64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row])
            }
        }
        Vector::Flat(FlatVector::Int32 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(i64::from(values[row]))
            }
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Int64(x) => Some(x),
            ScalarValue::Int32(x) => Some(i64::from(x)),
            ScalarValue::Int16(x) => Some(i64::from(x)),
            ScalarValue::Int8(x) => Some(i64::from(x)),
            ScalarValue::Null(_) => None,
            _ => None,
        },
    }
}

#[inline]
fn read_f64_at(v: &Vector, row: usize) -> Option<f64> {
    match v {
        Vector::Flat(FlatVector::Float64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row])
            }
        }
        Vector::Flat(FlatVector::Float32 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(f64::from(values[row]))
            }
        }
        Vector::Flat(FlatVector::Int64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row] as f64)
            }
        }
        Vector::Flat(FlatVector::Int32 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(f64::from(values[row]))
            }
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Float64(x) => Some(x),
            ScalarValue::Float32(x) => Some(f64::from(x)),
            ScalarValue::Int64(x) => Some(x as f64),
            ScalarValue::Int32(x) => Some(f64::from(x)),
            ScalarValue::Int16(x) => Some(f64::from(x)),
            ScalarValue::Int8(x) => Some(f64::from(x)),
            ScalarValue::Null(_) => None,
            _ => None,
        },
    }
}

#[inline]
fn read_decimal_at(v: &Vector, row: usize) -> Option<i128> {
    match v {
        Vector::Flat(FlatVector::Decimal128 { values, nulls, .. }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row])
            }
        }
        Vector::Flat(FlatVector::Int64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(i128::from(values[row]))
            }
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Decimal128(x, _, _) => Some(x),
            ScalarValue::Int64(x) => Some(i128::from(x)),
            ScalarValue::Null(_) => None,
            _ => None,
        },
    }
}

// ---------------------------------------------------------------------------
// spark.raise_error@1
// ---------------------------------------------------------------------------

struct RaiseErrorUdf;

impl ScalarUdf for RaiseErrorUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "raise_error", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() > 16 {
            return Err(UdfValueError::InvalidArgument(
                "spark.raise_error accepts at most 16 arguments".into(),
            )
            .into());
        }
        let argument_types: Vec<DataType> = req
            .argument_types
            .iter()
            .map(|ty| match ty {
                DataType::Null => DataType::Utf8,
                other => other.clone(),
            })
            .collect();
        if !ExternalScalarRef::valid_signature(&argument_types) {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.raise_error unsupported argument types: {argument_types:?}"
            ))
            .into());
        }
        Ok(ResolvedSignature { argument_types })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let default = RaiseErrorPayload {
            error_class: "USER_RAISED_EXCEPTION".into(),
            sqlstate: Some("P0001".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            message: "<errorMessage>".into(),
            parameters: Vec::new(),
            dynamic_param_names: vec!["errorMessage".into()],
            return_type: Some(PlanType::Int64),
        };
        default
            .encode()
            .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let spec = RaiseErrorPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if spec.dynamic_param_names.len() > arg_types.len() {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.raise_error dynamic_param_names len {} exceeds argument count {}",
                spec.dynamic_param_names.len(),
                arg_types.len()
            ))
            .into());
        }
        let return_type = match &spec.return_type {
            Some(pt) => pt
                .to_ir()
                .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e.message)))?,
            None => DataType::Int64,
        };
        if !ExternalScalarRef::primitive(&return_type) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.raise_error return type {return_type} is not a primitive type"
            ))
            .into());
        }
        let static_detail = UserErrorDetail {
            error_class: spec.error_class.clone(),
            sqlstate: spec.sqlstate.clone(),
            exception_kind: spec.exception_kind.clone(),
            parameters: spec.parameters.clone(),
        };
        static_detail
            .validate()
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e.into())))?;

        let facts = UdfFacts {
            return_type: return_type.clone(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((facts, Arc::new(RaiseErrorBound { spec, return_type })))
    }
}

struct RaiseErrorBound {
    spec: RaiseErrorPayload,
    return_type: DataType,
}

impl BoundUdf for RaiseErrorBound {
    fn create_state(&self, _context: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(RaiseErrorState {
            spec: self.spec.clone(),
            return_type: self.return_type.clone(),
        }))
    }
}

struct RaiseErrorState {
    spec: RaiseErrorPayload,
    return_type: DataType,
}

/// Maximum byte budget per formatted runtime error parameter (well below
/// GooseDB's 4096-byte total `UserErrorDetail` parameter cap).
const MAX_RAISE_PARAM_BYTES: usize = 512;

fn truncate_utf8_param(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let limit = max_bytes.saturating_sub(3);
    let cut = value.floor_char_boundary(limit);
    let mut out = String::with_capacity(cut + 3);
    out.push_str(&value[..cut]);
    out.push_str("...");
    out
}

fn quote_str_param(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn decimal_str_param(v: i128, scale: i8) -> String {
    if scale <= 0 {
        return if v == 0 {
            "0".into()
        } else {
            format!("{v}{}", "0".repeat(scale.unsigned_abs() as usize))
        };
    }
    let neg = v < 0;
    let digits = v.unsigned_abs().to_string();
    let s = scale as usize;
    let digits = format!("{digits:0>width$}", width = s + 1);
    let (i, f) = digits.split_at(digits.len() - s);
    format!("{}{i}.{f}", if neg { "-" } else { "" })
}

/// Formats and safely bounds a Spark error parameter value (quoting `"expression"`
/// for `CAST_INVALID_INPUT` and truncating safely on UTF-8 char boundaries).
pub fn format_raise_param(name: &str, value: &str, is_null: bool) -> String {
    if is_null {
        return "NULL".into();
    }
    if name == "expression" {
        let mut raw = truncate_utf8_param(value, MAX_RAISE_PARAM_BYTES.saturating_sub(2));
        let mut quoted = quote_str_param(&raw);
        while quoted.len() > MAX_RAISE_PARAM_BYTES {
            let next_len = raw.len().saturating_sub(4).min(raw.len() / 2);
            let cut = raw.floor_char_boundary(next_len);
            raw.truncate(cut);
            raw.push_str("...");
            quoted = quote_str_param(&raw);
        }
        quoted
    } else {
        truncate_utf8_param(value, MAX_RAISE_PARAM_BYTES)
    }
}

fn scalar_to_param_string(val: &ScalarValue) -> String {
    match val {
        ScalarValue::Null(_) => "NULL".into(),
        ScalarValue::Utf8(s) => s.clone(),
        ScalarValue::Boolean(b) => b.to_string(),
        ScalarValue::Int8(v) => v.to_string(),
        ScalarValue::Int16(v) => v.to_string(),
        ScalarValue::Int32(v) => v.to_string(),
        ScalarValue::Int64(v) => v.to_string(),
        ScalarValue::UInt8(v) => v.to_string(),
        ScalarValue::UInt16(v) => v.to_string(),
        ScalarValue::UInt32(v) => v.to_string(),
        ScalarValue::UInt64(v) => v.to_string(),
        ScalarValue::Float32(v) => v.to_string(),
        ScalarValue::Float64(v) => v.to_string(),
        ScalarValue::Decimal128(v, _, s) => decimal_str_param(*v, *s),
        other => other.to_string(),
    }
}

impl UdfState for RaiseErrorState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _context: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        if batch.is_empty() {
            return Ok(Vector::new_null(self.return_type.clone(), 0));
        }
        let mut parameters = self.spec.parameters.clone();
        for (idx, name) in self.spec.dynamic_param_names.iter().enumerate() {
            let val = batch.args()[idx].get_scalar(0);
            let is_null = matches!(val, ScalarValue::Null(_));
            let raw = scalar_to_param_string(&val);
            let rendered = format_raise_param(name, &raw, is_null);
            if let Some((_, existing)) = parameters.iter_mut().find(|(k, _)| k == name) {
                *existing = rendered;
            } else {
                parameters.push((name.clone(), rendered));
            }
        }
        // Enforce GooseDB's 4096-byte total parameter cap defensively on UTF-8 char boundaries.
        while parameters.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>() > 4096 {
            let Some((_, longest)) = parameters
                .iter_mut()
                .max_by_key(|(_, v)| v.len())
                .filter(|(_, v)| v.len() > 3)
            else {
                break;
            };
            let target = longest.len() / 2;
            *longest = truncate_utf8_param(longest, target.max(3));
        }
        let rendered_msg = if self.spec.dynamic_param_names.is_empty() {
            self.spec.message.clone()
        } else {
            substitute_template(&self.spec.message, &parameters)
        };
        let detail = UserErrorDetail {
            error_class: self.spec.error_class.clone(),
            sqlstate: self.spec.sqlstate.clone(),
            exception_kind: self.spec.exception_kind.clone(),
            parameters,
        };
        if let Err(err) = detail.validate() {
            return Err(UdfFatalError::ContractViolation(err.into()).into());
        }
        let full_message = if rendered_msg.starts_with('[') {
            rendered_msg
        } else {
            format!("[{}] {rendered_msg}", detail.error_class)
        };
        Err(UdfValueError::Structured {
            code: ErrorCode::UserError,
            message: full_message,
            detail,
        }
        .into())
    }
}

// ---------------------------------------------------------------------------
// spark.neg@1 — ANSI unary minus for Int8/Int16/Int32/Int64 (alternative = "")
// ---------------------------------------------------------------------------

fn neg_overflow_error() -> UdfValueError {
    let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
        .error(vec!["overflow".into(), String::new(), ANSI.into()]);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NegType {
    Int8,
    Int16,
    Int32,
    Int64,
}

impl NegType {
    fn from_data_type(ty: &DataType) -> Option<Self> {
        match ty {
            DataType::Int8 => Some(Self::Int8),
            DataType::Int16 => Some(Self::Int16),
            DataType::Int32 => Some(Self::Int32),
            DataType::Int64 => Some(Self::Int64),
            _ => None,
        }
    }

    const fn return_type(self) -> DataType {
        match self {
            Self::Int8 => DataType::Int8,
            Self::Int16 => DataType::Int16,
            Self::Int32 => DataType::Int32,
            Self::Int64 => DataType::Int64,
        }
    }
}

struct SparkNegUdf;

impl ScalarUdf for SparkNegUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "neg", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.neg expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Null => DataType::Int64,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => arg.clone(),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.neg does not support ({other})"
                ))
                .into());
            }
        };
        Ok(ResolvedSignature {
            argument_types: vec![target],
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
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.neg expects empty payload, got {} bytes",
                payload.len()
            ))
            .into());
        }
        let [arg] = arg_types else {
            return Err(
                UdfFatalError::InvalidPayload("spark.neg expects 1 argument type".into()).into(),
            );
        };
        let Some(neg_type) = NegType::from_data_type(arg) else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.neg unsupported argument type ({arg})"
            ))
            .into());
        };
        let facts = UdfFacts {
            return_type: neg_type.return_type(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkNegBound { neg_type })))
    }
}

struct SparkNegBound {
    neg_type: NegType,
}

impl BoundUdf for SparkNegBound {
    fn create_state(&self, _context: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkNegState {
            neg_type: self.neg_type,
        }))
    }
}

struct SparkNegState {
    neg_type: NegType,
}

impl UdfState for SparkNegState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _context: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.rows();
        let arg = &batch.args()[0];
        match self.neg_type {
            NegType::Int8 => {
                let Vector::Flat(FlatVector::Int8 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int8 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int8 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
            NegType::Int16 => {
                let Vector::Flat(FlatVector::Int16 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int16 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int16 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
            NegType::Int32 => {
                let Vector::Flat(FlatVector::Int32 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int32 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
            NegType::Int64 => {
                let Vector::Flat(FlatVector::Int64 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int64 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Spark ANSI checked & TRY arithmetic scalar kernels (Int32, Int64, Float, Decimal)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArithKind {
    Add,
    Sub,
    Mul,
    Div,
    IntDiv,
    Mod,
    TryAdd,
    TrySub,
    TryMul,
    TryDiv,
    TryIntDiv,
    TryMod,
}

impl ArithKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::IntDiv => "int_div",
            Self::Mod => "mod",
            Self::TryAdd => "try_add",
            Self::TrySub => "try_sub",
            Self::TryMul => "try_mul",
            Self::TryDiv => "try_div",
            Self::TryIntDiv => "try_int_div",
            Self::TryMod => "try_mod",
        }
    }

    const fn is_try(self) -> bool {
        matches!(
            self,
            Self::TryAdd
                | Self::TrySub
                | Self::TryMul
                | Self::TryDiv
                | Self::TryIntDiv
                | Self::TryMod
        )
    }

    const fn supports_float(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Sub
                | Self::Mul
                | Self::Div
                | Self::TryAdd
                | Self::TrySub
                | Self::TryMul
                | Self::TryDiv
        )
    }

    const fn supports_decimal(self) -> bool {
        !matches!(self, Self::IntDiv | Self::TryIntDiv)
    }

    fn decimal_overflow_error(value: String, out_p: u8, out_s: i8) -> UdfValueError {
        let spark = SparkErrorSite::new(
            "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
            SparkExceptionKind::Arithmetic,
        )
        .error(vec![
            value,
            out_p.to_string(),
            out_s.to_string(),
            ANSI.into(),
        ]);
        UdfValueError::Structured {
            code: ErrorCode::Overflow,
            message: spark.to_string(),
            detail: UserErrorDetail {
                error_class: spark.condition.into_owned(),
                sqlstate: spark.sql_state.map(std::borrow::Cow::into_owned),
                exception_kind: Some(spark.exception_kind.wire_name().to_owned()),
                parameters: spark
                    .params
                    .into_iter()
                    .map(|(k, v)| (k.into_owned(), v))
                    .collect(),
            },
        }
    }

    fn overflow_error(self) -> UdfValueError {
        let (msg, alt) = match self {
            Self::Add => (
                "overflow",
                " Use 'try_add' to tolerate overflow and return NULL instead.",
            ),
            Self::Sub => (
                "overflow",
                " Use 'try_subtract' to tolerate overflow and return NULL instead.",
            ),
            Self::Mul => (
                "overflow",
                " Use 'try_multiply' to tolerate overflow and return NULL instead.",
            ),
            Self::Div | Self::IntDiv => (
                "Overflow in integral divide",
                " Use 'try_divide' to tolerate overflow and return NULL instead.",
            ),
            _ => ("overflow", ""),
        };
        let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
            .error(vec![msg.into(), alt.into(), ANSI.into()]);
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

    fn divide_by_zero_error(self) -> UdfValueError {
        let condition = if matches!(self, Self::Mod) {
            "REMAINDER_BY_ZERO"
        } else {
            "DIVIDE_BY_ZERO"
        };
        let spark = SparkErrorSite::new(condition, SparkExceptionKind::Arithmetic)
            .error(vec![ANSI.into()]);
        UdfValueError::Structured {
            code: ErrorCode::DivisionByZero,
            message: spark.to_string(),
            detail: UserErrorDetail {
                error_class: condition.into(),
                sqlstate: Some("22012".into()),
                exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
                parameters: spark
                    .params
                    .into_iter()
                    .map(|(k, v)| (k.into_owned(), v))
                    .collect(),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArithType {
    Int32,
    Int64,
    Float32,
    Float64,
    Decimal {
        lhs_p: u8,
        lhs_s: i8,
        rhs_p: u8,
        rhs_s: i8,
        out_p: u8,
        out_s: i8,
    },
}

impl ArithType {
    fn from_pair(kind: ArithKind, lhs: &DataType, rhs: &DataType) -> Option<Self> {
        match (lhs, rhs) {
            (DataType::Int32, DataType::Int32) => Some(Self::Int32),
            (DataType::Int64, DataType::Int64) => Some(Self::Int64),
            (DataType::Float32, DataType::Float32) if kind.supports_float() => Some(Self::Float32),
            (DataType::Float64, DataType::Float64) if kind.supports_float() => Some(Self::Float64),
            (DataType::Decimal(p1, s1), DataType::Decimal(p2, s2)) if kind.supports_decimal() => {
                let (out_p, out_s) = decimal_arith_output_type(kind, *p1, *s1, *p2, *s2)?;
                Some(Self::Decimal {
                    lhs_p: *p1,
                    lhs_s: *s1,
                    rhs_p: *p2,
                    rhs_s: *s2,
                    out_p,
                    out_s,
                })
            }
            _ => None,
        }
    }

    const fn return_type(self) -> DataType {
        match self {
            Self::Int32 => DataType::Int32,
            Self::Int64 => DataType::Int64,
            Self::Float32 => DataType::Float32,
            Self::Float64 => DataType::Float64,
            Self::Decimal { out_p, out_s, .. } => DataType::Decimal(out_p, out_s),
        }
    }
}

fn integral_to_decimal_type(ty: &DataType) -> Option<DataType> {
    match ty {
        DataType::Int8 => Some(DataType::Decimal(3, 0)),
        DataType::Int16 => Some(DataType::Decimal(5, 0)),
        DataType::Int32 => Some(DataType::Decimal(10, 0)),
        DataType::Int64 => Some(DataType::Decimal(20, 0)),
        DataType::Decimal(p, s) => Some(DataType::Decimal(*p, *s)),
        _ => None,
    }
}

struct SparkArithUdf {
    kind: ArithKind,
}

impl ScalarUdf for SparkArithUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, self.kind.name(), KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [lhs, rhs] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.{} expects 2 arguments, got {}",
                self.kind.name(),
                req.argument_types.len()
            ))
            .into());
        };

        // Decimal path: preserve operand (p1, s1) and (p2, s2), coercing integral peers via
        // Spark's DecimalType.forType rules.
        if self.kind.supports_decimal()
            && (matches!(lhs, DataType::Decimal(..)) || matches!(rhs, DataType::Decimal(..)))
        {
            let resolved_lhs = match lhs {
                DataType::Null => rhs.clone(),
                other => integral_to_decimal_type(other).ok_or_else(|| {
                    UdfValueError::InvalidCast(format!(
                        "spark.{} does not support ({lhs}, {rhs})",
                        self.kind.name()
                    ))
                })?,
            };
            let resolved_rhs = match rhs {
                DataType::Null => lhs.clone(),
                other => integral_to_decimal_type(other).ok_or_else(|| {
                    UdfValueError::InvalidCast(format!(
                        "spark.{} does not support ({lhs}, {rhs})",
                        self.kind.name()
                    ))
                })?,
            };
            return Ok(ResolvedSignature {
                argument_types: vec![resolved_lhs, resolved_rhs],
            });
        }

        let allow_float = self.kind.supports_float();
        let target = match (lhs, rhs) {
            (DataType::Null, DataType::Null) => Some(DataType::Int64),
            (DataType::Null, b) | (b, DataType::Null) => match b {
                DataType::Int32 | DataType::Int64 => Some(b.clone()),
                DataType::Float32 | DataType::Float64 if allow_float => Some(b.clone()),
                _ => None,
            },
            (DataType::Int32, DataType::Int32) => Some(DataType::Int32),
            (DataType::Int64, DataType::Int64)
            | (DataType::Int32, DataType::Int64)
            | (DataType::Int64, DataType::Int32) => Some(DataType::Int64),
            (DataType::Float32, DataType::Float32) if allow_float => Some(DataType::Float32),
            (DataType::Float64, DataType::Float64)
            | (DataType::Float32, DataType::Float64)
            | (DataType::Float64, DataType::Float32)
                if allow_float =>
            {
                Some(DataType::Float64)
            }
            _ => None,
        };
        let Some(dt) = target else {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.{} does not support ({lhs}, {rhs})",
                self.kind.name()
            ))
            .into());
        };
        Ok(ResolvedSignature {
            argument_types: vec![dt.clone(), dt],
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
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} expects empty payload, got {} bytes",
                self.kind.name(),
                payload.len()
            ))
            .into());
        }
        let [lhs, rhs] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} expects 2 argument types",
                self.kind.name()
            ))
            .into());
        };
        let Some(arith_type) = ArithType::from_pair(self.kind, lhs, rhs) else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} unsupported argument types ({lhs}, {rhs})",
                self.kind.name()
            ))
            .into());
        };
        let is_try = self.kind.is_try();
        let infallible_narrow_decimal = matches!(
            arith_type,
            ArithType::Decimal { out_p, .. }
                if out_p < 38
                    && matches!(self.kind, ArithKind::Add | ArithKind::Sub | ArithKind::Mul)
        );
        let facts = UdfFacts {
            return_type: arith_type.return_type(),
            volatility: Volatility::Immutable,
            fallibility: if is_try || infallible_narrow_decimal {
                Fallibility::Infallible
            } else {
                Fallibility::Fallible
            },
            nullable: is_try,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkArithBound {
                kind: self.kind,
                arith_type,
            }),
        ))
    }
}

struct SparkArithBound {
    kind: ArithKind,
    arith_type: ArithType,
}

impl BoundUdf for SparkArithBound {
    fn create_state(&self, _context: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArithState {
            kind: self.kind,
            arith_type: self.arith_type,
        }))
    }
}

struct SparkArithState {
    kind: ArithKind,
    arith_type: ArithType,
}

impl UdfState for SparkArithState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _context: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.rows();
        let lhs_vec = &batch.args()[0];
        let rhs_vec = &batch.args()[1];
        match self.arith_type {
            ArithType::Int32 => {
                let (
                    Vector::Flat(FlatVector::Int32 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Int32 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int32 arguments".into(),
                    )
                    .into());
                };
                eval_i32(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Int64 => {
                let (
                    Vector::Flat(FlatVector::Int64 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Int64 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int64 arguments".into(),
                    )
                    .into());
                };
                eval_i64(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Float32 => {
                let (
                    Vector::Flat(FlatVector::Float32 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Float32 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Float32 arguments".into(),
                    )
                    .into());
                };
                eval_f32(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Float64 => {
                let (
                    Vector::Flat(FlatVector::Float64 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Float64 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Float64 arguments".into(),
                    )
                    .into());
                };
                eval_f64(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Decimal {
                lhs_s,
                rhs_s,
                out_p,
                out_s,
                ..
            } => {
                let lhs = flat_decimal_slice(lhs_vec, n)?;
                let rhs = flat_decimal_slice(rhs_vec, n)?;
                eval_decimal(self.kind, lhs, lhs_s, rhs, rhs_s, out_p, out_s, n)
            }
        }
    }
}

fn eval_i32(kind: ArithKind, lhs: &[i32], rhs: &[i32]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    if !kind.is_try() {
        for i in 0..n {
            let (a, b) = (lhs[i], rhs[i]);
            let v = match kind {
                ArithKind::Add => a.checked_add(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Sub => a.checked_sub(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Mul => a.checked_mul(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Div | ArithKind::IntDiv => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_div(b).ok_or_else(|| kind.overflow_error())?
                }
                ArithKind::Mod => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_rem(b).unwrap_or(0)
                }
                _ => unreachable!(),
            };
            out.push(v);
        }
        return Ok(Vector::Flat(FlatVector::Int32 {
            values: AlignedBuffer::from_slice(&out),
            nulls: None,
        }));
    }

    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        let res = match kind {
            ArithKind::TryAdd => a.checked_add(b),
            ArithKind::TrySub => a.checked_sub(b),
            ArithKind::TryMul => a.checked_mul(b),
            ArithKind::TryDiv | ArithKind::TryIntDiv => a.checked_div(b),
            ArithKind::TryMod => {
                if b == 0 {
                    None
                } else {
                    Some(a.checked_rem(b).unwrap_or(0))
                }
            }
            _ => unreachable!(),
        };
        match res {
            Some(v) => out.push(v),
            None => {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
    }
    Ok(Vector::Flat(FlatVector::Int32 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

fn eval_i64(kind: ArithKind, lhs: &[i64], rhs: &[i64]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    if !kind.is_try() {
        for i in 0..n {
            let (a, b) = (lhs[i], rhs[i]);
            let v = match kind {
                ArithKind::Add => a.checked_add(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Sub => a.checked_sub(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Mul => a.checked_mul(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Div | ArithKind::IntDiv => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_div(b).ok_or_else(|| kind.overflow_error())?
                }
                ArithKind::Mod => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_rem(b).unwrap_or(0)
                }
                _ => unreachable!(),
            };
            out.push(v);
        }
        return Ok(Vector::Flat(FlatVector::Int64 {
            values: AlignedBuffer::from_slice(&out),
            nulls: None,
        }));
    }

    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        let res = match kind {
            ArithKind::TryAdd => a.checked_add(b),
            ArithKind::TrySub => a.checked_sub(b),
            ArithKind::TryMul => a.checked_mul(b),
            ArithKind::TryDiv | ArithKind::TryIntDiv => a.checked_div(b),
            ArithKind::TryMod => {
                if b == 0 {
                    None
                } else {
                    Some(a.checked_rem(b).unwrap_or(0))
                }
            }
            _ => unreachable!(),
        };
        match res {
            Some(v) => out.push(v),
            None => {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
    }
    Ok(Vector::Flat(FlatVector::Int64 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

fn eval_f32(kind: ArithKind, lhs: &[f32], rhs: &[f32]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        match kind {
            ArithKind::Add | ArithKind::TryAdd => out.push(a + b),
            ArithKind::Sub | ArithKind::TrySub => out.push(a - b),
            ArithKind::Mul | ArithKind::TryMul => out.push(a * b),
            ArithKind::Div => {
                if b == 0.0 {
                    return Err(kind.divide_by_zero_error().into());
                }
                out.push(a / b);
            }
            ArithKind::TryDiv => {
                if b == 0.0 {
                    out.push(0.0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                } else {
                    out.push(a / b);
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(Vector::Flat(FlatVector::Float32 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

fn eval_f64(kind: ArithKind, lhs: &[f64], rhs: &[f64]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        match kind {
            ArithKind::Add | ArithKind::TryAdd => out.push(a + b),
            ArithKind::Sub | ArithKind::TrySub => out.push(a - b),
            ArithKind::Mul | ArithKind::TryMul => out.push(a * b),
            ArithKind::Div => {
                if b == 0.0 {
                    return Err(kind.divide_by_zero_error().into());
                }
                out.push(a / b);
            }
            ArithKind::TryDiv => {
                if b == 0.0 {
                    out.push(0.0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                } else {
                    out.push(a / b);
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(Vector::Flat(FlatVector::Float64 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

#[allow(clippy::too_many_arguments)]
fn eval_decimal(
    kind: ArithKind,
    lhs: DecimalSlice<'_>,
    lhs_s: i8,
    rhs: DecimalSlice<'_>,
    rhs_s: i8,
    out_p: u8,
    out_s: i8,
    n: usize,
) -> Result<Vector, UdfError> {
    let mut out = MutableBuffer::<i128>::with_capacity(n);
    let limit = MAX_DECIMAL_U128[out_p as usize];

    if !kind.is_try() {
        // Fast hoisted paths for the common zero-scale-reduction cases (covers TPC-H Q1/Q6).
        if matches!(kind, ArithKind::Mul)
            && i32::from(lhs_s) + i32::from(rhs_s) == i32::from(out_s)
        {
            for i in 0..n {
                let a = lhs.get(i);
                let b = rhs.get(i);
                let prod = a
                    .checked_mul(b)
                    .filter(|v| v.unsigned_abs() <= limit)
                    .ok_or_else(|| {
                        let approx = format!(
                            "{} * {}",
                            decimal_str_param(a, lhs_s),
                            decimal_str_param(b, rhs_s)
                        );
                        ArithKind::decimal_overflow_error(approx, out_p, out_s)
                    })?;
                out.push(prod);
            }
            return Ok(Vector::Flat(FlatVector::Decimal128 {
                values: out.freeze(),
                precision: out_p,
                scale: out_s,
                nulls: None,
            }));
        }
        if matches!(kind, ArithKind::Add | ArithKind::Sub) && out_s == lhs_s.max(rhs_s) {
            let mul_a = POW10_I128[(out_s - lhs_s) as usize];
            let mul_b = POW10_I128[(out_s - rhs_s) as usize];
            let is_sub = matches!(kind, ArithKind::Sub);
            for i in 0..n {
                let raw_a = lhs.get(i);
                let raw_b = rhs.get(i);
                let sa = if mul_a == 1 {
                    Some(raw_a)
                } else {
                    raw_a.checked_mul(mul_a)
                };
                let sb = if mul_b == 1 {
                    Some(raw_b)
                } else {
                    raw_b.checked_mul(mul_b)
                };
                let v = match (sa, sb) {
                    (Some(a), Some(b)) => {
                        let r = if is_sub { a.checked_sub(b) } else { a.checked_add(b) };
                        r.filter(|x| x.unsigned_abs() <= limit)
                    }
                    _ => decimal_add_sub(raw_a, lhs_s, raw_b, rhs_s, is_sub, out_p, out_s),
                }
                .ok_or_else(|| {
                    let op = if is_sub { "-" } else { "+" };
                    let approx = format!(
                        "{} {op} {}",
                        decimal_str_param(raw_a, lhs_s),
                        decimal_str_param(raw_b, rhs_s)
                    );
                    ArithKind::decimal_overflow_error(approx, out_p, out_s)
                })?;
                out.push(v);
            }
            return Ok(Vector::Flat(FlatVector::Decimal128 {
                values: out.freeze(),
                precision: out_p,
                scale: out_s,
                nulls: None,
            }));
        }

        for i in 0..n {
            let a = lhs.get(i);
            let b = rhs.get(i);
            let dec_ovf = |op: &str| {
                ArithKind::decimal_overflow_error(
                    format!(
                        "{} {op} {}",
                        decimal_str_param(a, lhs_s),
                        decimal_str_param(b, rhs_s)
                    ),
                    out_p,
                    out_s,
                )
            };
            let v = match kind {
                ArithKind::Add => decimal_add_sub(a, lhs_s, b, rhs_s, false, out_p, out_s)
                    .ok_or_else(|| dec_ovf("+"))?,
                ArithKind::Sub => decimal_add_sub(a, lhs_s, b, rhs_s, true, out_p, out_s)
                    .ok_or_else(|| dec_ovf("-"))?,
                ArithKind::Mul => decimal_mul(a, lhs_s, b, rhs_s, out_p, out_s)
                    .ok_or_else(|| dec_ovf("*"))?,
                ArithKind::Div => match decimal_div(a, lhs_s, b, rhs_s, out_p, out_s) {
                    Ok(Some(v)) => v,
                    Ok(None) => return Err(dec_ovf("/").into()),
                    Err(()) => return Err(kind.divide_by_zero_error().into()),
                },
                ArithKind::Mod => match decimal_mod(a, lhs_s, b, rhs_s, out_p, out_s) {
                    Ok(Some(v)) => v,
                    Ok(None) => return Err(dec_ovf("%").into()),
                    Err(()) => return Err(kind.divide_by_zero_error().into()),
                },
                _ => unreachable!(),
            };
            out.push(v);
        }
        return Ok(Vector::Flat(FlatVector::Decimal128 {
            values: out.freeze(),
            precision: out_p,
            scale: out_s,
            nulls: None,
        }));
    }

    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let a = lhs.get(i);
        let b = rhs.get(i);
        let res = match kind {
            ArithKind::TryAdd => decimal_add_sub(a, lhs_s, b, rhs_s, false, out_p, out_s),
            ArithKind::TrySub => decimal_add_sub(a, lhs_s, b, rhs_s, true, out_p, out_s),
            ArithKind::TryMul => decimal_mul(a, lhs_s, b, rhs_s, out_p, out_s),
            ArithKind::TryDiv => decimal_div(a, lhs_s, b, rhs_s, out_p, out_s).ok().flatten(),
            ArithKind::TryMod => decimal_mod(a, lhs_s, b, rhs_s, out_p, out_s).ok().flatten(),
            _ => unreachable!(),
        };
        match res {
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

// ---------------------------------------------------------------------------
// spark.sum@1 AggregateUdf
// ---------------------------------------------------------------------------

struct SparkSumUdf;

impl AggregateUdf for SparkSumUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "sum", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.sum expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 | DataType::Null => {
                DataType::Int64
            }
            DataType::Float32 | DataType::Float64 => DataType::Float64,
            DataType::Decimal(p, s) => DataType::Decimal(*p, *s),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.sum does not support input type {other}"
                ))
                .into());
            }
        };
        Ok(ResolvedSignature {
            argument_types: vec![target],
        })
    }

    fn bind(&self, args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let (out_precision, out_scale) = match args.first().map(|a| &a.data_type) {
            Some(DataType::Decimal(p, s)) => (Some((*p).saturating_add(10).min(38)), Some(*s)),
            _ => (None, None),
        };
        SparkAggPayload {
            mode: SparkAggMode::Ansi,
            out_precision,
            out_scale,
        }
        .encode()
        .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        let spec = SparkAggPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.sum expects 1 argument type, got {}",
                arg_types.len()
            ))
            .into());
        };

        match arg {
            DataType::Int32 | DataType::Int64 => {
                let mut state_fields = vec![
                    StateField {
                        name: "sum".into(),
                        data_type: DataType::Int64,
                        nullable: false,
                    },
                    StateField {
                        name: "has_val".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    },
                ];
                if spec.mode == SparkAggMode::Try {
                    state_fields.push(StateField {
                        name: "overflowed".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    });
                }
                let facts = AggregateFacts {
                    return_type: DataType::Int64,
                    nullable: true,
                    state_fields,
                    bytes_per_group: 16,
                };
                Ok((facts, Arc::new(SparkSumI64Bound { mode: spec.mode })))
            }
            DataType::Float64 => {
                let facts = AggregateFacts {
                    return_type: DataType::Float64,
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Float64,
                            nullable: false,
                        },
                        StateField {
                            name: "has_val".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 16,
                };
                Ok((facts, Arc::new(SparkSumF64Bound)))
            }
            DataType::Decimal(p, s) => {
                let out_p = (*p).saturating_add(10).min(38);
                let out_s = *s;
                if let Some(req_p) = spec.out_precision
                    && req_p != out_p
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.sum decimal out_precision {req_p} does not match expected {out_p}"
                    ))
                    .into());
                }
                if let Some(req_s) = spec.out_scale
                    && req_s != out_s
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.sum decimal out_scale {req_s} does not match expected {out_s}"
                    ))
                    .into());
                }
                let facts = AggregateFacts {
                    return_type: DataType::Decimal(out_p, out_s),
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Decimal(38, *s),
                            nullable: false,
                        },
                        StateField {
                            name: "has_val".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                        StateField {
                            name: "overflowed".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 32,
                };
                Ok((
                    facts,
                    Arc::new(SparkSumDecimalBound {
                        mode: spec.mode,
                        in_scale: *s,
                        out_precision: out_p,
                        out_scale: out_s,
                    }),
                ))
            }
            other => Err(UdfFatalError::InvalidPayload(format!(
                "spark.sum unsupported argument type {other}"
            ))
            .into()),
        }
    }
}

struct SparkSumI64Bound {
    mode: SparkAggMode,
}

impl BoundAggregate for SparkSumI64Bound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkSumI64Acc {
            mode: self.mode,
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct SparkSumI64Acc {
    mode: SparkAggMode,
    sums: Vec<i64>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}

impl SparkSumI64Acc {
    #[inline]
    fn add_one(&mut self, g: usize, v: i64) -> Result<(), UdfError> {
        self.has_val[g] = true;
        match self.mode {
            SparkAggMode::Ansi => {
                self.sums[g] = self.sums[g]
                    .checked_add(v)
                    .ok_or_else(|| spark_agg_overflow_error("try_sum"))?;
            }
            SparkAggMode::Legacy => {
                self.sums[g] = self.sums[g].wrapping_add(v);
            }
            SparkAggMode::Try => {
                if !self.overflowed[g] {
                    match self.sums[g].checked_add(v) {
                        Some(s) => self.sums[g] = s,
                        None => {
                            self.overflowed[g] = true;
                            self.sums[g] = 0;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl GroupsAccumulator for SparkSumI64Acc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.has_val.resize(total_groups, false);
        if self.mode == SparkAggMode::Try {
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
        let input = args[0];
        if let Vector::Flat(FlatVector::Int64 { values, nulls }) = input {
            let vals = values.as_slice();
            match (active, nulls) {
                (None, None) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        self.add_one(gid as usize, vals[row])?;
                    }
                }
                (Some(mask), None) => {
                    for row in mask.iter_selected() {
                        self.add_one(group_ids[row] as usize, vals[row])?;
                    }
                }
                (None, Some(nb)) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        if nb.is_set(row) {
                            self.add_one(gid as usize, vals[row])?;
                        }
                    }
                }
                (Some(mask), Some(nb)) => {
                    for row in mask.iter_selected() {
                        if nb.is_set(row) {
                            self.add_one(group_ids[row] as usize, vals[row])?;
                        }
                    }
                }
            }
            return Ok(());
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_i64_at(input, row) {
                self.add_one(gid as usize, v)?;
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
        let sums = states[0];
        let has_vals = states[1];
        let overflows = (self.mode == SparkAggMode::Try).then(|| states[2]);

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let hv = read_bool_at(has_vals, row);
            let ov = overflows.is_some_and(|o| read_bool_at(o, row));
            if !hv && !ov {
                continue;
            }
            let g = gid as usize;
            let s = read_i64_at(sums, row).unwrap_or(0);
            if ov {
                self.has_val[g] = true;
                self.overflowed[g] = true;
                self.sums[g] = 0;
            } else {
                self.add_one(g, s)?;
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        let mut out = vec![
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.sums),
                nulls: None,
            }),
            bool_flat_vector(&self.has_val),
        ];
        if self.mode == SparkAggMode::Try {
            out.push(bool_flat_vector(&self.overflowed));
        }
        Ok(out)
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let is_null = !self.has_val[i] || (self.mode == SparkAggMode::Try && self.overflowed[i]);
            if is_null {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: AlignedBuffer::from_slice(&self.sums),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i64>()
            + self.has_val.capacity()
            + self.overflowed.capacity()
    }
}

struct SparkSumF64Bound;

impl BoundAggregate for SparkSumF64Bound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkSumF64Acc {
            sums: Vec::new(),
            has_val: Vec::new(),
        })
    }
}

struct SparkSumF64Acc {
    sums: Vec<f64>,
    has_val: Vec<bool>,
}

impl GroupsAccumulator for SparkSumF64Acc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0.0);
        self.has_val.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        if let Vector::Flat(FlatVector::Float64 { values, nulls }) = input {
            let vals = values.as_slice();
            match (active, nulls) {
                (None, None) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        let g = gid as usize;
                        self.has_val[g] = true;
                        self.sums[g] += vals[row];
                    }
                }
                (Some(mask), None) => {
                    for row in mask.iter_selected() {
                        let g = group_ids[row] as usize;
                        self.has_val[g] = true;
                        self.sums[g] += vals[row];
                    }
                }
                (None, Some(nb)) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        if nb.is_set(row) {
                            let g = gid as usize;
                            self.has_val[g] = true;
                            self.sums[g] += vals[row];
                        }
                    }
                }
                (Some(mask), Some(nb)) => {
                    for row in mask.iter_selected() {
                        if nb.is_set(row) {
                            let g = group_ids[row] as usize;
                            self.has_val[g] = true;
                            self.sums[g] += vals[row];
                        }
                    }
                }
            }
            return Ok(());
        }
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_f64_at(input, row) {
                let g = gid as usize;
                self.has_val[g] = true;
                self.sums[g] += v;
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
        let sums = states[0];
        let has_vals = states[1];
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if !read_bool_at(has_vals, row) {
                continue;
            }
            let g = gid as usize;
            self.has_val[g] = true;
            self.sums[g] += read_f64_at(sums, row).unwrap_or(0.0);
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        Ok(vec![
            Vector::Flat(FlatVector::Float64 {
                values: AlignedBuffer::from_slice(&self.sums),
                nulls: None,
            }),
            bool_flat_vector(&self.has_val),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if !self.has_val[i] {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: AlignedBuffer::from_slice(&self.sums),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<f64>() + self.has_val.capacity()
    }
}

struct SparkSumDecimalBound {
    mode: SparkAggMode,
    in_scale: i8,
    out_precision: u8,
    out_scale: i8,
}

impl BoundAggregate for SparkSumDecimalBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkSumDecimalAcc {
            mode: self.mode,
            in_scale: self.in_scale,
            out_precision: self.out_precision,
            out_scale: self.out_scale,
            limit: MAX_DECIMAL_U128[self.out_precision as usize],
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct SparkSumDecimalAcc {
    mode: SparkAggMode,
    in_scale: i8,
    out_precision: u8,
    out_scale: i8,
    limit: u128,
    sums: Vec<i128>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}

impl SparkSumDecimalAcc {
    #[inline(always)]
    fn add_one(&mut self, g: usize, v: i128) {
        self.has_val[g] = true;
        if !self.overflowed[g] {
            match self.sums[g].checked_add(v) {
                Some(next) if next.unsigned_abs() <= self.limit => self.sums[g] = next,
                _ => {
                    self.overflowed[g] = true;
                    self.sums[g] = 0;
                }
            }
        }
    }
}

impl GroupsAccumulator for SparkSumDecimalAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.has_val.resize(total_groups, false);
        self.overflowed.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        match input {
            Vector::Flat(FlatVector::Decimal128 { values, nulls, .. }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, vals[row]);
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, vals[row]);
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, vals[row]);
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, vals[row]);
                            }
                        }
                    }
                }
                return Ok(());
            }
            Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, i128::from(vals[row]));
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, i128::from(vals[row]));
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                            }
                        }
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_decimal_at(input, row) {
                self.add_one(gid as usize, v);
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
        let sums = states[0];
        let has_vals = states[1];
        let overflows = states[2];

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let hv = read_bool_at(has_vals, row);
            let ov = read_bool_at(overflows, row);
            if !hv && !ov {
                continue;
            }
            let g = gid as usize;
            self.has_val[g] = true;
            if ov || self.overflowed[g] {
                self.overflowed[g] = true;
                self.sums[g] = 0;
            } else if let Some(s) = read_decimal_at(sums, row) {
                self.add_one(g, s);
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        // emit_state NEVER raises; overflowed groups carry sum=0 and overflowed=true.
        Ok(vec![
            Vector::Flat(FlatVector::Decimal128 {
                values: AlignedBuffer::from_slice(&self.sums),
                precision: 38,
                scale: self.in_scale,
                nulls: None,
            }),
            bool_flat_vector(&self.has_val),
            bool_flat_vector(&self.overflowed),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if self.overflowed[i] {
                if self.mode == SparkAggMode::Ansi {
                    return Err(spark_agg_overflow_error("try_sum").into());
                }
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            } else if !self.has_val[i] {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: AlignedBuffer::from_slice(&self.sums),
            precision: self.out_precision,
            scale: self.out_scale,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i128>()
            + self.has_val.capacity()
            + self.overflowed.capacity()
    }
}

// ---------------------------------------------------------------------------
// spark.avg@1 AggregateUdf
// ---------------------------------------------------------------------------

struct SparkAvgUdf;

impl AggregateUdf for SparkAvgUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "avg", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.avg expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Int8 | DataType::Int16 | DataType::Int32 => DataType::Int32,
            DataType::Int64 => DataType::Int64,
            DataType::Float32 | DataType::Float64 | DataType::Null => DataType::Float64,
            DataType::Decimal(p, s) => DataType::Decimal(*p, *s),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.avg does not support input type {other}"
                ))
                .into());
            }
        };
        Ok(ResolvedSignature {
            argument_types: vec![target],
        })
    }

    fn bind(&self, args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let (out_precision, out_scale) = match args.first().map(|a| &a.data_type) {
            Some(DataType::Decimal(p, s)) => (
                Some((*p).saturating_add(4).min(38)),
                Some((*s).saturating_add(4).min(38)),
            ),
            _ => (None, None),
        };
        SparkAggPayload {
            mode: SparkAggMode::Ansi,
            out_precision,
            out_scale,
        }
        .encode()
        .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        let spec = SparkAggPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.avg expects 1 argument type, got {}",
                arg_types.len()
            ))
            .into());
        };

        match arg {
            DataType::Int32 | DataType::Int64 | DataType::Float64 => {
                let facts = AggregateFacts {
                    return_type: DataType::Float64,
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Float64,
                            nullable: false,
                        },
                        StateField {
                            name: "count".into(),
                            data_type: DataType::Int64,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 16,
                };
                Ok((facts, Arc::new(SparkAvgFloatBound)))
            }
            DataType::Decimal(p, s) => {
                let out_p = (*p).saturating_add(4).min(38);
                let out_s = (*s).saturating_add(4).min(38);
                if let Some(req_p) = spec.out_precision
                    && req_p != out_p
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.avg decimal out_precision {req_p} does not match expected {out_p}"
                    ))
                    .into());
                }
                if let Some(req_s) = spec.out_scale
                    && req_s != out_s
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.avg decimal out_scale {req_s} does not match expected {out_s}"
                    ))
                    .into());
                }
                let sum_precision = (*p).saturating_add(10).min(38);
                let facts = AggregateFacts {
                    return_type: DataType::Decimal(out_p, out_s),
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Decimal(38, *s),
                            nullable: false,
                        },
                        StateField {
                            name: "count".into(),
                            data_type: DataType::Int64,
                            nullable: false,
                        },
                        StateField {
                            name: "overflowed".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 32,
                };
                Ok((
                    facts,
                    Arc::new(SparkAvgDecimalBound {
                        mode: spec.mode,
                        in_scale: *s,
                        sum_precision,
                        out_precision: out_p,
                        out_scale: out_s,
                    }),
                ))
            }
            other => Err(UdfFatalError::InvalidPayload(format!(
                "spark.avg unsupported argument type {other}"
            ))
            .into()),
        }
    }
}

struct SparkAvgFloatBound;

impl BoundAggregate for SparkAvgFloatBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkAvgFloatAcc {
            sums: Vec::new(),
            counts: Vec::new(),
        })
    }
}

struct SparkAvgFloatAcc {
    sums: Vec<f64>,
    counts: Vec<i64>,
}

impl GroupsAccumulator for SparkAvgFloatAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0.0);
        self.counts.resize(total_groups, 0);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        if let Vector::Flat(FlatVector::Float64 { values, nulls }) = input {
            let vals = values.as_slice();
            match (active, nulls) {
                (None, None) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        let g = gid as usize;
                        self.sums[g] += vals[row];
                        self.counts[g] += 1;
                    }
                }
                (Some(mask), None) => {
                    for row in mask.iter_selected() {
                        let g = group_ids[row] as usize;
                        self.sums[g] += vals[row];
                        self.counts[g] += 1;
                    }
                }
                (None, Some(nb)) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        if nb.is_set(row) {
                            let g = gid as usize;
                            self.sums[g] += vals[row];
                            self.counts[g] += 1;
                        }
                    }
                }
                (Some(mask), Some(nb)) => {
                    for row in mask.iter_selected() {
                        if nb.is_set(row) {
                            let g = group_ids[row] as usize;
                            self.sums[g] += vals[row];
                            self.counts[g] += 1;
                        }
                    }
                }
            }
            return Ok(());
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_f64_at(input, row) {
                let g = gid as usize;
                self.sums[g] += v;
                self.counts[g] += 1;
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
        let sums = states[0];
        let counts = states[1];
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let c = read_i64_at(counts, row).unwrap_or(0);
            if c == 0 {
                continue;
            }
            let g = gid as usize;
            self.sums[g] += read_f64_at(sums, row).unwrap_or(0.0);
            self.counts[g] += c;
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        Ok(vec![
            Vector::Flat(FlatVector::Float64 {
                values: AlignedBuffer::from_slice(&self.sums),
                nulls: None,
            }),
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.counts),
                nulls: None,
            }),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut out = Vec::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if self.counts[i] == 0 {
                out.push(0.0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            } else {
                out.push(self.sums[i] / self.counts[i] as f64);
            }
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: AlignedBuffer::from_slice(&out),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<f64>() + self.counts.capacity() * size_of::<i64>()
    }
}

struct SparkAvgDecimalBound {
    mode: SparkAggMode,
    in_scale: i8,
    sum_precision: u8,
    out_precision: u8,
    out_scale: i8,
}

impl BoundAggregate for SparkAvgDecimalBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkAvgDecimalAcc {
            mode: self.mode,
            in_scale: self.in_scale,
            out_precision: self.out_precision,
            out_scale: self.out_scale,
            sum_limit: MAX_DECIMAL_U128[self.sum_precision as usize],
            sums: Vec::new(),
            counts: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct SparkAvgDecimalAcc {
    mode: SparkAggMode,
    in_scale: i8,
    out_precision: u8,
    out_scale: i8,
    sum_limit: u128,
    sums: Vec<i128>,
    counts: Vec<i64>,
    overflowed: Vec<bool>,
}

impl SparkAvgDecimalAcc {
    #[inline(always)]
    fn add_one(&mut self, g: usize, v: i128) {
        if let Some(c) = self.counts[g].checked_add(1) {
            self.counts[g] = c;
        } else {
            self.overflowed[g] = true;
            self.sums[g] = 0;
            return;
        }
        if !self.overflowed[g] {
            match self.sums[g].checked_add(v) {
                Some(next) if next.unsigned_abs() <= self.sum_limit => self.sums[g] = next,
                _ => {
                    self.overflowed[g] = true;
                    self.sums[g] = 0;
                }
            }
        }
    }
}

impl GroupsAccumulator for SparkAvgDecimalAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.counts.resize(total_groups, 0);
        self.overflowed.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        match input {
            Vector::Flat(FlatVector::Decimal128 { values, nulls, .. }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, vals[row]);
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, vals[row]);
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, vals[row]);
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, vals[row]);
                            }
                        }
                    }
                }
                return Ok(());
            }
            Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, i128::from(vals[row]));
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, i128::from(vals[row]));
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                            }
                        }
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_decimal_at(input, row) {
                self.add_one(gid as usize, v);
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
        let sums = states[0];
        let counts = states[1];
        let overflows = states[2];

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let c = read_i64_at(counts, row).unwrap_or(0);
            let ov = read_bool_at(overflows, row);
            if c == 0 && !ov {
                continue;
            }
            let g = gid as usize;
            if let Some(next_c) = self.counts[g].checked_add(c) {
                self.counts[g] = next_c;
            } else {
                self.overflowed[g] = true;
                self.sums[g] = 0;
                continue;
            }
            if ov || self.overflowed[g] {
                self.overflowed[g] = true;
                self.sums[g] = 0;
            } else if let Some(s) = read_decimal_at(sums, row) {
                match self.sums[g].checked_add(s) {
                    Some(next) if next.unsigned_abs() <= self.sum_limit => self.sums[g] = next,
                    _ => {
                        self.overflowed[g] = true;
                        self.sums[g] = 0;
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        // emit_state NEVER raises; overflowed groups carry sum=0 and overflowed=true.
        Ok(vec![
            Vector::Flat(FlatVector::Decimal128 {
                values: AlignedBuffer::from_slice(&self.sums),
                precision: 38,
                scale: self.in_scale,
                nulls: None,
            }),
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.counts),
                nulls: None,
            }),
            bool_flat_vector(&self.overflowed),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let scale_diff = (self.out_scale - self.in_scale) as u32;
        let mut out = Vec::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;

        for i in 0..n {
            if self.overflowed[i] {
                if self.mode == SparkAggMode::Ansi {
                    return Err(spark_agg_overflow_error("try_avg").into());
                }
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
                continue;
            }
            let c = self.counts[i];
            if c == 0 {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
                continue;
            }
            match decimal_avg_div(self.sums[i], c, scale_diff, self.out_precision) {
                Some(v) => out.push(v),
                None => {
                    if self.mode == SparkAggMode::Ansi {
                        let neg = self.sums[i] < 0;
                        let q = U512::div_round_half_up(
                            U512::from_u128(self.sums[i].unsigned_abs()).mul_pow10(scale_diff),
                            U512::from_u128(c as u128),
                        );
                        let quotient_str = q.to_decimal_string(neg, self.out_scale);
                        return Err(ArithKind::decimal_overflow_error(
                            quotient_str,
                            self.out_precision,
                            self.out_scale,
                        )
                        .into());
                    }
                    out.push(0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: AlignedBuffer::from_slice(&out),
            precision: self.out_precision,
            scale: self.out_scale,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i128>()
            + self.counts.capacity() * size_of::<i64>()
            + self.overflowed.capacity()
    }
}
