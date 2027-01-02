//! Vectorized Spark timestamp & date scalar kernels:
//! - `spark.date_from_unix_date@1`
//! - `spark.unix_date@1`
//! - `spark.weekday@1`
//! - `spark.timestamp_seconds@1`
//! - `spark.timestamp_millis@1`
//! - `spark.timestamp_micros@1`
//! - `spark.unix_epoch@1` (`unix_seconds`, `unix_millis`, `unix_micros`)
//! - `spark.make_timestamp@1` (`make_timestamp` / `try_make_timestamp`)
//! - `spark.timestamp_add@1` (`timestampadd` / `dateadd` / 3-arg `date_add`)
//! - `spark.timestamp_diff@1` (`timestampdiff` / `timediff` / 3-arg `datediff` / `date_diff`)

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, Vector};
use serde::{Deserialize, Serialize};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::cast::{SparkZone, days_in_month_civil, resolve_spark_zone};
use super::datetime::{civil_from_days, days_from_civil};
use super::vec_util::{read_decimal_at, read_i64_at};
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

const MICROS_PER_MILLIS: i64 = 1_000;
const MICROS_PER_SEC: i64 = 1_000_000;
const MICROS_PER_MIN: i64 = 60_000_000;
const MICROS_PER_HOUR: i64 = 3_600_000_000;
const MICROS_PER_DAY: i64 = 86_400_000_000;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkDateFromUnixDateUdf))?;
    builder.register_scalar(Arc::new(SparkUnixDateUdf))?;
    builder.register_scalar(Arc::new(SparkWeekdayUdf))?;
    builder.register_scalar(Arc::new(SparkTimestampSecondsUdf))?;
    builder.register_scalar(Arc::new(SparkTimestampMillisUdf))?;
    builder.register_scalar(Arc::new(SparkTimestampMicrosUdf))?;
    builder.register_scalar(Arc::new(SparkUnixEpochUdf))?;
    builder.register_scalar(Arc::new(SparkMakeTimestampUdf))?;
    builder.register_scalar(Arc::new(SparkTimestampAddUdf))?;
    builder.register_scalar(Arc::new(SparkTimestampDiffUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Structured Spark errors
// ---------------------------------------------------------------------------

pub(super) fn datetime_overflow_error(operation: String) -> UdfValueError {
    let spark =
        SparkErrorSite::new("DATETIME_OVERFLOW", SparkExceptionKind::Arithmetic).error(vec![operation]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "DATETIME_OVERFLOW".into(),
            sqlstate: Some("22008".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn plain_arithmetic_error(msg: impl Into<String>) -> UdfValueError {
    let message = msg.into();
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message,
        detail: UserErrorDetail {
            error_class: String::new(),
            sqlstate: None,
            exception_kind: Some(SparkExceptionKind::PlainArithmetic.wire_name().into()),
            parameters: Vec::new(),
        },
    }
}

fn invalid_fraction_of_second_error(sec_str: String) -> UdfValueError {
    let spark = SparkErrorSite::new("INVALID_FRACTION_OF_SECOND", SparkExceptionKind::DateTime)
        .error(vec![sec_str]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_FRACTION_OF_SECOND".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::DateTime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn datetime_out_of_bounds_error(range_msg: String) -> UdfValueError {
    let spark = SparkErrorSite::new(
        "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION",
        SparkExceptionKind::DateTime,
    )
    .error(vec![range_msg]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::DateTime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

// ---------------------------------------------------------------------------
// 1. spark.date_from_unix_date@1
// ---------------------------------------------------------------------------

struct SparkDateFromUnixDateUdf;

impl ScalarUdf for SparkDateFromUnixDateUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "date_from_unix_date", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("date_from_unix_date expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Int32] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::Date32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkDateFromUnixDateBound),
        ))
    }
}

struct SparkDateFromUnixDateBound;
impl BoundUdf for SparkDateFromUnixDateBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkDateFromUnixDateState))
    }
}
struct SparkDateFromUnixDateState;
impl UdfState for SparkDateFromUnixDateState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("date_from_unix_date expected Int32".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        out.extend_from_slice(&values[..n]);
        Ok(Vector::Flat(FlatVector::Date32 {
            values: out.freeze(),
            nulls: nulls.clone(),
        }))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.unix_date@1
// ---------------------------------------------------------------------------

struct SparkUnixDateUdf;

impl ScalarUdf for SparkUnixDateUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "unix_date", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("unix_date expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Date32] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkUnixDateBound),
        ))
    }
}

struct SparkUnixDateBound;
impl BoundUdf for SparkUnixDateBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkUnixDateState))
    }
}
struct SparkUnixDateState;
impl UdfState for SparkUnixDateState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("unix_date expected Date32".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        out.extend_from_slice(&values[..n]);
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.clone(),
        }))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.weekday@1 (Monday = 0 .. Sunday = 6)
// ---------------------------------------------------------------------------

struct SparkWeekdayUdf;

impl ScalarUdf for SparkWeekdayUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "weekday", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("weekday expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Date32] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkWeekdayBound),
        ))
    }
}

struct SparkWeekdayBound;
impl BoundUdf for SparkWeekdayBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkWeekdayState))
    }
}
struct SparkWeekdayState;
impl UdfState for SparkWeekdayState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("weekday expected Date32".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        for &d in values.iter().take(n) {
            out.push((i64::from(d) + 3).rem_euclid(7) as i32);
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.clone(),
        }))
    }
}

// ---------------------------------------------------------------------------
// 4. spark.timestamp_seconds@1 / spark.timestamp_millis@1 / spark.timestamp_micros@1
// ---------------------------------------------------------------------------

struct SparkTimestampSecondsUdf;

impl ScalarUdf for SparkTimestampSecondsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "timestamp_seconds", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("timestamp_seconds expects 1 arg".into()).into());
        };
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let is_float = matches!(arg_types.first(), Some(DataType::Float32 | DataType::Float64));
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: if is_float { Fallibility::Infallible } else { Fallibility::Fallible },
                nullable: is_float,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimestampSecondsBound {
                arg_type: arg_types.first().cloned().unwrap_or(DataType::Int64),
            }),
        ))
    }
}

struct SparkTimestampSecondsBound {
    arg_type: DataType,
}
impl BoundUdf for SparkTimestampSecondsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimestampSecondsState {
            arg_type: self.arg_type.clone(),
        }))
    }
}
struct SparkTimestampSecondsState {
    arg_type: DataType,
}
impl UdfState for SparkTimestampSecondsState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;

        match (&self.arg_type, arg) {
            (DataType::Decimal(_, scale), _) => {
                let scale = *scale;
                for i in 0..n {
                    let Some(unscaled) = read_decimal_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let us: i128 = if scale <= 6 {
                        let mult = 10i128.pow((6 - scale) as u32);
                        unscaled.checked_mul(mult).ok_or_else(|| {
                            datetime_overflow_error(format!(
                                "create a TIMESTAMP from {unscaled} seconds since the epoch"
                            ))
                        })?
                    } else {
                        let div = 10i128.pow((scale - 6) as u32);
                        if unscaled % div != 0 {
                            // Spark BigDecimal.longValueExact throws plain java.lang.ArithmeticException
                            // when fractional microseconds would be truncated.
                            return Err(plain_arithmetic_error("Rounding necessary").into());
                        }
                        unscaled / div
                    };
                    let us64 = i64::try_from(us).map_err(|_| {
                        datetime_overflow_error(format!(
                            "create a TIMESTAMP from {unscaled} seconds since the epoch"
                        ))
                    })?;
                    out.push(us64);
                }
            }
            (DataType::Float32, Vector::Flat(FlatVector::Float32 { values, nulls: in_nulls })) => {
                for i in 0..n {
                    if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let d = f64::from(values[i]);
                    if d.is_nan() || d.is_infinite() {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    } else {
                        out.push((d * 1_000_000.0) as i64);
                    }
                }
            }
            (DataType::Float64, Vector::Flat(FlatVector::Float64 { values, nulls: in_nulls })) => {
                for i in 0..n {
                    if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                    let d = values[i];
                    if d.is_nan() || d.is_infinite() {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    } else {
                        out.push((d * 1_000_000.0) as i64);
                    }
                }
            }
            _ => {
                for i in 0..n {
                    let Some(sec) = read_i64_at(arg, i) else {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    };
                    let us = sec.checked_mul(MICROS_PER_SEC).ok_or_else(|| {
                        datetime_overflow_error(format!(
                            "create a TIMESTAMP from {sec}L seconds since the epoch"
                        ))
                    })?;
                    out.push(us);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

struct SparkTimestampMillisUdf;

impl ScalarUdf for SparkTimestampMillisUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "timestamp_millis", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("timestamp_millis expects 1 arg".into()).into());
        };
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimestampMillisBound),
        ))
    }
}

struct SparkTimestampMillisBound;
impl BoundUdf for SparkTimestampMillisBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimestampMillisState))
    }
}
struct SparkTimestampMillisState;
impl UdfState for SparkTimestampMillisState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(ms) = read_i64_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let us = ms.checked_mul(MICROS_PER_MILLIS).ok_or_else(|| {
                datetime_overflow_error(format!(
                    "create a TIMESTAMP from {ms}L milliseconds since the epoch"
                ))
            })?;
            out.push(us);
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

struct SparkTimestampMicrosUdf;

impl ScalarUdf for SparkTimestampMicrosUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "timestamp_micros", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("timestamp_micros expects 1 arg".into()).into());
        };
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimestampMicrosBound),
        ))
    }
}

struct SparkTimestampMicrosBound;
impl BoundUdf for SparkTimestampMicrosBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimestampMicrosState))
    }
}
struct SparkTimestampMicrosState;
impl UdfState for SparkTimestampMicrosState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let Some(us) = read_i64_at(arg, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            out.push(us);
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.unix_epoch@1 (`unix_seconds`, `unix_millis`, `unix_micros`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnixEpochUnit {
    Seconds,
    TruncSeconds,
    Millis,
    Micros,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnixEpochPayload {
    pub unit: UnixEpochUnit,
}

impl UnixEpochPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize unix_epoch payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid unix_epoch payload: {e}"))
    }
}

struct SparkUnixEpochUdf;

impl ScalarUdf for SparkUnixEpochUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "unix_epoch", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("unix_epoch expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::TimestampMicros] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::TimestampMicros] {
            return Err(
                UdfFatalError::InvalidPayload("unix_epoch expects (TimestampMicros)".into()).into(),
            );
        }
        let cfg = UnixEpochPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkUnixEpochBound { unit: cfg.unit }),
        ))
    }
}

struct SparkUnixEpochBound {
    unit: UnixEpochUnit,
}
impl BoundUdf for SparkUnixEpochBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkUnixEpochState { unit: self.unit }))
    }
}
struct SparkUnixEpochState {
    unit: UnixEpochUnit,
}
impl UdfState for SparkUnixEpochState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::TimestampMicros { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("unix_epoch expected TimestampMicros".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        for &us in values.iter().take(n) {
            let v = match self.unit {
                UnixEpochUnit::Seconds => us.div_euclid(MICROS_PER_SEC),
                UnixEpochUnit::TruncSeconds => us / MICROS_PER_SEC,
                UnixEpochUnit::Millis => us.div_euclid(MICROS_PER_MILLIS),
                UnixEpochUnit::Micros => us,
            };
            out.push(v);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.clone(),
        }))
    }
}

// ---------------------------------------------------------------------------
// 6. spark.make_timestamp@1 (`make_timestamp` & `try_make_timestamp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MakeTimestampPayload {
    pub ansi: bool,
    pub tz: String,
}

impl MakeTimestampPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize make_timestamp payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid make_timestamp payload: {e}"))
    }
}

struct SparkMakeTimestampUdf;

impl ScalarUdf for SparkMakeTimestampUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_timestamp", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if !(6..=7).contains(&req.argument_types.len()) {
            return Err(UdfValueError::InvalidArgument("make_timestamp expects 6 or 7 args".into()).into());
        }
        let mut sig = vec![
            DataType::Int32,
            DataType::Int32,
            DataType::Int32,
            DataType::Int32,
            DataType::Int32,
            DataType::Decimal(16, 6),
        ];
        if req.argument_types.len() == 7 {
            sig.push(DataType::Utf8);
        }
        Ok(ResolvedSignature { argument_types: sig })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = MakeTimestampPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
        })?;
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
                nullable: !cfg.ansi,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkMakeTimestampBound {
                ansi: cfg.ansi,
                zone,
                has_tz_arg: arg_types.len() == 7,
            }),
        ))
    }
}

struct SparkMakeTimestampBound {
    ansi: bool,
    zone: SparkZone,
    has_tz_arg: bool,
}
impl BoundUdf for SparkMakeTimestampBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeTimestampState {
            ansi: self.ansi,
            zone: self.zone,
            has_tz_arg: self.has_tz_arg,
        }))
    }
}
struct SparkMakeTimestampState {
    ansi: bool,
    zone: SparkZone,
    has_tz_arg: bool,
}

fn eval_make_timestamp_row(
    y: i32,
    m: i32,
    d: i32,
    h: i32,
    min: i32,
    sec_unscaled: i128,
    zone: SparkZone,
) -> Result<i64, MakeTsErr> {
    if !(1..=12).contains(&m) {
        return Err(MakeTsErr::OutOfBounds(format!(
            "Invalid value for MonthOfYear (valid values 1 - 12): {m}"
        )));
    }
    let max_d = days_in_month_civil(i64::from(y), m as u32) as i32;
    if d < 1 || d > max_d {
        return Err(MakeTsErr::OutOfBounds(format!(
            "Invalid value for DayOfMonth (valid values 1 - 28/31): {d}"
        )));
    }
    if !(0..=23).contains(&h) {
        return Err(MakeTsErr::OutOfBounds(format!(
            "Invalid value for HourOfDay (valid values 0 - 23): {h}"
        )));
    }
    if !(0..=59).contains(&min) {
        return Err(MakeTsErr::OutOfBounds(format!(
            "Invalid value for MinuteOfHour (valid values 0 - 59): {min}"
        )));
    }
    let full_sec = sec_unscaled.div_euclid(1_000_000);
    let micro = sec_unscaled.rem_euclid(1_000_000) as u32;
    if full_sec == 60 {
        if micro == 0 {
            let base = zone
                .local_to_utc_micros(i64::from(y), m as u32, d as u32, h as u32, min as u32, 0, 0)
                .ok_or_else(|| MakeTsErr::OutOfBounds("timestamp overflow".into()))?;
            return base
                .checked_add(MICROS_PER_MIN)
                .ok_or_else(|| MakeTsErr::OutOfBounds("timestamp overflow".into()));
        } else {
            let sec_f = (sec_unscaled as f64) / 1_000_000.0;
            return Err(MakeTsErr::InvalidFraction(format!("{sec_f}")));
        }
    }
    if !(0..=59).contains(&full_sec) {
        return Err(MakeTsErr::OutOfBounds(format!(
            "Invalid value for SecondOfMinute (valid values 0 - 59): {full_sec}"
        )));
    }
    zone.local_to_utc_micros(
        i64::from(y),
        m as u32,
        d as u32,
        h as u32,
        min as u32,
        full_sec as u32,
        micro,
    )
    .ok_or_else(|| MakeTsErr::OutOfBounds("timestamp overflow".into()))
}

enum MakeTsErr {
    OutOfBounds(String),
    InvalidFraction(String),
}

impl UdfState for SparkMakeTimestampState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values: ys, nulls: yn }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("make_timestamp expected Int32 year".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: ms, nulls: mn }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("make_timestamp expected Int32 month".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: ds, nulls: dn }) = &batch.args()[2] else {
            return Err(UdfFatalError::ContractViolation("make_timestamp expected Int32 day".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: hs, nulls: hn }) = &batch.args()[3] else {
            return Err(UdfFatalError::ContractViolation("make_timestamp expected Int32 hour".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: mins, nulls: minn }) = &batch.args()[4] else {
            return Err(UdfFatalError::ContractViolation("make_timestamp expected Int32 min".into()).into());
        };
        let sec_vec = &batch.args()[5];
        let tz_vec = if self.has_tz_arg { Some(&batch.args()[6]) } else { None };

        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if yn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || mn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || dn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || hn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || minn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let Some(sec_unscaled) = read_decimal_at(sec_vec, i) else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let zone = if let Some(tv) = tz_vec {
                let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: tn, .. }) = tv else {
                    return Err(UdfFatalError::ContractViolation("make_timestamp expected Utf8 tz".into()).into());
                };
                if tn.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    continue;
                }
                let tz_s = views[i].as_str(buffers);
                match resolve_spark_zone(tz_s) {
                    Some(z) => z,
                    None if self.ansi => {
                        return Err(datetime_out_of_bounds_error(format!(
                            "Unknown time-zone ID: {tz_s}"
                        ))
                        .into());
                    }
                    None => {
                        out.push(0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        continue;
                    }
                }
            } else {
                self.zone
            };
            match eval_make_timestamp_row(ys[i], ms[i], ds[i], hs[i], mins[i], sec_unscaled, zone) {
                Ok(us) => out.push(us),
                Err(MakeTsErr::InvalidFraction(s)) if self.ansi => {
                    return Err(invalid_fraction_of_second_error(s).into());
                }
                Err(MakeTsErr::OutOfBounds(msg)) if self.ansi => {
                    return Err(datetime_out_of_bounds_error(msg).into());
                }
                Err(_) => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 7. spark.timestamp_add@1 & spark.timestamp_diff@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimestampUnitPayload {
    pub unit: String,
    pub tz: String,
    pub ntz: bool,
}

impl TimestampUnitPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize timestamp_unit payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid timestamp_unit payload: {e}"))
    }
}

fn timestamp_add_value(unit: &str, quantity: i64, micros: i64, zone: SparkZone) -> Option<i64> {
    match unit {
        "MICROSECOND" => micros.checked_add(quantity),
        "MILLISECOND" => micros.checked_add(quantity.checked_mul(MICROS_PER_MILLIS)?),
        "SECOND" => micros.checked_add(quantity.checked_mul(MICROS_PER_SEC)?),
        "MINUTE" => micros.checked_add(quantity.checked_mul(MICROS_PER_MIN)?),
        "HOUR" => micros.checked_add(quantity.checked_mul(MICROS_PER_HOUR)?),
        "DAY" | "DAYOFYEAR" | "WEEK" => {
            let days_delta = if unit == "WEEK" {
                quantity.checked_mul(7)?
            } else {
                quantity
            };
            let (y, m, d, h, min, s, us) = zone.utc_micros_to_local(micros);
            let new_days = days_from_civil(y, m, d).checked_add(days_delta)?;
            let (ny, nm, nd) = civil_from_days(new_days);
            zone.local_to_utc_micros(ny, nm, nd, h, min, s, us)
        }
        "MONTH" | "QUARTER" | "YEAR" => {
            let mult: i64 = match unit {
                "MONTH" => 1,
                "QUARTER" => 3,
                "YEAR" => 12,
                _ => unreachable!(),
            };
            let months_delta = quantity.checked_mul(mult)?;
            let (y, m, d, h, min, s, us) = zone.utc_micros_to_local(micros);
            let total_months = y
                .checked_mul(12)?
                .checked_add(i64::from(m - 1))?
                .checked_add(months_delta)?;
            let ny = total_months.div_euclid(12);
            let nm = (total_months.rem_euclid(12) + 1) as u32;
            let nd = d.min(days_in_month_civil(ny, nm));
            zone.local_to_utc_micros(ny, nm, nd, h, min, s, us)
        }
        _ => None,
    }
}

fn valid_timestamp_unit(unit: &str, allow_doy: bool) -> bool {
    matches!(
        unit,
        "MICROSECOND"
            | "MILLISECOND"
            | "SECOND"
            | "MINUTE"
            | "HOUR"
            | "DAY"
            | "WEEK"
            | "MONTH"
            | "QUARTER"
            | "YEAR"
    ) || (allow_doy && unit == "DAYOFYEAR")
}

fn plain_long_overflow_error() -> UdfValueError {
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

fn timestamp_diff_value(unit: &str, start_us: i64, end_us: i64, zone: SparkZone) -> Result<i64, UdfValueError> {
    let (y1, m1, d1, h1, min1, s1, u1) = zone.utc_micros_to_local(start_us);
    let (y2, m2, d2, h2, min2, s2, u2) = zone.utc_micros_to_local(end_us);
    let t1 = i128::from(h1) * i128::from(MICROS_PER_HOUR)
        + i128::from(min1) * i128::from(MICROS_PER_MIN)
        + i128::from(s1) * i128::from(MICROS_PER_SEC)
        + i128::from(u1);
    let t2 = i128::from(h2) * i128::from(MICROS_PER_HOUR)
        + i128::from(min2) * i128::from(MICROS_PER_MIN)
        + i128::from(s2) * i128::from(MICROS_PER_SEC)
        + i128::from(u2);
    let day1 = days_from_civil(y1, m1, d1);
    let day2 = days_from_civil(y2, m2, d2);
    let local_diff_us: i128 =
        i128::from(day2 - day1) * i128::from(MICROS_PER_DAY) + (t2 - t1);

    let res: i128 = match unit {
        "MICROSECOND" => local_diff_us,
        "MILLISECOND" => local_diff_us / i128::from(MICROS_PER_MILLIS),
        "SECOND" => local_diff_us / i128::from(MICROS_PER_SEC),
        "MINUTE" => local_diff_us / i128::from(MICROS_PER_MIN),
        "HOUR" => local_diff_us / i128::from(MICROS_PER_HOUR),
        "DAY" => local_diff_us / i128::from(MICROS_PER_DAY),
        "WEEK" => (local_diff_us / i128::from(MICROS_PER_DAY)) / 7,
        "MONTH" | "QUARTER" | "YEAR" => {
            // Match Java LocalDateTime.until(end, ChronoUnit.MONTHS):
            // adjust end date by ±1 day when time-of-day moves opposite to date direction.
            let adj_day2 = if day2 > day1 && t2 < t1 {
                day2 - 1
            } else if day2 < day1 && t2 > t1 {
                day2 + 1
            } else {
                day2
            };
            let (ey, em, ed) = civil_from_days(adj_day2);
            let mut months = (ey - y1) * 12 + (i64::from(em) - i64::from(m1));
            if months > 0 && ed < d1 {
                months -= 1;
            } else if months < 0 && ed > d1 {
                months += 1;
            }
            let v = match unit {
                "MONTH" => months,
                "QUARTER" => months / 3,
                "YEAR" => months / 12,
                _ => unreachable!(),
            };
            i128::from(v)
        }
        _ => return Err(UdfValueError::InvalidArgument(format!("unknown timestamp unit: {unit}"))),
    };
    i64::try_from(res).map_err(|_| plain_long_overflow_error())
}

struct SparkTimestampAddUdf;

impl ScalarUdf for SparkTimestampAddUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "timestamp_add", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("timestamp_add expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Int64, DataType::TimestampMicros],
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
        if arg_types != [DataType::Int64, DataType::TimestampMicros] {
            return Err(UdfFatalError::InvalidPayload(
                "timestamp_add expects (Int64, TimestampMicros)".into(),
            )
            .into());
        }
        let cfg = TimestampUnitPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if !valid_timestamp_unit(&cfg.unit, true) {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(format!(
                "invalid timestamp_add unit {}",
                cfg.unit
            ))));
        }
        let zone = if cfg.ntz {
            SparkZone::Fixed(0)
        } else {
            resolve_spark_zone(&cfg.tz).ok_or_else(|| {
                UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
            })?
        };
        Ok((
            UdfFacts {
                return_type: DataType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimestampAddBound {
                unit: cfg.unit,
                zone,
            }),
        ))
    }
}

struct SparkTimestampAddBound {
    unit: String,
    zone: SparkZone,
}
impl BoundUdf for SparkTimestampAddBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimestampAddState {
            unit: self.unit.clone(),
            zone: self.zone,
        }))
    }
}
struct SparkTimestampAddState {
    unit: String,
    zone: SparkZone,
}
impl UdfState for SparkTimestampAddState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int64 { values: qs, nulls: qn }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("timestamp_add expected Int64 qty".into()).into());
        };
        let Vector::Flat(FlatVector::TimestampMicros { values: ts, nulls: tn }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("timestamp_add expected TimestampMicros".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if qn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || tn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let res = timestamp_add_value(&self.unit, qs[i], ts[i], self.zone).ok_or_else(|| {
                datetime_overflow_error(format!("add {} {} to timestamp", qs[i], self.unit))
            })?;
            out.push(res);
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

struct SparkTimestampDiffUdf;

impl ScalarUdf for SparkTimestampDiffUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "timestamp_diff", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("timestamp_diff expects 2 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::TimestampMicros, DataType::TimestampMicros],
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
        if arg_types != [DataType::TimestampMicros, DataType::TimestampMicros] {
            return Err(UdfFatalError::InvalidPayload(
                "timestamp_diff expects (TimestampMicros, TimestampMicros)".into(),
            )
            .into());
        }
        let cfg = TimestampUnitPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if !valid_timestamp_unit(&cfg.unit, false) {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(format!(
                "invalid timestamp_diff unit {}",
                cfg.unit
            ))));
        }
        let zone = if cfg.ntz {
            SparkZone::Fixed(0)
        } else {
            resolve_spark_zone(&cfg.tz).ok_or_else(|| {
                UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
            })?
        };
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkTimestampDiffBound {
                unit: cfg.unit,
                zone,
            }),
        ))
    }
}

struct SparkTimestampDiffBound {
    unit: String,
    zone: SparkZone,
}
impl BoundUdf for SparkTimestampDiffBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTimestampDiffState {
            unit: self.unit.clone(),
            zone: self.zone,
        }))
    }
}
struct SparkTimestampDiffState {
    unit: String,
    zone: SparkZone,
}
impl UdfState for SparkTimestampDiffState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::TimestampMicros { values: s_vals, nulls: sn }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("timestamp_diff expected TimestampMicros".into()).into());
        };
        let Vector::Flat(FlatVector::TimestampMicros { values: e_vals, nulls: en }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("timestamp_diff expected TimestampMicros".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || en.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            out.push(timestamp_diff_value(&self.unit, s_vals[i], e_vals[i], self.zone)?);
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}
