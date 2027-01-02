//! Spark 4.3.0 `CalendarIntervalType` (bare `INTERVAL`) carrier and scalar kernels:
//! - `spark.make_interval@1`
//! - `spark.cast_str_to_calendar_interval@1`
//! - `spark.cast_calendar_interval_to_str@1`
//!
//! GooseDB has no calendar interval type, so a value travels as a 16-byte `Binary` payload in
//! an explicit little-endian layout: bytes `0..4` are the months (`i32`), bytes `4..8` the days
//! (`i32`) and bytes `8..16` the microseconds (`i64`). Byte equality is exactly
//! `CalendarInterval.equals`. The Connect output converter turns the payload into Arrow
//! `Interval(MonthDayNano)`; nothing else may read it as plain binary.

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{BinaryViewBuilder, FlatVector, StringViewBuilder, Vector};
use serde::{Deserialize, Serialize};

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::interval::{
    CalendarInterval, IntervalParseErr, MICROS_PER_HOUR, MICROS_PER_MINUTE, MICROS_PER_SECOND,
    string_to_interval,
};
use super::vec_util::flat_decimal_slice;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkMakeIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkCastStrToCalendarIntervalUdf))?;
    builder.register_scalar(Arc::new(SparkCastCalendarIntervalToStrUdf))?;
    Ok(())
}

impl CalendarInterval {
    /// Length of the binary carrier.
    pub const ENCODED_LEN: usize = 16;

    /// Largest `|microseconds|` Arrow `Interval(MonthDayNano)` can hold as nanoseconds.
    pub const MAX_ARROW_MICROS: i64 = i64::MAX / 1000;

    /// Encodes the three fields one by one, little-endian.
    pub fn encode(self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0u8; Self::ENCODED_LEN];
        out[0..4].copy_from_slice(&self.months.to_le_bytes());
        out[4..8].copy_from_slice(&self.days.to_le_bytes());
        out[8..16].copy_from_slice(&self.micros.to_le_bytes());
        out
    }

    /// Decodes a carrier; `None` unless it is exactly 16 bytes.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::ENCODED_LEN {
            return None;
        }
        Some(Self {
            months: i32::from_le_bytes(bytes[0..4].try_into().ok()?),
            days: i32::from_le_bytes(bytes[4..8].try_into().ok()?),
            micros: i64::from_le_bytes(bytes[8..16].try_into().ok()?),
        })
    }

    /// Spark `ArrowWriter.IntervalMonthDayNanoWriter`: `Math.multiplyExact(microseconds, 1000)`.
    pub fn arrow_nanos(self) -> Option<i64> {
        self.micros.checked_mul(1000)
    }

    /// The `operation` parameter of Spark's
    /// `QueryExecutionErrors.calendarIntervalArrowNanosOverflowError`.
    pub fn arrow_overflow_operation(self) -> String {
        format!(
            "write the interval value {self} as Arrow IntervalMonthDayNano nanoseconds (the \
             microseconds component must be in +/-(Long.MaxValue / 1000), roughly +/-292 years)"
        )
    }
}

/// Exact port of Spark 4.3.0 `CalendarInterval.toString` (`CalendarInterval.java:80-107`), the
/// text of both `CAST(interval AS STRING)` and `HiveResult`.
impl std::fmt::Display for CalendarInterval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.months == 0 && self.days == 0 && self.micros == 0 {
            return f.write_str("0 seconds");
        }
        let mut parts: Vec<String> = Vec::with_capacity(6);
        let mut unit = |value: i64, name: &str| {
            if value != 0 {
                parts.push(format!("{value} {name}"));
            }
        };
        // Java `/` and `%` truncate toward zero, like Rust's.
        unit(i64::from(self.months / 12), "years");
        unit(i64::from(self.months % 12), "months");
        unit(i64::from(self.days), "days");
        let mut rest = self.micros;
        unit(rest / MICROS_PER_HOUR, "hours");
        rest %= MICROS_PER_HOUR;
        unit(rest / MICROS_PER_MINUTE, "minutes");
        rest %= MICROS_PER_MINUTE;
        if rest != 0 {
            // `BigDecimal.valueOf(rest, 6).stripTrailingZeros().toPlainString()`.
            let sign = if rest < 0 { "-" } else { "" };
            let abs = rest.unsigned_abs();
            let (whole, frac) = (abs / MICROS_PER_SECOND as u64, abs % MICROS_PER_SECOND as u64);
            let seconds = if frac == 0 {
                format!("{sign}{whole}")
            } else {
                let digits = format!("{frac:06}");
                format!("{sign}{whole}.{}", digits.trim_end_matches('0'))
            };
            parts.push(format!("{seconds} seconds"));
        }
        f.write_str(&parts.join(" "))
    }
}

/// Exact port of Spark 4.3.0 `IntervalUtils.makeInterval` (`IntervalUtils.scala:768-784`):
/// every intermediate `Math.multiplyExact` / `Math.addExact` is checked at its own width.
/// `secs_micros` is the unscaled value of the `DECIMAL(18, 6)` seconds.
pub fn make_interval_checked(
    years: i32,
    months: i32,
    weeks: i32,
    days: i32,
    hours: i32,
    mins: i32,
    secs_micros: i64,
) -> Option<CalendarInterval> {
    let total_months = months.checked_add(years.checked_mul(12)?)?;
    let total_days = days.checked_add(weeks.checked_mul(7)?)?;
    let micros = secs_micros
        .checked_add(i64::from(hours).checked_mul(MICROS_PER_HOUR)?)?
        .checked_add(i64::from(mins).checked_mul(MICROS_PER_MINUTE)?)?;
    Some(CalendarInterval { months: total_months, days: total_days, micros })
}

/// Spark 4.3.0 `IntervalUtils.safeStringToInterval`: `stringToInterval` with every
/// `IllegalArgumentException` turned into NULL, in ANSI mode too. Any other failure is
/// returned so that it is never swallowed.
pub fn safe_string_to_interval(input: &str) -> Result<Option<CalendarInterval>, IntervalParseErr> {
    match string_to_interval(input) {
        Ok(interval) => Ok(Some(interval)),
        Err(IntervalParseErr::SparkIllegalArgument { .. } | IntervalParseErr::IllegalArgument(_)) => {
            Ok(None)
        }
        Err(other) => Err(other),
    }
}

/// `DateTimeExpressionUtils.makeIntervalExact`: `arithmeticOverflowError(e.getMessage, "", null)`.
/// Spark reports the message `overflow` for each of its checked steps.
fn make_interval_overflow_error() -> UdfValueError {
    let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
        .error(vec!["overflow".into(), String::new(), ANSI.into()]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "ARITHMETIC_OVERFLOW".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark.params.into_iter().map(|(k, v)| (k.into_owned(), v)).collect(),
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

fn resource(e: impl std::fmt::Debug) -> UdfError {
    UdfFatalError::ResourceExhausted(format!("{e:?}")).into()
}

// ---------------------------------------------------------------------------
// 1. spark.make_interval@1
// ---------------------------------------------------------------------------

/// `ansi` is Spark's `MakeInterval.failOnError`: an overflow raises `ARITHMETIC_OVERFLOW`
/// when set and yields NULL otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MakeIntervalPayload {
    pub ansi: bool,
}

impl MakeIntervalPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize make_interval payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        // Serde also reads a struct from a positional array such as `[true]`.
        if bytes.first() != Some(&b'{') {
            return Err("invalid make_interval payload: expected a JSON object".into());
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid make_interval payload: {e}"))
    }
}

fn make_interval_arg_types() -> Vec<DataType> {
    let mut types = vec![DataType::Int32; 6];
    types.push(DataType::Decimal(18, 6));
    types
}

struct SparkMakeIntervalUdf;

impl ScalarUdf for SparkMakeIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 7 {
            return Err(UdfValueError::InvalidArgument("make_interval expects 7 args".into()).into());
        }
        Ok(ResolvedSignature { argument_types: make_interval_arg_types() })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        // `restore` rejects this empty payload: only the planner knows the ANSI mode.
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != make_interval_arg_types() {
            return Err(UdfFatalError::ContractViolation(
                "make_interval expects (Int32 x 6, Decimal(18, 6))".into(),
            )
            .into());
        }
        let cfg = MakeIntervalPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: DataType::Binary,
                volatility: Volatility::Immutable,
                fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
                nullable: !cfg.ansi,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkMakeIntervalBound { ansi: cfg.ansi }),
        ))
    }
}

struct SparkMakeIntervalBound {
    ansi: bool,
}
impl BoundUdf for SparkMakeIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeIntervalState { ansi: self.ansi }))
    }
}

struct SparkMakeIntervalState {
    ansi: bool,
}
impl UdfState for SparkMakeIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let args = batch.args();
        if args.len() != 7 {
            return Err(UdfFatalError::ContractViolation("make_interval expects 7 args".into()).into());
        }
        let mut ints = Vec::with_capacity(6);
        for arg in &args[..6] {
            let Vector::Flat(FlatVector::Int32 { values, nulls }) = arg else {
                return Err(
                    UdfFatalError::ContractViolation("make_interval expected flat Int32".into()).into()
                );
            };
            ints.push((values, nulls));
        }
        let secs = flat_decimal_slice(&args[6], n)?;
        let secs_nulls = match &args[6] {
            Vector::Flat(f) => f.nulls(),
            _ => None,
        };
        let mut out = BinaryViewBuilder::with_capacity(n);
        for i in 0..n {
            if ints.iter().any(|(_, nulls)| nulls.as_ref().is_some_and(|b| !b.is_set(i)))
                || secs_nulls.is_some_and(|b| !b.is_set(i))
            {
                out.append_null();
                continue;
            }
            let field = |k: usize| ints[k].0[i];
            // `Decimal.toUnscaledLong` of a DECIMAL(18, 6) always fits a long.
            let made = i64::try_from(secs.get(i)).ok().and_then(|secs_micros| {
                make_interval_checked(field(0), field(1), field(2), field(3), field(4), field(5), secs_micros)
            });
            match made {
                Some(interval) => out.try_append(&interval.encode()).map_err(resource)?,
                None if self.ansi => return Err(make_interval_overflow_error().into()),
                None => out.append_null(),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.cast_str_to_calendar_interval@1
// ---------------------------------------------------------------------------

struct SparkCastStrToCalendarIntervalUdf;

impl ScalarUdf for SparkCastStrToCalendarIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_calendar_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "cast_str_to_calendar_interval expects 1 arg".into(),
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
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        require_empty_payload("cast_str_to_calendar_interval", payload)?;
        if arg_types != [DataType::Utf8] {
            return Err(UdfFatalError::ContractViolation(
                "cast_str_to_calendar_interval expects Utf8".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Binary,
                volatility: Volatility::Immutable,
                // `safeStringToInterval` returns NULL for every malformed string in all modes.
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastStrToCalendarIntervalBound),
        ))
    }
}

struct SparkCastStrToCalendarIntervalBound;
impl BoundUdf for SparkCastStrToCalendarIntervalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToCalendarIntervalState))
    }
}

struct SparkCastStrToCalendarIntervalState;
impl UdfState for SparkCastStrToCalendarIntervalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation(
                "cast_str_to_calendar_interval expected flat Utf8".into(),
            )
            .into());
        };
        let mut out = BinaryViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.append_null();
                continue;
            }
            match safe_string_to_interval(views[i].as_str(buffers)) {
                Ok(Some(interval)) => out.try_append(&interval.encode()).map_err(resource)?,
                Ok(None) => out.append_null(),
                // Unreachable today: every `string_to_interval` failure is an illegal argument,
                // which is NULL above. A new kind of failure is reported, never made NULL.
                Err(e) => return Err(e.into_udf_error().into()),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.cast_calendar_interval_to_str@1
// ---------------------------------------------------------------------------

struct SparkCastCalendarIntervalToStrUdf;

impl ScalarUdf for SparkCastCalendarIntervalToStrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_calendar_interval_to_str", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "cast_calendar_interval_to_str expects 1 arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Binary] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        require_empty_payload("cast_calendar_interval_to_str", payload)?;
        if arg_types != [DataType::Binary] {
            return Err(UdfFatalError::ContractViolation(
                "cast_calendar_interval_to_str expects Binary".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCastCalendarIntervalToStrBound),
        ))
    }
}

struct SparkCastCalendarIntervalToStrBound;
impl BoundUdf for SparkCastCalendarIntervalToStrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastCalendarIntervalToStrState))
    }
}

struct SparkCastCalendarIntervalToStrState;
impl UdfState for SparkCastCalendarIntervalToStrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Binary { views, buffers, nulls, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation(
                "cast_calendar_interval_to_str expected flat Binary".into(),
            )
            .into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.append_null();
                continue;
            }
            let bytes = views[i].0.as_bytes(buffers);
            let Some(interval) = CalendarInterval::decode(bytes) else {
                return Err(UdfFatalError::ContractViolation(format!(
                    "calendar interval payload must be {} bytes, got {}",
                    CalendarInterval::ENCODED_LEN,
                    bytes.len()
                ))
                .into());
            };
            out.try_append_str(&interval.to_string()).map_err(resource)?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}
