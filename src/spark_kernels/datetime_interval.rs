//! Spark 4.3.0 datetime ± ANSI interval arithmetic and datetime subtraction:
//! - `spark.datetime_interval@1`
//!
//! One kernel, selected by payload, covers `DateAddYMInterval`, `DateAdd(d,
//! ExtractANSIIntervalDays(i))`, `TimestampAddInterval`, `TimestampAddYMInterval`,
//! `TimeAddInterval`, `SubtractDates` and `SubtractTimestamps`. `x - interval` is Spark's
//! `x + UnaryMinus(interval)`, so the interval is negated (checked) inside the kernel and a
//! `TryEval` wrapper also recovers that negation overflow.
//!
//! Spark's implicit casts of the left operand (`DATE` to `TIMESTAMP`, and the operands of a
//! mixed `DATE` / `TIMESTAMP` / `TIMESTAMP_NTZ` difference) run inside the kernel under
//! TRY, in Spark's order: the left child is evaluated, and can fail, before a NULL right
//! child short-circuits the row, and before the interval is negated. Outside TRY the binder
//! emits those casts as expressions of their own, so these operand forms only arrive here
//! from a TRY call.
//!
//! Zone rules follow `java.time.ZonedDateTime`: calendar parts (months, whole days) move the
//! local date-time and resolve it with the original offset preferred inside a fall-back
//! overlap and shifted forward across a spring-forward gap; the sub-day remainder is added
//! to the instant. IANA zones fail closed (`U-literal-zone`) outside the tzdb horizon that
//! `SparkZone` can prove, and that refusal is never turned into NULL by TRY.

use std::sync::Arc;

use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{Bitmap, FlatVector, MutableBitmap, MutableBuffer, Vector};
use serde::{Deserialize, Serialize};

use super::cast::{
    SparkZone, ZoneConvError, days_in_month_civil, iana_horizon_udf_error, resolve_spark_zone,
};
use super::datetime::{civil_from_days, date_add_months, days_from_civil, epoch_days_overflow_error};
use super::interval::{
    DayTimeField, decode_bounded, encode_bounded, format_dt_ansi, interval_overflow_error,
    plain_arithmetic_error,
};
use super::time::{NANOS_PER_DAY, format_time_sql_literal, truncate_time_to_precision};
use super::timestamp::datetime_overflow_error;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

const MICROS_PER_SEC: i128 = 1_000_000;
const MICROS_PER_DAY: i64 = 86_400_000_000;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkDatetimeIntervalUdf))
}

/// Operation and its static parameters. Every variant is a struct variant: serde's
/// internally tagged unit visitor ignores extra map entries, defeating `deny_unknown_fields`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DatetimeIntervalOp {
    /// `(Date32, Int32 months) -> Date32`.
    DateAddYm { negate: bool },
    /// `(Date32, Int64 micros of INTERVAL DAY) -> Date32`; wraps like Spark `DateAdd`.
    DateAddDays { negate: bool },
    /// `(Date32, Int64 micros) -> TimestampMicros`: `Cast(date AS TIMESTAMP) + interval`.
    DateAddDt { negate: bool, tz: String },
    /// `(TimestampMicros, Int32 months) -> TimestampMicros`; `tz` is `UTC` for TIMESTAMP_NTZ.
    TimestampAddYm { negate: bool, tz: String },
    /// `(TimestampMicros, Int64 micros) -> TimestampMicros`; `tz` is `UTC` for TIMESTAMP_NTZ.
    TimestampAddDt { negate: bool, tz: String },
    /// `(Date32, Date32) -> Int64 micros` of `INTERVAL DAY`.
    SubtractDates {},
    /// `(left, right) -> Int64 micros`: `SubtractTimestamps` over Spark's common timestamp
    /// type, which is TIMESTAMP_NTZ when either operand is and TIMESTAMP otherwise. `tz` is
    /// the session zone when an operand is a TIMESTAMP, else `UTC`.
    SubtractTimestamps { tz: String, left: TsSource, right: TsSource },
    /// `(Int64 TIME nanos, Int64 micros) -> Int64 TIME nanos` at
    /// `max(precision, end == SECOND ? 6 : 0)` fractional digits.
    TimeAddDt { negate: bool, precision: u8, end: u8 },
}

/// Declared type of a `SubtractTimestamps` operand: `Date` is `Date32`, the others
/// `TimestampMicros`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TsSource {
    Date,
    Ltz,
    Ntz,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatetimeIntervalPayload {
    pub op: DatetimeIntervalOp,
    pub try_mode: bool,
}

impl DatetimeIntervalPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        encode_bounded(self, "datetime interval payload")
    }
}

/// Result precision of `TIME(precision) ± INTERVAL ... <end>` (`TimeAddInterval.replacement`).
pub fn time_add_interval_precision(precision: u8, end: u8) -> u8 {
    precision.max(if end == DayTimeField::Second as u8 { 6 } else { 0 })
}

// ---------------------------------------------------------------------------
// Pure arithmetic
// ---------------------------------------------------------------------------

type Local = (i64, u32, u32, u32, u32, u32, u32);

fn wall_micros((y, m, d, h, min, s, us): Local) -> i128 {
    i128::from(days_from_civil(y, m, d)) * i128::from(MICROS_PER_DAY)
        + (i128::from(h) * 3600 + i128::from(min) * 60 + i128::from(s)) * MICROS_PER_SEC
        + i128::from(us)
}

// Local date-time of an instant plus the offset in force there (the overlap preference).
fn to_local(micros: i64, zone: SparkZone) -> Result<(Local, i32), ZoneConvError> {
    let local = zone.utc_micros_to_local_checked(micros)?;
    let offset = (wall_micros(local) - i128::from(micros)).div_euclid(MICROS_PER_SEC);
    Ok((local, i32::try_from(offset).map_err(|_| ZoneConvError::Overflow)?))
}

// Instant of a local date-time, preferring `offset` inside an overlap.
fn to_instant(local: Local, zone: SparkZone, offset: Option<i32>) -> Result<i64, ZoneConvError> {
    let (y, m, d, h, min, s, us) = local;
    zone.local_to_utc_micros_checked_prefer(y, m, d, h, min, s, us, offset)
}

/// Spark `DateTimeUtils.timestampAddMonths`: `atZone(zone).plusMonths(months)`.
pub fn timestamp_add_months(micros: i64, months: i32, zone: SparkZone) -> Result<i64, ZoneConvError> {
    // `plusMonths(0)` is the identity: no zone table involved.
    if months == 0 {
        return Ok(micros);
    }
    let ((y, m, d, h, min, s, us), offset) = to_local(micros, zone)?;
    let total = y * 12 + i64::from(m - 1) + i64::from(months);
    let (ny, nm) = (total.div_euclid(12), (total.rem_euclid(12) + 1) as u32);
    let nd = d.min(days_in_month_civil(ny, nm));
    to_instant((ny, nm, nd, h, min, s, us), zone, Some(offset))
}

/// Java `atZone(zone).plusDays(days)`: the local date moves and an overlap keeps the
/// original offset. `days` is at most an `Int`, so the civil arithmetic cannot overflow.
pub fn timestamp_add_days(micros: i64, days: i64, zone: SparkZone) -> Result<i64, ZoneConvError> {
    // `plusDays(0)` is the identity: no zone table involved.
    if days == 0 {
        return Ok(micros);
    }
    let ((y, m, d, h, min, s, us), offset) = to_local(micros, zone)?;
    let (ny, nm, nd) = civil_from_days(days_from_civil(y, m, d) + days);
    to_instant((ny, nm, nd, h, min, s, us), zone, Some(offset))
}

/// Spark `DateTimeUtils.timestampAddDayTime`: `atZone(zone).plusDays(days).plus(rem, MICROS)`
/// with `days = dayTime / MICROS_PER_DAY` truncated toward zero.
pub fn timestamp_add_day_time(micros: i64, day_time: i64, zone: SparkZone) -> Result<i64, ZoneConvError> {
    let days = day_time / MICROS_PER_DAY;
    let rem = day_time % MICROS_PER_DAY;
    // `plusDays(0)` is the identity and a fixed offset makes calendar days exact 24h steps,
    // so both are pure instant arithmetic (no zone table involved).
    let base = if days == 0 || matches!(zone, SparkZone::Fixed(_)) {
        micros.checked_add(days * MICROS_PER_DAY)
    } else {
        Some(timestamp_add_days(micros, days, zone)?)
    };
    base.and_then(|b| b.checked_add(rem)).ok_or(ZoneConvError::Overflow)
}

/// Spark `DateTimeUtils.subtractTimestamps`: microseconds between the two local date-times
/// in `zone` (DST-aware wall-clock difference, not the instant difference).
pub fn subtract_timestamps(end: i64, start: i64, zone: SparkZone) -> Result<i64, ZoneConvError> {
    let diff = match zone {
        // A fixed offset cancels out.
        SparkZone::Fixed(_) => i128::from(end) - i128::from(start),
        SparkZone::Iana(_) => {
            wall_micros(zone.utc_micros_to_local_checked(end)?)
                - wall_micros(zone.utc_micros_to_local_checked(start)?)
        }
    };
    i64::try_from(diff).map_err(|_| ZoneConvError::Overflow)
}

// `Cast(date AS TIMESTAMP)`: Spark `daysToMicros`, the start of the day in `zone`.
fn date_to_micros(days: i32, zone: SparkZone) -> Result<i64, ZoneConvError> {
    zone.start_of_day_micros_checked(days)
}

/// Spark `DateTimeUtils.timeAddInterval`.
pub fn time_add_interval(nanos: i64, precision: u8, micros: i64, end: u8) -> Result<i64, UdfValueError> {
    let result = micros
        .checked_mul(1000)
        .and_then(|d| nanos.checked_add(d))
        .ok_or_else(epoch_days_overflow_error)?;
    if (0..NANOS_PER_DAY).contains(&result) {
        return Ok(truncate_time_to_precision(result, time_add_interval_precision(precision, end)));
    }
    // `toSQLValue(duration, DayTimeIntervalType(endField))`: a single-field qualifier whose
    // value `durationToMicros` first truncates to that field, so -30 minutes is `'00' HOUR`.
    let field = DayTimeField::from_u8(end).unwrap_or(DayTimeField::Second);
    let unit = match field {
        DayTimeField::Day => MICROS_PER_DAY,
        DayTimeField::Hour => MICROS_PER_DAY / 24,
        DayTimeField::Minute => MICROS_PER_DAY / 1440,
        DayTimeField::Second => 1,
    };
    Err(datetime_overflow_error(format!(
        "add {} to the time value TIME '{}'",
        format_dt_ansi(micros - micros % unit, field, field),
        format_time_sql_literal(nanos, precision)
    )))
}

// A row failure: `Value` is a Spark error (NULL under TRY); `Horizon` is an engine refusal
// that TRY must not hide.
enum Fail {
    Value(UdfValueError),
    Horizon,
}

impl From<ZoneConvError> for Fail {
    fn from(e: ZoneConvError) -> Self {
        match e {
            // `instantToMicros` / `ChronoUnit.MICROS.between`: `Math.*Exact` on a long.
            ZoneConvError::Overflow => Fail::Value(plain_arithmetic_error("long overflow")),
            ZoneConvError::UnsupportedIanaRange => Fail::Horizon,
        }
    }
}

impl From<UdfValueError> for Fail {
    fn from(e: UdfValueError) -> Self {
        Fail::Value(e)
    }
}

// `UnaryMinus` of an ANSI interval is `IntervalMathUtils.negateExact` in every mode.
fn neg32(v: i64, negate: bool) -> Result<i32, Fail> {
    let v = v as i32;
    if negate { v.checked_neg().ok_or_else(|| Fail::Value(interval_overflow_error())) } else { Ok(v) }
}
fn neg64(v: i64, negate: bool) -> Result<i64, Fail> {
    if negate { v.checked_neg().ok_or_else(|| Fail::Value(interval_overflow_error())) } else { Ok(v) }
}

struct Plan {
    op: DatetimeIntervalOp,
    zone: SparkZone,
    try_mode: bool,
}

impl Plan {
    // Whether `SubtractTimestamps` runs on TIMESTAMP_NTZ, and so in UTC.
    fn ntz(&self) -> bool {
        matches!(
            self.op,
            DatetimeIntervalOp::SubtractTimestamps { left: TsSource::Ntz, .. }
                | DatetimeIntervalOp::SubtractTimestamps { right: TsSource::Ntz, .. }
        )
    }

    // Spark's implicit cast of a `SubtractTimestamps` operand to the common timestamp type.
    fn to_common(&self, v: i64, src: TsSource) -> Result<i64, ZoneConvError> {
        match (src, self.ntz()) {
            (TsSource::Date, true) => v.checked_mul(MICROS_PER_DAY).ok_or(ZoneConvError::Overflow),
            (TsSource::Date, false) => date_to_micros(v as i32, self.zone),
            (TsSource::Ltz, true) => i64::try_from(wall_micros(self.zone.utc_micros_to_local_checked(v)?))
                .map_err(|_| ZoneConvError::Overflow),
            _ => Ok(v),
        }
    }

    // Whether the left operand has an implicit cast that can fail on its own.
    fn casts_left(&self) -> bool {
        use DatetimeIntervalOp as Op;
        match &self.op {
            Op::DateAddDt { .. } => true,
            Op::SubtractTimestamps { left, .. } => {
                *left == TsSource::Date || (*left == TsSource::Ltz && self.ntz())
            }
            _ => false,
        }
    }

    // The left operand as Spark's left child yields it, before the right child is looked at.
    fn left(&self, a: i64) -> Result<i64, Fail> {
        use DatetimeIntervalOp as Op;
        Ok(match &self.op {
            Op::DateAddDt { .. } => date_to_micros(a as i32, self.zone)?,
            Op::SubtractTimestamps { left, .. } => self.to_common(a, *left)?,
            _ => a,
        })
    }

    // `a` comes from `left`. Date values travel as epoch days, everything else as its
    // physical i64.
    fn eval(&self, a: i64, b: i64) -> Result<i64, Fail> {
        use DatetimeIntervalOp as Op;
        Ok(match &self.op {
            Op::DateAddYm { negate } => i64::from(
                date_add_months(a as i32, neg32(b, *negate)?).ok_or_else(epoch_days_overflow_error)?,
            ),
            Op::DateAddDays { negate } => {
                // `ExtractANSIIntervalDays` then Spark `DateAdd`'s wrapping int addition; the
                // day count (|micros / MICROS_PER_DAY| <= 106751991) always negates.
                let days = (b / MICROS_PER_DAY) as i32;
                i64::from((a as i32).wrapping_add(if *negate { -days } else { days }))
            }
            Op::DateAddDt { negate, .. } => timestamp_add_day_time(a, neg64(b, *negate)?, self.zone)?,
            Op::TimestampAddYm { negate, .. } => {
                timestamp_add_months(a, neg32(b, *negate)?, self.zone)?
            }
            Op::TimestampAddDt { negate, .. } => {
                timestamp_add_day_time(a, neg64(b, *negate)?, self.zone)?
            }
            Op::SubtractDates {} => (a as i32)
                .checked_sub(b as i32)
                .ok_or_else(|| plain_arithmetic_error("integer overflow"))
                .and_then(|d| {
                    i64::from(d)
                        .checked_mul(MICROS_PER_DAY)
                        .ok_or_else(|| plain_arithmetic_error("long overflow"))
                })?,
            Op::SubtractTimestamps { right, .. } => {
                let zone = if self.ntz() { SparkZone::Fixed(0) } else { self.zone };
                subtract_timestamps(a, self.to_common(b, *right)?, zone)?
            }
            Op::TimeAddDt { negate, precision, end } => {
                time_add_interval(a, *precision, neg64(b, *negate)?, *end)?
            }
        })
    }
}

// ---------------------------------------------------------------------------
// spark.datetime_interval@1
// ---------------------------------------------------------------------------

struct SparkDatetimeIntervalUdf;

impl ScalarUdf for SparkDatetimeIntervalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "datetime_interval", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("datetime_interval expects 2 args".into()).into());
        }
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
        use DataType::{Date32, Int32, Int64, TimestampMicros};
        use DatetimeIntervalOp as Op;
        let cfg: DatetimeIntervalPayload = decode_bounded(payload, "datetime_interval payload")?;
        let invalid = |m: String| UdfError::Fatal(UdfFatalError::InvalidPayload(m));
        let (args, ret, tz) = match &cfg.op {
            Op::DateAddYm { .. } => ([Date32, Int32], Date32, None),
            Op::DateAddDays { .. } => ([Date32, Int64], Date32, None),
            Op::DateAddDt { tz, .. } => ([Date32, Int64], TimestampMicros, Some(tz)),
            Op::TimestampAddYm { tz, .. } => ([TimestampMicros, Int32], TimestampMicros, Some(tz)),
            Op::TimestampAddDt { tz, .. } => ([TimestampMicros, Int64], TimestampMicros, Some(tz)),
            Op::SubtractDates {} => ([Date32, Date32], Int64, None),
            Op::SubtractTimestamps { tz, left, right } => {
                if (*left, *right) == (TsSource::Date, TsSource::Date) {
                    return Err(invalid("datetime_interval DATE - DATE is not a timestamp difference".into()));
                }
                let ty = |s: &TsSource| if *s == TsSource::Date { Date32 } else { TimestampMicros };
                ([ty(left), ty(right)], Int64, Some(tz))
            }
            Op::TimeAddDt { precision, end, .. } => {
                if *precision > 9 || DayTimeField::from_u8(*end).is_none() {
                    return Err(invalid(format!(
                        "datetime_interval time precision {precision} / end field {end} out of range"
                    )));
                }
                ([Int64, Int64], Int64, None)
            }
        };
        if arg_types != args {
            return Err(UdfFatalError::ContractViolation(format!(
                "datetime_interval {:?} expects {args:?}, got {arg_types:?}",
                cfg.op
            ))
            .into());
        }
        let zone = match tz {
            Some(tz) => resolve_spark_zone(tz)
                .ok_or_else(|| invalid(format!("datetime_interval unknown zone {tz:?}")))?,
            None => SparkZone::Fixed(0),
        };
        // TRY recovers every Spark error; only the IANA horizon refusal still raises.
        let infallible = matches!(cfg.op, Op::DateAddDays { .. })
            || (cfg.try_mode && matches!(zone, SparkZone::Fixed(_)));
        let plan = Plan { op: cfg.op, zone, try_mode: cfg.try_mode };
        // A left cast must also run on rows whose right operand is NULL, so those rows reach
        // the kernel and it produces their NULLs itself.
        let casts_left = plan.casts_left();
        Ok((
            UdfFacts {
                return_type: ret.clone(),
                volatility: Volatility::Immutable,
                fallibility: if infallible { Fallibility::Infallible } else { Fallibility::Fallible },
                nullable: cfg.try_mode || casts_left,
                null_handling: if casts_left { NullHandling::CalledOnNullInput } else { NullHandling::Strict },
            },
            Arc::new(plan.shared(ret)),
        ))
    }
}

struct Shared {
    plan: Arc<Plan>,
    ret: DataType,
}

impl Plan {
    fn shared(self, ret: DataType) -> Shared {
        Shared { plan: Arc::new(self), ret }
    }
}

impl BoundUdf for Shared {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(Shared { plan: Arc::clone(&self.plan), ret: self.ret.clone() }))
    }
}

enum Col<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl Col<'_> {
    fn get(&self, i: usize) -> i64 {
        match self {
            Col::I32(v) => i64::from(v[i]),
            Col::I64(v) => v[i],
        }
    }
}

fn col(v: &Vector) -> Result<(Col<'_>, Option<&Bitmap>), UdfError> {
    Ok(match v {
        Vector::Flat(FlatVector::Int32 { values, nulls } | FlatVector::Date32 { values, nulls }) => {
            (Col::I32(values), nulls.as_ref())
        }
        Vector::Flat(
            FlatVector::Int64 { values, nulls } | FlatVector::TimestampMicros { values, nulls },
        ) => (Col::I64(values), nulls.as_ref()),
        _ => {
            return Err(UdfFatalError::ContractViolation(
                "datetime_interval expects flat Date32/Int32/Int64/TimestampMicros".into(),
            )
            .into());
        }
    })
}

impl UdfState for Shared {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let (a, an) = col(&batch.args()[0])?;
        let (b, bn) = col(&batch.args()[1])?;
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let value = if an.is_some_and(|m| !m.is_set(i)) {
                None
            } else {
                let right_null = bn.is_some_and(|m| !m.is_set(i));
                let row = self.plan.left(a.get(i)).and_then(|l| {
                    if right_null { Ok(None) } else { self.plan.eval(l, b.get(i)).map(Some) }
                });
                match row {
                    Ok(v) => v,
                    Err(Fail::Value(_)) if self.plan.try_mode => None,
                    Err(Fail::Value(e)) => return Err(e.into()),
                    Err(Fail::Horizon) => return Err(iana_horizon_udf_error()),
                }
            };
            if value.is_none() {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
            }
            out.push(value.unwrap_or(0));
        }
        let nulls = nulls.map(MutableBitmap::freeze);
        Ok(Vector::Flat(match self.ret {
            DataType::Date32 => {
                let mut days = MutableBuffer::<i32>::with_capacity(n);
                for v in out.freeze().iter() {
                    days.push(*v as i32);
                }
                FlatVector::Date32 { values: days.freeze(), nulls }
            }
            DataType::TimestampMicros => FlatVector::TimestampMicros { values: out.freeze(), nulls },
            _ => FlatVector::Int64 { values: out.freeze(), nulls },
        }))
    }
}
