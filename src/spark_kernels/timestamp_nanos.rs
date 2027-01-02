//! `spark.ts_nanos_cast@1`: Spark 4.3.0 casts to and from `TIMESTAMP_NTZ(p)` /
//! `TIMESTAMP_LTZ(p)` with `p` in `7..=9` (`Cast.castToTimestamp{NTZ,LTZ}Nanos`,
//! `castToString`, `castToDate`, `castToTime`, `castToTimestamp{,NTZ}`).
//!
//! A nanosecond timestamp travels as `Decimal(22, 0)`: signed epoch nanoseconds, a UTC instant
//! for LTZ and a UTC-grid wall clock for NTZ (`epochMicros * 1000 + nanosWithinMicro`, the
//! whole `TimestampNanosVal` domain). Every value is already floored to its precision.

use std::sync::Arc;

use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_value::ScalarValue;
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder, Vector};
use serde::{Deserialize, Serialize};

use super::cast::{
    SparkZone, ZoneConvError, cast_invalid_input_error, iana_horizon_udf_error, is_unverified_zone_id, java_trim,
    names_unverified_zone, parse_spark_ts_segments, resolve_spark_zone,
};
use super::datetime::{civil_from_days, days_from_civil};
use super::interval::plain_arithmetic_error;
use super::time::format_time_nanos;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};
use crate::errors::SparkExceptionKind;

/// Decimal precision of the epoch-nanosecond carrier: `i64` microseconds times 1000 plus 999.
pub const NANOS_CARRIER_PRECISION: u8 = 22;

const MICROS_PER_DAY: i64 = 86_400_000_000;
const NANOS_PER_DAY: i64 = 86_400_000_000_000;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkTsNanosCastUdf))?;
    Ok(())
}

/// One side of a nanosecond timestamp cast. `Timestamp` with precision 6 is the microsecond
/// `TIMESTAMP` / `TIMESTAMP_NTZ`; 7 to 9 is the nanosecond type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum TsNanosEnd {
    String,
    Date,
    Time { precision: u8 },
    Timestamp { precision: u8, ntz: bool },
}

impl TsNanosEnd {
    fn nanos(self) -> Option<(u8, bool)> {
        match self {
            Self::Timestamp { precision: p @ 7..=9, ntz } => Some((p, ntz)),
            _ => None,
        }
    }

    fn valid(self) -> bool {
        match self {
            Self::String | Self::Date => true,
            Self::Time { precision } => precision <= 9,
            Self::Timestamp { precision, .. } => (6..=9).contains(&precision),
        }
    }

    fn physical(self) -> DataType {
        match self {
            Self::String => DataType::Utf8,
            Self::Date => DataType::Date32,
            Self::Time { .. } => DataType::Int64,
            Self::Timestamp { precision: 6, .. } => DataType::TimestampMicros,
            Self::Timestamp { .. } => DataType::Decimal(NANOS_CARRIER_PRECISION, 0),
        }
    }

    /// Spark's `sql` name of the type, for `CAST_INVALID_INPUT`.
    fn sql_name(self) -> String {
        match self {
            Self::String => "STRING".into(),
            Self::Date => "DATE".into(),
            Self::Time { precision } => format!("TIME({precision})"),
            Self::Timestamp { precision: 6, ntz: true } => "TIMESTAMP_NTZ".into(),
            Self::Timestamp { precision: 6, ntz: false } => "TIMESTAMP".into(),
            Self::Timestamp { precision, ntz } => {
                format!("TIMESTAMP_{}({precision})", if ntz { "NTZ" } else { "LTZ" })
            }
        }
    }

    /// The family a value takes on this side: a wall clock (`true`) or an instant. STRING,
    /// DATE and TIME read or write the session-zone wall clock.
    fn wall_clock(self) -> bool {
        match self {
            Self::Timestamp { ntz, .. } => ntz,
            _ => true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TsNanosCastPayload {
    pub from: TsNanosEnd,
    pub to: TsNanosEnd,
    /// Session time zone.
    pub tz: String,
    /// STRING input: raise `CAST_INVALID_INPUT` instead of returning NULL.
    pub ansi: bool,
    /// TRY_CAST: an overflowing zone conversion returns NULL.
    pub try_mode: bool,
    /// TIME input: the query's `CURRENT_DATE` in the session zone (ComputeCurrentTime).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_date_days: Option<i32>,
    /// STRING input to LTZ: the query's current instant, for a time-only string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now_micros: Option<i64>,
}

impl TsNanosCastPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize ts_nanos_cast payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid ts_nanos_cast payload: {e}"))
    }
}

fn invalid(msg: impl Into<String>) -> UdfError {
    UdfError::Fatal(UdfFatalError::InvalidPayload(msg.into()))
}

struct SparkTsNanosCastUdf;

impl ScalarUdf for SparkTsNanosCastUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "ts_nanos_cast", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        // The payload pins the input type; `restore` checks it against these exactly.
        match req.argument_types {
            [t] => Ok(ResolvedSignature { argument_types: vec![t.clone()] }),
            _ => Err(UdfFatalError::ContractViolation("ts_nanos_cast expects 1 arg".into()).into()),
        }
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfFatalError::ContractViolation("ts_nanos_cast requires explicit payload".into()).into())
    }

    fn restore(&self, arg_types: &[DataType], payload: &[u8]) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = TsNanosCastPayload::decode(payload).map_err(invalid)?;
        let (from, to) = (cfg.from, cfg.to);
        let pair_ok = from.valid()
            && to.valid()
            && (from.nanos().is_some() || to.nanos().is_some())
            && from != to
            && match (from, to) {
                (TsNanosEnd::Timestamp { .. }, TsNanosEnd::Timestamp { .. }) => true,
                (TsNanosEnd::String | TsNanosEnd::Date | TsNanosEnd::Time { .. }, t) => t.nanos().is_some(),
                (f, TsNanosEnd::String | TsNanosEnd::Date | TsNanosEnd::Time { .. }) => f.nanos().is_some(),
            };
        if !pair_ok {
            return Err(invalid(format!("ts_nanos_cast unsupported pair {from:?} -> {to:?}")));
        }
        if arg_types != [from.physical()] {
            return Err(invalid(format!("ts_nanos_cast expects {} input, got {arg_types:?}", from.physical())));
        }
        let from_time = matches!(from, TsNanosEnd::Time { .. });
        if from_time != cfg.current_date_days.is_some() {
            return Err(invalid("ts_nanos_cast current_date_days is exactly for TIME input"));
        }
        if let Some(days) = cfg.current_date_days
            && !(-106_751_990..=106_751_990).contains(&days)
        {
            return Err(invalid(format!("ts_nanos_cast current_date_days {days} out of range")));
        }
        let from_string = from == TsNanosEnd::String;
        if cfg.now_micros.is_some() != (from_string && !to.wall_clock()) {
            return Err(invalid("ts_nanos_cast now_micros is exactly for STRING to TIMESTAMP_LTZ"));
        }
        if cfg.ansi && (!from_string || cfg.try_mode) {
            return Err(invalid("ts_nanos_cast ansi is only for a non-TRY STRING input"));
        }
        // The session-zone check of the analyzer: JDK 17 rejects or lacks these IDs.
        if is_unverified_zone_id(java_trim(&cfg.tz)) {
            return Err(invalid(format!("ts_nanos_cast zone {} unverified against the JDK", cfg.tz)));
        }
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| invalid(format!("unknown zone {}", cfg.tz)))?;
        // TIME -> LTZ stays on CURRENT_DATE: once both ends of that day convert, no row can fail.
        if let Some(days) = cfg.current_date_days
            && !to.wall_clock()
        {
            let (y, m, d) = civil_from_days(i64::from(days));
            let day_ok = zone.local_to_utc_micros_checked(y, m, d, 0, 0, 0, 0).is_ok()
                && zone.local_to_utc_micros_checked(y, m, d, 23, 59, 59, 999_999).is_ok();
            if !day_ok {
                return Err(invalid("ts_nanos_cast current_date_days outside the session zone range"));
            }
        }
        // Only a family change reads the zone; a STRING parse may name its own zone, and DATE
        // to NTZ can overflow (`Math.multiplyExact`).
        let zoned = from.wall_clock() != to.wall_clock() && !matches!(zone, SparkZone::Fixed(0));
        let fallible = from_string || (zoned && !from_time) || from == TsNanosEnd::Date;
        let facts = UdfFacts {
            return_type: to.physical(),
            volatility: Volatility::Immutable,
            fallibility: if fallible { Fallibility::Fallible } else { Fallibility::Infallible },
            // Under TRY only a fallible row turns into NULL.
            nullable: (from_string && !cfg.ansi) || (cfg.try_mode && fallible),
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(TsNanosCast { cfg, zone })))
    }
}

struct TsNanosCast {
    cfg: TsNanosCastPayload,
    zone: SparkZone,
}

impl BoundUdf for TsNanosCast {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(TsNanosCast { cfg: self.cfg.clone(), zone: self.zone }))
    }
}

/// A row that yields NULL instead of a value.
struct NullRow;

/// The `TimestampNanosVal` domain: `i64` epoch micros times 1000 plus 0 to 999 nanoseconds.
/// `DECIMAL(22, 0)` holds wider values, which no producer of a valid plan emits.
pub const NANOS_MIN: i128 = i64::MIN as i128 * 1000;
pub const NANOS_MAX: i128 = i64::MAX as i128 * 1000 + 999;

/// `(epoch micros, nanos within the micro in 0..=999)`, flooring toward negative infinity, of a
/// carrier value of `precision`; a value outside the domain or below the precision is refused.
fn split(nanos: i128, precision: u8) -> Result<(i64, i64), UdfError> {
    let step = 10_i128.pow(u32::from(9 - precision.min(9)));
    if !(NANOS_MIN..=NANOS_MAX).contains(&nanos) || nanos.rem_euclid(step) != 0 {
        return Err(UdfFatalError::ContractViolation(format!(
            "ts_nanos_cast input {nanos} is not a TIMESTAMP({precision}) value"
        ))
        .into());
    }
    // In the domain the quotient fits an i64.
    Ok((nanos.div_euclid(1000) as i64, nanos.rem_euclid(1000) as i64))
}

/// `truncateNanosWithinMicroToPrecision` / `truncateTimeToPrecision` for `precision <= 9`.
fn floor_to(nanos: i64, precision: u8) -> i64 {
    let step = 10_i64.pow(u32::from(9 - precision.min(9)));
    nanos - nanos.rem_euclid(step)
}

impl TsNanosCast {
    fn zone_error(&self, e: ZoneConvError) -> Result<NullRow, UdfError> {
        match e {
            ZoneConvError::UnsupportedIanaRange => Err(iana_horizon_udf_error()),
            ZoneConvError::Overflow if self.cfg.try_mode => Ok(NullRow),
            // Spark: `Math.*Exact` in `daysToMicros` / `instantToMicros` / `convertTz`.
            ZoneConvError::Overflow => Err(plain_arithmetic_error("long overflow").into()),
        }
    }

    /// `parseTimestampToLocalDateTime` (NTZ, `allowTimeZone = true`) or
    /// `parseTimestampToInstant` (LTZ): `(micros, nanos within the micro)` or `None`.
    fn parse(&self, s: &str, wall_clock: bool) -> Result<Option<(i64, i64)>, UdfError> {
        // Spark resolves the zone with `ZoneId.of` for TIMESTAMP_NTZ too.
        if names_unverified_zone(s) {
            return Err(super::complex::refusal_error(
                "U-literal-zone",
                "timestamp string zone ID unverified against the JDK",
            )
            .into());
        }
        let Some(p) = parse_spark_ts_segments(s) else {
            return Ok(None);
        };
        let sub = i64::from(p.nanos_within_micro);
        if wall_clock {
            if p.just_time {
                return Ok(None);
            }
            let us = SparkZone::Fixed(0).local_to_utc_micros(p.year, p.month, p.day, p.hour, p.min, p.sec, p.micro);
            return Ok(us.map(|us| (us, sub)));
        }
        let zone = p.zone.unwrap_or(self.zone);
        let (year, month, day) = if p.just_time {
            let now = self.cfg.now_micros.ok_or_else(|| invalid("ts_nanos_cast missing now_micros"))?;
            let (y, m, d, _, _, _, _) = zone.utc_micros_to_local_checked(now).map_err(|_| iana_horizon_udf_error())?;
            (y, m, d)
        } else {
            (p.year, p.month, p.day)
        };
        match zone.local_to_utc_micros_checked(year, month, day, p.hour, p.min, p.sec, p.micro) {
            Ok(us) => Ok(Some((us, sub))),
            Err(ZoneConvError::Overflow) => Ok(None),
            Err(ZoneConvError::UnsupportedIanaRange) => Err(iana_horizon_udf_error()),
        }
    }

    /// One non-NULL row: `Ok(None)` is a NULL result.
    fn row(&self, v: &ScalarValue) -> Result<Option<ScalarValue>, UdfError> {
        let (from, to) = (self.cfg.from, self.cfg.to);
        // 1. The value as `(micros, sub-micro nanos)` in the source family.
        let (mut micros, sub, wall) = match (from, v) {
            (TsNanosEnd::String, ScalarValue::Utf8(s)) => match self.parse(s, to.wall_clock())? {
                Some((us, sub)) => (us, sub, to.wall_clock()),
                None if self.cfg.ansi => {
                    return Err(cast_invalid_input_error(
                        &super::string::spark_sql_string_param(s),
                        "STRING",
                        &to.sql_name(),
                        SparkExceptionKind::DateTime,
                    )
                    .into());
                }
                None => return Ok(None),
            },
            (TsNanosEnd::Date, ScalarValue::Date32(d)) if to.wall_clock() => {
                match i64::from(*d).checked_mul(MICROS_PER_DAY) {
                    Some(us) => (us, 0, true),
                    None if self.cfg.try_mode => return Ok(None),
                    None => return Err(plain_arithmetic_error("long overflow").into()),
                }
            }
            (TsNanosEnd::Date, ScalarValue::Date32(d)) => match self.zone.start_of_day_micros_checked(*d) {
                Ok(us) => (us, 0, false),
                Err(e) => {
                    self.zone_error(e)?;
                    return Ok(None);
                }
            },
            (TsNanosEnd::Time { .. }, ScalarValue::Int64(nod)) if (0..NANOS_PER_DAY).contains(nod) => {
                let days = i64::from(self.cfg.current_date_days.unwrap_or_default());
                (days * MICROS_PER_DAY + nod / 1000, nod % 1000, true)
            }
            (TsNanosEnd::Timestamp { precision: 6, ntz }, ScalarValue::TimestampMicros(us)) => (*us, 0, ntz),
            (TsNanosEnd::Timestamp { precision, ntz }, ScalarValue::Decimal128(n, _, _)) => {
                let (us, sub) = split(*n, precision)?;
                (us, sub, ntz)
            }
            _ => return Err(UdfFatalError::ContractViolation(format!("ts_nanos_cast bad input {v:?}")).into()),
        };
        // 2. STRING, DATE and TIME targets read the session-zone wall clock: take an
        // instant's local fields directly (`SparkDateTimeUtils` formats or extracts them), as
        // its local micros need not fit an i64. Zone offsets are whole seconds, so `sub` is
        // unchanged.
        if !matches!(to, TsNanosEnd::Timestamp { .. }) {
            let (days, nod_us) = if wall {
                (micros.div_euclid(MICROS_PER_DAY), micros.rem_euclid(MICROS_PER_DAY))
            } else {
                match self.zone.utc_micros_to_local_checked(micros) {
                    Ok((y, m, d, h, min, sec, us)) => (
                        days_from_civil(y, m, d),
                        i64::from((h * 60 + min) * 60 + sec) * 1_000_000 + i64::from(us),
                    ),
                    Err(e) => {
                        self.zone_error(e)?;
                        return Ok(None);
                    }
                }
            };
            return Ok(Some(match to {
                // A local date from an i64 instant is within about 292,000 years of 1970.
                TsNanosEnd::Date => ScalarValue::Date32(days as i32),
                TsNanosEnd::Time { precision } => ScalarValue::Int64(floor_to(nod_us * 1000 + sub, precision)),
                _ => {
                    let precision = from.nanos().map_or(9, |(p, _)| p);
                    ScalarValue::Utf8(format_wall_nanos(days, nod_us * 1000 + floor_to(sub, precision)))
                }
            }));
        }
        // 3. Change family through the session zone (`convertTz`; TIME, DATE and STRING
        // sources are session wall clocks).
        if wall != to.wall_clock() {
            match self.zone.convert_ntz_ltz_checked(micros, to.wall_clock()) {
                Ok(us) => micros = us,
                Err(e) => {
                    self.zone_error(e)?;
                    return Ok(None);
                }
            }
        }
        // 4. The target timestamp. Source values are floored to their precision already.
        Ok(Some(match to {
            TsNanosEnd::Timestamp { precision: 6, .. } => ScalarValue::TimestampMicros(micros),
            TsNanosEnd::Timestamp { precision, .. } => ScalarValue::Decimal128(
                i128::from(micros) * 1000 + i128::from(floor_to(sub, precision)),
                NANOS_CARRIER_PRECISION,
                0,
            ),
            _ => unreachable!("non-timestamp targets returned above"),
        }))
    }
}

/// `TimestampFormatter.getFractionFormatter(UTC).format`: `yyyy-MM-dd HH:mm:ss` and the
/// fraction without trailing zeros.
pub(crate) fn format_wall_nanos(days: i64, nanos_of_day: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    debug_assert_eq!(days_from_civil(y, m, d), days);
    let sign = if y < 0 {
        "-"
    } else if y > 9999 {
        "+"
    } else {
        ""
    };
    format!("{sign}{:04}-{m:02}-{d:02} {}", y.unsigned_abs(), format_time_nanos(nanos_of_day))
}

impl UdfState for TsNanosCast {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let arg = &batch.args()[0];
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let v = arg.get_scalar(i);
            rows.push(if matches!(v, ScalarValue::Null(_)) { None } else { self.row(&v)? });
        }
        if self.cfg.to == TsNanosEnd::String {
            let mut out =
                StringViewBuilder::try_with_capacity(n).map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            for r in &rows {
                match r {
                    Some(ScalarValue::Utf8(s)) => {
                        out.try_append_str(s).map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?
                    }
                    _ => out.append_null(),
                }
            }
            return Ok(Vector::Flat(out.finish()));
        }
        let nulls = rows.iter().any(Option::is_none).then(|| {
            let mut bm = MutableBitmap::new_all_set(n);
            rows.iter().enumerate().filter(|(_, r)| r.is_none()).for_each(|(i, _)| bm.unset(i));
            bm.freeze()
        });
        fn column<T: Copy + Default + Send + Sync + 'static>(rows: &[Option<ScalarValue>], f: impl Fn(&ScalarValue) -> Option<T>) -> MutableBuffer<T> {
            let mut out = MutableBuffer::<T>::with_capacity(rows.len());
            rows.iter().for_each(|r| out.push(r.as_ref().and_then(&f).unwrap_or_default()));
            out
        }
        let int64 = |v: &ScalarValue| match v {
            ScalarValue::Int64(x) | ScalarValue::TimestampMicros(x) => Some(*x),
            _ => None,
        };
        Ok(Vector::Flat(match self.cfg.to {
            TsNanosEnd::String => unreachable!("handled above"),
            TsNanosEnd::Date => FlatVector::Date32 {
                values: column(&rows, |v| if let ScalarValue::Date32(d) = v { Some(*d) } else { None }).freeze(),
                nulls,
            },
            TsNanosEnd::Time { .. } => FlatVector::Int64 { values: column(&rows, int64).freeze(), nulls },
            TsNanosEnd::Timestamp { precision: 6, .. } => {
                FlatVector::TimestampMicros { values: column(&rows, int64).freeze(), nulls }
            }
            TsNanosEnd::Timestamp { .. } => FlatVector::Decimal128 {
                values: column(&rows, |v| if let ScalarValue::Decimal128(x, _, _) = v { Some(*x) } else { None })
                    .freeze(),
                precision: NANOS_CARRIER_PRECISION,
                scale: 0,
                nulls,
            },
        }))
    }
}
