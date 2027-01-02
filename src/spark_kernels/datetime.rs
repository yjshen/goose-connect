//! Vectorized Spark datetime scalar kernels:
//! - `spark.make_date@1` (`make_date(year, month, day)`)
//! - `spark.next_day@1` (`next_day(start_date, day_of_week)`)
//! - `spark.date_part@1` (`year`, `month`, `day`/`dayofmonth`, `quarter`, `dayofweek`, `dayofyear`, `weekofyear`)
//! - `spark.date_add_months@1` (`DATE ± INTERVAL ... YEAR|MONTH|YEAR TO MONTH`)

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

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkMakeDateUdf))?;
    builder.register_scalar(Arc::new(SparkNextDayUdf))?;
    builder.register_scalar(Arc::new(SparkDatePartUdf))?;
    builder.register_scalar(Arc::new(SparkDateAddMonthsUdf))?;
    Ok(())
}

/// Howard Hinnant's proleptic Gregorian algorithm: days since 1970-01-01 -> (year, month 1..=12, day 1..=31).
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + i64::from(m <= 2);
    (y, m as u32, d as u32)
}

/// Howard Hinnant's proleptic Gregorian algorithm: (year, month 1..=12, day 1..=31) -> days since 1970-01-01.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[inline]
fn is_leap_year(y: i64) -> bool {
    (y.rem_euclid(4) == 0 && y.rem_euclid(100) != 0) || y.rem_euclid(400) == 0
}

#[inline]
fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(y) { 29 } else { 28 },
        _ => unreachable!(),
    }
}

/// Exact Spark `DateTimeUtils.dateAddMonths(days, months)` (`LocalDate.ofEpochDay(days).plusMonths(months)`).
/// Returns `None` only if the resulting epoch day overflows `i32`.
pub fn date_add_months(days: i32, months: i32) -> Option<i32> {
    let (y, m, d) = civil_from_days(i64::from(days));
    let total_months = y.checked_mul(12)?.checked_add(i64::from(m - 1))?.checked_add(i64::from(months))?;
    let new_y = total_months.div_euclid(12);
    let new_m = (total_months.rem_euclid(12) + 1) as u32;
    let new_d = d.min(days_in_month(new_y, new_m));
    let out_days = days_from_civil(new_y, new_m, new_d);
    i32::try_from(out_days).ok()
}

/// Extracts a Spark `GetDateField` integer part from epoch days (`Date32`).
pub fn extract_date_part(days: i32, field: DatePartField) -> i32 {
    let d64 = i64::from(days);
    match field {
        DatePartField::Year => civil_from_days(d64).0 as i32,
        DatePartField::Month => civil_from_days(d64).1 as i32,
        DatePartField::DayOfMonth => civil_from_days(d64).2 as i32,
        DatePartField::Quarter => ((civil_from_days(d64).1 - 1) / 3 + 1) as i32,
        DatePartField::DayOfWeek => ((d64 + 4).rem_euclid(7) + 1) as i32,
        DatePartField::DayOfYear => {
            let (y, _, _) = civil_from_days(d64);
            (d64 - days_from_civil(y, 1, 1) + 1) as i32
        }
        DatePartField::WeekOfYear => {
            // ISO-8601 week number (Monday = 1 .. Sunday = 7; week 1 contains first Thursday).
            let dow_mon1 = (d64 + 3).rem_euclid(7) + 1;
            let thu_days = d64 + (4 - dow_mon1);
            let (thu_y, _, _) = civil_from_days(thu_days);
            let thu_doy0 = thu_days - days_from_civil(thu_y, 1, 1);
            (thu_doy0 / 7 + 1) as i32
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnsiPayload {
    pub ansi: bool,
}

impl AnsiPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize datetime payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self { ansi: true });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid datetime payload: {e}"))
    }
}

// ---------------------------------------------------------------------------
// spark.make_date@1
// ---------------------------------------------------------------------------

const MIN_JAVA_YEAR: i32 = -999_999_999;
const MAX_JAVA_YEAR: i32 = 999_999_999;

fn month_length(year: i32, month: i32) -> i32 {
    match month {
        2 => if is_leap_year(i64::from(year)) { 29 } else { 28 },
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn month_upper_name(month: i32) -> &'static str {
    match month {
        1 => "JANUARY",
        2 => "FEBRUARY",
        3 => "MARCH",
        4 => "APRIL",
        5 => "MAY",
        6 => "JUNE",
        7 => "JULY",
        8 => "AUGUST",
        9 => "SEPTEMBER",
        10 => "OCTOBER",
        11 => "NOVEMBER",
        12 => "DECEMBER",
        _ => "",
    }
}

/// Validates `(year, month, day)` matching Java `LocalDate.of(year, month, day)` field checks
/// and error messages verbatim.
pub(super) fn validate_make_date(year: i32, month: i32, day: i32) -> Result<i64, String> {
    if !(MIN_JAVA_YEAR..=MAX_JAVA_YEAR).contains(&year) {
        return Err(format!(
            "Invalid value for Year (valid values -999999999 - 999999999): {year}"
        ));
    }
    if !(1..=12).contains(&month) {
        return Err(format!(
            "Invalid value for MonthOfYear (valid values 1 - 12): {month}"
        ));
    }
    if !(1..=31).contains(&day) {
        return Err(format!(
            "Invalid value for DayOfMonth (valid values 1 - 28/31): {day}"
        ));
    }
    if day > month_length(year, month) {
        if month == 2 && day == 29 {
            return Err(format!(
                "Invalid date 'February 29' as '{year}' is not a leap year"
            ));
        }
        return Err(format!("Invalid date '{} {day}'", month_upper_name(month)));
    }
    Ok(days_from_civil(i64::from(year), month as u32, day as u32))
}

fn date_out_of_bounds_error(range_msg: String) -> UdfValueError {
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

pub(super) fn epoch_days_overflow_error() -> UdfValueError {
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

struct SparkMakeDateUdf;

impl ScalarUdf for SparkMakeDateUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "make_date", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument(
                "spark.make_date expects 3 arguments".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Int32, DataType::Int32, DataType::Int32],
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
        let cfg = AnsiPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Date32,
            volatility: Volatility::Immutable,
            // Date32 i32 epoch-day overflow throws ARITHMETIC_OVERFLOW in both ANSI and legacy.
            fallibility: Fallibility::Fallible,
            nullable: !cfg.ansi,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkMakeDateBound { ansi: cfg.ansi })))
    }
}

struct SparkMakeDateBound {
    ansi: bool,
}

impl BoundUdf for SparkMakeDateBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMakeDateState { ansi: self.ansi }))
    }
}

struct SparkMakeDateState {
    ansi: bool,
}

impl UdfState for SparkMakeDateState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values: years, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.make_date expected Int32 year".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: months, .. }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("spark.make_date expected Int32 month".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: days, .. }) = &batch.args()[2] else {
            return Err(UdfFatalError::ContractViolation("spark.make_date expected Int32 day".into()).into());
        };

        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let y = years[i];
            let m = months[i];
            let d = days[i];
            match validate_make_date(y, m, d) {
                Ok(epoch_days) => match i32::try_from(epoch_days) {
                    Ok(days32) => out.push(days32),
                    Err(_) => return Err(epoch_days_overflow_error().into()),
                },
                Err(msg) if self.ansi => return Err(date_out_of_bounds_error(msg).into()),
                Err(_) => {
                    out.push(0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Date32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.next_day@1
// ---------------------------------------------------------------------------

fn parse_day_of_week(s: &str) -> Option<i32> {
    // Matches Spark `DateTimeUtils.scala:483-490`: Thursday = 0 (1970-01-01 is Thursday).
    Some(match s.to_ascii_uppercase().as_str() {
        "TH" | "THU" | "THURSDAY" => 0,
        "FR" | "FRI" | "FRIDAY" => 1,
        "SA" | "SAT" | "SATURDAY" => 2,
        "SU" | "SUN" | "SUNDAY" => 3,
        "MO" | "MON" | "MONDAY" => 4,
        "TU" | "TUE" | "TUESDAY" => 5,
        "WE" | "WED" | "WEDNESDAY" => 6,
        _ => return None,
    })
}

fn illegal_day_of_week_error(input: &str) -> UdfValueError {
    let spark = SparkErrorSite::new("ILLEGAL_DAY_OF_WEEK", SparkExceptionKind::SparkIllegalArgument)
        .error(vec![input.into()]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "ILLEGAL_DAY_OF_WEEK".into(),
            sqlstate: Some("22009".into()),
            exception_kind: Some(SparkExceptionKind::SparkIllegalArgument.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

struct SparkNextDayUdf;

impl ScalarUdf for SparkNextDayUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "next_day", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument(
                "spark.next_day expects 2 arguments".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Date32, DataType::Utf8],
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
        let cfg = AnsiPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Date32,
            volatility: Volatility::Immutable,
            fallibility: if cfg.ansi {
                Fallibility::Fallible
            } else {
                Fallibility::Infallible
            },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkNextDayBound { ansi: cfg.ansi })))
    }
}

struct SparkNextDayBound {
    ansi: bool,
}

impl BoundUdf for SparkNextDayBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkNextDayState { ansi: self.ansi }))
    }
}

struct SparkNextDayState {
    ansi: bool,
}

impl UdfState for SparkNextDayState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 { values: dates, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.next_day expected Date32".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 {
            views: dow_views,
            buffers: dow_bufs,
            ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("spark.next_day expected Utf8 dow".into()).into());
        };

        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let days = dates[i];
            let dow_str = dow_views[i].as_str(dow_bufs);
            let Some(target) = parse_day_of_week(dow_str) else {
                if self.ansi {
                    return Err(illegal_day_of_week_error(dow_str).into());
                }
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
                continue;
            };
            // Exact port of Spark `DateTimeUtils.getNextDateForDayOfWeek` (`DateTimeUtils.scala:518-519`):
            // `startDay + 1 + ((dayOfWeek - 1 - startDay) % 7 + 7) % 7` with JVM 32-bit wrapping arithmetic.
            let diff = target.wrapping_sub(1).wrapping_sub(days);
            let rem = ((diff % 7) + 7) % 7;
            out.push(days.wrapping_add(1).wrapping_add(rem));
        }
        Ok(Vector::Flat(FlatVector::Date32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.date_part@1 (year, month, day/dayofmonth, quarter, dayofweek, dayofyear, weekofyear)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DatePartField {
    Year,
    Month,
    DayOfMonth,
    Quarter,
    DayOfWeek,
    DayOfYear,
    WeekOfYear,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatePartPayload {
    pub field: DatePartField,
}

impl DatePartPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize date_part payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid date_part payload: {e}"))
    }
}

struct SparkDatePartUdf;

impl ScalarUdf for SparkDatePartUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "date_part", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "spark.date_part expects 1 argument".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Date32],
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
        let cfg = DatePartPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Int32,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkDatePartBound { field: cfg.field })))
    }
}

struct SparkDatePartBound {
    field: DatePartField,
}

impl BoundUdf for SparkDatePartBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkDatePartState { field: self.field }))
    }
}

struct SparkDatePartState {
    field: DatePartField,
}

impl UdfState for SparkDatePartState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 { values: dates, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.date_part expected Date32".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        for &d in dates.iter().take(n) {
            out.push(extract_date_part(d, self.field));
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.date_add_months@1 (Spark DateAddYMInterval / AddMonths)
// ---------------------------------------------------------------------------

struct SparkDateAddMonthsUdf;

impl ScalarUdf for SparkDateAddMonthsUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "date_add_months", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument(
                "spark.date_add_months expects 2 arguments".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Date32, DataType::Int32],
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
            return_type: DataType::Date32,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkDateAddMonthsBound)))
    }
}

struct SparkDateAddMonthsBound;

impl BoundUdf for SparkDateAddMonthsBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkDateAddMonthsState))
    }
}

struct SparkDateAddMonthsState;

impl UdfState for SparkDateAddMonthsState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 { values: dates, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.date_add_months expected Date32".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: months, .. }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("spark.date_add_months expected Int32 months".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        for i in 0..n {
            let res = date_add_months(dates[i], months[i]).ok_or_else(epoch_days_overflow_error)?;
            out.push(res);
        }
        Ok(Vector::Flat(FlatVector::Date32 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}
