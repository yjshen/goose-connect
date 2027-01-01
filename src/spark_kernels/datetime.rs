//! Vectorized Spark datetime scalar kernels:
//! - `spark.make_date@1` (`make_date(year, month, day)`)
//! - `spark.next_day@1` (`next_day(start_date, day_of_week)`)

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
    Ok(())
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

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0) && (year % 100 != 0 || year % 400 == 0)
}

fn month_length(year: i32, month: i32) -> i32 {
    match month {
        2 => if is_leap_year(year) { 29 } else { 28 },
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

/// Proleptic Gregorian civil date to days since 1970-01-01 (Howard Hinnant's algorithm),
/// supporting Java `LocalDate`'s full `[-999_999_999, 999_999_999]` year range in `i64`.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Validates `(year, month, day)` matching Java `LocalDate.of(year, month, day)` field checks
/// and error messages verbatim.
fn validate_make_date(year: i32, month: i32, day: i32) -> Result<i64, String> {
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
    Ok(days_from_civil(i64::from(year), i64::from(month), i64::from(day)))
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

fn epoch_days_overflow_error() -> UdfValueError {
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
