//! Datetime and ANSI interval arithmetic verification suite:
//! - Pure kernel math: DST gap and overlap resolution under `America/Los_Angeles` and
//!   `Europe/London` (both overlap offsets preserved), the IANA transition horizon refusal,
//!   overflow, and `TIME` precision rules.
//! - Embedded SQL for every operator in ANSI, Legacy and TRY: leap years, negative months,
//!   proleptic year 0, unaligned internal interval values, overflow and negation errors.
//! - Valid-first single-field mutation `restore()` negative tests for `datetime_interval`.
//! - Real 2-worker distributed Parquet scan (`routing_mode == "DistributedCluster"`, both
//!   workers with `input_rows > 0`).
//! - Live side-by-side stock Apache Spark 4.3.0 parity under `UTC` and
//!   `America/Los_Angeles` (plus `America/Toronto` and `+05:30` spot checks): physical values,
//!   exact schema (`DataType.jsonValue()`), and full error `messageParameters`.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, DurationMicrosecondType, Int64Type, Time64NanosecondType, TimestampMicrosecondType,
};
use arrow_array::{ArrayRef, Date32Array, Int32Array, Int64Array, RecordBatch, TimestampMicrosecondArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema, TimeUnit};
use goose_dataframe::Database;
use goose_function::FunctionId;
use goose_ir::{ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use parquet::arrow::ArrowWriter;

use super::interval_arith_tests::{
    DistributedCluster, TempDir, compile_sql_with_views, embedded_db, parquet_view, run_embedded,
};
use crate::ir::Plan;
use crate::spark_kernels::{
    DatetimeIntervalOp as Op, DatetimeIntervalPayload, KERNEL_VERSION, SPARK_NAMESPACE, SparkZone,
    TsSource, ZoneConvError, resolve_spark_zone, spark_udf_registry, subtract_timestamps, time_add_interval,
    time_add_interval_precision, timestamp_add_day_time, timestamp_add_months,
};

const LA: &str = "America/Los_Angeles";
const LONDON: &str = "Europe/London";
const S: i64 = 1_000_000;
const DAY: i64 = 86_400 * S;
const HOUR_NS: i64 = 3_600_000_000_000;

// Epoch seconds of the wall-clock times used below (computed with Python `zoneinfo`).
const LA_OCT3_0130: i64 = 1_727_944_200;
const LA_DEC3_0130: i64 = 1_733_218_200;
const LA_NOV2_0130: i64 = 1_730_536_200;
const LA_NOV4_0130: i64 = 1_730_712_600;
const LA_OVERLAP_PDT: i64 = 1_730_622_600; // 2024-11-03 01:30 -07:00
const LA_OVERLAP_PST: i64 = 1_730_626_200; // 2024-11-03 01:30 -08:00
const LA_MAR9_0230: i64 = 1_709_980_200;
const LA_FEB10_0230: i64 = 1_707_561_000;
const LA_MAR10_0330: i64 = 1_710_066_600; // the gap 02:30 shifted forward
const LA_MAR10_0130: i64 = 1_710_063_000;
const LA_MAR11_0230: i64 = 1_710_149_400;
const LON_SEP27_0130: i64 = 1_727_397_000;
const LON_NOV27_0130: i64 = 1_732_671_000;
const LON_OCT26_0130: i64 = 1_729_902_600;
const LON_OCT28_0130: i64 = 1_730_079_000;
const LON_OVERLAP_BST: i64 = 1_729_989_000; // 2024-10-27 01:30 +01:00
const LON_OVERLAP_GMT: i64 = 1_729_992_600; // 2024-10-27 01:30 +00:00
const LON_MAR30_0130: i64 = 1_711_762_200;
const LON_FEB29_0130: i64 = 1_709_170_200;
const LON_MAR31_0230: i64 = 1_711_848_600; // the gap 01:30 shifted forward
const LA_2098_NOV15_NOON: i64 = 4_066_920_000;
const LA_2098_DEC15_NOON: i64 = 4_069_512_000;
const LA_2100_JUL1_NOON: i64 = 4_118_151_600;
const TORONTO: &str = "America/Toronto";
const TORONTO_1919_MAR31_START: i64 = -1_601_753_400; // 1919-03-31 00:30 -04:00

fn zone(name: &str) -> SparkZone {
    resolve_spark_zone(name).expect("zone")
}

fn conf(ansi: bool, tz: &str) -> HashMap<String, String> {
    let mut c = crate::default_conf();
    c.insert("spark.sql.ansi.enabled".into(), ansi.to_string());
    c.insert("spark.sql.session.timeZone".into(), tz.into());
    c
}

fn cell(col: &ArrayRef, row: usize) -> String {
    if col.is_null(row) {
        return "NULL".into();
    }
    match col.data_type() {
        ArrowType::Date32 => col.as_primitive::<Date32Type>().value(row).to_string(),
        ArrowType::Timestamp(TimeUnit::Microsecond, _) => {
            col.as_primitive::<TimestampMicrosecondType>().value(row).to_string()
        }
        ArrowType::Duration(TimeUnit::Microsecond) => {
            col.as_primitive::<DurationMicrosecondType>().value(row).to_string()
        }
        ArrowType::Time64(TimeUnit::Nanosecond) => {
            col.as_primitive::<Time64NanosecondType>().value(row).to_string()
        }
        ArrowType::Int32 => col.as_primitive::<arrow_array::types::Int32Type>().value(row).to_string(),
        ArrowType::Int64 => col.as_primitive::<Int64Type>().value(row).to_string(),
        ArrowType::Boolean => col.as_boolean().value(row).to_string(),
        other => panic!("unexpected arrow type {other:?}"),
    }
}

fn rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    batches
        .iter()
        .flat_map(|b| (0..b.num_rows()).map(move |r| b.columns().iter().map(|c| cell(c, r)).collect()))
        .collect()
}

/// First row of `SELECT <exprs>` as physical values, or `ERR: <message>`.
fn eval(db: &Arc<Database>, exprs: &str, ansi: bool, tz: &str) -> Result<Vec<String>, String> {
    let sql = format!("SELECT {exprs}");
    let compiled =
        compile_sql_with_views(&sql, &HashMap::new(), conf(ansi, tz)).map_err(|e| e.to_string())?;
    Ok(rows(&run_embedded(db, &compiled)?).remove(0))
}

fn micros(secs: &[i64]) -> Vec<String> {
    secs.iter().map(|s| (s * S).to_string()).collect()
}

// ---------------------------------------------------------------------------
// 1. Pure kernel math
// ---------------------------------------------------------------------------

#[test]
fn datetime_interval_kernel_dst_horizon_and_overflow() {
    let (la, lon, utc) = (zone(LA), zone(LONDON), zone("UTC"));
    let months = |s: i64, m: i32, z| timestamp_add_months(s * S, m, z).map(|v| v / S).map_err(|_| ());
    let dt = |s: i64, d: i64, z| timestamp_add_day_time(s * S, d, z).map(|v| v / S).map_err(|_| ());

    // Overlap: the result keeps the offset of the original instant when it is still valid.
    assert_eq!(months(LA_OCT3_0130, 1, la), Ok(LA_OVERLAP_PDT));
    assert_eq!(months(LA_DEC3_0130, -1, la), Ok(LA_OVERLAP_PST));
    assert_eq!(months(LA_OVERLAP_PDT, 0, la), Ok(LA_OVERLAP_PDT));
    assert_eq!(months(LA_OVERLAP_PST, 0, la), Ok(LA_OVERLAP_PST));
    assert_eq!(dt(LA_NOV2_0130, DAY, la), Ok(LA_OVERLAP_PDT));
    assert_eq!(dt(LA_NOV4_0130, -DAY, la), Ok(LA_OVERLAP_PST));
    assert_eq!(dt(LA_OVERLAP_PDT, DAY, la), Ok(LA_NOV4_0130));
    assert_eq!(dt(LA_OVERLAP_PST, -DAY, la), Ok(LA_NOV2_0130));
    assert_eq!(months(LON_SEP27_0130, 1, lon), Ok(LON_OVERLAP_BST));
    assert_eq!(months(LON_NOV27_0130, -1, lon), Ok(LON_OVERLAP_GMT));
    assert_eq!(dt(LON_OCT26_0130, DAY, lon), Ok(LON_OVERLAP_BST));
    assert_eq!(dt(LON_OCT28_0130, -DAY, lon), Ok(LON_OVERLAP_GMT));
    // Sub-day parts are added to the instant, so both overlap instants stay distinct.
    assert_eq!(dt(LA_OVERLAP_PDT, 3_600 * S, la), Ok(LA_OVERLAP_PST));
    assert_eq!(dt(LON_OVERLAP_GMT, -3_600 * S, lon), Ok(LON_OVERLAP_BST));

    // Gap: the local time shifts forward by the length of the gap.
    assert_eq!(dt(LA_MAR9_0230, DAY, la), Ok(LA_MAR10_0330));
    assert_eq!(months(LA_FEB10_0230, 1, la), Ok(LA_MAR10_0330));
    // Days move the local date first, then the remainder moves the instant:
    // 03-11 02:30 - 1 day = 03-10 03:30 (gap), - 1 hour = 01:30 PST.
    assert_eq!(dt(LA_MAR11_0230, -25 * 3_600 * S, la), Ok(LA_MAR10_0130));
    assert_eq!(dt(LON_MAR30_0130, DAY, lon), Ok(LON_MAR31_0230));
    assert_eq!(months(LON_FEB29_0130, 1, lon), Ok(LON_MAR31_0230 - 2 * 86_400));

    // Wall-clock difference: 25 elapsed hours across fall-back are one local day.
    assert_eq!(subtract_timestamps(1_730_664_000 * S, 1_730_574_000 * S, la).ok(), Some(DAY));
    assert_eq!(subtract_timestamps(1_730_664_000 * S, 1_730_574_000 * S, utc).ok(), Some(DAY + 3_600 * S));

    // End-of-month clamp and negative months (2024-03-31 12:00 UTC -> 2024-02-29).
    assert_eq!(months(1_711_886_400, -1, utc), Ok(1_709_208_000));
    assert_eq!(months(1_709_208_000, -12, utc), Ok(1_677_585_600));

    // IANA transitions are only known before 2099: fail closed for the input and the result.
    assert!(matches!(
        timestamp_add_months(LA_2100_JUL1_NOON * S, 1, la),
        Err(ZoneConvError::UnsupportedIanaRange)
    ));
    assert!(matches!(
        timestamp_add_day_time(LA_2100_JUL1_NOON * S, DAY, la),
        Err(ZoneConvError::UnsupportedIanaRange)
    ));
    assert_eq!(months(LA_2098_NOV15_NOON, 1, la), Ok(LA_2098_DEC15_NOON));
    assert!(matches!(
        timestamp_add_months(LA_2098_DEC15_NOON * S, 1, la),
        Err(ZoneConvError::UnsupportedIanaRange)
    ));
    assert!(matches!(
        subtract_timestamps(LA_2100_JUL1_NOON * S, 0, la),
        Err(ZoneConvError::UnsupportedIanaRange)
    ));
    // No local-date step, no zone lookup; fixed offsets have no horizon.
    assert_eq!(dt(LA_2100_JUL1_NOON, 3_600 * S, la), Ok(LA_2100_JUL1_NOON + 3_600));
    assert_eq!(months(LA_2100_JUL1_NOON, 0, la), Ok(LA_2100_JUL1_NOON));
    assert_eq!(dt(LA_2100_JUL1_NOON, DAY, utc), Ok(LA_2100_JUL1_NOON + 86_400));
    assert!(months(LA_2100_JUL1_NOON, 1, utc).is_ok());

    // Overflow.
    assert!(matches!(timestamp_add_day_time(i64::MAX, 1, utc), Err(ZoneConvError::Overflow)));
    assert!(matches!(timestamp_add_day_time(i64::MIN, -1, utc), Err(ZoneConvError::Overflow)));
    assert!(matches!(timestamp_add_months(0, i32::MAX, utc), Err(ZoneConvError::Overflow)));
    assert!(matches!(subtract_timestamps(i64::MAX, i64::MIN, utc), Err(ZoneConvError::Overflow)));
}

#[test]
fn datetime_interval_kernel_start_of_day_in_a_gap() {
    // America/Toronto 1919-03-30: clocks jump from 23:30 to 00:30, so 1919-03-31 starts at
    // 00:30 (`LocalDate.atStartOfDay`), while `plusDays` onto 00:10 shifts by the gap to 01:10.
    let toronto = zone(TORONTO);
    assert_eq!(toronto.start_of_day_micros_checked(-18_539), Ok(TORONTO_1919_MAR31_START * S));
    assert_eq!(
        toronto.local_to_utc_micros_checked(1919, 3, 31, 0, 0, 0, 0),
        Ok((TORONTO_1919_MAR31_START + 1_800) * S)
    );
    assert_eq!(
        timestamp_add_day_time((TORONTO_1919_MAR31_START - 86_400 + 2_400) * S, DAY, toronto),
        Ok((TORONTO_1919_MAR31_START + 2_400) * S)
    );
    // A gap that starts at midnight, an ordinary day, a fixed offset and the horizon.
    let la = zone(LA);
    assert_eq!(zone("America/Sao_Paulo").start_of_day_micros_checked(17_825), Ok(1_540_090_800 * S));
    assert_eq!(la.start_of_day_micros_checked(19_792), Ok(1_710_057_600 * S));
    assert_eq!(zone("+05:30").start_of_day_micros_checked(0), Ok(-19_800 * S));
    assert_eq!(la.start_of_day_micros_checked(47_482), Err(ZoneConvError::UnsupportedIanaRange));
    // Pacific/Apia skipped 2011-12-30 entirely: that day starts where 2011-12-31 does.
    assert_eq!(zone("Pacific/Apia").start_of_day_micros_checked(15_338), Ok(1_325_239_200 * S));

    // Past the horizon the offset is unknown, but a local time more than 18h beyond the
    // micros range overflows under every offset: that is Spark's overflow, not a refusal.
    assert_eq!(la.local_to_utc_micros_checked(999_999, 1, 1, 0, 0, 0, 0), Err(ZoneConvError::Overflow));
    assert_eq!(la.local_to_utc_micros_checked(300_000, 1, 1, 0, 0, 0, 0), Err(ZoneConvError::Overflow));
    assert_eq!(la.start_of_day_micros_checked(i32::MAX), Err(ZoneConvError::Overflow));
    // 294247-01-10 04:00:54.775807 is the last microsecond: within 18h of it the offset decides.
    assert_eq!(
        la.local_to_utc_micros_checked(294_247, 1, 10, 22, 0, 0, 0),
        Err(ZoneConvError::UnsupportedIanaRange)
    );
    assert_eq!(la.local_to_utc_micros_checked(294_247, 1, 10, 23, 0, 0, 0), Err(ZoneConvError::Overflow));
    assert_eq!(la.local_to_utc_micros_checked(2100, 7, 1, 0, 0, 0, 0), Err(ZoneConvError::UnsupportedIanaRange));
    assert_eq!(zone("UTC").local_to_utc_micros_checked(999_999, 1, 1, 0, 0, 0, 0), Err(ZoneConvError::Overflow));
}

#[test]
fn datetime_interval_kernel_time_add() {
    // Result precision: max(p, 6) when the interval ends in SECOND, else p.
    for (p, end, want) in [(0, 3, 6), (6, 3, 6), (9, 3, 9), (0, 2, 0), (3, 0, 3), (9, 1, 9)] {
        assert_eq!(time_add_interval_precision(p, end), want, "precision({p}, {end})");
    }
    assert_eq!(time_add_interval(23 * HOUR_NS, 0, 1_800 * S, 2).ok(), Some(23 * HOUR_NS + HOUR_NS / 2));
    assert_eq!(time_add_interval(HOUR_NS, 0, -3_600 * S, 1).ok(), Some(0));
    assert_eq!(time_add_interval(0, 6, 1, 3).ok(), Some(1_000));
    // Outside [00:00, 24:00), and a micros-to-nanos multiplication overflow.
    assert!(time_add_interval(23 * HOUR_NS, 0, 3_600 * S, 1).is_err());
    assert!(time_add_interval(0, 0, -1, 3).is_err());
    assert!(time_add_interval(0, 0, i64::MAX, 3).is_err());
    assert!(time_add_interval(0, 0, i64::MIN, 3).is_err());
}

// ---------------------------------------------------------------------------
// 2. Embedded SQL: ANSI, Legacy and TRY
// ---------------------------------------------------------------------------

#[test]
fn datetime_interval_embedded_values_ansi_legacy_try() {
    let db = embedded_db();
    let true_n = |n: usize| vec!["true".to_string(); n];
    // (zone, select list, expected physical values)
    let cases: Vec<(&str, &str, Vec<String>)> = vec![
        // DATE +- year-month: end-of-month clamp, leap years, negative months.
        (
            "UTC",
            "DATE '2024-02-29' + INTERVAL 1 YEAR = DATE '2025-02-28', \
             DATE '2024-03-31' - INTERVAL 1 MONTH = DATE '2024-02-29', \
             DATE '2023-03-31' - INTERVAL 1 MONTH = DATE '2023-02-28', \
             DATE '2024-01-31' + INTERVAL '-11' MONTH = DATE '2023-02-28', \
             INTERVAL '-0-1' YEAR TO MONTH + DATE '2024-03-31' = DATE '2024-02-29', \
             DATE '2100-03-31' - INTERVAL 1 MONTH = DATE '2100-02-28', \
             DATE '2000-03-31' - INTERVAL 1 MONTH = DATE '2000-02-29', \
             DATE '0004-02-29' - INTERVAL 1 YEAR = DATE '0003-02-28'",
            true_n(8),
        ),
        // Proleptic Gregorian year 0 (1 BCE) is a leap year.
        (
            "UTC",
            "DATE '0001-01-31' - (DATE '0001-01-31' - INTERVAL 1 MONTH), \
             DATE '0001-03-01' - (DATE '0001-03-01' - INTERVAL 12 MONTH - INTERVAL 1 DAY), \
             DATE '0001-02-28' - (DATE '0001-03-31' - INTERVAL 13 MONTH), \
             DATE '0001-01-01' - (DATE '0001-01-01' - INTERVAL 2 YEAR)",
            [31, 366, 365, 731].iter().map(|d| (d * DAY).to_string()).collect(),
        ),
        // DATE +- INTERVAL DAY stays a DATE; other day-time intervals give a TIMESTAMP.
        (
            "UTC",
            "DATE '2024-02-28' + INTERVAL 2 DAY = DATE '2024-03-01', \
             DATE '2024-03-01' - INTERVAL 1 DAY = DATE '2024-02-29', \
             INTERVAL 1 DAY + DATE '2023-02-28' = DATE '2023-03-01', \
             DATE '2024-02-28' + INTERVAL '1 12' DAY TO HOUR = TIMESTAMP '2024-02-29 12:00:00', \
             DATE '2024-03-01' - INTERVAL 1 SECOND = TIMESTAMP '2024-02-29 23:59:59'",
            true_n(5),
        ),
        // Unaligned internal values: 1.5 days truncate for DATE but not for TIMESTAMP, and
        // -1.5 years are -18 months.
        (
            "UTC",
            "DATE '2020-01-01' + CAST(1.5BD AS INTERVAL DAY) = DATE '2020-01-02', \
             DATE '2020-01-01' - CAST(1.5BD AS INTERVAL DAY) = DATE '2019-12-31', \
             TIMESTAMP '2020-01-01 00:00:00' + CAST(1.5BD AS INTERVAL DAY) = TIMESTAMP '2020-01-02 12:00:00', \
             DATE '2020-07-31' + CAST(-1.5BD AS INTERVAL YEAR) = DATE '2019-01-31', \
             TIMESTAMP_NTZ '2020-07-31 01:00:00' - CAST(-1.5BD AS INTERVAL YEAR) = TIMESTAMP_NTZ '2022-01-31 01:00:00'",
            true_n(5),
        ),
        // Overlap under America/Los_Angeles: both offsets survive.
        (
            LA,
            "TIMESTAMP '2024-11-03 01:30:00-07:00' + INTERVAL 0 MONTH, \
             TIMESTAMP '2024-11-03 01:30:00-08:00' + INTERVAL 0 MONTH, \
             TIMESTAMP '2024-10-03 01:30:00' + INTERVAL 1 MONTH, \
             TIMESTAMP '2024-12-03 01:30:00' - INTERVAL 1 MONTH, \
             TIMESTAMP '2024-11-02 01:30:00' + INTERVAL 1 DAY, \
             INTERVAL '-1' DAY + TIMESTAMP '2024-11-04 01:30:00', \
             TIMESTAMP '2024-11-03 01:30:00-07:00' + INTERVAL 1 HOUR",
            micros(&[
                LA_OVERLAP_PDT,
                LA_OVERLAP_PST,
                LA_OVERLAP_PDT,
                LA_OVERLAP_PST,
                LA_OVERLAP_PDT,
                LA_OVERLAP_PST,
                LA_OVERLAP_PST,
            ]),
        ),
        // Gap under America/Los_Angeles.
        (
            LA,
            "TIMESTAMP '2024-03-09 02:30:00' + INTERVAL 1 DAY, \
             TIMESTAMP '2024-02-10 02:30:00' + INTERVAL 1 MONTH, \
             TIMESTAMP '2024-03-11 02:30:00' - INTERVAL 25 HOUR, \
             DATE '2024-03-10' + INTERVAL '2:30' HOUR TO MINUTE, \
             DATE '2024-11-03' + INTERVAL 25 HOUR",
            micros(&[LA_MAR10_0330, LA_MAR10_0330, LA_MAR10_0130, LA_MAR10_0330, 1_730_710_800]),
        ),
        // Overlap and gap under Europe/London.
        (
            LONDON,
            "TIMESTAMP '2024-10-27 01:30:00+01:00' + INTERVAL 0 MONTH, \
             TIMESTAMP '2024-10-27 01:30:00+00:00' + INTERVAL 0 MONTH, \
             TIMESTAMP '2024-09-27 01:30:00' + INTERVAL 1 MONTH, \
             TIMESTAMP '2024-11-27 01:30:00' - INTERVAL 1 MONTH, \
             TIMESTAMP '2024-10-26 01:30:00' + INTERVAL 1 DAY, \
             TIMESTAMP '2024-10-28 01:30:00' - INTERVAL 1 DAY, \
             TIMESTAMP '2024-03-30 01:30:00' + INTERVAL 1 DAY",
            micros(&[
                LON_OVERLAP_BST,
                LON_OVERLAP_GMT,
                LON_OVERLAP_BST,
                LON_OVERLAP_GMT,
                LON_OVERLAP_BST,
                LON_OVERLAP_GMT,
                LON_MAR31_0230,
            ]),
        ),
        // TIMESTAMP_NTZ ignores the session zone.
        (
            LA,
            "TIMESTAMP_NTZ '2024-03-09 02:30:00' + INTERVAL 1 DAY = TIMESTAMP_NTZ '2024-03-10 02:30:00', \
             TIMESTAMP_NTZ '2024-03-31 02:30:00' - INTERVAL 1 MONTH = TIMESTAMP_NTZ '2024-02-29 02:30:00', \
             TIMESTAMP_NTZ '2100-07-01 12:00:00' + INTERVAL 1 MONTH = TIMESTAMP_NTZ '2100-08-01 12:00:00'",
            true_n(3),
        ),
        // Differences: wall clock in the session zone, NTZ when either side is NTZ.
        (
            LA,
            "DATE '2024-03-01' - DATE '2024-02-01', \
             DATE '2024-02-01' - DATE '2024-03-01', \
             TIMESTAMP '2024-11-03 12:00:00' - TIMESTAMP '2024-11-02 12:00:00', \
             TIMESTAMP '2024-03-10 12:00:00' - DATE '2024-03-10', \
             DATE '2024-03-11' - TIMESTAMP '2024-03-10 12:00:00', \
             TIMESTAMP_NTZ '2024-03-10 12:00:00' - TIMESTAMP_NTZ '2024-03-09 12:00:00', \
             TIMESTAMP '2024-03-10 12:00:00' - TIMESTAMP_NTZ '2024-03-09 12:00:00', \
             TIMESTAMP_NTZ '2020-01-02 00:00:00' - DATE '2020-01-01', \
             '2024-03-02' - DATE '2024-03-01'",
            vec![29 * DAY, -29 * DAY, DAY, DAY / 2, DAY / 2, DAY, DAY, DAY, DAY]
                .into_iter()
                .map(|v| v.to_string())
                .collect(),
        ),
        // TIME +- day-time interval.
        (
            "UTC",
            "TIME '23:00:00' + INTERVAL 30 MINUTE, \
             INTERVAL 1 HOUR + TIME '01:00:00', \
             TIME '01:00:00' - INTERVAL 1 HOUR, \
             TIME '12:00:00' + INTERVAL '0.000001' SECOND, \
             TIME '12:00:00.123456789' - INTERVAL '0.5' SECOND",
            vec![
                23 * HOUR_NS + HOUR_NS / 2,
                2 * HOUR_NS,
                0,
                12 * HOUR_NS + 1_000,
                12 * HOUR_NS - 500_000_000 + 123_456_789,
            ]
            .into_iter()
            .map(|v| v.to_string())
            .collect(),
        ),
        // Mixed differences run on TIMESTAMP_NTZ when either side is one: the NTZ operand
        // keeps its wall clock even inside the gap and the overlap.
        (
            LA,
            "ts - n, n - ts, try_subtract(ts, n), ts - d, try_subtract(ts, d), try_subtract(d, ts), \
             n - d, try_subtract(n, d) FROM VALUES \
             (TIMESTAMP '2024-03-10 12:00:00', TIMESTAMP_NTZ '2024-03-10 02:30:00', DATE '2024-03-10') AS t(ts, n, d)",
            [34_200, -34_200, 34_200, 43_200, 43_200, -43_200, 9_000, 9_000]
                .iter()
                .map(|v| (v * S).to_string())
                .collect(),
        ),
        (
            LA,
            "TIMESTAMP_NTZ '2024-11-03 01:30:00' - TIMESTAMP '2024-11-03 01:30:00-08:00', \
             TIMESTAMP '2024-11-03 01:30:00-08:00' - TIMESTAMP_NTZ '2024-11-03 01:30:00'",
            vec!["0".to_string(); 2],
        ),
        // A day that starts inside a gap begins at the first valid local time.
        (
            TORONTO,
            "DATE '1919-03-31' + INTERVAL 1 HOUR, DATE '1919-03-31' - INTERVAL 1 HOUR, \
             CAST(DATE '1919-03-31' AS TIMESTAMP), TIMESTAMP '1919-03-30 00:10:00' + INTERVAL 1 DAY",
            micros(&[
                TORONTO_1919_MAR31_START + 3_600,
                TORONTO_1919_MAR31_START - 3_600,
                TORONTO_1919_MAR31_START,
                TORONTO_1919_MAR31_START + 2_400,
            ]),
        ),
        (
            TORONTO,
            "TIMESTAMP '1919-03-31 12:00:00' - DATE '1919-03-31', DATE '1919-03-31' - TIMESTAMP '1919-03-30 12:00:00', \
             try_subtract(ts, d) FROM VALUES (TIMESTAMP '1919-03-31 12:00:00', DATE '1919-03-31') AS t(ts, d)",
            micros(&[41_400, 45_000, 41_400]),
        ),
        // A fixed-offset session zone has no transition horizon.
        (
            "+05:30",
            "TIMESTAMP '2024-07-01 12:00:00' + INTERVAL 1 DAY, TIMESTAMP '2100-07-01 12:00:00' + INTERVAL 1 MONTH, \
             DATE '2024-07-01' + INTERVAL 1 HOUR, TIMESTAMP '2024-07-01 12:00:00' - DATE '2024-07-01', \
             CAST('2100-07-01 12:00:00' AS TIMESTAMP) + INTERVAL 1 HOUR",
            micros(&[1_719_901_800, 4_120_785_000, 1_719_775_800, 43_200, 4_118_110_200]),
        ),
        // An instant that is already known needs no zone rules for a sub-day or zero step. (In
        // a projection the literal's column label would need them.)
        (
            LA,
            "ts + INTERVAL 0 MONTH, ts + INTERVAL 1 HOUR, try_add(ts, INTERVAL 1 HOUR) \
             FROM VALUES (TIMESTAMP '2100-07-01 12:00:00+00:00') AS t(ts)",
            micros(&[4_118_126_400, 4_118_130_000, 4_118_130_000]),
        ),
        // NULL operands.
        (
            LA,
            "DATE '2020-01-01' + NULL, NULL + TIMESTAMP '2020-01-01 00:00:00', \
             DATE '2020-01-01' - NULL, NULL - DATE '2020-01-01', \
             TIMESTAMP '2020-01-01 00:00:00' - NULL, \
             DATE '2020-01-01' + CAST(NULL AS INTERVAL MONTH), \
             CAST(NULL AS DATE) - INTERVAL 1 DAY, \
             CAST(NULL AS TIMESTAMP) - TIMESTAMP '2020-01-01 00:00:00', \
             TIME '01:00:00' + CAST(NULL AS INTERVAL HOUR)",
            vec!["NULL".to_string(); 9],
        ),
    ];
    for (tz, exprs, want) in &cases {
        for ansi in [true, false] {
            let got = eval(&db, exprs, ansi, tz).unwrap_or_else(|e| panic!("[{tz} ansi={ansi}] {exprs}: {e}"));
            assert_eq!(&got, want, "[{tz} ansi={ansi}] {exprs}");
        }
    }

    // Spark labels a projected TIMESTAMP literal with its session-zone wall clock, unknown past
    // the IANA horizon.
    for ansi in [true, false] {
        let err = eval(&db, "TIMESTAMP '2100-07-01 12:00:00+00:00' + INTERVAL 1 HOUR", ansi, LA).unwrap_err();
        assert!(err.contains("[U-literal-zone]"), "ansi={ansi}: {err}");
    }

    // A long chain binds each operand once: 25 steps stay far inside the expansion budget.
    let chain = format!("TIMESTAMP '2024-01-01 00:00:00'{}", " + INTERVAL 1 DAY".repeat(25));
    for ansi in [true, false] {
        assert_eq!(eval(&db, &chain, ansi, "UTC").unwrap(), micros(&[1_706_227_200]), "ansi={ansi}");
        assert_eq!(eval(&db, &chain, ansi, LA).unwrap(), micros(&[1_706_256_000]), "ansi={ansi}");
    }

    // TRY returns the same values as the plain operators.
    for ansi in [true, false] {
        let got = eval(
            &db,
            "try_add(TIMESTAMP '2024-03-09 02:30:00', INTERVAL 1 DAY), \
             try_add(INTERVAL 1 MONTH, TIMESTAMP '2024-10-03 01:30:00'), \
             try_subtract(TIMESTAMP '2024-12-03 01:30:00', INTERVAL 1 MONTH), \
             try_subtract(TIMESTAMP '2024-03-11 02:30:00', INTERVAL 25 HOUR), \
             try_add(DATE '2024-03-10', INTERVAL '2:30' HOUR TO MINUTE)",
            ansi,
            LA,
        )
        .unwrap();
        assert_eq!(
            got,
            micros(&[LA_MAR10_0330, LA_OVERLAP_PDT, LA_OVERLAP_PST, LA_MAR10_0130, LA_MAR10_0330]),
            "ansi={ansi}"
        );
        let got = eval(
            &db,
            "try_add(DATE '2024-02-29', INTERVAL 1 YEAR) = DATE '2025-02-28', \
             try_subtract(DATE '2024-03-31', INTERVAL 1 MONTH) = DATE '2024-02-29', \
             try_add(DATE '2024-02-28', INTERVAL 2 DAY) = DATE '2024-03-01', \
             try_add(TIMESTAMP_NTZ '2024-03-09 02:30:00', INTERVAL 1 DAY) = TIMESTAMP_NTZ '2024-03-10 02:30:00'",
            ansi,
            LA,
        )
        .unwrap();
        assert_eq!(got, true_n(4), "ansi={ansi}");
    }
}

#[test]
fn datetime_interval_embedded_errors_try_and_horizon() {
    let db = embedded_db();
    // (plain expression, TRY form, expected error fragment). Every one of these raises in
    // ANSI and Legacy alike and is NULL under TRY.
    let cases = [
        (
            "DATE '2020-01-01' + INTERVAL '178956970' YEAR",
            "try_add(DATE '2020-01-01', INTERVAL '178956970' YEAR)",
            "ARITHMETIC_OVERFLOW",
        ),
        (
            "DATE '2020-01-01' - INTERVAL '178956970' YEAR",
            "try_subtract(DATE '2020-01-01', INTERVAL '178956970' YEAR)",
            "ARITHMETIC_OVERFLOW",
        ),
        (
            "TIMESTAMP '2020-01-01 00:00:00' + INTERVAL '106751991' DAY",
            "try_add(TIMESTAMP '2020-01-01 00:00:00', INTERVAL '106751991' DAY)",
            "long overflow",
        ),
        (
            "TIMESTAMP_NTZ '2020-01-01 00:00:00' + INTERVAL '178956970' YEAR",
            "try_add(TIMESTAMP_NTZ '2020-01-01 00:00:00', INTERVAL '178956970' YEAR)",
            "long overflow",
        ),
        (
            "DATE '2020-01-01' + INTERVAL '106751991 01' DAY TO HOUR",
            "try_add(DATE '2020-01-01', INTERVAL '106751991 01' DAY TO HOUR)",
            "long overflow",
        ),
        // Negating the minimum interval overflows before the addition.
        (
            "DATE '2020-01-01' - INTERVAL '-178956970-8' YEAR TO MONTH",
            "try_subtract(DATE '2020-01-01', INTERVAL '-178956970-8' YEAR TO MONTH)",
            "INTERVAL_ARITHMETIC_OVERFLOW",
        ),
        (
            "TIME '23:00:00' + INTERVAL 1 HOUR",
            "try_add(TIME '23:00:00', INTERVAL 1 HOUR)",
            "DATETIME_OVERFLOW",
        ),
        (
            "TIME '00:00:00' - INTERVAL '0.000001' SECOND",
            "try_subtract(TIME '00:00:00', INTERVAL '0.000001' SECOND)",
            "DATETIME_OVERFLOW",
        ),
        (
            "TIME '00:00:00' + INTERVAL '106751991' DAY",
            "try_add(TIME '00:00:00', INTERVAL '106751991' DAY)",
            "ARITHMETIC_OVERFLOW",
        ),
    ];
    for (plain, try_form, fragment) in cases {
        for ansi in [true, false] {
            for tz in ["UTC", LA] {
                let err = eval(&db, plain, ansi, tz).expect_err(plain);
                assert!(err.contains(fragment), "[{tz} ansi={ansi}] {plain}: {err}");
                assert_eq!(
                    eval(&db, try_form, ansi, tz).unwrap_or_else(|e| panic!("[{tz}] {try_form}: {e}")),
                    ["NULL"],
                    "[{tz} ansi={ansi}] {try_form}"
                );
            }
        }
    }
    // `DATE +- INTERVAL DAY` is Spark `DateAdd`: it never fails.
    assert!(eval(&db, "DATE '9999-12-31' + INTERVAL '106751991' DAY", true, LA).is_ok());

    // IANA zones past the tzdb horizon fail closed, TRY included; nothing is guessed.
    for ansi in [true, false] {
        for exprs in [
            "TIMESTAMP '2100-07-01 12:00:00' + INTERVAL 1 MONTH",
            "TIMESTAMP '2100-07-01 12:00:00' - INTERVAL 1 DAY",
            "TIMESTAMP '2098-12-15 12:00:00' + INTERVAL 1 MONTH",
            "try_add(TIMESTAMP '2100-07-01 12:00:00', INTERVAL 1 MONTH)",
            "try_subtract(TIMESTAMP '2100-07-01 12:00:00', INTERVAL 1 DAY)",
            "TIMESTAMP '2100-07-01 12:00:00' - TIMESTAMP '2100-06-01 12:00:00'",
            "DATE '2100-07-01' + INTERVAL 1 HOUR",
            // A local time past the horizon is refused where it is parsed, so not even a
            // pure instant step runs on a guessed offset.
            "TIMESTAMP '2100-07-01 12:00:00' + INTERVAL 1 HOUR",
            "try_add(TIMESTAMP '2100-07-01 12:00:00', INTERVAL 1 HOUR)",
            "CAST('2100-07-01 12:00:00' AS TIMESTAMP) + INTERVAL 1 HOUR",
            "try_add(TRY_CAST('2100-07-01 12:00:00' AS TIMESTAMP), INTERVAL 1 HOUR)",
            "try_subtract(ts, d) FROM VALUES (TIMESTAMP '2024-01-01 00:00:00', DATE '2100-07-01') AS t(ts, d)",
            // The left DATE is cast before the interval is negated, so its refusal is not
            // hidden by the negation overflow that TRY turns into NULL.
            "try_subtract(DATE '2100-07-01', INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND)",
        ] {
            for tz in [LA, LONDON] {
                let err = eval(&db, exprs, ansi, tz).expect_err(exprs);
                assert!(err.contains("U-literal-zone"), "[{tz} ansi={ansi}] {exprs}: {err}");
            }
            assert!(eval(&db, exprs, ansi, "UTC").is_ok(), "[UTC ansi={ansi}] {exprs}");
        }
        assert_eq!(
            eval(&db, "TIMESTAMP '2098-11-15 12:00:00' + INTERVAL 1 MONTH", ansi, LA).unwrap(),
            micros(&[LA_2098_DEC15_NOON])
        );
    }

    // The implicit ANSI cast of a STRING operand is refused as well, also inside TRY.
    for (exprs, tz, want) in [
        ("TIMESTAMP '2024-01-01 00:00:00' - s", LA, Err("U-literal-zone")),
        ("try_subtract(TIMESTAMP '2024-01-01 00:00:00', s)", LA, Err("U-literal-zone")),
        ("try_subtract(TIMESTAMP '2024-01-01 00:00:00', s)", "UTC", Ok("-2414059200000000")),
    ] {
        let sql = format!("{exprs} FROM VALUES ('2100-07-01 12:00:00') AS t(s)");
        match (eval(&db, &sql, true, tz), want) {
            (Ok(got), Ok(want)) => assert_eq!(got, [want], "[{tz}] {exprs}"),
            (Err(err), Err(want)) => assert!(err.contains(want), "[{tz}] {exprs}: {err}"),
            (got, want) => panic!("[{tz}] {exprs}: got {got:?}, want {want:?}"),
        }
    }

    // Under UTC the negation overflow above is an ordinary Spark error.
    let min_dt = "INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND";
    for ansi in [true, false] {
        let err = eval(&db, &format!("DATE '2100-07-01' - {min_dt}"), ansi, "UTC").expect_err("negate");
        assert!(err.contains("INTERVAL_ARITHMETIC_OVERFLOW"), "ansi={ansi}: {err}");
    }

    // Spark evaluates the left child first: its cast fails even when the right operand of
    // that row is NULL, and TRY recovers it.
    let rows_nd = "FROM VALUES (2147483647, CAST(NULL AS INTERVAL HOUR), CAST(NULL AS TIMESTAMP), \
                   CAST(NULL AS TIMESTAMP_NTZ)) AS t(n, i, ts, ntz)";
    for ansi in [true, false] {
        for tz in ["UTC", LA] {
            for expr in ["(DATE '1970-01-01' + n) + i", "(DATE '1970-01-01' + n) - i", "(DATE '1970-01-01' + n) - ts"] {
                let err = eval(&db, &format!("{expr} {rows_nd}"), ansi, tz).expect_err(expr);
                assert!(err.contains("long overflow"), "[{tz} ansi={ansi}] {expr}: {err}");
            }
            assert_eq!(
                eval(
                    &db,
                    &format!(
                        "try_add(DATE '1970-01-01' + n, i), try_subtract(DATE '1970-01-01' + n, i), \
                         try_subtract(DATE '1970-01-01' + n, ts), ts - (DATE '1970-01-01' + n) {rows_nd}"
                    ),
                    ansi,
                    tz
                )
                .unwrap(),
                ["NULL"; 4],
                "[{tz} ansi={ansi}]"
            );
        }
        let err = eval(&db, &format!("(DATE '1970-01-01' + n) - ntz {rows_nd}"), ansi, LA).expect_err("ntz");
        assert!(err.contains("long overflow"), "ansi={ansi}: {err}");

        // The left cast is its own expression outside TRY: it fails before a right operand
        // that would fail on the same row, and like an explicit cast does.
        for tz in ["UTC", LA, "+05:30"] {
            for exprs in [
                "(DATE '1970-01-01' + n) - CAST(s AS TIMESTAMP) FROM VALUES (2147483647, 'bad', 0) AS t(n, s, z)",
                "(DATE '1970-01-01' + n) - CAST(s AS TIMESTAMP_NTZ) FROM VALUES (2147483647, 'bad', 0) AS t(n, s, z)",
                "(DATE '1970-01-01' + n) + (INTERVAL 1 HOUR / z) FROM VALUES (2147483647, 'bad', 0) AS t(n, s, z)",
                "(DATE '1970-01-01' + n) - (INTERVAL 1 HOUR / z) FROM VALUES (2147483647, 'bad', 0) AS t(n, s, z)",
                "CAST(DATE '1970-01-01' + n AS TIMESTAMP) FROM VALUES (2147483647) AS t(n)",
                "CAST(DATE '1970-01-01' + n AS TIMESTAMP_NTZ) FROM VALUES (106751992) AS t(n)",
            ] {
                let err = eval(&db, exprs, ansi, tz).expect_err(exprs);
                assert!(err.contains("long overflow"), "[{tz} ansi={ansi}] {exprs}: {err}");
            }
            // The right operand alone still fails with its own error.
            let err = eval(&db, "(DATE '1970-01-01' + n) + (INTERVAL 1 HOUR / z) FROM VALUES (1, 0) AS t(n, z)", ansi, tz)
                .expect_err("right");
            assert!(err.contains("INTERVAL_DIVIDED_BY_ZERO"), "[{tz} ansi={ansi}]: {err}");

            // A NULL literal operand folds the null-intolerant operation away together with
            // its left cast, as Spark's `NullPropagation` does (`expressions.scala:967`).
            // Stock Spark raises `long overflow` for the VALUES forms only because
            // `ConvertToLocalRelation` interprets the projection before that rule runs.
            for source in [
                "FROM VALUES (2147483647) AS t(n)",
                "FROM (SELECT 2147483647 - CAST(id AS INT) AS n FROM range(1))",
            ] {
                assert_eq!(
                    eval(
                        &db,
                        &format!(
                            "(DATE '1970-01-01' + n) - CAST(NULL AS TIMESTAMP), \
                             (DATE '1970-01-01' + n) - CAST(NULL AS TIMESTAMP_NTZ), \
                             (DATE '1970-01-01' + n) + CAST(NULL AS INTERVAL HOUR), \
                             (DATE '1970-01-01' + n) - CAST(NULL AS INTERVAL HOUR), \
                             (DATE '1970-01-01' + n) + NULL, \
                             try_subtract(DATE '1970-01-01' + n, CAST(NULL AS TIMESTAMP)), \
                             try_add(DATE '1970-01-01' + n, CAST(NULL AS INTERVAL HOUR)) {source}"
                        ),
                        ansi,
                        tz
                    )
                    .unwrap(),
                    ["NULL"; 7],
                    "[{tz} ansi={ansi}] {source}"
                );
            }
        }

        // A string whose year cannot fit the micros range under any offset is an ordinary
        // invalid input; one that fits still needs the zone rules past the horizon.
        for s in ["999999-01-01", "300000-01-01", "300000-01-01 America/New_York"] {
            for tz in ["UTC", LA] {
                assert_eq!(eval(&db, &format!("TRY_CAST('{s}' AS TIMESTAMP)"), ansi, tz).unwrap(), ["NULL"], "[{tz}] {s}");
                let got = eval(&db, &format!("CAST(s AS TIMESTAMP) FROM VALUES ('{s}') AS t(s)"), ansi, tz);
                match (ansi, got) {
                    (true, Err(err)) => assert!(err.contains("CAST_INVALID_INPUT"), "[{tz}] {s}: {err}"),
                    (false, Ok(got)) => assert_eq!(got, ["NULL"], "[{tz}] {s}"),
                    (_, got) => panic!("[{tz} ansi={ansi}] {s}: {got:?}"),
                }
            }
        }
        for exprs in ["TRY_CAST('2100-07-01' AS TIMESTAMP)", "TRY_CAST('294247-01-10 04:00:54.775807' AS TIMESTAMP)"] {
            let err = eval(&db, exprs, ansi, LA).expect_err(exprs);
            assert!(err.contains("U-literal-zone"), "ansi={ansi} {exprs}: {err}");
        }

        // `CAST(DATE AS TIMESTAMP_NTZ)` is nullable in Spark, so `IS NULL` over a difference
        // built on it is evaluated (and overflows) instead of folding to `false`.
        let err = eval(&db, "((DATE '1970-01-01' + 106751991) - TIMESTAMP_NTZ '1969-12-31') IS NULL", ansi, "UTC")
            .expect_err("is null");
        assert!(err.contains("long overflow"), "ansi={ansi}: {err}");
        assert_eq!(
            eval(
                &db,
                "CAST(DATE '2020-01-01' AS TIMESTAMP_NTZ) IS NULL, \
                 (DATE '2020-01-02' - TIMESTAMP_NTZ '2020-01-01 00:00:00') IS NULL",
                ansi,
                "UTC"
            )
            .unwrap(),
            ["false", "false"]
        );

        // The overflow text names the interval truncated to its end field.
        for (expr, text) in [
            ("TIME '00:00:00' - CAST(0.5BD AS INTERVAL HOUR)", "add INTERVAL '00' HOUR to the time value"),
            ("TIME '23:59:59' + CAST(1.5BD AS INTERVAL MINUTE)", "add INTERVAL '01' MINUTE to the time value"),
            ("TIME '00:00:00' + CAST(-1.5BD AS INTERVAL DAY)", "add INTERVAL '-1' DAY to the time value"),
        ] {
            let err = eval(&db, expr, ansi, "UTC").expect_err(expr);
            assert!(err.contains(text), "[ansi={ansi}] {expr}: {err}");
        }
    }

    // Analysis errors and deliberate refusals.
    for (exprs, ansi, fragment) in [
        ("TIMESTAMP '2024-01-01 00:00:00' - TIME '00:00:00'", true, "UNEXPECTED_INPUT_TYPE"),
        ("TIMESTAMP_NTZ '2024-01-01 00:00:00' - TIME '00:00:00'", false, "UNEXPECTED_INPUT_TYPE"),
        ("try_subtract(TIMESTAMP '2024-01-01 00:00:00', TIME '00:00:00')", false, "UNEXPECTED_INPUT_TYPE"),
        (
            "try_subtract(ts, d + INTERVAL '178956970' YEAR) FROM VALUES (TIMESTAMP '2024-01-01 00:00:00', DATE '2020-01-01') AS t(ts, d)",
            true,
            "U-try-eval",
        ),
        ("TIME '01:00:00' + INTERVAL 1 MONTH", true, "BINARY_OP_DIFF_TYPES"),
        ("TIMESTAMP '2020-01-01 00:00:00' - 1", true, "UNEXPECTED_INPUT_TYPE"),
        ("TIMESTAMP '2020-01-01 00:00:00' - '2019-01-01'", false, "UNEXPECTED_INPUT_TYPE"),
        ("DATE '2001-10-01' - '2001-09-28'", false, "UNEXPECTED_INPUT_TYPE"),
        ("INTERVAL 1 DAY - DATE '2020-01-01'", true, "UNEXPECTED_INPUT_TYPE"),
        // STRING +- day-time interval needs TIMESTAMP -> STRING, which is not implemented.
        ("'2020-01-01' + INTERVAL 1 DAY", true, "U-type"),
        ("INTERVAL 1 DAY + '2020-01-01'", false, "U-type"),
        // A consumer TRY over a fallible producer is refused rather than evaluated unprotected.
        (
            "try_add(d + INTERVAL '178956970' YEAR, INTERVAL 1 DAY) FROM VALUES (DATE '2020-01-01') AS t(d)",
            true,
            "U-try-eval",
        ),
    ] {
        let err = eval(&db, exprs, ansi, "UTC").expect_err(exprs);
        assert!(err.contains(fragment), "[ansi={ansi}] {exprs}: {err}");
    }
}

// ---------------------------------------------------------------------------
// 3. `restore()` negative tests: valid first, then one mutated field at a time
// ---------------------------------------------------------------------------

#[test]
fn datetime_interval_restore_valid_first_single_field_mutations() {
    use GooseType::{Date32, Int32, Int64, TimestampMicros};
    let reg = spark_udf_registry();
    let tz = || LA.to_string();
    let sub = |tz: &str, left, right| Op::SubtractTimestamps { tz: tz.into(), left, right };
    // (op, argument types, return type, fallible when not TRY, casts its left operand)
    let ops = [
        (Op::DateAddYm { negate: false }, [Date32, Int32], Date32, true, false),
        (Op::DateAddDays { negate: true }, [Date32, Int64], Date32, false, false),
        (Op::DateAddDt { negate: false, tz: tz() }, [Date32, Int64], TimestampMicros, true, true),
        (Op::TimestampAddYm { negate: true, tz: tz() }, [TimestampMicros, Int32], TimestampMicros, true, false),
        (Op::TimestampAddDt { negate: false, tz: tz() }, [TimestampMicros, Int64], TimestampMicros, true, false),
        (Op::SubtractDates {}, [Date32, Date32], Int64, true, false),
        (sub(LA, TsSource::Ltz, TsSource::Ltz), [TimestampMicros, TimestampMicros], Int64, true, false),
        (sub(LA, TsSource::Ltz, TsSource::Date), [TimestampMicros, Date32], Int64, true, false),
        (sub(LA, TsSource::Date, TsSource::Ltz), [Date32, TimestampMicros], Int64, true, true),
        (sub(LA, TsSource::Ltz, TsSource::Ntz), [TimestampMicros, TimestampMicros], Int64, true, true),
        (sub(LA, TsSource::Ntz, TsSource::Ltz), [TimestampMicros, TimestampMicros], Int64, true, false),
        (sub("UTC", TsSource::Date, TsSource::Ntz), [Date32, TimestampMicros], Int64, true, true),
        (Op::TimeAddDt { negate: false, precision: 6, end: 3 }, [Int64, Int64], Int64, true, false),
    ];
    for (op, args, ret, fallible, casts_left) in ops {
        // A left cast runs on rows whose right operand is NULL, so the kernel is called on
        // NULL input and owns the result's NULLs.
        let null_handling = if casts_left { NullHandling::CalledOnNullInput } else { NullHandling::Strict };
        let base = ExternalScalarRef {
            id: FunctionId::new(SPARK_NAMESPACE, "datetime_interval", KERNEL_VERSION),
            payload: DatetimeIntervalPayload { op: op.clone(), try_mode: false }.encode().unwrap(),
            argument_types: args.to_vec(),
            return_type: ret.clone(),
            volatility: Volatility::Immutable,
            fallibility: if fallible { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable: casts_left,
            null_handling,
        };
        assert!(reg.restore(&base, "test").is_ok(), "{op:?} must restore");
        let rejects = |label: &str, m: ExternalScalarRef| {
            assert!(reg.restore(&m, "test").is_err(), "{op:?}: {label} must be rejected");
        };
        let with_payload = |f: &dyn Fn(&mut serde_json::Value)| {
            let mut v: serde_json::Value = serde_json::from_slice(&base.payload).unwrap();
            f(&mut v);
            ExternalScalarRef { payload: serde_json::to_vec(&v).unwrap(), ..base.clone() }
        };

        // Signature and facts.
        rejects("arity", ExternalScalarRef { argument_types: vec![args[0].clone()], ..base.clone() });
        rejects(
            "first argument type",
            ExternalScalarRef { argument_types: vec![GooseType::Utf8, args[1].clone()], ..base.clone() },
        );
        rejects(
            "second argument type",
            ExternalScalarRef { argument_types: vec![args[0].clone(), GooseType::Float64], ..base.clone() },
        );
        rejects("return type", ExternalScalarRef { return_type: GooseType::Utf8, ..base.clone() });
        rejects("nullable", ExternalScalarRef { nullable: !casts_left, ..base.clone() });
        rejects(
            "null handling",
            ExternalScalarRef {
                null_handling: if casts_left { NullHandling::Strict } else { NullHandling::CalledOnNullInput },
                ..base.clone()
            },
        );
        rejects(
            "fallibility",
            ExternalScalarRef {
                fallibility: if fallible { Fallibility::Infallible } else { Fallibility::Fallible },
                ..base.clone()
            },
        );
        rejects("volatility", ExternalScalarRef { volatility: Volatility::Volatile, ..base.clone() });

        // Payload shape: unknown fields at both levels, missing fields, wrong kinds.
        rejects("garbage payload", ExternalScalarRef { payload: b"not-json".to_vec(), ..base.clone() });
        rejects("empty payload", ExternalScalarRef { payload: Vec::new(), ..base.clone() });
        rejects("unknown top-level field", with_payload(&|v| v["extra"] = 1.into()));
        rejects("unknown op field", with_payload(&|v| v["op"]["extra"] = 1.into()));
        rejects("missing try_mode", with_payload(&|v| {
            v.as_object_mut().unwrap().remove("try_mode");
        }));
        rejects("non-bool try_mode", with_payload(&|v| v["try_mode"] = 1.into()));
        rejects("unknown kind", with_payload(&|v| v["op"]["kind"] = "date_add".into()));
        rejects("unit-form op", with_payload(&|v| v["op"] = v["op"]["kind"].clone()));
        if matches!(op, Op::SubtractDates {}) {
            rejects("stray negate", with_payload(&|v| v["op"]["negate"] = false.into()));
        } else if !matches!(op, Op::SubtractTimestamps { .. }) {
            rejects("missing negate", with_payload(&|v| {
                v["op"].as_object_mut().unwrap().remove("negate");
            }));
            rejects("non-bool negate", with_payload(&|v| v["op"]["negate"] = "no".into()));
        }
        match op {
            Op::DateAddDt { .. } | Op::TimestampAddYm { .. } | Op::TimestampAddDt { .. } | Op::SubtractTimestamps { .. } => {
                if matches!(op, Op::SubtractTimestamps { .. }) {
                    rejects("unknown operand source", with_payload(&|v| v["op"]["left"] = "time".into()));
                    rejects("missing operand source", with_payload(&|v| {
                        v["op"].as_object_mut().unwrap().remove("right");
                    }));
                    rejects("date - date", with_payload(&|v| {
                        v["op"]["left"] = "date".into();
                        v["op"]["right"] = "date".into();
                    }));
                }
                rejects("unknown zone", with_payload(&|v| v["op"]["tz"] = "Mars/Olympus".into()));
                rejects("empty zone", with_payload(&|v| v["op"]["tz"] = "".into()));
                rejects("missing zone", with_payload(&|v| {
                    v["op"].as_object_mut().unwrap().remove("tz");
                }));
            }
            Op::TimeAddDt { .. } => {
                rejects("precision 10", with_payload(&|v| v["op"]["precision"] = 10.into()));
                rejects("end field 4", with_payload(&|v| v["op"]["end"] = 4.into()));
                rejects("negative end field", with_payload(&|v| v["op"]["end"] = (-1).into()));
                rejects("stray zone", with_payload(&|v| v["op"]["tz"] = "UTC".into()));
            }
            _ => rejects("stray zone", with_payload(&|v| v["op"]["tz"] = "UTC".into())),
        }

        // TRY: nullable, and infallible exactly when no IANA zone can hit the horizon.
        let iana = match &op {
            Op::DateAddDt { tz, .. }
            | Op::TimestampAddYm { tz, .. }
            | Op::TimestampAddDt { tz, .. }
            | Op::SubtractTimestamps { tz, .. } => tz == LA,
            _ => false,
        };
        let try_base = ExternalScalarRef {
            payload: DatetimeIntervalPayload { op: op.clone(), try_mode: true }.encode().unwrap(),
            nullable: true,
            fallibility: if iana { Fallibility::Fallible } else { Fallibility::Infallible },
            ..base.clone()
        };
        assert!(reg.restore(&try_base, "test").is_ok(), "{op:?} must restore under TRY");
        rejects("TRY not nullable", ExternalScalarRef { nullable: false, ..try_base.clone() });
        if !casts_left {
            // Without TRY such an op never produces a NULL of its own.
            assert!(!base.nullable);
        }
        rejects(
            "TRY fallibility",
            ExternalScalarRef {
                fallibility: if iana { Fallibility::Infallible } else { Fallibility::Fallible },
                ..try_base.clone()
            },
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Two-worker distributed Parquet scan
// ---------------------------------------------------------------------------

fn write_parquet(path: &Path, ids: &[i32], days: &[Option<i32>], ts: &[Option<i64>], months: &[Option<i32>], secs: &[Option<i64>]) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int32, false),
        ArrowField::new("d", ArrowType::Date32, true),
        ArrowField::new("ts", ArrowType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())), true),
        ArrowField::new("m", ArrowType::Int32, true),
        ArrowField::new("s", ArrowType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(Date32Array::from(days.to_vec())) as ArrayRef,
            Arc::new(TimestampMicrosecondArray::from(ts.to_vec()).with_timezone("UTC")) as ArrayRef,
            Arc::new(Int32Array::from(months.to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(secs.to_vec())) as ArrayRef,
        ],
    )
    .expect("record batch");
    let mut writer = ArrowWriter::try_new(File::create(path).expect("create parquet"), schema, None).expect("writer");
    writer.write(&batch).expect("write");
    writer.close().expect("close");
}

#[tokio::test]
async fn datetime_interval_distributed_two_worker_parquet_scan() {
    let dir = TempDir::new("datetime-interval");
    let (p1, p2) = (dir.path().join("part-00001.parquet"), dir.path().join("part-00002.parquet"));
    // 19724 = 2024-01-02, 19782 = 2024-02-29, 19997 = 2024-10-01.
    write_parquet(
        &p1,
        &[1, 2, 3],
        &[Some(19_782), Some(19_724), None],
        &[Some(LA_OCT3_0130 * S), Some(LA_MAR9_0230 * S), Some(LA_OVERLAP_PST * S)],
        &[Some(1), Some(12), Some(0)],
        &[Some(86_400), Some(86_400), None],
    );
    write_parquet(
        &p2,
        &[4, 5, 6],
        &[Some(19_997), Some(0), Some(19_782)],
        &[Some(LA_DEC3_0130 * S), None, Some(LA_OVERLAP_PDT * S)],
        &[Some(-1), Some(-2), Some(i32::MAX)],
        &[Some(-3_600), Some(1), Some(9_000_000_000_000)],
    );
    let mut views: HashMap<String, Plan> = HashMap::new();
    views.insert("t".into(), parquet_view(&[p1, p2]));
    let db = embedded_db();
    let cluster = DistributedCluster::start().await;

    let sql = "
        SELECT
            id,
            d + CAST(m AS INTERVAL MONTH) AS d_ym,
            d - CAST(s AS INTERVAL SECOND) AS d_dt,
            ts + CAST(m AS INTERVAL MONTH) AS ts_ym,
            ts + CAST(s AS INTERVAL SECOND) AS ts_dt,
            d - DATE '2024-01-01' AS d_diff,
            ts - TIMESTAMP '2024-01-01 00:00:00' AS ts_diff,
            try_subtract(ts, INTERVAL 1 MONTH) AS try_ts_ym,
            ts - d AS ts_d,
            try_subtract(d, ts) AS try_d_ts
        FROM t
        WHERE id < 6
        ORDER BY id
    ";
    for ansi in [true, false] {
        let compiled = compile_sql_with_views(sql, &views, conf(ansi, LA)).expect("compile");
        let emb = rows(&run_embedded(&db, &compiled).expect("embedded"));
        let dist = rows(&cluster.execute_and_assert_two_workers(&compiled, "values").await);
        assert_eq!(dist, emb, "ansi={ansi}");
        assert_eq!(emb.len(), 5);
        // id 1: 2024-02-29 + 1 month, and the fall-back overlap keeps the PDT offset.
        assert_eq!(emb[0][1], "19811", "2024-03-29");
        assert_eq!(emb[0][3], (LA_OVERLAP_PDT * S).to_string());
        assert_eq!(emb[0][5], (59 * DAY).to_string());
        // 2024-10-03 01:30 minus the start of 2024-02-29, on the wall clock; NULL date in id 3.
        assert_eq!(emb[0][8], (217 * DAY + 5_400 * S).to_string());
        assert_eq!(emb[0][9], (-217 * DAY - 5_400 * S).to_string());
        assert_eq!((emb[2][8].as_str(), emb[2][9].as_str()), ("NULL", "NULL"));
        // id 2: the spring-forward gap shifts 02:30 to 03:30.
        assert_eq!(emb[1][4], (LA_MAR10_0330 * S).to_string());
        // id 3: NULL operands give NULL; a zero-month step keeps the PST instant.
        assert_eq!((emb[2][1].as_str(), emb[2][2].as_str(), emb[2][4].as_str()), ("NULL", "NULL", "NULL"));
        assert_eq!(emb[2][3], (LA_OVERLAP_PST * S).to_string());
        // id 4: back one month into the overlap keeps the PST offset.
        assert_eq!(emb[3][3], (LA_OVERLAP_PST * S).to_string());
        assert_eq!(emb[3][7], (LA_OVERLAP_PST * S).to_string());
        assert_eq!(emb[4][7], "NULL");
    }

    // The overflowing row (id 6) raises on a worker, and is NULL under TRY.
    for ansi in [true, false] {
        let failing = compile_sql_with_views(
            "SELECT id, d + CAST(m AS INTERVAL MONTH) FROM t ORDER BY id",
            &views,
            conf(ansi, LA),
        )
        .expect("compile failing");
        let err = cluster.execute_expect_err(&failing, "overflow").await;
        assert!(err.contains("ARITHMETIC_OVERFLOW"), "ansi={ansi}: {err}");
        let tried = compile_sql_with_views(
            "SELECT id, try_add(d, INTERVAL '178956970' YEAR), try_subtract(ts, INTERVAL '-106751991' DAY), try_add(d, INTERVAL 1 MONTH) FROM t ORDER BY id",
            &views,
            conf(ansi, "UTC"),
        )
        .expect("compile try");
        let emb = rows(&run_embedded(&db, &tried).expect("embedded try"));
        let dist = rows(&cluster.execute_and_assert_two_workers(&tried, "try").await);
        assert_eq!(dist, emb, "ansi={ansi}");
        assert_eq!(emb[5], ["6", "NULL", "NULL", "19811"], "ansi={ansi}");
    }

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// 5. Live side-by-side stock Apache Spark 4.3.0 parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn datetime_interval_live_pyspark_4_3_0_parity() {
    use std::process::Command;
    use crate::pb::spark_connect_service_server::SparkConnectServiceServer;

    let python = std::env::var("GOOSE_PYSPARK_PYTHON").unwrap_or_else(|_| {
        "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into()
    });
    if !Path::new(&python).exists() {
        if std::env::var("GOOSE_REQUIRE_PYSPARK").as_deref() == Ok("1") {
            panic!("GOOSE_REQUIRE_PYSPARK=1 but PySpark python not found at {python}");
        }
        return;
    }

    let server = crate::tests::test_server();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let srv_handle = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(SparkConnectServiceServer::new(server))
            .serve_with_incoming_shutdown(incoming, async {
                // A dropped sender also means shutdown.
                let _ = rx.await;
            })
            .await
            .expect("serve");
    });

    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/golden");
    let script = r#"
import sys
sys.path.insert(0, sys.argv[2])
import runner
import pyarrow as pa
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession

value_queries = [
    # DATE - DATE, timestamp differences and mixed operands
    "SELECT DATE '2024-03-01' - DATE '2024-02-01', DATE '2024-02-01' - DATE '2024-03-01', DATE '0001-01-01' - DATE '9999-12-31'",
    "SELECT TIMESTAMP '2024-11-03 12:00:00' - TIMESTAMP '2024-11-02 12:00:00', TIMESTAMP '2024-03-10 12:00:00' - TIMESTAMP '2024-03-09 12:00:00', TIMESTAMP '2024-11-03 01:30:00-08:00' - TIMESTAMP '2024-11-03 01:30:00-07:00'",
    "SELECT TIMESTAMP_NTZ '2024-03-10 12:00:00' - TIMESTAMP_NTZ '2024-03-09 12:00:00', TIMESTAMP '2024-03-10 12:00:00' - TIMESTAMP_NTZ '2024-03-09 12:00:00', TIMESTAMP_NTZ '2024-03-10 12:00:00' - TIMESTAMP '2024-03-09 12:00:00'",
    "SELECT TIMESTAMP '2024-03-10 12:00:00' - DATE '2024-03-10', DATE '2024-03-11' - TIMESTAMP '2024-03-10 12:00:00', TIMESTAMP_NTZ '2020-01-02 00:00:00' - DATE '2020-01-01', DATE '2020-01-01' - TIMESTAMP_NTZ '2020-01-02 00:00:00'",
    "SELECT '2024-03-02' - DATE '2024-03-01', NULL - DATE '2024-03-01'",
    "SELECT TIME '10:00:00' - TIME '09:30:00.5', TIME '00:00:00' - TIME '23:59:59.999999'",
    # DATE +- year-month: clamp, leap years, negative months, proleptic year 0
    "SELECT DATE '2024-02-29' + INTERVAL 1 YEAR, DATE '2024-03-31' - INTERVAL 1 MONTH, DATE '2024-01-31' + INTERVAL '-11' MONTH, INTERVAL '-0-1' YEAR TO MONTH + DATE '2024-03-31', DATE '2100-03-31' - INTERVAL 1 MONTH, DATE '0004-02-29' - INTERVAL 1 YEAR",
    "SELECT DATE '0001-01-31' - (DATE '0001-01-31' - INTERVAL 1 MONTH), DATE '0001-03-01' - (DATE '0001-03-01' - INTERVAL 12 MONTH - INTERVAL 1 DAY), DATE '0001-02-28' - (DATE '0001-03-31' - INTERVAL 13 MONTH), DATE '0001-01-01' - (DATE '0001-01-01' - INTERVAL 2 YEAR)",
    # DATE +- day-time
    "SELECT DATE '2024-02-28' + INTERVAL 2 DAY, DATE '2024-03-01' - INTERVAL 1 DAY, INTERVAL 1 DAY + DATE '2023-02-28', DATE '9999-12-31' + INTERVAL '106751991' DAY",
    "SELECT DATE '2024-03-10' + INTERVAL '2:30' HOUR TO MINUTE, DATE '2024-11-03' + INTERVAL 25 HOUR, DATE '2024-03-01' - INTERVAL 1 SECOND, INTERVAL '1 12' DAY TO HOUR + DATE '2024-02-28'",
    # TIMESTAMP +- intervals around the Los Angeles gap and overlap
    "SELECT TIMESTAMP '2024-11-03 01:30:00-07:00' + INTERVAL 0 MONTH, TIMESTAMP '2024-11-03 01:30:00-08:00' + INTERVAL 0 MONTH, TIMESTAMP '2024-10-03 01:30:00' + INTERVAL 1 MONTH, TIMESTAMP '2024-12-03 01:30:00' - INTERVAL 1 MONTH",
    "SELECT TIMESTAMP '2024-11-02 01:30:00' + INTERVAL 1 DAY, INTERVAL '-1' DAY + TIMESTAMP '2024-11-04 01:30:00', TIMESTAMP '2024-11-03 01:30:00-07:00' + INTERVAL 1 HOUR, TIMESTAMP '2024-11-03 01:30:00-07:00' + INTERVAL 1 DAY, TIMESTAMP '2024-11-03 01:30:00-08:00' - INTERVAL 1 DAY",
    "SELECT TIMESTAMP '2024-03-09 02:30:00' + INTERVAL 1 DAY, TIMESTAMP '2024-02-10 02:30:00' + INTERVAL 1 MONTH, TIMESTAMP '2024-03-11 02:30:00' - INTERVAL 25 HOUR, TIMESTAMP '2024-03-10 01:59:59.999999' + INTERVAL '0.000001' SECOND",
    "SELECT TIMESTAMP '2024-02-29 12:00:00' + INTERVAL 1 YEAR, TIMESTAMP '2024-03-31 12:00:00' - INTERVAL '1-1' YEAR TO MONTH, TIMESTAMP '2098-11-15 12:00:00' + INTERVAL 1 MONTH, TIMESTAMP '1960-04-24 02:30:00' + INTERVAL '-1 02:03:04.5' DAY TO SECOND",
    "SELECT TIMESTAMP_NTZ '2024-03-09 02:30:00' + INTERVAL 1 DAY, TIMESTAMP_NTZ '2024-03-31 02:30:00' - INTERVAL 1 MONTH, TIMESTAMP_NTZ '2100-07-01 12:00:00' + INTERVAL 1 MONTH, INTERVAL 25 HOUR + TIMESTAMP_NTZ '2024-11-03 01:30:00'",
    # Unaligned internal interval values
    "SELECT DATE '2020-01-01' + CAST(1.5BD AS INTERVAL DAY), DATE '2020-01-01' - CAST(1.5BD AS INTERVAL DAY), TIMESTAMP '2020-01-01 00:00:00' + CAST(1.5BD AS INTERVAL DAY), DATE '2020-07-31' + CAST(-1.5BD AS INTERVAL YEAR), TIMESTAMP_NTZ '2020-07-31 01:00:00' - CAST(-1.5BD AS INTERVAL YEAR)",
    # TIME +- day-time
    "SELECT TIME '23:00:00' + INTERVAL 30 MINUTE, INTERVAL 1 HOUR + TIME '01:00:00', TIME '01:00:00' - INTERVAL 1 HOUR, TIME '12:00:00' + INTERVAL '0.000001' SECOND, TIME '12:00:00.123456789' - INTERVAL '0.5' SECOND, TIME '12:00:00.123' + INTERVAL '0 01' DAY TO HOUR",
    # NULL operands
    "SELECT DATE '2020-01-01' + NULL, NULL + DATE '2020-01-01', NULL + TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP_NTZ '2020-01-01 00:00:00' + NULL, DATE '2020-01-01' - NULL, NULL - DATE '2020-01-01', TIMESTAMP '2020-01-01 00:00:00' - NULL, NULL - TIMESTAMP_NTZ '2020-01-01 00:00:00'",
    "SELECT DATE '2020-01-01' + CAST(NULL AS INTERVAL MONTH), CAST(NULL AS DATE) - INTERVAL 1 DAY, CAST(NULL AS TIMESTAMP) - TIMESTAMP '2020-01-01 00:00:00', TIME '01:00:00' + CAST(NULL AS INTERVAL HOUR), TIME '01:00:00' + NULL, NULL + TIME '01:00:00'",
    # TRY forms: values, NULL on every recoverable error, and nullability
    "SELECT try_add(TIMESTAMP '2024-03-09 02:30:00', INTERVAL 1 DAY), try_add(INTERVAL 1 MONTH, TIMESTAMP '2024-10-03 01:30:00'), try_subtract(TIMESTAMP '2024-12-03 01:30:00', INTERVAL 1 MONTH), try_add(DATE '2024-03-10', INTERVAL '2:30' HOUR TO MINUTE), try_add(DATE '2024-02-29', INTERVAL 1 YEAR), try_subtract(DATE '2024-03-31', INTERVAL 1 DAY), try_add(TIMESTAMP_NTZ '2024-03-09 02:30:00', INTERVAL 1 DAY)",
    "SELECT try_add(DATE '2020-01-01', INTERVAL '178956970' YEAR), try_subtract(DATE '2020-01-01', INTERVAL '178956970' YEAR), try_add(TIMESTAMP '2020-01-01 00:00:00', INTERVAL '106751991' DAY), try_add(TIMESTAMP_NTZ '2020-01-01 00:00:00', INTERVAL '178956970' YEAR), try_subtract(DATE '2020-01-01', INTERVAL '-178956970-8' YEAR TO MONTH)",
    "SELECT try_add(TIME '23:00:00', INTERVAL 1 HOUR), try_subtract(TIME '00:00:00', INTERVAL '0.000001' SECOND), try_add(TIME '00:00:00', INTERVAL '106751991' DAY), try_add(TIME '01:00:00', INTERVAL 1 HOUR), try_subtract(TIME '01:00:00', TIME '00:30:00')",
    "SELECT try_subtract(DATE '2024-03-01', DATE '2024-02-01'), try_subtract(TIMESTAMP '2024-11-03 12:00:00', TIMESTAMP '2024-11-02 12:00:00'), try_subtract(TIMESTAMP_NTZ '2024-03-10 12:00:00', DATE '2024-03-09')",
    # Columns, NULL rows and nested expressions
    "SELECT d + i, d - i, ts + i, ts - j, d - d2, ts - d2, (d + i) - d, d + j + i FROM VALUES (DATE '2024-01-31', DATE '2023-12-31', TIMESTAMP '2024-03-09 02:30:00', INTERVAL 1 MONTH, INTERVAL 1 DAY), (NULL, NULL, NULL, NULL, NULL), (DATE '2024-03-31', DATE '2024-11-03', TIMESTAMP '2024-11-04 01:30:00', INTERVAL '-1' MONTH, INTERVAL '-1' DAY) AS t(d, d2, ts, i, j)",
    "SELECT t + i, t - i, try_add(t, i), i + t FROM VALUES (TIME '01:00:00', INTERVAL '0 01' DAY TO HOUR), (TIME '12:30:00', INTERVAL '-0 01' DAY TO HOUR), (NULL, NULL) AS t(t, i)",
    # Mixed DATE / TIMESTAMP / TIMESTAMP_NTZ differences on columns, plain and TRY (gap and overlap rows)
    "SELECT ts - n, n - ts, try_subtract(ts, n), try_subtract(n, ts), ts - d, d - ts, try_subtract(ts, d), try_subtract(d, ts), n - d, d - n, try_subtract(n, d), try_subtract(d, n) FROM VALUES (TIMESTAMP '2024-03-10 12:00:00', TIMESTAMP_NTZ '2024-03-10 02:30:00', DATE '2024-03-10'), (TIMESTAMP '2024-11-03 01:30:00-08:00', TIMESTAMP_NTZ '2024-11-03 01:30:00', DATE '2024-11-04') AS t(ts, n, d)",
    "SELECT ts - n, try_subtract(ts, d), try_subtract(d, n), d - ts FROM VALUES (TIMESTAMP '2024-03-10 12:00:00', TIMESTAMP_NTZ '2024-03-10 02:30:00', DATE '2024-03-10'), (NULL, NULL, NULL) AS t(ts, n, d)",
    "SELECT TIMESTAMP '2024-03-10 12:00:00' - TIMESTAMP_NTZ '2024-03-10 02:30:00', TIMESTAMP_NTZ '2024-11-03 01:30:00' - TIMESTAMP '2024-11-03 01:30:00-08:00', try_subtract(TIMESTAMP '2020-01-02 00:00:00', DATE '2020-01-01'), CAST(DATE '2020-01-01' AS TIMESTAMP_NTZ), CAST(DATE '2020-01-01' AS TIMESTAMP)",
    # The left cast runs before a NULL right operand short-circuits the row; TRY recovers it
    "SELECT try_add(DATE '1970-01-01' + n, i), try_subtract(DATE '1970-01-01' + n, i), try_subtract(DATE '1970-01-01' + n, ts), ts - (DATE '1970-01-01' + n) FROM VALUES (2147483647, CAST(NULL AS INTERVAL HOUR), CAST(NULL AS TIMESTAMP)), (0, INTERVAL 1 HOUR, TIMESTAMP '1970-01-02 00:00:00') AS t(n, i, ts)",
    "SELECT try_subtract(DATE '1970-01-01' + n, ts) FROM VALUES (CAST(NULL AS TIMESTAMP_NTZ), 2147483647), (TIMESTAMP_NTZ '1970-01-01 00:00:00', 2147483647), (TIMESTAMP_NTZ '1970-01-01 00:00:00', 1) AS t(ts, n)",
    # A NULL literal operand folds the operation and its left cast away (NullPropagation)
    "SELECT (DATE '1970-01-01' + n) - CAST(NULL AS TIMESTAMP), (DATE '1970-01-01' + n) - CAST(NULL AS TIMESTAMP_NTZ), (DATE '1970-01-01' + n) + CAST(NULL AS INTERVAL HOUR), (DATE '1970-01-01' + n) - CAST(NULL AS INTERVAL HOUR), (DATE '1970-01-01' + n) + NULL, (DATE '1970-01-01' + n) - NULL FROM (SELECT 2147483647 - CAST(id AS INT) AS n FROM range(1))",
    "SELECT try_subtract(DATE '1970-01-01' + n, CAST(NULL AS TIMESTAMP)), try_add(DATE '1970-01-01' + n, CAST(NULL AS INTERVAL HOUR)), (DATE '1970-01-01' + n) - NULL FROM VALUES (2147483647) AS t(n)",
    # A year no offset brings into the micros range is an invalid string, not a horizon case
    "SELECT TRY_CAST('999999-01-01' AS TIMESTAMP), TRY_CAST('300000-01-01' AS TIMESTAMP), TRY_CAST('300000-01-01 America/New_York' AS TIMESTAMP)",
    "SELECT TRY_CAST(s AS TIMESTAMP) FROM VALUES ('999999-01-01'), ('300000-01-01'), ('2024-01-01') AS t(s)",
    # A known instant needs no zone rules for a zero or sub-day step, even past the horizon
    "SELECT ts + INTERVAL 0 MONTH, ts + INTERVAL 1 HOUR, try_add(ts, INTERVAL '0.5' SECOND) FROM VALUES (TIMESTAMP '2100-07-01 12:00:00+00:00') AS t(ts)",
    # 25 chained steps
    "SELECT TIMESTAMP '2024-01-01 00:00:00'" + " + INTERVAL 1 DAY" * 25,
    "SELECT ts" + " + i" * 25 + " FROM VALUES (TIMESTAMP '2024-01-01 00:00:00', INTERVAL 1 DAY) AS t(ts, i)",
]

# Session zones beyond the two main ones: a day that starts inside a gap (America/Toronto
# 1919-03-30 23:30 -> 00:30) and a fixed offset, which has no transition horizon.
zone_value_queries = {
    "America/Toronto": [
        "SELECT DATE '1919-03-31' + INTERVAL 1 HOUR, DATE '1919-03-31' - INTERVAL 1 HOUR, CAST(DATE '1919-03-31' AS TIMESTAMP), TIMESTAMP '1919-03-30 00:10:00' + INTERVAL 1 DAY, TIMESTAMP '1919-03-31 12:00:00' - DATE '1919-03-31', DATE '1919-03-31' - TIMESTAMP '1919-03-30 12:00:00'",
        "SELECT ts - d, d - ts, try_subtract(ts, d), d + i, d - i, try_add(d, i), d - n FROM VALUES (TIMESTAMP '1919-03-31 12:00:00', DATE '1919-03-31', INTERVAL 1 HOUR, TIMESTAMP_NTZ '1919-03-30 12:00:00') AS t(ts, d, i, n)",
    ],
    "+05:30": [
        "SELECT TIMESTAMP '2024-07-01 12:00:00' + INTERVAL 1 DAY, TIMESTAMP '2100-07-01 12:00:00' + INTERVAL 1 MONTH, DATE '2024-07-01' + INTERVAL 1 HOUR, TIMESTAMP '2024-07-01 12:00:00' - DATE '2024-07-01', try_add(TIMESTAMP '2100-07-01 12:00:00', INTERVAL 1 HOUR), DATE '2100-07-01' - TIMESTAMP_NTZ '2100-06-30 12:00:00'",
        "SELECT CAST('2100-07-01 12:00:00' AS TIMESTAMP) + INTERVAL 1 HOUR, TIMESTAMP '2100-07-01 12:00:00' - TIMESTAMP '2100-06-01 12:00:00'",
    ],
}

# Only meaningful where the session zone is a fixed offset; an IANA zone fails closed there.
utc_only_value_queries = [
    "SELECT TIMESTAMP '2100-07-01 12:00:00' + INTERVAL 1 MONTH, TIMESTAMP '2100-07-01 12:00:00' - INTERVAL 1 DAY, TIMESTAMP '2100-07-01 12:00:00' - TIMESTAMP '2100-06-01 12:00:00', DATE '2100-07-01' + INTERVAL 1 HOUR",
    # A local time past the horizon is refused where it is parsed: no pure instant step on a guessed offset
    "SELECT try_add(TIMESTAMP '2100-07-01 12:00:00', INTERVAL 1 HOUR)",
    "SELECT TIMESTAMP '2100-07-01 12:00:00' + INTERVAL 1 HOUR",
    "SELECT CAST('2100-07-01 12:00:00' AS TIMESTAMP) + INTERVAL 1 HOUR",
    "SELECT try_subtract(ts, d) FROM VALUES (TIMESTAMP '2024-01-01 00:00:00', DATE '2100-07-01') AS t(ts, d)",
    # The refusal of the left DATE is not hidden by the negation overflow TRY recovers
    "SELECT try_subtract(DATE '2100-07-01', INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND)",
]

# Every message parameter must match; plain `ArithmeticException`s compare by message.
error_queries = [
    "SELECT DATE '2020-01-01' + INTERVAL '178956970' YEAR",
    "SELECT DATE '2020-01-01' - INTERVAL '178956970' YEAR",
    "SELECT DATE '2020-01-01' - INTERVAL '-178956970-8' YEAR TO MONTH",
    "SELECT TIMESTAMP '2020-01-01 00:00:00' - INTERVAL '-178956970-8' YEAR TO MONTH",
    "SELECT TIME '23:00:00' + INTERVAL 1 HOUR",
    "SELECT TIME '00:00:00' - INTERVAL '0.000001' SECOND",
    "SELECT TIME '12:00:00.5' + INTERVAL '86401.5' SECOND",
    "SELECT TIME '00:00:00' + INTERVAL '1 02:03' DAY TO MINUTE",
    "SELECT TIME '00:00:00' + INTERVAL '106751991' DAY",
    "SELECT TIME '12:00:00.123' + INTERVAL 1 DAY - INTERVAL 1 DAY",
    "SELECT t + i FROM VALUES (TIME '23:30:00', INTERVAL 45 MINUTE) AS t(t, i)",
    "SELECT TIME '01:00:00' + INTERVAL 1 MONTH",
    "SELECT INTERVAL 1 YEAR + TIME '01:00:00'",
    "SELECT TIME '01:00:00' - INTERVAL 1 MONTH",
    "SELECT TIMESTAMP '2020-01-01 00:00:00' - 1",
    "SELECT 1 - DATE '2020-01-01'",
    "SELECT INTERVAL 1 DAY - DATE '2020-01-01'",
    "SELECT INTERVAL 1 MONTH - TIMESTAMP '2020-01-01 00:00:00'",
    "SELECT TIMESTAMP '2020-01-01 00:00:00' - TRUE",
    "SELECT d - b FROM VALUES (TIMESTAMP_NTZ '2020-01-01 00:00:00', 1.5D) AS t(d, b)",
    "SELECT try_add(TIME '01:00:00', INTERVAL 1 MONTH)",
    # The overflow text names the interval truncated to its end field
    "SELECT TIME '00:00:00' - CAST(0.5BD AS INTERVAL HOUR)",
    "SELECT TIME '23:59:59' + CAST(1.5BD AS INTERVAL MINUTE)",
    "SELECT TIME '00:00:00' + CAST(-1.5BD AS INTERVAL DAY)",
    "SELECT TIME '00:00:00' - CAST(1.5BD AS INTERVAL SECOND)",
    # TIMESTAMP - TIME is a timestamp difference with a wrong second input
    "SELECT TIMESTAMP '2024-01-01 00:00:00' - TIME '00:00:00'",
    "SELECT TIMESTAMP_NTZ '2024-01-01 00:00:00' - TIME '00:00:00'",
    "SELECT try_subtract(TIMESTAMP '2024-01-01 00:00:00', TIME '00:00:00')",
    "SELECT ts - t FROM VALUES (TIMESTAMP '2024-01-01 00:00:00', TIME '00:00:00') AS t(ts, t)",
    "SELECT TIME '00:00:00' - TIMESTAMP '2024-01-01 00:00:00'",
]
plain_arithmetic_queries = [
    ("long overflow", "SELECT TIMESTAMP '2020-01-01 00:00:00' + INTERVAL '106751991' DAY"),
    ("long overflow", "SELECT TIMESTAMP_NTZ '2020-01-01 00:00:00' + INTERVAL '178956970' YEAR"),
    ("long overflow", "SELECT DATE '2020-01-01' + INTERVAL '106751991 01' DAY TO HOUR"),
    ("long overflow", "SELECT ts - i FROM VALUES (TIMESTAMP '2020-01-01 00:00:00', INTERVAL '-106751991' DAY) AS t(ts, i)"),
    # The left cast overflows although the right operand of that row is NULL
    ("long overflow", "SELECT (DATE '1970-01-01' + n) + i FROM VALUES (2147483647, CAST(NULL AS INTERVAL HOUR)), (0, INTERVAL 1 HOUR) AS t(n, i)"),
    ("long overflow", "SELECT (DATE '1970-01-01' + n) - i FROM VALUES (2147483647, CAST(NULL AS INTERVAL HOUR)), (0, INTERVAL 1 HOUR) AS t(n, i)"),
    ("long overflow", "SELECT (DATE '1970-01-01' + n) - ts FROM VALUES (CAST(NULL AS TIMESTAMP), 2147483647) AS t(ts, n)"),
    ("long overflow", "SELECT (DATE '1970-01-01' + n) - ts FROM VALUES (CAST(NULL AS TIMESTAMP_NTZ), 2147483647) AS t(ts, n)"),
    # The left cast fails before a right operand that would fail on the same row
    ("long overflow", "SELECT (DATE '1970-01-01' + n) - CAST(s AS TIMESTAMP) FROM VALUES (2147483647, 'bad') AS t(n, s)"),
    ("long overflow", "SELECT (DATE '1970-01-01' + n) - CAST(s AS TIMESTAMP_NTZ) FROM VALUES (2147483647, 'bad') AS t(n, s)"),
    ("long overflow", "SELECT (DATE '1970-01-01' + n) + (INTERVAL 1 HOUR / z) FROM VALUES (2147483647, 0) AS t(n, z)"),
    ("long overflow", "SELECT (DATE '1970-01-01' + n) - (INTERVAL 1 HOUR / z) FROM VALUES (2147483647, 0) AS t(n, z)"),
    ("long overflow", "SELECT CAST(DATE '1970-01-01' + n AS TIMESTAMP) FROM VALUES (2147483647) AS t(n)"),
    ("long overflow", "SELECT CAST(DATE '1970-01-01' + n AS TIMESTAMP_NTZ) FROM VALUES (106751992) AS t(n)"),
    # Nullable `CAST(DATE AS TIMESTAMP_NTZ)`: IS NULL is evaluated, not folded to false
    ("long overflow", "SELECT ((DATE '1970-01-01' + 106751991) - TIMESTAMP_NTZ '1969-12-31') IS NULL"),
    ("long overflow", "SELECT (DATE '1970-01-01' + 106751991) - TIMESTAMP_NTZ '1969-12-31'"),
]
# Stock Spark raises `long overflow` here only because `ConvertToLocalRelation` interprets a
# projection over VALUES before `NullPropagation` folds the NULL literal. Without that rule
# (and on any other source, see the range() query above) Spark returns NULL, as goose does.
local_relation_null_queries = [
    "SELECT (DATE '1970-01-01' + n) - CAST(NULL AS TIMESTAMP) FROM VALUES (2147483647) AS t(n)",
    "SELECT (DATE '1970-01-01' + n) - CAST(NULL AS TIMESTAMP_NTZ) FROM VALUES (2147483647) AS t(n)",
    "SELECT (DATE '1970-01-01' + n) + CAST(NULL AS INTERVAL HOUR) FROM VALUES (2147483647) AS t(n)",
    "SELECT (DATE '1970-01-01' + n) - CAST(NULL AS INTERVAL HOUR) FROM VALUES (2147483647) AS t(n)",
    "SELECT (DATE '1970-01-01' + n) + NULL FROM VALUES (2147483647) AS t(n)",
]
CONVERT_TO_LOCAL = "org.apache.spark.sql.catalyst.optimizer.ConvertToLocalRelation"
# Errors in ANSI mode, NULL in Legacy mode.
ansi_only_error_queries = [
    "SELECT CAST('999999-01-01' AS TIMESTAMP)",
    "SELECT CAST(s AS TIMESTAMP) FROM VALUES ('300000-01-01') AS t(s)",
]
# Spark rejects these only in Legacy mode (no implicit STRING -> datetime cast).
legacy_only_error_queries = [
    "SELECT '2024-03-02 12:00:00' - TIMESTAMP '2024-03-01 00:00:00'",
    "SELECT TIMESTAMP '2020-01-01 00:00:00' - '2019-01-01'",
    "SELECT '2019-01-01' - TIMESTAMP_NTZ '2020-01-01 00:00:00'",
    "SELECT DATE '2001-10-01' - '2001-09-28'",
]

PHYSICAL = {"date": "getInt", "timestamp": "getLong", "timestamp_ntz": "getLong"}

def spark_physical_rows(df):
    """Catalyst internal values: epoch days, epoch micros, interval micros, TIME nanos."""
    fields = df.schema.fields
    out = []
    for jr in df._jdf.queryExecution().executedPlan().executeCollect():
        row = []
        for idx, f in enumerate(fields):
            typ = f.dataType.simpleString()
            if jr.isNullAt(idx):
                row.append(None)
            elif typ in PHYSICAL:
                row.append(int(getattr(jr, PHYSICAL[typ])(idx)))
            elif typ.startswith("interval ") or typ.startswith("time("):
                row.append(int(jr.getLong(idx)))
            else:
                raise AssertionError(f"unexpected result type {typ}")
        out.append(row)
    return out

def goose_physical_rows(table):
    cols = []
    for col in table.columns:
        arr = col.combine_chunks()
        if pa.types.is_null(arr.type):
            cols.append([None] * len(arr))
        else:
            width = pa.int32() if pa.types.is_date32(arr.type) or pa.types.is_int32(arr.type) else pa.int64()
            cols.append(arr.cast(width).to_pylist())
    return [list(r) for r in zip(*cols)]

def schema_of(schema):
    return [(f.name, f.dataType.jsonValue(), f.nullable) for f in schema.fields]

def spark_error(spark, query):
    try:
        spark.sql(query)._jdf.queryExecution().executedPlan().executeCollect()
    except Exception as exc:
        cond = exc.getCondition() if hasattr(exc, "getCondition") else None
        return {
            "condition": cond,
            "sql_state": exc.getSqlState() if hasattr(exc, "getSqlState") else None,
            "parameters": dict(exc.getMessageParameters()) if cond else {},
            "exception": type(exc).__name__,
            "raw": str(exc),
        }
    raise AssertionError(f"stock Spark 4.3.0 unexpectedly succeeded for: {query}")

def goose_error(session, query):
    try:
        session.sql(query)._to_table()
    except Exception as exc:
        err = runner.error(exc)
        err["raw"] = str(exc)
        if hasattr(exc, "getMessageParameters") and err["condition"]:
            err["parameters"] = dict(exc.getMessageParameters())
        return err
    raise AssertionError(f"goose unexpectedly succeeded for: {query}")

def check_values(spark, session, tag, q):
    o_df = spark.sql(q)
    exp_schema = schema_of(o_df.schema)
    exp_rows = spark_physical_rows(o_df)
    try:
        g_tbl, g_schema = session.sql(q)._to_table()
    except Exception as e:
        raise RuntimeError(f"[{tag}] goose failed on: {q}\n{e}") from e
    got_schema = schema_of(g_schema)
    assert got_schema == exp_schema, f"[{tag}] schema mismatch for {q}\n  got={got_schema}\n  exp={exp_schema}"
    got_rows = goose_physical_rows(g_tbl)
    assert got_rows == exp_rows, f"[{tag}] values mismatch for {q}\n  got={got_rows}\n  exp={exp_rows}"

def check_error(spark, session, tag, q):
    s_err = spark_error(spark, q)
    assert s_err["condition"], f"[{tag}] stock Spark raised no error condition for {q}: {s_err}"
    g_err = goose_error(session, q)
    for key in ("condition", "sql_state", "exception", "parameters"):
        assert g_err[key] == s_err[key], f"[{tag}] {q} {key} mismatch:\n  goose={g_err}\n  spark={s_err}"

spark = (
    ClassicSparkSession.builder.master("local[1]")
    .appName("goose-datetime-interval-oracle")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.timeType.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("OFF")
session = ConnectSparkSession.builder.remote(sys.argv[1]).getOrCreate()

try:
    for tz in ("UTC", "America/Los_Angeles"):
        for ansi in ("true", "false"):
            tag = f"tz={tz} ansi={ansi}"
            for s in (spark, session):
                s.conf.set("spark.sql.session.timeZone", tz)
                s.conf.set("spark.sql.ansi.enabled", ansi)
            for q in value_queries + (utc_only_value_queries if tz == "UTC" else []):
                check_values(spark, session, tag, q)
            for q in error_queries + (legacy_only_error_queries if ansi == "false" else []):
                check_error(spark, session, tag, q)
            if ansi == "true":
                for q in legacy_only_error_queries:
                    check_values(spark, session, tag, q)
            for q in ansi_only_error_queries:
                (check_error if ansi == "true" else check_values)(spark, session, tag, q)
            for q in local_relation_null_queries:
                s_err = spark_error(spark, q)
                assert s_err["condition"] is None and "long overflow" in s_err["raw"], f"[{tag}] {q}: {s_err}"
                spark.conf.set("spark.sql.optimizer.excludedRules", CONVERT_TO_LOCAL)
                try:
                    check_values(spark, session, tag, q)
                finally:
                    spark.conf.unset("spark.sql.optimizer.excludedRules")
            for fragment, q in plain_arithmetic_queries:
                s_err = spark_error(spark, q)
                assert s_err["condition"] is None and fragment in s_err["raw"], f"[{tag}] {q}: {s_err}"
                g_err = goose_error(session, q)
                assert fragment in g_err["raw"], f"[{tag}] {q}: {g_err}"
            if tz != "UTC":
                # Stock Spark answers; goose refuses instead of guessing post-horizon rules.
                for q in utc_only_value_queries:
                    spark.sql(q).collect()
                    g_err = goose_error(session, q)
                    assert "U-literal-zone" in g_err["raw"], f"[{tag}] {q}: {g_err}"
    for tz, queries in zone_value_queries.items():
        for ansi in ("true", "false"):
            for s in (spark, session):
                s.conf.set("spark.sql.session.timeZone", tz)
                s.conf.set("spark.sql.ansi.enabled", ansi)
            for q in queries:
                check_values(spark, session, f"tz={tz} ansi={ansi}", q)
finally:
    session.stop()
    spark.stop()
"#;

    let remote_url = format!("sc://127.0.0.1:{}", addr.port());
    let output = tokio::task::spawn_blocking(move || {
        Command::new(&python)
            .env("TZ", "UTC")
            .args(["-c", script, &remote_url, golden_dir.to_str().unwrap()])
            .output()
            .expect("spawn python")
    })
    .await
    .expect("join python");

    // The server may already be gone if it failed; the join below reports that.
    let _ = tx.send(());
    srv_handle.await.expect("join server");

    assert!(
        output.status.success(),
        "PySpark datetime/interval parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
