//! `make_timestamp` / `try_make_timestamp` with explicit zones, extended-year DATE and
//! TIMESTAMP values, optional `[zzz]` short zone names in `to_timestamp`, and RFC 822 `Z`
//! offsets in `date_format`.
//!
//! Expected values were produced by stock Apache Spark 4.3.0 (PySpark) under the listed
//! session zone; refusals mark the places where Goose deliberately fails closed instead.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Int32Type, Int64Type, TimestampMicrosecondType};
use arrow_schema::{DataType as ArrowType, TimeUnit};
use goose_dataframe::Database;
use goose_function::FunctionId;
use goose_ir::{ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use tonic::{Code, Status};

use super::interval_arith_tests::{compile_sql_with_views, embedded_db, run_embedded};
use crate::spark_kernels::{
    CastTsTzPayload, DateFormatPayload, KERNEL_VERSION, MakeTimestampDateTimePayload, MakeTimestampPayload, ParseDtPatternPayload,
    ParseDtReturnKind, SPARK_NAMESPACE, spark_udf_registry,
};

const LA: &str = "America/Los_Angeles";

fn conf(ansi: bool, tz: &str) -> HashMap<String, String> {
    let mut c = crate::default_conf();
    c.insert("spark.sql.ansi.enabled".into(), ansi.to_string());
    c.insert("spark.sql.session.timeZone".into(), tz.into());
    c
}

fn cell(col: &arrow_array::ArrayRef, row: usize) -> String {
    if col.is_null(row) {
        return "NULL".into();
    }
    match col.data_type() {
        ArrowType::Date32 => col.as_primitive::<Date32Type>().value(row).to_string(),
        ArrowType::Timestamp(TimeUnit::Microsecond, _) => {
            col.as_primitive::<TimestampMicrosecondType>().value(row).to_string()
        }
        ArrowType::Int32 => col.as_primitive::<Int32Type>().value(row).to_string(),
        ArrowType::Int64 => col.as_primitive::<Int64Type>().value(row).to_string(),
        ArrowType::Utf8 => col.as_string::<i32>().value(row).to_string(),
        ArrowType::Boolean => col.as_boolean().value(row).to_string(),
        other => panic!("unexpected arrow type {other:?}"),
    }
}

fn all_rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    batches
        .iter()
        .flat_map(|b| (0..b.num_rows()).map(move |r| b.columns().iter().map(|c| cell(c, r)).collect()))
        .collect()
}

/// All rows of `sql` as physical values, or the compile / execution error message.
fn query(db: &Arc<Database>, sql: &str, ansi: bool, tz: &str) -> Result<Vec<Vec<String>>, String> {
    let compiled = compile_sql_with_views(sql, &HashMap::new(), conf(ansi, tz)).map_err(|e| e.to_string())?;
    Ok(all_rows(&run_embedded(db, &compiled)?))
}

/// First row of `SELECT <exprs>`.
fn eval(db: &Arc<Database>, exprs: &str, ansi: bool, tz: &str) -> Result<Vec<String>, String> {
    query(db, &format!("SELECT {exprs}"), ansi, tz).map(|mut r| r.remove(0))
}

#[track_caller]
fn ok(db: &Arc<Database>, exprs: &str, ansi: bool, tz: &str, want: &[&str]) {
    let got = eval(db, exprs, ansi, tz).unwrap_or_else(|e| panic!("ansi={ansi} tz={tz} {exprs}: {e}"));
    assert_eq!(got, want, "ansi={ansi} tz={tz} {exprs}");
}

#[track_caller]
fn fails(db: &Arc<Database>, exprs: &str, ansi: bool, tz: &str, needle: &str) {
    match eval(db, exprs, ansi, tz) {
        Ok(v) => panic!("ansi={ansi} tz={tz} {exprs}: expected `{needle}`, got {v:?}"),
        Err(e) => assert!(e.contains(needle), "ansi={ansi} tz={tz} {exprs}: expected `{needle}`, got {e}"),
    }
}

fn settings(ansi: bool, tz: &str) -> [(&'static str, String); 2] {
    [("spark.sql.ansi.enabled", ansi.to_string()), ("spark.sql.session.timeZone", tz.to_string())]
}

/// The Connect gRPC status of a failing `sql`, as the client receives it.
fn connect_error(sql: &str, ansi: bool, tz: &str) -> Status {
    let conf = settings(ansi, tz);
    let conf: Vec<(&str, &str)> = conf.iter().map(|(k, v)| (*k, v.as_str())).collect();
    match crate::read::tests::run(sql, &conf) {
        Ok(_) => panic!("ansi={ansi} tz={tz} {sql}: expected an error"),
        // Frontend errors get their wire details at the RPC boundary.
        Err(status) if status.details().is_empty() => crate::read::numbered(status),
        Err(status) => status,
    }
}

/// Output column names of `sql` over Connect.
fn column_names(sql: &str, tz: &str) -> Vec<String> {
    let conf = settings(true, tz);
    let conf: Vec<(&str, &str)> = conf.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let batches = crate::read::tests::run(sql, &conf).unwrap_or_else(|e| panic!("{sql}: {e}"));
    batches[0].schema().fields().iter().map(|f| f.name().clone()).collect()
}

#[track_caller]
fn assert_refusal(status: Status, id: &str, phase: &str) {
    assert_eq!(status.code(), Code::Unimplemented, "{status:?}");
    assert_eq!(status.metadata().get("goose-phase").and_then(|v| v.to_str().ok()), Some(phase), "{status:?}");
    assert_eq!(crate::errors::decode_error_metadata(status).get("rejectionId").map(String::as_str), Some(id));
}

#[track_caller]
fn assert_spark_error(status: Status, class: &str, sqlstate: &str, params: &[(&str, &str)]) {
    let meta = crate::errors::decode_error_metadata(status);
    assert_eq!(meta.get("errorClass").map(String::as_str), Some(class), "{meta:?}");
    assert_eq!(meta.get("sqlState").map(String::as_str), Some(sqlstate), "{meta:?}");
    let got: HashMap<String, String> = serde_json::from_str(&meta["messageParameters"]).unwrap();
    for (k, v) in params {
        assert_eq!(got.get(*k).map(String::as_str), Some(*v), "{meta:?}");
    }
}

// ---------------------------------------------------------------------------
// 1. make_timestamp(year, month, day, hour, min, sec[, zone])
// ---------------------------------------------------------------------------

#[test]
fn make_timestamp_fields_zones_dst_and_carry() {
    let db = embedded_db();
    for ansi in [true, false] {
        // DST fall-back overlap keeps the earlier offset; the spring-forward gap shifts forward.
        ok(&db, "make_timestamp(2024, 11, 3, 1, 30, 0)", ansi, LA, &["1730622600000000"]);
        ok(&db, "make_timestamp(2024, 3, 10, 2, 30, 0)", ansi, LA, &["1710066600000000"]);
        ok(&db, "make_timestamp(2024, 3, 10, 2, 30, 0, 'America/Los_Angeles')", ansi, "UTC", &["1710066600000000"]);
        ok(&db, "make_timestamp(2024, 11, 3, 1, 30, 0, 'UTC')", ansi, LA, &["1730597400000000"]);
        // sec = 60 carries one local minute before the zone is applied: 01:59:60 on the
        // fall-back day is 02:00 PST, not 01:59 PDT + 60 s.
        ok(&db, "make_timestamp(2024, 11, 3, 1, 59, 60)", ansi, LA, &["1730628000000000"]);
        ok(&db, "make_timestamp(2024, 11, 3, 1, 59, 59.9999995)", ansi, LA, &["1730628000000000"]);
        ok(&db, "make_timestamp(2024, 11, 3, 1, 59, 60, 'America/Los_Angeles')", ansi, "UTC", &["1730628000000000"]);
        // Region IDs, short IDs and offsets.
        ok(
            &db,
            "make_timestamp(2021, 7, 11, 6, 30, 45.678, 'MIT'), make_timestamp(2021, 7, 11, 6, 30, 45.678, 'PST'), \
             make_timestamp(2021, 7, 11, 6, 30, 45.678, 'JST'), make_timestamp(2021, 7, 11, 6, 30, 45.678, 'CET'), \
             make_timestamp(2021, 7, 11, 6, 30, 45.678, '+05:30'), make_timestamp(2021, 7, 11, 6, 30, 45.678, '-8')",
            ansi,
            LA,
            &[
                "1625938245678000",
                "1626010245678000",
                "1625952645678000",
                "1625977845678000",
                "1625965245678000",
                "1626013845678000",
            ],
        );
        // A NULL zone is NULL.
        ok(&db, "make_timestamp(2021, 7, 11, 6, 30, 45.678, NULL)", ansi, LA, &["NULL"]);
        // Extended years in both directions.
        ok(&db, "make_timestamp(-1969, 12, 31, 16, 0, 0.0)", ansi, "UTC", &["-124271308800000000"]);
        ok(&db, "make_timestamp(99999, 3, 18, 12, 3, 17.0)", ansi, "UTC", &["3093503054597000000"]);
        // Fixed offsets have no transition horizon.
        ok(&db, "make_timestamp(2100, 7, 1, 12, 0, 0, 'UTC')", ansi, LA, &["4118126400000000"]);
    }

    // Dynamic zone column.
    let sql = "SELECT make_timestamp(2021, 7, 11, 6, 30, 45.678, z) \
               FROM VALUES ('UTC'), ('+05:30'), (NULL), ('Asia/Tokyo') AS t(z)";
    for ansi in [true, false] {
        let got = query(&db, sql, ansi, LA).unwrap_or_else(|e| panic!("ansi={ansi}: {e}"));
        assert_eq!(
            got,
            [["1625985045678000"], ["1625965245678000"], ["NULL"], ["1625952645678000"]],
            "ansi={ansi}"
        );
    }
}

#[test]
fn make_timestamp_field_errors_and_refusals() {
    let db = embedded_db();
    // Seconds outside [0, 60] with a fraction: INVALID_FRACTION_OF_SECOND is checked first,
    // even before an out-of-range month.
    fails(&db, "make_timestamp(2021, 7, 11, 6, 30, 60.000001)", true, LA, "INVALID_FRACTION_OF_SECOND");
    fails(&db, "make_timestamp(2021, 13, 11, 6, 30, 60.5)", true, LA, "INVALID_FRACTION_OF_SECOND");
    fails(&db, "make_timestamp(2021, 13, 11, 6, 30, 0)", true, LA, "DATETIME_FIELD_OUT_OF_BOUNDS");
    fails(&db, "make_timestamp(2021, 2, 29, 6, 30, 0)", true, LA, "DATETIME_FIELD_OUT_OF_BOUNDS");
    fails(&db, "make_timestamp(2021, 7, 11, 24, 0, 0)", true, LA, "DATETIME_FIELD_OUT_OF_BOUNDS");
    fails(&db, "make_timestamp(2021, 7, 11, 6, 30, 61)", true, LA, "DATETIME_FIELD_OUT_OF_BOUNDS");
    for (exprs, ansi) in [
        ("make_timestamp(2021, 7, 11, 6, 30, 60.000001)", false),
        ("try_make_timestamp(2021, 7, 11, 6, 30, 60.000001)", true),
        ("make_timestamp(2021, 13, 11, 6, 30, 0)", false),
        ("try_make_timestamp(2021, 2, 29, 6, 30, 0)", true),
        ("try_make_timestamp(2021, 7, 11, 6, 30, 61, 'UTC')", false),
    ] {
        ok(&db, exprs, ansi, LA, &["NULL"]);
    }

    // `long overflow` is raised even under TRY.
    for (exprs, ansi) in [
        ("make_timestamp(294248, 1, 1, 0, 0, 0, 'UTC')", true),
        ("try_make_timestamp(294248, 1, 1, 0, 0, 0, 'UTC')", true),
        ("make_timestamp(294248, 1, 1, 0, 0, 0, 'UTC')", false),
    ] {
        fails(&db, exprs, ansi, LA, "long overflow");
    }

    // Spark truncates the unscaled seconds to an int and silently wraps (4354.967296 becomes
    // 60 s); Goose refuses instead of reproducing the wrapped value.
    for ansi in [true, false] {
        fails(&db, "make_timestamp(2021, 1, 1, 0, 0, 4354.967296)", ansi, LA, "[U-literal]");
        fails(&db, "make_timestamp(2021, 1, 1, 0, 0, -2147.483649)", ansi, LA, "[U-literal]");
    }
    // The runtime refusal reaches the Connect client as a numbered rejection.
    for f in ["make_timestamp", "try_make_timestamp"] {
        for ansi in [true, false] {
            let status = connect_error(&format!("SELECT {f}(2021, 1, 1, 0, 0, 4354.967296, 'UTC')"), ansi, LA);
            assert_refusal(status, "U-literal", "runtime");
        }
    }

    // IANA transitions are only known before 2099: refused even under TRY.
    for (exprs, ansi, tz) in [
        ("make_timestamp(2100, 7, 1, 12, 0, 0)", true, LA),
        ("try_make_timestamp(2100, 7, 1, 12, 0, 0)", true, LA),
        ("try_make_timestamp(2100, 7, 1, 12, 0, 0, 'America/Los_Angeles')", false, "UTC"),
    ] {
        fails(&db, exprs, ansi, tz, "[U-literal-zone]");
    }

    // Invalid zones: ANSI raises INVALID_TIMEZONE; the explicit zone is not trimmed, and zone
    // IDs are case sensitive. `ROC` is a chrono-tz ID that the JDK does not know.
    for z in ["Invalid/Zone", " UTC", "utc", "america/los_angeles", "ROC"] {
        let status = connect_error(&format!("SELECT make_timestamp(2021, 7, 11, 6, 30, 45.678, '{z}')"), true, LA);
        assert_spark_error(status, "INVALID_TIMEZONE", "22009", &[("timeZone", z)]);
    }
    // IDs whose validity depends on the JDK are refused: `SystemV/*` (JDK only) and
    // `America/Coyhaique` (JDK 17.0.16+ only).
    for z in ["SystemV/PST8PDT", "America/Coyhaique"] {
        let status = connect_error(&format!("SELECT make_timestamp(2021, 7, 11, 6, 30, 45.678, '{z}')"), true, LA);
        assert_refusal(status, "U-literal-zone", "runtime");
    }
    let dynamic = "SELECT make_timestamp(2021, 7, 11, 6, 30, 45.678, z) FROM VALUES ('UTC'), ('Invalid/Zone') AS t(z)";
    let err = query(&db, dynamic, true, LA).unwrap_err();
    assert!(err.contains("INVALID_TIMEZONE"), "{err}");
    // Outside ANSI (and under TRY) Spark's result depends on whether the optimizer folds the
    // call, so Goose refuses rather than choosing between an error and NULL.
    for (exprs, ansi) in [
        ("make_timestamp(2021, 7, 11, 6, 30, 45.678, 'Invalid/Zone')", false),
        ("try_make_timestamp(2021, 7, 11, 6, 30, 45.678, 'Invalid/Zone')", true),
        ("try_make_timestamp(2021, 7, 11, 6, 30, 45.678, ' UTC')", false),
    ] {
        fails(&db, exprs, ansi, LA, "[U-literal-zone]");
    }
    let err = query(&db, dynamic, false, LA).unwrap_err();
    assert!(err.contains("[U-literal-zone]"), "{err}");
}

#[test]
fn make_timestamp_fields_implicit_casts_and_null_arguments() {
    let db = embedded_db();
    for ansi in [true, false] {
        // `ImplicitCastInputTypes`: an INT zone becomes the string "-8", STRING seconds a
        // DECIMAL(16, 6), STRING / BIGINT / DECIMAL fields an INT.
        ok(
            &db,
            "make_timestamp(2024, 1, 1, 0, 0, 0, -8), make_timestamp(2024, 1, 1, 0, 0, '5.5'), \
             make_timestamp('2024', 1, 1, 0, 0, 5.5BD), make_timestamp(2024L, 1, 1, 0, 0, 0)",
            ansi,
            LA,
            &["1704096000000000", "1704096005500000", "1704096005500000", "1704096000000000"],
        );
        // A DECIMAL field narrowed to INT: truncated under ANSI, Goose's legacy narrowing
        // refusal otherwise.
        let narrowed = "make_timestamp(2024.5, 1, 1, 0, 0, 0)";
        if ansi {
            ok(&db, narrowed, ansi, LA, &["1704096000000000"]);
        } else {
            fails(&db, narrowed, ansi, LA, "[U-legacy-narrowing]");
        }
        // A NULL-typed argument that raises is still evaluated...
        for f in ["make_timestamp", "try_make_timestamp"] {
            fails(&db, &format!("{f}(2024, 1, 1, 0, 0, 0, raise_error('boom'))"), ansi, LA, "USER_RAISED_EXCEPTION");
            fails(&db, &format!("{f}(2024, 1, 1, 0, 0, raise_error('boom'))"), ansi, LA, "USER_RAISED_EXCEPTION");
            // ...unless a NULL literal folds the call, as Spark's NullPropagation does.
            ok(&db, &format!("{f}(2024, raise_error('boom'), NULL, 0, 0, 0)"), ansi, LA, &["NULL"]);
            // The DATE[, TIME[, zone]] forms (`ExpectsInputTypes`) replace a NULL-typed argument
            // with a NULL literal.
            ok(&db, &format!("{f}(DATE '2024-01-01', TIME '00:00:00', raise_error('boom'))"), ansi, LA, &["NULL"]);
        }
        fails(&db, "make_timestamp(DATE '2024-01-01', 1, 1, 0, 0, 0)", ansi, LA, "DATATYPE_MISMATCH");
        // DOUBLE seconds keep Goose's floating-to-decimal refusal.
        fails(&db, "make_timestamp(2024, 1, 1, 0, 0, 5.5D)", ansi, LA, "[U-floating-to-decimal]");
    }
    fails(&db, "make_timestamp(2024, 1, 1, 0, 0, 'abc')", true, LA, "CAST_INVALID_INPUT");
    ok(&db, "make_timestamp(2024, 1, 1, 0, 0, 'abc')", false, LA, &["NULL"]);
}

#[test]
fn make_timestamp_column_names() {
    // `TryMakeTimestamp.parameters` omits the zone of the 7-argument form only.
    assert_eq!(
        column_names(
            "SELECT try_make_timestamp(2024, 1, 1, 0, 0, 0, 'UTC'), \
             try_make_timestamp(DATE '2024-01-01', TIME '00:00:00', 'UTC'), make_timestamp(2024, 1, 1, 0, 0, 0, 'UTC')",
            "UTC"
        ),
        [
            "try_make_timestamp(2024, 1, 1, 0, 0, 0)",
            "try_make_timestamp(DATE '2024-01-01', TIME '00:00:00', UTC)",
            "make_timestamp(2024, 1, 1, 0, 0, 0, UTC)",
        ]
    );
}

#[test]
fn explicit_zone_instants_past_horizon() {
    let db = embedded_db();
    let (jan, jul) = ("make_timestamp(2100, 1, 1, 12, 0, 0, 'UTC')", "make_timestamp(2100, 7, 1, 12, 0, 0, 'UTC')");
    for ansi in [true, false] {
        // Spark steps and measures in local time: 4345 hours in the session zone, where
        // chrono-tz has no daylight saving rules left.
        for e in [
            format!("timestampdiff(HOUR, {jan}, {jul})"),
            format!("timestampadd(DAY, 1, {jan})"),
            format!("timestampadd(MONTH, 1, {jan})"),
        ] {
            fails(&db, &e, ansi, LA, "[U-literal-zone]");
        }
        ok(&db, &format!("timestampdiff(HOUR, {jan}, {jul})"), ansi, "UTC", &["4344"]);
        // Sub-day steps need no zone rules.
        ok(&db, &format!("timestampadd(HOUR, 1, {jan})"), ansi, LA, &["4102491600000000"]);
    }
}

// ---------------------------------------------------------------------------
// 2. make_timestamp(date[, time[, zone]])
// ---------------------------------------------------------------------------

#[test]
fn make_timestamp_date_time_zone() {
    let db = embedded_db();
    for ansi in [true, false] {
        for f in ["make_timestamp", "try_make_timestamp"] {
            ok(
                &db,
                &format!(
                    "{f}(DATE '2021-07-11', TIME '06:30:45.678', 'JST'), {f}(DATE '2021-07-11', TIME '06:30:45.678'), \
                     {f}(DATE '2021-07-11'), {f}(DATE '2024-03-10', TIME '02:30:00', 'America/Los_Angeles')"
                ),
                ansi,
                LA,
                &["1625952645678000", "1626010245678000", "1625986800000000", "1710066600000000"],
            );
            ok(&db, &format!("{f}(DATE '2021-07-11', TIME '06:30:45', NULL)"), ansi, LA, &["NULL"]);
            // INVALID_TIMEZONE in every mode, including TRY; no trimming, case sensitive, and
            // chrono-tz-only IDs are invalid.
            for z in ["Invalid/Zone", " UTC", "utc", "america/los_angeles", "ROC"] {
                fails(
                    &db,
                    &format!("{f}(DATE '2021-07-11', TIME '06:30:45.678', '{z}')"),
                    ansi,
                    LA,
                    "INVALID_TIMEZONE",
                );
            }
            // JDK-only IDs are refused.
            fails(
                &db,
                &format!("{f}(DATE '2021-07-11', TIME '06:30:45.678', 'SystemV/PST8PDT')"),
                ansi,
                LA,
                "[U-literal-zone]",
            );
            // Past the IANA horizon.
            fails(
                &db,
                &format!("{f}(DATE '2100-07-01', TIME '12:00:00', 'America/Los_Angeles')"),
                ansi,
                "UTC",
                "[U-literal-zone]",
            );
        }
    }
    let sql = "SELECT make_timestamp(DATE '2021-07-11', TIME '06:30:45.678', z) \
               FROM VALUES ('UTC'), (NULL), ('+05:30') AS t(z)";
    assert_eq!(
        query(&db, sql, false, LA).unwrap(),
        [["1625985045678000"], ["NULL"], ["1625965245678000"]]
    );
    let status = connect_error(
        "SELECT try_make_timestamp(DATE '2021-07-11', TIME '06:30:45.678', ' UTC')",
        false,
        LA,
    );
    assert_spark_error(status, "INVALID_TIMEZONE", "22009", &[("timeZone", " UTC")]);
}

// ---------------------------------------------------------------------------
// 3. Extended years
// ---------------------------------------------------------------------------

#[test]
fn extended_year_dates_and_timestamps() {
    let db = embedded_db();
    assert_eq!(crate::types::civil_date(-719_893), "-0001-01-01");
    assert_eq!(crate::types::civil_date(-719_528), "0000-01-01");
    assert_eq!(crate::types::civil_date(2_932_896), "9999-12-31");
    assert_eq!(crate::types::civil_date(2_932_897), "+10000-01-01");
    assert_eq!(crate::types::civil_date(364_522_683), "+999999-03-18");

    for ansi in [true, false] {
        ok(
            &db,
            "cast(DATE '-0001-01-01' AS STRING), cast(DATE '+10000-01-01' AS STRING), cast(DATE '0000-01-01' AS STRING)",
            ansi,
            LA,
            &["-0001-01-01", "+10000-01-01", "0000-01-01"],
        );
        ok(
            &db,
            "cast(make_date(-1, 1, 1) AS STRING), cast(make_date(10000, 1, 1) AS STRING), \
             cast(CAST('+10000-01-01' AS DATE) AS STRING), cast(CAST('-0001-12-31' AS DATE) AS STRING)",
            ansi,
            LA,
            &["-0001-01-01", "+10000-01-01", "+10000-01-01", "-0001-12-31"],
        );
        ok(&db, "DATE '999999-03-18'", ansi, LA, &["364522683"]);
        ok(&db, "make_date(5881580, 7, 11), make_date(-5877641, 6, 23)", ansi, LA, &["2147483647", "-2147483648"]);
        ok(
            &db,
            "TIMESTAMP '+99999-03-18T12:03:17', TIMESTAMP '-000001'",
            ansi,
            "UTC",
            &["3093503054597000000", "-62198755200000000"],
        );
        // Invalid typed literals are parse errors.
        fails(&db, "DATE 'abc'", ansi, LA, "INVALID_TYPED_LITERAL");
        fails(&db, "TIMESTAMP '2021-13-01'", ansi, LA, "INVALID_TYPED_LITERAL");
        // Date32 overflow is raised in every mode, after the Java year bounds.
        fails(&db, "make_date(999999999, 1, 1)", ansi, LA, "ARITHMETIC_OVERFLOW");
        fails(&db, "make_date(5881580, 7, 12)", ansi, LA, "ARITHMETIC_OVERFLOW");
        // The wall clock overflows microseconds; Goose refuses the literal.
        fails(&db, "TIMESTAMP '+294247-01-10 04:00:54.775808'", ansi, "UTC", "[U-literal]");
        // Java `String.trim()` keeps U+00A0, so the zone is invalid.
        fails(&db, "TIMESTAMP '2024-01-01T00:00:00\u{a0}Z'", ansi, "UTC", "INVALID_TYPED_LITERAL");
        // The column label of an explicit-offset literal is the session-zone wall clock,
        // which the IANA horizon bounds.
        for lit in ["TIMESTAMP '+99999-03-18T12:03:17Z'", "TIMESTAMP '+294247-01-01T00:00:00Z'"] {
            fails(&db, lit, ansi, LA, "[U-literal-zone]");
        }
        ok(&db, "TIMESTAMP '+294247-01-01T00:00:00Z'", ansi, "UTC", &["9223371244800000000"]);
        // Spark validates a literal's zone with `ZoneId.of`, also for TIMESTAMP_NTZ, whose
        // result drops it: IDs whose validity depends on the JDK are refused.
        for lit in [
            "TIMESTAMP_NTZ '+10000-01-01T00:00:00 America/Coyhaique'",
            "TIMESTAMP '2021-01-01T00:00:00SystemV/PST8PDT'",
            "TIMESTAMP_NTZ '2021-01-01T00:00:00 SystemV/EST5'",
        ] {
            fails(&db, lit, ansi, "UTC", "[U-literal-zone]");
        }
    }
    // Comments and raw-string prefixes between the type and the string still make a typed
    // literal.
    for sql in [
        "SELECT TIMESTAMPTZ /*x*/ '2024-01-01'",
        "SELECT TIMESTAMPTZ -- c\n '2024-01-01'",
        "SELECT TIMESTAMPTZ r'2024-01-01'",
    ] {
        let status = connect_error(sql, true, LA);
        assert_spark_error(status, "UNSUPPORTED_TYPED_LITERAL", "0A000", &[("unsupportedType", "\"TIMESTAMPTZ\"")]);
    }
    let status = connect_error("SELECT TIMESTAMP_LTZ /*x*/ 'bad'", true, LA);
    assert_spark_error(status, "INVALID_TYPED_LITERAL", "42604", &[("valueType", "\"TIMESTAMP_LTZ\"")]);
    ok(&db, "TIMESTAMP_LTZ /*x*/ '2024-01-01'", true, LA, &["1704096000000000"]);
    let status = connect_error("SELECT TIMESTAMP_LTZ 'bad'", true, LA);
    assert_spark_error(status, "INVALID_TYPED_LITERAL", "42604", &[("valueType", "\"TIMESTAMP_LTZ\""), ("value", "'bad'")]);
    let status = connect_error("SELECT timestamp_ltz 'bad'", true, LA);
    assert_spark_error(status, "INVALID_TYPED_LITERAL", "42604", &[("valueType", "\"TIMESTAMP_LTZ\"")]);
    let status = connect_error("SELECT TIMESTAMPTZ '2024-01-01'", true, LA);
    assert_spark_error(status, "UNSUPPORTED_TYPED_LITERAL", "0A000", &[("unsupportedType", "\"TIMESTAMPTZ\"")]);
    assert_eq!(column_names("SELECT TIMESTAMP_LTZ '2024-01-01 00:00:00'", "UTC"), ["TIMESTAMP '2024-01-01 00:00:00'"]);
    fails(&db, "make_date(1000000000, 1, 1)", true, LA, "DATETIME_FIELD_OUT_OF_BOUNDS");
    ok(&db, "make_date(1000000000, 1, 1)", false, LA, &["NULL"]);
}

// ---------------------------------------------------------------------------
// 4. to_timestamp with optional short zone names
// ---------------------------------------------------------------------------

#[test]
fn to_timestamp_optional_short_zone() {
    let db = embedded_db();
    let p = "'yyyy-MM-dd HH:mm:ss.SSSSSS[zzz]'";
    for ansi in [true, false] {
        for f in ["to_timestamp", "try_to_timestamp"] {
            ok(
                &db,
                &format!(
                    "{f}('2019-10-06 10:11:12.123456pst', {p}), {f}('2019-10-06 10:11:12.123456', {p}), \
                     {f}('2019-10-06 10:11:12.123456UTC', {p}), {f}('2019-10-06 10:11:12.123456cst', {p}), \
                     {f}('2019-01-06 10:11:12PST', 'yyyy-MM-dd HH:mm:sszzz')"
                ),
                ansi,
                LA,
                &["1570381872123456", "1570381872123456", "1570356672123456", "1570374672123456", "1546798272000000"],
            );
            // A shorter fraction is accepted (the fraction field is variable width).
            ok(&db, &format!("{f}('2019-10-06 10:11:12.12345pst', {p})"), ansi, LA, &["1570381872123450"]);
            // Zone text outside the verified set is refused at run time, also inside an
            // optional section: Spark reads `EST` as -04:00 on this October 2019 date (New York
            // rules, not `ZoneId.SHORT_IDS`), and also accepts `PDT`, `GMT` and `+01:00` here.
            for z in ["EST", "PDT", "GMT", "+01:00"] {
                fails(&db, &format!("{f}('2019-10-06 10:11:12.123456{z}', {p})"), ansi, LA, "[U-literal-zone]");
            }
            // More than one zone field is refused at plan time, including optional ones.
            for pat in ["yyyy-MM-dd HH:mm:ss XXX zzz", "yyyy-MM-dd HH:mm:ss[zzz][zzz]"] {
                fails(&db, &format!("{f}('2024-07-01 12:00:00 -07:00 PST', '{pat}')"), ansi, LA, "[U-datetime-pattern]");
            }
            // `long overflow` is not a parse error: TRY and legacy mode raise it too. Below
            // -9223372036854000000 the seconds product overflows although the sum would fit.
            for (text, pat) in [
                ("+300000-01-01UTC", "yyyy-MM-dd[zzz]"),
                ("-290308-12-21 19:59:05.224192UTC", "yyyy-MM-dd HH:mm:ss.SSSSSS[zzz]"),
                ("-290308-12-21 19:59:05.999999UTC", "yyyy-MM-dd HH:mm:ss.SSSSSS[zzz]"),
            ] {
                fails(&db, &format!("{f}('{text}', '{pat}')"), ansi, LA, "long overflow");
            }
            ok(
                &db,
                &format!("{f}('-290308-12-21 19:59:06.000000UTC', 'yyyy-MM-dd HH:mm:ss.SSSSSS[zzz]')"),
                ansi,
                LA,
                &["-9223372036854000000"],
            );
        }
        // Full zone names are refused at plan time.
        fails(&db, "to_timestamp('2019-10-06 Pacific Standard Time', 'yyyy-MM-dd zzzz')", ansi, LA, "[U-literal-zone]");
        // More than one zone field is refused before the full zone name.
        fails(&db, "to_timestamp('2024-07-01 PST -07:00', 'yyyy-MM-dd zzzz XXX')", ansi, LA, "[U-datetime-pattern]");
        // With an era, Java reads `y` as year-of-era (Spark: NULL for year 0) and keeps the
        // default year 1970 as year-of-era even for `BC` (Spark: 0 for `BC UTC`).
        for e in [
            "try_to_timestamp('0000-01-01 AD UTC', 'yyyy-MM-dd G zzz')",
            "to_timestamp('2024-01-01 AD', 'yyyy-MM-dd G')",
            "to_date('2024-01-01 AD', 'yyyy-MM-dd G')",
            "unix_timestamp('2024-01-01 AD', 'yyyy-MM-dd G')",
            "to_timestamp('BC UTC', 'G zzz')",
            "try_to_timestamp('BC', 'G')",
            "to_date('BC', 'G')",
            "unix_timestamp('BC', 'G')",
        ] {
            fails(&db, e, ansi, LA, "[U-datetime-pattern]");
        }
        // Java reads the seven-digit year and then zone text outside the verified set (Spark:
        // 2024-07-01 GMT).
        fails(&db, "try_to_timestamp('0002024-07-01 GMT', 'y-MM-dd zzz')", ansi, LA, "[U-literal-zone]");
        // The session zone's rules are needed past the horizon also without a zone field
        // (Spark: 4118151600000000).
        for f in ["to_timestamp", "try_to_timestamp", "unix_timestamp"] {
            fails(&db, &format!("{f}('2100-07-01 12:00:00', 'yyyy-MM-dd HH:mm:ss')"), ansi, LA, "[U-literal-zone]");
        }
        ok(&db, "to_timestamp('2100-07-01 12:00:00', 'yyyy-MM-dd HH:mm:ss')", ansi, "UTC", &["4118126400000000"]);
        // Standard time in every year with the same calendar: Java's yearly rules agree.
        ok(
            &db,
            "to_timestamp('2100-01-01', 'yyyy-MM-dd'), to_timestamp('9999', 'yyyy'), \
             to_timestamp('2100-01-01 PST', 'yyyy-MM-dd zzz')",
            ansi,
            LA,
            &["4102473600000000", "253370793600000000", "4102473600000000"],
        );
        // Near a transition the calendar decides.
        fails(&db, "to_timestamp('2100-03-10 12:00', 'yyyy-MM-dd HH:mm')", ansi, LA, "[U-literal-zone]");
        // The result is the local date, whatever the offset.
        ok(&db, "to_date('2100-07-01', 'yyyy-MM-dd')", ansi, LA, &["47663"]);
        // TIMESTAMP_NTZ has no seconds product to overflow: the smallest value parses.
        ok(
            &db,
            r#"from_json('{"t":"-290308-12-21 19:59:05.224192"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat','yyyy-MM-dd HH:mm:ss.SSSSSS')).t"#,
            ansi,
            LA,
            &["-9223372036854775808"],
        );
    }
    // Duplicate fractions are compared at nanosecond precision: digits 7-9 conflict here.
    let dup = "'2024-07-01 12:00:00.123456789 123456788UTC', 'yyyy-MM-dd HH:mm:ss.SSSSSSSSS SSSSSSSSS[zzz]'";
    fails(&db, &format!("to_timestamp({dup})"), true, LA, "could not be parsed at index 30");
    ok(&db, &format!("to_timestamp({dup})"), false, LA, &["NULL"]);
    ok(&db, &format!("try_to_timestamp({dup})"), true, LA, &["NULL"]);
    ok(
        &db,
        "to_timestamp('2024-07-01 12:00:00.123456789 123456789UTC', 'yyyy-MM-dd HH:mm:ss.SSSSSSSSS SSSSSSSSS[zzz]')",
        true,
        LA,
        &["1719835200123456"],
    );
    // Unparseable text: CANNOT_PARSE_TIMESTAMP in ANSI, NULL otherwise.
    let bad = format!("to_timestamp('2019-10-06 10:11:12.123456pst!', {p})");
    fails(&db, &bad, true, LA, "CANNOT_PARSE_TIMESTAMP");
    ok(&db, &bad, false, LA, &["NULL"]);
    ok(&db, &format!("try_to_timestamp('2019-10-06 10:11:12.123456pst!', {p})"), true, LA, &["NULL"]);
}

// ---------------------------------------------------------------------------
// 5. date_format with RFC 822 offsets
// ---------------------------------------------------------------------------

#[test]
fn date_format_rfc822_offset() {
    let db = embedded_db();
    for ansi in [true, false] {
        ok(
            &db,
            "date_format(TIMESTAMP '2023-01-18 09:13:14Z', 'yyyy-MM-dd HH:mm:ssZ'), \
             date_format(TIMESTAMP '2023-07-18 09:13:14Z', 'Z'), date_format(DATE '2023-07-18', 'yyyy-MM-dd Z'), \
             date_format(TIMESTAMP '2024-03-10 10:00:00Z', 'Z'), date_format(TIMESTAMP '2024-03-10 09:59:59Z', 'Z'), \
             date_format(TIMESTAMP_NTZ '2024-07-01 00:00:00', 'Z')",
            ansi,
            LA,
            &["2023-01-18 01:13:14-0800", "-0700", "2023-07-18 -0700", "-0700", "-0800", "-0700"],
        );
        // Local mean time before the 1883 adoption of standard time.
        ok(&db, "date_format(TIMESTAMP '1883-11-18 12:00:00Z', 'Z')", ansi, LA, &["-0752"]);
        ok(&db, "date_format(TIMESTAMP '2023-01-18 09:13:14Z', 'Z')", ansi, "UTC", &["+0000"]);
        ok(&db, "date_format(TIMESTAMP '2023-01-18 09:13:14Z', 'Z')", ansi, "+05:30", &["+0530"]);
        // An offset in (-60 s, 0) prints `+0000`, while the local time keeps the seconds.
        ok(
            &db,
            "date_format(TIMESTAMP '2024-01-01T00:00:00Z', 'Z'), date_format(TIMESTAMP '2024-01-01T00:00:00Z', 'HH:mm:ss')",
            ansi,
            "-00:00:30",
            &["+0000", "23:59:30"],
        );
        // Every input is converted with the zone rules, with or without `Z`: the IANA horizon
        // applies, a DATE starts at its first valid local time, and a DATE whose midnight does
        // not fit in microseconds overflows.
        fails(&db, "date_format(TIMESTAMP '2100-07-01 12:00:00Z', 'Z')", ansi, LA, "[U-literal-zone]");
        fails(&db, "date_format(TIMESTAMP '+10000-07-01T12:00:00Z', 'HH:mm')", ansi, LA, "[U-literal-zone]");
        let far = "SELECT date_format(t, 'HH:mm') FROM VALUES (TIMESTAMP '+10000-07-01T12:00:00Z') AS v(t)";
        let err = query(&db, far, ansi, LA).unwrap_err();
        assert!(err.contains("[U-literal-zone]"), "{err}");
        ok(&db, "date_format(TIMESTAMP '+10000-07-01T12:00:00Z', 'HH:mm')", ansi, "UTC", &["12:00"]);
        ok(&db, "date_format(DATE '2018-11-04', 'yyyy-MM-dd HH:mm')", ansi, "America/Sao_Paulo", &["2018-11-04 01:00"]);
        for tz in [LA, "UTC"] {
            fails(&db, "date_format(DATE '999999-03-18', 'yyyy-MM-dd')", ansi, tz, "long overflow");
        }
        // Other zone letters, and a repeated `Z`, stay refused.
        for pat in ["ZZ", "ZZZ", "ZZZZ", "ZZZZZ", "X", "O", "z", "VV"] {
            fails(&db, &format!("date_format(TIMESTAMP '2023-01-18 09:13:14Z', '{pat}')"), ansi, LA, "[U-literal-zone]");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Parse, add and literal edge cases
// ---------------------------------------------------------------------------

#[test]
fn settled_offsets_are_los_angeles_only() {
    let db = embedded_db();
    for ansi in [true, false] {
        // JDK 17 tzdb 2024a keeps DST in Asuncion, chrono-tz 2025b does not (Spark:
        // 4118097600000000, one hour off the chrono-tz value).
        for e in [
            "to_timestamp('2100-07-01', 'yyyy-MM-dd[zzz]')",
            "to_timestamp('2100-01-01', 'yyyy-MM-dd')",
            "unix_timestamp('2100-07-01', 'yyyy-MM-dd')",
            "to_date('2100-07-01', 'yyyy-MM-dd')",
        ] {
            fails(&db, e, ansi, "America/Asuncion", "[U-literal-zone]");
        }
    }
}

#[test]
fn to_date_follows_the_session_zone_instant() {
    let db = embedded_db();
    for ansi in [true, false] {
        // Apia skipped 2011-12-30: Spark's `Cast(GetTimestamp(..), DateType)` gives 2011-12-31.
        ok(
            &db,
            "to_date('2011-12-29', 'yyyy-MM-dd'), to_date('2011-12-30', 'yyyy-MM-dd'), \
             to_date('2011-12-31', 'yyyy-MM-dd')",
            ansi,
            "Pacific/Apia",
            &["15337", "15339", "15339"],
        );
        // Los Angeles past the horizon: no gap in any calendar-equivalent year.
        ok(&db, "to_date('2100-07-01', 'yyyy-MM-dd'), to_date('9999-12-31', 'yyyy-MM-dd')", ansi, LA, &["47663", "2932896"]);
        // A year Java reads with more than six digits is refused, not NULL (Spark: 2024-07-01).
        for e in [
            "try_to_timestamp('0002024-07-01', 'y-MM-dd')",
            "to_timestamp('0002024-07-01', 'y-MM-dd')",
            "to_date('0002024-07-01', 'y-MM-dd')",
            "unix_timestamp('0002024-07-01', 'y-MM-dd')",
        ] {
            fails(&db, e, ansi, "UTC", "[U-datetime-pattern]");
        }
    }
    // The runtime refusals keep legacy-mode `to_date` and `unix_timestamp` from being evaluated
    // ahead of a guarding branch.
    let guarded = "SELECT CASE WHEN a > 0 THEN to_date(s, 'yyyy-MM-dd') END, \
                   CASE WHEN a > 0 THEN unix_timestamp(s, 'yyyy-MM-dd') END \
                   FROM VALUES (0, '2100-07-01') AS v(a, s)";
    assert_eq!(query(&db, guarded, false, "America/Asuncion").unwrap(), [["NULL", "NULL"]]);
}

#[test]
fn timestampadd_keeps_offset_and_int_amounts() {
    let db = embedded_db();
    for ansi in [true, false] {
        // 2024-11-04 01:30 PST minus a day is 2024-11-03 01:30, inside the overlap: Spark keeps
        // PST (09:30Z).
        ok(
            &db,
            "timestampadd(DAY, -1, TIMESTAMP '2024-11-04 01:30:00'), \
             timestampadd(WEEK, -1, TIMESTAMP '2024-11-10 01:30:00'), \
             timestampadd(MONTH, -1, TIMESTAMP '2024-12-03 01:30:00')",
            ansi,
            LA,
            &["1730626200000000", "1730626200000000", "1730626200000000"],
        );
        // Calendar amounts are narrowed to `Int` first.
        for (q, unit) in [("50505469855532800L", "YEAR"), ("2147483648L", "DAY"), ("306783379L", "WEEK")] {
            fails(&db, &format!("timestampadd({unit}, {q}, TIMESTAMP '1970-01-01 00:00:00')"), ansi, "UTC", "DATETIME_OVERFLOW");
        }
        fails(&db, "timestampadd(DAY, 2147483647L, TIMESTAMP '-290000-01-01 00:00:00')", ansi, "UTC", "DATETIME_OVERFLOW");
        ok(&db, "timestampadd(DAY, 100000000L, TIMESTAMP '-200000-01-01 00:00:00')", ansi, "UTC", &["2266442380800000000"]);
    }
}

#[test]
fn unverified_zone_ids_in_strings() {
    let db = embedded_db();
    for ansi in [true, false] {
        for z in ["SystemV/PST8PDT", "America/Coyhaique"] {
            for e in [
                "CAST(s AS TIMESTAMP)",
                "CAST(s AS TIMESTAMP_NTZ)",
                "to_timestamp(replace(s, ' 00:00:00', ''), 'yyyy-MM-dd VV')",
            ] {
                let sql = format!("SELECT {e} FROM VALUES ('2024-01-01 00:00:00 {z}') AS v(s)");
                let err = query(&db, &sql, ansi, LA).unwrap_err();
                assert!(err.contains("[U-literal-zone]"), "{sql}: {err}");
            }
            fails(&db, &format!("to_timestamp('2024-01-01 {z}', 'yyyy-MM-dd VV')"), ansi, LA, "[U-literal-zone]");
        }
        // Case-insensitive, as JDK's zone ID tree reads it.
        fails(&db, "to_timestamp('2024-01-01 systemv/pst8pdt', 'yyyy-MM-dd VV')", ansi, LA, "[U-literal-zone]");
        ok(&db, "to_timestamp('2024-01-01 America/New_York', 'yyyy-MM-dd VV')", ansi, LA, &["1704085200000000"]);
    }
}

#[test]
fn typed_literals_take_one_plain_string() {
    let db = embedded_db();
    for (sql, tok) in [
        ("SELECT TIMESTAMP_LTZ /*x*/ '2024-' '01-01'", "'01-01'"),
        ("SELECT TIMESTAMP_LTZ '2024-' '01-01'", "'01-01'"),
        ("SELECT TIMESTAMP '2024-' '01-01'", "'01-01'"),
        ("SELECT DATE '2024-' -- c\n '01-01'", "'01-01'"),
        ("SELECT TIMESTAMP_NTZ '2024-' \"01-01\"", "\"01-01\""),
        ("SELECT X '01' '02'", "'02'"),
        ("SELECT TIME '01:02' ':03'", "':03'"),
        ("SELECT TIMESTAMPTZ '2024-' '01-01'", "'01-01'"),
    ] {
        let status = connect_error(sql, true, LA);
        let error = format!("'{tok}'");
        let hint = format!(": extra input '{tok}'");
        assert_spark_error(status, "PARSE_SYNTAX_ERROR", "42601", &[("error", &error), ("hint", &hint)]);
    }
    // Adjacent strings elsewhere still concatenate.
    ok(&db, "concat('a' 'b', 'c')", true, LA, &["abc"]);
    // Spark's special values are refused rather than reported invalid.
    for e in [
        "DATE 'epoch'",
        "DATE ' Today '",
        "DATE 'yesterday'",
        "DATE 'TOMORROW'",
        "DATE 'now'",
        "TIMESTAMP 'epoch'",
        "TIMESTAMP 'epoch+01:00'",
        "TIMESTAMP_NTZ 'now'",
        "TIMESTAMP_LTZ 'epoch'",
    ] {
        assert_refusal(connect_error(&format!("SELECT {e}"), true, LA), "U-literal", "plan");
    }
    let status = connect_error("SELECT DATE 'epochx'", true, LA);
    assert_spark_error(status, "INVALID_TYPED_LITERAL", "42604", &[("value", "'epochx'")]);
}

#[test]
fn asuncion_rules_diverge_from_2025() {
    let db = embedded_db();
    for ansi in [true, false] {
        // tzdb 2025a made Asuncion UTC-3 from 2025-03-23; JDK 17.0.12's tzdb 2024a keeps DST
        // (Spark: 2025-07-01 00:00 is 04:00Z).
        fails(&db, "make_timestamp(2025, 7, 1, 0, 0, 0, 'America/Asuncion')", ansi, "UTC", "[U-literal-zone]");
        fails(&db, "to_timestamp('2025-07-01', 'yyyy-MM-dd')", ansi, "America/Asuncion", "[U-literal-zone]");
        ok(&db, "make_timestamp(2024, 7, 1, 0, 0, 0, 'America/Asuncion')", ansi, "UTC", &["1719806400000000"]);
    }
}

#[test]
fn to_date_of_a_date_goes_through_the_instant() {
    let db = embedded_db();
    for ansi in [true, false] {
        // `GetTimestamp` ignores the pattern, even an invalid or NULL one, and applies
        // `daysToMicros` in the session zone.
        ok(&db, "to_date(DATE '2011-12-30', 'yyyy-MM-dd')", ansi, "Pacific/Apia", &["15339"]);
        ok(&db, "to_date(DATE '2024-01-01', NULL), to_date(DATE '2024-01-01', 'G yyyy zzz')", ansi, LA, &["19723", "19723"]);
        for tz in [LA, "UTC"] {
            fails(&db, "to_date(DATE '999999-03-18', 'yyyy-MM-dd')", ansi, tz, "long overflow");
        }
    }
}

#[test]
fn json_timestamp_zone_text_is_refused() {
    let db = embedded_db();
    for ansi in [true, false] {
        for e in [
            r#"from_json('{"t":"2024-01-01 SystemV/PST8PDT"}', 't timestamp', map('timestampFormat', 'yyyy-MM-dd VV'))"#,
            r#"from_json('{"t":"2024-01-01T00:00:00 SystemV/PST8PDT"}', 't timestamp')"#,
            r#"from_json('{"t":"2024-01-01T00:00:00 America/Coyhaique"}', 't timestamp')"#,
        ] {
            fails(&db, &format!("{e}.t"), ansi, "UTC", "[U-literal-zone]");
        }
        ok(&db, r#"from_json('{"t":"2024-01-01T00:00:00 America/New_York"}', 't timestamp').t"#, ansi, "UTC", &["1704085200000000"]);
    }
}

#[test]
fn special_values_in_string_casts_are_refused() {
    for ansi in [true, false] {
        // Spark's `SpecialDatetimeValues` folds these to 1970-01-01 and the current time.
        for e in [
            "CAST('epoch' AS DATE)",
            "TRY_CAST('epoch' AS DATE)",
            "CAST(' Today ' AS TIMESTAMP)",
            "CAST('now' AS TIMESTAMP_NTZ)",
            "to_date('epoch')",
            "to_timestamp('tomorrow')",
            "DATE '1970-01-01' = 'epoch'",
        ] {
            assert_refusal(connect_error(&format!("SELECT {e}"), ansi, LA), "U-literal", "plan");
        }
    }
    let db = embedded_db();
    ok(&db, "CAST('2024-01-01' AS DATE)", false, LA, &["19723"]);
}

#[test]
fn guarded_string_to_ntz_is_not_evaluated_early() {
    let db = embedded_db();
    let sql = "SELECT CASE WHEN a > 0 THEN CAST(s AS TIMESTAMP_NTZ) END, \
               CASE WHEN a > 0 THEN TRY_CAST(s AS TIMESTAMP_NTZ) END \
               FROM VALUES (0, '2024-01-01 00:00:00 SystemV/PST8PDT') AS v(a, s)";
    assert_eq!(query(&db, sql, false, LA).unwrap(), [["NULL", "NULL"]]);
}

#[test]
fn extended_year_local_fields_use_checked_rules() {
    let db = embedded_db();
    let sql = "SELECT hour(t), CAST(t AS DATE) FROM VALUES (TIMESTAMP '+10000-01-01T00:00:00Z') AS v(t)";
    for ansi in [true, false] {
        for e in ["hour(t)", "CAST(t AS DATE)"] {
            let sql = format!("SELECT {e} FROM VALUES (TIMESTAMP '+10000-01-01T00:00:00Z') AS v(t)");
            let err = query(&db, &sql, ansi, LA).unwrap_err();
            assert!(err.contains("[U-literal-zone]"), "{sql}: {err}");
        }
        // Spark: 9999-12-31 16:00 at -08:00.
        assert_eq!(query(&db, sql, ansi, "-08:00").unwrap(), [["16", "2932896"]]);
        assert_eq!(query(&db, sql, ansi, "UTC").unwrap(), [["0", "2932897"]]);
        // The last chrono year cannot be converted to UTC (Spark: 8210266891200000000).
        fails(&db, "to_date('+262142-12-31 20:00:00', 'yyyy-MM-dd HH:mm:ss')", ansi, LA, "[U-literal-zone]");
    }
}

#[test]
fn unverified_session_zones_are_refused() {
    let db = embedded_db();
    // JDK 17.0.12 rejects America/Coyhaique and resolves SystemV/PST8PDT.
    for tz in ["America/Coyhaique", "SystemV/PST8PDT"] {
        fails(&db, "1", true, tz, "[U-literal-zone]");
    }
}

#[test]
fn unix_timestamp_era_refusal_comes_first() {
    let db = embedded_db();
    fails(&db, "unix_timestamp('AD 2024 PST', 'G yyyy zzz')", true, "UTC", "[U-datetime-pattern]");
}

// ---------------------------------------------------------------------------
// 7. restore() validation
// ---------------------------------------------------------------------------

#[test]
fn make_timestamp_restore_is_strict() {
    let reg = spark_udf_registry();
    let i = GooseType::Int32;
    let six = vec![i.clone(), i.clone(), i.clone(), i.clone(), i.clone(), GooseType::Decimal(16, 6)];
    let mut seven = six.clone();
    seven.push(GooseType::Utf8);
    for ansi in [true, false] {
        for args in [six.clone(), seven.clone()] {
            let base = ExternalScalarRef {
                id: FunctionId::new(SPARK_NAMESPACE, "make_timestamp", KERNEL_VERSION),
                payload: MakeTimestampPayload { ansi, tz: LA.into() }.encode().unwrap(),
                argument_types: args.clone(),
                return_type: GooseType::TimestampMicros,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: !ansi,
                null_handling: NullHandling::Strict,
            };
            assert!(reg.restore(&base, "test").is_ok(), "ansi={ansi} args={args:?}");
            let rejects = |label: &str, m: ExternalScalarRef| {
                assert!(reg.restore(&m, "test").is_err(), "ansi={ansi}: {label} must be rejected");
            };
            let mut wrong_sec = args.clone();
            wrong_sec[5] = GooseType::Decimal(18, 6);
            rejects("seconds type", ExternalScalarRef { argument_types: wrong_sec, ..base.clone() });
            let mut wrong_zone = six.clone();
            wrong_zone.push(GooseType::Int32);
            rejects("zone type", ExternalScalarRef { argument_types: wrong_zone, ..base.clone() });
            rejects("arity", ExternalScalarRef { argument_types: args[..5].to_vec(), ..base.clone() });
            rejects("infallible", ExternalScalarRef { fallibility: Fallibility::Infallible, ..base.clone() });
            rejects("nullable", ExternalScalarRef { nullable: ansi, ..base.clone() });
            rejects("return type", ExternalScalarRef { return_type: GooseType::Date32, ..base.clone() });
            rejects("unknown zone", ExternalScalarRef {
                payload: br#"{"ansi":true,"tz":"Invalid/Zone"}"#.to_vec(),
                ..base.clone()
            });
            rejects("unknown field", ExternalScalarRef {
                payload: br#"{"ansi":true,"tz":"UTC","try":true}"#.to_vec(),
                ..base.clone()
            });
            rejects("missing field", ExternalScalarRef { payload: br#"{"tz":"UTC"}"#.to_vec(), ..base.clone() });
        }
    }

    // date_format: only a single `Z` passes restore, and fallibility follows the input and zone.
    let date_format = |pattern: &str, tz: &str, arg: GooseType, fallibility: Fallibility| ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, "date_format", KERNEL_VERSION),
        payload: DateFormatPayload { pattern: pattern.into(), tz: tz.into(), ntz: false, err: None }.encode().unwrap(),
        argument_types: vec![arg],
        return_type: GooseType::Utf8,
        volatility: Volatility::Immutable,
        fallibility,
        nullable: false,
        null_handling: NullHandling::Strict,
    };
    for (pattern, tz, arg, fallibility) in [
        ("Z", LA, GooseType::TimestampMicros, Fallibility::Fallible),
        ("HH:mm", LA, GooseType::TimestampMicros, Fallibility::Fallible),
        ("HH:mm", "UTC", GooseType::Date32, Fallibility::Fallible),
        ("HH:mm Z", "+05:30", GooseType::TimestampMicros, Fallibility::Infallible),
    ] {
        assert!(reg.restore(&date_format(pattern, tz, arg, fallibility), "test").is_ok(), "{pattern} {tz}");
    }
    for pattern in ["ZZ", "ZZZ"] {
        let m = date_format(pattern, "UTC", GooseType::TimestampMicros, Fallibility::Infallible);
        assert!(reg.restore(&m, "test").is_err(), "{pattern} must be rejected");
    }

    for args in [
        vec![GooseType::Date32, GooseType::Int64],
        vec![GooseType::Date32, GooseType::Int64, GooseType::Utf8],
    ] {
        let base = ExternalScalarRef {
            id: FunctionId::new(SPARK_NAMESPACE, "make_timestamp_date_time", KERNEL_VERSION),
            payload: MakeTimestampDateTimePayload { tz: LA.into() }.encode().unwrap(),
            argument_types: args.clone(),
            return_type: GooseType::TimestampMicros,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        assert!(reg.restore(&base, "test").is_ok(), "args={args:?}");
        let rejects = |label: &str, m: ExternalScalarRef| {
            assert!(reg.restore(&m, "test").is_err(), "{label} must be rejected");
        };
        let mut wrong = args.clone();
        wrong[1] = GooseType::Int32;
        rejects("time type", ExternalScalarRef { argument_types: wrong, ..base.clone() });
        rejects("zone type", ExternalScalarRef {
            argument_types: vec![GooseType::Date32, GooseType::Int64, GooseType::Int32],
            ..base.clone()
        });
        rejects("infallible", ExternalScalarRef { fallibility: Fallibility::Infallible, ..base.clone() });
        rejects("unknown field", ExternalScalarRef { payload: br#"{"tz":"UTC","ansi":true}"#.to_vec(), ..base.clone() });
        rejects("unknown zone", ExternalScalarRef { payload: br#"{"tz":"Invalid/Zone"}"#.to_vec(), ..base.clone() });
    }

    // parse_dt_pattern refuses the patterns the binder refuses.
    let parse = |pattern: &str| ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, "parse_dt_pattern", KERNEL_VERSION),
        payload: ParseDtPatternPayload {
            pattern: pattern.into(),
            ansi: false,
            is_try: true,
            tz: LA.into(),
            return_kind: ParseDtReturnKind::Timestamp,
            suggestion_func: "`try_to_timestamp`".into(),
        }
        .encode()
        .unwrap(),
        argument_types: vec![GooseType::Utf8],
        return_type: GooseType::TimestampMicros,
        volatility: Volatility::Immutable,
        fallibility: Fallibility::Fallible,
        nullable: true,
        null_handling: NullHandling::Strict,
    };
    assert!(reg.restore(&parse("yyyy-MM-dd zzz"), "test").is_ok());
    for pattern in ["yyyy-MM-dd G zzz", "yyyy-MM-dd[ G]", "G zzz", "G", "yyyy-MM-dd zzzz XXX", "yyyy-MM-dd zzzz"] {
        assert!(reg.restore(&parse(pattern), "test").is_err(), "{pattern} must be rejected");
    }
    // The DATE kind converts back in the session zone only.
    let date = |pattern: &str| {
        let mut m = parse(pattern);
        m.payload = ParseDtPatternPayload {
            pattern: pattern.into(),
            ansi: false,
            is_try: false,
            tz: LA.into(),
            return_kind: ParseDtReturnKind::Date,
            suggestion_func: "`try_to_date`".into(),
        }
        .encode()
        .unwrap();
        m.return_type = GooseType::Date32;
        m
    };
    assert!(reg.restore(&date("yyyy-MM-dd"), "test").is_ok());
    assert!(reg.restore(&date("yyyy-MM-dd XXX"), "test").is_err());
}

// ---------------------------------------------------------------------------
// 8. JDK 17 zone alignment, fallible IS NULL, foldable special values, nullability
// ---------------------------------------------------------------------------

#[test]
fn zone_years_diverging_from_jdk17_are_refused() {
    let db = embedded_db();
    for ansi in [true, false] {
        // JDK 17.0.12 (tzdb 2024a) keeps Choibalsan at +09:00 in 2007 (Spark: 1183215600000000);
        // tzdb 2024b made it a link to Ulaanbaatar (+08:00) through 2008.
        fails(&db, "make_timestamp(2007, 7, 1, 0, 0, 0, 'Asia/Choibalsan')", ansi, "UTC", "[U-literal-zone]");
        ok(&db, "make_timestamp(2009, 7, 1, 0, 0, 0, 'Asia/Choibalsan')", ansi, "UTC", &["1246377600000000"]);
        // UTC -> local in the session zone, on a column so the runtime conversion is what
        // refuses (Spark: hour 1, 2007-07-01).
        for e in ["hour(t)", "CAST(t AS DATE)"] {
            let sql = format!("SELECT {e} FROM VALUES (TIMESTAMP '2007-06-30 16:00:00Z') v(t)");
            assert_refusal(connect_error(&sql, ansi, "Asia/Choibalsan"), "U-literal-zone", "runtime");
        }
        fails(&db, "to_timestamp('2007-07-01', 'yyyy-MM-dd')", ansi, "Asia/Choibalsan", "[U-literal-zone]");
        // A differing initial offset covers every earlier year; later years are aligned.
        fails(&db, "make_timestamp(1800, 1, 1, 0, 0, 0, 'CET')", ansi, "UTC", "[U-literal-zone]");
        ok(&db, "make_timestamp(1990, 7, 1, 0, 0, 0, 'CET')", ansi, "UTC", &["646783200000000"]);
        // Los Angeles, the golden session zone, has no divergent year.
        ok(
            &db,
            "make_timestamp(1850, 1, 1, 0, 0, 0, 'America/Los_Angeles'), \
             make_timestamp(1883, 11, 18, 12, 0, 0, 'America/Los_Angeles'), \
             make_timestamp(2098, 7, 1, 0, 0, 0, 'America/Los_Angeles')",
            ansi,
            "UTC",
            &["-3786797222000000", "-2717640422000000", "4055036400000000"],
        );
    }
}

#[test]
fn current_time_in_a_divergent_zone_is_refused() {
    // Connect reads the real clock, which is past 2025, where Asuncion's JDK 17 rules keep DST.
    assert!(std::time::SystemTime::now() > std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_767_225_600));
    for e in ["current_date()", "localtimestamp()", "curdate()"] {
        for ansi in [true, false] {
            assert_refusal(connect_error(&format!("SELECT {e}"), ansi, "America/Asuncion"), "U-literal-zone", "plan");
            for tz in [LA, "+05:30"] {
                let conf = settings(ansi, tz);
                let conf: Vec<(&str, &str)> = conf.iter().map(|(k, v)| (*k, v.as_str())).collect();
                assert!(crate::read::tests::run(&format!("SELECT {e}"), &conf).is_ok(), "{e} tz={tz}");
            }
        }
    }
    // The compile-only harness pins the clock at 2023-11-14, before the divergence.
    let db = embedded_db();
    ok(&db, "current_date()", true, "America/Asuncion", &["19675"]);
}

#[test]
fn json_time_zone_option_is_verified_against_jdk17() {
    let db = embedded_db();
    let from = |tz: &str, v: &str| format!(r#"from_json('{{"t":"{v}"}}', 't TIMESTAMP', map('timeZone', '{tz}')).t"#);
    let to = |tz: &str, v: &str| format!("to_json(named_struct('t', TIMESTAMP '{v}'), map('timeZone', '{tz}'))");
    for ansi in [true, false] {
        for tz in ["America/Coyhaique", "SystemV/PST8PDT"] {
            // Raised where Spark builds its `JSONOptions`: on the first non-NULL row, so an
            // all-NULL input is NULL (Spark: NULL for both IDs).
            for e in [from(tz, "2024-01-01T00:00:00"), to(tz, "2024-01-01 00:00:00Z")] {
                assert_refusal(connect_error(&format!("SELECT {e}"), ansi, "UTC"), "U-literal-zone", "runtime");
            }
            for (f, input) in [("from_json(s, 't TIMESTAMP'", "CAST(NULL AS STRING)"), ("to_json(s", "CAST(NULL AS STRUCT<t: TIMESTAMP>)")] {
                let sql = format!("SELECT {f}, map('timeZone', '{tz}')) FROM VALUES ({input}) t(s)");
                assert_eq!(query(&db, &sql, ansi, "UTC").unwrap(), [["NULL"]], "{sql}");
            }
        }
        fails(&db, &from("ROC", "2024-01-01T00:00:00"), ansi, "UTC", "INVALID_TIMEZONE");
        fails(&db, &to("ROC", "2024-01-01 00:00:00Z"), ansi, "UTC", "INVALID_TIMEZONE");
        // Spark: 2025-06-30T20:00:00.000-04:00 and 2007-07-01T09:00:00.000+09:00.
        fails(&db, &to("America/Asuncion", "2025-07-01 00:00:00Z"), ansi, "UTC", "[U-json-value]");
        fails(&db, &to("Asia/Choibalsan", "2007-07-01 00:00:00Z"), ansi, "UTC", "[U-json-value]");
        fails(&db, &from("America/Asuncion", "2025-07-01T00:00:00"), ansi, "UTC", "[U-json-value]");
        fails(&db, &from("Asia/Choibalsan", "2007-07-01T00:00:00"), ansi, "UTC", "[U-json-value]");
        ok(&db, &from("Asia/Choibalsan", "2009-07-01T00:00:00"), ansi, "UTC", &["1246377600000000"]);
        ok(&db, &to("America/Asuncion", "2024-01-01 00:00:00Z"), ansi, "UTC", &[r#"{"t":"2023-12-31T21:00:00.000-03:00"}"#]);
    }
}

#[test]
fn is_null_folds_a_non_nullable_operand_unevaluated() {
    // Spark's `NullPropagation` folds `IsNull(e)` of a non-nullable `e` without evaluating it.
    let db = embedded_db();
    for ansi in [true, false] {
        // Spark: false / true in both modes (ANSI `+` is non-nullable, so no overflow is raised).
        let sql = "SELECT (id + 9223372036854775807) IS NULL, (id + 9223372036854775807) IS NOT NULL FROM range(1, 2)";
        assert_eq!(query(&db, sql, ansi, "UTC").unwrap(), [["false", "true"]], "ansi={ansi}");
        ok(&db, "to_date(DATE '2020-03-18', 'yyyy-MM-dd') IS NULL", ansi, "UTC", &["false"]);
    }
    // `to_date(DATE, fmt)` is non-nullable only in ANSI mode: Spark folds the literal form to
    // false / true there, and raises `long overflow` with ANSI off.
    ok(&db, "to_date(DATE '999999-03-18', 'yyyy-MM-dd') IS NULL", true, "UTC", &["false"]);
    ok(&db, "to_date(DATE '999999-03-18', 'yyyy-MM-dd') IS NOT NULL", true, "UTC", &["true"]);
    for e in ["IS NULL", "IS NOT NULL"] {
        fails(&db, &format!("to_date(DATE '999999-03-18', 'yyyy-MM-dd') {e}"), false, "UTC", "long overflow");
        let sql = format!("SELECT to_date(d, 'yyyy-MM-dd') {e} FROM VALUES (DATE '999999-03-18') t(d)");
        let err = query(&db, &sql, false, "UTC").unwrap_err();
        assert!(err.contains("long overflow"), "{sql}: {err}");
    }
    // Spark also raises `long overflow` for the ANSI column form, because `ConvertToLocalRelation`
    // evaluates the projection over `VALUES` before `NullPropagation` runs (the documented
    // `ConvertToLocalRelation` divergence); Goose applies the ordinary rule.
    let sql = "SELECT to_date(d, 'yyyy-MM-dd') IS NULL FROM VALUES (DATE '999999-03-18') t(d)";
    assert_eq!(query(&db, sql, true, "UTC").unwrap(), [["false"]]);
}

#[test]
fn to_date_of_a_date_nullability_follows_the_mode() {
    // `ToTimestamp.nullable`: children's nullability in ANSI mode, always nullable otherwise.
    for (ansi, nullable) in [(true, false), (false, true)] {
        let conf = settings(ansi, "UTC");
        let conf: Vec<(&str, &str)> = conf.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let sql = "SELECT to_date(d, 'yyyy-MM-dd') FROM VALUES (DATE '2020-03-18') t(d)";
        let b = crate::read::tests::run(sql, &conf).unwrap();
        assert_eq!(b[0].schema().field(0).is_nullable(), nullable, "ansi={ansi}");
    }
}

#[test]
fn foldable_string_casts_to_datetime_are_refused() {
    let db = embedded_db();
    for ansi in [true, false] {
        // Spark: 1970-01-01, a non-NULL timestamp and 1970-01-01T00:00.
        for e in [
            "TRY_CAST(concat('ep', 'och') AS DATE)",
            "CAST(concat('to', 'day') AS TIMESTAMP)",
            "TRY_CAST(upper('epoch') AS TIMESTAMP_NTZ)",
            "CAST(lower('NOW') AS TIMESTAMP)",
            "CAST(substring('xepoch', 2) AS DATE)",
            "CAST(coalesce(NULL, 'epoch') AS DATE)",
            "CAST(CASE WHEN true THEN 'epoch' END AS DATE)",
            "to_date(concat('ep', 'och'))",
            // Functions outside any foldability list still count (Spark: 1970-01-01).
            "TRY_CAST(IF(unix_timestamp('1970-01-01 00:00:00') = 0L, 'epoch', 'x') AS DATE)",
            "CAST(IF(current_date() > DATE '2000-01-01', 'epoch', 'x') AS DATE)",
            // A VOID operand of AND becomes a NULL literal in Spark's analyzer (1970-01-01).
            "TRY_CAST(IF(NULL AND raise_error('boom'), 'x', 'epoch') AS DATE)",
            // Nested raise_error fails closed even where Spark keeps it (Spark: NULL).
            "TRY_CAST(coalesce('epoch', raise_error('x')) AS DATE)",
        ] {
            assert_refusal(connect_error(&format!("SELECT {e}"), ansi, "UTC"), "U-literal", "plan");
        }
        for sql in [
            // Spark: 1970-01-01.
            "SELECT TRY_CAST(IF(NULL AND c, 'x', 'epoch') AS DATE) FROM VALUES (NULL) AS t(c)",
            // Any VOID operand folds to NULL whatever it reads (Spark: 1970-01-01).
            "SELECT TRY_CAST(IF(NULL AND raise_error(c), 'x', 'epoch') AS DATE) FROM VALUES ('boom') AS t(c)",
            "SELECT TRY_CAST(IF(NULL AND IF(c > 0, NULL, NULL), 'x', 'epoch') AS DATE) FROM VALUES (1) AS t(c)",
            "SELECT TRY_CAST(IF(NULL AND a[0], 'x', 'epoch') AS DATE) FROM VALUES (array(NULL)) AS t(a)",
            // A VOID column fails closed even where Spark keeps it (Spark: NULL).
            "SELECT TRY_CAST(IF(c, 'x', 'epoch') AS DATE) FROM VALUES (NULL) AS t(c)",
        ] {
            assert_refusal(connect_error(sql, ansi, "UTC"), "U-literal", "plan");
        }
        // A typed NULL column stays a column (Spark: NULL).
        let sql = "SELECT TRY_CAST(IF(NULL AND c, 'x', 'epoch') AS DATE) FROM VALUES (CAST(NULL AS BOOLEAN)) AS t(c)";
        assert_eq!(query(&db, sql, ansi, "UTC").unwrap(), [["NULL"]]);
        // A top-level raise_error is evaluated (Spark: USER_RAISED_EXCEPTION).
        for sql in [
            "SELECT date_format(raise_error('boom'), 'HH:mm:ss')",
            "SELECT CAST(CAST(raise_error('boom') AS STRING) AS DATE)",
        ] {
            let err = connect_error(sql, ansi, "UTC");
            assert!(err.message().contains("USER_RAISED_EXCEPTION"), "{sql}: {err:?}");
        }
        // A column is not foldable, so Spark casts the word itself (NULL).
        let sql = "SELECT TRY_CAST(c AS DATE), TRY_CAST(concat(c, '') AS TIMESTAMP) FROM VALUES ('epoch') t(c)";
        assert_eq!(query(&db, sql, ansi, "UTC").unwrap(), [["NULL", "NULL"]]);
        // `SpecialDatetimeValues` runs before the optimizer collapses the subquery, so a column
        // that only becomes constant there is cast normally (Spark: 2024-01-01, NULL, NULL).
        let sql = "SELECT CAST(concat(c, '-01-01') AS DATE) FROM (SELECT '2024' AS c) t";
        assert_eq!(query(&db, sql, ansi, "UTC").unwrap(), [["19723"]]);
        for sql in [
            "SELECT TRY_CAST(concat(c, 'och') AS DATE) FROM (SELECT 'ep' AS c) t",
            "SELECT TRY_CAST(c AS DATE) FROM (SELECT 'epoch' AS c) t",
        ] {
            assert_eq!(query(&db, sql, ansi, "UTC").unwrap(), [["NULL"]], "{sql}");
        }
        // A nondeterministic expression is never foldable (Spark: NULL).
        ok(&db, "TRY_CAST(IF(rand() >= 0, 'epoch', 'x') AS DATE)", ansi, "UTC", &["NULL"]);
        ok(&db, "CAST('2024-01-01' AS DATE)", ansi, "UTC", &["19723"]);
    }
}

#[test]
fn try_cast_timestamp_to_date_is_nullable_in_every_zone() {
    // Cast.scala:773-782: TIMESTAMP -> DATE is no upcast.
    for tz in ["UTC", LA, "+05:30"] {
        let conf = settings(true, tz);
        let conf: Vec<(&str, &str)> = conf.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let sql = "SELECT TRY_CAST(t AS DATE), CAST(t AS DATE) FROM VALUES (TIMESTAMP '2020-01-01 00:00:00') t(t)";
        let b = crate::read::tests::run(sql, &conf).unwrap();
        let schema = b[0].schema();
        assert!(schema.field(0).is_nullable(), "tz={tz}");
        assert!(!schema.field(1).is_nullable(), "tz={tz}");
    }
}

/// `cast_str_to_timestamp` over one string row with the given payload clock.
fn cast_str_ts_kernel(now_days: i32, now_micros: Option<i64>, s: &str) -> Result<i64, String> {
    use goose_function::{DriverContext, EvalContext, ScalarBatch};
    use goose_vector::{FlatVector, QueryDeadline, StringViewBuilder, Vector};
    let payload = crate::spark_kernels::CastStrTsPayload {
        ansi: true,
        tz: "America/Asuncion".into(),
        ntz: false,
        now_days,
        now_micros,
    };
    let m = ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, "cast_str_to_timestamp", KERNEL_VERSION),
        payload: payload.encode().unwrap(),
        argument_types: vec![GooseType::Utf8],
        return_type: GooseType::TimestampMicros,
        volatility: Volatility::Immutable,
        fallibility: Fallibility::Fallible,
        nullable: true,
        null_handling: NullHandling::Strict,
    };
    let bound = spark_udf_registry().restore(&m, "test").map_err(|e| format!("{e:?}"))?;
    let mut input = StringViewBuilder::with_capacity(1);
    input.append_str(s);
    let args = [Vector::Flat(input.finish())];
    let never_cancel = || false;
    let ctx = EvalContext::new(&never_cancel, QueryDeadline::after_ms(None));
    let mut state = bound.create_state(&DriverContext::new(0)).map_err(|e| format!("{e:?}"))?;
    match state.invoke(&ScalarBatch::new(&args, 1), &ctx).map_err(|e| format!("{e:?}"))? {
        Vector::Flat(FlatVector::TimestampMicros { values, .. }) => Ok(values[0]),
        other => panic!("unexpected cast_str_to_timestamp output {other:?}"),
    }
}

#[test]
fn legacy_cast_str_ts_payload_checks_the_session_midnight() {
    // A payload without `now_micros` derives it from the session-local midnight of `now_days`
    // (2025-07-01), whose Asuncion offset JDK 17 (-04:00) and chrono-tz (-03:00) disagree on:
    // a time-only string is refused rather than dated 2025-06-30.
    let err = cast_str_ts_kernel(20270, None, "00:00:00-04:00").unwrap_err();
    assert!(err.contains("U-literal-zone"), "{err}");
    // A string with a date and an explicit offset needs no clock.
    assert_eq!(cast_str_ts_kernel(20270, None, "2024-01-01 00:00:00-03:00"), Ok(1_704_078_000_000_000));
    // An aligned year keeps the legacy behavior: 2024-01-01T00:00-03:00 is 03:00Z, dated
    // 2024-01-01 in -04:00 too.
    assert_eq!(cast_str_ts_kernel(19723, None, "12:00:00-03:00"), Ok(1_704_121_200_000_000));
    // The current payload carries the instant itself.
    assert_eq!(
        cast_str_ts_kernel(20270, Some(1_751_342_400_000_000), "00:00:00-04:00"),
        Ok(1_751_342_400_000_000)
    );
}

#[test]
fn cast_ts_tz_convert_restore_is_strict() {
    let reg = spark_udf_registry();
    let make = |to_ntz: bool, try_mode: bool, wall_clock: bool| ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, "cast_ts_tz_convert", KERNEL_VERSION),
        payload: CastTsTzPayload { tz: LA.into(), to_ntz, try_mode, wall_clock }.encode().unwrap(),
        argument_types: vec![GooseType::TimestampMicros],
        return_type: GooseType::TimestampMicros,
        volatility: Volatility::Immutable,
        fallibility: Fallibility::Fallible,
        nullable: try_mode,
        null_handling: NullHandling::Strict,
    };
    for (to_ntz, try_mode) in [(true, false), (false, false), (true, true), (false, true)] {
        assert!(reg.restore(&make(to_ntz, try_mode, false), "test").is_ok(), "to_ntz={to_ntz} try={try_mode}");
    }
    let base = make(true, false, true);
    assert!(reg.restore(&base, "test").is_ok());
    for (to_ntz, try_mode) in [(false, false), (true, true), (false, true)] {
        assert!(reg.restore(&make(to_ntz, try_mode, true), "test").is_err(), "wall_clock to_ntz={to_ntz} try={try_mode}");
    }
    for args in [vec![], vec![GooseType::Int64], vec![GooseType::TimestampMicros; 2], vec![GooseType::Date32]] {
        let m = ExternalScalarRef { argument_types: args.clone(), ..base.clone() };
        assert!(reg.restore(&m, "test").is_err(), "args={args:?}");
    }
}
