//! Nanosecond timestamp types `TIMESTAMP_NTZ(p)` / `TIMESTAMP_LTZ(p)` (`p` in 7..=9): type
//! parsing, the `spark.sql.timestampNanosTypes.enabled` flag, typed literals, the
//! `spark.ts_nanos_cast@1` kernel and the fail-closed boundaries around the DECIMAL(22, 0)
//! carrier.
//!
//! Expected values were produced by stock Apache Spark 4.3.0 (PySpark, classic local[1]) in
//! the listed session zone. A nanosecond result column is not representable for PySpark 4.3.0
//! clients (`CANNOT_PARSE_DATATYPE`), so values are observed through STRING, DATE, TIME and
//! microsecond TIMESTAMP casts.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Int64Type, Time64NanosecondType, TimestampMicrosecondType};
use arrow_schema::{DataType as ArrowType, TimeUnit};
use goose_dataframe::Database;
use goose_function::FunctionId;
use goose_ir::{ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use tonic::{Code, Status};

use super::interval_arith_tests::{compile_sql_with_views, embedded_db, run_embedded};
use crate::spark_kernels::{
    KERNEL_VERSION, NANOS_CARRIER_PRECISION, SPARK_NAMESPACE, TsNanosCastPayload, TsNanosEnd, spark_udf_registry,
};

const LA: &str = "America/Los_Angeles";
const FLAG: &str = "spark.sql.timestampNanosTypes.enabled";

fn conf(ansi: bool, tz: &str, nanos: bool) -> HashMap<String, String> {
    let mut c = crate::default_conf();
    c.insert("spark.sql.ansi.enabled".into(), ansi.to_string());
    c.insert("spark.sql.session.timeZone".into(), tz.into());
    c.insert("spark.sql.timeType.enabled".into(), "true".into());
    c.insert(FLAG.into(), nanos.to_string());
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
        ArrowType::Time64(TimeUnit::Nanosecond) => col.as_primitive::<Time64NanosecondType>().value(row).to_string(),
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

/// First row of `SELECT <exprs>` with the nanosecond types enabled, or the error message.
fn eval(db: &Arc<Database>, exprs: &str, ansi: bool, tz: &str) -> Result<Vec<String>, String> {
    let sql = format!("SELECT {exprs}");
    let compiled = compile_sql_with_views(&sql, &HashMap::new(), conf(ansi, tz, true)).map_err(|e| e.to_string())?;
    Ok(all_rows(&run_embedded(db, &compiled)?).remove(0))
}

#[track_caller]
fn ok(db: &Arc<Database>, exprs: &str, ansi: bool, tz: &str, want: &[&str]) {
    let got = eval(db, exprs, ansi, tz).unwrap_or_else(|e| panic!("ansi={ansi} tz={tz} {exprs}: {e}"));
    assert_eq!(got, want, "ansi={ansi} tz={tz} {exprs}");
}

/// The Connect gRPC status of a failing `sql`, as the client receives it.
fn connect_error(sql: &str, ansi: bool, nanos: bool) -> Status {
    let conf = [
        ("spark.sql.ansi.enabled", ansi.to_string()),
        ("spark.sql.session.timeZone", LA.to_string()),
        ("spark.sql.timeType.enabled", "true".to_string()),
        (FLAG, nanos.to_string()),
    ];
    let conf: Vec<(&str, &str)> = conf.iter().map(|(k, v)| (*k, v.as_str())).collect();
    match crate::read::tests::run(sql, &conf) {
        Ok(_) => panic!("ansi={ansi} nanos={nanos} {sql}: expected an error"),
        Err(status) if status.details().is_empty() => crate::read::numbered(status),
        Err(status) => status,
    }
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

#[track_caller]
fn assert_refusal(status: Status, id: &str) {
    assert_eq!(status.code(), Code::Unimplemented, "{status:?}");
    let message = status.message().to_string();
    assert_eq!(crate::errors::decode_error_metadata(status).get("rejectionId").map(String::as_str), Some(id), "{message}");
}

#[test]
fn string_and_timestamp_casts_match_spark() {
    let db = embedded_db();
    for ansi in [true, false] {
        for (exprs, want) in [
            ("CAST(CAST('2020-01-01 00:00:00.123456789' AS TIMESTAMP_NTZ(9)) AS STRING)", "2020-01-01 00:00:00.123456789"),
            // Narrowing floors toward negative infinity.
            (
                "CAST(CAST(CAST('1969-12-31 23:59:59.999999999' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP_NTZ(7)) AS STRING)",
                "1969-12-31 23:59:59.9999999",
            ),
            ("CAST(CAST('2020-07-01 12:00:00.123456789' AS TIMESTAMP_LTZ(9)) AS STRING)", "2020-07-01 12:00:00.123456789"),
            (
                "CAST(CAST(CAST('2020-07-01 12:00:00.123456789' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP_LTZ(8)) AS STRING)",
                "2020-07-01 12:00:00.12345678",
            ),
            ("CAST(CAST('+10000-01-01 00:00:00.5' AS TIMESTAMP_NTZ(9)) AS STRING)", "+10000-01-01 00:00:00.5"),
            ("CAST(CAST('-0001-01-01 00:00:00.000000001' AS TIMESTAMP_NTZ(9)) AS STRING)", "-0001-01-01 00:00:00.000000001"),
            ("CAST(CAST(DATE '2020-01-01' AS TIMESTAMP_LTZ(9)) AS STRING)", "2020-01-01 00:00:00"),
            ("CAST(CAST(DATE '2020-01-01' AS TIMESTAMP_NTZ(7)) AS STRING)", "2020-01-01 00:00:00"),
            // NTZ validates and discards a zone; LTZ reads it.
            ("CAST(CAST('2020-01-01 00:00:00.123456789+08:00' AS TIMESTAMP_NTZ(9)) AS STRING)", "2020-01-01 00:00:00.123456789"),
            ("CAST(CAST('2020-01-01 00:00:00.123456789+08:00' AS TIMESTAMP_LTZ(9)) AS STRING)", "2019-12-31 08:00:00.123456789"),
            ("CAST(CAST(TIMESTAMP_NTZ '2020-01-01 00:00:00.1234567' AS TIMESTAMP_NTZ(9)) AS STRING)", "2020-01-01 00:00:00.1234567"),
        ] {
            ok(&db, exprs, ansi, LA, &[want]);
        }
        // DATE, micro TIMESTAMP (2020-07-01 23:30:00.123456 LA) and TIME(p) targets.
        ok(&db, "CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_LTZ(9)) AS DATE)", ansi, LA, &["18444"]);
        ok(
            &db,
            "CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP)",
            ansi,
            LA,
            &["1593671400123456"],
        );
        ok(
            &db,
            "CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_LTZ(9)) AS TIME(9)), \
             CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_NTZ(9)) AS TIME(7))",
            ansi,
            LA,
            &["84600123456789", "84600123456700"],
        );
        ok(&db, "CAST(CAST(TIME '12:34:56.789012345' AS TIMESTAMP_NTZ(9)) AS TIME(9))", ansi, LA, &["45296789012345"]);
        ok(&db, "TRY_CAST('x' AS TIMESTAMP_LTZ(9)) IS NULL", ansi, LA, &["true"]);
        ok(&db, "COUNT(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))", ansi, LA, &["1"]);
    }
    ok(&db, "CAST('x' AS TIMESTAMP_NTZ(9)) IS NULL, CAST('12:00:00' AS TIMESTAMP_NTZ(9)) IS NULL", false, LA, &["true", "true"]);
}

#[test]
fn type_syntax_and_flag_match_spark() {
    let db = embedded_db();
    ok(
        &db,
        "typeof(CAST('2020-01-01' AS TIMESTAMP(7) WITHOUT TIME ZONE)), typeof(CAST('2020-01-01' AS TIMESTAMP(6))), \
         typeof(TIMESTAMP_LTZ '2020-01-01 00:00:00.1234567'), typeof('2020-01-01'::timestamp_ntz(8))",
        true,
        LA,
        &["timestamp_ntz(7)", "timestamp", "timestamp_ltz(7)", "timestamp_ntz(8)"],
    );
    // With the flag off a literal with 7-9 digits floors to the microsecond type.
    let sql = "SELECT TIMESTAMP_NTZ '2020-01-01 00:00:00.123456789' = TIMESTAMP_NTZ '2020-01-01 00:00:00.123456'";
    let compiled = compile_sql_with_views(sql, &HashMap::new(), conf(true, LA, false)).unwrap();
    assert_eq!(all_rows(&run_embedded(&db, &compiled).unwrap()), [["true"]]);
    assert_eq!(
        compiled.schema.fields()[0].name(),
        "(TIMESTAMP_NTZ '2020-01-01 00:00:00.123456' = TIMESTAMP_NTZ '2020-01-01 00:00:00.123456')"
    );
    assert_spark_error(
        connect_error("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(9))", true, false),
        "FEATURE_NOT_ENABLED",
        "56038",
        &[("featureName", "Nanosecond-precision timestamp types"), ("configKey", FLAG), ("configValue", "true")],
    );
    // The precision check comes first, whatever the flag.
    for (sql, p, ty) in [
        ("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(10))", "10", "TIMESTAMP_NTZ"),
        ("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(5))", "5", "TIMESTAMP_NTZ"),
        ("SELECT CAST('2020-01-01' AS TIMESTAMP_LTZ(0))", "0", "TIMESTAMP_LTZ"),
    ] {
        for nanos in [true, false] {
            assert_spark_error(
                connect_error(sql, true, nanos),
                "INVALID_TIMESTAMP_PRECISION",
                "22023",
                &[("precision", p), ("type", ty)],
            );
        }
    }
    // Spark floors a literal with more than 9 digits when the flag is off and raises
    // INVALID_TIMESTAMP_LITERAL_PRECISION when it is on; the parser cannot see the flag.
    for nanos in [true, false] {
        assert_refusal(connect_error("SELECT TIMESTAMP_NTZ '2020-01-01 00:00:00.1234567891'", true, nanos), "U-timestamp-precision");
    }
}

#[test]
fn disallowed_casts_and_invalid_input_match_spark() {
    for ansi in [true, false] {
        for (sql, src, target, expr) in [
            ("SELECT CAST(1 AS TIMESTAMP_NTZ(9))", "\"INT\"", "\"TIMESTAMP_NTZ(9)\"", "\"CAST(1 AS TIMESTAMP_NTZ(9))\""),
            ("SELECT TRY_CAST(1.5 AS TIMESTAMP_LTZ(7))", "\"DECIMAL(2,1)\"", "\"TIMESTAMP_LTZ(7)\"", "\"TRY_CAST(1.5 AS TIMESTAMP_LTZ(7))\""),
            ("SELECT CAST(true AS TIMESTAMP_NTZ(9))", "\"BOOLEAN\"", "\"TIMESTAMP_NTZ(9)\"", "\"CAST(true AS TIMESTAMP_NTZ(9))\""),
            (
                "SELECT CAST(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) AS INT)",
                "\"TIMESTAMP_NTZ(9)\"",
                "\"INT\"",
                "\"CAST(CAST(2020-01-01 AS TIMESTAMP_NTZ(9)) AS INT)\"",
            ),
        ] {
            assert_spark_error(
                connect_error(sql, ansi, true),
                "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                "42K09",
                &[("srcType", src), ("targetType", target), ("sqlExpr", expr)],
            );
        }
    }
    assert_spark_error(
        connect_error("SELECT CAST('a' AS TIMESTAMP_LTZ(9)) IS NULL", true, true),
        "CAST_INVALID_INPUT",
        "22018",
        &[("expression", "'a'"), ("sourceType", "\"STRING\""), ("targetType", "\"TIMESTAMP_LTZ(9)\"")],
    );
}

#[test]
fn unaudited_uses_fail_closed() {
    for (sql, id) in [
        // No client reads a nanosecond result column yet.
        ("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(9))", "U-type"),
        ("SELECT TIMESTAMP_LTZ '2020-01-01 00:00:00.1234567'", "U-type"),
        ("SELECT CAST(NULL AS TIMESTAMP_NTZ(9))", "U-type"),
        // Functions, operators, aggregates and windows would read the DECIMAL carrier.
        ("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) + INTERVAL 1 DAY", "U-type"),
        ("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) < TIMESTAMP_NTZ '2020-01-02 00:00:00'", "U-type"),
        ("SELECT hour(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))", "U-type"),
        ("SELECT CAST(coalesce(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)), CAST('2020-01-01' AS TIMESTAMP_NTZ(7))) AS STRING)", "U-branch-types"),
        ("SELECT CAST(max(CAST(s AS TIMESTAMP_NTZ(9))) AS STRING) FROM VALUES ('2020-01-01') t(s)", "U-type"),
        ("SELECT count(CAST(s AS TIMESTAMP_NTZ(9))) OVER () FROM VALUES ('2020-01-01') t(s)", "U-type"),
        ("SELECT count(*) OVER (ORDER BY CAST(s AS TIMESTAMP_NTZ(9))) FROM VALUES ('2020-01-01') t(s)", "U-window-call"),
        // Spark casts either side of the default to the value type.
        ("SELECT lag(s, 1, CAST('2020-01-01' AS TIMESTAMP_NTZ(9))) OVER (ORDER BY s) FROM VALUES ('x') t(s)", "U-type"),
        ("SELECT lead(s, 1, CAST('2020-01-01' AS TIMESTAMP_LTZ(7))) OVER (ORDER BY s) FROM VALUES ('x') t(s)", "U-type"),
        ("SELECT CAST(lag(CAST(s AS TIMESTAMP_NTZ(9)), 1, '2020-01-02') OVER (ORDER BY s) AS STRING) FROM VALUES ('2020-01-01') t(s)", "U-type"),
        ("SELECT CAST(lead(CAST(s AS TIMESTAMP_NTZ(9)), 1, '2020-01-02') OVER (ORDER BY s) AS STRING) FROM VALUES ('2020-01-01') t(s)", "U-type"),
        ("SELECT CAST(array(CAST('2020-01-01' AS TIMESTAMP_NTZ(9))) AS STRING)", "U-type"),
        // The zone rules of a local time in a gap are not modeled (Spark shifts forward).
        ("SELECT CAST(TIMESTAMP_LTZ '2020-03-08 02:30:00.1234567' AS STRING)", "U-literal-zone"),
        // The SQL parser has no `WITH LOCAL TIME ZONE` type syntax.
        ("SELECT typeof(CAST('2020-01-01' AS TIMESTAMP(9) WITH LOCAL TIME ZONE))", "U-sql-syntax"),
    ] {
        assert_refusal(connect_error(sql, true, true), id);
    }
    // Spark finds no common type for TIME and a nanosecond timestamp.
    assert_spark_error(
        connect_error(
            "SELECT coalesce(TIME '12:34:56', CAST(TIMESTAMP_NTZ '2020-05-17 12:34:56.789012345' AS TIMESTAMP_NTZ(9)))",
            true,
            true,
        ),
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
        "42K09",
        &[("functionName", "`coalesce`"), ("dataType", "(\"TIME(6)\" or \"TIMESTAMP_NTZ(9)\")")],
    );
}

fn restore_ref(payload: &TsNanosCastPayload, arg: GooseType, ret: GooseType, fallible: bool, nullable: bool) -> ExternalScalarRef {
    ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, "ts_nanos_cast", KERNEL_VERSION),
        payload: payload.encode().unwrap(),
        argument_types: vec![arg],
        return_type: ret,
        volatility: Volatility::Immutable,
        fallibility: if fallible { Fallibility::Fallible } else { Fallibility::Infallible },
        nullable,
        null_handling: NullHandling::Strict,
    }
}

#[test]
fn ts_nanos_cast_restore_is_strict() {
    let reg = spark_udf_registry();
    let nanos = GooseType::Decimal(NANOS_CARRIER_PRECISION, 0);
    let ntz9 = TsNanosEnd::Timestamp { precision: 9, ntz: true };
    let ntz7 = TsNanosEnd::Timestamp { precision: 7, ntz: true };
    let ltz7 = TsNanosEnd::Timestamp { precision: 7, ntz: false };
    let time6 = TsNanosEnd::Time { precision: 6 };
    let base = |from, to| TsNanosCastPayload {
        from,
        to,
        tz: LA.into(),
        ansi: false,
        try_mode: false,
        current_date_days: None,
        now_micros: None,
    };
    let string_ntz9 = TsNanosCastPayload { ansi: true, ..base(TsNanosEnd::String, ntz9) };
    let string_ltz7 = TsNanosCastPayload { now_micros: Some(0), ..base(TsNanosEnd::String, ltz7) };
    let time_ltz7 = TsNanosCastPayload { current_date_days: Some(18_444), ..base(time6, ltz7) };
    let valid = [
        (string_ntz9.clone(), GooseType::Utf8, nanos.clone(), true, false),
        (string_ltz7.clone(), GooseType::Utf8, nanos.clone(), true, true),
        (base(ntz9, TsNanosEnd::String), nanos.clone(), GooseType::Utf8, false, false),
        (base(ntz9, ltz7), nanos.clone(), nanos.clone(), true, false),
        (base(ntz9, ntz7), nanos.clone(), nanos.clone(), false, false),
        // A TRY up-cast that cannot fail cannot return NULL either.
        (TsNanosCastPayload { try_mode: true, ..base(ntz7, ntz9) }, nanos.clone(), nanos.clone(), false, false),
        (TsNanosCastPayload { try_mode: true, ..base(ltz7, TsNanosEnd::Date) }, nanos.clone(), GooseType::Date32, true, true),
        (base(TsNanosEnd::Date, ntz9), GooseType::Date32, nanos.clone(), true, false),
        (time_ltz7.clone(), GooseType::Int64, nanos.clone(), false, false),
        (base(TsNanosEnd::Timestamp { precision: 6, ntz: false }, ntz9), GooseType::TimestampMicros, nanos.clone(), true, false),
    ];
    let error = |r: &ExternalScalarRef| match reg.restore(r, "test") {
        Ok(_) => None,
        Err(e) => Some(format!("{e:?}")),
    };
    for (payload, arg, ret, fallible, nullable) in &valid {
        let r = restore_ref(payload, arg.clone(), ret.clone(), *fallible, *nullable);
        assert_eq!(error(&r), None, "{payload:?}");
        let rejects = |label: &str, m: ExternalScalarRef| {
            assert!(error(&m).is_some(), "{payload:?}: {label} must be rejected");
        };
        rejects("fallibility", restore_ref(payload, arg.clone(), ret.clone(), !*fallible, *nullable));
        rejects("nullability", restore_ref(payload, arg.clone(), ret.clone(), *fallible, !*nullable));
        rejects("argument type", restore_ref(payload, GooseType::Int32, ret.clone(), *fallible, *nullable));
        rejects("return type", restore_ref(payload, arg.clone(), GooseType::Int32, *fallible, *nullable));
    }
    // One payload field changed from a valid case, with that case's facts: the error must come
    // from the check named by `want`.
    let find = |p: &TsNanosCastPayload| valid.iter().find(|v| &v.0 == p).cloned().unwrap();
    let rejects = |want: &str, payload: TsNanosCastPayload, from: &TsNanosCastPayload| {
        let (_, arg, ret, fallible, nullable) = find(from);
        let err = error(&restore_ref(&payload, arg, ret, fallible, nullable));
        assert!(err.as_deref().is_some_and(|e| e.contains(want)), "{payload:?}: want {want}, got {err:?}");
    };
    let ntz9_ltz7 = base(ntz9, ltz7);
    let pair = "unsupported pair";
    rejects(pair, base(TsNanosEnd::Timestamp { precision: 6, ntz: true }, TsNanosEnd::Timestamp { precision: 6, ntz: false }), &ntz9_ltz7);
    rejects(pair, base(ntz9, ntz9), &ntz9_ltz7);
    rejects(pair, TsNanosCastPayload { to: TsNanosEnd::Timestamp { precision: 10, ntz: true }, ..string_ntz9.clone() }, &string_ntz9);
    rejects(pair, TsNanosCastPayload { to: TsNanosEnd::Timestamp { precision: 5, ntz: true }, ..string_ntz9.clone() }, &string_ntz9);
    rejects(pair, TsNanosCastPayload { to: TsNanosEnd::Date, ..string_ntz9.clone() }, &string_ntz9);
    rejects("unknown zone", TsNanosCastPayload { tz: "Invalid/Zone".into(), ..ntz9_ltz7.clone() }, &ntz9_ltz7);
    rejects("unknown zone", TsNanosCastPayload { tz: "ROC".into(), ..ntz9_ltz7.clone() }, &ntz9_ltz7);
    for tz in ["America/Coyhaique", "SystemV/AST4"] {
        rejects("unverified", TsNanosCastPayload { tz: tz.into(), ..ntz9_ltz7.clone() }, &ntz9_ltz7);
    }
    rejects("current_date_days", TsNanosCastPayload { current_date_days: None, ..time_ltz7.clone() }, &time_ltz7);
    rejects("current_date_days", TsNanosCastPayload { current_date_days: Some(0), ..ntz9_ltz7.clone() }, &ntz9_ltz7);
    rejects("out of range", TsNanosCastPayload { current_date_days: Some(200_000_000), ..time_ltz7.clone() }, &time_ltz7);
    rejects(
        "outside the session zone range",
        TsNanosCastPayload { current_date_days: Some(60_000), ..time_ltz7.clone() },
        &time_ltz7,
    );
    rejects("now_micros", TsNanosCastPayload { now_micros: None, ..string_ltz7.clone() }, &string_ltz7);
    rejects("now_micros", TsNanosCastPayload { now_micros: Some(0), ..ntz9_ltz7.clone() }, &ntz9_ltz7);
    rejects("ansi", TsNanosCastPayload { ansi: true, ..ntz9_ltz7.clone() }, &ntz9_ltz7);
    rejects("ansi", TsNanosCastPayload { try_mode: true, ..string_ntz9.clone() }, &string_ntz9);
    // Every field is explicit, and no other field is accepted.
    let json = |p: &TsNanosCastPayload| -> serde_json::Value { serde_json::from_slice(&p.encode().unwrap()).unwrap() };
    let raw = |v: serde_json::Value| {
        let r = restore_ref(&ntz9_ltz7, nanos.clone(), nanos.clone(), true, false);
        error(&ExternalScalarRef { payload: serde_json::to_vec(&v).unwrap(), ..r })
    };
    for field in ["ansi", "try_mode", "tz"] {
        let mut v = json(&ntz9_ltz7);
        v.as_object_mut().unwrap().remove(field);
        assert!(raw(v).is_some_and(|e| e.contains("missing field")), "missing {field} must be rejected");
    }
    let mut v = json(&ntz9_ltz7);
    v["extra"] = serde_json::Value::Bool(true);
    assert!(raw(v).is_some_and(|e| e.contains("unknown field")), "unknown field must be rejected");
}

/// `spark.ts_nanos_cast` over one DECIMAL(22, 0) row `from` -> STRING, as an external plan runs it.
fn nanos_kernel_to_string(from: TsNanosEnd, value: i128) -> Result<String, String> {
    use goose_function::{DriverContext, EvalContext, ScalarBatch};
    use goose_vector::{FlatVector, MutableBuffer, QueryDeadline, Vector};
    let payload = TsNanosCastPayload {
        from,
        to: TsNanosEnd::String,
        tz: "UTC".into(),
        ansi: false,
        try_mode: false,
        current_date_days: None,
        now_micros: None,
    };
    let nanos = GooseType::Decimal(NANOS_CARRIER_PRECISION, 0);
    let bound = spark_udf_registry()
        .restore(&restore_ref(&payload, nanos, GooseType::Utf8, false, false), "test")
        .map_err(|e| format!("{e:?}"))?;
    let mut values = MutableBuffer::<i128>::with_capacity(1);
    values.push(value);
    let args =
        [Vector::Flat(FlatVector::Decimal128 { values: values.freeze(), precision: NANOS_CARRIER_PRECISION, scale: 0, nulls: None })];
    let never_cancel = || false;
    let ctx = EvalContext::new(&never_cancel, QueryDeadline::after_ms(None));
    let mut state = bound.create_state(&DriverContext::new(0)).map_err(|e| format!("{e:?}"))?;
    let out = state.invoke(&ScalarBatch::new(&args, 1), &ctx).map_err(|e| format!("{e:?}"))?;
    Ok(format!("{:?}", out.get_scalar(0)))
}

#[test]
fn ts_nanos_cast_refuses_carrier_values_outside_the_type() {
    let ntz = |precision| TsNanosEnd::Timestamp { precision, ntz: true };
    // The ends of the domain are values; one past either end is not (no i64 wrap).
    assert!(nanos_kernel_to_string(ntz(9), 9_223_372_036_854_775_807_999).unwrap().contains("+294247-01-10 04:00:54.775807999"));
    assert!(nanos_kernel_to_string(ntz(9), -9_223_372_036_854_775_808_000).unwrap().contains("-290308-12-21 19:59:05.224192"));
    for (from, value) in [
        (ntz(9), 9_223_372_036_854_775_808_000),
        (ntz(9), -9_223_372_036_854_775_808_001),
        // Below the declared precision.
        (ntz(7), 1),
        (ntz(8), -5),
    ] {
        let err = nanos_kernel_to_string(from, value).unwrap_err();
        assert!(err.contains("is not a TIMESTAMP"), "{from:?} {value}: {err}");
    }
    assert!(nanos_kernel_to_string(ntz(7), -100).unwrap().contains("1969-12-31 23:59:59.9999999"));
}

#[test]
fn extreme_ltz_values_read_the_local_wall_clock() {
    let db = embedded_db();
    let max = "CAST('+294247-01-10 04:00:54.775807999Z' AS TIMESTAMP_LTZ(9))";
    let min = "CAST('-290308-12-21 19:59:05.224192Z' AS TIMESTAMP_LTZ(9))";
    for ansi in [true, false] {
        // Stock Spark 4.3.0 in +01:00 and -01:00: the local times lie outside i64 micros.
        ok(
            &db,
            &format!(
                "CAST({max} AS STRING), TRY_CAST({max} AS STRING), CAST(CAST({max} AS DATE) AS STRING), \
                 CAST(CAST({max} AS TIME(9)) AS STRING), TRY_CAST(CAST({max} AS TIMESTAMP_LTZ(8)) AS STRING)"
            ),
            ansi,
            "+01:00",
            &[
                "+294247-01-10 05:00:54.775807999",
                "+294247-01-10 05:00:54.775807999",
                "+294247-01-10",
                "05:00:54.775807999",
                "+294247-01-10 05:00:54.77580799",
            ],
        );
        ok(
            &db,
            &format!("CAST({min} AS STRING), CAST(CAST({min} AS DATE) AS STRING), CAST(CAST({min} AS TIME(9)) AS STRING)"),
            ansi,
            "-01:00",
            &["-290308-12-21 18:59:05.224192", "-290308-12-21", "18:59:05.224192"],
        );
        // A zone change of the same instants overflows, as in Spark.
        ok(&db, &format!("TRY_CAST({max} AS TIMESTAMP_NTZ(9)) IS NULL"), ansi, "+01:00", &["true"]);
        let err = eval(&db, &format!("CAST({max} AS TIMESTAMP_NTZ(9)) IS NULL"), ansi, "+01:00").unwrap_err();
        assert!(err.contains("long overflow"), "{err}");
    }
    // The literal label renders the session wall clock, beyond i64 micros too.
    for (tz, sql, label) in [
        (
            "+01:00",
            "SELECT CAST(TIMESTAMP '+294247-01-10 04:00:54.775807999Z' AS STRING)",
            "CAST(TIMESTAMP_LTZ '+294247-01-10 05:00:54.775807999' AS STRING)",
        ),
        (
            "-01:00",
            "SELECT CAST(TIMESTAMP '-290308-12-21 19:59:05.224192001Z' AS STRING)",
            "CAST(TIMESTAMP_LTZ '-290308-12-21 18:59:05.224192001' AS STRING)",
        ),
    ] {
        let compiled = compile_sql_with_views(sql, &HashMap::new(), conf(true, tz, true)).unwrap();
        assert_eq!(compiled.schema.fields()[0].name(), label);
    }
}

#[test]
fn flag_off_raises_feature_not_enabled_while_parsing() {
    // Stock Spark 4.3.0 with the flag off: the type is checked while the statement is parsed,
    // the CAST target before its child, before any analysis error.
    for sql in [
        "SELECT CAST(1 AS TIMESTAMP_NTZ(9)) FROM nosuch",
        "SELECT nosuch, CAST(1 AS TIMESTAMP_NTZ(9))",
        "SELECT CAST(1 AS TIMESTAMP_NTZ(9)), CAST(1 AS TIMESTAMP(10))",
        "SELECT CAST(CAST(1 AS TIMESTAMP_NTZ(10)) AS TIMESTAMP_NTZ(9))",
        "SELECT CAST(DATE 'bad' AS TIMESTAMP_NTZ(9))",
        "SELECT '2020-01-01'::TIMESTAMP_LTZ(7) FROM nosuch",
        // The select list comes before WHERE; a cast on a negated literal checks its target first.
        "SELECT CAST(1 AS TIMESTAMP_NTZ(9)) WHERE CAST(1 AS TIMESTAMP(10)) IS NULL",
        "SELECT -1::TIMESTAMP_NTZ(10)::TIMESTAMP_NTZ(9)",
    ] {
        for ansi in [true, false] {
            assert_spark_error(
                connect_error(sql, ansi, false),
                "FEATURE_NOT_ENABLED",
                "56038",
                &[("featureName", "Nanosecond-precision timestamp types"), ("configKey", FLAG), ("configValue", "true")],
            );
        }
    }
    // A precision error in an earlier type still comes first.
    for sql in [
        "SELECT CAST(1 AS TIMESTAMP(10)), CAST(1 AS TIMESTAMP_NTZ(9))",
        "SELECT -1::TIMESTAMP_NTZ(9)::TIMESTAMP(10)",
    ] {
        for ansi in [true, false] {
            assert_spark_error(
                connect_error(sql, ansi, false),
                "INVALID_TIMESTAMP_PRECISION",
                "22023",
                &[("precision", "10"), ("type", "TIMESTAMP_LTZ")],
            );
        }
    }
}

#[test]
fn precision_text_and_typed_literal_syntax_match_spark() {
    // Spark reports the precision as written. The SQL parser keeps it for TIMESTAMP_LTZ(p)
    // and type strings; it reads the TIMESTAMP(p) and TIMESTAMP_NTZ(p) forms as numbers.
    for nanos in [true, false] {
        assert_spark_error(
            connect_error("SELECT CAST('x' AS TIMESTAMP_LTZ(010))", true, nanos),
            "INVALID_TIMESTAMP_PRECISION",
            "22023",
            &[("precision", "010"), ("type", "TIMESTAMP_LTZ")],
        );
    }
    for (ddl, ty) in [("timestamp_ntz(010)", "TIMESTAMP_NTZ"), ("a timestamp(0010) without time zone", "TIMESTAMP_NTZ")] {
        let status = crate::read::numbered(crate::ir::parse_ddl(ddl).unwrap_err());
        assert_spark_error(status, "INVALID_TIMESTAMP_PRECISION", "22023", &[("precision", &ddl[ddl.find('(').unwrap() + 1..ddl.find(')').unwrap()]), ("type", ty)]);
    }
    // SqlBaseParser has no precision on a typed literal.
    for sql in [
        "SELECT typeof(TIMESTAMP_NTZ(9) '2020-01-01 00:00:00.1234567')",
        "SELECT typeof(TIMESTAMP(9) '2020-01-01 00:00:00.1234567')",
    ] {
        assert_spark_error(
            connect_error(sql, true, true),
            "PARSE_SYNTAX_ERROR",
            "42601",
            &[("error", "''2020-01-01 00:00:00.1234567''"), ("hint", ": extra input ''2020-01-01 00:00:00.1234567''")],
        );
    }
}

#[test]
fn invalid_input_expression_is_a_sql_string_literal() {
    assert_spark_error(
        connect_error(r"SELECT CAST('a''b\\c' AS TIMESTAMP_NTZ(9)) IS NULL", true, true),
        "CAST_INVALID_INPUT",
        "22018",
        &[("expression", r"'a\'b\\c'"), ("targetType", "\"TIMESTAMP_NTZ(9)\"")],
    );
    // Spark reports the whole 5,000-byte value; the capped one keeps the error structured.
    let meta = crate::errors::decode_error_metadata(connect_error(
        &format!("SELECT CAST('{}' AS TIMESTAMP_LTZ(9)) IS NULL", "x".repeat(5000)),
        true,
        true,
    ));
    assert_eq!(meta.get("errorClass").map(String::as_str), Some("CAST_INVALID_INPUT"), "{meta:?}");
    let params: HashMap<String, String> = serde_json::from_str(&meta["messageParameters"]).unwrap();
    assert!(params["expression"].starts_with("'xxx") && params["expression"].len() <= 512, "{params:?}");
}

#[test]
fn ordering_and_coerced_arguments_fail_closed() {
    for sql in [
        "SELECT id FROM VALUES (1, TIMESTAMP_NTZ '1970-01-01 00:00:00.000000002'), \
         (2, TIMESTAMP_NTZ '1970-01-01 00:00:00.000000001') AS t(id, ts) ORDER BY ts",
        "SELECT s FROM VALUES ('2020-01-02'), ('2020-01-01') t(s) ORDER BY CAST(s AS TIMESTAMP_NTZ(9))",
        // `CAST(x AS STRING)` alone would be named `x` and take the ORDER BY itself.
        "SELECT CAST(x AS STRING) c, x IS NULL FROM (SELECT CAST(s AS TIMESTAMP_NTZ(9)) x FROM VALUES ('2020-01-01') t(s)) ORDER BY 2, x",
        "SELECT CAST(x AS STRING) c FROM (SELECT CAST(s AS TIMESTAMP_LTZ(7)) x FROM VALUES ('2020-01-01') t(s)) ORDER BY x DESC NULLS FIRST",
        "SELECT x IS NULL, x FROM (SELECT CAST(s AS TIMESTAMP_NTZ(9)) x FROM VALUES ('2020-01-01') t(s)) ORDER BY 2",
        "SELECT count(*) FROM VALUES ('2020-01-01') t(s) GROUP BY s ORDER BY CAST(s AS TIMESTAMP_NTZ(9))",
        "SELECT concat_ws(',', CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))",
        "SELECT elt(1, CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))",
        "SELECT size(transform(array(CAST('2020-01-01' AS TIMESTAMP_NTZ(9))), x -> x))",
        "SELECT to_json(named_struct('a', CAST('2020-01-01' AS TIMESTAMP_NTZ(9))))",
    ] {
        assert_refusal(connect_error(sql, true, true), "U-type");
    }
    // Ordering by a column selected next to a nanosecond one is fine.
    let db = embedded_db();
    let compiled = compile_sql_with_views(
        "SELECT CAST(x AS STRING) FROM (SELECT CAST(s AS TIMESTAMP_NTZ(9)) x, s FROM VALUES ('2020-01-02'), ('2020-01-01') t(s)) ORDER BY s",
        &HashMap::new(),
        conf(true, LA, true),
    )
    .unwrap();
    assert_eq!(all_rows(&run_embedded(&db, &compiled).unwrap()), [["2020-01-01 00:00:00"], ["2020-01-02 00:00:00"]]);
}

// ---------------------------------------------------------------------------
// Live side-by-side stock Apache Spark 4.3.0 parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn timestamp_nanos_live_pyspark_4_3_0_parity() {
    use crate::pb::spark_connect_service_server::SparkConnectServiceServer;
    use std::process::Command;

    let python = std::env::var("GOOSE_PYSPARK_PYTHON")
        .unwrap_or_else(|_| "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into());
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
import re
import sys
sys.path.insert(0, sys.argv[2])
import runner
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession

N = "spark.sql.timestampNanosTypes.enabled"
value_queries = [
    "SELECT CAST(CAST('2020-01-01 00:00:00.123456789' AS TIMESTAMP_NTZ(9)) AS STRING) c, CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) IS NULL n",
    "SELECT CAST(CAST(CAST('1969-12-31 23:59:59.999999999' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP_NTZ(7)) AS STRING)",
    "SELECT CAST(CAST('2020-07-01 12:00:00.123456789' AS TIMESTAMP_LTZ(9)) AS STRING), CAST(CAST(CAST('2020-07-01 12:00:00.123456789' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP_LTZ(8)) AS STRING)",
    "SELECT CAST(CAST('2020-11-01 01:30:00.123456789' AS TIMESTAMP_LTZ(9)) AS STRING), CAST(CAST(CAST('2020-03-08 02:30:00.5' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP_LTZ(9)) AS STRING)",
    "SELECT CAST(CAST('+10000-01-01 00:00:00.5' AS TIMESTAMP_NTZ(9)) AS STRING), CAST(CAST('-0001-01-01 00:00:00.000000001' AS TIMESTAMP_NTZ(9)) AS STRING)",
    "SELECT CAST(CAST(DATE '2020-01-01' AS TIMESTAMP_LTZ(9)) AS STRING), CAST(CAST(DATE '2020-01-01' AS TIMESTAMP_NTZ(7)) AS STRING)",
    "SELECT CAST(CAST('2020-01-01 00:00:00.123456789+08:00' AS TIMESTAMP_NTZ(9)) AS STRING), CAST(CAST('2020-01-01 00:00:00.123456789+08:00' AS TIMESTAMP_LTZ(9)) AS STRING)",
    "SELECT CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_LTZ(9)) AS DATE), CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_NTZ(9)) AS TIMESTAMP), CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_LTZ(9)) AS TIMESTAMP_NTZ)",
    "SELECT CAST(CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_LTZ(9)) AS TIME(9)) AS STRING), CAST(CAST(CAST('2020-07-01 23:30:00.123456789' AS TIMESTAMP_NTZ(9)) AS TIME(7)) AS STRING)",
    "SELECT CAST(CAST(TIMESTAMP_NTZ '2020-01-01 00:00:00.1234567' AS TIMESTAMP_NTZ(9)) AS STRING), CAST(CAST(TIMESTAMP_LTZ '2020-11-01 01:30:00.1234567' AS TIMESTAMP_LTZ(9)) AS STRING)",
    "SELECT CAST(CAST(TIMESTAMP '2020-01-01 00:00:00.1234567+00:00' AS TIMESTAMP_LTZ(9)) AS STRING), typeof(TIMESTAMP_NTZ '2020-01-01 00:00:00.12345678')",
    "SELECT typeof(CAST('2020-01-01' AS TIMESTAMP(7) WITHOUT TIME ZONE)), typeof('2020-01-01'::timestamp_ntz(8))",
    "SELECT TRY_CAST('x' AS TIMESTAMP_LTZ(9)) IS NULL, count(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))",
    "SELECT CAST(CAST(s AS TIMESTAMP_NTZ(9)) AS STRING), CAST(CAST(s AS TIMESTAMP_LTZ(8)) AS DATE) FROM VALUES ('2020-01-01 00:00:00.123456789'), (NULL), ('1900-06-30 23:59:59.999999999') t(s)",
    "SELECT CAST(x AS TIME(9)) FROM VALUES (CAST(TIME'12:34:56.789012345' AS TIMESTAMP_NTZ(9))) t(x)",
]
# Extreme instants whose session wall clock lies outside i64 micros.
MAX = "CAST('+294247-01-10 04:00:54.775807999Z' AS TIMESTAMP_LTZ(9))"
MIN = "CAST('-290308-12-21 19:59:05.224192Z' AS TIMESTAMP_LTZ(9))"
zone_value_queries = [
    ("+01:00", f"SELECT CAST({MAX} AS STRING), TRY_CAST({MAX} AS STRING), CAST(CAST({MAX} AS DATE) AS STRING), CAST(CAST({MAX} AS TIME(9)) AS STRING), TRY_CAST({MAX} AS TIMESTAMP_NTZ(9)) IS NULL"),
    ("+01:00", "SELECT CAST(TIMESTAMP '+294247-01-10 04:00:54.775807999Z' AS STRING)"),
    ("-01:00", f"SELECT CAST({MIN} AS STRING), CAST(CAST({MIN} AS DATE) AS STRING), CAST(CAST({MIN} AS TIME(9)) AS STRING), TRY_CAST(CAST({MIN} AS TIMESTAMP_LTZ(7)) AS STRING)"),
    ("-01:00", "SELECT CAST(TIMESTAMP '-290308-12-21 19:59:05.224192001Z' AS STRING)"),
]
legacy_value_queries = [
    "SELECT CAST('x' AS TIMESTAMP_NTZ(9)) IS NULL, CAST('12:00:00' AS TIMESTAMP_NTZ(9)) IS NULL, CAST(CAST('bad' AS TIMESTAMP_LTZ(9)) AS STRING)",
]
error_queries = [
    "SELECT CAST(1 AS TIMESTAMP_NTZ(9))",
    "SELECT TRY_CAST(1.5 AS TIMESTAMP_LTZ(7))",
    "SELECT CAST(true AS TIMESTAMP_NTZ(9))",
    "SELECT CAST(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) AS INT)",
    "SELECT CAST(X'00' AS TIMESTAMP_LTZ(9))",
    "SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(10))",
    "SELECT CAST('2020-01-01' AS TIMESTAMP_LTZ(0))",
    "SELECT coalesce(TIME '12:34:56', CAST(TIMESTAMP_NTZ '2020-05-17 12:34:56.789012345' AS TIMESTAMP_NTZ(9)))",
    "SELECT typeof(TIMESTAMP_NTZ(9) '2020-01-01 00:00:00.1234567')",
    "SELECT typeof(TIMESTAMP(9) '2020-01-01 00:00:00.1234567')",
    "SELECT CAST('x' AS TIMESTAMP_LTZ(010))",
]
ansi_error_queries = [
    "SELECT CAST('a' AS TIMESTAMP_NTZ(9)) IS NULL",
    "SELECT CAST(CAST('a' AS TIMESTAMP_LTZ(9)) AS STRING)",
    "SELECT CAST('a''b\\\\c' AS TIMESTAMP_NTZ(9)) IS NULL",
]
flag_off_value_queries = [
    "SELECT TIMESTAMP_NTZ '2020-01-01 00:00:00.123456789' = TIMESTAMP_NTZ '2020-01-01 00:00:00.123456', TIMESTAMP_LTZ '2020-01-01 00:00:00.9999999'",
]
# Spark checks the flag while parsing, the CAST target before its child.
flag_off_error_queries = [
    "SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) IS NULL",
    "SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(10))",
    "SELECT CAST(1 AS TIMESTAMP_NTZ(9)) FROM nosuch",
    "SELECT nosuch, CAST(1 AS TIMESTAMP_NTZ(9))",
    "SELECT CAST(1 AS TIMESTAMP_NTZ(9)), CAST(1 AS TIMESTAMP(10))",
    "SELECT CAST(CAST(1 AS TIMESTAMP_NTZ(10)) AS TIMESTAMP_NTZ(9))",
    "SELECT CAST(DATE 'bad' AS TIMESTAMP_NTZ(9))",
    "SELECT CAST(1 AS TIMESTAMP_NTZ(9)) WHERE CAST(1 AS TIMESTAMP(10)) IS NULL",
    "SELECT -1::TIMESTAMP_NTZ(10)::TIMESTAMP_NTZ(9)",
    "SELECT -1::TIMESTAMP_NTZ(9)::TIMESTAMP(10)",
]
# Stock Spark answers (a nanosecond result or an unaudited operator); goose refuses.
refused_queries = [
    ("SELECT CAST('2020-01-01 00:00:00.123456789' AS TIMESTAMP_NTZ(9))", "U-type"),
    ("SELECT CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) < TIMESTAMP_NTZ '2020-01-02 00:00:00'", "U-type"),
    ("SELECT CAST(CAST('2020-01-01' AS TIMESTAMP_NTZ(9)) + INTERVAL 1 DAY AS STRING)", "U-type"),
    ("SELECT typeof(CAST('2020-01-01' AS TIMESTAMP(9) WITH LOCAL TIME ZONE))", "U-sql-syntax"),
    ("SELECT CAST(CAST(TIMESTAMP_LTZ '2020-03-08 02:30:00.1234567' AS TIMESTAMP_LTZ(9)) AS STRING)", "U-literal-zone"),
    ("SELECT id FROM VALUES (1, TIMESTAMP_NTZ '1970-01-01 00:00:00.000000002'), (2, TIMESTAMP_NTZ '1970-01-01 00:00:00.000000001') AS t(id, ts) ORDER BY ts", "U-type"),
    ("SELECT s FROM VALUES ('2020-01-02'), ('2020-01-01') t(s) ORDER BY CAST(s AS TIMESTAMP_NTZ(9))", "U-type"),
    ("SELECT concat_ws(',', CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))", "U-type"),
    ("SELECT elt(1, CAST('2020-01-01' AS TIMESTAMP_NTZ(9)))", "U-type"),
    ("SELECT size(transform(array(CAST('2020-01-01' AS TIMESTAMP_NTZ(9))), x -> x))", "U-type"),
    ("SELECT lag(s, 1, CAST('2020-01-01' AS TIMESTAMP_NTZ(9))) OVER (ORDER BY s) FROM VALUES ('x') t(s)", "U-type"),
    ("SELECT lead(s, 1, CAST('2020-01-01' AS TIMESTAMP_LTZ(7))) OVER (ORDER BY s) FROM VALUES ('x') t(s)", "U-type"),
    ("SELECT CAST(lag(CAST(s AS TIMESTAMP_NTZ(9)), 1, '2020-01-02') OVER (ORDER BY s) AS STRING) FROM VALUES ('2020-01-01') t(s)", "U-type"),
    ("SELECT CAST(lead(CAST(s AS TIMESTAMP_NTZ(9)), 1, '2020-01-02') OVER (ORDER BY s) AS STRING) FROM VALUES ('2020-01-01') t(s)", "U-type"),
]
# With the flag off Spark floors a literal with more than 9 digits (on, it is a ParseException).
flag_off_refused_queries = [
    ("SELECT TIMESTAMP_NTZ '2020-01-01 00:00:00.1234567891' IS NULL", "U-timestamp-precision"),
]

def schema_of(schema):
    return [(f.name, f.dataType.simpleString(), f.nullable) for f in schema.fields]

def spark_error(spark, query):
    try:
        spark.sql(query).collect()
    except Exception as exc:
        cond = exc.getCondition() if hasattr(exc, "getCondition") else None
        if cond is None:
            # A plain SparkException reaches classic PySpark as Py4JJavaError: read its text.
            raw = str(exc)
            m = re.search(r"SparkException: \[([A-Z_.]+)\].*?SQLSTATE: (\w+)", raw)
            assert m, f"no Spark error condition in: {raw[:500]}"
            return {"condition": m.group(1), "sql_state": m.group(2), "parameters": None}
        return {
            "condition": cond,
            "sql_state": exc.getSqlState() if hasattr(exc, "getSqlState") else None,
            "parameters": dict(exc.getMessageParameters()),
        }
    raise AssertionError(f"stock Spark 4.3.0 unexpectedly succeeded for: {query}")

def goose_error(session, query):
    try:
        session.sql(query).collect()
    except Exception as exc:
        err = runner.error(exc)
        if hasattr(exc, "getMessageParameters") and err["condition"]:
            err["parameters"] = dict(exc.getMessageParameters())
        err["raw"] = str(exc)
        return err
    raise AssertionError(f"goose unexpectedly succeeded for: {query}")

def check_values(spark, session, tag, q):
    exp = spark.sql(q)
    got = session.sql(q)
    assert schema_of(got.schema) == schema_of(exp.schema), f"[{tag}] schema {q}\n  got={schema_of(got.schema)}\n  exp={schema_of(exp.schema)}"
    assert got.collect() == exp.collect(), f"[{tag}] values {q}\n  got={got.collect()}\n  exp={exp.collect()}"

def check_error(spark, session, tag, q):
    s_err = spark_error(spark, q)
    assert s_err["condition"], f"[{tag}] stock Spark raised no error condition for {q}: {s_err}"
    g_err = goose_error(session, q)
    if q.startswith("SELECT coalesce("):
        # Goose renders every DATA_DIFF_TYPES sqlExpr as the bare function name.
        s_err["parameters"].pop("sqlExpr")
        g_err["parameters"].pop("sqlExpr")
    for key in ("condition", "sql_state", "parameters"):
        if s_err[key] is None:
            continue
        assert g_err[key] == s_err[key], f"[{tag}] {q} {key} mismatch:\n  goose={g_err}\n  spark={s_err}"

def check_refused(spark, session, tag, queries):
    for q, rid in queries:
        # Stock Spark plans it; an error here would be a wrong refusal.
        spark.sql(q)._jdf.queryExecution().executedPlan()
        g_err = goose_error(session, q)
        assert rid in g_err["raw"], f"[{tag}] {q}: {g_err}"

spark = (
    ClassicSparkSession.builder.master("local[1]")
    .appName("goose-timestamp-nanos-oracle")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.timeType.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("OFF")
session = ConnectSparkSession.builder.remote(sys.argv[1]).getOrCreate()

try:
    # A new session reads the production default.
    assert session.conf.get(N) == spark.conf.get(N) == "false", (session.conf.get(N), spark.conf.get(N))
    for ansi in ("true", "false"):
        tag = f"ansi={ansi}"
        for s in (spark, session):
            s.conf.set("spark.sql.session.timeZone", "America/Los_Angeles")
            s.conf.set("spark.sql.timeType.enabled", "true")
            s.conf.set("spark.sql.ansi.enabled", ansi)
            s.conf.set(N, "true")
        for q in value_queries + (legacy_value_queries if ansi == "false" else []):
            check_values(spark, session, tag, q)
        for zone, q in zone_value_queries:
            for s in (spark, session):
                s.conf.set("spark.sql.session.timeZone", zone)
            check_values(spark, session, f"{tag} {zone}", q)
        for s in (spark, session):
            s.conf.set("spark.sql.session.timeZone", "America/Los_Angeles")
        for q in error_queries + (ansi_error_queries if ansi == "true" else []):
            check_error(spark, session, tag, q)
        check_refused(spark, session, tag, refused_queries)
        for s in (spark, session):
            s.conf.set(N, "false")
        for q in flag_off_value_queries:
            check_values(spark, session, tag + " nanos=false", q)
        for q in flag_off_error_queries:
            check_error(spark, session, tag + " nanos=false", q)
        check_refused(spark, session, tag + " nanos=false", flag_off_refused_queries)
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
        "PySpark nanosecond timestamp parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
