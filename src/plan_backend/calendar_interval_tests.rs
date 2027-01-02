//! Spark 4.3.0 `CalendarIntervalType` (bare `INTERVAL`): the 16-byte carrier, `make_interval`,
//! `CAST` / `TRY_CAST` between STRING and INTERVAL, Arrow `Interval(MonthDayNano)` output and
//! the fail-closed boundary around everything else.
//!
//! Expected values were produced by stock Apache Spark 4.3.0 (PySpark); the last test replays
//! them side by side when PySpark is available.

use std::collections::HashMap;
use std::path::Path;

use arrow_array::cast::AsArray;
use arrow_array::types::IntervalMonthDayNanoType;
use arrow_schema::{DataType as ArrowType, IntervalUnit};
use goose_function::FunctionId;
use goose_ir::{ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use tonic::{Code, Status};

use crate::spark_kernels::{
    CalendarInterval, KERNEL_VERSION, MakeIntervalPayload, SPARK_NAMESPACE, make_interval_checked,
    safe_string_to_interval, spark_udf_registry,
};

const HOUR: i64 = 3_600_000_000;

fn ci(months: i32, days: i32, micros: i64) -> CalendarInterval {
    CalendarInterval { months, days, micros }
}

/// Runs `sql` over Connect; cells are rendered like `HiveResult`.
fn connect(sql: &str, ansi: bool) -> Result<(Vec<(String, bool)>, Vec<Vec<String>>), Status> {
    let ansi = ansi.to_string();
    let batches = crate::read::tests::run(sql, &[("spark.sql.ansi.enabled", &ansi)])?;
    let fields = batches[0].schema().fields().iter().map(|f| (f.name().clone(), f.is_nullable())).collect();
    let mut rows = vec![];
    for b in &batches {
        for r in 0..b.num_rows() {
            rows.push(
                b.columns()
                    .iter()
                    .map(|col| match col.data_type() {
                        _ if col.is_null(r) => "NULL".to_string(),
                        ArrowType::Interval(IntervalUnit::MonthDayNano) => {
                            let v = col.as_primitive::<IntervalMonthDayNanoType>().value(r);
                            assert_eq!(v.nanoseconds % 1000, 0, "{sql}");
                            ci(v.months, v.days, v.nanoseconds / 1000).to_string()
                        }
                        ArrowType::Utf8 => col.as_string::<i32>().value(r).to_string(),
                        ArrowType::Boolean => col.as_boolean().value(r).to_string(),
                        other => panic!("{sql}: unexpected arrow type {other:?}"),
                    })
                    .collect(),
            );
        }
    }
    Ok((fields, rows))
}

/// The single cell of `SELECT <expr>`, with its column name and nullability.
#[track_caller]
fn one(expr: &str, ansi: bool) -> (String, bool, String) {
    let (mut fields, mut rows) =
        connect(&format!("SELECT {expr}"), ansi).unwrap_or_else(|e| panic!("ansi={ansi} {expr}: {e}"));
    let (name, nullable) = fields.remove(0);
    (name, nullable, rows.remove(0).remove(0))
}

#[track_caller]
fn value(expr: &str, ansi: bool) -> String {
    one(expr, ansi).2
}

#[track_caller]
fn error(sql: &str, ansi: bool) -> Status {
    match connect(sql, ansi) {
        Ok(v) => panic!("ansi={ansi} {sql}: expected an error, got {v:?}"),
        // Frontend errors get their wire details at the RPC boundary.
        Err(status) if status.details().is_empty() => crate::read::numbered(status),
        Err(status) => status,
    }
}

#[track_caller]
fn assert_refused(sql: &str) {
    for ansi in [true, false] {
        let status = error(sql, ansi);
        assert_eq!(status.code(), Code::Unimplemented, "ansi={ansi} {sql}: {status:?}");
        let meta = crate::errors::decode_error_metadata(status);
        assert_eq!(meta.get("rejectionId").map(String::as_str), Some("U-type"), "ansi={ansi} {sql}: {meta:?}");
    }
}

#[track_caller]
fn assert_spark_error(sql: &str, ansi: bool, class: &str, sqlstate: &str, params: &[(&str, &str)]) {
    let meta = crate::errors::decode_error_metadata(error(sql, ansi));
    assert_eq!(meta.get("errorClass").map(String::as_str), Some(class), "ansi={ansi} {sql}: {meta:?}");
    // Legacy parser conditions carry no SQLSTATE.
    let want_state = Some(sqlstate).filter(|s| !s.is_empty());
    assert_eq!(meta.get("sqlState").map(String::as_str), want_state, "ansi={ansi} {sql}: {meta:?}");
    let got: HashMap<String, String> = serde_json::from_str(&meta["messageParameters"]).unwrap();
    for (k, v) in params {
        assert_eq!(got.get(*k).map(String::as_str), Some(*v), "ansi={ansi} {sql}: {meta:?}");
    }
}

// ---------------------------------------------------------------------------
// 1. Carrier, toString, makeInterval and safeStringToInterval
// ---------------------------------------------------------------------------

#[test]
fn carrier_is_sixteen_little_endian_bytes() {
    let v = ci(0x0102_0304, -2, 0x1122_3344_5566_7788);
    let bytes = v.encode();
    assert_eq!(bytes, [4, 3, 2, 1, 0xfe, 0xff, 0xff, 0xff, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]);
    assert_eq!(CalendarInterval::decode(&bytes), Some(v));
    for v in [ci(0, 0, 0), ci(i32::MIN, i32::MAX, i64::MIN), ci(i32::MAX, i32::MIN, i64::MAX)] {
        assert_eq!(CalendarInterval::decode(&v.encode()), Some(v));
    }
    for len in [0, 1, 15, 17, 32] {
        assert_eq!(CalendarInterval::decode(&vec![0u8; len]), None, "len={len}");
    }
    // Arrow nanoseconds: `Math.multiplyExact(microseconds, 1000)`.
    let max = CalendarInterval::MAX_ARROW_MICROS;
    assert_eq!(ci(0, 0, max).arrow_nanos(), Some(max * 1000));
    assert_eq!(ci(0, 0, -max).arrow_nanos(), Some(-max * 1000));
    assert_eq!(ci(0, 0, max + 1).arrow_nanos(), None);
    assert_eq!(ci(0, 0, -max - 1).arrow_nanos(), None);
}

#[test]
fn to_string_matches_calendar_interval_java() {
    for (v, text) in [
        (ci(0, 0, 0), "0 seconds"),
        (ci(14, 0, 0), "1 years 2 months"),
        (ci(-14, 0, 0), "-1 years -2 months"),
        (ci(11, 0, 0), "11 months"),
        (ci(12, 0, 0), "1 years"),
        (ci(i32::MIN, 0, 0), "-178956970 years -8 months"),
        (ci(0, -3, 0), "-3 days"),
        (ci(0, 1, -25 * HOUR), "1 days -25 hours"),
        (ci(1, -2, 3 * HOUR), "1 months -2 days 3 hours"),
        (ci(0, 0, 100 * HOUR + 61 * 60_000_000 + 61_500_000), "101 hours 2 minutes 1.5 seconds"),
        (ci(0, 0, 1), "0.000001 seconds"),
        (ci(0, 0, -500_000), "-0.5 seconds"),
        (ci(0, 0, -61_000_001), "-1 minutes -1.000001 seconds"),
        (ci(0, 0, 7_000_000), "7 seconds"),
        (ci(0, 0, i64::MAX), "2562047788 hours 54.775807 seconds"),
        (ci(0, 0, i64::MIN), "-2562047788 hours -54.775808 seconds"),
        (ci(14, 25, 4 * HOUR + 5 * 60_000_000 + 6_007_008), "1 years 2 months 25 days 4 hours 5 minutes 6.007008 seconds"),
    ] {
        assert_eq!(v.to_string(), text);
    }
}

#[test]
fn make_interval_checks_every_intermediate_like_spark() {
    let mk = make_interval_checked;
    assert_eq!(mk(1, 2, 3, 4, 5, 6, 7_008_009), Some(ci(14, 25, 5 * HOUR + 6 * 60_000_000 + 7_008_009)));
    assert_eq!(mk(0, 0, 0, 0, 0, 0, 0), Some(ci(0, 0, 0)));
    // months = addExact(multiplyExact(years, 12), months)
    assert_eq!(mk(178_956_970, 7, 0, 0, 0, 0, 0), Some(ci(i32::MAX, 0, 0)));
    assert_eq!(mk(-178_956_970, -8, 0, 0, 0, 0, 0), Some(ci(i32::MIN, 0, 0)));
    assert_eq!(mk(178_956_971, 0, 0, 0, 0, 0, 0), None);
    assert_eq!(mk(178_956_970, 8, 0, 0, 0, 0, 0), None);
    assert_eq!(mk(-178_956_970, -9, 0, 0, 0, 0, 0), None);
    // The product overflows on its own even when the sum would fit.
    assert_eq!(mk(178_956_971, -12, 0, 0, 0, 0, 0), None);
    // days = addExact(multiplyExact(weeks, 7), days)
    assert_eq!(mk(0, 0, 306_783_378, 1, 0, 0, 0), Some(ci(0, i32::MAX, 0)));
    assert_eq!(mk(0, 0, 306_783_379, 0, 0, 0, 0), None);
    assert_eq!(mk(0, 0, 306_783_378, 2, 0, 0, 0), None);
    assert_eq!(mk(0, 0, 306_783_379, -7, 0, 0, 0), None);
    // DECIMAL(18, 6) seconds keep the microseconds inside i64 for every INT hour and minute.
    let max_secs = 999_999_999_999_999_999;
    assert_eq!(
        mk(0, 0, 0, 0, i32::MAX, i32::MAX, max_secs).map(|v| v.to_string()).as_deref(),
        Some("2461052818 hours 53 minutes 39.999999 seconds")
    );
    assert!(mk(0, 0, 0, 0, i32::MIN, i32::MIN, -max_secs).is_some());
}

#[test]
fn safe_string_to_interval_returns_none_for_malformed_text() {
    let parse = |s: &str| safe_string_to_interval(s).unwrap();
    assert_eq!(parse("1 year 2 months 3 weeks 4 days 5 hours 6 minutes 7.5 seconds 8 milliseconds 9 microseconds"),
        Some(ci(14, 25, 5 * HOUR + 6 * 60_000_000 + 7_508_009)));
    assert_eq!(parse("  INTERVAL   1   DAY  "), Some(ci(0, 1, 0)));
    assert_eq!(parse("1 year -1 month"), Some(ci(11, 0, 0)));
    assert_eq!(parse("1.123456789 seconds"), Some(ci(0, 0, 1_123_456)));
    assert_eq!(parse(".5 second"), Some(ci(0, 0, 500_000)));
    assert_eq!(parse("-.5 second"), Some(ci(0, 0, -500_000)));
    assert_eq!(parse("1. second"), Some(ci(0, 0, 1_000_000)));
    assert_eq!(parse("-2147483648 months"), Some(ci(i32::MIN, 0, 0)));
    assert_eq!(parse("9223372036854775807 microseconds"), Some(ci(0, 0, i64::MAX)));
    assert_eq!(parse("\u{0}1\u{b}day\u{1f}"), Some(ci(0, 1, 0)));
    // Java's Unicode lowercase: KELVIN SIGN (U+212A) is `k`.
    assert_eq!(parse("1 wee\u{212A}"), Some(ci(0, 7, 0)));
    assert_eq!(parse("INTERVAL 1 WEE\u{212A}S 2 DAYS"), Some(ci(0, 9, 0)));
    for bad in [
        "", "   ", "abc", "interval", "interval1 day", "1", "day", "1 dayz", "1day", "1 day 2", "1 day,2 hours",
        "1.1234567891 seconds", ". second", "1.5 days", "1 nanosecond", "1 quarter", "1-2", "1 2:03:04",
        "2147483648 months", "178956971 years", "2147483648 days", "306783379 weeks", "2562047789 hours",
        "9223372036855 seconds", "9223372036854775808 microseconds", "-9223372036854775808 microseconds",
        "\u{a0}1 day", "1\u{2028}day", "\u{ff11} day",
        // U+0130 lowercases to `i` and a combining dot, U+017F stays itself, and neither
        // NO-BREAK SPACE nor NEXT LINE is trimmed or a separator.
        "1 m\u{130}nute", "\u{130}nterval 1 day", "1 \u{17F}econd", "1 day\u{212A}", "\u{212A}",
        "1\u{a0}day", "1 day\u{a0}", "1 day\u{85}", "\u{3000}1 day", "1 day \u{e9}", "1 month\u{3a3}",
    ] {
        assert_eq!(parse(bad), None, "{bad:?}");
    }
}

// ---------------------------------------------------------------------------
// 2. Kernel contracts
// ---------------------------------------------------------------------------

#[test]
fn kernels_restore_only_their_exact_contract() {
    let reg = spark_udf_registry();
    let make = |name: &str, payload: Vec<u8>, args: Vec<GooseType>, ret: GooseType, fallible: bool, nullable: bool| {
        ExternalScalarRef {
            id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
            payload,
            argument_types: args,
            return_type: ret,
            volatility: Volatility::Immutable,
            fallibility: if fallible { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable,
            null_handling: NullHandling::Strict,
        }
    };
    let rejects = |label: &str, m: ExternalScalarRef| {
        assert!(reg.restore(&m, "test").is_err(), "{label} must be rejected");
    };

    let mut seven = vec![GooseType::Int32; 6];
    seven.push(GooseType::Decimal(18, 6));
    for ansi in [true, false] {
        let payload = MakeIntervalPayload { ansi }.encode().unwrap();
        let base = make("make_interval", payload, seven.clone(), GooseType::Binary, ansi, !ansi);
        assert!(reg.restore(&base, "test").is_ok(), "ansi={ansi}");
        let mut wrong_secs = seven.clone();
        wrong_secs[6] = GooseType::Decimal(16, 6);
        rejects("seconds type", ExternalScalarRef { argument_types: wrong_secs, ..base.clone() });
        let mut wrong_int = seven.clone();
        wrong_int[0] = GooseType::Int64;
        rejects("years type", ExternalScalarRef { argument_types: wrong_int, ..base.clone() });
        rejects("arity", ExternalScalarRef { argument_types: seven[..6].to_vec(), ..base.clone() });
        rejects("return type", ExternalScalarRef { return_type: GooseType::Utf8, ..base.clone() });
        rejects("nullable", ExternalScalarRef { nullable: ansi, ..base.clone() });
        let flipped = if ansi { Fallibility::Infallible } else { Fallibility::Fallible };
        rejects("fallibility", ExternalScalarRef { fallibility: flipped, ..base.clone() });
        rejects("empty payload", ExternalScalarRef { payload: vec![], ..base.clone() });
        rejects("missing field", ExternalScalarRef { payload: b"{}".to_vec(), ..base.clone() });
        rejects("positional payload", ExternalScalarRef { payload: b"[true]".to_vec(), ..base.clone() });
        rejects("unknown field", ExternalScalarRef { payload: br#"{"ansi":true,"try":true}"#.to_vec(), ..base.clone() });
    }

    for (name, arg, ret, nullable) in [
        ("cast_str_to_calendar_interval", GooseType::Utf8, GooseType::Binary, true),
        ("cast_calendar_interval_to_str", GooseType::Binary, GooseType::Utf8, false),
    ] {
        let base = make(name, vec![], vec![arg.clone()], ret, false, nullable);
        assert!(reg.restore(&base, "test").is_ok(), "{name}");
        rejects("payload", ExternalScalarRef { payload: b"{}".to_vec(), ..base.clone() });
        rejects("argument type", ExternalScalarRef { argument_types: vec![GooseType::Int32], ..base.clone() });
        rejects("arity", ExternalScalarRef { argument_types: vec![arg.clone(), arg], ..base.clone() });
        rejects("return type", ExternalScalarRef { return_type: GooseType::Int64, ..base.clone() });
        rejects("nullable", ExternalScalarRef { nullable: !nullable, ..base.clone() });
        rejects("fallible", ExternalScalarRef { fallibility: Fallibility::Fallible, ..base.clone() });
    }
}

// ---------------------------------------------------------------------------
// 3. make_interval
// ---------------------------------------------------------------------------

#[test]
fn make_interval_values_names_and_nullability() {
    for ansi in [true, false] {
        for (expr, name, text) in [
            ("make_interval()", "make_interval(0, 0, 0, 0, 0, 0, 0.000000)", "0 seconds"),
            ("make_interval(1)", "make_interval(1, 0, 0, 0, 0, 0, 0.000000)", "1 years"),
            ("make_interval(1, 2)", "make_interval(1, 2, 0, 0, 0, 0, 0.000000)", "1 years 2 months"),
            ("make_interval(1, 2, 3)", "make_interval(1, 2, 3, 0, 0, 0, 0.000000)", "1 years 2 months 21 days"),
            ("make_interval(1, 2, 3, 4)", "make_interval(1, 2, 3, 4, 0, 0, 0.000000)", "1 years 2 months 25 days"),
            ("make_interval(1, 2, 3, 4, 5)", "make_interval(1, 2, 3, 4, 5, 0, 0.000000)", "1 years 2 months 25 days 5 hours"),
            (
                "make_interval(1, 2, 3, 4, 5, 6)",
                "make_interval(1, 2, 3, 4, 5, 6, 0.000000)",
                "1 years 2 months 25 days 5 hours 6 minutes",
            ),
            (
                "make_interval(1, 2, 3, 4, 5, 6, 7.008009)",
                "make_interval(1, 2, 3, 4, 5, 6, 7.008009)",
                "1 years 2 months 25 days 5 hours 6 minutes 7.008009 seconds",
            ),
            ("make_interval(-178956970, -8)", "make_interval(-178956970, -8, 0, 0, 0, 0, 0.000000)", "-178956970 years -8 months"),
            ("make_interval(0, 0, 0, 0, 0, 0, -0.5)", "make_interval(0, 0, 0, 0, 0, 0, -0.5)", "-0.5 seconds"),
        ] {
            // ANSI: nullable only when a child is; legacy: always, since an overflow is NULL.
            assert_eq!(one(expr, ansi), (name.to_string(), !ansi, text.to_string()), "ansi={ansi}");
        }
        // Any NULL argument makes the result NULL.
        assert_eq!(one("make_interval(1, NULL)", ansi).1, true);
        assert_eq!(value("make_interval(1, NULL)", ansi), "NULL");
        assert_eq!(value("make_interval(0, 0, 0, 0, 0, 0, CAST(NULL AS DECIMAL(18, 6)))", ansi), "NULL");
        // Non-constant arguments run in the kernel.
        let (_, rows) = connect(
            "SELECT make_interval(CAST(id AS INT), 1 - CAST(id AS INT), 0, 0, 0, 0, CAST(id AS INT) * 1.5) FROM range(3)",
            ansi,
        )
        .unwrap();
        assert_eq!(rows, [["1 months"], ["1 years 1.5 seconds"], ["1 years 11 months 3 seconds"]]);
    }
}

#[test]
fn make_interval_overflow_raises_in_ansi_and_is_null_otherwise() {
    let overflow = [("message", "overflow"), ("alternative", ""), ("config", "\"spark.sql.ansi.enabled\"")];
    for expr in [
        "make_interval(178956971)",
        "make_interval(178956970, 8)",
        "make_interval(-178956970, -9)",
        "make_interval(0, 0, 306783379)",
        "make_interval(0, 0, 306783378, 2)",
    ] {
        assert_spark_error(&format!("SELECT {expr}"), true, "ARITHMETIC_OVERFLOW", "22003", &overflow);
        assert_eq!(one(expr, false).1, true, "{expr}");
        assert_eq!(value(expr, false), "NULL", "{expr}");
    }
    let dynamic = "SELECT make_interval(CAST(id AS INT) + 178956971) FROM range(1)";
    assert_spark_error(dynamic, true, "ARITHMETIC_OVERFLOW", "22003", &overflow);
    assert_eq!(connect(dynamic, false).unwrap().1, [["NULL"]]);

    // The implicit DECIMAL(18, 6) cast of the seconds fails first.
    let wide = "SELECT make_interval(0, 0, 0, 0, 0, 0, 1234567890123456789)";
    let params = [("value", "1234567890123456789"), ("precision", "18"), ("scale", "6")];
    assert_spark_error(wide, true, "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", "22003", &params);
    let (fields, rows) = connect(wide, false).unwrap();
    assert_eq!(fields, [("make_interval(0, 0, 0, 0, 0, 0, 1234567890123456789)".to_string(), true)]);
    assert_eq!(rows, [["NULL"]]);

    // A branch that is never evaluated never raises.
    for ansi in [true, false] {
        assert_eq!(value("IF(false, make_interval(178956971), make_interval(1))", ansi), "1 years");
        assert_eq!(value("coalesce(make_interval(1), make_interval(178956971))", ansi), "1 years");
        assert_eq!(
            value("CASE WHEN 1 = 1 THEN make_interval(2) ELSE make_interval(0, 0, 306783379) END", ansi),
            "2 years"
        );
    }
}

#[test]
fn make_interval_argument_errors_match_spark() {
    for ansi in [true, false] {
        assert_spark_error(
            "SELECT make_interval(1, 2, 3, 4, 5, 6, 7, 8)",
            ansi,
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            "42605",
            &[("functionName", "`make_interval`"), ("expectedNum", "[0, 1, 2, 3, 4, 5, 6, 7]"), ("actualNum", "8")],
        );
        assert_spark_error(
            "SELECT make_interval(true)",
            ansi,
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            "42K09",
            &[
                ("sqlExpr", "\"make_interval(true, 0, 0, 0, 0, 0, 0.000000)\""),
                ("paramIndex", "first"),
                ("inputType", "\"BOOLEAN\""),
                ("requiredType", "\"INT\""),
            ],
        );
        assert_spark_error(
            "SELECT make_interval(1, DATE'2020-01-01')",
            ansi,
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            "42K09",
            &[("paramIndex", "second"), ("inputType", "\"DATE\""), ("requiredType", "\"INT\"")],
        );
        assert_spark_error(
            "SELECT make_interval(1, 2, 3, 4, 5, 6, make_interval(1))",
            ansi,
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            "42K09",
            &[("paramIndex", "7th"), ("inputType", "\"INTERVAL\""), ("requiredType", "\"DECIMAL(18,6)\"")],
        );
    }
}

// ---------------------------------------------------------------------------
// 4. CAST / TRY_CAST
// ---------------------------------------------------------------------------

#[test]
fn string_casts_never_raise_and_print_like_spark() {
    for ansi in [true, false] {
        assert_eq!(
            one("CAST('1 second' AS INTERVAL)", ansi),
            ("CAST(1 second AS INTERVAL)".to_string(), true, "1 seconds".to_string())
        );
        assert_eq!(one("TRY_CAST('abc' AS INTERVAL)", ansi), ("TRY_CAST(abc AS INTERVAL)".to_string(), true, "NULL".to_string()));
        for (text, want) in [
            ("abc", "NULL"),
            ("", "NULL"),
            ("interval", "NULL"),
            ("INTERVAL 1 DAY", "1 days"),
            ("interval1 day", "NULL"),
            ("1 year 2 days 3 hours", "1 years 2 days 3 hours"),
            ("-14 months", "-1 years -2 months"),
            ("1 year -1 month", "11 months"),
            ("1 day -25 hours", "1 days -25 hours"),
            ("100 hours 61 minutes 61.5 seconds", "101 hours 2 minutes 1.5 seconds"),
            ("1.123456789 seconds", "1.123456 seconds"),
            ("1.1234567891 seconds", "NULL"),
            (". second", "NULL"),
            ("0 days", "0 seconds"),
            ("2147483648 months", "NULL"),
            ("-2147483648 months", "-178956970 years -8 months"),
            ("306783379 weeks", "NULL"),
            ("2562047789 hours", "NULL"),
            // Java's Unicode lowercase: KELVIN SIGN (U+212A) is `k`, U+0130 is not `i`.
            ("1 wee\u{212A}", "7 days"),
            ("INTERVAL 1 WEE\u{212A}S 2 DAYS", "9 days"),
            ("1 m\u{130}nute", "NULL"),
            ("1\u{a0}day", "NULL"),
        ] {
            assert_eq!(value(&format!("CAST('{text}' AS INTERVAL)"), ansi), want, "ansi={ansi} {text:?}");
            assert_eq!(value(&format!("TRY_CAST('{text}' AS INTERVAL)"), ansi), want, "ansi={ansi} {text:?}");
        }
        assert_eq!(value("'1 day'::interval", ansi), "1 days");
        assert_eq!(value("CAST(CAST(NULL AS STRING) AS INTERVAL)", ansi), "NULL");
        assert_eq!(value("CAST(NULL AS INTERVAL)", ansi), "NULL");
        assert_eq!(value("CAST(CAST('1 day' AS INTERVAL) AS INTERVAL)", ansi), "1 days");

        // INTERVAL -> STRING keeps the child's nullability, also under TRY_CAST.
        let name = "CAST(make_interval(1, 2, 3, 4, 5, 6, 7.008009) AS STRING)";
        let text = "1 years 2 months 25 days 5 hours 6 minutes 7.008009 seconds";
        assert_eq!(one(name, ansi), (name.to_string(), !ansi, text.to_string()));
        assert_eq!(one("TRY_CAST(make_interval(1) AS STRING)", ansi).1, !ansi);
        assert_eq!(value("CAST(CAST(NULL AS INTERVAL) AS STRING)", ansi), "NULL");
        let (_, rows) = connect(
            "SELECT CAST(CAST(CAST(id AS STRING) || ' years ' || CAST(id * -3 AS STRING) || ' days' AS INTERVAL) AS STRING) \
             FROM range(3)",
            ansi,
        )
        .unwrap();
        assert_eq!(rows, [["0 seconds"], ["1 years -3 days"], ["2 years -6 days"]]);
    }
}

#[test]
fn other_cast_pairs_are_analysis_errors() {
    for ansi in [true, false] {
        for (sql, expr, src, target) in [
            ("SELECT CAST(1 AS INTERVAL)", "CAST(1 AS INTERVAL)", "INT", "INTERVAL"),
            ("SELECT TRY_CAST(1 AS INTERVAL)", "TRY_CAST(1 AS INTERVAL)", "INT", "INTERVAL"),
            ("SELECT CAST(1.5D AS INTERVAL)", "CAST(1.5 AS INTERVAL)", "DOUBLE", "INTERVAL"),
            ("SELECT CAST(true AS INTERVAL)", "CAST(true AS INTERVAL)", "BOOLEAN", "INTERVAL"),
            ("SELECT CAST(DATE'2020-01-01' AS INTERVAL)", "CAST(DATE '2020-01-01' AS INTERVAL)", "DATE", "INTERVAL"),
            ("SELECT CAST(X'00' AS INTERVAL)", "CAST(X'00' AS INTERVAL)", "BINARY", "INTERVAL"),
            ("SELECT CAST(INTERVAL '1' DAY AS INTERVAL)", "CAST(INTERVAL '1' DAY AS INTERVAL)", "INTERVAL DAY", "INTERVAL"),
            ("SELECT CAST(CAST(NULL AS INT) AS INTERVAL)", "CAST(CAST(NULL AS INT) AS INTERVAL)", "INT", "INTERVAL"),
            (
                "SELECT CAST(make_interval(1) AS INT)",
                "CAST(make_interval(1, 0, 0, 0, 0, 0, 0.000000) AS INT)",
                "INTERVAL",
                "INT",
            ),
            (
                "SELECT TRY_CAST(make_interval(1) AS BIGINT)",
                "TRY_CAST(make_interval(1, 0, 0, 0, 0, 0, 0.000000) AS BIGINT)",
                "INTERVAL",
                "BIGINT",
            ),
            (
                "SELECT CAST(make_interval(1) AS BINARY)",
                "CAST(make_interval(1, 0, 0, 0, 0, 0, 0.000000) AS BINARY)",
                "INTERVAL",
                "BINARY",
            ),
            (
                "SELECT CAST(make_interval(1) AS INTERVAL YEAR)",
                "CAST(make_interval(1, 0, 0, 0, 0, 0, 0.000000) AS INTERVAL YEAR)",
                "INTERVAL",
                "INTERVAL YEAR",
            ),
            (
                "SELECT CAST(make_interval(1) AS TIMESTAMP)",
                "CAST(make_interval(1, 0, 0, 0, 0, 0, 0.000000) AS TIMESTAMP)",
                "INTERVAL",
                "TIMESTAMP",
            ),
        ] {
            assert_spark_error(
                sql,
                ansi,
                "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                "42K09",
                &[
                    ("sqlExpr", &format!("\"{expr}\"")),
                    ("srcType", &format!("\"{src}\"")),
                    ("targetType", &format!("\"{target}\"")),
                ],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Proven pass-through shapes
// ---------------------------------------------------------------------------

#[test]
fn pass_through_shapes_keep_the_value() {
    for ansi in [true, false] {
        let rows = |sql: &str| connect(sql, ansi).unwrap_or_else(|e| panic!("ansi={ansi} {sql}: {e}")).1;
        assert_eq!(
            rows("SELECT x FROM VALUES (make_interval(1)), (CAST('2 days' AS INTERVAL)), (NULL) t(x)"),
            [["1 years"], ["2 days"], ["NULL"]]
        );
        assert_eq!(rows("WITH c AS (SELECT make_interval(1) x) SELECT x FROM c"), [["1 years"]]);
        assert_eq!(rows("SELECT (SELECT make_interval(1))"), [["1 years"]]);
        assert_eq!(rows("SELECT * FROM (SELECT make_interval(1, 2) a, true b)"), [["1 years 2 months", "true"]]);
        assert_eq!(rows("SELECT x FROM (SELECT make_interval(1) x) WHERE x IS NOT NULL"), [["1 years"]]);
        assert_eq!(rows("SELECT x FROM (SELECT make_interval(1) x, 1 k) ORDER BY k"), [["1 years"]]);
        assert_eq!(
            rows("SELECT a.x, b.y FROM (SELECT make_interval(1) x, 1 k) a JOIN (SELECT make_interval(2) y, 1 k) b ON a.k = b.k"),
            [["1 years", "2 years"]]
        );
        assert_eq!(
            rows("SELECT typeof(make_interval(1)), typeof(CAST('1 day' AS INTERVAL)), typeof(CAST(NULL AS INTERVAL))"),
            [["interval", "interval", "interval"]]
        );
        assert_eq!(
            rows("SELECT CAST('1 day' AS INTERVAL) IS NULL, CAST('x' AS INTERVAL) IS NULL, make_interval(1) IS NOT NULL"),
            [["false", "true", "true"]]
        );
        assert_eq!(
            rows("SELECT CASE WHEN id = 0 THEN make_interval(1) WHEN id = 1 THEN CAST('2 days' AS INTERVAL) END FROM range(3)"),
            [["1 years"], ["2 days"], ["NULL"]]
        );
        assert_eq!(rows("SELECT IF(id = 0, make_interval(CAST(id AS INT) + 1), NULL) FROM range(2)"), [["1 years"], ["NULL"]]);
        assert_eq!(
            rows("SELECT coalesce(CAST(NULL AS INTERVAL), CAST(NULL AS INTERVAL), CAST('1 hour' AS INTERVAL))"),
            [["1 hours"]]
        );
        assert_eq!(
            rows("SELECT nvl(make_interval(1), make_interval(2)), nvl2(1, make_interval(1), make_interval(2)), ifnull(CAST(NULL AS INTERVAL), make_interval(3))"),
            [["1 years", "1 years", "3 years"]]
        );
        // Mixed branch types are an analysis error in both modes, never a string coercion.
        for sql in [
            "SELECT coalesce(make_interval(1), '1 day')",
            "SELECT IF(true, make_interval(1), INTERVAL '1' YEAR)",
            "SELECT CASE WHEN id = 0 THEN make_interval(1) ELSE 1 END FROM range(2)",
        ] {
            assert_spark_error(sql, ansi, "DATATYPE_MISMATCH.DATA_DIFF_TYPES", "42K09", &[]);
        }
        // Spark's default (non-legacy) interval literals stay ANSI intervals.
        assert_spark_error("SELECT INTERVAL '1 year 2 days 3 hours'", ansi, "_LEGACY_ERROR_TEMP_0029", "", &[]);
    }
}

// ---------------------------------------------------------------------------
// 6. Fail-closed boundary
// ---------------------------------------------------------------------------

#[test]
fn everything_unproven_is_refused_as_a_type() {
    for sql in [
        // Comparisons and ordering (Spark: INVALID_ORDERING_TYPE).
        "SELECT make_interval(1) = make_interval(1)",
        "SELECT make_interval(1) < make_interval(2)",
        "SELECT make_interval(1) <=> make_interval(2)",
        "SELECT make_interval(1) IN (make_interval(1))",
        "SELECT make_interval(1) BETWEEN make_interval(1) AND make_interval(2)",
        "SELECT nullif(make_interval(1), make_interval(1))",
        "SELECT greatest(make_interval(1), make_interval(2))",
        "SELECT x FROM VALUES (make_interval(1)), (make_interval(2)) t(x) ORDER BY x",
        // Grouping, DISTINCT, aggregates and set operations.
        "SELECT x, count(*) FROM VALUES (make_interval(1)), (make_interval(1)) t(x) GROUP BY x",
        "SELECT x, k FROM (SELECT make_interval(1) x, 1 k) GROUP BY x, k",
        "SELECT DISTINCT x FROM VALUES (make_interval(1)), (make_interval(1)) t(x)",
        "SELECT count(x) FROM VALUES (make_interval(1)) t(x)",
        "SELECT count(DISTINCT x) FROM VALUES (make_interval(1)) t(x)",
        "SELECT min(x) FROM VALUES (make_interval(1)) t(x)",
        "SELECT first(x) FROM VALUES (make_interval(1)) t(x)",
        "SELECT sum(x) FROM VALUES (make_interval(1)) t(x)",
        "SELECT k, any_value(x) FROM (SELECT make_interval(1) x, 1 k) GROUP BY k",
        "SELECT x FROM VALUES (make_interval(1)) t(x) UNION SELECT make_interval(1)",
        "SELECT x FROM VALUES (make_interval(1)) t(x) UNION ALL SELECT make_interval(1)",
        "SELECT x FROM VALUES (make_interval(1)) t(x) INTERSECT SELECT make_interval(1)",
        "SELECT x FROM VALUES (make_interval(1)) t(x) EXCEPT SELECT make_interval(2)",
        // Join keys.
        "SELECT a.x FROM (SELECT make_interval(1) x) a JOIN (SELECT make_interval(1) x) b ON a.x = b.x",
        "SELECT a.x FROM (SELECT make_interval(1) x) a JOIN (SELECT make_interval(1) x) b USING (x)",
        "SELECT x FROM (SELECT make_interval(1) x) NATURAL JOIN (SELECT make_interval(1) x)",
        // Arithmetic.
        "SELECT make_interval(1) + make_interval(1)",
        "SELECT -make_interval(1)",
        "SELECT make_interval(1) * 2",
        "SELECT DATE'2020-01-01' + make_interval(1)",
        "SELECT abs(make_interval(1))",
        // Complex containers and schemas.
        "SELECT array(make_interval(1))",
        "SELECT struct(make_interval(1))",
        "SELECT named_struct('a', make_interval(1))",
        "SELECT map(1, make_interval(1))",
        "SELECT map(make_interval(1), 1)",
        "SELECT to_json(struct(make_interval(1) AS a))",
        "SELECT from_json('{\"a\":\"1 days\"}', 'a interval')",
        "SELECT CAST(array('1 day') AS ARRAY<INTERVAL>)",
        // Functions that would read the carrier as plain BINARY.
        "SELECT concat(make_interval(1), 'x')",
        "SELECT make_interval(1) || 'x'",
        "SELECT length(make_interval(1))",
        "SELECT hex(make_interval(1))",
        // Implicit casts to STRING: Spark has one under ANSI only, and it is not bound.
        "SELECT concat_ws(',', make_interval(1))",
        "SELECT concat_ws(',', 'a', make_interval(1))",
        "SELECT elt(1, make_interval(1))",
        "SELECT elt(2, 'a', make_interval(1))",
        "SELECT lag('x', 1, make_interval(1)) OVER (ORDER BY id) FROM range(2)",
        "SELECT lead('x', 1, make_interval(1)) OVER (ORDER BY id) FROM range(2)",
        // A sort that the final plan no longer holds: an unused CTE and a `typeof` argument.
        "WITH bad AS (SELECT make_interval(1) AS x ORDER BY x) SELECT 1",
        "SELECT typeof((SELECT make_interval(1) AS x ORDER BY x))",
        "SELECT x FROM (SELECT make_interval(1) AS x ORDER BY 1)",
        // Higher-order functions over an interval array.
        "SELECT transform(array(make_interval(1)), x -> x)",
    ] {
        assert_refused(sql);
    }
    // The bare type is not a sort key.
    assert!(!crate::types::is_orderable_type(&crate::ir::DataType::CalendarInterval));
}

/// A Connect typed NULL never passes a scalar binder, so literal binding refuses a complex
/// type that holds a calendar interval before the output converter meets it.
#[test]
fn connect_typed_null_of_a_complex_interval_type_is_refused() {
    use crate::pb::{self, data_type as dt, expression};
    let ty = |kind| pb::DataType { kind: Some(kind) };
    let interval = || ty(dt::Kind::CalendarInterval(Default::default()));
    let string = || ty(dt::Kind::String(Default::default()));
    let analyze = |data_type: pb::DataType| {
        let null = pb::Expression {
            expr_type: Some(expression::ExprType::Literal(expression::Literal {
                literal_type: Some(expression::literal::LiteralType::Null(data_type.clone())),
                data_type: Some(data_type),
            })),
            ..Default::default()
        };
        let one_row = pb::Relation {
            rel_type: Some(pb::relation::RelType::Range(pb::Range {
                start: Some(0),
                end: 1,
                step: 1,
                num_partitions: None,
            })),
            ..Default::default()
        };
        let project = pb::Relation {
            rel_type: Some(pb::relation::RelType::Project(Box::new(pb::Project {
                input: Some(Box::new(one_row)),
                expressions: vec![null],
            }))),
            ..Default::default()
        };
        let plan = crate::from_proto::plan_with_default(&project, "parquet").expect("decode");
        let snap = crate::logical::Snapshot { settings: crate::default_conf(), now: 1_700_000_000_000_000 };
        crate::analyze::analyze(plan, &snap, &crate::sources::EvidenceMap::new()).map(|_| ())
    };
    let array = ty(dt::Kind::Array(Box::new(dt::Array {
        element_type: Some(Box::new(interval())),
        contains_null: true,
        type_variation_reference: 0,
    })));
    let structure = ty(dt::Kind::Struct(dt::Struct {
        fields: vec![dt::StructField {
            name: "a".into(),
            data_type: Some(interval()),
            nullable: true,
            metadata: None,
        }],
        type_variation_reference: 0,
    }));
    let map = ty(dt::Kind::Map(Box::new(dt::Map {
        key_type: Some(Box::new(string())),
        value_type: Some(Box::new(interval())),
        value_contains_null: true,
        type_variation_reference: 0,
    })));
    for (name, data_type) in [("array", array), ("struct", structure), ("map", map)] {
        let status = analyze(data_type).expect_err(name);
        assert_eq!(status.message(), "UNIMPLEMENTED [U-type]: INTERVAL inside complex types", "{name}");
    }
    // The bare typed NULL stays a value.
    analyze(interval()).expect("NULL of INTERVAL");
}

// ---------------------------------------------------------------------------
// 7. Arrow Interval(MonthDayNano) output
// ---------------------------------------------------------------------------

#[test]
fn arrow_output_is_month_day_nano_and_overflow_is_structured() {
    let batches = crate::read::tests::run("SELECT make_interval(1, 2, 3, 4, 5, 6, 7.5) x, CAST(NULL AS INTERVAL) n", &[]).unwrap();
    let schema = batches[0].schema();
    for f in schema.fields() {
        assert_eq!(f.data_type(), &ArrowType::Interval(IntervalUnit::MonthDayNano));
    }
    let v = batches[0].column(0).as_primitive::<IntervalMonthDayNanoType>().value(0);
    assert_eq!((v.months, v.days, v.nanoseconds), (14, 25, (5 * HOUR + 6 * 60_000_000 + 7_500_000) * 1000));
    assert!(batches[0].column(1).is_null(0));

    // The largest microseconds Arrow can carry as nanoseconds, and one past it.
    let max = CalendarInterval::MAX_ARROW_MICROS;
    for ansi in [true, false] {
        assert_eq!(
            value(&format!("CAST('{max} microseconds' AS INTERVAL)"), ansi),
            ci(0, 0, max).to_string()
        );
        // A literal past the range is refused at plan time (interval.sql block 73) ...
        for sql in [
            "SELECT make_interval(1, 2, 3, 4, 0, 0, 123456789012.123456)".to_string(),
            format!("SELECT CAST('{} microseconds' AS INTERVAL)", max + 1),
            format!("SELECT CAST('-{} microseconds' AS INTERVAL)", max + 1),
            "SELECT x FROM VALUES (make_interval(0, 0, 0, 0, 0, 0, 123456789012.123456)) t(x)".to_string(),
        ] {
            assert_refused(&sql);
        }
        // ... while the same value is fine as long as it never reaches Arrow ...
        assert_eq!(
            value("CAST(make_interval(1, 2, 3, 4, 0, 0, 123456789012.123456) AS STRING)", ansi),
            "1 years 2 months 25 days 34293552 hours 30 minutes 12.123456 seconds"
        );
        assert_eq!(value("make_interval(0, 0, 0, 0, 0, 0, 123456789012.123456) IS NULL", ansi), "false");
        // ... and a value only known at run time raises Spark's Arrow writer error, which the
        // output converter must not rewrite to INTERNAL_ERROR.
        assert_spark_error(
            "SELECT make_interval(0, 0, 0, 0, CAST(id AS INT) + 2147483647, 2147483647, 999999999999.999999) FROM range(1)",
            ansi,
            "DATETIME_OVERFLOW",
            "22008",
            &[(
                "operation",
                "write the interval value 2461052818 hours 53 minutes 39.999999 seconds as Arrow \
                 IntervalMonthDayNano nanoseconds (the microseconds component must be in \
                 +/-(Long.MaxValue / 1000), roughly +/-292 years)",
            )],
        );
    }
}

// ---------------------------------------------------------------------------
// 8. Live side-by-side stock Apache Spark 4.3.0 parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn calendar_interval_live_pyspark_4_3_0_parity() {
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
import sys
sys.path.insert(0, sys.argv[2])
import golden
import runner
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession

# Schema (name, type, nullability) and every value must match.
value_queries = [
    "SELECT make_interval()",
    "SELECT make_interval(1), make_interval(1, 2), make_interval(1, 2, 3), make_interval(1, 2, 3, 4)",
    "SELECT make_interval(1, 2, 3, 4, 5), make_interval(1, 2, 3, 4, 5, 6), make_interval(1, 2, 3, 4, 5, 6, 7.008009)",
    "SELECT make_interval(-1, -2, -3, -4, -5, -6, -7.5), make_interval(0, 14, 0, 0, 25, 61, 61.000001)",
    "SELECT make_interval(-178956970, -8), make_interval(0, 0, 306783378, 1), make_interval(1, NULL)",
    "SELECT make_interval('1', 2, 3S, 4Y), make_interval(0, 0, 0, 0, 0, 0, '1.5')",
    "SELECT make_interval(CAST(id AS INT), 1 - CAST(id AS INT), 0, 0, 0, 0, CAST(id AS INT) * 1.5) FROM range(3)",
    "SELECT IF(false, make_interval(178956971), make_interval(1)), coalesce(make_interval(1), make_interval(178956971))",
    "SELECT CAST('1 second' AS INTERVAL), TRY_CAST('abc' AS INTERVAL), TRY_CAST('1 day' AS INTERVAL), CAST('abc' AS INTERVAL)",
    "SELECT CAST('' AS INTERVAL), CAST('interval' AS INTERVAL), CAST('INTERVAL 1 DAY' AS INTERVAL), CAST('interval1 day' AS INTERVAL)",
    "SELECT CAST('1 year 2 months 3 weeks 4 days 5 hours 6 minutes 7.5 seconds 8 milliseconds 9 microseconds' AS INTERVAL)",
    "SELECT CAST('-14 months' AS INTERVAL), CAST('1 year -1 month' AS INTERVAL), CAST('1 day -25 hours' AS INTERVAL)",
    "SELECT CAST('1.123456789 seconds' AS INTERVAL), CAST('1.1234567891 seconds' AS INTERVAL), CAST('.5 second' AS INTERVAL)",
    "SELECT CAST('1. second' AS INTERVAL), CAST('. second' AS INTERVAL), CAST('1.5 days' AS INTERVAL), CAST('+ 1 day - 2 hours' AS INTERVAL)",
    "SELECT CAST('2147483647 months' AS INTERVAL), CAST('2147483648 months' AS INTERVAL), CAST('-2147483648 months' AS INTERVAL)",
    "SELECT CAST('306783378 weeks' AS INTERVAL), CAST('306783379 weeks' AS INTERVAL), CAST('2147483648 days' AS INTERVAL)",
    "SELECT CAST('2562047789 hours' AS INTERVAL), CAST('9223372036855 seconds' AS INTERVAL), CAST('1 nanosecond' AS INTERVAL)",
    "SELECT CAST('0 days' AS INTERVAL), CAST('-0 days' AS INTERVAL), CAST('1 DAY 2 HOURS' AS INTERVAL), CAST('1day' AS INTERVAL)",
    "SELECT CAST(NULL AS INTERVAL), CAST(CAST(NULL AS STRING) AS INTERVAL), '1 day'::interval",
    # Java's Unicode lowercase: KELVIN SIGN is 'k'; U+0130, U+017F and NO-BREAK SPACE match nothing.
    "SELECT CAST('1 wee\u212a' AS INTERVAL), TRY_CAST('INTERVAL 1 WEE\u212aS 2 DAYS' AS INTERVAL), CAST('1 day\u212a' AS INTERVAL)",
    "SELECT CAST('1 m\u0130nute' AS INTERVAL), TRY_CAST('1 \u017fecond' AS INTERVAL), CAST('\u0130nterval 1 day' AS INTERVAL)",
    "SELECT CAST('1\u00a0day' AS INTERVAL), TRY_CAST('1 day\u00a0' AS INTERVAL), CAST('1 day\u0085' AS INTERVAL), CAST('\u30001 day' AS INTERVAL)",
    "SELECT CAST(v AS INTERVAL), TRY_CAST(v AS INTERVAL) FROM VALUES ('1 wee\u212a'), ('1 WEE\u212a'), ('1 m\u0130nute'), ('1\u00a0day') t(v)",
    "SELECT CAST(CAST(id AS STRING) || ' days' AS INTERVAL) FROM range(2)",
    "SELECT CAST(make_interval(1, 2, 3, 4, 5, 6, 7.008009) AS STRING), TRY_CAST(make_interval(1) AS STRING), CAST(CAST(NULL AS INTERVAL) AS STRING)",
    "SELECT CAST(make_interval(1, 2, 3, 4, 0, 0, 123456789012.123456) AS STRING), make_interval(0, 0, 0, 0, 2147483647, 2147483647, 999999999999.999999) IS NULL",
    "SELECT typeof(make_interval(1)), make_interval(1) IS NULL, CAST('x' AS INTERVAL) IS NOT NULL",
    "SELECT x FROM VALUES (make_interval(1)), (CAST('2 days' AS INTERVAL)), (NULL) t(x)",
    "WITH c AS (SELECT make_interval(1) x) SELECT x FROM c",
    "SELECT * FROM (SELECT make_interval(1, 2) a, 1 b)",
    "SELECT CASE WHEN id = 0 THEN make_interval(1) WHEN id = 1 THEN CAST('2 days' AS INTERVAL) END FROM range(3)",
    "SELECT nvl(make_interval(1), make_interval(2)), nvl2(1, make_interval(1), make_interval(2)), ifnull(CAST(NULL AS INTERVAL), make_interval(3))",
]

# Implicit narrowing casts of the arguments; Goose refuses them with ANSI off.
ansi_value_queries = [
    "SELECT make_interval(1, 2L), make_interval(1.9, 2.5D), make_interval(1.5BD)",
    "SELECT make_interval(id), make_interval(0, 0, 0, 0, 0, 0, id * 1.5) FROM range(2)",
]

# Legacy mode returns NULL where ANSI raises.
ansi_error_queries = [
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT make_interval(178956971)"),
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT make_interval(178956970, 8)"),
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT make_interval(-178956970, -9)"),
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT make_interval(0, 0, 306783379)"),
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT make_interval(0, 0, 306783378, 2)"),
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT make_interval(CAST(id AS INT) + 178956971) FROM range(1)"),
    ("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", "22003", "SELECT make_interval(0, 0, 0, 0, 0, 0, 1234567890123456789)"),
]

# Analysis errors are the same in both modes, with every message parameter.
error_queries = [
    ("WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "42605", "SELECT make_interval(1, 2, 3, 4, 5, 6, 7, 8)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT make_interval(true)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT make_interval(1, DATE'2020-01-01')"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT make_interval(1, 2, 3, 4, 5, 6, X'00')"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT make_interval(1, 2, INTERVAL '1' DAY)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT make_interval(1, 2, 3, 4, 5, 6, make_interval(1))"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(1 AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT TRY_CAST(1 AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(1.5D AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(true AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(DATE'2020-01-01' AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(X'00' AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(INTERVAL '1' DAY AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(CAST(NULL AS INT) AS INTERVAL)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(make_interval(1) AS INT)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT TRY_CAST(make_interval(1) AS BIGINT)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(make_interval(1) AS BINARY)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(make_interval(1) AS INTERVAL YEAR)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(make_interval(1) AS TIMESTAMP)"),
    ("_LEGACY_ERROR_TEMP_0029", None, "SELECT INTERVAL '1 year 2 days 3 hours'"),
]

# Mixed branch types: the condition matches; `sqlExpr` is not reproduced.
condition_queries = [
    ("DATATYPE_MISMATCH.DATA_DIFF_TYPES", "42K09", "SELECT coalesce(make_interval(1), '1 day')"),
    ("DATATYPE_MISMATCH.DATA_DIFF_TYPES", "42K09", "SELECT IF(true, make_interval(1), INTERVAL '1' YEAR)"),
    ("DATATYPE_MISMATCH.DATA_DIFF_TYPES", "42K09", "SELECT CASE WHEN id = 0 THEN make_interval(1) ELSE 1 END FROM range(2)"),
]

def spark_error_info(spark_session, query):
    try:
        spark_session.sql(query)._jdf.queryExecution().executedPlan().executeCollect()
    except Exception as exc:
        return {"condition": exc.getCondition(), "sql_state": exc.getSqlState(),
                "parameters": dict(exc.getMessageParameters() or {}), "exception": type(exc).__name__}
    raise AssertionError(f"Stock Spark 4.3.0 unexpectedly succeeded for: {query}")

def goose_error_info(query):
    try:
        session.sql(query)._to_table()
    except Exception as exc:
        info = runner.error(exc)
        info["parameters"] = dict(exc.getMessageParameters() or {})
        return info
    raise AssertionError(f"Goose unexpectedly succeeded for: {query}")

def text(value, typ):
    if value is None:
        return None
    if typ == "interval":
        return golden.hive(value, typ)
    return str(value).lower() if isinstance(value, bool) else str(value)

def check_values(q, tag):
    o_df = spark.sql(q)
    exp_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in o_df.schema.fields]
    names = [f"c{i}" for i in range(len(exp_fields))]
    # Spark's own toString, so the expectation never passes through Arrow.
    exp_rows = [list(r) for r in o_df.toDF(*names).selectExpr(*[f"CAST({n} AS STRING)" for n in names]).collect()]
    g_tbl, g_schema = session.sql(q)._to_table()
    got_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in g_schema.fields]
    assert got_fields == exp_fields, f"{tag} schema mismatch for {q}\n  got={got_fields}\n  exp={exp_fields}"
    # extract_arrow_table insists on Arrow Interval(MonthDayNano) with whole microseconds.
    got_rows = [[text(v, f[1]) for v, f in zip(row, got_fields)]
                for row in runner.extract_arrow_table(g_tbl, g_schema)]
    assert got_rows == exp_rows, f"{tag} values mismatch for {q}\n  got={got_rows}\n  exp={exp_rows}"

spark = (
    ClassicSparkSession.builder.master("local[1]")
    .appName("goose-calendar-interval-oracle")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("OFF")
session = ConnectSparkSession.builder.remote(sys.argv[1]).getOrCreate()

try:
    for ansi in ("true", "false"):
        tag = f"[ansi={ansi}]"
        spark.conf.set("spark.sql.ansi.enabled", ansi)
        session.conf.set("spark.sql.ansi.enabled", ansi)
        for q in value_queries + (ansi_value_queries if ansi == "true" else []):
            check_values(q, tag)
        for cond, state, q in ansi_error_queries:
            if ansi == "false":
                check_values(q, tag)
                continue
            s_err, g_err = spark_error_info(spark, q), goose_error_info(q)
            assert (s_err["condition"], s_err["sql_state"]) == (cond, state), f"{tag} {q}: spark={s_err}"
            for key in ("condition", "sql_state", "exception", "parameters"):
                assert g_err[key] == s_err[key], f"{tag} {q} {key}: goose={g_err} spark={s_err}"
        for cond, state, q in error_queries + condition_queries:
            s_err, g_err = spark_error_info(spark, q), goose_error_info(q)
            assert (s_err["condition"], s_err["sql_state"]) == (cond, state), f"{tag} {q}: spark={s_err}"
            keys = ("condition", "sql_state", "exception") + (("parameters",) if (cond, state, q) in error_queries else ())
            for key in keys:
                assert g_err[key] == s_err[key], f"{tag} {q} {key}: goose={g_err} spark={s_err}"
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

    // The server may already be gone; shutdown is then a no-op.
    let _ = tx.send(());
    srv_handle.await.expect("join server");

    assert!(
        output.status.success(),
        "PySpark calendar interval parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
