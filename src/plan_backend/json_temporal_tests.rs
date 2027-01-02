//! Spark 4.3.0 verification suite for `to_json` and `from_json` over `TIME(0..9)` and the
//! ANSI year-month and day-time intervals.
//!
//! Covers:
//! 1. Embedded value tests recorded from Spark 4.3.0, and the fail-closed boundaries.
//! 2. Direct kernel tests for values SQL cannot build: unaligned and extreme intervals.
//! 3. `restore()` payload validation of the new schema nodes and the `timeFormat` option.
//! 4. Live side-by-side stock Apache Spark 4.3.0 parity tests.

use goose_function::{DriverContext, EvalContext, FunctionId, ScalarBatch};
use goose_types::DataType as GooseType;
use goose_variant::VariantBuilder;
use goose_vector::{FlatVector, QueryDeadline, VariantVectorBuilder, Vector};

use super::json_window_tests::{assert_live_pyspark_parity, first_str, run_embedded};
use crate::spark_kernels::{
    FromJsonPayload, JsonScannerOpts, JsonTypeNode, KERNEL_VERSION, SPARK_NAMESPACE, ToJsonPayload,
    spark_udf_registry,
};

fn value(sql: &str) -> Option<String> {
    let (_, batches) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
    first_str(&batches, 0)
}

/// `from_json` results are checked through `to_json`, which keeps NULL fields visible here.
fn read(json: &str, schema: &str, options: &str) -> Option<String> {
    let options = if options.is_empty() { String::new() } else { format!(", map({options})") };
    let json = json.replace('\'', "''");
    value(&format!(
        "SELECT to_json(from_json('{json}', '{schema}'{options}), map('ignoreNullFields', 'false'))"
    ))
}

// ---------------------------------------------------------------------------
// 1. Embedded value tests and fail-closed boundaries
// ---------------------------------------------------------------------------

#[test]
fn to_json_writes_time_with_the_fraction_formatter_or_a_pattern() {
    for (sql, want) in [
        // Without `timeFormat`, and with exactly `HH:mm:ss`, the fraction is printed without
        // trailing zeros whatever the declared precision is.
        ("SELECT to_json(named_struct('t', TIME'14:30:45.120000'))", r#"{"t":"14:30:45.12"}"#),
        ("SELECT to_json(named_struct('t', TIME'14:30:45'))", r#"{"t":"14:30:45"}"#),
        (
            "SELECT to_json(named_struct('t', CAST(TIME'14:30:45.123456789' AS TIME(9))))",
            r#"{"t":"14:30:45.123456789"}"#,
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss'))",
            r#"{"t":"14:30:45.12"}"#,
        ),
        // Any other pattern formats like `date_format` on a TIME.
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH-mm-ss.SSSSSS'))",
            r#"{"t":"14-30-45.120000"}"#,
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss.SSSSSSSSS'))",
            r#"{"t":"14:30:45.120000000"}"#,
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'hh:mm a'))",
            r#"{"t":"02:30 PM"}"#,
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'H:m:s.S'))",
            r#"{"t":"14:30:45.1"}"#,
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss[.SSS]'))",
            r#"{"t":"14:30:45.120"}"#,
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss '))",
            r#"{"t":"14:30:45 "}"#,
        ),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', ''))", r#"{"t":""}"#),
        (
            "SELECT to_json(array(TIME'00:00:00', TIME'12:00:00', TIME'23:59:59.999999'), map('timeFormat', 'kk KK hh a'))",
            r#"["24 00 12 AM","12 00 12 PM","23 11 11 PM"]"#,
        ),
        // A pattern text is JSON-escaped like any other string.
        (
            r#"SELECT to_json(array(TIME'01:02:03'), map('timeFormat', 'HH''"''mm'))"#,
            r#"["01\"02"]"#,
        ),
        // `pretty` and `ignoreNullFields` treat a TIME like any other scalar.
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12', 'n', CAST(NULL AS TIME), 'a', array(TIME'01:00:00', NULL), 'm', map('k', CAST(NULL AS TIME))), map('pretty', 'true'))",
            "{\n  \"t\" : \"14:30:45.12\",\n  \"a\" : [ \"01:00:00\", null ],\n  \"m\" : {\n    \"k\" : null\n  }\n}",
        ),
        (
            "SELECT to_json(named_struct('t', TIME'14:30:45.12', 'n', CAST(NULL AS TIME), 'm', map('k', CAST(NULL AS TIME))), map('ignoreNullFields', 'false'))",
            r#"{"t":"14:30:45.12","n":null,"m":{"k":null}}"#,
        ),
        // A pattern naming a field no TIME has only matters once a TIME value is written.
        (
            "SELECT to_json(named_struct('t', CAST(NULL AS TIME)), map('timeFormat', 'yyyy-MM-dd'))",
            "{}",
        ),
        ("SELECT to_json(array(1), map('timeFormat', 'HH:mm:ss XXX'))", "[1]"),
    ] {
        assert_eq!(value(sql).as_deref(), Some(want), "{sql}");
    }
}

#[test]
fn to_json_writes_ansi_interval_literals_and_raw_map_keys() {
    for (sql, want) in [
        (
            "SELECT to_json(named_struct('a', interval '1-2' year to month, 'b', interval '-14' month, 'c', interval '3' year))",
            r#"{"a":"INTERVAL '1-2' YEAR TO MONTH","b":"INTERVAL '-14' MONTH","c":"INTERVAL '3' YEAR"}"#,
        ),
        (
            "SELECT to_json(named_struct('d', interval '-1 02:03:04.5' day to second, 'e', interval '26' hour, 'f', interval '-0.000001' second))",
            r#"{"d":"INTERVAL '-1 02:03:04.5' DAY TO SECOND","e":"INTERVAL '26' HOUR","f":"INTERVAL '-00.000001' SECOND"}"#,
        ),
        (
            "SELECT to_json(named_struct('a', interval '1 02' day to hour, 'b', interval '90' minute, 'c', interval '1:30' hour to minute, 'd', interval '1:30:01.25' hour to second, 'e', interval '30:01' minute to second, 'f', interval '100 02:10' day to minute))",
            r#"{"a":"INTERVAL '1 02' DAY TO HOUR","b":"INTERVAL '90' MINUTE","c":"INTERVAL '01:30' HOUR TO MINUTE","d":"INTERVAL '01:30:01.25' HOUR TO SECOND","e":"INTERVAL '30:01' MINUTE TO SECOND","f":"INTERVAL '100 02:10' DAY TO MINUTE"}"#,
        ),
        // The full range of both families.
        (
            "SELECT to_json(array(make_ym_interval(178956970, 7), -make_ym_interval(178956970, 7) - interval '1' month))",
            r#"["INTERVAL '178956970-7' YEAR TO MONTH","INTERVAL '-178956970-8' YEAR TO MONTH"]"#,
        ),
        (
            "SELECT to_json(array(make_dt_interval(106751991, 4, 0, 54.775807)))",
            r#"["INTERVAL '106751991 04:00:54.775807' DAY TO SECOND"]"#,
        ),
        (
            "SELECT to_json(named_struct('i', CAST(NULL AS INTERVAL DAY), 'a', array(interval '1' day, NULL)), map('pretty', 'true', 'ignoreNullFields', 'false'))",
            "{\n  \"i\" : null,\n  \"a\" : [ \"INTERVAL '1' DAY\", null ]\n}",
        ),
        (
            "SELECT to_json(named_struct('s', s)) FROM (SELECT sum(i) AS s FROM VALUES (interval '1' day), (interval '2' day) t(i))",
            r#"{"s":"INTERVAL '3' DAY"}"#,
        ),
        ("SELECT to_json(named_struct('i', interval '1' day + interval '2' hour))", r#"{"i":"INTERVAL '1 02' DAY TO HOUR"}"#),
        ("SELECT to_json(array(interval '1-2' year to month))", r#"["INTERVAL '1-2' YEAR TO MONTH"]"#),
        // A map key is the Catalyst value: nanoseconds, months or microseconds. `timeFormat`
        // applies to values only.
        ("SELECT to_json(map(time '01:02:03', 1))", r#"{"3723000000000":1}"#),
        ("SELECT to_json(map(TIME'00:00:01', 1))", r#"{"1000000000":1}"#),
        ("SELECT to_json(map(interval '1-2' year to month, 1))", r#"{"14":1}"#),
        ("SELECT to_json(map(interval '-1-2' year to month, 1))", r#"{"-14":1}"#),
        ("SELECT to_json(map(interval '1 02' day to hour, TIME'01:00:00'))", r#"{"93600000000":"01:00:00"}"#),
        (
            "SELECT to_json(map(TIME'00:00:01', TIME'00:00:01'), map('timeFormat', 'HH-mm'))",
            r#"{"1000000000":"00-00"}"#,
        ),
    ] {
        assert_eq!(value(sql).as_deref(), Some(want), "{sql}");
    }
}

#[test]
fn from_json_reads_time_strings() {
    for (json, schema, options, want) in [
        // Without `timeFormat` a string is read like `CAST(... AS TIME)`.
        (r#"{"t":"14:30:45"}"#, "t TIME(0)", "", r#"{"t":"14:30:45"}"#),
        (r#"{"t":"14:30:45.123"}"#, "t TIME(3)", "", r#"{"t":"14:30:45.123"}"#),
        (r#"{"t":"14:30:45.5"}"#, "t TIME(3)", "", r#"{"t":"14:30:45.5"}"#),
        (r#"{"t":"14:30:45.123456"}"#, "t TIME", "", r#"{"t":"14:30:45.123456"}"#),
        (r#"{"t":"14:30:45.123456789"}"#, "t TIME(9)", "", r#"{"t":"14:30:45.123456789"}"#),
        // Digits past the ninth are dropped by the cast itself.
        (r#"{"t":"14:30:45.1234567891"}"#, "t TIME(9)", "", r#"{"t":"14:30:45.123456789"}"#),
        (r#"{"t":" 14:30:45 "}"#, "t TIME", "", r#"{"t":"14:30:45"}"#),
        (r#"{"t":"2:3:4"}"#, "t TIME", "", r#"{"t":"02:03:04"}"#),
        (r#"{"t":"T14:30"}"#, "t TIME", "", r#"{"t":"14:30:00"}"#),
        (r#"{"t":"1:02 PM"}"#, "t TIME", "", r#"{"t":"13:02:00"}"#),
        (r#"{"t1":"09:00:00","t2":"17:30:00"}"#, "t1 TIME, t2 TIME", "", r#"{"t1":"09:00:00","t2":"17:30:00"}"#),
        // Unreadable text, the empty string and every non-string token are a NULL field.
        (r#"{"t":"25:00:00"}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":"invalid"}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":""}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":null}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":14}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":1.5}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":true}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":{"a":1}}"#, "t TIME", "", r#"{"t":null}"#),
        (r#"{"t":[1]}"#, "t TIME", "", r#"{"t":null}"#),
        // A failed field keeps its siblings and fills the corrupt-record column.
        (
            r#"{"t":14,"a":1}"#,
            "t TIME, a INT, _corrupt_record STRING",
            "",
            r#"{"t":null,"a":1,"_corrupt_record":"{\"t\":14,\"a\":1}"}"#,
        ),
        (
            r#"{"t":"25:00:00","a":1}"#,
            "t TIME, a INT, _corrupt_record STRING",
            "",
            r#"{"t":null,"a":1,"_corrupt_record":"{\"t\":\"25:00:00\",\"a\":1}"}"#,
        ),
        (
            r#"{"t":"","a":1}"#,
            "t TIME, a INT, _corrupt_record STRING",
            "",
            r#"{"t":null,"a":1,"_corrupt_record":"{\"t\":\"\",\"a\":1}"}"#,
        ),
        (
            r#"{"t":"01:02:03","a":1}"#,
            "t TIME, a INT, _corrupt_record STRING",
            "",
            r#"{"t":"01:02:03","a":1,"_corrupt_record":null}"#,
        ),
        // A failed element fails its ARRAY or MAP; a STRUCT element keeps its other fields.
        (r#"{"t":["14:30:45","bad"]}"#, "t ARRAY<TIME>", "", r#"{"t":null}"#),
        (r#"{"t":["14:30:45",null]}"#, "t ARRAY<TIME>", "", r#"{"t":["14:30:45",null]}"#),
        (r#"{"t":{"a":"14:30:45","b":"bad"}}"#, "t MAP<STRING, TIME>", "", r#"{"t":null}"#),
        (r#"{"t":{"a":"14:30:45"}}"#, "t MAP<STRING, TIME>", "", r#"{"t":{"a":"14:30:45"}}"#),
        (r#"[{"t":"01:02:03"},{"t":"x"}]"#, "ARRAY<STRUCT<t: TIME(3)>>", "", r#"[{"t":"01:02:03"},{"t":null}]"#),
        // A `timeFormat` is a strict pattern, `HH:mm:ss` included: no fraction, no short fields.
        (r#"{"t":"14:30:45"}"#, "t TIME", "'timeFormat', 'HH:mm:ss'", r#"{"t":"14:30:45"}"#),
        (r#"{"t":"14:30:45.5"}"#, "t TIME", "'timeFormat', 'HH:mm:ss'", r#"{"t":null}"#),
        (r#"{"t":"2:3:4"}"#, "t TIME", "'timeFormat', 'HH:mm:ss'", r#"{"t":null}"#),
        (r#"{"t":"14-30-45.123456"}"#, "t TIME(6)", "'timeFormat', 'HH-mm-ss.SSSSSS'", r#"{"t":"14:30:45.123456"}"#),
        (r#"{"t":"14:30:45.5"}"#, "t TIME", "'timeFormat', 'HH:mm:ss.SSS'", r#"{"t":"14:30:45.5"}"#),
        (r#"{"t":"14:30:45.500"}"#, "t TIME", "'timeFormat', 'HH:mm:ss.SSS'", r#"{"t":"14:30:45.5"}"#),
        (r#"{"t":"14:30:45.5001"}"#, "t TIME", "'timeFormat', 'HH:mm:ss.SSS'", r#"{"t":null}"#),
        (r#"{"t":"14:30:45"}"#, "t TIME(0)", "'timeFormat', 'HH:mm:ss[.SSS]'", r#"{"t":"14:30:45"}"#),
        (r#"{"t":"14:30:45.123"}"#, "t TIME(3)", "'TIMEFORMAT', 'HH:mm:ss[.SSS]'", r#"{"t":"14:30:45.123"}"#),
        (r#"{"t":"02:30:45 PM"}"#, "t TIME", "'timeFormat', 'hh:mm:ss a'", r#"{"t":"14:30:45"}"#),
        (r#"{"t":"14"}"#, "t TIME(0)", "'timeFormat', 'HH'", r#"{"t":"14:00:00"}"#),
        (r#"{"t":"1430"}"#, "t TIME(0)", "'timeFormat', 'HHmm'", r#"{"t":"14:30:00"}"#),
        (r#"{"t":"14:30:45"}"#, "t TIME(0)", "'timeFormat', ''", r#"{"t":null}"#),
        // A pattern Java rejects fails every TIME string, and only TIME strings.
        (r#"{"t":"14:30:45"}"#, "t TIME", "'timeFormat', 'B'", r#"{"t":null}"#),
        (r#"{"t":"14:30:45"}"#, "t TIME", "'timeFormat', 'YYYY'", r#"{"t":null}"#),
        (r#"{"t":"14:30:45"}"#, "t TIME", "'timeFormat', 'HH:mm:ss.SSSSSSSSSS'", r#"{"t":null}"#),
        (
            r#"{"t":"x"}"#,
            "t TIME(0), _corrupt_record STRING",
            "'timeFormat', 'B'",
            r#"{"t":null,"_corrupt_record":"{\"t\":\"x\"}"}"#,
        ),
        (r#"{"a":1}"#, "a INT", "'timeFormat', 'B'", r#"{"a":1}"#),
        // The formatter is not built for an empty string or a non-string token.
        (r#"{"t":""}"#, "t TIME", "'timeFormat', 'yyyy HH:mm:ss'", r#"{"t":null}"#),
        (r#"{"t":1}"#, "t TIME", "'timeFormat', 'yyyy HH:mm:ss'", r#"{"t":null}"#),
    ] {
        assert_eq!(read(json, schema, options).as_deref(), Some(want), "{json} as {schema} with [{options}]");
    }
    // The physical value and type, not only its JSON rendering.
    for (sql, want) in [
        (r#"SELECT CAST(from_json('{"t":"14:30:45.12"}', 't TIME(2)').t AS STRING)"#, "14:30:45.12"),
        (r#"SELECT CAST(from_json('{"t":"14:30:45.12"}', 't TIME(2)').t + interval '1' hour AS STRING)"#, "15:30:45.12"),
        (r#"SELECT typeof(from_json('{"t":"1"}', 't TIME'))"#, "struct<t:time(6)>"),
        (r#"SELECT typeof(from_json('{"t":"1"}', 't TIME(0), m MAP<STRING, TIME(9)>'))"#, "struct<t:time(0),m:map<string,time(9)>>"),
    ] {
        assert_eq!(value(sql).as_deref(), Some(want), "{sql}");
    }
}

#[test]
fn from_json_reads_ansi_interval_strings() {
    for (json, schema, want) in [
        // A bare value in the shape of the declared qualifier, or the whole ANSI literal.
        (r#"{"a":"1-2"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":"INTERVAL '1-2' YEAR TO MONTH"}"#),
        (r#"{"a":"INTERVAL '1-2' YEAR TO MONTH"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":"INTERVAL '1-2' YEAR TO MONTH"}"#),
        (r#"{"a":"interval -'1-2' year to month"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":"INTERVAL '-1-2' YEAR TO MONTH"}"#),
        (r#"{"a":"-1-2"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":"INTERVAL '-1-2' YEAR TO MONTH"}"#),
        (r#"{"a":" 1-2 "}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":"INTERVAL '1-2' YEAR TO MONTH"}"#),
        (r#"{"a":"1"}"#, "a INTERVAL YEAR", r#"{"a":"INTERVAL '1' YEAR"}"#),
        (r#"{"a":"14"}"#, "a INTERVAL MONTH", r#"{"a":"INTERVAL '14' MONTH"}"#),
        (r#"{"a":"1"}"#, "a INTERVAL DAY", r#"{"a":"INTERVAL '1' DAY"}"#),
        (r#"{"a":"1 02"}"#, "a INTERVAL DAY TO HOUR", r#"{"a":"INTERVAL '1 02' DAY TO HOUR"}"#),
        (r#"{"a":"1 02:03"}"#, "a INTERVAL DAY TO MINUTE", r#"{"a":"INTERVAL '1 02:03' DAY TO MINUTE"}"#),
        (r#"{"a":"1 02:03:04.5"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":"INTERVAL '1 02:03:04.5' DAY TO SECOND"}"#),
        (r#"{"a":"26"}"#, "a INTERVAL HOUR", r#"{"a":"INTERVAL '26' HOUR"}"#),
        (r#"{"a":"01:30"}"#, "a INTERVAL HOUR TO MINUTE", r#"{"a":"INTERVAL '01:30' HOUR TO MINUTE"}"#),
        (r#"{"a":"01:30:01.25"}"#, "a INTERVAL HOUR TO SECOND", r#"{"a":"INTERVAL '01:30:01.25' HOUR TO SECOND"}"#),
        (r#"{"a":"90"}"#, "a INTERVAL MINUTE", r#"{"a":"INTERVAL '90' MINUTE"}"#),
        (r#"{"a":"30:01"}"#, "a INTERVAL MINUTE TO SECOND", r#"{"a":"INTERVAL '30:01' MINUTE TO SECOND"}"#),
        (r#"{"a":"1.5"}"#, "a INTERVAL SECOND", r#"{"a":"INTERVAL '01.5' SECOND"}"#),
        (r#"{"a":"INTERVAL '1 02:03:04.5' DAY TO SECOND"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":"INTERVAL '1 02:03:04.5' DAY TO SECOND"}"#),
        // Up to nine fractional digits, truncated toward zero to microseconds.
        (r#"{"a":"-1 02:03:04.123456789"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":"INTERVAL '-1 02:03:04.123456' DAY TO SECOND"}"#),
        (r#"{"a":"1 02:03:04.1234567891"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":null}"#),
        // The full range of both families.
        (r#"{"a":"-178956970-8"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":"INTERVAL '-178956970-8' YEAR TO MONTH"}"#),
        (r#"{"a":"178956970-8"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":null}"#),
        (r#"{"a":"178956971-0"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":null}"#),
        (r#"{"a":"106751991 04:00:54.775807"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":"INTERVAL '106751991 04:00:54.775807' DAY TO SECOND"}"#),
        (r#"{"a":"-106751991 04:00:54.775808"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":"INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND"}"#),
        // ISO-8601 durations, another qualifier's shape or literal, and non-string tokens.
        (r#"{"a":"P1Y2M"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":null}"#),
        (r#"{"a":"PT1H"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":null}"#),
        (r#"{"a":"1-2"}"#, "a INTERVAL YEAR", r#"{"a":null}"#),
        (r#"{"a":"1-2"}"#, "a INTERVAL MONTH", r#"{"a":null}"#),
        (r#"{"a":"INTERVAL '14' MONTH"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":null}"#),
        (r#"{"a":"INTERVAL '1' DAY"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":null}"#),
        (r#"{"a":"1 02:03:04.5"}"#, "a INTERVAL DAY", r#"{"a":null}"#),
        (r#"{"a":null,"b":1}"#, "a INTERVAL YEAR, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":null}"#),
        (r#"{"a":"","b":1}"#, "a INTERVAL YEAR, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":\"\",\"b\":1}"}"#),
        (r#"{"a":"x","b":1}"#, "a INTERVAL YEAR, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":\"x\",\"b\":1}"}"#),
        (r#"{"a":1,"b":1}"#, "a INTERVAL YEAR, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":1,\"b\":1}"}"#),
        (r#"{"a":"","b":1}"#, "a INTERVAL DAY, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":\"\",\"b\":1}"}"#),
        (r#"{"a":true,"b":1}"#, "a INTERVAL DAY, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":true,\"b\":1}"}"#),
        (r#"{"a":[1],"b":1}"#, "a INTERVAL DAY, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":[1],\"b\":1}"}"#),
        (r#"{"a":{"x":1},"b":1}"#, "a INTERVAL DAY, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":{\"x\":1},\"b\":1}"}"#),
        // Containers.
        (r#"{"a":["1","x"]}"#, "a ARRAY<INTERVAL DAY>", r#"{"a":null}"#),
        (r#"{"a":{"k":"1-2"}}"#, "a MAP<STRING, INTERVAL YEAR TO MONTH>", r#"{"a":{"k":"INTERVAL '1-2' YEAR TO MONTH"}}"#),
        (r#"[{"a":"1"},{"a":"x"}]"#, "ARRAY<STRUCT<a: INTERVAL HOUR>>", r#"[{"a":"INTERVAL '01' HOUR"},{"a":null}]"#),
        (r#"{"k":"1-0"}"#, "MAP<STRING, INTERVAL YEAR TO MONTH>", r#"{"k":"INTERVAL '1-0' YEAR TO MONTH"}"#),
    ] {
        assert_eq!(read(json, schema, "").as_deref(), Some(want), "{json} as {schema}");
    }
    // A MAP root with a failed value is a NULL map.
    assert_eq!(value(r#"SELECT to_json(from_json('{"k":"x"}', 'MAP<STRING, INTERVAL DAY>'))"#), None);
    assert_eq!(value(r#"SELECT to_json(from_json('{"k":"1"}', 'MAP<STRING, INTERVAL YEAR TO MONTH>'))"#), None);
    // The physical value, not only its JSON rendering.
    for (sql, want) in [
        (r#"SELECT CAST(from_json('{"a":"1 02"}', 'a INTERVAL DAY TO HOUR').a + interval '1' hour AS STRING)"#, "INTERVAL '1 03' DAY TO HOUR"),
        (r#"SELECT CAST(from_json('{"a":"1-2"}', 'a INTERVAL YEAR TO MONTH').a * 2 AS STRING)"#, "INTERVAL '2-4' YEAR TO MONTH"),
        (r#"SELECT typeof(from_json('{"a":"1"}', 'a INTERVAL DAY, b INTERVAL HOUR TO SECOND, c INTERVAL MONTH'))"#, "struct<a:interval day,b:interval hour to second,c:interval month>"),
    ] {
        assert_eq!(value(sql).as_deref(), Some(want), "{sql}");
    }
}

#[test]
fn json_temporal_analysis_errors_match_spark() {
    for (sql, condition) in [
        (r#"SELECT from_json('{"a":"x"}', 'MAP<TIME, INT>')"#, "DATATYPE_MISMATCH.INVALID_JSON_MAP_KEY_TYPE"),
        (r#"SELECT from_json('{"a":"x"}', 'MAP<INTERVAL DAY, INT>')"#, "DATATYPE_MISMATCH.INVALID_JSON_MAP_KEY_TYPE"),
        (r#"SELECT from_json('{"a":"x"}', 'a MAP<INTERVAL YEAR TO MONTH, INT>')"#, "DATATYPE_MISMATCH.INVALID_JSON_MAP_KEY_TYPE"),
        (r#"SELECT from_json('{"a":"x"}', 'a TIME(10)')"#, "PARSE_SYNTAX_ERROR"),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'B'))", "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HHH'))", "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'aa'))", "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'n'))", "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
        ("SELECT to_json(array(TIME'01:00:00'), map('timeFormat', 'YYYY'))", "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
        ("SELECT to_json(array(TIME'01:00:00'), map('timeFormat', 'HH:mm:ss.SSSSSSSSSS'))", "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
    ] {
        let err = run_embedded(sql, &[]).err().unwrap_or_else(|| panic!("`{sql}` must fail"));
        assert!(err.contains(condition), "`{sql}` expected {condition}, got {err}");
    }
    // Reading a TIME needs the TIME type; writing a TIME literal does not.
    let off = [("spark.sql.timeType.enabled", "false")];
    let err = run_embedded(r#"SELECT from_json('{"t":"01:02:03"}', 't TIME')"#, &off).expect_err("TIME disabled");
    assert!(err.contains("UNSUPPORTED_TIME_TYPE"), "{err}");
    // The write formatter is built with the first non-NULL row, so a NULL input hides it.
    let sql = "SELECT to_json(IF(id > 5, named_struct('t', TIME'01:00:00'), NULL), map('timeFormat', 'B')) FROM range(1)";
    assert_eq!(value(sql), None);
}

#[test]
fn json_temporal_fail_closed_boundaries() {
    for (sql, code) in [
        // Spark stores the fractional digits a TIME string has beyond its declared precision,
        // leaving a value the type cannot hold.
        (r#"SELECT from_json('{"t":"14:30:45.123456"}', 't TIME(0)')"#, "U-json-value"),
        (r#"SELECT from_json('{"t":"14:30:45.1234567"}', 't TIME')"#, "U-json-value"),
        (r#"SELECT from_json('{"t":"14:30:45.12"}', 't TIME(1)')"#, "U-json-value"),
        (r#"SELECT from_json('{"t":["14:30:45","14:30:45.5"]}', 't ARRAY<TIME(0)>')"#, "U-json-value"),
        (
            r#"SELECT from_json('{"t":"14:30:45.123"}', 't TIME(2)', map('timeFormat', 'HH:mm:ss.SSS'))"#,
            "U-json-value",
        ),
        // Java reads and writes a TIME through patterns with fields a TIME does not have.
        (
            r#"SELECT from_json('{"t":"2020 14:30:45"}', 't TIME', map('timeFormat', 'yyyy HH:mm:ss'))"#,
            "U-datetime-pattern",
        ),
        (
            r#"SELECT from_json('{"t":"14:30:45 Z"}', 't TIME', map('timeFormat', 'HH:mm:ss X'))"#,
            "U-datetime-pattern",
        ),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'yyyy-MM-dd'))", "U-datetime-pattern"),
        ("SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss XXX'))", "U-datetime-pattern"),
        ("SELECT to_json(array(TIME'14:30:45.12'), map('timeFormat', 'HH:mm[ yyyy]'))", "U-datetime-pattern"),
        // Spark's interval cast accepts these by accident: a `|` read as a sign, a
        // single-field value whose multiplication wraps, and a sign lost below one second.
        (r#"SELECT from_json('{"a":"|1"}', 'a INTERVAL MONTH')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":" |1-2"}', 'a INTERVAL YEAR TO MONTH')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"INTERVAL ''|1'' MONTH"}', 'a INTERVAL MONTH')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"interval |''-1 02'' day to hour"}', 'a INTERVAL DAY TO HOUR')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"INTERVAL |''|1.5'' SECOND"}', 'a INTERVAL SECOND')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"|106751992"}', 'a INTERVAL DAY')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"106751992"}', 'a INTERVAL DAY')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"2562047789"}', 'a INTERVAL HOUR')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"153722867281"}', 'a INTERVAL MINUTE')"#, "U-json-value"),
        // `INTERVAL YEAR` wraps only once the value times twelve passes BIGINT: Spark reads
        // the second of these as eight months.
        (r#"SELECT from_json('{"a":"768614336404564651"}', 'a INTERVAL YEAR')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"1537228672809129302"}', 'a INTERVAL YEAR')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"INTERVAL -''1537228672809129302'' YEAR"}', 'a INTERVAL YEAR')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"|1537228672809129302"}', 'a INTERVAL YEAR')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"-0.5"}', 'a INTERVAL SECOND')"#, "U-json-value"),
        (r#"SELECT from_json('{"a":"INTERVAL ''-0.5'' SECOND"}', 'a INTERVAL SECOND')"#, "U-json-value"),
        // A calendar INTERVAL has no ANSI qualifier.
        (r#"SELECT from_json('{"i":"1"}', 'i INTERVAL')"#, "U-type"),
        (r#"SELECT from_json('{"i":"1"}', 'a ARRAY<INTERVAL>')"#, "U-type"),
        // Options that stay unsupported do so for the new types as well.
        ("SELECT to_json(map(TIME'00:00:01', 1), map('sortKeys', 'true'))", "U-json-option"),
        (r#"SELECT from_json('{"t":"01:02:03"}', 't TIME', map('mode', 'FAILFAST'))"#, "U-json-option"),
        (r#"SELECT from_json('{"a":"1"}', 'a INTERVAL DAY', map('mode', 'FAILFAST'))"#, "U-json-option"),
    ] {
        let err = run_embedded(sql, &[]).err().unwrap_or_else(|| panic!("`{sql}` must be refused"));
        assert!(err.contains(&format!("[{code}]")), "`{sql}` expected {code}, got {err}");
    }
    // The values next to each refused one are read.
    for (json, schema, want) in [
        (r#"{"a":"-1.5"}"#, "a INTERVAL SECOND", r#"{"a":"INTERVAL '-01.5' SECOND"}"#),
        (r#"{"a":"-0"}"#, "a INTERVAL SECOND", r#"{"a":"INTERVAL '00' SECOND"}"#),
        (r#"{"a":"106751991"}"#, "a INTERVAL DAY", r#"{"a":"INTERVAL '106751991' DAY"}"#),
        (r#"{"a":"-0 00:00:00.5"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":"INTERVAL '-0 00:00:00.5' DAY TO SECOND"}"#),
        // `INTERVAL MONTH` is range-checked without a multiplication, and so is an
        // `INTERVAL YEAR` whose month count still fits BIGINT: ordinary conversion failures.
        (r#"{"a":"2147483647"}"#, "a INTERVAL MONTH", r#"{"a":"INTERVAL '2147483647' MONTH"}"#),
        (r#"{"a":"2147483648","b":1}"#, "a INTERVAL MONTH, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":\"2147483648\",\"b\":1}"}"#),
        (r#"{"a":"-2147483649"}"#, "a INTERVAL MONTH", r#"{"a":null}"#),
        (r#"{"a":"99999999999999999999"}"#, "a INTERVAL MONTH", r#"{"a":null}"#),
        (r#"{"a":"INTERVAL '2147483648' MONTH"}"#, "a INTERVAL MONTH", r#"{"a":null}"#),
        (r#"{"a":"178956970"}"#, "a INTERVAL YEAR", r#"{"a":"INTERVAL '178956970' YEAR"}"#),
        (r#"{"a":"178956971","b":1}"#, "a INTERVAL YEAR, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":\"178956971\",\"b\":1}"}"#),
        (r#"{"a":"768614336404564650"}"#, "a INTERVAL YEAR", r#"{"a":null}"#),
        (r#"{"a":"99999999999999999999"}"#, "a INTERVAL YEAR", r#"{"a":null}"#),
        // A `|` that is not in a sign position is ordinary invalid text.
        (r#"{"a":"foo|bar","b":1}"#, "a INTERVAL MONTH, b INT, _corrupt_record STRING", r#"{"a":null,"b":1,"_corrupt_record":"{\"a\":\"foo|bar\",\"b\":1}"}"#),
        (r#"{"a":"1|2"}"#, "a INTERVAL YEAR TO MONTH", r#"{"a":null}"#),
        (r#"{"a":"1|"}"#, "a INTERVAL DAY", r#"{"a":null}"#),
        (r#"{"a":"||1"}"#, "a INTERVAL DAY", r#"{"a":null}"#),
        (r#"{"a":"1 02:03|04"}"#, "a INTERVAL DAY TO SECOND", r#"{"a":null}"#),
        (r#"{"a":"INTERVAL '1' |DAY"}"#, "a INTERVAL DAY", r#"{"a":null}"#),
        // Digits past the declared precision that are all zero leave the value representable.
        (r#"{"t":"14:30:45.100"}"#, "t TIME(1)", r#"{"t":"14:30:45.1"}"#),
        (r#"{"t":"14:30:45.123000"}"#, "t TIME(3)", r#"{"t":"14:30:45.123"}"#),
    ] {
        assert_eq!(read(json, schema, "").as_deref(), Some(want), "{json} as {schema}");
    }
}

/// The struct read from the raw JSON literal `json`, with `c` telling whether the corrupt
/// record column holds the input.
fn read_raw(json: &str, schema: &str, options: &str) -> Result<Option<String>, String> {
    let sql = format!(
        "SELECT to_json(named_struct('v', s.v, 'a', s.a, 'c', s._corrupt_record = j), map('ignoreNullFields', 'false')) \
         FROM (SELECT from_json(j, '{schema}, a INT, _corrupt_record STRING', map({options})) AS s, j FROM VALUES (r'{json}') t(j))"
    );
    run_embedded(&sql, &[]).map(|(_, batches)| first_str(&batches, 0))
}

#[test]
fn from_json_pattern_text_keeps_an_unpaired_surrogate_apart_from_a_question_mark() {
    let time = ("v TIME", "'timeFormat', 'HH?mm'");
    // A real `?` matches the pattern literal.
    assert_eq!(
        read_raw(r#"{"v":"12?34","a":1}"#, time.0, time.1).unwrap().as_deref(),
        Some(r#"{"v":"12:34:00","a":1,"c":null}"#)
    );
    // A surrogate pair is one character the literal does not match.
    assert_eq!(
        read_raw(r#"{"v":"12\uD83D\uDE0034","a":1}"#, time.0, time.1).unwrap().as_deref(),
        Some(r#"{"v":null,"a":1,"c":true}"#)
    );
    // An unpaired surrogate is no `?` in Java; decoded here it would read as 12:34.
    for json in [r#"{"v":"12\uD80034","a":1}"#, r#"{"v":"12\uDC0034","a":1}"#, r#"{"v":"\uD800","a":1}"#] {
        let err = read_raw(json, time.0, time.1).expect_err(json);
        assert!(err.contains("[U-json-value]"), "{json}: {err}");
    }
    // The other pattern options read their text the same way.
    for (json, schema, options) in [
        (r#"{"v":"2020\uD80001","a":1}"#, "v DATE", "'dateFormat', 'yyyy?MM'"),
        (r#"{"v":"2020\uD80001","a":1}"#, "v TIMESTAMP", "'timestampFormat', 'yyyy?MM'"),
        (r#"{"v":"2020\uD80001","a":1}"#, "v TIMESTAMP_NTZ", "'timestampNTZFormat', 'yyyy?MM'"),
    ] {
        let err = read_raw(json, schema, options).expect_err(json);
        assert!(err.contains("[U-json-value]"), "{schema}: {err}");
    }
    assert_eq!(
        read_raw(r#"{"v":"2020?01","a":1}"#, "v DATE", "'dateFormat', 'yyyy?MM'").unwrap().as_deref(),
        Some(r#"{"v":"2020-01-01","a":1,"c":null}"#)
    );
    // Without a pattern, and under a pattern Java rejects, the string simply fails to convert.
    for options in ["'timeZone', 'UTC'", "'timeFormat', 'B'"] {
        assert_eq!(
            read_raw(r#"{"v":"12\uD80034","a":1}"#, "v TIME", options).unwrap().as_deref(),
            Some(r#"{"v":null,"a":1,"c":true}"#),
            "{options}"
        );
    }
    // An earlier string with an unpaired surrogate does not taint the next one.
    assert_eq!(
        value(r#"SELECT CAST(from_json(r'{"s":"\uD800","t":"12?34"}', 's STRING, t TIME', map('timeFormat', 'HH?mm')).t AS STRING)"#).as_deref(),
        Some("12:34:00")
    );
}

#[test]
fn from_json_time_format_with_a_fraction_and_a_quote_is_refused() {
    // Spark splits such a pattern on its quotes: `HH:mm:ss.SSS''` reads `12:34:56.123` and
    // not `12:34:56.123'`. Both directions are refused, wherever the `S` stands.
    for (json, pattern) in [
        (r#"{"t":"12:34:56.123"}"#, "HH:mm:ss.SSS''''"),
        (r#"{"t":"12:34:56.123''"}"#, "HH:mm:ss.SSS''''"),
        (r#"{"t":"12:34:56.123"}"#, "HH:mm:ss.SSS"),
        (r#"{"t":"12h34.5"}"#, "HH''h''mm.S"),
        (r#"{"t":"12S34"}"#, "HH''S''mm"),
    ] {
        let sql = format!("SELECT from_json('{json}', 't TIME(3)', map('timeFormat', '{pattern}'))");
        let refused = pattern.contains('\'');
        match run_embedded(&sql, &[]) {
            Err(err) => assert!(refused && err.contains("[U-datetime-pattern]"), "`{sql}`: {err}"),
            Ok(_) => assert!(!refused, "`{sql}` must be refused"),
        }
    }
    // The refusal comes before the pattern is compiled, so it also covers an unclosed quote
    // and a line break after the fraction field.
    for (json, pattern) in [
        (r#"{"t":"12:34:56.123"}"#, "HH:mm:ss.SSS''"),
        (r#"{"t":"12:34:56.123"}"#, "HH:mm:ss.SSS''abc"),
        (r#"{"t":"12:34:56.123\\n!"}"#, r"HH:mm:ss.SSS\n!"),
        (r#"{"t":"12:34:56.123\\r!"}"#, r"HH:mm:ss.SSS\r!"),
    ] {
        let sql = format!("SELECT from_json('{json}', 't TIME(3)', map('timeFormat', '{pattern}'))");
        let err = run_embedded(&sql, &[]).expect_err(&sql);
        assert!(err.contains("[U-datetime-pattern]"), "`{sql}`: {err}");
    }
    // Nothing is refused before a non-empty TIME string is read, a quote without a fraction
    // field parses, and writing takes both.
    for (sql, want) in [
        (r#"SELECT to_json(from_json('{"t":""}', 't TIME(3)', map('timeFormat', 'HH:mm:ss.SSS''''')), map('ignoreNullFields', 'false'))"#, r#"{"t":null}"#),
        (r#"SELECT to_json(from_json('{"t":"12h34''"}', 't TIME(3)', map('timeFormat', 'HH''h''mm''''')))"#, r#"{"t":"12:34:00"}"#),
        (r#"SELECT to_json(named_struct('t', TIME'12:34:56.123'), map('timeFormat', 'HH:mm:ss.SSS'''''))"#, r#"{"t":"12:34:56.123'"}"#),
    ] {
        assert_eq!(value(sql).as_deref(), Some(want), "{sql}");
    }
}

// ---------------------------------------------------------------------------
// 2. Direct kernel tests
// ---------------------------------------------------------------------------

fn scalar_ref(name: &str, arg: GooseType, ret: GooseType, payload: Vec<u8>) -> goose_ir::ExternalScalarRef {
    goose_ir::ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
        payload,
        argument_types: vec![arg],
        return_type: ret,
        volatility: goose_ir::Volatility::Immutable,
        fallibility: goose_ir::Fallibility::Fallible,
        nullable: true,
        null_handling: goose_ir::NullHandling::Strict,
    }
}

fn to_json_payload(ty: JsonTypeNode, time_format: Option<&str>) -> ToJsonPayload {
    ToJsonPayload {
        ty,
        tz: "UTC".into(),
        ignore_null_fields: true,
        date_format: None,
        timestamp_format: None,
        timestamp_ntz_format: None,
        time_format: time_format.map(str::to_owned),
        pretty: false,
        escape_non_ascii: false,
    }
}

fn from_json_payload(schema: JsonTypeNode, time_format: Option<&str>) -> FromJsonPayload {
    FromJsonPayload {
        schema,
        tz: "UTC".into(),
        date_format: None,
        timestamp_format: None,
        timestamp_ntz_format: None,
        time_format: time_format.map(str::to_owned),
        corrupt_col: Some("_corrupt_record".into()),
        scanner: JsonScannerOpts::spark_json_default(),
        now_micros: 0,
        unsupported_mode: None,
        corrupt_type_error: None,
    }
}

/// Runs the `to_json` kernel over the one-element array `[raw]` typed `ARRAY<ty>`, or over
/// the one-entry map `{raw: raw}` typed `MAP<ty, ty>`.
fn to_json_raw(ty: JsonTypeNode, raw: i64, as_map: bool) -> Result<String, String> {
    if as_map {
        to_json_entry(ty.clone(), raw, ty, raw)
    } else {
        to_json_root(JsonTypeNode::Array(Box::new(ty)), &[raw])
    }
}

/// Runs the `to_json` kernel over the one-entry map `{key: value}` typed `MAP<key_ty, value_ty>`.
fn to_json_entry(key_ty: JsonTypeNode, key: i64, value_ty: JsonTypeNode, value: i64) -> Result<String, String> {
    to_json_root(JsonTypeNode::Map(Box::new(key_ty), Box::new(value_ty)), &[key, value])
}

/// `items` is the one element of an ARRAY root, or the key and the value of a MAP root's entry.
fn to_json_root(root: JsonTypeNode, items: &[i64]) -> Result<String, String> {
    let as_map = matches!(root, JsonTypeNode::Map(..));
    let payload = to_json_payload(root, None).encode().unwrap();
    let bound = spark_udf_registry()
        .restore(&scalar_ref("to_json", GooseType::Variant, GooseType::Utf8, payload), "test")
        .map_err(|e| format!("{e:?}"))?;
    let mut value = VariantBuilder::new();
    value.begin_array();
    if as_map {
        value.begin_array();
    }
    for item in items {
        value.add_i64(*item);
    }
    if as_map {
        value.end_array().unwrap();
    }
    value.end_array().unwrap();
    let mut column = VariantVectorBuilder::try_with_capacity(1).unwrap();
    column.try_append_builder(&mut value).unwrap();
    let args = [Vector::Flat(column.try_finish().unwrap())];
    let never_cancel = || false;
    let ctx = EvalContext::new(&never_cancel, QueryDeadline::after_ms(None));
    let mut state = bound.create_state(&DriverContext::new(0)).map_err(|e| format!("{e:?}"))?;
    match state.invoke(&ScalarBatch::new(&args, 1), &ctx).map_err(|e| format!("{e:?}"))? {
        Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) => Ok(views[0].as_str(&buffers).to_owned()),
        other => panic!("unexpected to_json output {other:?}"),
    }
}

/// `IntervalUtils.toDayTimeIntervalString(micros, ANSI_STYLE, start, end)` of Spark 4.3.0 for
/// every qualifier in `(start, end)` order: `(0,0) (0,1) (0,2) (0,3) (1,1) (1,2) (1,3) (2,2)
/// (2,3) (3,3)`. Most of these values are not aligned to their qualifier.
const SPARK_DT_STRINGS: &[(i64, [&str; 10])] = &[
    (
        i64::MIN,
        [
            "INTERVAL '-106751991' DAY",
            "INTERVAL '-106751991 04' DAY TO HOUR",
            "INTERVAL '-106751991 04:00' DAY TO MINUTE",
            "INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND",
            "INTERVAL '-2562047788' HOUR",
            "INTERVAL '-2562047788:00' HOUR TO MINUTE",
            "INTERVAL '-2562047788:00:54.775808' HOUR TO SECOND",
            "INTERVAL '-153722867280' MINUTE",
            "INTERVAL '-153722867280:54.775808' MINUTE TO SECOND",
            "INTERVAL '-9223372036854.775808' SECOND",
        ],
    ),
    (
        -1,
        [
            "INTERVAL '-0' DAY",
            "INTERVAL '-0 00' DAY TO HOUR",
            "INTERVAL '-0 00:00' DAY TO MINUTE",
            "INTERVAL '-0 00:00:00.000001' DAY TO SECOND",
            "INTERVAL '-00' HOUR",
            "INTERVAL '-00:00' HOUR TO MINUTE",
            "INTERVAL '-00:00:00.000001' HOUR TO SECOND",
            "INTERVAL '-00' MINUTE",
            "INTERVAL '-00:00.000001' MINUTE TO SECOND",
            "INTERVAL '-00.000001' SECOND",
        ],
    ),
    (
        -86_399_999_999,
        [
            "INTERVAL '-0' DAY",
            "INTERVAL '-0 23' DAY TO HOUR",
            "INTERVAL '-0 23:59' DAY TO MINUTE",
            "INTERVAL '-0 23:59:59.999999' DAY TO SECOND",
            "INTERVAL '-23' HOUR",
            "INTERVAL '-23:59' HOUR TO MINUTE",
            "INTERVAL '-23:59:59.999999' HOUR TO SECOND",
            "INTERVAL '-1439' MINUTE",
            "INTERVAL '-1439:59.999999' MINUTE TO SECOND",
            "INTERVAL '-86399.999999' SECOND",
        ],
    ),
    (
        93_784_500_000,
        [
            "INTERVAL '1' DAY",
            "INTERVAL '1 02' DAY TO HOUR",
            "INTERVAL '1 02:03' DAY TO MINUTE",
            "INTERVAL '1 02:03:04.5' DAY TO SECOND",
            "INTERVAL '26' HOUR",
            "INTERVAL '26:03' HOUR TO MINUTE",
            "INTERVAL '26:03:04.5' HOUR TO SECOND",
            "INTERVAL '1563' MINUTE",
            "INTERVAL '1563:04.5' MINUTE TO SECOND",
            "INTERVAL '93784.5' SECOND",
        ],
    ),
    (
        -93_784_500_000,
        [
            "INTERVAL '-1' DAY",
            "INTERVAL '-1 02' DAY TO HOUR",
            "INTERVAL '-1 02:03' DAY TO MINUTE",
            "INTERVAL '-1 02:03:04.5' DAY TO SECOND",
            "INTERVAL '-26' HOUR",
            "INTERVAL '-26:03' HOUR TO MINUTE",
            "INTERVAL '-26:03:04.5' HOUR TO SECOND",
            "INTERVAL '-1563' MINUTE",
            "INTERVAL '-1563:04.5' MINUTE TO SECOND",
            "INTERVAL '-93784.5' SECOND",
        ],
    ),
    (
        i64::MAX,
        [
            "INTERVAL '106751991' DAY",
            "INTERVAL '106751991 04' DAY TO HOUR",
            "INTERVAL '106751991 04:00' DAY TO MINUTE",
            "INTERVAL '106751991 04:00:54.775807' DAY TO SECOND",
            "INTERVAL '2562047788' HOUR",
            "INTERVAL '2562047788:00' HOUR TO MINUTE",
            "INTERVAL '2562047788:00:54.775807' HOUR TO SECOND",
            "INTERVAL '153722867280' MINUTE",
            "INTERVAL '153722867280:54.775807' MINUTE TO SECOND",
            "INTERVAL '9223372036854.775807' SECOND",
        ],
    ),
];

/// `IntervalUtils.toYearMonthIntervalString(months, ANSI_STYLE, start, end)` of Spark 4.3.0
/// for `YEAR`, `YEAR TO MONTH` and `MONTH`.
const SPARK_YM_STRINGS: &[(i32, [&str; 3])] = &[
    (i32::MIN, ["INTERVAL '-178956970' YEAR", "INTERVAL '-178956970-8' YEAR TO MONTH", "INTERVAL '-2147483648' MONTH"]),
    (-5, ["INTERVAL '-0' YEAR", "INTERVAL '-0-5' YEAR TO MONTH", "INTERVAL '-5' MONTH"]),
    (5, ["INTERVAL '0' YEAR", "INTERVAL '0-5' YEAR TO MONTH", "INTERVAL '5' MONTH"]),
    (-14, ["INTERVAL '-1' YEAR", "INTERVAL '-1-2' YEAR TO MONTH", "INTERVAL '-14' MONTH"]),
    (i32::MAX, ["INTERVAL '178956970' YEAR", "INTERVAL '178956970-7' YEAR TO MONTH", "INTERVAL '2147483647' MONTH"]),
];

#[test]
fn to_json_kernel_formats_extreme_and_unaligned_intervals_like_spark() {
    let dt_qualifiers: Vec<(u8, u8)> = (0..4).flat_map(|s| (s..4).map(move |e| (s, e))).collect();
    assert_eq!(dt_qualifiers.len(), 10);
    for (micros, expected) in SPARK_DT_STRINGS {
        for (&(start, end), want) in dt_qualifiers.iter().zip(expected) {
            let ty = JsonTypeNode::DayTimeInterval { start, end };
            assert_eq!(
                to_json_raw(ty.clone(), *micros, false).as_deref(),
                Ok(format!("[\"{want}\"]").as_str()),
                "{micros} as day-time ({start}, {end})"
            );
            // A map key is the microsecond count, a map value the literal.
            assert_eq!(
                to_json_raw(ty, *micros, true).as_deref(),
                Ok(format!("{{\"{micros}\":\"{want}\"}}").as_str())
            );
        }
    }
    for (months, expected) in SPARK_YM_STRINGS {
        for ((start, end), want) in [(0, 0), (0, 1), (1, 1)].into_iter().zip(expected) {
            let ty = JsonTypeNode::YearMonthInterval { start, end };
            assert_eq!(
                to_json_raw(ty.clone(), i64::from(*months), false).as_deref(),
                Ok(format!("[\"{want}\"]").as_str()),
                "{months} as year-month ({start}, {end})"
            );
            assert_eq!(
                to_json_raw(ty, i64::from(*months), true).as_deref(),
                Ok(format!("{{\"{months}\":\"{want}\"}}").as_str())
            );
        }
    }
    // Months outside INT cannot come from a year-month interval.
    let ym = JsonTypeNode::YearMonthInterval { start: 0, end: 1 };
    assert!(to_json_raw(ym.clone(), i64::from(i32::MAX) + 1, false).is_err());
    assert!(to_json_raw(ym, i64::from(i32::MIN) - 1, false).is_err());
}

#[test]
fn to_json_kernel_range_checks_temporal_map_keys() {
    const DAY: i64 = 86_400_000_000_000;
    // The value is in range throughout, so only the key decides.
    let time = || JsonTypeNode::Time { precision: 9 };
    assert_eq!(to_json_entry(time(), DAY - 1, JsonTypeNode::Int, 1).as_deref(), Ok(r#"{"86399999999999":1}"#));
    assert_eq!(to_json_entry(time(), 0, JsonTypeNode::Int, 1).as_deref(), Ok(r#"{"0":1}"#));
    for bad in [DAY, -1, i64::MAX, i64::MIN] {
        let err = to_json_entry(time(), bad, JsonTypeNode::Int, 1).expect_err("TIME key outside the day");
        assert!(err.contains("U-json-value"), "{bad}: {err}");
    }
    let month = || JsonTypeNode::YearMonthInterval { start: 1, end: 1 };
    assert_eq!(
        to_json_entry(month(), i64::from(i32::MAX), JsonTypeNode::Int, 1).as_deref(),
        Ok(r#"{"2147483647":1}"#)
    );
    assert_eq!(
        to_json_entry(month(), i64::from(i32::MIN), JsonTypeNode::Int, 1).as_deref(),
        Ok(r#"{"-2147483648":1}"#)
    );
    for bad in [2_147_483_648, -2_147_483_649, i64::MAX] {
        assert!(to_json_entry(month(), bad, JsonTypeNode::Int, 1).is_err(), "{bad}");
    }
    // Every BIGINT is a day-time interval.
    let dt = JsonTypeNode::DayTimeInterval { start: 0, end: 3 };
    assert_eq!(
        to_json_entry(dt, i64::MIN, JsonTypeNode::Int, 1).as_deref(),
        Ok(r#"{"-9223372036854775808":1}"#)
    );
}

#[test]
fn to_json_kernel_prints_time_independently_of_precision_and_checks_the_day_range() {
    const DAY: i64 = 86_400_000_000_000;
    for precision in 0..=9 {
        let ty = JsonTypeNode::Time { precision };
        // The fraction formatter prints what the value holds, not what the type declares.
        assert_eq!(
            to_json_raw(ty.clone(), 52_245_123_456_789, false).as_deref(),
            Ok(r#"["14:30:45.123456789"]"#),
            "TIME({precision})"
        );
        assert_eq!(to_json_raw(ty.clone(), 0, false).as_deref(), Ok(r#"["00:00:00"]"#));
        assert_eq!(to_json_raw(ty.clone(), DAY - 1, false).as_deref(), Ok(r#"["23:59:59.999999999"]"#));
        assert_eq!(
            to_json_raw(ty.clone(), 1_000_000_000, true).as_deref(),
            Ok(r#"{"1000000000":"00:00:01"}"#)
        );
        for bad in [-1, DAY, i64::MIN, i64::MAX] {
            let err = to_json_raw(ty.clone(), bad, false).expect_err("TIME outside the day");
            assert!(err.contains("U-json-value"), "{bad}: {err}");
        }
    }
}

// ---------------------------------------------------------------------------
// 3. restore() payload validation
// ---------------------------------------------------------------------------

#[test]
fn restore_validates_temporal_schema_nodes_and_rejects_unknown_fields() {
    let reg = spark_udf_registry();
    let to_ok = |payload: Vec<u8>| {
        reg.restore(&scalar_ref("to_json", GooseType::Variant, GooseType::Utf8, payload), "test").is_ok()
    };
    let from_ok = |payload: Vec<u8>| {
        reg.restore(&scalar_ref("from_json", GooseType::Utf8, GooseType::Variant, payload), "test").is_ok()
    };
    let both = |ty: JsonTypeNode| {
        let root = JsonTypeNode::Struct(vec![("a".into(), ty)]);
        let to = to_ok(to_json_payload(root.clone(), None).encode().unwrap());
        let from = from_ok(from_json_payload(root, None).encode().unwrap());
        assert_eq!(to, from, "to_json and from_json must agree");
        to
    };

    // TIME(0..9), the three year-month qualifiers and the ten day-time qualifiers.
    for precision in 0..=u8::MAX {
        assert_eq!(both(JsonTypeNode::Time { precision }), precision <= 9, "TIME({precision})");
    }
    let mut ym = 0;
    let mut dt = 0;
    for start in 0..=5u8 {
        for end in 0..=5u8 {
            let ym_ok = both(JsonTypeNode::YearMonthInterval { start, end });
            assert_eq!(ym_ok, start <= end && end <= 1, "year-month ({start}, {end})");
            ym += usize::from(ym_ok);
            let dt_ok = both(JsonTypeNode::DayTimeInterval { start, end });
            assert_eq!(dt_ok, start <= end && end <= 3, "day-time ({start}, {end})");
            dt += usize::from(dt_ok);
        }
    }
    assert_eq!((ym, dt), (3, 10));
    assert!(!both(JsonTypeNode::YearMonthInterval { start: u8::MAX, end: u8::MAX }));
    assert!(!both(JsonTypeNode::DayTimeInterval { start: 0, end: u8::MAX }));

    // Nested positions are validated as well, and only `to_json` takes them as map keys.
    let time = || Box::new(JsonTypeNode::Time { precision: 6 });
    let bad_time = || Box::new(JsonTypeNode::Time { precision: 10 });
    assert!(both(JsonTypeNode::Array(time())));
    assert!(!both(JsonTypeNode::Array(bad_time())));
    assert!(both(JsonTypeNode::Map(Box::new(JsonTypeNode::String), time())));
    assert!(!both(JsonTypeNode::Map(Box::new(JsonTypeNode::String), bad_time())));
    let keyed = |key: JsonTypeNode| JsonTypeNode::Map(Box::new(key), Box::new(JsonTypeNode::Int));
    for key in [
        JsonTypeNode::Time { precision: 6 },
        JsonTypeNode::YearMonthInterval { start: 0, end: 1 },
        JsonTypeNode::DayTimeInterval { start: 0, end: 3 },
    ] {
        assert!(to_ok(to_json_payload(keyed(key.clone()), None).encode().unwrap()), "{key:?}");
        assert!(!from_ok(from_json_payload(keyed(key.clone()), None).encode().unwrap()), "{key:?}");
    }
    assert!(!to_ok(to_json_payload(keyed(JsonTypeNode::Time { precision: 10 }), None).encode().unwrap()));
    let deep = (0..40).fold(JsonTypeNode::Time { precision: 6 }, |t, _| JsonTypeNode::Array(Box::new(t)));
    assert!(!to_ok(to_json_payload(deep.clone(), None).encode().unwrap()));
    assert!(!from_ok(from_json_payload(deep, None).encode().unwrap()));

    // A `timeFormat` travels in both payloads; a bad pattern is a row-time matter.
    for pattern in ["HH:mm:ss", "HH-mm", "B", "yyyy"] {
        let root = JsonTypeNode::Struct(vec![("t".into(), JsonTypeNode::Time { precision: 0 })]);
        assert!(to_ok(to_json_payload(root.clone(), Some(pattern)).encode().unwrap()), "{pattern}");
        assert!(from_ok(from_json_payload(root, Some(pattern)).encode().unwrap()), "{pattern}");
    }
    let payload = from_json_payload(JsonTypeNode::Struct(vec![]), Some("HH-mm")).encode().unwrap();
    assert!(String::from_utf8(payload).unwrap().contains(r#""mf":"HH-mm""#));

    // The wire form: compact tags, and nothing unknown or malformed anywhere.
    let to_wire = |ty: &str| to_ok(format!(r#"{{"t":{{"a":{ty}}},"z":"UTC"}}"#).into_bytes());
    let from_wire = |ty: &str| from_ok(format!(r#"{{"s":{{"a":{ty}}},"z":"UTC","nw":0}}"#).into_bytes());
    for ty in [r#"{"tm":{"p":9}}"#, r#"{"ym":{"s":0,"e":1}}"#, r#"{"dt":{"s":1,"e":3}}"#, r#""i4""#] {
        assert!(to_wire(ty), "{ty}");
        assert!(from_wire(ty), "{ty}");
    }
    for ty in [
        r#"{"tm":{"p":10}}"#,
        r#"{"tm":{"p":-1}}"#,
        r#"{"tm":{"p":256}}"#,
        r#"{"tm":{"p":6.0}}"#,
        r#"{"tm":{"p":"6"}}"#,
        r#"{"tm":{}}"#,
        r#"{"tm":6}"#,
        r#"{"tm":{"p":6,"q":1}}"#,
        r#"{"tm":{"precision":6}}"#,
        r#""tm""#,
        r#"{"ym":{"s":1,"e":0}}"#,
        r#"{"ym":{"s":0,"e":2}}"#,
        r#"{"ym":{"s":0}}"#,
        r#"{"ym":{"s":0,"e":1,"x":0}}"#,
        // The named fields as a positional array, with values that are valid by name.
        r#"{"ym":[0,1]}"#,
        r#"{"ym":[1,0]}"#,
        r#"{"dt":[0,3]}"#,
        r#"{"tm":[6]}"#,
        r#"{"a":{"tm":[6]}}"#,
        r#"{"st":[["f",{"m":["s",{"dt":[1,1]}]}]]}"#,
        r#"{"dt":{"s":3,"e":0}}"#,
        r#"{"dt":{"s":0,"e":4}}"#,
        r#"{"dt":{"e":3}}"#,
        r#"{"dt":{"s":0,"e":3,"start":0}}"#,
        r#"{"time":{"p":6}}"#,
        r#"{"tm":{"p":6},"i4":null}"#,
    ] {
        assert!(!to_wire(ty), "{ty}");
        assert!(!from_wire(ty), "{ty}");
    }
    // Unknown top-level members of either payload.
    assert!(to_ok(br#"{"t":{"a":"i4"},"z":"UTC","mf":"HH"}"#.to_vec()));
    assert!(!to_ok(br#"{"t":{"a":"i4"},"z":"UTC","timeFormat":"HH"}"#.to_vec()));
    assert!(from_ok(br#"{"s":{"st":[["a","i4"]]},"z":"UTC","nw":0,"mf":"HH"}"#.to_vec()));
    assert!(!from_ok(br#"{"s":{"st":[["a","i4"]]},"z":"UTC","nw":0,"timeFormat":"HH"}"#.to_vec()));
    assert!(!from_ok(br#"{"s":{"st":[["a","i4"]]},"z":"UTC","nw":0,"o":{"sq":true,"zz":1}}"#.to_vec()));
}

// ---------------------------------------------------------------------------
// 4. Live side-by-side stock Apache Spark 4.3.0 parity suite
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_temporal_live_pyspark_4_3_0_parity_e2e() {
    // One query per line; `@conf key=value` applies to both sessions from that line on.
    let queries = r####"
@conf spark.sql.timeType.enabled=true
SELECT to_json(named_struct('time', TIME'14:30:45')), to_json(named_struct('time', TIME'14:30:45.123456')), to_json(array(TIME'09:00:00', TIME'17:45:30'))
SELECT to_json(named_struct('t', TIME'14:30:45.120000')), to_json(named_struct('t', CAST(TIME'14:30:45.123456789' AS TIME(9)))), to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss'))
SELECT to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(0)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(1)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(2)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(3)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(4))))
SELECT to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(5)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(6)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(7)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(8)))), to_json(named_struct('t', CAST(TIME'14:30:45.987654321' AS TIME(9))))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH-mm-ss.SSSSSS')), to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'hh:mm a')), to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'H:m:s.S'))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss.SSSSSSSSS')), to_json(array(TIME'00:00:00', TIME'12:00:00', TIME'23:59:59.999999'), map('timeFormat', 'kk KK hh a')), to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', '''T''HH'))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss[.SSS]')), to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', '')), to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss ')), to_json(named_struct('t', TIME'14:30:45.12'), map('TIMEFORMAT', 'HH'))
SELECT to_json(named_struct('t', TIME'14:30:45.12', 'n', CAST(NULL AS TIME), 'a', array(TIME'01:00:00', NULL), 'm', map('k', CAST(NULL AS TIME))), map('pretty', 'true'))
SELECT to_json(named_struct('t', TIME'14:30:45.12', 'n', CAST(NULL AS TIME), 'm', map('k', CAST(NULL AS TIME))), map('ignoreNullFields', 'false'))
SELECT to_json(named_struct('s', named_struct('t', TIME'01:02:03.5', 'a', array(array(TIME'00:00:00'))), 'm', map('k', array(TIME'23:59:59.999999'))), map('pretty', 'true', 'timeFormat', 'HH.mm.ss.SSS'))
SELECT to_json(named_struct('t', CAST(NULL AS TIME)), map('timeFormat', 'yyyy-MM-dd')), to_json(array(1), map('timeFormat', 'HH:mm:ss XXX'))
SELECT to_json(IF(id > 5, named_struct('t', TIME'01:00:00'), NULL), map('timeFormat', 'B')) FROM range(1)
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'B'))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HH:mm:ss.SSSSSSSSSS'))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'HHH'))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'aa'))
SELECT to_json(named_struct('t', TIME'14:30:45.12'), map('timeFormat', 'n'))
SELECT to_json(array(TIME'01:00:00'), map('timeFormat', 'YYYY'))
SELECT to_json(array(1), map('timeFormat', 'HHH'))
SELECT to_json(map(TIME'00:00:01', 1)), to_json(map(interval '1-2' year to month, 1)), to_json(map(interval '1 02' day to hour, TIME'01:00:00')), to_json(map(TIME'00:00:01', TIME'00:00:01'), map('timeFormat', 'HH-mm'))
SELECT to_json(map(interval '-1-2' year to month, interval '-1' day)), to_json(map(interval '-0.000001' second, 1)), to_json(map(CAST(TIME'23:59:59.999999999' AS TIME(9)), 1), map('pretty', 'true'))
SELECT to_json(named_struct('a', interval '1-2' year to month, 'b', interval '-14' month, 'c', interval '3' year, 'd', interval '-1 02:03:04.5' day to second, 'e', interval '26' hour, 'f', interval '-0.000001' second))
SELECT to_json(named_struct('a', interval '1 02' day to hour, 'b', interval '90' minute, 'c', interval '1:30' hour to minute, 'd', interval '1:30:01.25' hour to second, 'e', interval '30:01' minute to second, 'f', interval '100 02:10' day to minute))
SELECT to_json(named_struct('a', interval '0' year, 'b', interval '-0-1' year to month, 'c', interval '0' second, 'd', interval '-0 00:00:01' day to second, 'e', interval '59.999999' second, 'f', interval '-1' day))
SELECT to_json(array(make_ym_interval(178956970, 7), -make_ym_interval(178956970, 7) - interval '1' month))
SELECT to_json(array(make_dt_interval(106751991, 4, 0, 54.775807)))
SELECT to_json(named_struct('i', CAST(NULL AS INTERVAL DAY), 'a', array(interval '1' day, NULL)), map('pretty', 'true', 'ignoreNullFields', 'false'))
SELECT to_json(named_struct('s', s)) FROM (SELECT sum(i) AS s FROM VALUES (interval '1' day), (interval '2' day) t(i))
SELECT to_json(named_struct('i', interval '1' day + interval '2' hour)), to_json(array(interval '1-2' year to month)), to_json(map(time '01:02:03', 1))
SELECT to_json(named_struct('t', t, 'i', i, 'y', y)) FROM VALUES (TIME'01:02:03', interval '1' day, interval '1' year), (NULL, NULL, NULL), (TIME'23:59:59.999999', interval '-1' day, interval '-1' year) v(t, i, y)
SELECT from_json('{"time": "14:30:45"}', 'time TIME(0)'), from_json('{"time": "14:30:45.123"}', 'time TIME(3)'), from_json('{"time": "14:30:45.123456"}', 'time TIME(6)'), from_json('{"t1": "09:00:00", "t2": "17:30:00"}', 't1 TIME, t2 TIME')
SELECT from_json('{"t":"14:30:45"}', 't TIME(0)'), from_json('{"t":"14:30:45.1"}', 't TIME(1)'), from_json('{"t":"14:30:45.12"}', 't TIME(2)'), from_json('{"t":"14:30:45.123"}', 't TIME(3)'), from_json('{"t":"14:30:45.1234"}', 't TIME(4)')
SELECT from_json('{"t":"14:30:45.12345"}', 't TIME(5)'), from_json('{"t":"14:30:45.123456"}', 't TIME(6)'), from_json('{"t":"14:30:45.1234567"}', 't TIME(7)'), from_json('{"t":"14:30:45.12345678"}', 't TIME(8)'), from_json('{"t":"14:30:45.123456789"}', 't TIME(9)')
SELECT from_json('{"t":"14:30:45.1234567891"}', 't TIME(9)'), to_json(from_json('{"t":"14:30:45.1234567891"}', 't TIME(9)')), from_json('{"t":"14:30:45.5"}', 't TIME(9)'), from_json('{"t":"00:00:00"}', 't TIME(0)'), from_json('{"t":"23:59:59.999999999"}', 't TIME(9)')
SELECT from_json('{"t":""}', 't TIME'), from_json('{"t":" 14:30:45 "}', 't TIME'), from_json('{"t":"2:3:4"}', 't TIME'), from_json('{"t":"T14:30"}', 't TIME'), from_json('{"t":"1:02 PM"}', 't TIME'), from_json('{"t":"14:30"}', 't TIME')
SELECT from_json('{"t":"25:00:00"}', 't TIME'), from_json('{"t":"invalid"}', 't TIME'), from_json('{"t":null}', 't TIME'), from_json('{"t":"24:00:00"}', 't TIME'), from_json('{"t":"12:60:00"}', 't TIME'), from_json('{"t":"-01:00:00"}', 't TIME')
SELECT from_json('{"t":14}', 't TIME'), from_json('{"t":true}', 't TIME'), from_json('{"t":{"a":1}}', 't TIME'), from_json('{"t":[1]}', 't TIME'), from_json('{"t":1.5}', 't TIME'), from_json('{"t":52245000000000}', 't TIME')
SELECT from_json('{"t":14,"a":1}', 't TIME, a INT, _corrupt_record STRING'), from_json('{"t":"25:00:00","a":1}', 't TIME, a INT, _corrupt_record STRING'), from_json('{"t":"","a":1}', 't TIME, a INT, _corrupt_record STRING'), from_json('{"t":"01:02:03","a":1}', 't TIME, a INT, _corrupt_record STRING')
SELECT from_json('{"t":{"x":[1,{"y":2}]},"a":1}', 't TIME, a INT, _corrupt_record STRING'), from_json('{"t":"01:02:03","a":1', 't TIME, a INT, _corrupt_record STRING'), from_json('{"t":"x","u":"01:02:03"}', 't TIME, u TIME(0), c STRING', map('columnNameOfCorruptRecord', 'c'))
SELECT from_json('{"t":"14:30:45"}', 't TIME', map('timeFormat', 'HH:mm:ss')), from_json('{"t":"14:30:45.5"}', 't TIME', map('timeFormat', 'HH:mm:ss')), from_json('{"t":"2:3:4"}', 't TIME', map('timeFormat', 'HH:mm:ss'))
SELECT from_json('{"time": "14-30-45.123456"}', 'time TIME(6)', map('timeFormat', 'HH-mm-ss.SSSSSS')), from_json('{"t":"14:30:45.123"}', 't TIME(6)', map('timeFormat', 'HH:mm:ss.SSSSSS')), from_json('{"t":"14:30:45"}', 't TIME(0)', map('timeFormat', 'HH:mm:ss[.SSS]')), from_json('{"t":"14:30:45.123"}', 't TIME(3)', map('TIMEFORMAT', 'HH:mm:ss[.SSS]'))
SELECT from_json('{"t":"14:30:45.5"}', 't TIME', map('timeFormat', 'HH:mm:ss.SSS')), from_json('{"t":"14:30:45.500"}', 't TIME', map('timeFormat', 'HH:mm:ss.SSS')), from_json('{"t":"14:30:45.5001"}', 't TIME', map('timeFormat', 'HH:mm:ss.SSS'))
SELECT from_json('{"t":"02:30:45 PM"}', 't TIME', map('timeFormat', 'hh:mm:ss a')), from_json('{"t":"14"}', 't TIME(0)', map('timeFormat', 'HH')), from_json('{"t":"1430"}', 't TIME(0)', map('timeFormat', 'HHmm')), from_json('{"t":"14:30:45"}', 't TIME(0)', map('timeFormat', '')), from_json('{"t":"2:3:4.5"}', 't TIME(1)', map('timeFormat', 'H:m:s.S'))
SELECT from_json('{"t":"14:30:45"}', 't TIME', map('timeFormat', 'B')), from_json('{"t":"14:30:45"}', 't TIME', map('timeFormat', 'YYYY')), from_json('{"t":"14:30:45"}', 't TIME', map('timeFormat', 'HH:mm:ss.SSSSSSSSSS')), from_json('{"t":"x"}', 't TIME(0), _corrupt_record STRING', map('timeFormat', 'B')), from_json('{"a":1}', 'a INT', map('timeFormat', 'B'))
SELECT from_json('{"t":""}', 't TIME', map('timeFormat', 'yyyy HH:mm:ss')), from_json('{"t":1}', 't TIME', map('timeFormat', 'yyyy HH:mm:ss')), from_json('{"t":null}', 't TIME', map('timeFormat', 'B'))
SELECT from_json('{"t":["14:30:45","bad"]}', 't ARRAY<TIME>'), from_json('{"t":{"a":"14:30:45","b":"bad"}}', 't MAP<STRING,TIME>'), from_json('[{"t":"01:02:03"},{"t":"x"}]', 'ARRAY<STRUCT<t:TIME(3)>>'), from_json('{"t":["14:30:45",null]}', 't ARRAY<TIME>')
SELECT from_json('{"s":{"t":"01:02:03","a":[["00:00:01"]]},"m":{"k":["23:59:59.999999"]}}', 's STRUCT<t: TIME, a: ARRAY<ARRAY<TIME(0)>>>, m MAP<STRING, ARRAY<TIME>>'), from_json('{"a":"01:02:03"}', 'MAP<STRING, TIME(0)>'), from_json('["01:02:03", null]', 'ARRAY<TIME(0)>')
SELECT from_json(j, 't TIME(3), _corrupt_record STRING') FROM VALUES ('{"t":"01:02:03.123"}'), ('{"t":"bad"}'), (NULL), ('{"t":null}'), ('not json'), ('{"t":"01:02:03"}') v(j)
SELECT from_json(to_json(named_struct('time', TIME'14:30:45.1')), 'time TIME(1)'), from_json(to_json(named_struct('time', TIME'23:59:59.999999')), 'time TIME(6)'), to_json(from_json('{"time":"14:30:45.12345"}', 'time TIME(5)')), from_json('{"time": "14:30:45"}', 'time TIME') LIMIT 1
SELECT from_json('{"t":"01:02:03"}', 't TIME').t, from_json('{"t":"01:02:03.5"}', 't TIME(1)').t + interval '1' hour, hour(from_json('{"t":"13:02:03"}', 't TIME(0)').t), from_json('{"m":{"k":"01:02:03"}}', 'm MAP<STRING, TIME>').m['k']
SELECT from_json('{"a":"x"}', 'MAP<TIME, INT>')
SELECT from_json('{"a":"x"}', 'MAP<INTERVAL DAY, INT>')
SELECT from_json('{"a":"x"}', 'a MAP<INTERVAL YEAR TO MONTH, INT>')
SELECT from_json('{"a":"x"}', 'a TIME(10)')
SELECT from_json('{"a":"1-2"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"INTERVAL ''1-2'' YEAR TO MONTH"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"P1Y2M"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"-1-2"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":" 1-2 "}', 'a INTERVAL YEAR TO MONTH')
SELECT from_json('{"a":"1"}', 'a INTERVAL YEAR'), from_json('{"a":"14"}', 'a INTERVAL MONTH'), from_json('{"a":"1-2"}', 'a INTERVAL YEAR'), from_json('{"a":"1-2"}', 'a INTERVAL MONTH'), from_json('{"a":"INTERVAL ''14'' MONTH"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"interval -''1-2'' year to month"}', 'a INTERVAL YEAR TO MONTH')
SELECT from_json('{"a":"INTERVAL ''3'' YEAR"}', 'a INTERVAL YEAR'), from_json('{"a":"INTERVAL ''-14'' MONTH"}', 'a INTERVAL MONTH'), from_json('{"a":"+1-2"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"1-12"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"1 year"}', 'a INTERVAL YEAR')
SELECT from_json('{"a":""}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING'), from_json('{"a":"x","b":1}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING'), from_json('{"a":1,"b":1}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING'), from_json('{"a":null,"b":1}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING'), from_json('{"a":"","b":1}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING')
SELECT from_json('{"a":"1"}', 'a INTERVAL DAY'), from_json('{"a":"1 02"}', 'a INTERVAL DAY TO HOUR'), from_json('{"a":"1 02:03"}', 'a INTERVAL DAY TO MINUTE'), from_json('{"a":"1 02:03:04.5"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"26"}', 'a INTERVAL HOUR')
SELECT from_json('{"a":"01:30"}', 'a INTERVAL HOUR TO MINUTE'), from_json('{"a":"01:30:01.25"}', 'a INTERVAL HOUR TO SECOND'), from_json('{"a":"90"}', 'a INTERVAL MINUTE'), from_json('{"a":"30:01"}', 'a INTERVAL MINUTE TO SECOND'), from_json('{"a":"1.5"}', 'a INTERVAL SECOND')
SELECT from_json('{"a":"INTERVAL ''1 02:03:04.5'' DAY TO SECOND"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"PT1H"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"-1 02:03:04.123456789"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"1 02:03:04.1234567891"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"INTERVAL ''1'' DAY"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"1 02:03:04.5"}', 'a INTERVAL DAY')
SELECT from_json('{"a":"INTERVAL ''26'' HOUR"}', 'a INTERVAL HOUR'), from_json('{"a":"interval ''-1 02'' day to hour"}', 'a INTERVAL DAY TO HOUR'), from_json('{"a":"-1.5"}', 'a INTERVAL SECOND'), from_json('{"a":"1 24"}', 'a INTERVAL DAY TO HOUR'), from_json('{"a":"1 day"}', 'a INTERVAL DAY'), from_json('{"a":"-0 00:00:00.5"}', 'a INTERVAL DAY TO SECOND')
SELECT from_json('{"a":"","b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING'), from_json('{"a":"x","b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING'), from_json('{"a":1,"b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING'), from_json('{"a":true,"b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING'), from_json('{"a":[1],"b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING'), from_json('{"a":{"x":1},"b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING')
SELECT from_json('{"a":"178956970-8"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"-178956970-8"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"178956971-0"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"106751991 04:00:54.775807"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"-106751991 04:00:54.775808"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":"106751991"}', 'a INTERVAL DAY')
SELECT to_json(from_json('{"a":"-178956970-8"}', 'a INTERVAL YEAR TO MONTH')), to_json(from_json('{"a":"-106751991 04:00:54.775808"}', 'a INTERVAL DAY TO SECOND')), to_json(from_json('{"a":"2147483647"}', 'a INTERVAL MONTH')), to_json(from_json('{"a":"-2147483648"}', 'a INTERVAL MONTH'))
SELECT from_json('{"a":["1","x"]}', 'a ARRAY<INTERVAL DAY>'), from_json('{"a":{"k":"1-2"}}', 'a MAP<STRING, INTERVAL YEAR TO MONTH>'), from_json('[{"a":"1"},{"a":"x"}]', 'ARRAY<STRUCT<a: INTERVAL HOUR>>'), from_json('{"k":"x"}', 'MAP<STRING, INTERVAL DAY>'), from_json('{"k":"1"}', 'MAP<STRING, INTERVAL YEAR TO MONTH>')
SELECT to_json(from_json('{"a":"1-2","b":"1 02","t":"01:02:03.5"}', 'a INTERVAL YEAR TO MONTH, b INTERVAL DAY TO HOUR, t TIME(1)')), from_json('{"a":"1"}', 'a interval day').a + interval '1' hour, from_json('{"a":"1-2"}', 'a INTERVAL YEAR TO MONTH').a * 2
SELECT from_json('{"a":"1"}', 'a interval day'), to_json(from_json('{"a":"1"}', 'a interval day')), to_json(map('a', interval 100 day 130 minute)), from_json(to_json(map('a', interval 100 day 130 minute)), 'a interval day to minute')
SELECT from_json('{"a":"1"}', 'a interval year'), to_json(from_json('{"a":"1"}', 'a interval year')), to_json(map('a', interval 32 year 10 month)), from_json(to_json(map('a', interval 32 year 10 month)), 'a interval year to month')
SELECT from_json(j, 'a INTERVAL DAY TO SECOND, b INTERVAL YEAR, _corrupt_record STRING') FROM VALUES ('{"a":"1 02:03:04","b":"2"}'), ('{"a":"bad","b":"2"}'), (NULL), ('{"a":null}'), ('not json'), ('{"a":"1 02:03:04","b":2}') v(j)
SELECT from_json('{"a":"2147483648","b":1}', 'a INTERVAL MONTH, b INT, _corrupt_record STRING'), from_json('{"a":"99999999999999999999"}', 'a INTERVAL MONTH'), from_json('{"a":"178956971","b":1}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING'), from_json('{"a":"768614336404564650"}', 'a INTERVAL YEAR'), from_json('{"a":"99999999999999999999"}', 'a INTERVAL YEAR')
SELECT from_json('{"a":"foo|bar","b":1}', 'a INTERVAL MONTH, b INT, _corrupt_record STRING'), from_json('{"a":"1|2"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"1|"}', 'a INTERVAL DAY'), from_json('{"a":"||1"}', 'a INTERVAL DAY'), from_json('{"a":"INTERVAL ''1'' |DAY"}', 'a INTERVAL DAY')
SELECT from_json('{"t":"12?34","a":1}', 't TIME, a INT, _corrupt_record STRING', map('timeFormat', 'HH?mm')), from_json(r'{"t":"12\uD83D\uDE0034","a":1}', 't TIME, a INT, _corrupt_record STRING', map('timeFormat', 'HH?mm')), from_json(r'{"t":"12\uD80034","a":1}', 't TIME, a INT, _corrupt_record STRING')
SELECT from_json('{"t":"14:30:45.100"}', 't TIME(1)'), from_json('{"t":"14:30:45.123000"}', 't TIME(3)'), from_json('{"t":"12h34''"}', 't TIME(3)', map('timeFormat', 'HH''h''mm''''')), to_json(named_struct('t', TIME'12:34:56.123'), map('timeFormat', 'HH:mm:ss.SSS'''''))
@conf spark.sql.ansi.enabled=false
SELECT from_json('{"a":"x","b":1}', 'a INTERVAL YEAR, b INT, _corrupt_record STRING'), from_json('{"a":"x","b":1}', 'a INTERVAL DAY, b INT, _corrupt_record STRING'), from_json('{"a":"178956971-0"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"1 02:03:04.1234567891"}', 'a INTERVAL DAY TO SECOND'), from_json('{"a":""}', 'a INTERVAL MONTH')
SELECT from_json('{"a":"1-2"}', 'a INTERVAL YEAR TO MONTH'), from_json('{"a":"1 02"}', 'a INTERVAL DAY TO HOUR'), from_json('{"t":"25:00:00"}', 't TIME'), from_json('{"t":"01:02:03"}', 't TIME'), to_json(named_struct('t', TIME'01:02:03.5', 'i', interval '-1' day, 'y', interval '-1' month))
@conf spark.sql.ansi.enabled=true
@conf spark.sql.timeType.enabled=false
SELECT from_json('{"t":"01:02:03"}', 't TIME')
SELECT from_json('{"t":"01:02:03"}', 'a INT, m MAP<STRING, ARRAY<TIME(3)>>')
SELECT to_json(named_struct('t', TIME'14:30:45.12')), to_json(array(TIME'14:30:45.12'), map('timeFormat', 'HH'))
SELECT from_json('{"a":"1"}', 'a INTERVAL DAY'), to_json(named_struct('a', interval '1' year))
"####;
    assert_live_pyspark_parity(queries).await;
}
