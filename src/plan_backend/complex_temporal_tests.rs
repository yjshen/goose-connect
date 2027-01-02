//! `TIME(p)` and ANSI intervals inside ARRAY / STRUCT / MAP, `signum` / `sign`, and interval
//! `width_bucket`. Every expected value, type, nullability flag, column name, and error class
//! below was recorded from Apache Spark 4.3.0 (`spark.sql.timeType.enabled=true`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    DurationMicrosecondType, Float64Type, Int32Type, Int64Type, IntervalYearMonthType,
    Time64NanosecondType,
};
use arrow_array::{Array, ArrayRef, BinaryArray, RecordBatch};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, IntervalUnit, TimeUnit};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_function::FunctionId;
use goose_types::DataType as GooseType;
use goose_variant::{VariantBuilder, VariantRef};

use super::execute_plan_embedded;
use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::{ComplexWidenNode, KERNEL_VERSION, SPARK_NAMESPACE, spark_udf_registry};
use crate::types::{TIME_PRECISION_METADATA_KEY, spark_simple_type};

const LEGACY: &[(&str, &str)] = &[("spark.sql.ansi.enabled", "false")];

fn compile_sql(sql: &str, settings: &[(&str, &str)]) -> Result<CompiledPlan, tonic::Status> {
    let mut conf = crate::default_conf();
    for (k, v) in settings {
        conf.insert((*k).into(), (*v).into());
    }
    let ir_plan = crate::from_sql::parse_query(sql)?;
    let snap = Snapshot {
        settings: conf,
        now: 1_700_000_000_000_000,
    };
    let requests = sources::collect(&ir_plan, &snap.settings);
    let mut evidence = EvidenceMap::new();
    let cancelled = AtomicBool::new(false);
    for (key, req) in requests {
        let ev = match req.discovery {
            Ok(Discovery::None) => Ok(Evidence::None),
            Ok(_) => Err(crate::unsupported("source", "not used by these tests")),
            Err(e) => Err(e),
        };
        evidence.insert(key, ev);
    }
    let read = crate::analyze::analyze(ir_plan, &snap, &evidence)?;
    compile_embedded(read, &cancelled)
}

fn run(sql: &str, settings: &[(&str, &str)]) -> Result<(CompiledPlan, Vec<RecordBatch>), String> {
    let compiled = compile_sql(sql, settings).map_err(|s| format!("ANALYZE: {}", s.message()))?;
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let session = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&session, &compiled.envelope)
        .map_err(|e| format!("RUNTIME: {}|{}", e.condition, e.message))?;
    let decoded = raw
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|s| s.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((
        compiled,
        decoded.into_iter().filter(|b| b.num_rows() > 0).collect(),
    ))
}

fn ok(sql: &str) -> (CompiledPlan, Vec<RecordBatch>) {
    run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"))
}

fn err(sql: &str, settings: &[(&str, &str)]) -> String {
    match run(sql, settings) {
        Ok((_, b)) => panic!("{sql}: expected an error, got {b:?}"),
        Err(e) => e,
    }
}

/// Primitive leaves of a (possibly nested) column in storage order, widened to `i64`.
fn leaves(arr: &ArrayRef, out: &mut Vec<Option<i64>>) {
    macro_rules! prim {
        ($t:ty) => {{
            let a = arr.as_primitive::<$t>();
            out.extend((0..a.len()).map(|i| a.is_valid(i).then(|| a.value(i) as i64)));
        }};
    }
    match arr.data_type() {
        ArrowType::List(_) => leaves(arr.as_list::<i32>().values(), out),
        ArrowType::Struct(_) => arr
            .as_struct()
            .columns()
            .iter()
            .for_each(|c| leaves(c, out)),
        ArrowType::Map(..) => {
            let m = arr.as_map();
            leaves(m.keys(), out);
            leaves(m.values(), out);
        }
        ArrowType::Time64(TimeUnit::Nanosecond) => prim!(Time64NanosecondType),
        ArrowType::Interval(IntervalUnit::YearMonth) => prim!(IntervalYearMonthType),
        ArrowType::Duration(TimeUnit::Microsecond) => prim!(DurationMicrosecondType),
        ArrowType::Int32 => prim!(Int32Type),
        ArrowType::Int64 => prim!(Int64Type),
        other => panic!("unexpected leaf type {other:?}"),
    }
}

fn col_leaves(batches: &[RecordBatch], col: usize) -> Vec<Option<i64>> {
    let mut out = Vec::new();
    batches.iter().for_each(|b| leaves(b.column(col), &mut out));
    out
}

/// The Arrow type of a field all the way down: every unit, every nullability flag (`?`), and
/// the `SPARK::time::precision` metadata of every TIME field.
fn shape(field: &ArrowField) -> String {
    let ty = match field.data_type() {
        ArrowType::List(e) => format!("list<{}>", shape(e)),
        ArrowType::Struct(fs) => {
            let fields: Vec<_> = fs.iter().map(|f| format!("{}:{}", f.name(), shape(f))).collect();
            format!("struct<{}>", fields.join(","))
        }
        ArrowType::Map(entries, _) => {
            let ArrowType::Struct(kv) = entries.data_type() else {
                panic!("map entries must be a struct");
            };
            format!("map<{},{}>", shape(&kv[0]), shape(&kv[1]))
        }
        ArrowType::Time64(TimeUnit::Nanosecond) => format!(
            "time64ns({})",
            field
                .metadata()
                .get(TIME_PRECISION_METADATA_KEY)
                .map_or("missing", String::as_str)
        ),
        ArrowType::Interval(IntervalUnit::YearMonth) => "interval_ym".into(),
        ArrowType::Duration(TimeUnit::Microsecond) => "duration_us".into(),
        other => format!("{other:?}").to_lowercase(),
    };
    format!("{ty}{}", if field.is_nullable() { "?" } else { "" })
}

fn shapes(batches: &[RecordBatch]) -> Vec<String> {
    batches[0].schema().fields().iter().map(|f| shape(f)).collect()
}

fn types(c: &CompiledPlan) -> Vec<String> {
    c.output_fields
        .iter()
        .map(|f| spark_simple_type(&f.ty))
        .collect()
}

const H: i64 = 3_600_000_000_000; // one hour in TIME nanoseconds
const DAY: i64 = 86_400_000_000; // one day in interval microseconds

#[test]
fn nested_time_and_interval_values_keep_physical_encoding_and_metadata() {
    let (c, b) = ok("SELECT \
        array(TIME'01:00:00', NULL, CAST('23:59:59.999999999' AS TIME(9))) AS a, \
        struct(make_ym_interval(-178956970, -8) AS y, INTERVAL '-0.000001' SECOND AS d, CAST('01:00:00.5' AS TIME(1)) AS t) AS s, \
        map(INTERVAL '1' DAY, TIME'02:00:00') AS m, \
        array(make_dt_interval(-106751991, -4, 0, -54.775808)) AS lo, \
        array(struct(array(CAST(NULL AS TIME(3))) AS inner), NULL) AS n");
    assert_eq!(
        types(&c),
        [
            "array<time(9)>",
            "struct<y:interval year to month,d:interval second,t:time(1)>",
            "map<interval day,time(6)>",
            "array<interval day to second>",
            "array<struct<inner:array<time(3)>>>",
        ]
    );
    assert_eq!(col_leaves(&b, 0), [Some(H), None, Some(24 * H - 1)]);
    assert_eq!(
        col_leaves(&b, 1),
        [Some(i32::MIN as i64), Some(-1), Some(H + 500_000_000)]
    );
    assert_eq!(col_leaves(&b, 2), [Some(DAY), Some(2 * H)]);
    assert_eq!(col_leaves(&b, 3), [Some(i64::MIN)]);
    // Row 0 holds one NULL time; the NULL struct row contributes no child values that matter.
    assert_eq!(col_leaves(&b, 4).first(), Some(&None));
    assert!(b[0].column(4).as_list::<i32>().values().is_null(1));

    // The values above say nothing about the wire type: months must travel as an Arrow
    // year-month interval and microseconds as a duration, not as the integers they hold.
    assert_eq!(
        shapes(&b),
        [
            "list<time64ns(9)?>",
            "struct<y:interval_ym,d:duration_us,t:time64ns(1)?>",
            "map<duration_us,time64ns(6)>",
            "list<duration_us>",
            "list<struct<inner:list<time64ns(3)?>>?>",
        ]
    );
}

// A NULL struct hides its children, so a child Spark declares NOT NULL has no value to carry.
#[test]
fn null_struct_masks_its_non_nullable_temporal_children() {
    let (_, b) = ok("SELECT if(id = 0, named_struct('t', TIME'01:00:00', 'y', INTERVAL '1' YEAR, \
        'd', INTERVAL '1' DAY), NULL) AS s FROM range(2)");
    assert_eq!(
        shapes(&b),
        ["struct<t:time64ns(6),y:interval_ym,d:duration_us>?"]
    );
    let s = b[0].column(0).as_struct();
    assert_eq!((s.is_valid(0), s.is_valid(1)), (true, false));
    let first: Vec<_> = col_leaves(&b, 0).into_iter().step_by(2).collect();
    assert_eq!(first, [Some(H), Some(12), Some(DAY)]);
}

#[test]
fn accessors_comparisons_and_grouping_over_nested_temporal_values() {
    let (c, b) = ok("SELECT \
        array(INTERVAL '1' YEAR)[0], get(array(INTERVAL '1' YEAR), 5), element_at(array(TIME'01:00:00'), -1), \
        struct(INTERVAL '1' YEAR, TIME'01:00:00').col2, map(1, array(INTERVAL '-1' DAY))[1][0], \
        map(TIME'01:00:00', 7)[CAST('01:00:00' AS TIME(3))], \
        element_at(map(CAST('01:00:00.123456789' AS TIME(9)), 1), TIME'01:00:00.123456')");
    assert_eq!(
        types(&c),
        [
            "interval year",
            "interval year",
            "time(6)",
            "time(6)",
            "interval day",
            "int",
            "int"
        ]
    );
    let got: Vec<_> = (0..7).map(|i| col_leaves(&b, i)[0]).collect();
    assert_eq!(
        got,
        [Some(12), None, Some(H), Some(H), Some(-DAY), Some(7), None]
    );

    // Equality is on the physical value after widening: 1 YEAR == 12 MONTH, TIME(6) == TIME(9).
    let (_, b) = ok("SELECT \
        array(INTERVAL '1' YEAR) = array(INTERVAL '12' MONTH), \
        struct(TIME'01:00:00', INTERVAL '1' DAY) IN (struct(TIME'01:00:00', INTERVAL '24' HOUR)), \
        array(TIME'01:00:00') < array(CAST('01:00:00.000000001' AS TIME(9))), \
        array(INTERVAL '1' YEAR) IS NULL");
    let bools: Vec<_> = (0..4)
        .map(|i| b[0].column(i).as_boolean().value(0))
        .collect();
    assert_eq!(bools, [true, true, true, false]);

    let (c, b) = ok(
        "SELECT sort_array(array(INTERVAL '3' YEAR, INTERVAL '1' MONTH, NULL, INTERVAL '-2' YEAR)), \
        sort_array(array(TIME'03:00:00', TIME'01:00:00'), false)",
    );
    assert_eq!(
        types(&c),
        ["array<interval year to month>", "array<time(6)>"]
    );
    assert_eq!(col_leaves(&b, 0), [None, Some(-24), Some(1), Some(36)]);
    assert_eq!(col_leaves(&b, 1), [Some(3 * H), Some(H)]);

    let (c, b) = ok(
        "SELECT x, count(*) AS c FROM (SELECT array(INTERVAL '1' YEAR) x UNION ALL \
        SELECT array(INTERVAL '12' MONTH) UNION ALL SELECT array(INTERVAL '2' MONTH)) GROUP BY x ORDER BY x",
    );
    assert_eq!(types(&c), ["array<interval year to month>", "bigint"]);
    assert_eq!(col_leaves(&b, 0), [Some(2), Some(12)]);
    assert_eq!(col_leaves(&b, 1), [Some(1), Some(2)]);

    for (sql, class) in [
        (
            "SELECT element_at(map(INTERVAL '1' YEAR, 1), INTERVAL '12' MONTH)",
            "MAP_FUNCTION_DIFF_TYPES",
        ),
        (
            "SELECT element_at(map(TIME'01:00:00', 1), '01:00:00')",
            "MAP_FUNCTION_DIFF_TYPES",
        ),
        (
            "SELECT map(INTERVAL '1' DAY, 1)[INTERVAL '24' HOUR]",
            "UNEXPECTED_INPUT_TYPE",
        ),
        (
            "SELECT sort_array(array(map(INTERVAL '1' YEAR, 1)))",
            "INVALID_ORDERING_TYPE",
        ),
        (
            "SELECT m FROM (SELECT map(INTERVAL '1' YEAR, 1) m) ORDER BY m",
            "INVALID_ORDERING_TYPE",
        ),
        ("SELECT array('x', TIME'02:00:00')", "CAST_INVALID_INPUT"),
    ] {
        let e = err(sql, &[]);
        assert!(e.contains(class), "{sql}: expected {class}, got {e}");
    }
    for sql in [
        "SELECT array(1, INTERVAL '1' YEAR)",
        "SELECT array(true, INTERVAL '1' YEAR)",
    ] {
        let e = err(sql, LEGACY);
        assert!(e.contains("DATA_DIFF_TYPES"), "{sql}: {e}");
    }
}

#[test]
fn widening_truncates_like_spark_casts() {
    // Widening to the common type keeps the value; an explicit narrower target truncates.
    let (c, b) = ok("SELECT \
        array(INTERVAL '-1 02:03:04.5' DAY TO SECOND, INTERVAL '-5' DAY), \
        CAST(array(INTERVAL '-1 02:03:04.5' DAY TO SECOND) AS ARRAY<INTERVAL DAY TO HOUR>), \
        CAST(array(INTERVAL '-1-11' YEAR TO MONTH) AS ARRAY<INTERVAL YEAR>), \
        CAST(struct(TIME'01:02:03.123456' AS a, INTERVAL '1-1' YEAR TO MONTH AS b) AS STRUCT<a: TIME(0), b: INTERVAL YEAR>), \
        array(map(INTERVAL '1' YEAR, 1), map(INTERVAL '1-1' YEAR TO MONTH, 2)), \
        array('01:00:00', CAST('02:00:00' AS TIME(3)))");
    assert_eq!(
        types(&c),
        [
            "array<interval day to second>",
            "array<interval day to hour>",
            "array<interval year>",
            "struct<a:time(0),b:interval year>",
            "array<map<interval year to month,int>>",
            "array<time(3)>",
        ]
    );
    let dt = -(DAY + 2 * 3_600_000_000 + 3 * 60_000_000 + 4_500_000);
    assert_eq!(col_leaves(&b, 0), [Some(dt), Some(-5 * DAY)]);
    assert_eq!(col_leaves(&b, 1), [Some(-(DAY + 2 * 3_600_000_000))]);
    assert_eq!(col_leaves(&b, 2), [Some(-12)]);
    assert_eq!(
        col_leaves(&b, 3),
        [Some(H + 2 * 60_000_000_000 + 3_000_000_000), Some(12)]
    );
    assert_eq!(col_leaves(&b, 4), [Some(12), Some(13), Some(1), Some(2)]);
    assert_eq!(col_leaves(&b, 5), [Some(H), Some(2 * H)]);

    // Truncating a map key could make two keys equal; that stays unproven.
    for sql in [
        "SELECT array(map(INTERVAL '1' HOUR, 1), map(INTERVAL '1' DAY, 2))",
        "SELECT array(map(TIME'01:00:00', 1), map(CAST('01:00:00' AS TIME(3)), 2))",
        "SELECT CAST(map(INTERVAL '1-1' YEAR TO MONTH, 1) AS MAP<INTERVAL YEAR, INT>)",
    ] {
        let e = err(sql, &[]);
        assert!(
            e.contains("[U-"),
            "{sql}: expected a fail-closed rejection, got {e}"
        );
    }
}

#[test]
fn unproven_functions_over_nested_temporal_values_fail_closed() {
    for sql in [
        "SELECT size(array(INTERVAL '1' YEAR))",
        "SELECT array_contains(array(INTERVAL '1' YEAR), INTERVAL '1' YEAR)",
        "SELECT map_keys(map(INTERVAL '1' YEAR, 1))",
        "SELECT array_join(array(INTERVAL '1' YEAR), ',')",
        "SELECT concat(array(TIME'01:00:00'), array(TIME'02:00:00'))",
        "SELECT reverse(array(TIME'01:00:00'))",
        "SELECT try_element_at(array(TIME'01:00:00'), 1)",
        "SELECT greatest(array(INTERVAL '1' YEAR), array(INTERVAL '2' MONTH))",
        "SELECT to_json(array(INTERVAL '1' YEAR))",
        "SELECT CAST(array(INTERVAL '1' YEAR) AS STRING)",
        "SELECT CAST(array(1) AS ARRAY<INTERVAL YEAR>)",
        "SELECT CAST(array('1') AS ARRAY<INTERVAL YEAR>)",
        // Spark: DATATYPE_MISMATCH.DATA_DIFF_TYPES and array<time(6)> respectively.
        "SELECT coalesce(array(INTERVAL '1' YEAR), array(INTERVAL '1' DAY))",
        "SELECT if(true, array(TIME'01:00:00'), array('x'))",
        // Spark: array<time(6)> for both; the nested string cast is not implemented.
        "SELECT array(TIME'01:00:00') IN (array('01:00:00'))",
        "SELECT array(TIME'01:00:00') UNION ALL SELECT array('01:00:00')",
        // Spark: DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE. A NULL format or a constant argument
        // must not let the call fold to NULL before its inputs are looked at.
        "SELECT date_format(array(INTERVAL '1' DAY), NULL)",
        "SELECT try_to_timestamp(array(TIME'01:00:00'), NULL)",
        "SELECT round(1.5, CAST(NULL AS ARRAY<TIME(6)>))",
        "SELECT max(x) FROM (SELECT array(INTERVAL '1' YEAR) x)",
        "SELECT first(x) FROM (SELECT struct(TIME'01:00:00') x)",
    ] {
        let e = compile_sql(sql, &[]).expect_err(sql);
        assert_eq!(e.code(), tonic::Code::Unimplemented, "{sql}: {e}");
        assert!(e.message().contains("[U-"), "{sql}: {e}");
    }
    // Counting rows never looks inside the value.
    let (_, b) = ok("SELECT count(x) FROM (SELECT array(INTERVAL '1' YEAR) x)");
    assert_eq!(col_leaves(&b, 0), [Some(1)]);
}

#[test]
fn variant_codec_rejects_unrepresentable_temporal_values() {
    fn decode(
        nullable: bool,
        ty: ArrowType,
        add: impl FnOnce(&mut VariantBuilder),
    ) -> Result<ArrayRef, tonic::Status> {
        let mut vb = VariantBuilder::new();
        vb.begin_array();
        add(&mut vb);
        vb.end_array().unwrap();
        let bytes = vb.finish_into_vec().unwrap();
        let col: ArrayRef = Arc::new(BinaryArray::from(vec![Some(bytes.as_slice())]));
        let field = Arc::new(ArrowField::new(
            "a",
            ArrowType::List(Arc::new(ArrowField::new("element", ty, nullable))),
            true,
        ));
        crate::variant_arrow::decode_variant_bin_column(&col, &field)
    }
    let time = || ArrowType::Time64(TimeUnit::Nanosecond);
    let ym = || ArrowType::Interval(IntervalUnit::YearMonth);
    let dt = || ArrowType::Duration(TimeUnit::Microsecond);

    assert!(decode(true, time(), |b| b.add_i64(24 * H - 1)).is_ok());
    assert!(decode(true, time(), |b| b.add_i64(24 * H)).is_err());
    assert!(decode(true, time(), |b| b.add_i64(-1)).is_err());
    assert!(decode(true, ym(), |b| b.add_i64(i32::MIN as i64)).is_ok());
    assert!(decode(true, ym(), |b| b.add_i64(i32::MAX as i64 + 1)).is_err());
    assert!(decode(true, dt(), |b| b.add_i64(i64::MIN)).is_ok());
    for ty in [time(), ym(), dt()] {
        assert!(
            decode(true, ty.clone(), |b| b.add_f64(1.0)).is_err(),
            "{ty:?}: wrong variant kind"
        );
        assert!(
            decode(true, ty.clone(), |b| b.add_json_null()).is_ok(),
            "{ty:?}: nullable NULL"
        );
        assert!(
            decode(false, ty.clone(), |b| b.add_json_null()).is_err(),
            "{ty:?}: NULL in non-nullable"
        );
    }
}

fn f64s(b: &[RecordBatch]) -> Vec<Option<f64>> {
    let b = &b[0];
    (0..b.num_columns())
        .map(|i| {
            let a = b.column(i).as_primitive::<Float64Type>();
            a.is_valid(0).then(|| a.value(0))
        })
        .collect()
}

#[test]
fn signum_matches_spark_for_doubles_and_intervals() {
    let (c, b) = ok(
        "SELECT signum(1.5D), sign(-2), signum(INTERVAL '-10' YEAR), sign(INTERVAL '0' SECOND), \
        signum(make_ym_interval(-178956970, -8)), signum(make_dt_interval(-106751991, -4, 0, -54.775808)), \
        signum(CAST('-Infinity' AS DOUBLE)), signum(CAST(NULL AS INTERVAL DAY)), signum('3'), signum(1.5BD)",
    );
    assert_eq!(
        f64s(&b),
        [
            Some(1.0),
            Some(-1.0),
            Some(-1.0),
            Some(0.0),
            Some(-1.0),
            Some(-1.0),
            Some(-1.0),
            None,
            Some(1.0),
            Some(1.0)
        ]
    );
    // Spark reports SIGNUM as always nullable and prints the function name as written.
    assert!(
        c.output_fields
            .iter()
            .all(|f| f.nullable && spark_simple_type(&f.ty) == "double")
    );
    assert_eq!(c.output_fields[0].name, "SIGNUM(1.5)");
    assert_eq!(c.output_fields[1].name, "sign(-2)");
    assert_eq!(c.output_fields[2].name, "SIGNUM(INTERVAL '-10' YEAR)");

    // Zero keeps its sign and NaN stays NaN, as java.lang.Math.signum does.
    let (_, b) = ok("SELECT signum(-0.0D), signum(0.0D), signum(CAST('NaN' AS DOUBLE))");
    let v = f64s(&b);
    assert!(v[0].unwrap() == 0.0 && v[0].unwrap().is_sign_negative());
    assert!(v[1].unwrap() == 0.0 && v[1].unwrap().is_sign_positive());
    assert!(v[2].unwrap().is_nan());

    for sql in [
        "SELECT signum(TIME'01:00:00')",
        "SELECT signum(DATE'2020-01-01')",
        "SELECT signum(array(1))",
    ] {
        let e = err(sql, &[]);
        assert!(e.contains("UNEXPECTED_INPUT_TYPE"), "{sql}: {e}");
    }
}

#[test]
fn interval_width_bucket_matches_spark() {
    let (c, b) = ok("SELECT \
        width_bucket(INTERVAL '1' YEAR, INTERVAL '0' YEAR, INTERVAL '10' YEAR, 10), \
        width_bucket(INTERVAL '5' YEAR, INTERVAL '10' YEAR, INTERVAL '0' YEAR, 10), \
        width_bucket(INTERVAL '11' DAY, INTERVAL '0' DAY, INTERVAL '10' DAY, 10), \
        width_bucket(INTERVAL '-1' DAY, INTERVAL '0' DAY, INTERVAL '10' DAY, 10), \
        width_bucket(INTERVAL '10' DAY, INTERVAL '10' DAY, INTERVAL '0' DAY, 10), \
        width_bucket(INTERVAL '1' YEAR, INTERVAL '1' YEAR, INTERVAL '1' YEAR, 10), \
        width_bucket(INTERVAL '1' YEAR, INTERVAL '0' YEAR, INTERVAL '10' YEAR, 0), \
        width_bucket(INTERVAL '5' DAY, INTERVAL '0' DAY, INTERVAL '10' DAY, 9223372036854775807), \
        width_bucket(INTERVAL '1' YEAR, INTERVAL '0' YEAR, INTERVAL '10' YEAR, NULL), \
        width_bucket(CAST(NULL AS INTERVAL YEAR), INTERVAL '0' YEAR, INTERVAL '10' YEAR, 10), \
        width_bucket(INTERVAL '-1' YEAR, INTERVAL -'1-2' YEAR TO MONTH, INTERVAL '1-2' YEAR TO MONTH, 10), \
        width_bucket(array(INTERVAL '5' DAY)[0], INTERVAL '0' DAY, INTERVAL '10' DAY, 10)");
    let got: Vec<_> = (0..b[0].num_columns())
        .map(|i| col_leaves(&b, i)[0])
        .collect();
    assert_eq!(
        got,
        [
            Some(2),
            Some(6),
            Some(11),
            Some(0),
            Some(1),
            None,
            None,
            None,
            None,
            None,
            Some(1),
            Some(6)
        ]
    );
    assert!(
        c.output_fields
            .iter()
            .all(|f| f.nullable && spark_simple_type(&f.ty) == "bigint")
    );

    for (sql, class) in [
        (
            "SELECT width_bucket(INTERVAL '1' YEAR, INTERVAL '0' DAY, INTERVAL '10' DAY, 10)",
            "DATA_DIFF_TYPES",
        ),
        (
            "SELECT width_bucket(1, INTERVAL '0' YEAR, INTERVAL '10' YEAR, 10)",
            "DATA_DIFF_TYPES",
        ),
        (
            "SELECT width_bucket(NULL, INTERVAL '0' YEAR, INTERVAL '10' YEAR, 10)",
            "DATA_DIFF_TYPES",
        ),
        (
            "SELECT width_bucket(TIME'01:00:00', TIME'00:00:00', TIME'10:00:00', 10)",
            "UNEXPECTED_INPUT_TYPE",
        ),
    ] {
        let e = err(sql, &[]);
        assert!(e.contains(class), "{sql}: expected {class}, got {e}");
    }
    // All four inputs are type-checked before the interval families are compared.
    let e = err(
        "SELECT width_bucket(INTERVAL '1' YEAR, INTERVAL '0' DAY, INTERVAL '10' DAY, TRUE)",
        &[],
    );
    assert!(e.contains("UNEXPECTED_INPUT_TYPE") && e.contains("BIGINT"), "{e}");

    // The bucket count is cast to BIGINT like any other input, constant or not.
    for (count, from) in [
        ("10.7", ""),
        ("'10'", ""),
        ("5 + 5", ""),
        ("id + 10", " FROM range(1)"),
    ] {
        let sql = format!(
            "SELECT width_bucket(INTERVAL '1' YEAR, INTERVAL '0' YEAR, INTERVAL '10' YEAR, {count}){from}"
        );
        let (_, b) = ok(&sql);
        assert_eq!(col_leaves(&b, 0), [Some(2)], "{sql}");
    }

    // Microseconds beyond 2^53 are read as the nearest DOUBLE, as `Number.doubleValue` does:
    // 100000000 days plus 1 and plus 3 microseconds are the same DOUBLE, so that range is empty.
    let (_, b) = ok("SELECT \
        width_bucket(INTERVAL '106751990' DAY, INTERVAL '-106751991' DAY, INTERVAL '106751991' DAY, 1000000), \
        width_bucket(make_dt_interval(100000000, 0, 0, 0.000001), make_dt_interval(100000000), make_dt_interval(100000000, 0, 0, 0.000003), 2), \
        width_bucket(make_dt_interval(106751991, 4, 0, 54.775807), make_dt_interval(0), make_dt_interval(106751991, 4, 0, 54.775806), 10), \
        width_bucket(INTERVAL '1' YEAR, INTERVAL '0' YEAR, INTERVAL '10' YEAR, 9223372036854775806)");
    let got: Vec<_> = (0..4).map(|i| col_leaves(&b, i)[0]).collect();
    assert_eq!(
        got,
        [Some(1_000_000), None, Some(11), Some(922_337_203_685_477_633)]
    );

    // (0, -2^53, 1) microseconds with 2^63 - 2 buckets: both differences round to 2^53, the
    // product reaches 2^63, and Spark's `+ 1` wraps to `Long.MinValue`. The row is refused.
    let e = err(
        "SELECT width_bucket(INTERVAL '0' SECOND, make_dt_interval(0, 0, 0, -9007199254.740992), \
        INTERVAL '0.000001' SECOND, 9223372036854775806)",
        &[],
    );
    assert!(e.starts_with("RUNTIME: U-overflow"), "{e}");
}

#[test]
fn map_key_lookups_follow_spark_implicit_casts() {
    let int = |sql: &str, settings: &[(&str, &str)]| {
        let (_, b) = run(sql, settings).unwrap_or_else(|e| panic!("{sql}: {e}"));
        col_leaves(&b, 0)[0]
    };
    const M3: &str = "map(CAST('01:00:00.123' AS TIME(3)), 7)";

    // `element_at` casts both sides to the common key type. A lookup key is cast in place; a
    // stored key is only left alone where that cast changes nothing.
    for (sql, expected) in [
        ("SELECT element_at(map(array(TIME'01:00:00'), 7), array(CAST('01:00:00' AS TIME(3))))", Some(7)),
        ("SELECT element_at(map(named_struct('a', TIME'01:00:00'), 7), named_struct('a', CAST('01:00:00' AS TIME(3))))", Some(7)),
        ("SELECT map(TIME'01:00:00.123456', 7)[CAST('01:00:00.123' AS TIME(3))]", None),
    ] {
        assert_eq!(int(sql, &[]), expected, "{sql}");
    }
    assert_eq!(
        int("SELECT element_at(map(array(TIME'01:00:00'), 7), array(CAST('01:00:00' AS TIME(3))))", LEGACY),
        Some(7)
    );
    // `map[key]` casts the key to the map's key type. Only outside ANSI mode may that narrow
    // a TIME, and the cast truncates: 01:00:00.123456 finds the 01:00:00.123 entry.
    let narrowing = format!("SELECT {M3}[TIME'01:00:00.123456']");
    assert_eq!(int(&narrowing, LEGACY), Some(7));
    let e = err(&narrowing, &[]);
    assert!(e.contains("UNEXPECTED_INPUT_TYPE"), "{e}");

    // No implicit cast changes an interval qualifier, however deep the key nests, and outside
    // ANSI mode none reaches into a STRUCT.
    for (sql, settings, class) in [
        ("SELECT element_at(map(array(INTERVAL '1-0' YEAR TO MONTH), 7), array(INTERVAL '1' YEAR))", &[][..], "MAP_FUNCTION_DIFF_TYPES"),
        ("SELECT element_at(map(array(INTERVAL '1' YEAR), 7), array(INTERVAL '1-0' YEAR TO MONTH))", &[], "MAP_FUNCTION_DIFF_TYPES"),
        ("SELECT element_at(map(named_struct('a', INTERVAL '1-0' YEAR TO MONTH), 7), named_struct('a', INTERVAL '1' YEAR))", &[], "MAP_FUNCTION_DIFF_TYPES"),
        ("SELECT element_at(map(array(INTERVAL '1-0' YEAR TO MONTH), 7), array(INTERVAL '1' YEAR))", LEGACY, "MAP_FUNCTION_DIFF_TYPES"),
        ("SELECT element_at(map(named_struct('a', TIME'01:00:00'), 7), named_struct('a', CAST('01:00:00' AS TIME(3))))", LEGACY, "MAP_FUNCTION_DIFF_TYPES"),
        ("SELECT element_at(map(named_struct('a', 1L), 7), named_struct('a', 1))", LEGACY, "MAP_FUNCTION_DIFF_TYPES"),
        ("SELECT map(array(INTERVAL '1-0' YEAR TO MONTH), 1)[array(INTERVAL '1' YEAR)]", &[], "UNEXPECTED_INPUT_TYPE"),
        ("SELECT map(array(INTERVAL '1-0' YEAR TO MONTH), 1)[array(INTERVAL '1' YEAR)]", LEGACY, "UNEXPECTED_INPUT_TYPE"),
    ] {
        let e = err(sql, settings);
        assert!(e.contains(class), "{sql}: expected {class}, got {e}");
    }

    // Spark answers these (or rejects them for a reason not modelled here); a stored key that
    // would need rewriting and a TIME cast to or from DATE / TIMESTAMP are not proven.
    for sql in [
        "SELECT element_at(map(array(CAST('01:00:00' AS TIME(3))), 7), array(TIME'01:00:00'))",
        "SELECT element_at(map(CAST('01:00:00' AS TIME(3)), 7), TIME'01:00:00')",
        "SELECT map(TIME'01:00:00', 1)[TIMESTAMP_NTZ'2020-01-01 01:00:00']",
        "SELECT map(TIME'01:00:00', 1)[DATE'2020-01-01']",
        "SELECT map(DATE'2020-01-01', 1)[TIME'01:00:00']",
        "SELECT map(TIMESTAMP'2020-01-01 01:00:00', 1)[TIME'01:00:00']",
        "SELECT map(array(TIME'01:00:00'), 1)[array(CAST('01:00:00' AS TIME(3)))]",
        "SELECT map(array(CAST('01:00:00' AS TIME(3))), 1)[array(TIME'01:00:00')]",
    ] {
        for settings in [&[][..], LEGACY] {
            let e = err(sql, settings);
            assert!(e.contains("[U-cast-pair]"), "{sql}: {e}");
        }
    }
}

#[test]
fn try_cast_of_nested_temporal_values_is_nullable_unless_an_upcast() {
    // `Cast.canUpCast` takes two TIME precisions for an up-cast only when they are equal, and
    // any two qualifiers of one interval family always.
    let c = compile_sql(
        "SELECT \
        TRY_CAST(array(TIME'01:02:03.123456') AS ARRAY<TIME(3)>), \
        TRY_CAST(array(TIME'01:02:03.123456') AS ARRAY<TIME(9)>), \
        TRY_CAST(array(TIME'01:02:03.123456') AS ARRAY<TIME(6)>), \
        TRY_CAST(array(INTERVAL '1' YEAR) AS ARRAY<INTERVAL YEAR TO MONTH>), \
        TRY_CAST(array(INTERVAL '1-1' YEAR TO MONTH) AS ARRAY<INTERVAL YEAR>), \
        TRY_CAST(array(INTERVAL '1 02' DAY TO HOUR) AS ARRAY<INTERVAL DAY>), \
        TRY_CAST(struct(TIME'01:02:03.123456' AS a, 1 AS b) AS STRUCT<a: TIME(0), b: BIGINT>), \
        TRY_CAST(map(TIME'01:00:00', INTERVAL '1' YEAR) AS MAP<TIME(9), INTERVAL YEAR TO MONTH>), \
        CAST(array(TIME'01:02:03.123456') AS ARRAY<TIME(3)>)",
        &[],
    )
    .expect("try_cast");
    let nullable: Vec<_> = c.output_fields.iter().map(|f| f.nullable).collect();
    assert_eq!(
        nullable,
        [true, true, false, false, false, false, true, true, false]
    );
}

#[test]
fn nested_temporal_values_in_subqueries_joins_and_partitions() {
    // Two qualifiers of one family, or two TIME precisions, widen to a common type first.
    for sql in [
        "SELECT array(INTERVAL '1' YEAR) IN (SELECT array(INTERVAL '12' MONTH))",
        "SELECT array(TIME'01:00:00') IN (SELECT array(CAST('01:00:00' AS TIME(3))))",
    ] {
        let (_, b) = ok(sql);
        assert!(b[0].column(0).as_boolean().value(0), "{sql}");
    }
    for (sql, expected) in [
        (
            "SELECT a.x FROM (SELECT array(INTERVAL '1' YEAR) x) a \
            JOIN (SELECT array(INTERVAL '12' MONTH) y) b ON a.x = b.y",
            12,
        ),
        (
            "SELECT a.x FROM (SELECT array(TIME'01:00:00') x) a \
            JOIN (SELECT array(CAST('01:00:00' AS TIME(3))) y) b ON a.x = b.y",
            H,
        ),
    ] {
        let (_, b) = ok(sql);
        assert_eq!(col_leaves(&b, 0), [Some(expected)], "{sql}");
    }
    // Spark partitions on the widened array and counts 2 for both rows; a window over a
    // complex partition key is not implemented.
    let e = err(
        "SELECT x, count(*) OVER (PARTITION BY x) AS c FROM \
        (SELECT array(INTERVAL '1' YEAR) x UNION ALL SELECT array(INTERVAL '12' MONTH))",
        &[],
    );
    assert!(e.contains("[U-window-call]"), "{e}");
}

#[test]
fn kernel_restore_rejects_foreign_signatures_and_payloads() {
    use GooseType::{Float64, Int32, Int64, Utf8, Variant};
    let reg = spark_udf_registry();
    let restores = |name: &str, args: &[GooseType], ret: GooseType, fallible: bool, payload: &[u8]| {
        let fallibility = if fallible {
            goose_ir::Fallibility::Fallible
        } else {
            goose_ir::Fallibility::Infallible
        };
        reg.restore(
            &goose_ir::ExternalScalarRef {
                id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
                payload: payload.to_vec(),
                argument_types: args.to_vec(),
                return_type: ret,
                volatility: goose_ir::Volatility::Immutable,
                fallibility,
                nullable: !["signum", "sec", "csc", "cot"].contains(&name),
                null_handling: goose_ir::NullHandling::Strict,
            },
            "test",
        )
        .is_ok()
    };

    let signum = |args: &[GooseType], payload: &[u8]| restores("signum", args, Float64, false, payload);
    for ty in [Float64, Int32, Int64] {
        assert!(signum(&[ty.clone()], &[]), "{ty:?}");
        assert!(!signum(&[ty], &[1]));
    }
    assert!(!signum(&[], &[]));
    assert!(!signum(&[Utf8], &[]));
    assert!(!signum(&[Int32, Int32], &[]));

    // Only the interval form of `width_bucket` can refuse a row, so only it is fallible.
    let bucket = |args: &[GooseType], payload: &[u8]| {
        restores("width_bucket", args, Int64, args.first() != Some(&Float64), payload)
    };
    for ty in [Float64, Int32, Int64] {
        let args = [ty.clone(), ty.clone(), ty.clone(), Int64];
        assert!(bucket(&args, &[]), "{ty:?}");
        assert!(!bucket(&args, &[1]));
        assert!(!bucket(&[ty.clone(), ty.clone(), ty, Int32], &[]));
        assert!(!bucket(&args[..3], &[]));
    }
    // Months and microseconds never mix, and neither mixes with DOUBLE.
    assert!(!bucket(&[Int32, Int64, Int64, Int64], &[]));
    assert!(!bucket(&[Int64, Int64, Int32, Int64], &[]));
    assert!(!bucket(&[Float64, Int64, Int64, Int64], &[]));
    assert!(!bucket(&[Utf8, Utf8, Utf8, Int64], &[]));

    // The reciprocal trigonometric kernels take one DOUBLE and nothing else.
    for name in ["sec", "csc", "cot"] {
        let recip = |args: &[GooseType], payload: &[u8]| restores(name, args, Float64, false, payload);
        assert!(recip(&[Float64], &[]), "{name}");
        assert!(!recip(&[Float64], &[1]), "{name}");
        assert!(!recip(&[Int32], &[]), "{name}");
        assert!(!recip(&[Int64], &[]), "{name}");
        assert!(!recip(&[Float64, Float64], &[]), "{name}");
    }
    let named = reg
        .restore(
            &goose_ir::ExternalScalarRef {
                id: FunctionId::new(SPARK_NAMESPACE, "cot", KERNEL_VERSION),
                payload: Vec::new(),
                argument_types: vec![Int32],
                return_type: Float64,
                volatility: goose_ir::Volatility::Immutable,
                fallibility: goose_ir::Fallibility::Infallible,
                nullable: false,
                null_handling: goose_ir::NullHandling::Strict,
            },
            "test",
        )
        .err()
        .map(|e| format!("{e:?}"))
        .unwrap_or_default();
    assert!(named.contains("spark.cot expects 1 DOUBLE argument"), "{named}");

    let widen = |json: &str| restores("complex_widen", &[Variant], Variant, false, json.as_bytes());
    assert!(widen(r#"{"tree":{"Map":{"key":"Pass","value":"YmTruncateToYear"}}}"#));
    assert!(widen(r#"{"tree":{"Array":{"TimeTruncate":3}}}"#));
    assert!(widen(r#"{"tree":{"Map":{"key":"Pass","value":"DecimalToFloat64"}}}"#));
    for bad in [
        r#"{"tree":"Pass","unknown":1}"#,
        r#"{"tree":{"Map":{"key":"Pass","value":"Pass","extra":1}}}"#,
        r#"{"tree":{"DecimalToDecimal":{"from_scale":1,"to_scale":2,"extra":0}}}"#,
        // A truncated key could collide with another key, wherever in the key it sits.
        r#"{"tree":{"Map":{"key":"YmTruncateToYear","value":"Pass"}}}"#,
        r#"{"tree":{"Map":{"key":{"TimeTruncate":3},"value":"Pass"}}}"#,
        r#"{"tree":{"Map":{"key":"DecimalToFloat64","value":"Pass"}}}"#,
        r#"{"tree":{"Map":{"key":{"Array":"DecimalToFloat64"},"value":"Pass"}}}"#,
        r#"{"tree":{"Map":{"key":{"Array":{"DtTruncate":1}},"value":"Pass"}}}"#,
        r#"{"tree":{"Map":{"key":{"Struct":["Pass",{"Array":{"TimeTruncate":0}}]},"value":"Pass"}}}"#,
        r#"{"tree":{"Map":{"key":{"Map":{"key":"Pass","value":"YmTruncateToYear"}},"value":"Pass"}}}"#,
    ] {
        assert!(!widen(bad), "{bad}");
    }
}

// The public entry point applies the payload checks itself, so a tree built in code cannot
// truncate a map key or carry a precision no TIME has.
#[test]
fn widen_validates_its_tree_before_rewriting() {
    let widen = |node: ComplexWidenNode| {
        let mut b = VariantBuilder::new();
        node.widen(VariantRef::Int(0), &mut b)
    };
    assert!(widen(ComplexWidenNode::Pass).is_ok());
    let e = widen(ComplexWidenNode::Map {
        key: Box::new(ComplexWidenNode::TimeTruncate(3)),
        value: Box::new(ComplexWidenNode::Pass),
    })
    .unwrap_err();
    assert!(e.contains("inside a map key"), "{e}");
    // Two DECIMAL keys one apart can round to the same DOUBLE.
    let e = widen(ComplexWidenNode::Map {
        key: Box::new(ComplexWidenNode::DecimalToFloat64),
        value: Box::new(ComplexWidenNode::Pass),
    })
    .unwrap_err();
    assert!(e.contains("inside a map key"), "{e}");
    let e = widen(ComplexWidenNode::TimeTruncate(10)).unwrap_err();
    assert!(e.contains("invalid TimeTruncate precision"), "{e}");
}

// 16777216 and 16777217 are the same FLOAT, so an integer map key is widened to a float only
// when the float holds it exactly. Map values and plain elements round as Spark's cast does.
#[test]
fn widen_refuses_an_integer_map_key_no_float_holds_exactly() {
    let map = |key: ComplexWidenNode, value: ComplexWidenNode, k: i64| {
        let mut src = VariantBuilder::new();
        src.begin_array();
        src.begin_array();
        src.add_i64(k);
        src.add_i64(k);
        src.end_array().unwrap();
        src.end_array().unwrap();
        let bytes = src.finish_into_vec().unwrap();
        let mut out = VariantBuilder::new();
        ComplexWidenNode::Map { key: Box::new(key), value: Box::new(value) }
            .widen(VariantRef::from_bytes(&bytes).unwrap(), &mut out)
    };
    use ComplexWidenNode::{Array, IntToFloat32, IntToFloat64, Pass};
    for k in [16_777_216, -16_777_216, 127] {
        assert!(map(IntToFloat32, Pass, k).is_ok(), "{k}");
    }
    for k in [16_777_217, -16_777_217, i64::MAX, i64::MIN] {
        let e = map(IntToFloat32, Pass, k).unwrap_err();
        assert!(e.contains("outside the guaranteed-exact float range"), "{k}: {e}");
    }
    for k in [9_007_199_254_740_992, i64::from(i32::MIN)] {
        assert!(map(IntToFloat64, Pass, k).is_ok(), "{k}");
    }
    for k in [9_007_199_254_740_993, i64::MAX] {
        let e = map(IntToFloat64, Pass, k).unwrap_err();
        assert!(e.contains("outside the guaranteed-exact float range"), "{k}: {e}");
    }
    assert!(map(Pass, IntToFloat32, 16_777_217).is_ok());
    assert!(map(Pass, IntToFloat64, 9_007_199_254_740_993).is_ok());
    // The key check reaches a key nested inside the key.
    let mut src = VariantBuilder::new();
    src.begin_array();
    src.begin_array();
    src.begin_array();
    src.add_i64(16_777_217);
    src.end_array().unwrap();
    src.add_i64(0);
    src.end_array().unwrap();
    src.end_array().unwrap();
    let bytes = src.finish_into_vec().unwrap();
    let mut out = VariantBuilder::new();
    let e = ComplexWidenNode::Map { key: Box::new(Array(Box::new(IntToFloat32))), value: Box::new(Pass) }
        .widen(VariantRef::from_bytes(&bytes).unwrap(), &mut out)
        .unwrap_err();
    assert!(e.contains("outside the guaranteed-exact float range"), "{e}");
}

// A SQL view binds its columns with `UpCastRule.canUpCast`: two TIME precisions are an
// up-cast only when equal, at any depth, while any two qualifiers of one interval family
// are, and the cast then truncates to the view's qualifier.
#[tokio::test]
async fn temp_view_rebinding_follows_the_up_cast_rule() {
    use super::tpch22_tests::{TypedVal, exec_sql_command, exec_sql_query, make_server};
    let server = make_server();
    let sid = "complex-temporal-view-sess";
    let rebind = async |first: &str, second: &str, read: &str| {
        for sql in [
            format!("CREATE OR REPLACE TEMP VIEW b AS SELECT {first} AS c"),
            "CREATE OR REPLACE TEMP VIEW v AS SELECT * FROM b".to_owned(),
            format!("CREATE OR REPLACE TEMP VIEW b AS SELECT {second} AS c"),
        ] {
            exec_sql_command(&server, sid, &sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        exec_sql_query(&server, sid, &format!("SELECT {read} FROM v")).await.map(|(_, rows)| rows)
    };
    for (first, second, from, to) in [
        ("array(CAST('01:00:00' AS TIME(9)))", "array(TIME'01:00:00')", "ARRAY<TIME(6)>", "ARRAY<TIME(9)>"),
        ("array(TIME'01:00:00')", "array(CAST('01:00:00' AS TIME(9)))", "ARRAY<TIME(9)>", "ARRAY<TIME(6)>"),
        ("TIME'01:00:00'", "CAST('01:00:00' AS TIME(3))", "TIME(3)", "TIME(6)"),
    ] {
        let e = rebind(first, second, "*").await.unwrap_err();
        let expected = format!("[CANNOT_UP_CAST_DATATYPE] Cannot up cast b.c from \"{from}\" to \"{to}\".");
        assert!(e.message().starts_with(&expected), "{first} / {second}: {e}");
    }
    for (first, second, read, expected) in [
        (
            "INTERVAL '1 02:03:04' DAY TO SECOND",
            "INTERVAL '5' DAY",
            "CAST(c AS STRING)",
            "INTERVAL '5 00:00:00' DAY TO SECOND",
        ),
        ("INTERVAL '5' DAY", "INTERVAL '1 02:03:04' DAY TO SECOND", "CAST(c AS STRING)", "INTERVAL '1' DAY"),
        (
            "INTERVAL '1-2' YEAR TO MONTH",
            "INTERVAL '5' MONTH",
            "CAST(c AS STRING)",
            "INTERVAL '0-5' YEAR TO MONTH",
        ),
        (
            "array(INTERVAL '1' YEAR)",
            "array(INTERVAL '1-2' YEAR TO MONTH)",
            "CAST(c[0] AS STRING)",
            "INTERVAL '1' YEAR",
        ),
        ("'x'", "INTERVAL '5' DAY", "c", "INTERVAL '5' DAY"),
        ("'x'", "TIME'01:00:00'", "c", "01:00:00"),
    ] {
        let rows = rebind(first, second, read).await.unwrap_or_else(|e| panic!("{first} / {second}: {e}"));
        assert_eq!(rows, [[TypedVal::Utf8(expected.into())]], "{first} / {second}");
    }
}

// Legacy `In` promotes every operand to ARRAY<STRING> once one of them holds a string, so
// the TIME and INT operands are no mismatch there; that nested string cast is not
// implemented. ANSI mode has no such promotion and Spark reports the mismatch.
#[test]
fn legacy_in_list_with_a_string_operand_is_not_a_type_mismatch() {
    let sql = "SELECT array(TIME'01:00:00') IN (array(1), array('01:00:00'))";
    let e = err(sql, LEGACY);
    assert!(e.contains("[U-cast-pair]"), "{e}");
    let e = err(sql, &[]);
    assert!(e.contains("DATATYPE_MISMATCH.DATA_DIFF_TYPES"), "{e}");
    let e = err("SELECT array(TIME'01:00:00') IN (array(1), array(2))", LEGACY);
    assert!(e.contains("DATATYPE_MISMATCH.DATA_DIFF_TYPES"), "{e}");
    // ANSI folds the whole list too: the string operand coerces to TIME, but the INT one
    // after it does not, whichever pair fails first.
    let e = err("SELECT array(TIME'01:00:00') IN (array('01:00:00'), array(1))", &[]);
    assert!(e.contains("DATATYPE_MISMATCH.DATA_DIFF_TYPES"), "{e}");
    let e = err("SELECT array(TIME'01:00:00') IN (array('01:00:00'))", &[]);
    assert!(e.contains("[U-cast-pair]"), "{e}");
    // The promotion leaves BOOLEAN out, and a string inside a struct is not folded first, so
    // the INT and DATE fields meet before it can absorb them.
    for sql in [
        "SELECT array(1) IN (array(true), array('x'))",
        "SELECT array(true) IN (array('x'))",
        "SELECT struct(1) IN (struct(DATE '2020-01-01'), struct('x'))",
    ] {
        let e = err(sql, LEGACY);
        assert!(e.contains("DATATYPE_MISMATCH.DATA_DIFF_TYPES"), "{sql}: {e}");
    }
    // An untyped NULL coerces with everything but holds no string to promote the others.
    for settings in [&[][..], LEGACY] {
        let e = err("SELECT array(1) IN (array(true), NULL)", settings);
        assert!(e.contains("DATATYPE_MISMATCH.DATA_DIFF_TYPES"), "{e}");
    }
}

// `In` accepts differing struct field names only when every operand already has the same
// type. Widening goes through `findWiderCommonType`, which needs the names to match, so the
// two never combine across one list.
#[test]
fn in_list_never_mixes_ignored_struct_field_names_with_widening() {
    const A: &str = "named_struct('a', INTERVAL '1' YEAR)";
    let truth = |sql: &str, settings: &[(&str, &str)]| {
        let (_, b) = run(sql, settings).unwrap_or_else(|e| panic!("{sql}: {e}"));
        b[0].column(0).as_boolean().value(0)
    };
    for settings in [&[][..], LEGACY] {
        for list in [
            "named_struct('b', INTERVAL '1' YEAR), named_struct('a', INTERVAL '12' MONTH)",
            "named_struct('b', INTERVAL '1' YEAR), NULL",
            "named_struct('b', INTERVAL '12' MONTH)",
        ] {
            let e = err(&format!("SELECT {A} IN ({list})"), settings);
            assert!(e.contains("DATATYPE_MISMATCH.DATA_DIFF_TYPES"), "{list}: {e}");
        }
        for list in [
            "named_struct('b', INTERVAL '1' YEAR), named_struct('c', INTERVAL '2' YEAR)",
            "named_struct('a', INTERVAL '2' YEAR), named_struct('a', INTERVAL '12' MONTH)",
        ] {
            assert!(truth(&format!("SELECT {A} IN ({list})"), settings), "{list}");
        }
    }
}

#[test]
fn string_keyed_map_lookup_by_time_and_raise_error_of_an_interval() {
    // ANSI mode casts the TIME key to the map's STRING key type; outside it that lookup is
    // not implemented.
    const LOOKUP: &str = "SELECT map('01:00:00', 1)[TIME'01:00:00']";
    let (_, b) = ok(LOOKUP);
    assert_eq!(col_leaves(&b, 0), [Some(1)]);
    let e = err(LOOKUP, LEGACY);
    assert!(e.contains("[U-type]"), "{e}");
    for settings in [&[][..], LEGACY] {
        let e = err("SELECT raise_error(INTERVAL '1' DAY)", settings);
        assert!(e.contains("USER_RAISED_EXCEPTION"), "{e}");
    }
}

#[test]
fn time_truncation_checks_the_day_range_before_dividing() {
    let truncate = |nanos: i64| {
        let mut b = VariantBuilder::new();
        ComplexWidenNode::TimeTruncate(3)
            .widen(VariantRef::Int(nanos), &mut b)
            .map(|()| b.finish_into_vec().unwrap())
    };
    // -1 / 10^6 is 0: without the check an invalid value would come out as midnight.
    assert!(truncate(-1).is_err());
    assert!(truncate(24 * H).is_err());
    let bytes = truncate(123_456_789).unwrap();
    assert!(matches!(
        VariantRef::from_bytes(&bytes),
        Ok(VariantRef::Int(123_000_000))
    ));
}
