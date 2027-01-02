//! INNER and CROSS joins through the full binder, placement, emitter and embedded engine.
use super::tests::{bind_relation, run, run_query_on};
use crate::{ipc, lower_plan, pb, tests::test_server_with_options};
use arrow_array::RecordBatch;
use arrow_cast::display::array_value_to_string;
use pb::relation::RelType as R;
use std::sync::Arc;

fn relation(kind: R) -> pb::Relation {
    pb::Relation { rel_type: Some(kind), ..Default::default() }
}

fn with_id(mut rel: pb::Relation, id: i64) -> pb::Relation {
    rel.common = Some(pb::RelationCommon { plan_id: Some(id), ..Default::default() });
    rel
}

fn expr(kind: pb::expression::ExprType) -> pb::Expression {
    pb::Expression { expr_type: Some(kind), ..Default::default() }
}

fn column(name: &str, plan: i64) -> pb::Expression {
    expr(pb::expression::ExprType::UnresolvedAttribute(pb::expression::UnresolvedAttribute {
        unparsed_identifier: name.into(),
        plan_id: (plan != 0).then_some(plan),
        ..Default::default()
    }))
}

fn function(name: &str, arguments: Vec<pb::Expression>) -> pb::Expression {
    expr(pb::expression::ExprType::UnresolvedFunction(pb::expression::UnresolvedFunction {
        function_name: name.into(),
        arguments,
        ..Default::default()
    }))
}

// Children get plan ids 1 and 2, as distinct Connect DataFrames.
fn join(left: pb::Relation, right: pb::Relation, on: Option<pb::Expression>) -> pb::Relation {
    relation(R::Join(Box::new(pb::Join {
        left: Some(Box::new(with_id(left, 1))),
        right: Some(Box::new(with_id(right, 2))),
        join_condition: on,
        join_type: pb::join::JoinType::Inner as i32,
        ..Default::default()
    })))
}

fn project(input: pb::Relation, columns: &[&str]) -> pb::Relation {
    relation(R::Project(Box::new(pb::Project {
        input: Some(Box::new(input)),
        expressions: columns
            .iter()
            .map(|c| {
                if *c == "*" {
                    expr(pb::expression::ExprType::UnresolvedStar(pb::expression::UnresolvedStar::default()))
                } else {
                    column(c, 0)
                }
            })
            .collect(),
    })))
}

fn threaded(rel: pb::Relation, threads: usize) -> Vec<RecordBatch> {
    let options = goose_dataframe::DatabaseOptions::new().with_num_threads(threads);
    let server = test_server_with_options(options);
    let sess = server.session("join").unwrap();
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    run_query_on(&server, q).unwrap()
}

fn rows_ordered(batches: &[RecordBatch]) -> Vec<String> {
    batches
        .iter()
        .flat_map(|b| {
            (0..b.num_rows()).map(move |i| {
                b.columns()
                    .iter()
                    .map(|c| if c.is_null(i) { "NULL".into() } else { array_value_to_string(c, i).unwrap() })
                    .collect::<Vec<_>>()
                    .join("\t")
            })
        })
        .collect()
}

fn rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = rows_ordered(batches);
    rows.sort();
    rows
}

fn check(sql: &str, expected: &[&str]) {
    check_with(sql, &[], expected)
}

fn check_with(sql: &str, settings: &[(&str, &str)], expected: &[&str]) {
    let result = run(sql, settings).unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert_eq!(rows(&result), expected, "{sql}");
}

fn refused(sql: &str, id: &str) {
    let err = run(sql, &[]).err().unwrap_or_else(|| panic!("{sql} succeeded"));
    assert!(err.message().contains(&format!("[U-{id}]")), "{sql}: {err}");
}

#[test]
fn inner_and_cross_joins_keep_all_columns_in_order() {
    check("SELECT a.id, b.id FROM range(3) a JOIN range(2) b ON a.id = b.id", &["0\t0", "1\t1"]);
    check("SELECT * FROM range(2) a CROSS JOIN range(2) b ON a.id = b.id", &["0\t0", "1\t1"]);
    check("SELECT * FROM range(2) a CROSS JOIN range(2) b", &["0\t0", "0\t1", "1\t0", "1\t1"]);
    check("SELECT a.id, b.id FROM range(2) a, range(2) b WHERE a.id = b.id", &["0\t0", "1\t1"]);
    check("SELECT b.*, a.* FROM range(2) a JOIN range(3) b ON a.id = b.id", &["0\t0", "1\t1"]);
    check(
        "SELECT count(*), max(a.id), max(b.id) FROM range(100) a JOIN range(50) b ON a.id = b.id",
        &["50\t49\t49"],
    );
    check(
        "SELECT a.id, b.x FROM range(3) a JOIN (SELECT CAST(id AS INT) AS x FROM range(3)) b ON a.id = b.x + 1",
        &["1\t0", "2\t1"],
    );
}

#[test]
fn null_safe_and_floating_keys_follow_spark() {
    check(
        "SELECT a.x, b.x FROM VALUES (CAST(NULL AS INT)), (1) a(x) JOIN VALUES (CAST(NULL AS INT)), (1) b(x) ON a.x = b.x",
        &["1\t1"],
    );
    check(
        "SELECT a.x, b.x FROM VALUES (CAST(NULL AS INT)), (1) a(x) JOIN VALUES (CAST(NULL AS INT)), (1) b(x) ON a.x <=> b.x",
        &["1\t1", "NULL\tNULL"],
    );
    // Spark 4.3.0 (live): NaN matches NaN and -0.0 matches 0.0 under both
    // `=` and `<=>`; each output keeps its raw value. FLOAT keys widen.
    use arrow_array::{ArrayRef, Float32Array, Float64Array};
    let local = |double: bool, values: Vec<Option<f64>>| {
        let data: ArrayRef = if double {
            Arc::new(Float64Array::from(values))
        } else {
            Arc::new(Float32Array::from_iter(values.into_iter().map(|v| v.map(|v| v as f32))))
        };
        let b = RecordBatch::try_from_iter([("x", data)]).unwrap();
        relation(R::LocalRelation(pb::LocalRelation {
            data: Some(ipc(&b.schema(), &[b]).unwrap()),
            schema: None,
        }))
    };
    // Many filler rows so the engine builds a hash table at four threads.
    let filler = |base: f64| (0..2000).map(move |i| Some(base + f64::from(i)));
    for threads in [1, 4] {
        for (l, r) in [(true, true), (false, false), (false, true)] {
            for null_safe in [false, true] {
                let left =
                    local(l, [Some(-f64::NAN), Some(-0.0), None].into_iter().chain(filler(1e6)).collect());
                let right =
                    local(r, [Some(f64::NAN), Some(0.0), None].into_iter().chain(filler(2e6)).collect());
                let op = if null_safe { "<=>" } else { "==" };
                let cond = function(op, vec![column("x", 1), column("x", 2)]);
                let b = threaded(project(join(left, right, Some(cond)), &["*"]), threads);
                let mut expected = vec!["-0.0\t0.0", "NaN\tNaN"];
                if null_safe {
                    expected.insert(1, "NULL\tNULL");
                }
                assert_eq!(rows(&b), expected, "{l} {r} {null_safe} {threads}");
            }
        }
    }
}

#[test]
fn unproved_joins_fail_closed() {
    refused("SELECT * FROM range(2) a NATURAL LEFT SEMI JOIN range(2) b", "join");
    refused("SELECT * FROM range(2) a NATURAL LEFT ANTI JOIN range(2) b", "join");
    refused("SELECT rand() FROM range(2) a JOIN range(2) b ON a.id = b.id", "join");
    refused("SELECT * FROM range(2) a JOIN range(2) b ON a.id < rand()", "join");
    refused("SELECT * FROM range(2) a JOIN range(2) b ON a.id < rand(1)", "join");
    // Under goose-plan, fallible expressions and theta/arithmetic predicates in joins execute
    // directly with exact Spark ANSI error/result semantics instead of SQL-era [U-join].
    for sql in [
        "SELECT 1 / a.id FROM range(2) a JOIN range(2) b ON a.id = b.id",
        "SELECT * FROM (SELECT 1 / id AS x FROM range(2)) a JOIN range(2) b ON a.x = b.id",
        "SELECT * FROM range(2) a JOIN range(2) b ON 10 / a.id = b.id",
    ] {
        let err = run(sql, &[]).expect_err(sql);
        assert!(err.message().starts_with("[DIVIDE_BY_ZERO]"), "{sql}: {err}");
    }
    // Spark evaluates the foldable left side first (DIVIDE_BY_ZERO); GooseDB would drop it.
    refused("SELECT * FROM range(2) a JOIN range(2) b ON (10 / 0 = 1) AND FALSE", "constant-fold");
    // ConstantFolding evaluates `1 / 0` under the AND that does not fold, so Spark fails here
    // too. Under legacy `((...) AND FALSE)` simplifies to FALSE, so `FALSE = (r.id > 0)`
    // matches `r.id = 0` for all `l`.
    let semi = "SELECT l.id FROM range(3) l LEFT SEMI JOIN range(3) r ON ((l.id > 0 AND 1 / 0 = 1) AND FALSE) = (r.id > 0)";
    refused(semi, "constant-fold");
    check_with(semi, &[("spark.sql.ansi.enabled", "false")], &["0", "1", "2"]);
    check("SELECT * FROM range(2) a JOIN range(2) b ON a.id + b.id > 0", &["0\t1", "1\t0", "1\t1"]);
    // Single-side fallible INNER JOIN predicates and lossy cast chains now execute cleanly.
    check("SELECT * FROM VALUES (1) a(x) JOIN VALUES ('1') b(s) ON a.x < b.s", &[]);
    check(
        "SELECT l.id FROM range(16777217, 16777218) l LEFT SEMI JOIN range(16777217, 16777218) r \
         ON CAST(CAST(l.id AS FLOAT) AS DOUBLE) < CAST(r.id AS DOUBLE)",
        &["16777217"],
    );
    check(
        "SELECT l.id FROM (SELECT id, CAST(id AS FLOAT) f FROM range(16777217, 16777218)) l \
         LEFT SEMI JOIN range(16777217, 16777218) r ON CAST(l.f AS DOUBLE) < CAST(r.id AS DOUBLE)",
        &["16777217"],
    );
    // Fallible ANSI arithmetic in a join condition raises exact Spark [ARITHMETIC_OVERFLOW],
    // while provably total chains (e.g. range(-1, 0) where -1 + MAX + 1 = MAX) succeed.
    for sql in [
        "SELECT l.id FROM range(0, 2) l LEFT ANTI JOIN range(1) r \
         ON (l.id + 9223372036854775807) + 1 = r.id",
        "SELECT l.id FROM range(0, 2) l LEFT ANTI JOIN range(1) r \
         ON try_add(l.id, 9223372036854775807) + 1 = r.id",
    ] {
        let err = run(sql, &[]).expect_err(sql);
        assert!(err.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{sql}: {err}");
    }
    check(
        "SELECT l.id FROM range(-1, 0) l LEFT ANTI JOIN range(1) r \
         ON (l.id + 9223372036854775807) + 1 = r.id",
        &["-1"],
    );
    check(
        "SELECT l.id FROM range(-1, 0) l LEFT ANTI JOIN range(1) r \
         ON try_add(l.id, 9223372036854775807) + 1 = r.id",
        &["-1"],
    );
    // Total floating-point and TRY integral arithmetic chains execute directly
    // with strict left-to-right semantics (without imitating Spark's buggy
    // ReorderAssociativeOperator or Add/Multiply.canonicalized rewrites).
    check(
        "SELECT l.id FROM range(2) l LEFT SEMI JOIN range(2) r \
         ON (CAST(l.id AS DOUBLE) + CAST(1.0 AS DOUBLE)) + CAST(2.0 AS DOUBLE) < CAST(r.id AS DOUBLE)",
        &[],
    );
    check(
        "SELECT l.id FROM range(-1, 0) l LEFT SEMI JOIN range(1) r \
         ON try_add(try_add(l.id, 9223372036854775807), 1) > r.id",
        &["-1"],
    );
    check(
        "SELECT l.id FROM range(-1, 0) l LEFT SEMI JOIN range(1) r \
         ON try_add(try_add(try_add(l.id, 9223372036854775806), 1), 1) > r.id",
        &["-1"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN \
         (SELECT try_add(id, 9223372036854775807) AS x FROM range(-1, 0)) r \
         ON try_add(r.x, 1) > 0",
        &["0"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN \
         (SELECT try_add(id, 4611686018427387904) AS x FROM range(-1, 0)) r \
         ON try_add(r.x, r.x) > 0",
        &["0"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN \
         (SELECT CAST(id AS DOUBLE) + CAST(1.0 AS DOUBLE) AS x FROM range(2)) r \
         ON r.x + CAST(2.0 AS DOUBLE) > CAST(0.0 AS DOUBLE)",
        &["0"],
    );
    // Exact left-to-right comparison (Spark Bug Q3 wrongly folds <=> and = to TRUE):
    // try_add(try_add(MAX, 1), -1) = NULL != MAX = try_add(MAX, try_add(1, -1)).
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN VALUES (2147483647, 1, -1) r(x, y, z) \
         ON try_add(try_add(r.x, r.y), r.z) <=> try_add(r.x, try_add(r.y, r.z))",
        &[],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN VALUES (2147483647, 2, 0) r(x, y, z) \
         ON try_multiply(try_multiply(r.x, r.y), r.z) <=> try_multiply(r.x, try_multiply(r.y, r.z))",
        &[],
    );
    // Exact IEEE-754 left-to-right comparison (Spark Bug Q3 wrongly folds to TRUE):
    // (1e16 + -1e16) + 1.0 = 1.0 != 0.0 = 1e16 + (-1e16 + 1.0).
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN VALUES (1e16, 1e0, -1e16) r(a, b, c) \
         ON ((r.a + r.c) + r.b) = (r.a + (r.c + r.b))",
        &[],
    );
    // (1e-200 * 1e-200) * 1e200 = 0.0 != 1e-200 = (1e-200 * 1e200) * 1e-200.
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN VALUES (1e-200) r(x) \
         ON (IF(r.x > 0e0, r.x * 1e-200, 0e0) * 1e200) = (IF(r.x > 0e0, r.x * 1e200, 0e0) * 1e-200)",
        &[],
    );
    // Exact left-to-right TRY arithmetic across predicates, IF branches, and wrappers.
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN VALUES (-1, 1073741824) r(x, k) \
         ON r.k = 1073741824 AND try_add(try_add(r.x, r.k), r.k) > 0",
        &["0"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN range(-1, 0) r \
         ON try_add(IF(r.id < 0, try_add(r.id, 9223372036854775807), 0), 1) > l.id",
        &["0"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN range(1) r \
         ON try_multiply(try_add(try_multiply(r.id, 3037000500), 0), 3037000500) = 0",
        &["0"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN \
         (SELECT 2147483647 x, 1 y, -1 z FROM VALUES (0) t(n)) r \
         ON try_add(try_add(r.x, r.y), r.z) <=> try_add(r.x, try_add(r.y, r.z))",
        &[],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN range(-1, 0) r \
         ON try_add(try_multiply(try_multiply(try_add(r.id, 9223372036854775807), -1L), -1L), 1L) > 0",
        &["0"],
    );
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN range(1) r \
         ON try_multiply(try_add(try_add(try_multiply(r.id, 3037000500), 1L), -1L), 3037000500) = 0",
        &["0"],
    );
    check(
        "SELECT l.k FROM VALUES (2147483647) l(k) \
         LEFT SEMI JOIN (SELECT -1 AS x FROM VALUES (0) t(n)) r \
         ON l.k = try_add(try_add(r.x, 2147483647), 1)",
        &["2147483647"],
    );
    check(
        "SELECT try_add(try_add(2147483647, 1), l.k) AS v \
         FROM VALUES (1) l(k) LEFT SEMI JOIN VALUES (1) r(k) ON l.k = r.k",
        &["NULL"],
    );
    check(
        "SELECT try_add(try_add(round(1), 1), l.k) AS v \
         FROM VALUES (1) l(k) LEFT SEMI JOIN VALUES (1) r(k) ON l.k = r.k",
        &["3"],
    );
    check(
        "SELECT try_add(try_add(try_cast(2147483648L AS INT), 1), l.k) AS v \
         FROM VALUES (1) l(k) LEFT SEMI JOIN VALUES (1) r(k) ON l.k = r.k",
        &["NULL"],
    );
    check(
        "SELECT IF(l.k > 0, try_add(try_add(round(1), 1), l.k), 0) AS v \
         FROM VALUES (1) l(k) LEFT SEMI JOIN VALUES (1) r(k) ON l.k = r.k",
        &["3"],
    );
    check(
        "SELECT l.k FROM VALUES (2147483647) l(k) LEFT SEMI JOIN VALUES (1) r(k) \
         ON l.k = try_add(try_add(IF(r.k > 0, -1, -1), 2147483647), 1)",
        &["2147483647"],
    );
    check(
        "SELECT l.id FROM VALUES (0) l(id) LEFT SEMI JOIN \
         (SELECT try_add(IF(id > 0, -1, -1), 2147483647) AS x FROM range(1)) r \
         ON try_add(r.x, 1) > 0",
        &["0"],
    );
    check(
        "SELECT l.id FROM VALUES (0) l(id) LEFT SEMI JOIN VALUES (-2147483647) r(k) \
         ON try_add(try_multiply(try_multiply(try_add(r.k, 2147483647), -1), -1), 1) > 0",
        &["0"],
    );
    check(
        "SELECT try_add(try_add(try_mod(round(5), 2), 1), l.k) AS v \
         FROM VALUES (1) l(k) LEFT SEMI JOIN VALUES (1) r(k) ON l.k = r.k",
        &["3"],
    );
    // Restored positive coverage for wrapper-range and conditional-simplification chains.
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN \
         VALUES (1073741822, 2, 2), (0, 1, 0) r(x, k, z) \
         ON try_add(try_add(try_multiply(try_add(r.x, 1), r.k), -1), r.z) > 0",
        &["0"],
    );
    // Row 1: ((1073741822 * 2) + 2) * 2 overflows INT -> NULL; row 2: 0 > 0 is FALSE.
    check(
        "SELECT l.id FROM range(1) l LEFT SEMI JOIN \
         VALUES (1073741822, 2, 2), (0, 0, 1) r(x, k, z) \
         ON try_multiply(try_add(try_multiply(r.x, 2), r.k), r.z) > 0",
        &[],
    );
    check(
        "SELECT l.id FROM VALUES (0) l(id) LEFT SEMI JOIN \
         (SELECT try_add(try_add(k, 9223372036854775807L), id) AS x \
          FROM (SELECT IF(id > 0L, -1L, -1L) AS k, id FROM range(1)) t) r \
         ON try_add(r.x, 1L) > 0L",
        &["0"],
    );
    check(
        "SELECT l.id FROM VALUES (0) l(id) LEFT SEMI JOIN \
         (SELECT try_multiply(try_multiply(k, 9223372036854775807L), id) AS x \
          FROM (SELECT IF(id > 0L, 0L, 0L) AS k, id FROM range(1)) t) r \
         ON try_multiply(r.x, 2L) = 0L",
        &["0"],
    );
    // S5 absorption must not commute a nullable operand with a fallible sibling
    // (`n + bad` vs `bad + n`); instead of folding to `(bad + n) IS NULL` and
    // introducing an unneeded overflow, placement fails closed via [U-boolean-factor].
    refused(
        "SELECT ((n + bad) IS NULL AND id = 1L) OR ((bad + n) IS NULL) \
         FROM (SELECT id, try_add(id, 9223372036854775807) AS n, id + 9223372036854775807 AS bad \
               FROM range(1, 2))",
        "boolean-factor",
    );
}

fn range(n: i64) -> pb::Relation {
    relation(R::Range(pb::Range { start: Some(0), end: n, step: 1, num_partitions: None }))
}

fn select(input: pb::Relation, columns: Vec<pb::Expression>) -> pb::Relation {
    relation(R::Project(Box::new(pb::Project { input: Some(Box::new(input)), expressions: columns })))
}

fn star(plan: i64) -> pb::Expression {
    expr(pb::expression::ExprType::UnresolvedStar(pb::expression::UnresolvedStar {
        plan_id: (plan != 0).then_some(plan),
        ..Default::default()
    }))
}

fn eq(l: pb::Expression, r: pb::Expression) -> Option<pb::Expression> {
    Some(function("==", vec![l, r]))
}

fn connect(rel: pb::Relation) -> Result<Vec<RecordBatch>, tonic::Status> {
    let server = crate::tests::test_server();
    let sess = server.session("join").unwrap();
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel)?,
        &std::sync::atomic::AtomicBool::new(false),
    )?;
    run_query_on(&server, q)
}

fn same(actual: Result<Vec<RecordBatch>, tonic::Status>, expected: tonic::Status) {
    crate::errors::tests::assert_same_error(actual.err().expect("error"), expected);
}

#[test]
fn connect_plan_ids_resolve_each_branch_like_spark() {
    use crate::errors::{analysis, plain_analysis};
    let ids = || eq(column("id", 1), column("id", 2));
    // df1.join(df2, df1.id == df2.id).select(df1.id, df2.id) and df1["*"].
    let b = connect(select(join(range(3), range(2), ids()), vec![column("id", 1), column("id", 2)])).unwrap();
    assert_eq!(rows(&b), ["0\t0", "1\t1"]);
    let b = connect(select(join(range(2), range(2), None), vec![star(1)])).unwrap();
    assert_eq!(b[0].num_columns(), 1);
    assert_eq!(rows(&b), ["0", "0", "1", "1"]);
    let b = connect(join(range(2), range(2), ids())).unwrap();
    let names: Vec<_> = b[0].schema().fields().iter().map(|f| f.name().clone()).collect();
    assert_eq!(names, ["id", "id"]);
    // Spark 4.3.0: an unqualified name matching both sides.
    let ambiguous = plain_analysis("AMBIGUOUS_REFERENCE", ["`id`".into(), "[`id`, `id`]".into()]);
    same(connect(select(join(range(2), range(2), ids()), vec![column("id", 0)])), ambiguous.clone());
    same(connect(join(range(2), range(2), eq(column("id", 0), column("id", 2)))), ambiguous);
    let missing = analysis("CANNOT_RESOLVE_DATAFRAME_COLUMN", [r#""missing""#.into()]);
    same(connect(join(range(2), range(2), eq(column("missing", 1), column("id", 2)))), missing);
}

// A join that keeps its children's plan ids.
fn raw_join(left: pb::Relation, right: pb::Relation, on: Option<pb::Expression>) -> pb::Relation {
    relation(R::Join(Box::new(pb::Join {
        left: Some(Box::new(left)),
        right: Some(Box::new(right)),
        join_condition: on,
        join_type: pb::join::JoinType::Inner as i32,
        ..Default::default()
    })))
}

fn count(rel: pb::Relation) -> usize {
    connect(rel).unwrap().iter().map(RecordBatch::num_rows).sum()
}

// c_pd_self_join: a = range(3) (plan 7); b = a.where("id > 0") (plan 8).
fn a7() -> pb::Relation {
    with_id(range(3), 7)
}

fn b8() -> pb::Relation {
    let filter = relation(R::Filter(Box::new(pb::Filter {
        input: Some(Box::new(a7())),
        condition: Some(expr(pb::expression::ExprType::ExpressionString(pb::expression::ExpressionString {
            expression: "id > 0".into(),
        }))),
    })));
    with_id(filter, 8)
}

#[test]
fn self_join_plan_ids_prefer_a_direct_join_branch_like_spark() {
    use crate::errors::plain_analysis;
    let ambiguous = |name: &str| plain_analysis("AMBIGUOUS_COLUMN_REFERENCE", [format!(r#""{name}""#)]);
    // Spark 4.3.0 (live): in the condition, a.id names the direct left child
    // (depth 0) over the copy inside b (depth 1), so a.join(b, a.id == b.id) works.
    let j = || raw_join(a7(), b8(), eq(column("id", 7), column("id", 8)));
    assert_eq!(rows(&connect(j()).unwrap()), ["1\t1", "2\t2"]);
    let flipped = raw_join(a7(), b8(), eq(column("id", 8), column("id", 7)));
    assert_eq!(rows(&connect(flipped).unwrap()), ["1\t1", "2\t2"]);
    // Above the join both copies are deeper: j.select(b.id) works, j.select(a.id) is ambiguous.
    assert_eq!(rows(&connect(select(j(), vec![column("id", 8)])).unwrap()), ["1", "2"]);
    same(connect(select(j(), vec![column("id", 7)])), ambiguous("id"));
    // A DataFrame star has no depth preference.
    let cross = || raw_join(a7(), b8(), None);
    same(connect(select(cross(), vec![star(7)])), ambiguous("unresolveddataframestar()"));
    assert_eq!(rows(&connect(select(cross(), vec![star(8)])).unwrap()), ["1", "1", "1", "2", "2", "2"]);
    assert_eq!(count(cross()), 6);
    // Two direct copies tie: a.join(a, a.id == a.id).
    same(connect(raw_join(a7(), a7(), eq(column("id", 7), column("id", 7)))), ambiguous("id"));
}

#[test]
fn nested_self_joins_keep_every_plan_id_occurrence() {
    use crate::errors::plain_analysis;
    let ambiguous = |name: &str| plain_analysis("AMBIGUOUS_COLUMN_REFERENCE", [format!(r#""{name}""#)]);
    let aa = || raw_join(a7(), a7(), None);
    // (a JOIN a) JOIN a and a JOIN (a JOIN a): 27 rows; every copy of a stays visible.
    for tree in [raw_join(aa(), a7(), None), raw_join(a7(), aa(), None)] {
        assert_eq!(count(tree.clone()), 27);
        same(connect(select(tree.clone(), vec![column("id", 7)])), ambiguous("id"));
        same(connect(select(tree, vec![star(7)])), ambiguous("unresolveddataframestar()"));
    }
    // Spark 4.3.0 (live): a.crossJoin(b).join(a, b.id == a.id) resolves a.id
    // to the direct right child although two deeper copies exist on the left.
    let nested = raw_join(raw_join(a7(), b8(), None), a7(), eq(column("id", 8), column("id", 7)));
    let expected = ["0\t1\t1", "0\t2\t2", "1\t1\t1", "1\t2\t2", "2\t1\t1", "2\t2\t2"];
    assert_eq!(rows(&connect(nested).unwrap()), expected);
    let nested = raw_join(a7(), raw_join(a7(), b8(), None), eq(column("id", 7), column("id", 8)));
    let expected = ["1\t0\t1", "1\t1\t1", "1\t2\t1", "2\t0\t2", "2\t1\t2", "2\t2\t2"];
    assert_eq!(rows(&connect(nested).unwrap()), expected);
}

#[test]
fn a_plan_id_hidden_by_a_set_cannot_repeat_across_a_join() {
    let union = || {
        relation(R::SetOp(Box::new(pb::SetOperation {
            left_input: Some(Box::new(a7())),
            right_input: Some(Box::new(with_id(range(2), 9))),
            set_op_type: pb::set_operation::SetOpType::Union as i32,
            is_all: Some(true),
            ..Default::default()
        })))
    };
    // (a UNION ALL c) JOIN a and a JOIN (a UNION ALL c): Spark treats the set
    // as a leaf, so a fail-closed refusal is the only safe answer here.
    for tree in [raw_join(union(), a7(), None), raw_join(a7(), union(), None)] {
        let err = connect(tree).unwrap_err();
        assert!(err.message().contains("[U-multi]") && err.message().contains("duplicate plan_id"), "{err}");
    }
    // A set below a join, without a repeated id, is fine.
    assert_eq!(count(raw_join(union(), with_id(range(2), 10), None)), 10);
}

#[test]
fn zero_column_child_joins_fail_closed() {
    // df.select().crossJoin(range(3)): Spark returns 6 one-column rows; a
    // zero-width projection stays refused in every position.
    let empty = select(range(2), vec![]);
    let err = connect(raw_join(empty, range(3), None)).unwrap_err();
    assert!(err.message().contains("[U-empty-project]"), "{err}");
}

#[test]
fn sql_resolution_follows_spark_qualifiers_and_error_classes() {
    use crate::errors::{analysis, plain_analysis};
    check("SELECT a.id FROM (SELECT id, id FROM range(2)) a JOIN range(1) b ON a.id = b.id", &["0"]);
    check("SELECT * FROM (SELECT id, id FROM range(2)) a JOIN range(1) b ON a.id = b.id", &["0\t0\t0"]);
    check("SELECT a.*, b.* FROM range(2) a JOIN range(3) b ON a.id = b.id", &["0\t0", "1\t1"]);
    let sql = |q: &str| run(q, &[]);
    let qualified = ["`id`".into(), "[`a`.`id`, `b`.`id`]".into()];
    same(
        sql("SELECT id FROM range(2) a JOIN range(2) b ON a.id = b.id"),
        plain_analysis("AMBIGUOUS_REFERENCE", qualified),
    );
    let twice = ["`a`.`id`".into(), "[`a`.`id`, `a`.`id`]".into()];
    same(
        sql("SELECT a.id FROM range(2) a JOIN range(2) a ON a.id = a.id"),
        plain_analysis("AMBIGUOUS_REFERENCE", twice),
    );
    let alias = ["`j`.`id`".into(), "[`j`.`id`, `j`.`id`]".into()];
    same(
        sql("SELECT j.id FROM (range(2) a JOIN range(3) b ON a.id = b.id) j"),
        plain_analysis("AMBIGUOUS_REFERENCE", alias),
    );
    let not_boolean = analysis("JOIN_CONDITION_IS_NOT_BOOLEAN_TYPE", [r#""1""#.into(), r#""INT""#.into()]);
    same(sql("SELECT 1 FROM range(2) a JOIN range(2) b ON 1"), not_boolean);
    let err = sql("SELECT c.* FROM range(2) a JOIN range(2) b ON a.id = b.id").unwrap_err();
    assert!(err.message().contains("CANNOT_RESOLVE_STAR_EXPAND"), "{err}");
}

#[test]
fn unaliased_derived_tables_hide_inner_qualifiers() {
    // Spark 4.3.0 (live): an unaliased subquery is SubqueryAlias
    // __auto_generated_subquery_name, so `a` names only the right side.
    check(
        "SELECT a.* FROM (SELECT a.id FROM (SELECT 1 AS id) a) CROSS JOIN (SELECT 2 AS id) a",
        &["2"],
    );
    check("SELECT * FROM (SELECT a.id FROM (SELECT 1 id) a)", &["1"]);
    check("SELECT __auto_generated_subquery_name.id FROM (SELECT 1 id)", &["1"]);
    for sql in [
        "SELECT a.id FROM (SELECT a.id FROM (SELECT 1 id) a)",
        "SELECT a.id FROM (SELECT a.id FROM (SELECT 1 id) a) CROSS JOIN (SELECT 2 id) b",
    ] {
        let err = run(sql, &[]).unwrap_err();
        assert!(err.message().contains("UNRESOLVED_COLUMN.WITH_SUGGESTION"), "{sql}: {err}");
    }
}

#[test]
fn comma_joins_fold_left_before_explicit_joins() {
    use crate::errors::plain_analysis;
    // Spark 4.3.0 (live): `a, b JOIN c ON ...` is (a CROSS JOIN b) JOIN c.
    let sql = "SELECT * FROM (SELECT 1 AS x) a, (SELECT 2 AS x) b JOIN (SELECT 2 AS y) c ON";
    crate::errors::tests::assert_same_error(
        run(&format!("{sql} x = c.y"), &[]).unwrap_err(),
        plain_analysis("AMBIGUOUS_REFERENCE", ["`x`".into(), "[`a`.`x`, `b`.`x`]".into()]),
    );
    check(&format!("{sql} a.x = c.y"), &[]);
    check(&format!("{sql} b.x = c.y"), &["1\t2\t2"]);
    let two = "SELECT * FROM (SELECT 1 AS x) a JOIN (SELECT 1 AS y) b ON a.x = b.y, \
               (SELECT 1 AS z) c JOIN (SELECT 1 AS w) d ON";
    check(&format!("{two} a.x = d.w"), &["1\t1\t1\t1"]);
    check(&format!("{two} c.z = d.w"), &["1\t1\t1\t1"]);
}

#[test]
fn order_by_and_having_over_duplicate_join_names_follow_spark() {
    use crate::errors::plain_analysis;
    let cross = "FROM (SELECT 1 id) a CROSS JOIN (SELECT 2 id) b";
    // ORDER BY: the missing-attribute pass leaves an ambiguous input unresolved.
    for sql in [
        format!("SELECT a.id, b.id {cross} ORDER BY id"),
        format!("SELECT 1 AS x {cross} ORDER BY id"),
        "SELECT 1 AS z FROM (SELECT 1 AS x, 2 AS x) t ORDER BY x".into(),
    ] {
        let err = run(&sql, &[]).unwrap_err();
        assert!(err.message().contains("UNRESOLVED_COLUMN.WITH_SUGGESTION"), "{sql}: {err}");
    }
    check(&format!("SELECT a.id {cross} ORDER BY id"), &["1"]);
    check(&format!("SELECT a.id {cross} ORDER BY b.id"), &["1"]);
    // HAVING: an ambiguous input name binds the unique aggregate output.
    check(&format!("SELECT a.id {cross} GROUP BY a.id HAVING id = 1"), &["1"]);
    crate::errors::tests::assert_same_error(
        run(&format!("SELECT a.id, b.id {cross} GROUP BY a.id, b.id HAVING id = 1"), &[]).unwrap_err(),
        plain_analysis("AMBIGUOUS_REFERENCE", ["`id`".into(), "[`a`.`id`, `b`.`id`]".into()]),
    );
    let err = run(&format!("SELECT count(*) {cross} GROUP BY a.id HAVING id = 1"), &[]).unwrap_err();
    assert!(err.message().contains("UNRESOLVED_COLUMN.WITH_SUGGESTION"), "{err}");
    // An unambiguous input name still wins over a SELECT alias (SPARK-31519).
    check("SELECT x AS y FROM VALUES (1, 2), (3, 4) t(x, y) GROUP BY x, y HAVING y = 1", &[]);
    check("SELECT x AS y, y AS x FROM VALUES (1, 2), (3, 4) t(x, y) GROUP BY x, y HAVING x = 1", &["1\t2"]);
    // ambiguousReferenceError sorts its candidates.
    crate::errors::tests::assert_same_error(
        run("SELECT id FROM (SELECT 1 id) z CROSS JOIN (SELECT 2 id) a", &[]).unwrap_err(),
        plain_analysis("AMBIGUOUS_REFERENCE", ["`id`".into(), "[`a`.`id`, `z`.`id`]".into()]),
    );
}

#[test]
fn decimal_and_mixed_type_keys_compare_after_coercion() {
    // Spark 4.3.0 (live) results: dec(10,2) = dec(5,0), long = dec(5,1) and
    // int = double, each compared in the widened type.
    for (sql, expected) in [
        (
            "SELECT a.x, b.y FROM (SELECT CAST(x AS DECIMAL(10,2)) x FROM VALUES (1.00), (1.50) t(x)) a \
             JOIN (SELECT CAST(y AS DECIMAL(5,0)) y FROM VALUES (1.0), (2.0) t(y)) b ON a.x = b.y",
            "1.00\t1",
        ),
        (
            "SELECT a.x, b.y FROM (SELECT id x FROM range(1, 4, 2)) a \
             JOIN (SELECT CAST(y AS DECIMAL(5,1)) y FROM VALUES (1.0), (3.5) t(y)) b ON a.x = b.y",
            "1\t1.0",
        ),
        (
            "SELECT a.x, b.y FROM VALUES (1), (2) a(x) \
             JOIN (SELECT CAST(y AS DOUBLE) y FROM VALUES (1.0), (2.5) t(y)) b ON a.x = b.y",
            "1\t1.0",
        ),
    ] {
        check(sql, &[expected]);
    }
}

fn schema_sig(batches: &[RecordBatch]) -> Vec<(String, String, bool)> {
    batches[0]
        .schema()
        .fields()
        .iter()
        .map(|f| (f.name().clone(), format!("{:?}", f.data_type()), f.is_nullable()))
        .collect()
}

fn using_join(
    left: pb::Relation,
    right: pb::Relation,
    cols: &[&str],
    kind: pb::join::JoinType,
) -> pb::Relation {
    relation(R::Join(Box::new(pb::Join {
        left: Some(Box::new(left)),
        right: Some(Box::new(right)),
        using_columns: cols.iter().map(|s| (*s).into()).collect(),
        join_type: kind as i32,
        ..Default::default()
    })))
}

#[test]
fn outer_joins_on_and_unconditional_follow_spark() {
    check(
        "SELECT a.id, b.id FROM range(3) a LEFT JOIN range(1, 3) b ON a.id = b.id",
        &["0\tNULL", "1\t1", "2\t2"],
    );
    check(
        "SELECT a.id, b.id FROM range(1, 3) a RIGHT JOIN range(3) b ON a.id = b.id",
        &["1\t1", "2\t2", "NULL\t0"],
    );
    check(
        "SELECT a.id, b.id FROM range(2) a FULL OUTER JOIN range(1, 3) b ON a.id = b.id",
        &["0\tNULL", "1\t1", "NULL\t2"],
    );
    check(
        "SELECT a.x, b.x FROM VALUES (CAST(NULL AS INT)), (1) a(x) FULL JOIN VALUES (CAST(NULL AS INT)), (1) b(x) ON a.x = b.x",
        &["1\t1", "NULL\tNULL", "NULL\tNULL"],
    );
    check(
        "SELECT a.x, b.x FROM VALUES (CAST(NULL AS INT)), (1) a(x) FULL JOIN VALUES (CAST(NULL AS INT)), (1) b(x) ON a.x <=> b.x",
        &["1\t1", "NULL\tNULL"],
    );
    // Unconditional outer joins (Cartesian outer, including empty sides).
    check("SELECT * FROM (SELECT 1 a) l LEFT JOIN (SELECT 2 b) r", &["1\t2"]);
    check("SELECT * FROM (SELECT 1 a) l LEFT JOIN (SELECT 2 b WHERE false) r", &["1\tNULL"]);
    check("SELECT * FROM (SELECT 1 a WHERE false) l RIGHT JOIN (SELECT 2 b) r", &["NULL\t2"]);
    check("SELECT * FROM (SELECT 1 a) l FULL JOIN (SELECT 2 b WHERE false) r", &["1\tNULL"]);
    check("SELECT * FROM (SELECT 1 a WHERE false) l FULL JOIN (SELECT 2 b) r", &["NULL\t2"]);
    check("SELECT * FROM (SELECT 1 a WHERE false) l FULL JOIN (SELECT 2 b WHERE false) r", &[]);

    // Nullability contracts on outer join outputs.
    let left_b = run("SELECT a.id, b.id FROM range(2) a LEFT JOIN range(2) b ON a.id = b.id", &[]).unwrap();
    assert_eq!(schema_sig(&left_b), [("id".into(), "Int64".into(), false), ("id".into(), "Int64".into(), true)]);
    let right_b = run("SELECT a.id, b.id FROM range(2) a RIGHT JOIN range(2) b ON a.id = b.id", &[]).unwrap();
    assert_eq!(schema_sig(&right_b), [("id".into(), "Int64".into(), true), ("id".into(), "Int64".into(), false)]);
    let full_b = run("SELECT a.id, b.id FROM range(2) a FULL JOIN range(2) b ON a.id = b.id", &[]).unwrap();
    assert_eq!(schema_sig(&full_b), [("id".into(), "Int64".into(), true), ("id".into(), "Int64".into(), true)]);

    // Floating canonicalization in FULL OUTER JOIN preserves raw -0.0 and 0.0
    // (total LocalRelation floats, avoiding fallible string-to-double CAST).
    {
        use arrow_array::{ArrayRef, Float64Array};
        let local_f64 = |values: Vec<Option<f64>>, id: i64| {
            let data: ArrayRef = Arc::new(Float64Array::from(values));
            let b = RecordBatch::try_from_iter([("k", data)]).unwrap();
            with_id(
                relation(R::LocalRelation(pb::LocalRelation {
                    data: Some(ipc(&b.schema(), &[b]).unwrap()),
                    schema: None,
                })),
                id,
            )
        };
        let l = local_f64(vec![Some(-0.0), Some(f64::NAN), Some(1.0)], 21);
        let r = local_f64(vec![Some(0.0), Some(f64::NAN), Some(2.0)], 22);
        let full = relation(R::Join(Box::new(pb::Join {
            left: Some(Box::new(l)),
            right: Some(Box::new(r)),
            join_condition: eq(column("k", 21), column("k", 22)),
            join_type: pb::join::JoinType::FullOuter as i32,
            ..Default::default()
        })));
        let b = connect(select(full, vec![column("k", 21), column("k", 22)])).unwrap();
        assert_eq!(rows(&b), ["-0.0\t0.0", "1.0\tNULL", "NULL\t2.0", "NaN\tNaN"]);
    }
}

#[test]
fn using_joins_match_spark_types_nullability_hidden_and_chains() {
    use crate::errors::plain_analysis;
    // Merged column type, casing, nullability across INNER / LEFT / RIGHT / FULL / CROSS.
    let b = run("SELECT * FROM (SELECT 1 AS K, 'a' l) a INNER JOIN (SELECT CAST(1 AS BIGINT) AS k, 'b' r) b USING (k)", &[]).unwrap();
    assert_eq!(schema_sig(&b), [
        ("K".into(), "Int32".into(), false),
        ("l".into(), "Utf8".into(), false),
        ("r".into(), "Utf8".into(), false),
    ]);
    assert_eq!(rows(&b), ["1\ta\tb"]);

    let b = run("SELECT * FROM (SELECT 1 AS K, 'a' l) a LEFT JOIN (SELECT CAST(2 AS BIGINT) AS k, 'b' r) b USING (k)", &[]).unwrap();
    assert_eq!(schema_sig(&b), [
        ("K".into(), "Int32".into(), false),
        ("l".into(), "Utf8".into(), false),
        ("r".into(), "Utf8".into(), true),
    ]);
    assert_eq!(rows(&b), ["1\ta\tNULL"]);

    let b = run("SELECT * FROM (SELECT 1 AS K, 'a' l) a RIGHT JOIN (SELECT CAST(2 AS BIGINT) AS k, 'b' r) b USING (k)", &[]).unwrap();
    assert_eq!(schema_sig(&b), [
        ("k".into(), "Int64".into(), false),
        ("l".into(), "Utf8".into(), true),
        ("r".into(), "Utf8".into(), false),
    ]);
    assert_eq!(rows(&b), ["2\tNULL\tb"]);

    let b = run("SELECT * FROM (SELECT 1 AS K, 'a' l) a FULL JOIN (SELECT CAST(2 AS BIGINT) AS k, 'b' r) b USING (k)", &[]).unwrap();
    assert_eq!(schema_sig(&b), [
        ("K".into(), "Int64".into(), true),
        ("l".into(), "Utf8".into(), true),
        ("r".into(), "Utf8".into(), true),
    ]);
    assert_eq!(rows(&b), ["1\ta\tNULL", "2\tNULL\tb"]);

    // FULL USING with non-null inputs is still nullable (both sides NULL-padded).
    let b = run("SELECT * FROM (SELECT 1 k) a FULL JOIN (SELECT 1 k) b USING (k)", &[]).unwrap();
    assert_eq!(schema_sig(&b), [("k".into(), "Int32".into(), true)]);
    assert_eq!(rows(&b), ["1"]);

    // CROSS JOIN USING behaves as INNER USING (Spark 4.3.0 live).
    check("SELECT * FROM (SELECT 1 k, 10 x) a CROSS JOIN (SELECT CAST(1 AS BIGINT) k, 20 y) b USING (k)", &["1\t10\t20"]);

    // Qualified access to hidden original keys + merged key.
    check(
        "SELECT a.k, b.k, k FROM (SELECT 1 k) a FULL JOIN (SELECT CAST(2 AS BIGINT) k) b USING (k)",
        &["1\tNULL\t1", "NULL\t2\t2"],
    );
    check(
        "SELECT a.k, b.k, k FROM (SELECT 1 k) a RIGHT JOIN (SELECT CAST(2 AS BIGINT) k) b USING (k)",
        &["NULL\t2\t2"],
    );
    // Qualified star t.* expands hidden key before remaining columns of t.
    let b = run(
        "SELECT a.*, b.* FROM (SELECT 10 x, 1 k) a FULL JOIN (SELECT 20 y, CAST(1 AS BIGINT) k) b USING (k)",
        &[],
    )
    .unwrap();
    assert_eq!(schema_sig(&b), [
        ("k".into(), "Int32".into(), true),
        ("x".into(), "Int32".into(), true),
        ("k".into(), "Int64".into(), true),
        ("y".into(), "Int32".into(), true),
    ]);
    assert_eq!(rows(&b), ["1\t10\t1\t20"]);

    // Target witness g_using_join_42: WHERE b.col1 references hidden right key.
    check(
        "SELECT * FROM (SELECT col1 FROM VALUES(false)) LEFT JOIN (SELECT col1 FROM VALUES(false)) b USING(col1) WHERE b.col1",
        &[],
    );
    // ORDER BY and GROUP BY over hidden USING key (verify exact DESC order!).
    let ord = run(
        "SELECT k FROM (SELECT 1 k) a FULL JOIN (SELECT 2 k) b USING (k) ORDER BY b.k DESC NULLS LAST",
        &[],
    )
    .unwrap();
    assert_eq!(rows_ordered(&ord), ["2", "1"]);
    let ord2 = run(
        "SELECT k FROM (SELECT 1 k) a FULL JOIN (SELECT 2 k) b USING (k) ORDER BY b.k ASC NULLS FIRST",
        &[],
    )
    .unwrap();
    assert_eq!(rows_ordered(&ord2), ["1", "2"]);
    check(
        "SELECT b.k, COUNT(*) FROM (SELECT 1 k) a LEFT JOIN (SELECT 2 k) b USING (k) GROUP BY b.k",
        &["NULL\t1"],
    );

    // Chained 3-way USING preserves all hidden keys and qualified stars in Spark order
    // (this join's newly hidden keys precede carried child hidden keys).
    check(
        "SELECT a.k, b.k, c.k, k FROM (SELECT 1 k) a FULL JOIN (SELECT 2 k) b USING (k) FULL JOIN (SELECT 3 k) c USING (k)",
        &["1\tNULL\tNULL\t1", "NULL\t2\tNULL\t2", "NULL\tNULL\t3\t3"],
    );
    let b_chain = run(
        "SELECT b.* FROM (SELECT 1 k) a JOIN (SELECT 1 k, 2 m, 3 x) b USING (k) RIGHT JOIN (SELECT 2 m) c USING (m)",
        &[],
    )
    .unwrap();
    assert_eq!(schema_sig(&b_chain), [
        ("m".into(), "Int32".into(), true),
        ("k".into(), "Int32".into(), true),
        ("x".into(), "Int32".into(), true),
    ]);
    assert_eq!(rows(&b_chain), ["2\t1\t3"]);
    check(
        "SELECT a.*, b.*, c.* FROM (SELECT 10 x, 1 k) a LEFT JOIN (SELECT 20 y, 2 k) b USING (k) LEFT JOIN (SELECT 30 z, 1 k) c USING (k)",
        &["1\t10\tNULL\tNULL\t1\t30"],
    );
    check(
        "SELECT * FROM (SELECT 1 k) a LEFT JOIN (SELECT 2 k) b USING (k) JOIN (SELECT 1 m) c ON a.k = c.m WHERE b.k IS NULL",
        &["1\t1"],
    );

    // Duplicate column in USING and duplicate column in input side (AttributeSet identity).
    check("SELECT * FROM (SELECT id, id FROM range(1)) a JOIN range(1) b USING (id)", &["0"]);
    check("SELECT id FROM range(1) a JOIN range(1) b USING (id, id)", &["0"]);
    check("SELECT b.* FROM range(1) a JOIN range(1) b USING (id, id)", &["0\t0"]);
    same(
        run("SELECT id FROM range(1) a FULL JOIN range(1) b USING (id, id)", &[]),
        plain_analysis("AMBIGUOUS_REFERENCE", ["`id`".into(), "[`id`, `id`]".into()]),
    );
    check("SELECT * FROM (SELECT 1 k) a JOIN (SELECT 1 k) b USING (k, k)", &["1\t1"]);
    check("SELECT * FROM (SELECT 1 k, 2 k) a JOIN (SELECT 1 k) b USING (k)", &["1\t2"]);
    check("SELECT * FROM (SELECT 1 k) a JOIN (SELECT 1 k, 2 k) b USING (k)", &["1\t2"]);
    // Same alias on both sides: INNER resolves left in output; FULL is ambiguous in hidden.
    check("SELECT a.k FROM (SELECT 1 k) a INNER JOIN (SELECT 1 k) a USING (k)", &["1"]);
    same(
        run("SELECT a.k FROM (SELECT 1 k) a FULL JOIN (SELECT 1 k) a USING (k)", &[]),
        plain_analysis("AMBIGUOUS_REFERENCE", ["`a`.`k`".into(), "[`a`.`k`, `a`.`k`]".into()]),
    );
    // Aliasing drops hidden columns.
    let err = run("SELECT a.k FROM ((SELECT 1 k) a JOIN (SELECT 1 k) b USING (k)) j", &[]).unwrap_err();
    assert!(err.message().contains("UNRESOLVED_COLUMN.WITH_SUGGESTION"), "{err}");

    // Missing USING column error class: all left keys checked before right,
    // sorted by raw column name before backtick quoting (`a` before `a1`).
    same(
        run("SELECT * FROM (SELECT 1 a1, 2 a) l JOIN (SELECT 3 x) r USING (a, missing)", &[]),
        plain_analysis("UNRESOLVED_USING_COLUMN_FOR_JOIN", ["`missing`".into(), "left".into(), "`a`, `a1`".into()]),
    );
    same(
        run("SELECT * FROM (SELECT 1 k) l JOIN (SELECT 1 z, 2 b) r USING (k)", &[]),
        plain_analysis("UNRESOLVED_USING_COLUMN_FOR_JOIN", ["`k`".into(), "right".into(), "`b`, `z`".into()]),
    );

    // Target witness c_r2_identity: Connect left.join(right, "k", how).select(left.k, right.k).
    let sql_rel = |q: &str, id: i64| {
        with_id(relation(R::Sql(pb::Sql { query: q.into(), ..Default::default() })), id)
    };
    let left_rel = || sql_rel("SELECT 1 AS k", 11);
    let right_rel = || sql_rel("SELECT CAST(2 AS BIGINT) AS k", 12);
    for (kind, exp_schema, exp_rows) in [
        (
            pb::join::JoinType::FullOuter,
            [("k".into(), "Int32".into(), true), ("k".into(), "Int64".into(), true)],
            vec!["1\tNULL", "NULL\t2"],
        ),
        (
            pb::join::JoinType::LeftOuter,
            [("k".into(), "Int32".into(), false), ("k".into(), "Int64".into(), true)],
            vec!["1\tNULL"],
        ),
        (
            pb::join::JoinType::RightOuter,
            [("k".into(), "Int32".into(), true), ("k".into(), "Int64".into(), false)],
            vec!["NULL\t2"],
        ),
    ] {
        let q = select(using_join(left_rel(), right_rel(), &["k"], kind), vec![column("k", 11), column("k", 12)]);
        let b = connect(q).unwrap();
        assert_eq!(schema_sig(&b), exp_schema);
        assert_eq!(rows(&b), exp_rows);
    }
    // Connect P1-4a: j["b.k"] resolves hidden qualified key via join's own plan_id.
    let alias_rel = |input: pb::Relation, name: &str, id: i64| {
        with_id(
            relation(R::SubqueryAlias(Box::new(pb::SubqueryAlias {
                input: Some(Box::new(input)),
                alias: name.into(),
                qualifier: vec![],
            }))),
            id,
        )
    };
    let j_full = with_id(
        using_join(
            alias_rel(sql_rel("SELECT 1 k", 31), "a", 32),
            alias_rel(sql_rel("SELECT 2 k", 33), "b", 34),
            &["k"],
            pb::join::JoinType::FullOuter,
        ),
        35,
    );
    assert_eq!(rows(&connect(select(j_full.clone(), vec![column("b.k", 35)])).unwrap()), ["2", "NULL"]);
    // Connect P1-4b: Project and ToDf inherit child USING metadata.
    assert_eq!(
        rows(&connect(select(select(j_full.clone(), vec![column("k", 0)]), vec![column("k", 34)])).unwrap()),
        ["2", "NULL"]
    );
    assert_eq!(
        rows(&connect(select(select(j_full.clone(), vec![column("k", 0)]), vec![star(34)])).unwrap()),
        ["2", "NULL"]
    );
    let to_df = relation(R::ToDf(Box::new(pb::ToDf {
        input: Some(Box::new(j_full.clone())),
        column_names: vec!["merged".into()],
    })));
    assert_eq!(rows(&connect(select(to_df.clone(), vec![column("k", 34)])).unwrap()), ["2", "NULL"]);
    // Spark qualifiedAccessOnly: unqualified `"k"` never resolves hidden metadata after toDF.
    let err = connect(select(to_df, vec![column("k", 0)])).unwrap_err();
    assert!(err.message().contains("[U-missing-reference]"), "{err}");
    let left_only = with_id(
        using_join(
            alias_rel(sql_rel("SELECT 1 k", 51), "a", 52),
            alias_rel(sql_rel("SELECT 2 k", 53), "b", 54),
            &["k"],
            pb::join::JoinType::LeftOuter,
        ),
        55,
    );
    let left_renamed = relation(R::ToDf(Box::new(pb::ToDf {
        input: Some(Box::new(left_only)),
        column_names: vec!["merged".into()],
    })));
    let err = connect(select(left_renamed.clone(), vec![column("k", 0)])).unwrap_err();
    assert!(err.message().contains("[U-missing-reference]"), "{err}");
    assert_eq!(rows(&connect(select(left_renamed, vec![column("k", 54)])).unwrap()), ["NULL"]);
    // Opus P1-1 / P2-1 regressions:
    // 1. Project drops `k` from output -> unqualified `k` does not fall back to hidden `b.k`.
    let inner_xy = with_id(
        using_join(
            sql_rel("SELECT 1 k, 10 x", 61),
            sql_rel("SELECT 1 k, 20 y", 62),
            &["k"],
            pb::join::JoinType::Inner,
        ),
        63,
    );
    let err = connect(select(select(inner_xy, vec![column("x", 0)]), vec![column("k", 0)])).unwrap_err();
    assert!(err.message().contains("[U-missing-reference]"), "{err}");
    // 2. SQL ORDER BY unqualified `k` still hits merged `k` in `order_input`.
    let ord_in = run(
        "SELECT x FROM (SELECT 1 k, 10 x UNION ALL SELECT 2 k, 5 x) a LEFT JOIN (SELECT 2 k) b USING (k) ORDER BY k DESC",
        &[],
    )
    .unwrap();
    assert_eq!(rows_ordered(&ord_in), ["5", "10"]);
    // 3. Project above FULL USING fed into a second JOIN keeps hidden `b.k` defined and reachable.
    let full_xy = using_join(
        alias_rel(sql_rel("SELECT 1 k, 10 x", 71), "a", 72),
        alias_rel(sql_rel("SELECT 2 k, 20 y", 73), "b", 74),
        &["k"],
        pb::join::JoinType::FullOuter,
    );
    let proj_x = select(full_xy, vec![column("x", 0)]);
    let joined_c = using_join(proj_x, sql_rel("SELECT 10 x", 75), &["x"], pb::join::JoinType::Inner);
    assert_eq!(rows(&connect(select(joined_c, vec![column("k", 74)])).unwrap()), ["NULL"]);
    // Connect P1-4c (Spark test_parity_column.py): normal candidate beats historically hidden one.
    let d1 = sql_rel("SELECT 20 AS key, 'T2' AS val", 41);
    let d2 = || sql_rel("SELECT 20 AS id", 42);
    let d3 = sql_rel("SELECT 99 AS id, 'T2' AS val", 43);
    let enriched = select(
        using_join(d3, d2(), &["id"], pb::join::JoinType::LeftOuter),
        vec![column("val", 43), column("id", 42)],
    );
    let left_j = relation(R::Join(Box::new(pb::Join {
        left: Some(Box::new(d1)),
        right: Some(Box::new(d2())),
        join_condition: eq(column("key", 41), column("id", 42)),
        join_type: pb::join::JoinType::LeftOuter as i32,
        ..Default::default()
    })));
    let parity = select(
        using_join(left_j, enriched, &["val"], pb::join::JoinType::FullOuter),
        vec![column("id", 42)],
    );
    assert_eq!(rows(&connect(parity).unwrap()), ["20"]);
    // Connect DataFrame star over FULL USING.
    let q = select(
        using_join(sql_rel("SELECT 1 k, 10 x", 11), sql_rel("SELECT CAST(2 AS BIGINT) k, 20 y", 12), &["k"], pb::join::JoinType::FullOuter),
        vec![star(11), star(12)],
    );
    assert_eq!(rows(&connect(q).unwrap()), ["1\t10\tNULL\tNULL", "NULL\tNULL\t2\t20"]);
    // Connect USING self-join: INNER resolves left k in output; FULL is ambiguous.
    let s = || sql_rel("SELECT 1 k, 2 x", 15);
    assert_eq!(
        rows(&connect(select(using_join(s(), s(), &["k"], pb::join::JoinType::Inner), vec![column("k", 15)])).unwrap()),
        ["1"]
    );
    same(
        connect(select(using_join(s(), s(), &["k"], pb::join::JoinType::FullOuter), vec![column("k", 15)])),
        plain_analysis("AMBIGUOUS_COLUMN_REFERENCE", [r#""k""#.into()]),
    );
}

#[test]
fn natural_joins_follow_spark_multiset_semantics() {
    // Target witnesses g_natural_join_32, 33, 34.
    let b32 = run("SELECT * FROM (SELECT 1 AS ID) t1 NATURAL JOIN (SELECT 1 AS id) t2", &[]).unwrap();
    assert_eq!(schema_sig(&b32), [("ID".into(), "Int32".into(), false)]);
    assert_eq!(rows(&b32), ["1"]);

    let b33 = run(
        "SELECT * FROM (SELECT 1 AS c1, 2 AS c1, 3 AS c2) NATURAL JOIN (SELECT 1 AS c1, 2 AS c1, 3 AS c2)",
        &[],
    )
    .unwrap();
    let names33: Vec<_> = b33[0].schema().fields().iter().map(|f| f.name().clone()).collect();
    assert_eq!(names33, ["c1", "c1", "c2", "c1", "c1"]);
    assert_eq!(rows(&b33), ["1\t1\t3\t2\t2"]);

    let b34 = run(
        "SELECT * FROM (SELECT 1 AS c1, 2 AS c1, 3 AS c2) NATURAL JOIN (SELECT 1 AS c1, 3 AS c2)",
        &[],
    )
    .unwrap();
    let names34: Vec<_> = b34[0].schema().fields().iter().map(|f| f.name().clone()).collect();
    assert_eq!(names34, ["c1", "c2", "c1"]);
    assert_eq!(rows(&b34), ["1\t3\t2"]);

    // NATURAL LEFT / RIGHT / FULL with duplicate keys & empty common columns.
    check(
        "SELECT * FROM (SELECT 1 AS c1, 2 AS c1, 3 AS c2) a NATURAL LEFT JOIN (SELECT 9 AS c1, 8 AS c1, 3 AS c2) b",
        &["1\t1\t3\t2\tNULL"],
    );
    check(
        "SELECT * FROM (SELECT 1 AS c1, 2 AS c1, 3 AS c2) a NATURAL RIGHT JOIN (SELECT 9 AS c1, 8 AS c1, 3 AS c2) b",
        &["9\t9\t3\tNULL\t8"],
    );
    check("SELECT * FROM (SELECT 1 a) l NATURAL JOIN (SELECT 2 b) r", &["1\t2"]);
    check("SELECT * FROM (SELECT 1 a) l NATURAL LEFT JOIN (SELECT 2 b WHERE false) r", &["1\tNULL"]);
    check("SELECT * FROM (SELECT 1 a) l NATURAL FULL JOIN (SELECT 2 b WHERE false) r", &["1\tNULL"]);
    let err = run("SELECT * FROM (SELECT 1 k) a NATURAL CROSS JOIN (SELECT 1 k) b", &[]).unwrap_err();
    assert!(err.message().contains("INCOMPATIBLE_JOIN_TYPES"), "{err}");
}

#[test]
fn semi_and_anti_joins_follow_spark() {
    // Equi, NULLs, duplicates, and null-safe `<=>`.
    check(
        "SELECT * FROM VALUES (1, 'a'), (2, 'b'), (2, 'c'), (CAST(NULL AS INT), 'n') l(id, v) \
         LEFT SEMI JOIN VALUES (2), (2), (3), (CAST(NULL AS INT)) r(id) ON l.id = r.id",
        &["2\tb", "2\tc"],
    );
    check(
        "SELECT * FROM VALUES (1, 'a'), (2, 'b'), (2, 'c'), (CAST(NULL AS INT), 'n') l(id, v) \
         LEFT ANTI JOIN VALUES (2), (2), (3), (CAST(NULL AS INT)) r(id) ON l.id = r.id",
        &["1\ta", "NULL\tn"],
    );
    check(
        "SELECT * FROM VALUES (1, 'a'), (CAST(NULL AS INT), 'n') l(id, v) \
         SEMI JOIN VALUES (1), (CAST(NULL AS INT)) r(id) ON l.id <=> r.id",
        &["1\ta", "NULL\tn"],
    );
    check(
        "SELECT * FROM VALUES (1, 'a'), (CAST(NULL AS INT), 'n') l(id, v) \
         ANTI JOIN VALUES (1), (CAST(NULL AS INT)) r(id) ON l.id <=> r.id",
        &[],
    );
    // Unconditional SEMI / ANTI with non-empty and empty right sides.
    check("SELECT * FROM VALUES (1), (2) l(id) LEFT SEMI JOIN VALUES (10) r(id)", &["1", "2"]);
    check("SELECT * FROM VALUES (1), (2) l(id) LEFT ANTI JOIN VALUES (10) r(id)", &[]);
    check(
        "SELECT * FROM VALUES (1), (2) l(id) LEFT SEMI JOIN (SELECT 1 id WHERE false) r",
        &[],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(id) LEFT ANTI JOIN (SELECT 1 id WHERE false) r",
        &["1", "2"],
    );
    // Aggregate above unconditionally empty LEFT ANTI exercises zero-row cut cleanly.
    check("SELECT count(*) FROM range(2) l LEFT ANTI JOIN range(2) r", &["0"]);
    check("SELECT count(*) FROM range(2) l LEFT SEMI JOIN range(2) r", &["2"]);

    // USING reorders matched left keys to the front and drops right columns and metadata.
    let semi_u = run(
        "SELECT * FROM VALUES (1, 10), (2, 20) l(x, id) LEFT SEMI JOIN VALUES (20, 200) r(id, y) USING (id)",
        &[],
    )
    .unwrap();
    assert_eq!(schema_sig(&semi_u), [("id".into(), "Int32".into(), false), ("x".into(), "Int32".into(), false)]);
    assert_eq!(rows(&semi_u), ["20\t2"]);
    let anti_u = run(
        "SELECT * FROM VALUES (1, 10), (2, 20) l(x, id) LEFT ANTI JOIN VALUES (20, 200) r(id, y) USING (id)",
        &[],
    )
    .unwrap();
    assert_eq!(schema_sig(&anti_u), [("id".into(), "Int32".into(), false), ("x".into(), "Int32".into(), false)]);
    assert_eq!(rows(&anti_u), ["10\t1"]);
    let dup_u = run(
        "SELECT * FROM VALUES (1, 20) l(x, id) LEFT SEMI JOIN VALUES (20, 200) r(id, y) USING (id, id)",
        &[],
    )
    .unwrap();
    assert_eq!(
        schema_sig(&dup_u),
        [
            ("id".into(), "Int32".into(), false),
            ("id".into(), "Int32".into(), false),
            ("x".into(), "Int32".into(), false),
        ]
    );
    assert_eq!(rows(&dup_u), ["20\t20\t1"]);

    // Left's carried USING hidden metadata survives SEMI; right columns and metadata are gone.
    check(
        "SELECT b.id FROM ((SELECT 1 id, 10 x) a INNER JOIN (SELECT 1 id, 20 y) b USING (id)) \
         LEFT SEMI JOIN (SELECT 1 id) c ON a.id = c.id",
        &["1"],
    );
    for sql in [
        "SELECT r.id FROM VALUES (1, 10) l(x, id) LEFT SEMI JOIN VALUES (10, 200) r(id, y) ON l.id = r.id",
        "SELECT r.id FROM VALUES (1, 10) l(x, id) LEFT SEMI JOIN VALUES (10, 200) r(id, y) USING (id)",
    ] {
        let err = run(sql, &[]).unwrap_err();
        assert!(err.message().contains("UNRESOLVED_COLUMN.WITH_SUGGESTION"), "{sql}: {err}");
    }
    let err = run(
        "SELECT r.* FROM VALUES (1, 10) l(x, id) LEFT SEMI JOIN VALUES (10, 200) r(id, y) ON l.id = r.id",
        &[],
    )
    .unwrap_err();
    assert!(err.message().contains("CANNOT_RESOLVE_STAR_EXPAND"), "{err}");

    // Case-variant same-definition columns (`SELECT id, ID`) share one AttributeSet
    // id in Spark 4.3.0, so USING removes both and ON resolves without ambiguity.
    let case_semi = run(
        "SELECT * FROM (SELECT id, ID FROM range(2)) l LEFT SEMI JOIN range(1) r USING (id)",
        &[],
    )
    .unwrap();
    assert_eq!(schema_sig(&case_semi), [("id".into(), "Int64".into(), false)]);
    assert_eq!(rows(&case_semi), ["0"]);
    let case_anti = run(
        "SELECT * FROM (SELECT id, ID FROM range(2)) l LEFT ANTI JOIN range(1) r USING (id)",
        &[],
    )
    .unwrap();
    assert_eq!(schema_sig(&case_anti), [("id".into(), "Int64".into(), false)]);
    assert_eq!(rows(&case_anti), ["1"]);
    check(
        "SELECT l.id FROM (SELECT id, ID FROM range(2)) l LEFT SEMI JOIN range(1) r ON l.id = r.id",
        &["0"],
    );
    // Explicit SQL table alias column list `l(id, x)` allocates fresh ids per column
    // (matching Spark Project [id#0L AS id#2L, id#0L AS x#3L]), so USING keeps `x`.
    let alias_semi = run(
        "SELECT * FROM (SELECT id, id FROM range(2)) l(id, x) LEFT SEMI JOIN range(1) r USING (id)",
        &[],
    )
    .unwrap();
    assert_eq!(
        schema_sig(&alias_semi),
        [("id".into(), "Int64".into(), false), ("x".into(), "Int64".into(), false)]
    );
    assert_eq!(rows(&alias_semi), ["0\t0"]);
    let alias_anti = run(
        "SELECT * FROM (SELECT id, id FROM range(2)) l(id, x) LEFT ANTI JOIN range(1) r USING (id)",
        &[],
    )
    .unwrap();
    assert_eq!(
        schema_sig(&alias_anti),
        [("id".into(), "Int64".into(), false), ("x".into(), "Int64".into(), false)]
    );
    assert_eq!(rows(&alias_anti), ["1\t1"]);

    // Connect DataFrame plan_id (Spark 4.3.0 ColumnResolutionHelper):
    // - independent left/right: l["id"] ok, r["id"] and r["*"] -> CANNOT_RESOLVE_DATAFRAME_COLUMN
    // - self-semi/anti: a["id"] ok, a["*"] -> AMBIGUOUS_COLUMN_REFERENCE (ambiguity checked before liveness)
    let semi_join = |l, r, cond| {
        relation(R::Join(Box::new(pb::Join {
            left: Some(Box::new(l)),
            right: Some(Box::new(r)),
            join_condition: cond,
            join_type: pb::join::JoinType::LeftSemi as i32,
            ..Default::default()
        })))
    };
    let anti_join = |l, r, cond| {
        relation(R::Join(Box::new(pb::Join {
            left: Some(Box::new(l)),
            right: Some(Box::new(r)),
            join_condition: cond,
            join_type: pb::join::JoinType::LeftAnti as i32,
            ..Default::default()
        })))
    };
    let l = with_id(range(3), 1);
    let r = with_id(range(2), 2);
    let j = semi_join(l.clone(), r.clone(), eq(column("id", 1), column("id", 2)));
    assert_eq!(rows(&connect(select(j.clone(), vec![column("id", 1)])).unwrap()), ["0", "1"]);
    let err = connect(select(j.clone(), vec![column("id", 2)])).unwrap_err();
    assert!(err.message().contains("CANNOT_RESOLVE_DATAFRAME_COLUMN"), "{err}");
    let err = connect(select(j, vec![star(2)])).unwrap_err();
    assert!(err.message().contains("CANNOT_RESOLVE_DATAFRAME_COLUMN"), "{err}");
    let self_semi = using_join(l.clone(), l.clone(), &["id"], pb::join::JoinType::LeftSemi);
    assert_eq!(rows(&connect(select(self_semi.clone(), vec![column("id", 1)])).unwrap()), ["0", "1", "2"]);
    let err = connect(select(self_semi, vec![star(1)])).unwrap_err();
    assert!(err.message().contains("AMBIGUOUS_COLUMN_REFERENCE"), "{err}");
    let self_anti = anti_join(l.clone(), l.clone(), None);
    assert_eq!(rows(&connect(select(self_anti.clone(), vec![column("id", 1)])).unwrap()), Vec::<String>::new());
    let err = connect(select(self_anti, vec![star(1)])).unwrap_err();
    assert!(err.message().contains("AMBIGUOUS_COLUMN_REFERENCE"), "{err}");
    let self_uncond = semi_join(l.clone(), l.clone(), None);
    assert_eq!(rows(&connect(select(self_uncond, vec![column("id", 1)])).unwrap()), ["0", "1", "2"]);
    // Cross-level star propagation (Spark 4.3.0 ColumnResolutionHelper):
    // pruned/dropped copies in child subtrees do not cause ambiguity in outer joins.
    let one_lit = expr(pb::expression::ExprType::Alias(Box::new(pb::expression::Alias {
        expr: Some(Box::new(expr(pb::expression::ExprType::Literal(pb::expression::Literal {
            literal_type: Some(pb::expression::literal::LiteralType::Integer(1)),
            ..Default::default()
        })))),
        name: vec!["c".into()],
        ..Default::default()
    })));
    let cross_pruned = raw_join(l.clone(), select(l.clone(), vec![one_lit.clone()]), None);
    assert_eq!(
        rows(&connect(select(cross_pruned, vec![star(1)])).unwrap()),
        ["0", "0", "0", "1", "1", "1", "2", "2", "2"]
    );
    let b_semi_a = semi_join(r.clone(), l.clone(), None);
    let outer_inner = raw_join(b_semi_a.clone(), l.clone(), None);
    assert_eq!(
        rows(&connect(select(outer_inner, vec![star(1)])).unwrap()),
        ["0", "0", "1", "1", "2", "2"]
    );
    let nested_semi = semi_join(l.clone(), b_semi_a, None);
    assert_eq!(rows(&connect(select(nested_semi, vec![star(1)])).unwrap()), ["0", "1", "2"]);
    // Subtree star ambiguity persists even when an intermediate Project prunes its columns.
    for inner in [
        semi_join(l.clone(), l.clone(), None),
        anti_join(l.clone(), l.clone(), None),
        raw_join(l.clone(), l.clone(), None),
    ] {
        let pruned_ambig = select(inner, vec![one_lit.clone()]);
        let outer = raw_join(l.clone(), pruned_ambig, None);
        let err = connect(select(outer, vec![star(1)])).unwrap_err();
        assert!(err.message().contains("AMBIGUOUS_COLUMN_REFERENCE"), "{err}");
    }
}

#[test]
fn theta_joins_follow_spark() {
    // Non-equi across INNER, CROSS ... ON, LEFT/RIGHT/FULL OUTER, LEFT SEMI, LEFT ANTI.
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) INNER JOIN VALUES (2), (3) r(b) ON l.a < r.b",
        &["1\t2", "1\t3", "2\t3"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) CROSS JOIN VALUES (2), (3) r(b) ON l.a < r.b",
        &["1\t2", "1\t3", "2\t3"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) LEFT OUTER JOIN VALUES (2), (3) r(b) ON l.a < r.b",
        &["1\t2", "1\t3", "2\t3", "3\tNULL"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) RIGHT OUTER JOIN VALUES (2), (3) r(b) ON l.a < r.b",
        &["1\t2", "1\t3", "2\t3"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) FULL OUTER JOIN VALUES (2), (3) r(b) ON l.a < r.b",
        &["1\t2", "1\t3", "2\t3", "3\tNULL"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) LEFT SEMI JOIN VALUES (2) r(b) ON l.a < r.b",
        &["1"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) LEFT ANTI JOIN VALUES (2) r(b) ON l.a < r.b",
        &["2", "3"],
    );
    // Mixed equi + theta, single-side predicates in ON, constant FALSE / NULL / TRUE.
    check(
        "SELECT * FROM VALUES (1, 10), (2, 20) l(a, x) LEFT OUTER JOIN VALUES (1, 100), (2, 5) r(b, y) \
         ON l.a = r.b AND l.x < r.y",
        &["1\t10\t1\t100", "2\t20\tNULL\tNULL"],
    );
    check(
        "SELECT * FROM VALUES (1, 10), (2, 20) l(a, x) FULL OUTER JOIN VALUES (1, 100), (2, 5) r(b, y) \
         ON l.a = r.b AND l.x < r.y",
        &["1\t10\t1\t100", "2\t20\tNULL\tNULL", "NULL\tNULL\t2\t5"],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(a) LEFT OUTER JOIN VALUES (10), (20) r(b) ON l.a = 1",
        &["1\t10", "1\t20", "2\tNULL"],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(a) LEFT OUTER JOIN VALUES (10), (20) r(b) ON r.b = 10",
        &["1\t10", "2\t10"],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(a) LEFT OUTER JOIN VALUES (10) r(b) ON FALSE",
        &["1\tNULL", "2\tNULL"],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(a) LEFT OUTER JOIN VALUES (10) r(b) ON CAST(NULL AS BOOLEAN)",
        &["1\tNULL", "2\tNULL"],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(a) LEFT ANTI JOIN VALUES (10) r(b) ON CAST(NULL AS BOOLEAN)",
        &["1", "2"],
    );
    // Disjunctions, BETWEEN, IN, NULLIF, CASE WHEN (including non-atom Kind::With inlining in non-ANSI).
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) INNER JOIN VALUES (1, 2), (3, 3) r(lo, hi) \
         ON l.a BETWEEN r.lo AND r.hi",
        &["1\t1\t2", "2\t1\t2", "3\t3\t3"],
    );
    check(
        "SELECT * FROM VALUES (1), (2), (3) l(a) INNER JOIN VALUES (1, 3) r(x, y) ON l.a IN (r.x, r.y)",
        &["1\t1\t3", "3\t1\t3"],
    );
    check_with(
        "SELECT * FROM VALUES (1), (2) l(a) INNER JOIN VALUES (1), (5) r(b) ON (l.a + r.b) BETWEEN 2 AND 3",
        &[("spark.sql.ansi.enabled", "false")],
        &["1\t1", "2\t1"],
    );
    // Foldable non-atomic BETWEEN / IN / nested With rebind Bound cleanly during inline_with.
    check(
        "SELECT l.id FROM range(3) l LEFT SEMI JOIN range(3) r ON abs(1e0) BETWEEN 0e0 AND 2e0",
        &["0", "1", "2"],
    );
    check(
        "SELECT l.id FROM range(3) l LEFT SEMI JOIN range(3) r ON abs(1e0) IN (1e0, 2e0)",
        &["0", "1", "2"],
    );
    check(
        "SELECT l.id FROM range(3) l LEFT SEMI JOIN range(3) r ON NULLIF(abs(1e0), 2e0) BETWEEN 0e0 AND 2e0",
        &["0", "1", "2"],
    );
    // Proven non-zero BIGINT `%` and `pmod` omit unreachable Raise templates in theta ON.
    check("SELECT l.id FROM range(3) l LEFT SEMI JOIN range(1, 2) r ON l.id % 2 < r.id", &["0", "2"]);
    check("SELECT l.id FROM range(3) l LEFT SEMI JOIN range(1, 2) r ON pmod(l.id, 2) < r.id", &["0", "2"]);
    // Same column in both equi `on` and theta `filter` deduplicates cleanly.
    check(
        "SELECT * FROM VALUES (1, 10), (2, 20) l(a, x) INNER JOIN VALUES (1, 1), (1, 2) r(b, c) \
         ON l.a = r.b AND l.a <> r.c",
        &["1\t10\t1\t2"],
    );
    // Carried USING hidden column referenced inside a subsequent theta filter.
    check(
        "SELECT a.x, b.y FROM ((SELECT 1 id, 10 x) a INNER JOIN (SELECT 1 id, 20 y) b USING (id)) \
         LEFT SEMI JOIN (SELECT 2 k) c ON b.id < c.k",
        &["10\t20"],
    );
    check(
        "SELECT * FROM VALUES (1), (2) l(a) INNER JOIN VALUES (1), (3) r(b) \
         ON CASE WHEN l.a = 1 THEN r.b = 3 ELSE r.b = 1 END",
        &["1\t3", "2\t1"],
    );
    // Floating total-order theta comparisons via LocalRelation: NaN = -NaN, 1.0 < NaN, -0.0 = 0.0.
    use arrow_array::{ArrayRef, Float64Array};
    let dbl = |name: &str, vals: Vec<Option<f64>>, id: i64| {
        let data: ArrayRef = Arc::new(Float64Array::from(vals));
        let b = RecordBatch::try_from_iter([(name, data)]).unwrap();
        with_id(
            relation(R::LocalRelation(pb::LocalRelation {
                data: Some(ipc(&b.schema(), &[b]).unwrap()),
                schema: None,
            })),
            id,
        )
    };
    let or_cond = function(
        "or",
        vec![
            function("==", vec![column("a", 1), column("b", 2)]),
            function("<", vec![column("a", 1), column("b", 2)]),
        ],
    );
    let b = connect(raw_join(
        dbl("a", vec![Some(-f64::NAN), Some(1.0)], 1),
        dbl("b", vec![Some(f64::NAN), Some(2.0)], 2),
        Some(or_cond),
    ))
    .unwrap();
    assert_eq!(rows(&b), ["1.0\t2.0", "1.0\tNaN", "NaN\tNaN"]);
    let lt_cond = function("<", vec![column("a", 1), column("b", 2)]);
    let b = connect(raw_join(
        dbl("a", vec![Some(-0.0)], 1),
        dbl("b", vec![Some(0.0)], 2),
        Some(lt_cond),
    ))
    .unwrap();
    assert!(rows(&b).is_empty());
    let neg_or_false = function(
        "or",
        vec![
            function("==", vec![column("a", 1), column("b", 2)]),
            expr(pb::expression::ExprType::Literal(pb::expression::Literal {
                literal_type: Some(pb::expression::literal::LiteralType::Boolean(false)),
                ..Default::default()
            })),
        ],
    );
    let b = connect(raw_join(
        dbl("a", vec![Some(-0.0)], 1),
        dbl("b", vec![Some(0.0)], 2),
        Some(neg_or_false),
    ))
    .unwrap();
    assert_eq!(rows(&b), ["-0.0\t0.0"]);
}
