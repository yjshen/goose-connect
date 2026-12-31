//! INNER and CROSS joins through the full binder, placement, emitter and embedded engine.
use super::tests::{bind_relation, run, run_query_on};
use crate::{emit, ipc, pb, tests::test_server_with_options};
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
    let q = emit::emit(bind_relation(&sess, rel).unwrap(), "join".into()).unwrap();
    run_query_on(&server, q).unwrap()
}

fn rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows: Vec<String> = batches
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
        .collect();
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
    refused("SELECT * FROM range(2) a LEFT JOIN range(2) b ON a.id = b.id", "join");
    refused("SELECT * FROM range(2) a JOIN range(2) b USING (id)", "join");
    refused("SELECT * FROM range(2) a NATURAL JOIN range(2) b", "join");
    refused("SELECT * FROM range(2) a JOIN range(2) b ON a.id < b.id", "join");
    refused("SELECT * FROM range(2) a JOIN range(2) b ON a.id = a.id", "join");
    refused("SELECT * FROM range(2) a JOIN range(2) b ON a.id = b.id OR a.id = 0", "join");
    refused("SELECT rand() FROM range(2) a JOIN range(2) b ON a.id = b.id", "join");
    refused("SELECT 1 / a.id FROM range(2) a JOIN range(2) b ON a.id = b.id", "join");
    refused("SELECT * FROM (SELECT 1 / id AS x FROM range(2)) a JOIN range(2) b ON a.x = b.id", "join");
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
    let q = emit::emit(bind_relation(&sess, rel)?, "join".into())?;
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
