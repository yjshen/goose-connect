//! Exercise the full in-process decoder, binder, embedded engine and Arrow result path.
use super::tests::{bind_relation, run, run_query};
use crate::{
    ipc, lower_plan, pb,
    tests::{sql_relation, test_server},
    types,
};
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_cast::display::array_value_to_string;
use pb::relation::RelType as R;
use std::sync::Arc;

fn rows(batches: &[RecordBatch]) -> Vec<String> {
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

fn check(sql: &str, expected: &[&str]) {
    let result = run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert_eq!(rows(&result), expected, "{sql}");
}

#[test]
fn aggregate_golden_targets() {
    let mut names = std::collections::HashSet::new();
    for (prefix, cases) in [
        ("count", &[6, 7, 8][..]),
        ("grouping_set", &[19, 23, 25][..]),
        ("group_by_ordinal", &[16, 17]),
        ("having", &[6, 7, 14, 25, 26, 27, 28, 38, 40, 41, 44, 49]),
        ("order_by", &[29, 31, 32, 35, 36]),
    ] {
        for i in cases {
            names.insert(format!("g_{prefix}_{i}"));
        }
    }
    let mut failures = vec![];
    for line in std::fs::read_to_string("scripts/golden/cases.jsonl").unwrap().lines() {
        let case: serde_json::Value = serde_json::from_str(line).unwrap();
        let name = case["case"].as_str().unwrap();
        if !names.remove(name) {
            continue;
        }
        let sql = case["query"].as_str().unwrap();
        let batches = match run(sql, &[]) {
            Ok(b) => b,
            Err(e) => {
                failures.push(format!("{name}: {e}"));
                continue;
            }
        };
        let fields = batches[0]
            .schema()
            .fields()
            .iter()
            .map(|f| {
                let ty = types::from_arrow(f.data_type()).unwrap();
                format!("{}:{}", f.name(), types::spark_sql_type(&ty).to_lowercase())
            })
            .collect::<Vec<_>>()
            .join(",");
        let mut actual = rows(&batches);
        let mut expected: Vec<String> = serde_json::from_value(case["expected"]["rows"].clone()).unwrap();
        if name == "g_having_6" {
            actual.sort();
            expected.sort();
        }
        if case["schema"] != format!("struct<{fields}>") || actual != expected {
            failures.push(format!("{name}: {fields}, {actual:?}, expected {case}"));
        }
    }
    assert!(names.is_empty() && failures.is_empty(), "{names:?} {failures:#?}");
}

#[test]
fn global_and_grouped_aggregates() {
    check(
        "SELECT count(*),count(x),min(x),max(x),sum(x),avg(x),mean(x) FROM VALUES (1L),(NULL),(3L) t(x)",
        &["3\t2\t1\t3\t4\t2.0\t2.0"],
    );
    check(
        "SELECT k,count(*),count(x),min(x),max(x),sum(x),avg(x) FROM VALUES
          (NULL,NULL),(NULL,NULL),(1,3),(1,4),(2,NULL) t(k,x) GROUP BY k ORDER BY k",
        &["NULL\t2\t0\tNULL\tNULL\tNULL\tNULL", "1\t2\t2\t3\t4\t7\t3.5", "2\t1\t0\tNULL\tNULL\tNULL\tNULL"],
    );
    check(
        "SELECT min(x),max(x),min(b),max(b) FROM VALUES ('é',true),('z',false),('Ω',NULL) t(x,b)",
        &["z\tΩ\tfalse\ttrue"],
    );
    use arrow_array::{cast::AsArray, types::TimestampMicrosecondType};
    let b = run("SELECT min(d),max(ts) FROM VALUES (DATE '2021-03-04', TIMESTAMP '2020-01-01 00:00:00.123456') t(d,ts)", &[]).unwrap();
    assert_eq!(array_value_to_string(b[0].column(0), 0).unwrap(), "2021-03-04");
    assert_eq!(b[0].column(1).as_primitive::<TimestampMicrosecondType>().value(0), 1_577_836_800_123_456);
    check("SELECT count(*) HAVING true", &["1"]);
    check("SELECT avg(x) FROM VALUES (1),(1),(2) t(x)", &["1.3333333333333333"]);
    check("SELECT sum(x) FROM (SELECT id x FROM range(10) LIMIT 3)", &["3"]);
    check("SELECT 'a', count(*) FROM range(3) WHERE id * 0 = 1 GROUP BY 'a'", &[]);
    // The zero product can fold at planning time. Keep a second predicate
    // that reaches the engine and empties the input at execution.
    let server = test_server();
    let sess = server.session("constant-group").unwrap();
    let rel = sql_relation("SELECT 'a', count(*) FROM range(3) WHERE id % 2 = 2 GROUP BY 'a'");
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert!(q.envelope.nodes.iter().any(|n| matches!(n, goose_plan::PlanNode::Aggregate { .. })));
    assert!(q.envelope.scans.iter().any(|s| matches!(s, goose_plan::ScanBinding::Range { .. })));
    assert!(rows(&run_query(q).unwrap()).is_empty());
    check("SELECT sum(id) FROM range(3) GROUP BY 1L", &["3"]);
    check("SELECT sum(x) FROM (SELECT sum(id) AS x FROM range(4) GROUP BY id%2)", &["6"]);
    check("SELECT count(*) FROM (SELECT count(*) FROM range(3) HAVING false)", &["0"]);
    check("SELECT DISTINCT x FROM VALUES (1),(2),(1),(NULL),(NULL) t(x) ORDER BY x", &["NULL", "1", "2"]);
    check("SELECT count(*) FROM (SELECT DISTINCT a,b FROM VALUES(1,2),(1,3),(1,2) t(a,b))", &["2"]);
    check("SELECT id%2 AS k FROM range(5) GROUP BY 1 HAVING count(*) > 1 ORDER BY sum(id) DESC", &["0", "1"]);
    check("SELECT id%2 AS k, sum(id) AS s FROM range(5) GROUP BY k HAVING s > 4 ORDER BY s", &["0\t6"]);
    check("SELECT CASE WHEN count(*)>0 THEN CAST(sum(id) AS DOUBLE) END FROM range(4)", &["6.0"]);
}

#[test]
fn grouped_keys_and_output_aliases_have_clause_specific_precedence() {
    let query = "SELECT count(*) AS x FROM VALUES (1),(1),(2) t(x) GROUP BY t.x+1";
    check(&format!("{query} HAVING x+1=2"), &["2"]);
    check(&format!("{query} ORDER BY x+1"), &["1", "2"]);
    check(&format!("{query} ORDER BY t.x+1"), &["2", "1"]);
    check("SELECT count(*) FROM VALUES(1,2),(1,3) t(x,y) GROUP BY x+y HAVING (x+y)*2=8", &["1"]);
}

#[test]
fn aggregate_clause_diagnostics_use_the_resolved_scope() {
    use crate::errors::{analysis, tests::assert_same_error};
    let err = run("SELECT ID FROM range(3) GROUP BY 1L", &[]).unwrap_err();
    assert_same_error(err, analysis("MISSING_AGGREGATION", [r#""id""#.into(), r#""any_value(id)""#.into()]));
    for clause in ["HAVING b > 0", "ORDER BY b"] {
        let sql = format!("SELECT count(*) FROM VALUES (1,2) t(a,b) GROUP BY a {clause}");
        let err = run(&sql, &[]).expect_err(&sql);
        assert!(err.message().contains("[U-aggregate-call]"), "{sql}: {err}");
    }
}

#[test]
fn sum_is_bigint_before_bitwise_and_arithmetic_operations() {
    let server = test_server();
    let sess = server.session("sum").unwrap();
    let rel = sql_relation("SELECT SUM(id), SUM(id) + 1, SUM(id) DIV 2 FROM range(4)");
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert!(q.physical.iter().all(|p| *p == goose_dataframe::internal::DataType::Int64));
    let b = run_query(q).unwrap();
    assert!(b[0].columns().iter().all(|c| c.data_type() == &arrow_schema::DataType::Int64));
    assert_eq!(rows(&b), ["6\t7\t3"]);
}

#[test]
fn aggregate_cardinality_and_demand() {
    for sql in [
        "SELECT 1 FROM range(0) GROUP BY 1",
        "SELECT count(*) FROM range(0) GROUP BY 'a'",
        "SELECT count(*) FROM range(10) WHERE false GROUP BY 'a'",
        "SELECT count(*) FROM range(10) LIMIT 0",
        "SELECT count(*) FROM range(0) HAVING count(*)>0",
    ] {
        check(sql, &[]);
    }
    for sql in [
        "SELECT count(*),sum(id),avg(id) FROM range(0)",
        "SELECT count(*),sum(id),avg(id) FROM (SELECT id FROM range(3) LIMIT 0)",
        "SELECT count(*),sum(1 DIV id),avg(id) FROM range(10) WHERE false",
        "SELECT count(*),sum(x),avg(x) FROM (SELECT 1 DIV id x FROM range(10)) WHERE false",
    ] {
        check(sql, &["0\tNULL\tNULL"]);
    }
    check("SELECT count(*) FROM (SELECT count(*) FROM range(0))", &["1"]);
    check("SELECT count(*) FROM (SELECT count(*) FROM range(0) GROUP BY id)", &["0"]);
    check("SELECT count(*) FROM (SELECT 1 DIV id FROM range(3))", &["3"]);
    check("SELECT count(*) FROM (SELECT id FROM range(3) WHERE 1 DIV id = 1) WHERE false", &["0"]);
    check("SELECT min(1 DIV id),sum(1 DIV id) FROM range(3) WHERE id<>0", &["0\t1"]);
    for sql in [
        "SELECT 1 DIV count(*) FROM range(0)",
        "SELECT 1 DIV 0, min(id) FROM range(0)",
        "SELECT count(*) FROM range(3) GROUP BY 1 DIV id",
        "SELECT sum(1 DIV id) FROM range(3)",
        "SELECT count(*) FROM range(0) HAVING 1 DIV count(*) > 0",
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(e.message().starts_with("[DIVIDE_BY_ZERO]"), "{sql} {e}");
    }
}

#[test]
fn c_cr6_fable_u_64() {
    let sql = "SELECT id, a FROM (SELECT id, x+x a FROM (SELECT id, 10 DIV (id-3) x FROM range(8)) LIMIT 2) WHERE a > 100 LIMIT 1";
    let err = run(sql, &[]).expect_err(sql);
    assert!(err.message().contains("[U-limit-prefix]"), "{err}");
}

#[test]
fn bounded_division_prefix_retains_scalar_admission() {
    // c_gen_chain_0850 relies on clamping the physical Range, but the
    // enclosing predicate does not need a compositional quotient interval.
    check(
        "SELECT id, x+1 y FROM (SELECT id, 10 DIV (id-4) x FROM range(10) LIMIT 4) WHERE x<0 LIMIT 2",
        &["0\t-1", "1\t-2"],
    );
}

#[test]
fn nullable_singletons_do_not_prove_a_unique_sort() {
    check(
        "SELECT k FROM VALUES (0,NULL),(1,NULL),(2,1) t(k,v) GROUP BY k ORDER BY k + min(0 % v), k DESC",
        &["1", "0", "2"],
    );
    let sql = "SELECT 1 DIV k FROM (SELECT k FROM VALUES (0,NULL),(1,NULL),(2,1) t(k,v)
               GROUP BY k ORDER BY k + min(v) LIMIT 1)";
    let err = run(sql, &[]).expect_err(sql);
    assert!(err.message().contains("[U-peer-limit]"), "{err}");
}

#[test]
fn aggregate_admission() {
    for (sql, reason) in [
        (
            "SELECT 1 DIV (count(*) - 1) FROM (SELECT rand() < 0.5e0 AS k FROM range(2)) t GROUP BY k",
            "random-guard",
        ),
        ("SELECT count(r), 1 DIV (count(*) - 1) FROM (SELECT rand() r FROM range(2))", "random-guard"),
        ("SELECT 1 DIV count(*) FROM range(2) WHERE rand() > 0.5e0", "random-guard"),
        ("SELECT count(id + 9223372036854775807) FROM range(3)", "aggregate-call"),
        ("SELECT count(*) FROM range(3) GROUP BY GROUPING SETS ((id),())", "sql-clause"),
        ("SELECT count(*) FROM range(3) GROUP BY CUBE(id)", "sql-clause"),
        ("SELECT count(*) FROM range(3) GROUP BY ROLLUP(id)", "sql-clause"),
        ("SELECT count(DISTINCT id,id),sum(id) FROM range(2)", "distinct-call"),
        ("SELECT count(t.*) FROM range(2) t", "star"),
        ("SELECT id,first(1 DIV x) FROM VALUES(1,2) t(id,x) GROUP BY id", "first-last"),
        ("SELECT count()", "aggregate-call"),
        ("SELECT count(1,2)", "aggregate-call"),
        ("SELECT 1 DIV id FROM range(4) GROUP BY id LIMIT 2", "peer-limit"),
        ("SELECT 1 DIV x FROM VALUES (1,1),(0,1),(2,2) t(x,y) GROUP BY x,y ORDER BY y LIMIT 1", "peer-limit"),
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(e.message().contains(&format!("[U-{reason}]")), "{sql}: {e}");
    }
    check("SELECT count(r) FROM (SELECT rand(7) r FROM range(3))", &["3"]);
    // A global aggregate's one row is Spark partition 0 (verified on 4.3.0 with 7 partitions).
    check("SELECT rand(1),count(*) FROM range(0, 100, 1, 7)", &["0.6363787615254752\t100"]);
    // Native spark.sum@1 / spark.avg@1 now compute exact Spark ANSI behavior directly.
    let overflow = run("SELECT sum(x) FROM VALUES(9223372036854775807L),(1L),(-1L) t(x)", &[]).unwrap_err();
    assert!(overflow.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{overflow}");
    check("SELECT avg(x) FROM VALUES(9007199254740993L),(-9007199254740992L) t(x)", &["0.0"]);
    check("SELECT avg(1.2)", &["1.20000"]);
    check("SELECT avg(2e0) FROM range(3)", &["2.0"]);
    // Compilation-only check for huge range: lowers to external spark.avg@1 without executing.
    let sess = test_server().session("avg-huge").unwrap();
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, sql_relation("SELECT avg(0) FROM range(9007199254740993)")).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert!(q.envelope.nodes.iter().any(|n| matches!(
        n,
        goose_plan::PlanNode::Aggregate { aggr_exprs, .. }
            if aggr_exprs.iter().any(|a| matches!(
                a,
                goose_plan::PlanAggExpr::External { func, .. }
                    if func.namespace == "spark" && func.name == "avg"
            ))
    )));
}

#[test]
fn aggregate_top_k_respects_conditional_demand() {
    for sql in [
        "SELECT 1 DIV x FROM VALUES (1,1),(0,1),(2,2) t(x,y) GROUP BY x,y ORDER BY y,x DESC LIMIT 1",
        "SELECT q AS result FROM (SELECT 1 DIV x q FROM VALUES (1,1),(0,1),(1,2) t(x,y)
         GROUP BY x,y ORDER BY y,x DESC LIMIT 1) t",
        "SELECT MAX(q) FROM (SELECT 1 DIV x AS q FROM VALUES (1,1),(0,1),(1,2) t(x,y)
         GROUP BY x,y ORDER BY y,x DESC LIMIT 1) t",
        "SELECT r + 1 AS o FROM (SELECT id, sum(v) DIV (id - 2) AS r FROM VALUES (1,10),(2,20) t(id,v)
         GROUP BY id ORDER BY id LIMIT 1) t",
        "SELECT id, s DIV (id - 2) AS q FROM (SELECT id, sum(v) AS s FROM VALUES (1,10),(2,20) t(id,v)
         GROUP BY id) t ORDER BY id LIMIT 1",
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(e.message().starts_with("[DIVIDE_BY_ZERO]"), "{sql}: {e}");
    }
    check(
        "SELECT id, IF(id=0, 0L, x) FROM (SELECT id, 1 DIV id x FROM range(3) GROUP BY id) t
         ORDER BY id LIMIT 1",
        &["0\t0"],
    );
    check(
        "SELECT CASE WHEN id=0 THEN 0L ELSE x END FROM (SELECT id, 1 DIV id x FROM range(3) GROUP BY id) t
         ORDER BY id LIMIT 1",
        &["0"],
    );
}

fn relation(kind: R) -> pb::Relation {
    pb::Relation { rel_type: Some(kind), ..Default::default() }
}
fn expression(sql: &str) -> pb::Expression {
    pb::Expression {
        expr_type: Some(pb::expression::ExprType::ExpressionString(pb::expression::ExpressionString {
            expression: sql.into(),
        })),
        ..Default::default()
    }
}
fn aggregate(input: pb::Relation, keys: &[&str], calls: &[&str]) -> pb::Relation {
    relation(R::Aggregate(Box::new(pb::Aggregate {
        input: Some(Box::new(input)),
        group_type: pb::aggregate::GroupType::Groupby as i32,
        grouping_expressions: keys.iter().map(|s| expression(s)).collect(),
        aggregate_expressions: calls.iter().map(|s| expression(s)).collect(),
        ..Default::default()
    })))
}
#[test]
fn aggregate_connect_and_local_batches() {
    let server = test_server();
    let sess = server.session("aggregate").unwrap();
    let compile = |rel| {
        lower_plan::compile_embedded(bind_relation(&sess, rel)?, &std::sync::atomic::AtomicBool::new(false))
    };
    let batch = |v| RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from(v)) as ArrayRef)]).unwrap();
    let a = batch(vec![Some(3), None]);
    let b = batch(vec![Some(-4), Some(1)]);
    let local = relation(R::LocalRelation(pb::LocalRelation {
        data: Some(ipc(&a.schema(), &[a.clone(), b]).unwrap()),
        schema: None,
    }));
    let q = compile(aggregate(local, &[], &["count(*)", "count(x)", "sum(x)", "avg(x)"])).unwrap();
    assert_eq!(q.schema.field(0).name(), "count(1)");
    assert_eq!(rows(&run_query(q).unwrap()), ["4\t3\t0\t0.0"]);
    let q =
        compile(aggregate(sql_relation("SELECT id FROM range(3)"), &["id"], &["count(1) AS count"])).unwrap();
    assert_eq!(q.schema.field(0).name(), "id");
    assert_eq!(q.schema.field(1).name(), "count");
    assert!(!q.schema.field(1).is_nullable());
    let mut result = rows(&run_query(q).unwrap());
    result.sort();
    assert_eq!(result, ["0\t1", "1\t1", "2\t1"]);
    let dedup = |all, columns| {
        relation(R::Deduplicate(Box::new(pb::Deduplicate {
            input: Some(Box::new(sql_relation("SELECT id%2 AS k FROM range(3)"))),
            column_names: columns,
            all_columns_as_keys: Some(all),
            ..Default::default()
        })))
    };
    let mut result = rows(&run_query(compile(dedup(true, vec![])).unwrap()).unwrap());
    result.sort();
    assert_eq!(result, ["0", "1"]);
    for rel in [dedup(false, vec![]), dedup(true, vec!["k".into()]), dedup(false, vec!["k".into()])] {
        assert!(compile(rel).is_err());
    }
}

#[test]
fn boolean_casts_match_spark_snapshots() {
    for (sql, name, nullable, expected) in [
        ("SELECT CAST(id AS BOOLEAN) FROM range(2)", "id", false, &["false", "true"][..]),
        ("SELECT CAST('true' AS BOOLEAN)", "CAST(true AS BOOLEAN)", true, &["true"][..]),
    ] {
        let b = run(sql, &[]).unwrap();
        let schema = b[0].schema();
        assert_eq!(schema.field(0).name(), name);
        assert_eq!(schema.field(0).data_type(), &arrow_schema::DataType::Boolean);
        assert_eq!(schema.field(0).is_nullable(), nullable);
        assert_eq!(rows(&b), expected);
    }
}

#[test]
fn grouped_expression_identity_and_having_casts() {
    let b = run("SELECT 1+id FROM range(3) GROUP BY id+1 ORDER BY 1+id", &[]).unwrap();
    assert_eq!(b[0].schema().field(0).name(), "(1 + id)");
    assert_eq!(rows(&b), ["1", "2", "3"]);
    check("SELECT 2*id FROM range(3) GROUP BY id*2 ORDER BY id*2", &["0", "2", "4"]);
    check("SELECT 1=id FROM range(3) GROUP BY id=1 ORDER BY id=1", &["false", "true"]);
    for (op, expected) in [("AND", ["false", "true"]), ("OR", ["false", "true"])] {
        check(
            &format!(
                "SELECT b {op} a FROM VALUES (true,true),(false,false) t(a,b) GROUP BY a {op} b ORDER BY 1"
            ),
            &expected,
        );
    }
    check("SELECT count(*) AS x FROM VALUES (1),(1),(2) t(x) GROUP BY x+1 HAVING 1+x=2", &["2"]);
    check("SELECT a, count(*) AS c FROM VALUES (1),(1),(2) t(a) GROUP BY a HAVING c>1", &["1\t2"]);
    check("SELECT sum(x) AS x FROM VALUES (1),(2) t(x) HAVING x > 2", &["3"]);
    check("SELECT count(*) FROM range(2) HAVING count(*)", &["2"]);
    check("SELECT count(*) FROM range(0) HAVING count(*)", &[]);
    check("SELECT count(*) FROM range(2) HAVING 'yes'", &["2"]);
    check("SELECT count(*) FROM range(2) HAVING 'false'", &[]);
    let b = run("SELECT CAST(id AS INT), count(*) FROM range(3) GROUP BY id ORDER BY id", &[]).unwrap();
    assert_eq!(b[0].schema().field(0).name(), "id");
    assert_eq!(rows(&b), ["0\t1", "1\t1", "2\t1"]);
}

#[test]
fn unproved_grouping_equivalence_and_diagnostics_fail_closed() {
    for sql in [
        "SELECT id FROM range(3) GROUP BY id+1",
        "SELECT count(*) AS x FROM VALUES (1),(2) t(x) GROUP BY x+1 HAVING x+2=3",
        "SELECT count(*) FROM range(3) GROUP BY id+1 ORDER BY id",
        "SELECT *, count(*) FROM VALUES (1,2) t(a,b) GROUP BY 3",
        "SELECT id AS a, id+1 AS A FROM range(3) GROUP BY a",
        "SELECT 1 FROM range(3) GROUP BY max(id)+1",
        "SELECT sum(id)+1 FROM range(3) GROUP BY 1",
        "SELECT a,b,sum(b)+2 FROM VALUES(1,2) data(a,b) GROUP BY 3",
        "SELECT 1 FROM range(3) WHERE max(id+1)>1",
    ] {
        let err = run(sql, &[]).expect_err(sql);
        assert!(err.message().contains("[U-aggregate-call]"), "{sql}: {err}");
    }
}

fn tagged(mut rel: pb::Relation, plan_id: i64) -> pb::Relation {
    rel.common = Some(pb::RelationCommon { plan_id: Some(plan_id), ..Default::default() });
    rel
}

fn frame_column(name: &str, plan_id: i64) -> pb::Expression {
    pb::Expression {
        expr_type: Some(pb::expression::ExprType::UnresolvedAttribute(pb::expression::UnresolvedAttribute {
            unparsed_identifier: name.into(),
            plan_id: Some(plan_id),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn frame() -> pb::Relation {
    tagged(relation(R::Range(pb::Range { end: 3, step: 1, ..Default::default() })), 10)
}

fn call(name: &str, arguments: Vec<pb::Expression>) -> pb::Expression {
    pb::Expression {
        expr_type: Some(pb::expression::ExprType::UnresolvedFunction(pb::expression::UnresolvedFunction {
            function_name: name.into(),
            arguments,
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn ascending(input: pb::Relation, key: pb::Expression) -> pb::Relation {
    use pb::expression::sort_order::{NullOrdering, SortDirection};
    relation(R::Sort(Box::new(pb::Sort {
        input: Some(Box::new(input)),
        is_global: Some(true),
        order: vec![pb::expression::SortOrder {
            child: Some(Box::new(key)),
            direction: SortDirection::Ascending as i32,
            null_ordering: NullOrdering::SortNullsFirst as i32,
        }],
    })))
}

#[test]
fn connect_top_k_projects_only_selected_groups() {
    let server = test_server();
    let sess = server.session("top-k").unwrap();
    let project = |input, exprs: &[&str]| {
        relation(R::Project(Box::new(pb::Project {
            input: Some(Box::new(input)),
            expressions: exprs.iter().map(|s| expression(s)).collect(),
        })))
    };
    let input = project(frame(), &["id % 2 AS x", "id AS y"]);
    let grouped = aggregate(input, &["x", "y"], &["count(1) AS count"]);
    for key in ["y", "x"] {
        let sorted = ascending(grouped.clone(), expression(key));
        let output = project(sorted, &["1 div (x-1)"]);
        let limit = relation(R::Limit(Box::new(pb::Limit { input: Some(Box::new(output)), limit: 1 })));
        let result = lower_plan::compile_embedded(
            bind_relation(&sess, limit).unwrap(),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .and_then(run_query);
        if key == "y" {
            assert_eq!(rows(&result.unwrap()), ["-1"]);
        } else {
            let err = result.unwrap_err();
            assert!(err.message().contains("[U-peer-limit]"), "{err}");
        }
    }
}

#[test]
fn connect_sort_matches_aggregate_output_before_commuting_keys() {
    let server = test_server();
    let sess = server.session("sort-alias").unwrap();
    let grouped = tagged(aggregate(frame(), &["(id+1) AS k"], &["count(1) AS count"]), 11);
    let sort = ascending(grouped, call("+", vec![frame_column("count", 11), expression("1")]));
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, sort).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    let mut result = rows(&run_query(q).unwrap());
    result.sort();
    assert_eq!(result, ["1\t1", "2\t1", "3\t1"]);
}

#[test]
fn connect_filter_on_aggregate_adds_a_private_having_slot() {
    let server = test_server();
    let sess = server.session("having").unwrap();
    let grouped = aggregate(frame(), &["id"], &["count(1) AS count"]);
    let filter = relation(R::Filter(Box::new(pb::Filter {
        input: Some(Box::new(grouped)),
        condition: Some(call(">", vec![call("max", vec![expression("id")]), expression("1")])),
    })));
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, filter).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(rows(&run_query(q).unwrap()), ["2\t1"]);
    let err = run("SELECT id FROM range(3) WHERE max(id) > 1", &[]).unwrap_err();
    assert!(err.message().starts_with("[INVALID_WHERE_CONDITION]"), "{err}");
}

#[test]
fn connect_sort_binds_the_input_plan_before_resolving_columns() {
    use pb::expression::sort_order::{NullOrdering, SortDirection};
    let server = test_server();
    let sess = server.session("sort").unwrap();
    let project = tagged(
        relation(R::Project(Box::new(pb::Project {
            input: Some(Box::new(frame())),
            expressions: vec![expression("id AS a")],
        }))),
        11,
    );
    let distinct = tagged(
        relation(R::Deduplicate(Box::new(pb::Deduplicate {
            input: Some(Box::new(frame())),
            all_columns_as_keys: Some(true),
            ..Default::default()
        }))),
        12,
    );
    let grouped = tagged(aggregate(frame(), &["id"], &["count(*) AS c"]), 13);
    for (input, name) in [(frame(), "id"), (project, "a"), (distinct, "id"), (grouped, "id")] {
        let id = input.common.as_ref().unwrap().plan_id.unwrap();
        let sort = relation(R::Sort(Box::new(pb::Sort {
            input: Some(Box::new(input)),
            is_global: Some(true),
            order: vec![pb::expression::SortOrder {
                child: Some(Box::new(frame_column(name, id))),
                direction: SortDirection::Descending as i32,
                null_ordering: NullOrdering::SortNullsLast as i32,
            }],
        })));
        let q = lower_plan::compile_embedded(
            bind_relation(&sess, sort).unwrap(),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
        let b = run_query(q).unwrap();
        let expected = if id == 13 { ["2\t1", "1\t1", "0\t1"] } else { ["2", "1", "0"] };
        assert_eq!(rows(&b), expected, "plan {id}");
    }
}

#[test]
fn connect_count_alias_ordinals_and_invalid_filter() {
    use crate::errors::{analysis, plain_analysis, tests::assert_same_error};
    use arrow_schema::DataType as A;
    use pb::expression::{Alias, ExprType as X, Literal, literal::LiteralType};
    let server = test_server();
    let sess = server.session("count").unwrap();
    let expr = |kind| pb::Expression { expr_type: Some(kind), ..Default::default() };
    let int =
        |n| expr(X::Literal(Literal { literal_type: Some(LiteralType::Integer(n)), ..Default::default() }));
    let bare = call("count", vec![expr(X::UnresolvedStar(Default::default()))]);
    let alias = expr(X::Alias(Box::new(Alias {
        expr: Some(Box::new(bare.clone())),
        name: vec!["count".into()],
        ..Default::default()
    })));
    let grouped = |keys, calls| {
        relation(R::Aggregate(Box::new(pb::Aggregate {
            input: Some(Box::new(frame())),
            group_type: pb::aggregate::GroupType::Groupby as i32,
            grouping_expressions: keys,
            aggregate_expressions: calls,
            ..Default::default()
        })))
    };
    for (rel, name) in [
        (grouped(vec![], vec![bare.clone()]), "count(1)"),
        (grouped(vec![], vec![alias.clone()]), "count"),
        (
            relation(R::Project(Box::new(pb::Project {
                input: Some(Box::new(frame())),
                expressions: vec![bare],
            }))),
            "count(1)",
        ),
    ] {
        let q = lower_plan::compile_embedded(
            bind_relation(&sess, rel).unwrap(),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(q.schema.field(0).name(), name);
        assert_eq!(rows(&run_query(q).unwrap()), ["3"]);
    }
    let rel = grouped(vec![int(2), expression("id")], vec![alias.clone()]);
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(
        q.schema.fields().iter().map(|f| (f.name().as_str(), f.data_type())).collect::<Vec<_>>(),
        [("2", &A::Int32), ("id", &A::Int64), ("count", &A::Int64)]
    );
    let mut result = rows(&run_query(q).unwrap());
    result.sort();
    assert_eq!(result, ["2\t0\t1", "2\t1\t1", "2\t2\t1"]);
    for (n, expected) in [
        (2, plain_analysis("GROUP_BY_POS_AGGREGATE", ["2".into(), "count(1) AS count".into()])),
        (0, plain_analysis("GROUP_BY_POS_OUT_OF_RANGE", ["0".into(), "2".into()])),
    ] {
        let err = bind_relation(&sess, grouped(vec![int(n)], vec![alias.clone()])).err().unwrap();
        assert_same_error(err, expected);
    }
    let filter = relation(R::Filter(Box::new(pb::Filter {
        input: Some(Box::new(frame())),
        condition: Some(call(">", vec![call("max", vec![frame_column("id", 10)]), int(1)])),
    })));
    let err = bind_relation(&sess, filter).err().unwrap();
    assert_same_error(
        err,
        analysis("INVALID_WHERE_CONDITION", [r#""(max(id) > 1)""#.into(), "max(id)".into()]),
    );
}

#[test]
fn local_import_preserves_scalar_widths_dates_and_timestamp_kind() {
    use arrow_array::{
        Date32Array, Int8Array, Int16Array, TimestampMicrosecondArray, cast::AsArray, types::*,
    };
    use arrow_schema::{DataType as A, TimeUnit};
    let server = test_server();
    let sess = server.session("local").unwrap();
    let local = |ts| {
        let b = RecordBatch::try_from_iter([
            ("b", Arc::new(Int8Array::from(vec![-7, 2])) as ArrayRef),
            ("s", Arc::new(Int16Array::from(vec![2, 4321]))),
            ("d", Arc::new(Date32Array::from(vec![15289, 19000]))),
            ("ts", Arc::new(ts)),
            ("n", Arc::new(Int64Array::from(vec![None, None]))),
        ])
        .unwrap();
        relation(R::LocalRelation(pb::LocalRelation {
            data: Some(ipc(&b.schema(), &[b]).unwrap()),
            schema: None,
        }))
    };
    let ts = TimestampMicrosecondArray::from(vec![123456, 456789]);
    let ntz = bind_relation(&sess, local(ts.clone())).err().unwrap();
    assert!(ntz.message().contains("[U-local]"), "{ntz}");
    let rel =
        aggregate(local(ts.with_timezone("UTC")), &[], &["min(b)", "max(s)", "min(d)", "max(ts)", "sum(n)"]);
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    for (i, t) in
        [A::Int8, A::Int16, A::Date32, A::Timestamp(TimeUnit::Microsecond, Some("UTC".into())), A::Int64]
            .iter()
            .enumerate()
    {
        assert_eq!(q.schema.field(i).data_type(), t);
    }
    let batches = run_query(q).unwrap();
    let b = &batches[0];
    assert_eq!(b.column(0).as_primitive::<Int8Type>().value(0), -7);
    assert_eq!(b.column(1).as_primitive::<Int16Type>().value(0), 4321);
    assert_eq!(b.column(2).as_primitive::<Date32Type>().value(0), 15289);
    assert_eq!(b.column(3).as_primitive::<TimestampMicrosecondType>().value(0), 456789);
    assert!(b.column(4).is_null(0));
}

fn threaded(rel: pb::Relation, threads: usize) -> Vec<RecordBatch> {
    let options = goose_dataframe::DatabaseOptions::new().with_num_threads(threads);
    let server = crate::tests::test_server_with_options(options);
    let sess = server.session("extended").unwrap();
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, rel).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    super::tests::run_query_on(&server, q).unwrap()
}

#[test]
fn tuple_distinct_keeps_constants_empty_inputs_and_null_groups() {
    check("SELECT id, count(DISTINCT id, id + 1) FROM range(0) GROUP BY id", &[]);
    check("SELECT count(*) FROM (SELECT id, count(DISTINCT id, id + 1) FROM range(0) GROUP BY id)", &["0"]);
    for threads in [1, 4] {
        for (sql, expected) in [
            ("SELECT count(DISTINCT 3,2)", "1"),
            ("SELECT count(DISTINCT 2),count(DISTINCT 2,3)", "1\t1"),
            ("SELECT count(DISTINCT 2),count(DISTINCT 3,2)", "1\t1"),
            ("SELECT count(DISTINCT 3,2) FROM range(0)", "0"),
            ("SELECT count(DISTINCT 3,2) FROM range(3) WHERE false", "0"),
            ("SELECT count(DISTINCT 3,2) FROM range(3) WHERE id%3=5", "0"),
            ("SELECT count(DISTINCT NULL,2)", "0"),
            ("SELECT count(DISTINCT a,b) FROM VALUES (1,2),(2,1),(1,2),(NULL,1) t(a,b)", "2"),
            ("SELECT count(DISTINCT b,a) FROM VALUES (1,2),(2,1),(1,2),(NULL,1) t(a,b)", "2"),
            ("SELECT count(DISTINCT a,a) FROM VALUES (1),(2),(1),(NULL) t(a)", "2"),
            (
                "SELECT count(DISTINCT a,b),min(c),max(c) FILTER (WHERE p)
                 FROM VALUES (1,2,4,true),(1,2,1,false),(2,3,7,true),(NULL,3,9,false) t(a,b,c,p)",
                "2\t1\t7",
            ),
            ("SELECT count(DISTINCT a,b,c) FROM VALUES (1,2,3),(1,2,NULL),(1,2,4) t(a,b,c)", "2"),
            (
                "SELECT count(DISTINCT a,b),count(DISTINCT a+1),min(a),max(b)
              FROM VALUES (1,2),(1,2),(2,NULL),(NULL,4) t(a,b)",
                "1\t2\t1\t4",
            ),
            (
                "SELECT count(DISTINCT a,b) FILTER (WHERE p),count(DISTINCT a,b) FILTER (WHERE NOT p),
                     count(DISTINCT a) FILTER (WHERE p)
              FROM VALUES (1,1,false),(1,1,true),(1,2,true),(2,2,NULL),(3,NULL,true) t(a,b,p)",
                "2\t1\t2",
            ),
        ] {
            let b = threaded(sql_relation(sql), threads);
            assert_eq!(rows(&b), [expected], "{sql} with {threads} threads");
            assert!(!b[0].schema().field(0).is_nullable());
        }
        let sql = "SELECT g,count(DISTINCT a,b),count(DISTINCT a) FROM VALUES
                   (0,NULL,NULL),(0,NULL,NULL),(1,2,NULL),(1,NULL,2),(2,1,3),(2,1,3),(2,2,4)
                   t(g,a,b) GROUP BY g ORDER BY g";
        assert_eq!(rows(&threaded(sql_relation(sql), threads)), ["0\t0\t0", "1\t0\t1", "2\t2\t2"]);
        let empty =
            relation(R::LocalRelation(pb::LocalRelation { data: None, schema: Some("a int,b int".into()) }));
        assert_eq!(rows(&threaded(aggregate(empty, &[], &["count(DISTINCT a,b)"]), threads)), ["0"]);
    }
}

#[test]
fn distinct_aggregate_signatures_and_connect_calls() {
    check(
        "SELECT count(DISTINCT x),sum(DISTINCT x),avg(DISTINCT x),min(DISTINCT x),max(DISTINCT x),
            sum(x) FROM VALUES (1),(1),(2),(NULL) t(x)",
        &["2\t3\t1.5\t1\t2\t4"],
    );
    check(
        "SELECT count(DISTINCT x) FILTER (WHERE p),sum(DISTINCT x) FILTER (WHERE p),
            avg(DISTINCT x) FILTER (WHERE p) FROM VALUES (1,true),(1,true),(2,false),(3,NULL) t(x,p)",
        &["1\t1\t1.0"],
    );
    let b = run("SELECT min(DISTINCT id),max(DISTINCT id),min(id) FROM range(3)", &[]).unwrap();
    assert_eq!(b[0].schema().field(0).name(), "min(DISTINCT id)");
    assert_eq!(b[0].schema().field(1).name(), "max(DISTINCT id)");
    let mut count = call("count", vec![frame_column("id", 10), expression("2")]);
    let Some(pb::expression::ExprType::UnresolvedFunction(f)) = &mut count.expr_type else { panic!() };
    f.is_distinct = true;
    let rel = relation(R::Aggregate(Box::new(pb::Aggregate {
        input: Some(Box::new(frame())),
        group_type: pb::aggregate::GroupType::Groupby as i32,
        aggregate_expressions: vec![count],
        ..Default::default()
    })));
    let b = threaded(rel, 1);
    assert_eq!(b[0].schema().field(0).name(), "count(DISTINCT id, 2)");
    assert_eq!(rows(&b), ["3"]);
}

#[test]
fn aggregate_filter_guards_every_operand_and_preserves_the_group() {
    for (expr, label, value) in [
        ("CAST(s AS INT)", "sum(CAST(s AS INT)) FILTER (WHERE valid)", "1"),
        ("1e0+CAST(s AS DOUBLE)", "sum((1.0 + CAST(s AS DOUBLE))) FILTER (WHERE valid)", "2.0"),
    ] {
        let sql = format!(
            "SELECT sum({expr}) FILTER (WHERE valid) FROM VALUES (true,'1'),(false,'bad') t(valid,s)"
        );
        let b = run(&sql, &[]).unwrap();
        assert_eq!(b[0].schema().field(0).name(), label);
        assert!(b[0].schema().field(0).is_nullable());
        assert_eq!(rows(&b), [value]);
    }
    check(
        "SELECT sum(CAST(s AS INT)) FILTER (WHERE valid) FROM VALUES (true,'1'),(false,'bad'),(NULL,'bad') t(valid,s)",
        &["1"],
    );
    check("SELECT sum(1/d) FILTER (WHERE valid) FROM VALUES (true,2e0),(NULL,0e0) t(valid,d)", &["0.5"]);
    check("SELECT sum(1/d) FILTER (WHERE valid) FROM VALUES (true,2e0),(false,0e0) t(valid,d)", &["0.5"]);
    check(
        "SELECT k,count(*) FILTER (WHERE p),count(x) FILTER (WHERE p),sum(x) FILTER (WHERE p),
           min(x) FILTER (WHERE p),max(x) FILTER (WHERE p),avg(x) FILTER (WHERE p),sum(x) FILTER (WHERE q)
           FROM VALUES (0,false,true,1),(0,NULL,true,2),(1,true,false,NULL),(1,true,false,3)
           t(k,p,q,x) GROUP BY k ORDER BY k",
        &["0\t0\t0\tNULL\tNULL\tNULL\tNULL\t3", "1\t2\t1\t3\t3\t3\t3.0\tNULL"],
    );
    check("SELECT sum(1 DIV id) FILTER (WHERE id<>0) FROM range(3)", &["1"]);
    check(
        "SELECT max(IF(p,CAST(s AS INT),0)) FILTER (WHERE q) FROM VALUES
           (true,false,'bad'),(true,NULL,'bad'),(false,true,'bad'),(true,true,'3') t(p,q,s)",
        &["3"],
    );
    check("SELECT max(1 DIV id) FILTER (WHERE id>0) FROM range(3)", &["1"]);
    check(
        "SELECT count(*) FILTER (WHERE CAST(NULL AS BOOLEAN)),max(1 DIV 0) FILTER (WHERE false)",
        &["0\tNULL"],
    );
    check("SELECT count(*) FILTER (WHERE 1 DIV id>0),sum(id) FROM range(3) WHERE false", &["0\tNULL"]);
    check("SELECT count(*) FROM (SELECT max(id) FILTER (WHERE 1 DIV id>0) FROM range(2))", &["1"]);
    check(
        "SELECT k FROM (SELECT k,sum(v) FILTER (WHERE 1/z > 0)
         FROM VALUES (1,2,0),(1,3,0),(2,4,0) t(k,v,z) GROUP BY k) ORDER BY k",
        &["1", "2"],
    );
    check("SELECT count(*) FILTER (WHERE CAST(s AS INT)>0) FROM VALUES ('1'),('0') t(s)", &["1"]);
    for (sql, reason) in [
        ("SELECT count(*) FILTER (WHERE 1 DIV id>0) FROM range(3)", "DIVIDE_BY_ZERO"),
        ("SELECT count(1) FILTER (WHERE 1 DIV id>0) FROM range(2)", "DIVIDE_BY_ZERO"),
        ("SELECT max(CAST(s AS INT)) FILTER (WHERE p) FROM VALUES (true,'bad') t(p,s)", "CAST_INVALID_INPUT"),
        ("SELECT sum(1/d) FILTER (WHERE p) FROM VALUES (true,0e0) t(p,d)", "DIVIDE_BY_ZERO"),
        ("SELECT sum(id) FILTER (WHERE NULL) FROM range(2)", "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN"),
        ("SELECT min(id) FILTER (WHERE id) FROM range(2)", "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN"),
        (
            "SELECT sum(id) FILTER (WHERE rand(3)>0.2) FROM range(2)",
            "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC",
        ),
        ("SELECT sum(id) FILTER (WHERE max(id)>0) FROM range(2)", "U-agg-filter"),
        ("SELECT sum(id) FILTER (WHERE row_number() OVER (ORDER BY id)>0) FROM range(2)", "U-agg-filter"),
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(e.message().contains(&format!("[{reason}]")), "{sql}: {e}");
    }
}

#[test]
fn float_keys_have_canonical_bits_but_extrema_keep_the_raw_value() {
    use arrow_array::{Float32Array, Float64Array};
    use arrow_schema::DataType as A;
    for threads in [1, 4] {
        for (ty, spark) in [(A::Float32, "FLOAT"), (A::Float64, "DOUBLE")] {
            let local = || {
                let values = vec![
                    Some(-0.),
                    Some(0.),
                    Some(-f64::NAN),
                    Some(f64::NAN),
                    Some(f64::INFINITY),
                    Some(f64::NEG_INFINITY),
                    None,
                ];
                let data: ArrayRef = if ty == A::Float32 {
                    Arc::new(Float32Array::from_iter(values.into_iter().map(|v| v.map(|v| v as f32))))
                } else {
                    Arc::new(Float64Array::from(values))
                };
                let b = RecordBatch::try_from_iter([("x", data)]).unwrap();
                relation(R::LocalRelation(pb::LocalRelation {
                    data: Some(ipc(&b.schema(), &[b]).unwrap()),
                    schema: None,
                }))
            };
            for sorted in [false, true] {
                let input = if sorted { ascending(local(), expression("x")) } else { local() };
                let grouped = aggregate(input, &["x"], &["count(*)"]);
                let sess = test_server().session("canonical").unwrap();
                let q = lower_plan::compile_embedded(
                    bind_relation(&sess, grouped.clone()).unwrap(),
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .unwrap();
                assert!(q.envelope.nodes.iter().any(|n| matches!(n, goose_plan::PlanNode::Aggregate { .. })));
                assert_eq!(
                    q.envelope.nodes.iter().any(|n| matches!(n, goose_plan::PlanNode::Sort { .. })),
                    sorted
                );
                let b = threaded(grouped, threads);
                assert_eq!(b[0].schema().field(0).data_type(), &ty);
                let mut groups = rows(&b);
                groups.sort();
                assert_eq!(groups, ["-inf\t1", "0.0\t2", "NULL\t1", "NaN\t2", "inf\t1"]);
            }
            let b = threaded(aggregate(local(), &[], &["count(DISTINCT x)", "count(DISTINCT x,1)"]), threads);
            assert_eq!(rows(&b), ["4\t4"]);
            let sql = format!("SELECT x,min(x),max(x) FROM VALUES (CAST(-0e0 AS {spark})) t(x) GROUP BY x");
            let b = threaded(sql_relation(&sql), threads);
            assert_eq!(rows(&b), ["0.0\t-0.0\t-0.0"]);
            let sql = format!(
                "SELECT DISTINCT CAST(x AS {spark}) AS k FROM VALUES (-0e0),(0e0),(NULL) t(x) ORDER BY k"
            );
            assert_eq!(rows(&threaded(sql_relation(&sql), threads)), ["NULL", "0.0"]);
        }
    }
    check("SELECT min(x), max(x) FROM VALUES (-1e0),(2e0) t(x)", &["-1.0\t2.0"]);
    check(
        "SELECT min(x), max(x) FROM (SELECT DISTINCT x FROM VALUES (-0e0),(0e0),(2e0) t(x))",
        &["0.0\t2.0"],
    );
    check("SELECT min(CAST(id AS FLOAT)),max(CAST(id AS DOUBLE)) FROM range(4)", &["0.0\t3.0"]);
    check("SELECT min(CAST(x AS DOUBLE)) FROM VALUES (0.0),(1.0) t(x)", &["0.0"]);
    check(
        "SELECT min(x),sum(x),avg(x) FROM VALUES (CAST(0 AS DOUBLE)),(CAST(2 AS DOUBLE)),
             (CAST(4 AS DOUBLE)),(NULL) t(x)",
        &["0.0\t6.0\t2.0"],
    );
}

#[test]
fn extended_diff_schemas_and_values() {
    use arrow_schema::DataType as A;
    for n in [5, 6] {
        let sql = format!("SELECT (id+1)/2,count(*) FROM range({n}) GROUP BY (id+1)/2");
        let b = run(&sql, &[]).unwrap();
        assert_eq!(b[0].schema().field(0).name(), "((id + 1) / 2)");
        assert_eq!(b[0].schema().field(0).data_type(), &A::Float64);
        assert!(b[0].schema().field(0).is_nullable());
        let mut actual = rows(&b);
        if n == 5 {
            actual.sort();
        }
        assert_eq!(actual, &["0.5\t1", "1.0\t1", "1.5\t1", "2.0\t1", "2.5\t1", "3.0\t1"][..n]);
    }
    for op in ["sum", "avg", "mean"] {
        let b = run(&format!("SELECT {op}('2')"), &[]).unwrap();
        let schema = b[0].schema();
        assert_eq!(schema.field(0).name(), &format!("{op}(2)"));
        assert_eq!(schema.field(0).data_type(), &A::Float64);
        assert!(schema.field(0).is_nullable());
        assert_eq!(rows(&b), ["2.0"]);
    }
    check("SELECT sum('1d'),mean('2.5F'),avg('Infinity')", &["1.0\t2.5\tinf"]);
    for (value, reason) in [("bad", "CAST_INVALID_INPUT"), ("0x1p2", "U-hex-float")] {
        let e = run(&format!("SELECT sum('{value}')"), &[]).unwrap_err();
        assert!(e.message().contains(reason), "{e}");
    }
}

#[test]
fn two_row_double_reductions_include_special_values() {
    for threads in [1, 4] {
        for (input, expected) in [
            ("VALUES (1e308),(1e308) t(x)", "inf\tinf"),
            ("(SELECT CAST('Infinity' AS DOUBLE) x FROM range(2))", "inf\tinf"),
            ("(SELECT CAST('NaN' AS DOUBLE) x FROM range(2))", "NaN\tNaN"),
            ("VALUES (-0e0),(-0e0) t(x)", "0.0\t0.0"),
        ] {
            let sql = format!("SELECT sum(x),avg(x) FROM {input}");
            assert_eq!(rows(&threaded(sql_relation(&sql), threads)), [expected], "{sql}, {threads} threads");
        }
    }
}

#[test]
fn bounded_reductions_and_decimals() {
    use crate::ir::DataType as T;
    use arrow_schema::DataType as A;
    assert!(!types::is_fractional(&T::Decimal(10, 2)));
    let sess = test_server().session("float").unwrap();
    let sql = "SELECT sum(CAST(x AS FLOAT)) FROM VALUES (16777216),(1) t(x)";
    let q = lower_plan::compile_embedded(
        bind_relation(&sess, sql_relation(sql)).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(rows(&run_query(q).unwrap()), ["16777217.0"]);
    check("SELECT sum(x),avg(x) FROM VALUES (1.5e0),(3e0) t(x)", &["4.5\t2.25"]);
    check("SELECT sum(CAST(id AS DOUBLE)),avg(CAST(id AS FLOAT)) FROM range(5)", &["10.0\t2.0"]);
    check(
        "SELECT sum(CAST(1 AS DOUBLE)),avg(x) FROM (SELECT CAST(2 AS DOUBLE) x FROM range(5))",
        &["5.0\t2.0"],
    );
    check("SELECT sum(DISTINCT x), avg(DISTINCT x) FROM VALUES (2e0),(2e0) t(x)", &["2.0\t2.0"]);
    check("SELECT avg(CAST(id AS DOUBLE)),sum(CAST(id AS DOUBLE)) FROM range(0)", &["NULL\tNULL"]);
    let b = run(
        "SELECT min(x),max(x),sum(x),count(DISTINCT x),sum(DISTINCT x) FROM
                 VALUES (12.50),(12.50),(-1.5),(NULL) t(x)",
        &[],
    )
    .unwrap();
    assert_eq!(rows(&b), ["-1.50\t12.50\t23.50\t2\t11.00"]);
    assert_eq!(b[0].schema().field(0).data_type(), &A::Decimal128(4, 2));
    for i in [2, 4] {
        assert_eq!(b[0].schema().field(i).data_type(), &A::Decimal128(14, 2));
        assert!(b[0].schema().field(i).is_nullable());
    }
    check(
        "SELECT x,sum(x) FILTER (WHERE x>1.0) FROM VALUES (2.5),(2.5),(0.0),(NULL) t(x) GROUP BY x ORDER BY x",
        &["NULL\tNULL", "0.0\tNULL", "2.5\t5.0"],
    );
    check("SELECT DISTINCT x FROM VALUES (1.25),(1.25),(NULL) t(x) ORDER BY x", &["NULL", "1.25"]);
    check("SELECT sum(CAST(id AS DECIMAL(38,2))) FROM range(3)", &["3.00"]);
    check("SELECT sum(CAST(1 AS DECIMAL(38,0))) FROM range(0)", &["NULL"]);
    check("SELECT sum(CAST(9223372036854775807L AS DECIMAL(38,0)))", &["9223372036854775807"]);
}

#[test]
fn non_aggregate_filter_is_refused_and_filtered_aggregates_guard_inputs() {
    // FILTER on non-aggregate window functions or containing aggregates/windows is still rejected.
    for sql in [
        "SELECT lag(id) FILTER (WHERE id > 0) OVER (ORDER BY id) FROM range(3)",
        "SELECT sum(id) FILTER (WHERE count(*) > 0) FROM range(2)",
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert_eq!(e.code(), tonic::Code::Unimplemented, "{sql}: {e}");
        assert!(e.message().contains("[U-agg-filter]"), "{sql}: {e}");
        assert_eq!(e.metadata().get("goose-phase").unwrap(), "plan", "{sql}");
    }
    // Filtered AVG, Decimal SUM, and nested fallible FILTER updates evaluate FILTER first.
    check("SELECT AVG(CAST(s AS INT)) FILTER (WHERE p) FROM VALUES (false,'bad'),(true,'1') t(p,s)", &["1.0"]);
    check("SELECT AVG(CAST(s AS DOUBLE)) FILTER (WHERE p) FROM VALUES (false,'bad'),(true,'1') t(p,s)", &["1.0"]);
    check("SELECT SUM(CAST(s AS DECIMAL(5,0))) FILTER (WHERE p) FROM VALUES (false,100000),(true,1) t(p,s)", &["1"]);
    check("SELECT sum(1/CAST(s AS DOUBLE)) FILTER (WHERE p) FROM VALUES (true,'2'),(false,'bad') t(p,s)", &["0.5"]);
    check("SELECT SUM(CAST(s AS INT)) FILTER (WHERE p), MAX(CAST(s AS INT)) FILTER (WHERE q) FROM VALUES (false,false,'bad',0),(true,true,'1',1) t(p,q,s,i)", &["1\t1"]);
    check("SELECT max(x) FILTER (WHERE id>0) FROM (SELECT id,1 DIV id AS x FROM range(3))", &["1"]);
    check("SELECT count(1 DIV id) FILTER (WHERE id>0) FROM range(3)", &["2"]);
    check("SELECT count(x) FILTER (WHERE id>0) FROM (SELECT id,1 DIV id AS x FROM range(3))", &["2"]);
}

#[test]
fn fallible_tuple_distinct_aggregates_are_refused() {
    for sql in [
        "SELECT count(DISTINCT id,1 DIV id) FROM range(3)",
        "SELECT count(DISTINCT x,id) FROM (SELECT id,1 DIV id AS x FROM range(3))",
        "SELECT count(DISTINCT id,2) FILTER (WHERE 1 DIV id>0) FROM range(3)",
        "SELECT count(DISTINCT a,b), count(DISTINCT a,c) FROM VALUES(1,2,3) t(a,b,c)",
        "SELECT count(DISTINCT a,b), count(DISTINCT c) FROM VALUES(1,2,3) t(a,b,c)",
        "SELECT count(DISTINCT id,2),count(*) FROM range(3)",
        "SELECT count(DISTINCT id,2),sum(DISTINCT id) FROM range(3)",
        "SELECT count(DISTINCT *) FROM range(3)",
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(
            e.message().contains("[U-aggregate-call]") || e.message().contains("[U-distinct-call]"),
            "{sql}: {e}"
        );
    }
}

#[test]
fn widened_decimal_sum_lowers_to_spark_udaf() {
    // Admission / compilation only. Never execute this 200B-row range.
    let sess = test_server().session("decimal").unwrap();
    for sql in [
        "SELECT SUM(CAST(CAST(id % 100000000 AS DECIMAL(8,0)) AS DECIMAL(38,0))) FROM range(200000000000)",
        "SELECT SUM(CAST(x AS DECIMAL(38,0))) FROM
         (SELECT CAST(id % 100000000 AS DECIMAL(8,0)) x FROM range(200000000000))",
    ] {
        // Non-distinct SUM lowers directly to the checked spark.sum@1 UDAF.
        let read = bind_relation(&sess, sql_relation(sql)).unwrap();
        let compiled = lower_plan::compile_embedded(read, &std::sync::atomic::AtomicBool::new(false))
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(compiled.envelope.nodes.iter().any(|n| matches!(
            n,
            goose_plan::PlanNode::Aggregate { aggr_exprs, .. }
                if aggr_exprs.iter().any(|a| matches!(
                    a,
                    goose_plan::PlanAggExpr::External { func, .. }
                        if func.namespace == "spark" && func.name == "sum"
                ))
        )));
    }
    // DISTINCT decimal SUM now lowers directly to PlanAggExpr::External { distinct: true }.
    let read_distinct = bind_relation(
        &sess,
        sql_relation("SELECT SUM(DISTINCT CAST(id % 100000000 AS DECIMAL(8,0))) FROM range(200000000000)"),
    )
    .unwrap();
    let compiled_distinct =
        lower_plan::compile_embedded(read_distinct, &std::sync::atomic::AtomicBool::new(false))
            .unwrap();
    assert!(compiled_distinct.envelope.nodes.iter().any(|n| matches!(
        n,
        goose_plan::PlanNode::Aggregate { aggr_exprs, .. }
            if aggr_exprs.iter().any(|a| matches!(
                a,
                goose_plan::PlanAggExpr::External { func, distinct: true, .. }
                    if func.namespace == "spark" && func.name == "sum"
            ))
    )));
}

#[test]
fn numeric_proofs_never_assume_filter_selectivity_or_final_only_overflow_checks() {
    // DISTINCT aggregates now run through native spark.sum@1 / spark.avg@1 with distinct: true.
    check("SELECT avg(DISTINCT x) FROM VALUES(9007199254740992L),(9007199254740993L) t(x)", &["9007199254740992.0"]);
    check("SELECT avg(DISTINCT 1.2)", &["1.20000"]);
    // Float MIN/MAX with mixed signed zeros is admitted and matches first-seen semantics.
    check("SELECT max(CAST(x AS FLOAT)) FROM VALUES (-0e0),(0e0) t(x)", &["-0.0"]);
    check("SELECT min(x) FILTER (WHERE x<>0e0) FROM VALUES (-0e0),(0e0) t(x)", &["NULL"]);
    // Non-distinct SUM/AVG now run through native spark.sum@1 / spark.avg@1 with exact
    // intermediate overflow detection and Spark decimal/float semantics.
    for sql in [
        "SELECT sum(CASE id WHEN 0 THEN 9223372036854775807 WHEN 1 THEN 1 ELSE -1 END) FROM range(0,3,1,1)",
        "SELECT sum(CASE id WHEN 0 THEN 9223372036854775807 ELSE 1 END) FROM range(0,2,1,1)",
        "SELECT sum(50000000000000000000000000000000000000) FROM range(2)",
        "SELECT sum(99999999999999999999999999999999999999) FROM range(10)",
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(e.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{sql}: {e}");
    }
    check("SELECT sum(9223372036854775807L) FILTER (WHERE id=0) FROM range(2)", &["9223372036854775807"]);
    check("SELECT avg(x) FROM VALUES (CAST(0 AS DOUBLE)),(2e0),(CAST(4 AS DOUBLE)) t(x)", &["2.0"]);
    check("SELECT avg(1e0) FILTER (WHERE id=1) FROM range(3)", &["1.0"]);
    check("SELECT sum(1/d) FILTER (WHERE p) FROM VALUES (true,2e0),(false,0e0),(false,0e0) t(p,d)", &["0.5"]);
    // 4e15 + (4e15+1) + (4e15+2) = 1.2e16+3 rounds to 1.2e16+4 in f64 (ULP=2); /3 rounds to .5 (ULP=0.5).
    check("SELECT avg(CAST(id AS DOUBLE)) FROM range(4000000000000000,4000000000000003)", &["4000000000000001.5"]);
    check(
        "SELECT sum(49999999999999999999999999999999999999) FROM range(2)",
        &["99999999999999999999999999999999999998"],
    );
    check("SELECT sum(CAST(4611686018427387904L AS DECIMAL(38,0))) FROM range(2)", &["9223372036854775808"]);
    check("SELECT avg(CAST(1 AS DECIMAL(33,25)))", &["1.00000000000000000000000000000"]);
}

#[test]
fn aggregate_local_bounds_include_every_float_and_decimal_batch() {
    use arrow_array::{Decimal128Array, Float64Array};
    let batch = |x: f64, d: i128| {
        RecordBatch::try_from_iter([
            ("x", Arc::new(Float64Array::from(vec![x])) as ArrayRef),
            ("d", Arc::new(Decimal128Array::from(vec![d]).with_precision_and_scale(38, 2).unwrap())),
        ])
        .unwrap()
    };
    let local = |second| {
        let first = batch(-2.5, 150);
        relation(R::LocalRelation(pb::LocalRelation {
            data: Some(ipc(&first.schema(), &[first, second]).unwrap()),
            schema: None,
        }))
    };
    let rel = aggregate(local(batch(1.25, -175)), &[], &["min(x)", "max(x)", "sum(d)", "count(DISTINCT d)"]);
    assert_eq!(rows(&threaded(rel, 4)), ["-2.5\t1.25\t-0.25\t2"]);
    let sess = test_server().session("bounds").unwrap();
    // Float MIN/MAX is now admitted even when batches contain -0.0.
    let rel_min = aggregate(local(batch(-0.0, 5 * 10i128.pow(37))), &[], &["min(x)"]);
    assert_eq!(rows(&threaded(rel_min, 4)), ["-2.5"]);

    // Decimal SUM now runs through spark.sum@1: exact value when within Decimal(38,2),
    // and [ARITHMETIC_OVERFLOW] when the second batch pushes the sum past 10^38 - 1.
    let rel_ok = aggregate(local(batch(-0.0, 5 * 10i128.pow(37))), &[], &["sum(d)"]);
    assert_eq!(rows(&threaded(rel_ok, 4)), ["500000000000000000000000000000000001.50"]);
    let rel_ov = aggregate(local(batch(0.0, 10i128.pow(38) - 1)), &[], &["sum(d)"]);
    let q_ov = lower_plan::compile_embedded(
        bind_relation(&sess, rel_ov).unwrap(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    let e_ov = run_query(q_ov).unwrap_err();
    assert!(e_ov.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{e_ov}");
}

#[test]
fn filtered_aggregates_and_nullable_count_execute_with_exact_filter_semantics() {
    // Filtered AVG, Decimal SUM, competing FILTER updates, and nullable COUNT all execute cleanly.
    check(
        "SELECT SUM(CAST(s AS INT)) FILTER (WHERE p), MAX(CAST(s AS INT)) FILTER (WHERE q) \
         FROM VALUES (false,false,'bad'),(true,true,'1') t(p,q,s)",
        &["1\t1"],
    );
    check(
        "SELECT AVG(CAST(s AS INT)) FILTER (WHERE p), SUM(CAST(d AS DECIMAL(5,0))) FILTER (WHERE p) \
         FROM VALUES (false,'bad',100000),(true,'2',2),(true,'4',4) t(p,s,d)",
        &["3.0\t6"],
    );
    check(
        "SELECT SUM(1/CAST(s AS DOUBLE)) FILTER (WHERE valid) \
         FROM VALUES (true,'1'),(false,'bad') t(valid,s)",
        &["1.0"],
    );
    check(
        "SELECT COUNT(CAST(s AS INT)) FILTER (WHERE p) \
         FROM VALUES (false,'bad'),(true,'1'),(true,NULL) t(p,s)",
        &["1"],
    );
    // Nullable fallible COUNT evaluates its input (matching Spark Count.scala:90-100).
    let err = run("SELECT COUNT(10 DIV id) FROM range(2)", &[]).unwrap_err();
    assert!(err.message().starts_with("[DIVIDE_BY_ZERO]"), "{err}");
    check("SELECT COUNT(10 DIV id) FROM range(1, 4)", &["3"]);
    // Non-nullable non-DISTINCT fallible COUNT still fails closed (Spark elides non-nullable COUNT args).
    let err = run("SELECT COUNT(id + 9223372036854775807) FROM range(2)", &[]).unwrap_err();
    assert!(err.message().contains("[U-aggregate-call]"), "{err}");
    // P2-2: Non-nullable COUNT(DISTINCT ...) is NOT elided by Spark (`expressions.scala:918-920`
    // `isDistinct = false`), and COUNT(DISTINCT ...) FILTER preserves guarded evaluation.
    check("SELECT COUNT(DISTINCT id + 9223372036854775807) FROM range(1)", &["1"]);
    let err = run("SELECT COUNT(DISTINCT id + 9223372036854775807) FROM range(2)", &[]).unwrap_err();
    assert!(err.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{err}");
    check("SELECT COUNT(DISTINCT 1 DIV id) FILTER (WHERE id > 0) FROM range(3)", &["2"]);
    // P1-3: Spark NullPropagation (`expressions.scala:916-920`) folds `COUNT(NULL)` (with or
    // without FILTER / DISTINCT) to `0L` without evaluating its FILTER predicate.
    for sql in [
        "SELECT COUNT(NULL) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT(CAST(NULL AS INT)) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT(TRY_CAST('bad' AS BOOLEAN)) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT((id > 0) = TRY_CAST('bad' AS BOOLEAN)) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT(DISTINCT NULL) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
    ] {
        check(sql, &["0"]);
    }
    // Un-foldable nullable constant / IF / CASE / empty-subquery COUNT under a fallible
    // FILTER fails closed narrowly instead of raising DIVIDE_BY_ZERO.
    for sql in [
        "SELECT COUNT(TRY_CAST('bad' AS DOUBLE)) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT(IF(id = 0, TRY_CAST('bad' AS DOUBLE), CAST(NULL AS DOUBLE))) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT(CASE WHEN id = 0 THEN TRY_CAST('bad' AS DOUBLE) END) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
        "SELECT COUNT((SELECT id FROM range(0))) FILTER (WHERE 1 DIV id > 0) FROM range(2)",
    ] {
        let err = run(sql, &[]).unwrap_err();
        assert!(err.message().contains("[U-constant-fold]"), "{sql}: {err}");
    }
    // Literal NULL propagation is already folded locally just like Spark.
    check("SELECT SUM(id) FILTER (WHERE (1 DIV id > 0) = CAST(NULL AS BOOLEAN)) FROM range(2)", &["NULL"]);
    check("SELECT SUM(id) FILTER (WHERE (1 DIV id > 0) = TRY_CAST('bad' AS BOOLEAN)) FROM range(2)", &["NULL"]);
}
