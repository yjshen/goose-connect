//! Exercise the full in-process decoder, binder, embedded engine and Arrow result path.
use super::tests::{bind_relation, run, run_query};
use crate::{
    emit, ipc, pb,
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
    let q = emit::emit(bind_relation(&sess, rel).unwrap(), "constant_group".into()).unwrap();
    assert!(q.sql.contains("GROUP BY") && q.sql.contains("FROM range("), "{}", q.sql);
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
    let mut q = emit::emit(bind_relation(&sess, rel).unwrap(), "sum".into()).unwrap();
    assert!(q.sql.contains("CAST(SUM("), "{}", q.sql);
    // Probe the physical slot in GooseDB before Arrow conversion. Spark SQL
    // bitwise operators are outside this slice's front end.
    q.sql = format!(
        "SELECT s & CAST(3 AS BIGINT), added, divided FROM ({}) t(s, added, divided)
         WHERE typeof(s) = typeof(CAST(0 AS BIGINT))",
        q.sql
    );
    let b = run_query(q).unwrap();
    assert!(b[0].columns().iter().all(|c| c.data_type() == &arrow_schema::DataType::Int64));
    assert_eq!(rows(&b), ["2\t7\t3"]);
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
        ("SELECT rand(1),count(*) FROM range(2)", "seed-source"),
        (
            "SELECT 1 DIV (count(*) - 1) FROM (SELECT rand() < 0.5e0 AS k FROM range(2)) t GROUP BY k",
            "random-guard",
        ),
        ("SELECT count(r), 1 DIV (count(*) - 1) FROM (SELECT rand() r FROM range(2))", "random-guard"),
        ("SELECT 1 DIV count(*) FROM range(2) WHERE rand() > 0.5e0", "random-guard"),
        ("SELECT count(1 DIV id) FROM range(3)", "aggregate-call"),
        ("SELECT count(x) FROM (SELECT 1 DIV id x FROM range(3) ORDER BY x)", "aggregate-call"),
        ("SELECT count(x) FROM (SELECT 1 DIV id x FROM range(3)) WHERE x>0", "aggregate-call"),
        ("SELECT count(y) FROM (SELECT x y FROM (SELECT 1 DIV id x FROM range(3)))", "aggregate-call"),
        ("SELECT sum(x) FROM VALUES(9223372036854775807L),(1L),(-1L) t(x)", "aggregate-call"),
        ("SELECT avg(x) FROM VALUES(9007199254740993L),(-9007199254740992L) t(x)", "aggregate-call"),
        ("SELECT avg(0) FROM range(9007199254740993)", "aggregate-call"),
        ("SELECT sum(1.2)", "aggregate-call"),
        ("SELECT avg(2e0)", "aggregate-call"),
        ("SELECT min(2e0)", "aggregate-call"),
        ("SELECT max(CAST(1 AS FLOAT))", "aggregate-call"),
        ("SELECT count(*) FROM range(4) GROUP BY id/2", "aggregate-call"),
        ("SELECT DISTINCT CAST(id AS DOUBLE) FROM range(2)", "aggregate-call"),
        ("SELECT count(*) FROM range(3) GROUP BY GROUPING SETS ((id),())", "sql-clause"),
        ("SELECT count(*) FROM range(3) GROUP BY CUBE(id)", "sql-clause"),
        ("SELECT count(*) FROM range(3) GROUP BY ROLLUP(id)", "sql-clause"),
        ("SELECT count(DISTINCT id) FROM range(2)", "distinct-call"),
        ("SELECT sum(id) FILTER(WHERE id>0) FROM range(3)", "agg-filter"),
        ("SELECT count(t.*) FROM range(2) t", "star"),
        (
            "SELECT count(*) FROM (SELECT k, CAST(s AS INT) c FROM VALUES (0,'bad'),(1,'1') t(k,s)) WHERE k>0",
            "local",
        ),
        ("SELECT id,first(x) FROM VALUES(1,2) t(id,x) GROUP BY id", "first-last"),
        ("SELECT count()", "aggregate-call"),
        ("SELECT count(1,2)", "aggregate-call"),
        ("SELECT 1 DIV id FROM range(4) GROUP BY id LIMIT 2", "peer-limit"),
        ("SELECT 1 DIV x FROM VALUES (1,1),(0,1),(2,2) t(x,y) GROUP BY x,y ORDER BY y LIMIT 1", "peer-limit"),
    ] {
        let e = run(sql, &[]).expect_err(sql);
        assert!(e.message().contains(&format!("[U-{reason}]")), "{sql}: {e}");
    }
    check("SELECT count(r) FROM (SELECT rand(7) r FROM range(3))", &["3"]);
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
    let compile = |rel| emit::emit(bind_relation(&sess, rel)?, "aggregate".into());
    let batch = |v| RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from(v)) as ArrayRef)]).unwrap();
    let a = batch(vec![Some(3), None]);
    let b = batch(vec![Some(-4), Some(1)]);
    let local = relation(R::LocalRelation(pb::LocalRelation {
        data: Some(ipc(&a.schema(), &[a.clone(), b]).unwrap()),
        schema: None,
    }));
    let q = compile(aggregate(local, &[], &["count(*)", "count(x)", "sum(x)", "avg(x)"])).unwrap();
    assert!(q.sql.contains("AVG(CAST(") && q.sql.contains(" AS DOUBLE))"), "{}", q.sql);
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
        let result = emit::emit(bind_relation(&sess, limit).unwrap(), "top_k".into()).and_then(run_query);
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
    let q = emit::emit(bind_relation(&sess, sort).unwrap(), "sort_alias".into()).unwrap();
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
    let q = emit::emit(bind_relation(&sess, filter).unwrap(), "having".into()).unwrap();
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
        let q = emit::emit(bind_relation(&sess, sort).unwrap(), "sort".into()).unwrap();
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
        let q = emit::emit(bind_relation(&sess, rel).unwrap(), "count".into()).unwrap();
        assert_eq!(q.schema.field(0).name(), name);
        assert_eq!(rows(&run_query(q).unwrap()), ["3"]);
    }
    let rel = grouped(vec![int(2), expression("id")], vec![alias.clone()]);
    let q = emit::emit(bind_relation(&sess, rel).unwrap(), "ordinal".into()).unwrap();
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
    let q = emit::emit(bind_relation(&sess, rel).unwrap(), "local".into()).unwrap();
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
