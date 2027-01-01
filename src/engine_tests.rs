//! Executable assumptions about the pinned GooseDB optimizer and evaluator.
use super::*;

fn run(sql: &str) -> Result<Vec<RecordBatch>, Status> {
    let db = Database::open(":memory:", DatabaseOptions::new()).map_err(err)?;
    let session = db.session(SessionOptions::default()).map_err(err)?;
    let stream = session.query(sql, &[]).map_err(err)?.into_arrow_c_stream().map_err(err)?;
    // SAFETY: GooseDB transfers one owned Arrow C stream with its release callback.
    let ffi = unsafe { std::mem::transmute::<goose_io::ArrowArrayStream, FFI_ArrowArrayStream>(stream) };
    RecordBatchStreamReader::try_new(ffi).map_err(err)?.collect::<Result<_, _>>().map_err(err)
}

fn count(sql: &str) -> usize {
    run(sql).unwrap_or_else(|e| panic!("{sql}: {e}")).iter().map(RecordBatch::num_rows).sum()
}

fn fails(sql: &str) {
    let msg = run(sql).expect_err(sql).message().to_string();
    assert!(msg.contains("bad") || msg.contains("zero"), "{sql}: {msg}");
}

#[test]
fn projection_reuse_and_lazy_consumer() {
    assert_eq!(count("SELECT x FROM (SELECT random() x FROM range(1000) r(id)) q WHERE x<>x"), 0);
    let q = "(SELECT id,CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS INT) x FROM range(2) r(id)) q";
    fails(&format!("SELECT CASE WHEN id=0 THEN 0 ELSE x END FROM {q}"));
    // GooseDB 7d3897d8 (#1434/#1583) prunes unused projection columns under COUNT(*), matching Spark.
    assert_eq!(count(&format!("SELECT count(*) FROM {q}")), 1);
}

#[test]
fn project_pushdown_and_materialized_boundary() {
    let q = "SELECT id,CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS INT) x FROM range(3) r(id)";
    assert_eq!(count(&format!("SELECT x FROM ({q}) q WHERE id>0")), 2);
    assert_eq!(count("SELECT * FROM (SELECT id,random() r FROM range(3) r(id)) q WHERE id>0"), 2);
    // GooseDB 7d3897d8 (#1434) narrows single-consumer MATERIALIZED CTEs with outer predicates.
    for body in ["SELECT * FROM e WHERE id>0", "SELECT * FROM (SELECT * FROM e) q WHERE id>0"] {
        assert_eq!(count(&format!("WITH e AS MATERIALIZED ({q}) {body}")), 2);
    }
}

#[test]
fn referenced_cte_materialization_and_empty_join_short_circuit() {
    let q = "WITH e AS MATERIALIZED (SELECT CAST(CASE WHEN id=99999 THEN 'bad' ELSE '1' END AS INT) x FROM range(100000) r(id))";
    for body in ["SELECT x FROM e LIMIT 1", "SELECT x FROM e LIMIT 0", "SELECT 1 FROM e"] {
        fails(&format!("{q} {body}"));
    }
    assert_eq!(count(&format!("{q} SELECT 1")), 1);
    // GooseDB #1356 short-circuits empty joins without materializing the other side.
    assert_eq!(count(&format!("{q} SELECT * FROM range(0) r CROSS JOIN e")), 0);
    assert_eq!(
        count("WITH e AS MATERIALIZED (SELECT CAST('bad' AS INT) x) SELECT x FROM range(0) r CROSS JOIN e"),
        0
    );
}

#[test]
fn lazy_boolean_case_and_coalesce_but_eager_add() {
    for expr in [
        "CASE WHEN id=0 THEN 0 ELSE 10 DIV id END",
        "id<>0 AND 10 DIV id>1",
        "id=0 OR 10 DIV id>1",
        "coalesce(id,10 DIV id)",
    ] {
        assert_eq!(count(&format!("SELECT {expr} FROM range(3) r(id)")), 3);
    }
    assert_eq!(count("SELECT id FROM range(3) r(id) WHERE id<>0 AND 10 DIV id>1"), 2);
    fails("SELECT id FROM range(3) r(id) WHERE 10 DIV id>1 AND id<>0");
    fails("SELECT (CASE WHEN id=0 THEN NULL ELSE id END)+CAST('bad' AS INT) FROM range(1) r(id)");
}

#[test]
fn no_plan_time_failure_and_three_valued_tests() {
    assert_eq!(count("SELECT CAST('bad' AS INT) FROM range(0)"), 0);
    assert!(run("SELECT TRUE IS TRUE").is_err());
    assert_eq!(count("SELECT 1 WHERE CAST(NULL AS BOOLEAN) IS DISTINCT FROM TRUE"), 1);
    assert_eq!(count("SELECT 1 WHERE CAST(NULL AS BOOLEAN) IS NOT DISTINCT FROM TRUE"), 0);
}
