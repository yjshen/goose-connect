//! Spark 4.3.0 verification suite for JSON serialization/parsing/inference
//! (`to_json`, `from_json`, `schema_of_json`), Window-with-Aggregate ORDER BY
//! diagnostics, `ascii()`, and `mask()` input validation.
//!
//! Covers:
//! 1. Embedded unit & semantic edge-case tests across all features.
//! 2. `restore()` payload validation negative tests (valid-first single-field mutation).
//! 3. Two-worker `DistributedCluster` multi-file Parquet scan parity tests.
//! 4. Live side-by-side stock Apache Spark 4.3.0 parity tests (values, schema,
//!    nullability, column names, and structured errors).

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_function::FunctionId;
use goose_types::DataType as GooseDataType;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::{
    FromJsonPayload, JsonInferOptions, JsonScannerOpts, JsonTypeNode, KERNEL_VERSION,
    SPARK_NAMESPACE, SchemaOfJsonPayload, ToJsonPayload, raw_json_copy_probe, spark_udf_registry,
};

struct HttpServerGuard {
    url: String,
    shutdown: async_shutdown::Shutdown,
    handle: Option<tokio::task::JoinHandle<Result<(), String>>>,
}

impl HttpServerGuard {
    async fn start(control: ControlPlane) -> Self {
        let server = HttpControlServer::bind("127.0.0.1:0", control)
            .await
            .expect("bind HttpControlServer");
        let url = format!("http://{}", server.local_addr());
        let (shutdown, guard) = async_shutdown::new();
        let handle = tokio::spawn(async move {
            server.serve(guard.watch()).await.map_err(|e| format!("{e:?}"))
        });
        Self { url, shutdown, handle: Some(handle) }
    }

    async fn stop(mut self) {
        self.shutdown.request_shutdown();
        if let Some(handle) = self.handle.take() {
            handle.await.unwrap().unwrap();
        }
    }
}

impl Drop for HttpServerGuard {
    fn drop(&mut self) {
        self.shutdown.request_shutdown();
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

struct DistributedCluster {
    http: HttpServerGuard,
    _workers: Vec<WorkerNode>,
    worker_addrs: Vec<String>,
    client: RemotePlanClient,
}

impl DistributedCluster {
    async fn start() -> Self {
        let registry = spark_udf_registry();
        let mut cfg = ControlPlaneConfig {
            num_threads: 2,
            mode: "coordinator".into(),
            scale_out_threshold_bytes: 1,
            udf_registry: Arc::clone(&registry),
            ..Default::default()
        };
        cfg.allow_local_paths = true;
        let control = ControlPlane::new(cfg);

        let mut workers = Vec::with_capacity(2);
        let mut worker_addrs = Vec::with_capacity(2);
        for worker_name in ["json_w1", "json_w2"] {
            let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
            wcfg.udf_registry = Arc::clone(&registry);
            let worker = WorkerNode::start_with_storage(
                "127.0.0.1:0",
                wcfg,
                goose_lakehouse::io_storage_provider(),
            )
            .expect("start WorkerNode");
            worker_addrs.push(worker.addr().to_string());
            control
                .register_worker(worker_name.into(), worker.addr(), None, 2)
                .expect("register worker");
            workers.push(worker);
        }
        let http = HttpServerGuard::start(control).await;
        let client = RemotePlanClient::new(&http.url).expect("create remote client");
        Self { http, _workers: workers, worker_addrs, client }
    }

    async fn fetch_job_record(&self, job_id: &str) -> Value {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = http
            .get(format!("{}/api/v1/jobs/{job_id}", self.http.url))
            .header("Accept", "application/json")
            .send()
            .await
            .expect("fetch job record");
        assert!(resp.status().is_success());
        resp.json::<Value>().await.expect("decode job record")
    }

    async fn execute_and_assert_two_workers(
        &self,
        compiled: &CompiledPlan,
        label: &str,
    ) -> Vec<RecordBatch> {
        self.execute_with_physical_plan(compiled, label).await.0
    }

    /// Runs the plan on both workers and also returns the job's physical plan text.
    async fn execute_with_physical_plan(
        &self,
        compiled: &CompiledPlan,
        label: &str,
    ) -> (Vec<RecordBatch>, String) {
        let exec = self
            .client
            .execute_plan_job_mode(&compiled.envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] distributed job failed: {e}"));
        let job_id = exec.job_id.as_deref().expect("job_id present");
        let rec = self.fetch_job_record(job_id).await;
        let stages = rec["profile"]["shuffle"]["stages"]
            .as_array()
            .expect("shuffle stages");
        let mut active_workers: HashSet<String> = HashSet::new();
        for stage in stages {
            if stage["is_root"].as_bool() == Some(true) {
                continue;
            }
            if let Some(attempts) = stage["slowest"].as_array() {
                for att in attempts {
                    if att["success"].as_bool() == Some(true)
                        && att["input_rows"].as_u64().unwrap_or(0) > 0
                        && let Some(w) = att["worker"].as_str()
                    {
                        active_workers.insert(w.to_owned());
                    }
                }
            }
        }
        let expected: HashSet<String> = self.worker_addrs.iter().cloned().collect();
        assert_eq!(
            active_workers, expected,
            "[{label}] expected both workers to scan rows"
        );
        let physical_plan = rec["physical_plan"].as_str().expect("physical plan").to_owned();
        let batches = exec
            .batches
            .into_iter()
            .map(|b| crate::spark_batch(b, &compiled.schema).expect("spark_batch"))
            .collect();
        (batches, physical_plan)
    }

    async fn stop(self) {
        self.http.stop().await;
    }
}

fn compile_sql(sql: &str, settings: &[(&str, &str)]) -> Result<CompiledPlan, tonic::Status> {
    let mut conf = crate::default_conf();
    for (k, v) in settings {
        conf.insert((*k).into(), (*v).into());
    }
    let ir_plan = crate::from_sql::parse_query(sql)?;
    let snap = Snapshot { settings: conf, now: 1_700_000_000_000_000 };
    let requests = sources::collect(&ir_plan, &snap.settings);
    let mut evidence = EvidenceMap::new();
    let cancelled = AtomicBool::new(false);
    for (key, req) in requests {
        let ev = match req.discovery {
            Ok(Discovery::None) => Ok(Evidence::None),
            Ok(Discovery::LocalParquetFooters(raw)) => crate::files::discover(&raw, &cancelled)
                .map(|d| Evidence::LocalParquetFooters(Arc::new(d))),
            Ok(Discovery::Schema(_)) => Err(crate::unsupported("source", "remote")),
            Err(e) => Err(e),
        };
        evidence.insert(key, ev);
    }
    let read = crate::analyze::analyze(ir_plan, &snap, &evidence)?;
    compile_embedded(read, &cancelled)
}

fn run_embedded(
    sql: &str,
    settings: &[(&str, &str)],
) -> Result<(CompiledPlan, Vec<RecordBatch>), String> {
    let compiled = compile_sql(sql, settings).map_err(|s| format!("ANALYZE: {}", s.message()))?;
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let session = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&session, &compiled.envelope)
        .map_err(|e| format!("RUNTIME: {}|{}|{}", e.condition, e.sql_state.as_deref().unwrap_or(""), e.message))?;
    let decoded = raw
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|s| s.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((compiled, decoded))
}

fn first_str(batches: &[RecordBatch], col: usize) -> Option<String> {
    let b = batches.iter().find(|b| b.num_rows() > 0)?;
    let arr = b.column(col);
    if arr.is_null(0) {
        return None;
    }
    if let Some(a) = arr.as_string_opt::<i32>() {
        return Some(a.value(0).to_owned());
    }
    if let Some(a) = arr.as_string_view_opt() {
        return Some(a.value(0).to_owned());
    }
    Some(arrow_cast::display::array_value_to_string(arr, 0).expect("display"))
}

fn first_i32(batches: &[RecordBatch], col: usize) -> Option<i32> {
    let b = batches.iter().find(|b| b.num_rows() > 0)?;
    let arr = b.column(col).as_primitive::<Int32Type>();
    (!arr.is_null(0)).then(|| arr.value(0))
}

fn col_display_values(batches: &[RecordBatch], col: usize) -> Vec<String> {
    let mut out = Vec::new();
    for b in batches {
        let arr = b.column(col);
        for row in 0..b.num_rows() {
            if arr.is_null(row) {
                out.push("NULL".into());
            } else {
                out.push(arrow_cast::display::array_value_to_string(arr, row).expect("display"));
            }
        }
    }
    out
}

fn assert_analysis_error(sql: &str, expected_class: &str) {
    let err = compile_sql(sql, &[]).expect_err(&format!("expected error for `{sql}`"));
    assert!(
        err.message().contains(expected_class),
        "for `{sql}` expected `{expected_class}`, got `{}`",
        err.message()
    );
}

fn unique_temp_dir(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

// ---------------------------------------------------------------------------
// 1. Unit tests for to_json, from_json, schema_of_json, window, ascii, mask
// ---------------------------------------------------------------------------

#[test]
fn json_to_json_formatting_and_options() {
    let cases = [
        ("SELECT to_json(named_struct('a', 1, 'b', 2))", Some(r#"{"a":1,"b":2}"#)),
        (
            "SELECT to_json(named_struct('a', CAST(NULL AS INT), 'b', 1))",
            Some(r#"{"b":1}"#),
        ),
        (
            "SELECT to_json(named_struct('a', CAST(NULL AS INT), 'b', 1), map('ignoreNullFields', 'false'))",
            Some(r#"{"a":null,"b":1}"#),
        ),
        (
            "SELECT to_json(named_struct('a', CAST(NULL AS INT), 'b', 1), map('pretty', 'true'))",
            Some("{\n  \"b\" : 1\n}"),
        ),
        ("SELECT to_json(array(1, NULL, 3))", Some("[1,null,3]")),
        ("SELECT to_json(map('a', CAST(NULL AS INT)))", Some(r#"{"a":null}"#)),
        (
            "SELECT to_json(map(named_struct('a', 1, 'b', 2), named_struct('a', 1, 'b', 2)))",
            Some(r#"{"[1,2]":{"a":1,"b":2}}"#),
        ),
        (
            "SELECT to_json(map(named_struct('a', 'x', 'b', CAST(NULL AS INT)), 1))",
            Some(r#"{"[x,null]":1}"#),
        ),
        (
            "SELECT to_json(map(DATE '1970-01-02', 1))",
            Some(r#"{"1":1}"#),
        ),
        (
            "SELECT to_json(named_struct('d', CAST(0.0000001 AS DECIMAL(8, 7)), 'd2', CAST(1.2 AS DECIMAL(5, 2))))",
            Some(r#"{"d":1E-7,"d2":1.20}"#),
        ),
        (
            "SELECT to_json(named_struct('f', CAST('NaN' AS DOUBLE), 'inf', CAST('Infinity' AS FLOAT), 'ninf', CAST('-Infinity' AS DOUBLE)))",
            Some(r#"{"f":"NaN","inf":"Infinity","ninf":"-Infinity"}"#),
        ),
        (
            "SELECT to_json(named_struct('b', X'00FF'))",
            Some(r#"{"b":"AP8="}"#),
        ),
        (
            "SELECT to_json(named_struct('t', TIMESTAMP '2020-01-01 01:02:03.123456', 'n', TIMESTAMP_NTZ '2020-01-01 01:02:03'))",
            Some(r#"{"t":"2020-01-01T01:02:03.123Z","n":"2020-01-01T01:02:03.000"}"#),
        ),
        ("SELECT to_json(NULL)", None),
        ("SELECT to_json(raise_error('x'))", None),
    ];
    for (sql, expected) in cases {
        let (plan, batches) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(plan.schema.field(0).is_nullable(), "to_json must always be nullable: {sql}");
        assert_eq!(first_str(&batches, 0).as_deref(), expected, "failed on `{sql}`");
    }

    assert_analysis_error("SELECT to_json()", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT to_json(CAST(NULL AS INT))", "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA");
    assert_analysis_error("SELECT to_json(42)", "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA");
    assert_analysis_error(
        "SELECT to_json(named_struct('a', 1), named_struct('mode', 'PERMISSIVE'))",
        "INVALID_OPTIONS.NON_MAP_FUNCTION",
    );
    assert_analysis_error(
        "SELECT to_json(named_struct('a', 1), map('mode', 1))",
        "INVALID_OPTIONS.NON_STRING_TYPE",
    );
    assert_analysis_error(
        "SELECT to_json(named_struct('a', 1), map())",
        "INVALID_OPTIONS.NON_STRING_TYPE",
    );
}

#[test]
fn json_from_json_permissive_and_errors() {
    let (plan_map, _) =
        run_embedded("SELECT from_json('{\"a\":1, \"b\":2}', 'map<string, int>')", &[]).unwrap();
    assert_eq!(plan_map.schema.field(0).name(), "entries");
    assert!(plan_map.schema.field(0).is_nullable());

    let (plan_struct, _) = run_embedded("SELECT from_json('{\"a\":1}', 'a INT NOT NULL')", &[]).unwrap();
    assert_eq!(plan_struct.schema.field(0).name(), "from_json({\"a\":1})");
    assert!(plan_struct.schema.field(0).is_nullable());
    if let ArrowDataType::Struct(fs) = plan_struct.schema.field(0).data_type() {
        assert!(fs[0].is_nullable(), "from_json struct fields must be recursively nullable");
    } else {
        panic!("expected Struct output");
    }

    // Permissive edge cases via to_json(from_json(...)) roundtrip and IS NULL checks.
    for (sql, expected) in [
        ("SELECT from_json(NULL, 'a INT') IS NULL", Some("true")),
        ("SELECT from_json('', 'a INT') IS NULL", Some("true")),
        ("SELECT from_json('   ', 'a INT') IS NULL", Some("true")),
        ("SELECT from_json('null', 'a INT') IS NULL", Some("false")),
        ("SELECT from_json('{\"a\":1', 'a INT') IS NULL", Some("false")),
        ("SELECT from_json('[1, \"2\", 3]', 'ARRAY<INT>') IS NULL", Some("true")),
        ("SELECT from_json('{\"x\":1,\"y\":\"2\"}', 'MAP<STRING, INT>') IS NULL", Some("true")),
        ("SELECT size(from_json('{\"a\":1,\"a\":2}', 'MAP<STRING, INT>'))", Some("2")),
        (
            "SELECT to_json(from_json('{\"a\":\"2\",\"b\":3}', 'a INT, b INT'), map('ignoreNullFields', 'false'))",
            Some(r#"{"a":null,"b":3}"#),
        ),
        (
            "SELECT to_json(from_json('{\"a\":1}', 'ARRAY<STRUCT<a:INT>>'))",
            Some(r#"[{"a":1}]"#),
        ),
        (
            "SELECT from_json('{\"a\": 255}', 'a TINYINT').a",
            Some("-1"),
        ),
        (
            "SELECT from_json('{\"a\": 1.20e+3}', 'a STRING').a",
            Some("1200.0"),
        ),
        (
            "SELECT from_json('{}', 'd DATE', map('dateFormat', 'dd/MMMMM/yyyy')).d IS NULL",
            Some("true"),
        ),
        (
            "SELECT from_json('{\"d\":null}', 'd DATE', map('dateFormat', 'dd/MMMMM/yyyy')).d IS NULL",
            Some("true"),
        ),
    ] {
        let (_, batches) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(first_str(&batches, 0).as_deref(), expected, "failed on `{sql}`");
    }

    // Lazy datetime pattern error triggers when non-null string field is actually parsed.
    let err = run_embedded(
        "SELECT from_json('{\"d\":\"26/October/2015\"}', 'd DATE', map('dateFormat', 'dd/MMMMM/yyyy'))",
        &[],
    )
    .expect_err("expected SparkUpgradeException");
    assert!(
        err.contains("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
        "unexpected error: {err}"
    );

    // Negative zero in nested float fails closed with U-signed-zero.
    let sz_err = run_embedded("SELECT from_json('{\"x\": -0.0}', 'x DOUBLE')", &[])
        .expect_err("expected U-signed-zero");
    assert!(sz_err.contains("U-signed-zero"), "unexpected error: {sz_err}");

    // Analysis error matrix.
    assert_analysis_error("SELECT from_json()", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT from_json('{\"a\":1}', 1)", "INVALID_SCHEMA.NON_STRING_LITERAL");
    assert_analysis_error("SELECT from_json('{\"a\":1}', NULL)", "INVALID_SCHEMA.NON_STRING_LITERAL");
    assert_analysis_error("SELECT from_json('{\"a\":1}', 'a InvalidType')", "PARSE_SYNTAX_ERROR");
    assert_analysis_error(
        "SELECT from_json('{\"a\":1}', 'a INT', named_struct('mode', 'PERMISSIVE'))",
        "INVALID_OPTIONS.NON_MAP_FUNCTION",
    );
    assert_analysis_error(
        "SELECT from_json('{\"a\":1}', 'a INT', map('mode', 1))",
        "INVALID_OPTIONS.NON_STRING_TYPE",
    );
    assert_analysis_error("SELECT from_json('{}', 'INT')", "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA");
    assert_analysis_error(
        "SELECT from_json('{}', 'MAP<INT, STRING>')",
        "DATATYPE_MISMATCH.INVALID_JSON_MAP_KEY_TYPE",
    );
    assert_analysis_error(
        "SELECT from_json(1, 'a INT')",
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
    );
    assert_analysis_error(
        "SELECT from_json('{}', 'a VARCHAR(10)')",
        "UNSUPPORTED_CHAR_OR_VARCHAR_AS_STRING",
    );
    assert_analysis_error(
        "SELECT from_json('{}', 'a INT', map('explodeEmbeddedArray', 'true'))",
        "EXPLODE_EMBEDDED_ARRAY_UNSUPPORTED_USAGE",
    );
}

#[test]
fn json_schema_of_json_inference_and_errors() {
    for (sql, expected) in [
        (
            "SELECT schema_of_json('{\"c1\":0, \"c2\":[1]}')",
            "STRUCT<c1: BIGINT, c2: ARRAY<BIGINT>>",
        ),
        (
            "SELECT schema_of_json('{\"c1\":1}', map('primitivesAsString', 'true'))",
            "STRUCT<c1: STRING>",
        ),
        (
            "SELECT schema_of_json('{\"c1\":01, \"c2\":0.1}', map('allowNumericLeadingZeros', 'true', 'prefersDecimal', 'true'))",
            "STRUCT<c1: BIGINT, c2: DECIMAL(1,1)>",
        ),
        (
            "SELECT schema_of_json('[1, 0.1]', map('prefersDecimal', 'true'))",
            "ARRAY<DECIMAL(21,1)>",
        ),
        (
            "SELECT schema_of_json('{\"a\":\"1.23\"}', map('prefersDecimal', 'true'))",
            "STRUCT<a: DECIMAL(3,2)>",
        ),
        ("SELECT schema_of_json('{}')", "STRUCT<>"),
        ("SELECT schema_of_json('[]')", "ARRAY<STRING>"),
        ("SELECT schema_of_json('null')", "STRING"),
        (
            "SELECT schema_of_json('{\"a-b\": 1, \"select\": 2}')",
            "STRUCT<`a-b`: BIGINT, select: BIGINT>",
        ),
        (
            "SELECT schema_of_json('{\"time\": \"14:30:45\"}')",
            "STRUCT<time: STRING>",
        ),
        ("SELECT IF(false, schema_of_json('{bad'), 'ok')", "ok"),
    ] {
        let (plan, batches) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
        if sql.starts_with("SELECT schema_of_json") {
            assert!(!plan.schema.field(0).is_nullable(), "schema_of_json must be non-nullable");
        }
        assert_eq!(first_str(&batches, 0).as_deref(), Some(expected), "failed on `{sql}`");
    }

    assert_analysis_error("SELECT schema_of_json()", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT schema_of_json(NULL)", "DATATYPE_MISMATCH.UNEXPECTED_NULL");
    assert_analysis_error(
        "SELECT schema_of_json(CAST(NULL AS INT))",
        "DATATYPE_MISMATCH.UNEXPECTED_NULL",
    );
    assert_analysis_error("SELECT schema_of_json(42)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error(
        "SELECT schema_of_json(CAST(id AS STRING)) FROM range(1)",
        "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
    );
}

#[test]
fn window_order_by_aggregate_diagnostics_and_regressions() {
    assert_analysis_error(
        "SELECT SUM(col1) OVER () AS w FROM VALUES (1, 2), (3, 4) AS t(col1, col2) GROUP BY col1, col2 + 1 ORDER BY SUM(col1), col2 + 1",
        "UNRESOLVED_COLUMN.WITH_SUGGESTION",
    );
    assert_analysis_error(
        "SELECT col1, MAX(col2) AS max_col2, ROW_NUMBER() OVER (ORDER BY MAX(col2)) AS rn FROM VALUES (1, 100), (2, 200) AS t(col1, col2) GROUP BY col1 ORDER BY MAX(col2), col1",
        "UNRESOLVED_COLUMN.WITH_SUGGESTION",
    );
    assert_analysis_error(
        "SELECT col1, col2, SUM(col1) AS s, AVG(col2) AS a, MAX(SUM(col1)) OVER () AS ms FROM VALUES (1, 10), (2, 20) AS t(col1, col2) GROUP BY col1, col2 ORDER BY SUM(col1), AVG(col2)",
        "UNSUPPORTED_EXPR_FOR_OPERATOR",
    );
    // Exact Spark 4.3.0 exception class, condition, SQLSTATE and rendered message parameters.
    const EXTENDED: &str = "org.apache.spark.sql.catalyst.ExtendedAnalysisException";
    let check = |sql: &str, class: &str, condition: &str, state: &str, rendered: &[&str]| {
        let err = compile_sql(sql, &[]).expect_err(&format!("expected error for `{sql}`"));
        let message = err.message().to_string();
        assert_eq!(crate::errors::decode_error_reason(&err), class, "for `{sql}`: {message}");
        assert_eq!(
            crate::errors::decode_error_class_and_state(err),
            (condition.to_string(), state.to_string()),
            "for `{sql}`: {message}"
        );
        for part in rendered {
            assert!(message.contains(part), "for `{sql}` expected `{part}` in `{message}`");
        }
    };
    let unresolved = |sql: &str, object: &str, proposal: &str| {
        check(
            sql,
            EXTENDED,
            "UNRESOLVED_COLUMN.WITH_SUGGESTION",
            "42703",
            &[&format!("with name {object} cannot be resolved"), &format!("following? [{proposal}].")],
        );
    };
    let unsupported_sort = |order_by: &str, invalid: &str| {
        check(
            &format!("SELECT a, SUM(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY {order_by}"),
            EXTENDED,
            "UNSUPPORTED_EXPR_FOR_OPERATOR",
            "42K0E",
            &["The query operator Sort contains", &format!("Invalid expressions: [{invalid}]")],
        );
    };
    let out_of_range = |order_by: &str, index: &str| {
        check(
            &format!("SELECT a, SUM(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY {order_by}"),
            "org.apache.spark.sql.AnalysisException",
            "ORDER_BY_POS_OUT_OF_RANGE",
            "42805",
            &[&format!("ORDER BY position {index} is not in select list (valid range is [1, 2])")],
        );
    };
    // The proposal is the Sort input ordered by similarity, with qualified names.
    unresolved(
        "SELECT SUM(col1) OVER () AS window_sum FROM VALUES (1, 2), (3, 4), (5, 6) AS t(col1, col2) GROUP BY col1, col2 + 1 ORDER BY SUM(col1), col2 + 1",
        "`col2`",
        "`t`.`col1`, `window_sum`",
    );
    unresolved(
        "SELECT col1, col2 + 1 AS computed_col, SUM(col1) OVER () AS total_sum, AVG(col1) OVER () AS avg_col1, COUNT(*) OVER () AS row_count FROM VALUES (10, 20), (30, 40) AS t(col1, col2) GROUP BY col1, col2 + 1 ORDER BY SUM(col1) DESC, col2 + 1 ASC",
        "`col2`",
        "`avg_col1`, `t`.`col1`, `row_count`, `total_sum`, `computed_col`",
    );
    unresolved(
        "SELECT col1, MAX(col2) AS max_col2, ROW_NUMBER() OVER (ORDER BY MAX(col2)) AS rn, RANK() OVER (ORDER BY MAX(col2)) AS rnk FROM VALUES (1, 100), (2, 200) AS t(col1, col2) GROUP BY col1 ORDER BY MAX(col2), col1",
        "`col2`",
        "`rn`, `rnk`, `max_col2`, `t`.`col1`",
    );
    unresolved(
        "SELECT col1, MAX(col2) AS max_col2, LAG(MAX(col2)) OVER (ORDER BY col1) AS prev_max, LEAD(MAX(col2)) OVER (ORDER BY col1) AS next_max FROM VALUES (10, 100), (20, 200) AS t(col1, col2) GROUP BY col1 ORDER BY MAX(col2), col1",
        "`col2`",
        "`max_col2`, `t`.`col1`, `next_max`, `prev_max`",
    );
    // A grouping column below the window is offered only when a sort key brings it in, and
    // one ungrouped column keeps every column found only in the relation unresolved.
    unresolved(
        "SELECT a AS x, SUM(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY SUM(b)",
        "`b`",
        "`w`, `x`",
    );
    unresolved(
        "SELECT SUM(SUM(a)) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a, b + 1 ORDER BY SUM(a), b + 1",
        "`a`",
        "`w`",
    );
    unresolved(
        "SELECT a + 1 AS y, SUM(SUM(b)) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY SUM(c), a",
        "`c`",
        "`w`, `y`, `t`.`a`",
    );
    unresolved(
        "SELECT a AS b, SUM(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY SUM(t.b)",
        "`t`.`b`",
        "`b`, `w`",
    );
    unresolved(
        "SELECT a, b, c, d, e, f, SUM(a) OVER () AS w FROM VALUES (1, 2, 3, 4, 5, 6, 7) t(a, b, c, d, e, f, g) GROUP BY a, b, c, d, e, f ORDER BY SUM(g)",
        "`g`",
        "`w`, `t`.`a`, `t`.`b`, `t`.`c`, `t`.`d`",
    );
    // An out-of-range position is reported before unresolved columns and aggregates.
    out_of_range("3, SUM(a)", "3");
    out_of_range("SUM(b), 3", "3");
    out_of_range("0, SUM(a)", "0");
    out_of_range("-1, SUM(a)", "-1");
    // Every aggregate call of every sort key is listed, whatever expression holds it.
    unsupported_sort("1, SUM(a)", r#""sum(a)""#);
    unsupported_sort("SUM(a) + a", r#""sum(a)""#);
    unsupported_sort("SUM(a + 1)", r#""sum((a + 1))""#);
    unsupported_sort("SUM(DISTINCT a)", r#""sum(DISTINCT a)""#);
    unsupported_sort("SUM(a) FILTER (WHERE a > 0)", r#""sum(a) FILTER (WHERE (a > 0))""#);
    unsupported_sort("SUM(A) * 2 DESC, a", r#""sum(A)""#);
    unsupported_sort("SUM(a) - a, MIN(a) * MAX(a)", r#""sum(a)", "min(a)", "max(a)""#);
    unsupported_sort("COUNT(*) + 1, COUNT(DISTINCT a)", r#""count(1)", "count(DISTINCT a)""#);
    check(
        "SELECT a + 1 AS y, SUM(SUM(b)) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY SUM(a)",
        EXTENDED,
        "UNSUPPORTED_EXPR_FOR_OPERATOR",
        "42K0E",
        &[r#"Invalid expressions: ["sum(a)"]"#],
    );
    // Shapes whose Spark parameters depend on facts the analyzer does not keep fail closed.
    for sql in [
        // Equal candidate names are ordered by Catalyst expression ids.
        "SELECT t.a, u.a, SUM(t.a) OVER () AS w FROM VALUES (1, 2) t(a, b) JOIN VALUES (1, 2) u(a, b) ON t.a = u.a GROUP BY t.a, u.a ORDER BY SUM(t.b)",
        // The hidden qualifier of an unaliased subquery takes part in the ordering.
        "SELECT a, SUM(a) OVER () AS w FROM (SELECT 1 AS a, 2 AS b) GROUP BY a ORDER BY SUM(b)",
        // The offered attribute takes the spelling written in the window.
        "SELECT SUM(A) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY SUM(a), b",
        "SELECT a, SUM(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY 1 ORDER BY SUM(b)",
        "SELECT a, SUM(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY -SUM(a)",
    ] {
        let err = compile_sql(sql, &[]).expect_err(&format!("expected error for `{sql}`"));
        assert_eq!(err.code(), tonic::Code::Unimplemented, "for `{sql}`: {}", err.message());
        assert!(err.message().contains("[U-window-call]"), "for `{sql}`: {}", err.message());
    }
    // Ordering by SELECT alias of an aggregate continues to succeed.
    let (_, batches) = run_embedded(
        "SELECT col1, MAX(col2) AS max_col2, ROW_NUMBER() OVER (ORDER BY MAX(col2)) AS rn FROM VALUES (1, 100), (2, 200) AS t(col1, col2) GROUP BY col1 ORDER BY max_col2 DESC",
        &[],
    )
    .expect("valid ORDER BY aggregate alias must succeed");
    assert_eq!(col_display_values(&batches, 0), vec!["2", "1"]);
}

#[test]
fn ascii_and_mask_validation_semantics() {
    let (plan, batches) = run_embedded(
        "SELECT ascii('A'), ascii('§'), ascii('÷'), ascii('×10'), ascii('😃'), ascii(''), ascii(13), ascii(true), ascii(NULL)",
        &[],
    )
    .unwrap();
    assert!(!plan.schema.field(0).is_nullable());
    assert!(plan.schema.field(8).is_nullable());
    assert_eq!(first_i32(&batches, 0), Some(65));
    assert_eq!(first_i32(&batches, 1), Some(167));
    assert_eq!(first_i32(&batches, 2), Some(247));
    assert_eq!(first_i32(&batches, 3), Some(215));
    assert_eq!(first_i32(&batches, 4), Some(128515));
    assert_eq!(first_i32(&batches, 5), Some(0));
    assert_eq!(first_i32(&batches, 6), Some(49));
    assert_eq!(first_i32(&batches, 7), Some(116));
    assert_eq!(first_i32(&batches, 8), None);

    // ascii(raise_error('x')) must propagate USER_RAISED_EXCEPTION.
    let err = run_embedded("SELECT ascii(raise_error('boom'))", &[])
        .expect_err("ascii(raise_error) must raise");
    assert!(err.contains("USER_RAISED_EXCEPTION"), "unexpected error: {err}");

    // mask argument type checks, NULL-typed replacements and result nullability.
    assert_analysis_error("SELECT mask(123)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT mask('abc', 'ab', 1)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT mask(NULL, 'ab')", "DATATYPE_MISMATCH.INPUT_SIZE_NOT_ONE");
    let (mask_plan, mask_batches) = run_embedded("SELECT mask('A', raise_error('bad'))", &[]).unwrap();
    assert!(mask_plan.schema.field(0).is_nullable(), "mask must always be nullable");
    assert_eq!(first_str(&mask_batches, 0).as_deref(), Some("A"));
}

// Expected values below were recorded from Apache Spark 4.3.0 (local PySpark).
const SPARK_JSON_VALUE_CASES: &[(&str, &[&str])] = &[
    (r#"SELECT to_json(from_json('{"a":[1,"x"],"z":99}', 'a ARRAY<INT>, z INT'), map('ignoreNullFields','false'))"#, &[r#"{"a":null,"z":99}"#]),
    (r#"SELECT to_json(from_json('{"a":[[1,"x"],[2]],"z":3}', 'a ARRAY<ARRAY<INT>>, z INT'), map('ignoreNullFields','false'))"#, &[r#"{"a":null,"z":3}"#]),
    (r#"SELECT to_json(from_json('{"m":{"k":"x","j":2},"z":3}', 'm MAP<STRING,INT>, z INT'), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"z":3}"#]),
    (r#"SELECT to_json(from_json('{"s":{"a":"x","b":2},"z":3}', 's STRUCT<a:INT,b:INT>, z INT, _corrupt_record STRING'), map('ignoreNullFields','false'))"#, &[r#"{"s":{"a":null,"b":2},"z":3,"_corrupt_record":"{\"s\":{\"a\":\"x\",\"b\":2},\"z\":3}"}"#]),
    (r#"SELECT to_json(from_json('{"a":1,"a":"x"}', 'a INT'), map('ignoreNullFields','false'))"#, &[r#"{"a":1}"#]),
    (r#"SELECT to_json(from_json('{"a":1,"a":null}', 'a INT'), map('ignoreNullFields','false'))"#, &[r#"{"a":null}"#]),
    (r#"SELECT to_json(from_json('{"a":"x","a":2}', 'a INT'), map('ignoreNullFields','false'))"#, &[r#"{"a":2}"#]),
    (r#"SELECT to_json(from_json('{"a":"x","b":2}', 'a INT, b INT, _corrupt_record STRING'), map('ignoreNullFields','false'))"#, &[r#"{"a":null,"b":2,"_corrupt_record":"{\"a\":\"x\",\"b\":2}"}"#]),
    (r#"SELECT to_json(from_json('{"a":1', 'a INT, _corrupt_record STRING'), map('ignoreNullFields','false'))"#, &[r#"{"a":null,"_corrupt_record":"{\"a\":1"}"#]),
    (r#"SELECT to_json(from_json('{"_corrupt_record":"user","a":1}', 'a INT, _corrupt_record STRING'), map('ignoreNullFields','false'))"#, &[r#"{"a":1,"_corrupt_record":null}"#]),
    (r#"SELECT to_json(from_json('{"s":{"_corrupt_record":"v"}}', 's STRUCT<_corrupt_record: STRING>'), map('ignoreNullFields','false'))"#, &[r#"{"s":{"_corrupt_record":"v"}}"#]),
    (r#"SELECT to_json(from_json('[{"a":1},{"a":"x"}]', 'ARRAY<STRUCT<a:INT>>'), map('ignoreNullFields','false'))"#, &[r#"[{"a":1},{"a":null}]"#]),
    (r#"SELECT to_json(from_json('{"k":{"a":"x"},"j":{"a":2}}', 'MAP<STRING, STRUCT<a:INT>>'), map('ignoreNullFields','false'))"#, &[r#"{"k":{"a":null},"j":{"a":2}}"#]),
    (r#"SELECT to_json(from_json('{"a":"x"}', 'a INT, bad STRING', map('columnNameOfCorruptRecord','bad')), map('ignoreNullFields','false'))"#, &[r#"{"a":null,"bad":"{\"a\":\"x\"}"}"#]),
    (r#"SELECT to_json(from_json('{"a":"x"}', '_corrupt_record STRING, a INT, _corrupt_record STRING'), map('ignoreNullFields','false'))"#, &[r#"{"_corrupt_record":null,"a":null,"_corrupt_record":"{\"a\":\"x\"}"}"#]),
    (r#"SELECT to_json(from_json('{"x":-0}', 'x DOUBLE')), to_json(from_json('{"x":-0}', 'x FLOAT'))"#, &[r#"{"x":0.0}"#, r#"{"x":0.0}"#]),
    (r#"SELECT to_json(from_json('{"x":"NaN","y":"+INF","z":"-Infinity","w":"INF","v":"Infinity"}', 'x DOUBLE, y DOUBLE, z FLOAT, w DOUBLE, v FLOAT'), map('ignoreNullFields','false'))"#, &[r#"{"x":"NaN","y":"Infinity","z":"-Infinity","w":null,"v":"Infinity"}"#]),
    (r#"SELECT to_json(from_json('{"x":INF}', 'x DOUBLE, _corrupt_record STRING'), map('ignoreNullFields','false'))"#, &[r#"{"x":null,"_corrupt_record":"{\"x\":INF}"}"#]),
    (r#"SELECT to_json(from_json('{"x":"NaN"}', 'x DOUBLE', map('allowNonNumericNumbers','false')), map('ignoreNullFields','false'))"#, &[r#"{"x":null}"#]),
    (r#"SELECT to_json(from_json('{"a":NaN,"b":[1,{"c":Infinity}],"d":1e400,"e":-INF}', 'a STRING, b STRING, d STRING, e STRING'))"#, &[r#"{"a":"\"NaN\"","b":"[1,{\"c\":\"Infinity\"}]","d":"\"Infinity\"","e":"\"-Infinity\""}"#]),
    (r#"SELECT to_json(from_json('{"a":1.000000059604644775390626,"b":1e40}', 'a FLOAT, b FLOAT'))"#, &[r#"{"a":1.0000001,"b":"Infinity"}"#]),
    (r#"SELECT to_json(from_json('{"a":"1,234.5","b":" 1.5","c":"1.5 ","d":"1.005","e":1e2}', 'a DECIMAL(10,2), b DECIMAL(10,2), c DECIMAL(10,2), d DECIMAL(10,2), e DECIMAL(10,2)'), map('ignoreNullFields','false'))"#, &[r#"{"a":1234.50,"b":null,"c":null,"d":1.01,"e":100.00}"#]),
    (r#"SELECT to_json(from_json('{"a":"YQ==YQ==","b":"YQ","c":"","d":"Y Q = =","e":"YWI=","f":"-_8="}', 'a BINARY, b BINARY, c BINARY, d BINARY, e BINARY, f BINARY'), map('ignoreNullFields','false'))"#, &[r#"{"a":"YWE=","b":null,"c":"","d":null,"e":"YWI=","f":null}"#]),
    (r#"SELECT to_json(from_json('{"a":"1","b":"-5","c":"2020-01","d":"2020-01-01T10:00","e":"x"}', 'a DATE, b DATE, c DATE, d DATE, e DATE'), map('ignoreNullFields','false'))"#, &[r#"{"a":"1970-01-02","b":"1969-12-27","c":"2020-01-01","d":"2020-01-01","e":null}"#]),
    (r#"SELECT to_json(from_json('{"t":"2020-01-01T12:00:00Z","u":"2020-01-01T12:00:00"}', 't TIMESTAMP_NTZ, u TIMESTAMP_NTZ'), map('ignoreNullFields','false'))"#, &[r#"{"t":null,"u":"2020-01-01T12:00:00.000"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2020-01-01T12:00:00","u":"2020-01-01T12:00:00Z"}', 't TIMESTAMP_NTZ, u TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd''T''HH:mm:ss[XXX]')), map('ignoreNullFields','false'))"#, &[r#"{"t":"2020-01-01T12:00:00.000","u":null}"#]),
    (r#"SELECT to_json(from_json('{a-b:1, @x:2, c#:3}', '`a-b` INT, `@x` INT, `c#` INT', map('allowUnquotedFieldNames','true')))"#, &[r#"{"a-b":1,"@x":2,"c#":3}"#]),
    (r#"SELECT to_json(from_json('{"a":1,"b":2}', 'a VOID, b INT'), map('ignoreNullFields','false'))"#, &[r#"{"a":null,"b":2}"#]),
    (r#"SELECT to_json(from_json('{"t":1,"u":"2020-01-01 00:00:00GMT+01:00"}', 't TIMESTAMP, u TIMESTAMP'))"#, &[r#"{"t":"1970-01-01T00:00:01.000Z","u":"2019-12-31T23:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"a":1 /* c */}', 'a INT', map('allowComments','false','ALLOWCOMMENTS','true')))"#, &[r#"{"a":1}"#]),
    (r#"SELECT to_json(from_json('{"a":1}', concat('a ', 'INT')))"#, &[r#"{"a":1}"#]),
    (r#"SELECT to_json(from_json(CAST(NULL AS STRING), 'a INT', map('mode','DROPMALFORMED'))) IS NULL, to_json(from_json(CAST(NULL AS STRING), 'a INT', map('timeZone','Not/A_Zone'))) IS NULL"#, &[r#"true"#, r#"true"#]),
    (r#"SELECT to_json(named_struct('a', array(named_struct('b', 1, 'c', array(1,2)), named_struct('b', 2, 'c', array())), 'm', map('k', named_struct('x', 1))), map('pretty','true'))"#, &[r#"{
  "a" : [ {
    "b" : 1,
    "c" : [ 1, 2 ]
  }, {
    "b" : 2,
    "c" : [ ]
  } ],
  "m" : {
    "k" : {
      "x" : 1
    }
  }
}"#]),
    (r#"SELECT to_json(array(array(named_struct('a',1)), array()), map('pretty','true'))"#, &[r#"[ [ {
  "a" : 1
} ], [ ] ]"#]),
    (r#"SELECT to_json(array(map('a', 1), map()), map('pretty','true'))"#, &[r#"[ {
  "a" : 1
}, { } ]"#]),
    (r#"SELECT to_json(map(named_struct('a', 1), 1)), to_json(map(array(1,2), 'v'))"#, &[r#"{"[1]":1}"#, r#"{"[1,2]":"v"}"#]),
    (r#"SELECT to_json(named_struct('d', date '2021-10-11'), map('dateFormat','yyyy/MM/dd', 'timestampFormat', 'yyyy'))"#, &[r#"{"d":"2021/10/11"}"#]),
    (r#"SELECT to_json(CAST(NULL AS STRUCT<a: INT>), map('timeZone','Not/A_Zone')) IS NULL"#, &[r#"true"#]),
    (r#"SELECT mask('Abc', upper('s')), mask('Abc-1', 'X', concat('y'), lower('D'))"#, &[r#"Sxx"#, r#"Xyy-d"#]),
    (r#"SELECT schema_of_json(''), schema_of_json('{"a":1,"a":"x"}'), schema_of_json('[{"a":1},{"A":2}]'), schema_of_json('[{"a":1},{"b":"x"}]')"#, &[r#"STRING"#, r#"STRUCT<a: BIGINT, a: STRING>"#, r#"ARRAY<STRUCT<a: BIGINT>>"#, r#"ARRAY<STRUCT<a: BIGINT, b: STRING>>"#]),
    (r#"SELECT schema_of_json('[[1],["a"]]'), schema_of_json('[1, 1.5, "s"]'), schema_of_json('[{"a":[]},{"a":[1]}]'), schema_of_json('{"a":null}')"#, &[r#"ARRAY<ARRAY<STRING>>"#, r#"ARRAY<STRING>"#, r#"ARRAY<STRUCT<a: ARRAY<BIGINT>>>"#, r#"STRUCT<a: STRING>"#]),
    (r#"SELECT schema_of_json('{"a":null,"b":[],"c":{}}', map('dropFieldIfAllNull','true')), schema_of_json('[{}]'), schema_of_json('[null]', map('dropFieldIfAllNull','true'))"#, &[r#"STRUCT<>"#, r#"ARRAY<STRUCT<>>"#, r#"STRING"#]),
    (r#"SELECT schema_of_json('{"a":"1,234.5","b":"abc","c":"1e5"}', map('prefersDecimal','true')), schema_of_json('{"a":"1.5"}', map('prefersDecimal','true','primitivesAsString','true'))"#, &[r#"STRUCT<a: DECIMAL(5,1), b: STRING, c: STRING>"#, r#"STRUCT<a: DECIMAL(2,1)>"#]),
    (r#"SELECT schema_of_json('{"a":1.5,"b":123456789012345678901234567890123456789.5,"c":92233720368547758070}', map('prefersDecimal','true'))"#, &[r#"STRUCT<a: DECIMAL(2,1), b: DOUBLE, c: DECIMAL(20,0)>"#]),
    (r#"SELECT schema_of_json('{"a":NaN,"b":Infinity,"c":1e400}'), schema_of_json('{"é":1,"z":2,"A":3}')"#, &[r#"STRUCT<a: DOUBLE, b: DOUBLE, c: DOUBLE>"#, r#"STRUCT<A: BIGINT, z: BIGINT, `é`: BIGINT>"#]),
    (r#"SELECT to_json(from_json('{"t":"2020-01-01T00:00:00"}', 't TIMESTAMP_NTZ, _corrupt_record STRING', map('timestampNTZFormat','YYYY-MM-dd''T''HH:mm:ss')), map('ignoreNullFields','false'))"#, &[r#"{"t":null,"_corrupt_record":"{\"t\":\"2020-01-01T00:00:00\"}"}"#]),
    (r#"SELECT to_json(from_json('{"d":"2020-01-01"}', 'd DATE, _corrupt_record STRING', map('dateFormat','yyyy-MM-dd B')), map('ignoreNullFields','false'))"#, &[r#"{"d":null,"_corrupt_record":"{\"d\":\"2020-01-01\"}"}"#]),
    (r#"SELECT to_json(from_json('{"d":"2020-01-01","a":1}', 'd TIMESTAMP, a INT, _corrupt_record STRING', map('timestampFormat','yyyy-MM-dd q')), map('ignoreNullFields','false'))"#, &[r#"{"d":null,"a":1,"_corrupt_record":"{\"d\":\"2020-01-01\",\"a\":1}"}"#]),
    (r#"SELECT to_json(from_json('[{"t":"2020-01-01","a":1}]', 'ARRAY<STRUCT<t: TIMESTAMP_NTZ, a: INT>>', map('timestampNTZFormat','yyyyyyyyyyy-MM-dd')), map('ignoreNullFields','false'))"#, &[r#"[{"t":null,"a":1}]"#]),
    (r#"SELECT to_json(from_json('{"d":null,"a":1}', 'd DATE, a INT', map('dateFormat','yyyy-MM-dd B')), map('ignoreNullFields','false'))"#, &[r#"{"d":null,"a":1}"#]),
    (r#"SELECT to_json(from_json('{"a":9223372586610589697,"b":-9223372586610589697,"c":18446744073709551616}', 'a FLOAT, b FLOAT, c DOUBLE'))"#, &[r#"{"a":9.223373E18,"b":-9.223373E18,"c":1.8446744073709552E19}"#]),
    (r#"SELECT schema_of_json('{"a":"héllo","b":"1.5","c":"é1"}', map('prefersDecimal','true'))"#, &[r#"STRUCT<a: STRING, b: DECIMAL(2,1), c: STRING>"#]),
    (r#"SELECT to_json(from_json('{"d":"héllo","a":1}', 'd DATE, a INT'), map('ignoreNullFields','false'))"#, &[r#"{"d":null,"a":1}"#]),
    (r#"SELECT to_json(from_json('{"t":"2098-07-01 12:00:00","u":"2098-07-01 12:00:00 America/Los_Angeles"}', 't TIMESTAMP, u TIMESTAMP', map('timeZone','America/Los_Angeles')), map('timeZone','UTC'))"#, &[r#"{"t":"2098-07-01T19:00:00.000Z","u":"2098-07-01T19:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2100-07-01 12:00:00","u":"2100-07-01 12:00:00+08:00","v":"2100-07-01 12:00:00 UTC"}', 't TIMESTAMP, u TIMESTAMP, v TIMESTAMP'))"#, &[r#"{"t":"2100-07-01T12:00:00.000Z","u":"2100-07-01T04:00:00.000Z","v":"2100-07-01T12:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2100-07-01 12:00:00-07:00","n":"2100-07-01 12:00:00"}', 't TIMESTAMP, n TIMESTAMP_NTZ', map('timeZone','America/Los_Angeles')), map('timeZone','UTC'))"#, &[r#"{"t":"2100-07-01T19:00:00.000Z","n":"2100-07-01T12:00:00.000"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2100/07/01 12:00 +0100"}', 't TIMESTAMP', map('timeZone','America/Los_Angeles','timestampFormat','yyyy/MM/dd HH:mm Z')), map('timeZone','UTC'))"#, &[r#"{"t":"2100-07-01T11:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2098/07/01 12:00"}', 't TIMESTAMP', map('timeZone','America/Los_Angeles','timestampFormat','yyyy/MM/dd HH:mm')), map('timeZone','UTC'))"#, &[r#"{"t":"2098-07-01T19:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"d":"2100-07-01"}', 'd DATE', map('timeZone','America/Los_Angeles','dateFormat','yyyy-MM-dd')))"#, &[r#"{"d":"2100-07-01"}"#]),
    (r#"SELECT from_json('{"s":["😀"]}', 's STRING').s"#, &[r#"["\uD83D\uDE00"]"#]),
    (r#"SELECT to_json(from_json('{"t":"2024-07-01 12:00 +0100"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HH:mm Z')))"#, &[r#"{"t":"2024-07-01T11:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2024-07-01 12:00 America/New_York"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HH:mm VV')))"#, &[r#"{"t":"2024-07-01T16:00:00.000Z"}"#]),
    (r#"SELECT from_json('{"s":{"😀":"é😀\u00e9\ud83d\ude00"}}', 's STRING').s"#, &[r#"{"\uD83D\uDE00":"é\uD83D\uDE00é\uD83D\uDE00"}"#]),
    (r#"SELECT to_json(named_struct('s', '😀é')), to_json(map('😀', 1)), to_json(array('😀'))"#, &[r#"{"s":"😀é"}"#, r#"{"😀":1}"#, r#"["😀"]"#]),
    (r#"SELECT to_json(named_struct('s', '😀é'), map('writeNonAsciiCharacterAsCodePoint','true'))"#, &[r#"{"s":"\uD83D\uDE00\u00E9"}"#]),
    (r#"SELECT to_json(from_json('{"😀":1}', '`😀` INT'))"#, &[r#"{"😀":1}"#]),
    (r#"SELECT schema_of_json('{"😀":"😀"}')"#, &[r#"STRUCT<`😀`: STRING>"#]),
    (r#"SELECT schema_of_json('[{"é":1},{"É":2}]')"#, &[r#"ARRAY<STRUCT<`é`: BIGINT>>"#]),
    (r#"SELECT schema_of_json('[{"k":1},{"K":2}]')"#, &[r#"ARRAY<STRUCT<k: BIGINT>>"#]),
    (r#"SELECT to_json(from_json('{"d":"300000-01-01"}', 'd DATE', map('dateFormat','yyyyyy-MM-dd')))"#, &[r#"{"d":"+300000-01-01"}"#]),
    (r#"SELECT to_json(from_json('{"d":"+300000-01-01"}', 'd DATE'))"#, &[r#"{"d":"+300000-01-01"}"#]),
    (r#"SELECT to_json(array(date '-0001-01-01'), map('dateFormat','yy-MM-dd'))"#, &[r#"["01-01-01"]"#]),
    (r#"SELECT to_json(array(date '-0001-01-01'), map('dateFormat','yyyy-MM-dd G'))"#, &[r#"["0002-01-01 BC"]"#]),
    (r#"SELECT to_json(array(date '0000-01-01', date '-0100-03-04'), map('dateFormat','yy/yyy/yyyyy'))"#, &[r#"["00/000/00000","00/-100/-00100"]"#]),
    (r#"SELECT to_json(array(timestamp '-0001-01-01 00:00:00'), map('timestampFormat','yy-MM-dd'))"#, &[r#"["01-01-01"]"#]),
    (r#"SELECT to_json(array(timestamp_ntz '-0001-01-01 00:00:00'), map('timestampNTZFormat','yy-MM-dd'))"#, &[r#"["01-01-01"]"#]),
    (r#"SELECT date_format(date '-0001-01-01', 'yy-MM-dd'), date_format(date '-0001-01-01', 'yyyy'), date_format(date '-0001-01-01', 'y')"#, &[r#"01-01-01"#, r#"-0001"#, r#"-1"#]),
    (r#"SELECT to_json(from_json('{"m":{"k":"26/October/2015"},"a":1}', 'm MAP<STRING, DATE>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"a":1,"_corrupt_record":"{\"m\":{\"k\":\"26/October/2015\"},\"a\":1}"}"#]),
    (r#"SELECT to_json(from_json('{"m":{"k":["26/October/2015"]},"a":1}', 'm MAP<STRING, ARRAY<DATE>>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"a":1,"_corrupt_record":"{\"m\":{\"k\":[\"26/October/2015\"]},\"a\":1}"}"#]),
    (r#"SELECT to_json(from_json('{"m":[{"k":"26/October/2015"}],"a":1}', 'm ARRAY<MAP<STRING, DATE>>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"a":1,"_corrupt_record":"{\"m\":[{\"k\":\"26/October/2015\"}],\"a\":1}"}"#]),
    (r#"SELECT to_json(from_json('{"m":{"k":"26/October/2015"},"a":1}', 'm MAP<STRING, TIMESTAMP>, a INT, _corrupt_record STRING', map('timestampFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"a":1,"_corrupt_record":"{\"m\":{\"k\":\"26/October/2015\"},\"a\":1}"}"#]),
    (r#"SELECT to_json(array(1), map('timeFormat','HH:mm'))"#, &[r#"[1]"#]),
    (r#"SELECT to_json(array(1), map('timeFormat','yyyy-MM-dd'))"#, &[r#"[1]"#]),
    (r#"SELECT schema_of_json(coalesce('[1]', 'b'))"#, &[r#"ARRAY<BIGINT>"#]),
    (r#"SELECT schema_of_json('{"a":1e2147483648}')"#, &[r#"STRUCT<a: DOUBLE>"#]),
    (r#"SELECT schema_of_json('{"a":"1e2147483648"}', map('prefersDecimal','true'))"#, &[r#"STRUCT<a: STRING>"#]),
    (r#"SELECT mask('Abc', coalesce('s','b'))"#, &[r#"sxx"#]),
    (r#"SELECT mask('Abc', if(true,'s','b'))"#, &[r#"sxx"#]),
    (r#"SELECT mask('Abc', CASE WHEN true THEN 's' ELSE 'b' END)"#, &[r#"sxx"#]),
    (r#"SELECT to_json(named_struct('a',1), map('pretty', nvl('true','x')))"#, &[r#"{
  "a" : 1
}"#]),
    (r#"SELECT nullif('s','b'), nvl('s','b'), nvl2('s','b','c'), ifnull('s','b')"#, &[r#"s"#, r#"s"#, r#"b"#, r#"s"#]),
    (r#"SELECT schema_of_json('{"😀":1,"𝒜":2}'), schema_of_json('[{"𝐀":1},{"𝐚":2}]')"#, &[r#"STRUCT<`𝒜`: BIGINT, `😀`: BIGINT>"#, r#"ARRAY<STRUCT<`𝐀`: BIGINT, `𝐚`: BIGINT>>"#]),
    (r#"SELECT to_json(from_json('{"d":"-300000-01-01","e":"-002024-01-01","f":"002024-01-01"}', 'd DATE, e DATE, f DATE', map('dateFormat','yyyyyy-MM-dd')))"#, &[r#"{"d":"-300000-01-01","e":"-2024-01-01","f":"2024-01-01"}"#]),
    (r#"SELECT to_json(from_json('{"d":"+12024-01-01","e":"-2024-01-01","f":"12024-01-01","g":"+2024-01-01"}', 'd DATE, e DATE, f DATE, g DATE', map('dateFormat','yyyy-MM-dd')), map('ignoreNullFields','false'))"#, &[r#"{"d":"+12024-01-01","e":"-2024-01-01","f":null,"g":null}"#]),
    (r#"SELECT to_json(from_json('{"d":"+1000000-01-01","e":"1000000-01-01","f":"+300000-01-01"}', 'd DATE, e DATE, f DATE'), map('ignoreNullFields','false'))"#, &[r#"{"d":"+1000000-01-01","e":"+1000000-01-01","f":"+300000-01-01"}"#]),
    (r#"SELECT to_json(array(date '2024-07-01'), map('dateFormat','yyyy-MM-dd[ G]'))"#, &[r#"["2024-07-01 AD"]"#]),
    (r#"SELECT to_json(from_json('{"t":"2024-07-01 12:00 +01:00"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HH:mm XXX')))"#, &[r#"{"t":"2024-07-01T11:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"m":{"x":0,"k":{"d":"2015-10-26"}},"a":1}', 'm MAP<STRING, STRUCT<d: DATE>>, a INT'), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"a":1}"#]),
    (r#"SELECT to_json(from_json('{"m":{"x":0,"k":["26/October/2015"]},"a":1}', 'm MAP<STRING, ARRAY<DATE>>, a INT', map('dateFormat', 'dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, &[r#"{"m":null,"a":1}"#]),
    (r#"SELECT to_json(from_json('{"s":{"m":{"k":1}},"d":"2015"}', 's STRUCT<m: MAP<STRING, INT>>, d DATE, _corrupt_record STRING', map('dateFormat', 'yyyy')), map('ignoreNullFields','false'))"#, &[r#"{"s":{"m":{"k":1}},"d":"2015-01-01","_corrupt_record":null}"#]),
    (r#"SELECT from_json('{"s":"\\uD800"}', 's STRING').s, from_json('{"s":["\\uD83D\\uDE00"]}', 's STRING').s"#, &[r#"?"#, r#"["\uD83D\uDE00"]"#]),
    (r#"SELECT to_json(from_json('{"a":{"\\uD800":1},"b":2}', 'b INT')), schema_of_json('{"a":"\\uD800"}')"#, &[r#"{"b":2}"#, r#"STRUCT<a: STRING>"#]),
    (r#"SELECT to_json(from_json('{"d":"20241301","e":"20241201"}', 'd DATE, e DATE', map('dateFormat','yyyyMMdd')))"#, &[r#"{"e":"2024-12-01"}"#]),
    (r#"SELECT to_json(from_json('{"d":"1000000-01-01"}', 'd DATE', map('dateFormat','yyyyyy-MM-dd'))), to_json(from_json('{"d":"1000001"}', 'd DATE', map('dateFormat','yyyyyy[M]')))"#, &[r#"{}"#, r#"{}"#]),
    (r#"SELECT to_json(from_json('{"d":"+0002024-01-01"}', 'd DATE', map('dateFormat','y-MM-dd'))), to_json(from_json('{"d":"2024130112"}', 'd DATE', map('dateFormat','yyyyMMdd')))"#, &[r#"{}"#, r#"{}"#]),
    (r#"SELECT schema_of_json(to_json(named_struct('a', 1), map('dateFormat', nvl('yyyy','MM'))))"#, &[r#"STRUCT<a: BIGINT>"#]),
    (r#"SELECT schema_of_json(IF((timestamp '2024-01-01 00:00:00' + INTERVAL '1' HOUR) IS NULL, '1', '2')), schema_of_json(IF((timestamp '2024-01-01 00:00:00' + INTERVAL '1' MONTH) IS NULL, '1', '2')), schema_of_json(IF((INTERVAL '2' HOUR - INTERVAL '1' HOUR) IS NULL, '1', '2')), schema_of_json(IF((timestamp '2024-01-02 00:00:00' - timestamp '2024-01-01 00:00:00') IS NULL, '1', '2'))"#, &[r#"BIGINT"#, r#"BIGINT"#, r#"BIGINT"#, r#"BIGINT"#]),
    (r#"SELECT to_json(from_json('{"t":"0020241"}', 't TIMESTAMP', map('timestampFormat','yyyyyyS'))), to_json(from_json('{"t":"0020241"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat','yyyyyyS')))"#, &[r#"{"t":"2024-01-01T00:00:00.100Z"}"#, r#"{"t":"2024-01-01T00:00:00.100"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2024-01-01 123"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HS'))), to_json(from_json('{"t":"2024123"}', 't TIMESTAMP', map('timestampFormat','yyyySSS')))"#, &[r#"{"t":"2024-01-01T12:00:00.300Z"}"#, r#"{}"#]),
    (r#"SELECT CAST(to_timestamp('0020241', 'yyyyyyS') = timestamp '2024-01-01 00:00:00.1' AS STRING), CAST(to_date('001/0031/2024', 'M/d/yyyy') = date '2024-01-31' AS STRING)"#, &[r#"true"#, r#"true"#]),
    (r#"SELECT to_json(from_json('{"a":"001/01/2024","b":"13/01/2024","c":"123/01/2024","d":"012/0031/2024"}', 'a DATE, b DATE, c DATE, d DATE', map('dateFormat','M/d/yyyy')))"#, &[r#"{"a":"2024-01-01","d":"2024-12-31"}"#]),
    (r#"SELECT to_json(from_json('{"a":"2024 0366","b":"2024 367"}', 'a DATE, b DATE', map('dateFormat','yyyy D')))"#, &[r#"{"a":"2024-12-31"}"#]),
    (r#"SELECT to_json(from_json('{"d":"06024"}', 'd DATE', map('dateFormat','Dyy'))), to_json(from_json('{"t":"2024-06012"}', 't TIMESTAMP', map('timestampFormat','yyyy-DHH')))"#, &[r#"{"d":"2024-02-29"}"#, r#"{"t":"2024-02-29T12:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"t":"2024-6012"}', 't TIMESTAMP', map('timestampFormat','yyyy-DDHH'))), to_json(array(to_date('06024', 'Dyy')))"#, &[r#"{"t":"2024-02-29T12:00:00.000Z"}"#, r#"["2024-02-29"]"#]),
    (r#"SELECT to_json(from_json('{"d":"2024"}', 'd DATE', map('dateFormat','[d]yyyy'))), to_json(from_json('{"d":"2024-1201"}', 'd DATE', map('dateFormat','yyyy-[M]MMdd'))), to_json(from_json('{"d":"2024"}', 'd DATE', map('dateFormat','[M-]yyyy')))"#, &[r#"{}"#, r#"{}"#, r#"{"d":"2024-01-01"}"#]),
    (r#"SELECT to_json(from_json('{"a":"13-2024","b":"12-2024"}', 'a DATE, b DATE', map('dateFormat','[M-]yyyy'))), to_json(from_json('{"t":"2024-01-01 25"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd[ H]')))"#, &[r#"{"b":"2024-12-01"}"#, r#"{}"#]),
    (r#"SELECT to_json(from_json('{"a":"2024-2024","b":"2024-2025"}', 'a DATE, b DATE', map('dateFormat','y-y')))"#, &[r#"{"a":"2024-01-01"}"#]),
    (r#"SELECT to_json(from_json('{"a":"12:25","b":"12:12:25"}', 'a TIMESTAMP, b TIMESTAMP', map('timestampFormat','HH[:kk]:mm'))), to_json(from_json('{"a":"0 0","b":"1 2","c":"1 1 5"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','H[ k][ m]')))"#, &[r#"{"b":"1970-01-01T12:25:00.000Z"}"#, r#"{"c":"1970-01-01T01:05:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"a":"00 24","b":"01 02","c":"00 00","d":"23 23"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP, d TIMESTAMP', map('timestampFormat','HH kk'))), to_json(from_json('{"a":"12 00 PM","b":"01 02 AM","c":"01 01 PM"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','hh KK a')))"#, &[r#"{"a":"1970-01-01T00:00:00.000Z","d":"1970-01-01T23:00:00.000Z"}"#, r#"{"a":"1970-01-01T12:00:00.000Z","c":"1970-01-01T13:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"t":"4294966295 4294966296"}', 't TIMESTAMP', map('timestampFormat','[m m]''4294966295 4294966296'''))), to_json(from_json('{"t":"4294966295 4294966296"}', 't TIMESTAMP', map('timestampFormat','[m m]'))), to_json(from_json('{"a":"13 01","b":"12 12","c":"13 02"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','HH hh'))), to_json(from_json('{"a":"13 01 PM","b":"13 01 AM"}', 'a TIMESTAMP, b TIMESTAMP', map('timestampFormat','HH hh a')))"#, &[r#"{"t":"1970-01-01T00:00:00.000Z"}"#, r#"{}"#, r#"{"a":"1970-01-01T13:00:00.000Z","b":"1970-01-01T12:00:00.000Z"}"#, r#"{"a":"1970-01-01T13:00:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"a":"2024-01-20","b":"2024-01-0120"}', 'a DATE, b DATE', map('dateFormat','yyyy-MM-[MM]dd'))), to_json(from_json('{"d":"2024-13-12"}', 'd DATE', map('dateFormat','yyyy-M[-M]')))"#, &[r#"{"a":"2024-01-20","b":"2024-01-20"}"#, r#"{}"#]),
    (r#"SELECT to_json(from_json('{"t":"60 1"}', 't TIMESTAMP', map('timestampFormat','[m m]''60 1'''))), to_json(from_json('{"a":"60 1","b":"1 1","c":"60 60"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','[m m]')))"#, &[r#"{"t":"1970-01-01T00:00:00.000Z"}"#, r#"{"b":"1970-01-01T00:01:00.000Z"}"#]),
    (r#"SELECT to_json(from_json('{"d":"13/01/+0002024"}', 'd DATE', map('dateFormat','MM/dd/yyyy'))), to_json(from_json('{"d":"13/01/+0002024"}', 'd DATE', map('dateFormat','[MM/]dd/yyyy'))), to_json(from_json('{"t":"2024-01-01 24 0"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd k[ k]')))"#, &[r#"{}"#, r#"{}"#, r#"{}"#]),
    (r#"SELECT to_json(from_json('{"d":"20240101"}', 'd DATE', map('dateFormat','[y-]yyyyMMdd'))), to_json(from_json('{"d":"+0002024x"}', 'd DATE', map('dateFormat','yyyy-MM-dd')))"#, &[r#"{"d":"2024-01-01"}"#, r#"{}"#]),
    (r#"SELECT schema_of_json(IF(typeof(nvl(1,2)) = 'int', '[1]', '1')), schema_of_json(IF(typeof(nullif(1,2)) = 'int', '[1]', '1'))"#, &[r#"ARRAY<BIGINT>"#, r#"ARRAY<BIGINT>"#]),
    (r#"SELECT from_json('{a:"\\uD800",s:{b:1}}', 's STRING', map('allowUnquotedFieldNames','true')).s"#, &[r#"{"b":1}"#]),
    (r#"SELECT schema_of_json(IF((date '2024-01-01' + INTERVAL '1' MONTH) IS NULL, '1', '2')), schema_of_json(IF((date '2024-01-01' - INTERVAL '1' DAY) IS NULL, '1', '2'))"#, &[r#"BIGINT"#, r#"BIGINT"#]),
    (r#"SELECT to_json(named_struct('a',1), map('pretty', nvl('true','x'))), to_json(named_struct('a',1), map('pretty', ifnull('true','x'))), to_json(named_struct('a',1), map('pretty', nvl2('a','true','false')))"#, &[r#"{
  "a" : 1
}"#, r#"{
  "a" : 1
}"#, r#"{
  "a" : 1
}"#]),
    (r#"SELECT to_json(named_struct('a',1), map('pretty', coalesce('true', 'x')))"#, &[r#"{
  "a" : 1
}"#]),
    (r#"SELECT mask('Abc', CAST(1 + 1 AS STRING))"#, &[r#"2xx"#]),
    (r#"SELECT schema_of_json(trim(' [1] ')), schema_of_json(lpad('[1]', 3, 'x'))"#, &[r#"ARRAY<BIGINT>"#, r#"ARRAY<BIGINT>"#]),
];

const SPARK_JSON_ERROR_CASES: &[(&str, &str)] = &[
    (r#"SELECT from_json('{"a":1}', 'a INT', map('mode','DROPMALFORMED'))"#, "PARSE_MODE_UNSUPPORTED"),
    (r#"SELECT from_json('{"a":1}', 'a INT', map('timeZone','Not/A_Zone'))"#, "INVALID_TIMEZONE"),
    (r#"SELECT from_json('{"a":1}', 'a INT', map('timeZone','Not/A_Zone','mode','DROPMALFORMED'))"#, "INVALID_TIMEZONE"),
    (r#"SELECT from_json('{"a":1}', 'a INT, _corrupt_record INT')"#, "INVALID_CORRUPT_RECORD_TYPE"),
    (r#"SELECT from_json('{"a":1}', 'a INT, _corrupt_record INT', map('mode','DROPMALFORMED'))"#, "PARSE_MODE_UNSUPPORTED"),
    (r#"SELECT from_json(1, 'a INT', map('allowComments','bogus'))"#, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
    (r#"SELECT from_json('{}', 'a INT', map('explodeEmbeddedArray', 'true'))"#, "EXPLODE_EMBEDDED_ARRAY_UNSUPPORTED_USAGE"),
    (r#"SELECT from_json('{"a":1}', 'a INT', map('a','1','a','2'))"#, "DUPLICATED_MAP_KEY"),
    (r#"SELECT from_json('{"a":1}', 'a InvalidType')"#, "PARSE_SYNTAX_ERROR"),
    (r#"SELECT from_json('{"a":1}', 'a INT b')"#, "PARSE_SYNTAX_ERROR"),
    (r#"SELECT from_json('{"a":1}', '')"#, "PARSE_EMPTY_STATEMENT"),
    (r#"SELECT from_json('{"a":1}', 'bogus')"#, "UNSUPPORTED_DATATYPE"),
    (r#"SELECT from_json('{"a":1}', 'ARRAY<bogus>')"#, "UNSUPPORTED_DATATYPE"),
    (r#"SELECT from_json('{"a":1}', 'a STRUCT<b: bogus>')"#, "PARSE_SYNTAX_ERROR"),
    (r#"SELECT to_json(named_struct('a', 1), map('timeZone','Not/A_Zone'))"#, "INVALID_TIMEZONE"),
    (r#"SELECT to_json(array(1), map('dateFormat','dd/MMMMM/yyyy'))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT to_json(array(1), map('timestampNTZFormat','dd/MMMMM/yyyy'))"#, "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
    (r#"SELECT to_json(array(1), map('timestampNTZFormat','dd/MMMMM/yyyy', 'timestampFormat', 'dd/MMMMM/yyyy'))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT schema_of_json('{"a":1e5}', map('prefersDecimal','true'))"#, "NEGATIVE_SCALE_DISALLOWED"),
    (r#"SELECT schema_of_json(a) FROM VALUES (1) t(a)"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT ascii(array(1))"#, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
    (r#"SELECT ascii(map(1,2))"#, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
    (r#"SELECT ascii(named_struct('a',1))"#, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
    (r#"SELECT from_json('{"d":"2020-01-01"}', 'd DATE', map('dateFormat','yyyyyyyyyyy-MM-dd'))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT from_json('{"d":"2020-01-01"}', 'd TIMESTAMP', map('timestampFormat','yyyy-MM-dd w'))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT from_json('{}', 'foo<int>')"#, "PARSE_SYNTAX_ERROR"),
    (r#"SELECT from_json('{}', 'int<int>')"#, "PARSE_SYNTAX_ERROR"),
    (r#"SELECT from_json('{}', 'array<foo>')"#, "UNSUPPORTED_DATATYPE"),
    (r#"SELECT schema_of_json(mask(CAST(NULL AS STRING)))"#, "DATATYPE_MISMATCH.UNEXPECTED_NULL"),
    (r#"SELECT schema_of_json(to_json(CAST(NULL AS STRUCT<a:INT>)))"#, "DATATYPE_MISMATCH.UNEXPECTED_NULL"),
    (r#"SELECT schema_of_json(IF(true, CAST(NULL AS STRING), 'a'))"#, "DATATYPE_MISMATCH.UNEXPECTED_NULL"),
    (r#"SELECT to_json(from_json('{"d":"5000000-01-01"}', 'd DATE', map('dateFormat','yyyyyyy-MM-dd')))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT to_json(from_json('{"m":["26/October/2015"],"a":1}', 'm ARRAY<DATE>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT to_json(from_json('{"m":{"d":"26/October/2015"},"a":1}', 'm STRUCT<d: DATE>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))"#, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION"),
    (r#"SELECT to_json(array(1), map('timeFormat','B'))"#, "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
    (r#"SELECT to_json(array(1), map('timeFormat','YYYY'))"#, "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
    (r#"SELECT to_json(array(1), map('timeFormat','HH:mm:ss.SSSSSSSSSS'))"#, "INVALID_DATETIME_PATTERN.WITH_SUGGESTION"),
    (r#"SELECT to_json(array(1), map('timeZone',' UTC '))"#, "INVALID_TIMEZONE"),
    (r#"SELECT from_json('{"a":1}', 'a INT', map('timeZone',' UTC '))"#, "INVALID_TIMEZONE"),
    (r#"SELECT to_json(array(1), map('timeZone','UTC '))"#, "INVALID_TIMEZONE"),
    (r#"SELECT mask('Abc', nullif('s', 'b'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(nullif('a', 'b'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(nullif('a', 'a'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT from_json('{"a":1}', nullif('a INT', 'b'))"#, "INVALID_SCHEMA.NON_STRING_LITERAL"),
    (r#"SELECT mask('Abc', nvl('s','b'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', nvl2('s','b','c'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', ifnull('s','b'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(nullifzero(5) AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(zeroifnull(5) AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', concat(nullif('s','b')))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', upper(nvl('s','b')))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT from_json('{"a":1}', nvl('a INT', 'b'))"#, "INVALID_SCHEMA.NON_STRING_LITERAL"),
    (r#"SELECT schema_of_json(nvl('[1]','b'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json('{"a":1e2147483647}', map('prefersDecimal','true'))"#, "NEGATIVE_SCALE_DISALLOWED"),
    (r#"SELECT from_json('{"value":1}', 'value INT', map('columnNameOfCorruptRecord','value'))"#, "INVALID_CORRUPT_RECORD_TYPE"),
    (r#"SELECT mask('Abc', try_element_at(array('x'), 1))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(try_element_at(array('{"a":1}'), 1))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', left('xyz', 1))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(try_add(1, 1) AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(to_date('2020-01-01') AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(1 BETWEEN 0 AND 2 AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(array_size(array(1)) AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(arrays_zip(array(1), array(2)) IS NULL AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', CAST(ilike('a', 'A') AS STRING))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(btrim(' [1] ')), schema_of_json(trim(' [1] '))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(split_part('[1];[2]', ';', 1))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF(try_make_timestamp(null, 7, 22, 15, 30, 0) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(date_format(date '2024-01-01', nvl('yyyy','MM')))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(upper(nvl('1','2'))), schema_of_json(regexp_replace('1', nvl('1','2'), '3'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(substring('12', nvl(1,2), 1))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT mask('Abc', date_format(date '2024-01-01', nvl('yyyy','MM')))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((date '2024-01-01' - INTERVAL '1' MONTH) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((date '2024-01-01' - INTERVAL '1-2' YEAR TO MONTH) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((timestamp '2024-01-01 00:00:00' - INTERVAL '1' MONTH) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((timestamp '2024-01-01 00:00:00' - INTERVAL '1' HOUR) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((timestamp_ntz '2024-01-01 00:00:00' - INTERVAL '1' HOUR) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((timestamp_ntz '2024-01-01 00:00:00' - INTERVAL '1-2' YEAR TO MONTH) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((date '2024-01-01' - INTERVAL '1' HOUR) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((date '2024-01-01' - make_ym_interval(0, 1)) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT schema_of_json(IF((date '2024-01-01' - make_dt_interval(1)) IS NULL, '1', '2'))"#, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"),
    (r#"SELECT from_json('{"a":1}', left('a INTxx', 5))"#, "INVALID_SCHEMA.NON_STRING_LITERAL"),
    (r#"SELECT from_json('{"a":1}', try_element_at(array('a INT'), 1))"#, "INVALID_SCHEMA.NON_STRING_LITERAL"),
];

#[test]
fn json_spark_recorded_value_and_error_parity() {
    for (sql, expected) in SPARK_JSON_VALUE_CASES {
        let (_, batches) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
        for (col, want) in expected.iter().enumerate() {
            assert_eq!(first_str(&batches, col).as_deref(), Some(*want), "column {col} of `{sql}`");
        }
    }
    for (sql, condition) in SPARK_JSON_ERROR_CASES {
        let err = run_embedded(sql, &[]).err().unwrap_or_else(|| panic!("`{sql}` must fail"));
        assert!(err.contains(condition), "`{sql}` expected {condition}, got {err}");
    }
    // An exact duplicate option key is legal under LAST_WIN: the last value takes the place
    // of the first occurrence, and only then are differently cased spellings folded together.
    for (sql, want) in [
        (r#"SELECT to_json(from_json('{"a":1 /* c */}', 'a INT', map('allowComments','false','allowComments','true')))"#, r#"{"a":1}"#),
        (r#"SELECT to_json(named_struct('x', CAST(NULL AS INT)), map('ignoreNullFields','true','IGNORENULLFIELDS','false','ignoreNullFields','true'))"#, r#"{"x":null}"#),
        (r#"SELECT to_json(named_struct('x', CAST(NULL AS INT)), map('IGNORENULLFIELDS','false','ignoreNullFields','true','IGNORENULLFIELDS','false'))"#, r#"{}"#),
        (r#"SELECT schema_of_json('{"a":"1.5"}', map('prefersDecimal','false','PREFERSDECIMAL','true','prefersDecimal','false'))"#, r#"STRUCT<a: DECIMAL(2,1)>"#),
    ] {
        let (_, batches) = run_embedded(sql, &[("spark.sql.mapKeyDedupPolicy", "LAST_WIN")])
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(first_str(&batches, 0).as_deref(), Some(want), "{sql}");
    }
    // `EXTRACT` from a TIME is the same replaced function as `hour(time)`.
    for sql in [
        r#"SELECT schema_of_json(CAST(EXTRACT(HOUR FROM TIME '01:00:00') AS STRING))"#,
        r#"SELECT schema_of_json(CAST(EXTRACT(MINUTE FROM TIME '01:00:00') AS STRING))"#,
        r#"SELECT schema_of_json(IF(EXTRACT(SECOND FROM TIME '01:00:00') IS NULL, '1', '2'))"#,
        r#"SELECT schema_of_json(CAST(hour(TIME '01:00:00') AS STRING))"#,
        r#"SELECT schema_of_json(IF((TIME '01:00:00' - INTERVAL '1' HOUR) IS NULL, '1', '2'))"#,
    ] {
        let err = run_embedded(sql, &[("spark.sql.timeType.enabled", "true")])
            .err()
            .unwrap_or_else(|| panic!("`{sql}` must fail"));
        assert!(err.contains("DATATYPE_MISMATCH.NON_FOLDABLE_INPUT"), "`{sql}` got {err}");
    }
    // A time-only TIMESTAMP string takes the current date, not the epoch day.
    let sql = r#"SELECT CAST(CAST(from_json('{"t":"12:13:14"}', 't TIMESTAMP').t AS DATE) = current_date() AS STRING)"#;
    let (_, batches) = run_embedded(sql, &[]).expect("time-only timestamp");
    assert_eq!(first_str(&batches, 0).as_deref(), Some("true"));
}

#[test]
fn json_option_errors_wait_for_the_first_non_null_row() {
    // Spark builds its parser lazily: time zone first, then mode, then the corrupt column.
    for (sql, condition, state) in [
        ("SELECT from_json('{}', 'a INT', map('mode', 'DROPMALFORMED'))", "PARSE_MODE_UNSUPPORTED", "42601"),
        ("SELECT from_json('{}', '_corrupt_record INT')", "INVALID_CORRUPT_RECORD_TYPE", "42804"),
        ("SELECT from_json('{}', 'a INT', map('timeZone', 'Not/A_Zone'))", "INVALID_TIMEZONE", "22009"),
        (
            "SELECT from_json('{}', '_corrupt_record INT', map('timeZone', 'Not/A_Zone', 'mode', 'DROPMALFORMED'))",
            "INVALID_TIMEZONE",
            "22009",
        ),
        ("SELECT to_json(named_struct('a', 1), map('timeZone', 'Not/A_Zone'))", "INVALID_TIMEZONE", "22009"),
    ] {
        compile_sql(sql, &[]).unwrap_or_else(|e| panic!("`{sql}` must analyze: {}", e.message()));
        let err = run_embedded(sql, &[]).err().unwrap_or_else(|| panic!("`{sql}` must fail"));
        assert!(
            err.starts_with(&format!("RUNTIME: {condition}|{state}|")),
            "`{sql}` expected {condition}/{state}, got {err}"
        );
    }
}

#[test]
fn json_fail_closed_boundaries() {
    for (sql, code) in [
        // Spark leaks the children of a container read into a VOID field.
        (r#"SELECT from_json('{"a":[1]}', 'a VOID')"#, "U-json-value"),
        // Spark's `seconds * 1000000L` overflows.
        (r#"SELECT from_json('{"t":9223372036855}', 't TIMESTAMP')"#, "U-json-value"),
        // Legacy day numbers before 1582-10-15 are rebased from the Julian calendar.
        (r#"SELECT from_json('{"d":"-99999999"}', 'd DATE')"#, "U-json-value"),
        // Java's `toInt` and `BigDecimal` read non-ASCII decimal digits.
        ("SELECT from_json('{\"d\":\"\u{661}\"}', 'd DATE')", "U-json-value"),
        (
            "SELECT schema_of_json('{\"a\":\"\u{661}\u{662}\"}', map('prefersDecimal', 'true'))",
            "U-json-schema",
        ),
        (
            "SELECT from_json('{\u{e9}:1}', 'a INT', map('allowUnquotedFieldNames', 'true'))",
            "U-json-value",
        ),
        // JDK 17 prints 5e-323 as 4.9E-323.
        ("SELECT to_json(array(5e-323D))", "U-json-value"),
        (r#"SELECT from_json('{"a":5e-323}', 'a STRING')"#, "U-json-value"),
        (
            "SELECT to_json(array(timestamp '2100-07-01 12:00:00'), map('timeZone', 'America/Los_Angeles'))",
            "U-json-value",
        ),
        (
            "SELECT to_json(named_struct('t', timestamp '2021-10-11 12:34:56'), map('timestampFormat', 'yyyy-MM-dd HH:mm VV'))",
            "U-datetime-pattern",
        ),
        (
            "SELECT to_json(named_struct('d', date '2021-10-11'), map('dateFormat', 'yyyy-MM-dd[ HH:mm]'))",
            "U-datetime-pattern",
        ),
        (
            "SELECT to_json(named_struct('t', timestamp_ntz '2021-10-11 12:34:56'), map('timestampNTZFormat', 'yyyy-MM-dd HH:mm XXX'))",
            "U-datetime-pattern",
        ),
        // Reading a TIMESTAMP needs the same zone rules, for the session zone, the `timeZone`
        // option, a custom format, and a zone written in the value itself.
        (
            r#"SELECT from_json('{"t":"2100-07-01 12:00:00"}', 't TIMESTAMP', map('timeZone', 'America/Los_Angeles'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"t":"2100/07/01 12:00"}', 't TIMESTAMP', map('timeZone', 'America/Los_Angeles', 'timestampFormat', 'yyyy/MM/dd HH:mm'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"t":"2100-07-01 12:00:00 America/Los_Angeles"}', 't TIMESTAMP')"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"t":"2099-01-01 00:00:00"}', 't TIMESTAMP', map('timeZone', 'Asia/Tokyo'))"#,
            "U-json-value",
        ),
        // Java resolves zone abbreviations such as EST through locale zone-name tables.
        (
            r#"SELECT from_json('{"t":"2024-07-01 12:00 EST"}', 't TIMESTAMP', map('timestampFormat', 'yyyy-MM-dd HH:mm z'))"#,
            "U-datetime-pattern",
        ),
        (
            r#"SELECT from_json('{"d":"2024-07-01 EST"}', 'd DATE', map('dateFormat', 'yyyy-MM-dd z'))"#,
            "U-datetime-pattern",
        ),
        // Spark confuses an ARRAY or MAP result with its internal `value` row.
        (
            r#"SELECT from_json('[1]', 'ARRAY<INT>', map('columnNameOfCorruptRecord', 'value'))"#,
            "U-json-option",
        ),
        (
            r#"SELECT from_json('{"a":1}', 'MAP<STRING,INT>', map('columnNameOfCorruptRecord', 'value'))"#,
            "U-json-option",
        ),
        // Java's `equalsIgnoreCase` merges `i` with dotted capital I; such case mappings are
        // not modeled.
        ("SELECT schema_of_json('[{\"i\":1},{\"\u{130}\":2}]')", "U-json-schema"),
        ("SELECT schema_of_json('{\"\u{df}\":1}')", "U-json-schema"),
        // Jackson fails on an exponent outside BigDecimal's range with a raw parser error.
        (
            r#"SELECT schema_of_json('{"a":1e2147483648}', map('prefersDecimal', 'true'))"#,
            "U-json-schema",
        ),
        (
            r#"SELECT schema_of_json('{"a":1e-2147483649}', map('prefersDecimal', 'true'))"#,
            "U-json-schema",
        ),
        // A legacy pattern failure that crosses a STRUCT inside a MAP leaves Spark's parser
        // out of step with the input.
        (
            r#"SELECT from_json('{"m":{"k":{"d":"26/October/2015"}},"a":1}', 'm MAP<STRING, STRUCT<d: DATE>>, a INT', map('dateFormat', 'dd/MMMMM/yyyy'))"#,
            "U-json-value",
        ),
        // More than four options iterate in Scala hash order, so the winning spelling of a
        // respelled option is not the written order.
        (
            r#"SELECT from_json('{"a":1}', 'a INT', map('allowComments', 'false', 'ALLOWCOMMENTS', 'true', 'allowSingleQuotes', 'true', 'allowNumericLeadingZeros', 'true', 'allowUnquotedFieldNames', 'true'))"#,
            "U-json-option",
        ),
        // INTERVAL and TIME values have no JSON rendering or parsing yet, in any position.
        ("SELECT to_json(named_struct('i', interval '1' day + interval '2' hour))", "U-type"),
        ("SELECT to_json(array(interval '1-2' year to month))", "U-type"),
        ("SELECT to_json(map(time '01:02:03', 1))", "U-type"),
        (
            "SELECT to_json(named_struct('s', s)) FROM (SELECT sum(i) AS s FROM VALUES (interval '1' day), (interval '2' day) t(i))",
            "U-type",
        ),
        (r#"SELECT from_json('{"i":"1"}', 'i INTERVAL DAY')"#, "U-type"),
        (r#"SELECT from_json('{"k":"1"}', 'MAP<STRING, INTERVAL YEAR TO MONTH>')"#, "U-type"),
        (r#"SELECT from_json('{"t":"12:13:14"}', 't TIME')"#, "U-type"),
        // Java folds supplementary characters by code point; a cased one is not modeled.
        ("SELECT schema_of_json('[{\"\u{10400}\":1},{\"\u{10428}\":2}]')", "U-json-schema"),
        // Java reads a signed year of any width; the pattern engine stops at six digits.
        (
            r#"SELECT from_json('{"d":"+1000000-01-01"}', 'd DATE', map('dateFormat', 'yyyyyy-MM-dd'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT to_json(from_json('{"d":"+1000001"}', 'd DATE', map('dateFormat', 'yyyy[M]')))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"d":"-1000000-01-01"}', 'd DATE', map('dateFormat', 'yyyy-MM-dd'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"t":"+0002024-01-01 00:00:00"}', 't TIMESTAMP', map('timestampFormat', 'yyyy-MM-dd HH:mm:ss'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"t":"+0002024-01-01 00:00:00"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd HH:mm:ss'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"t":"0002024-01-01 00:00:00"}', 't TIMESTAMP', map('timestampFormat', 'y-MM-dd HH:mm:ss'))"#,
            "U-json-value",
        ),
        // A one-letter month reads its leading zeros, so the wide year behind it is reached.
        (
            r#"SELECT from_json('{"d":"001/01/+0002024"}', 'd DATE', map('dateFormat', 'M/d/yyyy'))"#,
            "U-json-value",
        ),
        // An in-range month before the wide year changes nothing: Java has a date.
        (
            r#"SELECT from_json('{"d":"12/01/+0002024"}', 'd DATE', map('dateFormat', 'MM/dd/yyyy'))"#,
            "U-json-value",
        ),
        // Java keeps the wide year of the optional section and reads the day behind it. The
        // retry without the section reads a day out of range, which must not hide the refusal.
        (
            r#"SELECT from_json('{"d":"0002024-5"}', 'd DATE', map('dateFormat', '[y-]d'))"#,
            "U-json-value",
        ),
        // A second wide year behind the first one is still a wide year.
        (
            r#"SELECT from_json('{"d":"0002024-0002024"}', 'd DATE', map('dateFormat', 'y-y'))"#,
            "U-json-value",
        ),
        // Java's optional section may succeed with the wide year and go on from behind it.
        (
            r#"SELECT from_json('{"d":"+1000001-01-01"}', 'd DATE', map('dateFormat', '[yyyy-]MM-dd'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"d":"20240101"}', 'd DATE', map('dateFormat', '[y]yyyyMMdd'))"#,
            "U-json-value",
        ),
        // An era changes how Java resolves the year-of-era: `0000 AD` and a full-text era
        // against `AD` are both NULL in Spark, and an absent optional era leaves the year
        // unresolved.
        (
            r#"SELECT from_json('{"d":"0000-01-01 AD"}', 'd DATE', map('dateFormat', 'yyyy-MM-dd G'))"#,
            "U-datetime-pattern",
        ),
        (
            r#"SELECT from_json('{"d":"2024-01-01 AD"}', 'd DATE', map('dateFormat', 'yyyy-MM-dd GGGG'))"#,
            "U-datetime-pattern",
        ),
        (
            r#"SELECT from_json('{"t":"2024-01-01 AD"}', 't TIMESTAMP', map('timestampFormat', 'yyyy-MM-dd G'))"#,
            "U-datetime-pattern",
        ),
        (
            r#"SELECT from_json('{"d":"2024-07-01"}', 'd DATE', map('dateFormat', 'yyyy-MM-dd[ G]'))"#,
            "U-datetime-pattern",
        ),
        (
            r#"SELECT from_json('{"t":"2024-07-01"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd[ G]'))"#,
            "U-datetime-pattern",
        ),
        // Java reconciles an offset with a zone id parsed from the same text.
        (
            r#"SELECT from_json('{"t":"2024-07-01 12:00 -04:00 America/New_York"}', 't TIMESTAMP', map('timestampFormat', 'yyyy-MM-dd HH:mm XXX VV'))"#,
            "U-datetime-pattern",
        ),
        // A localized offset accepts only Java's `GMT+H[:mm[:ss]]` spellings.
        (
            r#"SELECT from_json('{"t":"2024-07-01 12:00 GMT+0130"}', 't TIMESTAMP', map('timestampFormat', 'yyyy-MM-dd HH:mm O'))"#,
            "U-datetime-pattern",
        ),
        // A legacy pattern behind a STRUCT inside a MAP is refused whatever the entries hold,
        // also when an earlier entry already failed or no entry is present.
        (
            r#"SELECT from_json('{"m":{"x":0,"k":{"d":"26/October/2015"}},"a":1}', 'm MAP<STRING, STRUCT<d: DATE>>, a INT', map('dateFormat', 'dd/MMMMM/yyyy'))"#,
            "U-json-value",
        ),
        (
            r#"SELECT from_json('{"a":1}', 'm MAP<STRING, ARRAY<STRUCT<t: TIMESTAMP>>>, a INT', map('timestampFormat', 'dd/MMMMM/yyyy'))"#,
            "U-json-value",
        ),
        // Jackson copies an unpaired surrogate escape through; a Rust string cannot hold it.
        (r#"SELECT from_json('{"s":["\\uD800"]}', 's STRING')"#, "U-json-value"),
        (r#"SELECT from_json('{"s":{"\\uD800":1}}', 's STRING')"#, "U-json-value"),
        (r#"SELECT from_json('{"s":["\\uDC00\\uD800"]}', 's STRING')"#, "U-json-value"),
        // In a field name Java keeps the unpaired surrogate distinct from a real `?`.
        (r#"SELECT from_json('{"\\uD800":1}', '`?` INT')"#, "U-json-value"),
        (r#"SELECT from_json('{"\\uD800":1}', 'MAP<STRING, INT>')"#, "U-json-value"),
        (r#"SELECT schema_of_json('{"\\uD800":1,"?":2}')"#, "U-json-schema"),
        (r#"SELECT schema_of_json('{"a":{"\\uDC00":1}}')"#, "U-json-schema"),
        // Spark cannot evaluate `nullif` or BETWEEN in an options map and fails internally.
        (
            "SELECT to_json(named_struct('a', 1), map('dateFormat', date_format(date '2024-01-01', nullif('yyyy', 'MM'))))",
            "U-json-option",
        ),
        (
            r#"SELECT from_json('{"a":1}', 'a INT', map('mode', upper(nullif('permissive', 'x'))))"#,
            "U-json-option",
        ),
        (
            "SELECT to_json(named_struct('a', 1), map('pretty', nullif('true', 'x')))",
            "U-json-option",
        ),
        (
            "SELECT to_json(named_struct('a', 1), map('pretty', nvl(nullif('true', 'x'), 'y')))",
            "U-json-option",
        ),
        (
            r#"SELECT from_json('{"a":1}', 'a INT', map('mode', nullif('PERMISSIVE', 'x')))"#,
            "U-json-option",
        ),
        (
            "SELECT schema_of_json('[1]', map(nullif('prefersDecimal', 'x'), 'true'))",
            "U-json-option",
        ),
        (r#"SELECT from_json('{"x":-0.0}', 'x FLOAT')"#, "U-signed-zero"),
        (r#"SELECT from_json('{"a":1}', 'a TIMESTAMP(6)')"#, "U-type"),
        (r#"SELECT from_json('{"a":1}', 'a INT', map('allowComments', 'bogus'))"#, "U-json-option"),
        (r#"SELECT from_json('{"a":1}', 'a INT', map('mode', 'FAILFAST'))"#, "U-json-option"),
        (r#"SELECT from_json('{"a":1}', 'a: INT b')"#, "U-json-schema"),
        (r#"SELECT schema_of_json('{"a":NaN}', map('prefersDecimal', 'true'))"#, "U-json-schema"),
        (r#"SELECT schema_of_json('{"a":1')"#, "U-json-schema"),
        // Physical map keys print through `UnsafeRow.toString` in Spark.
        ("SELECT to_json(map(named_struct('a', id), 1)) FROM range(1)", "U-type"),
        ("SELECT mask('a', substr('xy', 1, 1))", "U-sql-expr"),
    ] {
        let err = run_embedded(sql, &[]).err().unwrap_or_else(|| panic!("`{sql}` must be refused"));
        assert!(err.contains(&format!("[{code}]")), "`{sql}` expected {code}, got {err}");
    }
    let sql = r#"SELECT from_json('{"t":"2100-07-01 12:00:00"}', 't TIMESTAMP')"#;
    let err = run_embedded(sql, &[("spark.sql.session.timeZone", "America/Los_Angeles")])
        .expect_err("session zone past the time zone horizon");
    assert!(err.contains("[U-json-value]"), "{err}");
}

#[test]
fn json_nesting_and_row_budget_are_bounded() {
    let nested = |open: &str, close: &str, n: usize| format!("{}{}", open.repeat(n), close.repeat(n));

    // Skipping an unknown member is iterative: 900 levels pass, Jackson's 1000-level limit
    // turns deeper input into a malformed record instead of a stack overflow.
    for (levels, expected) in [(900, r#"{"a":1}"#), (5000, r#"{"a":null}"#)] {
        let sql = format!(
            "SELECT to_json(from_json('{{\"u\":{},\"a\":1}}', 'a INT'), map('ignoreNullFields', 'false'))",
            nested("[", "]", levels)
        );
        let (_, batches) = run_embedded(&sql, &[]).unwrap_or_else(|e| panic!("{levels}: {e}"));
        assert_eq!(first_str(&batches, 0).as_deref(), Some(expected), "{levels} levels");
    }

    // Recursive walkers stop at 128 levels of input nesting.
    let deep = nested("[", "]", 200);
    let err = run_embedded(&format!("SELECT from_json('{{\"a\":{deep}}}', 'a STRING')"), &[])
        .expect_err("deep raw JSON in a STRING field");
    assert!(err.contains("[U-json-value]"), "{err}");
    let err = run_embedded(&format!("SELECT schema_of_json('{deep}')"), &[])
        .expect_err("deep schema inference");
    assert!(err.contains("[U-json-schema]"), "{err}");
    let (_, batches) =
        run_embedded(&format!("SELECT schema_of_json('{}')", nested("[", "]", 100)), &[]).unwrap();
    assert!(first_str(&batches, 0).unwrap().starts_with("ARRAY<ARRAY<"));

    // Schema nesting: 32 levels are encodable, deeper schemas and type strings are refused.
    let schema = |n: usize| format!("a {}INT{}", "ARRAY<".repeat(n), ">".repeat(n));
    run_embedded(&format!("SELECT from_json('{{}}', '{}')", schema(31)), &[]).expect("31 levels");
    for n in [40, 5000] {
        let err = compile_sql(&format!("SELECT from_json('{{}}', '{}')", schema(n)), &[])
            .err()
            .unwrap_or_else(|| panic!("{n} schema levels must be refused"));
        assert!(err.message().starts_with("UNIMPLEMENTED [U-"), "{n}: {}", err.message());
    }

    // The row budget is charged while parsing, before the value tree is materialized.
    let err = run_embedded(
        "SELECT from_json(concat(rpad('[', 1800001 + CAST(id AS INT), '1,'), '1]'), 'ARRAY<INT>') FROM range(1)",
        &[],
    )
    .expect_err("oversized row");
    assert!(err.contains("from_json row exceeded memory budget"), "{err}");

    // The raw copy kept for the corrupt record column and a STRING value are charged before
    // they are allocated, against the row budget and against the batch budget.
    for (sql, scope) in [
        (
            "SELECT from_json(concat('{\"a\":\"x\",\"b\":\"', rpad('y', 17000000 + CAST(id AS INT), 'y'), '\"}'), 'a INT, _corrupt_record STRING') FROM range(1)",
            "row",
        ),
        (
            "SELECT from_json(concat('{\"a\":\"', rpad('y', 17000000 + CAST(id AS INT), 'y'), '\"}'), 'a STRING') FROM range(1)",
            "row",
        ),
        (
            "SELECT from_json(concat('{\"a\":\"x\",\"b\":\"', rpad('y', 9000000 + CAST(id AS INT), 'y'), '\"}'), 'a INT, _corrupt_record STRING') FROM range(8)",
            "batch",
        ),
        (
            "SELECT from_json(concat('{\"a\":\"', rpad('y', 9000000 + CAST(id AS INT), 'y'), '\"}'), 'a STRING') FROM range(8)",
            "batch",
        ),
        // Raw JSON copied into a STRING field: one oversized string token, and a string whose
        // escaped form outgrows the budget.
        (
            "SELECT from_json(concat('{\"s\":[\"', rpad('y', 17000000 + CAST(id AS INT), 'y'), '\"]}'), 's STRING') FROM range(1)",
            "row",
        ),
        (
            "SELECT from_json(concat('{\"s\":[\"', rpad('\u{1F600}', 2000000 + CAST(id AS INT), '\u{1F600}'), '\"]}'), 's STRING') FROM range(1)",
            "row",
        ),
    ] {
        let err = run_embedded(sql, &[]).expect_err("oversized value");
        assert!(err.contains(&format!("from_json {scope} exceeded memory budget")), "{sql}: {err}");
    }

    // A failed row of an ARRAY or MAP root gives its charges back: many large malformed rows
    // are NULL, not a batch budget failure.
    let (_, batches) = run_embedded(
        "SELECT count(*) FILTER (WHERE from_json(concat(rpad('[', 1000001 + CAST(id AS INT), '1,'), '\"x\"'), 'ARRAY<INT>') IS NULL) FROM range(100)",
        &[],
    )
    .expect("failed ARRAY rows");
    assert_eq!(col_display_values(&batches, 0), ["100"]);
}

// ---------------------------------------------------------------------------
// 2. restore() validation negative tests (valid-first single-field mutation)
// ---------------------------------------------------------------------------

#[test]
fn json_and_ascii_restore_negative_tests() {
    let reg = spark_udf_registry();
    let make_ext = |name: &str,
                    arg_types: Vec<GooseDataType>,
                    return_type: GooseDataType,
                    fallibility: goose_ir::Fallibility,
                    nullable: bool,
                    payload: Vec<u8>| {
        goose_ir::ExternalScalarRef {
            id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
            payload,
            argument_types: arg_types,
            return_type,
            volatility: goose_ir::Volatility::Immutable,
            fallibility,
            nullable,
            null_handling: goose_ir::NullHandling::Strict,
        }
    };

    // spark.to_json@1 (valid-first, single-field mutation)
    let valid_to = ToJsonPayload {
        ty: JsonTypeNode::Struct(vec![("a".into(), JsonTypeNode::Int)]),
        tz: "UTC".into(),
        ignore_null_fields: true,
        date_format: None,
        timestamp_format: None,
        timestamp_ntz_format: None,
        time_format: None,
        pretty: false,
        escape_non_ascii: false,
    };
    let valid_to_bytes = valid_to.encode().unwrap();
    let good_to = make_ext(
        "to_json",
        vec![GooseDataType::Variant],
        GooseDataType::Utf8,
        goose_ir::Fallibility::Fallible,
        true,
        valid_to_bytes.clone(),
    );
    assert!(reg.restore(&good_to, "test").is_ok());

    let mut bad_arg = good_to.clone();
    bad_arg.argument_types = vec![GooseDataType::Utf8];
    assert!(reg.restore(&bad_arg, "test").is_err());

    let mut bad_root = valid_to.clone();
    bad_root.ty = JsonTypeNode::Int;
    let mut bad_root_ref = good_to.clone();
    bad_root_ref.payload = bad_root.encode().unwrap();
    assert!(reg.restore(&bad_root_ref, "test").is_err());

    let mut bad_tz = valid_to.clone();
    bad_tz.tz = "Mars/Olympus".into();
    let mut bad_tz_ref = good_to.clone();
    bad_tz_ref.payload = bad_tz.encode().unwrap();
    // Spark reports an unknown zone on the first non-NULL row, so restore accepts it.
    assert!(reg.restore(&bad_tz_ref, "test").is_ok());

    let mut infallible_to = good_to.clone();
    infallible_to.fallibility = goose_ir::Fallibility::Infallible;
    assert!(reg.restore(&infallible_to, "test").is_err());

    let mut binary_key = valid_to.clone();
    binary_key.ty = JsonTypeNode::Map(Box::new(JsonTypeNode::Binary), Box::new(JsonTypeNode::Int));
    let mut binary_key_ref = good_to.clone();
    binary_key_ref.payload = binary_key.encode().unwrap();
    assert!(reg.restore(&binary_key_ref, "test").is_err());

    let mut map_key = valid_to.clone();
    map_key.ty = JsonTypeNode::Map(
        Box::new(JsonTypeNode::Map(Box::new(JsonTypeNode::String), Box::new(JsonTypeNode::Int))),
        Box::new(JsonTypeNode::Int),
    );
    let mut map_key_ref = good_to.clone();
    map_key_ref.payload = map_key.encode().unwrap();
    assert!(reg.restore(&map_key_ref, "test").is_err());

    let mut deep_to = valid_to.clone();
    deep_to.ty = (0..40).fold(JsonTypeNode::Int, |t, _| JsonTypeNode::Array(Box::new(t)));
    let mut deep_to_ref = good_to.clone();
    deep_to_ref.payload = deep_to.encode().unwrap();
    assert!(reg.restore(&deep_to_ref, "test").is_err());

    let mut bad_dec = valid_to.clone();
    bad_dec.ty = JsonTypeNode::Struct(vec![("d".into(), JsonTypeNode::Decimal(39, 2))]);
    let mut bad_dec_ref = good_to.clone();
    bad_dec_ref.payload = bad_dec.encode().unwrap();
    assert!(reg.restore(&bad_dec_ref, "test").is_err());

    let mut corrupt_to = good_to.clone();
    corrupt_to.payload = b"not-json".to_vec();
    assert!(reg.restore(&corrupt_to, "test").is_err());

    // spark.from_json@1 (valid-first, single-field mutation)
    let valid_from = FromJsonPayload {
        schema: JsonTypeNode::Struct(vec![("a".into(), JsonTypeNode::Int)]),
        tz: "UTC".into(),
        date_format: None,
        timestamp_format: None,
        timestamp_ntz_format: None,
        corrupt_col: Some("_corrupt_record".into()),
        scanner: JsonScannerOpts::spark_json_default(),
        now_micros: 0,
        unsupported_mode: None,
        corrupt_type_error: None,
    };
    let good_from = make_ext(
        "from_json",
        vec![GooseDataType::Utf8],
        GooseDataType::Variant,
        goose_ir::Fallibility::Fallible,
        true,
        valid_from.encode().unwrap(),
    );
    assert!(reg.restore(&good_from, "test").is_ok());

    let mut bad_from_arg = good_from.clone();
    bad_from_arg.argument_types = vec![GooseDataType::Variant];
    assert!(reg.restore(&bad_from_arg, "test").is_err());

    let mut bad_from_root = valid_from.clone();
    bad_from_root.schema = JsonTypeNode::String;
    let mut bad_from_root_ref = good_from.clone();
    bad_from_root_ref.payload = bad_from_root.encode().unwrap();
    assert!(reg.restore(&bad_from_root_ref, "test").is_err());

    let mut bad_map_key = valid_from.clone();
    bad_map_key.schema = JsonTypeNode::Map(Box::new(JsonTypeNode::Int), Box::new(JsonTypeNode::Int));
    let mut bad_map_key_ref = good_from.clone();
    bad_map_key_ref.payload = bad_map_key.encode().unwrap();
    assert!(reg.restore(&bad_map_key_ref, "test").is_err());

    let mut bad_from_tz = valid_from.clone();
    bad_from_tz.tz = "Invalid/Zone".into();
    let mut bad_from_tz_ref = good_from.clone();
    bad_from_tz_ref.payload = bad_from_tz.encode().unwrap();
    // Deferred to the first non-NULL row, like the to_json zone.
    assert!(reg.restore(&bad_from_tz_ref, "test").is_ok());

    // A non-STRING corrupt-record column is legal only with its deferred type error, and the
    // deferred error is legal only for such a column.
    let mut int_corrupt = valid_from.clone();
    int_corrupt.corrupt_col = Some("a".into());
    let mut int_corrupt_ref = good_from.clone();
    int_corrupt_ref.payload = int_corrupt.encode().unwrap();
    assert!(reg.restore(&int_corrupt_ref, "test").is_err());
    int_corrupt.corrupt_type_error = Some("\"INT\"".into());
    int_corrupt_ref.payload = int_corrupt.encode().unwrap();
    assert!(reg.restore(&int_corrupt_ref, "test").is_ok());
    let mut stray_type_error = valid_from.clone();
    stray_type_error.corrupt_type_error = Some("\"INT\"".into());
    let mut stray_type_error_ref = good_from.clone();
    stray_type_error_ref.payload = stray_type_error.encode().unwrap();
    assert!(reg.restore(&stray_type_error_ref, "test").is_err());

    // A non-STRUCT root cannot carry a corrupt record column named like Spark's wrapper field.
    let mut value_col = valid_from.clone();
    value_col.schema = JsonTypeNode::Array(Box::new(JsonTypeNode::Int));
    value_col.corrupt_col = Some("VALUE".into());
    let mut value_col_ref = good_from.clone();
    value_col_ref.payload = value_col.encode().unwrap();
    assert!(reg.restore(&value_col_ref, "test").is_ok());
    value_col.corrupt_col = Some("value".into());
    value_col_ref.payload = value_col.encode().unwrap();
    assert!(reg.restore(&value_col_ref, "test").is_err());
    value_col.schema =
        JsonTypeNode::Map(Box::new(JsonTypeNode::String), Box::new(JsonTypeNode::Int));
    value_col_ref.payload = value_col.encode().unwrap();
    assert!(reg.restore(&value_col_ref, "test").is_err());

    // Only the parse mode Spark rejects at run time may be carried as a deferred error.
    let mut deferred_mode = valid_from.clone();
    deferred_mode.unsupported_mode = Some("DROPMALFORMED".into());
    let mut deferred_mode_ref = good_from.clone();
    deferred_mode_ref.payload = deferred_mode.encode().unwrap();
    assert!(reg.restore(&deferred_mode_ref, "test").is_ok());
    deferred_mode.unsupported_mode = Some("PERMISSIVE".into());
    deferred_mode_ref.payload = deferred_mode.encode().unwrap();
    assert!(reg.restore(&deferred_mode_ref, "test").is_err());

    let mut deep_from = valid_from.clone();
    deep_from.schema = (0..40).fold(JsonTypeNode::Int, |t, _| JsonTypeNode::Array(Box::new(t)));
    let mut deep_from_ref = good_from.clone();
    deep_from_ref.payload = deep_from.encode().unwrap();
    assert!(reg.restore(&deep_from_ref, "test").is_err());

    // spark.schema_of_json@1 (valid-first, single-field mutation)
    let good_schema = make_ext(
        "schema_of_json",
        vec![GooseDataType::Utf8],
        GooseDataType::Utf8,
        goose_ir::Fallibility::Fallible,
        false,
        SchemaOfJsonPayload { opts: JsonInferOptions::default() }.encode().unwrap(),
    );
    // NULL rows must reach the kernel, which refuses them: the result is non-nullable.
    assert!(reg.restore(&good_schema, "test").is_err(), "strict NULL handling would leak NULL");
    let mut good_schema = good_schema;
    good_schema.null_handling = goose_ir::NullHandling::CalledOnNullInput;
    assert!(reg.restore(&good_schema, "test").is_ok());

    let mut bad_schema_arg = good_schema.clone();
    bad_schema_arg.argument_types = vec![GooseDataType::Int32];
    assert!(reg.restore(&bad_schema_arg, "test").is_err());

    let mut bad_schema_payload = good_schema.clone();
    bad_schema_payload.payload = b"{bad".to_vec();
    assert!(reg.restore(&bad_schema_payload, "test").is_err());

    // spark.mask@1 (valid-first, single-field mutation)
    let good_mask = make_ext(
        "mask",
        vec![GooseDataType::Utf8],
        GooseDataType::Utf8,
        goose_ir::Fallibility::Infallible,
        false,
        br#"{"upper":"X","lower":"x","digit":"n","other":null}"#.to_vec(),
    );
    assert!(reg.restore(&good_mask, "test").is_ok());
    for bad_args in [vec![GooseDataType::Int32], vec![], vec![GooseDataType::Utf8, GooseDataType::Utf8]] {
        let mut bad_mask = good_mask.clone();
        bad_mask.argument_types = bad_args;
        assert!(reg.restore(&bad_mask, "test").is_err());
    }

    // spark.ascii@1 (valid-first, single-field mutation)
    let good_ascii = make_ext(
        "ascii",
        vec![GooseDataType::Utf8],
        GooseDataType::Int32,
        goose_ir::Fallibility::Infallible,
        false,
        Vec::new(),
    );
    assert!(reg.restore(&good_ascii, "test").is_ok());

    let mut bad_ascii_arg = good_ascii.clone();
    bad_ascii_arg.argument_types = vec![GooseDataType::Int32];
    assert!(reg.restore(&bad_ascii_arg, "test").is_err());

    let mut bad_ascii_payload = good_ascii.clone();
    bad_ascii_payload.payload = b"x".to_vec();
    assert!(reg.restore(&bad_ascii_payload, "test").is_err());
}

// ---------------------------------------------------------------------------
// 3. Two-worker DistributedCluster multi-file Parquet scan parity tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn json_ascii_mask_two_worker_distributed_parquet_parity() {
    let dir = unique_temp_dir("goose_json_dist");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowDataType::Int64, false),
        ArrowField::new("jtxt", ArrowDataType::Utf8, true),
        ArrowField::new("word", ArrowDataType::Utf8, true),
    ]));

    let parts = [
        (
            "part-0.parquet",
            vec![1i64, 2, 3, 4],
            vec![
                Some(r#"{"a":10,"b":"hi"}"#),
                Some(r#"{"a":"bad","b":"ok"}"#),
                Some(r#""#),
                None,
            ],
            vec![Some("§abc123"), Some("÷XYZ"), Some(""), None],
        ),
        (
            "part-1.parquet",
            vec![5i64, 6, 7, 8],
            vec![
                Some(r#"{"a":42,"b":"world","extra":[1,2]}"#),
                Some(r#"{"a":99"#),
                Some(r#"null"#),
                Some(r#"{"a":7,"a":8,"b":"dup"}"#),
            ],
            vec![Some("😃Hi9"), Some("×10"), Some("AbC-9"), Some("0")],
        ),
    ];

    for (fname, ids, jtxts, words) in parts {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(jtxts)),
                Arc::new(StringArray::from(words)),
            ],
        )
        .expect("record batch");
        let file = File::create(dir.join(fname)).expect("create parquet");
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), None).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
    }

    let path = dir.to_string_lossy();
    let sql = format!(
        "SELECT \
            id, \
            from_json(jtxt, 'a INT, b STRING') AS parsed, \
            to_json(from_json(jtxt, 'a INT, b STRING')) AS rt_json, \
            to_json(named_struct('id', id, 'w', word), map('ignoreNullFields', 'false')) AS row_json, \
            schema_of_json('{{\"c1\":1, \"c2\":0.5}}', map('prefersDecimal', 'true')) AS inferred, \
            ascii(word) AS cp, \
            mask(word, 'U', 'l', '0', '_') AS masked \
        FROM parquet.`{path}` \
        ORDER BY id"
    );

    let cluster = DistributedCluster::start().await;
    let (compiled, emb_batches) = run_embedded(&sql, &[]).expect("embedded run");
    let dist_batches = cluster
        .execute_and_assert_two_workers(&compiled, "json_ascii_mask_dist")
        .await;

    assert_eq!(emb_batches[0].schema(), dist_batches[0].schema());
    for c in 0..emb_batches[0].num_columns() {
        assert_eq!(
            col_display_values(&emb_batches, c),
            col_display_values(&dist_batches, c),
            "column {c} ({}) mismatch between embedded and distributed",
            compiled.schema.field(c).name()
        );
    }

    // The query above projects after its single exchange, so its kernels run in the root
    // stage. Grouping and filtering on kernel results forces them into the scan stage: every
    // kernel must appear below the deepest exchange of the physical plan, i.e. on the workers.
    let worker_sql = format!(
        "SELECT ascii(word) AS cp, mask(word, 'U', 'l', '0', '_') AS masked, \
            to_json(from_json(jtxt, 'a INT, b STRING')) AS rt_json, count(*) AS n \
        FROM parquet.`{path}` \
        WHERE length(schema_of_json('{{\"c1\":1}}')) > id - 100 \
        GROUP BY ascii(word), mask(word, 'U', 'l', '0', '_'), to_json(from_json(jtxt, 'a INT, b STRING')) \
        ORDER BY cp, masked, rt_json"
    );
    let (worker_compiled, worker_emb) = run_embedded(&worker_sql, &[]).expect("embedded run");
    let (worker_dist, physical_plan) = cluster
        .execute_with_physical_plan(&worker_compiled, "json_ascii_mask_worker_stage")
        .await;
    let lines: Vec<&str> = physical_plan.lines().collect();
    let deepest_exchange = lines
        .iter()
        .rposition(|l| l.contains("ShuffleExchangeExec"))
        .unwrap_or_else(|| panic!("no exchange in plan:\n{physical_plan}"));
    for kernel in ["ascii", "mask", "from_json", "to_json", "schema_of_json"] {
        let name = format!("spark.{kernel}@{KERNEL_VERSION}(");
        let at = lines
            .iter()
            .position(|l| l.contains(&name))
            .unwrap_or_else(|| panic!("{name} missing from plan:\n{physical_plan}"));
        assert!(at > deepest_exchange, "{name} must run in the worker stage:\n{physical_plan}");
    }
    for c in 0..worker_emb[0].num_columns() {
        assert_eq!(
            col_display_values(&worker_emb, c),
            col_display_values(&worker_dist, c),
            "worker-stage column {c} mismatch between embedded and distributed"
        );
    }

    cluster.stop().await;
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 4. Live side-by-side stock Apache Spark 4.3.0 parity suite
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_window_ascii_mask_live_pyspark_4_3_0_parity_e2e() {
    use std::process::Command;
    use crate::pb::spark_connect_service_server::SparkConnectServiceServer;

    let python = std::env::var("GOOSE_PYSPARK_PYTHON").unwrap_or_else(|_| {
        "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into()
    });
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
                let _ = rx.await;
            })
            .await
            .expect("serve");
    });

    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/golden");
    let script = r#"
import sys
sys.path.insert(0, sys.argv[2])
import runner
import golden
from pyspark.sql import SparkSession as LocalSpark
from pyspark.sql.connect.session import SparkSession as ConnectSpark

local = (
    LocalSpark.builder.master("local[1]")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
remote = ConnectSpark.builder.remote(sys.argv[1]).create()


def strip_metadata(node):
    # Spark marks auto-generated aliases in field metadata, which the wire schema omits.
    if isinstance(node, dict):
        return {k: strip_metadata(v) for k, v in node.items() if k != "metadata"}
    if isinstance(node, list):
        return [strip_metadata(v) for v in node]
    return node


def error_identity(exc, is_local):
    if is_local:
        origin = getattr(exc, "_origin", None)
        cls = origin.getClass().getName() if origin is not None else type(exc).__name__
    else:
        cls = runner.wire_info(exc.__context__).reason
    get = lambda name: getattr(exc, name, lambda: None)()
    return ("error", cls, get("getCondition"), get("getSqlState"), get("getMessageParameters"))


def run(spark, query, is_local):
    try:
        df = spark.sql(query)
        schema = strip_metadata(df.schema.jsonValue())
        if is_local:
            seq = spark._jvm.org.apache.spark.sql.execution.HiveResult.hiveResultString(
                df._jdf.queryExecution().executedPlan())
            rows = [seq.apply(i) for i in range(seq.size())]
        else:
            table, exec_schema = df._to_table()
            assert exec_schema == df.schema
            rows = [
                "\t".join(golden.hive(v, f.dataType.simpleString()) for v, f in zip(row, exec_schema.fields))
                for row in runner.extract_arrow_table(table, exec_schema)
            ]
        return ("rows", schema, rows)
    except Exception as exc:
        return error_identity(exc, is_local)


values = errors = 0
try:
    for spark in (local, remote):
        spark.conf.set("spark.sql.ansi.enabled", "true")
        spark.conf.set("spark.sql.session.timeZone", "UTC")
    for query in sys.argv[3].splitlines():
        if not query.strip():
            continue
        if query.startswith("@conf "):
            key, value = query[6:].split("=", 1)
            local.conf.set(key, value)
            remote.conf.set(key, value)
            continue
        expected, actual = run(local, query, True), run(remote, query, False)
        assert expected == actual, f"Mismatch on {query}:\n  local ={expected}\n  remote={actual}"
        if expected[0] == "error":
            assert expected[2] is not None, f"Unclassified Spark error on {query}: {expected}"
            errors += 1
        else:
            values += 1
    print(f"LIVE_PYSPARK_PARITY_OK: {values} value + {errors} error queries matched 100%")
finally:
    local.stop()
    remote.stop()
"#;

    // One query per line; `@conf key=value` applies to both sessions from that line on.
    // Results over literals before year 1 are aliased: Goose names such literal columns
    // differently, which is outside what this test compares.
    // Each result is compared on the full schema JSON and Hive-rendered rows, or on the JVM
    // exception class, error condition, SQLSTATE and message parameters.
    let queries = r####"
SELECT to_json(named_struct('a', 1, 'b', 2))
SELECT to_json(named_struct('a', CAST(NULL AS INT), 'b', 1))
SELECT to_json(named_struct('a', CAST(NULL AS INT), 'b', 1), map('ignoreNullFields', 'false'))
SELECT to_json(named_struct('a', CAST(NULL AS INT), 'b', 1), map('pretty', 'true'))
SELECT to_json(array(named_struct('a', 1, 'b', 2), NULL))
SELECT to_json(map(named_struct('a', 'x', 'b', CAST(NULL AS INT)), 1))
SELECT to_json(map(DATE '1970-01-02', CAST(NULL AS INT)))
SELECT to_json(named_struct('d', CAST(0.0000001 AS DECIMAL(8, 7)), 'd2', CAST(1.2 AS DECIMAL(5, 2)), 'b', X'00FF'))
SELECT to_json(named_struct('f', CAST('NaN' AS DOUBLE), 'inf', CAST('Infinity' AS FLOAT), 'ninf', CAST('-Infinity' AS DOUBLE)))
SELECT to_json(named_struct('t', TIMESTAMP '2020-01-01 01:02:03.123456', 'n', TIMESTAMP_NTZ '2020-01-01 01:02:03'))
SELECT to_json(named_struct('time', to_timestamp('2015-08-26', 'yyyy-MM-dd')), map('timestampFormat', 'dd/MM/yyyy'))
SELECT to_json(NULL), to_json(raise_error('x'))
SELECT from_json('{"a":1, "b":"2"}', 'struct<a:int,b:string>')
SELECT from_json('{"a":1, "b":2}', 'map<string, int>')
SELECT from_json('{"c1":[1, 2, 3]}', schema_of_json('{"c1":[0]}'))
SELECT from_json('[1, 2, 3]', 'array<int>'), from_json('[1, "2", 3]', 'array<int>'), from_json('[1, 2, null]', 'array<int>')
SELECT from_json('{"a": 1}', 'array<struct<a:int>>'), from_json('[{"a":1},{"a":"2"}]', 'array<struct<a:int>>')
SELECT from_json('{"a":"2","b":3}', 'a INT, b INT'), from_json('null', 'a INT'), from_json('', 'a INT'), from_json('{"a":1', 'a INT')
SELECT from_json('{"x":1,"y":"2"}', 'map<string,int>'), from_json('null', 'map<string,int>')
SELECT from_json('{"d": "2012-12-15", "t": "2012-12-15 15:15:15"}', 'd date, t timestamp')
SELECT from_json('{"d": "02-29"}', 'd date', map('dateFormat', 'MM-dd')), from_json('{"t": "02-29"}', 't timestamp', map('timestampFormat', 'MM-dd'))
SELECT from_json('{"a": 255, "s": 1.20e+3, "ts": 1000}', 'a TINYINT, s STRING, ts TIMESTAMP'), hex(from_json('{"bin": "YQ=="}', 'bin BINARY').bin)
SELECT from_json('{}', 'd DATE', map('dateFormat', 'dd/MMMMM/yyyy')), from_json('{"d":null}', 'd DATE', map('dateFormat', 'dd/MMMMM/yyyy'))
SELECT from_json(raise_error('x'), 'a INT')
SELECT schema_of_json('{"c1":0, "c2":[1]}')
SELECT schema_of_json('{"c1":1}', map('primitivesAsString', 'true'))
SELECT schema_of_json('{"c1":01, "c2":0.1}', map('allowNumericLeadingZeros', 'true', 'prefersDecimal', 'true'))
SELECT schema_of_json('[1, 0.1]', map('prefersDecimal', 'true')), schema_of_json('{"a":"1.23"}', map('prefersDecimal', 'true'))
SELECT schema_of_json('{}'), schema_of_json('[]'), schema_of_json('null'), schema_of_json('{"a-b": 1, "select": 2}')
SELECT schema_of_json('{"time": "14:30:45"}'), IF(false, schema_of_json('{bad'), 'ok')
SELECT ascii('A'), ascii('§'), ascii('÷'), ascii('×10'), ascii('😃'), ascii(''), ascii(13), ascii(true), ascii(NULL)
SELECT mask('Abc-123'), mask('A', raise_error('bad')), mask('abc', '😃', '💥')
SELECT col1, MAX(col2) AS max_col2, ROW_NUMBER() OVER (ORDER BY MAX(col2)) AS rn FROM VALUES (1, 100), (2, 200) AS t(col1, col2) GROUP BY col1 ORDER BY max_col2 DESC
SELECT to_json()
SELECT to_json(42)
SELECT to_json(named_struct('a', 1), named_struct('mode', 'PERMISSIVE'))
SELECT to_json(named_struct('a', 1), map('mode', 1))
SELECT from_json()
SELECT from_json('{"a":1}', 1)
SELECT from_json('{"a":1}', 'a InvalidType')
SELECT from_json('{"a":1}', 'a INT', named_struct('mode', 'PERMISSIVE'))
SELECT from_json('{"a":1}', 'a INT', map('mode', 1))
SELECT from_json(1, 'a INT')
SELECT from_json('{}', 'INT')
SELECT from_json('{}', 'MAP<INT, STRING>')
SELECT from_json('{"d":"26/October/2015"}', 'd DATE', map('dateFormat', 'dd/MMMMM/yyyy'))
SELECT schema_of_json(NULL)
SELECT schema_of_json(CAST(NULL AS INT))
SELECT schema_of_json(42)
SELECT schema_of_json(CAST(id AS STRING)) FROM range(1)
SELECT mask(123)
SELECT mask('abc', 'ab', 1)
SELECT mask(NULL, 'ab')
SELECT ascii(raise_error('boom'))
SELECT SUM(col1) OVER () AS window_sum FROM VALUES (1, 2), (3, 4) AS t(col1, col2) GROUP BY col1, col2 + 1 ORDER BY SUM(col1), col2 + 1
SELECT col1, col2, SUM(col1) AS s, AVG(col2) AS a, MAX(SUM(col1)) OVER () AS ms FROM VALUES (1, 10), (2, 20) AS t(col1, col2) GROUP BY col1, col2 ORDER BY SUM(col1) + AVG(col2), col1, col2
SELECT to_json(from_json('{"a":[1,"x"],"z":99}', 'a ARRAY<INT>, z INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":[[1,"x"],[2]],"z":3}', 'a ARRAY<ARRAY<INT>>, z INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"m":{"k":"x","j":2},"z":3}', 'm MAP<STRING,INT>, z INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"s":{"a":"x","b":2},"z":3}', 's STRUCT<a:INT,b:INT>, z INT, _corrupt_record STRING'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":1,"a":"x"}', 'a INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":1,"a":null}', 'a INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":"x","a":2}', 'a INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":"x","b":2}', 'a INT, b INT, _corrupt_record STRING'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":1', 'a INT, _corrupt_record STRING'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"_corrupt_record":"user","a":1}', 'a INT, _corrupt_record STRING'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"s":{"_corrupt_record":"v"}}', 's STRUCT<_corrupt_record: STRING>'), map('ignoreNullFields','false'))
SELECT to_json(from_json('[{"a":1},{"a":"x"}]', 'ARRAY<STRUCT<a:INT>>'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"k":{"a":"x"},"j":{"a":2}}', 'MAP<STRING, STRUCT<a:INT>>'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":"x"}', 'a INT, bad STRING', map('columnNameOfCorruptRecord','bad')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":"x"}', '_corrupt_record STRING, a INT, _corrupt_record STRING'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"x":-0}', 'x DOUBLE')), to_json(from_json('{"x":-0}', 'x FLOAT'))
SELECT to_json(from_json('{"x":"NaN","y":"+INF","z":"-Infinity","w":"INF","v":"Infinity"}', 'x DOUBLE, y DOUBLE, z FLOAT, w DOUBLE, v FLOAT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"x":INF}', 'x DOUBLE, _corrupt_record STRING'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"x":"NaN"}', 'x DOUBLE', map('allowNonNumericNumbers','false')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":NaN,"b":[1,{"c":Infinity}],"d":1e400,"e":-INF}', 'a STRING, b STRING, d STRING, e STRING'))
SELECT to_json(from_json('{"a":1.000000059604644775390626,"b":1e40}', 'a FLOAT, b FLOAT'))
SELECT to_json(from_json('{"a":"1,234.5","b":" 1.5","c":"1.5 ","d":"1.005","e":1e2}', 'a DECIMAL(10,2), b DECIMAL(10,2), c DECIMAL(10,2), d DECIMAL(10,2), e DECIMAL(10,2)'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":"YQ==YQ==","b":"YQ","c":"","d":"Y Q = =","e":"YWI=","f":"-_8="}', 'a BINARY, b BINARY, c BINARY, d BINARY, e BINARY, f BINARY'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":"1","b":"-5","c":"2020-01","d":"2020-01-01T10:00","e":"x"}', 'a DATE, b DATE, c DATE, d DATE, e DATE'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"t":"2020-01-01T12:00:00Z","u":"2020-01-01T12:00:00"}', 't TIMESTAMP_NTZ, u TIMESTAMP_NTZ'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"t":"2020-01-01T12:00:00","u":"2020-01-01T12:00:00Z"}', 't TIMESTAMP_NTZ, u TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd''T''HH:mm:ss[XXX]')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{a-b:1, @x:2, c#:3}', '`a-b` INT, `@x` INT, `c#` INT', map('allowUnquotedFieldNames','true')))
SELECT to_json(from_json('{"a":1,"b":2}', 'a VOID, b INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"t":1,"u":"2020-01-01 00:00:00GMT+01:00"}', 't TIMESTAMP, u TIMESTAMP'))
SELECT to_json(from_json('{"a":1 /* c */}', 'a INT', map('allowComments','false','ALLOWCOMMENTS','true')))
SELECT to_json(from_json('{"a":1}', concat('a ', 'INT')))
SELECT to_json(from_json(CAST(NULL AS STRING), 'a INT', map('mode','DROPMALFORMED'))) IS NULL, to_json(from_json(CAST(NULL AS STRING), 'a INT', map('timeZone','Not/A_Zone'))) IS NULL
SELECT to_json(named_struct('a', array(named_struct('b', 1, 'c', array(1,2)), named_struct('b', 2, 'c', array())), 'm', map('k', named_struct('x', 1))), map('pretty','true'))
SELECT to_json(array(array(named_struct('a',1)), array()), map('pretty','true'))
SELECT to_json(array(map('a', 1), map()), map('pretty','true'))
SELECT to_json(named_struct('d', date '2021-10-11'), map('dateFormat','yyyy/MM/dd', 'timestampFormat', 'yyyy'))
SELECT to_json(CAST(NULL AS STRUCT<a: INT>), map('timeZone','Not/A_Zone')) IS NULL
SELECT mask('Abc', upper('s')), mask('Abc-1', 'X', concat('y'), lower('D'))
SELECT schema_of_json(''), schema_of_json('{"a":1,"a":"x"}'), schema_of_json('[{"a":1},{"A":2}]'), schema_of_json('[{"a":1},{"b":"x"}]')
SELECT schema_of_json('[[1],["a"]]'), schema_of_json('[1, 1.5, "s"]'), schema_of_json('[{"a":[]},{"a":[1]}]'), schema_of_json('{"a":null}')
SELECT schema_of_json('{"a":null,"b":[],"c":{}}', map('dropFieldIfAllNull','true')), schema_of_json('[{}]'), schema_of_json('[null]', map('dropFieldIfAllNull','true'))
SELECT schema_of_json('{"a":"1,234.5","b":"abc","c":"1e5"}', map('prefersDecimal','true')), schema_of_json('{"a":"1.5"}', map('prefersDecimal','true','primitivesAsString','true'))
SELECT schema_of_json('{"a":1.5,"b":123456789012345678901234567890123456789.5,"c":92233720368547758070}', map('prefersDecimal','true'))
SELECT schema_of_json('{"a":NaN,"b":Infinity,"c":1e400}'), schema_of_json('{"é":1,"z":2,"A":3}')
SELECT from_json('{"a":1}', 'a INT', map('mode','DROPMALFORMED'))
SELECT from_json('{"a":1}', 'a INT', map('timeZone','Not/A_Zone'))
SELECT from_json('{"a":1}', 'a INT', map('timeZone','Not/A_Zone','mode','DROPMALFORMED'))
SELECT from_json('{"a":1}', 'a INT, _corrupt_record INT')
SELECT from_json('{"a":1}', 'a INT, _corrupt_record INT', map('mode','DROPMALFORMED'))
SELECT from_json(1, 'a INT', map('allowComments','bogus'))
SELECT from_json('{}', 'a INT', map('explodeEmbeddedArray', 'true'))
SELECT from_json('{"a":1}', 'a INT', map('a','1','a','2'))
SELECT from_json('{"a":1}', 'a INT b')
SELECT from_json('{"a":1}', '')
SELECT from_json('{"a":1}', 'bogus')
SELECT from_json('{"a":1}', 'ARRAY<bogus>')
SELECT from_json('{"a":1}', 'a STRUCT<b: bogus>')
SELECT to_json(named_struct('a', 1), map('timeZone','Not/A_Zone'))
SELECT to_json(array(1), map('dateFormat','dd/MMMMM/yyyy'))
SELECT to_json(array(1), map('timestampNTZFormat','dd/MMMMM/yyyy'))
SELECT to_json(array(1), map('timestampNTZFormat','dd/MMMMM/yyyy', 'timestampFormat', 'dd/MMMMM/yyyy'))
SELECT schema_of_json('{"a":1e5}', map('prefersDecimal','true'))
SELECT schema_of_json(a) FROM VALUES (1) t(a)
SELECT ascii(array(1))
SELECT ascii(map(1,2))
SELECT ascii(named_struct('a',1))
SELECT to_json(from_json('{"a":1 /* c */}', 'a INT', map('allowComments','false','allowComments','true')))
SELECT from_json('{"a":[1,"x",3],"b":5}', 'a ARRAY<INT>, b INT')
SELECT from_json('{"m":{"x":"bad","b":7},"b":5}', 'm MAP<STRING,INT>, b INT')
SELECT from_json('[{"a":[1,"x"],"b":2}]', 'ARRAY<STRUCT<a:ARRAY<INT>,b:INT>>')
SELECT from_json('{"a":{"x":"bad","z":99},"z":3}', 'a MAP<STRING,INT>, z INT, _corrupt_record STRING')
SELECT from_json('{"a":[1,"bad",2],"z":3}', 'a ARRAY<INT>, z INT')
SELECT from_json('{"a":[{"x":"bad","y":1},{"x":2}],"z":3}', 'a ARRAY<STRUCT<x:INT,y:INT>>, z INT, _corrupt_record STRING')
SELECT from_json('{"a":{"k":{"x":"bad","y":1}},"z":3}', 'a MAP<STRING,STRUCT<x:INT,y:INT>>, z INT, _corrupt_record STRING')
SELECT from_json('[1,"x",3]', 'ARRAY<INT>')
SELECT from_json('[[1,"x"],[3]]', 'ARRAY<ARRAY<INT>>')
SELECT from_json('{"k":[1,"x"],"j":[2]}', 'MAP<STRING,ARRAY<INT>>')
SELECT from_json('{"a":[1,"x",3', 'a ARRAY<INT>, b INT, _corrupt_record STRING')
SELECT from_json('{"a":[1,"x",3],"b":5', 'a ARRAY<INT>, b INT, _corrupt_record STRING')
SELECT from_json('{"a":1,"a":"x"}', 'a INT')
SELECT from_json('{"a":"x","a":1}', 'a INT')
SELECT from_json('{"a":1,"_corrupt_record":"zzz"}', 'a INT, _corrupt_record STRING')
SELECT from_json('{"s":{"i":"x"}}', 's STRUCT<i:INT>, _corrupt_record STRING')
SELECT from_json('{"a":{"x":"bad","y":2},"z":3}', 'a STRUCT<x:INT,y:INT>, z INT, _corrupt_record STRING')
SELECT from_json('{"a":1,"a":"bad"}', 'a INT, _corrupt_record STRING')
SELECT from_json('{"a":1,"cr":"zzz","b":"x"}', 'a INT, b INT, cr STRING', map('columnNameOfCorruptRecord','cr'))
SELECT from_json('{"a":"x"}', 'a INT, _corrupt_record STRING')
SELECT from_json('{"a":1', 'a INT, _corrupt_record STRING')
SELECT from_json('[1]', 'a INT, _corrupt_record STRING')
SELECT from_json('null', 'a INT, _corrupt_record STRING')
SELECT from_json('{"a":{"_corrupt_record":"in","x":"bad"}}', 'a STRUCT<x:INT,_corrupt_record:STRING>, _corrupt_record STRING')
SELECT from_json('{"a":{"_corrupt_record":"in","x":1}}', 'a STRUCT<x:INT,_corrupt_record:STRING>')
SELECT from_json('[{"a":"x","b":1}]', 'ARRAY<STRUCT<a:INT,b:INT,_corrupt_record:STRING>>')
SELECT from_json('{"a":"x","b":1}', 'ARRAY<STRUCT<a:INT,b:INT,_corrupt_record:STRING>>')
SELECT from_json('{"a":1}', '_corrupt_record STRING')
SELECT from_json('{"a":[1,"x"]}', 'a ARRAY<INT>, _corrupt_record STRING')
SELECT from_json('{"A":1,"a":2}', 'a INT')
SELECT from_json('{"d":INF}', 'd DOUBLE')
SELECT from_json('{"d":+INF}', 'd DOUBLE')
SELECT from_json('{"d":-INF}', 'd DOUBLE')
SELECT from_json('{"d":Infinity}', 'd DOUBLE')
SELECT from_json('{"d":+Infinity}', 'd DOUBLE')
SELECT from_json('{"s":NaN}', 's STRING')
SELECT from_json('{"d":"NaN"}', 'd DOUBLE', map('allowNonNumericNumbers','false'))
SELECT from_json('{"d":"NaN","e":"Infinity","f":"-Infinity","g":"+Infinity"}', 'd DOUBLE, e DOUBLE, f DOUBLE, g DOUBLE')
SELECT from_json('{"d":"INF","e":"+INF","f":"-INF"}', 'd DOUBLE, e DOUBLE, f DOUBLE')
SELECT from_json('{"d":"NaN","e":"Infinity","f":"-INF"}', 'd FLOAT, e FLOAT, f FLOAT')
SELECT from_json('{"d":"1.5"}', 'd DOUBLE')
SELECT hex(from_json('{"b":"YQ"}', 'b BINARY').b), hex(from_json('{"b":"YQ=="}', 'b BINARY').b), hex(from_json('{"b":"YWI"}', 'b BINARY').b), hex(from_json('{"b":"Y Q = ="}', 'b BINARY').b), hex(from_json('{"b":""}', 'b BINARY').b), hex(from_json('{"b":"YQ=a"}', 'b BINARY').b), hex(from_json('{"b":"-_8="}', 'b BINARY').b), hex(from_json('{"b":"YQ==YQ=="}', 'b BINARY').b), hex(from_json('{"b":"Y\\nQ=="}', 'b BINARY').b)
SELECT from_json('{"a":1,"b":null}', 'a VOID, b VOID')
SELECT from_json('{1:1,a-b:2}', '`1` INT, `a-b` INT', map('allowUnquotedFieldNames','true'))
SELECT from_json('{a.b:1, é:2, a b:3}', '`a.b` INT, `é` INT', map('allowUnquotedFieldNames','true'))
SELECT from_json('{"s":[1,"a",NaN,1e500]}', 's STRING')
SELECT from_json('{"s":[1,"a",-Infinity,+INF,1e400,-1e400,1.0,1e2,100000000000000000000,0.1e-2, 1E+2]}', 's STRING')
SELECT from_json('{"s":{"a":1.50,"b":[true,null],"c":"é\\n"}}', 's STRING')
SELECT from_json('{"s":12345678901234567890123}', 's STRING'), from_json('{"s":1.0E10}', 's STRING'), from_json('{"s":123456789.123456789123}', 's STRING'), from_json('{"s":-0.0}', 's STRING'), from_json('{"s":-0}', 's STRING')
SELECT from_json('{"a":"1,234.50","b":" 1.2 "}', 'a DECIMAL(6,2), b DECIMAL(5,2)')
SELECT from_json('{"a":"1.5","b":"1e2","c":"","d":"1.555","e":"abc","f":"+1.5","g":"１"}', 'a DECIMAL(5,2), b DECIMAL(5,2), c DECIMAL(5,2), d DECIMAL(5,2), e DECIMAL(5,2), f DECIMAL(5,2), g DECIMAL(5,2)')
SELECT from_json('{"a":1.555,"b":123456.7,"c":1e2,"d":1}', 'a DECIMAL(5,2), b DECIMAL(5,2), c DECIMAL(5,2), d DECIMAL(5,2)')
SELECT from_json('{"t":"2020-01-01T12:00:00Z"}', 't TIMESTAMP_NTZ')
SELECT from_json('{"t":"2020-01-01T12:00:00"}', 't TIMESTAMP_NTZ'), from_json('{"t":"2020-01-01 12:00:00+01:00"}', 't TIMESTAMP_NTZ'), from_json('{"t":"2020-01-01"}', 't TIMESTAMP_NTZ'), from_json('{"t":"2020-01-01T12:00:00.123456"}', 't TIMESTAMP_NTZ')
SELECT from_json('{"t":"2020-01-01T12:00:00"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd''T''HH:mm:ss[XXX]')), from_json('{"t":"2020-01-01T12:00:00Z"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd''T''HH:mm:ss[XXX]'))
SELECT from_json('{"t":"2020-01-01T12:00:00Z"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat', 'yyyy-MM-dd''T''HH:mm:ssXXX'))
SELECT from_json('{"t":"2020-01-01"}', 't TIMESTAMP'), from_json('{"t":"2020-01-01T10:00:00+02:00"}', 't TIMESTAMP'), from_json('{"t":" 2020-01-01 10:00:00 "}', 't TIMESTAMP'), from_json('{"t":"2020"}', 't TIMESTAMP'), from_json('{"t":"1"}', 't TIMESTAMP'), from_json('{"t":"abc"}', 't TIMESTAMP'), from_json('{"t":"2020-01-01 10:00:00 UTC"}', 't TIMESTAMP')
SELECT to_json(array(timestamp '2098-07-01 12:00:00'), map('timeZone','America/Los_Angeles'))
SELECT to_json(array(named_struct('a',1)), map('pretty','true'))
SELECT to_json(named_struct('a', named_struct('b', named_struct('c', 1))), map('pretty','true'))
SELECT to_json(map('k', array(named_struct('x', 1))), map('pretty','true'))
SELECT to_json(array(1), map('timestampFormat','dd/MMMMM/yyyy'))
SELECT to_json(array(1), map('dateFormat','yyyy-MM-dd Q'))
SELECT IF(false, to_json(array(1), map('timeZone','bad_zone')), 'ok')
SELECT to_json(array(1), map('timeZone','bad_zone'))
SELECT to_json(array(timestamp '2020-01-01 00:00:00'), map('timeZone','bad_zone'))
SELECT from_json(NULL, 'a INT', map('mode','DROPMALFORMED'))
SELECT from_json(CAST(NULL AS STRING), 'a INT', map('mode','DROPMALFORMED'))
SELECT from_json(1, 'a INT', map('mode','DROPMALFORMED'))
SELECT IF(false, from_json('{"a":1}', 'a INT', map('mode','DROPMALFORMED')), NULL)
SELECT from_json('{"a":1}', 'a INT', map('mode','bogus'))
SELECT from_json(CAST(NULL AS STRING), '_corrupt_record INT')
SELECT from_json('{}', '_corrupt_record INT')
SELECT from_json('{"a":1}', 'a INT', map('timeZone','bad_zone'))
SELECT IF(false, from_json('{"a":1}', 'a INT', map('timeZone','bad_zone')), NULL)
SELECT from_json('{a:1}', 'a INT', map('allowUnquotedFieldNames','false','ALLOWUNQUOTEDFIELDNAMES','true'))
SELECT from_json('{a:1}', 'a INT', map('allowUnquotedFieldNames','true','allowUnquotedFieldNames','false'))
SELECT from_json('{a:1}', 'a INT', map('allowUnquotedFieldNames','false','allowUnquotedFieldNames','true'))
SELECT from_json('{"a":1}', 'a INT', map('explodeEmbeddedArray','true'))
SELECT from_json('{"a":1}', concat('a ','INT'))
SELECT mask('Abc', upper('s'))
SELECT from_json('{}', 'bogus')
SELECT from_json('{"a":1}', 'a INT,')
SELECT schema_of_json(a) FROM VALUES ('x') t(a)
SELECT schema_of_json('["",1]'), schema_of_json('{"a":{}}'), schema_of_json('{"a":1,"a":"x"}')
SELECT schema_of_json('{"a":1,"a":"s"}'), schema_of_json('[{"a":1},{"A":2}]'), schema_of_json('{"a":{},"":9,"b":[{}],"k":1}')
SELECT schema_of_json('{"a":[],"b":{"c":null},"d":"","e":[null],"f":8}', map('dropFieldIfAllNull','true'))
SELECT schema_of_json('{"a":[],"b":{"c":null},"d":"","e":[null],"f":8}')
SELECT schema_of_json('{"a":"0.05"}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":"0.01","y":"1,234.50"}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":1e3}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":"1E3"}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":1.0e3}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":0.05}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":1.5e1}', map('prefersDecimal','true')), schema_of_json('{"x":12.5e1}', map('prefersDecimal','true')), schema_of_json('{"x":1.5e-3}', map('prefersDecimal','true')), schema_of_json('{"x":0.0}', map('prefersDecimal','true')), schema_of_json('{"x":-1.50}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":" 1.5"}', map('prefersDecimal','true')), schema_of_json('{"x":"1.5"}', map('prefersDecimal','true')), schema_of_json('{"x":"1"}', map('prefersDecimal','true')), schema_of_json('{"x":"abc"}', map('prefersDecimal','true')), schema_of_json('{"x":"+1.5"}', map('prefersDecimal','true')), schema_of_json('{"x":"-.5"}', map('prefersDecimal','true')), schema_of_json('{"x":"1."}', map('prefersDecimal','true')), schema_of_json('{"x":","}', map('prefersDecimal','true')), schema_of_json('{"x":"1e-3"}', map('prefersDecimal','true')), schema_of_json('{"x":"0"}', map('prefersDecimal','true')), schema_of_json('{"x":"0.0"}', map('prefersDecimal','true')), schema_of_json('{"x":"00.50"}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":"123456789012345678901234567890123456789"}', map('prefersDecimal','true')), schema_of_json('{"x":"1.0000000000000000000000000000000000000001"}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":1.0000000000000000000000000000000000000001}', map('prefersDecimal','true')), schema_of_json('{"x":123456789012345678901234567890123456789.5}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":12345678901234567890}'), schema_of_json('{"x":123456789012345678901234567890123456789}'), schema_of_json('{"x":-9223372036854775808}'), schema_of_json('{"x":9223372036854775808}')
SELECT schema_of_json('[1, 12345678901234567890]'), schema_of_json('[1.5, 12345678901234567890]'), schema_of_json('[12345678901234567890, "a"]'), schema_of_json('[true, 1]'), schema_of_json('[{"a":1}, [1]]'), schema_of_json('[{"a":1}, 1]'), schema_of_json('[[1],[1.5]]'), schema_of_json('[[1],["a"]]'), schema_of_json('[{"a":1},{"b":"x"},{"a":1.5}]')
SELECT schema_of_json('[null]'), schema_of_json('[[]]'), schema_of_json('[{}]'), schema_of_json('{"a":[{}]}'), schema_of_json('{"a":[[]]}'), schema_of_json('{"a":null}'), schema_of_json('{"a":[null, {}]}'), schema_of_json('{"a":{"b":{}}}'), schema_of_json('[[{}]]'), schema_of_json('{"a":{"b":null}}'), schema_of_json('{"a":""}'), schema_of_json('""'), schema_of_json('[""]')
SELECT schema_of_json('[null]', map('dropFieldIfAllNull','true')), schema_of_json('[[]]', map('dropFieldIfAllNull','true')), schema_of_json('{"a":null}', map('dropFieldIfAllNull','true')), schema_of_json('{"a":[[null]], "b":1}', map('dropFieldIfAllNull','true')), schema_of_json('{"a":{"b":null}}', map('dropFieldIfAllNull','true')), schema_of_json('null', map('dropFieldIfAllNull','true')), schema_of_json('[{"a":null},{"a":1}]', map('dropFieldIfAllNull','true')), schema_of_json('{"a":[{"b":null}],"c":1}', map('dropFieldIfAllNull','true')), schema_of_json('[]', map('dropFieldIfAllNull','true'))
SELECT schema_of_json('{"":1}'), schema_of_json('{"":1,"a":2}'), schema_of_json('{"a":{"":1}}'), schema_of_json('[{"":1}]')
SELECT schema_of_json('{"b":1,"a":2,"B":3,"é":4,"a":5.5,"a":true}')
SELECT schema_of_json('[{"a":1,"a":"x"},{"a":true}]'), schema_of_json('[{"a":1},{"a":"x","a":2.5}]'), schema_of_json('[{"a":1,"a":2},{"a":"x","a":2.5}]')
SELECT schema_of_json('{"a":NaN,"b":Infinity,"c":-Infinity,"d":+INF}'), schema_of_json('{"a":"NaN"}')
SELECT schema_of_json('{"a":1.0,"b":1e2,"c":1E-2}'), schema_of_json('1'), schema_of_json('"a"'), schema_of_json('true'), schema_of_json('1.5')
SELECT schema_of_json('{"a":1} {"b":2}'), schema_of_json('{"a":1} xyz'), schema_of_json('[1] ]')
SELECT schema_of_json('')
SELECT schema_of_json('   ')
SELECT schema_of_json('{"a":"x"}', map('primitivesAsString','true','prefersDecimal','true')), schema_of_json('{"a":"1.5","b":true}', map('primitivesAsString','true','prefersDecimal','true'))
SELECT schema_of_json('{"a b":1,"c`d":2,"1a":3,"_x":4,"a.b":5}')
SELECT schema_of_json('{"x":"1e3"}', map('prefersDecimal','true'))
SELECT schema_of_json('{"x":"1e-3"}', map('prefersDecimal','true')), schema_of_json('{"x":"1.5e1"}', map('prefersDecimal','true')), schema_of_json('{"x":"1,5"}', map('prefersDecimal','true')), schema_of_json('{"x":"NaN"}', map('prefersDecimal','true'))
SELECT schema_of_json('[1.5, "2.5"]', map('prefersDecimal','true')), schema_of_json('[0.05, 1]', map('prefersDecimal','true')), schema_of_json('[0.05, 1.5]', map('prefersDecimal','true'))
SELECT from_json('{"a":{}}', schema_of_json('{"a":{}}'))
SELECT from_json('["",1]', schema_of_json('["",1]'))
SELECT to_json(from_json('[1,2]', 'ARRAY<VOID>'))
SELECT size(from_json('[1,2]', 'ARRAY<VOID>'))
SELECT from_json('{"a":[[1,"x"],[2]],"z":3}', 'a ARRAY<ARRAY<INT>>, z INT')
SELECT from_json('{"a":[[1,"x"]],"z":3}', 'a ARRAY<ARRAY<INT>>, z INT')
SELECT from_json('{"a":[1,"x"],"z":3}', 'a ARRAY<INT>, z INT')
SELECT from_json('{"a":[[1,"x"],2],"z":3}', 'a ARRAY<ARRAY<INT>>, z INT')
SELECT from_json('{"a":[["x"],[2]],"z":3}', 'a ARRAY<ARRAY<INT>>, z INT')
SELECT from_json('{"x":-0}', 'x DOUBLE'), from_json('{"x":-0}', 'x FLOAT')
SELECT from_json('{"d":"1"}', 'd DATE'), from_json('{"d":"-5"}', 'd DATE'), from_json('{"d":"2020"}', 'd DATE'), from_json('{"d":"2020-01"}', 'd DATE'), from_json('{"d":"2020-01-01T10:00"}', 'd DATE'), from_json('{"d":" 2020-01-01 "}', 'd DATE')
SELECT to_json(from_json('{"t":"2020-01-01T00:00:00"}', 't TIMESTAMP_NTZ, _corrupt_record STRING', map('timestampNTZFormat','YYYY-MM-dd''T''HH:mm:ss')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"d":"2020-01-01"}', 'd DATE, _corrupt_record STRING', map('dateFormat','yyyy-MM-dd B')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"d":"2020-01-01","a":1}', 'd TIMESTAMP, a INT, _corrupt_record STRING', map('timestampFormat','yyyy-MM-dd q')), map('ignoreNullFields','false'))
SELECT to_json(from_json('[{"t":"2020-01-01","a":1}]', 'ARRAY<STRUCT<t: TIMESTAMP_NTZ, a: INT>>', map('timestampNTZFormat','yyyyyyyyyyy-MM-dd')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"d":null,"a":1}', 'd DATE, a INT', map('dateFormat','yyyy-MM-dd B')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"a":9223372586610589697,"b":-9223372586610589697,"c":18446744073709551616}', 'a FLOAT, b FLOAT, c DOUBLE'))
SELECT schema_of_json('{"a":"héllo","b":"1.5","c":"é1"}', map('prefersDecimal','true'))
SELECT to_json(from_json('{"d":"héllo","a":1}', 'd DATE, a INT'), map('ignoreNullFields','false'))
SELECT from_json('{"d":"2020-01-01"}', 'd DATE', map('dateFormat','yyyyyyyyyyy-MM-dd'))
SELECT from_json('{"d":"2020-01-01","a":1}', 'd DATE, a INT', map('dateFormat','yyyy-MM-dd N')), from_json('{"t":"2020-01-01","a":1}', 't TIMESTAMP_NTZ, a INT', map('timestampNTZFormat','yyyy-MM-dd w'))
SELECT from_json('{}', 'foo<int>')
SELECT from_json('{}', 'foo<')
SELECT from_json('{}', 'int<int>')
SELECT from_json('{}', 'struct<a:foo>')
SELECT schema_of_json(mask(CAST(NULL AS STRING)))
SELECT schema_of_json(IF(true, CAST(NULL AS STRING), 'a'))
SELECT to_json(from_json('{"t":"2098-07-01 12:00:00","u":"2098-07-01 12:00:00 America/Los_Angeles"}', 't TIMESTAMP, u TIMESTAMP', map('timeZone','America/Los_Angeles')), map('timeZone','UTC'))
SELECT to_json(from_json('{"t":"2100-07-01 12:00:00","u":"2100-07-01 12:00:00+08:00","v":"2100-07-01 12:00:00 UTC"}', 't TIMESTAMP, u TIMESTAMP, v TIMESTAMP'))
SELECT to_json(from_json('{"t":"2100-07-01 12:00:00-07:00","n":"2100-07-01 12:00:00"}', 't TIMESTAMP, n TIMESTAMP_NTZ', map('timeZone','America/Los_Angeles')), map('timeZone','UTC'))
SELECT to_json(from_json('{"t":"2100/07/01 12:00 +0100"}', 't TIMESTAMP', map('timeZone','America/Los_Angeles','timestampFormat','yyyy/MM/dd HH:mm Z')), map('timeZone','UTC'))
SELECT to_json(from_json('{"t":"2098/07/01 12:00"}', 't TIMESTAMP', map('timeZone','America/Los_Angeles','timestampFormat','yyyy/MM/dd HH:mm')), map('timeZone','UTC'))
SELECT to_json(from_json('{"d":"2100-07-01"}', 'd DATE', map('timeZone','America/Los_Angeles','dateFormat','yyyy-MM-dd')))
SELECT to_json(from_json('{"t":"2024-07-01 12:00 +0100"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HH:mm Z')))
SELECT to_json(from_json('{"t":"2024-07-01 12:00 America/New_York"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HH:mm VV')))
SELECT from_json('{"s":{"😀":"é😀\u00e9\ud83d\ude00"}}', 's STRING').s
SELECT to_json(named_struct('s', '😀é')), to_json(map('😀', 1)), to_json(array('😀'))
SELECT to_json(named_struct('s', '😀é'), map('writeNonAsciiCharacterAsCodePoint','true'))
SELECT to_json(from_json('{"😀":1}', '`😀` INT'))
SELECT schema_of_json('{"😀":"😀"}')
SELECT schema_of_json('[{"é":1},{"É":2}]')
SELECT schema_of_json('[{"k":1},{"K":2}]')
SELECT to_json(from_json('{"d":"300000-01-01"}', 'd DATE', map('dateFormat','yyyyyy-MM-dd')))
SELECT to_json(from_json('{"d":"+300000-01-01"}', 'd DATE'))
SELECT to_json(array(date '-0001-01-01'), map('dateFormat','yy-MM-dd')) AS v
SELECT to_json(array(date '-0001-01-01'), map('dateFormat','yyyy-MM-dd G')) AS v
SELECT to_json(array(date '0000-01-01', date '-0100-03-04'), map('dateFormat','yy/yyy/yyyyy')) AS v
SELECT to_json(array(timestamp '-0001-01-01 00:00:00'), map('timestampFormat','yy-MM-dd')) AS v
SELECT to_json(array(timestamp_ntz '-0001-01-01 00:00:00'), map('timestampNTZFormat','yy-MM-dd')) AS v
SELECT date_format(date '-0001-01-01', 'yy-MM-dd') AS a, date_format(date '-0001-01-01', 'yyyy') AS b, date_format(date '-0001-01-01', 'y') AS c
SELECT to_json(from_json('{"m":{"k":"26/October/2015"},"a":1}', 'm MAP<STRING, DATE>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"m":{"k":["26/October/2015"]},"a":1}', 'm MAP<STRING, ARRAY<DATE>>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"m":[{"k":"26/October/2015"}],"a":1}', 'm ARRAY<MAP<STRING, DATE>>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"m":{"k":"26/October/2015"},"a":1}', 'm MAP<STRING, TIMESTAMP>, a INT, _corrupt_record STRING', map('timestampFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(array(1), map('timeFormat','HH:mm'))
SELECT to_json(array(1), map('timeFormat','yyyy-MM-dd'))
SELECT schema_of_json(coalesce('[1]', 'b'))
SELECT schema_of_json('{"a":1e2147483648}')
SELECT schema_of_json('{"a":"1e2147483648"}', map('prefersDecimal','true'))
SELECT mask('Abc', coalesce('s','b'))
SELECT mask('Abc', if(true,'s','b'))
SELECT mask('Abc', CASE WHEN true THEN 's' ELSE 'b' END)
SELECT to_json(named_struct('a',1), map('pretty', nvl('true','x')))
SELECT nullif('s','b'), nvl('s','b'), nvl2('s','b','c'), ifnull('s','b')
SELECT to_json(from_json('{"d":"5000000-01-01"}', 'd DATE', map('dateFormat','yyyyyyy-MM-dd')))
SELECT to_json(from_json('{"m":["26/October/2015"],"a":1}', 'm ARRAY<DATE>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"m":{"d":"26/October/2015"},"a":1}', 'm STRUCT<d: DATE>, a INT, _corrupt_record STRING', map('dateFormat','dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(array(1), map('timeFormat','B'))
SELECT to_json(array(1), map('timeFormat','YYYY'))
SELECT to_json(array(1), map('timeFormat','HH:mm:ss.SSSSSSSSSS'))
SELECT to_json(array(1), map('timeZone',' UTC '))
SELECT from_json('{"a":1}', 'a INT', map('timeZone',' UTC '))
SELECT to_json(array(1), map('timeZone','UTC '))
SELECT mask('Abc', nullif('s', 'b'))
SELECT schema_of_json(nullif('a', 'b'))
SELECT schema_of_json(nullif('a', 'a'))
SELECT from_json('{"a":1}', nullif('a INT', 'b'))
SELECT mask('Abc', nvl('s','b'))
SELECT mask('Abc', nvl2('s','b','c'))
SELECT mask('Abc', ifnull('s','b'))
SELECT mask('Abc', CAST(nullifzero(5) AS STRING))
SELECT mask('Abc', CAST(zeroifnull(5) AS STRING))
SELECT mask('Abc', concat(nullif('s','b')))
SELECT mask('Abc', upper(nvl('s','b')))
SELECT from_json('{"a":1}', nvl('a INT', 'b'))
SELECT schema_of_json(nvl('[1]','b'))
SELECT schema_of_json('{"a":1e2147483647}', map('prefersDecimal','true'))
SELECT from_json('{"value":1}', 'value INT', map('columnNameOfCorruptRecord','value'))
SELECT from_json('{"s":["😀"]}', 's STRING').s, length(from_json('{"s":["😀"]}', 's STRING').s)
SELECT from_json('{"s":"😀"}', 's STRING').s, from_json('{"s":["é","€","\u0001","\u007f","\u0080","\u2028"]}', 's STRING').s
SELECT from_json('[1]', 'ARRAY<INT>', map('columnNameOfCorruptRecord','VALUE'))
SELECT from_json('[1]', 'ARRAY<INT>', map('columnNameOfCorruptRecord','other'))
SELECT from_json('{"value":"x"}', 'value STRING', map('columnNameOfCorruptRecord','value'))
SELECT to_json(from_json('{"k":"26/October/2015"}', 'MAP<STRING, DATE>', map('dateFormat','dd/MMMMM/yyyy')))
SELECT from_json('{"a":1}', 'a INT', map('timeFormat','B'))
SELECT from_json('{"a":1}', schema_of_json(concat('{"a"', ':1}')))
SELECT from_json('{"a":1}', schema_of_json(upper('{"a":1}')))
SELECT from_json('{"a":1}', coalesce('a INT', 'b'))
SELECT from_json('{"a":1}', 'a INT', map('mode', nvl('PERMISSIVE','x')))
SELECT mask('Abc', CAST(5 AS STRING))
SELECT schema_of_json('{"a":1.5e-40}', map('prefersDecimal','true'))
SELECT schema_of_json('{"a":123456789012345678901234567890123456789012}', map('prefersDecimal','true'))
SELECT schema_of_json('{"é":1,"z":2}')
SELECT schema_of_json('{"😀":1,"𝒜":2}'), schema_of_json('[{"𝐀":1},{"𝐚":2}]')
SELECT to_json(from_json('{"d":"-300000-01-01","e":"-002024-01-01","f":"002024-01-01"}', 'd DATE, e DATE, f DATE', map('dateFormat','yyyyyy-MM-dd')))
SELECT to_json(from_json('{"d":"+12024-01-01","e":"-2024-01-01","f":"12024-01-01","g":"+2024-01-01"}', 'd DATE, e DATE, f DATE, g DATE', map('dateFormat','yyyy-MM-dd')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"d":"+1000000-01-01","e":"1000000-01-01","f":"+300000-01-01"}', 'd DATE, e DATE, f DATE'), map('ignoreNullFields','false'))
SELECT to_json(array(date '2024-07-01'), map('dateFormat','yyyy-MM-dd[ G]'))
SELECT to_json(from_json('{"t":"2024-07-01 12:00 +01:00"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HH:mm XXX')))
SELECT to_json(from_json('{"m":{"x":0,"k":{"d":"2015-10-26"}},"a":1}', 'm MAP<STRING, STRUCT<d: DATE>>, a INT'), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"m":{"x":0,"k":["26/October/2015"]},"a":1}', 'm MAP<STRING, ARRAY<DATE>>, a INT', map('dateFormat', 'dd/MMMMM/yyyy')), map('ignoreNullFields','false'))
SELECT to_json(from_json('{"s":{"m":{"k":1}},"d":"2015"}', 's STRUCT<m: MAP<STRING, INT>>, d DATE, _corrupt_record STRING', map('dateFormat', 'yyyy')), map('ignoreNullFields','false'))
SELECT from_json('{"s":"\\uD800"}', 's STRING').s, from_json('{"s":["\\uD83D\\uDE00"]}', 's STRING').s
SELECT to_json(from_json('{"a":{"\\uD800":1},"b":2}', 'b INT')), schema_of_json('{"a":"\\uD800"}')
SELECT to_json(from_json('{"d":"20241301","e":"20241201"}', 'd DATE, e DATE', map('dateFormat','yyyyMMdd')))
SELECT to_json(from_json('{"d":"1000000-01-01"}', 'd DATE', map('dateFormat','yyyyyy-MM-dd'))), to_json(from_json('{"d":"1000001"}', 'd DATE', map('dateFormat','yyyyyy[M]')))
SELECT to_json(from_json('{"d":"+0002024-01-01"}', 'd DATE', map('dateFormat','y-MM-dd'))), to_json(from_json('{"d":"2024130112"}', 'd DATE', map('dateFormat','yyyyMMdd')))
SELECT schema_of_json(to_json(named_struct('a', 1), map('dateFormat', nvl('yyyy','MM'))))
SELECT to_json(from_json('{"t":"0020241"}', 't TIMESTAMP', map('timestampFormat','yyyyyyS'))), to_json(from_json('{"t":"0020241"}', 't TIMESTAMP_NTZ', map('timestampNTZFormat','yyyyyyS')))
SELECT to_json(from_json('{"t":"2024-01-01 123"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd HS'))), to_json(from_json('{"t":"2024123"}', 't TIMESTAMP', map('timestampFormat','yyyySSS')))
SELECT CAST(to_timestamp('0020241', 'yyyyyyS') = timestamp '2024-01-01 00:00:00.1' AS STRING), CAST(to_date('001/0031/2024', 'M/d/yyyy') = date '2024-01-31' AS STRING)
SELECT to_json(from_json('{"a":"001/01/2024","b":"13/01/2024","c":"123/01/2024","d":"012/0031/2024"}', 'a DATE, b DATE, c DATE, d DATE', map('dateFormat','M/d/yyyy')))
SELECT to_json(from_json('{"a":"2024 0366","b":"2024 367"}', 'a DATE, b DATE', map('dateFormat','yyyy D')))
SELECT to_json(from_json('{"d":"06024"}', 'd DATE', map('dateFormat','Dyy'))), to_json(from_json('{"t":"2024-06012"}', 't TIMESTAMP', map('timestampFormat','yyyy-DHH')))
SELECT to_json(from_json('{"t":"2024-6012"}', 't TIMESTAMP', map('timestampFormat','yyyy-DDHH'))), to_json(array(to_date('06024', 'Dyy')))
SELECT to_json(from_json('{"d":"2024"}', 'd DATE', map('dateFormat','[d]yyyy'))), to_json(from_json('{"d":"2024-1201"}', 'd DATE', map('dateFormat','yyyy-[M]MMdd'))), to_json(from_json('{"d":"2024"}', 'd DATE', map('dateFormat','[M-]yyyy')))
SELECT to_json(from_json('{"a":"13-2024","b":"12-2024"}', 'a DATE, b DATE', map('dateFormat','[M-]yyyy'))), to_json(from_json('{"t":"2024-01-01 25"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd[ H]')))
SELECT to_json(from_json('{"a":"2024-2024","b":"2024-2025"}', 'a DATE, b DATE', map('dateFormat','y-y')))
SELECT to_json(from_json('{"a":"12:25","b":"12:12:25"}', 'a TIMESTAMP, b TIMESTAMP', map('timestampFormat','HH[:kk]:mm'))), to_json(from_json('{"a":"0 0","b":"1 2","c":"1 1 5"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','H[ k][ m]')))
SELECT to_json(from_json('{"a":"00 24","b":"01 02","c":"00 00","d":"23 23"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP, d TIMESTAMP', map('timestampFormat','HH kk'))), to_json(from_json('{"a":"12 00 PM","b":"01 02 AM","c":"01 01 PM"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','hh KK a')))
SELECT to_json(from_json('{"t":"4294966295 4294966296"}', 't TIMESTAMP', map('timestampFormat','[m m]''4294966295 4294966296'''))), to_json(from_json('{"t":"4294966295 4294966296"}', 't TIMESTAMP', map('timestampFormat','[m m]'))), to_json(from_json('{"a":"13 01","b":"12 12","c":"13 02"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','HH hh'))), to_json(from_json('{"a":"13 01 PM","b":"13 01 AM"}', 'a TIMESTAMP, b TIMESTAMP', map('timestampFormat','HH hh a')))
SELECT to_json(from_json('{"a":"2024-01-20","b":"2024-01-0120"}', 'a DATE, b DATE', map('dateFormat','yyyy-MM-[MM]dd'))), to_json(from_json('{"d":"2024-13-12"}', 'd DATE', map('dateFormat','yyyy-M[-M]')))
SELECT to_json(from_json('{"t":"60 1"}', 't TIMESTAMP', map('timestampFormat','[m m]''60 1'''))), to_json(from_json('{"a":"60 1","b":"1 1","c":"60 60"}', 'a TIMESTAMP, b TIMESTAMP, c TIMESTAMP', map('timestampFormat','[m m]')))
SELECT to_json(from_json('{"d":"13/01/+0002024"}', 'd DATE', map('dateFormat','MM/dd/yyyy'))), to_json(from_json('{"d":"13/01/+0002024"}', 'd DATE', map('dateFormat','[MM/]dd/yyyy'))), to_json(from_json('{"t":"2024-01-01 24 0"}', 't TIMESTAMP', map('timestampFormat','yyyy-MM-dd k[ k]')))
SELECT to_json(from_json('{"d":"20240101"}', 'd DATE', map('dateFormat','[y-]yyyyMMdd'))), to_json(from_json('{"d":"+0002024x"}', 'd DATE', map('dateFormat','yyyy-MM-dd')))
SELECT schema_of_json(IF(typeof(nvl(1,2)) = 'int', '[1]', '1')), schema_of_json(IF(typeof(nullif(1,2)) = 'int', '[1]', '1'))
SELECT from_json('{a:"\\uD800",s:{b:1}}', 's STRING', map('allowUnquotedFieldNames','true')).s
SELECT schema_of_json(IF((date '2024-01-01' + INTERVAL '1' MONTH) IS NULL, '1', '2')), schema_of_json(IF((date '2024-01-01' - INTERVAL '1' DAY) IS NULL, '1', '2'))
SELECT schema_of_json(date_format(date '2024-01-01', nvl('yyyy','MM')))
SELECT schema_of_json(upper(nvl('1','2'))), schema_of_json(regexp_replace('1', nvl('1','2'), '3'))
SELECT schema_of_json(substring('12', nvl(1,2), 1))
SELECT mask('Abc', date_format(date '2024-01-01', nvl('yyyy','MM')))
SELECT schema_of_json(IF((date '2024-01-01' - INTERVAL '1' MONTH) IS NULL, '1', '2'))
SELECT schema_of_json(IF((date '2024-01-01' - INTERVAL '1-2' YEAR TO MONTH) IS NULL, '1', '2'))
SELECT schema_of_json(IF((timestamp '2024-01-01 00:00:00' - INTERVAL '1' MONTH) IS NULL, '1', '2'))
SELECT schema_of_json(IF((timestamp '2024-01-01 00:00:00' - INTERVAL '1' HOUR) IS NULL, '1', '2'))
SELECT schema_of_json(IF((timestamp_ntz '2024-01-01 00:00:00' - INTERVAL '1' HOUR) IS NULL, '1', '2'))
SELECT schema_of_json(IF((timestamp_ntz '2024-01-01 00:00:00' - INTERVAL '1-2' YEAR TO MONTH) IS NULL, '1', '2'))
SELECT schema_of_json(IF((date '2024-01-01' - INTERVAL '1' HOUR) IS NULL, '1', '2'))
SELECT schema_of_json(IF((date '2024-01-01' - make_ym_interval(0, 1)) IS NULL, '1', '2'))
SELECT schema_of_json(IF((date '2024-01-01' - make_dt_interval(1)) IS NULL, '1', '2'))
SELECT schema_of_json(IF((timestamp '2024-01-01 00:00:00' + INTERVAL '1' HOUR) IS NULL, '1', '2')), schema_of_json(IF((timestamp '2024-01-01 00:00:00' + INTERVAL '1' MONTH) IS NULL, '1', '2')), schema_of_json(IF((INTERVAL '2' HOUR - INTERVAL '1' HOUR) IS NULL, '1', '2')), schema_of_json(IF((timestamp '2024-01-02 00:00:00' - timestamp '2024-01-01 00:00:00') IS NULL, '1', '2'))
SELECT to_json(named_struct('a',1), map('pretty', nvl('true','x'))), to_json(named_struct('a',1), map('pretty', ifnull('true','x'))), to_json(named_struct('a',1), map('pretty', nvl2('a','true','false')))
SELECT to_json(named_struct('a',1), map('pretty', coalesce('true', 'x')))
SELECT mask('Abc', try_element_at(array('x'), 1))
SELECT schema_of_json(try_element_at(array('{"a":1}'), 1))
SELECT mask('Abc', left('xyz', 1))
SELECT mask('Abc', CAST(try_add(1, 1) AS STRING))
SELECT mask('Abc', CAST(1 + 1 AS STRING))
SELECT mask('Abc', CAST(to_date('2020-01-01') AS STRING))
SELECT mask('Abc', CAST(1 BETWEEN 0 AND 2 AS STRING))
SELECT mask('Abc', CAST(array_size(array(1)) AS STRING))
SELECT mask('Abc', CAST(arrays_zip(array(1), array(2)) IS NULL AS STRING))
SELECT mask('Abc', CAST(ilike('a', 'A') AS STRING))
SELECT schema_of_json(btrim(' [1] ')), schema_of_json(trim(' [1] '))
SELECT schema_of_json(trim(' [1] ')), schema_of_json(lpad('[1]', 3, 'x'))
SELECT schema_of_json(split_part('[1];[2]', ';', 1))
SELECT schema_of_json(IF(try_make_timestamp(null, 7, 22, 15, 30, 0) IS NULL, '1', '2'))
SELECT from_json('{"a":1}', left('a INTxx', 5))
SELECT from_json('{"a":1}', try_element_at(array('a INT'), 1))
SELECT nvl(a, 'x'), nullif(a, 'b'), left(a, 1), try_add(b, 1), a BETWEEN 'a' AND 'c', array_size(array(b)), btrim(a) FROM VALUES ('a', 1), (NULL, 2) t(a, b)
@conf spark.sql.mapKeyDedupPolicy=LAST_WIN
SELECT to_json(named_struct('x', CAST(NULL AS INT)), map('ignoreNullFields','true','IGNORENULLFIELDS','false','ignoreNullFields','true'))
SELECT to_json(named_struct('x', CAST(NULL AS INT)), map('IGNORENULLFIELDS','false','ignoreNullFields','true','IGNORENULLFIELDS','false'))
SELECT schema_of_json('{"a":"1.5"}', map('prefersDecimal','false','PREFERSDECIMAL','true','prefersDecimal','false'))
SELECT from_json('{a:1}', 'a INT', map('allowUnquotedFieldNames','true','ALLOWUNQUOTEDFIELDNAMES','false','allowUnquotedFieldNames','true'))
SELECT to_json(from_json('{"a":1 /* c */}', 'a INT', map('allowComments','false','allowComments','true')))
@conf spark.sql.mapKeyDedupPolicy=EXCEPTION
@conf spark.sql.timeType.enabled=true
SELECT schema_of_json(CAST(EXTRACT(HOUR FROM TIME '01:00:00') AS STRING))
SELECT schema_of_json(CAST(EXTRACT(MINUTE FROM TIME '01:00:00') AS STRING))
SELECT schema_of_json(IF(EXTRACT(SECOND FROM TIME '01:00:00') IS NULL, '1', '2'))
SELECT schema_of_json(CAST(hour(TIME '01:00:00') AS STRING))
SELECT schema_of_json(IF((TIME '01:00:00' - INTERVAL '1' HOUR) IS NULL, '1', '2'))
"####;
    // Jackson's 1000-level nesting limit: deeper input is a malformed record.
    let mut queries = queries.to_owned();
    for levels in [900, 1500] {
        queries.push_str(&format!(
            "SELECT to_json(from_json('{{\"u\":{}{},\"a\":1}}', 'a INT'), map('ignoreNullFields','false'))\n",
            "[".repeat(levels),
            "]".repeat(levels)
        ));
    }

    let output = Command::new(&python)
        .env("TZ", "UTC")
        .arg("-c")
        .arg(script)
        .arg(format!("sc://127.0.0.1:{}", addr.port()))
        .arg(&golden_dir)
        .arg(&queries)
        .output()
        .expect("spawn python parity test");

    let _ = tx.send(());
    let _ = srv_handle.await;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "live PySpark 4.3.0 parity failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    );
    assert!(stdout.contains("LIVE_PYSPARK_PARITY_OK"), "missing marker:\n{stdout}");
}

#[test]
fn raw_json_copy_stops_at_the_output_limit() {
    let budget = Some("RowBudget".to_string());
    // One string whose escaped form is three times its raw size: the copy stops within one
    // escaping step of the limit instead of producing all of it.
    let emoji = format!("[\"{}\"]", "\u{1F600}".repeat(100_000));
    let (ok, refusal, allocated) = raw_json_copy_probe(&emoji, 500_000);
    assert!(!ok);
    assert_eq!(refusal, budget);
    assert!(allocated < 1_100_000, "escaped {allocated} bytes past a 500000 byte limit");

    // A token that decodes to more than the limit is refused before it is decoded.
    let long = format!("[\"{}\"]", "y".repeat(100_000));
    let (ok, refusal, allocated) = raw_json_copy_probe(&long, 50_000);
    assert!(!ok);
    assert_eq!(refusal, budget);
    assert!(allocated < 1_000, "copied {allocated} bytes of an oversized token");

    // Escapes that decode to less than their raw length count by what they decode to:
    // 60000 raw bytes become 10000 copied bytes and fit a 50000 byte limit.
    let escaped = format!("[\"{}\"]", "\\u0041".repeat(10_000));
    let (ok, refusal, _) = raw_json_copy_probe(&escaped, 50_000);
    assert!(ok && refusal.is_none(), "{refusal:?}");

    // A malformed oversized token stays a syntax failure, not a budget refusal.
    let (ok, refusal, _) = raw_json_copy_probe(&format!("[\"{}", "y".repeat(100_000)), 50_000);
    assert!(!ok && refusal.is_none(), "{refusal:?}");

    let (ok, refusal, _) = raw_json_copy_probe(&emoji, usize::MAX);
    assert!(ok && refusal.is_none());
}

#[test]
fn raw_json_copy_refuses_unpaired_surrogates() {
    for input in [r#"["\uD800"]"#, r#"{"\uDC00":1}"#, r#"["\uD83D x"]"#] {
        let (ok, refusal, _) = raw_json_copy_probe(input, usize::MAX);
        assert!(!ok, "{input}");
        assert_eq!(refusal.as_deref(), Some("LoneSurrogate"), "{input}");
    }
    let (ok, refusal, _) = raw_json_copy_probe(r#"["\uD83D\uDE00", "?"]"#, usize::MAX);
    assert!(ok && refusal.is_none());
}
