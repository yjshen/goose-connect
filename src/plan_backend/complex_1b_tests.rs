//! Track C Complex Types Batch 1B verification suite covering Spark 4.3.0 parity
//! across live PySpark 4.3.0, Embedded execution, and 2-worker `DistributedCluster`:
//!
//! - Pillar 1: Native relational operators on recursively orderable `ARRAY` / `STRUCT`:
//!   - Comparisons (`=`, `!=`, `<=>`, `<`, `<=`, `>`, `>=`, `IN`, `BETWEEN`) with recursive
//!     coercion BEFORE `Variant` comparison (`array(9007199254740993L) = array(9007199254740992.0D)`).
//!   - `ORDER BY` all 4 NULL combinations (`ASC/DESC` x `NULLS FIRST/LAST`) on Embedded & Distributed.
//!   - Aggregates (`MIN`, `MAX`, `FIRST`, `LAST`, `ANY_VALUE`, `COUNT`, `COUNT(DISTINCT ...)`) +
//!     `GROUP BY` + `SELECT DISTINCT`.
//!   - Equi-`JOIN` (`ON a = b` and `ON a <=> b`) on Embedded & Distributed.
//!   - Set operations (`UNION ALL`, `UNION DISTINCT`, `INTERSECT [ALL]`, `EXCEPT [ALL]`).
//! - Pillar 2: `MAP` grouping & distinct aggregates via `spark.map_sort@1`:
//!   - `GROUP BY m`, `COUNT(DISTINCT m)`, `FIRST(DISTINCT m)`, `LAST(DISTINCT m)`,
//!     `ANY_VALUE(DISTINCT m)`, multi-arg `COUNT(DISTINCT m1, m2)`, nested `ARRAY<MAP>` &
//!     `STRUCT<m: MAP, n: MAP>` with `spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled`
//!     both `true` and `false`.
//!   - Strict rejection of all forbidden `MAP` ops with exact Spark 4.3.0 error classes.
//! - Pillar 3: All 9 collection functions in ANSI & Legacy modes with exact Arrow schema,
//!   nullability, edge cases, and error classes:
//!   `map_contains_key`, `map_keys`, `map_values`, `map_entries`, `array_contains`, `concat`,
//!   `reverse`, `sort_array`, `slice`, `array_insert`, `arrays_zip`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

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
    worker_addrs: Vec<String>,
    _workers: Vec<WorkerNode>,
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
        for worker_name in ["c1b_w1", "c1b_w2"] {
            let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
            wcfg.udf_registry = Arc::clone(&registry);
            let worker = WorkerNode::start_with_storage(
                "127.0.0.1:0",
                wcfg,
                goose_lakehouse::io_storage_provider(),
            )
            .expect("start WorkerNode");
            let addr = worker.addr().to_string();
            control
                .register_worker(worker_name.into(), worker.addr(), None, 2)
                .expect("register worker");
            worker_addrs.push(addr);
            workers.push(worker);
        }
        let http = HttpServerGuard::start(control).await;
        let client = RemotePlanClient::new(&http.url).expect("create remote client");
        Self { http, worker_addrs, _workers: workers, client }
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
        sql: &str,
        settings: &[(&str, &str)],
        label: &str,
    ) -> (CompiledPlan, Vec<RecordBatch>) {
        let compiled = compile_sql(sql, settings)
            .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}"));
        let exec = self
            .client
            .execute_plan_job_mode(&compiled.envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] distributed execution failed: {e}"));
        assert_eq!(
            exec.routing_mode.as_deref(),
            Some("DistributedCluster"),
            "[{label}] expected DistributedCluster routing"
        );
        let job_id = exec.job_id.as_deref().expect("missing job_id");
        let record = self.fetch_job_record(job_id).await;
        let stages = record["profile"]["shuffle"]["stages"]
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
            "[{label}] expected both workers ({expected:?}) to scan rows, got {active_workers:?}"
        );
        let decoded = exec
            .batches
            .into_iter()
            .map(|b| crate::spark_batch(b, &compiled.schema).expect("spark_batch"))
            .collect();
        (compiled, decoded)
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
    let compiled = compile_sql(sql, settings).map_err(|s| s.to_string())?;
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let sess = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&sess, &compiled.envelope)
        .map_err(|e| format!("{}|{}", e.condition, e.sql_state.as_deref().unwrap_or("")))?;
    let decoded = raw
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|s| s.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((compiled, decoded))
}

async fn run_remote(
    cluster: &DistributedCluster,
    sql: &str,
    settings: &[(&str, &str)],
) -> Result<(CompiledPlan, Vec<RecordBatch>), String> {
    let compiled = compile_sql(sql, settings).map_err(|s| s.to_string())?;
    let exec = cluster
        .client
        .execute_plan(&compiled.envelope)
        .await
        .map_err(|e| format!("{}|{}", e.condition, e.sql_state.as_deref().unwrap_or("")))?;
    let decoded = exec
        .batches
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|s| s.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((compiled, decoded))
}

fn arrow_cell_to_json(arr: &dyn Array, row: usize) -> Value {
    if arr.is_null(row) {
        return Value::Null;
    }
    match arr.data_type() {
        ArrowType::Null => Value::Null,
        ArrowType::Boolean => json!(arr.as_boolean().value(row)),
        ArrowType::Int8 => json!(arr.as_primitive::<arrow_array::types::Int8Type>().value(row)),
        ArrowType::Int16 => json!(arr.as_primitive::<arrow_array::types::Int16Type>().value(row)),
        ArrowType::Int32 => json!(arr.as_primitive::<Int32Type>().value(row)),
        ArrowType::Int64 => json!(arr.as_primitive::<Int64Type>().value(row)),
        ArrowType::Float32 => {
            let v = arr.as_primitive::<arrow_array::types::Float32Type>().value(row);
            if v.is_nan() { json!("NaN") } else { json!(f64::from(v)) }
        }
        ArrowType::Float64 => {
            let v = arr.as_primitive::<arrow_array::types::Float64Type>().value(row);
            if v.is_nan() { json!("NaN") } else { json!(v) }
        }
        ArrowType::Decimal128(_, s) => {
            let v = arr.as_primitive::<arrow_array::types::Decimal128Type>().value(row);
            json!(crate::types::decimal_str(v, *s))
        }
        ArrowType::Utf8 => json!(arr.as_string::<i32>().value(row)),
        ArrowType::Binary => {
            let bytes = arr.as_binary::<i32>().value(row);
            json!(bytes.iter().map(|b| format!("{b:02x}")).collect::<String>())
        }
        ArrowType::List(_) => {
            let list = arr.as_list::<i32>().value(row);
            Value::Array((0..list.len()).map(|i| arrow_cell_to_json(list.as_ref(), i)).collect())
        }
        ArrowType::Struct(fields) => {
            let st = arr.as_struct();
            let mut entries = Vec::with_capacity(fields.len());
            for (i, f) in fields.iter().enumerate() {
                entries.push(json!([f.name(), arrow_cell_to_json(st.column(i).as_ref(), row)]));
            }
            Value::Array(entries)
        }
        ArrowType::Map(_, _) => {
            let entries = arr.as_map().value(row);
            let ks = entries.column(0);
            let vs = entries.column(1);
            let mut pairs = Vec::with_capacity(entries.len());
            for i in 0..entries.len() {
                pairs.push(json!([
                    arrow_cell_to_json(ks.as_ref(), i),
                    arrow_cell_to_json(vs.as_ref(), i),
                ]));
            }
            Value::Array(pairs)
        }
        other => panic!("unsupported test Arrow type {other}"),
    }
}

fn batches_to_rows(batches: &[RecordBatch]) -> Vec<Vec<Value>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.num_rows() {
            let row = (0..b.num_columns())
                .map(|c| arrow_cell_to_json(b.column(c).as_ref(), r))
                .collect();
            rows.push(row);
        }
    }
    rows
}

fn assert_analysis_error(sql: &str, settings: &[(&str, &str)], expected_condition: &str) {
    let err = compile_sql(sql, settings).expect_err(&format!("expected analysis error for: {sql}"));
    assert!(
        err.message().contains(expected_condition),
        "SQL `{sql}` expected `{expected_condition}`, got: {}",
        err.message()
    );
}

fn assert_runtime_error_both(
    embedded_res: Result<(CompiledPlan, Vec<RecordBatch>), String>,
    remote_res: Result<(CompiledPlan, Vec<RecordBatch>), String>,
    expected_prefix: &str,
    label: &str,
) {
    let e_err = embedded_res.expect_err(&format!("embedded expected error for {label}"));
    let r_err = remote_res.expect_err(&format!("remote expected error for {label}"));
    assert!(
        e_err.contains(expected_prefix),
        "embedded `{label}` expected `{expected_prefix}`, got `{e_err}`"
    );
    assert!(
        r_err.contains(expected_prefix),
        "remote `{label}` expected `{expected_prefix}`, got `{r_err}`"
    );
}

/// Encodes an Arrow DataType + nullability recursively into a canonical JSON descriptor
/// matching PySpark's schema representation for exact schema+nullability parity checks.
fn arrow_schema_to_json(schema: &ArrowSchema) -> Value {
    fn dt_json(dt: &ArrowType) -> Value {
        match dt {
            ArrowType::Null => json!("void"),
            ArrowType::Boolean => json!("boolean"),
            ArrowType::Int8 => json!("byte"),
            ArrowType::Int16 => json!("short"),
            ArrowType::Int32 => json!("int"),
            ArrowType::Int64 => json!("long"),
            ArrowType::Float32 => json!("float"),
            ArrowType::Float64 => json!("double"),
            ArrowType::Decimal128(p, s) => json!(format!("decimal({p},{s})")),
            ArrowType::Utf8 => json!("string"),
            ArrowType::Binary => json!("binary"),
            ArrowType::List(f) => json!({
                "type": "array",
                "element": dt_json(f.data_type()),
                "containsNull": f.is_nullable(),
            }),
            ArrowType::Struct(fs) => json!({
                "type": "struct",
                "fields": fs.iter().map(|f| json!({
                    "name": f.name(),
                    "type": dt_json(f.data_type()),
                    "nullable": f.is_nullable(),
                })).collect::<Vec<_>>(),
            }),
            ArrowType::Map(entries, _) => {
                let ArrowType::Struct(kv) = entries.data_type() else { panic!() };
                json!({
                    "type": "map",
                    "key": dt_json(kv[0].data_type()),
                    "value": dt_json(kv[1].data_type()),
                    "valueContainsNull": kv[1].is_nullable(),
                })
            }
            other => json!(format!("{other:?}")),
        }
    }
    Value::Array(
        schema
            .fields()
            .iter()
            .map(|f| json!({"type": dt_json(f.data_type()), "nullable": f.is_nullable()}))
            .collect(),
    )
}

/// Runs a batch of `(id, sql, conf)` queries against live PySpark 4.3.0.
/// Python path defaults to `/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python`
/// and can be overridden via `GOOSE_PYSPARK_PYTHON`. Set `GOOSE_REQUIRE_PYSPARK=1` to fail
/// loudly when PySpark is unavailable instead of silently skipping oracle assertions.
fn run_pyspark_oracle_full(
    cases: &[(&str, &str, Vec<(&str, &str)>)],
) -> Option<HashMap<String, (Vec<Vec<Value>>, Value)>> {
    let python = std::env::var("GOOSE_PYSPARK_PYTHON").unwrap_or_else(|_| {
        "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into()
    });
    if !Path::new(&python).exists() {
        if std::env::var("GOOSE_REQUIRE_PYSPARK").as_deref() == Ok("1") {
            panic!("GOOSE_REQUIRE_PYSPARK=1 but PySpark python not found at {python}");
        }
        return None;
    }
    let payload: Vec<Value> = cases
        .iter()
        .map(|(id, sql, conf)| {
            let mut m = serde_json::Map::new();
            for (k, v) in conf {
                m.insert((*k).into(), json!(v));
            }
            json!({"id": id, "sql": sql, "conf": m})
        })
        .collect();
    let script = r#"
import json, math, sys
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    ArrayType, StructType, MapType, BinaryType, NullType, BooleanType,
    ByteType, ShortType, IntegerType, LongType, FloatType, DoubleType,
    DecimalType, StringType,
)

def enc(v, dt):
    if v is None:
        return None
    if isinstance(dt, ArrayType):
        return [enc(x, dt.elementType) for x in v]
    if isinstance(dt, StructType):
        return [[f.name, enc(v[i], f.dataType)] for i, f in enumerate(dt.fields)]
    if isinstance(dt, MapType):
        return [[enc(k, dt.keyType), enc(val, dt.valueType)] for k, val in v.items()]
    if isinstance(dt, BinaryType):
        return bytes(v).hex()
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(dt, DecimalType):
        return format(v, "f")
    return v

def dt_json(dt):
    if isinstance(dt, NullType): return "void"
    if isinstance(dt, BooleanType): return "boolean"
    if isinstance(dt, ByteType): return "byte"
    if isinstance(dt, ShortType): return "short"
    if isinstance(dt, IntegerType): return "int"
    if isinstance(dt, LongType): return "long"
    if isinstance(dt, FloatType): return "float"
    if isinstance(dt, DoubleType): return "double"
    if isinstance(dt, DecimalType): return f"decimal({dt.precision},{dt.scale})"
    if isinstance(dt, StringType): return "string"
    if isinstance(dt, BinaryType): return "binary"
    if isinstance(dt, ArrayType):
        return {"type": "array", "element": dt_json(dt.elementType), "containsNull": dt.containsNull}
    if isinstance(dt, StructType):
        return {"type": "struct", "fields": [{"name": f.name, "type": dt_json(f.dataType), "nullable": f.nullable} for f in dt.fields]}
    if isinstance(dt, MapType):
        return {"type": "map", "key": dt_json(dt.keyType), "value": dt_json(dt.valueType), "valueContainsNull": dt.valueContainsNull}
    return dt.simpleString()

cases = json.loads(sys.stdin.read())
spark = (SparkSession.builder.master("local[1]")
         .config("spark.sql.ansi.enabled", "true")
         .config("spark.sql.session.timeZone", "UTC")
         .getOrCreate())
spark.sparkContext.setLogLevel("OFF")

out = {}
for c in cases:
    spark.conf.set("spark.sql.ansi.enabled", "true")
    spark.conf.set("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "true")
    spark.conf.set("spark.sql.legacy.negativeIndexInArrayInsert", "false")
    for k, v in c["conf"].items():
        spark.conf.set(k, v)
    df = spark.sql(c["sql"])
    fields = df.schema.fields
    rows = [[enc(row[i], fields[i].dataType) for i in range(len(fields))] for row in df.collect()]
    sch = [{"type": dt_json(f.dataType), "nullable": f.nullable} for f in fields]
    out[c["id"]] = [rows, sch]
spark.stop()
print(json.dumps(out))
"#;
    let mut child = Command::new(&python)
        .env("TZ", "UTC")
        .arg("-c")
        .arg(script)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn pyspark oracle");
    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin
            .write_all(serde_json::to_string(&payload).unwrap().as_bytes())
            .expect("write payload");
    }
    let output = child.wait_with_output().expect("wait pyspark oracle");
    assert!(output.status.success(), "pyspark oracle failed");
    let parsed: HashMap<String, (Vec<Vec<Value>>, Value)> =
        serde_json::from_slice(&output.stdout).expect("parse pyspark oracle json");
    Some(parsed)
}

fn run_pyspark_oracle(
    cases: &[(&str, &str, Vec<(&str, &str)>)],
) -> Option<HashMap<String, Vec<Vec<Value>>>> {
    run_pyspark_oracle_full(cases)
        .map(|m| m.into_iter().map(|(k, (rows, _))| (k, rows)).collect())
}

#[tokio::test]
async fn complex_1b_pillar1_relational_operators_embedded_distributed_and_pyspark() {
    let cluster = DistributedCluster::start().await;

    let cases: Vec<(&str, &str, Vec<(&str, &str)>, bool)> = vec![
        // Comparisons with exact recursive coercion BEFORE Variant comparison
        (
            "cmp_array_coercion",
            "SELECT \
                array(1, 2) = array(1L, 2L), \
                array(1, 2) = array(1.0D, 2.0D), \
                array(9007199254740993L) = array(9007199254740992.0D), \
                array(1, NULL) = array(1, NULL), \
                array(1, NULL) <=> array(1, NULL), \
                CAST(NULL AS ARRAY<INT>) = array(1), \
                CAST(NULL AS ARRAY<INT>) <=> CAST(NULL AS ARRAY<INT>), \
                array(1, NULL) < array(1, 0), \
                array(1, 2) < array(1, 2, 0), \
                array(1, 2) != array(1, 3)",
            vec![],
            true,
        ),
        (
            "cmp_struct_in_between",
            "SELECT \
                named_struct('a', 1) = named_struct('b', 1), \
                named_struct('a', 1) = named_struct('a', 1L), \
                named_struct('a', 1, 'b', NULL) < named_struct('a', 1, 'b', 0), \
                array(1, 2) IN (array(1L, 2L), array(3L, 4L)), \
                array(1, 3) IN (array(1, 2), CAST(NULL AS ARRAY<INT>)), \
                array(1, NULL) IN (array(1, NULL), array(2)), \
                array(1, 2) BETWEEN array(1, 1) AND array(1, 3), \
                named_struct('a', 2) BETWEEN named_struct('a', 1) AND named_struct('a', 3)",
            vec![],
            true,
        ),
        // All 4 ORDER BY NULL combinations on ARRAY<INT>
        (
            "order_asc_nf",
            "SELECT a FROM VALUES (array(NULL)), (array(1)), (CAST(NULL AS ARRAY<INT>)) t(a) ORDER BY a ASC NULLS FIRST",
            vec![],
            true,
        ),
        (
            "order_asc_nl",
            "SELECT a FROM VALUES (array(NULL)), (array(1)), (CAST(NULL AS ARRAY<INT>)) t(a) ORDER BY a ASC NULLS LAST",
            vec![],
            true,
        ),
        (
            "order_desc_nf",
            "SELECT a FROM VALUES (array(NULL)), (array(1)), (CAST(NULL AS ARRAY<INT>)) t(a) ORDER BY a DESC NULLS FIRST",
            vec![],
            true,
        ),
        (
            "order_desc_nl",
            "SELECT a FROM VALUES (array(NULL)), (array(1)), (CAST(NULL AS ARRAY<INT>)) t(a) ORDER BY a DESC NULLS LAST",
            vec![],
            true,
        ),
        // ORDER BY on STRUCT
        (
            "order_struct",
            "SELECT s FROM VALUES (named_struct('a', 1, 'b', NULL)), (named_struct('a', 1, 'b', 2)), (CAST(NULL AS STRUCT<a: INT, b: INT>)) t(s) ORDER BY s ASC NULLS LAST",
            vec![],
            true,
        ),
        (
            "cmp_array_int_float_ansi",
            "SELECT array(16777217) = array(CAST(16777216 AS FLOAT))",
            vec![("spark.sql.ansi.enabled", "true")],
            true,
        ),
        (
            "cmp_array_int_float_legacy",
            "SELECT array(16777217) = array(CAST(16777216 AS FLOAT))",
            vec![("spark.sql.ansi.enabled", "false")],
            true,
        ),
        // P1-3: Integral + Decimal(p, s) in tightest_common_type (p - s >= int_digits)
        (
            "cmp_array_int_decimal_widen",
            "SELECT \
                array(1) = array(CAST(1 AS DECIMAL(12, 2))), \
                array(1L) = array(CAST(1 AS DECIMAL(20, 0)))",
            vec![],
            true,
        ),
        // P1-2: Legacy scalar IN (SELECT ...) preserves string promotion -> false; ANSI -> true
        (
            "in_subquery_legacy_str_int",
            "SELECT '01' IN (SELECT 1)",
            vec![("spark.sql.ansi.enabled", "false")],
            true,
        ),
        (
            "in_subquery_legacy_str_date",
            "SELECT '2024-01-01' IN (SELECT DATE '2024-01-01')",
            vec![("spark.sql.ansi.enabled", "false")],
            true,
        ),
        (
            "in_subquery_ansi_str_int",
            "SELECT '01' IN (SELECT 1)",
            vec![("spark.sql.ansi.enabled", "true")],
            true,
        ),
        // Nested InSubquery with ExternalScalar LHS (layered hoisting)
        (
            "in_subquery_nested_array_lhs",
            "SELECT x, (array(x) IN (SELECT array(1))) IN (SELECT true) FROM VALUES (0), (1) t(x) ORDER BY x",
            vec![],
            true,
        ),
        // P2-1: Complex IN list uses findWiderTypeWithoutStringPromotion (Decimal widening)
        (
            "in_list_array_decimal_widen",
            "SELECT array(1.1) IN (array(1.10))",
            vec![],
            true,
        ),
        // Opus F2: NaN equality, grouping, intersect, and join on nested arrays
        (
            "cmp_nan_nested",
            "SELECT array(double('NaN')) = array(double('NaN')), array(double('NaN')) <=> array(double('NaN'))",
            vec![],
            true,
        ),
        (
            "group_by_nan_nested",
            "SELECT a, count(*) FROM (SELECT array(CAST('NaN' AS DOUBLE)) AS a FROM range(2)) t GROUP BY a",
            vec![],
            true,
        ),
        (
            "intersect_nan_nested",
            "SELECT array(CAST('NaN' AS DOUBLE)) INTERSECT SELECT array(CAST('NaN' AS DOUBLE))",
            vec![],
            true,
        ),
        (
            "join_nan_nested",
            "SELECT 1 FROM (SELECT array(CAST('NaN' AS DOUBLE)) AS a FROM range(1)) l \
             JOIN (SELECT array(CAST('NaN' AS DOUBLE)) AS a FROM range(1)) r ON l.a = r.a",
            vec![],
            true,
        ),
        // Aggregates: MIN, MAX, FIRST, ANY_VALUE, COUNT, COUNT(DISTINCT)
        (
            "agg_min_max_count",
            "SELECT min(a), max(a), count(a), count(DISTINCT a) FROM VALUES (array(2, 1)), (array(1, NULL)), (array(1, NULL)), (CAST(NULL AS ARRAY<INT>)) t(a)",
            vec![],
            true,
        ),
        (
            "agg_first_any_ignore_nulls",
            "SELECT first(m, true), any_value(m, true) \
             FROM VALUES (CAST(NULL AS MAP<STRING, INT>)), (map('a', 1)), (CAST(NULL AS MAP<STRING, INT>)) t(m)",
            vec![],
            true,
        ),
        (
            "agg_first_any_all_null",
            "SELECT first(m), first(m, true), any_value(m), any_value(m, true) \
             FROM VALUES (CAST(NULL AS MAP<STRING, INT>)), (CAST(NULL AS MAP<STRING, INT>)) t(m)",
            vec![],
            true,
        ),
        (
            "agg_first_any_single",
            "SELECT first(m), any_value(m) FROM VALUES (map('a', 1)) t(m)",
            vec![],
            true,
        ),
        (
            "agg_first_empty",
            "SELECT first(a), any_value(a), last(id) FROM VALUES (1, array(1)) t(id, a) WHERE false",
            vec![],
            true,
        ),
        // GROUP BY & SELECT DISTINCT on ARRAY & STRUCT
        (
            "group_by_array_struct",
            "SELECT a, s, count(*) AS c FROM VALUES \
                (array(1, NULL), named_struct('x', 10)), \
                (array(1, NULL), named_struct('x', 10)), \
                (array(2), named_struct('x', 20)), \
                (CAST(NULL AS ARRAY<INT>), CAST(NULL AS STRUCT<x: INT>)) t(a, s) \
             GROUP BY a, s ORDER BY a ASC NULLS FIRST, s ASC NULLS FIRST",
            vec![],
            true,
        ),
        (
            "select_distinct_array",
            "SELECT DISTINCT a FROM VALUES (array(1, NULL)), (array(1, NULL)), (array(2)), (CAST(NULL AS ARRAY<INT>)) t(a) ORDER BY a ASC NULLS FIRST",
            vec![],
            true,
        ),
        // Equi-JOIN on ARRAY & STRUCT (= and <=>)
        (
            "join_array_eq",
            "SELECT l.id, r.id FROM VALUES (1, array(1, NULL)), (2, array(2)), (3, CAST(NULL AS ARRAY<INT>)) l(id, k) \
             JOIN VALUES (10, array(1, NULL)), (20, CAST(NULL AS ARRAY<INT>)) r(id, k) ON l.k = r.k ORDER BY l.id, r.id",
            vec![],
            true,
        ),
        (
            "join_array_nullsafe",
            "SELECT l.id, r.id FROM VALUES (1, array(1, NULL)), (2, array(2)), (3, CAST(NULL AS ARRAY<INT>)) l(id, k) \
             JOIN VALUES (10, array(1, NULL)), (20, CAST(NULL AS ARRAY<INT>)) r(id, k) ON l.k <=> r.k ORDER BY l.id, r.id",
            vec![],
            true,
        ),
        (
            "join_struct_eq",
            "SELECT l.id, r.id FROM VALUES (1, named_struct('a', 1, 'b', 'x')), (2, named_struct('a', 2, 'b', 'y')) l(id, k) \
             JOIN VALUES (10, named_struct('p', 1, 'q', 'x')) r(id, k) ON l.k = r.k ORDER BY l.id",
            vec![],
            true,
        ),
        // Set Operations: UNION ALL (including struct field renaming & MAP), UNION DISTINCT, INTERSECT [ALL], EXCEPT [ALL]
        (
            "union_all_struct_and_map",
            "SELECT named_struct('x', 1) AS s, map('a', 1) AS m UNION ALL SELECT named_struct('y', 2) AS t, map('b', 2) AS n",
            vec![],
            false,
        ),
        (
            "union_all_array_widen",
            "SELECT array(1, 2) AS a UNION ALL SELECT array(3L, 4L) AS b",
            vec![],
            false,
        ),
        (
            "union_distinct_array",
            "SELECT a FROM VALUES (array(1, NULL)), (array(2)) t(a) UNION SELECT b FROM VALUES (array(1, NULL)), (array(3)) u(b)",
            vec![],
            false,
        ),
        (
            "intersect_array",
            "SELECT a FROM VALUES (array(1, NULL)), (array(1, NULL)), (array(2)), (CAST(NULL AS ARRAY<INT>)), (CAST(NULL AS ARRAY<INT>)) t(a) \
             INTERSECT SELECT b FROM VALUES (array(1, NULL)), (CAST(NULL AS ARRAY<INT>)) u(b)",
            vec![],
            false,
        ),
        (
            "intersect_all_array",
            "SELECT a FROM VALUES (array(1, NULL)), (array(1, NULL)), (array(2)), (CAST(NULL AS ARRAY<INT>)), (CAST(NULL AS ARRAY<INT>)) t(a) \
             INTERSECT ALL SELECT b FROM VALUES (array(1, NULL)), (array(1, NULL)), (CAST(NULL AS ARRAY<INT>)) u(b)",
            vec![],
            false,
        ),
        (
            "except_array",
            "SELECT a FROM VALUES (array(1, NULL)), (array(1, NULL)), (array(2)), (CAST(NULL AS ARRAY<INT>)), (CAST(NULL AS ARRAY<INT>)) t(a) \
             EXCEPT SELECT b FROM VALUES (array(1, NULL)), (CAST(NULL AS ARRAY<INT>)) u(b)",
            vec![],
            false,
        ),
        (
            "except_all_array",
            "SELECT a FROM VALUES (array(1, NULL)), (array(1, NULL)), (array(2)), (CAST(NULL AS ARRAY<INT>)), (CAST(NULL AS ARRAY<INT>)) t(a) \
             EXCEPT ALL SELECT b FROM VALUES (array(1, NULL)), (CAST(NULL AS ARRAY<INT>)) u(b)",
            vec![],
            false,
        ),
    ];

    let oracle_input: Vec<(&str, &str, Vec<(&str, &str)>)> =
        cases.iter().map(|(id, sql, conf, _)| (*id, *sql, conf.clone())).collect();
    let oracle = run_pyspark_oracle(&oracle_input);

    for (id, sql, conf, ordered) in &cases {
        let (_, emb) = run_embedded(sql, conf).unwrap_or_else(|e| panic!("embedded {id} failed: {e}"));
        let (_, rem) = run_remote(&cluster, sql, conf)
            .await
            .unwrap_or_else(|e| panic!("remote {id} failed: {e}"));
        let mut e_rows = batches_to_rows(&emb);
        let mut r_rows = batches_to_rows(&rem);
        if !*ordered {
            e_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
            r_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
        }
        assert_eq!(e_rows, r_rows, "embedded vs remote mismatch on {id}");
        if let Some(ref map) = oracle {
            let mut s_rows = map[*id].clone();
            if !*ordered {
                s_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
            }
            assert_eq!(e_rows, s_rows, "Goose vs PySpark 4.3.0 mismatch on {id}");
        }
    }

    // Mismatched complex comparisons & set ops -> exact Spark error classes (P1-3, P1-4, Opus F1/F3)
    assert_analysis_error("SELECT array(1, 2) = array('1', '2')", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT array(1.1) = array(1.10)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT array(1) = array(CAST(1 AS DECIMAL(5, 2)))", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT array(1L) = array(CAST(1 AS DECIMAL(19, 0)))", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT array(1) = array(1.0)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT array(1.0D) = array(1.0)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, 1) = map(1, 1.1)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, named_struct('a', 1)) = map(1, named_struct('b', 1))", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT named_struct('a', 1) = named_struct('b', 1L)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT named_struct('a', 1, 'b', 2) = named_struct('a', 1)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT named_struct('x', 1) UNION ALL SELECT named_struct('y', 2L)", &[], "INCOMPATIBLE_COLUMN_TYPE");
    assert_analysis_error("SELECT named_struct('x', 1) INTERSECT SELECT named_struct('y', 1)", &[], "INCOMPATIBLE_COLUMN_TYPE");
    assert_analysis_error("SELECT named_struct('x', 1) EXCEPT SELECT named_struct('y', 2)", &[], "INCOMPATIBLE_COLUMN_TYPE");
    assert_analysis_error("SELECT map(1, 1) IN (1)", &[], "DATATYPE_MISMATCH.DATA_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, 2) IN (SELECT map(1, 2))", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    // Unimplemented Spark coercions must fail closed as UNIMPLEMENTED, never fake Spark errors
    for q in [
        "SELECT array(1) IN (array('1'))",
        "SELECT array(1) UNION ALL SELECT array('1')",
        "SELECT array(1) INTERSECT SELECT array('1')",
        "SELECT sort_array(array(2, 1), 1 = 1)",
    ] {
        assert_analysis_error(q, &[], "UNIMPLEMENTED");
    }
    // P2-2: Variable-width / complex LAST fails closed as unimplemented to preserve O(1) memory
    assert_analysis_error("SELECT last(m) FROM VALUES (map('a', 1)) t(m)", &[], "U-aggregate-call");
    assert_analysis_error("SELECT last(a) FROM VALUES (array(1)) t(a)", &[], "U-aggregate-call");

    // P2-4: Exact INTERSECT / EXCEPT output nullability & containsNull
    {
        let (c_inter_null, b_inter_null) = run_embedded(
            "SELECT CAST(NULL AS ARRAY<INT>) INTERSECT ALL SELECT array(1)",
            &[],
        )
        .unwrap();
        assert!(batches_to_rows(&b_inter_null).is_empty());
        assert!(!c_inter_null.schema.field(0).is_nullable(), "INTERSECT ALL nullable = l && r");
        let ArrowType::List(el) = c_inter_null.schema.field(0).data_type() else { panic!() };
        assert!(el.is_nullable(), "left containsNull preserved");

        let (c_exc_cn, b_exc_cn) = run_embedded(
            "SELECT array(1, 2) EXCEPT SELECT array(1, NULL)",
            &[],
        )
        .unwrap();
        assert_eq!(batches_to_rows(&b_exc_cn), vec![vec![json!([1, 2])]]);
        assert!(!c_exc_cn.schema.field(0).is_nullable());
        let ArrowType::List(el) = c_exc_cn.schema.field(0).data_type() else { panic!() };
        assert!(!el.is_nullable(), "EXCEPT preserves left containsNull=false");

        let (c_inter_cn, b_inter_cn) = run_embedded(
            "SELECT array(1, 2) INTERSECT SELECT array(1, NULL)",
            &[],
        )
        .unwrap();
        assert!(batches_to_rows(&b_inter_cn).is_empty());
        assert!(!c_inter_cn.schema.field(0).is_nullable());
        let ArrowType::List(el) = c_inter_cn.schema.field(0).data_type() else { panic!() };
        assert!(!el.is_nullable(), "INTERSECT preserves left containsNull=false");

        let (c_exc_widen, b_exc_widen) = run_embedded(
            "SELECT array(1, 2) EXCEPT SELECT array(1L, NULL)",
            &[],
        )
        .unwrap();
        assert_eq!(batches_to_rows(&b_exc_widen), vec![vec![json!([1, 2])]]);
        let ArrowType::List(el) = c_exc_widen.schema.field(0).data_type() else { panic!() };
        assert_eq!(el.data_type(), &ArrowType::Int64);
        assert!(el.is_nullable(), "widened EXCEPT takes common containsNull=true");
    }

    // P1-5: FIRST/LAST DISTINCT preserves IEEE -0.0 bit pattern on BOTH Embedded and Distributed
    {
        let sql = "SELECT first(DISTINCT x), last(DISTINCT x) FROM VALUES (-0.0D) t(x)";
        let (_, emb) = run_embedded(sql, &[]).unwrap();
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap();
        for batches in [&emb, &rem] {
            let f = batches[0].column(0).as_primitive::<arrow_array::types::Float64Type>().value(0);
            let l = batches[0].column(1).as_primitive::<arrow_array::types::Float64Type>().value(0);
            assert_eq!(f.to_bits(), (-0.0f64).to_bits(), "first(DISTINCT -0.0D) must preserve -0.0");
            assert_eq!(l.to_bits(), (-0.0f64).to_bits(), "last(DISTINCT -0.0D) must preserve -0.0");
        }
    }

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1b_pillar2_map_sort_grouping_and_distinct_embedded_distributed_and_pyspark() {
    let cluster = DistributedCluster::start().await;

    let cases: Vec<(&str, &str, Vec<(&str, &str)>, bool)> = vec![
        // GROUP BY map always sorts entries regardless of insertMapSortInDistinctAggregates
        (
            "group_by_map_default",
            "SELECT m, count(*) FROM VALUES (map('b', 2, 'a', 1)), (map('a', 1, 'b', 2)), (CAST(NULL AS MAP<STRING, INT>)) t(m) GROUP BY m",
            vec![],
            false,
        ),
        (
            "group_by_map_flag_false",
            "SELECT m, count(*) FROM VALUES (map('b', 2, 'a', 1)), (map('a', 1, 'b', 2)) t(m) GROUP BY m",
            vec![("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "false")],
            false,
        ),
        // P1-1: GROUP BY m propagates MapSort to agg args, FILTER, AND FILTER InSubquery (even when flag=false!)
        (
            "group_by_map_propagates_to_aggs_and_filter",
            "SELECT count(DISTINCT map_keys(m)), max(map_keys(m)), \
                    count(*) FILTER (WHERE map_keys(m) = array('a', 'b')), \
                    count(*) FILTER (WHERE map_keys(m) IN (SELECT array('a', 'b'))) \
             FROM VALUES (map('b', 2, 'a', 1)), (map('a', 1, 'b', 2)) AS t(m) GROUP BY m",
            vec![],
            true,
        ),
        (
            "group_by_map_propagates_flag_false",
            "SELECT count(DISTINCT m), count(DISTINCT map_keys(m)) \
             FROM VALUES (map('b', 2, 'a', 1)), (map('a', 1, 'b', 2)) AS t(m) GROUP BY m",
            vec![("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "false")],
            true,
        ),
        // DISTINCT aggregates with insertMapSortInDistinctAggregates = true vs false
        (
            "distinct_map_true",
            "SELECT count(DISTINCT m), map_entries(first(DISTINCT m)), map_entries(any_value(DISTINCT m)) \
             FROM VALUES (map('b', 2, 'a', 1)), (map('a', 1, 'b', 2)) t(m)",
            vec![("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "true")],
            true,
        ),
        (
            "distinct_map_false",
            "SELECT count(DISTINCT m) FROM VALUES (map('b', 2, 'a', 1)), (map('a', 1, 'b', 2)) t(m)",
            vec![("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "false")],
            true,
        ),
        (
            "distinct_map_tuple_true",
            "SELECT count(DISTINCT m1, m2) FROM VALUES \
                (map('b', 2, 'a', 1), map('y', 2, 'x', 1)), \
                (map('a', 1, 'b', 2), map('x', 1, 'y', 2)) t(m1, m2)",
            vec![("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "true")],
            true,
        ),
        (
            "distinct_map_tuple_false",
            "SELECT count(DISTINCT m1, m2) FROM VALUES \
                (map('b', 2, 'a', 1), map('y', 2, 'x', 1)), \
                (map('a', 1, 'b', 2), map('x', 1, 'y', 2)) t(m1, m2)",
            vec![("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "false")],
            true,
        ),
        // Nested ARRAY<MAP> and STRUCT<m: MAP, n: MAP> (golden distinct-map-aggregates_20)
        (
            "nested_struct_map_distinct",
            "SELECT count(DISTINCT named_struct('m', m, 'n', n)) \
             FROM VALUES \
               (map('a', 1, 'b', 2), map('x', 1, 'y', 2)), \
               (map('b', 2, 'a', 1), map('y', 2, 'x', 1)) t(m, n) \
             GROUP BY m",
            vec![],
            true,
        ),
        (
            "nested_array_map_group_by",
            "SELECT map_entries(a[0]), map_entries(a[1]), count(*) FROM VALUES \
               (array(map('b', 2, 'a', 1), map('d', 4, 'c', 3))), \
               (array(map('a', 1, 'b', 2), map('c', 3, 'd', 4))) t(a) \
             GROUP BY a",
            vec![],
            true,
        ),
        (
            "nested_map_of_map_group_by",
            "SELECT map_keys(m), map_entries(m['k1']), map_entries(m['k2']), count(*) FROM VALUES \
               (map('k2', map('b', 2, 'a', 1), 'k1', map('y', 2, 'x', 1))), \
               (map('k1', map('x', 1, 'y', 2), 'k2', map('a', 1, 'b', 2))) t(m) \
             GROUP BY m",
            vec![],
            true,
        ),
    ];

    let oracle_input: Vec<(&str, &str, Vec<(&str, &str)>)> =
        cases.iter().map(|(id, sql, conf, _)| (*id, *sql, conf.clone())).collect();
    let oracle = run_pyspark_oracle(&oracle_input);

    for (id, sql, conf, ordered) in &cases {
        let (_, emb) = run_embedded(sql, conf).unwrap_or_else(|e| panic!("embedded {id} failed: {e}"));
        let (_, rem) = run_remote(&cluster, sql, conf)
            .await
            .unwrap_or_else(|e| panic!("remote {id} failed: {e}"));
        let mut e_rows = batches_to_rows(&emb);
        let mut r_rows = batches_to_rows(&rem);
        if !*ordered {
            e_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
            r_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
        }
        assert_eq!(e_rows, r_rows, "embedded vs remote mismatch on {id}");
        if let Some(ref map) = oracle {
            let mut s_rows = map[*id].clone();
            if !*ordered {
                s_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
            }
            assert_eq!(e_rows, s_rows, "Goose vs PySpark 4.3.0 mismatch on {id}");
        }
    }

    // P1-2: Never reconstruct nested exprs (e.g. map_keys(m)) from a normalized MAP distinct tuple key
    assert_analysis_error(
        "SELECT count(DISTINCT m, k), count(DISTINCT map_keys(m)) \
         FROM VALUES (map('b', 2, 'a', 1), 1), (map('a', 1, 'b', 2), 1) AS t(m, k)",
        &[],
        "U-distinct-call",
    );

    // All forbidden MAP operations strictly rejected with exact Spark 4.3.0 error classes
    for q in [
        "SELECT map('a', 1) = map('a', 1)",
        "SELECT map('a', 1) != map('a', 1)",
        "SELECT map('a', 1) <=> map('a', 1)",
        "SELECT map('a', 1) < map('a', 2)",
        "SELECT array(map('a', 1)) = array(map('a', 1))",
        "SELECT struct(map('a', 1)) = struct(map('a', 1))",
        "SELECT map('a', 1) IN (map('a', 1))",
        "SELECT map('a', 1) BETWEEN map('a', 0) AND map('a', 2)",
        "SELECT m FROM VALUES (map('a', 1)) t(m) ORDER BY m",
        "SELECT a FROM VALUES (array(map('a', 1))) t(a) ORDER BY a",
        "SELECT min(m) FROM VALUES (map('a', 1)) t(m)",
        "SELECT max(array(map('a', 1))) FROM VALUES (1) t(x)",
        "SELECT * FROM VALUES (map('a', 1)) l(m) JOIN VALUES (map('a', 1)) r(m) ON l.m = r.m",
    ] {
        assert_analysis_error(q, &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    }
    for q in [
        "SELECT DISTINCT m FROM VALUES (map('a', 1)) t(m)",
        "SELECT DISTINCT a FROM VALUES (array(map('a', 1))) t(a)",
        "SELECT m FROM VALUES (map('a', 1)) t(m) UNION SELECT m FROM VALUES (map('a', 1)) u(m)",
        "SELECT m FROM VALUES (map('a', 1)) t(m) INTERSECT SELECT m FROM VALUES (map('a', 1)) u(m)",
        "SELECT m FROM VALUES (map('a', 1)) t(m) EXCEPT SELECT m FROM VALUES (map('a', 1)) u(m)",
    ] {
        assert_analysis_error(q, &[], "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE");
    }

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1b_pillar3_collection_functions_embedded_distributed_and_pyspark() {
    let cluster = DistributedCluster::start().await;

    let cases: Vec<(&str, &str, Vec<(&str, &str)>)> = vec![
        // 1. map_contains_key (incl. Int+Float non-ANSI widening, -0.0, NaN, Decimal)
        (
            "map_contains_key_basic",
            "SELECT \
                map_contains_key(map('a', 1, 'b', NULL), 'a'), \
                map_contains_key(map('a', 1, 'b', NULL), 'b'), \
                map_contains_key(map('a', 1), 'c'), \
                map_contains_key(map('a', 1), CAST(NULL AS STRING)), \
                map_contains_key(CAST(NULL AS MAP<STRING, INT>), 'a'), \
                map_contains_key(map(), 'a'), \
                map_contains_key(map(1, 'a'), 1L), \
                map_contains_key(map(1, 'a', 2, 'b'), 1.0), \
                map_contains_key(map(1.0D, 'a'), 1), \
                map_contains_key(map(CAST(16777216 AS FLOAT), 1), 16777217), \
                map_contains_key(map(16777217, 1), CAST(16777216 AS FLOAT)), \
                map_contains_key(map(1.1, 'a'), 1.10), \
                map_contains_key(map(0.0D, 1), -0.0D), \
                map_contains_key(map(double('NaN'), 1), double('NaN'))",
            vec![],
        ),
        // 2. map_keys, map_values, map_entries (preserving insertion order + ExpectsInputTypes on raise_error)
        (
            "map_keys_values_entries",
            "SELECT \
                map_keys(map('b', 2, 'a', 1)), \
                map_values(map('b', 2, 'a', 1)), \
                map_entries(map('b', 2, 'a', 1)), \
                map_entries(map('a', 1, 'b', NULL)), \
                map_keys(CAST(NULL AS MAP<STRING, INT>)), \
                map_values(CAST(NULL AS MAP<STRING, INT>)), \
                map_entries(CAST(NULL AS MAP<STRING, INT>)), \
                map_keys(map()), \
                map_values(map()), \
                map_entries(map()), \
                map_keys(raise_error('bad')), \
                map_values(raise_error('bad')), \
                map_entries(raise_error('bad'))",
            vec![],
        ),
        // 3. array_contains (exact 3-valued NULL semantics + Int+Float non-ANSI widening + -0.0 + NaN + Decimal)
        (
            "array_contains_basic",
            "SELECT \
                array_contains(array(1, 2, 3), 2), \
                array_contains(array(1, 2, 3), 4), \
                array_contains(array(1, NULL, 3), 2), \
                array_contains(array(1, NULL, 3), 3), \
                array_contains(array(1, 2), CAST(NULL AS INT)), \
                array_contains(CAST(NULL AS ARRAY<INT>), 1), \
                array_contains(array(), 1), \
                array_contains(array(1, 2), 2L), \
                array_contains(array(array(1, NULL)), array(1, NULL)), \
                array_contains(array(16777217), CAST(16777216 AS FLOAT)), \
                array_contains(array(1.1), 1.10), \
                array_contains(array(0.0D), -0.0D), \
                array_contains(array(double('NaN')), double('NaN'))",
            vec![],
        ),
        // 4. concat (arrays)
        (
            "concat_arrays",
            "SELECT \
                concat(array(1, 2), array(3, 4)), \
                concat(array(1, 2)), \
                concat(array(1, 2), CAST(NULL AS ARRAY<INT>)), \
                concat(array(1, 2), array(3L, 4L)), \
                concat(array(1, NULL), array(2))",
            vec![],
        ),
        // 5. reverse (arrays, strings, binary, NULL)
        (
            "reverse_all",
            "SELECT \
                reverse(array(1, 2, 3)), \
                reverse(array(1, NULL, 3)), \
                reverse(array()), \
                reverse(CAST(NULL AS ARRAY<INT>)), \
                reverse(array(map('a', 1), map('b', 2))), \
                reverse('hello'), \
                reverse(X'010203'), \
                reverse(NULL)",
            vec![],
        ),
        // 6. sort_array
        (
            "sort_array_all",
            "SELECT \
                sort_array(array(3, 1, 2)), \
                sort_array(array(3, 1, 2), true), \
                sort_array(array(3, 1, 2), false), \
                sort_array(array(3, NULL, 1, NULL, 2), true), \
                sort_array(array(3, NULL, 1, NULL, 2), false), \
                sort_array(CAST(NULL AS ARRAY<INT>)), \
                sort_array(array(3, 1), CAST(NULL AS BOOLEAN)), \
                sort_array(array(3, 1), NULL), \
                sort_array(array(named_struct('a', 2), named_struct('a', 1)), true)",
            vec![],
        ),
        // 7. slice (incl. string/long implicit casts in ANSI & Legacy)
        (
            "slice_all",
            "SELECT \
                slice(array(1, 2, 3, 4), 2, 2), \
                slice(array(1, 2, 3, 4), -2, 2), \
                slice(array(1, 2, 3, 4), 5, 2), \
                slice(array(1, 2, 3, 4), -10, 2), \
                slice(array(1, 2, 3, 4), 2, 0), \
                slice(array(1, 2, 3, 4), 2, 10), \
                slice(array(1, 2, 3), -2147483648, 2), \
                slice(array(1, 2, 3), '2', 1), \
                slice(array(1, 2, 3), 1L, 1), \
                slice(CAST(NULL AS ARRAY<INT>), 1, 2), \
                slice(array(1, 2), NULL, 2), \
                slice(array(1, 2), 1, NULL)",
            vec![],
        ),
        (
            "slice_bad_str_legacy",
            "SELECT slice(array(1, 2, 3), 'bad', 1)",
            vec![("spark.sql.ansi.enabled", "false")],
        ),
        // 8. array_insert (default negative index + Int+Float -> Float even under ANSI)
        (
            "array_insert_default",
            "SELECT \
                array_insert(array(1, 2, 3), 1, 9), \
                array_insert(array(1, 2, 3), 4, 9), \
                array_insert(array(1, 2, 3), 6, 9), \
                array_insert(array(1, 2, 3), -1, 9), \
                array_insert(array(1, 2, 3), -3, 9), \
                array_insert(array(1, 2, 3), -4, 9), \
                array_insert(array(1, 2, 3), -6, 9), \
                array_insert(CAST(NULL AS ARRAY<INT>), 1, 9), \
                array_insert(array(1, 2), CAST(NULL AS INT), 9), \
                array_insert(array(1, 2), 1, CAST(NULL AS INT)), \
                array_insert(array(1, 2), 2, 9L), \
                array_insert(array(1), 2, CAST(1 AS FLOAT)), \
                array_insert(array(1), 2, CAST(1 AS DECIMAL(12, 2)))",
            vec![],
        ),
        // 8b. array_insert (legacy negative index)
        (
            "array_insert_legacy_neg",
            "SELECT \
                array_insert(array(1, 2, 3), -1, 9), \
                array_insert(array(1, 2, 3), -3, 9), \
                array_insert(array(1, 2, 3), -4, 9), \
                array_insert(array(1, 2, 3), -5, 9)",
            vec![("spark.sql.legacy.negativeIndexInArrayInsert", "true")],
        ),
        // 9. arrays_zip
        (
            "arrays_zip_all",
            "SELECT \
                arrays_zip(array(1, 2, 3), array('a', 'b')), \
                arrays_zip(array(1, 2), CAST(NULL AS ARRAY<STRING>)), \
                arrays_zip(array(1, 2), NULL), \
                arrays_zip()",
            vec![],
        ),
        (
            "arrays_zip_named_cols",
            "SELECT arrays_zip(a, b, s.c, array(9)) FROM VALUES (array(1, 2), array('x'), named_struct('c', array(true))) t(a, b, s)",
            vec![],
        ),
    ];

    let oracle = run_pyspark_oracle(&cases);

    for (id, sql, conf) in &cases {
        let (_, emb) = run_embedded(sql, conf).unwrap_or_else(|e| panic!("embedded {id} failed: {e}"));
        let (_, rem) = run_remote(&cluster, sql, conf)
            .await
            .unwrap_or_else(|e| panic!("remote {id} failed: {e}"));
        let e_rows = batches_to_rows(&emb);
        let r_rows = batches_to_rows(&rem);
        assert_eq!(e_rows, r_rows, "embedded vs remote mismatch on {id}");
        if let Some(ref map) = oracle {
            assert_eq!(e_rows, map[*id], "Goose vs PySpark 4.3.0 mismatch on {id}");
        }
    }

    // Exact Arrow schema & nullability contracts
    {
        let (c, _) = run_embedded(
            "SELECT \
                map_contains_key(map('a', 1), 'a'), \
                map_keys(map('a', 1)), \
                map_values(map('a', 1)), \
                map_entries(map('a', 1)), \
                array_contains(array(1, 2), 1), \
                array_contains(array(1, NULL), 1), \
                array_insert(array(1, 2), 1, CAST(NULL AS INT)), \
                arrays_zip(array(1, 2), array('a'))",
            &[],
        )
        .expect("schema check");
        let fs = c.schema.fields();
        // map_contains_key is nullable=true (replaces with ArrayContains(MapKeys(..)))
        assert!(fs[0].is_nullable(), "map_contains_key nullable");
        // map_keys -> List(element: Utf8, nullable=true), outer non-null
        assert!(!fs[1].is_nullable());
        let ArrowType::List(k_el) = fs[1].data_type() else { panic!() };
        assert!(k_el.is_nullable(), "map_keys containsNull must be true");
        // map_values -> List(element: Int32, nullable=true), outer non-null
        assert!(!fs[2].is_nullable());
        let ArrowType::List(v_el) = fs[2].data_type() else { panic!() };
        assert!(v_el.is_nullable(), "map_values containsNull must be true");
        // map_entries -> List(element: Struct(key: non-null, value: non-null), containsNull=false)
        assert!(!fs[3].is_nullable());
        let ArrowType::List(e_el) = fs[3].data_type() else { panic!() };
        assert!(!e_el.is_nullable(), "map_entries containsNull must be false");
        let ArrowType::Struct(kv) = e_el.data_type() else { panic!() };
        assert_eq!(kv[0].name(), "key");
        assert!(!kv[0].is_nullable());
        assert_eq!(kv[1].name(), "value");
        assert!(!kv[1].is_nullable());
        // array_contains nullability tracks containsNull
        assert!(!fs[4].is_nullable(), "array_contains non-null array");
        assert!(fs[5].is_nullable(), "array_contains nullable-elem array");
        // array_insert: outer non-null even when item is NULL, containsNull = true
        assert!(!fs[6].is_nullable(), "array_insert outer nullable ignores item");
        let ArrowType::List(ins_el) = fs[6].data_type() else { panic!() };
        assert!(ins_el.is_nullable(), "array_insert containsNull must be true");
        // arrays_zip: containsNull=false, struct fields nullable=true
        assert!(!fs[7].is_nullable());
        let ArrowType::List(zip_el) = fs[7].data_type() else { panic!() };
        assert!(!zip_el.is_nullable(), "arrays_zip containsNull must be false");
        let ArrowType::Struct(zf) = zip_el.data_type() else { panic!() };
        assert_eq!(zf[0].name(), "0");
        assert!(zf[0].is_nullable());
        assert_eq!(zf[1].name(), "1");
        assert!(zf[1].is_nullable());
        // array_insert recursive .asNullable (Opus P3-4), Int+Float -> Float, and Int+Decimal(12,2) -> Decimal(12,2)
        let (c_ai, _) = run_embedded(
            "SELECT array_insert(array(array(1)), 2, array(2)), \
                    array_insert(array(1), 2, CAST(1 AS FLOAT)), \
                    array_insert(array(1), 2, CAST(1 AS DECIMAL(12, 2))), \
                    reverse(CAST(NULL AS ARRAY<INT>)), \
                    reverse(CAST(NULL AS BINARY)), \
                    reverse(NULL)",
            &[],
        )
        .unwrap();
        let ArrowType::List(outer_el) = c_ai.schema.field(0).data_type() else { panic!() };
        assert!(outer_el.is_nullable(), "outer containsNull=true");
        let ArrowType::List(inner_el) = outer_el.data_type() else { panic!() };
        assert!(inner_el.is_nullable(), "inner containsNull=true via asNullable");
        let ArrowType::List(flt_el) = c_ai.schema.field(1).data_type() else { panic!() };
        assert_eq!(flt_el.data_type(), &ArrowType::Float32, "array_insert Int+Float -> Float");
        let ArrowType::List(dec_el) = c_ai.schema.field(2).data_type() else { panic!() };
        assert_eq!(dec_el.data_type(), &ArrowType::Decimal128(12, 2), "array_insert Int+Decimal(12,2) -> Decimal(12,2)");
        // P1-4: reverse preserves typed NULL schemas (ARRAY<INT>, BINARY), only untyped NULL -> STRING
        let ArrowType::List(rev_arr_el) = c_ai.schema.field(3).data_type() else { panic!("reverse(CAST(NULL AS ARRAY<INT>)) must stay List") };
        assert_eq!(rev_arr_el.data_type(), &ArrowType::Int32);
        assert_eq!(c_ai.schema.field(4).data_type(), &ArrowType::Binary, "reverse(CAST(NULL AS BINARY)) must stay Binary");
        assert_eq!(c_ai.schema.field(5).data_type(), &ArrowType::Utf8, "reverse(NULL) -> String");
    }

    // Analysis error classes (both ANSI and Legacy)
    for ansi in ["true", "false"] {
        let cfg = [("spark.sql.ansi.enabled", ansi)];
        assert_analysis_error("SELECT map_contains_key(map('a', 1), NULL)", &cfg, "DATATYPE_MISMATCH.NULL_TYPE");
        assert_analysis_error("SELECT map_contains_key(map(1, 'a'), '1')", &cfg, "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT map_contains_key(map(named_struct('a', 1), 1), named_struct('b', 1))", &cfg, "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT array_contains(array(1, 2), NULL)", &cfg, "DATATYPE_MISMATCH.NULL_TYPE");
        assert_analysis_error("SELECT array_contains(array(1, 2), '2')", &cfg, "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT array_contains(array(named_struct('a', 1)), named_struct('b', 1))", &cfg, "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT array_contains(array(map('a', 1)), map('a', 1))", &cfg, "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
        assert_analysis_error("SELECT sort_array(array(map('a', 1)))", &cfg, "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
        assert_analysis_error("SELECT sort_array(array(1, 2), id = 0) FROM range(1)", &cfg, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT");
        assert_analysis_error("SELECT sort_array(array(1, 2), '1')", &cfg, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
        assert_analysis_error("SELECT array_insert(array(1, 2), 1L, 3)", &cfg, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
        assert_analysis_error("SELECT array_insert(array(1), NULL, 2)", &cfg, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
        assert_analysis_error("SELECT array_insert(array(1, 2), 2, '9')", &cfg, "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT array_insert(array(1.1), 2, 1.10)", &cfg, "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT array_insert(array(1), 2, CAST(1 AS DECIMAL(5, 2)))", &cfg, "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT array_insert(array(named_struct('a', 1)), 2, named_struct('b', 1))", &cfg, "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES");
        assert_analysis_error("SELECT concat(array(1), 'a')", &cfg, "DATATYPE_MISMATCH.DATA_DIFF_TYPES");
        assert_analysis_error("SELECT concat(array(1), NULL)", &cfg, "DATATYPE_MISMATCH.DATA_DIFF_TYPES");
        assert_analysis_error("SELECT concat(array(1), 1)", &cfg, "DATATYPE_MISMATCH.DATA_DIFF_TYPES");
        assert_analysis_error("SELECT concat(array(1), map(1, 2))", &cfg, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
        assert_analysis_error("SELECT concat(array(1), struct(1))", &cfg, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
        assert_analysis_error("SELECT reverse(map('a', 1))", &cfg, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    }

    // Runtime error classes (both ANSI and Legacy, both Embedded and Distributed!)
    assert_runtime_error_both(
        run_embedded("SELECT slice(array(1, 2, 3), 'bad', 1)", &[]),
        run_remote(&cluster, "SELECT slice(array(1, 2, 3), 'bad', 1)", &[]).await,
        "CAST_INVALID_INPUT|22018",
        "slice bad string ansi=true",
    );
    // P1-6: Preserve runtime exceptions on T::Null / raise_error / array concat
    for (label, sql) in [
        ("reverse_raise_error", "SELECT reverse(raise_error('bad'))"),
        ("slice_raise_error", "SELECT slice(array(1), raise_error('bad'), 1)"),
        (
            "concat_raise_before_null",
            "SELECT concat(array(CAST(raise_error('bad') AS INT)), CAST(NULL AS ARRAY<INT>))",
        ),
    ] {
        assert_runtime_error_both(
            run_embedded(sql, &[]),
            run_remote(&cluster, sql, &[]).await,
            "USER_RAISED_EXCEPTION|P0001",
            label,
        );
    }
    for ansi in ["true", "false"] {
        let cfg = [("spark.sql.ansi.enabled", ansi)];
        assert_runtime_error_both(
            run_embedded("SELECT slice(array(1, 2, 3), 0, 2)", &cfg),
            run_remote(&cluster, "SELECT slice(array(1, 2, 3), 0, 2)", &cfg).await,
            "INVALID_PARAMETER_VALUE.START|22023",
            &format!("slice start=0 ansi={ansi}"),
        );
        assert_runtime_error_both(
            run_embedded("SELECT slice(array(1, 2, 3), 2, -1)", &cfg),
            run_remote(&cluster, "SELECT slice(array(1, 2, 3), 2, -1)", &cfg).await,
            "INVALID_PARAMETER_VALUE.LENGTH|22023",
            &format!("slice length=-1 ansi={ansi}"),
        );
        assert_runtime_error_both(
            run_embedded("SELECT array_insert(array(1, 2, 3), 0, 9)", &cfg),
            run_remote(&cluster, "SELECT array_insert(array(1, 2, 3), 0, 9)", &cfg).await,
            "INVALID_INDEX_OF_ZERO|22003",
            &format!("array_insert pos=0 ansi={ansi}"),
        );
        assert_runtime_error_both(
            run_embedded("SELECT array_insert(array(1, 2, 3), 2147483647, 9)", &cfg),
            run_remote(&cluster, "SELECT array_insert(array(1, 2, 3), 2147483647, 9)", &cfg).await,
            "COLLECTION_SIZE_LIMIT_EXCEEDED.FUNCTION|54000",
            &format!("array_insert pos=MAX_INT ansi={ansi}"),
        );
    }

    cluster.stop().await;
}

#[test]
fn complex_1b_first_last_validation() {
    // P3-1: default_conf registers both Batch 1B configs with Spark 4.3.0 defaults
    let conf = crate::default_conf();
    assert_eq!(
        conf.get("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled").map(String::as_str),
        Some("true")
    );
    assert_eq!(
        conf.get("spark.sql.legacy.negativeIndexInArrayInsert").map(String::as_str),
        Some("false")
    );
    // P2-3: SparkFirstLastPayload::decode rejects empty payloads
    assert!(crate::spark_kernels::SparkFirstLastPayload::decode(&[]).is_err());

    assert_analysis_error("SELECT first(a, 1) FROM VALUES (array(1)) t(a)", &[], "_LEGACY_ERROR_TEMP_1210");
    assert_analysis_error("SELECT first(a, id = 0) FROM VALUES (0, array(1)) t(id, a)", &[], "_LEGACY_ERROR_TEMP_1210");
    let (_, b) = run_embedded("SELECT first(id), last(id) FROM range(10)", &[]).unwrap();
    assert_eq!(b[0].column(0).as_primitive::<Int64Type>().value(0), 0);
    assert_eq!(b[0].column(1).as_primitive::<Int64Type>().value(0), 9);

    // P1-5: FIRST/LAST DISTINCT does not drop duplicate order
    let (_, ord_b) = run_embedded(
        "SELECT first(DISTINCT x), last(DISTINCT x) FROM (SELECT x FROM VALUES (1,1),(2,2),(1,3) t(x,k) ORDER BY k)",
        &[],
    )
    .unwrap();
    assert_eq!(ord_b[0].column(0).as_primitive::<Int32Type>().value(0), 1);
    assert_eq!(ord_b[0].column(1).as_primitive::<Int32Type>().value(0), 1);

    // Single-stream embedded determinism check for FIRST ignoreNulls=false vs ignoreNulls=true on complex values
    let (_, cb) = run_embedded(
        "SELECT first(m), first(m, true) \
         FROM VALUES (CAST(NULL AS MAP<STRING, INT>)), (map('a', 1)), (map('b', 2)), (CAST(NULL AS MAP<STRING, INT>)) t(m)",
        &[],
    )
    .unwrap();
    let rows = batches_to_rows(&cb);
    assert_eq!(rows, vec![vec![Value::Null, json!([["a", 1]])]]);
}

fn write_complex_1b_parquet(dir: &Path, filename: &str, ids: &[i64], flip_map: bool) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int64, false),
        ArrowField::new("grp", ArrowType::Int32, false),
        ArrowField::new("k1", ArrowType::Utf8, false),
        ArrowField::new("k2", ArrowType::Utf8, false),
        ArrowField::new("v1", ArrowType::Int32, true),
        ArrowField::new("v2", ArrowType::Int32, false),
    ]));
    let grps: Vec<i32> = ids.iter().map(|i| (i % 3) as i32).collect();
    let k1s: Vec<&str> = ids.iter().map(|_| if flip_map { "b" } else { "a" }).collect();
    let k2s: Vec<&str> = ids.iter().map(|_| if flip_map { "a" } else { "b" }).collect();
    let v1s: Vec<Option<i32>> = ids
        .iter()
        .map(|i| if i % 5 == 0 { None } else { Some(if flip_map { 2 } else { 1 }) })
        .collect();
    let v2s: Vec<i32> = ids.iter().map(|_| if flip_map { 1 } else { 2 }).collect();

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(Int32Array::from(grps)),
            Arc::new(StringArray::from(k1s)),
            Arc::new(StringArray::from(k2s)),
            Arc::new(Int32Array::from(v1s)),
            Arc::new(Int32Array::from(v2s)),
        ],
    )
    .expect("build parquet batch");
    let file = File::create(dir.join(filename)).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
}

fn write_complex_1b_right_parquet(dir: &Path, filename: &str, ids: &[i64]) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("rid", ArrowType::Int64, false),
        ArrowField::new("grp_d", ArrowType::Float64, false),
        ArrowField::new("v_d", ArrowType::Float64, false),
    ]));
    let grp_d: Vec<f64> = ids.iter().map(|i| (i % 3) as f64).collect();
    let v_d: Vec<f64> = ids.iter().map(|i| if i % 2 == 0 { 1.0 } else { 2.0 }).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(Float64Array::from(grp_d)),
            Arc::new(Float64Array::from(v_d)),
        ],
    )
    .expect("build right parquet batch");
    let file = File::create(dir.join(filename)).expect("create right parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
}

/// P2-6: Real 2-worker `DistributedCluster` Parquet TableScan test proving:
/// - `routing_mode == "DistributedCluster"` and BOTH workers scan positive rows
/// - cross-worker exchange for `ARRAY`/`STRUCT`/`MAP`
/// - `spark.map_sort@1` & `spark.complex_widen@1` payload restore on workers
/// - `FIRST`/`LAST` partial merge across workers
/// - recursive Arrow schema + nullability AND value parity vs Embedded & live PySpark 4.3.0
#[tokio::test]
async fn complex_1b_distributed_two_worker_parquet_exchange() {
    let base = std::env::temp_dir().join(format!(
        "goose_c1b_dist_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let left_dir = base.join("left");
    let right_dir = base.join("right");
    std::fs::create_dir_all(&left_dir).unwrap();
    std::fs::create_dir_all(&right_dir).unwrap();

    let p0: Vec<i64> = (1..=16).collect();
    let p1: Vec<i64> = (17..=32).collect();
    write_complex_1b_parquet(&left_dir, "part-000.parquet", &p0, false);
    write_complex_1b_parquet(&left_dir, "part-001.parquet", &p1, true);

    let r0: Vec<i64> = (1..=6).collect();
    let r1: Vec<i64> = (7..=12).collect();
    write_complex_1b_right_parquet(&right_dir, "part-000.parquet", &r0);
    write_complex_1b_right_parquet(&right_dir, "part-001.parquet", &r1);

    let lpath = left_dir.to_string_lossy().to_string();
    let rpath = right_dir.to_string_lossy().to_string();

    let q_order = format!(
        "SELECT id, array(grp, v1) AS arr, named_struct('g', grp, 'v', v1) AS st \
         FROM parquet.`{lpath}` \
         ORDER BY array(grp, v1) DESC NULLS LAST, id ASC"
    );
    let q_map_gb = format!(
        "SELECT map_entries(m) AS me, count(*) AS cnt, \
                count(DISTINCT map_keys(m)) AS dk, max(map_keys(m)) AS mk, \
                count(*) FILTER (WHERE map_keys(m) = array('a', 'b')) AS fc, \
                map_entries(first(m, true)) AS fm \
         FROM (SELECT map(k1, v2, k2, v2) AS m FROM parquet.`{lpath}`) t \
         GROUP BY m"
    );
    // Real INT -> DOUBLE widening genuinely executing `spark.complex_widen@1` on workers
    let q_join_widen = format!(
        "SELECT l.id, r.rid \
         FROM parquet.`{lpath}` l \
         JOIN parquet.`{rpath}` r \
           ON array(l.grp, l.v2) = array(r.grp_d, r.v_d) \
         ORDER BY l.id, r.rid"
    );
    // Dedicated 2-stage FIRST/LAST partial-merge aggregate WITHOUT COUNT(DISTINCT)
    let q_first_last_two_stage = format!(
        "SELECT grp, min(array(v2, v1)) AS mn, max(named_struct('v2', v2, 'v1', v1)) AS mx, \
                first(v2, true) IS NOT NULL AS has_f, last(v2, true) IS NOT NULL AS has_l, \
                first(v1, true) IS NOT NULL AS has_f1, last(v1, true) IS NOT NULL AS has_l1 \
         FROM parquet.`{lpath}` \
         GROUP BY grp \
         ORDER BY grp"
    );

    let cases: Vec<(&str, &str, Vec<(&str, &str)>, bool)> = vec![
        ("dist_order_array_struct", &q_order, vec![], true),
        ("dist_map_sort_group_by", &q_map_gb, vec![], false),
        ("dist_join_complex_widen_int_to_double", &q_join_widen, vec![], true),
        ("dist_first_last_two_stage_merge", &q_first_last_two_stage, vec![], true),
    ];

    let oracle_in: Vec<(&str, &str, Vec<(&str, &str)>)> =
        cases.iter().map(|(id, sql, conf, _)| (*id, *sql, conf.clone())).collect();
    let oracle = run_pyspark_oracle_full(&oracle_in);

    let cluster = DistributedCluster::start().await;
    for (id, sql, conf, ordered) in &cases {
        let (c_emb, emb) = run_embedded(sql, conf)
            .unwrap_or_else(|e| panic!("embedded {id} failed: {e}"));
        let (c_rem, rem) = cluster
            .execute_and_assert_two_workers(sql, conf, id)
            .await;

        let mut e_rows = batches_to_rows(&emb);
        let mut r_rows = batches_to_rows(&rem);
        if !*ordered {
            e_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
            r_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
        }
        assert_eq!(e_rows, r_rows, "embedded vs 2-worker distributed mismatch on {id}");
        assert_eq!(
            arrow_schema_to_json(&c_emb.schema),
            arrow_schema_to_json(&c_rem.schema),
            "embedded vs distributed schema mismatch on {id}"
        );
        if let Some(ref map) = oracle {
            let (s_rows_ref, s_schema) = &map[*id];
            let mut s_rows = s_rows_ref.clone();
            if !*ordered {
                s_rows.sort_by_key(|r| serde_json::to_string(r).unwrap());
            }
            assert_eq!(e_rows, s_rows, "Goose vs PySpark 4.3.0 row mismatch on {id}");
            assert_eq!(
                &arrow_schema_to_json(&c_emb.schema),
                s_schema,
                "Goose vs PySpark 4.3.0 recursive Arrow schema+nullability mismatch on {id}"
            );
        }
    }
    cluster.stop().await;
    let _ = std::fs::remove_dir_all(&base);
}
