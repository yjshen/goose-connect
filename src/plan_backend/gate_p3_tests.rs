//! Gate P3 end-to-end verification suite covering:
//! 1. General `PlanNode::Window` (ranking, distribution, offset, value, framed aggregates,
//!    ROWS/RANGE frames, multiple stages, ties, NULLs, global window, external Spark scalar
//!    expressions in partition/order/args/filter, and negative error checks),
//! 2. `PlanNode::WithCtes` + `PlanNode::CteRef` (unused CTE + missing-table validation,
//!    nested shadowing, chained CTEs, self-join, Union dual arms, volatile/fallible rejection),
//! 3. Subquery expressions (`ScalarSubquery` 0/1/>1 rows -> `SCALAR_SUBQUERY_TOO_MANY_ROWS`,
//!    `EXISTS`/`NOT EXISTS`, Spark 4.3.0 `IN`/`NOT IN` 3VL matrix, correlated equi/non-equi,
//!    correlated `COUNT` empty group, `HAVING` subquery, 2-level nested correlation, and
//!    Spark Connect proto `WithRelations` + `SubqueryExpression`),
//! 4. Combined query (CTE self-join + correlated subquery + window + final sort) across
//!    Embedded + 2-worker `DistributedCluster` (asserting BOTH workers execute non-zero rows)
//!    + live PySpark 4.3.0 parity,
//! 5. Schema evolution guards (`expected_schema` mandatory on normal, row-count-only, and
//!    heterogeneous missing-column Parquet scans).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::{Array, Int64Array, RecordBatch, cast::AsArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_plan::PlanNode;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

use super::{PlanBackend, RemotePlanClient, RemotePlanExecution};
use crate::backend::{Discovery, Evidence};
use crate::errors::SparkExceptionKind;
use crate::ir::{DataType as SparkType, Field as IrField, Node, Plan, RawScan};
use crate::logical::{Read, Snapshot};
use crate::lower_plan::{compile_embedded, lower_read_to_plan};
use crate::pb;
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-gate-p3-{prefix}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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
            server
                .serve(guard.watch())
                .await
                .map_err(|e| format!("{e:?}"))
        });
        Self {
            url,
            shutdown,
            handle: Some(handle),
        }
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
    server: HttpServerGuard,
    worker_addrs: Vec<String>,
    _workers: Vec<WorkerNode>,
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

        let mut workers = Vec::new();
        let mut worker_addrs = Vec::new();
        for worker_name in ["p3_w1", "p3_w2"] {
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

        let server = HttpServerGuard::start(control).await;
        Self {
            server,
            worker_addrs,
            _workers: workers,
        }
    }

    fn client(&self) -> RemotePlanClient {
        RemotePlanClient::new(&self.server.url).expect("build RemotePlanClient")
    }

    async fn fetch_job_record(&self, job_id: &str) -> Value {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = http
            .get(format!("{}/api/v1/jobs/{job_id}", self.server.url))
            .header("Accept", "application/json")
            .send()
            .await
            .expect("fetch job record");
        assert!(resp.status().is_success(), "job record HTTP {}", resp.status());
        resp.json::<Value>().await.expect("decode job record json")
    }

    /// Executes `envelope` in job mode and asserts `DistributedCluster` routing with
    /// non-zero input rows executed on BOTH workers (excluding result cache hits).
    async fn execute_and_assert_two_workers(
        &self,
        envelope: &goose_plan::PlanEnvelope,
        label: &str,
    ) -> RemotePlanExecution {
        let exec = self
            .client()
            .execute_plan_job_mode(envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] distributed execution failed: {e}"));
        assert_eq!(
            exec.routing_mode.as_deref(),
            Some("DistributedCluster"),
            "[{label}] expected DistributedCluster routing"
        );
        let job_id = exec.job_id.as_deref().expect("missing job_id");
        let record = self.fetch_job_record(job_id).await;
        assert_eq!(
            record["result_cache_hit"].as_bool(),
            Some(false),
            "[{label}] expected non-cached execution"
        );
        let stages = record["profile"]["shuffle"]["stages"]
            .as_array()
            .unwrap_or_else(|| panic!("[{label}] missing shuffle stages in profile: {record}"));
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
        let expected_workers: HashSet<String> = self.worker_addrs.iter().cloned().collect();
        assert_eq!(
            active_workers, expected_workers,
            "[{label}] expected both workers {:?} to execute non-zero input rows, got {:?}; profile={}",
            expected_workers, active_workers, record["profile"]
        );
        exec
    }

    async fn stop(self) {
        self.server.stop().await;
    }
}

fn open_embedded_db() -> Arc<Database> {
    Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open embedded Database with Spark kernels")
}

fn analyze_plan_result(plan: Plan, settings: HashMap<String, String>) -> Result<Read, tonic::Status> {
    let requests = sources::collect(&plan, &settings);
    let cancelled = AtomicBool::new(false);
    let mut evidence = EvidenceMap::new();
    for (key, req) in requests {
        let ev = req.discovery.and_then(|disc| match disc {
            Discovery::None => Ok(Evidence::None),
            Discovery::LocalParquetFooters(raw) => crate::files::discover(&raw, &cancelled)
                .map(|d| Evidence::LocalParquetFooters(Arc::new(d))),
            Discovery::Schema(req) => Err(req.table_not_found()),
        });
        evidence.insert(key, ev);
    }
    let snap = Snapshot { settings, now: 0 };
    crate::analyze::analyze(plan, &snap, &evidence)
}

fn analyze_plan(plan: Plan) -> Read {
    analyze_plan_result(plan, HashMap::new()).unwrap_or_else(|e| panic!("analyze plan: {e}"))
}

fn analyze_sql(sql: &str) -> Read {
    let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    analyze_plan(plan)
}

fn substitute_tables(plan: Plan, tables: &HashMap<&str, PathBuf>) -> Plan {
    fn map_expr(e: crate::ir::Expr, tables: &HashMap<&str, PathBuf>) -> crate::ir::Expr {
        use crate::ir::Expr as E;
        match e {
            E::Alias { expr, name } => E::Alias {
                expr: Box::new(map_expr(*expr, tables)),
                name,
            },
            E::MultiAlias { expr, names } => E::MultiAlias {
                expr: Box::new(map_expr(*expr, tables)),
                names,
            },
            E::Cast {
                expr,
                to,
                mode,
                keep_name,
            } => E::Cast {
                expr: Box::new(map_expr(*expr, tables)),
                to,
                mode,
                keep_name,
            },
            E::Function {
                name,
                args,
                distinct,
                filter,
            } => E::Function {
                name,
                args: args.into_iter().map(|a| map_expr(a, tables)).collect(),
                distinct,
                filter: filter.map(|f| Box::new(map_expr(*f, tables))),
            },
            E::Window {
                function,
                spec,
                ignore_nulls,
            } => E::Window {
                function: Box::new(map_expr(*function, tables)),
                spec: Box::new(crate::ir::WindowSpec {
                    partition: spec
                        .partition
                        .into_iter()
                        .map(|p| map_expr(p, tables))
                        .collect(),
                    order: spec
                        .order
                        .into_iter()
                        .map(|o| crate::ir::SortOrder {
                            expr: map_expr(o.expr, tables),
                            ..o
                        })
                        .collect(),
                    frame: spec.frame,
                }),
                ignore_nulls,
            },
            E::ScalarSubquery(sub) => E::ScalarSubquery(Box::new(substitute_tables(*sub, tables))),
            E::Exists { subquery, negated } => E::Exists {
                subquery: Box::new(substitute_tables(*subquery, tables)),
                negated,
            },
            E::InSubquery {
                expr,
                subquery,
                negated,
            } => E::InSubquery {
                expr: Box::new(map_expr(*expr, tables)),
                subquery: Box::new(substitute_tables(*subquery, tables)),
                negated,
            },
            other => other,
        }
    }

    let plan_id = plan.plan_id;
    let node = match plan.into_node() {
        Node::Table { name } if name.len() == 1 => {
            if let Some(path) = tables.get(name[0].to_ascii_lowercase().as_str()) {
                Node::Alias {
                    input: Box::new(Plan::new(Node::Files(Arc::new(RawScan {
                        format: "parquet",
                        paths: vec![path.to_string_lossy().into_owned()],
                        options: BTreeMap::new(),
                        schema: None,
                    })))),
                    name: name[0].clone(),
                    columns: vec![],
                }
            } else {
                Node::Table { name }
            }
        }
        Node::Project { input, exprs } => Node::Project {
            input: input.map(|p| Box::new(substitute_tables(*p, tables))),
            exprs: exprs.into_iter().map(|e| map_expr(e, tables)).collect(),
        },
        Node::WithColumns { input, exprs } => Node::WithColumns {
            input: Box::new(substitute_tables(*input, tables)),
            exprs: exprs.into_iter().map(|e| map_expr(e, tables)).collect(),
        },
        Node::Filter { input, cond } => Node::Filter {
            input: Box::new(substitute_tables(*input, tables)),
            cond: map_expr(cond, tables),
        },
        Node::Qualify { input, cond } => Node::Qualify {
            input: Box::new(substitute_tables(*input, tables)),
            cond: map_expr(cond, tables),
        },
        Node::Sort {
            input,
            order,
            global,
            sql_ordinals,
        } => Node::Sort {
            input: Box::new(substitute_tables(*input, tables)),
            order: order
                .into_iter()
                .map(|o| crate::ir::SortOrder {
                    expr: map_expr(o.expr, tables),
                    ..o
                })
                .collect(),
            global,
            sql_ordinals,
        },
        Node::Limit {
            input,
            limit,
            offset,
        } => Node::Limit {
            input: Box::new(substitute_tables(*input, tables)),
            limit,
            offset,
        },
        Node::Aggregate {
            input,
            group,
            aggs,
            keep_group,
            having,
            group_by_all,
        } => Node::Aggregate {
            input: Box::new(substitute_tables(*input, tables)),
            group: group.into_iter().map(|e| map_expr(e, tables)).collect(),
            aggs: aggs.into_iter().map(|e| map_expr(e, tables)).collect(),
            keep_group,
            having: having.map(|h| map_expr(h, tables)),
            group_by_all,
        },
        Node::Join {
            left,
            right,
            kind,
            on,
            using,
            natural,
        } => Node::Join {
            left: Box::new(substitute_tables(*left, tables)),
            right: Box::new(substitute_tables(*right, tables)),
            kind,
            on: on.map(|e| map_expr(e, tables)),
            using,
            natural,
        },
        Node::SetOp {
            left,
            right,
            op,
            all,
            by_name,
            allow_missing,
        } => Node::SetOp {
            left: Box::new(substitute_tables(*left, tables)),
            right: Box::new(substitute_tables(*right, tables)),
            op,
            all,
            by_name,
            allow_missing,
        },
        Node::Distinct { input, columns } => Node::Distinct {
            input: Box::new(substitute_tables(*input, tables)),
            columns,
        },
        Node::Alias {
            input,
            name,
            columns,
        } => Node::Alias {
            input: Box::new(substitute_tables(*input, tables)),
            name,
            columns,
        },
        Node::WithCtes { input, ctes } => Node::WithCtes {
            input: Box::new(substitute_tables(*input, tables)),
            ctes: ctes
                .into_iter()
                .map(|(n, p)| (n, substitute_tables(p, tables)))
                .collect(),
        },
        Node::ToDf { input, names } => Node::ToDf {
            input: Box::new(substitute_tables(*input, tables)),
            names,
        },
        other => other,
    };
    Plan { plan_id, node }
}

fn analyze_parquet_sql(sql: &str, tables: &HashMap<&str, PathBuf>) -> Read {
    let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    let plan = substitute_tables(plan, tables);
    analyze_plan(plan)
}

fn write_parquet_batch(path: &Path, batch: &RecordBatch) {
    let file = File::create(path).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("init ArrowWriter");
    writer.write(batch).expect("write batch");
    writer.close().expect("close parquet writer");
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TypedVal {
    Null,
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float64Micros(i64),
    Utf8(String),
}

type FullSchema = Vec<(String, String, bool)>;

fn batches_to_typed_rows(batches: &[RecordBatch]) -> Vec<Vec<TypedVal>> {
    let mut rows = Vec::new();
    for batch in batches {
        for r in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for c in 0..batch.num_columns() {
                let col = batch.column(c);
                if col.is_null(r) {
                    row.push(TypedVal::Null);
                    continue;
                }
                let val = match col.data_type() {
                    ArrowType::Boolean => TypedVal::Bool(col.as_boolean().value(r)),
                    ArrowType::Int32 => {
                        TypedVal::Int32(col.as_primitive::<arrow_array::types::Int32Type>().value(r))
                    }
                    ArrowType::Int64 => {
                        TypedVal::Int64(col.as_primitive::<arrow_array::types::Int64Type>().value(r))
                    }
                    ArrowType::Float64 => {
                        let v = col.as_primitive::<arrow_array::types::Float64Type>().value(r);
                        TypedVal::Float64Micros((v * 1_000_000.0).round() as i64)
                    }
                    ArrowType::Utf8 => TypedVal::Utf8(col.as_string::<i32>().value(r).to_owned()),
                    other => panic!("unsupported comparison ArrowType: {other:?}"),
                };
                row.push(val);
            }
            rows.push(row);
        }
    }
    rows
}

fn to_client_batches(
    label: &str,
    backend: &str,
    batches: &[RecordBatch],
    schema: &Arc<ArrowSchema>,
) -> Vec<RecordBatch> {
    if batches.is_empty() {
        return vec![RecordBatch::new_empty(Arc::clone(schema))];
    }
    batches
        .iter()
        .map(|b| {
            assert_eq!(
                b.num_columns(),
                schema.fields().len(),
                "[{label}] {backend} raw RecordBatch column count mismatch"
            );
            crate::spark_batch(b.clone(), schema)
                .unwrap_or_else(|e| panic!("[{label}] {backend} spark_batch failed: {e}"))
        })
        .collect()
}

fn batch_schema_full(label: &str, backend: &str, batches: &[RecordBatch]) -> FullSchema {
    assert!(!batches.is_empty(), "[{label}] {backend} expected at least one client RecordBatch");
    let first = batches[0].schema();
    for b in &batches[1..] {
        assert_eq!(
            b.schema(),
            first,
            "[{label}] {backend} inconsistent RecordBatch schemas across chunks"
        );
    }
    first
        .fields()
        .iter()
        .map(|f| (f.name().clone(), format!("{:?}", f.data_type()), f.is_nullable()))
        .collect()
}

fn resolve_pyspark_python() -> PathBuf {
    if let Ok(path) = std::env::var("PYSPARK_PYTHON")
        && !path.is_empty()
    {
        let p = PathBuf::from(path);
        assert!(p.exists(), "PYSPARK_PYTHON missing at {}", p.display());
        return p;
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors() {
        let candidate = ancestor.join("tmp/compat/venv-4.3.0/bin/python");
        if candidate.exists() {
            return candidate;
        }
    }
    panic!(
        "PySpark 4.3.0 venv not found via PYSPARK_PYTHON or ancestor tmp/compat/venv-4.3.0/bin/python from {}",
        manifest_dir.display()
    );
}

fn run_pyspark_batch(
    tables: &HashMap<&str, PathBuf>,
    queries: &[(&str, &str)],
) -> HashMap<String, (FullSchema, Vec<Vec<TypedVal>>)> {
    let pyspark_bin = resolve_pyspark_python();

    let tables_json: HashMap<String, String> = tables
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.to_string_lossy().into_owned()))
        .collect();
    let queries_json: Vec<Value> = queries
        .iter()
        .map(|(name, sql)| serde_json::json!([*name, *sql]))
        .collect();

    let py_script = r#"
import json, sys
from pyspark.sql import SparkSession

tables = json.loads(sys.argv[1])
queries = json.loads(sys.argv[2])

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("gate-p3-parity")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.ansi.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

for name, path in tables.items():
    spark.read.parquet(path).createOrReplaceTempView(name)

def type_str(dt):
    s = dt.simpleString()
    return {
        "boolean": "Boolean",
        "int": "Int32",
        "bigint": "Int64",
        "double": "Float64",
        "string": "Utf8",
    }.get(s, s)

def encode_val(v, dt_str):
    if v is None:
        return None
    if dt_str == "Boolean":
        return ["bool", bool(v)]
    if dt_str == "Int32":
        return ["int32", int(v)]
    if dt_str == "Int64":
        return ["int64", int(v)]
    if dt_str == "Float64":
        return ["float64", int(round(float(v) * 1_000_000.0))]
    if dt_str == "Utf8":
        return ["utf8", str(v)]
    raise ValueError(f"unsupported type {dt_str}")

out = {}
for label, sql in queries:
    df = spark.sql(sql)
    schema = [[f.name, type_str(f.dataType), bool(f.nullable)] for f in df.schema.fields]
    types = [s[1] for s in schema]
    rows = [[encode_val(x, t) for x, t in zip(r, types)] for r in df.collect()]
    out[label] = {"schema": schema, "rows": rows}

print("GATE_P3_PYSPARK:" + json.dumps(out))
spark.stop()
"#;
    let output = std::process::Command::new(&pyspark_bin)
        .env("TZ", "UTC")
        .arg("-c")
        .arg(py_script)
        .arg(serde_json::to_string(&tables_json).unwrap())
        .arg(serde_json::to_string(&queries_json).unwrap())
        .output()
        .expect("spawn PySpark 4.3.0");
    assert!(
        output.status.success(),
        "PySpark 4.3.0 failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("GATE_P3_PYSPARK:"))
        .unwrap_or_else(|| panic!("missing GATE_P3_PYSPARK in stdout:\n{stdout}"));
    let parsed: Value = serde_json::from_str(line).expect("parse PySpark JSON");
    let mut result = HashMap::new();
    for (label, obj) in parsed.as_object().unwrap() {
        let schema: FullSchema = obj["schema"]
            .as_array()
            .unwrap()
            .iter()
            .map(|triple| {
                (
                    triple[0].as_str().unwrap().to_owned(),
                    triple[1].as_str().unwrap().to_owned(),
                    triple[2].as_bool().unwrap(),
                )
            })
            .collect();
        let rows: Vec<Vec<TypedVal>> = obj["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|cell| {
                        if cell.is_null() {
                            return TypedVal::Null;
                        }
                        let pair = cell.as_array().unwrap();
                        match pair[0].as_str().unwrap() {
                            "bool" => TypedVal::Bool(pair[1].as_bool().unwrap()),
                            "int32" => TypedVal::Int32(pair[1].as_i64().unwrap() as i32),
                            "int64" => TypedVal::Int64(pair[1].as_i64().unwrap()),
                            "float64" => TypedVal::Float64Micros(pair[1].as_i64().unwrap()),
                            "utf8" => TypedVal::Utf8(pair[1].as_str().unwrap().to_owned()),
                            other => panic!("unexpected PySpark tag: {other}"),
                        }
                    })
                    .collect()
            })
            .collect();
        result.insert(label.clone(), (schema, rows));
    }
    result
}

fn arrow_schema_full(read: &Read) -> FullSchema {
    let schema = crate::lower_plan::schema(read).expect("schema");
    schema
        .fields()
        .iter()
        .map(|f| (f.name().clone(), format!("{:?}", f.data_type()), f.is_nullable()))
        .collect()
}

fn assert_full_parity(
    label: &str,
    read: &Read,
    emb_batches: &[RecordBatch],
    dist_batches: &[RecordBatch],
    py_schema: &FullSchema,
    py_rows: &[Vec<TypedVal>],
) {
    let logical_schema = crate::lower_plan::schema(read).expect("schema");
    let analyzed_full = arrow_schema_full(read);
    assert_eq!(
        &analyzed_full, py_schema,
        "[{label}] analyzed full schema (name, type, nullable) mismatch vs PySpark 4.3.0"
    );

    // Pass raw backend batches through the real client `spark_batch` conversion path
    // (matching `src/main.rs:200-204` and `src/read.rs:219, 234`) and assert the FULL
    // `(name, data_type, nullable)` schema — including `nullable=false` columns like
    // `lag(x, 1, -1L)` and empty result sets — on BOTH backends.
    let logical_schema_ref = Arc::new(logical_schema);
    let emb_client = to_client_batches(label, "embedded", emb_batches, &logical_schema_ref);
    let dist_client = to_client_batches(label, "distributed", dist_batches, &logical_schema_ref);
    let emb_schema = batch_schema_full(label, "embedded", &emb_client);
    let dist_schema = batch_schema_full(label, "distributed", &dist_client);
    assert_eq!(
        &emb_schema, py_schema,
        "[{label}] embedded client RecordBatch full schema (name, type, nullable) mismatch vs PySpark 4.3.0"
    );
    assert_eq!(
        &dist_schema, py_schema,
        "[{label}] distributed client RecordBatch full schema (name, type, nullable) mismatch vs PySpark 4.3.0"
    );

    let emb_rows = batches_to_typed_rows(&emb_client);
    let dist_rows = batches_to_typed_rows(&dist_client);
    assert_eq!(&emb_rows, py_rows, "[{label}] embedded typed rows mismatch vs PySpark 4.3.0");
    assert_eq!(&dist_rows, py_rows, "[{label}] distributed typed rows mismatch vs PySpark 4.3.0");
}

fn build_sales_parquet(dir: &Path) {
    fs::create_dir_all(dir).expect("mkdir sales");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("grp", ArrowType::Int64, false),
        ArrowField::new("id", ArrowType::Int64, false),
        ArrowField::new("val", ArrowType::Int64, true),
        ArrowField::new("tie", ArrowType::Int64, false),
    ]));
    let parts: &[&[(i64, i64, Option<i64>, i64)]] = &[
        &[(1, 0, Some(10), 1), (1, 1, None, 1), (1, 2, Some(20), 2), (1, 3, Some(30), 3)],
        &[(2, 0, Some(5), 1), (2, 1, Some(15), 2), (2, 2, None, 2), (2, 3, Some(25), 3)],
        &[(3, 1, Some(100), 1), (3, 2, Some(200), 2)],
        &[(4, 1, Some(7), 1)],
    ];
    for (i, rows) in parts.iter().enumerate() {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.2))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.3))),
            ],
        )
        .unwrap();
        write_parquet_batch(&dir.join(format!("part-{i:02}.parquet")), &batch);
    }
}

#[tokio::test]
async fn gate_p3_window_embedded_distributed_and_pyspark_parity() {
    let tmp = TempDir::new("window");
    let sales_dir = tmp.path().join("sales");
    build_sales_parquet(&sales_dir);
    let tables = HashMap::from([("sales", sales_dir.clone())]);

    let queries: &[(&str, &str, bool)] = &[
        (
            "ranking_and_dist",
            "SELECT grp, id, \
                row_number() OVER (PARTITION BY grp ORDER BY tie, id) AS rn, \
                rank() OVER (PARTITION BY grp ORDER BY tie) AS rk, \
                dense_rank() OVER (PARTITION BY grp ORDER BY tie) AS drk, \
                ntile(2) OVER (PARTITION BY grp ORDER BY tie, id) AS nt, \
                percent_rank() OVER (PARTITION BY grp ORDER BY tie) AS pr, \
                cume_dist() OVER (PARTITION BY grp ORDER BY tie) AS cd \
             FROM sales ORDER BY grp, id",
            true,
        ),
        (
            "offset_and_value",
            "SELECT grp, id, \
                lag(val, 1, -1L) OVER (PARTITION BY grp ORDER BY id) AS lg_def, \
                lead(val, 1) OVER (PARTITION BY grp ORDER BY id) AS ld_null, \
                lag(val, -1, 0L) OVER (PARTITION BY grp ORDER BY id) AS lg_neg, \
                lag(val, 1) IGNORE NULLS OVER (PARTITION BY grp ORDER BY id) AS lg_ign, \
                first_value(val) IGNORE NULLS OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS fv_ign, \
                last_value(val) IGNORE NULLS OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS lv_ign \
             FROM sales ORDER BY grp, id",
            true,
        ),
        (
            "framed_aggregates_rows_and_range",
            "SELECT grp, id, \
                count(*) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS cnt_rows, \
                count(val) OVER (PARTITION BY grp ORDER BY tie RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cnt_range, \
                min(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS mn, \
                max(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN CURRENT ROW AND 1 FOLLOWING) AS mx, \
                sum(val) OVER (PARTITION BY grp ORDER BY tie RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS sm_range, \
                avg(val) OVER (PARTITION BY grp) AS av_part, \
                sum(val) OVER () AS sm_global \
             FROM sales ORDER BY grp, id",
            false,
        ),
        (
            "multi_stage_and_external_scalar_filter",
            "SELECT grp, id, \
                row_number() OVER (PARTITION BY grp + 1 ORDER BY id + 1) AS rn_ext, \
                sum(CAST(CASE WHEN id > 0 THEN 10 DIV id ELSE 0L END AS INT)) FILTER (WHERE id > 0) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS guarded_div_sum \
             FROM sales ORDER BY grp, id",
            true,
        ),
    ];

    let py_queries: Vec<(&str, &str)> = queries.iter().map(|(n, s, _)| (*n, *s)).collect();
    let pyspark = run_pyspark_batch(&tables, &py_queries);

    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;

    for &(label, sql, check_two_workers) in queries {
        let read = analyze_parquet_sql(sql, &tables);
        let envelope = lower_read_to_plan(&read).unwrap_or_else(|e| panic!("[{label}] lower: {e}"));
        assert!(
            envelope
                .nodes
                .iter()
                .any(|n| matches!(n, PlanNode::Window { .. })),
            "[{label}] expected PlanNode::Window"
        );

        let emb_batches = embedded
            .execute_envelope(&envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] embedded: {e}"));

        let dist_exec = if check_two_workers {
            cluster.execute_and_assert_two_workers(&envelope, label).await
        } else {
            cluster
                .client()
                .execute_plan_job_mode(&envelope)
                .await
                .unwrap_or_else(|e| panic!("[{label}] dist: {e}"))
        };

        let (py_schema, py_rows) = &pyspark[label];
        assert_full_parity(label, &read, &emb_batches, &dist_exec.batches, py_schema, py_rows);
    }

    // Negative window checks.
    for (sql, expected_marker) in [
        (
            "SELECT sum(CAST(id AS DECIMAL(10, 2))) OVER (ORDER BY id) FROM range(3)",
            "[U-window-call]",
        ),
        (
            "SELECT avg(CAST(id AS DECIMAL(10, 2))) OVER (ORDER BY id) FROM range(3)",
            "[U-window-call]",
        ),
        (
            "SELECT row_number() OVER (PARTITION BY id) FROM range(3)",
            "WINDOW_FUNCTION_FRAME_NOT_ORDERED",
        ),
        (
            "SELECT sum(id) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 1 PRECEDING) FROM range(3)",
            "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON",
        ),
        (
            "SELECT sum(id) OVER (RANGE BETWEEN CURRENT ROW AND CURRENT ROW) FROM range(3)",
            "DATATYPE_MISMATCH.RANGE_FRAME_WITHOUT_ORDER",
        ),
        (
            "SELECT sum(id) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED FOLLOWING AND CURRENT ROW) FROM range(3)",
            "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_INVALID_BOUND",
        ),
        (
            "SELECT sum(id) OVER (ORDER BY id ROWS BETWEEN 1L PRECEDING AND CURRENT ROW) FROM range(3)",
            "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_UNACCEPTED_TYPE",
        ),
        (
            "SELECT ntile(2L) OVER (ORDER BY id) FROM range(3)",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        ),
        (
            "SELECT lag(id, 2147483648) OVER (ORDER BY id) FROM range(3)",
            "CAST_OVERFLOW",
        ),
        (
            "SELECT count() OVER (ORDER BY id) FROM range(3)",
            "WRONG_NUM_ARGS.WITH_SUGGESTION",
        ),
        (
            "SELECT count(*) OVER (ORDER BY k RANGE BETWEEN CURRENT ROW AND 0.1 FOLLOWING) FROM VALUES (0.1e0),(0.2e0) t(k)",
            "[U-window-call]",
        ),
    ] {
        let err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .expect(sql);
        assert!(
            err.message().contains(expected_marker),
            "{sql}: expected {expected_marker}, got {err}"
        );
    }

    // Placement-time exactness / overflow rejections:
    // 1. Unproved integer window SUM overflow.
    // 2. Sliding window AVG precision loss (Astra P1-08 counterexample).
    // 3. Unproved bounded-integer RANGE offset overflow (Astra P1-07).
    for sql in [
        "SELECT sum(x) OVER (ORDER BY x) FROM VALUES (9223372036854775807L), (1L) t(x)",
        "SELECT i, avg(v) OVER (ORDER BY i ROWS BETWEEN CURRENT ROW AND 3 FOLLOWING) \
         FROM VALUES (0, 0L), (1, 18014398509481984L), (2, -18014398509481984L), (3, 1L), (4, 0L) AS t(i, v)",
        "SELECT count(*) OVER (ORDER BY k RANGE BETWEEN CURRENT ROW AND 1 FOLLOWING) \
         FROM VALUES (9223372036854775807L) t(k)",
    ] {
        let read = analyze_sql(sql);
        let err = compile_embedded(read, &AtomicBool::new(false)).unwrap_err();
        assert!(err.message().contains("[U-window-call]"), "{sql}: {err}");
    }

    cluster.stop().await;
}

#[tokio::test]
async fn gate_p3_cte_embedded_distributed_and_pyspark_parity() {
    let tmp = TempDir::new("cte");
    let sales_dir = tmp.path().join("sales");
    build_sales_parquet(&sales_dir);
    let tables = HashMap::from([("sales", sales_dir.clone())]);

    let queries: &[(&str, &str, bool, bool)] = &[
        ("unused_cte", "WITH dead AS (SELECT id FROM range(5)) SELECT 42 AS v", false, false),
        (
            "nested_shadowing",
            "WITH a AS (SELECT 3 AS x), b AS (WITH a AS (SELECT x + 1 AS x FROM a) SELECT * FROM a) SELECT * FROM b",
            false,
            true,
        ),
        (
            "chained_cte",
            "WITH a AS (SELECT grp, val FROM sales WHERE val IS NOT NULL), \
                  b AS (SELECT grp, sum(val) AS s FROM a GROUP BY grp) \
             SELECT grp, s FROM b ORDER BY grp",
            true,
            true,
        ),
        (
            "cte_self_join",
            "WITH c AS (SELECT grp, sum(val) AS s FROM sales WHERE val IS NOT NULL GROUP BY grp) \
             SELECT a.grp, a.s, b.s AS s2 FROM c a JOIN c b ON a.grp = b.grp ORDER BY a.grp",
            true,
            true,
        ),
        (
            "cte_union_dual_arms",
            "WITH c AS (SELECT grp, id FROM sales WHERE id <= 1) \
             SELECT grp, id FROM c UNION ALL SELECT grp, id + 10L FROM c ORDER BY grp, id",
            true,
            true,
        ),
    ];

    let py_queries: Vec<(&str, &str)> = queries.iter().map(|(n, s, _, _)| (*n, *s)).collect();
    let pyspark = run_pyspark_batch(&tables, &py_queries);

    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;

    for &(label, sql, check_two_workers, expect_with_ctes) in queries {
        let read = analyze_parquet_sql(sql, &tables);
        let envelope = lower_read_to_plan(&read).unwrap_or_else(|e| panic!("[{label}] lower: {e}"));
        if expect_with_ctes {
            assert!(
                envelope
                    .nodes
                    .iter()
                    .any(|n| matches!(n, PlanNode::WithCtes { .. })),
                "[{label}] expected PlanNode::WithCtes"
            );
            assert!(
                envelope
                    .nodes
                    .iter()
                    .any(|n| matches!(n, PlanNode::CteRef { .. })),
                "[{label}] expected PlanNode::CteRef"
            );
        }

        let emb_batches = embedded
            .execute_envelope(&envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] embedded: {e}"));
        let dist_exec = if check_two_workers {
            cluster.execute_and_assert_two_workers(&envelope, label).await
        } else {
            cluster
                .client()
                .execute_plan_job_mode(&envelope)
                .await
                .unwrap_or_else(|e| panic!("[{label}] dist: {e}"))
        };

        let (py_schema, py_rows) = &pyspark[label];
        assert_full_parity(label, &read, &emb_batches, &dist_exec.batches, py_schema, py_rows);
    }

    // Negative CTE checks.
    for (sql, expected_marker) in [
        (
            "WITH a AS (SELECT * FROM missing_cte_table) SELECT 1",
            "TABLE_OR_VIEW_NOT_FOUND",
        ),
        (
            "WITH a AS (SELECT * FROM missing_cte_source), b AS (SELECT * FROM a) SELECT 42",
            "TABLE_OR_VIEW_NOT_FOUND",
        ),
        (
            "WITH self_ref AS (SELECT * FROM self_ref) SELECT * FROM self_ref",
            "TABLE_OR_VIEW_NOT_FOUND",
        ),
        (
            "WITH a AS (SELECT rand() AS r) SELECT a.r = b.r FROM a CROSS JOIN a b",
            "[U-multi]",
        ),
        // Self-join over fallible CTE still fails closed because GooseDB propagate.rs skips NotEq.
        (
            "WITH c AS (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) \
             SELECT a.r, b.r FROM c a JOIN c b ON a.id = b.id WHERE a.id <> 1",
            "[U-multi]",
        ),
        // Per-consumer column pruning over fallible CTE still fails closed (SharedCteExec).
        (
            "WITH c AS (SELECT id, CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS BIGINT) x FROM range(2)) \
             SELECT id FROM c UNION ALL SELECT x FROM c WHERE id > 0",
            "[U-multi]",
        ),
        // P1-09: transitive multi-ref fallible CTE chain (`a -> b -> two consumers`).
        (
            "WITH a AS (SELECT id, 10 DIV (id - 1) AS v FROM range(3)), b AS (SELECT * FROM a) \
             SELECT v FROM b WHERE id <> 1 UNION ALL SELECT v FROM b WHERE id <> 1",
            "[U-multi]",
        ),
        // Opus P2 #7: multi-referenced CTE containing a fallible scalar subquery (`TOO_MANY_ROWS`).
        (
            "WITH a AS (SELECT (SELECT id FROM range(2)) AS s) \
             SELECT s FROM a UNION ALL SELECT s FROM a",
            "[U-multi]",
        ),
    ] {
        let err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .expect(sql);
        assert!(
            err.message().contains(expected_marker),
            "{sql}: expected {expected_marker}, got {err}"
        );
    }

    let dup_err = crate::from_sql::parse_query("WITH a AS (SELECT 1), a AS (SELECT 2) SELECT * FROM a")
        .unwrap_err();
    assert!(dup_err.message().contains("DUPLICATED_CTE_NAMES"), "{dup_err}");

    // P1-09: IN subquery over fallible CTE executes with Spark 4.3.0 parity (raises DIVIDE_BY_ZERO).
    let cte_in_sql = "\
        WITH a AS (SELECT id, 10 DIV (id - 1) AS v FROM range(3)) \
        SELECT id FROM range(3) WHERE id IN (SELECT id FROM a WHERE v > 0)";
    let cte_in_plan = analyze_plan(crate::from_sql::parse_query(cte_in_sql).unwrap());
    let cte_in_env = lower_read_to_plan(&cte_in_plan).unwrap();
    let emb_err = embedded.execute_envelope(&cte_in_env).await.unwrap_err();
    assert_eq!(emb_err.condition, "DIVIDE_BY_ZERO", "embedded P1-09: {emb_err:?}");
    let dist_err = cluster.client().execute_plan(&cte_in_env).await.unwrap_err();
    assert_eq!(dist_err.condition, "DIVIDE_BY_ZERO", "distributed P1-09: {dist_err:?}");

    cluster.stop().await;
}

#[tokio::test]
async fn gate_p3_subquery_embedded_distributed_and_pyspark_parity() {
    let tmp = TempDir::new("subquery");
    let sales_dir = tmp.path().join("sales");
    build_sales_parquet(&sales_dir);

    let rhs_dir = tmp.path().join("rhs");
    fs::create_dir_all(&rhs_dir).unwrap();
    let rhs_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", ArrowType::Int64, false),
        ArrowField::new("threshold", ArrowType::Int64, false),
    ]));
    for (i, rows) in [vec![(1i64, 15i64), (2, 10)], vec![(3, 150), (5, 0)]]
        .into_iter()
        .enumerate()
    {
        let batch = RecordBatch::try_new(
            Arc::clone(&rhs_schema),
            vec![
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
            ],
        )
        .unwrap();
        write_parquet_batch(&rhs_dir.join(format!("part-{i:02}.parquet")), &batch);
    }

    let tables = HashMap::from([("sales", sales_dir.clone()), ("rhs", rhs_dir.clone())]);

    let queries: &[(&str, &str, bool)] = &[
        (
            "scalar_zero_and_one_row",
            "SELECT (SELECT id FROM range(0)) AS zero_row, (SELECT max(val) FROM sales) AS one_row",
            false,
        ),
        (
            "exists_and_not_exists",
            "SELECT grp, id FROM sales s \
             WHERE EXISTS (SELECT 1 FROM rhs r WHERE r.k = s.grp AND s.val > r.threshold) \
             ORDER BY grp, id",
            true,
        ),
        (
            "not_exists_correlated",
            "SELECT grp, id FROM sales s \
             WHERE NOT EXISTS (SELECT 1 FROM rhs r WHERE r.k = s.grp) \
             ORDER BY grp, id",
            true,
        ),
        (
            "in_not_in_3vl_null_rhs_select",
            "SELECT x, \
                x IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y)) AS in_null, \
                x NOT IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y)) AS not_in_null, \
                NOT (x = 2 AND x IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y))) AS demorgan_and, \
                NOT (x = 99 OR x IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y))) AS demorgan_or, \
                (x IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y))) IS NULL AS in_is_null \
             FROM VALUES (1), (2), (CAST(NULL AS INT)) t1(x) ORDER BY x NULLS FIRST",
            false,
        ),
        (
            "in_not_in_empty_rhs",
            "SELECT x, \
                x IN (SELECT id FROM range(0)) AS in_empty, \
                x NOT IN (SELECT id FROM range(0)) AS not_in_empty \
             FROM VALUES (1L), (CAST(NULL AS BIGINT)) t1(x) ORDER BY x NULLS FIRST",
            false,
        ),
        (
            "in_not_in_where",
            "SELECT x FROM VALUES (1), (2), (CAST(NULL AS INT)) t1(x) \
             WHERE x IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y)) ORDER BY x",
            false,
        ),
        (
            "not_in_where_with_null",
            "SELECT x FROM VALUES (1), (2), (CAST(NULL AS INT)) t1(x) \
             WHERE x NOT IN (SELECT y FROM VALUES (1), (CAST(NULL AS INT)) t2(y)) ORDER BY x",
            false,
        ),
        (
            "correlated_count_empty_group",
            "SELECT r.k, (SELECT count(*) FROM sales s WHERE s.grp = r.k) AS cnt \
             FROM rhs r ORDER BY r.k",
            true,
        ),
        (
            "correlated_non_equi",
            "SELECT grp, id, (SELECT count(*) FROM rhs r WHERE r.threshold < s.val) AS below_cnt \
             FROM sales s WHERE val IS NOT NULL ORDER BY grp, id",
            true,
        ),
        (
            "having_subquery",
            "SELECT grp, sum(val) AS s FROM sales WHERE val IS NOT NULL GROUP BY grp \
             HAVING sum(val) > (SELECT avg(threshold) FROM rhs) ORDER BY grp",
            true,
        ),
        (
            "nested_two_level_correlation",
            "SELECT r.k FROM rhs r \
             WHERE EXISTS ( \
                 SELECT 1 FROM sales s WHERE s.grp = r.k AND EXISTS ( \
                     SELECT 1 FROM VALUES (20L), (200L) v(x) WHERE v.x = s.val \
                 ) \
             ) ORDER BY r.k",
            false,
        ),
    ];

    let py_queries: Vec<(&str, &str)> = queries.iter().map(|(n, s, _)| (*n, *s)).collect();
    let pyspark = run_pyspark_batch(&tables, &py_queries);

    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;

    for &(label, sql, check_two_workers) in queries {
        let read = analyze_parquet_sql(sql, &tables);
        let envelope = lower_read_to_plan(&read).unwrap_or_else(|e| panic!("[{label}] lower: {e}"));

        let emb_batches = embedded
            .execute_envelope(&envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] embedded: {e}"));
        let dist_exec = if check_two_workers {
            cluster.execute_and_assert_two_workers(&envelope, label).await
        } else {
            cluster
                .client()
                .execute_plan_job_mode(&envelope)
                .await
                .unwrap_or_else(|e| panic!("[{label}] dist: {e}"))
        };

        let (py_schema, py_rows) = &pyspark[label];
        assert_full_parity(label, &read, &emb_batches, &dist_exec.batches, py_schema, py_rows);
    }

    // Explicit depth=2 outer correlation (`OuterColumn { depth: 2, .. }`) verified across
    // Embedded + 2-worker DistributedCluster.
    {
        let depth2_sql = "SELECT r.k FROM rhs r \
            WHERE EXISTS ( \
                SELECT 1 FROM sales s WHERE s.grp = r.k AND EXISTS ( \
                    SELECT 1 FROM VALUES (20L), (200L) v(x) WHERE v.x = s.val AND r.k <= 2 \
                ) \
            ) ORDER BY r.k";
        let read = analyze_parquet_sql(depth2_sql, &tables);
        let env = lower_read_to_plan(&read).expect("lower depth=2 correlation");
        assert!(
            env.exprs
                .iter()
                .any(|e| matches!(e, goose_plan::ExprNode::OuterColumn { depth: 2, .. })),
            "expected OuterColumn with depth=2 in PlanEnvelope"
        );
        let emb_rows = batches_to_typed_rows(&embedded.execute_envelope(&env).await.unwrap());
        let dist_rows =
            batches_to_typed_rows(&cluster.client().execute_plan(&env).await.unwrap().batches);
        assert_eq!(emb_rows, vec![vec![TypedVal::Int64(1)]]);
        assert_eq!(dist_rows, vec![vec![TypedVal::Int64(1)]]);
    }

    // Scalar subquery >1 row -> SCALAR_SUBQUERY_TOO_MANY_ROWS (SQLSTATE 21000) on BOTH Embedded and DistributedCluster!
    {
        let read = analyze_sql("SELECT (SELECT id FROM range(2))");
        let envelope = lower_read_to_plan(&read).unwrap();
        let emb_err = embedded
            .execute_envelope(&envelope)
            .await
            .expect_err("embedded scalar >1 row must fail");
        assert_eq!(emb_err.condition, "SCALAR_SUBQUERY_TOO_MANY_ROWS", "{emb_err:?}");
        assert_eq!(emb_err.sql_state.as_deref(), Some("21000"), "{emb_err:?}");
        assert_eq!(emb_err.exception_kind, SparkExceptionKind::SparkException, "{emb_err:?}");

        let dist_err = cluster
            .client()
            .execute_plan(&envelope)
            .await
            .expect_err("distributed scalar >1 row must fail");
        assert_eq!(dist_err.condition, "SCALAR_SUBQUERY_TOO_MANY_ROWS", "{dist_err:?}");
        assert_eq!(dist_err.sql_state.as_deref(), Some("21000"), "{dist_err:?}");
    }

    // Spark Connect proto `WithRelations` + `SubqueryExpression` (SCALAR, EXISTS, IN sharing
    // duplicate identical `plan_id` + `.outer()` `plan_id` column resolution + conflict rejection).
    {
        use pb::expression::{ExprType as E, UnresolvedAttribute, UnresolvedFunction};
        use pb::relation::RelType as R;
        use pb::subquery_expression::SubqueryType;

        let rel = |id: i64, kind: R| pb::Relation {
            common: Some(pb::RelationCommon {
                plan_id: Some(id),
                ..Default::default()
            }),
            rel_type: Some(kind),
        };
        let col_expr = |name: &str, pid: i64| pb::Expression {
            expr_type: Some(E::UnresolvedAttribute(UnresolvedAttribute {
                unparsed_identifier: name.into(),
                plan_id: Some(pid),
                ..Default::default()
            })),
            ..Default::default()
        };
        let alias_expr = |name: &str, child: pb::Expression| pb::Expression {
            expr_type: Some(E::Alias(Box::new(pb::expression::Alias {
                expr: Some(Box::new(child)),
                name: vec![name.into()],
                metadata: None,
            }))),
            ..Default::default()
        };

        // Outer: range(3) with plan_id = 0. Inner: range(1, 3) with plan_id = 1, filtered by inner.id == outer.id (plan_id = 0), wrapped in plan_id = 2.
        let outer_rel = rel(0, R::Range(pb::Range { start: Some(0), end: 3, step: 1, num_partitions: None }));
        let inner_base = rel(1, R::Range(pb::Range { start: Some(1), end: 3, step: 1, num_partitions: None }));
        let eq_cond = pb::Expression {
            expr_type: Some(E::UnresolvedFunction(UnresolvedFunction {
                function_name: "==".into(),
                arguments: vec![col_expr("id", 1), col_expr("id", 0)],
                ..Default::default()
            })),
            ..Default::default()
        };
        let inner_filtered = rel(
            2,
            R::Filter(Box::new(pb::Filter {
                input: Some(Box::new(inner_base)),
                condition: Some(eq_cond),
            })),
        );

        let sub_scalar = pb::Expression {
            expr_type: Some(E::SubqueryExpression(pb::SubqueryExpression {
                plan_id: 2,
                subquery_type: SubqueryType::Scalar as i32,
                ..Default::default()
            })),
            ..Default::default()
        };
        let sub_exists = pb::Expression {
            expr_type: Some(E::SubqueryExpression(pb::SubqueryExpression {
                plan_id: 2,
                subquery_type: SubqueryType::Exists as i32,
                ..Default::default()
            })),
            ..Default::default()
        };
        let sub_in = pb::Expression {
            expr_type: Some(E::SubqueryExpression(pb::SubqueryExpression {
                plan_id: 2,
                subquery_type: SubqueryType::In as i32,
                in_subquery_values: vec![col_expr("id", 0)],
                ..Default::default()
            })),
            ..Default::default()
        };
        let proj = rel(
            3,
            R::Project(Box::new(pb::Project {
                input: Some(Box::new(outer_rel)),
                expressions: vec![
                    col_expr("id", 0),
                    alias_expr("sc", sub_scalar),
                    alias_expr("ex", sub_exists),
                    alias_expr("in_s", sub_in),
                ],
            })),
        );
        let sort = rel(
            4,
            R::Sort(Box::new(pb::Sort {
                input: Some(Box::new(proj)),
                order: vec![pb::expression::SortOrder {
                    child: Some(Box::new(col_expr("id", 3))),
                    direction: pb::expression::sort_order::SortDirection::Ascending as i32,
                    null_ordering: pb::expression::sort_order::NullOrdering::SortNullsFirst as i32,
                }],
                is_global: Some(true),
            })),
        );
        // Pass identical duplicate plan_id = 2 three times (exact PySpark 4.3.0 wire shape!).
        let with_rels = rel(
            5,
            R::WithRelations(Box::new(pb::WithRelations {
                root: Some(Box::new(sort)),
                references: vec![
                    inner_filtered.clone(),
                    inner_filtered.clone(),
                    inner_filtered.clone(),
                ],
            })),
        );
        let plan = crate::from_proto::plan_with_default(&with_rels, "parquet")
            .expect("decode WithRelations with identical duplicate plan_id");
        let read = analyze_plan(plan);
        let env = lower_read_to_plan(&read).expect("lower WithRelations");
        let emb_rows = batches_to_typed_rows(&embedded.execute_envelope(&env).await.unwrap());
        let dist_rows = batches_to_typed_rows(&cluster.client().execute_plan(&env).await.unwrap().batches);
        let expected = vec![
            vec![TypedVal::Int64(0), TypedVal::Null, TypedVal::Bool(false), TypedVal::Bool(false)],
            vec![TypedVal::Int64(1), TypedVal::Int64(1), TypedVal::Bool(true), TypedVal::Bool(true)],
            vec![TypedVal::Int64(2), TypedVal::Int64(2), TypedVal::Bool(true), TypedVal::Bool(true)],
        ];
        assert_eq!(emb_rows, expected);
        assert_eq!(dist_rows, expected);

        // P2-06 (Opus P2 #9): proto subquery SELECT directly projecting an outer column
        // carrying the outer `plan_id`.
        let outer_proj_sub = rel(
            12,
            R::Project(Box::new(pb::Project {
                input: Some(Box::new(rel(11, R::Range(pb::Range { start: Some(0), end: 1, step: 1, num_partitions: None })))),
                expressions: vec![col_expr("id", 0)],
            })),
        );
        let outer_proj_scalar = pb::Expression {
            expr_type: Some(E::SubqueryExpression(pb::SubqueryExpression {
                plan_id: 12,
                subquery_type: SubqueryType::Scalar as i32,
                ..Default::default()
            })),
            ..Default::default()
        };
        let outer_proj_root = rel(
            13,
            R::Sort(Box::new(pb::Sort {
                input: Some(Box::new(rel(
                    14,
                    R::Project(Box::new(pb::Project {
                        input: Some(Box::new(rel(0, R::Range(pb::Range { start: Some(0), end: 2, step: 1, num_partitions: None })))),
                        expressions: vec![col_expr("id", 0), alias_expr("outer_copy", outer_proj_scalar)],
                    })),
                ))),
                order: vec![pb::expression::SortOrder {
                    child: Some(Box::new(col_expr("id", 14))),
                    direction: pb::expression::sort_order::SortDirection::Ascending as i32,
                    null_ordering: pb::expression::sort_order::NullOrdering::SortNullsFirst as i32,
                }],
                is_global: Some(true),
            })),
        );
        let outer_proj_with = rel(
            15,
            R::WithRelations(Box::new(pb::WithRelations {
                root: Some(Box::new(outer_proj_root)),
                references: vec![outer_proj_sub],
            })),
        );
        let op_plan = crate::from_proto::plan_with_default(&outer_proj_with, "parquet").unwrap();
        let op_read = analyze_plan(op_plan);
        let op_env = lower_read_to_plan(&op_read).unwrap();
        let op_expected = vec![
            vec![TypedVal::Int64(0), TypedVal::Int64(0)],
            vec![TypedVal::Int64(1), TypedVal::Int64(1)],
        ];
        assert_eq!(batches_to_typed_rows(&embedded.execute_envelope(&op_env).await.unwrap()), op_expected);
        assert_eq!(batches_to_typed_rows(&cluster.client().execute_plan(&op_env).await.unwrap().batches), op_expected);

        // Conflicting duplicate plan_id must be rejected cleanly!
        let conflicting = rel(
            2,
            R::Range(pb::Range { start: Some(0), end: 5, step: 1, num_partitions: None }),
        );
        let bad_with = rel(
            6,
            R::WithRelations(Box::new(pb::WithRelations {
                root: Some(Box::new(rel(7, R::Range(pb::Range { start: Some(0), end: 1, step: 1, num_partitions: None })))),
                references: vec![inner_filtered, conflicting],
            })),
        );
        let err = crate::from_proto::plan_with_default(&bad_with, "parquet").unwrap_err();
        assert!(err.message().contains("conflicting WithRelations"), "{err}");
    }

    // Negative subquery checks.
    for (sql, expected_marker) in [
        ("SELECT id FROM range(3) ORDER BY (SELECT 1)", "[U-subquery]"),
        ("SELECT (SELECT rand())", "[U-subquery]"),
        (
            "SELECT (SELECT 1, 2)",
            "INVALID_SUBQUERY_EXPRESSION.SCALAR_SUBQUERY_RETURN_MORE_THAN_ONE_OUTPUT_COLUMN",
        ),
        // Opus P2 #6: correlated scalar subquery inside JOIN ON rejected matching Spark 4.3.0.
        (
            "SELECT * FROM VALUES (1),(2) a(x) JOIN VALUES (1),(2) b(y) \
             ON a.x = (SELECT max(z) FROM VALUES (1),(2) c(z) WHERE c.z = b.y)",
            "UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.UNSUPPORTED_CORRELATED_SCALAR_SUBQUERY",
        ),
    ] {
        let err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .expect(sql);
        assert!(
            err.message().contains(expected_marker),
            "{sql}: expected {expected_marker}, got {err}"
        );
    }

    // Fallible scalar subqueries are now admitted: raise DIVIDE_BY_ZERO when evaluated,
    // succeed when safe, fold under LIMIT 0, and preserve conditional demand guards under CASE/WHERE
    // (both embedded and distributed, matching live PySpark 4.3.0).
    let err_plan = analyze_plan(crate::from_sql::parse_query("SELECT (SELECT 1 DIV id FROM range(1))").unwrap());
    let err_env = lower_read_to_plan(&err_plan).unwrap();
    let err = embedded.execute_envelope(&err_env).await.unwrap_err();
    assert_eq!(err.condition, "DIVIDE_BY_ZERO", "{err:?}");
    let dist_err = cluster.client().execute_plan(&err_env).await.unwrap_err();
    assert_eq!(dist_err.condition, "DIVIDE_BY_ZERO", "{dist_err:?}");

    let ok_plan = analyze_plan(crate::from_sql::parse_query("SELECT (SELECT id + 1 FROM range(1))").unwrap());
    let ok_env = lower_read_to_plan(&ok_plan).unwrap();
    let ok_rows = batches_to_typed_rows(&embedded.execute_envelope(&ok_env).await.unwrap());
    assert_eq!(ok_rows, vec![vec![TypedVal::Int64(1)]]);

    let empty_plan = analyze_plan(
        crate::from_sql::parse_query("SELECT * FROM (SELECT (SELECT CAST('bad' AS INT)) x) q LIMIT 0").unwrap(),
    );
    let empty_env = lower_read_to_plan(&empty_plan).unwrap();
    let empty_rows = batches_to_typed_rows(&embedded.execute_envelope(&empty_env).await.unwrap());
    assert!(empty_rows.is_empty());

    // P1-1: Conditional demand paths over fallible subqueries (uncorrelated & correlated)
    // must preserve guard placement and NEVER hoist the subquery into an unconditional Project.
    for (label, sql, expected) in [
        (
            "uncorrelated_case_alias",
            "SELECT CASE WHEN id < 0 THEN s ELSE 42L END \
             FROM (SELECT id, (SELECT 1 DIV 0) AS s FROM range(3)) q ORDER BY id",
            vec![vec![TypedVal::Int64(42)], vec![TypedVal::Int64(42)], vec![TypedVal::Int64(42)]],
        ),
        (
            "correlated_case_alias",
            "SELECT CASE WHEN id <> 0 THEN s ELSE 42L END \
             FROM (SELECT id, (SELECT 1 DIV t.id) AS s FROM range(3) t) q ORDER BY id",
            vec![vec![TypedVal::Int64(42)], vec![TypedVal::Int64(1)], vec![TypedVal::Int64(0)]],
        ),
        (
            "correlated_outer_ref_fallible_case_alias",
            "SELECT CASE WHEN id <> 0 THEN s ELSE 42L END \
             FROM (SELECT id, (SELECT t.v) AS s FROM (SELECT id, 1 DIV id AS v FROM range(3)) t) q \
             ORDER BY id",
            vec![vec![TypedVal::Int64(42)], vec![TypedVal::Int64(1)], vec![TypedVal::Int64(0)]],
        ),
        (
            "correlated_where_and",
            "SELECT id FROM range(3) t \
             WHERE id > 0 AND (SELECT max(10 DIV s.id) FROM range(3) s WHERE s.id = t.id) > 1 \
             ORDER BY id",
            vec![vec![TypedVal::Int64(1)], vec![TypedVal::Int64(2)]],
        ),
        (
            "outer_ref_demanded_in_where_then_filtered_agg",
            "SELECT MAX(x) FILTER (WHERE p) \
             FROM (SELECT CAST(s AS INT) AS x, p FROM VALUES ('1', true), ('2', false) t(s, p)) q \
             WHERE (SELECT q.x) > 0",
            vec![vec![TypedVal::Int32(1)]],
        ),
    ] {
        let plan = analyze_plan(crate::from_sql::parse_query(sql).unwrap());
        let env = lower_read_to_plan(&plan).unwrap();
        let emb_rows = batches_to_typed_rows(&embedded.execute_envelope(&env).await.unwrap());
        assert_eq!(emb_rows, expected, "embedded {label}");
        let dist_rows =
            batches_to_typed_rows(&cluster.client().execute_plan(&env).await.unwrap().batches);
        assert_eq!(dist_rows, expected, "distributed {label}");
    }

    cluster.stop().await;
}

#[tokio::test]
async fn gate_p3_combined_and_schema_evolution() {
    let tmp = TempDir::new("combined");
    let sales_dir = tmp.path().join("sales");
    build_sales_parquet(&sales_dir);
    let tables = HashMap::from([("sales", sales_dir.clone())]);

    // 1. Combined query: CTE self-join + correlated subquery + window + final sort.
    let combined_sql = "\
        WITH per_grp AS ( \
            SELECT grp, sum(val) AS total_val, count(*) AS cnt \
            FROM sales WHERE val IS NOT NULL GROUP BY grp \
        ) \
        SELECT a.grp, a.total_val, b.cnt, \
               (SELECT count(*) FROM sales s WHERE s.grp = a.grp AND s.val IS NOT NULL) AS non_null_rows, \
               rank() OVER (ORDER BY a.total_val DESC) AS rk \
        FROM per_grp a JOIN per_grp b ON a.grp = b.grp \
        ORDER BY rk, a.grp";

    let pyspark = run_pyspark_batch(&tables, &[("combined", combined_sql)]);
    let read = analyze_parquet_sql(combined_sql, &tables);
    let envelope = lower_read_to_plan(&read).expect("lower combined");
    assert!(envelope.nodes.iter().any(|n| matches!(n, PlanNode::WithCtes { .. })));
    assert!(envelope.nodes.iter().any(|n| matches!(n, PlanNode::Window { .. })));

    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;

    let emb_batches = embedded.execute_envelope(&envelope).await.unwrap();
    let dist_exec = cluster
        .execute_and_assert_two_workers(&envelope, "combined")
        .await;

    let (py_schema, py_rows) = &pyspark["combined"];
    assert_full_parity("combined", &read, &emb_batches, &dist_exec.batches, py_schema, py_rows);

    // 2. Schema evolution guards (`expected_schema` mandatory on normal, row-count-only, and
    //    heterogeneous missing-column scans).
    let evo_file = tmp.path().join("evo.parquet");
    let schema_ab = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", ArrowType::Int64, false),
        ArrowField::new("b", ArrowType::Int64, false),
    ]));
    let batch_ab = RecordBatch::try_new(
        Arc::clone(&schema_ab),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![10, 20])),
        ],
    )
    .unwrap();
    write_parquet_batch(&evo_file, &batch_ab);

    let evo_tables = HashMap::from([("evo", evo_file.clone())]);
    let normal_read = analyze_parquet_sql("SELECT a, b FROM evo ORDER BY a", &evo_tables);
    let normal_env = lower_read_to_plan(&normal_read).unwrap();
    let count_read = analyze_parquet_sql("SELECT count(*) AS c FROM evo", &evo_tables);
    let count_env = lower_read_to_plan(&count_read).unwrap();

    // Every external Parquet TableScan MUST carry `expected_schema: Some(...)`.
    for env in [&normal_env, &count_env] {
        for node in &env.nodes {
            if let PlanNode::TableScan { expected_schema, .. } = node {
                assert!(
                    expected_schema.is_some(),
                    "Parquet TableScan must populate mandatory expected_schema: {node:?}"
                );
            }
        }
    }

    // Also verify heterogeneous Parquet missing-column scan populates expected_schema on every scan!
    let het_f1 = tmp.path().join("het1.parquet");
    let het_f2 = tmp.path().join("het2.parquet");
    write_parquet_batch(&het_f1, &batch_ab);
    let batch_a_only = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new("a", ArrowType::Int64, false)])),
        vec![Arc::new(Int64Array::from(vec![3]))],
    )
    .unwrap();
    write_parquet_batch(&het_f2, &batch_a_only);
    let het_plan = Plan::new(Node::Files(Arc::new(RawScan {
        format: "parquet",
        paths: vec![
            het_f1.to_string_lossy().into_owned(),
            het_f2.to_string_lossy().into_owned(),
        ],
        options: BTreeMap::new(),
        schema: Some(vec![
            IrField { name: "a".into(), ty: SparkType::Long, nullable: true },
            IrField { name: "b".into(), ty: SparkType::Long, nullable: true },
        ]),
    })));
    let het_read = analyze_plan(het_plan);
    let het_env = lower_read_to_plan(&het_read).unwrap();
    for node in &het_env.nodes {
        if let PlanNode::TableScan { expected_schema, .. } = node {
            assert!(
                expected_schema.is_some(),
                "heterogeneous Parquet TableScan must populate mandatory expected_schema: {node:?}"
            );
        }
    }

    // Now swap same-type columns `(a, b)` -> `(b, a)` on disk AFTER compilation and verify
    // both Embedded and DistributedCluster reject both `normal_env` and `count_env`!
    let schema_ba = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("b", ArrowType::Int64, false),
        ArrowField::new("a", ArrowType::Int64, false),
    ]));
    let batch_ba = RecordBatch::try_new(
        schema_ba,
        vec![
            Arc::new(Int64Array::from(vec![10, 20])),
            Arc::new(Int64Array::from(vec![1, 2])),
        ],
    )
    .unwrap();
    write_parquet_batch(&evo_file, &batch_ba);

    for (tag, env) in [("normal", &normal_env), ("row_count_only", &count_env)] {
        let emb_err = embedded
            .execute_envelope(env)
            .await
            .expect_err(&format!("[{tag}] embedded must catch swapped columns"));
        assert!(
            emb_err.message.to_ascii_lowercase().contains("schema")
                || emb_err.message.contains("expected"),
            "[{tag}] unexpected embedded schema error: {emb_err:?}"
        );
        let dist_err = cluster
            .client()
            .execute_plan(env)
            .await
            .expect_err(&format!("[{tag}] distributed must catch swapped columns"));
        assert!(
            dist_err.message.to_ascii_lowercase().contains("schema")
                || dist_err.message.contains("expected"),
            "[{tag}] unexpected distributed schema error: {dist_err:?}"
        );
    }

    cluster.stop().await;
}

#[tokio::test]
async fn gate_p3_review_fixes_pyspark_parity() {
    let tmp = TempDir::new("review_fixes");

    // P1-02 tables: single BIGINT column `[10, 20]` and single VARCHAR column `["a", "b", "c"]`.
    let bigint_file = tmp.path().join("t_bigint.parquet");
    let bigint_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new("v", ArrowType::Int64, false)])),
        vec![Arc::new(Int64Array::from(vec![10i64, 20]))],
    )
    .unwrap();
    write_parquet_batch(&bigint_file, &bigint_batch);

    let varchar_file = tmp.path().join("t_varchar.parquet");
    let varchar_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new("s", ArrowType::Utf8, false)])),
        vec![Arc::new(arrow_array::StringArray::from(vec!["a", "b", "c"]))],
    )
    .unwrap();
    write_parquet_batch(&varchar_file, &varchar_batch);

    let tables = HashMap::from([
        ("t_bigint", bigint_file),
        ("t_varchar", varchar_file),
    ]);

    let queries: &[(&str, &str)] = &[
        // P1-01: nested IF / CASE / HAVING filter fusion must not hoist non-dominating branch guards.
        (
            "p1_01_nested_if_a",
            "SELECT id FROM range(6) WHERE IF(id > 2, IF(id > 3, id < 5, id = 3), id = 1) ORDER BY id",
        ),
        (
            "p1_01_nested_if_b",
            "SELECT id FROM range(3) WHERE IF(id = 0L, IF(id = 1L, 5, 6), 7) = 7 ORDER BY id",
        ),
        (
            "p1_01_nested_case",
            "SELECT id FROM range(6) \
             WHERE CASE WHEN id > 2 THEN CASE WHEN id > 3 THEN id < 5 ELSE id = 3 END ELSE id = 1 END \
             ORDER BY id",
        ),
        (
            "p1_01_nested_if_having",
            "SELECT id, count(*) AS c FROM range(6) GROUP BY id \
             HAVING IF(id > 2, IF(id > 3, id < 5, id = 3), id = 1) ORDER BY id",
        ),
        // P1-02: zero-column scan + Window on BIGINT and VARCHAR tables.
        ("p1_02_zero_col_win_bigint", "SELECT count(*) OVER () AS n FROM t_bigint"),
        ("p1_02_zero_col_win_varchar", "SELECT count(*) OVER () AS n FROM t_varchar"),
        // P1-03: Aggregate -> HAVING -> Window -> Project ordering.
        (
            "p1_03_having_before_win_a",
            "SELECT k, row_number() OVER (ORDER BY k) AS rn \
             FROM VALUES (1),(2),(2) t(k) GROUP BY k HAVING count(*) > 1 ORDER BY k",
        ),
        (
            "p1_03_having_before_win_b",
            "SELECT id, row_number() OVER (ORDER BY id) AS rn \
             FROM range(3) GROUP BY id HAVING id > 0 ORDER BY id",
        ),
        (
            "p1_03_having_agg_alias",
            "SELECT k, count(*) + 1 AS c, row_number() OVER (ORDER BY k) AS rn \
             FROM VALUES (1),(2),(2) t(k) GROUP BY k HAVING c > 2 ORDER BY k",
        ),
        // P1-04 + Opus P2 #5 + P2-01: post-simplify NOT IN, literal NULL IN, exact nullability.
        (
            "p1_04_eq_false_ne_true",
            "SELECT \
                (x IN (SELECT y FROM VALUES (1),(CAST(NULL AS INT)) s(y))) = false AS eq_f, \
                (x IN (SELECT y FROM VALUES (1),(CAST(NULL AS INT)) s(y))) != true AS ne_t, \
                (x = 99 OR x IN (SELECT y FROM VALUES (1),(CAST(NULL AS INT)) s(y))) = false AS or_eq_f \
             FROM VALUES (2) t(x)",
        ),
        (
            "p1_04_null_lit_in_select",
            "SELECT \
                CAST(NULL AS INT) IN (SELECT 1) AS a, \
                CAST(NULL AS INT) IN (SELECT 1 WHERE false) AS b, \
                CAST(NULL AS INT) NOT IN (SELECT 1) AS c, \
                CAST(NULL AS INT) NOT IN (SELECT 1 WHERE false) AS d, \
                (CAST(NULL AS INT) IN (SELECT 1)) = false AS e, \
                (CAST(NULL AS INT) IN (SELECT 1 WHERE false)) = false AS f",
        ),
        (
            "p1_04_null_lit_in_case",
            "SELECT CASE WHEN v THEN 'T' WHEN v IS NULL THEN 'N' ELSE 'F' END AS r \
             FROM (SELECT CAST(NULL AS INT) IN (SELECT 1) AS v)",
        ),
        (
            "p1_04_null_lit_not_in_where_empty",
            "SELECT 1 AS v WHERE CAST(NULL AS INT) NOT IN (SELECT 1 WHERE false)",
        ),
        (
            "p1_04_null_lit_in_where_nonempty",
            "SELECT 1 AS v WHERE CAST(NULL AS INT) IN (SELECT 1)",
        ),
        (
            "p2_01_in_subquery_nullability",
            "SELECT \
                1 IN (SELECT 1) AS a, \
                1 NOT IN (SELECT 2) AS b, \
                1 IN (SELECT CAST(NULL AS INT)) AS c, \
                (1 IN (SELECT 1)) = false AS d",
        ),
        // P1-06: LAG/LEAD preserves value type and casts default (including nullable=false and empty result).
        (
            "p1_06_lag_narrow_default",
            "SELECT lag(x, 1, -1L) OVER (ORDER BY x) AS a FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
        (
            "p1_06_lag_narrow_default_empty",
            "SELECT lag(x, 1, -1L) OVER (ORDER BY x) AS a FROM VALUES (1),(2) t(x) WHERE x > 10",
        ),
        (
            "p1_06_lag_precision_preserved",
            "SELECT lag(9007199254740993L, 1, 0e0) OVER (ORDER BY x) AS a \
             FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
        // R2 P2 #5: LEAD with i32::MIN offset works cleanly without overflow.
        (
            "r2_p2_05_lead_i32_min",
            "SELECT lead(x, -2147483648) OVER (ORDER BY x) AS a FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
        // P2-02: valid empty frame `CURRENT ROW AND 1 PRECEDING`.
        (
            "p2_02_empty_frame",
            "SELECT \
                sum(x) OVER (ORDER BY x ROWS BETWEEN CURRENT ROW AND 1 PRECEDING) AS s, \
                count(*) OVER (ORDER BY x ROWS BETWEEN CURRENT ROW AND 1 PRECEDING) AS c \
             FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
        // P2-03 + P2-04: explicit matching frame on lag/lead + unaliased display names.
        (
            "p2_03_explicit_matching_offset_frame",
            "SELECT \
                lead(x, 1) OVER (ORDER BY x ROWS BETWEEN 1 FOLLOWING AND 1 FOLLOWING) AS ld, \
                lag(x, 1) OVER (ORDER BY x ROWS BETWEEN -1 FOLLOWING AND -1 FOLLOWING) AS lg \
             FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
        (
            "p2_04_unaliased_lag_lead_names",
            "SELECT lag(x, 2) OVER (ORDER BY x), lead(x, 0) OVER (ORDER BY x) \
             FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
        // P2-05: window expression inside InSubquery LHS.
        (
            "p2_05_window_in_subquery_lhs",
            "SELECT row_number() OVER (ORDER BY x) IN (SELECT 1) AS m \
             FROM VALUES (1),(2) t(x) ORDER BY x",
        ),
    ];

    let pyspark = run_pyspark_batch(&tables, queries);
    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;

    for &(label, sql) in queries {
        let read = analyze_parquet_sql(sql, &tables);
        let envelope = lower_read_to_plan(&read).unwrap_or_else(|e| panic!("[{label}] lower: {e}"));
        let emb_batches = embedded
            .execute_envelope(&envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] embedded: {e}"));
        let dist_exec = cluster
            .client()
            .execute_plan(&envelope)
            .await
            .unwrap_or_else(|e| panic!("[{label}] dist: {e}"));
        let (py_schema, py_rows) = &pyspark[label];
        assert_full_parity(label, &read, &emb_batches, &dist_exec.batches, py_schema, py_rows);
    }

    // P1-05: Window FILTER must NOT mask Spark ANSI DIVIDE_BY_ZERO on window aggregate argument.
    {
        let read = analyze_sql(
            "SELECT max(10 DIV x) FILTER (WHERE x > 0) OVER (ORDER BY x) FROM VALUES (0),(1) t(x)",
        );
        let env = lower_read_to_plan(&read).unwrap();
        let emb_err = embedded
            .execute_envelope(&env)
            .await
            .expect_err("P1-05 embedded must throw DIVIDE_BY_ZERO");
        assert_eq!(emb_err.condition, "DIVIDE_BY_ZERO", "{emb_err:?}");
        assert_eq!(emb_err.sql_state.as_deref(), Some("22012"), "{emb_err:?}");
        let dist_err = cluster
            .client()
            .execute_plan(&env)
            .await
            .expect_err("P1-05 distributed must throw DIVIDE_BY_ZERO");
        assert_eq!(dist_err.condition, "DIVIDE_BY_ZERO", "{dist_err:?}");
        assert_eq!(dist_err.sql_state.as_deref(), Some("22012"), "{dist_err:?}");
    }

    // P1-06: LAG default overflow throws CAST_OVERFLOW matching Spark 4.3.0.
    {
        let read = analyze_sql(
            "SELECT lag(x, 1, 3000000000L) OVER (ORDER BY x) AS a FROM VALUES (1),(2) t(x)",
        );
        let env = lower_read_to_plan(&read).unwrap();
        let emb_err = embedded
            .execute_envelope(&env)
            .await
            .expect_err("P1-06 overflow default must fail");
        assert_eq!(emb_err.condition, "CAST_OVERFLOW", "{emb_err:?}");
        let dist_err = cluster
            .client()
            .execute_plan(&env)
            .await
            .expect_err("P1-06 distributed overflow default must fail");
        assert_eq!(dist_err.condition, "CAST_OVERFLOW", "{dist_err:?}");
    }

    // R2 P1 #1: Fallible NullType default (`raise_error('boom')` and multi-row NULL scalar
    // subquery) MUST NOT be folded away to typed NULL — must raise USER_RAISED_EXCEPTION /
    // SCALAR_SUBQUERY_TOO_MANY_ROWS matching Spark 4.3.0!
    {
        let read = analyze_sql(
            "SELECT lag(x, 1, raise_error('boom')) OVER (ORDER BY x) FROM VALUES (1), (2) t(x)",
        );
        let env = lower_read_to_plan(&read).unwrap();
        let emb_err = embedded
            .execute_envelope(&env)
            .await
            .expect_err("R2 P1 #1 embedded must raise USER_RAISED_EXCEPTION");
        assert_eq!(emb_err.condition, "USER_RAISED_EXCEPTION", "{emb_err:?}");
        assert_eq!(emb_err.sql_state.as_deref(), Some("P0001"), "{emb_err:?}");
        let dist_err = cluster
            .client()
            .execute_plan(&env)
            .await
            .expect_err("R2 P1 #1 distributed must raise USER_RAISED_EXCEPTION");
        assert_eq!(dist_err.condition, "USER_RAISED_EXCEPTION", "{dist_err:?}");
        assert_eq!(dist_err.sql_state.as_deref(), Some("P0001"), "{dist_err:?}");

        let sub_read = analyze_sql(
            "SELECT lag(x, 1, (SELECT NULL FROM VALUES (1), (2))) OVER (ORDER BY x) \
             FROM VALUES (1), (2) t(x)",
        );
        let sub_env = lower_read_to_plan(&sub_read).unwrap();
        let sub_emb_err = embedded
            .execute_envelope(&sub_env)
            .await
            .expect_err("R2 P1 #1 embedded NULL scalar subquery must raise SCALAR_SUBQUERY_TOO_MANY_ROWS");
        assert_eq!(sub_emb_err.condition, "SCALAR_SUBQUERY_TOO_MANY_ROWS", "{sub_emb_err:?}");
        let sub_dist_err = cluster
            .client()
            .execute_plan(&sub_env)
            .await
            .expect_err("R2 P1 #1 distributed NULL scalar subquery must raise SCALAR_SUBQUERY_TOO_MANY_ROWS");
        assert_eq!(sub_dist_err.condition, "SCALAR_SUBQUERY_TOO_MANY_ROWS", "{sub_dist_err:?}");
    }

    // R2 P2 #4: Disallowed implicit casts on LAG/LEAD default (e.g. INT -> BOOLEAN,
    // BOOLEAN -> INT, INT -> DATE) rejected with DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE
    // (SQLSTATE 42K09) matching Spark 4.3.0.
    for sql in [
        "SELECT lag(x, 1, 1) OVER (ORDER BY x) FROM VALUES (true), (false) t(x)",
        "SELECT lag(x, 1, true) OVER (ORDER BY x) FROM VALUES (1), (2) t(x)",
        "SELECT lag(x, 1, 1) OVER (ORDER BY x) FROM VALUES (DATE'2020-01-01'), (DATE'2020-01-02') t(x)",
    ] {
        let err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .expect(sql);
        let (class, state) = crate::errors::decode_error_class_and_state(crate::read::numbered(err));
        assert_eq!(class, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "{sql}");
        assert_eq!(state, "42K09", "{sql}");
    }

    // R2 P2 #5: LAG with Int32::MIN (-2147483648) raises ARITHMETIC_OVERFLOW (22003) in ANSI
    // mode, and wraps to -2147483648 (returning NULLs) in legacy mode matching Spark 4.3.0.
    {
        let sql = "SELECT lag(x, -2147483648) OVER (ORDER BY x) FROM VALUES (1), (2) t(x)";
        let ansi_err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .err()
            .expect("ANSI lag(x, -2147483648) must fail with ARITHMETIC_OVERFLOW");
        let (class, state) =
            crate::errors::decode_error_class_and_state(crate::read::numbered(ansi_err));
        assert_eq!(class, "ARITHMETIC_OVERFLOW");
        assert_eq!(state, "22003");

        let legacy_conf = HashMap::from([("spark.sql.ansi.enabled".into(), "false".into())]);
        let legacy_plan = crate::from_sql::parse_query(sql).unwrap();
        let legacy_read = analyze_plan_result(legacy_plan, legacy_conf).unwrap();
        let legacy_schema = arrow_schema_full(&legacy_read);
        assert_eq!(
            legacy_schema,
            vec![(
                "lag(x, -2147483648, NULL) OVER (ORDER BY x ASC NULLS FIRST ROWS BETWEEN -2147483648 FOLLOWING AND -2147483648 FOLLOWING)".into(),
                "Int32".into(),
                true,
            )]
        );
        let legacy_env = lower_read_to_plan(&legacy_read).unwrap();
        let legacy_expected = vec![vec![TypedVal::Null], vec![TypedVal::Null]];
        assert_eq!(
            batches_to_typed_rows(&embedded.execute_envelope(&legacy_env).await.unwrap()),
            legacy_expected
        );
        assert_eq!(
            batches_to_typed_rows(&cluster.client().execute_plan(&legacy_env).await.unwrap().batches),
            legacy_expected
        );
    }

    // P1-03: HAVING cannot contain window functions or reference window aliases.
    for (sql, expected_marker) in [
        (
            "SELECT id, row_number() OVER (ORDER BY id) AS rn FROM range(3) GROUP BY id \
             HAVING row_number() OVER (ORDER BY id) > 1",
            "WINDOW_FUNCTION_NOT_ALLOWED_IN_CLAUSE",
        ),
        (
            "SELECT k, row_number() OVER (ORDER BY k) AS rn FROM VALUES (1),(2),(2) t(k) GROUP BY k \
             HAVING rn > 1",
            "UNRESOLVED_COLUMN",
        ),
    ] {
        let err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .expect(sql);
        assert!(
            err.message().contains(expected_marker),
            "{sql}: expected {expected_marker}, got {err}"
        );
    }

    // P2-09: SCALAR_SUBQUERY_TOO_MANY_ROWS mapping must require ErrorCode::InvalidSql + exact message.
    assert!(
        crate::errors::scalar_subquery_too_many_rows_if_match(
            "Table 'Scalar subquery returned more than one row' not found"
        )
        .is_none()
    );
    assert!(
        crate::errors::scalar_subquery_too_many_rows_if_match(
            "Scalar subquery returned more than one row"
        )
        .is_some()
    );
    let wrong_code_json = serde_json::json!({
        "error": {
            "code": "table_not_found",
            "message": "Scalar subquery returned more than one row"
        }
    });
    assert_ne!(
        crate::plan_backend::http_error_json_to_spark(&wrong_code_json).condition,
        "SCALAR_SUBQUERY_TOO_MANY_ROWS"
    );
    let exact_json = serde_json::json!({
        "error": {
            "code": "invalid_sql",
            "message": "Scalar subquery returned more than one row"
        }
    });
    assert_eq!(
        crate::plan_backend::http_error_json_to_spark(&exact_json).condition,
        "SCALAR_SUBQUERY_TOO_MANY_ROWS"
    );

    cluster.stop().await;
}

/// Formats RecordBatch rows to canonical Spark-comparable strings, preserving `-0.0` vs `+0.0`,
/// `NaN`, `±Inf`, exact Decimal scale, and `NULL`.
fn format_exact_rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    use arrow_array::types::{Decimal128Type, Float32Type, Float64Type};
    let mut out = Vec::new();
    for b in batches {
        for r in 0..b.num_rows() {
            let mut row = Vec::with_capacity(b.num_columns());
            for c in 0..b.num_columns() {
                let col = b.column(c);
                if col.is_null(r) {
                    row.push("NULL".into());
                    continue;
                }
                let s = match col.data_type() {
                    ArrowType::Float32 => {
                        let v = col.as_primitive::<Float32Type>().value(r);
                        if v.is_nan() {
                            "NaN".into()
                        } else {
                            format!("f32:{:08x}", v.to_bits())
                        }
                    }
                    ArrowType::Float64 => {
                        let v = col.as_primitive::<Float64Type>().value(r);
                        if v.is_nan() {
                            "NaN".into()
                        } else {
                            format!("f64:{:016x}", v.to_bits())
                        }
                    }
                    ArrowType::Decimal128(_, scale) => {
                        let raw = col.as_primitive::<Decimal128Type>().value(r);
                        let neg = raw < 0;
                        let mag = raw.unsigned_abs();
                        if *scale <= 0 {
                            format!("{}{mag}", if neg { "-" } else { "" })
                        } else {
                            let div = 10u128.pow(*scale as u32);
                            let whole = mag / div;
                            let frac = mag % div;
                            format!(
                                "{}{whole}.{frac:0width$}",
                                if neg { "-" } else { "" },
                                width = *scale as usize
                            )
                        }
                    }
                    _ => arrow_cast::display::array_value_to_string(col, r).unwrap(),
                };
                row.push(s);
            }
            out.push(row);
        }
    }
    out
}

/// Runs a batch of `(label, ansi, sql)` queries on live PySpark 4.3.0 and returns exact schema
/// triples `(name, simple_type, nullable)` + exact formatted rows (preserving `-0.0` vs `+0.0`,
/// `NaN`, `±Inf`, and Decimal scale).
fn run_pyspark_exact_matrix(
    tables: &HashMap<&str, PathBuf>,
    queries: &[(&str, bool, &str)],
) -> HashMap<String, (Vec<(String, String, bool)>, Vec<Vec<String>>)> {
    let pyspark_bin = resolve_pyspark_python();
    let tables_json: HashMap<String, String> = tables
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.to_string_lossy().into_owned()))
        .collect();
    let queries_json: Vec<Value> = queries
        .iter()
        .map(|(label, ansi, sql)| serde_json::json!([*label, *ansi, *sql]))
        .collect();
    let py_script = r#"
import json, math, struct, sys
from decimal import Decimal
from pyspark.sql import SparkSession

tables = json.loads(sys.argv[1])
queries = json.loads(sys.argv[2])

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("tier2-exact-parity")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

for name, path in tables.items():
    spark.read.parquet(path).createOrReplaceTempView(name)

def fmt(v, dt_str):
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if dt_str == "float":
            return "f32:" + struct.pack(">f", v).hex()
        return "f64:" + struct.pack(">d", v).hex()
    if isinstance(v, Decimal):
        return format(v, "f")
    return str(v)

out = {}
for label, ansi, sql in queries:
    spark.conf.set("spark.sql.ansi.enabled", "true" if ansi else "false")
    df = spark.sql(sql)
    schema = [[f.name, f.dataType.simpleString(), bool(f.nullable)] for f in df.schema.fields]
    types = [s[1] for s in schema]
    rows = [[fmt(cell, dt) for cell, dt in zip(r, types)] for r in df.collect()]
    out[label] = {"schema": schema, "rows": rows}

print("TIER2_PYSPARK:" + json.dumps(out))
spark.stop()
"#;
    let output = std::process::Command::new(&pyspark_bin)
        .env("TZ", "UTC")
        .arg("-c")
        .arg(py_script)
        .arg(serde_json::to_string(&tables_json).unwrap())
        .arg(serde_json::to_string(&queries_json).unwrap())
        .output()
        .expect("spawn PySpark 4.3.0");
    assert!(
        output.status.success(),
        "PySpark 4.3.0 failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("TIER2_PYSPARK:"))
        .unwrap_or_else(|| panic!("missing TIER2_PYSPARK in stdout:\n{stdout}"));
    let parsed: Value = serde_json::from_str(line).expect("parse PySpark JSON");
    parsed
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let schema = v["schema"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| {
                    (
                        t[0].as_str().unwrap().to_owned(),
                        t[1].as_str().unwrap().to_owned(),
                        t[2].as_bool().unwrap(),
                    )
                })
                .collect();
            let rows = v["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    r.as_array()
                        .unwrap()
                        .iter()
                        .map(|c| c.as_str().unwrap().to_owned())
                        .collect()
                })
                .collect();
            (k.clone(), (schema, rows))
        })
        .collect()
}

fn spark_simple_type(dt: &ArrowType) -> String {
    match dt {
        ArrowType::Boolean => "boolean".into(),
        ArrowType::Int8 => "tinyint".into(),
        ArrowType::Int16 => "smallint".into(),
        ArrowType::Int32 => "int".into(),
        ArrowType::Int64 => "bigint".into(),
        ArrowType::Float32 => "float".into(),
        ArrowType::Float64 => "double".into(),
        ArrowType::Utf8 => "string".into(),
        ArrowType::Decimal128(p, s) => format!("decimal({p},{s})"),
        other => format!("{other:?}"),
    }
}

// On its own thread: this future and the binder's unoptimized frames together pass the
// 2 MiB stack of a test thread.
#[test]
fn track_a_tier2_distinct_udafs_and_pushdown_embedded_distributed_and_pyspark_parity() {
    let run = || {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
        runtime.block_on(tier2_distinct_udafs_and_pushdown());
    };
    std::thread::Builder::new().stack_size(8 << 20).spawn(run).unwrap().join().unwrap();
}

async fn tier2_distinct_udafs_and_pushdown() {
    let tmp = TempDir::new("tier2");
    let parquet_dir = tmp.path().join("t_nums");
    fs::create_dir_all(&parquet_dir).unwrap();

    // Write 4 separate Parquet files so the 2-worker distributed cluster assigns splits
    // across BOTH workers (asserted via `execute_and_assert_two_workers`).
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("g", ArrowType::Int64, false),
        ArrowField::new("v_i64", ArrowType::Int64, true),
        ArrowField::new("v_f64", ArrowType::Float64, true),
        ArrowField::new("v_dec", ArrowType::Decimal128(10, 2), true),
    ]));
    for file_idx in 0..4i64 {
        let mut g = Vec::new();
        let mut v_i64 = Vec::new();
        let mut v_f64 = Vec::new();
        let mut v_dec = Vec::new();
        for row in 0..64i64 {
            let grp = (file_idx + row) % 4;
            g.push(grp);
            if grp == 3 {
                v_i64.push(None);
                v_f64.push(None);
                v_dec.push(None);
            } else {
                // Deliberately repeat values across files and rows so DISTINCT deduplicates
                // across workers!
                let val = (row % 5) + grp;
                v_i64.push(Some(val * 10));
                v_f64.push(Some(if val == 0 { -0.0 } else { val as f64 + 0.5 }));
                v_dec.push(Some((val as i128) * 125));
            }
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(g)),
                Arc::new(Int64Array::from(v_i64)),
                Arc::new(arrow_array::Float64Array::from(v_f64)),
                Arc::new(
                    arrow_array::Decimal128Array::from(v_dec)
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        write_parquet_batch(&parquet_dir.join(format!("part-{file_idx}.parquet")), &batch);
    }

    let tables = HashMap::from([("t_nums", parquet_dir.clone())]);

    // Positive parity matrix (Embedded + 2-worker Distributed + live PySpark 4.3.0).
    let queries: Vec<(&str, bool, bool, &str)> = vec![
        // 1. Multi-worker Parquet grouped DISTINCT SUM/AVG/TRY_SUM/TRY_AVG across Long/Double/Decimal + NULL group.
        (
            "parquet_grouped_distinct",
            true,
            true,
            "SELECT g, SUM(DISTINCT v_i64) AS si, AVG(DISTINCT v_i64) AS ai, \
                    TRY_SUM(DISTINCT v_i64) AS tsi, TRY_AVG(DISTINCT v_i64) AS tai, \
                    SUM(DISTINCT v_f64) AS sf, AVG(DISTINCT v_f64) AS af, \
                    SUM(DISTINCT v_dec) AS sd, AVG(DISTINCT v_dec) AS ad, \
                    TRY_SUM(DISTINCT v_dec) AS tsd, TRY_AVG(DISTINCT v_dec) AS tad \
             FROM t_nums GROUP BY g ORDER BY g",
        ),
        // 2. All integral + float + double + decimal + VOID/NULL DISTINCT types.
        (
            "all_numeric_types_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT CAST(x AS TINYINT)), AVG(DISTINCT CAST(x AS TINYINT)), \
                    SUM(DISTINCT CAST(x AS SMALLINT)), AVG(DISTINCT CAST(x AS SMALLINT)), \
                    SUM(DISTINCT CAST(x AS INT)), AVG(DISTINCT CAST(x AS INT)), \
                    SUM(DISTINCT CAST(x AS BIGINT)), AVG(DISTINCT CAST(x AS BIGINT)), \
                    SUM(DISTINCT CAST(x AS FLOAT)), AVG(DISTINCT CAST(x AS FLOAT)), \
                    SUM(DISTINCT CAST(x AS DOUBLE)), AVG(DISTINCT CAST(x AS DOUBLE)), \
                    SUM(DISTINCT CAST(x AS DECIMAL(10, 2))), AVG(DISTINCT CAST(x AS DECIMAL(10, 2))) \
             FROM VALUES (1), (1), (2), (3), (NULL) t(x)",
        ),
        (
            "void_null_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT NULL), AVG(DISTINCT NULL), TRY_SUM(DISTINCT NULL), TRY_AVG(DISTINCT NULL)",
        ),
        (
            "empty_input_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT id), AVG(DISTINCT id), TRY_SUM(DISTINCT id), TRY_AVG(DISTINCT id) FROM range(0)",
        ),
        (
            "empty_grouped_distinct",
            true,
            false,
            "SELECT id, SUM(DISTINCT id), TRY_AVG(DISTINCT id) FROM range(0) GROUP BY id",
        ),
        // 3. Float/Double -0.0, +0.0, NaN, +/-Inf canonicalization (including 2.0 to prove dedup: AVG=1.0 vs 2/3).
        (
            "float_signed_zero_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT x), AVG(DISTINCT x), TRY_SUM(DISTINCT x), TRY_AVG(DISTINCT x) \
             FROM VALUES (-0.0D), (0.0D), (2.0D) t(x)",
        ),
        (
            "float_single_neg_zero_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT x), AVG(DISTINCT x) FROM VALUES (-0.0D) t(x)",
        ),
        (
            "float32_neg_zero_nan_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT CAST(s AS FLOAT)), AVG(DISTINCT CAST(s AS FLOAT)) \
             FROM VALUES ('-0.0'), ('0.0'), ('2.0'), ('NaN'), ('NaN') t(s)",
        ),
        (
            "double_nan_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT CAST(s AS DOUBLE)), AVG(DISTINCT CAST(s AS DOUBLE)) \
             FROM VALUES ('NaN'), ('NaN'), ('1.0') t(s)",
        ),
        (
            "double_inf_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT CAST(s AS DOUBLE)), AVG(DISTINCT CAST(s AS DOUBLE)) \
             FROM VALUES ('Infinity'), ('Infinity'), ('1.0') t(s)",
        ),
        (
            "double_pos_neg_inf_distinct",
            true,
            false,
            "SELECT SUM(DISTINCT CAST(s AS DOUBLE)), AVG(DISTINCT CAST(s AS DOUBLE)) \
             FROM VALUES ('Infinity'), ('-Infinity'), ('Infinity') t(s)",
        ),
        // 4. DISTINCT deduplication prevents ANSI overflow; TRY returns NULL on overflow; Legacy wraps.
        (
            "distinct_prevents_ansi_overflow",
            true,
            false,
            "SELECT SUM(DISTINCT x), TRY_SUM(DISTINCT x), AVG(DISTINCT x), TRY_AVG(DISTINCT x) \
             FROM VALUES (9223372036854775807L), (9223372036854775807L) t(x)",
        ),
        (
            "try_distinct_i64_overflow",
            true,
            false,
            "SELECT TRY_SUM(DISTINCT x), TRY_AVG(DISTINCT x) \
             FROM VALUES (9223372036854775807L), (9223372036854775807L), (1L) t(x)",
        ),
        (
            "legacy_distinct_i64_wrap",
            false,
            false,
            "SELECT SUM(DISTINCT x) FROM VALUES (9223372036854775807L), (9223372036854775807L), (1L) t(x)",
        ),
        (
            "try_distinct_decimal38_overflow",
            true,
            false,
            "SELECT TRY_SUM(DISTINCT CAST(x AS DECIMAL(38, 0))), TRY_AVG(DISTINCT CAST(x AS DECIMAL(38, 0))) \
             FROM VALUES (99999999999999999999999999999999999999), \
                         (99999999999999999999999999999999999999), (1) t(x)",
        ),
        (
            "legacy_distinct_decimal38_overflow_null",
            false,
            false,
            "SELECT SUM(DISTINCT CAST(x AS DECIMAL(38, 0))), AVG(DISTINCT CAST(x AS DECIMAL(38, 0))) \
             FROM VALUES (99999999999999999999999999999999999999), (1) t(x)",
        ),
        // 5. FILTER (WHERE ...) with DISTINCT (including overflow avoidance on filtered-out rows).
        (
            "distinct_filter_basic",
            true,
            false,
            "SELECT SUM(DISTINCT x) FILTER (WHERE p), \
                    AVG(DISTINCT x) FILTER (WHERE p), \
                    TRY_SUM(DISTINCT x) FILTER (WHERE p), \
                    TRY_AVG(DISTINCT x) FILTER (WHERE p) \
             FROM VALUES (true, 10L), (true, 10L), (true, 5L), (false, 9223372036854775807L), (NULL, 999L) t(p, x)",
        ),
        // 6. Newly unlocked push.rs:248 same-side post-join native filters over fallible children.
        (
            "join_same_side_inner_neq",
            true,
            false,
            "SELECT a.id, a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             JOIN range(4) b ON a.id = b.id WHERE a.id <> 1 ORDER BY a.id",
        ),
        (
            "join_same_side_left_or",
            true,
            false,
            "SELECT a.id, a.r, b.id AS bid FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             LEFT JOIN range(2) b ON a.id = b.id WHERE a.id = 0 OR a.id = 3 ORDER BY a.id",
        ),
        (
            "join_same_side_right_unpadded",
            true,
            false,
            "SELECT b.id, b.r FROM range(2) a \
             RIGHT JOIN (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) b ON a.id = b.id \
             WHERE b.id > 1 ORDER BY b.id",
        ),
        (
            "join_same_side_semi_in",
            true,
            false,
            "SELECT a.id, a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             LEFT SEMI JOIN range(4) b ON a.id = b.id WHERE a.id IN (0, 2, 3) ORDER BY a.id",
        ),
        (
            "join_same_side_cross_multi_and",
            true,
            false,
            "SELECT a.id, a.r, b.id AS bid FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             CROSS JOIN range(2) b WHERE a.id <> 1 AND a.id < 3 ORDER BY a.id, b.id",
        ),
        (
            "join_same_side_grouped_child",
            true,
            false,
            "SELECT a.k, a.s FROM (SELECT id AS k, SUM(10 DIV (id - 1)) AS s FROM range(4) GROUP BY id) a \
             JOIN range(4) b ON a.k = b.id WHERE a.k <> 1 ORDER BY a.k",
        ),
        // 7. Newly unlocked push.rs:248 multi-referenced fallible CTEs (`c_pd_cte_union`, `c_pd_cte_filters`).
        (
            "cte_multi_ref_union",
            true,
            false,
            "WITH c AS (SELECT x, 10 DIV (x - 1) AS r FROM range(3) t(x)) \
             SELECT * FROM c WHERE x <> 1 UNION ALL SELECT * FROM c WHERE x <> 1",
        ),
        (
            "cte_multi_ref_disjoint_filters",
            true,
            false,
            "WITH c AS (SELECT id, CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS INT) AS x FROM range(3)) \
             SELECT x FROM c WHERE id = 1 UNION ALL SELECT x FROM c WHERE id = 2",
        ),
        // 8. P1-4 positive counterpart: leading guard before fallible CTE column MUST push into CTE.
        (
            "cte_leading_guard_before_fallible_col",
            true,
            false,
            "WITH c AS (SELECT id, 10 DIV id AS x FROM range(4)) \
             SELECT x FROM c WHERE id > 0L AND (x <=> 10L)",
        ),
        // 9. P2-1 (Astra Round 3): pure grouping-key HAVING conjunct pushes below Aggregate.
        (
            "having_group_key_pushes_past_overflow_agg",
            true,
            false,
            "SELECT k, SUM(v) AS s \
             FROM VALUES (0L, 9223372036854775807L), (0L, 1L), (1L, 2L) t(k, v) \
             GROUP BY k HAVING (SUM(v) <=> 2L) AND k = 1L",
        ),
        // 9b. P2-1 (Astra Round 4): outer WHERE on grouping key pushes past HAVING + Aggregate.
        (
            "outer_where_group_key_pushes_past_having_overflow_agg",
            true,
            false,
            "SELECT k, s FROM (\
                SELECT k, SUM(v) AS s \
                FROM VALUES (0L, 9223372036854775807L), (0L, 1L), (1L, 2L) t(k, v) \
                GROUP BY k HAVING SUM(v) <=> 2L\
             ) q WHERE k = 1L",
        ),
        // 9c. P2-3b (Astra Round 5): LEFT JOIN with filtered right side does NOT propagate
        // right-side filters to left; left-side WHERE safely guards left fallible expr.
        (
            "left_join_filtered_right_preserves_left_admission",
            true,
            false,
            "SELECT a.id, a.r, b.id AS bid \
             FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             LEFT JOIN (SELECT id FROM range(3) WHERE id <> 2L) b ON a.id = b.id \
             WHERE a.id = 0 OR a.id = 3 \
             ORDER BY a.id",
        ),
        // 9d. P2-1b (Round 6): single-ref CTE with native HAVING + native outer WHERE on
        // grouping key pushes `k = 'b'` below Aggregate cleanly in both Spark and GooseDB.
        (
            "cte_native_having_outer_native_group_key_where",
            true,
            false,
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k HAVING SUM(v) <=> 2L\
             ) SELECT k, s FROM q WHERE k = 'b'",
        ),
        // 9e. P2-b (Astra Round 7): LEFT JOIN + `WHERE b.flag IS NULL` (anti-join pattern)
        // does NOT eliminate the outer join (`canFilterOutNull == false`), so it stays admitted.
        (
            "left_join_filtered_right_is_null_stays_admitted",
            true,
            false,
            "SELECT a.id, a.r \
             FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             LEFT JOIN (SELECT id, 1L AS flag FROM range(3) WHERE id <> 2L) b ON a.id = b.id \
             WHERE a.id <> 1L AND b.flag IS NULL \
             ORDER BY a.id",
        ),
        // 9f. Round 8 (Opus Note 1 & Note 2): inlined no-CTE split HAVING + outer WHERE on
        // in-stage grouping key hoists `k = 'b'` unguarded, and decorrelated subquery HAVING
        // conjuncts do not trigger `push.rs:249`.
        (
            "inline_split_having_then_outer_group_key_where",
            true,
            false,
            "SELECT k, s FROM (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k HAVING NOT (s <=> 0L)\
             ) t WHERE k = 'b'",
        ),
        (
            "having_in_subquery_gk_and_group_key",
            true,
            false,
            "SELECT k, SUM(v) AS s \
             FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
             GROUP BY k HAVING k IN (SELECT x FROM VALUES ('b') u(x)) AND k = 'b'",
        ),
        (
            "having_in_subquery_agg_and_group_key",
            true,
            false,
            "SELECT k, SUM(v) AS s \
             FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
             GROUP BY k HAVING SUM(v) IN (SELECT 2L) AND k = 'b'",
        ),
        // 9g. Opus Note 1 (Round 9): fallible `CAST(k AS INT)` not referenced by filters is
        // placed after `WHERE c > 1` and `WHERE k = 'b'`, matching Spark's empty result `[]`.
        (
            "opus_note1_fallible_proj_delayed_after_filters",
            true,
            false,
            "SELECT * FROM (SELECT * FROM (SELECT k, s, c, CAST(k AS INT) AS ki FROM (\
                SELECT k, SUM(v) AS s, COUNT(*) AS c \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k\
             )) WHERE c > 1) WHERE k = 'b'",
        ),
        // 9h. Round 10: cross-CTE reversed order with non-barrier grouping key first
        // (`WHERE k = 'b' AND NOT (s <=> 0L)`) emits a flat leading `AND` so GooseDB pushes
        // `k = 'b'` below `Aggregate`, matching PySpark 4.3.0.
        (
            "cte_reversed_non_barrier_key_first_pushes",
            true,
            false,
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT k, s FROM q WHERE k = 'b' AND NOT (s <=> 0L)",
        ),
        // 9i. Round 11 (Astra & Opus): barrier-touching grouping key `n` as the FINAL conjunct
        // (`HAVING COUNT(*) > 0L AND (n <=> 2L)`) has empty `rest` in `lower_plan.rs`, so it
        // emits flat `AND` and pushes `n <=> 2L` below `Aggregate`, matching PySpark `[(2, 2)]`.
        (
            "having_count_then_barrier_key_last_pushes",
            true,
            false,
            "WITH q AS (\
                SELECT k, SUM(1L) AS n, MAX(v) AS m \
                FROM VALUES ('a', 9223372036854775807L), ('b', 1L), ('c', 2L), ('c', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT n, SUM(m) AS s FROM q GROUP BY n HAVING COUNT(*) > 0L AND (n <=> 2L)",
        ),
        // 10. Opus Round 3 dead-column probe: unused volatile+fallible projection is pruned cleanly.
        (
            "dead_volatile_fallible_column_pruned",
            true,
            false,
            "SELECT id FROM \
             (SELECT id, (random() + 1D) + CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS DOUBLE) AS x \
              FROM range(3)) ORDER BY id",
        ),
    ];

    let pyspark_inputs: Vec<(&str, bool, &str)> =
        queries.iter().map(|&(l, a, _, s)| (l, a, s)).collect();
    let pyspark = run_pyspark_exact_matrix(&tables, &pyspark_inputs);

    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;

    for (label, ansi, assert_two_workers, sql) in &queries {
        let mut conf = HashMap::new();
        if !ansi {
            conf.insert("spark.sql.ansi.enabled".into(), "false".into());
        }
        let parsed = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("[{label}] parse: {e}"));
        let substituted = substitute_tables(parsed, &tables);
        let read = analyze_plan_result(substituted, conf)
            .unwrap_or_else(|e| panic!("[{label}] analyze: {e}"));
        let env = lower_read_to_plan(&read).unwrap_or_else(|e| panic!("[{label}] lower: {e}"));
        let arrow_schema = Arc::new(crate::lower_plan::schema(&read).expect("schema"));

        let emb_raw = embedded
            .execute_envelope(&env)
            .await
            .unwrap_or_else(|e| panic!("[{label}] embedded: {e}"));
        let emb_client = to_client_batches(label, "embedded", &emb_raw, &arrow_schema);

        let dist_exec = if *assert_two_workers {
            cluster.execute_and_assert_two_workers(&env, label).await
        } else {
            cluster
                .client()
                .execute_plan(&env)
                .await
                .unwrap_or_else(|e| panic!("[{label}] distributed: {e}"))
        };
        let dist_client = to_client_batches(label, "distributed", &dist_exec.batches, &arrow_schema);

        let (py_schema, py_rows) = &pyspark[*label];
        for (backend_name, batches) in [("embedded", &emb_client), ("distributed", &dist_client)] {
            let got_schema: Vec<(String, String, bool)> = batches[0]
                .schema()
                .fields()
                .iter()
                .map(|f| (f.name().clone(), spark_simple_type(f.data_type()), f.is_nullable()))
                .collect();
            assert_eq!(
                &got_schema, py_schema,
                "[{label}] {backend_name} schema mismatch vs PySpark 4.3.0"
            );
            let got_rows = format_exact_rows(batches);
            assert_eq!(
                &got_rows, py_rows,
                "[{label}] {backend_name} row mismatch vs PySpark 4.3.0"
            );
        }
    }

    // Exact FILTER semantics on DISTINCT fallible arg (Goose guards argument with FILTER;
    // Spark's RewriteDistinctAggregates Expand evaluates sibling arg before FILTER).
    {
        let sql = "SELECT SUM(DISTINCT 10 DIV id) FILTER (WHERE id > 0), \
                          AVG(DISTINCT 10 DIV id) FILTER (WHERE id > 0), \
                          TRY_SUM(DISTINCT 10 DIV id) FILTER (WHERE id > 0), \
                          TRY_AVG(DISTINCT 10 DIV id) FILTER (WHERE id > 0) \
                   FROM VALUES (0L), (1L), (1L), (2L), (2L) t(id)";
        let read = analyze_plan(crate::from_sql::parse_query(sql).unwrap());
        let env = lower_read_to_plan(&read).unwrap();
        let arrow_schema = Arc::new(crate::lower_plan::schema(&read).expect("schema"));
        let emb_client = to_client_batches(
            "distinct_filter_guarded",
            "embedded",
            &embedded.execute_envelope(&env).await.unwrap(),
            &arrow_schema,
        );
        let dist_client = to_client_batches(
            "distinct_filter_guarded",
            "distributed",
            &cluster.client().execute_plan(&env).await.unwrap().batches,
            &arrow_schema,
        );
        let expected: Vec<Vec<String>> = vec![vec![
            "15".into(),
            format!("f64:{:016x}", 7.5f64.to_bits()),
            "15".into(),
            format!("f64:{:016x}", 7.5f64.to_bits()),
        ]];
        assert_eq!(format_exact_rows(&emb_client), expected);
        assert_eq!(format_exact_rows(&dist_client), expected);
    }

    // ANSI DISTINCT overflow must raise ARITHMETIC_OVERFLOW on both Embedded and Distributed.
    for (label, sql) in [
        (
            "ansi_distinct_i64_overflow",
            "SELECT SUM(DISTINCT x) FROM VALUES (9223372036854775807L), (9223372036854775807L), (1L) t(x)",
        ),
        (
            "ansi_distinct_dec38_sum_overflow",
            "SELECT SUM(DISTINCT CAST(x AS DECIMAL(38, 0))) \
             FROM VALUES (99999999999999999999999999999999999999), (1) t(x)",
        ),
        (
            "ansi_distinct_dec38_avg_overflow",
            "SELECT AVG(DISTINCT CAST(x AS DECIMAL(38, 0))) \
             FROM VALUES (99999999999999999999999999999999999999), (1) t(x)",
        ),
    ] {
        let read = analyze_plan(crate::from_sql::parse_query(sql).unwrap());
        let env = lower_read_to_plan(&read).unwrap();
        let emb_err = embedded.execute_envelope(&env).await.unwrap_err();
        assert_eq!(emb_err.condition, "ARITHMETIC_OVERFLOW", "[{label}] embedded: {emb_err:?}");
        let dist_err = cluster.client().execute_plan(&env).await.unwrap_err();
        assert_eq!(dist_err.condition, "ARITHMETIC_OVERFLOW", "[{label}] distributed: {dist_err:?}");
    }

    // P1 regression: `rand(1)` must NOT be deferred across `Op::Filter` or `Op::Sort`
    // (verifying embedded == distributed execution and invariance vs omitting sibling `r2`).
    for (label, with_r2, without_r2) in [
        (
            "rand_not_deferred_across_filter",
            "SELECT r1 + rand(3) AS v FROM \
             (SELECT rand(1) AS r1, rand(2) AS r2, y FROM VALUES (1), (-1), (2), (-2) t(y)) \
             WHERE y > 0",
            "SELECT r1 + rand(3) AS v FROM \
             (SELECT rand(1) AS r1, y FROM VALUES (1), (-1), (2), (-2) t(y)) \
             WHERE y > 0",
        ),
        (
            "rand_not_deferred_across_sort",
            "SELECT r1 + rand(3) AS v FROM \
             (SELECT rand(1) AS r1, rand(2) AS r2, y FROM VALUES (3), (1), (2) t(y) ORDER BY y)",
            "SELECT r1 + rand(3) AS v FROM \
             (SELECT rand(1) AS r1, y FROM VALUES (3), (1), (2) t(y) ORDER BY y)",
        ),
    ] {
        let env_with = lower_read_to_plan(&analyze_plan(crate::from_sql::parse_query(with_r2).unwrap())).unwrap();
        let env_without = lower_read_to_plan(&analyze_plan(crate::from_sql::parse_query(without_r2).unwrap())).unwrap();
        let emb_with = batches_to_typed_rows(&embedded.execute_envelope(&env_with).await.unwrap());
        let emb_without = batches_to_typed_rows(&embedded.execute_envelope(&env_without).await.unwrap());
        let dist_with = batches_to_typed_rows(&cluster.client().execute_plan(&env_with).await.unwrap().batches);
        assert_eq!(emb_with, emb_without, "[{label}] sibling r2 changed r1 evaluation order");
        assert_eq!(emb_with, dist_with, "[{label}] embedded != distributed");
    }

    // P1-1 & P1-2 (Astra Round 2): volatile single-eval & row-set preservation on Embedded & Distributed.
    {
        let pmod_sql = "SELECT pmod(randn(), 2D) AS v FROM range(1000)";
        let env = lower_read_to_plan(&analyze_plan(crate::from_sql::parse_query(pmod_sql).unwrap())).unwrap();
        for (mode, batches) in [
            ("embedded", embedded.execute_envelope(&env).await.unwrap()),
            ("distributed", cluster.client().execute_plan(&env).await.unwrap().batches),
        ] {
            let vals: Vec<f64> = batches
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<arrow_array::types::Float64Type>().values().iter().copied())
                .collect();
            assert_eq!(vals.len(), 1000, "[pmod_randn] {mode}");
            assert!(
                vals.iter().all(|&v| (0.0..2.0).contains(&v)),
                "[pmod_randn] {mode}: out-of-range value"
            );
        }

        let case_sql = "SELECT id, CASE WHEN id > 0L THEN r1 ELSE rand() END AS v, r2 \
             FROM (SELECT id, randn(0) AS r1, randn(0) AS r2 FROM range(3))";
        let env = lower_read_to_plan(&analyze_plan(crate::from_sql::parse_query(case_sql).unwrap())).unwrap();
        for (mode, batches) in [
            ("embedded", embedded.execute_envelope(&env).await.unwrap()),
            ("distributed", cluster.client().execute_plan(&env).await.unwrap().batches),
        ] {
            let mut total = 0usize;
            let mut checked_pos = 0usize;
            for b in &batches {
                let ids = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
                let vs = b.column(1).as_primitive::<arrow_array::types::Float64Type>();
                let r2s = b.column(2).as_primitive::<arrow_array::types::Float64Type>();
                for i in 0..b.num_rows() {
                    total += 1;
                    if ids.value(i) > 0 {
                        assert_eq!(
                            vs.value(i).to_bits(),
                            r2s.value(i).to_bits(),
                            "[case_randn_sync] {mode} row {}: r1 drifted from r2",
                            ids.value(i)
                        );
                        checked_pos += 1;
                    }
                }
            }
            assert_eq!((total, checked_pos), (3, 2), "[case_randn_sync] {mode}");
        }
    }

    // Post-fallible filter ordering & volatile barrier regression checks
    // (must NEVER let push.rs:248 / inline_cte.rs mask errors).
    for (label, sql, expected_cond) in [
        (
            "post_fallible_and",
            "SELECT x FROM (SELECT id, 10 DIV id AS x FROM range(4)) WHERE x > 3 AND id > 0",
            "DIVIDE_BY_ZERO",
        ),
        (
            "stacked_post_fallible_where",
            "SELECT id, x FROM (SELECT id, x FROM (SELECT id, 10 DIV id AS x FROM range(4)) WHERE x > 3) \
             WHERE id > 0 AND id < 4",
            "DIVIDE_BY_ZERO",
        ),
        (
            "volatile_plus_fallible_cast",
            "SELECT x FROM (SELECT id, random() + CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS DOUBLE) AS x \
             FROM range(3)) WHERE id > 0",
            "CAST_INVALID_INPUT",
        ),
        // P1-3a: intermediate arithmetic over `random()` + fallible `CAST`.
        (
            "volatile_arith_plus_fallible_cast",
            "SELECT x FROM (SELECT id, (random() + 1D) + CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS DOUBLE) AS x \
             FROM range(3)) WHERE id > 0L",
            "CAST_INVALID_INPUT",
        ),
        // P1-3b: intermediate arithmetic over seeded `rand(1)` + fallible `CAST`.
        (
            "seeded_rand_arith_plus_fallible_cast",
            "SELECT x FROM (SELECT id, (rand(1) + 1D) + CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS DOUBLE) AS x \
             FROM range(3)) WHERE id > 0L",
            "CAST_INVALID_INPUT",
        ),
        // P1-4: inlined CTE fallible column tested BEFORE trailing guard `id > 0L`.
        (
            "inlined_cte_fallible_col_before_guard",
            "WITH c AS (SELECT id, 10 DIV id AS x FROM range(4)) \
             SELECT x FROM c WHERE (x <=> 10L) AND id > 0L",
            "DIVIDE_BY_ZERO",
        ),
        // P1-1 (Astra Round 3): stacked WHERE over inlined CTE fallible column (direct & via Project).
        (
            "stacked_where_over_inlined_cte_fallible_col",
            "WITH c AS (SELECT id, 10 DIV id AS x FROM range(4)) \
             SELECT x FROM (SELECT id, x FROM c WHERE x <=> 10L) t WHERE id > 0L",
            "DIVIDE_BY_ZERO",
        ),
        (
            "stacked_where_with_project_over_inlined_cte_fallible_col",
            "WITH c AS (SELECT id, 10 DIV id AS x FROM range(4)) \
             SELECT y FROM (SELECT id, x, id + 1L AS y FROM c WHERE x <=> 10L) t WHERE y > 1L",
            "DIVIDE_BY_ZERO",
        ),
    ] {
        let read = analyze_plan(crate::from_sql::parse_query(sql).unwrap());
        let env = lower_read_to_plan(&read).unwrap();
        let emb_err = embedded.execute_envelope(&env).await.unwrap_err();
        assert_eq!(emb_err.condition, expected_cond, "[{label}] embedded: {emb_err:?}");
        let dist_err = cluster.client().execute_plan(&env).await.unwrap_err();
        assert_eq!(dist_err.condition, expected_cond, "[{label}] distributed: {dist_err:?}");
    }

    // Negative pushdown safety guards that MUST still fail closed.
    let cols_130: String = (1..=130)
        .map(|i| format!("CASE WHEN id = {i} THEN NULL ELSE id END AS k{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let coalesce_130: String = (1..=130)
        .map(|i| format!("k{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let cte_over_budget_sql = format!(
        "WITH c AS (SELECT id, {cols_130}, 10 DIV (id - 1) AS r FROM range(3)) \
         SELECT r FROM c WHERE COALESCE({coalesce_130}, 0L) > 0L \
         UNION ALL \
         SELECT r FROM c WHERE COALESCE({coalesce_130}, 0L) > 0L"
    );
    // P2-4 (Astra Round 3): 130-column COALESCE filter moved inside the CTE definition itself.
    let cte_internal_over_budget_sql = format!(
        "WITH c AS (SELECT id, 10 DIV id AS x FROM \
         (SELECT id, {cols_130} FROM range(3)) t \
         WHERE COALESCE({coalesce_130}, 0L) >= 0L) \
         SELECT x FROM c WHERE id <=> 1L \
         UNION ALL \
         SELECT x FROM c WHERE id <=> 1L"
    );
    // P1 & P2-c (Astra Round 6 & 7): 70 chained HAVING conjuncts on genuinely overflow-possible
    // input with `lower(k) = 'b'` at the FIRST conjunct and at the LAST conjunct — must finish
    // instantaneously (iterative O(N), zero depth truncation) AND reject both with `[U-agg-filter]`.
    // Built as a balanced parenthesized AND tree so sqlparser stays shallow on a 2MB test stack
    // while `Placement` still linearizes all 71 conjuncts into a 71-deep `Kind::Guard` chain!
    {
        fn balanced_and(terms: &[String]) -> String {
            if terms.len() == 1 {
                return terms[0].clone();
            }
            let mid = terms.len() / 2;
            format!("({} AND {})", balanced_and(&terms[..mid]), balanced_and(&terms[mid..]))
        }
        let base_terms: Vec<String> = (1..=70).map(|i| format!("(SUM(v) <> {i}L)")).collect();
        let mut first_terms = vec!["lower(k) = 'b'".to_string()];
        first_terms.extend(base_terms.iter().cloned());
        let mut last_terms = base_terms;
        last_terms.push("lower(k) = 'b'".to_string());
        for (pos, having_clause) in [
            ("first", balanced_and(&first_terms)),
            ("last", balanced_and(&last_terms)),
        ] {
            let sql_70 = format!(
                "SELECT k, SUM(v) AS s \
                 FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) \
                 GROUP BY k HAVING {having_clause}"
            );
            let err = crate::from_sql::parse_query(&sql_70)
                .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
                .and_then(|mut read| {
                    crate::analyze::place::place_for_plan(&mut read)?;
                    Ok(read)
                })
                .err()
                .unwrap_or_else(|| panic!("70-conjunct HAVING ({pos}) must reject [U-agg-filter]"));
            assert!(
                err.message().contains("[U-agg-filter]"),
                "70-conjunct HAVING ({pos}): expected [U-agg-filter], got {err}"
            );
        }
    }

    // P2 (Astra Round 8): 40-layer `COALESCE(p, p)` DAG (`2^40` paths) over a `LEFT JOIN`
    // must evaluate in O(N) via memoization in `eval_with_padded_null`: `p40 IS NULL` stays
    // admitted while `p40 IS NOT NULL` flips `LeftOuter -> Inner` and rejects with `[U-join]`.
    {
        use crate::ir::{Expr as IrExpr, Node as IrNode, Plan as IrPlan};
        let col = |name: &str| IrExpr::Column {
            name: vec![name.to_string()],
            plan_id: None,
        };
        let mut plan = crate::from_sql::parse_query(
            "SELECT a.id, a.r, b.flag AS p0 \
             FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
             LEFT JOIN (SELECT id, 1L AS flag FROM range(3) WHERE id <> 1L) b ON a.id = b.id",
        )
        .unwrap();
        for i in 1..=40 {
            let prev = format!("p{}", i - 1);
            let cur = format!("p{i}");
            plan = IrPlan {
                plan_id: None,
                node: IrNode::Project {
                    input: Some(Box::new(plan)),
                    exprs: vec![
                        col("id"),
                        col("r"),
                        IrExpr::Alias {
                            expr: Box::new(IrExpr::Function {
                                name: "coalesce".to_string(),
                                args: vec![col(&prev), col(&prev)],
                                distinct: false,
                                filter: None,
                            }),
                            name: cur,
                        },
                    ],
                },
            };
        }
        let is_null_plan = IrPlan {
            plan_id: None,
            node: IrNode::Filter {
                input: Box::new(plan.clone()),
                cond: IrExpr::Function {
                    name: "and".to_string(),
                    args: vec![
                        IrExpr::Function {
                            name: "not".to_string(),
                            args: vec![IrExpr::Function {
                                name: "==".to_string(),
                                args: vec![col("id"), IrExpr::Literal(crate::ir::Literal::Long(1))],
                                distinct: false,
                                filter: None,
                            }],
                            distinct: false,
                            filter: None,
                        },
                        IrExpr::Function {
                            name: "isnull".to_string(),
                            args: vec![col("p40")],
                            distinct: false,
                            filter: None,
                        },
                    ],
                    distinct: false,
                    filter: None,
                },
            },
        };
        let mut read_ok = analyze_plan_result(is_null_plan, HashMap::new()).unwrap();
        crate::analyze::place::place_for_plan(&mut read_ok)
            .expect("40-layer COALESCE(p, p) IS NULL over LEFT JOIN must stay admitted");

        let is_not_null_plan = IrPlan {
            plan_id: None,
            node: IrNode::Filter {
                input: Box::new(plan),
                cond: IrExpr::Function {
                    name: "isnotnull".to_string(),
                    args: vec![col("p40")],
                    distinct: false,
                    filter: None,
                },
            },
        };
        let err = analyze_plan_result(is_not_null_plan, HashMap::new())
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .expect("40-layer COALESCE(p, p) IS NOT NULL over LEFT JOIN must reject [U-join]");
        assert!(
            err.message().contains("[U-join]"),
            "40-layer COALESCE(p, p) IS NOT NULL: expected [U-join], got {err}"
        );
    }

    // P2-4 (Astra Round 4): exact connecting-AND boundary with projected non-constant
    // boolean columns (`p = b1 OR ...`, `q = c1 OR ...`) where `total_pred_nodes` is small (5)
    // and `total_subst_nodes` hits the cap:
    // - 16-col `p`/`q` without `WHERE f`: subst = 31 + 31 + 1 = 63 <= 64 -> admitted.
    // - 16-col `p`/`q` WITH `WHERE f`:    subst = 1 + 31 + 31 + 1 + 1 = 65 > 64 -> `[U-multi]`.
    // - 32-col `p`/`q` WITH `WHERE f` (Astra 128/129): subst = 129 > 64 -> `[U-multi]`.
    let make_bool_cte_sql = |width: usize, with_where_f: bool| -> String {
        let col_names: String = std::iter::once("id".to_string())
            .chain(std::iter::once("f".to_string()))
            .chain((1..=width).map(|i| format!("b{i}")))
            .chain((1..=width).map(|i| format!("c{i}")))
            .collect::<Vec<_>>()
            .join(", ");
        let row = |id: i64, f_val: bool, bc_val: bool| -> String {
            let mut items = Vec::with_capacity(2 + 2 * width);
            items.push(format!("{id}L"));
            items.push(f_val.to_string());
            for _ in 0..(2 * width) {
                items.push(bc_val.to_string());
            }
            format!("({})", items.join(", "))
        };
        let b_or: String = (1..=width).map(|i| format!("b{i}")).collect::<Vec<_>>().join(" OR ");
        let c_or: String = (1..=width).map(|i| format!("c{i}")).collect::<Vec<_>>().join(" OR ");
        let where_clause = if with_where_f { " WHERE f" } else { "" };
        format!(
            "WITH c AS (SELECT id, 10 DIV id AS x, ({b_or}) AS p, ({c_or}) AS q FROM \
             VALUES {}, {}, {} t({col_names}){where_clause}) \
             SELECT x FROM c WHERE p \
             UNION ALL \
             SELECT x FROM c WHERE q",
            row(0, true, false),
            row(1, true, true),
            row(2, false, false),
        )
    };
    {
        let sql_63 = make_bool_cte_sql(16, false);
        let mut read_63 = analyze_plan_result(
            crate::from_sql::parse_query(&sql_63).unwrap(),
            HashMap::new(),
        )
        .unwrap();
        crate::analyze::place::place_for_plan(&mut read_63)
            .expect("63-node substituted multi-ref CTE without WHERE f must be admitted");
    }
    let cte_boundary_65_sql = make_bool_cte_sql(16, true);
    let cte_boundary_129_sql = make_bool_cte_sql(32, true);
    let negative_cases: Vec<(&str, &str)> = vec![
        // Opposite-side equi-key NotEq (`propagate.rs:641` does not propagate NotEq).
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             JOIN range(3) b ON a.id = b.id WHERE b.id <> 1",
            "[U-join]",
        ),
        // P2-5: CROSS JOIN + WHERE equi-join key + opposite-side NotEq (both orders).
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             CROSS JOIN range(3) b WHERE a.id = b.id AND b.id <> 1L",
            "[U-join]",
        ),
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             CROSS JOIN range(3) b WHERE b.id <> 1L AND a.id = b.id",
            "[U-join]",
        ),
        // P2-3 (Astra Round 3): CROSS JOIN with child-stage filter on opposite side + WHERE equi-join.
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             CROSS JOIN (SELECT id FROM range(3) WHERE id <> 1L) b WHERE a.id = b.id",
            "[U-join]",
        ),
        // P2-3 (Astra Round 4): explicit JOIN ON over fallible child with filtered opposite child.
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             JOIN (SELECT id FROM range(3) WHERE id <> 1L) b ON a.id = b.id",
            "[U-join]",
        ),
        // P2-3a (Astra Round 5): JOIN ON residual filtering opposite side over fallible child.
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             JOIN range(3) b ON a.id = b.id AND b.id <> 1L",
            "[U-join]",
        ),
        // P2-3b (Astra Round 6): LEFT JOIN + outer WHERE on right side triggers Spark
        // `EliminateOuterJoin` -> `Inner`, re-enabling right->left filter propagation.
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             LEFT JOIN (SELECT id, 1L AS flag FROM range(3) WHERE id <> 1L) b ON a.id = b.id \
             WHERE b.flag IS NOT NULL",
            "[U-join]",
        ),
        // Astra P1 #3 (Round 8): LEFT JOIN -> GROUP BY b.flag HAVING f IS NOT NULL triggers
        // Spark `PushDownPredicates` -> `EliminateOuterJoin` -> `InferFiltersFromConstraints`.
        (
            "SELECT f FROM (\
                SELECT b.flag AS f \
                FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(4)) a \
                LEFT JOIN (SELECT id, 1L AS flag FROM range(3) WHERE id <> 1L) b ON a.id = b.id\
             ) t GROUP BY f HAVING f IS NOT NULL",
            "[U-join]",
        ),
        // Astra P1 #1 / Opus Note 1 (Round 8): split cross-CTE filter (`WHERE NOT (s <=> 0L)`
        // then outer `WHERE k = 'b'`) wraps `k = 'b'` in a CASE barrier -> `[U-agg-filter]`.
        (
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT k, s FROM (SELECT k, s FROM q WHERE NOT (s <=> 0L)) t WHERE k = 'b'",
            "[U-agg-filter]",
        ),
        // Astra P1 #2 (Round 8): mixed statically-bounded `SUM(1L)` + overflowing `SUM(v)` CTE
        // (`WHERE NOT (n <=> 0L) AND k = 'b'`) lowers `k = 'b'` behind CASE -> `[U-agg-filter]`.
        (
            "WITH q AS (\
                SELECT k, SUM(v) AS s, SUM(1L) AS n \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT k, s FROM q WHERE NOT (n <=> 0L) AND k = 'b'",
            "[U-agg-filter]",
        ),
        // Astra P1 (Round 9): outer `GROUP BY n` where `n` comes from inner `SUM(1L)`
        // (in `barrier_ids` / `lower_plan.rs`'s `fallible_ids`) is excluded from
        // `in_stage_agg_keys`, so `HAVING NOT (s <=> 0L) AND (n <=> 2L)` rejects `[U-agg-filter]`.
        (
            "WITH q AS (\
                SELECT k, SUM(1L) AS n, MAX(v) AS m \
                FROM VALUES ('a', 9223372036854775807L), ('b', 1L), ('c', 2L), ('c', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT n, SUM(m) AS s FROM q GROUP BY n HAVING NOT (s <=> 0L) AND (n <=> 2L)",
            "[U-agg-filter]",
        ),
        // Astra Round 10: reversed order `HAVING (n <=> 2L) AND NOT (s <=> 0L)` (and with a
        // non-barrier second conjunct `COUNT(*) > 0L`, or across a CTE) starts a `CASE` group
        // at `n <=> 2L` because `n` is in `barrier_ids` -> rejects `[U-agg-filter]`.
        (
            "WITH q AS (\
                SELECT k, SUM(1L) AS n, MAX(v) AS m \
                FROM VALUES ('a', 9223372036854775807L), ('b', 1L), ('c', 2L), ('c', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT n, SUM(m) AS s FROM q GROUP BY n HAVING (n <=> 2L) AND NOT (s <=> 0L)",
            "[U-agg-filter]",
        ),
        (
            "WITH q AS (\
                SELECT k, SUM(1L) AS n, MAX(v) AS m \
                FROM VALUES ('a', 9223372036854775807L), ('b', 1L), ('c', 2L), ('c', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT n, SUM(m) AS s FROM q GROUP BY n HAVING (n <=> 2L) AND COUNT(*) > 0L",
            "[U-agg-filter]",
        ),
        (
            "WITH q AS (\
                SELECT k, SUM(1L) AS n, MAX(v) AS m \
                FROM VALUES ('a', 9223372036854775807L), ('b', 1L), ('c', 2L), ('c', 2L) t(k, v) \
                GROUP BY k\
             ), q2 AS (SELECT n, SUM(m) AS s FROM q GROUP BY n) \
             SELECT n, s FROM q2 WHERE (n <=> 2L) AND NOT (s <=> 0L)",
            "[U-agg-filter]",
        ),
        // Opus Note 1 (Round 9): when a fallible `Let` (`10 DIV c`) runs before a stacked
        // `Op::Filter` (`WHERE d > 0` then `WHERE k = 'b'`), `seen_fallible_slot` marks the
        // filter as a `CASE`-barrier anchor and rejects `[U-agg-filter]`.
        (
            "SELECT k, s FROM (\
                SELECT k, s, c, 10 DIV c AS d FROM (\
                    SELECT k, SUM(v) AS s, COUNT(*) AS c \
                    FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                    GROUP BY k\
                ) WHERE 10 DIV c > 0L\
             ) WHERE k = 'b'",
            "[U-agg-filter]",
        ),
        // P2-1 (Astra Round 5): ExternalScalar pure grouping-key filter above overflow-possible Aggregate.
        (
            "SELECT k, s FROM (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) \
                GROUP BY k HAVING SUM(v) <=> 2L\
             ) q WHERE lower(k) = 'b'",
            "[U-agg-filter]",
        ),
        // P2-1a (Astra Round 6): nullable grouping key + HAVING `(SUM(v) <=> 2L) AND lower(k) = 'b'`
        // wraps `lower(k)` in `Kind::Guard`; stripping guards still catches `[U-agg-filter]`.
        (
            "SELECT k, SUM(v) AS s \
             FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L), (CAST(NULL AS STRING), 3L) t(k, v) \
             GROUP BY k HAVING (SUM(v) <=> 2L) AND lower(k) = 'b'",
            "[U-agg-filter]",
        ),
        // P2-1b (Astra Round 5): same via CTE boundary.
        (
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) \
                GROUP BY k HAVING SUM(v) <=> 2L\
             ) SELECT k, s FROM q WHERE lower(k) = 'b'",
            "[U-agg-filter]",
        ),
        // P2-1b (Round 6): CTE with ExternalScalar HAVING blocks outer native `k = 'b'` via push.rs:249.
        (
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k HAVING lower(CAST(SUM(v) AS STRING)) = '2'\
             ) SELECT k, s FROM q WHERE k = 'b'",
            "[U-agg-filter]",
        ),
        // Opus B1 (Round 7): same-Filter mixed ExternalScalar HAVING + pure grouping-key conjunct.
        (
            "SELECT k, SUM(v) AS s \
             FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
             GROUP BY k HAVING lower(CAST(SUM(v) AS STRING)) = '2' AND k = 'b'",
            "[U-agg-filter]",
        ),
        // Astra P1 (Round 7): cross-CTE pure grouping-key conjunct guarded by non-gk predicate
        // (`NOT (s <=> 0L) AND k = 'b'`) lowers to CASE and cannot be hoisted unguarded.
        (
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k\
             ) SELECT k, s FROM q WHERE NOT (s <=> 0L) AND k = 'b'",
            "[U-agg-filter]",
        ),
        // Opus B2 (Round 7): outer overflowing Aggregate over inner CTE with ExternalScalar HAVING
        // must preserve inner non-pushability.
        (
            "WITH q AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('a', 9223372036854775807L), ('a', 1L), ('b', 2L) t(k, v) \
                GROUP BY k HAVING lower(CAST(SUM(v) AS STRING)) = '2'\
             ) SELECT k, SUM(s) FROM q GROUP BY k HAVING k = 'b'",
            "[U-agg-filter]",
        ),
        // Opus N1 (Round 7): single-ref CTE over UNION ALL (no `[U-multi]` partial demand)
        // propagates overflow-agg key lineage to outer `WHERE lower(k) = 'b'` -> `[U-agg-filter]`.
        (
            "WITH u AS (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) GROUP BY k \
                UNION ALL \
                SELECT 'C' AS k, 3L AS s\
             ) SELECT k, s FROM u WHERE lower(k) = 'b'",
            "[U-agg-filter]",
        ),
        // Opus N2 (Round 7): float/double grouping key marked coarse by GooseDB `push.rs:619`
        // rejects `HAVING d = 1.0D` over overflowing SUM with `[U-agg-filter]`.
        (
            "SELECT d, SUM(v) AS s \
             FROM VALUES (0.0D, 9223372036854775807L), (0.0D, 1L), (1.0D, 2L) t(d, v) \
             GROUP BY d HAVING d = 1.0D",
            "[U-agg-filter]",
        ),
        // Opus N1 & N2: overflow-agg key lineage through UNION ALL (also fails closed at
        // `[U-multi]` partial demand) and outer non-overflow Aggregate (`[U-agg-filter]`).
        (
            "SELECT k, s FROM (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) GROUP BY k \
                UNION ALL \
                SELECT 'C' AS k, 3L AS s\
             ) u WHERE lower(k) = 'b'",
            "[U-multi]",
        ),
        (
            "SELECT k, MAX(s) AS m FROM (\
                SELECT k, SUM(v) AS s \
                FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) GROUP BY k\
             ) q GROUP BY k HAVING lower(k) = 'b'",
            "[U-agg-filter]",
        ),
        // P2-3b (Astra Round 3): nested join exporting opposite-side equi-key over fallible child.
        (
            "SELECT j.r FROM (\
                SELECT a.r, b.id AS bid FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
                JOIN range(3) b ON a.id = b.id\
             ) j JOIN range(3) c ON j.bid = c.id WHERE j.bid <> 1L",
            "[U-join]",
        ),
        // Padded outer-join side.
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             RIGHT JOIN range(3) b ON a.id = b.id WHERE a.id <> 1",
            "[U-join]",
        ),
        (
            "SELECT b.r FROM range(3) a \
             LEFT JOIN (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) b ON a.id = b.id \
             WHERE b.id <> 1",
            "[U-join]",
        ),
        // Same-side filter containing an ExternalScalar (`push.rs:249` refuses external predicates).
        (
            "SELECT a.r FROM (SELECT id, CAST(id AS STRING) AS s, 10 DIV (id - 1) AS r FROM range(3)) a \
             JOIN range(3) b ON a.id = b.id WHERE lower(a.s) <> '1'",
            "[U-join]",
        ),
        // Mixed native on fallible side + ExternalScalar on other side (`push.rs:249` refuses entire Filter).
        (
            "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
             JOIN (SELECT id, CAST(id AS STRING) AS s FROM range(3)) b ON a.id = b.id \
             WHERE a.id <> 1 AND lower(b.s) <> '9'",
            "[U-join]",
        ),
        // Stacked post-join filters: non-native filter on other side + native filter on fallible side.
        (
            "SELECT r FROM (\
                SELECT a.id, a.r, b.s FROM (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) a \
                JOIN (SELECT id, CAST(id AS STRING) AS s FROM range(3)) b ON a.id = b.id \
                WHERE lower(b.s) <> '9'\
             ) WHERE id <> 1",
            "[U-join]",
        ),
        // Same-side filter referencing a non-pushable ExternalScalar column of the fallible child.
        (
            "SELECT a.r FROM (SELECT id, lower(CAST(id AS STRING)) AS k, 10 DIV (id - 1) AS r FROM range(3)) a \
             JOIN range(3) b ON a.id = b.id WHERE a.k <> '1'",
            "[U-join]",
        ),
        // Child stage with a fallible Filter (`push.rs:447` merges inner filter before pushed filter).
        (
            "SELECT a.id FROM (SELECT id FROM range(3) WHERE 10 DIV (id - 1) > -100) a \
             JOIN range(3) b ON a.id = b.id WHERE a.id <> 1",
            "[U-join]",
        ),
        // Multi-ref fallible CTE: 2-fallible-column cross-pruning counterexample.
        (
            "WITH c AS (SELECT id, 10 DIV (id - 1) AS x, 10 DIV (id - 2) AS y FROM range(3)) \
             SELECT x FROM c WHERE id = 2 UNION ALL SELECT y FROM c WHERE id = 1",
            "[U-multi]",
        ),
        // Multi-ref fallible CTE: fallible filter inside CTE definition.
        (
            "WITH c AS (SELECT id FROM range(3) WHERE 10 DIV (id - 1) > -100) \
             SELECT id FROM c WHERE id = 0 UNION ALL SELECT id FROM c WHERE id = 2",
            "[U-multi]",
        ),
        // Multi-ref fallible CTE: consumer with ExternalScalar filter.
        (
            "WITH c AS (SELECT id, CAST(id AS STRING) AS s, 10 DIV (id - 1) AS r FROM range(3)) \
             SELECT r FROM c WHERE lower(s) <> '1' UNION ALL SELECT r FROM c WHERE lower(s) <> '1'",
            "[U-multi]",
        ),
        // P2-6: Nested CTE through CROSS JOIN must preserve fallibility into `U-multi`.
        (
            "WITH a AS (SELECT id, 10 DIV (id - 1) AS r FROM range(3)), \
                  b AS (SELECT a.id, a.r FROM a CROSS JOIN range(2) t) \
             SELECT id FROM b UNION ALL SELECT r FROM b WHERE id <> 1L",
            "[U-multi]",
        ),
        // P2-7: ANSI overflowing aggregate inside multi-ref CTE must propagate fallibility into `U-multi`.
        (
            "WITH c AS (SELECT k, SUM(DISTINCT v) AS s \
                        FROM VALUES (0L, 9223372036854775807L), (0L, 1L), (1L, 2L) t(k, v) \
                        GROUP BY k) \
             SELECT k FROM c UNION ALL SELECT s FROM c WHERE k = 1L",
            "[U-multi]",
        ),
        // P2-7b: Uncorrelated scalar subquery that does NOT demand fallible `s` must still reject `[U-multi]`.
        (
            "WITH c AS (SELECT k, SUM(DISTINCT v) AS s \
                        FROM VALUES (0L, 9223372036854775807L), (0L, 1L), (1L, 2L) t(k, v) \
                        GROUP BY k) \
             SELECT s FROM c WHERE k = 1L AND (SELECT COUNT(k) FROM c) > 0L",
            "[U-multi]",
        ),
        // P2-8: Over-budget consumer predicate (> MAX_MULTI_CTE_PREDICATE_NODES) rejected with `[U-multi]`.
        (cte_over_budget_sql.as_str(), "[U-multi]"),
        // P2-4 (Astra Round 3): Over-budget CTE-internal filter rejected with `[U-multi]`.
        (cte_internal_over_budget_sql.as_str(), "[U-multi]"),
        // P2-4 (Astra Round 4): 65-node (63 without WHERE f -> admitted) and 129-node
        // boundaries with connecting AND node rejected with `[U-multi]`.
        (cte_boundary_65_sql.as_str(), "[U-multi]"),
        (cte_boundary_129_sql.as_str(), "[U-multi]"),
        // P2-2 (Astra Round 4): Filtered scalar subquery over CTE with fallible HAVING (empty `required_positions`).
        (
            "WITH c AS (SELECT k FROM VALUES ('A', 9223372036854775807L), ('A', 1L), ('B', 2L) t(k, v) \
                        GROUP BY k HAVING SUM(v) <=> 2L) \
             SELECT k, (SELECT MAX(k) FROM c WHERE lower(k) = 'b') AS m \
             FROM c WHERE lower(k) = 'b'",
            "[U-multi]",
        ),
        // P2-5 (Astra Round 4): JOIN residual subquery inheriting fallibility from CTE `a` inside multi-ref CTE `b`.
        (
            "WITH a AS (SELECT SUM(v) AS s FROM VALUES (9223372036854775807L), (1L) t(v)), \
                  b AS (SELECT l.id FROM range(2) l JOIN range(2) r \
                        ON l.id = r.id AND (SELECT MAX(s) FROM a) > 0L) \
             SELECT id FROM b UNION ALL SELECT id FROM b",
            "[U-multi]",
        ),
        // P2-2 (Astra Round 3): Pruned `unused = (SELECT MAX(s) FROM c)` must NOT authorize shared CTE.
        (
            "WITH c AS (SELECT k, SUM(DISTINCT v) AS s \
                        FROM VALUES (0L, 9223372036854775807L), (0L, 1L), (1L, 2L) t(k, v) \
                        GROUP BY k) \
             SELECT s FROM (SELECT s, (SELECT MAX(s) FROM c) AS unused \
                            FROM c WHERE k = 1L AND (SELECT COUNT(k) FROM c) > 0L) q",
            "[U-multi]",
        ),
        // P2-5 (Astra Round 3): Correlated scalar subquery with overflowing SUM inside multi-ref CTE.
        (
            "WITH c AS (SELECT o.id, \
                               (SELECT SUM(i.v) FROM VALUES (0L, 9223372036854775807L), (0L, 1L), (1L, 2L) i(k, v) \
                                WHERE i.k = o.id) AS s \
                        FROM range(2) o) \
             SELECT id FROM c UNION ALL SELECT s FROM c WHERE id = 1L",
            "[U-multi]",
        ),
        // P2-9: Multi-ref CTE containing a correlated scalar subquery (`JoinType::Single` barrier).
        (
            "WITH c AS (SELECT o.id, \
                               (SELECT i.v FROM VALUES (0L, 10L), (0L, 11L), (1L, 20L) i(k, v) \
                                WHERE i.k = o.id) AS x \
                        FROM range(2) o) \
             SELECT x FROM c WHERE id <> 0L UNION ALL SELECT x FROM c WHERE id <> 0L",
            "[U-multi]",
        ),
    ];
    for (sql, expected_tag) in negative_cases {
        let err = crate::from_sql::parse_query(sql)
            .and_then(|plan| analyze_plan_result(plan, HashMap::new()))
            .and_then(|mut read| {
                crate::analyze::place::place_for_plan(&mut read)?;
                Ok(read)
            })
            .err()
            .unwrap_or_else(|| panic!("expected {expected_tag} on: {sql}"));
        assert!(
            err.message().contains(expected_tag),
            "{sql}: expected {expected_tag}, got {err}"
        );
    }

    cluster.stop().await;
}
