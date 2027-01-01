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
        (
            "WITH c AS (SELECT id, 10 DIV (id - 1) AS r FROM range(3)) SELECT r FROM c WHERE id <> 1 UNION ALL SELECT r FROM c WHERE id <> 1",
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
