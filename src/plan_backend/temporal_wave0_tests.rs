//! Wave 0 Temporal Types Foundation verification suite:
//! - IR-driven Spark Connect proto schema round-trip on BOTH `AnalyzePlan` (Schema + DdlParse)
//!   and `ExecutePlan` (including 0-row results!) for `YearMonthInterval`, `DayTimeInterval`,
//!   and `Time(0..9)` (including `Some(0)`, `SPARK::time::precision` Arrow metadata, and raw
//!   nanosecond fidelity).
//! - Proto interval endField normalization (including `i32::MIN`, `i64::MIN`, equality, DISTINCT, JOIN).
//! - `Time(p1) -> Time(p2)` cast truncation (`Time(3)` raw `123_456_789` -> `Time(6)` `123_456_000`).
//! - Zero-copy Arrow reinterpretation (`Int32 -> Interval(YearMonth)`, `Int64 -> Duration(us)`,
//!   `Int64 -> Time64(ns)`) verified by direct buffer-pointer identity on sliced nullable arrays.
//! - Relational ops (`ORDER BY`, `GROUP BY`, `MIN`, `MAX`, `COUNT`, `FIRST`, `LAST`, `DISTINCT`,
//!   `JOIN` with non-matching rows, mixed-precision `UNION`, `=`, `<=>`, `<`, `>`) across BOTH
//!   Embedded AND real 2-worker `DistributedCluster` (multi-file scalar Parquet scan asserting
//!   `routing_mode == DistributedCluster` and 2 distinct active workers with `input_rows > 0`).
//! - Strict type-isolation (`DATATYPE_MISMATCH`, `INCOMPATIBLE_COLUMN_TYPE`, `UNSUPPORTED_TIME_TYPE`)
//!   and fail-closed `UNIMPLEMENTED` guards.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    DurationMicrosecondType, Int32Type, Int64Type, IntervalYearMonthType, Time64NanosecondType,
};
use arrow_array::{Array, ArrayRef, Int32Array, Int64Array, RecordBatch};
use arrow_ipc::reader::StreamReader;
use arrow_schema::{DataType as ArrowType, Field as ArrowField, IntervalUnit, Schema as ArrowSchema, TimeUnit};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;
use serde_json::Value;
use tokio_stream::StreamExt;
use tonic::{Code, Request};

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::ir::{DataType as T, DayTimeField, YearMonthField};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::pb::spark_connect_service_server::SparkConnectService;
use crate::pb::{self, analyze_plan_request as areq, analyze_plan_response as aresp, data_type as dt, expression};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;
use crate::types::TIME_PRECISION_METADATA_KEY;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-temporal-w0-{prefix}-{}-{}",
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

fn write_int_parquet(path: &Path, ids: &[i32], grps: &[i32]) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int32, false),
        ArrowField::new("grp", ArrowType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(grps.to_vec())) as ArrayRef,
        ],
    )
    .expect("build batch");
    let file = File::create(path).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close parquet");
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
        for worker_name in ["temporal_w0_1", "temporal_w0_2"] {
            let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
            wcfg.udf_registry = Arc::clone(&registry);
            let worker = WorkerNode::start_with_storage(
                "127.0.0.1:0",
                wcfg,
                goose_lakehouse::io_storage_provider(),
            )
            .expect("start WorkerNode");
            let addr = worker.addr().to_owned();
            control
                .register_worker(worker_name.into(), addr.clone(), None, 2)
                .expect("register worker");
            worker_addrs.push(addr);
            workers.push(worker);
        }
        let http = HttpServerGuard::start(control).await;
        let client = RemotePlanClient::new(&http.url).expect("RemotePlanClient");
        Self { http, _workers: workers, worker_addrs, client }
    }

    async fn fetch_job_record(&self, job_id: &str) -> Value {
        let http = reqwest::Client::builder().no_proxy().build().expect("http client");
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
            "[{label}] expected both workers to scan rows (active={active_workers:?}, expected={expected:?})"
        );
        exec.batches
            .into_iter()
            .map(|b| crate::spark_batch(b, &compiled.schema).expect("spark_batch"))
            .collect()
    }

    async fn stop(self) {
        drop(self._workers);
        self.http.stop().await;
    }
}

// --- Proto builders ------------------------------------------------------------------

fn pb_expr(kind: expression::ExprType) -> pb::Expression {
    pb::Expression { expr_type: Some(kind), ..Default::default() }
}

fn pb_alias(child: pb::Expression, name: &str) -> pb::Expression {
    pb_expr(expression::ExprType::Alias(Box::new(expression::Alias {
        expr: Some(Box::new(child)),
        name: vec![name.to_string()],
        metadata: None,
    })))
}

fn pb_col(name: &str) -> pb::Expression {
    pb_expr(expression::ExprType::UnresolvedAttribute(expression::UnresolvedAttribute {
        unparsed_identifier: name.to_string(),
        ..Default::default()
    }))
}

fn pb_fn(name: &str, args: Vec<pb::Expression>) -> pb::Expression {
    pb_expr(expression::ExprType::UnresolvedFunction(expression::UnresolvedFunction {
        function_name: name.to_string(),
        arguments: args,
        ..Default::default()
    }))
}

fn pb_cast(child: pb::Expression, to: pb::DataType, eval_mode: expression::cast::EvalMode) -> pb::Expression {
    pb_expr(expression::ExprType::Cast(Box::new(expression::Cast {
        expr: Some(Box::new(child)),
        eval_mode: eval_mode as i32,
        cast_to_type: Some(expression::cast::CastToType::Type(to)),
    })))
}

fn pb_int(v: i32) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::Integer(v)),
        ..Default::default()
    }))
}

fn pb_str(s: &str) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::String(s.to_string())),
        ..Default::default()
    }))
}

fn pb_bool(v: bool) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::Boolean(v)),
        ..Default::default()
    }))
}

fn pb_ym_type(start: Option<i32>, end: Option<i32>) -> pb::DataType {
    pb::DataType {
        kind: Some(dt::Kind::YearMonthInterval(dt::YearMonthInterval {
            start_field: start,
            end_field: end,
            type_variation_reference: 0,
        })),
    }
}

fn pb_dt_type(start: Option<i32>, end: Option<i32>) -> pb::DataType {
    pb::DataType {
        kind: Some(dt::Kind::DayTimeInterval(dt::DayTimeInterval {
            start_field: start,
            end_field: end,
            type_variation_reference: 0,
        })),
    }
}

fn pb_time_type(precision: Option<i32>) -> pb::DataType {
    pb::DataType {
        kind: Some(dt::Kind::Time(dt::Time {
            precision,
            type_variation_reference: 0,
        })),
    }
}

fn pb_array_type(elem: pb::DataType) -> pb::DataType {
    pb::DataType {
        kind: Some(dt::Kind::Array(Box::new(dt::Array {
            element_type: Some(Box::new(elem)),
            contains_null: true,
            type_variation_reference: 0,
        }))),
    }
}

fn pb_map_type(k: pb::DataType, v: pb::DataType) -> pb::DataType {
    pb::DataType {
        kind: Some(dt::Kind::Map(Box::new(dt::Map {
            key_type: Some(Box::new(k)),
            value_type: Some(Box::new(v)),
            value_contains_null: true,
            type_variation_reference: 0,
        }))),
    }
}

fn pb_ym_lit(months: i32, start: YearMonthField, end: YearMonthField) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::YearMonthInterval(months)),
        data_type: Some(pb_ym_type(Some(start as i32), Some(end as i32))),
    }))
}

fn pb_dt_lit(micros: i64, start: DayTimeField, end: DayTimeField) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::DayTimeInterval(micros)),
        data_type: Some(pb_dt_type(Some(start as i32), Some(end as i32))),
    }))
}

fn pb_time_lit(nanos: i64, precision: u8) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::Time(expression::literal::Time {
            nano: nanos,
            precision: Some(precision as i32),
        })),
        data_type: Some(pb_time_type(Some(precision as i32))),
    }))
}

fn pb_null_lit(data_type: pb::DataType) -> pb::Expression {
    pb_expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::Null(data_type.clone())),
        data_type: Some(data_type),
    }))
}

fn pb_untyped_null() -> pb::Expression {
    let null_dt = pb::DataType { kind: Some(dt::Kind::Null(Default::default())) };
    pb_null_lit(null_dt)
}

fn pb_parquet_scan(paths: &[PathBuf]) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            read_type: Some(pb::read::ReadType::DataSource(pb::read::DataSource {
                format: Some("parquet".into()),
                paths: paths.iter().map(|p| p.to_str().unwrap().to_string()).collect(),
                ..Default::default()
            })),
            is_streaming: false,
        })),
        ..Default::default()
    }
}

fn pb_project(input: Option<pb::Relation>, expressions: Vec<pb::Expression>) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Project(Box::new(pb::Project {
            input: input.map(Box::new),
            expressions,
        }))),
        ..Default::default()
    }
}

fn pb_filter(input: pb::Relation, condition: pb::Expression) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Filter(Box::new(pb::Filter {
            input: Some(Box::new(input)),
            condition: Some(condition),
        }))),
        ..Default::default()
    }
}

fn pb_union_all(left: pb::Relation, right: pb::Relation) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::SetOp(Box::new(pb::SetOperation {
            left_input: Some(Box::new(left)),
            right_input: Some(Box::new(right)),
            set_op_type: pb::set_operation::SetOpType::Union as i32,
            is_all: Some(true),
            ..Default::default()
        }))),
        ..Default::default()
    }
}

async fn analyze_schema_rpc(server: &crate::Server, rel: pb::Relation) -> pb::DataType {
    let req = Request::new(pb::AnalyzePlanRequest {
        session_id: "wave0".into(),
        analyze: Some(areq::Analyze::Schema(areq::Schema {
            plan: Some(pb::Plan { op_type: Some(pb::plan::OpType::Root(rel)) }),
        })),
        ..Default::default()
    });
    let resp = server.analyze_plan(req).await.expect("analyze_plan").into_inner();
    match resp.result {
        Some(aresp::Result::Schema(s)) => s.schema.expect("schema"),
        other => panic!("unexpected AnalyzePlan result: {other:?}"),
    }
}

async fn execute_plan_rpc(
    server: &crate::Server,
    rel: pb::Relation,
) -> (Option<pb::DataType>, Vec<RecordBatch>) {
    let req = Request::new(pb::ExecutePlanRequest {
        session_id: "wave0".into(),
        plan: Some(pb::Plan { op_type: Some(pb::plan::OpType::Root(rel)) }),
        ..Default::default()
    });
    let mut stream = server.execute_plan(req).await.expect("execute_plan").into_inner();
    let mut proto_schema = None;
    let mut batches = Vec::new();
    while let Some(item) = stream.next().await {
        let msg = item.expect("stream item");
        if msg.schema.is_some() {
            proto_schema = msg.schema;
        }
        if let Some(pb::execute_plan_response::ResponseType::ArrowBatch(ab)) = msg.response_type {
            let reader = StreamReader::try_new(std::io::Cursor::new(ab.data), None)
                .expect("decode IPC");
            for b in reader {
                batches.push(b.expect("read batch"));
            }
        }
    }
    (proto_schema, batches)
}

fn compile_proto(rel: &pb::Relation, conf: HashMap<String, String>) -> Result<CompiledPlan, tonic::Status> {
    let plan = crate::from_proto::plan_with_default(rel, "parquet")?;
    let snap = Snapshot { settings: conf, now: 1_700_000_000_000_000 };
    let requests = sources::collect(&plan, &snap.settings);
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
    let read = crate::analyze::analyze(plan, &snap, &evidence)?;
    compile_embedded(read, &cancelled)
}

fn execute_embedded_spark(db: &Arc<Database>, compiled: &CompiledPlan) -> Vec<RecordBatch> {
    let sess = db.session(SessionOptions::default()).expect("session");
    execute_plan_embedded(&sess, &compiled.envelope)
        .expect("embedded exec")
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).expect("spark_batch emb"))
        .collect()
}

fn extract_struct_fields(dt: &pb::DataType) -> &[dt::StructField] {
    match dt.kind.as_ref().expect("kind") {
        dt::Kind::Struct(s) => &s.fields,
        other => panic!("expected Struct DataType, got {other:?}"),
    }
}

#[test]
fn wave0_zero_copy_spark_column_preserves_buffer_pointers_on_sliced_nullable_arrays() {
    // Sliced nullable Int32 -> Interval(YearMonth)
    let raw_i32 = Int32Array::from(vec![Some(1), None, Some(-12), Some(37), Some(99)]);
    let sliced_i32 = raw_i32.slice(1, 3);
    let orig_i32_vals = sliced_i32.values().as_ptr();
    let orig_i32_nulls = sliced_i32.nulls().unwrap().buffer().as_ptr();
    let ym_field = Arc::new(ArrowField::new("ym", ArrowType::Interval(IntervalUnit::YearMonth), true));
    let ym_col = crate::spark_column(&(Arc::new(sliced_i32) as ArrayRef), &ym_field).expect("spark_column ym");
    let ym_arr = ym_col.as_primitive::<IntervalYearMonthType>();
    assert_eq!(ym_arr.len(), 3);
    assert!(ym_arr.is_null(0));
    assert_eq!(ym_arr.value(1), -12);
    assert_eq!(ym_arr.value(2), 37);
    assert_eq!(ym_arr.values().as_ptr(), orig_i32_vals, "YM values buffer must be zero-copy");
    assert_eq!(ym_arr.nulls().unwrap().buffer().as_ptr(), orig_i32_nulls, "YM nulls buffer must be zero-copy");

    // Sliced nullable Int64 -> Duration(Microsecond) & Time64(Nanosecond)
    let raw_i64 = Int64Array::from(vec![Some(0), None, Some(123_456_789), Some(86_399_999_999_999)]);
    let sliced_i64 = raw_i64.slice(1, 3);
    let orig_i64_vals = sliced_i64.values().as_ptr();
    let orig_i64_nulls = sliced_i64.nulls().unwrap().buffer().as_ptr();
    let sliced_i64_ref: ArrayRef = Arc::new(sliced_i64);

    let dt_field = Arc::new(ArrowField::new("dt", ArrowType::Duration(TimeUnit::Microsecond), true));
    let dt_col = crate::spark_column(&sliced_i64_ref, &dt_field).expect("spark_column dt");
    let dt_arr = dt_col.as_primitive::<DurationMicrosecondType>();
    assert_eq!(dt_arr.values().as_ptr(), orig_i64_vals, "DT values buffer must be zero-copy");
    assert_eq!(dt_arr.nulls().unwrap().buffer().as_ptr(), orig_i64_nulls, "DT nulls buffer must be zero-copy");

    let tm_field = Arc::new(ArrowField::new("tm", ArrowType::Time64(TimeUnit::Nanosecond), true));
    let tm_col = crate::spark_column(&sliced_i64_ref, &tm_field).expect("spark_column tm");
    let tm_arr = tm_col.as_primitive::<Time64NanosecondType>();
    assert_eq!(tm_arr.values().as_ptr(), orig_i64_vals, "Time values buffer must be zero-copy");
    assert_eq!(tm_arr.nulls().unwrap().buffer().as_ptr(), orig_i64_nulls, "Time nulls buffer must be zero-copy");
}

#[tokio::test]
async fn wave0_proto_schema_normalization_time_cast_and_sql_aliases() {
    let server = crate::tests::test_server();

    // 1. Proto round-trip across AnalyzePlan, ExecutePlan (non-empty & 0-row), DdlParse, and Literal.sql names
    let all_cols = pb_project(
        None,
        vec![
            pb_alias(pb_ym_lit(24, YearMonthField::Year, YearMonthField::Year), "ym_y"),
            pb_alias(pb_ym_lit(-10, YearMonthField::Month, YearMonthField::Month), "ym_m"),
            pb_alias(pb_ym_lit(37, YearMonthField::Year, YearMonthField::Month), "ym_ym"),
            pb_alias(pb_dt_lit(86_400_000_000, DayTimeField::Day, DayTimeField::Day), "dt_d"),
            pb_alias(pb_dt_lit(3_661_000_000, DayTimeField::Hour, DayTimeField::Second), "dt_hs"),
            pb_alias(pb_dt_lit(-1, DayTimeField::Day, DayTimeField::Second), "dt_ds"),
            pb_alias(pb_time_lit(0, 0), "t0"),
            pb_alias(pb_time_lit(123_456_789, 3), "t3"),
            pb_alias(pb_time_lit(3_661_123_456_000, 6), "t6"),
            pb_alias(pb_time_lit(86_399_999_999_999, 9), "t9"),
        ],
    );

    let analyzed = analyze_schema_rpc(&server, all_cols.clone()).await;
    let (exec_schema, batches) = execute_plan_rpc(&server, all_cols.clone()).await;
    assert_eq!(exec_schema.expect("ExecutePlan proto schema"), analyzed);
    let b = &batches[0];
    for (idx, prec) in [(6usize, "0"), (7, "3"), (8, "6"), (9, "9")] {
        let schema = b.schema();
        let f = schema.field(idx);
        assert_eq!(f.data_type(), &ArrowType::Time64(TimeUnit::Nanosecond));
        assert_eq!(f.metadata().get(TIME_PRECISION_METADATA_KEY).map(String::as_str), Some(prec));
    }
    // Raw untruncated nano preserved on direct Time(3) literal projection
    assert_eq!(b.column(7).as_primitive::<Time64NanosecondType>().value(0), 123_456_789);

    // 0-row ExecutePlan preserves exact proto schema and Arrow metadata
    let (empty_proto, empty_batches) =
        execute_plan_rpc(&server, pb_filter(all_cols, pb_bool(false))).await;
    assert_eq!(empty_proto.expect("0-row ExecutePlan proto schema"), analyzed);
    assert_eq!(empty_batches[0].num_rows(), 0);
    assert_eq!(
        empty_batches[0].schema().field(9).metadata().get(TIME_PRECISION_METADATA_KEY).map(String::as_str),
        Some("9")
    );

    // 2. P2-6: Literal.sql default column aliases pad TIME(7..9) to exact precision
    let alias_rel = pb_project(
        None,
        vec![
            pb_time_lit(1_000_000_000, 9),
            pb_time_lit(123_456_789, 8),
            pb_time_lit(1_000_000_000, 6),
        ],
    );
    let alias_schema = analyze_schema_rpc(&server, alias_rel).await;
    let alias_fields = extract_struct_fields(&alias_schema);
    assert_eq!(alias_fields[0].name, "TIME '00:00:01.000000000'");
    assert_eq!(alias_fields[1].name, "TIME '00:00:00.12345678'");
    assert_eq!(alias_fields[2].name, "TIME '00:00:01'");

    // 3. P1-1: Proto interval endField normalization (incl. negative, i32::MIN, i64::MIN, ==, DISTINCT, JOIN)
    let norm_rel = pb_project(
        None,
        vec![
            pb_alias(pb_ym_lit(-13, YearMonthField::Year, YearMonthField::Year), "ym_neg13"),
            pb_alias(pb_ym_lit(-1, YearMonthField::Year, YearMonthField::Year), "ym_neg1"),
            pb_alias(pb_ym_lit(i32::MIN, YearMonthField::Year, YearMonthField::Year), "ym_min"),
            pb_alias(pb_dt_lit(-60_000_001, DayTimeField::Day, DayTimeField::Minute), "dt_neg"),
            pb_alias(pb_dt_lit(i64::MIN, DayTimeField::Day, DayTimeField::Minute), "dt_min"),
            pb_alias(
                pb_fn(
                    "==",
                    vec![
                        pb_ym_lit(-13, YearMonthField::Year, YearMonthField::Year),
                        pb_ym_lit(-12, YearMonthField::Year, YearMonthField::Year),
                    ],
                ),
                "eq_norm",
            ),
        ],
    );
    let (_, norm_batches) = execute_plan_rpc(&server, norm_rel).await;
    let nb = &norm_batches[0];
    assert_eq!(nb.column(0).as_primitive::<IntervalYearMonthType>().value(0), -12);
    assert_eq!(nb.column(1).as_primitive::<IntervalYearMonthType>().value(0), 0);
    assert_eq!(nb.column(2).as_primitive::<IntervalYearMonthType>().value(0), -2_147_483_640);
    assert_eq!(nb.column(3).as_primitive::<DurationMicrosecondType>().value(0), -60_000_000);
    assert_eq!(nb.column(4).as_primitive::<DurationMicrosecondType>().value(0), -9_223_372_036_800_000_000);
    assert!(nb.column(5).as_boolean().value(0));

    // DISTINCT collapses normalized -13 and -12 into 1 row; JOIN equates them
    let ym_distinct = pb::Relation {
        rel_type: Some(pb::relation::RelType::Deduplicate(Box::new(pb::Deduplicate {
            input: Some(Box::new(pb_union_all(
                pb_project(None, vec![pb_alias(pb_ym_lit(-13, YearMonthField::Year, YearMonthField::Year), "y")]),
                pb_project(None, vec![pb_alias(pb_ym_lit(-12, YearMonthField::Year, YearMonthField::Year), "y")]),
            ))),
            all_columns_as_keys: Some(true),
            ..Default::default()
        }))),
        ..Default::default()
    };
    let (_, dist_batches) = execute_plan_rpc(&server, ym_distinct).await;
    assert_eq!(dist_batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(dist_batches[0].column(0).as_primitive::<IntervalYearMonthType>().value(0), -12);

    let ym_join = pb::Relation {
        rel_type: Some(pb::relation::RelType::Join(Box::new(pb::Join {
            left: Some(Box::new(pb_project(None, vec![pb_alias(pb_ym_lit(-13, YearMonthField::Year, YearMonthField::Year), "ly")]))),
            right: Some(Box::new(pb_project(None, vec![pb_alias(pb_ym_lit(-12, YearMonthField::Year, YearMonthField::Year), "ry")]))),
            join_type: pb::join::JoinType::Inner as i32,
            join_condition: Some(pb_fn("==", vec![pb_col("ly"), pb_col("ry")])),
            ..Default::default()
        }))),
        ..Default::default()
    };
    let (_, join_batches) = execute_plan_rpc(&server, ym_join).await;
    assert_eq!(join_batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);

    // 4. P1-2: Time(p1) -> Time(p2) truncation (both widening Time(3)->Time(6) AND narrowing Time(9)->Time(3))
    let t3_raw = pb_time_lit(123_456_789, 3);
    let t6_clean = pb_time_lit(123_456_000, 6);
    let t9_full = pb_time_lit(123_456_789, 9);
    let time_cast_rel = pb_project(
        None,
        vec![
            pb_alias(pb_cast(t3_raw.clone(), pb_time_type(Some(6)), expression::cast::EvalMode::Ansi), "cast_t6"),
            pb_alias(pb_cast(t3_raw.clone(), pb_time_type(Some(9)), expression::cast::EvalMode::Ansi), "cast_t9"),
            pb_alias(pb_cast(t9_full.clone(), pb_time_type(Some(3)), expression::cast::EvalMode::Ansi), "narrow_t9_t3"),
            pb_alias(pb_cast(t9_full, pb_time_type(Some(3)), expression::cast::EvalMode::Try), "try_narrow_t9_t3"),
            pb_alias(pb_cast(t3_raw.clone(), pb_time_type(Some(6)), expression::cast::EvalMode::Try), "try_widen_t3_t6"),
            pb_alias(pb_fn("==", vec![t3_raw.clone(), t6_clean.clone()]), "eq_t6"),
            pb_alias(pb_fn("coalesce", vec![t3_raw.clone(), t6_clean.clone()]), "coal_t6"),
            pb_alias(pb_fn("when", vec![pb_bool(true), t3_raw.clone(), t6_clean.clone()]), "case_t6"),
        ],
    );
    let (tc_proto, tc_batches) = execute_plan_rpc(&server, time_cast_rel).await;
    let tc_fields = match tc_proto.expect("time_cast schema").kind.unwrap() {
        dt::Kind::Struct(s) => s.fields,
        other => panic!("expected struct, got {other:?}"),
    };
    assert!(!tc_fields[2].nullable, "ANSI CAST(TIME(9) AS TIME(3)) on non-null input is non-nullable");
    assert!(tc_fields[3].nullable, "TRY_CAST(TIME(9) AS TIME(3)) on non-null input must be nullable (Cast.scala:773-782)");
    assert!(tc_fields[4].nullable, "TRY_CAST(TIME(3) AS TIME(6)) on non-null input is nullable (Cast.scala:773-782, UpCastRule)");
    let tcb = &tc_batches[0];
    assert_eq!(tcb.column(0).as_primitive::<Time64NanosecondType>().value(0), 123_456_000);
    assert_eq!(tcb.column(1).as_primitive::<Time64NanosecondType>().value(0), 123_456_789);
    assert_eq!(tcb.column(2).as_primitive::<Time64NanosecondType>().value(0), 123_000_000);
    assert_eq!(tcb.column(3).as_primitive::<Time64NanosecondType>().value(0), 123_000_000);
    assert_eq!(tcb.column(4).as_primitive::<Time64NanosecondType>().value(0), 123_456_000);
    assert!(tcb.column(5).as_boolean().value(0), "Time(3)(123_456_789) == Time(6)(123_456_000)");
    assert_eq!(tcb.column(6).as_primitive::<Time64NanosecondType>().value(0), 123_456_000);
    assert_eq!(tcb.column(7).as_primitive::<Time64NanosecondType>().value(0), 123_456_000);

    // 5. P2-9: DdlParse RPC preserves valid interval/time qualifiers AND exact Spark errors
    for (ddl, expected) in [
        ("interval month", dt::Kind::YearMonthInterval(dt::YearMonthInterval { start_field: Some(1), end_field: Some(1), type_variation_reference: 0 })),
        ("interval hour to second", dt::Kind::DayTimeInterval(dt::DayTimeInterval { start_field: Some(1), end_field: Some(3), type_variation_reference: 0 })),
        ("time(0)", dt::Kind::Time(dt::Time { precision: Some(0), type_variation_reference: 0 })),
        ("time(9)", dt::Kind::Time(dt::Time { precision: Some(9), type_variation_reference: 0 })),
    ] {
        let req = Request::new(pb::AnalyzePlanRequest {
            session_id: "wave0".into(),
            analyze: Some(areq::Analyze::DdlParse(areq::DdlParse { ddl_string: ddl.into() })),
            ..Default::default()
        });
        let resp = server.analyze_plan(req).await.expect("ddl_parse").into_inner();
        let Some(aresp::Result::DdlParse(parsed)) = resp.result else { panic!() };
        assert_eq!(parsed.parsed.unwrap().kind.unwrap(), expected, "ddl={ddl}");
    }
    for (bad_ddl, expected_err) in [
        ("time(-0)", "PARSE_SYNTAX_ERROR"),
        ("time(-1)", "PARSE_SYNTAX_ERROR"),
        ("time with time zone", "PARSE_SYNTAX_ERROR"),
        ("interval month to year", "PARSE_SYNTAX_ERROR"),
        ("interval year to second", "PARSE_SYNTAX_ERROR"),
        ("time(10)", "UNSUPPORTED_TIME_PRECISION"),
        ("x interval month to month", "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION"),
    ] {
        let req = Request::new(pb::AnalyzePlanRequest {
            session_id: "wave0".into(),
            analyze: Some(areq::Analyze::DdlParse(areq::DdlParse { ddl_string: bad_ddl.into() })),
            ..Default::default()
        });
        let err = server.analyze_plan(req).await.unwrap_err();
        assert_eq!(err.code(), tonic::Code::Internal, "DdlParse({bad_ddl}): {err}");
        assert!(
            err.message().contains(expected_err),
            "DdlParse({bad_ddl}): expected {expected_err}, got {err}"
        );
    }
    // Spark 4.3.0 `DataType.fromDDL("timestamp without time zone")` is TIMESTAMP_NTZ.
    let ts_ddl = server
        .analyze_plan(Request::new(pb::AnalyzePlanRequest {
            session_id: "ddl_parse".into(),
            analyze: Some(areq::Analyze::DdlParse(areq::DdlParse {
                ddl_string: "timestamp without time zone".into(),
            })),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    assert!(
        matches!(
            ts_ddl.result,
            Some(aresp::Result::DdlParse(aresp::DdlParse {
                parsed: Some(pb::DataType { kind: Some(pb::data_type::Kind::TimestampNtz(_)) })
            }))
        ),
        "DdlParse(timestamp without time zone): {ts_ddl:?}"
    );
    // A nanosecond type depends on the session flag and no client reads it yet.
    let nanos_ddl_err = server
        .analyze_plan(Request::new(pb::AnalyzePlanRequest {
            session_id: "ddl_parse".into(),
            analyze: Some(areq::Analyze::DdlParse(areq::DdlParse { ddl_string: "timestamp_ntz(9)".into() })),
            ..Default::default()
        }))
        .await
        .unwrap_err();
    assert!(nanos_ddl_err.message().contains("[U-type]"), "DdlParse(timestamp_ntz(9)): {nanos_ddl_err}");

    // 6. P2-10: TempView created while TIME enabled cannot output TIME after timeType.enabled=false
    let create_view = pb::ExecutePlanRequest {
        session_id: "wave0_tv".into(),
        plan: Some(pb::Plan {
            op_type: Some(pb::plan::OpType::Command(pb::Command {
                command_type: Some(pb::command::CommandType::CreateDataframeView(
                    pb::CreateDataFrameViewCommand {
                        input: Some(pb_project(None, vec![pb_alias(pb_time_lit(1_000_000_000, 6), "t")])),
                        name: "v_time".into(),
                        is_global: false,
                        replace: true,
                    },
                )),
            })),
        }),
        ..Default::default()
    };
    let mut tv_stream = server.execute_plan(Request::new(create_view)).await.expect("create view").into_inner();
    while let Some(item) = tv_stream.next().await {
        item.expect("create view ok");
    }
    server
        .config(Request::new(pb::ConfigRequest {
            session_id: "wave0_tv".into(),
            operation: Some(pb::config_request::Operation {
                op_type: Some(pb::config_request::operation::OpType::Set(pb::config_request::Set {
                    pairs: vec![pb::KeyValue {
                        key: "spark.sql.timeType.enabled".into(),
                        value: Some("false".into()),
                    }],
                    ..Default::default()
                })),
            }),
            ..Default::default()
        }))
        .await
        .expect("disable timeType");
    let view_err = server
        .analyze_plan(Request::new(pb::AnalyzePlanRequest {
            session_id: "wave0_tv".into(),
            analyze: Some(areq::Analyze::Schema(areq::Schema {
                plan: Some(pb::Plan {
                    op_type: Some(pb::plan::OpType::Root(crate::tests::sql_relation(
                        "SELECT t FROM v_time",
                    ))),
                }),
            })),
            ..Default::default()
        }))
        .await
        .unwrap_err();
    assert!(
        view_err.message().contains("UNSUPPORTED_TIME_TYPE"),
        "expected UNSUPPORTED_TIME_TYPE on temp view after disabling timeType, got {view_err}"
    );

    // Mixed-precision UNION ALL: Time(3)(123_456_789) UNION ALL Time(6)(123_456_000) -> both 123_456_000
    let union_time = pb_union_all(
        pb_project(None, vec![pb_alias(t3_raw, "t")]),
        pb_project(None, vec![pb_alias(t6_clean, "t")]),
    );
    let (_, ut_batches) = execute_plan_rpc(&server, union_time).await;
    let ut_vals: Vec<i64> = ut_batches
        .iter()
        .flat_map(|b| b.column(0).as_primitive::<Time64NanosecondType>().values().iter().copied())
        .collect();
    assert_eq!(ut_vals, vec![123_456_000, 123_456_000]);
}

#[tokio::test]
async fn wave0_two_worker_distributed_parquet_relational_ops() {
    let dir = TempDir::new("dist2w");
    let f1 = dir.path().join("part-0.parquet");
    let f2 = dir.path().join("part-1.parquet");
    let r1 = dir.path().join("rhs-0.parquet");
    let r2 = dir.path().join("rhs-1.parquet");
    // Scalar Parquet files scanned across 2 distinct workers, then projected to temporal columns
    write_int_parquet(&f1, &[1, 2, 3], &[10, 10, 20]);
    write_int_parquet(&f2, &[4, 5, 6], &[20, 30, 30]);
    write_int_parquet(&r1, &[1, 2], &[10, 10]);
    write_int_parquet(&r2, &[3, 99], &[20, 99]);

    let db = Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let cluster = DistributedCluster::start().await;

    // Project temporal columns (with NULLs) from the 2-file scalar Parquet scan
    let project_temporal = |scan: pb::Relation, prefix: &str| {
        let ym_expr = pb_fn(
            "when",
            vec![
                pb_fn("==", vec![pb_col("grp"), pb_int(10)]),
                pb_ym_lit(24, YearMonthField::Year, YearMonthField::Year),
                pb_fn("==", vec![pb_col("grp"), pb_int(20)]),
                pb_ym_lit(-10, YearMonthField::Month, YearMonthField::Month),
                pb_null_lit(pb_ym_type(Some(0), Some(1))),
            ],
        );
        let dt_expr = pb_fn(
            "when",
            vec![
                pb_fn("==", vec![pb_col("id"), pb_int(1)]),
                pb_dt_lit(3_600_000_000, DayTimeField::Hour, DayTimeField::Second),
                pb_fn("==", vec![pb_col("id"), pb_int(2)]),
                pb_dt_lit(-5_000_000, DayTimeField::Hour, DayTimeField::Second),
                pb_fn("==", vec![pb_col("id"), pb_int(3)]),
                pb_dt_lit(86_400_000_000, DayTimeField::Day, DayTimeField::Day),
                pb_fn("==", vec![pb_col("id"), pb_int(4)]),
                pb_dt_lit(10_000_000, DayTimeField::Hour, DayTimeField::Second),
                pb_null_lit(pb_dt_type(Some(0), Some(3))),
            ],
        );
        let tm_expr = pb_fn(
            "when",
            vec![
                pb_fn("==", vec![pb_col("id"), pb_int(1)]),
                pb_time_lit(100_000_000_009, 9),
                pb_fn("==", vec![pb_col("id"), pb_int(2)]),
                pb_time_lit(500_000_000_001, 9),
                pb_fn("==", vec![pb_col("id"), pb_int(3)]),
                pb_time_lit(250_000_000_000, 3),
                pb_fn("==", vec![pb_col("id"), pb_int(4)]),
                pb_time_lit(750_000_000_005, 9),
                pb_null_lit(pb_time_type(Some(9))),
            ],
        );
        pb_project(
            Some(scan),
            vec![
                pb_alias(pb_col("id"), &format!("{prefix}id")),
                pb_alias(ym_expr, &format!("{prefix}ym")),
                pb_alias(dt_expr, &format!("{prefix}dt")),
                pb_alias(tm_expr, &format!("{prefix}tm")),
            ],
        )
    };

    let lhs = project_temporal(pb_parquet_scan(&[f1.clone(), f2.clone()]), "");
    let rhs = project_temporal(pb_parquet_scan(&[r1.clone(), r2.clone()]), "r_");

    // 1. GROUP BY ym + MIN(dt) + MAX(tm) + FIRST(dt) + LAST(tm) + COUNT(tm), ordered by ym ASC NULLS FIRST
    let agg_rel = pb::Relation {
        rel_type: Some(pb::relation::RelType::Sort(Box::new(pb::Sort {
            input: Some(Box::new(pb::Relation {
                rel_type: Some(pb::relation::RelType::Aggregate(Box::new(pb::Aggregate {
                    input: Some(Box::new(lhs.clone())),
                    group_type: pb::aggregate::GroupType::Groupby as i32,
                    grouping_expressions: vec![pb_col("ym")],
                    aggregate_expressions: vec![
                        pb_alias(pb_fn("min", vec![pb_col("dt")]), "min_dt"),
                        pb_alias(pb_fn("max", vec![pb_col("tm")]), "max_tm"),
                        pb_alias(pb_fn("first", vec![pb_col("dt"), pb_bool(true)]), "first_dt"),
                        pb_alias(pb_fn("last", vec![pb_col("tm"), pb_bool(true)]), "last_tm"),
                        pb_alias(pb_fn("count", vec![pb_col("tm")]), "cnt_tm"),
                    ],
                    ..Default::default()
                }))),
                ..Default::default()
            })),
            order: vec![expression::SortOrder {
                child: Some(Box::new(pb_col("ym"))),
                direction: expression::sort_order::SortDirection::Ascending as i32,
                null_ordering: expression::sort_order::NullOrdering::SortNullsFirst as i32,
            }],
            is_global: Some(true),
        }))),
        ..Default::default()
    };
    let agg_plan = compile_proto(&agg_rel, crate::default_conf()).expect("compile agg");
    assert_eq!(agg_plan.output_fields[0].ty, T::YearMonthInterval(YearMonthField::Year, YearMonthField::Month));
    assert_eq!(agg_plan.output_fields[1].ty, T::DayTimeInterval(DayTimeField::Day, DayTimeField::Second));
    assert_eq!(agg_plan.output_fields[2].ty, T::Time(9));
    let emb_agg = execute_embedded_spark(&db, &agg_plan);
    let dist_agg = cluster.execute_and_assert_two_workers(&agg_plan, "temporal_agg").await;
    for batches in [&emb_agg, &dist_agg] {
        let rows: Vec<(Option<i32>, Option<i64>, Option<i64>, Option<i64>, Option<i64>, i64)> = batches
            .iter()
            .flat_map(|b| {
                let yms = b.column(0).as_primitive::<IntervalYearMonthType>();
                let min_dts = b.column(1).as_primitive::<DurationMicrosecondType>();
                let max_tms = b.column(2).as_primitive::<Time64NanosecondType>();
                let first_dts = b.column(3).as_primitive::<DurationMicrosecondType>();
                let last_tms = b.column(4).as_primitive::<Time64NanosecondType>();
                let cnts = b.column(5).as_primitive::<Int64Type>();
                (0..b.num_rows())
                    .map(|i| {
                        (
                            (!yms.is_null(i)).then(|| yms.value(i)),
                            (!min_dts.is_null(i)).then(|| min_dts.value(i)),
                            (!max_tms.is_null(i)).then(|| max_tms.value(i)),
                            (!first_dts.is_null(i)).then(|| first_dts.value(i)),
                            (!last_tms.is_null(i)).then(|| last_tms.value(i)),
                            cnts.value(i),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(rows.len(), 3);
        // Group NULL: all temporal values NULL, count 0
        assert_eq!(rows[0], (None, None, None, None, None, 0));
        // Group ym=-10 (ids 3 & 4): min_dt=10_000_000, max_tm=750_000_000_005,
        // first_dt in {86_400_000_000, 10_000_000}, last_tm in {250_000_000_000, 750_000_000_005}
        assert_eq!((rows[1].0, rows[1].1, rows[1].2, rows[1].5), (Some(-10), Some(10_000_000), Some(750_000_000_005), 2));
        assert!(matches!(rows[1].3, Some(86_400_000_000) | Some(10_000_000)), "first_dt={:?}", rows[1].3);
        assert!(matches!(rows[1].4, Some(250_000_000_000) | Some(750_000_000_005)), "last_tm={:?}", rows[1].4);
        // Group ym=24 (ids 1 & 2): min_dt=-5_000_000, max_tm=500_000_000_001,
        // first_dt in {3_600_000_000, -5_000_000}, last_tm in {100_000_000_009, 500_000_000_001}
        assert_eq!((rows[2].0, rows[2].1, rows[2].2, rows[2].5), (Some(24), Some(-5_000_000), Some(500_000_000_001), 2));
        assert!(matches!(rows[2].3, Some(3_600_000_000) | Some(-5_000_000)), "first_dt={:?}", rows[2].3);
        assert!(matches!(rows[2].4, Some(100_000_000_009) | Some(500_000_000_001)), "last_tm={:?}", rows[2].4);
    }

    // 2. Real 2-worker JOIN with non-matching rows, null-safe <=> and > comparison
    let join_rel = pb::Relation {
        rel_type: Some(pb::relation::RelType::Sort(Box::new(pb::Sort {
            input: Some(Box::new(pb_project(
                Some(pb::Relation {
                    rel_type: Some(pb::relation::RelType::Join(Box::new(pb::Join {
                        left: Some(Box::new(lhs.clone())),
                        right: Some(Box::new(rhs)),
                        join_type: pb::join::JoinType::Inner as i32,
                        join_condition: Some(pb_fn(
                            "and",
                            vec![
                                pb_fn("<=>", vec![pb_col("ym"), pb_col("r_ym")]),
                                pb_fn(">", vec![pb_col("tm"), pb_col("r_tm")]),
                            ],
                        )),
                        ..Default::default()
                    }))),
                    ..Default::default()
                }),
                vec![pb_col("id"), pb_col("r_id"), pb_col("ym"), pb_col("tm")],
            ))),
            order: vec![expression::SortOrder {
                child: Some(Box::new(pb_col("id"))),
                direction: expression::sort_order::SortDirection::Ascending as i32,
                null_ordering: expression::sort_order::NullOrdering::SortNullsFirst as i32,
            }],
            is_global: Some(true),
        }))),
        ..Default::default()
    };
    let join_plan = compile_proto(&join_rel, crate::default_conf()).expect("compile join");
    let emb_join = execute_embedded_spark(&db, &join_plan);
    let dist_join = cluster.execute_and_assert_two_workers(&join_plan, "temporal_join").await;
    // Matches: (id=2, r_id=1) since ym=24 <=> 24 and 500s > 100s; (id=4, r_id=3) since ym=-10 <=> -10 and 750s > 250s.
    // Non-matching: id=1/3/5/6, r_id=99 (ym NULL, tm NULL).
    for batches in [&emb_join, &dist_join] {
        let pairs: Vec<(i32, i32)> = batches
            .iter()
            .flat_map(|b| {
                let l = b.column(0).as_primitive::<Int32Type>();
                let r = b.column(1).as_primitive::<Int32Type>();
                (0..b.num_rows()).map(|i| (l.value(i), r.value(i))).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(pairs, vec![(2, 1), (4, 3)]);
    }

    // 3. DISTINCT over 2-worker scanned temporal columns
    let dist_rel = pb::Relation {
        rel_type: Some(pb::relation::RelType::Deduplicate(Box::new(pb::Deduplicate {
            input: Some(Box::new(pb_project(Some(lhs.clone()), vec![pb_col("ym")]))),
            all_columns_as_keys: Some(true),
            ..Default::default()
        }))),
        ..Default::default()
    };
    let dist_plan = compile_proto(&dist_rel, crate::default_conf()).expect("compile distinct");
    let emb_d = execute_embedded_spark(&db, &dist_plan);
    let dist_d = cluster.execute_and_assert_two_workers(&dist_plan, "temporal_distinct").await;
    assert_eq!(emb_d.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    assert_eq!(dist_d.iter().map(|b| b.num_rows()).sum::<usize>(), 3);

    // 4. Mixed-precision UNION across 2-worker Parquet scans + GROUP BY t:
    //    Time(3) raw 123_456_789 UNION ALL Time(6) 123_456_000 -> all 10 rows truncate & group to 123_456_000!
    let u_left = pb_project(
        Some(pb_parquet_scan(&[f1.clone(), f2.clone()])),
        vec![pb_alias(
            pb_fn(
                "when",
                vec![
                    pb_fn(">", vec![pb_col("id"), pb_int(0)]),
                    pb_time_lit(123_456_789, 3),
                    pb_time_lit(0, 3),
                ],
            ),
            "t",
        )],
    );
    let u_right = pb_project(
        Some(pb_parquet_scan(&[r1, r2])),
        vec![pb_alias(
            pb_fn(
                "when",
                vec![
                    pb_fn(">", vec![pb_col("id"), pb_int(0)]),
                    pb_time_lit(123_456_000, 6),
                    pb_time_lit(0, 6),
                ],
            ),
            "t",
        )],
    );
    let u_agg = pb::Relation {
        rel_type: Some(pb::relation::RelType::Aggregate(Box::new(pb::Aggregate {
            input: Some(Box::new(pb_union_all(u_left, u_right))),
            group_type: pb::aggregate::GroupType::Groupby as i32,
            grouping_expressions: vec![pb_col("t")],
            aggregate_expressions: vec![pb_alias(pb_fn("count", vec![pb_col("t")]), "cnt")],
            ..Default::default()
        }))),
        ..Default::default()
    };
    let u_plan = compile_proto(&u_agg, crate::default_conf()).expect("compile union");
    assert_eq!(u_plan.output_fields[0].ty, T::Time(6));
    let emb_u = execute_embedded_spark(&db, &u_plan);
    let dist_u = cluster.execute_and_assert_two_workers(&u_plan, "temporal_union").await;
    for batches in [&emb_u, &dist_u] {
        let rows: Vec<(i64, i64)> = batches
            .iter()
            .flat_map(|b| {
                let ts = b.column(0).as_primitive::<Time64NanosecondType>();
                let cs = b.column(1).as_primitive::<Int64Type>();
                (0..b.num_rows()).map(|i| (ts.value(i), cs.value(i))).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(rows, vec![(123_456_000, 10)]);
    }

    cluster.stop().await;
}

#[test]
fn wave0_type_isolation_and_fail_closed_guards() {
    let ym = pb_ym_lit(12, YearMonthField::Year, YearMonthField::Month);
    let dt = pb_dt_lit(1_000_000, DayTimeField::Day, DayTimeField::Second);
    let tm = pb_time_lit(1_000_000_000, 6);
    let tm3_null = pb_null_lit(pb_time_type(Some(3)));

    // 1. Strict Spark DATATYPE_MISMATCH (NEVER leak into integer ops!)
    for (label, expr, expected_sub) in [
        ("interval + 1", pb_fn("+", vec![ym.clone(), pb_int(1)]), "BINARY_OP_DIFF_TYPES"),
        ("dt + 1", pb_fn("+", vec![dt.clone(), pb_int(1)]), "UNEXPECTED_INPUT_TYPE"),
        ("YM = DT", pb_fn("==", vec![ym.clone(), dt.clone()]), "BINARY_OP_DIFF_TYPES"),
        ("TIME = 1", pb_fn("==", vec![tm.clone(), pb_int(1)]), "BINARY_OP_DIFF_TYPES"),
        ("TIME + 1", pb_fn("+", vec![tm.clone(), pb_int(1)]), "BINARY_OP_DIFF_TYPES"),
        ("TIME + TIME", pb_fn("+", vec![tm.clone(), tm.clone()]), "BINARY_OP_WRONG_TYPE"),
        ("TIME * TIME", pb_fn("*", vec![tm.clone(), tm.clone()]), "BINARY_OP_WRONG_TYPE"),
        ("unary -TIME", pb_fn("negative", vec![tm.clone()]), "UNEXPECTED_INPUT_TYPE"),
        ("abs(TIME)", pb_fn("abs", vec![tm.clone()]), "UNEXPECTED_INPUT_TYPE"),
        ("TIME IN (1)", pb_fn("in", vec![tm.clone(), pb_int(1)]), "DATA_DIFF_TYPES"),
        // P2-5: numeric functions must validate input type BEFORE null-literal folding
        ("bin(CAST(NULL AS TIME(3)))", pb_fn("bin", vec![tm3_null.clone()]), "UNEXPECTED_INPUT_TYPE"),
        ("hex(CAST(NULL AS TIME(3)))", pb_fn("hex", vec![tm3_null.clone()]), "UNEXPECTED_INPUT_TYPE"),
        ("ceil(CAST(NULL AS TIME(3)))", pb_fn("ceil", vec![tm3_null.clone()]), "UNEXPECTED_INPUT_TYPE"),
        ("floor(CAST(NULL AS TIME(3)))", pb_fn("floor", vec![tm3_null.clone()]), "UNEXPECTED_INPUT_TYPE"),
        ("ceil(CAST(NULL AS TIME(3)), 0)", pb_fn("ceil", vec![tm3_null.clone(), pb_int(0)]), "UNEXPECTED_INPUT_TYPE"),
    ] {
        let err = compile_proto(&pb_project(None, vec![expr]), crate::default_conf()).unwrap_err();
        assert!(
            err.message().contains(expected_sub),
            "{label}: expected {expected_sub}, got {err}"
        );
    }

    // P2-5: hex(CAST(NULL AS DOUBLE)) remains valid and returns NULL STRING (no regression),
    // while non-null hex(1.5) stays rejected as UNEXPECTED_INPUT_TYPE (matching baseline 62906f8).
    let hex_double_null = compile_proto(
        &crate::tests::sql_relation("SELECT hex(CAST(NULL AS DOUBLE))"),
        crate::default_conf(),
    )
    .expect("hex(CAST(NULL AS DOUBLE))");
    assert_eq!(hex_double_null.output_fields[0].ty, T::String);
    let hex_double_non_null = compile_proto(
        &crate::tests::sql_relation("SELECT hex(1.5D)"),
        crate::default_conf(),
    )
    .unwrap_err();
    assert!(
        hex_double_non_null.message().contains("UNEXPECTED_INPUT_TYPE"),
        "hex(1.5D): {hex_double_non_null}"
    );

    // Verify expected-type message text for `*` ("NUMERIC") and unary `-` (NumericAndInterval)
    let mul_err = compile_proto(&pb_project(None, vec![pb_fn("*", vec![tm.clone(), tm.clone()])]), crate::default_conf()).unwrap_err();
    assert!(mul_err.message().contains("\"NUMERIC\""), "TIME * TIME: {mul_err}");
    let neg_err = compile_proto(&pb_project(None, vec![pb_fn("negative", vec![tm.clone()])]), crate::default_conf()).unwrap_err();
    assert!(
        neg_err.message().contains("(\"NUMERIC\" or \"INTERVAL DAY TO SECOND\" or \"INTERVAL YEAR TO MONTH\" or \"INTERVAL\")"),
        "-TIME: {neg_err}"
    );

    // P2-8: INCOMPATIBLE_COLUMN_TYPE on TIME UNION INT and YM UNION DT
    for (label, left_e, right_e) in [
        ("TIME UNION INT", tm.clone(), pb_int(1)),
        ("YM UNION DT", ym.clone(), dt.clone()),
    ] {
        let rel = pb_union_all(
            pb_project(None, vec![pb_alias(left_e, "x")]),
            pb_project(None, vec![pb_alias(right_e, "x")]),
        );
        let err = compile_proto(&rel, crate::default_conf()).unwrap_err();
        assert!(
            err.message().contains("INCOMPATIBLE_COLUMN_TYPE"),
            "{label}: expected INCOMPATIBLE_COLUMN_TYPE, got {err}"
        );
    }

    // 2. Complex values that hold TIME or an ANSI interval are accepted with Spark's types.
    for (label, rel, expected_type) in [
        (
            "array(time)",
            pb_project(None, vec![pb_fn("array", vec![tm.clone()])]),
            "array<time(6)>",
        ),
        (
            "struct(ym)",
            pb_project(None, vec![pb_fn("struct", vec![ym.clone()])]),
            "struct<col1:interval year to month>",
        ),
        (
            "map(dt, 1)",
            pb_project(None, vec![pb_fn("map", vec![dt.clone(), pb_int(1)])]),
            "map<interval day to second,int>",
        ),
        (
            "CAST(NULL AS ARRAY<TIME(6)>)",
            pb_project(None, vec![pb_cast(pb_untyped_null(), pb_array_type(pb_time_type(Some(6))), expression::cast::EvalMode::Ansi)]),
            "array<time(6)>",
        ),
        (
            "TRY_CAST(NULL AS ARRAY<INTERVAL DAY>)",
            pb_project(None, vec![pb_cast(pb_untyped_null(), pb_array_type(pb_dt_type(Some(0), Some(0))), expression::cast::EvalMode::Try)]),
            "array<interval day>",
        ),
        (
            "CAST(array() AS ARRAY<TIME(6)>)",
            pb_project(None, vec![pb_cast(pb_fn("array", vec![]), pb_array_type(pb_time_type(Some(6))), expression::cast::EvalMode::Ansi)]),
            "array<time(6)>",
        ),
        (
            "CAST(map() AS MAP<STRING, INTERVAL YEAR>)",
            pb_project(
                None,
                vec![pb_cast(
                    pb_fn("map", vec![]),
                    pb_map_type(
                        pb::DataType { kind: Some(dt::Kind::String(Default::default())) },
                        pb_ym_type(Some(0), Some(0)),
                    ),
                    expression::cast::EvalMode::Ansi,
                )],
            ),
            "map<string,interval year>",
        ),
        (
            "ARRAY<TIME> null literal",
            pb_project(None, vec![pb_null_lit(pb_array_type(pb_time_type(Some(6))))]),
            "array<time(6)>",
        ),
    ] {
        let compiled = compile_proto(&rel, crate::default_conf())
            .unwrap_or_else(|e| panic!("{label}: expected acceptance, got {e}"));
        assert_eq!(
            crate::types::spark_simple_type(&compiled.output_fields[0].ty),
            expected_type,
            "{label}"
        );
    }

    // 3. Fail-closed UNIMPLEMENTED guards that remain
    for (label, rel, expected_tag) in [
        (
            "TIME == STRING (deferred to E2)",
            pb_project(None, vec![pb_fn("==", vec![tm.clone(), pb_str("00:00:01")])]),
            "[U-type]",
        ),
        (
            "LocalRelation with TIME",
            pb::Relation {
                rel_type: Some(pb::relation::RelType::LocalRelation(pb::LocalRelation {
                    data: None,
                    schema: Some("t time(6)".into()),
                })),
                ..Default::default()
            },
            "[U-type]",
        ),
        (
            "LocalRelation with INTERVAL",
            pb::Relation {
                rel_type: Some(pb::relation::RelType::LocalRelation(pb::LocalRelation {
                    data: None,
                    schema: Some("iv interval year to month".into()),
                })),
                ..Default::default()
            },
            "[U-type]",
        ),
    ] {
        let err = compile_proto(&rel, crate::default_conf()).unwrap_err();
        assert_eq!(err.code(), Code::Unimplemented, "{label}: {err}");
        assert!(err.message().contains(expected_tag), "{label}: expected {expected_tag}, got {err}");
    }

    // 4. spark.sql.legacy.interval.enabled=true is rejected cleanly
    let mut legacy_conf = crate::default_conf();
    legacy_conf.insert("spark.sql.legacy.interval.enabled".into(), "true".into());
    let err = compile_proto(&pb_project(None, vec![pb_int(1)]), legacy_conf).unwrap_err();
    assert_eq!(err.code(), Code::Unimplemented);
    assert!(err.message().contains("[U-configuration]"), "{err}");

    // 5. spark.sql.timeType.enabled=false enforces UNSUPPORTED_TIME_TYPE
    let mut no_time_conf = crate::default_conf();
    no_time_conf.insert("spark.sql.timeType.enabled".into(), "false".into());
    for (label, rel) in [
        ("TIME literal disabled", pb_project(None, vec![tm.clone()])),
        ("CAST NULL AS TIME disabled", pb_project(None, vec![pb_cast(pb_untyped_null(), pb_time_type(Some(6)), expression::cast::EvalMode::Ansi)])),
    ] {
        let err = compile_proto(&rel, no_time_conf.clone()).unwrap_err();
        assert!(
            err.message().contains("UNSUPPORTED_TIME_TYPE"),
            "{label}: expected UNSUPPORTED_TIME_TYPE, got {err}"
        );
    }

    // 6. Existing DATE + INTERVAL SQL paths continue to work with zero regressions
    for sql in [
        "SELECT DATE '2024-01-31' + INTERVAL 1 MONTH",
        "SELECT DATE '2024-01-01' + INTERVAL 5 DAY",
        "SELECT DATE '2024-03-01' - INTERVAL 1 DAY",
    ] {
        let plan = crate::from_sql::parse_query(sql).expect(sql);
        let snap = Snapshot { settings: crate::default_conf(), now: 1_700_000_000_000_000 };
        let read = crate::analyze::analyze(plan, &snap, &Default::default()).expect(sql);
        let compiled = compile_embedded(read, &AtomicBool::new(false)).expect(sql);
        assert_eq!(compiled.output_fields[0].ty, T::Date, "{sql}");
    }
}

// A Connect TIME literal may carry digits beyond its declared precision. Spark casts the map
// key to the common TIME(6), which truncates 123_456_789 to 123_456_000 and finds the entry;
// comparing the stored key as it is would return NULL instead.
#[test]
fn element_at_never_reads_a_time_map_key_without_its_cast() {
    let raw3 = pb_time_lit(123_456_789, 3);
    let clean6 = pb_time_lit(123_456_000, 6);
    let lookup = |key: &pb::Expression, at: &pb::Expression| {
        let map = pb_fn("map", vec![key.clone(), pb_int(7)]);
        compile_proto(
            &pb_project(None, vec![pb_fn("element_at", vec![map, at.clone()])]),
            crate::default_conf(),
        )
    };
    let err = lookup(&raw3, &clean6).unwrap_err();
    assert!(err.message().contains("[U-cast-pair]"), "{err}");

    // TIME(9) truncates nothing, so such a key needs no rewrite; and the lookup key always
    // goes through its cast, which truncates it to the key's precision.
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    for (key, at, expected) in [
        (&clean6, &raw3, Some(7)),
        (&pb_time_lit(123_456_789, 9), &clean6, None),
        (&pb_time_lit(123_456_000, 9), &clean6, Some(7)),
        // Widening a stored TIME(3) key to TIME(9) truncates nothing either, so the digits
        // beyond its declared precision stay and only the exact value finds the entry.
        (&raw3, &pb_time_lit(123_456_789, 9), Some(7)),
        (&raw3, &pb_time_lit(123_000_000, 9), None),
    ] {
        let compiled = lookup(key, at).expect("element_at");
        let batches = execute_embedded_spark(&db, &compiled);
        let col = batches[0].column(0).as_primitive::<Int32Type>();
        assert_eq!(col.is_valid(0).then(|| col.value(0)), expected);
    }
}

#[tokio::test]
async fn wave0_live_pyspark_connect_e2e_runner_and_golden() {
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
from pyspark.sql.connect.session import SparkSession
from pyspark.sql.connect.dataframe import DataFrame
from pyspark.sql.connect.plan import LogicalPlan
import pyspark.sql.connect.proto as pb

class RawProtoPlan(LogicalPlan):
    def __init__(self, rel):
        super().__init__(None)
        self._rel = rel
    def plan(self, session):
        return self._rel

def lit_expr(lit, alias):
    e = pb.Expression(literal=lit)
    return pb.Expression(alias=pb.Expression.Alias(expr=e, name=[alias]))

def ym_type(s, e):
    return pb.DataType(year_month_interval=pb.DataType.YearMonthInterval(start_field=s, end_field=e))

def dt_type(s, e):
    return pb.DataType(day_time_interval=pb.DataType.DayTimeInterval(start_field=s, end_field=e))

def tm_type(p):
    return pb.DataType(time=pb.DataType.Time(precision=p))

def row_rel(ym_y, ym_ym, dt_hs, dt_ds, t0, t9):
    exprs = [
        lit_expr(pb.Expression.Literal(null=ym_type(0, 0), data_type=ym_type(0, 0)) if ym_y is None else pb.Expression.Literal(year_month_interval=ym_y, data_type=ym_type(0, 0)), "ym_y"),
        lit_expr(pb.Expression.Literal(null=ym_type(0, 1), data_type=ym_type(0, 1)) if ym_ym is None else pb.Expression.Literal(year_month_interval=ym_ym, data_type=ym_type(0, 1)), "ym_ym"),
        lit_expr(pb.Expression.Literal(null=dt_type(1, 3), data_type=dt_type(1, 3)) if dt_hs is None else pb.Expression.Literal(day_time_interval=dt_hs, data_type=dt_type(1, 3)), "dt_hs"),
        lit_expr(pb.Expression.Literal(null=dt_type(0, 3), data_type=dt_type(0, 3)) if dt_ds is None else pb.Expression.Literal(day_time_interval=dt_ds, data_type=dt_type(0, 3)), "dt_ds"),
        lit_expr(pb.Expression.Literal(null=tm_type(0), data_type=tm_type(0)) if t0 is None else pb.Expression.Literal(time=pb.Expression.Literal.Time(nano=t0, precision=0), data_type=tm_type(0)), "t0"),
        lit_expr(pb.Expression.Literal(null=tm_type(9), data_type=tm_type(9)) if t9 is None else pb.Expression.Literal(time=pb.Expression.Literal.Time(nano=t9, precision=9), data_type=tm_type(9)), "t9"),
    ]
    return pb.Relation(project=pb.Project(expressions=exprs))

# Note: ym_y=-13 is normalized on decode by endField=YEAR to -12 before reaching Arrow!
r1 = row_rel(24, 37, 3_661_000_000, -(1 << 63), 0, 123_456_789)
r2 = row_rel(-13, -(1 << 31), -10_000_000, 0, 3_600_000_000_000, 86_399_999_999_999)
r3 = row_rel(None, None, None, None, None, None)
u1 = pb.Relation(set_op=pb.SetOperation(left_input=r1, right_input=r2, set_op_type=pb.SetOperation.SET_OP_TYPE_UNION, is_all=True))
u2 = pb.Relation(set_op=pb.SetOperation(left_input=u1, right_input=r3, set_op_type=pb.SetOperation.SET_OP_TYPE_UNION, is_all=True))

session = SparkSession.builder.remote(sys.argv[1]).create()
try:
    df = DataFrame(RawProtoPlan(u2), session)
    schema = df.schema
    expected_types = [
        ("ym_y", "interval year"),
        ("ym_ym", "interval year to month"),
        ("dt_hs", "interval hour to second"),
        ("dt_ds", "interval day to second"),
        ("t0", "time(0)"),
        ("t9", "time(9)"),
    ]
    assert [(f.name, f.dataType.simpleString()) for f in schema.fields] == expected_types, schema.simpleString()
    assert runner._has_temporal_arrow_type(schema)

    table, exec_schema = df._to_table()
    assert exec_schema is not None and exec_schema == schema
    rows = runner.extract_arrow_table(table, exec_schema)
    assert len(rows) == 3
    # Verify P1-1: row 1 ym_y=-13 arrived aligned as -12 in Arrow!
    assert rows[1][0] == {"ym_interval": -12}, rows[1][0]

    formatted = [
        [golden.hive(val, f.dataType.simpleString()) for val, f in zip(row, exec_schema.fields)]
        for row in rows
    ]
    assert formatted == [
        ["2-0", "3-1", "0 01:01:01.000000000", "-106751991 04:00:54.775808000", "00:00:00", "00:00:00.123456789"],
        ["-1-0", "-178956970-8", "-0 00:00:10.000000000", "0 00:00:00.000000000", "01:00:00", "23:59:59.999999999"],
        ["NULL", "NULL", "NULL", "NULL", "NULL", "NULL"],
    ], formatted

    # 0-row filtered result must also preserve exact proto schema and Arrow metadata
    empty_rel = pb.Relation(filter=pb.Filter(input=u2, condition=pb.Expression(literal=pb.Expression.Literal(boolean=False))))
    empty_df = DataFrame(RawProtoPlan(empty_rel), session)
    empty_table, empty_exec_schema = empty_df._to_table()
    assert empty_exec_schema is not None and empty_exec_schema == schema
    assert runner.extract_arrow_table(empty_table, empty_exec_schema) == []
finally:
    session.stop()
"#;

    let remote_url = format!("sc://127.0.0.1:{}", addr.port());
    let output = tokio::task::spawn_blocking(move || {
        Command::new(&python)
            .env("TZ", "UTC")
            .args(["-c", script, &remote_url, golden_dir.to_str().unwrap()])
            .output()
            .expect("spawn python")
    })
    .await
    .expect("join python");

    let _ = tx.send(());
    srv_handle.await.expect("join server");

    assert!(
        output.status.success(),
        "PySpark E2E failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
