//! ANSI `INTERVAL` arithmetic, numeric/decimal casts, and checked aggregate verification suite:
//! - Pure math & rounding invariants (exact integer `HALF_UP`, Guava `DoubleMath`,
//!   `DECIMAL128` 34-digit `HALF_EVEN` double-rounding vs `Decimal(39, DOWN)`, unaligned
//!   internal value preservation).
//! - Valid-first single-field mutation `restore()` negative tests across all 8 scalar
//!   kernels and 2 aggregate UDAFs (`interval_add`, `interval_sub`, `interval_mul`,
//!   `interval_div`, `interval_int_div`, `interval_abs`, `cast_num_to_interval`,
//!   `cast_interval_to_num`, `interval_sum`, `interval_avg`).
//! - End-to-end Embedded tests across ANSI & Legacy: arithmetic, `DIV`, `ABS`, `try_*`,
//!   `StrictRight` vs `DivisorFirst` evaluation order, `facts.rs` non-zero divisor guard,
//!   all-qualifier numeric/decimal <-> interval casts, and `SUM`/`AVG`/`TRY_SUM`/`TRY_AVG`.
//! - Real 2-worker `DistributedCluster` multi-file Parquet verification (asserting
//!   `routing_mode == "DistributedCluster"` and 2 active workers with `input_rows > 0`),
//!   covering single-worker overflow, cross-worker merge overflow, TRY sticky overflow
//!   merged with valid partial, empty/all-NULL/all-filtered groups, multi-group partial
//!   overflow, `DISTINCT` + `FILTER`, and child-expr error propagation.
//! - Live side-by-side stock Apache Spark 4.3.0 Connect E2E parity (raw Arrow `_to_table()`,
//!   exact schema `(name, type, nullable)`, exact values, and exact errors in ANSI & Legacy).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{DurationMicrosecondType, IntervalYearMonthType};
use arrow_array::{Array, ArrayRef, Decimal128Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_function::{FunctionId, StateField};
use goose_ir::{ExternalAggregateRef, ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::ir::{Node, Plan, RawScan};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::{
    CastIntervalToNumPayload, CastNumToIntervalPayload, IntervalArithPayload, IntervalFamily,
    IntervalFamilyPayload, IntervalIntDivPayload, IntervalNumTarget, KERNEL_VERSION,
    SPARK_NAMESPACE, SparkAggMode, SparkIntervalAggPayload,
    decimal128_mul_then_half_up_to_signed_u128, div_i128_half_up, guava_round_to_i32_half_up,
    guava_round_to_i64_half_up, interval_div_decimal_to_signed_u128,
    interval_mul_decimal_to_signed_u128, spark_udf_registry,
};

pub(super) struct TempDir(PathBuf);

impl TempDir {
    pub(super) fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-interval-arith-{prefix}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    pub(super) fn path(&self) -> &Path {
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

pub(super) struct DistributedCluster {
    http: HttpServerGuard,
    _workers: Vec<WorkerNode>,
    worker_addrs: Vec<String>,
    client: RemotePlanClient,
}

impl DistributedCluster {
    pub(super) async fn start() -> Self {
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
        for worker_name in ["interval_arith_w1", "interval_arith_w2"] {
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
            workers.push(worker);
            worker_addrs.push(addr);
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

    pub(super) async fn execute_and_assert_two_workers(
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

    pub(super) async fn execute_expect_err(&self, compiled: &CompiledPlan, label: &str) -> String {
        match self.client.execute_plan_job_mode(&compiled.envelope).await {
            Ok(_) => panic!("[{label}] expected distributed execution error, got Ok"),
            Err(e) => e.to_string(),
        }
    }

    pub(super) async fn stop(self) {
        drop(self._workers);
        self.http.stop().await;
    }
}

fn write_agg_parquet(
    path: &Path,
    grps: &[i32],
    flags: &[i32],
    ym_months: &[Option<i32>],
    dt_secs: &[Option<i64>],
) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("grp", ArrowType::Int32, false),
        ArrowField::new("flag", ArrowType::Int32, false),
        ArrowField::new("ym_m", ArrowType::Int32, true),
        ArrowField::new("dt_s", ArrowType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(grps.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(flags.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(ym_months.to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(dt_secs.to_vec())) as ArrayRef,
        ],
    )
    .expect("record batch");
    let file = File::create(path).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("writer");
    writer.write(&batch).expect("write");
    writer.close().expect("close");
}

pub(super) fn embedded_db() -> Arc<Database> {
    Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("embedded db")
}

fn make_conf(ansi: bool) -> HashMap<String, String> {
    let mut c = crate::default_conf();
    c.insert("spark.sql.ansi.enabled".into(), if ansi { "true" } else { "false" }.into());
    c
}

pub(super) fn parquet_view(files: &[PathBuf]) -> Plan {
    Plan {
        plan_id: None,
        node: Node::Files(Arc::new(RawScan {
            format: "parquet",
            paths: files.iter().map(|p| p.display().to_string()).collect(),
            options: BTreeMap::new(),
            schema: None,
        })),
    }
}

fn inline_views(node: &mut Node, views: &HashMap<String, Plan>) {
    match node {
        Node::Table { name } if name.len() == 1 => {
            if let Some(vp) = views.get(&name[0].to_ascii_lowercase()) {
                *node = vp.node.clone();
            }
        }
        Node::Project { input: Some(input), .. }
        | Node::Filter { input, .. }
        | Node::Qualify { input, .. }
        | Node::Aggregate { input, .. }
        | Node::Sort { input, .. }
        | Node::Limit { input, .. }
        | Node::Distinct { input, .. }
        | Node::Alias { input, .. }
        | Node::LateralView { input, .. }
        | Node::RepartitionByColumn { input, .. } => inline_views(&mut input.node, views),
        Node::Join { left, right, .. } | Node::SetOp { left, right, .. } => {
            inline_views(&mut left.node, views);
            inline_views(&mut right.node, views);
        }
        Node::WithCtes { ctes, input } => {
            for (_, p) in ctes {
                inline_views(&mut p.node, views);
            }
            inline_views(&mut input.node, views);
        }
        _ => {}
    }
}

fn compile_sql(sql: &str, conf: HashMap<String, String>) -> Result<CompiledPlan, tonic::Status> {
    compile_sql_with_views(sql, &HashMap::new(), conf)
}

pub(super) fn compile_sql_with_views(
    sql: &str,
    views: &HashMap<String, Plan>,
    conf: HashMap<String, String>,
) -> Result<CompiledPlan, tonic::Status> {
    let mut plan = crate::from_sql::parse_query(sql)?;
    if !views.is_empty() {
        inline_views(&mut plan.node, views);
    }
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

pub(super) fn run_embedded(db: &Arc<Database>, compiled: &CompiledPlan) -> Result<Vec<RecordBatch>, String> {
    let session = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&session, &compiled.envelope).map_err(|e| e.to_string())?;
    raw.into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|e| e.to_string()))
        .collect()
}

fn format_cell(col: &ArrayRef, row: usize) -> String {
    if col.is_null(row) {
        return "NULL".into();
    }
    match col.data_type() {
        ArrowType::Interval(arrow_schema::IntervalUnit::YearMonth) => {
            format!("ym:{}", col.as_primitive::<IntervalYearMonthType>().value(row))
        }
        ArrowType::Duration(arrow_schema::TimeUnit::Microsecond) => {
            format!("dt:{}", col.as_primitive::<DurationMicrosecondType>().value(row))
        }
        ArrowType::Int8 => col.as_primitive::<arrow_array::types::Int8Type>().value(row).to_string(),
        ArrowType::Int16 => col.as_primitive::<arrow_array::types::Int16Type>().value(row).to_string(),
        ArrowType::Int32 => col.as_primitive::<arrow_array::types::Int32Type>().value(row).to_string(),
        ArrowType::Int64 => col.as_primitive::<arrow_array::types::Int64Type>().value(row).to_string(),
        ArrowType::Boolean => col.as_boolean().value(row).to_string(),
        ArrowType::Utf8 => col.as_string::<i32>().value(row).to_string(),
        ArrowType::Decimal128(_, scale) => {
            let v = col.as_primitive::<arrow_array::types::Decimal128Type>().value(row);
            format!("dec({v},s={scale})")
        }
        other => panic!("unexpected arrow type {other:?}"),
    }
}

fn flatten_rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.num_rows() {
            rows.push((0..b.num_columns()).map(|c| format_cell(b.column(c), r)).collect());
        }
    }
    rows
}

fn eval_single(db: &Arc<Database>, sql: &str, ansi: bool) -> Vec<Vec<String>> {
    let compiled = compile_sql(sql, make_conf(ansi))
        .unwrap_or_else(|e| panic!("compile failed (ansi={ansi}) for `{sql}`: {e}"));
    let batches = run_embedded(db, &compiled)
        .unwrap_or_else(|e| panic!("exec failed (ansi={ansi}) for `{sql}`: {e}"));
    flatten_rows(&batches)
}

fn eval_err(db: &Arc<Database>, sql: &str, ansi: bool) -> String {
    match compile_sql(sql, make_conf(ansi)) {
        Err(e) => e.to_string(),
        Ok(compiled) => run_embedded(db, &compiled)
            .expect_err(&format!("expected error (ansi={ansi}) for `{sql}`")),
    }
}

// ---------------------------------------------------------------------------
// 1. Pure math & rounding invariants
// ---------------------------------------------------------------------------

#[test]
fn interval_arith_pure_math_rounding_and_double_rounding_invariants() {
    // Integer HALF_UP (half away from zero)
    assert_eq!(div_i128_half_up(1, 2), 1);
    assert_eq!(div_i128_half_up(-1, 2), -1);
    assert_eq!(div_i128_half_up(3, 2), 2);
    assert_eq!(div_i128_half_up(-3, 2), -2);
    assert_eq!(div_i128_half_up(1, -2), -1);
    assert_eq!(div_i128_half_up(-1, -2), 1);
    assert_eq!(div_i128_half_up(1, 3), 0);
    assert_eq!(div_i128_half_up(-1, 3), 0);
    assert_eq!(div_i128_half_up(2, 3), 1);
    assert_eq!(div_i128_half_up(-2, 3), -1);
    assert_eq!(div_i128_half_up(i128::from(i64::MIN), 2), i128::from(i64::MIN / 2));
    assert_eq!(div_i128_half_up(i128::from(i64::MAX), 2), (i128::from(i64::MAX) + 1) / 2);

    // Guava DoubleMath HALF_UP
    assert_eq!(guava_round_to_i32_half_up(0.5).unwrap(), 1);
    assert_eq!(guava_round_to_i32_half_up(-0.5).unwrap(), -1);
    assert_eq!(guava_round_to_i32_half_up(0.49999999999999994).unwrap(), 0);
    assert_eq!(guava_round_to_i32_half_up(-2_147_483_648.0).unwrap(), i32::MIN);
    assert_eq!(guava_round_to_i32_half_up(2_147_483_647.0).unwrap(), i32::MAX);
    assert!(guava_round_to_i32_half_up(2_147_483_647.5).is_err());
    assert!(guava_round_to_i32_half_up(-2_147_483_648.5).is_err());
    assert!(guava_round_to_i32_half_up(f64::NAN).is_err());
    assert!(guava_round_to_i32_half_up(f64::INFINITY).is_err());
    assert!(guava_round_to_i32_half_up(f64::NEG_INFINITY).is_err());

    assert_eq!(guava_round_to_i64_half_up(-9_223_372_036_854_775_808.0).unwrap(), i64::MIN);
    assert!(guava_round_to_i64_half_up(i64::MAX as f64).is_err()); // 2^63 out of range!
    assert_eq!(guava_round_to_i64_half_up(9_007_199_254_740_993_i64 as f64).unwrap(), 9_007_199_254_740_992);

    // DECIMAL128 double-rounding vs Decimal(39, DOWN) divergence (Spark 4.3.0 exact parity)
    let raw_38: i128 = 4_166_666_666_666_666_666_666_666_666_666_666_666;
    assert_eq!(decimal128_mul_then_half_up_to_signed_u128(raw_38, 38, 12), (false, Some(1)));
    assert_eq!(interval_mul_decimal_to_signed_u128(12, raw_38, 38), (false, Some(0)));
    assert_eq!(interval_div_decimal_to_signed_u128(1, 2, 0), (false, Some(1)));
    assert_eq!(interval_div_decimal_to_signed_u128(-1, 2, 0), (true, Some(1)));
    // Raw unaligned preservation: 80.654321BD -> INTERVAL HOUR TO MINUTE
    assert_eq!(
        decimal128_mul_then_half_up_to_signed_u128(80_654_321, 6, 60_000_000),
        (false, Some(4_839_259_260))
    );
}

// ---------------------------------------------------------------------------
// 2. Valid-first single-field mutation restore() negative tests (ALL 10 UDFs)
// ---------------------------------------------------------------------------

#[test]
fn interval_arith_restore_valid_first_single_field_mutation_tests() {
    let reg = spark_udf_registry();
    let make_ext = |name: &str,
                    arg_types: Vec<GooseType>,
                    return_type: GooseType,
                    fallibility: Fallibility,
                    nullable: bool,
                    payload: Vec<u8>| ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
        payload,
        argument_types: arg_types,
        return_type,
        volatility: Volatility::Immutable,
        fallibility,
        nullable,
        null_handling: NullHandling::Strict,
    };

    // interval_add & interval_sub
    for name in ["interval_add", "interval_sub"] {
        let ok_ym = IntervalArithPayload { family: IntervalFamily::YearMonth, try_mode: false }
            .encode()
            .unwrap();
        let ok_dt = IntervalArithPayload { family: IntervalFamily::DayTime, try_mode: true }
            .encode()
            .unwrap();
        let base_ym = make_ext(
            name,
            vec![GooseType::Int32, GooseType::Int32],
            GooseType::Int32,
            Fallibility::Fallible,
            false,
            ok_ym.clone(),
        );
        let base_dt = make_ext(
            name,
            vec![GooseType::Int64, GooseType::Int64],
            GooseType::Int64,
            Fallibility::Infallible,
            true,
            ok_dt,
        );
        assert!(reg.restore(&base_ym, "test").is_ok());
        assert!(reg.restore(&base_dt, "test").is_ok());
        // Single-field mutations
        let mut wrong_arg = base_ym.clone();
        wrong_arg.argument_types = vec![GooseType::Int64, GooseType::Int64];
        assert!(reg.restore(&wrong_arg, "test").is_err());
        let mut wrong_arity = base_ym.clone();
        wrong_arity.argument_types = vec![GooseType::Int32];
        assert!(reg.restore(&wrong_arity, "test").is_err());
        let mut extra_field = base_ym.clone();
        extra_field.payload = b"{\"family\":\"year_month\",\"try_mode\":false,\"extra\":1}".to_vec();
        assert!(reg.restore(&extra_field, "test").is_err());
        let mut bad_json = base_ym.clone();
        bad_json.payload = b"not-json".to_vec();
        assert!(reg.restore(&bad_json, "test").is_err());
    }

    // interval_mul & interval_div
    for name in ["interval_mul", "interval_div"] {
        let ok_ym = IntervalArithPayload { family: IntervalFamily::YearMonth, try_mode: false }
            .encode()
            .unwrap();
        let ok_dt = IntervalArithPayload { family: IntervalFamily::DayTime, try_mode: true }
            .encode()
            .unwrap();
        let base_ym = make_ext(
            name,
            vec![GooseType::Int32, GooseType::Decimal(10, 2)],
            GooseType::Int32,
            Fallibility::Fallible,
            false,
            ok_ym,
        );
        let base_dt = make_ext(
            name,
            vec![GooseType::Int64, GooseType::Float64],
            GooseType::Int64,
            Fallibility::Infallible,
            true,
            ok_dt,
        );
        assert!(reg.restore(&base_ym, "test").is_ok());
        assert!(reg.restore(&base_dt, "test").is_ok());
        for bad_args in [
            vec![GooseType::Int64, GooseType::Int32],
            vec![GooseType::Int32, GooseType::Utf8],
            vec![GooseType::Int32, GooseType::Decimal(0, 0)],
            vec![GooseType::Int32, GooseType::Decimal(39, 0)],
        ] {
            let mut m = base_ym.clone();
            m.argument_types = bad_args;
            assert!(reg.restore(&m, "test").is_err());
        }
        let mut extra = base_ym.clone();
        extra.payload = b"{\"family\":\"year_month\",\"try_mode\":false,\"x\":0}".to_vec();
        assert!(reg.restore(&extra, "test").is_err());
    }

    // interval_int_div
    {
        let ok = IntervalIntDivPayload { family: IntervalFamily::DayTime, ansi: true }
            .encode()
            .unwrap();
        let base = make_ext(
            "interval_int_div",
            vec![GooseType::Int64, GooseType::Int64],
            GooseType::Int64,
            Fallibility::Fallible,
            false,
            ok,
        );
        assert!(reg.restore(&base, "test").is_ok());
        let mut m1 = base.clone();
        m1.argument_types = vec![GooseType::Int32, GooseType::Int32];
        assert!(reg.restore(&m1, "test").is_err());
        let mut m2 = base.clone();
        m2.argument_types = vec![GooseType::Int64];
        assert!(reg.restore(&m2, "test").is_err());
        let mut m3 = base.clone();
        m3.payload = b"{\"family\":\"day_time\",\"ansi\":true,\"bad\":1}".to_vec();
        assert!(reg.restore(&m3, "test").is_err());
    }

    // interval_abs
    {
        let ok = IntervalFamilyPayload { family: IntervalFamily::YearMonth }.encode().unwrap();
        let base = make_ext(
            "interval_abs",
            vec![GooseType::Int32],
            GooseType::Int32,
            Fallibility::Fallible,
            false,
            ok,
        );
        assert!(reg.restore(&base, "test").is_ok());
        let mut m1 = base.clone();
        m1.argument_types = vec![GooseType::Int64];
        assert!(reg.restore(&m1, "test").is_err());
        let mut m2 = base.clone();
        m2.argument_types = vec![GooseType::Int32, GooseType::Int32];
        assert!(reg.restore(&m2, "test").is_err());
        let mut m3 = base.clone();
        m3.payload = b"{\"family\":\"year_month\",\"z\":true}".to_vec();
        assert!(reg.restore(&m3, "test").is_err());
    }

    // cast_num_to_interval
    {
        let ok_dt = CastNumToIntervalPayload {
            family: IntervalFamily::DayTime,
            start: 1,
            end: 2,
            try_mode: false,
        }
        .encode()
        .unwrap();
        let base_dt = make_ext(
            "cast_num_to_interval",
            vec![GooseType::Decimal(10, 4)],
            GooseType::Int64,
            Fallibility::Fallible,
            false,
            ok_dt,
        );
        assert!(reg.restore(&base_dt, "test").is_ok());
        // Strictly single-field mutations of the valid (start=1, end=2) descriptor.
        for (start, end) in [(3u8, 2u8), (1, 0), (1, 4)] {
            let mut m = base_dt.clone();
            m.payload = CastNumToIntervalPayload { family: IntervalFamily::DayTime, start, end, try_mode: false }.encode().unwrap();
            assert!(reg.restore(&m, "test").is_err(), "({start}, {end})");
        }
        let mut flt = base_dt.clone();
        flt.argument_types = vec![GooseType::Float64];
        assert!(reg.restore(&flt, "test").is_err());
        let mut txt = base_dt.clone();
        txt.argument_types = vec![GooseType::Utf8];
        assert!(reg.restore(&txt, "test").is_err());
        let mut extra = base_dt.clone();
        extra.payload = b"{\"family\":\"day_time\",\"start\":1,\"end\":2,\"try_mode\":false,\"u\":1}".to_vec();
        let err = reg.restore(&extra, "test").err().expect("extra field").to_string();
        assert!(err.contains("unknown field"), "{err}");

        let ok_ym = CastNumToIntervalPayload {
            family: IntervalFamily::YearMonth,
            start: 0,
            end: 1,
            try_mode: false,
        }
        .encode()
        .unwrap();
        let base_ym = make_ext(
            "cast_num_to_interval",
            vec![GooseType::Int32],
            GooseType::Int32,
            Fallibility::Fallible,
            false,
            ok_ym,
        );
        assert!(reg.restore(&base_ym, "test").is_ok());
        let mut oob_ym = base_ym.clone();
        oob_ym.payload = CastNumToIntervalPayload { family: IntervalFamily::YearMonth, start: 0, end: 2, try_mode: false }.encode().unwrap();
        assert!(reg.restore(&oob_ym, "test").is_err());
    }

    // cast_interval_to_num
    {
        let ok = CastIntervalToNumPayload {
            family: IntervalFamily::DayTime,
            start: 0,
            end: 3,
            target: IntervalNumTarget::Decimal { precision: 18, scale: 6 },
            try_mode: false,
        }
        .encode()
        .unwrap();
        let base = make_ext(
            "cast_interval_to_num",
            vec![GooseType::Int64],
            GooseType::Decimal(18, 6),
            Fallibility::Fallible,
            false,
            ok,
        );
        assert!(reg.restore(&base, "test").is_ok());
        let mut wrong_in = base.clone();
        wrong_in.argument_types = vec![GooseType::Int32];
        assert!(reg.restore(&wrong_in, "test").is_err());
        // Strictly single-field mutations of the valid Decimal(18, 6) target.
        for (precision, scale) in [(39u8, 6i8), (0, 6), (5, 6), (18, -1), (18, 19)] {
            let mut m = base.clone();
            m.payload = CastIntervalToNumPayload {
                family: IntervalFamily::DayTime,
                start: 0,
                end: 3,
                target: IntervalNumTarget::Decimal { precision, scale },
                try_mode: false,
            }
            .encode()
            .unwrap();
            let err = reg.restore(&m, "test").err().expect("invalid decimal").to_string();
            assert!(
                err.contains("cast_interval_to_num invalid target Decimal"),
                "{err}"
            );
        }
        let mut nested_extra = base.clone();
        nested_extra.payload =
            br#"{"family":"day_time","start":0,"end":3,"target":{"kind":"decimal","precision":18,"scale":6,"future":1},"try_mode":false}"#.to_vec();
        let err = reg.restore(&nested_extra, "test").err().expect("nested unknown field").to_string();
        assert!(err.contains("unknown field"), "{err}");

        // Integral targets: each starts from its own valid descriptor, then adds one nested field.
        for (target, kind, ret, fallibility) in [
            (IntervalNumTarget::Byte {}, "byte", GooseType::Int8, Fallibility::Fallible),
            (IntervalNumTarget::Short {}, "short", GooseType::Int16, Fallibility::Fallible),
            (IntervalNumTarget::Int {}, "int", GooseType::Int32, Fallibility::Fallible),
            (IntervalNumTarget::Long {}, "long", GooseType::Int64, Fallibility::Infallible),
        ] {
            let payload = CastIntervalToNumPayload {
                family: IntervalFamily::DayTime,
                start: 0,
                end: 3,
                target,
                try_mode: false,
            }
            .encode()
            .unwrap();
            let wire = format!(
                r#"{{"family":"day_time","start":0,"end":3,"target":{{"kind":"{kind}"}},"try_mode":false}}"#
            );
            assert_eq!(String::from_utf8(payload.clone()).unwrap(), wire);
            let valid = make_ext("cast_interval_to_num", vec![GooseType::Int64], ret, fallibility, false, payload);
            assert!(reg.restore(&valid, "test").is_ok(), "{kind}");
            let mut m = valid.clone();
            m.payload = wire.replace(&format!(r#""kind":"{kind}""#), &format!(r#""kind":"{kind}","future":1"#)).into_bytes();
            let err = reg.restore(&m, "test").err().expect("nested unknown field").to_string();
            assert!(err.contains("unknown field"), "{kind}: {err}");
        }
    }

    // interval_sum & interval_avg (ExternalAggregate)
    for (name, second_field) in [
        ("interval_sum", StateField { name: "has_val".into(), data_type: GooseType::Boolean, nullable: false }),
        ("interval_avg", StateField { name: "count".into(), data_type: GooseType::Int64, nullable: false }),
    ] {
        let bytes = if name == "interval_avg" { 24 } else { 16 };
        let ok_ym = SparkIntervalAggPayload { mode: SparkAggMode::Ansi, family: IntervalFamily::YearMonth }
            .encode()
            .unwrap();
        let base_ym = ExternalAggregateRef {
            id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
            argument_types: vec![GooseType::Int32],
            payload: ok_ym,
            return_type: GooseType::Int32,
            nullable: true,
            state_fields: vec![
                StateField { name: "sum".into(), data_type: GooseType::Int32, nullable: false },
                second_field.clone(),
            ],
            bytes_per_group: bytes,
        };
        assert!(reg.restore_aggregate(&base_ym, "test").is_ok());

        let ok_dt_try = SparkIntervalAggPayload { mode: SparkAggMode::Try, family: IntervalFamily::DayTime }
            .encode()
            .unwrap();
        let base_dt_try = ExternalAggregateRef {
            id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
            argument_types: vec![GooseType::Int64],
            payload: ok_dt_try,
            return_type: GooseType::Int64,
            nullable: true,
            state_fields: vec![
                StateField { name: "sum".into(), data_type: GooseType::Int64, nullable: false },
                second_field,
                StateField { name: "overflowed".into(), data_type: GooseType::Boolean, nullable: false },
            ],
            bytes_per_group: bytes,
        };
        assert!(reg.restore_aggregate(&base_dt_try, "test").is_ok());

        // Single-field mutations
        let mut wrong_arg = base_ym.clone();
        wrong_arg.argument_types = vec![GooseType::Int64];
        assert!(reg.restore_aggregate(&wrong_arg, "test").is_err());
        let mut wrong_arity = base_ym.clone();
        wrong_arity.argument_types = vec![GooseType::Int32, GooseType::Int32];
        assert!(reg.restore_aggregate(&wrong_arity, "test").is_err());
        let mut extra = base_ym.clone();
        extra.payload = b"{\"mode\":\"ansi\",\"family\":\"year_month\",\"k\":1}".to_vec();
        assert!(reg.restore_aggregate(&extra, "test").is_err());
        let mut oversize = base_ym.clone();
        oversize.payload = vec![b' '; 5000];
        assert!(reg.restore_aggregate(&oversize, "test").is_err());
    }
}

// ---------------------------------------------------------------------------
// 3. Embedded E2E: unaligned values, arithmetic, eval order, casts, aggregates
// ---------------------------------------------------------------------------

#[test]
fn interval_arith_embedded_unaligned_eval_order_casts_and_try() {
    let db = embedded_db();

    // Unaligned internal values and qualifier casts
    for ansi in [true, false] {
        assert_eq!(
            eval_single(&db, "SELECT CAST(80.654321BD AS INTERVAL HOUR TO MINUTE)", ansi),
            vec![vec!["dt:4839259260"]]
        );
        // Identity cast preserves unaligned micros
        assert_eq!(
            eval_single(
                &db,
                "SELECT CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS INTERVAL HOUR TO MINUTE)",
                ansi
            ),
            vec![vec!["dt:4839259260"]]
        );
        // Distinct qualifier cast with same endField=MINUTE truncates to minute!
        assert_eq!(
            eval_single(
                &db,
                "SELECT CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS INTERVAL DAY TO MINUTE)",
                ansi
            ),
            vec![vec!["dt:4800000000"]]
        );
        // Distinct qualifier cast widening to SECOND preserves raw micros!
        assert_eq!(
            eval_single(
                &db,
                "SELECT CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS INTERVAL HOUR TO SECOND)",
                ansi
            ),
            vec![vec!["dt:4839259260"]]
        );
        // CAST AS STRING formats truncated value
        assert_eq!(
            eval_single(
                &db,
                "SELECT CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS STRING)",
                ansi
            ),
            vec![vec!["INTERVAL '01:20' HOUR TO MINUTE"]]
        );
        // Unaligned YM: -1.5BD -> -18 months internally, != INTERVAL -1 YEAR
        assert_eq!(
            eval_single(
                &db,
                "SELECT CAST(-1.5BD AS INTERVAL YEAR), CAST(-1.5BD AS INTERVAL YEAR) = INTERVAL -1 YEAR, CAST(CAST(-1.5BD AS INTERVAL YEAR) AS INTERVAL YEAR TO MONTH) = INTERVAL -18 MONTH",
                ansi
            ),
            vec![vec!["ym:-18", "false", "true"]]
        );
        // DECIMAL128 double-rounding vs Interval * Decimal
        assert_eq!(
            eval_single(
                &db,
                "SELECT CAST(0.04166666666666666666666666666666666666BD AS INTERVAL YEAR), INTERVAL 12 MONTH * 0.04166666666666666666666666666666666666BD",
                ansi
            ),
            vec![vec!["ym:1", "ym:0"]]
        );

        // Checked +, -, ABS, *, /, DIV, TRY_* in BOTH ANSI and Legacy!
        assert_eq!(
            eval_single(
                &db,
                "SELECT INTERVAL 1 YEAR + INTERVAL 3 MONTH, INTERVAL 1 DAY - INTERVAL 30 MINUTE, INTERVAL 1 YEAR * 0.5, 2 * INTERVAL 2 SECOND, INTERVAL -1 MONTH / 2, ABS(INTERVAL '-5' YEAR), INTERVAL -8 HOUR DIV INTERVAL 3 HOUR",
                ansi
            ),
            vec![vec![
                "ym:15",
                "dt:84600000000",
                "ym:6",
                "dt:4000000",
                "ym:-1",
                "ym:60",
                "-2",
            ]]
        );

        // Checked overflow in BOTH ANSI and Legacy
        let add_ovf = eval_err(&db, "SELECT INTERVAL '2147483647' MONTH + INTERVAL '1' MONTH", ansi);
        assert!(add_ovf.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION"), "{add_ovf}");
        let sub_ovf = eval_err(&db, "SELECT INTERVAL '-2147483648' MONTH - INTERVAL '1' MONTH", ansi);
        assert!(sub_ovf.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION"), "{sub_ovf}");
        let abs_ovf = eval_err(&db, "SELECT ABS(INTERVAL '-2147483648' MONTH)", ansi);
        assert!(abs_ovf.contains("ARITHMETIC_OVERFLOW"), "{abs_ovf}");
        let div_zero = eval_err(&db, "SELECT INTERVAL '2' SECOND / 0", ansi);
        assert!(div_zero.contains("INTERVAL_DIVIDED_BY_ZERO"), "{div_zero}");
        let div_neg_zero = eval_err(&db, "SELECT INTERVAL '2' SECOND / -0.0D", ansi);
        assert!(div_neg_zero.contains("INTERVAL_DIVIDED_BY_ZERO"), "{div_neg_zero}");
        let min_div_neg1 = eval_err(&db, "SELECT INTERVAL '-2147483648' MONTH / -1", ansi);
        assert!(min_div_neg1.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION"), "{min_div_neg1}");
        // MIN DIV -1 raises ARITHMETIC_OVERFLOW (instead of Spark's silent wraparound) in both modes
        let ym_min_div = eval_err(&db, "SELECT INTERVAL '-2147483648' MONTH DIV INTERVAL '-1' MONTH", ansi);
        assert!(ym_min_div.contains("ARITHMETIC_OVERFLOW"), "{ym_min_div}");
        let dt_min_div = eval_err(
            &db,
            "SELECT INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND DIV INTERVAL '-0.000001' SECOND",
            ansi,
        );
        assert!(dt_min_div.contains("ARITHMETIC_OVERFLOW"), "{dt_min_div}");

        // TRY_* conversions to NULL
        assert_eq!(
            eval_single(
                &db,
                "SELECT try_add(INTERVAL '2147483647' MONTH, INTERVAL '1' MONTH), try_subtract(INTERVAL '-2147483648' MONTH, INTERVAL '1' MONTH), try_multiply(INTERVAL '2147483647' MONTH, 2), try_divide(INTERVAL '2' SECOND, 0), try_multiply(INTERVAL '1' MONTH, 'a'), try_divide(INTERVAL '1' MONTH, 'NaN')",
                ansi
            ),
            vec![vec!["NULL", "NULL", "NULL", "NULL", "NULL", "NULL"]]
        );
        // Analysis errors still surface under try_*
        let mismatch = eval_err(&db, "SELECT try_add(INTERVAL 2 YEAR, INTERVAL 2 SECOND)", ansi);
        assert!(mismatch.contains("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"), "{mismatch}");
        // Float/Double <-> Interval casts remain DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION
        for bad_cast in [
            "SELECT CAST(1.5D AS INTERVAL YEAR)",
            "SELECT TRY_CAST(1.5F AS INTERVAL DAY)",
            "SELECT CAST(INTERVAL 1 YEAR AS DOUBLE)",
            "SELECT TRY_CAST(INTERVAL 1 SECOND AS FLOAT)",
        ] {
            let err = eval_err(&db, bad_cast, ansi);
            assert!(err.contains("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION"), "{bad_cast}: {err}");
        }
    }

    // EvalContract: runtime StrictRight for `/` vs DivisorFirst for `DIV` (using non-constant
    // `range(1)` expressions so `NullPropagation` does not fold literal NULL away).
    assert_eq!(
        eval_single(
            &db,
            "SELECT IF(id = 0, CAST(NULL AS INTERVAL YEAR), INTERVAL 1 YEAR) / CAST(IF(id = 0, 'bad', '1') AS INT) FROM range(1)",
            true
        ),
        vec![vec!["NULL"]]
    );
    let err_left_first = eval_err(
        &db,
        "SELECT CAST(IF(id = 0, 'bad', '1') AS INTERVAL DAY) / IF(id = 0, CAST(NULL AS DOUBLE), 2.0D) FROM range(1)",
        true,
    );
    assert!(err_left_first.contains("INVALID_INTERVAL_FORMAT"), "{err_left_first}");
    assert_eq!(
        eval_single(
            &db,
            "SELECT CAST(IF(id = 0, 'bad', '1') AS INTERVAL DAY) DIV IF(id = 0, CAST(NULL AS INTERVAL DAY), INTERVAL 1 DAY) FROM range(1)",
            true
        ),
        vec![vec!["NULL"]]
    );
    // Legacy DIV zero skips dividend evaluation!
    assert_eq!(
        eval_single(
            &db,
            "SELECT CAST(IF(id = 0, 'bad', '1') AS INTERVAL DAY) DIV IF(id = 0, INTERVAL 0 DAY, INTERVAL 1 DAY) FROM range(1)",
            false
        ),
        vec![vec!["NULL"]]
    );
    // ANSI NULL dividend DIV zero -> NULL
    assert_eq!(
        eval_single(
            &db,
            "SELECT IF(id = 0, CAST(NULL AS INTERVAL DAY), INTERVAL 1 DAY) DIV IF(id = 0, INTERVAL 0 DAY, INTERVAL 1 DAY) FROM range(1)",
            true
        ),
        vec![vec!["NULL"]]
    );
    // ANSI non-null dividend DIV zero -> DIVIDE_BY_ZERO
    let err_div0 = eval_err(&db, "SELECT INTERVAL 1 DAY DIV INTERVAL 0 DAY", true);
    assert!(err_div0.contains("DIVIDE_BY_ZERO"), "{err_div0}");
    // ANSI try_multiply with fallible user child -> U-try-eval
    let err_try_child = eval_err(&db, "SELECT try_multiply(INTERVAL 1 MONTH, CAST('bad' AS INT))", true);
    assert!(err_try_child.contains("U-try-eval"), "{err_try_child}");
    // facts.rs non-zero divisor guard: interval / 0.5 overflow MUST stay lazy under WHERE/IF!
    assert_eq!(
        eval_single(
            &db,
            "SELECT x FROM (SELECT id, IF(id > 10, INTERVAL '2147483647' MONTH / 0.5, INTERVAL '1' MONTH) AS x FROM range(2)) WHERE id = 0",
            true
        ),
        vec![vec!["ym:1"]]
    );

    // Aliased raise_error (T::Null Ref) MUST NOT be dropped by literal-NULL shortcuts
    for ansi in [true, false] {
        for q in [
            "SELECT z + INTERVAL 1 MONTH FROM (SELECT raise_error('boom') AS z)",
            "SELECT INTERVAL 1 MONTH - z FROM (SELECT raise_error('boom') AS z)",
            "SELECT z * INTERVAL 1 MONTH FROM (SELECT raise_error('boom') AS z)",
            "SELECT INTERVAL 1 MONTH / z FROM (SELECT raise_error('boom') AS z)",
            "SELECT z DIV INTERVAL 1 MONTH FROM (SELECT raise_error('boom') AS z)",
            "SELECT INTERVAL 1 MONTH DIV z FROM (SELECT raise_error('boom') AS z)",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("USER_RAISED_EXCEPTION"), "[ansi={ansi}] {q}: {err}");
        }
        // Legacy DIV 0 skips aliased raise_error dividend!
        if !ansi {
            assert_eq!(
                eval_single(
                    &db,
                    "SELECT z DIV INTERVAL 0 MONTH FROM (SELECT raise_error('boom') AS z)",
                    false
                ),
                vec![vec!["NULL"]]
            );
        }
    }

    // Aliased fallible projections under try_add/try_subtract/try_multiply/try_divide -> U-try-eval
    for q in [
        "SELECT try_divide(i, 2) FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) t",
        "SELECT try_add(i, INTERVAL 1 MONTH) FROM (SELECT CAST(id + 2147483647L AS INTERVAL MONTH) AS i FROM range(2)) t",
        "SELECT i, try_divide(i, 2) FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) t",
    ] {
        let err = eval_err(&db, q, true);
        assert!(err.contains("U-try-eval"), "{q}: {err}");
    }
    // Real Aggregate boundary preserves TRY interval arithmetic
    assert_eq!(
        eval_single(
            &db,
            "SELECT try_add(s, INTERVAL 1 MONTH) FROM (SELECT SUM(INTERVAL 1 MONTH) AS s FROM range(2)) t",
            true
        ),
        vec![vec!["ym:3"]]
    );
    // Spark inlines CTEs (InlineCTE) and pushes projections through UNION ALL, so the consumer
    // TRY covers the producer projection too: fail closed in both modes.
    for ansi in [true, false] {
        for q in [
            "WITH t AS (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) SELECT try_divide(i, 2) FROM t",
            "WITH t AS (SELECT CAST(id + 2147483647L AS INTERVAL MONTH) AS i FROM range(2)) SELECT try_add(i, INTERVAL 1 MONTH) FROM t",
            "WITH t AS (SELECT raise_error('boom') AS i FROM range(2)) SELECT try_add(i, INTERVAL 1 MONTH) FROM t",
            "WITH t AS (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)), u AS (SELECT i AS j FROM t) SELECT try_divide(j, 2) FROM u",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("U-try-eval"), "[ansi={ansi}] {q}: {err}");
        }
        let q = "SELECT try_divide(i, 2) FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2) UNION ALL SELECT INTERVAL 1 MONTH AS i)";
        let err = eval_err(&db, q, ansi);
        assert!(err.contains("UNIMPLEMENTED [U-"), "[ansi={ansi}] {q}: {err}");
        // Fully demanded UNION ALL outputs reach placement, so each arm's risk must merge.
        for q in [
            "SELECT i, try_divide(i, 2) FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2) UNION ALL SELECT INTERVAL 1 MONTH AS i)",
            "SELECT i, try_divide(i, 2) FROM (SELECT INTERVAL 1 MONTH AS i UNION ALL SELECT INTERVAL 1 MONTH / id AS i FROM range(2))",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("U-try-eval"), "[ansi={ansi}] {q}: {err}");
        }
        // Spark removes eliminable joins (`EliminateOuterJoin`, `PropagateEmptyRelation`) and
        // pushes predicates into join children, so a consumer TRY covers the child projection.
        for q in [
            "WITH t AS (SELECT id, INTERVAL 1 MONTH / id AS i FROM range(2)) SELECT try_divide(t.i, 2) FROM t LEFT JOIN (SELECT id FROM range(2) GROUP BY id) r ON t.id = r.id",
            "SELECT try_divide(i, 2) FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) a LEFT JOIN (SELECT 1 AS k) b ON false",
            "SELECT a.id FROM (SELECT id, INTERVAL 1 MONTH / id AS i FROM range(2)) a JOIN range(2) b ON a.id = b.id AND try_divide(a.i, 2) IS NOT NULL",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("U-try-eval"), "[ansi={ansi}] {q}: {err}");
        }
        // A post-join filter over a fallible child is already rejected by `U-join`.
        let q = "SELECT a.id FROM (SELECT id, INTERVAL 1 MONTH / id AS i FROM range(2)) a JOIN range(2) b ON a.id = b.id WHERE try_divide(a.i, 2) IS NOT NULL";
        let err = eval_err(&db, q, ansi);
        assert!(err.contains("UNIMPLEMENTED [U-"), "[ansi={ansi}] {q}: {err}");
        // Every Spark `TryEval` form is guarded, not only interval arithmetic.
        for q in [
            "WITH t AS (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) SELECT try_to_binary(i, 'utf-8') FROM t",
            "SELECT try_to_binary(i, 'utf-8') FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) t",
            "SELECT try_to_binary(s, 'utf-8') FROM (SELECT CAST(INTERVAL 1 MONTH / id AS STRING) AS s FROM range(2)) t",
            "SELECT i FROM (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) t WHERE try_divide(i, 2) IS NOT NULL",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("U-try-eval"), "[ansi={ansi}] {q}: {err}");
        }
        if ansi {
            // `try_add(date, int)` is `TryEval(DateAdd(..))` in Spark.
            let q = "WITH t AS (SELECT CAST(10 DIV id AS INT) AS n FROM range(2)) SELECT try_add(DATE '2020-01-01', n) FROM t";
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("U-try-eval"), "{q}: {err}");
        }
        // `try_cast` and numeric `try_*` use `EvalMode.TRY` and let argument errors propagate.
        let q = "WITH t AS (SELECT INTERVAL 1 MONTH / id AS i FROM range(2)) SELECT try_cast(i AS STRING) FROM t";
        let err = eval_err(&db, q, ansi);
        assert!(err.contains("INTERVAL_DIVIDED_BY_ZERO"), "[ansi={ansi}] {q}: {err}");
        if ansi {
            let q = "WITH t AS (SELECT 10 DIV id AS x FROM range(2)) SELECT try_add(x, 1) FROM t";
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("DIVIDE_BY_ZERO"), "{q}: {err}");
        }
        // `TryEval` catches a directly fallible argument too, and simplification must not
        // rewrite a `TryEval` call away (`x + 0`, `x * 1`) before placement sees it.
        for q in [
            "SELECT try_add(raise_error('boom'), 1) FROM range(2)",
            "SELECT try_add(raise_error('boom'), 1)",
            "SELECT try_to_binary(raise_error('boom'), 'utf-8') FROM range(2)",
            "SELECT try_add(x, '0') FROM (SELECT CAST(INTERVAL 1 MONTH / id AS BIGINT) AS x FROM range(2)) t",
            "SELECT try_subtract(x, '0') FROM (SELECT CAST(INTERVAL 1 MONTH / id AS BIGINT) AS x FROM range(2)) t",
            "SELECT try_multiply(x, '1') FROM (SELECT CAST(INTERVAL 1 MONTH / id AS BIGINT) AS x FROM range(2)) t",
            "SELECT try_divide(x, '1') FROM (SELECT CAST(INTERVAL 1 MONTH / id AS BIGINT) AS x FROM range(2)) t",
            "SELECT try_add(DATE '2020-01-01', n) IS NULL FROM (SELECT CAST(INTERVAL 1 MONTH / id AS INT) AS n FROM range(2)) t",
            "SELECT try_subtract(DATE '2020-01-01', n) IS NULL FROM (SELECT CAST(INTERVAL 1 MONTH / id AS INT) AS n FROM range(2)) t",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("U-try-eval"), "[ansi={ansi}] {q}: {err}");
        }
        // `TryEval` stays nullable after `try_add(date, int)` is rebound as `DateAdd`, so
        // `IS NULL` is evaluated, not folded (the schema side is checked live).
        assert_eq!(
            eval_single(
                &db,
                "SELECT try_add(DATE '2020-01-01', n) IS NULL, try_subtract(DATE '2020-01-01', n) IS NOT NULL FROM VALUES (1), (2) AS t(n)",
                ansi
            ),
            vec![vec!["false", "true"], vec!["false", "true"]]
        );
        // A join over a safe child keeps TRY arithmetic.
        assert_eq!(
            eval_single(
                &db,
                "SELECT try_divide(a.i, 0) FROM (SELECT id, INTERVAL 1 MONTH AS i FROM range(2)) a JOIN range(2) b ON a.id = b.id",
                ansi
            ),
            vec![vec!["NULL"], vec!["NULL"]]
        );
        // An aggregate result is computed outside the consumer TRY in Spark too.
        assert_eq!(
            eval_single(
                &db,
                "WITH t AS (SELECT SUM(INTERVAL 1 MONTH) AS i FROM range(2)) SELECT try_add(i, INTERVAL 1 MONTH) FROM t",
                ansi
            ),
            vec![vec!["ym:3"]]
        );
    }

    // Implicit cast isolation: interval MUST NOT implicitly coerce to INT/BIGINT
    for ansi in [true, false] {
        for q in [
            "SELECT left('abc', INTERVAL 1 MONTH)",
            "SELECT right('abc', INTERVAL 1 MONTH)",
            "SELECT lpad('a', INTERVAL 3 DAY, 'x')",
            "SELECT rpad('a', INTERVAL 3 DAY, 'x')",
            "SELECT substring('abc', INTERVAL 1 MONTH, 1)",
            "SELECT regexp_extract('ab', '(a)', INTERVAL 1 MONTH)",
            "SELECT regexp_instr('ab', '(a)', INTERVAL 1 MONTH)",
            "SELECT locate('a', 'ab', INTERVAL 1 MONTH)",
            "SELECT split_part('a,b', ',', INTERVAL 1 MONTH)",
            "SELECT conv('10', INTERVAL 10 MONTH, 2)",
            "SELECT width_bucket(1, 0, 4, INTERVAL 2 DAY)",
        ] {
            let err = eval_err(&db, q, ansi);
            assert!(
                err.contains("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
                "[ansi={ansi}] {q}: {err}"
            );
        }
        assert_eq!(
            eval_single(&db, "SELECT left('abc', CAST(INTERVAL 1 MONTH AS INT))", ansi),
            vec![vec!["a"]]
        );
        // ...but intervals and TIME DO implicitly coerce to STRING (Spark AtomicType -> STRING).
        for (q, want) in [
            ("SELECT regexp_extract(INTERVAL 1 MONTH, '([0-9]+)', 1)", "1"),
            ("SELECT CAST(regexp_instr(INTERVAL 1 DAY, '1') AS STRING)", "11"),
            ("SELECT CAST(locate('1', INTERVAL 1 MONTH) AS STRING)", "11"),
            ("SELECT CAST(locate(INTERVAL 1 MONTH, 'xx') AS STRING)", "0"),
            ("SELECT CAST(locate('1', TIME '12:30:00') AS STRING)", "1"),
            ("SELECT regexp_extract(TIME '12:30:00', '([0-9]+)', 1)", "12"),
            ("SELECT CAST(split(INTERVAL 1 MONTH, ' ')[2] AS STRING)", "MONTH"),
            ("SELECT CAST(regexp_extract_all(INTERVAL 1 MONTH, '([0-9]+)', 1)[0] AS STRING)", "1"),
            ("SELECT CAST(to_binary(INTERVAL 1 MONTH, 'utf-8') AS STRING)", "INTERVAL '1' MONTH"),
        ] {
            assert_eq!(eval_single(&db, q, ansi), vec![vec![want]], "[ansi={ansi}] {q}");
        }
        // Spark validates the cast format string (INVALID_ARG_VALUE / INVALID_FORMAT);
        // a non-literal format fails closed.
        for q in ["SELECT to_binary('abc', INTERVAL 1 MONTH)", "SELECT to_char(1, INTERVAL 1 MONTH)"] {
            let err = eval_err(&db, q, ansi);
            assert!(err.contains("UNIMPLEMENTED [U-constant-fold]"), "[ansi={ansi}] {q}: {err}");
        }
    }

    // Depth limit on negated colon-cast chains matches positive chains
    let neg_chain = format!("SELECT -1{}", "::INT".repeat(65));
    let pos_chain = format!("SELECT 1{}", "::INT".repeat(65));
    let neg_err = eval_err(&db, &neg_chain, true);
    let pos_err = eval_err(&db, &pos_chain, true);
    assert!(neg_err.contains("nesting limit"), "{neg_err}");
    assert!(pos_err.contains("nesting limit"), "{pos_err}");

    // BIGINT -> INTERVAL YEAR error provenance split (narrowing BIGINT vs *12 INT)
    let narrow_err = eval_err(&db, "SELECT CAST(2147483648L AS INTERVAL YEAR)", true);
    assert!(narrow_err.contains("CAST_OVERFLOW") && narrow_err.contains("2147483648L"), "{narrow_err}");
    let mul12_err = eval_err(&db, "SELECT CAST(178956971L AS INTERVAL YEAR)", true);
    assert!(mul12_err.contains("CAST_OVERFLOW") && mul12_err.contains("178956971"), "{mul12_err}");
    assert!(!mul12_err.contains("178956971L"), "{mul12_err}");

    // Guava DoubleMath out-of-range formatting uses Java float_name
    let guava_err = eval_err(&db, "SELECT INTERVAL 1 MONTH * 1e20", true);
    assert!(guava_err.contains("1.0E20"), "{guava_err}");
}

#[test]
fn interval_agg_accumulator_direct_merge_and_contract_tests() {
    use goose_function::{EvalContext, FunctionId, StateField};
    use goose_ir::ExternalAggregateRef;
    use goose_types::DataType as GooseType;
    use goose_vector::{AlignedBuffer, FlatVector, MutableBitmap, QueryDeadline, Vector};
    use crate::spark_kernels::{
        IntervalFamily, KERNEL_VERSION, SPARK_NAMESPACE, SparkAggMode, SparkIntervalAggPayload,
    };

    let reg = spark_udf_registry();
    let never_cancel = || false;
    let eval_ctx = EvalContext::new(&never_cancel, QueryDeadline::after_ms(None));

    let restore_agg = |name: &str, mode: SparkAggMode, family: IntervalFamily| {
        let phys = match family {
            IntervalFamily::YearMonth => GooseType::Int32,
            IntervalFamily::DayTime => GooseType::Int64,
        };
        let mut state_fields = vec![
            StateField { name: "sum".into(), data_type: phys.clone(), nullable: false },
            StateField {
                name: if name == "interval_sum" { "has_val" } else { "count" }.into(),
                data_type: if name == "interval_sum" { GooseType::Boolean } else { GooseType::Int64 },
                nullable: false,
            },
        ];
        if mode == SparkAggMode::Try {
            state_fields.push(StateField {
                name: "overflowed".into(),
                data_type: GooseType::Boolean,
                nullable: false,
            });
        }
        let r = ExternalAggregateRef {
            id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
            argument_types: vec![phys.clone()],
            payload: SparkIntervalAggPayload { mode, family }.encode().unwrap(),
            return_type: phys,
            nullable: true,
            state_fields,
            bytes_per_group: if name == "interval_avg" { 24 } else { 16 },
        };
        reg.restore_aggregate(&r, "unit").expect("restore")
    };

    let vec_i32 = |vals: &[i32]| {
        Vector::Flat(FlatVector::Int32 { values: AlignedBuffer::from_slice(vals), nulls: None })
    };
    let vec_i64 = |vals: &[i64]| {
        Vector::Flat(FlatVector::Int64 { values: AlignedBuffer::from_slice(vals), nulls: None })
    };
    let first_value = |v: &Vector| -> i64 {
        match v {
            Vector::Flat(FlatVector::Int32 { values, .. }) => i64::from(values[0]),
            Vector::Flat(FlatVector::Int64 { values, .. }) => values[0],
            other => panic!("unexpected aggregate output vector {other:?}"),
        }
    };

    // 1. YM & DT normal SUM & AVG: cross-partial merge overflow raises INTERVAL_ARITHMETIC_OVERFLOW
    for name in ["interval_sum", "interval_avg"] {
        // YM
        let bound_ym = restore_agg(name, SparkAggMode::Ansi, IntervalFamily::YearMonth);
        let mut p1 = bound_ym.create_accumulator();
        let mut p2 = bound_ym.create_accumulator();
        p1.resize(1);
        p2.resize(1);
        let v1 = vec_i32(&[1_500_000_000]);
        let v2 = vec_i32(&[1_000_000_000]);
        p1.update_batch(&[&v1], &[0], None, &eval_ctx).unwrap();
        p2.update_batch(&[&v2], &[0], None, &eval_ctx).unwrap();
        let s1 = p1.emit_state(&eval_ctx).unwrap();
        let s2 = p2.emit_state(&eval_ctx).unwrap();
        let mut dst = bound_ym.create_accumulator();
        dst.resize(1);
        let s1_refs: Vec<&Vector> = s1.iter().collect();
        let s2_refs: Vec<&Vector> = s2.iter().collect();
        dst.merge_batch(&s1_refs, &[0], None, &eval_ctx).unwrap();
        let err = format!("{:?}", dst.merge_batch(&s2_refs, &[0], None, &eval_ctx).unwrap_err());
        assert!(err.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION"), "{name} YM: {err}");

        // DT
        let bound_dt = restore_agg(name, SparkAggMode::Ansi, IntervalFamily::DayTime);
        let mut d1 = bound_dt.create_accumulator();
        let mut d2 = bound_dt.create_accumulator();
        d1.resize(1);
        d2.resize(1);
        let dv1 = vec_i64(&[6_000_000_000_000_000_000]);
        let dv2 = vec_i64(&[6_000_000_000_000_000_000]);
        d1.update_batch(&[&dv1], &[0], None, &eval_ctx).unwrap();
        d2.update_batch(&[&dv2], &[0], None, &eval_ctx).unwrap();
        let ds1 = d1.emit_state(&eval_ctx).unwrap();
        let ds2 = d2.emit_state(&eval_ctx).unwrap();
        let mut ddst = bound_dt.create_accumulator();
        ddst.resize(1);
        let ds1_refs: Vec<&Vector> = ds1.iter().collect();
        let ds2_refs: Vec<&Vector> = ds2.iter().collect();
        ddst.merge_batch(&ds1_refs, &[0], None, &eval_ctx).unwrap();
        let err = format!("{:?}", ddst.merge_batch(&ds2_refs, &[0], None, &eval_ctx).unwrap_err());
        assert!(err.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION"), "{name} DT: {err}");
    }

    // 2. TRY_SUM & TRY_AVG sticky overflow in BOTH merge orders (overflowed + valid AND valid + overflowed)
    //    plus empty partial merged with valid and overflowed partials!
    for name in ["interval_sum", "interval_avg"] {
        for family in [IntervalFamily::YearMonth, IntervalFamily::DayTime] {
            let bound = restore_agg(name, SparkAggMode::Try, family);
            let mut ovf_acc = bound.create_accumulator();
            let mut valid_acc = bound.create_accumulator();
            let mut empty_acc = bound.create_accumulator();
            ovf_acc.resize(1);
            valid_acc.resize(1);
            empty_acc.resize(1);
            match family {
                IntervalFamily::YearMonth => {
                    let ov = vec_i32(&[i32::MAX, 1]);
                    let ok = vec_i32(&[-10]);
                    ovf_acc.update_batch(&[&ov], &[0, 0], None, &eval_ctx).unwrap();
                    valid_acc.update_batch(&[&ok], &[0], None, &eval_ctx).unwrap();
                }
                IntervalFamily::DayTime => {
                    let ov = vec_i64(&[i64::MAX, 1]);
                    let ok = vec_i64(&[-10]);
                    ovf_acc.update_batch(&[&ov], &[0, 0], None, &eval_ctx).unwrap();
                    valid_acc.update_batch(&[&ok], &[0], None, &eval_ctx).unwrap();
                }
            }
            let s_ovf = ovf_acc.emit_state(&eval_ctx).unwrap();
            let s_val = valid_acc.emit_state(&eval_ctx).unwrap();
            let s_emp = empty_acc.emit_state(&eval_ctx).unwrap();
            let r_ovf: Vec<&Vector> = s_ovf.iter().collect();
            let r_val: Vec<&Vector> = s_val.iter().collect();
            let r_emp: Vec<&Vector> = s_emp.iter().collect();

            // Order A: overflowed then valid then empty -> NULL
            let mut m_a = bound.create_accumulator();
            m_a.resize(1);
            m_a.merge_batch(&r_ovf, &[0], None, &eval_ctx).unwrap();
            m_a.merge_batch(&r_val, &[0], None, &eval_ctx).unwrap();
            m_a.merge_batch(&r_emp, &[0], None, &eval_ctx).unwrap();
            let out_a = m_a.evaluate(&eval_ctx).unwrap();
            assert!(out_a.is_null(0), "{name} {family:?} order A should be NULL");

            // Order B: valid then overflowed -> NULL
            let mut m_b = bound.create_accumulator();
            m_b.resize(1);
            m_b.merge_batch(&r_val, &[0], None, &eval_ctx).unwrap();
            m_b.merge_batch(&r_ovf, &[0], None, &eval_ctx).unwrap();
            let out_b = m_b.evaluate(&eval_ctx).unwrap();
            assert!(out_b.is_null(0), "{name} {family:?} order B should be NULL");

            // Empty + valid -> non-null (-10)
            let mut m_c = bound.create_accumulator();
            m_c.resize(1);
            m_c.merge_batch(&r_emp, &[0], None, &eval_ctx).unwrap();
            m_c.merge_batch(&r_val, &[0], None, &eval_ctx).unwrap();
            let out_c = m_c.evaluate(&eval_ctx).unwrap();
            assert!(!out_c.is_null(0), "{name} {family:?} empty+valid should be non-null");
            assert_eq!(first_value(&out_c), -10, "{name} {family:?} empty+valid");

            // Two individually valid partials whose merge overflows -> sticky NULL, both orders,
            // and later valid partials do not clear it.
            let (hi, lo) = match family {
                IntervalFamily::YearMonth => (vec_i32(&[i32::MAX]), vec_i32(&[1])),
                IntervalFamily::DayTime => (vec_i64(&[i64::MAX]), vec_i64(&[1])),
            };
            let mut hi_acc = bound.create_accumulator();
            let mut lo_acc = bound.create_accumulator();
            hi_acc.resize(1);
            lo_acc.resize(1);
            hi_acc.update_batch(&[&hi], &[0], None, &eval_ctx).unwrap();
            lo_acc.update_batch(&[&lo], &[0], None, &eval_ctx).unwrap();
            let s_hi = hi_acc.emit_state(&eval_ctx).unwrap();
            let s_lo = lo_acc.emit_state(&eval_ctx).unwrap();
            let r_hi: Vec<&Vector> = s_hi.iter().collect();
            let r_lo: Vec<&Vector> = s_lo.iter().collect();
            for (a, b) in [(&r_hi, &r_lo), (&r_lo, &r_hi)] {
                let mut m = bound.create_accumulator();
                m.resize(1);
                m.merge_batch(a, &[0], None, &eval_ctx).unwrap();
                m.merge_batch(b, &[0], None, &eval_ctx).unwrap();
                m.merge_batch(&r_val, &[0], None, &eval_ctx).unwrap();
                let out = m.evaluate(&eval_ctx).unwrap();
                assert!(out.is_null(0), "{name} {family:?} valid+valid merge overflow should be NULL");
            }
        }
    }

    // 3. Contract violation on wrong input vector type and NULL in non-nullable state vector
    let bound_ym_sum = restore_agg("interval_sum", SparkAggMode::Ansi, IntervalFamily::YearMonth);
    let mut bad_acc = bound_ym_sum.create_accumulator();
    bad_acc.resize(1);
    let wrong_vec = vec_i64(&[1]);
    assert!(bad_acc.update_batch(&[&wrong_vec], &[0], None, &eval_ctx).is_err());

    let mut null_bm = MutableBitmap::new_all_set(1);
    null_bm.unset(0);
    let null_bool = Vector::Flat(FlatVector::Boolean {
        values: MutableBitmap::new_all_set(1).freeze(),
        nulls: Some(null_bm.freeze()),
    });
    let sum_vec = vec_i32(&[5]);
    assert!(bad_acc.merge_batch(&[&sum_vec, &null_bool], &[0], None, &eval_ctx).is_err());

    // 4. A NULL non-nullable `sum` is rejected even in empty and overflowed partials.
    let mut sum_nulls = MutableBitmap::new_all_set(1);
    sum_nulls.unset(0);
    let null_sum = Vector::Flat(FlatVector::Int32 {
        values: AlignedBuffer::from_slice(&[0]),
        nulls: Some(sum_nulls.freeze()),
    });
    let bool_vec = |v: bool| {
        let mut bm = MutableBitmap::new_all_set(1);
        if !v {
            bm.unset(0);
        }
        Vector::Flat(FlatVector::Boolean { values: bm.freeze(), nulls: None })
    };
    let zero_count = vec_i64(&[0]);
    let one_count = vec_i64(&[1]);
    for name in ["interval_sum", "interval_avg"] {
        for mode in [SparkAggMode::Ansi, SparkAggMode::Try] {
            let bound = restore_agg(name, mode, IntervalFamily::YearMonth);
            let mut cases: Vec<(&str, Vec<Vector>)> = Vec::new();
            let (empty_second, live_second) = if name == "interval_sum" {
                (bool_vec(false), bool_vec(true))
            } else {
                (zero_count.clone(), one_count.clone())
            };
            if mode == SparkAggMode::Try {
                cases.push(("empty", vec![null_sum.clone(), empty_second.clone(), bool_vec(false)]));
                cases.push(("overflowed", vec![null_sum.clone(), live_second.clone(), bool_vec(true)]));
            } else {
                cases.push(("empty", vec![null_sum.clone(), empty_second.clone()]));
            }
            for (label, states) in cases {
                let mut acc = bound.create_accumulator();
                acc.resize(1);
                let refs: Vec<&Vector> = states.iter().collect();
                let err = format!("{:?}", acc.merge_batch(&refs, &[0], None, &eval_ctx).unwrap_err());
                assert!(err.contains("ContractViolation"), "{name} {mode:?} {label}: {err}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Real 2-Worker DistributedCluster Interval Aggregates Verification
// ---------------------------------------------------------------------------

// Spark truncates a compact DECIMAL(17,17) 0.99999999999999999 to 0 but rounds a
// `BigDecimal`-backed one through DOUBLE to 1 when narrowing below BIGINT, so the implicit
// INT casts of `substring`/`lpad` must refuse rather than pick one.
#[test]
fn interval_arith_decimal_column_int_narrowing_fails_closed() {
    let dir = TempDir::new("dec-narrow");
    let write = |name: &str, fields: &[(&str, u8, i128)]| {
        let path = dir.path().join(name);
        let schema = Arc::new(ArrowSchema::new(
            fields.iter().map(|(n, p, _)| ArrowField::new(*n, ArrowType::Decimal128(*p, 17), false)).collect::<Vec<_>>(),
        ));
        let cols = fields
            .iter()
            .map(|(_, p, v)| {
                Arc::new(Decimal128Array::from(vec![*v]).with_precision_and_scale(*p, 17).expect("decimal")) as ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), cols).expect("record batch");
        let mut writer = ArrowWriter::try_new(File::create(&path).expect("create parquet"), schema, None).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        parquet_view(&[path])
    };
    let one = 99_999_999_999_999_999_i128;
    let views = HashMap::from([
        ("dec_t".to_string(), write("dec.parquet", &[("n", 17, one)])),
        ("dec2_t".to_string(), write("dec2.parquet", &[("a", 18, one), ("b", 18, 0)])),
    ]);
    let db = embedded_db();
    for ansi in [true, false] {
        // Widening at the same scale keeps Spark's value compact, so DECIMAL(19,17) narrows
        // by representation too.
        for (q, try_mode) in [
            ("SELECT substring('abc', 1, n) FROM dec_t", false),
            ("SELECT lpad('abc', n, 'x') FROM dec_t", false),
            ("SELECT rpad('abc', n, 'x') FROM dec_t", false),
            ("SELECT CAST(n AS INT) FROM dec_t", false),
            ("SELECT substring('abc', 1, CAST(n AS DECIMAL(19,17))) FROM dec_t", false),
            ("SELECT substring('abc', 1, a + b) FROM dec2_t", false),
            ("SELECT TRY_CAST(n AS INT) FROM dec_t", true),
            ("SELECT TRY_CAST(CAST(n AS DECIMAL(19,17)) AS INT) FROM dec_t", true),
        ] {
            let err = match compile_sql_with_views(q, &views, make_conf(ansi)) {
                Err(e) => e.to_string(),
                Ok(c) => panic!("[ansi={ansi}] {q}: expected refusal, got {:?}", flatten_rows(&run_embedded(&db, &c).expect("run"))),
            };
            let code = if ansi || try_mode { "[U-cast-pair]" } else { "[U-legacy-narrowing]" };
            assert!(err.contains(code), "[ansi={ansi}] {q}: expected {code}, got {err}");
        }
    }
    // BIGINT truncates exactly on both Spark paths.
    let c = compile_sql_with_views("SELECT CAST(n AS BIGINT) FROM dec_t", &views, make_conf(true)).expect("compile");
    assert_eq!(flatten_rows(&run_embedded(&db, &c).expect("run")), vec![vec!["0"]]);
}

#[tokio::test]
async fn interval_agg_distributed_two_worker_verification() {
    let dir = TempDir::new("dist-agg");
    // Partition 1 (Worker A):
    //   grp 1: normal + duplicates (10m, 10m, 20m; 10s, 10s, 20s)
    //   grp 2: cross-worker merge overflow (1_500_000_000m; 6_000_000_000_000s)
    //   grp 3: single-worker overflow (i32::MAX, 1; 9_223_372_036_854s, 1s)
    //   grp 4: all NULL
    //   grp 5: filtered out (flag = 0)
    let p1 = dir.path().join("part-00001.parquet");
    let p2 = dir.path().join("part-00002.parquet");
    write_agg_parquet(
        &p1,
        &[1, 1, 1, 2, 3, 3, 4, 5],
        &[1, 1, 0, 1, 1, 1, 1, 0],
        &[Some(10), Some(10), Some(20), Some(1_500_000_000), Some(i32::MAX), Some(1), None, Some(7)],
        &[
            Some(10),
            Some(10),
            Some(20),
            Some(6_000_000_000_000),
            Some(9_223_372_036_854),
            Some(1),
            None,
            Some(7),
        ],
    );
    // Partition 2 (Worker B):
    //   grp 1: (10m, 30m; 10s, 30s) -> with flag=1: values [10, 10, 10, 30], distinct [10, 30]
    //   grp 2: (1_000_000_000m; 6_000_000_000_000s) -> each partial fits, merge overflows!
    //   grp 3: (-1m; -1s) -> valid partial merged with already-overflowed TRY partial -> stays NULL!
    //   grp 4: all NULL
    //   grp 5: filtered out (flag = 0)
    write_agg_parquet(
        &p2,
        &[1, 1, 2, 3, 4, 5],
        &[1, 1, 1, 1, 1, 0],
        &[Some(10), Some(30), Some(1_000_000_000), Some(-1), None, Some(9)],
        &[Some(10), Some(30), Some(6_000_000_000_000), Some(-1), None, Some(9)],
    );

    let mut views = HashMap::new();
    views.insert("agg_t".into(), parquet_view(&[p1, p2]));

    let db = embedded_db();
    let cluster = DistributedCluster::start().await;

    // 4a. TRY_SUM & TRY_AVG across all 5 groups (normal, cross-worker merge overflow,
    //     single-worker sticky overflow merged with -1, all-NULL, all-filtered) in ANSI & Legacy
    let sql_try_all = "
        SELECT
            grp,
            TRY_SUM(CAST(ym_m AS INTERVAL MONTH)) AS tsum_ym,
            TRY_AVG(CAST(ym_m AS INTERVAL MONTH)) AS tavg_ym,
            TRY_SUM(CAST(dt_s AS INTERVAL SECOND)) AS tsum_dt,
            TRY_AVG(CAST(dt_s AS INTERVAL SECOND)) AS tavg_dt,
            TRY_SUM(CAST(ym_m AS INTERVAL MONTH)) FILTER (WHERE flag = 1) AS fsum_ym,
            TRY_AVG(CAST(ym_m AS INTERVAL MONTH)) FILTER (WHERE flag = 1) AS favg_ym
        FROM agg_t
        GROUP BY grp
        ORDER BY grp
    ";
    for ansi in [true, false] {
        let compiled = compile_sql_with_views(sql_try_all, &views, make_conf(ansi)).expect("compile");
        let emb = flatten_rows(&run_embedded(&db, &compiled).expect("emb"));
        let dist = flatten_rows(
            &cluster
                .execute_and_assert_two_workers(&compiled, &format!("try_all_ansi_{ansi}"))
                .await,
        );
        assert_eq!(dist, emb, "ansi={ansi} dist vs emb mismatch");
        assert_eq!(
            dist,
            vec![
                // grp 1: all rows=[10,10,20,10,30] sum=80 avg=16; flag=1 rows=[10,10,10,30] sum=60 avg=15
                vec!["1", "ym:80", "ym:16", "dt:80000000", "dt:16000000", "ym:60", "ym:15"],
                // grp 2: cross-worker merge overflow -> NULL
                vec!["2", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"],
                // grp 3: single-worker overflow merged with -1 -> sticky NULL
                vec!["3", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"],
                // grp 4: all NULL -> NULL
                vec!["4", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"],
                // grp 5: unfiltered sum=16 avg=8; filtered (flag=1) empty -> NULL
                vec!["5", "ym:16", "ym:8", "dt:16000000", "dt:8000000", "NULL", "NULL"],
            ]
        );
    }

    // 4b. Normal SUM & AVG on non-overflowing groups + DISTINCT + FILTER (ANSI & Legacy)
    let sql_distinct_filter = "
        SELECT
            grp,
            SUM(DISTINCT CAST(ym_m AS INTERVAL MONTH)) FILTER (WHERE flag = 1) AS dsum_ym,
            AVG(DISTINCT CAST(ym_m AS INTERVAL MONTH)) FILTER (WHERE flag = 1) AS davg_ym,
            SUM(DISTINCT CAST(dt_s AS INTERVAL SECOND)) FILTER (WHERE flag = 1) AS dsum_dt,
            AVG(DISTINCT CAST(dt_s AS INTERVAL SECOND)) FILTER (WHERE flag = 1) AS davg_dt
        FROM agg_t
        WHERE grp IN (1, 4, 5)
        GROUP BY grp
        ORDER BY grp
    ";
    for ansi in [true, false] {
        let compiled =
            compile_sql_with_views(sql_distinct_filter, &views, make_conf(ansi)).expect("compile");
        let emb = flatten_rows(&run_embedded(&db, &compiled).expect("emb"));
        let dist = flatten_rows(
            &cluster
                .execute_and_assert_two_workers(&compiled, &format!("distinct_filter_{ansi}"))
                .await,
        );
        assert_eq!(dist, emb);
        assert_eq!(
            dist,
            vec![
                // grp 1 flag=1 distinct {10, 30} -> sum=40, avg=20
                vec!["1", "ym:40", "ym:20", "dt:40000000", "dt:20000000"],
                vec!["4", "NULL", "NULL", "NULL", "NULL"],
                vec!["5", "NULL", "NULL", "NULL", "NULL"],
            ]
        );
    }

    // 4c. Ordinary SUM & AVG overflow (single-worker grp 3 AND cross-worker merge grp 2)
    //     MUST raise INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION (`try_add`) in BOTH ANSI & Legacy!
    for ansi in [true, false] {
        for (label, sql) in [
            ("merge_ovf_sum_ym", "SELECT SUM(CAST(ym_m AS INTERVAL MONTH)) FROM agg_t WHERE grp = 2"),
            ("merge_ovf_avg_ym", "SELECT AVG(CAST(ym_m AS INTERVAL MONTH)) FROM agg_t WHERE grp = 2"),
            ("merge_ovf_sum_dt", "SELECT SUM(CAST(dt_s AS INTERVAL SECOND)) FROM agg_t WHERE grp = 2"),
            ("merge_ovf_avg_dt", "SELECT AVG(CAST(dt_s AS INTERVAL SECOND)) FROM agg_t WHERE grp = 2"),
            ("single_ovf_sum_ym", "SELECT SUM(CAST(ym_m AS INTERVAL MONTH)) FROM agg_t WHERE grp = 3"),
            ("single_ovf_avg_dt", "SELECT AVG(CAST(dt_s AS INTERVAL SECOND)) FROM agg_t WHERE grp = 3"),
        ] {
            let compiled = compile_sql_with_views(sql, &views, make_conf(ansi)).expect("compile");
            let err = cluster.execute_expect_err(&compiled, label).await;
            assert!(
                err.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION"),
                "[{label} ansi={ansi}] expected INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION, got {err}"
            );
        }
        // Child-expression error inside TRY_SUM / TRY_AVG must NOT be swallowed!
        let compiled_div0 = compile_sql_with_views(
            "SELECT TRY_SUM(CAST(ym_m AS INTERVAL MONTH) / 0) FROM agg_t WHERE grp = 1",
            &views,
            make_conf(ansi),
        )
        .expect("compile try_sum div0");
        let err_div0 = cluster.execute_expect_err(&compiled_div0, "try_sum_div0").await;
        assert!(err_div0.contains("INTERVAL_DIVIDED_BY_ZERO"), "{err_div0}");
    }

    // 4d. All-filtered input (non-prunable predicate so both workers scan all rows) -> NULL
    let compiled_empty = compile_sql_with_views(
        "SELECT SUM(CAST(ym_m AS INTERVAL MONTH)), AVG(CAST(dt_s AS INTERVAL SECOND)) FROM agg_t WHERE grp * 0 = 1",
        &views,
        make_conf(true),
    )
    .expect("compile empty");
    let emb_empty = flatten_rows(&run_embedded(&db, &compiled_empty).expect("emb empty"));
    let dist_empty = flatten_rows(
        &cluster
            .execute_and_assert_two_workers(&compiled_empty, "empty_agg")
            .await,
    );
    assert_eq!(emb_empty, vec![vec!["NULL", "NULL"]]);
    assert_eq!(dist_empty, emb_empty);

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// 5. Live side-by-side stock Apache Spark 4.3.0 Connect E2E Parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn interval_arith_live_pyspark_4_3_0_connect_e2e_parity() {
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
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession

value_queries = [
    # Arithmetic & display names
    "SELECT INTERVAL '2-2' YEAR TO MONTH + INTERVAL '3' MONTH, INTERVAL '2' YEAR - INTERVAL '3-3' YEAR TO MONTH, INTERVAL '1' DAY - INTERVAL '30' MINUTE, INTERVAL '1' YEAR * 0.5, 2 * INTERVAL '2' SECOND, '2' * INTERVAL '2' SECOND, INTERVAL '-1' MONTH / 2, INTERVAL '2' SECOND / '2'",
    "SELECT INTERVAL '2' YEAR DIV INTERVAL '3' MONTH, INTERVAL '-8' HOUR DIV INTERVAL '3' HOUR, ABS(INTERVAL '-2' YEAR), ABS(INTERVAL '-1 02:03:04.5' DAY TO SECOND)",
    "SELECT try_add(INTERVAL '2147483647' MONTH, INTERVAL '1' MONTH), try_subtract(INTERVAL '-2147483648' MONTH, INTERVAL '1' MONTH), try_multiply(INTERVAL '2147483647' MONTH, 2), try_divide(INTERVAL '2' SECOND, 0), try_multiply(2, INTERVAL '2' YEAR), try_divide(INTERVAL '1' DAY, 'Infinity')",
    # Unaligned Decimal->Interval preservation + qualifier cast + comparison + string cast
    "SELECT CAST(80.654321BD AS INTERVAL HOUR TO MINUTE), CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS INTERVAL HOUR TO MINUTE), CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS INTERVAL DAY TO MINUTE), CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS INTERVAL HOUR TO SECOND), CAST(CAST(80.654321BD AS INTERVAL HOUR TO MINUTE) AS STRING)",
    "SELECT CAST(-1.5BD AS INTERVAL YEAR), CAST(-1.5BD AS INTERVAL YEAR) = INTERVAL -1 YEAR, CAST(CAST(-1.5BD AS INTERVAL YEAR) AS INTERVAL YEAR TO MONTH) = INTERVAL -18 MONTH, CAST(0.04166666666666666666666666666666666666BD AS INTERVAL YEAR) = INTERVAL 1 MONTH, INTERVAL 12 MONTH * 0.04166666666666666666666666666666666666BD = INTERVAL 0 MONTH",
    # All-qualifier numeric & decimal <-> interval casts (including TRY_CAST)
    "SELECT CAST(CAST(-122 AS SMALLINT) AS INTERVAL YEAR TO MONTH), CAST(CAST(100 AS TINYINT) AS INTERVAL HOUR TO SECOND), CAST(INTERVAL '-10-2' YEAR TO MONTH AS SMALLINT), CAST(INTERVAL '1 02:03:04.5' DAY TO SECOND AS DECIMAL(18, 6)), CAST(INTERVAL '25' HOUR AS INT), TRY_CAST(2147483647 AS INTERVAL YEAR), TRY_CAST(INTERVAL '10.123' SECOND AS DECIMAL(1, 0))",
    # Aggregates (SUM, AVG, TRY_SUM, TRY_AVG, DISTINCT, FILTER, empty/NULL)
    "SELECT SUM(col), AVG(col), TRY_SUM(col), TRY_AVG(col) FROM VALUES (INTERVAL '1' MONTH), (INTERVAL '2' MONTH), (CAST(NULL AS INTERVAL MONTH)) AS t(col)",
    "SELECT SUM(col), AVG(col), TRY_SUM(col), TRY_AVG(col) FROM VALUES (INTERVAL '1' SECOND), (INTERVAL '2' SECOND), (INTERVAL '2' SECOND) AS t(col)",
    "SELECT TRY_SUM(col), TRY_AVG(col) FROM VALUES (INTERVAL '2147483647' MONTH), (INTERVAL '1' MONTH) AS t(col)",
    "SELECT TRY_SUM(col), TRY_AVG(col) FROM VALUES (INTERVAL '106751991' DAY), (INTERVAL '1' DAY) AS t(col)",
    "SELECT SUM(DISTINCT col) FILTER (WHERE id > 0), AVG(DISTINCT col) FILTER (WHERE id > 0) FROM VALUES (0, INTERVAL '99' MONTH), (1, INTERVAL '1' MONTH), (2, INTERVAL '1' MONTH), (3, INTERVAL '3' MONTH) AS t(id, col)",
    # Interval -> STRING implicit coercion in string parameters
    "SELECT regexp_extract(INTERVAL 1 MONTH, '([0-9]+)', 1), regexp_instr(INTERVAL 1 DAY, '1'), locate('1', INTERVAL 1 MONTH), locate(INTERVAL 1 MONTH, 'xx'), split(INTERVAL 1 MONTH, ' ')",
    # `TryEval` is nullable even when the rewritten `DateAdd` / `DateSub` inputs are not
    "SELECT try_add(DATE '2020-01-01', n), try_subtract(DATE '2020-01-01', n), try_add(DATE '2020-01-01', n) IS NULL FROM VALUES (1), (2) AS t(n)",
    # Aggregate result under a consumer TRY through a CTE
    "WITH t AS (SELECT SUM(INTERVAL 1 MONTH) AS i FROM range(2)) SELECT try_add(i, INTERVAL 1 MONTH) FROM t",
]

error_queries = [
    ("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION", "22015", "SELECT INTERVAL '2147483647' MONTH + INTERVAL '1' MONTH"),
    ("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION", "22015", "SELECT INTERVAL '-2147483648' MONTH - INTERVAL '1' MONTH"),
    ("INTERVAL_DIVIDED_BY_ZERO", "22012", "SELECT INTERVAL '2' SECOND / 0"),
    ("ARITHMETIC_OVERFLOW", "22003", "SELECT ABS(INTERVAL '-2147483648' MONTH)"),
    ("CAST_OVERFLOW", "22003", "SELECT CAST(2147483647 AS INTERVAL YEAR)"),
    ("CAST_OVERFLOW", "22003", "SELECT CAST(178956971L AS INTERVAL YEAR)"),
    ("CAST_OVERFLOW", "22003", "SELECT CAST(2147483648L AS INTERVAL YEAR)"),
    ("CAST_OVERFLOW", "22003", "SELECT CAST(INTERVAL '23:59:59' HOUR TO SECOND AS SMALLINT)"),
    ("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", "22003", "SELECT CAST(INTERVAL '10.123' SECOND AS DECIMAL(1, 0))"),
    ("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION", "22015", "SELECT SUM(col) FROM VALUES (INTERVAL '2147483647' MONTH), (INTERVAL '1' MONTH) AS t(col)"),
    ("INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION", "22015", "SELECT AVG(col) FROM VALUES (INTERVAL '2147483647' MONTH), (INTERVAL '1' MONTH) AS t(col)"),
    ("INTERVAL_DIVIDED_BY_ZERO", "22012", "SELECT TRY_SUM(col / 0) FROM VALUES (INTERVAL '1' MONTH) AS t(col)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT try_add(INTERVAL 2 YEAR, INTERVAL 2 SECOND)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(1.5D AS INTERVAL YEAR)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT left('abc', INTERVAL 1 MONTH)"),
    # sqlExpr follows Spark's rewritten expression (operand order and parentheses)
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT TRUE * INTERVAL 1 MONTH"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT INTERVAL 1 DAY * INTERVAL 1 YEAR"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT INTERVAL 1 MONTH / TRUE"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT INTERVAL 1 DAY + INTERVAL 1 YEAR"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT TRUE - INTERVAL 1 DAY"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT INTERVAL 1 DAY - DATE '2020-01-01'"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + 1"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT TRUE + INTERVAL 1 MONTH"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT pmod(INTERVAL 1 MONTH, 2)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT lpad('a', INTERVAL 3 DAY, 'x')"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substring('abc', INTERVAL 1 MONTH, 1)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT regexp_extract('ab', '(a)', INTERVAL 1 MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT locate('a', 'ab', INTERVAL 1 MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT split_part('a,b', ',', INTERVAL 1 MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT conv('10', INTERVAL 10 MONTH, 2)"),
    # `sqlExpr` renders literals, columns and user casts like Spark's `toPrettySQL`,
    # and arguments before implicit casts.
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + 1L"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + 1.5"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + 1.5D"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + 1.5F"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + CAST(1 AS SMALLINT)"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT i + 1L FROM (SELECT INTERVAL 1 MONTH AS i)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT 1L + INTERVAL 1 DAY"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT i * j FROM (SELECT INTERVAL 1 DAY AS i, INTERVAL 1 YEAR AS j)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT left('abc', i) FROM (SELECT INTERVAL 1 MONTH AS i)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT left(s, i) FROM (SELECT 'abc' AS s, INTERVAL 1 MONTH AS i)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT lpad(1, INTERVAL 3 DAY, 2)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT rpad(s, i, p) FROM (SELECT 1 AS s, INTERVAL 3 DAY AS i, 2 AS p)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substring(1, INTERVAL 1 MONTH, '1')"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substring(s, i, l) FROM (SELECT 12 AS s, INTERVAL 1 MONTH AS i, '1' AS l)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT TRY_CAST(1.5F AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(INTERVAL 1 YEAR AS DOUBLE)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(d AS INTERVAL YEAR) FROM (SELECT 1.5D AS d)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(TRUE AS INTERVAL YEAR)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(DATE '2020-01-01' AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(INTERVAL 1 YEAR AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(nullif(i, i) AS DOUBLE) FROM (SELECT INTERVAL 1 MONTH AS i)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT CAST(s AS STRUCT<a: INT, b: INT>) FROM (SELECT named_struct('a', 1) AS s)"),
    ("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION", "42K09", "SELECT TRY_CAST(s AS STRUCT<a: INT, b: INT>) FROM (SELECT named_struct('a', 1) AS s)"),
    ("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", "42K09", "SELECT INTERVAL 1 MONTH + 'abc'"),
    # Parameters are checked in order before implicit casts, and equal typed NULLs keep
    # their own rendering.
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT lpad(array(1), INTERVAL 1 MONTH, 'x')"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT lpad(CAST(NULL AS INT), INTERVAL 1 DAY, TRY_CAST(NULL AS INT))"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substring(array(1), INTERVAL 1 MONTH, 2)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substring(123, '1', INTERVAL 1 MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substring('abc', 1.5, INTERVAL 1 MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT hex(array(1))"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT substr(123, '1', INTERVAL 1 MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT SUBSTR(array(1), 1)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT CAST(NULL AS INTERVAL MONTH) * TRY_CAST(NULL AS INTERVAL MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT CAST(NULL AS INTERVAL DAY) * TRY_CAST(NULL AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT CAST(NULL AS INTERVAL MONTH) / TRY_CAST(NULL AS INTERVAL MONTH)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT CAST(NULL AS INTERVAL MONTH) + TRY_CAST(NULL AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT CAST(NULL AS INTERVAL MONTH) - TRY_CAST(NULL AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", "SELECT CAST(NULL AS INT) + TRY_CAST(NULL AS INTERVAL DAY)"),
    ("DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE", "42K09", "SELECT pmod(CAST(NULL AS INTERVAL MONTH), TRY_CAST(NULL AS INTERVAL MONTH))"),
]

def spark_raw_rows(df):
    """Extract raw Catalyst InternalRow values directly from Spark JVM, preserving
    exact unaligned YM months (i32) and DT micros (i64)."""
    fields = df.schema.fields
    jrows = df._jdf.queryExecution().executedPlan().executeCollect()
    out = []
    for jr in jrows:
        row = []
        for idx, f in enumerate(fields):
            if jr.isNullAt(idx):
                row.append(None)
                continue
            dt = f.dataType.simpleString()
            if dt.startswith("interval year") or dt == "interval month":
                row.append({"ym_interval": int(jr.getInt(idx))})
            elif dt.startswith("interval "):
                row.append({"dt_interval": int(jr.getLong(idx))})
            else:
                row.append("__non_iv__")
        out.append(row)
    return out

def spark_error_info(spark_session, query):
    try:
        spark_session.sql(query)._jdf.queryExecution().executedPlan().executeCollect()
        raise AssertionError(f"Stock Spark 4.3.0 unexpectedly succeeded for: {query}")
    except Exception as exc:
        cond = exc.getCondition() if hasattr(exc, "getCondition") else None
        state = exc.getSqlState() if hasattr(exc, "getSqlState") else None
        params = dict(exc.getMessageParameters()) if hasattr(exc, "getMessageParameters") else {}
        return {"condition": cond, "sql_state": state, "parameters": params, "exception": type(exc).__name__, "raw": str(exc)}

spark = (
    ClassicSparkSession.builder.master("local[1]")
    .appName("goose-interval-arith-oracle")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("OFF")

session = ConnectSparkSession.builder.remote(sys.argv[1]).getOrCreate()

try:
    for ansi_str in ("true", "false"):
        spark.conf.set("spark.sql.ansi.enabled", ansi_str)
        session.conf.set("spark.sql.ansi.enabled", ansi_str)
        for q in value_queries:
            # Ground-truth schema + raw Catalyst months/micros + projected values from stock Spark 4.3.0
            o_df = spark.sql(q)
            exp_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in o_df.schema.fields]
            exp_raw = spark_raw_rows(o_df)
            c_names = [f"c{i}" for i in range(len(exp_fields))]
            proj = [
                f"CAST(c{i} AS STRING) AS c{i}" if typ.startswith("interval ") else f"c{i}"
                for i, (_, typ, _) in enumerate(exp_fields)
            ]
            o_rows = [
                [runner.encode(v) for v in r]
                for r in o_df.toDF(*c_names).selectExpr(*proj).collect()
            ]
            # Goose Connect raw Arrow + schema + projected values
            try:
                g_df = session.sql(q)
                g_tbl, g_schema = g_df._to_table()
            except Exception as e:
                raise RuntimeError(f"[ansi={ansi_str}] failed on query: {q}\n{e}") from e
            got_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in g_schema.fields]
            assert got_fields == exp_fields, f"[ansi={ansi_str}] schema mismatch for {q}\n  got={got_fields}\n  exp={exp_fields}"
            # Compare raw Catalyst YM months / DT micros directly against Goose Arrow!
            got_raw = runner.extract_arrow_table(g_tbl, g_schema)
            assert len(got_raw) == len(exp_raw), f"[ansi={ansi_str}] row count mismatch for {q}"
            for r_idx, (gr, er) in enumerate(zip(got_raw, exp_raw)):
                for c_idx, (gv, ev) in enumerate(zip(gr, er)):
                    if ev != "__non_iv__":
                        assert gv == ev, f"[ansi={ansi_str}] raw interval mismatch at ({r_idx},{c_idx}) for {q}\n  got={gv}\n  exp={ev}"
            g_str_tbl, g_str_schema = g_df.toDF(*c_names).selectExpr(*proj)._to_table()
            got_rows = runner.extract_arrow_table(g_str_tbl, g_str_schema)
            assert got_rows == o_rows, f"[ansi={ansi_str}] values mismatch for {q}\n  got={got_rows}\n  exp={o_rows}"

        for exp_cond, exp_state, eq in error_queries:
            # Ground-truth error from stock Spark 4.3.0
            s_err = spark_error_info(spark, eq)
            assert s_err["condition"] == exp_cond, f"[ansi={ansi_str}] stock Spark condition mismatch for {eq}: {s_err}"
            assert s_err["sql_state"] == exp_state, f"[ansi={ansi_str}] stock Spark state mismatch for {eq}: {s_err}"
            # Goose error
            try:
                session.sql(eq)._to_table()
                raise AssertionError(f"[ansi={ansi_str}] expected error {exp_cond} for {eq}")
            except Exception as exc:
                g_err = runner.error(exc)
                g_params = dict(exc.getMessageParameters()) if hasattr(exc, "getMessageParameters") else {}
                assert g_err["condition"] == s_err["condition"], f"[ansi={ansi_str}] {eq}: got {g_err}, spark={s_err}"
                assert g_err["sql_state"] == s_err["sql_state"], f"[ansi={ansi_str}] {eq}: got {g_err}, spark={s_err}"
                assert g_err["exception"] == s_err["exception"], f"[ansi={ansi_str}] {eq} exception kind: got {g_err}, spark={s_err}"
                # Every message parameter, not only the condition, must match Spark.
                assert g_params == s_err["parameters"], (
                    f"[ansi={ansi_str}] {eq} parameters mismatch:\n"
                    f"  goose={g_params}\n  spark={s_err['parameters']}"
                )

        # Side-by-side plain ArithmeticException message parity (Guava DoubleMath float_name)
        q_guava = "SELECT INTERVAL 1 MONTH * 1e20"
        s_msg = None
        try:
            spark.sql(q_guava)._jdf.queryExecution().executedPlan().executeCollect()
            raise AssertionError("Stock Spark unexpectedly succeeded on 1e20 multiply")
        except Exception as exc:
            s_msg = str(exc)
        assert "rounded value is out of range for input 1.0E20 and rounding mode HALF_UP" in s_msg, s_msg
        try:
            session.sql(q_guava)._to_table()
            raise AssertionError("Goose unexpectedly succeeded on 1e20 multiply")
        except Exception as exc:
            g_msg = str(exc)
            assert "rounded value is out of range for input 1.0E20 and rounding mode HALF_UP" in g_msg, g_msg
finally:
    session.stop()
    spark.stop()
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
        "PySpark interval arithmetic E2E failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
