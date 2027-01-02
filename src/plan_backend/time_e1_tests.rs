//! Track E Batch E1 (`TIME(0..9)` Core Literals, Casts & Functions) verification suite:
//! - SQL literal parsing (`TIME '...'` 0..9 digits, precision inference, AM/PM, whitespace/tab,
//!   `INVALID_TYPED_LITERAL`, `INVALID_TIME_LITERAL_PRECISION`), `time(expr)` cast syntax,
//!   `spark.sql.timeType.enabled=false` (`UNSUPPORTED_TIME_TYPE`), and disallowed cast diagnostics.
//! - Fallible `raise_error` preservation (no dropping fallible `T::Null` args) and strict UDF
//!   payload validation in `restore()`.
//! - Non-constant multi-file Parquet scan across BOTH Embedded AND real 2-worker
//!   `DistributedCluster` (asserting `routing_mode == DistributedCluster` and 2 distinct active
//!   workers with `input_rows > 0`) covering all Batch E1 casts & functions, `TIME(0/3/6/9)`,
//!   NULLs, ANSI on/off, and runtime errors.
//! - Live PySpark 4.3.0 Connect E2E parity against `goose-connect` (values, nanosecond precision,
//!   exact schemas & nullability, ANSI on/off, and structured error classes).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Decimal128Type, DurationMicrosecondType, Int8Type, Int16Type, Int32Type, Int64Type,
    Time64NanosecondType, TimestampMicrosecondType,
};
use arrow_array::{
    Array, ArrayRef, Date32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_function::FunctionId;
use goose_types::DataType as GooseType;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::{
    CastStrTimePayload, CastTimeDecimalPayload, CastTimeIntPayload, CastTimeTsPayload,
    CastTsTimePayload, KERNEL_VERSION, MakeTimePayload, MakeTimestampDateTimePayload,
    SPARK_NAMESPACE, TimePartField, TimePartPayload, ToTimePayload, spark_udf_registry,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-time-e1-{prefix}-{}-{}",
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
        for worker_name in ["time_e1_w1", "time_e1_w2"] {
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

fn compile_sql(sql: &str, conf: &Snapshot) -> Result<CompiledPlan, tonic::Status> {
    let parsed = crate::from_sql::parse_query(sql)?;
    let requests = sources::collect(&parsed, &conf.settings);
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
    let read = crate::analyze::analyze(parsed, conf, &evidence)?;
    compile_embedded(read, &cancelled)
}

fn run_embedded(db: &Arc<Database>, compiled: &CompiledPlan) -> Result<Vec<RecordBatch>, crate::errors::SparkError> {
    let session = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&session, &compiled.envelope)?;
    Ok(raw
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).expect("spark_batch"))
        .collect())
}

fn embedded_db() -> Arc<Database> {
    Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("embedded db")
}

fn conf_map(ansi: bool, time_enabled: bool) -> Snapshot {
    let mut m = HashMap::new();
    m.insert("spark.sql.ansi.enabled".into(), if ansi { "true" } else { "false" }.into());
    m.insert(
        "spark.sql.timeType.enabled".into(),
        if time_enabled { "true" } else { "false" }.into(),
    );
    m.insert("spark.sql.session.timeZone".into(), "UTC".into());
    Snapshot { settings: m, now: 1_700_000_000_000_000 }
}

fn flatten_rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for batch in batches {
        for r in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for c in 0..batch.num_columns() {
                let col = batch.column(c);
                if col.is_null(r) {
                    row.push("NULL".into());
                } else {
                    row.push(format!("{:?}", col.slice(r, 1)));
                }
            }
            rows.push(row);
        }
    }
    rows
}

fn locate_row(batches: &[RecordBatch], global_row: usize) -> (&RecordBatch, usize) {
    let mut rem = global_row;
    for b in batches {
        if rem < b.num_rows() {
            return (b, rem);
        }
        rem -= b.num_rows();
    }
    panic!("row {global_row} out of bounds");
}

fn write_time_parquet(
    path: &Path,
    ids: &[i32],
    t_strs: &[Option<&str>],
    units: &[Option<&str>],
    fmts: &[Option<&str>],
    hours: &[Option<i32>],
    mins: &[Option<i32>],
    secs_f: &[Option<f64>],
    millis: &[Option<i64>],
    micros: &[Option<i64>],
    dates: &[Option<i32>],
    ts_strs: &[Option<&str>],
) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int32, false),
        ArrowField::new("t_str", ArrowType::Utf8, true),
        ArrowField::new("unit", ArrowType::Utf8, true),
        ArrowField::new("fmt", ArrowType::Utf8, true),
        ArrowField::new("h", ArrowType::Int32, true),
        ArrowField::new("m", ArrowType::Int32, true),
        ArrowField::new("sec_f", ArrowType::Float64, true),
        ArrowField::new("ms", ArrowType::Int64, true),
        ArrowField::new("us", ArrowType::Int64, true),
        ArrowField::new("d", ArrowType::Date32, true),
        ArrowField::new("ts_str", ArrowType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(t_strs.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(units.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(fmts.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(hours.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(mins.to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(secs_f.to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(millis.to_vec())) as ArrayRef,
            Arc::new(Int64Array::from(micros.to_vec())) as ArrayRef,
            Arc::new(Date32Array::from(dates.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(ts_strs.to_vec())) as ArrayRef,
        ],
    )
    .expect("build batch");
    let file = File::create(path).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close parquet");
}

#[test]
fn time_e1_literals_config_guard_restore_validation_and_fallible_nulls() {
    let conf_on = conf_map(true, true);
    let conf_off = conf_map(true, false);
    let db = embedded_db();

    // 1. Literal precision inference & invalid literals
    for (sql, expected_prec) in [
        ("SELECT TIME '00:00:00'", 6),
        ("SELECT TIME '23:59:59.999999'", 6),
        ("SELECT TIME '12:34:56.1234567'", 7),
        ("SELECT TIME '12:34:56.12345678'", 8),
        ("SELECT TIME '12:34:56.123456789'", 9),
    ] {
        let plan = compile_sql(sql, &conf_on).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(plan.output_fields[0].ty, crate::ir::DataType::Time(expected_prec), "{sql}");
    }

    let err = crate::from_sql::parse_query("SELECT TIME '12:34:56.1234567890'").unwrap_err();
    assert!(
        err.message().contains("INVALID_TIME_LITERAL_PRECISION"),
        "expected INVALID_TIME_LITERAL_PRECISION, got {err}"
    );
    for bad in [
        "SELECT TIME '24:00:00'",
        "SELECT TIME '00:60:00'",
        "SELECT TIME '00:00:60'",
        "SELECT TIME '00:00:00 AM'",
        "SELECT TIME '13:00:00 PM'",
    ] {
        let e = crate::from_sql::parse_query(bad).unwrap_err();
        assert!(
            e.message().contains("INVALID_TYPED_LITERAL"),
            "{bad}: got {e}"
        );
    }

    // 2. spark.sql.timeType.enabled=false rejects TIME literals, casts, and functions
    for sql in [
        "SELECT TIME '12:34:56'",
        "SELECT time('12:34:56')",
        "SELECT CAST('12:34:56' AS TIME(3))",
        "SELECT make_time(1, 2, 3)",
        "SELECT time_trunc('HOUR', CAST(NULL AS STRING))",
        "SELECT time_diff('HOUR', NULL, NULL)",
        "SELECT time_from_seconds(10)",
        "SELECT time_from_millis(10)",
        "SELECT time_from_micros(10)",
        "SELECT time_to_seconds(NULL)",
        "SELECT time_to_millis(NULL)",
        "SELECT time_to_micros(NULL)",
        "SELECT to_time('12:34:56')",
        "SELECT try_to_time('12:34:56')",
        "SELECT hour(TIME '12:34:56')",
        "SELECT minute(TIME '12:34:56')",
        "SELECT second(TIME '12:34:56')",
        "SELECT EXTRACT(HOUR FROM TIME '12:34:56')",
    ] {
        let err = compile_sql(sql, &conf_off).unwrap_err();
        assert!(
            err.message().contains("UNSUPPORTED_TIME_TYPE"),
            "expected UNSUPPORTED_TIME_TYPE for {sql}, got {err}"
        );
    }

    // 3. Disallowed casts raise DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION
    for sql in [
        "SELECT CAST(TIME '12:34:56' AS FLOAT)",
        "SELECT CAST(TIME '12:34:56' AS DOUBLE)",
        "SELECT CAST(TIME '12:34:56' AS BOOLEAN)",
        "SELECT CAST(TIME '12:34:56' AS DATE)",
        "SELECT CAST(123 AS TIME)",
    ] {
        let err = compile_sql(sql, &conf_on).unwrap_err();
        assert!(
            err.message().contains("DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION"),
            "{sql}: got {err}"
        );
    }

    // 4. Spark TypeCoercionHelper.scala:644-663 raise_error semantics:
    //    - ImplicitCastInputTypes / binary ops preserve fallible bare NullType (must raise).
    //    - ExpectsInputTypes-only functions replace bare NullType with typed NULL, while
    //      explicitly typed CAST(raise_error('boom') AS T) preserves evaluation (must raise).
    //    - try_to_time wraps ToTime in TryEval, so fallible typed children must fail closed
    //      with U-try-eval rather than leaking USER_RAISED_EXCEPTION.
    for sql in [
        "SELECT make_time(raise_error('boom'), 1, 2)",
        "SELECT make_time(1, 2, raise_error('boom'))",
        "SELECT time_trunc('HOUR', raise_error('boom'))",
        "SELECT time_diff('HOUR', TIME '00:00:00', raise_error('boom'))",
        "SELECT TIME '12:34:56' - raise_error('boom')",
        "SELECT date_format(raise_error('boom'), 'HH:mm:ss')",
        "SELECT time_from_seconds(CAST(raise_error('boom') AS INT))",
        "SELECT time_from_millis(CAST(raise_error('boom') AS BIGINT))",
        "SELECT time_from_micros(CAST(raise_error('boom') AS BIGINT))",
        "SELECT time_to_seconds(CAST(raise_error('boom') AS TIME))",
        "SELECT time_to_millis(CAST(raise_error('boom') AS TIME))",
        "SELECT time_to_micros(CAST(raise_error('boom') AS TIME))",
        "SELECT to_time(CAST(raise_error('boom') AS STRING))",
        "SELECT to_time('12:34:56', CAST(raise_error('boom') AS STRING))",
        "SELECT make_timestamp(CAST(raise_error('boom') AS DATE), TIME '01:02:03')",
        "SELECT try_make_timestamp(CAST(raise_error('boom') AS DATE), TIME '01:02:03')",
    ] {
        let compiled = compile_sql(sql, &conf_on).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let err = run_embedded(&db, &compiled).unwrap_err();
        assert_eq!(
            err.condition.as_ref(),
            "USER_RAISED_EXCEPTION",
            "expected USER_RAISED_EXCEPTION in {sql}: {err}"
        );
    }

    for sql in [
        "SELECT time_from_seconds(raise_error('boom'))",
        "SELECT time_from_millis(raise_error('boom'))",
        "SELECT time_from_micros(raise_error('boom'))",
        "SELECT time_to_seconds(raise_error('boom'))",
        "SELECT time_to_millis(raise_error('boom'))",
        "SELECT time_to_micros(raise_error('boom'))",
        "SELECT to_time(raise_error('boom'))",
        "SELECT to_time('12:34:56', raise_error('boom'))",
        "SELECT try_to_time(raise_error('boom'))",
        "SELECT try_to_time('12:34:56', raise_error('boom'))",
        "SELECT make_timestamp(DATE '2025-01-01', raise_error('boom'))",
        "SELECT make_timestamp(raise_error('boom'), TIME '01:02:03')",
    ] {
        let compiled = compile_sql(sql, &conf_on).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let batches = run_embedded(&db, &compiled).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(batches[0].column(0).is_null(0), "ExpectsInputTypes bare NullType must yield NULL: {sql}");
    }

    for sql in [
        "SELECT try_to_time(CAST(raise_error('boom') AS STRING))",
        "SELECT try_to_time('12:00:00', CAST(raise_error('boom') AS STRING))",
        "SELECT try_to_time(CAST(CAST(try_make_timestamp(date_from_unix_date(110000000), TIME '00:00:00') AS TIME) AS STRING))",
        "SELECT try_subtract(CAST(try_make_timestamp(date_from_unix_date(110000000), TIME '00:00:00') AS TIME), TIME '00:00:00')",
        "SELECT try_to_time(CAST(CAST(try_make_timestamp(date_from_unix_date(110000000)) AS TIME) AS STRING))",
        "SELECT try_subtract(CAST(try_make_timestamp(date_from_unix_date(110000000)) AS TIME), TIME '00:00:00')",
    ] {
        let err = compile_sql(sql, &conf_on).unwrap_err();
        assert!(
            err.message().contains("[U-try-eval]"),
            "try with fallible child must fail closed with U-try-eval: {sql} -> {err}"
        );
    }

    // Dynamic try_to_time is logically fallible (can refuse U-datetime-pattern), so a dead CASE
    // branch must NOT eagerly evaluate or hoist it.
    {
        let sql = "SELECT CASE WHEN false THEN try_to_time(col, fmt) ELSE TIME '01:00:00' END FROM VALUES ('12:30:00', 'yyyy-MM-dd') AS t(col, fmt)";
        let compiled = compile_sql(sql, &conf_on).expect("compile lazy dynamic try_to_time");
        let out = run_embedded(&db, &compiled).expect("dead branch must short-circuit");
        assert_eq!(out[0].column(0).as_primitive::<Time64NanosecondType>().value(0), 3_600_000_000_000);
    }

    // 4b. Internal TIME functions must NOT be exposed through public function lookup.
    for internal in ["$subtract_times", "$time_extract"] {
        assert!(
            crate::scalar::lookup(internal).is_err(),
            "internal function {internal} must not be publicly resolvable"
        );
    }

    // 4c. Deterministic O(P + N) DateTimeFormatter matcher: no exponential backtracking on
    //     parallel optional groups or long digit strings, valid JDK 17 fields (v/vvvv/g) fail
    //     closed with U-datetime-pattern (never swallowed into NULL by try_to_time), and
    //     dynamic unsupported/oversized patterns fail closed with U-datetime-pattern.
    let repeated_opt = format!("{}x", "[]".repeat(40));
    let compiled_opt =
        crate::spark_kernels::compile_dt_pattern(&repeated_opt, true).expect("compile parallel []");
    assert_eq!(
        crate::spark_kernels::parse_time_with_pattern("y", &compiled_opt),
        None,
        "parallel empty optional groups must terminate immediately in O(N)"
    );
    let many_hmm = format!("{}x", "[Hmm]".repeat(600));
    let compiled_hmm =
        crate::spark_kernels::compile_dt_pattern(&many_hmm, true).expect("compile 600 [Hmm]");
    let long_digits = "1".repeat(50_000);
    let t0 = std::time::Instant::now();
    assert_eq!(
        crate::spark_kernels::parse_time_with_pattern(&long_digits, &compiled_hmm),
        None
    );
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(1),
        "600 [Hmm] over 50k digits took {:?} (must be linear O(P + N))",
        t0.elapsed()
    );
    // Static & dynamic valid-but-unsupported JDK 17 fields ('v', 'vvvv', 'g') -> U-datetime-pattern.
    for sql in [
        "SELECT try_to_time('12', 'HH[v]')",
        "SELECT try_to_time('12', 'HH[vvvv]')",
        "SELECT try_to_time('12', 'g')",
        "SELECT to_time('12', 'HH[v]')",
    ] {
        let err = compile_sql(sql, &conf_on).unwrap_err();
        assert!(
            err.message().contains("[U-datetime-pattern]"),
            "valid JDK 17 unsupported field must fail closed with U-datetime-pattern: {sql} -> {err}"
        );
    }
    let deep_opt = format!("{}HH{}", "[".repeat(33), "]".repeat(33));
    for (sql, expected_tag) in [
        (
            "SELECT try_to_time(col, fmt) FROM VALUES ('12:30:00', 'yyyy-MM-dd') AS t(col, fmt)".to_string(),
            "U-datetime-pattern",
        ),
        (
            "SELECT try_to_time(col, fmt) FROM VALUES ('12', 'HH[v]') AS t(col, fmt)".to_string(),
            "U-datetime-pattern",
        ),
        (
            "SELECT try_to_time(col, fmt) FROM VALUES ('12', 'g') AS t(col, fmt)".to_string(),
            "U-datetime-pattern",
        ),
        (
            format!("SELECT try_to_time(col, fmt) FROM VALUES ('12', '{deep_opt}') AS t(col, fmt)"),
            "U-datetime-pattern",
        ),
        (
            "SELECT to_time(col, fmt) FROM VALUES ('12:30:00', 'yyyy-MM-dd') AS t(col, fmt)".to_string(),
            "U-datetime-pattern",
        ),
    ] {
        let compiled = compile_sql(&sql, &conf_on).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let err = run_embedded(&db, &compiled).unwrap_err();
        assert_eq!(
            err.condition.as_ref(),
            expected_tag,
            "dynamic pattern limit/unsupported must surface {expected_tag}: {sql} -> {err}"
        );
    }

    // 4d. Long invalid patterns (4060 'H's in to_time, 200 'H's in date_format) stay within
    //     GooseDB's 4096-byte UserErrorDetail budget and preserve INVALID_DATETIME_PATTERN / 22007.
    {
        let h4060 = "H".repeat(4060);
        let c4060 = compile_sql(&format!("SELECT to_time('12:00:00', '{h4060}')"), &conf_on)
            .expect("compile 4060 H pattern");
        let e4060 = run_embedded(&db, &c4060).unwrap_err();
        assert_eq!(e4060.condition.as_ref(), "INVALID_DATETIME_PATTERN.WITH_SUGGESTION");
        assert_eq!(e4060.sql_state.as_deref(), Some("22007"));

        let h200 = "H".repeat(200);
        let c200 = compile_sql(&format!("SELECT date_format(TIME '12:00:00', '{h200}')"), &conf_on)
            .expect("compile 200 H date_format");
        let e200 = run_embedded(&db, &c200).unwrap_err();
        assert_eq!(e200.condition.as_ref(), "INVALID_DATETIME_PATTERN.WITH_SUGGESTION");
        assert_eq!(e200.sql_state.as_deref(), Some("22007"));
        assert!(
            e200.params.iter().any(|(k, v)| k == "pattern" && v == &format!("'{h200}'")),
            "200-char date_format pattern must not be truncated to 64 chars: {:?}",
            e200.params
        );

        // 700 control characters expand 6x in JSON; TimeFormatPayload must shrink cleanly <= 4096 bytes.
        let ctrl_pat = format!("HHH{}", "\u{0001}".repeat(700));
        let c_ctrl = compile_sql(&format!("SELECT date_format(TIME '12:00:00', '{ctrl_pat}')"), &conf_on)
            .expect("compile control-char date_format");
        let e_ctrl = run_embedded(&db, &c_ctrl).unwrap_err();
        assert_eq!(e_ctrl.condition.as_ref(), "INVALID_DATETIME_PATTERN.WITH_SUGGESTION");
        assert_eq!(e_ctrl.sql_state.as_deref(), Some("22007"));
    }

    // 4e. Non-UTC IANA accuracy bounds:
    //     - America/Los_Angeles far-past LMT (-106751992 + 23:59:59) matches Spark exact LMT (-9223371994023000000 us).
    //     - Asia/Tokyo at chrono::NaiveDate::MIN (-96465292 + 00:00:00) matches Spark exact LMT (-8334601262339000000 us) without panic!
    //     - America/Los_Angeles past chrono-tz transition horizon (2100-07-01, epoch day 100000000, and
    //       TIMESTAMP -> TIMESTAMP_NTZ -> time_diff chain) fails closed with U-literal-zone.
    //     - Horizon is symmetric: 2098-12-31 23:00:00 LA (UTC 2099-01-01 07:00:00) round-trips cleanly!
    {
        let mut conf_la = conf_map(true, true);
        conf_la.settings.insert("spark.sql.session.timeZone".into(), "America/Los_Angeles".into());
        for sql in [
            "SELECT make_timestamp(date_from_unix_date(-106751992), TIME '23:59:59')",
            "SELECT try_make_timestamp(date_from_unix_date(-106751992), TIME '23:59:59')",
        ] {
            let c = compile_sql(sql, &conf_la).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let out = run_embedded(&db, &c).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                out[0].column(0).as_primitive::<TimestampMicrosecondType>().value(0),
                -9_223_371_994_023_000_000_i64,
                "LA far-past LMT mismatch for {sql}"
            );
        }
        let mut conf_tokyo = conf_map(true, true);
        conf_tokyo.settings.insert("spark.sql.session.timeZone".into(), "Asia/Tokyo".into());
        for sql in [
            "SELECT make_timestamp(date_from_unix_date(-96465292), TIME '00:00:00')",
            "SELECT try_make_timestamp(date_from_unix_date(-96465292), TIME '00:00:00')",
        ] {
            let c = compile_sql(sql, &conf_tokyo).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let out = run_embedded(&db, &c).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                out[0].column(0).as_primitive::<TimestampMicrosecondType>().value(0),
                -8_334_601_262_339_000_000_i64,
                "Asia/Tokyo NaiveDate::MIN LMT mismatch for {sql}"
            );
        }
        let c_sym = compile_sql(
            "SELECT CAST(make_timestamp(DATE '2098-12-31', TIME '23:00:00') AS TIME(6))",
            &conf_la,
        )
        .expect("compile LA horizon symmetry");
        let out_sym = run_embedded(&db, &c_sym).expect("LA 2098-12-31 23:00:00 must round-trip");
        assert_eq!(
            out_sym[0].column(0).as_primitive::<Time64NanosecondType>().value(0),
            23 * 3_600_000_000_000
        );
        for sql in [
            "SELECT make_timestamp(DATE '2100-07-01', TIME '00:00:00')",
            "SELECT make_timestamp(date_from_unix_date(100000000), TIME '00:00:00')",
            "SELECT time_diff('HOUR', TIME '00:00:00', CAST(CAST(4118108400L AS TIMESTAMP) AS TIMESTAMP_NTZ))",
        ] {
            let c = compile_sql(sql, &conf_la).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let err = run_embedded(&db, &c).unwrap_err();
            assert_eq!(
                err.condition.as_ref(),
                "U-literal-zone",
                "LA post-horizon date must fail closed with U-literal-zone: {sql} -> {err}"
            );
        }
        // A post-horizon local-time literal is refused where it is parsed, during planning.
        let sql = "SELECT CAST(TIMESTAMP '2100-07-01 00:00:00' AS TIME(6))";
        let err = compile_sql(sql, &conf_la).err().unwrap_or_else(|| panic!("{sql} must be refused"));
        assert!(err.to_string().contains("U-literal-zone"), "{sql}: {err}");
    }

    // 4d. Structured error parameters: CAST_OVERFLOW preserves precision > 6, strips <= 6;
    //     TIME - TIMESTAMP populates inputSql & sqlExpr; TIME format errors use 22007.
    {
        let c9 = compile_sql("SELECT CAST(TIME '23:59:59.123400000' AS TINYINT)", &conf_on).unwrap();
        let e9 = run_embedded(&db, &c9).unwrap_err();
        assert_eq!(e9.condition.as_ref(), "CAST_OVERFLOW");
        assert_eq!(e9.sql_state.as_deref(), Some("22003"));
        assert!(
            e9.params.iter().any(|(k, v)| k == "value" && v == "TIME '23:59:59.123400000'"),
            "expected precision-preserving TIME(9) value in params, got {:?}",
            e9.params
        );

        let c6 = compile_sql("SELECT CAST(TIME '23:59:59.100000' AS TINYINT)", &conf_on).unwrap();
        let e6 = run_embedded(&db, &c6).unwrap_err();
        assert!(
            e6.params.iter().any(|(k, v)| k == "value" && v == "TIME '23:59:59.1'"),
            "expected stripped TIME(6) value in params, got {:?}",
            e6.params
        );

        let sub_err = compile_sql("SELECT TIME '12:30:41.123' - TIMESTAMP '2025-07-11 10:00:01'", &conf_on)
            .unwrap_err();
        assert!(sub_err.message().contains("TIME '12:30:41.123'"), "got {sub_err}");
        assert!(sub_err.message().contains("TIMESTAMP '2025-07-11 10:00:01'"), "got {sub_err}");

        let sub_ntz_err =
            compile_sql("SELECT TIME '12:30:41.123' - TIMESTAMP_NTZ '2025-07-11 10:00:01'", &conf_on)
                .unwrap_err();
        assert!(sub_ntz_err.message().contains("TIMESTAMP_NTZ '2025-07-11 10:00:01'"), "got {sub_ntz_err}");

        let conf_leg = conf_map(false, true);
        let leg_str_err = compile_sql("SELECT TIME '12:00:00' - '11:00:00'", &conf_leg).unwrap_err();
        assert!(
            leg_str_err.message().contains("(TIME '12:00:00' - 11:00:00)"),
            "expected formatted Legacy TIME - STRING sqlExpr, got {leg_str_err}"
        );

        for fmt_sql in [
            "SELECT to_time('12:30:00', 'HHH')",
            "SELECT date_format(TIME '12:30:00', 'YYYY')",
            "SELECT date_format(TIME '12:30:00', 'HHH')",
        ] {
            let cf = compile_sql(fmt_sql, &conf_on).unwrap_or_else(|e| panic!("{fmt_sql}: {e}"));
            let ef = run_embedded(&db, &cf).unwrap_err();
            assert_eq!(ef.condition.as_ref(), "INVALID_DATETIME_PATTERN.WITH_SUGGESTION", "{fmt_sql}: {ef}");
            assert_eq!(ef.sql_state.as_deref(), Some("22007"), "{fmt_sql}: {ef}");
        }

        // Exact i128 boundary timestamps for make_timestamp(date, time) & try_make_timestamp(date, time)
        for (sql, expected_us) in [
            (
                "SELECT make_timestamp(date_from_unix_date(-106751992), TIME '23:59:59')",
                -9_223_372_022_401_000_000_i64,
            ),
            (
                "SELECT try_make_timestamp(date_from_unix_date(-106751992), TIME '23:59:59')",
                -9_223_372_022_401_000_000_i64,
            ),
            (
                "SELECT make_timestamp(date_from_unix_date(106751991), TIME '04:00:54.775807')",
                i64::MAX,
            ),
            (
                "SELECT try_make_timestamp(date_from_unix_date(106751991), TIME '04:00:54.775807')",
                i64::MAX,
            ),
        ] {
            let cb = compile_sql(sql, &conf_on).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let out = run_embedded(&db, &cb).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                out[0].column(0).as_primitive::<TimestampMicrosecondType>().value(0),
                expected_us,
                "{sql}"
            );
        }
    }

    // 4d. `make_timestamp(date)` / `try_make_timestamp(date)` and 2-arg forms with a TIME literal
    //     continue to work when `spark.sql.timeType.enabled=false` (both ANSI and Legacy) because
    //     `MakeTimestampFromDateTime` returns TIMESTAMP and does not extend `TimeExpression`,
    //     whereas `make_time(...)` and `CAST(... AS TIME)` still reject with UNSUPPORTED_TIME_TYPE.
    for ansi in [true, false] {
        let conf_disabled = conf_map(ansi, false);
        for (sql, expected_us) in [
            ("SELECT make_timestamp(DATE '1999-10-20')", 940_377_600_000_000_i64),
            ("SELECT try_make_timestamp(DATE '1999-10-20')", 940_377_600_000_000_i64),
            ("SELECT make_timestamp(DATE '1999-10-20', TIME '01:02:03')", 940_381_323_000_000_i64),
            ("SELECT try_make_timestamp(DATE '1999-10-20', TIME '01:02:03')", 940_381_323_000_000_i64),
        ] {
            let cb = compile_sql(sql, &conf_disabled).unwrap_or_else(|e| panic!("ansi={ansi} {sql}: {e}"));
            let out = run_embedded(&db, &cb).unwrap_or_else(|e| panic!("ansi={ansi} {sql}: {e}"));
            assert_eq!(
                out[0].column(0).as_primitive::<TimestampMicrosecondType>().value(0),
                expected_us,
                "ansi={ansi} {sql}"
            );
        }
        for rejected in [
            "SELECT make_timestamp(DATE '1999-10-20', make_time(1, 2, 3))",
            "SELECT make_timestamp(DATE '1999-10-20', CAST('01:02:03' AS TIME))",
        ] {
            let err = compile_sql(rejected, &conf_disabled).unwrap_err();
            assert!(err.message().contains("UNSUPPORTED_TIME_TYPE"), "ansi={ansi} {rejected}: got {err}");
        }
    }

    // 4e. Direct `TRY_CAST(DATE -> TIMESTAMP[_NTZ])` and `TRY_CAST(TIMESTAMP <-> TIMESTAMP_NTZ)`:
    //     return NULL on arithmetic overflow while preserving non-nullability for UTC LTZ <-> NTZ
    //     and statically in-range DATE literals, and failing closed with U-literal-zone past the
    //     supported IANA transition horizon.
    {
        for (sql, expected_nullable) in [
            ("SELECT TRY_CAST(DATE '2000-01-01' AS TIMESTAMP)", false),
            ("SELECT TRY_CAST(DATE '2000-01-01' AS TIMESTAMP_NTZ)", false),
            ("SELECT TRY_CAST(TIMESTAMP '2000-01-01 00:00:00' AS TIMESTAMP_NTZ)", false),
            ("SELECT TRY_CAST(TIMESTAMP_NTZ '2000-01-01 00:00:00' AS TIMESTAMP)", false),
            ("SELECT CAST(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP) AS TIME(6))", false),
            ("SELECT TRY_CAST(ts AS TIMESTAMP_NTZ) FROM VALUES (TIMESTAMP '2000-01-01 00:00:00') AS v(ts)", false),
        ] {
            let cb = compile_sql(sql, &conf_on).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(cb.schema.field(0).is_nullable(), expected_nullable, "{sql}");
            let out = run_embedded(&db, &cb).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(!out[0].column(0).is_null(0), "{sql}");
        }

        // Safe DATE literal under fixed-offset/UTC TRY_CAST must stay infallible so outer
        // try_subtract / try_to_time do not reject with U-try-eval.
        for ansi in [true, false] {
            let conf_a = conf_map(ansi, true);
            let cb_sub = compile_sql(
                "SELECT try_subtract(CAST(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP) AS TIME(6)), TIME '01:02:03')",
                &conf_a,
            )
            .unwrap_or_else(|e| panic!("ansi={ansi} try_subtract safe DATE: {e}"));
            let out_sub = run_embedded(&db, &cb_sub).unwrap();
            assert_eq!(
                out_sub[0].column(0).as_primitive::<DurationMicrosecondType>().value(0),
                -3_723_000_000
            );

            let cb_tt = compile_sql(
                "SELECT try_to_time(date_format(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP), 'HH:mm:ss'))",
                &conf_a,
            )
            .unwrap_or_else(|e| panic!("ansi={ansi} try_to_time safe DATE: {e}"));
            let out_tt = run_embedded(&db, &cb_tt).unwrap();
            assert_eq!(
                out_tt[0].column(0).as_primitive::<Time64NanosecondType>().value(0),
                0
            );
        }

        let cb_date = compile_sql(
            "SELECT CAST(TRY_CAST(date_from_unix_date(110000000) AS TIMESTAMP) AS TIME(6)), \
                    TRY_CAST(date_from_unix_date(110000000) AS TIMESTAMP_NTZ)",
            &conf_on,
        )
        .expect("compile try_cast date overflow");
        let out_date = run_embedded(&db, &cb_date).expect("run try_cast date overflow");
        assert!(out_date[0].column(0).is_null(0));
        assert!(out_date[0].column(1).is_null(0));

        let mut conf_plus1 = conf_map(true, true);
        conf_plus1.settings.insert("spark.sql.session.timeZone".into(), "+01:00".into());
        let cb_tz = compile_sql(
            "SELECT CAST(TRY_CAST(CAST(9223372036854L AS TIMESTAMP) AS TIMESTAMP_NTZ) AS TIME(6))",
            &conf_plus1,
        )
        .expect("compile +01:00 try_cast ts->ntz overflow");
        let out_tz = run_embedded(&db, &cb_tz).expect("run +01:00 try_cast ts->ntz overflow");
        assert!(out_tz[0].column(0).is_null(0));

        let mut conf_la = conf_map(true, true);
        conf_la.settings.insert("spark.sql.session.timeZone".into(), "America/Los_Angeles".into());
        for sql in [
            "SELECT TRY_CAST(DATE '2100-07-01' AS TIMESTAMP)",
            "SELECT TRY_CAST(CAST(4118108400L AS TIMESTAMP) AS TIMESTAMP_NTZ)",
        ] {
            let cb = compile_sql(sql, &conf_la).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let err = run_embedded(&db, &cb).unwrap_err();
            assert_eq!(err.condition.as_ref(), "U-literal-zone", "{sql}: {err}");
        }
    }

    // 5. Strict payload validation in restore() for TIME UDFs:
    //    Each check first verifies a VALID descriptor restores Ok with exact UdfFacts, then
    //    mutates ONLY the single target field and asserts the specific error message!
    let reg = spark_udf_registry();
    let make_ext = |name: &str,
                    arg_types: Vec<GooseType>,
                    return_type: GooseType,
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
    let assert_valid_then_bad = |name: &str,
                                 arg_types: Vec<GooseType>,
                                 return_type: GooseType,
                                 fallibility: goose_ir::Fallibility,
                                 nullable: bool,
                                 good_payload: Vec<u8>,
                                 bad_payload: Vec<u8>,
                                 expected_substr: &str| {
        let good = make_ext(
            name,
            arg_types.clone(),
            return_type.clone(),
            fallibility,
            nullable,
            good_payload,
        );
        reg.restore(&good, "test")
            .unwrap_or_else(|e| panic!("{name} valid descriptor must restore Ok, got {e}"));
        let bad = make_ext(name, arg_types, return_type, fallibility, nullable, bad_payload);
        let err = match reg.restore(&bad, "test") {
            Ok(_) => panic!("{name} bad descriptor must fail restore"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains(expected_substr),
            "{name} restore error mismatch: expected substring {expected_substr:?}, got {err:?}"
        );
    };

    assert_valid_then_bad(
        "cast_str_to_time",
        vec![GooseType::Utf8],
        GooseType::Int64,
        goose_ir::Fallibility::Fallible,
        true,
        CastStrTimePayload { ansi: true, precision: 6 }.encode().unwrap(),
        CastStrTimePayload { ansi: true, precision: 10 }.encode().unwrap(),
        "precision",
    );
    assert_valid_then_bad(
        "cast_time_to_int",
        vec![GooseType::Int64],
        GooseType::Int8,
        goose_ir::Fallibility::Fallible,
        true,
        CastTimeIntPayload { ansi: true, src_precision: 6, target_bits: 8 }.encode().unwrap(),
        CastTimeIntPayload { ansi: true, src_precision: 6, target_bits: 128 }.encode().unwrap(),
        "target_bits",
    );
    assert_valid_then_bad(
        "cast_time_to_decimal",
        vec![GooseType::Int64],
        GooseType::Decimal(14, 2),
        goose_ir::Fallibility::Fallible,
        true,
        CastTimeDecimalPayload { ansi: true, precision: 14, scale: 2 }.encode().unwrap(),
        CastTimeDecimalPayload { ansi: true, precision: 39, scale: 2 }.encode().unwrap(),
        "invalid decimal(39, 2)",
    );
    assert_valid_then_bad(
        "cast_ts_to_time",
        vec![GooseType::TimestampMicros],
        GooseType::Int64,
        goose_ir::Fallibility::Infallible,
        false,
        CastTsTimePayload { tz: "UTC".into(), ntz: false, precision: 6 }.encode().unwrap(),
        CastTsTimePayload { tz: "NoSuch/Zone".into(), ntz: false, precision: 6 }.encode().unwrap(),
        "timezone",
    );
    assert_valid_then_bad(
        "cast_time_to_ts",
        vec![GooseType::Int64],
        GooseType::TimestampMicros,
        goose_ir::Fallibility::Infallible,
        false,
        CastTimeTsPayload { tz: "UTC".into(), ntz: true, current_date_days: 20_000 }.encode().unwrap(),
        CastTimeTsPayload { tz: "UTC".into(), ntz: true, current_date_days: i32::MAX }.encode().unwrap(),
        "current_date_days",
    );
    assert_valid_then_bad(
        "cast_time_to_ts",
        vec![GooseType::Int64],
        GooseType::TimestampMicros,
        goose_ir::Fallibility::Infallible,
        false,
        CastTimeTsPayload { tz: "UTC".into(), ntz: true, current_date_days: 20_000 }.encode().unwrap(),
        CastTimeTsPayload { tz: "NoSuch/Zone".into(), ntz: true, current_date_days: 20_000 }.encode().unwrap(),
        "timezone",
    );
    assert_valid_then_bad(
        "cast_time_to_ts",
        vec![GooseType::Int64],
        GooseType::TimestampMicros,
        goose_ir::Fallibility::Infallible,
        false,
        CastTimeTsPayload { tz: "+18:00".into(), ntz: false, current_date_days: 20_000 }.encode().unwrap(),
        CastTimeTsPayload { tz: "+18:00".into(), ntz: false, current_date_days: -106_751_991 }.encode().unwrap(),
        "unsafe for tz",
    );
    assert_valid_then_bad(
        "make_time",
        vec![GooseType::Int32, GooseType::Int32, GooseType::Decimal(16, 6)],
        GooseType::Int64,
        goose_ir::Fallibility::Fallible,
        true,
        MakeTimePayload { ansi: true }.encode().unwrap(),
        b"not-json".to_vec(),
        "MakeTimePayload",
    );
    assert_valid_then_bad(
        "to_time",
        vec![GooseType::Utf8],
        GooseType::Int64,
        goose_ir::Fallibility::Fallible,
        true,
        ToTimePayload { pattern: Some("HH:mm:ss".into()), is_try: false }.encode().unwrap(),
        ToTimePayload { pattern: Some("yyyy-MM-dd".into()), is_try: false }.encode().unwrap(),
        "unsupported to_time pattern",
    );
    assert_valid_then_bad(
        "date_format",
        vec![GooseType::TimestampMicros],
        GooseType::Utf8,
        goose_ir::Fallibility::Infallible,
        false,
        crate::spark_kernels::DateFormatPayload {
            pattern: "HH:mm:ss".into(),
            tz: "UTC".into(),
            ntz: false,
            err: None,
        }
        .encode()
        .unwrap(),
        crate::spark_kernels::DateFormatPayload {
            pattern: "g".into(),
            tz: "UTC".into(),
            ntz: false,
            err: None,
        }
        .encode()
        .unwrap(),
        "unsupported pattern specifiers",
    );
    assert_valid_then_bad(
        "time_part",
        vec![GooseType::Int64],
        GooseType::Decimal(8, 6),
        goose_ir::Fallibility::Infallible,
        true,
        TimePartPayload { field: TimePartField::SecondWithFraction(6) }.encode().unwrap(),
        TimePartPayload { field: TimePartField::SecondWithFraction(10) }.encode().unwrap(),
        "precision",
    );
    assert_valid_then_bad(
        "make_timestamp_date_time",
        vec![GooseType::Date32, GooseType::Int64],
        GooseType::TimestampMicros,
        goose_ir::Fallibility::Fallible,
        false,
        MakeTimestampDateTimePayload { tz: "UTC".into() }.encode().unwrap(),
        MakeTimestampDateTimePayload { tz: "NoSuch/Zone".into() }.encode().unwrap(),
        "invalid session tz",
    );
    for (name, args, ret, fall, nullable) in [
        ("cast_time_to_str", vec![GooseType::Int64], GooseType::Utf8, goose_ir::Fallibility::Infallible, false),
        ("time_trunc", vec![GooseType::Utf8, GooseType::Int64], GooseType::Int64, goose_ir::Fallibility::Fallible, true),
        ("time_diff", vec![GooseType::Utf8, GooseType::Int64, GooseType::Int64], GooseType::Int64, goose_ir::Fallibility::Fallible, true),
        ("time_to_seconds", vec![GooseType::Int64], GooseType::Decimal(14, 6), goose_ir::Fallibility::Infallible, true),
        ("subtract_times", vec![GooseType::Int64, GooseType::Int64], GooseType::Int64, goose_ir::Fallibility::Infallible, true),
    ] {
        assert_valid_then_bad(name, args, ret, fall, nullable, Vec::new(), b"garbage".to_vec(), "empty payload");
    }
}

#[tokio::test]
async fn time_e1_two_worker_distributed_parquet_scan_all_casts_and_functions() {
    let dir = TempDir::new("dist");
    let f1 = dir.path().join("part1.parquet");
    let f2 = dir.path().join("part2.parquet");

    // 2 Parquet files -> forces 2-worker parallel scan on DistributedCluster!
    write_time_parquet(
        &f1,
        &[1, 2, 3],
        &[Some("00:01:52.123456789"), Some("23:59:59.999999999"), None],
        &[Some("HOUR"), Some("MILLISECOND"), Some("MICROSECOND")],
        &[Some("HH:mm:ss"), Some("hh:mm:ss a"), None],
        &[Some(1), Some(23), None],
        &[Some(18), Some(59), Some(0)],
        &[Some(19.87), Some(58.5), Some(0.0)],
        &[Some(0), Some(52_200_500), None],
        &[Some(43_200), Some(86_399_999_999), None],
        &[Some(18_819), Some(0), None], // 2021-07-11, 1970-01-01, NULL
        &[Some("2020-05-17 12:34:56.789012"), Some("1969-12-31 23:59:59.123456"), None],
    );
    write_time_parquet(
        &f2,
        &[4, 5, 6],
        &[Some("12:34:56.5"), Some("01:02:03 PM"), Some("00:00:00")],
        &[Some("MINUTE"), Some("SECOND"), Some("HOUR")],
        &[Some("HH-mm-ss"), Some("HH:mm"), Some("HH")],
        &[Some(12), Some(0), Some(6)],
        &[Some(34), Some(0), Some(30)],
        &[Some(56.125), Some(0.0), Some(45.678)],
        &[Some(86_399_999), Some(1_000), Some(43_200)],
        &[Some(52_200_500_000), Some(0), Some(1_000_000)],
        &[Some(18_819), Some(18_819), Some(0)],
        &[Some("2020-05-17 12:34:56"), Some("1970-01-01 00:00:00"), Some("1970-01-01 12:34:56.123456")],
    );

    let pattern = dir.path().display().to_string();
    let db = embedded_db();
    let cluster = DistributedCluster::start().await;
    let conf_ansi = conf_map(true, true);
    let conf_legacy = conf_map(false, true);

    // Query 1: Full cast matrix + TIME(0/3/6/9) + time_trunc + time_diff + make_time + from/to + extract + subtract_times
    let q_main = format!(
        "SELECT id,
                CAST(t_str AS TIME(0)) AS t0,
                CAST(t_str AS TIME(3)) AS t3,
                CAST(t_str AS TIME(6)) AS t6,
                CAST(t_str AS TIME(9)) AS t9,
                CAST(CAST(t_str AS TIME(9)) AS STRING) AS t9_str,
                TRY_CAST(CAST(t_str AS TIME(6)) AS TINYINT) AS t_i8,
                TRY_CAST(CAST(t_str AS TIME(6)) AS SMALLINT) AS t_i16,
                CAST(CAST(t_str AS TIME(6)) AS INT) AS t_i32,
                CAST(CAST(t_str AS TIME(6)) AS BIGINT) AS t_i64,
                CAST(CAST(t_str AS TIME(9)) AS DECIMAL(14, 8)) AS t_dec,
                CAST(CAST(ts_str AS TIMESTAMP_NTZ) AS TIME(3)) AS ts_t3,
                time_trunc(unit, CAST(t_str AS TIME(9))) AS trunc9,
                time_diff(unit, TIME '12:00:00', CAST(t_str AS TIME(9))) AS diff_v,
                make_time(h, m, sec_f) AS mk_t,
                time_from_seconds(sec_f) AS tf_s,
                time_from_millis(ms) AS tf_ms,
                time_from_micros(us) AS tf_us,
                time_to_seconds(CAST(t_str AS TIME(9))) AS tt_s,
                time_to_millis(CAST(t_str AS TIME(9))) AS tt_ms,
                time_to_micros(CAST(t_str AS TIME(9))) AS tt_us,
                hour(CAST(t_str AS TIME(6))) AS hr,
                minute(CAST(t_str AS TIME(6))) AS mn,
                second(CAST(t_str AS TIME(6))) AS sc,
                EXTRACT(SECOND FROM CAST(t_str AS TIME(3))) AS ex_sc,
                to_char(CAST(t_str AS TIME(6)), 'HH:mm:ss.SSSSSS') AS fmt_s,
                CAST(t_str AS TIME(9)) - TIME '12:00:00' AS sub_dt,
                make_timestamp(d, make_time(h, m, sec_f)) AS mk_ts
         FROM parquet.`{pattern}`
         ORDER BY id"
    );
    let compiled = compile_sql(&q_main, &conf_ansi).expect("compile q_main");
    let emb_batches = run_embedded(&db, &compiled).expect("embedded q_main");
    let dist_batches = cluster.execute_and_assert_two_workers(&compiled, "q_main").await;

    assert_eq!(
        flatten_rows(&emb_batches),
        flatten_rows(&dist_batches),
        "Embedded and Distributed batches must be bit-for-bit identical"
    );
    assert_eq!(emb_batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 6);

    // Spot-check key values across rows (id=1..6):
    let (b0, r0) = locate_row(&emb_batches, 0);
    assert_eq!(b0.column(1).as_primitive::<Time64NanosecondType>().value(r0), 112_000_000_000);
    assert_eq!(b0.column(2).as_primitive::<Time64NanosecondType>().value(r0), 112_123_000_000);
    assert_eq!(b0.column(3).as_primitive::<Time64NanosecondType>().value(r0), 112_123_456_000);
    assert_eq!(b0.column(4).as_primitive::<Time64NanosecondType>().value(r0), 112_123_456_789);
    assert_eq!(b0.column(5).as_string::<i32>().value(r0), "00:01:52.123456789");
    assert_eq!(b0.column(6).as_primitive::<Int8Type>().value(r0), 112);
    assert_eq!(b0.column(7).as_primitive::<Int16Type>().value(r0), 112);
    assert_eq!(b0.column(8).as_primitive::<Int32Type>().value(r0), 112);
    assert_eq!(b0.column(9).as_primitive::<Int64Type>().value(r0), 112);
    assert_eq!(
        b0.column(27).as_primitive::<TimestampMicrosecondType>().value(r0),
        18_819_i64 * 86_400_000_000 + 4_699_870_000
    );

    let (b1, r1) = locate_row(&emb_batches, 1);
    assert!(b1.column(6).is_null(r1), "TRY_CAST 86399 -> TINYINT must be NULL");
    assert!(b1.column(7).is_null(r1), "TRY_CAST 86399 -> SMALLINT must be NULL");
    assert_eq!(b1.column(8).as_primitive::<Int32Type>().value(r1), 86_399);
    assert_eq!(b1.column(10).as_primitive::<Decimal128Type>().value(r1), 8_640_000_000_000); // 86400.00000000
    assert_eq!(b1.column(12).as_primitive::<Time64NanosecondType>().value(r1), 86_399_999_000_000);
    assert_eq!(b1.column(13).as_primitive::<Int64Type>().value(r1), 43_199_999);
    assert_eq!(b1.column(18).as_primitive::<Decimal128Type>().value(r1), 86_400_000_000); // 86400.000000
    assert_eq!(b1.column(19).as_primitive::<Int64Type>().value(r1), 86_399_999);
    assert_eq!(b1.column(20).as_primitive::<Int64Type>().value(r1), 86_399_999_999);

    let (b2, r2) = locate_row(&emb_batches, 2);
    assert!(b2.column(4).is_null(r2));
    assert!(b2.column(12).is_null(r2));
    assert!(b2.column(13).is_null(r2));
    assert!(b2.column(26).is_null(r2));

    let (b4, r4) = locate_row(&emb_batches, 4);
    assert_eq!(b4.column(4).as_primitive::<Time64NanosecondType>().value(r4), 46_923_000_000_000);
    assert_eq!(b4.column(13).as_primitive::<Int64Type>().value(r4), 3_723);
    assert_eq!(b4.column(26).as_primitive::<DurationMicrosecondType>().value(r4), 3_723_000_000);

    // Query 2: Dynamic pattern `to_time` / `try_to_time` + Legacy non-ANSI overflow -> NULL on 2 workers
    let q_legacy = format!(
        "SELECT id,
                CAST(CAST(t_str AS TIME(6)) AS TINYINT) AS leg_i8,
                CAST(CAST(t_str AS TIME(6)) AS DECIMAL(3, 0)) AS leg_dec,
                try_to_time(t_str, fmt) AS dyn_try_time,
                to_time(t_str) AS def_to_time
         FROM parquet.`{pattern}`
         ORDER BY id"
    );
    let c_leg = compile_sql(&q_legacy, &conf_legacy).expect("compile q_legacy");
    let emb_leg = run_embedded(&db, &c_leg).expect("emb leg");
    let dist_leg = cluster.execute_and_assert_two_workers(&c_leg, "q_legacy").await;
    assert_eq!(flatten_rows(&emb_leg), flatten_rows(&dist_leg));
    let (lb0, lr0) = locate_row(&emb_leg, 0);
    assert_eq!(lb0.column(1).as_primitive::<Int8Type>().value(lr0), 112);
    let (lb1, lr1) = locate_row(&emb_leg, 1);
    assert!(lb1.column(1).is_null(lr1), "Legacy TIME->TINYINT overflow must be NULL");
    assert!(lb1.column(2).is_null(lr1), "Legacy TIME->DECIMAL(3,0) overflow must be NULL");
    let (lb4, lr4) = locate_row(&emb_leg, 4);
    assert!(lb4.column(3).is_null(lr4));
    let (lb5, lr5) = locate_row(&emb_leg, 5);
    assert_eq!(lb5.column(4).as_primitive::<Time64NanosecondType>().value(lr5), 0);

    // Query 3: Runtime errors on non-constant Parquet columns match condition, SQLSTATE, and
    // message parameters across BOTH Embedded & Distributed (including row errors on part1 & part2)!
    for (sql, expected_cond, expected_state) in [
        (
            format!("SELECT CAST(CAST(t_str AS TIME(6)) AS TINYINT) FROM parquet.`{pattern}`"),
            "CAST_OVERFLOW",
            Some("22003"),
        ),
        (
            format!("SELECT CAST(CAST(t_str AS TIME(6)) AS DECIMAL(3, 0)) FROM parquet.`{pattern}`"),
            "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
            Some("22003"),
        ),
        (
            format!("SELECT time_trunc(fmt, CAST(t_str AS TIME(6))) FROM parquet.`{pattern}` WHERE id = 1"),
            "INVALID_PARAMETER_VALUE.TIME_UNIT",
            Some("22023"),
        ),
        (
            format!("SELECT to_time(t_str, fmt) FROM parquet.`{pattern}` WHERE id = 4"),
            "CANNOT_PARSE_TIME",
            Some("22010"),
        ),
        (
            format!("SELECT time_from_millis(us) FROM parquet.`{pattern}` WHERE id = 2"),
            "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION",
            Some("22023"),
        ),
    ] {
        let c_err = compile_sql(&sql, &conf_ansi).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let emb_err = run_embedded(&db, &c_err).unwrap_err();
        let dist_err = cluster.client.execute_plan_job_mode(&c_err.envelope).await.unwrap_err();
        assert_eq!(emb_err.condition.as_ref(), expected_cond, "embedded {sql}: {emb_err}");
        assert_eq!(dist_err.condition.as_ref(), expected_cond, "distributed {sql}: {dist_err}");
        assert_eq!(emb_err.sql_state.as_deref(), expected_state, "embedded state {sql}: {emb_err}");
        assert_eq!(dist_err.sql_state.as_deref(), expected_state, "distributed state {sql}: {dist_err}");
    }

    cluster.stop().await;
}

#[tokio::test]
async fn time_e1_live_pyspark_4_3_0_parity_e2e() {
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
    .config("spark.sql.timeType.enabled", "true")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
remote = ConnectSpark.builder.remote(sys.argv[1]).create()

queries = [
    ("true", "UTC", "SELECT TIME '00:00:00', TIME '12:34:56.123456789', TIME '01:02:03 PM'"),
    ("true", "UTC", "SELECT time('12:34:56.789'), CAST('23:59:59.999999999' AS TIME(3)), CAST('23:59:59.999999999' AS TIME(9))"),
    ("true", "UTC", "SELECT CAST(TIME '00:01:52' AS TINYINT), CAST(TIME '00:01:52' AS SMALLINT), CAST(TIME '23:59:59' AS INT), CAST(TIME '23:59:59' AS BIGINT)"),
    ("true", "UTC", "SELECT CAST(TIME '23:59:59.999999999' AS DECIMAL(14, 8)), CAST(TIME '23:59:59.999999999' AS STRING)"),
    ("true", "UTC", "SELECT TRY_CAST(TIME '23:59:59' AS TINYINT), TRY_CAST('bad' AS TIME(6)), TRY_CAST(TIME '23:59:59' AS DECIMAL(3, 0))"),
    ("true", "UTC", "SELECT TRY_CAST(TIME '01:02:03' AS TIME(9)), TRY_CAST(TIME '01:02:03' AS TIME(6)), TRY_CAST(TIME '01:02:03' AS TIME(3)), TRY_CAST(TIME '01:02:03' AS STRING)"),
    ("false", "UTC", "SELECT CAST(TIME '23:59:59' AS TINYINT), CAST('bad' AS TIME(6)), CAST(TIME '23:59:59' AS DECIMAL(3, 0))"),
    ("true", "UTC", "SELECT make_time(1, 18, 19.87), make_time(6, 30, 45.5d), make_time(NULL, 1, 2)"),
    ("true", "UTC", "SELECT make_time(1.9D, 2.9D, 3D), make_time(1, 2, 1.0000025D), make_time(1, 2, CAST('NaN' AS DOUBLE)), make_time(1, 2, CAST('Infinity' AS DOUBLE))"),
    ("false", "UTC", "SELECT make_time(1, 2, 1.0000025D), make_time(1, 2, 10000000000D), make_time(1, 2, CAST('NaN' AS DOUBLE))"),
    ("true", "UTC", "SELECT time_trunc('HOUR', TIME '12:34:56.123456789'), time_trunc('MILLISECOND', TIME '12:34:56.123456789')"),
    ("true", "UTC", "SELECT time_diff('HOUR', TIME '01:02:03', TIME '12:34:56'), time_diff('MICROSECOND', TIME '12:34:56', TIME '01:02:03')"),
    ("true", "UTC", "SELECT time_from_seconds(52200.5), time_from_millis(52200500), time_from_micros(52200500000)"),
    ("true", "UTC", "SELECT time_to_seconds(TIME '23:59:59.999999999'), time_to_millis(TIME '23:59:59.999999999'), time_to_micros(TIME '23:59:59.999999999')"),
    ("true", "UTC", "SELECT to_time('01:02:03'), to_time('01:02:03 PM', 'hh:mm:ss a'), try_to_time('bad'), try_to_time('12:34:56', 'bad_fmt')"),
    ("true", "UTC", "SELECT to_time('001:23', 'H:mm'), to_time('12345', 'Hmmss'), to_time('123456', 'Hmmss'), try_to_time('123', 'Hm'), try_to_time('1234', 'HH[mm]ss')"),
    ("true", "UTC", "SELECT try_to_time('45', '[HH]mm'), to_time('13-01', 'HH-hh'), to_time('12-00', 'HH-KK'), to_time('00-12', 'HH-hh'), to_time('24-12', 'kk-hh'), to_time('12-12', 'hh-kk')"),
    ("true", "UTC", "SELECT try_to_time('10:30', 'HH[:HH][:mm]'), try_to_time('1234', 'HH[HH]mm'), try_to_time('1223', 'HH[HH]mm'), try_to_time('12', 'S[S]m'), try_to_time('AMPM', 'a[a]')"),
    ("true", "UTC", "SELECT to_time('13-02-03', 'HH-hh-ss'), to_time('13-AM-03', 'HH-a-ss'), to_time('13-02.1', 'HH-hh.S'), to_time('13-02:30.1', 'HH-hh:mm.S')"),
    ("true", "UTC", "SELECT to_time('13-12-03', 'HH-KK-ss'), try_to_time('13-99-03', 'HH-KK-ss'), try_to_time('13-99.1', 'HH-KK.S'), try_to_time('13--1-03', 'HH-K-ss'), try_to_time('13-12', 'HH-KK'), try_to_time('13-12-03 PM', 'HH-KK-ss a')"),
    ("true", "UTC", "SELECT try_to_time('-1', '[H]-m'), try_to_time('-1', '[m]-H'), try_to_time('-1', '[s]-H'), try_to_time('-1', '[HH]-m'), try_to_time('-0', '[H]-m'), try_to_time('-00', '[H]-m'), try_to_time('+1', '[H]+m'), try_to_time('-012', '[Hmm]-012')"),
    ("true", "UTC", "SELECT try_to_time('00000000000000000012345', 'Hmm[ss]'), try_to_time('000000000000000000123456', 'Hmm[ss]')"),
    ("true", "UTC", "SELECT TRY_CAST(DATE '2000-01-01' AS TIMESTAMP), TRY_CAST(TIMESTAMP '2000-01-01 00:00:00' AS TIMESTAMP_NTZ), CAST(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP) AS TIME(6))"),
    ("true", "UTC", "SELECT try_subtract(CAST(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP) AS TIME(6)), TIME '01:02:03'), try_to_time(date_format(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP), 'HH:mm:ss'))"),
    ("false", "UTC", "SELECT try_subtract(CAST(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP) AS TIME(6)), TIME '01:02:03'), try_to_time(date_format(TRY_CAST(DATE '2000-01-01' AS TIMESTAMP), 'HH:mm:ss'))"),
    ("true", "UTC", "SELECT TRY_CAST(ts AS TIMESTAMP_NTZ) FROM VALUES (TIMESTAMP '2000-01-01 00:00:00') AS v(ts)"),
    ("true", "UTC", "SELECT CAST(TRY_CAST(d AS TIMESTAMP) AS TIME(6)) FROM VALUES (date_from_unix_date(110000000)), (CAST(NULL AS DATE)) AS v(d)"),
    ("true", "+01:00", "SELECT CAST(TRY_CAST(ts AS TIMESTAMP_NTZ) AS TIME(6)) FROM VALUES (CAST(9223372036854L AS TIMESTAMP)), (CAST(NULL AS TIMESTAMP)) AS v(ts)"),
    ("true", "UTC", "SELECT to_time('1234', 'HmmS'), to_time('123', 'sS'), to_time('123', 'HS'), try_to_time('12345', 'HmmSS')"),
    ("true", "UTC", "SELECT time_trunc('m\u0131nute', TIME '12:34:56'), time_trunc('\u017fecond', TIME '12:34:56.789'), time_diff('m\u0131nute', TIME '12:00:00', TIME '12:34:56'), time_diff('\u017fecond', TIME '12:00:00', TIME '12:00:56')"),
    ("true", "UTC", "SELECT time_trunc('HOUR', TIMESTAMP '2020-01-02 12:34:56'), time_trunc('HOUR', TIMESTAMP_NTZ '2020-01-02 12:34:56'), time_diff('HOUR', TIME '01:00:00', TIMESTAMP_NTZ '2020-01-02 12:00:00'), time_diff('HOUR', TIMESTAMP '2020-01-02 01:00:00', TIME '12:00:00')"),
    ("true", "+01:00", "SELECT CAST(CAST(9223372036854L AS TIMESTAMP) AS TIME(6))"),
    ("true", "UTC", "SELECT IF(false, to_time('01:02:03', 'bad_fmt'), TIME '01:00:00'), IF(false, date_format(TIME '01:02:03', 'bad_fmt'), 'ok')"),
    ("true", "UTC", "SELECT hour(TIME '23:58:57'), minute(TIME '23:58:57'), second(TIME '23:58:57'), EXTRACT(SECOND FROM CAST('12:34:56.789' AS TIME(3)))"),
    ("true", "UTC", "SELECT TIME '12:30:41.123' - TIME '10:00:01', '12:30:41.123' - TIME '10:00:01'"),
    ("true", "UTC", "SELECT CAST('12:00:00' AS TIME(0)) - '11:00:00.5', '12:00:00.5' - CAST('11:00:00' AS TIME(0)), TIME '00:00:00.123456000' - '00:00:00.000000999'"),
    ("true", "UTC", "SELECT try_subtract(CAST('12:00:00' AS TIME(0)), '11:00:00.5'), try_subtract('12:00:00.5', CAST('11:00:00' AS TIME(0)))"),
    ("true", "UTC", "SELECT CAST(TIMESTAMP '2020-05-17 12:34:56.789012' AS TIME(3)), CAST(TIMESTAMP_NTZ '1969-12-31 23:59:59.123456' AS TIME(6))"),
    ("true", "UTC", "SELECT CAST(CAST(TIME '12:34:56.789012' AS TIMESTAMP_NTZ) AS TIME(6)), CAST(CAST(TIME '12:34:56.789012' AS TIMESTAMP) AS TIME(6))"),
    ("true", "UTC", "SELECT make_timestamp(make_date(2021, 7, 11), make_time(6, 30, 45.678)), to_char(TIME '23:59:59.123456', 'HH:mm:ss.SSSSSS')"),
    ("true", "UTC", "SELECT CAST(make_timestamp(date_from_unix_date(-106751992), TIME '23:59:59') AS BIGINT), CAST(try_make_timestamp(date_from_unix_date(-106751992), TIME '23:59:59') AS BIGINT), CAST(make_timestamp(date_from_unix_date(106751991), TIME '04:00:54.775807') AS BIGINT)"),
    ("true", "America/Los_Angeles", "SELECT CAST(TIMESTAMP '2025-07-11 10:30:45.123456' AS TIME(6)), CAST(TIMESTAMP '2025-01-15 10:30:45.123456' AS TIME(3)), CAST(CAST(TIME '10:30:45.123456' AS TIMESTAMP) AS TIME(6)), make_timestamp(DATE '2025-03-09', TIME '02:30:00')"),
]

error_queries = [
    ("false", "UTC", "SELECT TIME '12:00:00' - '11:00:00'"),
    ("false", "UTC", "SELECT CAST('12:00:00' AS TIME(0)) - '11:00:00.5'"),
    ("false", "UTC", "SELECT try_subtract(CAST('12:00:00' AS TIME(0)), '11:00:00.5')"),
    ("true", "UTC", "SELECT CAST(TIME '12:00:00' AS BOOLEAN)"),
    ("true", "UTC", "SELECT TRY_CAST(TIME '12:00:00' AS BOOLEAN)"),
    ("true", "UTC", "SELECT TRY_CAST(TIME '12:00:00' AS FLOAT)"),
    ("true", "UTC", "SELECT CAST(true AS TIME(6))"),
    ("true", "UTC", "SELECT CAST(1Y AS TIME(6))"),
    ("true", "UTC", "SELECT TRY_CAST(1S AS TIME(6))"),
    ("true", "UTC", "SELECT CAST(1.5F AS TIME(6))"),
    ("true", "UTC", "SELECT CAST(1.0D AS TIME(6))"),
    ("true", "UTC", "SELECT time_trunc('HOUR', DATE '2020-01-01')"),
    ("true", "UTC", "SELECT time_diff('HOUR', TIME '01:00:00', DATE '2020-01-01')"),
    ("false", "UTC", "SELECT time_trunc('HOUR', DATE '2020-01-01')"),
    ("false", "UTC", "SELECT time_diff('HOUR', TIME '01:00:00', DATE '2020-01-01')"),
    ("true", "UTC", "SELECT make_time(1, 2, 10000000000D)"),
    ("true", "UTC", "SELECT make_time(CAST(1e10 AS DOUBLE), 2, 3)"),
    ("true", "UTC", "SELECT to_time('1234', 'HH[mm]ss')"),
    ("true", "UTC", "SELECT to_time('45', '[HH]mm')"),
    ("true", "UTC", "SELECT to_time('24', '[HH]mm')"),
    ("true", "UTC", "SELECT to_time('13-02', 'HH-hh')"),
    ("true", "UTC", "SELECT to_time('13-14-03', 'HH-kk-ss')"),
    ("true", "UTC", "SELECT to_time('12:30:00', 'HHH')"),
    ("false", "UTC", "SELECT time_trunc('HOUR', TIMESTAMP '2020-01-02 12:34:56')"),
    ("false", "UTC", "SELECT time_diff('HOUR', TIME '01:00:00', TIMESTAMP_NTZ '2020-01-02 12:00:00')"),
    ("true", "UTC", "SELECT date_format(TIME '12:30:00', 'YYYY')"),
    ("true", "UTC", "SELECT CAST(TIME '23:59:59.123400000' AS TINYINT)"),
    ("true", "UTC", "SELECT make_timestamp(date_from_unix_date(110000000), TIME '00:00:00')"),
    ("true", "UTC", "SELECT try_make_timestamp(date_from_unix_date(110000000), TIME '00:00:00')"),
    ("true", "UTC", "SELECT raise_error(TIME '01:02:03')"),
    ("false", "UTC", "SELECT raise_error(TIME '01:02:03')"),
]

try:
    for ansi, tz, q in queries:
        local.conf.set("spark.sql.ansi.enabled", ansi)
        local.conf.set("spark.sql.session.timeZone", tz)
        remote.conf.set("spark.sql.ansi.enabled", ansi)
        remote.conf.set("spark.sql.timeType.enabled", "true")
        remote.conf.set("spark.sql.session.timeZone", tz)

        ldf = local.sql(q)
        rdf = remote.sql(q)
        l_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in ldf.schema.fields]
        r_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in rdf.schema.fields]
        assert l_fields == r_fields, f"Schema mismatch on [{tz}] {q}:\n  local ={l_fields}\n  remote={r_fields}"

        # Compare via raw Arrow on Connect side & HiveResult formatting against Spark JVM HiveResult!
        table, exec_schema = rdf._to_table()
        assert exec_schema == rdf.schema
        r_rows = runner.extract_arrow_table(table, exec_schema)
        r_hive = [
            "\t".join(golden.hive(v, f.dataType.simpleString()) for v, f in zip(row, exec_schema.fields))
            for row in r_rows
        ]
        l_seq = local._jvm.org.apache.spark.sql.execution.HiveResult.hiveResultString(ldf._jdf.queryExecution().executedPlan())
        l_hive = [l_seq.apply(i) for i in range(l_seq.size())]
        assert l_hive == r_hive, f"Value mismatch on [{tz}] {q}:\n  local ={l_hive}\n  remote={r_hive}"

    for ansi in ("true", "false"):
        local.conf.set("spark.sql.ansi.enabled", ansi)
        local.conf.set("spark.sql.timeType.enabled", "false")
        local.conf.set("spark.sql.session.timeZone", "UTC")
        remote.conf.set("spark.sql.ansi.enabled", ansi)
        remote.conf.set("spark.sql.timeType.enabled", "false")
        remote.conf.set("spark.sql.session.timeZone", "UTC")
        for q in (
            "SELECT make_timestamp(DATE '1999-10-20')",
            "SELECT try_make_timestamp(DATE '1999-10-20')",
            "SELECT make_timestamp(DATE '1999-10-20', TIME '01:02:03')",
            "SELECT try_make_timestamp(DATE '1999-10-20', TIME '01:02:03')",
            "SELECT date_format(TIME '01:02:03', 'HH:mm:ss')",
        ):
            ldf = local.sql(q)
            rdf = remote.sql(q)
            l_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in ldf.schema.fields]
            r_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in rdf.schema.fields]
            assert l_fields == r_fields, f"Schema mismatch [timeType=false ansi={ansi}] {q}: {l_fields} vs {r_fields}"
            table, exec_schema = rdf._to_table()
            r_rows = runner.extract_arrow_table(table, exec_schema)
            r_hive = [
                "\t".join(golden.hive(v, f.dataType.simpleString()) for v, f in zip(row, exec_schema.fields))
                for row in r_rows
            ]
            l_seq = local._jvm.org.apache.spark.sql.execution.HiveResult.hiveResultString(ldf._jdf.queryExecution().executedPlan())
            l_hive = [l_seq.apply(i) for i in range(l_seq.size())]
            assert l_hive == r_hive, f"Value mismatch [timeType=false ansi={ansi}] {q}: {l_hive} vs {r_hive}"
    local.conf.set("spark.sql.timeType.enabled", "true")
    remote.conf.set("spark.sql.timeType.enabled", "true")

    for ansi, tz, q in error_queries:
        local.conf.set("spark.sql.ansi.enabled", ansi)
        local.conf.set("spark.sql.session.timeZone", tz)
        remote.conf.set("spark.sql.ansi.enabled", ansi)
        remote.conf.set("spark.sql.timeType.enabled", "true")
        remote.conf.set("spark.sql.session.timeZone", tz)

        l_err = None
        l_params = None
        try:
            local.sql(q).collect()
        except Exception as e:
            l_err = (getattr(e, "getCondition", lambda: None)(), getattr(e, "getSqlState", lambda: None)())
            l_params = getattr(e, "getMessageParameters", lambda: None)()
        r_err = None
        r_params = None
        try:
            remote.sql(q).collect()
        except Exception as e:
            r_err = (getattr(e, "getCondition", lambda: None)(), getattr(e, "getSqlState", lambda: None)())
            r_params = getattr(e, "getMessageParameters", lambda: None)()
        assert l_err is not None and r_err is not None, f"Expected both to error on {q}: local={l_err}, remote={r_err}"
        assert l_err == r_err, f"Error contract mismatch on [ansi={ansi}] {q}:\n  local ={l_err}\n  remote={r_err}"
        if q in (
            "SELECT TIME '12:00:00' - '11:00:00'",
            "SELECT CAST(TIME '12:00:00' AS BOOLEAN)",
            "SELECT TRY_CAST(TIME '12:00:00' AS BOOLEAN)",
            "SELECT TRY_CAST(TIME '12:00:00' AS FLOAT)",
            "SELECT CAST(true AS TIME(6))",
            "SELECT CAST(1Y AS TIME(6))",
            "SELECT TRY_CAST(1S AS TIME(6))",
            "SELECT CAST(1.5F AS TIME(6))",
            "SELECT CAST(1.0D AS TIME(6))",
            "SELECT CAST(TIME '23:59:59.123400000' AS TINYINT)",
        ):
            assert l_params == r_params, f"Error params mismatch on [ansi={ansi}] {q}:\n  local ={l_params}\n  remote={r_params}"
finally:
    remote.stop()
    local.stop()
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
        "PySpark E1 parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
