//! Wave 1 compatibility verification suite:
//! - Numeric literal suffixes (`Y`, `S`, `L`, `F`, `D`, `BD`) and binary literals (`X'...'`)
//! - Relaxed `facts::window_agg_safe` (non-sliding unbounded-preceding float/int SUM/AVG + bounded ROWS width)
//! - Wave 1 vectorized Spark scalar kernels across Embedded AND 2-worker `DistributedCluster`
//!   (bitwise, math, string/binary, datetime, conditional/misc, type-constructor casts).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::{Array, Date32Array, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::logical::{Read, Snapshot};
use crate::lower_plan::lower_read_to_plan;
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-wave1-{prefix}-{}-{}",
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
        for worker_name in ["w1_w1", "w1_w2"] {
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
        assert!(resp.status().is_success());
        resp.json::<Value>().await.expect("decode job record")
    }

    async fn execute_and_assert_two_workers(
        &self,
        envelope: &goose_plan::PlanEnvelope,
        label: &str,
    ) -> Vec<RecordBatch> {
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
            "[{label}] expected both workers to scan rows"
        );
        exec.batches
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
    .expect("open embedded Database")
}

fn analyze_sql(sql: &str, ansi: bool) -> Result<Read, tonic::Status> {
    let plan = crate::from_sql::parse_query(sql)?;
    let mut settings = HashMap::new();
    settings.insert(
        "spark.sql.ansi.enabled".into(),
        if ansi { "true" } else { "false" }.into(),
    );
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
    let conf = Snapshot {
        now: 1_700_000_000_000_000,
        settings,
    };
    crate::analyze::analyze(plan, &conf, &evidence)
}

fn eval_embedded_result(
    db: &Arc<Database>,
    sql: &str,
    ansi: bool,
) -> Result<(Read, Vec<RecordBatch>), tonic::Status> {
    let read = analyze_sql(sql, ansi)?;
    let envelope = lower_read_to_plan(&read).map_err(crate::errors::SparkError::into_status)?;
    let session = db.session(SessionOptions::new()).expect("session");
    let batches = execute_plan_embedded(&session, &envelope)
        .map_err(crate::errors::SparkError::into_status)?;
    Ok((read, batches))
}

fn eval_embedded(db: &Arc<Database>, sql: &str, ansi: bool) -> Vec<RecordBatch> {
    eval_embedded_result(db, sql, ansi)
        .unwrap_or_else(|e| panic!("eval failed for `{sql}` (ansi={ansi}): {e}"))
        .1
}

fn assert_spark_error(
    db: &Arc<Database>,
    sql: &str,
    ansi: bool,
    expected_class: &str,
    expected_sqlstate: &str,
) -> String {
    let err = match eval_embedded_result(db, sql, ansi) {
        Ok(_) => panic!("expected error {expected_class} for `{sql}` (ansi={ansi}), got Ok"),
        Err(e) => e,
    };
    let msg = err.message().to_owned();
    let wire_status = if err.details().is_empty() {
        std::error::Error::source(&err)
            .and_then(|s| s.downcast_ref::<crate::errors::SparkError>())
            .map(|se| se.clone().into_status())
            .unwrap_or(err)
    } else {
        err
    };
    let (class, state) = crate::errors::decode_error_class_and_state(wire_status);
    assert_eq!(class, expected_class, "wrong errorClass for `{sql}` (ansi={ansi}): {msg}");
    assert_eq!(state, expected_sqlstate, "wrong sqlState for `{sql}` (ansi={ansi}): {msg}");
    msg
}

fn batches_to_debug_rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for batch in batches {
        for r in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for c in 0..batch.num_columns() {
                let col = batch.column(c);
                let s = arrow_cast::display::array_value_to_string(col.as_ref(), r)
                    .unwrap_or_else(|_| "<err>".into());
                row.push(if col.is_null(r) { "NULL".into() } else { s });
            }
            rows.push(row);
        }
    }
    rows
}

fn write_parquet(path: &Path, ids: &[i64], tags: &[&str], vals: &[f64]) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int64, false),
        ArrowField::new("tag", ArrowType::Utf8, false),
        ArrowField::new("val", ArrowType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(tags.to_vec())),
            Arc::new(Float64Array::from(vals.to_vec())),
        ],
    )
    .unwrap();
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

#[test]
fn wave1_window_agg_safe_unbounded_preceding_and_sliding_guard() {
    let db = open_embedded_db();

    // Non-sliding unbounded-preceding float SUM/AVG with unique ORDER BY key is allowed
    // and accumulates strictly left-to-right identically to Spark 4.3.0.
    let rows = batches_to_debug_rows(&eval_embedded(
        &db,
        "SELECT id, SUM(v) OVER (ORDER BY id), AVG(v) OVER (ORDER BY id) \
         FROM VALUES (1, 1e16D), (2, 1.0D), (3, -1e16D) AS t(id, v) ORDER BY id",
        true,
    ));
    assert_eq!(
        rows,
        vec![
            vec!["1", "1e16", "1e16"],
            vec!["2", "1e16", "5000000000000000.0"],
            vec!["3", "0.0", "0.0"],
        ]
    );

    // Non-sliding integral AVG with values > 2^53 over unique ORDER BY matches Spark 4.3.0.
    let rows = batches_to_debug_rows(&eval_embedded(
        &db,
        "SELECT id, AVG(v) OVER (ORDER BY id) \
         FROM VALUES (1, 9007199254740993L), (2, 1L), (3, 1L) AS t(id, v) ORDER BY id",
        true,
    ));
    assert_eq!(
        rows,
        vec![
            vec!["1", "9007199254740992.0"],
            vec!["2", "4503599627370496.0"],
            vec!["3", "3002399751580330.5"],
        ]
    );

    // Sliding float SUM with > 2 rows MUST still be rejected fail-closed (`U-window-call`).
    let mut sliding_read = analyze_sql(
        "SELECT id, SUM(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) \
         FROM VALUES (1, 1e16D), (2, 1.0D), (3, -1e16D), (4, 1.0D) AS t(id, v)",
        true,
    )
    .expect("analyze sliding window");
    let err = crate::analyze::place::place_for_plan(&mut sliding_read)
        .expect_err("sliding float SUM must stay guarded");
    assert!(
        err.message().contains("U-window-call"),
        "sliding float SUM must stay guarded: {err}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wave1_kernels_embedded_and_two_worker_distributed_parity() {
    let dir = TempDir::new("dist");
    let p1 = dir.path().join("part1.parquet");
    let p2 = dir.path().join("part2.parquet");
    write_parquet(&p1, &[1, 2, 3], &["AbC-12", "xYz-34", "a_B-56"], &[2.5, -3.5, 5.35]);
    write_parquet(&p2, &[4, 5, 6], &["DeF-78", "mNo-90", "Z_q-11"], &[1.0, 9.9, -0.35]);

    let db = open_embedded_db();
    let cluster = DistributedCluster::start().await;

    let pat = format!("{}/*.parquet", dir.path().display());

    // Exercise ALL Wave 1 kernel families (bitwise, math, string/binary, datetime, conditional,
    // numeric suffixes, binary literals) over a 2-file Parquet scan across Embedded AND 2 workers!
    let sql = format!(
        "SELECT id, \
                bit_count(id) AS bc, \
                getbit(id, 0) AS bg, \
                shiftleft(id, 2) AS shl, \
                shiftright(id, 1) AS shr, \
                shiftrightunsigned(id, 1) AS shru, \
                bround(val, 0) AS br, \
                ceil(val) AS cl1, \
                ceil(CAST(id AS DECIMAL(10, 2)) + 0.35BD, 1) AS cl2, \
                floor(val) AS fl1, \
                floor(CAST(id AS DECIMAL(10, 2)) + 0.35BD, 1) AS fl2, \
                sec(val) AS sc, \
                csc(val) AS cs, \
                cot(val) AS ct, \
                bin(id) AS bn, \
                conv(id, 10, 16) AS cv, \
                width_bucket(val, -5.0D, 10.0D, 5L) AS wb, \
                mask(tag) AS mk, \
                hex(lpad(unhex('aabb'), 4)) AS hx, \
                (tag ILIKE '%b%') AS ilk, \
                split_part(tag, '-', 2) AS sp, \
                left(tag, 2) AS lf, \
                right(tag, 2) AS rg, \
                replace(tag, '-', ':') AS rp, \
                concat(tag, '_', CAST(id AS STRING)) AS cc, \
                char_length(tag) AS clen, \
                make_date(2024, 1, CAST(id AS INT)) AS md, \
                date_sub(DATE '2024-01-10', CAST(id AS INT)) AS ds, \
                next_day(DATE '2024-01-01', 'Mon') AS nd, \
                typeof(1Y) AS ty, \
                nullifzero(id - 1L) AS nz, \
                zeroifnull(CASE WHEN id = 1 THEN NULL ELSE id END) AS zn, \
                nvl2(CASE WHEN id = 1 THEN NULL ELSE id END, 10S, 20S) AS nv, \
                (X'00' < X'FF') AS bcmp \
         FROM parquet.`{pat}` \
         ORDER BY id"
    );

    let read = analyze_sql(&sql, true).expect("analyze wave1 query");
    let embedded_batches = eval_embedded(&db, &sql, true);
    let embedded_rows = batches_to_debug_rows(&embedded_batches);
    assert_eq!(embedded_rows.len(), 6);

    let envelope = lower_read_to_plan(&read).expect("lower_read_to_plan");
    let dist_batches = cluster
        .execute_and_assert_two_workers(&envelope, "wave1_all_kernels")
        .await;
    let dist_rows = batches_to_debug_rows(&dist_batches);

    assert_eq!(
        embedded_rows, dist_rows,
        "Embedded and 2-worker DistributedCluster results must match identically"
    );

    cluster.stop().await;
}

#[test]
fn wave1_review_p1_02_nulltype_raise_error_propagation() {
    let db = open_embedded_db();
    for sql in [
        "SELECT length(raise_error('boom'))",
        "SELECT octet_length(raise_error('boom'))",
        "SELECT bit_length(raise_error('boom'))",
        "SELECT concat('x', raise_error('boom'))",
        "SELECT unhex(raise_error('boom'))",
        "SELECT hex(raise_error('boom'))",
        "SELECT trim(raise_error('boom'))",
        "SELECT ltrim(raise_error('boom'))",
        "SELECT rtrim(raise_error('boom'))",
        "SELECT btrim(raise_error('boom'))",
        "SELECT split_part(raise_error('boom'), ',', 1)",
        "SELECT lpad(raise_error('boom'), 5, 'x')",
        "SELECT rpad(raise_error('boom'), 5, 'x')",
        "SELECT left(raise_error('boom'), 2)",
        "SELECT right(raise_error('boom'), 2)",
        "SELECT replace(raise_error('boom'), 'a', 'b')",
        "SELECT raise_error('boom') ILIKE 'a'",
        "SELECT bin(raise_error('boom'))",
        "SELECT conv(raise_error('boom'), 10, 2)",
        "SELECT bround(raise_error('boom'), 1)",
        "SELECT ceil(raise_error('boom'))",
        "SELECT floor(raise_error('boom'))",
        "SELECT ceil(raise_error('boom'), 1)",
        "SELECT make_date(raise_error('boom'), 1, 1)",
        "SELECT next_day(raise_error('boom'), 'MON')",
        "SELECT next_day(DATE '2024-01-01', raise_error('boom'))",
        "SELECT width_bucket(raise_error('boom'), 0, 10, 5)",
        "SELECT bit_get(raise_error('boom'), 0)",
        "SELECT shiftleft(raise_error('boom'), 1)",
        "SELECT bit_count(CAST(raise_error('boom') AS BIGINT))",
        "SELECT mask(CAST(raise_error('boom') AS STRING))",
    ] {
        let msg = assert_spark_error(&db, sql, true, "USER_RAISED_EXCEPTION", "P0001");
        assert!(msg.contains("boom"), "expected 'boom' in `{sql}`: {msg}");
    }

    // assert_true evaluates its condition first and propagates inner raise_error('inner').
    let msg = assert_spark_error(
        &db,
        "SELECT assert_true(raise_error('inner'), 'outer')",
        true,
        "USER_RAISED_EXCEPTION",
        "P0001",
    );
    assert!(msg.contains("inner") && !msg.contains("outer"), "expected 'inner': {msg}");

    // Spark 4.3.0 `BitwiseCount` and `Mask` extend `ExpectsInputTypes` (not `ImplicitCastInputTypes`),
    // so untyped NullType (including bare `raise_error`) coerces to NULL at analysis time.
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(&db, "SELECT bit_count(raise_error('boom')), mask(raise_error('boom'))", true)),
        vec![vec!["NULL", "NULL"]]
    );
}

#[test]
fn wave1_review_p1_03_bround_exact_decimal_half_even() {
    let db = open_embedded_db();
    let (read, batches) = eval_embedded_result(
        &db,
        "SELECT bround(1.015D, 2), bround(1e308D, 1), bround(1e300D, 10), \
                bround(-0.5D, 0), bround(-0.4D, 0), bround(-0.0D, 1), \
                bround(1.5e308D, -308), bround(1.015F, 2), bround(-0.5F, 0), \
                bround(CAST('NaN' AS DOUBLE), 1), bround(CAST('Infinity' AS DOUBLE), 1)",
        true,
    )
    .unwrap();
    // Spark RoundBase.nullable is always true.
    for col in &read.plan.output {
        assert!(col.nullable, "expected nullable=true for bround column {}", col.name);
    }
    let b = &batches[0];
    let f64_at = |c: usize| b.column(c).as_any().downcast_ref::<Float64Array>().unwrap().value(0);
    let f32_at = |c: usize| b.column(c).as_any().downcast_ref::<Float32Array>().unwrap().value(0);
    assert_eq!(f64_at(0), 1.02);
    assert_eq!(f64_at(1), 1e308);
    assert_eq!(f64_at(2), 1e300);
    assert_eq!(f64_at(3).to_bits(), 0.0f64.to_bits(), "bround(-0.5D, 0) must be +0.0");
    assert_eq!(f64_at(4).to_bits(), 0.0f64.to_bits(), "bround(-0.4D, 0) must be +0.0");
    assert_eq!(f64_at(5).to_bits(), 0.0f64.to_bits(), "bround(-0.0D, 1) must be +0.0");
    assert!(f64_at(6).is_infinite() && f64_at(6).is_sign_positive());
    assert_eq!(f32_at(7), 1.01f32, "bround(1.015F, 2) widens via f.toDouble -> 1.01f");
    assert_eq!(f32_at(8).to_bits(), 0.0f32.to_bits(), "bround(-0.5F, 0) must be +0.0f");
    assert!(f64_at(9).is_nan());
    assert!(f64_at(10).is_infinite() && f64_at(10).is_sign_positive());
}

#[test]
fn wave1_review_p1_04_decimal_neg_scale_overflow() {
    let db = open_embedded_db();
    for ansi in [true, false] {
        for sql in [
            "SELECT ceil(1BD, -38)",
            "SELECT floor(-1BD, -38)",
            "SELECT bround(99999999999999999999999999999999999999BD, -1)",
            "SELECT ceil(99999999999999999999999999999999999999BD, -1)",
        ] {
            assert_spark_error(
                &db,
                sql,
                ansi,
                "NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION",
                "22003",
            );
        }
    }
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT bround(1BD, -38), bround(CAST(9.99 AS DECIMAL(3,2)), 1)",
            true,
        )),
        vec![vec!["0", "10.0"]]
    );
}

#[test]
fn wave1_review_p1_05_ansi_ceil_floor_double_to_long() {
    let db = open_embedded_db();
    for sql in [
        "SELECT ceil(9223372036854775808D)",
        "SELECT floor(-9223372036854777856D)",
        "SELECT ceil(CAST('Infinity' AS DOUBLE))",
        "SELECT floor(CAST('-Infinity' AS DOUBLE))",
    ] {
        assert_spark_error(&db, sql, true, "ARITHMETIC_OVERFLOW", "22003");
    }
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT floor(-9223372036854775808D), floor(CAST('NaN' AS DOUBLE)), \
                    ceil(CAST('NaN' AS DOUBLE)), ceil(9223372036854774784D)",
            true,
        )),
        vec![vec!["-9223372036854775808", "0", "0", "9223372036854774784"]]
    );
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT ceil(9223372036854775808D), ceil(CAST('Infinity' AS DOUBLE)), \
                    floor(CAST('-Infinity' AS DOUBLE))",
            false,
        )),
        vec![vec![
            "9223372036854775807",
            "9223372036854775807",
            "-9223372036854775808",
        ]]
    );
}

#[test]
fn wave1_review_p1_06_bin_ansi_bigint_overflow() {
    let db = open_embedded_db();
    assert_spark_error(&db, "SELECT bin(1e30D)", true, "CAST_OVERFLOW", "22003");
    assert_spark_error(
        &db,
        "SELECT bin(18446744073709551616BD)",
        true,
        "CAST_OVERFLOW",
        "22003",
    );
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(&db, "SELECT bin(13), bin('13'), bin(-1L)", true)),
        vec![vec![
            "1101",
            "1101",
            "1111111111111111111111111111111111111111111111111111111111111111",
        ]]
    );
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT bin(25.5), bin(1e30D), bin(18446744073709551616BD)",
            false,
        )),
        vec![vec!["11001", &"1".repeat(63), "0"]]
    );
}

#[test]
fn wave1_review_p1_07_ilike_escape_and_lowercase() {
    let db = open_embedded_db();
    for sql in [
        "SELECT 'a' ILIKE '!a' ESCAPE '!'",
        "SELECT 'a' ILIKE '!A' ESCAPE '!'",
        "SELECT 'ab' ILIKE 'a\\\\b'",
    ] {
        assert_spark_error(&db, sql, true, "INVALID_FORMAT.ESC_IN_THE_MIDDLE", "42601");
    }
    assert_spark_error(
        &db,
        "SELECT '!' ILIKE '!' ESCAPE '!'",
        true,
        "INVALID_FORMAT.ESC_AT_THE_END",
        "42601",
    );
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT '%' ILIKE 'X%' ESCAPE 'X', '%' ILIKE 'x%' ESCAPE 'x', \
                    'ΟΣ' ILIKE 'ος', 'ΟΔΟΣ' ILIKE 'οδος'",
            true,
        )),
        vec![vec!["false", "true", "true", "true"]]
    );
    // Fallibility ensures filtered-out invalid patterns are never evaluated.
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT id, CASE WHEN id = 1 THEN s ILIKE p ESCAPE '!' ELSE false END \
             FROM VALUES (1, 'a', 'a'), (2, 'a', '!a') AS t(id, s, p) ORDER BY id",
            true,
        )),
        vec![vec!["1", "true"], vec!["2", "false"]]
    );
}

#[test]
fn wave1_review_p1_08_and_p1_09_left_binary_and_trim_arg_order() {
    let db = open_embedded_db();
    let (read, batches) = eval_embedded_result(
        &db,
        "SELECT typeof(left(X'4142', 1)), hex(left(X'C3A9', 1)), left(X'4142', 1), \
                left(X'4142', 0), left(X'4142', -1), left(X'4142', 10), \
                typeof(right(X'4142', 1)), hex(right(X'C3A9', 1))",
        true,
    )
    .unwrap();
    assert_eq!(read.plan.output[2].ty, crate::ir::DataType::Binary);
    assert_eq!(
        batches_to_debug_rows(&batches),
        vec![vec!["binary", "C3", "41", "", "", "4142", "string", "C3A9"]]
    );

    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT ltrim('x', 'xxab'), rtrim('x', 'abxx'), btrim('xxabxx', 'x'), \
                    TRIM(LEADING 'x' FROM 'xxab'), TRIM(TRAILING 'x' FROM 'abxx'), \
                    TRIM(BOTH 'x' FROM 'xxabxx')",
            true,
        )),
        vec![vec!["ab", "ab", "ab", "ab", "ab", "ab"]]
    );
}

#[test]
fn wave1_review_p2_edge_cases() {
    let db = open_embedded_db();

    // P2-04: width_bucket JVM Long wrap
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT width_bucket(1e308D, 0D, 1.5e308D, 2L), \
                    width_bucket(1e308D, 1.5e308D, 0D, 2L)",
            true,
        )),
        vec![vec!["-9223372036854775808", "1"]]
    );

    // P2-05: next_day Date32::MAX wrapping matches Spark Thursday-based formula
    let nd_batches = eval_embedded(
        &db,
        "SELECT next_day(date_sub(DATE '1970-01-01', -2147483647), 'MON')",
        true,
    );
    let nd_days = nd_batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Date32Array>()
        .unwrap()
        .value(0);
    assert_eq!(nd_days, -2_147_483_646);

    // P2-06: cot(pi/2) 0-ULP match with JVM `1.0 / Math.tan(1.5707963267948966)`
    let cot_batches = eval_embedded(&db, "SELECT cot(1.5707963267948966D)", true);
    let cot_val = cot_batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert_eq!(cot_val.to_bits(), 6.123233995736766e-17_f64.to_bits());

    // P2-07: mask Unicode General Categories Lu/Ll/Nd
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            "SELECT mask('A²Ⅳ'), mask('A²Ⅳǅ', 'U', 'l', 'd', 'o'), mask('𝐀𝐚𝟎٠')",
            true,
        )),
        vec![vec!["X²Ⅳ", "Uooo", "Xxnn"]]
    );

    // P2-08 + Opus P2-4: exact decimal F/D & bare-exponent range check
    for sql in [
        "SELECT 1.7976931348623158E308D",
        "SELECT 1.7976931348623158E308",
        "SELECT 3.4028234663852887E38F",
        "SELECT 3.4028235E38F",
    ] {
        assert_spark_error(&db, sql, true, "INVALID_NUMERIC_LITERAL_RANGE", "22003");
    }
    let ok_lit = eval_embedded(&db, "SELECT 1.7976931348623157E308D, 3.4028234663852886E38F", true);
    assert_eq!(
        ok_lit[0].column(0).as_any().downcast_ref::<Float64Array>().unwrap().value(0),
        f64::MAX
    );
    assert_eq!(
        ok_lit[0].column(1).as_any().downcast_ref::<Float32Array>().unwrap().value(0),
        f32::MAX
    );

    // P2-09: concat with 16, 17, 32 args (String & Binary + NULL in tail chunk)
    let c16 = (0..16).map(|_| "'a'").collect::<Vec<_>>().join(", ");
    let c17 = (0..17).map(|_| "'a'").collect::<Vec<_>>().join(", ");
    let c32 = (0..32).map(|_| "'b'").collect::<Vec<_>>().join(", ");
    let c17_null = format!("{c16}, CAST(NULL AS STRING)");
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(
            &db,
            &format!("SELECT concat({c16}), concat({c17}), concat({c32}), concat({c17_null})"),
            true,
        )),
        vec![vec![
            "a".repeat(16),
            "a".repeat(17),
            "b".repeat(32),
            "NULL".into(),
        ]]
    );

    // P2-10: 2-arg ceil/floor on Float/Double + RoundBase nullable=true
    let (read, batches) = eval_embedded_result(
        &db,
        "SELECT ceil(1.21D, 1), floor(1.29D, 1), ceil(1.21F, 1), floor(1.29F, 1), \
                ceil(CAST('NaN' AS DOUBLE), 1), ceil(CAST('Infinity' AS DOUBLE), 1)",
        true,
    )
    .unwrap();
    assert_eq!(read.plan.output[0].ty, crate::ir::DataType::Decimal(17, 1));
    assert!(read.plan.output[0].nullable);
    assert_eq!(read.plan.output[2].ty, crate::ir::DataType::Decimal(9, 1));
    assert!(read.plan.output[2].nullable);
    assert_eq!(
        batches_to_debug_rows(&batches),
        vec![vec!["1.3", "1.2", "1.3", "1.2", "NULL", "NULL"]]
    );
    assert_spark_error(
        &db,
        "SELECT ceil(1e20D, 1)",
        true,
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        "22003",
    );
    assert_eq!(
        batches_to_debug_rows(&eval_embedded(&db, "SELECT ceil(1e20D, 1), ceil(1e10F, 1)", false)),
        vec![vec!["NULL", "NULL"]]
    );

    // P2-11 + Opus M1: user-written __spark_lit_*$ sentinel must NOT become a literal
    for sql in [
        "SELECT `__spark_lit_y$`('12')",
        "SELECT `__spark_lit0_y$`('12')",
    ] {
        assert!(
            eval_embedded_result(&db, sql, true).is_err(),
            "user sentinel `{sql}` must not be parsed as a numeric literal"
        );
    }

    // Opus P2-3: make_date error messages + extended proleptic Gregorian years
    let feb30 = assert_spark_error(
        &db,
        "SELECT make_date(2023, 2, 30)",
        true,
        "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION",
        "22023",
    );
    assert!(feb30.contains("Invalid date 'FEBRUARY 30'"), "got: {feb30}");
    let feb29 = assert_spark_error(
        &db,
        "SELECT make_date(2023, 2, 29)",
        true,
        "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION",
        "22023",
    );
    assert!(
        feb29.contains("Invalid date 'February 29' as '2023' is not a leap year"),
        "got: {feb29}"
    );
    let yr_oob = assert_spark_error(
        &db,
        "SELECT make_date(1000000000, 1, 1)",
        true,
        "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION",
        "22023",
    );
    assert!(
        yr_oob.contains("Invalid value for Year (valid values -999999999 - 999999999): 1000000000"),
        "got: {yr_oob}"
    );
    assert_spark_error(&db, "SELECT make_date(999999999, 12, 31)", true, "ARITHMETIC_OVERFLOW", "22003");
    assert_spark_error(&db, "SELECT make_date(999999999, 12, 31)", false, "ARITHMETIC_OVERFLOW", "22003");
    assert_spark_error(
        &db,
        "SELECT make_date(y, m, d) FROM VALUES (5881580, 7, 12) AS t(y, m, d)",
        true,
        "ARITHMETIC_OVERFLOW",
        "22003",
    );
    assert_spark_error(
        &db,
        "SELECT make_date(y, m, d) FROM VALUES (5881580, 7, 12) AS t(y, m, d)",
        false,
        "ARITHMETIC_OVERFLOW",
        "22003",
    );
    let md_ext = eval_embedded(
        &db,
        "SELECT id, make_date(y, m, d) \
         FROM VALUES (1, 300000, 1, 1), (2, -300000, 1, 1), \
                     (3, 5881580, 7, 11), (4, -5877641, 6, 23) AS t(id, y, m, d) \
         ORDER BY id",
        true,
    );
    let d32_arr = md_ext[0].column(1).as_any().downcast_ref::<Date32Array>().unwrap();
    assert_eq!(d32_arr.value(0), 108_853_222);
    assert_eq!(d32_arr.value(1), -110_292_278);
    assert_eq!(d32_arr.value(2), i32::MAX);
    assert_eq!(d32_arr.value(3), i32::MIN);
}

#[test]
fn wave1_review_opus_p1_1_window_agg_safe_live_parity() {
    let db = open_embedded_db();

    // Opus P1-1 exact counterexample: integral AVG over unique ORDER BY casts to Double before
    // FloatWindow accumulation, matching Spark 4.3.0 row 3 = 3002399751580330.5 bit-for-bit.
    let avg_batches = eval_embedded(
        &db,
        "SELECT id, avg(x) OVER (ORDER BY id) \
         FROM VALUES (1, 9007199254740992L), (2, 1L), (3, 1L) AS t(id, x) ORDER BY id",
        true,
    );
    let vals = avg_batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(vals.value(0).to_bits(), 9007199254740992.0_f64.to_bits());
    assert_eq!(vals.value(1).to_bits(), 4503599627370496.0_f64.to_bits());
    assert_eq!(vals.value(2).to_bits(), 3002399751580330.5_f64.to_bits());

    // 2-row sliding float SUM with -0.0, NaN, Infinity matches Spark (+0.0, +0.0, +0.0, NaN, NaN, +Inf).
    let dir = TempDir::new("win-f64");
    let pq = dir.path().join("f64.parquet");
    write_parquet(
        &pq,
        &[1, 2, 3, 4, 5, 6],
        &["a", "b", "c", "d", "e", "f"],
        &[-0.0, -0.0, 0.0, f64::NAN, f64::INFINITY, f64::INFINITY],
    );
    let neg0 = eval_embedded(
        &db,
        &format!(
            "SELECT id, sum(val) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) \
             FROM parquet.`{}` ORDER BY id",
            pq.display()
        ),
        true,
    );
    let sv = neg0[0]
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(sv.value(0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(sv.value(1).to_bits(), 0.0_f64.to_bits());
    assert_eq!(sv.value(2).to_bits(), 0.0_f64.to_bits());
    assert!(sv.value(3).is_nan());
    assert!(sv.value(4).is_nan());
    assert!(sv.value(5).is_infinite() && sv.value(5).is_sign_positive());

    // 2-row sliding BIGINT SUM: 2^62 - 1 allowed (fits in i64), 2^62 guarded.
    let ok_i64 = eval_embedded(
        &db,
        "SELECT id, sum(x) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) \
         FROM VALUES (1, 4611686018427387903L), (2, 4611686018427387903L) AS t(id, x) ORDER BY id",
        true,
    );
    assert_eq!(
        batches_to_debug_rows(&ok_i64),
        vec![
            vec!["1", "4611686018427387903"],
            vec!["2", "9223372036854775806"],
        ]
    );
    let mut ovf_read = analyze_sql(
        "SELECT id, sum(x) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) \
         FROM VALUES (1, 4611686018427387904L), (2, 4611686018427387904L) AS t(id, x)",
        true,
    )
    .expect("analyze 2^62 sliding window");
    let err = crate::analyze::place::place_for_plan(&mut ovf_read)
        .expect_err("2^62 sliding BIGINT SUM must stay guarded");
    assert!(err.message().contains("U-window-call"), "got: {err}");
}
