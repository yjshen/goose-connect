//! Wave 2 compatibility verification suite covering Spark 4.3.0 parity across
//! Embedded AND 2-worker `DistributedCluster` execution:
//! - Batch 1: Scalar casts (String->Date/Timestamp/TimestampNtz/Decimal/Binary,
//!   Integral->Binary, Float/Double->Timestamp, Bool->String, Date->Timestamp/NTZ,
//!   Timestamp<->TimestampNtz, Legacy integral narrowing wrap), `try_*` string/date
//!   arithmetic, and date/string comparison coercion.
//! - Batch 2: Date/timestamp scalars (`date_from_unix_date`, `unix_date`, `weekday`,
//!   `curdate`, `localtimestamp`, `make_timestamp`/`try_make_timestamp`,
//!   `timestampadd`/`dateadd`/`timestampdiff`/`timediff`), JDK 17 datetime pattern
//!   parsing & formatting (`to_timestamp`, `try_to_timestamp`, 2-arg `to_date`,
//!   `unix_timestamp`, `to_unix_timestamp`, `date_format`, `to_char`/`to_varchar`).
//! - Batch 3: Regexp (`regexp_extract`, `regexp_replace`, `regexp_like`/`rlike`/`regexp`,
//!   `regexp_count`, `regexp_substr`, `regexp_instr`), URL (`parse_url`, `url_encode`,
//!   `url_decode`/`try_url_decode`), string (`encode`, `locate`/`position`, `lower`/`lcase`,
//!   `upper`/`ucase`, `len`, `uuid`), and `concat_ws()` arity diagnostic.
//! - Batch 4: Bitwise infix operators (`<<`, `>>`, `>>>`, `&`, `|`, `^`, `~`),
//!   `IS [NOT] TRUE/FALSE/UNKNOWN`, `GROUP BY ALL`, `QUALIFY`, named function arguments
//!   (`arg => val`), `randn([seed])` exact `XORShiftRandom`, and Spark syntax/type errors.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::{
    Array, BooleanArray, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
    cast::AsArray,
};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema, TimeUnit};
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

pub(super) struct TempDir(PathBuf);

impl TempDir {
    pub(super) fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-wave2-{prefix}-{}-{}",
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

pub(super) struct DistributedCluster {
    server: HttpServerGuard,
    worker_addrs: Vec<String>,
    _workers: Vec<WorkerNode>,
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

        let mut workers = Vec::new();
        let mut worker_addrs = Vec::new();
        for worker_name in ["w2_w1", "w2_w2"] {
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

    pub(super) async fn execute_and_assert_two_workers(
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

    pub(super) async fn stop(self) {
        self.server.stop().await;
    }
}

pub(super) fn open_embedded_db() -> Arc<Database> {
    Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open embedded Database")
}

pub(super) fn analyze_sql(sql: &str, ansi: bool) -> Result<Read, tonic::Status> {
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

fn eval_embedded_result_tz(
    db: &Arc<Database>,
    sql: &str,
    ansi: bool,
    tz: &str,
) -> Result<(Read, Vec<RecordBatch>), tonic::Status> {
    let plan = crate::from_sql::parse_query(sql)?;
    let mut settings = HashMap::new();
    settings.insert("spark.sql.session.timeZone".into(), tz.into());
    settings.insert("spark.sql.ansi.enabled".into(), ansi.to_string());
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
    let read = crate::analyze::analyze(plan, &conf, &evidence)?;
    let envelope = lower_read_to_plan(&read).map_err(crate::errors::SparkError::into_status)?;
    let session = db.session(SessionOptions::new()).expect("session");
    let batches = execute_plan_embedded(&session, &envelope)
        .map_err(crate::errors::SparkError::into_status)?;
    Ok((read, batches))
}

pub(super) fn eval_embedded_result(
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

fn assert_rejection(db: &Arc<Database>, sql: &str, ansi: bool, expected_id: &str) {
    let err = match eval_embedded_result(db, sql, ansi) {
        Ok(_) => panic!("expected rejection {expected_id} for `{sql}` (ansi={ansi}), got Ok"),
        Err(e) => e,
    };
    assert_eq!(
        err.code(),
        tonic::Code::Unimplemented,
        "expected gRPC UNIMPLEMENTED for `{sql}`, got {:?}: {}",
        err.code(),
        err.message()
    );
    assert!(
        err.message().contains(&format!("[{expected_id}]")),
        "expected [{expected_id}] for `{sql}`, got: {}",
        err.message()
    );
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
) {
    let err = match eval_embedded_result(db, sql, ansi) {
        Ok(_) => panic!("expected error {expected_class} for `{sql}` (ansi={ansi}), got Ok"),
        Err(e) => e,
    };
    let wire_status = if err.details().is_empty() {
        std::error::Error::source(&err)
            .and_then(|s| s.downcast_ref::<crate::errors::SparkError>())
            .map(|se| se.clone().into_status())
            .unwrap_or(err)
    } else {
        err
    };
    let (class, state) = crate::errors::decode_error_class_and_state(wire_status);
    assert_eq!(
        class.as_str(),
        expected_class,
        "unexpected error class for `{sql}` (ansi={ansi})"
    );
    assert_eq!(
        state.as_str(),
        expected_sqlstate,
        "unexpected SQLSTATE for `{sql}` (ansi={ansi})"
    );
}

pub(super) fn col_str(batches: &[RecordBatch], col: usize) -> Vec<Option<String>> {
    let mut out = Vec::new();
    for b in batches {
        let a = b.column(col);
        for i in 0..b.num_rows() {
            if a.is_null(i) {
                out.push(None);
            } else if let Some(ts) = a.as_any().downcast_ref::<TimestampMicrosecondArray>() {
                let dt = chrono::DateTime::from_timestamp_micros(ts.value(i)).expect("ts");
                out.push(Some(dt.format("%Y-%m-%dT%H:%M:%S%.fZ").to_string()));
            } else {
                out.push(Some(
                    arrow_cast::display::array_value_to_string(a, i).expect("format cell"),
                ));
            }
        }
    }
    out
}

#[test]
fn wave2_casts_and_try_arithmetic_parity() {
    let db = open_embedded_db();

    // String -> Date / Timestamp / TimestampNtz / Decimal(38, s) HALF_UP / Binary
    let (read, b) = eval_embedded_result(
        &db,
        "SELECT CAST('2024-02-29' AS DATE), \
                CAST('2024-02-29 12:34:56.123456' AS TIMESTAMP), \
                CAST('2024-02-29 12:34:56.123456' AS TIMESTAMP_NTZ), \
                CAST('123.455' AS DECIMAL(10, 2)), \
                CAST(true AS STRING), \
                CAST(false AS STRING)",
        true,
    )
    .expect("wave2 casts");
    assert_eq!(col_str(&b, 0), vec![Some("2024-02-29".into())]);
    // Explicitly assert Spark Connect wire Arrow types: Timestamp has UTC tz, TimestampNtz has None
    assert_eq!(
        crate::types::to_arrow(&read.plan.output[1].ty, "UTC").expect("ts arrow"),
        ArrowType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
    );
    assert_eq!(
        crate::types::to_arrow(&read.plan.output[2].ty, "UTC").expect("ntz arrow"),
        ArrowType::Timestamp(TimeUnit::Microsecond, None)
    );
    assert_eq!(col_str(&b, 1), vec![Some("2024-02-29T12:34:56.123456Z".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-02-29T12:34:56.123456Z".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("123.46".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("false".into())]);

    // ANSI vs Legacy string->decimal / string->date / float->timestamp / legacy narrowing
    assert_spark_error(&db, "SELECT CAST('not_a_date' AS DATE)", true, "CAST_INVALID_INPUT", "22018");
    assert_eq!(col_str(&eval_embedded(&db, "SELECT CAST('not_a_date' AS DATE)", false), 0), vec![None]);
    assert_spark_error(
        &db,
        "SELECT CAST('999999' AS DECIMAL(5, 2))",
        true,
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        "22003",
    );
    assert_spark_error(&db, "SELECT CAST('abc' AS DECIMAL(5, 2))", true, "CAST_INVALID_INPUT", "22018");
    assert_spark_error(
        &db,
        "SELECT CAST(CAST('inf' AS FLOAT) AS TIMESTAMP)",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    assert_spark_error(
        &db,
        "SELECT CAST(123 AS BINARY)",
        true,
        "DATATYPE_MISMATCH.CAST_WITH_CONF_SUGGESTION",
        "42K09",
    );
    // Legacy two's-complement narrowing wrap: 2147483648L -> -2147483648 (INT)
    let b = eval_embedded(&db, "SELECT CAST(2147483648L AS INT), CAST(300 AS TINYINT)", false);
    assert_eq!(col_str(&b, 0), vec![Some("-2147483648".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("44".into())]);

    // try_add / try_divide on strings & dates: ANSI rejects String op String, Legacy coerces to Double
    let b = eval_embedded(
        &db,
        "SELECT try_add('bad', 1), try_add('10', 5), try_add(DATE '2024-01-01', 10), try_divide('10', 0)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![Some("15".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-01-11".into())]);
    assert_eq!(col_str(&b, 3), vec![None]);
    assert_spark_error(
        &db,
        "SELECT try_add('1', '2')",
        true,
        "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
        "42K09",
    );
    assert_spark_error(
        &db,
        "SELECT try_divide('10', '0')",
        true,
        "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
        "42K09",
    );
    let b_leg = eval_embedded(&db, "SELECT try_add('1', '2'), try_divide('10', '0')", false);
    assert_eq!(col_str(&b_leg, 0), vec![Some("3.0".into())]);
    assert_eq!(col_str(&b_leg, 1), vec![None]);
    assert_rejection(&db, "SELECT try_add('1', CAST('bad' AS INT))", true, "U-try-eval");
}

#[test]
fn wave2_datetime_and_pattern_parity() {
    let db = open_embedded_db();

    // unix_date / date_from_unix_date / weekday / timestampadd / timestampdiff
    let b = eval_embedded(
        &db,
        "SELECT unix_date(DATE '1970-01-01'), \
                date_from_unix_date(19723), \
                weekday(DATE '2024-01-01'), \
                timestampdiff(MONTH, DATE '2023-01-01', DATE '2024-03-01'), \
                timestampadd(DAY, 10, TIMESTAMP '2024-02-25 00:00:00')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2024-01-01".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("14".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("2024-03-06T00:00:00Z".into())]);

    // make_timestamp sec == 60.0 rollover + INVALID_FRACTION_OF_SECOND
    let b = eval_embedded(
        &db,
        "SELECT make_timestamp(2024, 1, 1, 23, 59, 60.0), \
                try_make_timestamp(2024, 2, 30, 0, 0, 0)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 1), vec![None]);
    assert_spark_error(
        &db,
        "SELECT make_timestamp(2024, 1, 1, 0, 0, 60.5)",
        true,
        "INVALID_FRACTION_OF_SECOND",
        "22023",
    );

    // to_timestamp / try_to_timestamp / date_format / to_char / unix_timestamp
    let b = eval_embedded(
        &db,
        "SELECT to_timestamp('2024-05-06 07:08:09.123', 'yyyy-MM-dd HH:mm:ss.SSS'), \
                try_to_timestamp('bad', 'yyyy-MM-dd'), \
                date_format(DATE '2024-05-06', 'yyyy/MM/dd'), \
                to_char(DATE '2024-05-06', 'yyyy-MM-dd'), \
                unix_timestamp('2024-01-01 00:00:00', 'yyyy-MM-dd HH:mm:ss')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-05-06T07:08:09.123Z".into())]);
    assert_eq!(col_str(&b, 1), vec![None]);
    assert_eq!(col_str(&b, 2), vec![Some("2024/05/06".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("2024-05-06".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("1704067200".into())]);

    // Invalid JDK 17 datetime patterns -> SparkUpgradeException / SparkIllegalArgumentException
    assert_spark_error(
        &db,
        "SELECT date_format(DATE '2024-01-01', 'YYYY-MM-dd')",
        true,
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
        "42K0B",
    );
    assert_spark_error(
        &db,
        "SELECT date_format(DATE '2024-01-01', 'qqqqq')",
        true,
        "INVALID_DATETIME_PATTERN.LENGTH",
        "22007",
    );
}

#[test]
fn wave2_regexp_url_string_and_uuid_parity() {
    let db = open_embedded_db();

    let b = eval_embedded(
        &db,
        "SELECT regexp_extract('1a 2b 14m', '(\\\\d+)([a-z]+)', 2), \
                regexp_replace('healthy, wealthy, and wise', '\\\\w+thy', 'something', 2), \
                regexp_like('1a 2b 14m', '\\\\d+b'), \
                ('1a 2b 14m' RLIKE '\\\\d+b'), \
                regexp_count('AbCdAb', 'Ab'), \
                regexp_substr('1a 2b 14m', '\\\\d+'), \
                regexp_instr('abc', 'b')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("a".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("hsomething, something, and wise".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("2".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("2".into())]);

    assert_spark_error(
        &db,
        "SELECT regexp_replace('abc', 'a', 'b', 0)",
        true,
        "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE",
        "42K09",
    );
    assert_spark_error(
        &db,
        "SELECT regexp_extract('1a', '\\\\d+', 2)",
        true,
        "INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX",
        "22023",
    );

    // URL, string, locate/position, case convert, uuid distinctness
    let b = eval_embedded(
        &db,
        "SELECT parse_url('http://userinfo@spark.apache.org/path?q=1&k=v#Ref', 'QUERY', 'k'), \
                url_encode('https://spark.apache.org/a b'), \
                url_decode('https%3A%2F%2Fspark.apache.org%2Fa+b'), \
                try_url_decode('%ZZ'), \
                position('bar' IN 'foobarbar'), \
                locate('bar', 'foobarbar', 5), \
                lcase('HeLLo'), ucase('HeLLo'), len('spark'), \
                length(uuid()), (uuid() <> uuid())",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("v".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("https%3A%2F%2Fspark.apache.org%2Fa+b".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("https://spark.apache.org/a b".into())]);
    assert_eq!(col_str(&b, 3), vec![None]);
    assert_eq!(col_str(&b, 4), vec![Some("4".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("7".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("hello".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("HELLO".into())]);
    assert_eq!(col_str(&b, 8), vec![Some("5".into())]);
    assert_eq!(col_str(&b, 9), vec![Some("36".into())]);
    assert_eq!(col_str(&b, 10), vec![Some("true".into())]);

    assert_spark_error(&db, "SELECT url_decode('%ZZ')", true, "CANNOT_DECODE_URL", "22546");
    assert_spark_error(&db, "SELECT concat_ws()", true, "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "42605");
}

#[test]
fn wave2_sql_clauses_shifts_named_args_and_randn_parity() {
    let db = open_embedded_db();

    // Bitwise shifts + precedence + &, |, ^, ~
    let b = eval_embedded(
        &db,
        "SELECT 20181117 >> 2, 20181117 << 2, (-1) >>> 1, \
                1 << 1 + 2, 2 >> 1 << 1, 1 & 2 >> 1, (5 | 2), (5 ^ 3), (~0)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("5045279".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("80724468".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2147483647".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("8".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("2".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("7".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("6".into())]);
    assert_eq!(col_str(&b, 8), vec![Some("-1".into())]);

    // IS [NOT] TRUE / FALSE / UNKNOWN
    let b = eval_embedded(
        &db,
        "SELECT (true IS TRUE), (false IS NOT TRUE), (CAST(NULL AS BOOLEAN) IS NOT TRUE), \
                (false IS FALSE), (CAST(NULL AS BOOLEAN) IS FALSE), \
                (CAST(NULL AS BOOLEAN) IS UNKNOWN), (true IS NOT UNKNOWN)",
        true,
    );
    for (col, exp) in [
        (0, "true"),
        (1, "true"),
        (2, "true"),
        (3, "true"),
        (4, "false"),
        (5, "true"),
        (6, "true"),
    ] {
        assert_eq!(col_str(&b, col), vec![Some(exp.into())], "col {col}");
    }

    // GROUP BY ALL (including column named `all` shadowing)
    let b = eval_embedded(
        &db,
        "SELECT k, sum(v) FROM VALUES ('a', 1), ('a', 2), ('b', 5) AS t(k, v) \
         GROUP BY ALL ORDER BY k",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("a".into()), Some("b".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("3".into()), Some("5".into())]);

    let b = eval_embedded(
        &db,
        "SELECT count(1) FROM VALUES (1), (2), (3) AS T(all) GROUP BY all",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into()), Some("1".into()), Some("1".into())]);

    // QUALIFY with window function, SELECT alias, and unselected input column
    let b = eval_embedded(
        &db,
        "SELECT k, v FROM VALUES ('a', 10), ('a', 20), ('b', 5), ('b', 30) AS t(k, v) \
         QUALIFY row_number() OVER (PARTITION BY k ORDER BY v DESC) = 1 \
         ORDER BY k",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("a".into()), Some("b".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("20".into()), Some("30".into())]);

    // Named function arguments + diagnostics
    let b = eval_embedded(
        &db,
        "SELECT mask(lowerChar => 'q', upperChar => 'Q', digitChar => 'd', str => 'AbCD123-@$#')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("QqQQddd-@$#".into())]);
    assert_spark_error(
        &db,
        "SELECT mask(lowerChar => 'q', 'AbCD')",
        true,
        "UNEXPECTED_POSITIONAL_ARGUMENT",
        "4274K",
    );
    assert_spark_error(
        &db,
        "SELECT mask('AbCD', str => 'X')",
        true,
        "DUPLICATE_ROUTINE_PARAMETER_ASSIGNMENT.BOTH_POSITIONAL_AND_NAMED",
        "4274K",
    );
    assert_spark_error(
        &db,
        "SELECT mask(lowerChar => 'q')",
        true,
        "REQUIRED_PARAMETER_NOT_FOUND",
        "4274K",
    );
    assert_spark_error(
        &db,
        "SELECT mask('AbCD', bogus => 'x')",
        true,
        "UNRECOGNIZED_PARAMETER_NAME",
        "4274K",
    );
    assert_spark_error(
        &db,
        "SELECT encode(str => 'a', charset => 'utf-8')",
        true,
        "NAMED_PARAMETERS_NOT_SUPPORTED",
        "4274K",
    );

    // Exact Spark XORShiftRandom randn(0L)
    let b = eval_embedded(&db, "SELECT randn(0L), randn(NULL)", true);
    let r0 = b[0].column(0).as_primitive::<arrow_array::types::Float64Type>().value(0);
    let r1 = b[0].column(1).as_primitive::<arrow_array::types::Float64Type>().value(0);
    assert!((r0 - 1.6034991609278433).abs() < 1e-12, "randn(0L)={r0}");
    assert!((r1 - 1.6034991609278433).abs() < 1e-12, "randn(NULL)={r1}");

    // Syntax error diagnostics
    assert_spark_error(&db, "SELECT 1 IN ()", true, "INVALID_SQL_SYNTAX.EMPTY_IN_PREDICATE", "42000");
    assert_spark_error(&db, "SELECT 20181117 > > 2", true, "PARSE_SYNTAX_ERROR", "42601");
    assert_spark_error(&db, "SELECT GEO '(10,-6)'", true, "UNSUPPORTED_TYPED_LITERAL", "0A000");
}

pub(super) fn write_wave2_parquet(dir: &Path, filename: &str, ids: &[i64]) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int64, false),
        ArrowField::new("grp", ArrowType::Utf8, false),
        ArrowField::new("dt_str", ArrowType::Utf8, true),
        ArrowField::new("dec_str", ArrowType::Utf8, true),
        ArrowField::new("url_str", ArrowType::Utf8, true),
        ArrowField::new("ts", ArrowType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())), true),
        ArrowField::new("flag", ArrowType::Boolean, true),
    ]));
    let grps: Vec<String> = ids.iter().map(|i| format!("g{}", i % 3)).collect();
    let dt_strs: Vec<Option<String>> = ids
        .iter()
        .map(|i| {
            if i % 5 == 0 {
                None
            } else {
                Some(format!("2024-01-{:02}", (i % 20) + 1))
            }
        })
        .collect();
    let dec_strs: Vec<Option<String>> = ids
        .iter()
        .map(|i| {
            if i % 7 == 0 {
                None
            } else {
                Some(format!("{}.455", i * 10))
            }
        })
        .collect();
    let url_strs: Vec<Option<String>> = ids
        .iter()
        .map(|i| Some(format!("https://spark.apache.org/item/{i}?k=val{i}")))
        .collect();
    let ts_vals: Vec<Option<i64>> = ids
        .iter()
        .map(|i| Some(1_704_067_200_000_000 + i * 86_400_000_000))
        .collect();
    let flags: Vec<Option<bool>> = ids
        .iter()
        .map(|i| match i % 3 {
            0 => Some(true),
            1 => Some(false),
            _ => None,
        })
        .collect();

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(grps)),
            Arc::new(StringArray::from(dt_strs)),
            Arc::new(StringArray::from(dec_strs)),
            Arc::new(StringArray::from(url_strs)),
            Arc::new(TimestampMicrosecondArray::from(ts_vals).with_timezone("UTC")),
            Arc::new(BooleanArray::from(flags)),
        ],
    )
    .expect("build parquet batch");

    let file = File::create(dir.join(filename)).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
}

#[test]
fn wave2_embedded_and_distributed_two_worker_parity() {
    let dir = TempDir::new("dist");
    let p1: Vec<i64> = (1..=20).collect();
    let p2: Vec<i64> = (21..=40).collect();
    write_wave2_parquet(dir.path(), "part-000.parquet", &p1);
    write_wave2_parquet(dir.path(), "part-001.parquet", &p2);

    let path = dir.path().to_string_lossy();
    let queries = [
        // Casts + datetime formatting/parsing + regexp + URL + bitwise + IS NOT TRUE
        format!(
            "SELECT id, \
                    CAST(dt_str AS DATE) AS d, \
                    CAST(dec_str AS DECIMAL(10, 2)) AS dec_v, \
                    date_format(ts, 'yyyy/MM/dd') AS fmt_ts, \
                    timestampdiff(DAY, DATE '2024-01-01', ts) AS days_since, \
                    regexp_extract(url_str, '/item/(\\\\d+)', 1) AS item_id, \
                    parse_url(url_str, 'QUERY', 'k') AS qk, \
                    url_decode(url_encode(grp)) AS grp_rt, \
                    ((CAST(id AS INT) << 2) & 12) AS bits, \
                    (flag IS NOT TRUE) AS not_true \
             FROM parquet.`{path}` \
             WHERE url_str RLIKE 'item/[0-9]+' \
             ORDER BY id"
        ),
        // GROUP BY ALL across 2 workers
        format!(
            "SELECT grp, upper(grp) AS ugrp, count(1) AS cnt, sum(CAST(dec_str AS DECIMAL(10, 2))) AS total \
             FROM parquet.`{path}` \
             GROUP BY ALL \
             ORDER BY grp"
        ),
        // QUALIFY with window function + unselected column across 2 workers
        format!(
            "SELECT grp, id \
             FROM parquet.`{path}` \
             QUALIFY row_number() OVER (PARTITION BY grp ORDER BY id DESC) <= 2 \
             ORDER BY grp, id"
        ),
    ];

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        let db = open_embedded_db();
        let cluster = DistributedCluster::start().await;

        for (idx, sql) in queries.iter().enumerate() {
            let label = format!("wave2_dist_q{idx}");
            let (read, emb_batches) =
                eval_embedded_result(&db, sql, true).unwrap_or_else(|e| panic!("[{label}] embedded: {e}"));
            let envelope = lower_read_to_plan(&read).expect("lower plan");
            let dist_batches = cluster.execute_and_assert_two_workers(&envelope, &label).await;

            let ncols = emb_batches.first().map(|b| b.num_columns()).unwrap_or(0);
            assert!(ncols > 0, "[{label}] expected non-empty result");
            for c in 0..ncols {
                assert_eq!(
                    col_str(&emb_batches, c),
                    col_str(&dist_batches, c),
                    "[{label}] embedded vs distributed mismatch on column {c}"
                );
            }
        }

        cluster.stop().await;
    });
}

#[test]
fn wave2_review_round1_regressions() {
    let db = open_embedded_db();

    // P1-1: UTF-8 boundary panic regressions
    let b = eval_embedded(
        &db,
        "SELECT regexp_replace('a', 'a', '\\\\é'), \
                try_to_timestamp('éé', 'MMM'), \
                try_to_timestamp('😀', 'a')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("é".into())]);
    assert_eq!(col_str(&b, 1), vec![None]);
    assert_eq!(col_str(&b, 2), vec![None]);

    // P1-2: Deep '[' / ']' nesting must fail cleanly without stack overflow:
    // stray ']' + unknown letter -> WITH_SUGGESTION, auto-closed '[' or balanced deep -> U-datetime-pattern.
    let stray_close_deep = "]".repeat(10_000) + "g";
    assert_spark_error(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{stray_close_deep}')"),
        true,
        "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
        "22007",
    );
    let unclosed_deep = "[".repeat(10_000);
    assert_rejection(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{unclosed_deep}')"),
        true,
        "U-datetime-pattern",
    );
    let balanced_deep = "[".repeat(10_000) + "y" + &"]".repeat(10_000);
    assert_rejection(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{balanced_deep}')"),
        true,
        "U-datetime-pattern",
    );

    // P1-3: Java regex dialect translation, Matcher.appendReplacement, extract/instr/substr
    let b = eval_embedded(
        &db,
        "SELECT rlike('a\\rb', 'a.b'), \
                regexp_extract('café', '(\\\\w+)', 1), \
                rlike('abc\\n', 'abc$'), \
                regexp_replace('a', '(a)', '$12'), \
                regexp_replace('', '^', 'x'), \
                regexp_extract('x', '(a)', 2), \
                regexp_instr('😀ab', 'a(b)', 1), \
                regexp_instr('x', ''), \
                regexp_substr('b', 'a*')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("false".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("caf".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("a2".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("x".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("2".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 8), vec![None]);

    // Unsupported Java regex features fail closed cleanly with U-regexp
    for sql in [
        "SELECT rlike('ab', '(?=b)\\\\w+')",
        "SELECT regexp_count('AbCdAb', '(?=Ab)')",
        "SELECT rlike('aa', '(a)\\\\1')",
        "SELECT rlike('aa', 'a++')",
        "SELECT rlike('ab', '(?<=a)b')",
        "SELECT rlike('abc', 'abc\\\\Z')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // Invalid Matcher.appendReplacement references & non-foldable pos
    assert_spark_error(&db, "SELECT regexp_replace('a', '(a)', '$2')", true, "INVALID_REGEXP_REPLACE", "22023");
    assert_spark_error(&db, "SELECT regexp_replace('a', 'a', '$x')", true, "INVALID_REGEXP_REPLACE", "22023");
    assert_spark_error(&db, "SELECT regexp_replace('a', 'a', '\\\\')", true, "INVALID_REGEXP_REPLACE", "22023");
    assert_spark_error(
        &db,
        "SELECT regexp_replace('a', 'a', 'x', CAST(id AS INT)) FROM range(2)",
        true,
        "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
        "42K09",
    );

    // P1-4: Compact dates, to_date MMM, F, G yyyy, yyyy#MM, XXX, negative epoch, NTZ in LA, timestampdiff
    let b = eval_embedded(
        &db,
        "SELECT to_date('20240102', 'yyyyMMdd'), \
                to_date('2024/Jan/01', 'yyyy/MMM/dd'), \
                try_to_timestamp('20240509010203', 'yyyyMMddHHmmss'), \
                date_format(DATE '2024-01-03', 'F'), \
                date_format(CAST('0000-01-01' AS TIMESTAMP), 'G yyyy'), \
                try_to_timestamp('2024-01-01+08', 'yyyy-MM-ddXXX'), \
                unix_timestamp('1969-12-31 23:59:59.500', 'yyyy-MM-dd HH:mm:ss.SSS'), \
                timestampdiff(MONTH, CAST('2023-01-31 10:00:00' AS TIMESTAMP), CAST('2023-03-01 09:00:00' AS TIMESTAMP)), \
                timestampdiff(DAY, CAST('-200000-01-01' AS TIMESTAMP), CAST('+200000-01-01' AS TIMESTAMP))",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2024-01-01".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-05-09T01:02:03Z".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("3".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("BC 0001".into())]);
    assert_eq!(col_str(&b, 5), vec![None]);
    assert_eq!(col_str(&b, 6), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 8), vec![Some("146097000".into())]);

    assert_spark_error(
        &db,
        "SELECT date_format(DATE '2024-01-01', 'yyyy#MM')",
        true,
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
        "42K0B",
    );
    assert!(
        eval_embedded_result(
            &db,
            "SELECT timestampdiff(MICROSECOND, CAST('-200000-01-01' AS TIMESTAMP), CAST('+200000-01-01' AS TIMESTAMP))",
            true
        )
        .is_err(),
        "wide-span MICROSECOND timestampdiff must overflow"
    );

    // date_format(TIMESTAMP_NTZ) in America/Los_Angeles DST gap
    let (_, b_la) = eval_embedded_result_tz(
        &db,
        "SELECT date_format(CAST('2024-03-10 02:30:00' AS TIMESTAMP_NTZ), 'HH:mm')",
        true,
        "America/Los_Angeles",
    )
    .expect("date_format NTZ in LA");
    assert_eq!(col_str(&b_la, 0), vec![Some("03:30".into())]);

    // P1-5: QUALIFY scope precedence, window requirement, post-QUALIFY ORDER BY & GROUP BY hidden keys
    let b = eval_embedded(
        &db,
        "SELECT 0 AS x FROM VALUES (1), (2) t(x) QUALIFY row_number() OVER (ORDER BY x) = 1 AND x = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_spark_error(
        &db,
        "SELECT 1 AS a QUALIFY a = 1",
        true,
        "QUALIFY_REQUIRES_WINDOW_FUNCTION",
        "42903",
    );
    let b = eval_embedded(
        &db,
        "SELECT k FROM VALUES ('a', 1), ('b', 2) t(k, v) \
         QUALIFY row_number() OVER (ORDER BY v) = 1 ORDER BY v LIMIT 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("a".into())]);
    let b = eval_embedded(
        &db,
        "SELECT count(*) FROM VALUES (1), (2) t(x) GROUP BY x HAVING count(*) > 0 \
         QUALIFY row_number() OVER (ORDER BY x) = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);

    // P1-5: GROUP BY ALL alias precedence, mixed expr, window expr, unqualified star
    assert_spark_error(
        &db,
        "SELECT x AS all, y, count(*) FROM VALUES (1, 2), (1, 3) t(x, y) GROUP BY all",
        true,
        "MISSING_AGGREGATION",
        "42803",
    );
    assert_spark_error(
        &db,
        "SELECT x + sum(x) FROM VALUES (1) t(x) GROUP BY ALL",
        true,
        "UNRESOLVED_ALL_IN_GROUP_BY",
        "42803",
    );
    assert_spark_error(
        &db,
        "SELECT x, row_number() OVER (ORDER BY x) FROM VALUES (1) t(x) GROUP BY ALL",
        true,
        "UNSUPPORTED_EXPR_FOR_OPERATOR",
        "42K0E",
    );
    let b = eval_embedded(&db, "SELECT * FROM VALUES (1), (1) t(x) GROUP BY ALL", true);
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);

    // P1-7: parse_url RFC 2396 + INVALID_URL, encode, locate
    let b = eval_embedded(
        &db,
        "SELECT parse_url('HTTP://Example.COM:80/a/../b', 'HOST'), \
                parse_url('HTTP://Example.COM:80/a/../b', 'AUTHORITY'), \
                parse_url('HTTP://Example.COM:80/a/../b', 'PATH'), \
                parse_url('https://example.com', 'PATH'), \
                parse_url('/path', 'PATH'), \
                parse_url('http://x', 'HOST', 'k'), \
                hex(encode('a', 'UTF-32')), \
                hex(encode('', 'UTF-16')), \
                locate('a', 'abc', NULL), \
                locate('', 'abc', 2)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("Example.COM".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("Example.COM:80".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("/a/../b".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("/path".into())]);
    assert_eq!(col_str(&b, 5), vec![None]);
    assert_eq!(col_str(&b, 6), vec![Some("00000061".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("".into())]);
    assert_eq!(col_str(&b, 8), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 9), vec![Some("1".into())]);

    assert_spark_error(&db, "SELECT parse_url('http://bad host/', 'HOST')", true, "INVALID_URL", "22P02");
    assert_eq!(
        col_str(&eval_embedded(&db, "SELECT parse_url('http://bad host/', 'HOST')", false), 0),
        vec![None]
    );
    assert_spark_error(&db, "SELECT encode('é', 'US-ASCII')", true, "MALFORMED_CHARACTER_CODING", "22000");
    assert_spark_error(&db, "SELECT encode('a', 'NOPE')", true, "INVALID_PARAMETER_VALUE.CHARSET", "22023");

    // P2: cast.rs, from_sql.rs, shift, named args
    let b = eval_embedded(
        &db,
        "SELECT try_cast('0e2147483648' AS DECIMAL(4, 0)), \
                try_cast('1e-2147483648' AS DECIMAL(4, 0)), \
                try_cast('１２.５' AS DECIMAL(3, 1)), \
                CAST('2024-01-01 00:00:00+8:3' AS TIMESTAMP), \
                CAST('2011-12-30 12:00:00 Pacific/Apia' AS TIMESTAMP), \
                (1 << 2L)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![None]);
    assert_eq!(col_str(&b, 2), vec![Some("12.5".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("2023-12-31T15:57:00Z".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("2011-12-30T22:00:00Z".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("4".into())]);

    assert_spark_error(
        &db,
        "SELECT CAST('2024-01-01 00:00:00z' AS TIMESTAMP)",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    let b = eval_embedded(&db, "SELECT date.e3 FROM VALUES (1) date(e3)", true);
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
    // Space inside nested DDL closing brackets `ARRAY<ARRAY<INT> >` now parses and executes cleanly
    // (Track C Complex Types Batch 1A unlocked CAST(NULL AS ARRAY<...>)).
    let (r_nested, b_nested) =
        eval_embedded_result(&db, "SELECT CAST(NULL AS ARRAY<ARRAY<INT> >)", true)
            .expect("CAST(NULL AS ARRAY<ARRAY<INT> >) should succeed");
    assert_eq!(b_nested.len(), 1);
    assert_eq!(b_nested[0].num_rows(), 1);
    assert!(b_nested[0].column(0).is_null(0));
    assert_eq!(r_nested.plan.output.len(), 1);
    assert_spark_error(
        &db,
        "SELECT 1 IS UNKNOWN",
        true,
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        "42K09",
    );
    assert_rejection(
        &db,
        "SELECT explode(collection => array(1)) FROM VALUES (1) t(x)",
        true,
        "U-generator",
    );

    // P2-19: Strict ExternalScalar payload/arg_type validation via host bind_payload()
    let reg = spark_udf_registry();
    let bad_unit = crate::spark_kernels::TimestampUnitPayload {
        unit: "BOGUS".into(),
        tz: "UTC".into(),
        ntz: false,
    }
    .encode()
    .unwrap();
    let err = reg
        .bind_payload(
            &goose_function::FunctionId::new("spark", "timestamp_diff", 1),
            vec![
                goose_ir::Expr::Literal(goose_ir::ScalarValue::TimestampMicros(0)),
                goose_ir::Expr::Literal(goose_ir::ScalarValue::TimestampMicros(0)),
            ],
            bad_unit,
        )
        .err()
        .expect("bogus unit must fail bind_payload");
    assert!(
        err.to_string().contains("invalid timestamp_diff unit"),
        "unexpected error: {err}"
    );

    let df_payload = crate::spark_kernels::DateFormatPayload {
        pattern: "yyyy".into(),
        tz: "UTC".into(),
        ntz: false,
        err: None,
    }
    .encode()
    .unwrap();
    let err = reg
        .bind_payload(
            &goose_function::FunctionId::new("spark", "date_format", 1),
            vec![goose_ir::Expr::Literal(goose_ir::ScalarValue::Int32(42))],
            df_payload,
        )
        .err()
        .expect("Int32 arg to date_format must fail bind_payload");
    assert!(
        err.to_string().contains("TimestampMicros or Date32"),
        "unexpected error: {err}"
    );
}

#[test]
fn wave2_review_round2_regressions() {
    let db = open_embedded_db();

    // 1. Java Regex Round 2 fixes:
    //    - Safe `$` handling (all 6 Opus/Astra counterexamples fail closed with U-regexp;
    //      trailing `\n` without line-terminator-matching pattern succeeds as in Java)
    //    - `\Q...\E`, ASCII-only `(?i)` vs `(?iu)`, empty-match after non-empty match (`a*`)
    //    - Dynamic column U-regexp returns UNIMPLEMENTED [U-regexp], never INTERNAL
    //    - Foldable non-literal `pos` (`length('ab')`, `length('')`)
    let b = eval_embedded(
        &db,
        "SELECT rlike('abc\\n', 'abc$'), \
                rlike('a.b', '\\\\Q.\\\\E'), \
                rlike('é', '(?i)É'), \
                rlike('é', '(?iu)É'), \
                rlike('a', '(?i)A'), \
                regexp_replace('a', 'a*', 'X'), \
                regexp_replace('ab', 'a*', 'X'), \
                regexp_count('a', 'a*'), \
                regexp_replace('aaa', 'a', 'X', length('ab'))",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("false".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("XX".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("XXbX".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("2".into())]);
    assert_eq!(col_str(&b, 8), vec![Some("aXX".into())]);

    for sql in [
        "SELECT regexp_replace('abc  \\n', '\\\\s+$', '')",
        "SELECT regexp_extract('ab\\n', '(b\\\\s*)$', 1)",
        "SELECT hex(regexp_extract('a\\n', '(?s).*$', 0))",
        "SELECT rlike('a\\n', 'a$\\\\n')",
        "SELECT regexp_count('a\\n', 'a$|\\\\n')",
        "SELECT rlike('ab', '\\\\0101')",
        "SELECT rlike('ab', '\\\\cA')",
        "SELECT rlike('ab', p) FROM VALUES ('(?=b)b'), ('ab') t(p)",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', length(''))",
        true,
        "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE",
        "42K09",
    );

    // 2. Date/time format & unix_timestamp Round 2 fixes:
    //    - `yyy` sign style (`EXCEEDS_PAD` only for len >= 4), `G yyyy` for +10000
    //    - 4050-hyphen valid format string fits within GooseDB 4096-byte payload limit
    //    - Adjacent value parsing: `S` is not a fixed-width follower; single-letter `H` + `mm`
    //    - `XXX` accepts lowercase `z`; `VV` rejects `+8:3`
    //    - `unix_timestamp(TIMESTAMP '1969-12-31 23:59:59.500')` truncates toward zero -> 0
    //    - `date_format` restore rejects zone patterns; wide-span MICROSECOND overflow surfaces error
    let b = eval_embedded(
        &db,
        "SELECT date_format(DATE '2024-01-02', 'yyy-MM-dd'), \
                date_format(CAST('+10000-01-01' AS TIMESTAMP), 'G yyyy'), \
                try_to_timestamp('20240102123456123', 'yyyyMMddHHmmssSSS'), \
                try_to_timestamp('20240102 123', 'yyyyMMdd Hmm'), \
                try_to_timestamp('2024-01-01z', 'yyyy-MM-ddXXX'), \
                try_to_timestamp('2024-01-01+8:3', 'yyyy-MM-ddVV'), \
                unix_timestamp(TIMESTAMP '1969-12-31 23:59:59.500')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("AD +10000".into())]);
    assert_eq!(col_str(&b, 2), vec![None]);
    assert_eq!(col_str(&b, 3), vec![Some("2024-01-02T01:23:00Z".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("2024-01-01T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 5), vec![None]);
    assert_eq!(col_str(&b, 6), vec![Some("0".into())]);

    let long_hyphens = "-".repeat(4_050);
    let b_long = eval_embedded(
        &db,
        &format!("SELECT length(date_format(DATE '2024-01-01', '{long_hyphens}'))"),
        true,
    );
    assert_eq!(col_str(&b_long, 0), vec![Some("4050".into())]);

    let reg = spark_udf_registry();
    let df_zone_payload = crate::spark_kernels::DateFormatPayload {
        pattern: "yyyy-MM-ddXXX".into(),
        tz: "UTC".into(),
        ntz: false,
        err: None,
    }
    .encode()
    .unwrap();
    assert!(
        reg.bind_payload(
            &goose_function::FunctionId::new("spark", "date_format", 1),
            vec![goose_ir::Expr::Literal(goose_ir::ScalarValue::TimestampMicros(0))],
            df_zone_payload,
        )
        .is_err(),
        "date_format restore must reject timezone specifiers"
    );

    let overflow_err = eval_embedded_result(
        &db,
        "SELECT timestampdiff(MICROSECOND, CAST('-200000-01-01' AS TIMESTAMP), CAST('+200000-01-01' AS TIMESTAMP))",
        true,
    )
    .err()
    .expect("wide-span MICROSECOND timestampdiff must overflow");
    assert!(
        overflow_err.message().contains("overflow") || overflow_err.message().contains("ArithmeticException"),
        "unexpected overflow status: {overflow_err}"
    );
    assert_eq!(
        crate::errors::decode_error_reason(&overflow_err),
        "java.lang.ArithmeticException",
        "expected ErrorInfo.reason == java.lang.ArithmeticException, got: {overflow_err}"
    );

    // 3. GROUP BY ALL with aggregate windows & non-empty grouping keys
    let b = eval_embedded(
        &db,
        "SELECT x, sum(x) OVER (ORDER BY x) AS s FROM VALUES (1), (2) t(x) GROUP BY ALL ORDER BY x",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into()), Some("2".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into()), Some("3".into())]);

    let b = eval_embedded(
        &db,
        "SELECT k, count(*) OVER () FROM VALUES (1), (2) t(k) GROUP BY ALL ORDER BY k",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into()), Some("2".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2".into()), Some("2".into())]);

    let b = eval_embedded(
        &db,
        "SELECT k, sum(sum(v)) OVER () FROM VALUES ('a', 1), ('a', 2) t(k, v) GROUP BY ALL",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("a".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("3".into())]);

    assert_spark_error(
        &db,
        "SELECT x, y + sum(x) FROM VALUES (1, 2) t(x, y) GROUP BY ALL",
        true,
        "MISSING_AGGREGATION",
        "42803",
    );

    // 4. QUALIFY duplicate SELECT alias ambiguity & post-GROUP BY ungrouped input shadowing
    assert_spark_error(
        &db,
        "SELECT 1 AS a, 2 AS a, row_number() OVER (ORDER BY x) AS rn FROM VALUES (1) t(x) QUALIFY a = 1",
        true,
        "AMBIGUOUS_REFERENCE",
        "42704",
    );
    assert_spark_error(
        &db,
        "SELECT count(*) AS x, y FROM VALUES (1, 10) t(x, y) GROUP BY y \
         QUALIFY row_number() OVER (ORDER BY y) = 1 AND x = 1",
        true,
        "UNRESOLVED_COLUMN.WITH_SUGGESTION",
        "42703",
    );
    let b = eval_embedded(
        &db,
        "SELECT count(*) AS z, y FROM VALUES (1, 10) t(x, y) GROUP BY y \
         QUALIFY row_number() OVER (ORDER BY y) = 1 AND z = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("10".into())]);

    // 5. ANSI TRY_* arithmetic: try_divide('bad', NULL) & try_mod
    assert_spark_error(
        &db,
        "SELECT try_divide('bad', NULL)",
        true,
        "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
        "42K09",
    );
    assert_eq!(
        col_str(&eval_embedded(&db, "SELECT try_divide('bad', NULL)", false), 0),
        vec![None]
    );
    assert_spark_error(
        &db,
        "SELECT try_mod('4', '3')",
        true,
        "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
        "42K09",
    );
    let b_leg = eval_embedded(&db, "SELECT try_mod('4', '3')", false);
    assert_eq!(col_str(&b_leg, 0), vec![Some("1.0".into())]);
    let b_ansi = eval_embedded(&db, "SELECT try_mod('4', 3), try_mod('4', 0)", true);
    assert_eq!(col_str(&b_ansi, 0), vec![Some("1".into())]);
    assert_eq!(col_str(&b_ansi, 1), vec![None]);

    // 6. parse_url, locate, url_decode, isunknown, all.e3, Unicode decimal digits
    let b = eval_embedded(
        &db,
        "SELECT parse_url('http://a_b.com/', 'HOST'), \
                parse_url('http://a/?axb=1&a.b=2', 'QUERY', 'a.b'), \
                locate(NULL, 'abc', NULL), \
                locate(CAST(1 DIV 0 AS STRING), 'abc', NULL), \
                hex(url_decode('%ED%A0%80')), \
                length(url_decode('%ED%A0%80')), \
                try_cast('١٢.٥' AS DECIMAL(3, 1))",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("EFBFBD".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("12.5".into())]);

    assert_spark_error(
        &db,
        "SELECT parse_url('http://[bad]/', 'HOST')",
        true,
        "INVALID_URL",
        "22P02",
    );
    assert_eq!(
        col_str(&eval_embedded(&db, "SELECT parse_url('http://[bad]/', 'HOST')", false), 0),
        vec![None]
    );
    assert_spark_error(
        &db,
        "SELECT isunknown(true)",
        true,
        "UNRESOLVED_ROUTINE",
        "42883",
    );
    let b = eval_embedded(&db, "SELECT all.e3 FROM VALUES (1) all(e3)", true);
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
}

#[test]
fn wave2_review_round3_regressions() {
    let db = open_embedded_db();

    // 1. Regex Round 3 fixes:
    //    - Named group under (?i), (?x)\Qa b\E, a*\Qx\E+
    //    - ASCII (?i) fail-closed on mixed ranges, \x/\u, \p{Lower}/\p{Lu}; [a-Z] -> INVALID_PATTERN
    //    - (?m) non-(?d) with \r, (?m)^ with trailing \n, CRLF + empty match, \S + U+2028,
    //      character class range spanning line terminators, non-BMP empty match stepping
    let b = eval_embedded(
        &db,
        "SELECT rlike('a', '(?i)(?<word>a)'), \
                rlike('ax', 'a*\\\\Qx\\\\E+')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("true".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("true".into())]);
    for sql in [
        "SELECT rlike('ab', '(?x)\\\\Qa b\\\\E')",
        "SELECT rlike('a b', '(?x)\\\\Qa b\\\\E')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    assert_spark_error(
        &db,
        "SELECT rlike('a', '(?i)[a-Z]')",
        true,
        "INVALID_PARAMETER_VALUE.PATTERN",
        "22023",
    );

    for sql in [
        "SELECT rlike('_', '(?i)[A-z]')",
        "SELECT rlike('b', '(?i)[!-a]')",
        "SELECT rlike('a', '(?i)\\\\x41')",
        "SELECT rlike('a', '(?i)\\\\u0041')",
        "SELECT rlike('A', '(?i)\\\\p{Lower}')",
        "SELECT rlike('a', '(?i)\\\\p{Lu}')",
        "SELECT rlike('x\\r', '(?m)x$')",
        "SELECT rlike('a\\rb', '(?m)a$')",
        "SELECT regexp_count('a\\n', '(?m)^')",
        "SELECT regexp_replace('a\\n', '(?m)^', 'X')",
        "SELECT regexp_count('abc\\r\\n', 'abc$|x*')",
        "SELECT regexp_count('😀', 'a*')",
        "SELECT regexp_replace('😀', 'a*', 'X')",
        "SELECT regexp_extract('a\u{2028}', '\\\\S+$', 0)",
        "SELECT regexp_extract('a\\n', '[\\t-~]+$', 0)",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // 2. Datetime Round 3 fixes:
    //    - VV rejects +0800 and +08, accepts +08:00 / +08:00:00 / Z / UTC
    //    - Year EXCEEDS_PAD rejects +20240102 (yyyyMMdd) and 10000-01-01 (yyyy-MM-dd)
    //    - Single-letter H allows leading zeros (00123 with Hmm -> 01:23)
    //    - unix_timestamp(TIMESTAMP/DATE, NULL) ignores NULL format
    //    - ParseDtPatternPayload 4000-dash fits under 4096 bytes; 5000-dash fails closed U-datetime-pattern
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-01+0800', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01+08', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01+08:00', 'yyyy-MM-ddVV'), \
                try_to_timestamp('+20240102', 'yyyyMMdd'), \
                try_to_timestamp('10000-01-01', 'yyyy-MM-dd'), \
                try_to_timestamp('2024-01-02 00123', 'yyyy-MM-dd Hmm'), \
                unix_timestamp(TIMESTAMP '1969-12-31 23:59:58.500', NULL), \
                unix_timestamp(DATE '2024-01-02', NULL)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![None]);
    assert_eq!(col_str(&b, 2), vec![Some("2023-12-31T16:00:00Z".into())]);
    assert_eq!(col_str(&b, 3), vec![None]);
    assert_eq!(col_str(&b, 4), vec![None]);
    assert_eq!(col_str(&b, 5), vec![Some("2024-01-02T01:23:00Z".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("-1".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("1704153600".into())]);

    let d4000 = "-".repeat(4_000);
    let b4000 = eval_embedded(
        &db,
        &format!("SELECT try_to_timestamp('{d4000}', '{d4000}')"),
        true,
    );
    assert_eq!(col_str(&b4000, 0), vec![Some("1970-01-01T00:00:00Z".into())]);

    // Serialized JSON payload > 4096 bytes while raw pattern <= 4096 bytes fails closed cleanly.
    let d4050 = "-".repeat(4_050);
    assert_rejection(
        &db,
        &format!("SELECT try_to_timestamp('{d4050}', '{d4050}')"),
        true,
        "U-datetime-pattern",
    );
    let d4080 = "-".repeat(4_080);
    assert_rejection(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{d4080}')"),
        true,
        "U-datetime-pattern",
    );

    // 3. QUALIFY & GROUP BY ALL Round 3 fixes:
    let b = eval_embedded(
        &db,
        "SELECT count(*) AS x, y, row_number() OVER (ORDER BY y) AS rn \
         FROM VALUES (1, 10) t(x, y) GROUP BY y QUALIFY x = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("10".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("1".into())]);

    assert_spark_error(
        &db,
        "SELECT count(*) AS y, row_number() OVER (ORDER BY y) AS rn \
         FROM VALUES (1, 10) t(x, y) GROUP BY y QUALIFY y = 10",
        true,
        "AMBIGUOUS_REFERENCE",
        "42704",
    );
    assert_spark_error(
        &db,
        "SELECT 0 AS x, row_number() OVER (ORDER BY x) AS rn \
         FROM VALUES (1), (2) t(x) QUALIFY x = 1",
        true,
        "AMBIGUOUS_REFERENCE",
        "42704",
    );
    assert_spark_error(
        &db,
        "SELECT count(*) AS a FROM VALUES (1, 10) t(x, y) GROUP BY y \
         QUALIFY row_number() OVER (ORDER BY y) = 1 AND x = 1",
        true,
        "UNRESOLVED_COLUMN.WITH_SUGGESTION",
        "42703",
    );
    assert_spark_error(
        &db,
        "SELECT sum(x) OVER () FROM VALUES (1), (2) t(x) GROUP BY ALL",
        true,
        "MISSING_GROUP_BY",
        "42803",
    );

    // 4. ANSI try_divide String + Integral promotion:
    let b_ansi = eval_embedded(
        &db,
        "SELECT try_divide('3.5', 2), try_divide(10, '2.5'), try_divide('1e1', 2)",
        true,
    );
    assert_eq!(col_str(&b_ansi, 0), vec![None]);
    assert_eq!(col_str(&b_ansi, 1), vec![None]);
    assert_eq!(col_str(&b_ansi, 2), vec![None]);

    let b_leg = eval_embedded(
        &db,
        "SELECT try_divide('3.5', 2), try_divide(10, '2.5'), try_divide('1e1', 2)",
        false,
    );
    assert_eq!(col_str(&b_leg, 0), vec![Some("1.75".into())]);
    assert_eq!(col_str(&b_leg, 1), vec![Some("4.0".into())]);
    assert_eq!(col_str(&b_leg, 2), vec![Some("5.0".into())]);

    // 5. parse_url QUERY regex & HOST validation & url_decode truncated surrogate:
    let b = eval_embedded(
        &db,
        "SELECT parse_url('http://a/?q=42', 'QUERY', 'q|z'), \
                parse_url('http://a/?axb=1&a.b=2', 'QUERY', 'a.b'), \
                parse_url('http://a/?é=1', 'QUERY', '\\\\w'), \
                parse_url('http://example.com./', 'HOST'), \
                parse_url('http://123/', 'HOST'), \
                parse_url('http://123.456/', 'HOST'), \
                parse_url('http://012.0.0.1/', 'HOST'), \
                parse_url('http://[fe80::1%25en0]/', 'HOST'), \
                hex(url_decode('%ED%A0'))",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 2), vec![None]);
    assert_eq!(col_str(&b, 3), vec![Some("example.com.".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("123".into())]);
    assert_eq!(col_str(&b, 5), vec![None]);
    assert_eq!(col_str(&b, 6), vec![Some("012.0.0.1".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("[fe80::1%25en0]".into())]);
    assert_eq!(col_str(&b, 8), vec![Some("EFBFBD".into())]);

    assert_rejection(&db, "SELECT parse_url('http://a/?q=42', 'QUERY', '(?=q)q')", true, "U-regexp");
    let bad_pat_err = eval_embedded_result(&db, "SELECT parse_url('http://a/?q=42', 'QUERY', '[')", true)
        .err()
        .expect("invalid parse_url QUERY regex must fail");
    assert_eq!(
        crate::errors::decode_error_reason(&bad_pat_err),
        "java.lang.IllegalArgumentException",
        "expected ErrorInfo.reason == java.lang.IllegalArgumentException, got: {bad_pat_err}"
    );

    // 6. locate pos -> substr -> str evaluation order (non-literal NULL pos):
    let b = eval_embedded(
        &db,
        "SELECT locate(CAST(1 DIV d AS STRING), 'abc', p) \
         FROM VALUES (0, CAST(NULL AS INT)), (1, 1) t(d, p)",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into()), Some("0".into())]);

    // 7. Remaining P2s: regexp_replace foldable pos (octet_length, bit_length),
    //    BMP-only Nd digits, all.e3 in non-leading positions & with whitespace:
    let b = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', octet_length('ab')), \
                regexp_replace('aaa', 'a', 'X', bit_length('a')), \
                try_cast('𝟙𝟚.𝟝' AS DECIMAL(3, 1))",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("aaa".into())]);
    assert_eq!(col_str(&b, 2), vec![None]);

    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', octet_length(''))",
        true,
        "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE",
        "42K09",
    );

    let b = eval_embedded(&db, "SELECT 1, all.e3 FROM VALUES (1) all(e3)", true);
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);

    let b = eval_embedded(&db, "SELECT all .e3 FROM VALUES (1) all(e3)", true);
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
}

#[test]
fn wave2_review_round4_regressions() {
    let db = open_embedded_db();

    // P1-1: ASCII `\b` works identically to JDK 17; non-ASCII `\b`/`\B` fails closed U-regexp;
    // parse_url missing group 2 fails closed U-regexp.
    let b = eval_embedded(
        &db,
        "SELECT rlike('a_b', '\\\\ba\\\\b'), rlike('a b', '\\\\ba\\\\b')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("false".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("true".into())]);
    assert_rejection(&db, "SELECT rlike('é', '\\\\bé')", true, "U-regexp");
    assert_rejection(&db, "SELECT parse_url('http://a/?é=42', 'QUERY', '\\\\bé')", true, "U-regexp");
    assert_rejection(&db, "SELECT parse_url('http://a/?q=42', 'QUERY', '(?x)q#')", true, "U-regexp");

    // P1-2: IPv6 scope validation matching JDK 17 java.net.URI
    let b = eval_embedded(
        &db,
        "SELECT parse_url('http://[fe80::1%eth0]/', 'HOST'), \
                parse_url('http://[fe80::1%25en0]/', 'HOST'), \
                parse_url('http://[fe80::1%a_b.1]/', 'HOST')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("[fe80::1%eth0]".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("[fe80::1%25en0]".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("[fe80::1%a_b.1]".into())]);

    for bad_url in [
        "http://[fe80::1%25eth-0]/",
        "http://[fe80::1%25a!]/",
        "http://[fe80::1%a:b]/",
        "http://[fe80::1%]/",
    ] {
        let sql = format!("SELECT parse_url('{bad_url}', 'HOST')");
        assert_spark_error(&db, &sql, true, "INVALID_URL", "22P02");
        assert_eq!(col_str(&eval_embedded(&db, &sql, false), 0), vec![None]);
    }

    // P1-3: regexp_replace position coercion (ANSI & legacy)
    let b_ansi = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', 2.9), \
                regexp_replace('aaa', 'a', 'X', CAST(2.9 AS DOUBLE)), \
                regexp_replace('aaa', 'a', 'X', '2')",
        true,
    );
    assert_eq!(col_str(&b_ansi, 0), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b_ansi, 1), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b_ansi, 2), vec![Some("aXX".into())]);

    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', '\u{00A0}2\u{00A0}')",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', 4294967298L)",
        true,
        "CAST_OVERFLOW",
        "22003",
    );
    let b_leg = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', '\u{00A0}2\u{00A0}'), \
                regexp_replace('aaa', 'a', 'X', 4294967298L), \
                regexp_replace('aaa', 'a', 'X', 2.9)",
        false,
    );
    assert_eq!(col_str(&b_leg, 0), vec![None]);
    assert_eq!(col_str(&b_leg, 1), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b_leg, 2), vec![Some("aXX".into())]);

    // P1-4: Java named capture group name validation
    assert_spark_error(
        &db,
        "SELECT rlike('a', '(?i)(?<a_b>a)')",
        true,
        "INVALID_PARAMETER_VALUE.PATTERN",
        "22023",
    );
    assert_spark_error(
        &db,
        "SELECT rlike('a', '(?<1a>a)')",
        true,
        "INVALID_PARAMETER_VALUE.PATTERN",
        "22023",
    );

    // P1-5: Regex anchors, (?x) comments mode, escaped left-endpoint range
    for sql in [
        "SELECT rlike(' ', '(?x)[\\\\Qa b\\\\E]')",
        "SELECT regexp_count('', '(?m)^')",
        "SELECT rlike('', '(?m)^')",
        "SELECT rlike('a\\r\\n', 'a\\\\z|b$')",
        "SELECT rlike('b', '(?i)[\\\\!-a]')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // P1-6: Strict VV zone parser & year -0000 / SignStyle.NORMAL
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-01UTC+0800', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01UTC+08', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01GMT+0800', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01PST', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01UTC+08:00', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01GMT+08:00', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01UT+08:00', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01America/Los_Angeles', 'yyyy-MM-ddVV'), \
                try_to_timestamp('-0000-01-01', 'yyyy-MM-dd'), \
                try_to_timestamp('+2024-01-01', 'yyy-MM-dd'), \
                try_to_timestamp('+2024-01-01', 'y-MM-dd')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![None]);
    assert_eq!(col_str(&b, 2), vec![None]);
    assert_eq!(col_str(&b, 3), vec![None]);
    assert_eq!(col_str(&b, 4), vec![Some("2023-12-31T16:00:00Z".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("2023-12-31T16:00:00Z".into())]);
    assert_eq!(col_str(&b, 6), vec![Some("2023-12-31T16:00:00Z".into())]);
    assert_eq!(col_str(&b, 7), vec![Some("2024-01-01T08:00:00Z".into())]);
    assert_eq!(col_str(&b, 8), vec![None]);
    assert_eq!(col_str(&b, 9), vec![None]);
    assert_eq!(col_str(&b, 10), vec![None]);

    // P2-7: QUALIFY window-retained attribute scope
    let b = eval_embedded(
        &db,
        "SELECT 0 AS x, row_number() OVER (ORDER BY y) AS rn \
         FROM VALUES (1, 10) t(x, y) QUALIFY x = 0",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);

    let b = eval_embedded(
        &db,
        "SELECT count(*) AS y, row_number() OVER (ORDER BY x) AS rn \
         FROM VALUES (1, 10) t(x, y) GROUP BY x, y QUALIFY y = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);

    // P2-8: Raw datetime pattern > 4096 bytes returns U-datetime-pattern (not INVALID_DATETIME_PATTERN)
    let d5000 = "-".repeat(5_000);
    assert_rejection(
        &db,
        &format!("SELECT try_to_timestamp('{d5000}', '{d5000}')"),
        true,
        "U-datetime-pattern",
    );
    assert_rejection(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{d5000}')"),
        true,
        "U-datetime-pattern",
    );
}

#[test]
fn wave2_review_round5_regressions() {
    let db = open_embedded_db();

    // P1-1: `\b`/`\B` on non-ASCII (e.g. U+203F `‿`) fails closed cleanly with U-regexp
    for sql in [
        "SELECT rlike('‿', '\\\\b')",
        "SELECT rlike('‿', '\\\\B')",
        "SELECT parse_url('http://a/?‿=42', 'QUERY', '\\\\b‿')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // P1-2: IPv6 `%scope` exemption restricted strictly to authority host (not query/fragment)
    assert_spark_error(
        &db,
        "SELECT parse_url('http://a/?q=[%zz]', 'QUERY')",
        true,
        "INVALID_URL",
        "22P02",
    );
    assert_eq!(
        col_str(&eval_embedded(&db, "SELECT parse_url('http://a/?q=[%zz]', 'QUERY')", false), 0),
        vec![None]
    );
    assert_eq!(
        col_str(&eval_embedded(&db, "SELECT parse_url('http://a/?q=[1]', 'QUERY')", true), 0),
        vec![Some("q=[1]".into())]
    );

    // P1-3: regexp_replace position uses exact Spark UTF8String.toInt / CAST(... AS INT)
    let b_leg = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', '2.9'), \
                regexp_replace('aaa', 'a', 'X', '2.'), \
                regexp_replace('aaa', 'a', 'X', '\x7f2\x7f'), \
                regexp_replace('aaa', 'a', 'X', CAST('Infinity' AS DOUBLE))",
        false,
    );
    assert_eq!(col_str(&b_leg, 0), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b_leg, 1), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b_leg, 2), vec![Some("aXX".into())]);
    assert_eq!(col_str(&b_leg, 3), vec![Some("aaa".into())]);

    let b_ansi = eval_embedded(&db, "SELECT regexp_replace('aaa', 'a', 'X', '\x7f2\x7f')", true);
    assert_eq!(col_str(&b_ansi, 0), vec![Some("aXX".into())]);

    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', '2.9')",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('NaN' AS DOUBLE))",
        true,
        "CAST_OVERFLOW",
        "22003",
    );
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('Infinity' AS DOUBLE))",
        true,
        "CAST_OVERFLOW",
        "22003",
    );
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('NaN' AS DOUBLE))",
        false,
        "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE",
        "42K09",
    );

    // P1-4: `\Q...\E` inside `[...]` under ASCII `(?i)` fails closed with U-regexp
    for sql in [
        "SELECT rlike('_', '(?i)[\\\\Qa\\\\E-z]')",
        "SELECT rlike('b', '(?i)[\\\\Q!\\\\E-a]')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // P1-5: Exact JDK 17 `ZoneId.of` non-slash IDs accepted in `VV`, while legacy SHORT_IDS rejected
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-01CET', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01Japan', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01PST8PDT', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01EST', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01HST', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01MST', 'yyyy-MM-ddVV')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2023-12-31T23:00:00Z".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2023-12-31T15:00:00Z".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-01-01T08:00:00Z".into())]);
    assert_eq!(col_str(&b, 3), vec![None]);
    assert_eq!(col_str(&b, 4), vec![None]);
    assert_eq!(col_str(&b, 5), vec![None]);

    // P1-6: QUALIFY duplicate input ambiguity & compound window expressions (`x + 1`)
    assert_spark_error(
        &db,
        "SELECT row_number() OVER (ORDER BY y) AS rn FROM VALUES (1, 2, 3) t(x, x, y) QUALIFY x = 1",
        true,
        "AMBIGUOUS_REFERENCE",
        "42704",
    );
    let b = eval_embedded(
        &db,
        "SELECT 0 AS x, row_number() OVER (ORDER BY x + 1) AS rn \
         FROM VALUES (1, 10) t(x, y) QUALIFY x = 0",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);

    let b = eval_embedded(
        &db,
        "SELECT count(*) AS y, row_number() OVER (ORDER BY y + 1) AS rn \
         FROM VALUES (1, 10) t(x, y) GROUP BY y QUALIFY y = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("1".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);

    // P2-7: `(?x)` comments mode fails closed with U-regexp (including named groups)
    for sql in [
        "SELECT rlike('a', '(?x)(?<a b>a)')",
        "SELECT rlike('a', '(?x)(?<a\\tb>a)')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // P2-8: Balanced deep nesting + over-length returns U-datetime-pattern (not INVALID_DATETIME_PATTERN)
    let deep_balanced = "[".repeat(33) + &"-".repeat(5_000) + &"]".repeat(33);
    assert_rejection(
        &db,
        &format!("SELECT try_to_timestamp('{d}', '{deep_balanced}')", d = "-".repeat(5_000)),
        true,
        "U-datetime-pattern",
    );
    assert_rejection(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{deep_balanced}')"),
        true,
        "U-datetime-pattern",
    );
}

#[test]
fn wave2_review_round6_regressions() {
    let db = open_embedded_db();

    // P1-1: Fail closed with U-regexp on comments mode `(?x)` across all shapes
    for sql in [
        "SELECT rlike(' ', '(?x)(?<a b>\\\\s)')",
        "SELECT rlike('_', '(?ix)(?<a b>[a - z])')",
        "SELECT rlike('‿', '(?x)(?<a b>.)#skip\\r\\\\b\\n')",
        "SELECT rlike('a', '(?x)a # comment')",
    ] {
        assert_rejection(&db, sql, true, "U-regexp");
    }

    // P1-2: Float/Double string-literal fold uses Java trim (<= 0x20 ONLY, NEVER 0x7F DEL)
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('\x7fInfinity\x7f' AS DOUBLE))",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('\x7fInfinity\x7f' AS FLOAT))",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    let b = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('\x7fInfinity\x7f' AS DOUBLE)), \
                regexp_replace('aaa', 'a', 'X', CAST(' 2.9 ' AS DOUBLE))",
        false,
    );
    assert_eq!(col_str(&b, 0), vec![None]);
    assert_eq!(col_str(&b, 1), vec![Some("aXX".into())]);
    let b = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST(' 2.9 ' AS DOUBLE))",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("aXX".into())]);

    // P1-3: Case-insensitive `VV` zone matching (while still rejecting SHORT_IDS and ROC)
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-01cet', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01JAPAN', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01america/los_angeles', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01utc+08:00', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01gmt+08:00', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01z', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01ROC', 'yyyy-MM-ddVV'), \
                try_to_timestamp('2024-01-01pst', 'yyyy-MM-ddVV')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2023-12-31T23:00:00Z".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2023-12-31T15:00:00Z".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-01-01T08:00:00Z".into())]);
    assert_eq!(col_str(&b, 3), vec![Some("2023-12-31T16:00:00Z".into())]);
    assert_eq!(col_str(&b, 4), vec![Some("2023-12-31T16:00:00Z".into())]);
    assert_eq!(col_str(&b, 5), vec![Some("2024-01-01T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 6), vec![None]);
    assert_eq!(col_str(&b, 7), vec![None]);

    // P1-4: QUALIFY post-window SELECT refs (ambiguous) vs sibling non-window refs (unambiguous)
    // and qualified input lookup (`t.x`) even when shadowed by unqualified alias `0 AS x`.
    assert_spark_error(
        &db,
        "SELECT 0 AS x, row_number() OVER (ORDER BY x + 1) + t.x AS rn \
         FROM VALUES (1) t(x) QUALIFY x = 0",
        true,
        "AMBIGUOUS_REFERENCE",
        "42704",
    );
    let b = eval_embedded(
        &db,
        "SELECT 0 AS x, row_number() OVER (ORDER BY x + 1) + t.x AS rn \
         FROM VALUES (1) t(x) QUALIFY t.x = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2".into())]);

    let b = eval_embedded(
        &db,
        "SELECT 0 AS x, row_number() OVER (ORDER BY x + 1) AS rn \
         FROM VALUES (1) t(x) QUALIFY t.x = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("1".into())]);

    let b = eval_embedded(
        &db,
        "SELECT 0 AS x, t.x + 1 AS y, row_number() OVER (ORDER BY t.z) AS rn \
         FROM VALUES (1, 2) t(x, z) QUALIFY x = 0",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("1".into())]);

    let b = eval_embedded(
        &db,
        "SELECT 0 AS x, t.x + 1 AS y, row_number() OVER (ORDER BY t.z) AS rn \
         FROM VALUES (1, 2) t(x, z) QUALIFY t.x = 1",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("0".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("1".into())]);

    // P2-5: Auto-closing unclosed `[` vs stray `]` in datetime pattern scanner
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-02', 'yyyy-MM-dd[---')",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02T00:00:00Z".into())]);

    let unclosed_5000 = "[".to_string() + &"-".repeat(5_000);
    assert_rejection(
        &db,
        &format!("SELECT try_to_timestamp('---', '{unclosed_5000}')"),
        true,
        "U-datetime-pattern",
    );
    let stray_close_5000 = "]".to_string() + &"-".repeat(5_000);
    assert_spark_error(
        &db,
        &format!("SELECT try_to_timestamp('---', '{stray_close_5000}')"),
        true,
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
        "42K0B",
    );
    let stray_close_q_5000 = "]".to_string() + &"Q".repeat(5_000);
    assert_spark_error(
        &db,
        &format!("SELECT try_to_timestamp('---', '{stray_close_q_5000}')"),
        true,
        "INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER",
        "22007",
    );
    assert_spark_error(
        &db,
        &format!("SELECT date_format(DATE '2024-01-01', '{stray_close_q_5000}')"),
        true,
        "INVALID_DATETIME_PATTERN.LENGTH",
        "22007",
    );
    let unclosed_quote_5000 = "['".to_string() + &"-".repeat(5_000);
    assert_spark_error(
        &db,
        &format!("SELECT try_to_timestamp('---', \"{unclosed_quote_5000}\")"),
        true,
        "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
        "22007",
    );
}

#[test]
fn wave2_review_round7_regressions() {
    let db = open_embedded_db();

    // P1-1: Exact-case `+NaN` and `-NaN` fold to NaN in Float/Double string literals (matching
    // Spark's CastUtils), while wrong-case `+nan` remains invalid.
    for sql in [
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('+NaN' AS DOUBLE))",
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('-NaN' AS DOUBLE))",
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('+NaN' AS FLOAT))",
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('-NaN' AS FLOAT))",
    ] {
        assert_spark_error(&db, sql, true, "CAST_OVERFLOW", "22003");
        assert_spark_error(&db, sql, false, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09");
    }
    assert_spark_error(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('+nan' AS DOUBLE))",
        true,
        "CAST_INVALID_INPUT",
        "22018",
    );
    let b = eval_embedded(
        &db,
        "SELECT regexp_replace('aaa', 'a', 'X', CAST('+nan' AS DOUBLE))",
        false,
    );
    assert_eq!(col_str(&b, 0), vec![None]);

    // P1-2: Case-insensitive `PatternElem::Literal` matching (ASCII + Unicode, including inside
    // auto-closed optional `[` sections).
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-02t03:04:05', \"yyyy-MM-dd['T'HH:mm:ss\"), \
                try_to_timestamp('2024-01-02abc', \"yyyy-MM-dd'ABC'\"), \
                try_to_timestamp('2024-01-02é', \"yyyy-MM-dd'É'\")",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02T03:04:05Z".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2024-01-02T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-01-02T00:00:00Z".into())]);

    // P2-4: Over-length pattern error classification matches Spark `convertIncompatiblePattern`
    // before length/depth caps.
    let stray_g_5000 = "]".to_string() + &"g".repeat(5_000);
    assert_spark_error(
        &db,
        &format!("SELECT try_to_timestamp('---', '{stray_g_5000}')"),
        true,
        "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
        "22007",
    );
    let stray_y_5000 = "]".to_string() + &"Y".repeat(5_000);
    assert_spark_error(
        &db,
        &format!("SELECT try_to_timestamp('---', '{stray_y_5000}')"),
        true,
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
        "42K0B",
    );
}

#[test]
fn wave2_review_round8_regressions() {
    let db = open_embedded_db();

    // P1-1: Truncated `PatternError` inside deferred `DateFormatPayload` stays well below 4096B
    // even for 4060-4096B invalid patterns or heavily JSON-escaped patterns (`"`).
    let g4095 = "]".to_string() + &"g".repeat(4_095);
    assert_spark_error(
        &db,
        &format!("SELECT date_format(DATE '2024-01-02', '{g4095}')"),
        true,
        "INVALID_DATETIME_PATTERN.WITH_SUGGESTION",
        "22007",
    );
    let a4060 = "A".to_string() + &"-".repeat(4_060);
    assert_spark_error(
        &db,
        &format!("SELECT date_format(DATE '2024-01-02', '{a4060}')"),
        true,
        "INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER",
        "22007",
    );
    let quotes_2100 = "A".to_string() + &"\"".repeat(2_100);
    assert_spark_error(
        &db,
        &format!("SELECT date_format(DATE '2024-01-02', '{quotes_2100}')"),
        true,
        "INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER",
        "22007",
    );

    // P1-2: Exact JDK 17 single-char `charEqualsIgnoreCase` for `PatternElem::Literal`:
    // `'K'` / `'k'` matches U+212A `'K'`, while ligatures U+FB05 `'ﬅ'` and U+FB06 `'ﬆ'` do NOT match.
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-02\u{212a}', \"yyyy-MM-dd'K'\"), \
                try_to_timestamp('2024-01-02\u{212a}', \"yyyy-MM-dd'k'\"), \
                try_to_timestamp('2024-01-02\u{fb05}', \"yyyy-MM-dd'\u{fb06}'\"), \
                try_to_timestamp('2024-01-02\u{00df}', \"yyyy-MM-dd'SS'\")",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2024-01-02T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 2), vec![None]);
    assert_eq!(col_str(&b, 3), vec![None]);

    // P2-3: Spark 3-pass priority within unquoted segments (week-based before illegal before length)
    let ay_5000 = "]AY".to_string() + &"-".repeat(5_000);
    assert_spark_error(
        &db,
        &format!("SELECT try_to_timestamp('---', '{ay_5000}')"),
        true,
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN",
        "42K0B",
    );
    assert_spark_error(
        &db,
        "SELECT date_format(DATE '2024-01-02', 'A Y')",
        true,
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN",
        "42K0B",
    );

    // Round 9 P1: JDK 17 exact BMP case mapping (`'i'` <-> `'\u{0130}'` 'İ', Greek `\u{1F80}` <-> `\u{1F88}`)
    let b = eval_embedded(
        &db,
        "SELECT try_to_timestamp('2024-01-02\u{0130}', \"yyyy-MM-dd'i'\"), \
                try_to_timestamp('2024-01-02i', \"yyyy-MM-dd'\u{0130}'\"), \
                try_to_timestamp('2024-01-02\u{1f80}', \"yyyy-MM-dd'\u{1f88}'\")",
        true,
    );
    assert_eq!(col_str(&b, 0), vec![Some("2024-01-02T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 1), vec![Some("2024-01-02T00:00:00Z".into())]);
    assert_eq!(col_str(&b, 2), vec![Some("2024-01-02T00:00:00Z".into())]);

    // Round 9 P2: Spark 4.3.0 exact length-check order reports `QQQQQ` before `GGGGG`
    for sql in [
        "SELECT date_format(DATE '2024-01-02', 'QQQQQGGGGG')",
        "SELECT date_format(DATE '2024-01-02', 'GGGGGQQQQQ')",
    ] {
        assert_spark_error(&db, sql, true, "INVALID_DATETIME_PATTERN.LENGTH", "22007");
        let Err(err) = eval_embedded_result(&db, sql, true) else {
            panic!("expected error for `{sql}`");
        };
        assert!(
            err.message().contains("QQQQQ"),
            "expected QQQQQ in error message for `{sql}`, got: {}",
            err.message()
        );
    }
}
