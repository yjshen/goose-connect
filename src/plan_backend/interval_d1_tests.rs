//! Track D Batch D1 verification suite:
//! - Full Spark 4.3.0 ANSI `INTERVAL` SQL literal parsing (all 13 qualifiers, single-unit,
//!   unit-to-unit, multi-unit, typed string, signed prefixes, `i32::MIN`/`i64::MIN` boundaries,
//!   exact Spark parse & type-mismatch errors, and deferred Batch D2 `UNIMPLEMENTED` guards).
//! - Constructors (`make_ym_interval`, `make_dt_interval`), unary `+`/`-`, same-family
//!   comparisons (`=`, `!=`, `<=>`, `<`, `<=`, `>`, `>=`, `IN`, `BETWEEN`, `GREATEST`, `LEAST`),
//!   `COALESCE`/`CASE`/`IF`, qualifier truncation casts, string <-> interval casts (`CAST` &
//!   `TRY_CAST`), and relational ops (`ORDER BY`, `GROUP BY`, `DISTINCT`, `MIN`, `MAX`, `COUNT`,
//!   `FIRST`, `LAST`, `JOIN`, `UNION`, `INTERSECT`, `EXCEPT`).
//! - Verified across Embedded, real 2-worker `DistributedCluster` multi-file Parquet scans
//!   (asserting `routing_mode == "DistributedCluster"` and 2 distinct active workers with
//!   `input_rows > 0`), AND live PySpark 4.3.0 Connect E2E (`_to_table()` raw Arrow comparison).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{DurationMicrosecondType, IntervalYearMonthType};
use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;
use serde_json::Value;
use tonic::Code;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::ir::{DataType as T, DayTimeField as DT, Node, Plan, RawScan, YearMonthField as YM};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-interval-d1-{prefix}-{}-{}",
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
        for worker_name in ["interval_d1_w1", "interval_d1_w2"] {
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

#[allow(clippy::too_many_arguments)]
fn write_interval_parquet(
    path: &Path,
    ids: &[i32],
    grps: &[i32],
    years: &[Option<i32>],
    months: &[Option<i32>],
    days: &[Option<i32>],
    hours: &[Option<i32>],
    mins: &[Option<i32>],
    secs: &[Option<&str>],
    ym_strs: &[Option<&str>],
    dt_strs: &[Option<&str>],
) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int32, false),
        ArrowField::new("grp", ArrowType::Int32, false),
        ArrowField::new("yr", ArrowType::Int32, true),
        ArrowField::new("mo", ArrowType::Int32, true),
        ArrowField::new("dy", ArrowType::Int32, true),
        ArrowField::new("hr", ArrowType::Int32, true),
        ArrowField::new("mn", ArrowType::Int32, true),
        ArrowField::new("sc", ArrowType::Utf8, true),
        ArrowField::new("ym_s", ArrowType::Utf8, true),
        ArrowField::new("dt_s", ArrowType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(grps.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(years.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(months.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(days.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(hours.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(mins.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(secs.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(ym_strs.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(dt_strs.to_vec())) as ArrayRef,
        ],
    )
    .expect("build batch");
    let file = File::create(path).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close parquet");
}

fn parquet_view(files: &[PathBuf]) -> Plan {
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

fn compile_sql_with_views(
    sql: &str,
    views: &HashMap<String, Plan>,
    conf: HashMap<String, String>,
) -> Result<CompiledPlan, tonic::Status> {
    let mut plan = crate::from_sql::parse_query(sql)?;
    inline_views(&mut plan.node, views);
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

fn run_embedded(
    db: &Arc<Database>,
    compiled: &CompiledPlan,
) -> Result<Vec<RecordBatch>, String> {
    let sess = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&sess, &compiled.envelope).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(raw.len());
    for batch in raw {
        out.push(crate::spark_batch(batch, &compiled.schema).map_err(|e| e.to_string())?);
    }
    Ok(out)
}

fn flatten_rows_display(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.num_rows() {
            let mut row = Vec::with_capacity(b.num_columns());
            for c in 0..b.num_columns() {
                let col = b.column(c);
                if col.is_null(r) {
                    row.push("NULL".into());
                } else {
                    let s = match col.data_type() {
                        ArrowType::Int32 => col.as_primitive::<arrow_array::types::Int32Type>().value(r).to_string(),
                        ArrowType::Int64 => col.as_primitive::<arrow_array::types::Int64Type>().value(r).to_string(),
                        ArrowType::Boolean => col.as_boolean().value(r).to_string(),
                        ArrowType::Utf8 => col.as_string::<i32>().value(r).to_owned(),
                        ArrowType::Interval(arrow_schema::IntervalUnit::YearMonth) => {
                            format!("ym:{}", col.as_primitive::<IntervalYearMonthType>().value(r))
                        }
                        ArrowType::Duration(arrow_schema::TimeUnit::Microsecond) => {
                            format!("dt:{}", col.as_primitive::<DurationMicrosecondType>().value(r))
                        }
                        ArrowType::Date32 => {
                            let arr = col.as_primitive::<arrow_array::types::Date32Type>();
                            format!("date:{}", arr.value(r))
                        }
                        other => format!("?{other:?}"),
                    };
                    row.push(s);
                }
            }
            rows.push(row);
        }
    }
    rows
}

#[tokio::test]
async fn d1_distributed_two_worker_constructors_casts_comparisons_and_relational() {
    let dir = TempDir::new("dist-ops");
    let p0 = dir.path().join("part0.parquet");
    let p1 = dir.path().join("part1.parquet");
    write_interval_parquet(
        &p0,
        &[1, 2, 3, 4],
        &[10, 10, 20, 20],
        &[Some(1), Some(-2), None, Some(178_956_970)],
        &[Some(5), Some(-3), Some(4), Some(7)],
        &[Some(1), Some(-1), None, Some(0)],
        &[Some(2), Some(-2), Some(3), Some(24)],
        &[Some(3), Some(-3), Some(4), Some(0)],
        &[Some("4.567890"), Some("-4.567890"), Some("1.0"), Some("0.000001")],
        &[Some("1-5"), Some("-2-3"), None, Some("INTERVAL '10-0' YEAR TO MONTH")],
        &[Some("1 02:03:04.5"), Some("-1 02:03:04.5"), Some("not_valid"), Some("INTERVAL '0 24:00:00' DAY TO SECOND")],
    );
    write_interval_parquet(
        &p1,
        &[5, 6, 7, 8],
        &[10, 20, 30, 30],
        &[Some(-178_956_970), Some(0), Some(2), Some(1)],
        &[Some(-8), Some(12), Some(0), Some(0)],
        &[Some(-106_751_991), Some(2), Some(0), Some(1)],
        &[Some(-4), Some(0), Some(0), Some(0)],
        &[Some(0), Some(0), Some(60), Some(0)],
        &[Some("-54.775808"), Some("1.1234567"), Some("0"), Some("-1.1234567")],
        &[Some("-178956970-8"), Some("bad_ym"), Some("0-12_bad"), Some("1-0")],
        &[Some("-106751991 04:00:54.775808"), Some("2 00:00:00"), None, Some("1 00:00:00")],
    );

    let mut views = HashMap::new();
    views.insert("t".into(), parquet_view(&[p0, p1]));

    let db = Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let cluster = DistributedCluster::start().await;

    for ansi in ["true", "false"] {
        let mut conf = crate::default_conf();
        conf.insert("spark.sql.ansi.enabled".into(), ansi.into());

        // 1. Constructors, truncation casts, string casts, TRY_CAST, unary +/-, COALESCE, CASE, GREATEST/LEAST, comparisons
        let sql_scalar = r#"
            SELECT
                id,
                make_ym_interval(yr, mo) AS ym_full,
                CAST(make_ym_interval(yr, mo) AS INTERVAL YEAR) AS ym_trunc_y,
                CAST(make_ym_interval(yr, mo) AS STRING) AS ym_str_out,
                TRY_CAST(ym_s AS INTERVAL YEAR TO MONTH) AS ym_parsed,
                make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) AS dt_full,
                CAST(make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) AS INTERVAL DAY) AS dt_trunc_d,
                CAST(make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) AS INTERVAL DAY TO MINUTE) AS dt_trunc_dm,
                CAST(make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) AS STRING) AS dt_str_out,
                TRY_CAST(dt_s AS INTERVAL DAY TO SECOND) AS dt_parsed,
                +make_ym_interval(yr) AS ym_pos,
                CASE WHEN id != 5 THEN -make_ym_interval(yr, mo) ELSE NULL END AS ym_neg,
                CASE WHEN id != 5 THEN -make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) ELSE NULL END AS dt_neg,
                COALESCE(CAST(make_ym_interval(yr, mo) AS INTERVAL YEAR), INTERVAL '2' MONTH) AS ym_coal,
                COALESCE(CAST(make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) AS INTERVAL DAY), INTERVAL '01:30' HOUR TO MINUTE) AS dt_coal,
                GREATEST(make_ym_interval(yr, mo), INTERVAL '1' YEAR) AS ym_great,
                LEAST(make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))), INTERVAL '24' HOUR) AS dt_least,
                make_ym_interval(yr, mo) = INTERVAL '1' YEAR AS eq_1y,
                make_ym_interval(yr, mo) <=> INTERVAL '12' MONTH AS nseq_12m,
                make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) > INTERVAL '24' HOUR AS gt_24h,
                make_ym_interval(yr, mo) IN (INTERVAL '1' YEAR, INTERVAL '1-5' YEAR TO MONTH) AS in_ym,
                make_ym_interval(yr, mo) BETWEEN INTERVAL '0' MONTH AND INTERVAL '2' YEAR AS btw_ym
            FROM t
            ORDER BY id
        "#;
        let compiled = compile_sql_with_views(sql_scalar, &views, conf.clone()).expect("compile scalar");
        assert_eq!(compiled.output_fields[1].ty, T::YearMonthInterval(YM::Year, YM::Month));
        assert_eq!(compiled.output_fields[2].ty, T::YearMonthInterval(YM::Year, YM::Year));
        assert_eq!(compiled.output_fields[3].ty, T::String);
        assert_eq!(compiled.output_fields[4].ty, T::YearMonthInterval(YM::Year, YM::Month));
        assert_eq!(compiled.output_fields[5].ty, T::DayTimeInterval(DT::Day, DT::Second));
        assert_eq!(compiled.output_fields[6].ty, T::DayTimeInterval(DT::Day, DT::Day));
        assert_eq!(compiled.output_fields[7].ty, T::DayTimeInterval(DT::Day, DT::Minute));
        assert_eq!(compiled.output_fields[13].ty, T::YearMonthInterval(YM::Year, YM::Month));
        assert_eq!(compiled.output_fields[14].ty, T::DayTimeInterval(DT::Day, DT::Minute));

        let emb = run_embedded(&db, &compiled).expect("emb scalar");
        let dist = cluster
            .execute_and_assert_two_workers(&compiled, &format!("scalar ansi={ansi}"))
            .await;
        let emb_rows = flatten_rows_display(&emb);
        let dist_rows = flatten_rows_display(&dist);
        assert_eq!(emb_rows, dist_rows, "embedded != distributed for scalar ansi={ansi}");
        assert_eq!(emb_rows.len(), 8);

        // Spot-check key boundary values:
        // Row 0 (id=1): 1y 5m = 17m -> truncated to YEAR = 12m
        assert_eq!(emb_rows[0][1], "ym:17");
        assert_eq!(emb_rows[0][2], "ym:12");
        assert_eq!(emb_rows[0][3], "INTERVAL '1-5' YEAR TO MONTH");
        assert_eq!(emb_rows[0][4], "ym:17");
        // Row 1 (id=2): -2y -3m = -27m -> truncated toward zero to YEAR = -24m
        assert_eq!(emb_rows[1][1], "ym:-27");
        assert_eq!(emb_rows[1][2], "ym:-24");
        // Row 2 (id=3): NULL yr -> NULL ym_full; COALESCE falls back to 2 months; GREATEST/LEAST skip NULL!
        assert_eq!(emb_rows[2][1], "NULL");
        assert_eq!(emb_rows[2][13], "ym:2");
        assert_eq!(emb_rows[2][15], "ym:12", "GREATEST(NULL, INTERVAL '1' YEAR) must skip NULL");
        assert_eq!(
            emb_rows[2][16],
            format!("dt:{}", 24_i64 * 3_600_000_000),
            "LEAST(NULL, INTERVAL '24' HOUR) must skip NULL"
        );
        // Row 3 (id=4): MAX YM 178956970y 7m = i32::MAX
        assert_eq!(emb_rows[3][1], format!("ym:{}", i32::MAX));
        // Row 4 (id=5): MIN YM = i32::MIN -> truncated to YEAR = -2147483640 (no overflow!)
        assert_eq!(emb_rows[4][1], format!("ym:{}", i32::MIN));
        assert_eq!(emb_rows[4][2], "ym:-2147483640");
        // Row 4 (id=5): MIN DT = i64::MIN -> truncated to DAY = -106751991 * 86_400_000_000
        assert_eq!(emb_rows[4][5], format!("dt:{}", i64::MIN));
        assert_eq!(emb_rows[4][6], format!("dt:{}", -106_751_991_i64 * 86_400_000_000));
        // Row 5 (id=6): make_dt_interval(2, 0, 0, 1.1234567) -> HALF_UP rounds to .123457; bad_ym TRY_CAST -> NULL
        assert_eq!(emb_rows[5][5], format!("dt:{}", 2_i64 * 86_400_000_000 + 1_123_457));
        assert_eq!(emb_rows[5][4], "NULL");

        // Explicit expected values for every comparison column across all 8 rows:
        // cols 17=eq_1y, 18=nseq_12m, 19=gt_24h, 20=in_ym, 21=btw_ym
        let expected_cmps: Vec<[&str; 5]> = vec![
            // id=1: ym=17m, dt=1d 2h 3m 4.567890s (> 24h)
            ["false", "false", "true", "true", "true"],
            // id=2: ym=-27m, dt=-1d -2h -3m -4.567890s
            ["false", "false", "false", "false", "false"],
            // id=3: ym=NULL, dt=NULL (nseq_12m -> false!)
            ["NULL", "false", "NULL", "NULL", "NULL"],
            // id=4: ym=i32::MAX, dt=24h 0m 0.000001s (> 24h!)
            ["false", "false", "true", "false", "false"],
            // id=5: ym=i32::MIN, dt=i64::MIN
            ["false", "false", "false", "false", "false"],
            // id=6: ym=12m (= 1y = 12m), dt=2d 1.123457s (> 24h)
            ["true", "true", "true", "true", "true"],
            // id=7: ym=24m (BETWEEN 0m AND 2y), dt=60m
            ["false", "false", "false", "false", "true"],
            // id=8: ym=12m (= 1y = 12m), dt=1d - 1.123457s (< 24h)
            ["true", "true", "false", "true", "true"],
        ];
        for (row_idx, exp) in expected_cmps.iter().enumerate() {
            let got: Vec<&str> = (17..=21).map(|c| dist_rows[row_idx][c].as_str()).collect();
            assert_eq!(got, exp.to_vec(), "row {row_idx} comparison mismatch (ansi={ansi})");
        }

        // 2. Relational ops on intervals: GROUP BY, MIN, MAX, COUNT, FIRST, LAST (distributed!)
        let sql_rel = r#"
            WITH base AS (
                SELECT grp, make_ym_interval(yr, mo) AS ym, make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) AS dt
                FROM t
            )
            SELECT grp, MIN(ym) AS min_ym, MAX(ym) AS max_ym, COUNT(ym) AS cnt_ym,
                   MIN(dt) AS min_dt, MAX(dt) AS max_dt, COUNT(dt) AS cnt_dt
            FROM base
            GROUP BY grp
            ORDER BY grp
        "#;
        let compiled_rel = compile_sql_with_views(sql_rel, &views, conf.clone()).expect("compile rel");
        let emb_rel = flatten_rows_display(&run_embedded(&db, &compiled_rel).expect("emb rel"));
        let dist_rel = flatten_rows_display(
            &cluster
                .execute_and_assert_two_workers(&compiled_rel, &format!("rel agg ansi={ansi}"))
                .await,
        );
        assert_eq!(emb_rel, dist_rel);
        assert_eq!(emb_rel.len(), 3);
        // Explicit expected group values across all 3 groups (grp=10: ids 1,2,5; grp=20: ids 3,4,6; grp=30: ids 7,8):
        // grp=10: ym=[17, -27, i32::MIN] -> min=i32::MIN, max=17, cnt=3;
        //         dt=[93784567890, -93784567890, i64::MIN] -> min=i64::MIN, max=93784567890, cnt=3
        // grp=20: ym=[NULL, i32::MAX, 12] -> min=12, max=i32::MAX, cnt=2;
        //         dt=[NULL, 86400000001, 172801123457] -> min=86400000001, max=172801123457, cnt=2
        // grp=30: ym=[24, 12] -> min=12, max=24, cnt=2;
        //         dt=[3600000000, 86398876543] -> min=3600000000, max=86398876543, cnt=2
        assert_eq!(
            dist_rel,
            vec![
                vec![
                    "10".to_string(),
                    format!("ym:{}", i32::MIN),
                    "ym:17".to_string(),
                    "3".to_string(),
                    format!("dt:{}", i64::MIN),
                    "dt:93784567890".to_string(),
                    "3".to_string(),
                ],
                vec![
                    "20".to_string(),
                    "ym:12".to_string(),
                    format!("ym:{}", i32::MAX),
                    "2".to_string(),
                    "dt:86400000001".to_string(),
                    "dt:172801123457".to_string(),
                    "2".to_string(),
                ],
                vec![
                    "30".to_string(),
                    "ym:12".to_string(),
                    "ym:24".to_string(),
                    "2".to_string(),
                    "dt:3600000000".to_string(),
                    "dt:86398876543".to_string(),
                    "2".to_string(),
                ],
            ],
            "group aggregate values mismatch (ansi={ansi})"
        );

        // Distributed 2-worker FIRST / LAST on interval columns (infallible TRY_CAST input;
        // grp=20 spans BOTH part0 (`NULL`, `10-0`) and part1 (`bad_ym` -> NULL), so both
        // workers scan rows and ignoreNulls=true yields 120m deterministically!)
        let sql_fl = r#"
            SELECT FIRST(TRY_CAST(ym_s AS INTERVAL YEAR TO MONTH), true) AS f_ym,
                   LAST(TRY_CAST(ym_s AS INTERVAL YEAR TO MONTH), true) AS l_ym
            FROM t
            WHERE grp = 20
        "#;
        let compiled_fl = compile_sql_with_views(sql_fl, &views, conf.clone()).expect("compile fl");
        assert_eq!(compiled_fl.output_fields[0].ty, T::YearMonthInterval(YM::Year, YM::Month));
        assert_eq!(compiled_fl.output_fields[1].ty, T::YearMonthInterval(YM::Year, YM::Month));
        let fl_emb = flatten_rows_display(&run_embedded(&db, &compiled_fl).expect("emb fl"));
        let fl_dist = flatten_rows_display(
            &cluster
                .execute_and_assert_two_workers(&compiled_fl, &format!("first/last ansi={ansi}"))
                .await,
        );
        assert_eq!(fl_emb, vec![vec!["ym:120".to_string(), "ym:120".to_string()]]);
        assert_eq!(fl_dist, fl_emb);

        // P1-3 regression: unary `-TRY_CAST(...)` MUST be marked fallible in BOTH ANSI & Legacy so
        // FILTER (WHERE ...) and CASE guard filtered-out i32::MIN / i64::MIN rows!
        let sql_filter_neg = r#"
            SELECT
                MAX(-TRY_CAST(ym_s AS INTERVAL YEAR TO MONTH)) FILTER (WHERE id != 5) AS max_neg_ym,
                MAX(-TRY_CAST(dt_s AS INTERVAL DAY TO SECOND)) FILTER (WHERE id != 5) AS max_neg_dt,
                COUNT(CASE WHEN id != 5 THEN -TRY_CAST(ym_s AS INTERVAL YEAR TO MONTH) END) AS cnt_case_ym
            FROM t
        "#;
        let compiled_fn = compile_sql_with_views(sql_filter_neg, &views, conf.clone())
            .expect("compile filter neg");
        let fn_emb = flatten_rows_display(&run_embedded(&db, &compiled_fn).expect("emb filter neg"));
        let fn_dist = flatten_rows_display(
            &cluster
                .execute_and_assert_two_workers(&compiled_fn, &format!("filter neg ansi={ansi}"))
                .await,
        );
        assert_eq!(fn_dist, fn_emb, "filter neg emb != dist ansi={ansi}");
        // Non-null, non-id=5 parsed ym_s: 17, -27, 120, 12 -> negated: -17, 27, -120, -12 -> MAX = 27
        assert_eq!(fn_dist[0][0], "ym:27");
        // Non-null, non-id=5 parsed dt_s: 1d 2h 3m 4.5s, -1d 2h 3m 4.5s, 24h, 2d, 1d -> MAX negated = 1d 2h 3m 4.5s
        let exp_dt_max = 86_400_000_000_i64 + 2 * 3_600_000_000 + 3 * 60_000_000 + 4_500_000;
        assert_eq!(fn_dist[0][1], format!("dt:{exp_dt_max}"));
        assert_eq!(fn_dist[0][2], "4");

        // 3. JOIN + DISTINCT + UNION / INTERSECT / EXCEPT on same-family intervals
        let sql_join = r#"
            WITH a AS (
                SELECT DISTINCT COALESCE(CAST(TRY_CAST(ym_s AS INTERVAL YEAR TO MONTH) AS INTERVAL YEAR), INTERVAL '0' YEAR) AS ym
                FROM t
            ),
            b AS (
                (SELECT INTERVAL '12' MONTH AS ym UNION SELECT INTERVAL '-2' YEAR AS ym UNION SELECT INTERVAL '99' YEAR AS ym)
                EXCEPT
                SELECT INTERVAL '99' YEAR AS ym
            ),
            c AS (
                SELECT a.ym FROM a JOIN b ON a.ym = b.ym
                INTERSECT
                SELECT ym FROM b
            )
            SELECT ym FROM c ORDER BY ym
        "#;
        let compiled_j = compile_sql_with_views(sql_join, &views, conf.clone()).expect("compile join");
        assert_eq!(compiled_j.output_fields[0].ty, T::YearMonthInterval(YM::Year, YM::Month));
        let emb_j = flatten_rows_display(&run_embedded(&db, &compiled_j).expect("emb join"));
        let dist_j = flatten_rows_display(
            &cluster
                .execute_and_assert_two_workers(&compiled_j, &format!("join ansi={ansi}"))
                .await,
        );
        assert_eq!(emb_j, dist_j);
        assert_eq!(emb_j, vec![vec!["ym:-24".to_string()], vec!["ym:12".to_string()]]);

        // 4. Runtime overflow & invalid cast errors MUST fire on BOTH Embedded AND Distributed in BOTH ANSI=true AND ANSI=false!
        for (label, err_sql, expected_cond) in [
            (
                "negate YM i32::MIN",
                "SELECT -make_ym_interval(yr, mo) FROM t WHERE id = 5",
                "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
            ),
            (
                "negate DT i64::MIN",
                "SELECT -make_dt_interval(dy, hr, mn, CAST(sc AS DECIMAL(18, 6))) FROM t WHERE id = 5",
                "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
            ),
            (
                "make_ym_interval overflow",
                "SELECT make_ym_interval(yr, mo + 1) FROM t WHERE id = 4",
                "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
            ),
            (
                "make_ym_interval intermediate i32 overflow (pos)",
                "SELECT make_ym_interval(yr + 1, -5) FROM t WHERE id = 4",
                "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
            ),
            (
                "make_ym_interval intermediate i32 overflow (neg)",
                "SELECT make_ym_interval(yr - 1, 4) FROM t WHERE id = 5",
                "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
            ),
            (
                "make_dt_interval constructor overflow",
                "SELECT make_dt_interval(dy - 1, hr, mn, CAST(sc AS DECIMAL(18, 6))) FROM t WHERE id = 5",
                "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION",
            ),
            (
                "CAST bad str to YM",
                "SELECT CAST(ym_s AS INTERVAL YEAR TO MONTH) FROM t WHERE id = 6",
                "INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING",
            ),
            (
                "CAST bad str to DT",
                "SELECT CAST(dt_s AS INTERVAL DAY TO SECOND) FROM t WHERE id = 3",
                "INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING_WITH_NOTICE",
            ),
            (
                "fallible T::Null not dropped in CAST to interval",
                "SELECT CAST(raise_error('boom') AS INTERVAL YEAR TO MONTH) FROM t WHERE id = 1",
                "USER_RAISED_EXCEPTION",
            ),
        ] {
            let c = compile_sql_with_views(err_sql, &views, conf.clone()).expect(label);
            let emb_err = run_embedded(&db, &c).expect_err(&format!("emb {label} ansi={ansi}"));
            assert!(
                emb_err.contains(expected_cond),
                "emb {label} ansi={ansi}: expected {expected_cond}, got {emb_err}"
            );
            let dist_err = cluster
                .client
                .execute_plan_job_mode(&c.envelope)
                .await
                .expect_err(&format!("dist {label} ansi={ansi}"));
            assert!(
                dist_err.to_string().contains(expected_cond),
                "dist {label} ansi={ansi}: expected {expected_cond}, got {dist_err}"
            );
        }
    }

    cluster.stop().await;
}

#[test]
fn d1_sql_literal_grammar_errors_type_isolation_and_d2_deferrals() {
    let views = HashMap::new();
    let conf = crate::default_conf();
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new().with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");

    // 1. All 13 qualifiers + multi-unit + typed string + signed prefixes + DATE +/- INTERVAL compat
    for (sql, expected_ty) in [
        ("SELECT INTERVAL '1' YEAR", T::YearMonthInterval(YM::Year, YM::Year)),
        ("SELECT INTERVAL '12' MONTH", T::YearMonthInterval(YM::Month, YM::Month)),
        ("SELECT INTERVAL '1-2' YEAR TO MONTH", T::YearMonthInterval(YM::Year, YM::Month)),
        ("SELECT INTERVAL -'-1-2' YEAR TO MONTH", T::YearMonthInterval(YM::Year, YM::Month)),
        ("SELECT INTERVAL 1 YEAR - 2 MONTH", T::YearMonthInterval(YM::Year, YM::Month)),
        ("SELECT INTERVAL 'interval 3 year 1 month'", T::YearMonthInterval(YM::Year, YM::Month)),
        ("SELECT INTERVAL '1' DAY", T::DayTimeInterval(DT::Day, DT::Day)),
        ("SELECT INTERVAL '1 02' DAY TO HOUR", T::DayTimeInterval(DT::Day, DT::Hour)),
        ("SELECT INTERVAL '1 02:03' DAY TO MINUTE", T::DayTimeInterval(DT::Day, DT::Minute)),
        ("SELECT INTERVAL '1 02:03:04.567890' DAY TO SECOND", T::DayTimeInterval(DT::Day, DT::Second)),
        ("SELECT INTERVAL '2' HOUR", T::DayTimeInterval(DT::Hour, DT::Hour)),
        ("SELECT INTERVAL '02:03' HOUR TO MINUTE", T::DayTimeInterval(DT::Hour, DT::Minute)),
        ("SELECT INTERVAL '02:03:04.5' HOUR TO SECOND", T::DayTimeInterval(DT::Hour, DT::Second)),
        ("SELECT INTERVAL '3' MINUTE", T::DayTimeInterval(DT::Minute, DT::Minute)),
        ("SELECT INTERVAL '03:04.5' MINUTE TO SECOND", T::DayTimeInterval(DT::Minute, DT::Second)),
        ("SELECT INTERVAL '4.5' SECOND", T::DayTimeInterval(DT::Second, DT::Second)),
        ("SELECT INTERVAL 3 WEEK 8 MILLISECOND 9 MICROSECOND", T::DayTimeInterval(DT::Day, DT::Second)),
        ("SELECT DATE '2024-01-31' + INTERVAL '1' MONTH", T::Date),
        ("SELECT DATE '2024-03-01' - INTERVAL '1' DAY", T::Date),
        ("SELECT make_ym_interval()", T::YearMonthInterval(YM::Year, YM::Month)),
        ("SELECT make_dt_interval()", T::DayTimeInterval(DT::Day, DT::Second)),
    ] {
        let c = compile_sql_with_views(sql, &views, conf.clone()).expect(sql);
        assert_eq!(c.output_fields[0].ty, expected_ty, "{sql}");
        let batches = run_embedded(&db, &c).expect(sql);
        assert_eq!(batches[0].num_rows(), 1, "{sql}");
    }

    // 2. Exact Spark parse & type-mismatch errors (structured SparkError/ErrorInfo: condition, sql_state, params!)
    #[derive(Clone, PartialEq, prost::Message)]
    struct TestRpcStatus {
        #[prost(int32, tag = "1")]
        code: i32,
        #[prost(string, tag = "2")]
        message: String,
        #[prost(message, repeated, tag = "3")]
        details: Vec<prost_types::Any>,
    }
    #[derive(Clone, PartialEq, prost::Message)]
    struct TestErrorInfo {
        #[prost(string, tag = "1")]
        reason: String,
        #[prost(string, tag = "2")]
        domain: String,
        #[prost(map = "string, string", tag = "3")]
        metadata: HashMap<String, String>,
    }
    fn assert_spark_err(
        sql: &str,
        conf: &HashMap<String, String>,
        expected_cond: &str,
        expected_sqlstate: Option<&str>,
        expected_params: &[(&str, &str)],
    ) {
        use prost::Message;
        use std::error::Error as StdError;
        let views = HashMap::new();
        let err = compile_sql_with_views(sql, &views, conf.clone()).expect_err(sql);
        if let Some(se) = err.source().and_then(|s| s.downcast_ref::<crate::errors::SparkError>()) {
            assert_eq!(se.condition.as_ref(), expected_cond, "{sql}: wrong condition ({se:?})");
            assert_eq!(
                se.sql_state.as_deref(),
                expected_sqlstate,
                "{sql}: wrong sql_state ({se:?})"
            );
            for (k, v) in expected_params {
                let got = se.params.iter().find(|(pk, _)| pk.as_ref() == *k).map(|(_, pv)| pv.as_str());
                assert_eq!(got, Some(*v), "{sql}: wrong param {k} in {:?}", se.params);
            }
            return;
        }
        let rpc = TestRpcStatus::decode(err.details()).expect("decode RpcStatus");
        if !rpc.details.is_empty() {
            let info = TestErrorInfo::decode(rpc.details[0].value.as_slice()).expect("decode ErrorInfo");
            assert_eq!(
                info.metadata.get("errorClass").map(String::as_str),
                Some(expected_cond),
                "{sql}: wrong errorClass ({info:?})"
            );
            assert_eq!(
                info.metadata.get("sqlState").map(String::as_str),
                expected_sqlstate,
                "{sql}: wrong sqlState ({info:?})"
            );
            if !expected_params.is_empty() {
                let params_json: Value = serde_json::from_str(
                    info.metadata.get("messageParameters").map(String::as_str).unwrap_or("{}"),
                )
                .expect("parse messageParameters");
                for (k, v) in expected_params {
                    assert_eq!(
                        params_json.get(*k).and_then(Value::as_str),
                        Some(*v),
                        "{sql}: wrong param {k} in {params_json}"
                    );
                }
            }
        } else if expected_cond == "PARSE_SYNTAX_ERROR" && expected_params.is_empty() {
            assert_eq!(err.code(), Code::InvalidArgument, "{sql}: {err}");
            assert!(err.message().contains("[PARSE_SYNTAX_ERROR]"), "{sql}: {err}");
        } else {
            panic!("{sql}: expected SparkError/ErrorInfo for {expected_cond}, got {err:?}");
        }
    }

    const SPARK_ERR_CASES: &[(&str, &str, Option<&str>, &[(&str, &str)])] = &[
        (
            "SELECT INTERVAL '1' YEAR TO SECOND",
            "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
            Some("22006"),
            &[("input", "1"), ("from", "year"), ("to", "second")],
        ),
        (
            "SELECT INTERVAL '1' MONTH TO YEAR",
            "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
            Some("22006"),
            &[("input", "1"), ("from", "month"), ("to", "year")],
        ),
        (
            "SELECT CAST('1' AS INTERVAL MONTH TO MONTH)",
            "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
            Some("22006"),
            &[("input", ""), ("from", "month"), ("to", "month")],
        ),
        (
            "SELECT CAST('1' AS INTERVAL MINUTE TO HOUR)",
            "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
            Some("22006"),
            &[("input", ""), ("from", "minute"), ("to", "hour")],
        ),
        (
            "SELECT CAST('1' AS INTERVAL DAY TO DAY)",
            "PARSE_SYNTAX_ERROR",
            Some("42601"),
            &[("error", "'TO'")],
        ),
        (
            "SELECT CAST('1' AS INTERVAL MONTH TO YEAR)",
            "PARSE_SYNTAX_ERROR",
            Some("42601"),
            &[("error", "'TO'")],
        ),
        (
            "SELECT CAST('1' AS INTERVAL SECOND TO DAY)",
            "PARSE_SYNTAX_ERROR",
            Some("42601"),
            &[("error", "'TO'")],
        ),
        (
            "SELECT INTERVAL '1' ' day'",
            "PARSE_SYNTAX_ERROR",
            Some("42601"),
            &[],
        ),
        (
            "SELECT INTERVAL'1' ' day'",
            "PARSE_SYNTAX_ERROR",
            Some("42601"),
            &[],
        ),
        (
            "SELECT INTERVAL 1E1 SECOND",
            "PARSE_SYNTAX_ERROR",
            Some("42601"),
            &[("error", "'1E1'")],
        ),
        (
            "SELECT INTERVAL 1 DAY + 1E1 SECOND",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "first"), ("inputType", "\"DOUBLE\"")],
        ),
        (
            "SELECT INTERVAL +1E1 SECOND",
            "UNRESOLVED_COLUMN.WITHOUT_SUGGESTION",
            Some("42703"),
            &[],
        ),
        (
            "SELECT INTERVAL '.' SECOND",
            "INVALID_INTERVAL_FORMAT.INVALID_VALUE",
            Some("22006"),
            &[("value", ".")],
        ),
        (
            "SELECT INTERVAL '1 day 1 month\x7f'",
            "_LEGACY_ERROR_TEMP_0029",
            None,
            &[],
        ),
        (
            "SELECT INTERVAL '1 month 1 day\x7f'",
            "_LEGACY_ERROR_TEMP_0029",
            None,
            &[],
        ),
        (
            "SELECT INTERVAL '1 day 1 month\x01'",
            "_LEGACY_ERROR_TEMP_0029",
            None,
            &[],
        ),
        ("SELECT INTERVAL 1 YEAR TO MONTH", "_LEGACY_ERROR_TEMP_0027", None, &[]),
        ("SELECT INTERVAL '10-9' YEAR TO MONTH '1' YEAR", "_LEGACY_ERROR_TEMP_0024", None, &[]),
        ("SELECT INTERVAL '1 day 2' DAY", "_LEGACY_ERROR_TEMP_0026", None, &[]),
        (
            "SELECT INTERVAL '1' YEAR '2' DAY",
            "_LEGACY_ERROR_TEMP_0029",
            None,
            &[("literal", "INTERVAL '1' YEAR '2' DAY")],
        ),
        ("SELECT INTERVAL '1 month 1 day'", "_LEGACY_ERROR_TEMP_0029", None, &[]),
        ("SELECT INTERVAL 10 NANOSECONDS", "INVALID_INTERVAL_FORMAT.INVALID_UNIT", Some("22006"), &[]),
        ("SELECT INTERVAL '1'", "INVALID_TYPED_LITERAL", Some("42604"), &[]),
        ("SELECT INTERVAL (-30) DAY", "UNRESOLVED_ROUTINE", Some("42883"), &[]),
        ("SELECT INTERVAL 1 fake_unit", "PARSE_SYNTAX_ERROR", Some("42601"), &[]),
        (
            "SELECT INTERVAL '1' YEAR = INTERVAL '1' DAY",
            "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
            Some("42K09"),
            &[],
        ),
        (
            "SELECT INTERVAL '1' YEAR = 1",
            "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
            Some("42K09"),
            &[],
        ),
        (
            "SELECT INTERVAL '1' DAY < '1'",
            "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
            Some("42K09"),
            &[],
        ),
        (
            "SELECT 1 + INTERVAL '2' MONTH",
            "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
            Some("42K09"),
            &[],
        ),
        (
            "SELECT INTERVAL '2' SECOND + 1",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "first")],
        ),
        (
            "SELECT INTERVAL 1 DAY * TRUE",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "second"), ("requiredType", "\"NUMERIC\""), ("inputType", "\"BOOLEAN\"")],
        ),
        (
            "SELECT TRUE * INTERVAL 1 DAY",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "second"), ("requiredType", "\"NUMERIC\""), ("inputType", "\"BOOLEAN\"")],
        ),
        (
            "SELECT INTERVAL 1 DAY / INTERVAL 1 MONTH",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "second"), ("requiredType", "\"NUMERIC\""), ("inputType", "\"INTERVAL MONTH\"")],
        ),
        (
            "SELECT INTERVAL 1 DAY * INTERVAL 1 YEAR",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "second"), ("requiredType", "\"NUMERIC\""), ("inputType", "\"INTERVAL DAY\"")],
        ),
        (
            "SELECT INTERVAL 1 YEAR * INTERVAL 1 DAY",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "second"), ("requiredType", "\"NUMERIC\""), ("inputType", "\"INTERVAL DAY\"")],
        ),
        (
            "SELECT make_dt_interval(1, 2, 3, true)",
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "4th"), ("requiredType", "\"DECIMAL(18,6)\""), ("inputType", "\"BOOLEAN\"")],
        ),
        (
            "SELECT COALESCE(INTERVAL 1 MONTH, INTERVAL 20 DAYS)",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`coalesce`"), ("dataType", "(\"INTERVAL MONTH\" or \"INTERVAL DAY\")")],
        ),
        (
            "SELECT CASE WHEN true THEN INTERVAL 1 YEAR ELSE INTERVAL 1 DAY END",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`casewhen`"), ("dataType", "[\"INTERVAL YEAR\", \"INTERVAL DAY\"]")],
        ),
        (
            "SELECT CASE WHEN true THEN INTERVAL 1 DAY WHEN false THEN INTERVAL 1 YEAR END",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`casewhen`"), ("dataType", "[\"INTERVAL DAY\", \"INTERVAL YEAR\"]")],
        ),
        (
            "SELECT GREATEST(INTERVAL 1 MONTH, INTERVAL 20 DAYS)",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`greatest`"), ("dataType", "[\"INTERVAL MONTH\", \"INTERVAL DAY\"]")],
        ),
        (
            "SELECT GREATEST(INTERVAL 1 MONTH, '1')",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`greatest`"), ("dataType", "[\"INTERVAL MONTH\", \"STRING\"]")],
        ),
        (
            "SELECT GREATEST(1, '1', INTERVAL 1 DAY)",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`greatest`"), ("dataType", "[\"INT\", \"STRING\", \"INTERVAL DAY\"]")],
        ),
        (
            "SELECT INTERVAL 1 DAY IN ('1')",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`in`"), ("dataType", "[\"INTERVAL DAY\", \"STRING\"]")],
        ),
        (
            "SELECT INTERVAL 1 DAY IN (INTERVAL 1 MONTH, '1')",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`in`"), ("dataType", "[\"INTERVAL DAY\", \"INTERVAL MONTH\", \"STRING\"]")],
        ),
        (
            "SELECT COALESCE(INTERVAL 1 DAY, INTERVAL 1 MONTH, '1')",
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("functionName", "`coalesce`"), ("dataType", "(\"INTERVAL DAY\" or \"INTERVAL MONTH\" or \"STRING\")")],
        ),
        (
            "SELECT make_ym_interval(1, 2, 3)",
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            Some("42605"),
            &[("functionName", "`make_ym_interval`"), ("expectedNum", "[0, 1, 2]"), ("actualNum", "3")],
        ),
        (
            "SELECT make_dt_interval(1, 2, 3, 4, 5)",
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            Some("42605"),
            &[("functionName", "`make_dt_interval`"), ("expectedNum", "[0, 1, 2, 3, 4]"), ("actualNum", "5")],
        ),
        (
            "SELECT greatest(INTERVAL 1 DAY)",
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            Some("42605"),
            &[("functionName", "`greatest`"), ("expectedNum", "> 1"), ("actualNum", "1")],
        ),
        (
            "SELECT least(INTERVAL 1 DAY)",
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            Some("42605"),
            &[("functionName", "`least`"), ("expectedNum", "> 1"), ("actualNum", "1")],
        ),
        (
            "SELECT CAST(INTERVAL '1' YEAR AS INTERVAL DAY)",
            "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
            Some("42K09"),
            &[],
        ),
        (
            "SELECT CAST(INTERVAL '1' YEAR AS DOUBLE)",
            "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
            Some("42K09"),
            &[],
        ),
    ];
    for &(sql, cond, state, params) in SPARK_ERR_CASES {
        assert_spark_err(sql, &conf, cond, state, params);
    }

    // Legacy mode checks: GREATEST(1, '1', interval) -> DATA_DIFF_TYPES, while Legacy IN/COALESCE
    // containing STRING alongside incompatible intervals fail closed with UNIMPLEMENTED (never false DATA_DIFF_TYPES!).
    let mut legacy_conf = crate::default_conf();
    legacy_conf.insert("spark.sql.ansi.enabled".into(), "false".into());
    assert_spark_err(
        "SELECT GREATEST(INTERVAL 1 MONTH, '1')",
        &legacy_conf,
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
        Some("42K09"),
        &[("functionName", "`greatest`"), ("dataType", "[\"INTERVAL MONTH\", \"STRING\"]")],
    );
    assert_spark_err(
        "SELECT GREATEST(1, '1', INTERVAL 1 DAY)",
        &legacy_conf,
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
        Some("42K09"),
        &[("functionName", "`greatest`"), ("dataType", "[\"INT\", \"STRING\", \"INTERVAL DAY\"]")],
    );
    for sql in [
        "SELECT INTERVAL 1 DAY IN (INTERVAL 1 MONTH, '1')",
        "SELECT COALESCE(INTERVAL 1 DAY, INTERVAL 1 MONTH, '1')",
    ] {
        let err = compile_sql_with_views(sql, &views, legacy_conf.clone()).expect_err(sql);
        assert_eq!(err.code(), Code::Unimplemented, "Legacy {sql} must fail closed, got {err}");
    }

    // Round 2 P2-2 & Round 3 P2-3: Verify illegal CAST / `::` qualifiers produce structured wire
    // ErrorInfo (NOT U-sql-syntax!) with context-aware error/hint and original casing!
    const WIRE_QUALIFIER_CASES: &[(&str, &str, &str, &[(&str, &str)])] = &[
        ("SELECT CAST('1' AS INTERVAL DAY TO DAY)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'TO'"), ("hint", ": missing ')'")]),
        ("SELECT CAST('1' AS INTERVAL day to day)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'to'"), ("hint", ": missing ')'")]),
        ("SELECT CAST('1' AS INTERVAL DAY TO WEEK)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'TO'"), ("hint", ": missing ')'")]),
        ("SELECT CAST('1' AS INTERVAL DAY TO)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'TO'"), ("hint", ": extra input 'TO'")]),
        ("SELECT CAST('1' AS INTERVAL MONTH TO YEAR)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'TO'"), ("hint", ": missing ')'")]),
        ("SELECT CAST('1' AS INTERVAL SECOND TO DAY)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'TO'"), ("hint", ": missing ')'")]),
        ("SELECT '1'::INTERVAL DAY TO DAY", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'DAY'"), ("hint", ": extra input 'DAY'")]),
        ("SELECT '1'::INTERVAL DAY TO DAY FROM VALUES (1)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'DAY'"), ("hint", "")]),
        ("SELECT '1'::INTERVAL DAY TO WEEK", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'WEEK'"), ("hint", ": extra input 'WEEK'")]),
        ("SELECT '1'::INTERVAL DAY TO WEEK FROM VALUES (1)", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'WEEK'"), ("hint", "")]),
        ("SELECT '1'::INTERVAL DAY TO WEEK, 2", "PARSE_SYNTAX_ERROR", "42601", &[("error", "'WEEK'"), ("hint", "")]),
        ("SELECT CAST('1' AS INTERVAL MONTH TO MONTH)", "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION", "22006", &[("from", "month"), ("to", "month")]),
        ("SELECT CAST('1' AS INTERVAL MINUTE TO HOUR)", "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION", "22006", &[("from", "minute"), ("to", "hour")]),
    ];
    for &(sql, exp_class, exp_state, exp_params) in WIRE_QUALIFIER_CASES {
        use prost::Message;
        let err = crate::read::numbered(crate::read::tests::run(sql, &[]).expect_err(sql));
        assert_eq!(err.code(), Code::Internal, "{sql} must return Spark wire error: {err}");
        let rpc = TestRpcStatus::decode(err.details()).expect("decode wire RpcStatus");
        let info = TestErrorInfo::decode(rpc.details[0].value.as_slice()).expect("decode wire ErrorInfo");
        assert_eq!(info.metadata.get("errorClass").map(String::as_str), Some(exp_class), "{sql}");
        assert_eq!(info.metadata.get("sqlState").map(String::as_str), Some(exp_state), "{sql}");
        let params_json: Value = serde_json::from_str(
            info.metadata.get("messageParameters").map(String::as_str).unwrap_or("{}"),
        )
        .expect("parse wire messageParameters");
        for (k, v) in exp_params {
            assert_eq!(params_json.get(*k).and_then(Value::as_str), Some(*v), "{sql} param {k}: {params_json}");
        }
    }

    // Round 3 P2-1: Full permutation invariance for (1, '1', INTERVAL 1 DAY) and (INTERVAL 1 DAY, TRUE, '1')
    // across COALESCE, CASE, IN, and GREATEST in both ANSI and Legacy!
    const PERMS_INT_STR_DT: &[(&str, &str, &str)] = &[
        ("1", "'1'", "INTERVAL 1 DAY"),
        ("1", "INTERVAL 1 DAY", "'1'"),
        ("'1'", "1", "INTERVAL 1 DAY"),
        ("'1'", "INTERVAL 1 DAY", "1"),
        ("INTERVAL 1 DAY", "1", "'1'"),
        ("INTERVAL 1 DAY", "'1'", "1"),
    ];
    for &(a, b, c) in PERMS_INT_STR_DT {
        for q in [
            format!("SELECT COALESCE({a}, {b}, {c})"),
            format!("SELECT CASE WHEN true THEN {a} WHEN false THEN {b} ELSE {c} END"),
            format!("SELECT {a} IN ({b}, {c})"),
            format!("SELECT GREATEST({a}, {b}, {c})"),
        ] {
            assert_spark_err(&q, &conf, "DATATYPE_MISMATCH.DATA_DIFF_TYPES", Some("42K09"), &[]);
        }
        // Legacy: GREATEST -> DATA_DIFF_TYPES; COALESCE/CASE/IN -> conservative UNIMPLEMENTED (Spark promotes to STRING!)
        let q_gr = format!("SELECT GREATEST({a}, {b}, {c})");
        assert_spark_err(&q_gr, &legacy_conf, "DATATYPE_MISMATCH.DATA_DIFF_TYPES", Some("42K09"), &[]);
        for q in [
            format!("SELECT COALESCE({a}, {b}, {c})"),
            format!("SELECT CASE WHEN true THEN {a} WHEN false THEN {b} ELSE {c} END"),
            format!("SELECT {a} IN ({b}, {c})"),
        ] {
            let err = compile_sql_with_views(&q, &views, legacy_conf.clone()).expect_err(&q);
            assert_eq!(err.code(), Code::Unimplemented, "Legacy {q} must fail closed, got {err}");
        }
    }
    const PERMS_DT_BOOL_STR: &[(&str, &str, &str)] = &[
        ("INTERVAL 1 DAY", "TRUE", "'1'"),
        ("INTERVAL 1 DAY", "'1'", "TRUE"),
        ("TRUE", "INTERVAL 1 DAY", "'1'"),
        ("TRUE", "'1'", "INTERVAL 1 DAY"),
        ("'1'", "INTERVAL 1 DAY", "TRUE"),
        ("'1'", "TRUE", "INTERVAL 1 DAY"),
    ];
    for &(a, b, c) in PERMS_DT_BOOL_STR {
        for mode_conf in [&conf, &legacy_conf] {
            for q in [
                format!("SELECT COALESCE({a}, {b}, {c})"),
                format!("SELECT CASE WHEN true THEN {a} WHEN false THEN {b} ELSE {c} END"),
                format!("SELECT {a} IN ({b}, {c})"),
                format!("SELECT GREATEST({a}, {b}, {c})"),
            ] {
                assert_spark_err(&q, mode_conf, "DATATYPE_MISMATCH.DATA_DIFF_TYPES", Some("42K09"), &[]);
            }
        }
    }

    // Round 3 P2-4: CASE checks branch result types BEFORE WHEN predicates, and uses 0-based branch ordinal
    assert_spark_err(
        "SELECT CASE WHEN false THEN INTERVAL 1 DAY WHEN 1 THEN INTERVAL 1 YEAR END",
        &conf,
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
        Some("42K09"),
        &[("functionName", "`casewhen`"), ("dataType", "[\"INTERVAL DAY\", \"INTERVAL YEAR\"]")],
    );
    assert_spark_err(
        "SELECT CASE WHEN false THEN INTERVAL 1 DAY WHEN 1 THEN INTERVAL 1 DAY END",
        &conf,
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        Some("42K09"),
        &[("paramIndex", "second"), ("requiredType", "\"BOOLEAN\""), ("inputType", "\"INT\"")],
    );

    // Round 3 P2-5: INTERVAL - DATE / TIMESTAMP / TIMESTAMP_NTZ -> UNEXPECTED_INPUT_TYPE on `first`
    const REV_SUB_CASES: &[(&str, &str, &str)] = &[
        ("SELECT INTERVAL 1 YEAR - DATE '2020-01-01'", "\"DATE\"", "\"INTERVAL YEAR\""),
        ("SELECT INTERVAL 1 DAY - DATE '2020-01-01'", "\"DATE\"", "\"INTERVAL DAY\""),
        (
            "SELECT INTERVAL 1 YEAR - TIMESTAMP '2020-01-01 00:00:00'",
            "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")",
            "\"INTERVAL YEAR\"",
        ),
        (
            "SELECT INTERVAL 1 DAY - TIMESTAMP '2020-01-01 00:00:00'",
            "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")",
            "\"INTERVAL DAY\"",
        ),
        (
            "SELECT INTERVAL 1 YEAR - TIMESTAMP_NTZ '2020-01-01 00:00:00'",
            "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")",
            "\"INTERVAL YEAR\"",
        ),
        (
            "SELECT INTERVAL 1 DAY - TIMESTAMP_NTZ '2020-01-01 00:00:00'",
            "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")",
            "\"INTERVAL DAY\"",
        ),
    ];
    for &(sql, req, inp) in REV_SUB_CASES {
        assert_spark_err(
            sql,
            &conf,
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "first"), ("requiredType", req), ("inputType", inp)],
        );
    }

    // Round 2 P1-1, P2-4 & Round 3 P2-2 valid SQL regressions:
    // 1. Trailing DEL on same-family typed interval keeps ALL units (`DayToHour`, 26h)
    let p_del_dt = compile_sql_with_views("SELECT INTERVAL '1 day 2 hours\x7f'", &views, conf.clone())
        .expect("compile 1 day 2 hours DEL");
    assert_eq!(p_del_dt.output_fields[0].ty, T::DayTimeInterval(DT::Day, DT::Hour));
    assert_eq!(
        flatten_rows_display(&run_embedded(&db, &p_del_dt).expect("run 1 day 2 hours DEL")),
        vec![vec![format!("dt:{}", 26_i64 * 3_600_000_000)]]
    );
    // 2. Column named `interval` + 1E1 aliased as `SECOND` evaluates to 17.0 with column name `SECOND`
    let p_col_exp = compile_sql_with_views(
        "SELECT interval + 1E1 SECOND FROM VALUES (7) AS t(interval)",
        &views,
        conf.clone(),
    )
    .expect("compile col interval + 1E1 SECOND");
    assert_eq!(p_col_exp.output_fields[0].name, "SECOND");
    assert_eq!(p_col_exp.output_fields[0].ty, T::Double);
    let col_exp_batches = run_embedded(&db, &p_col_exp).expect("run col interval + 1E1 SECOND");
    let got_f64 = col_exp_batches[0]
        .column(0)
        .as_primitive::<arrow_array::types::Float64Type>()
        .value(0);
    assert_eq!(got_f64, 17.0);
    // 3. Column named `interval` +/- '1' (no unit -> column binary op), vs `interval + '1' SECOND` (interval literal!)
    let p_col_add_str = compile_sql_with_views(
        "SELECT interval + '1' AS s, interval - '1' AS d FROM VALUES (7) AS t(interval)",
        &views,
        conf.clone(),
    )
    .expect("compile col interval +/- '1' ANSI");
    assert_eq!(
        flatten_rows_display(&run_embedded(&db, &p_col_add_str).expect("run col interval +/- '1'")),
        vec![vec!["8".to_string(), "6".to_string()]]
    );
    let p_col_add_str_leg_err = compile_sql_with_views(
        "SELECT interval + '1' AS s FROM VALUES (7) AS t(interval)",
        &views,
        legacy_conf.clone(),
    )
    .expect_err("Legacy Int + String reaches U-arithmetic-operands, not PARSE_SYNTAX_ERROR");
    assert_eq!(p_col_add_str_leg_err.code(), Code::Unimplemented);
    assert!(p_col_add_str_leg_err.message().contains("U-arithmetic-operands"));
    let p_int_sec = compile_sql_with_views(
        "SELECT interval + '1' SECOND FROM VALUES (7) AS t(interval)",
        &views,
        conf.clone(),
    )
    .expect("compile interval + '1' SECOND");
    assert_eq!(p_int_sec.output_fields[0].ty, T::DayTimeInterval(DT::Second, DT::Second));
    assert_eq!(
        flatten_rows_display(&run_embedded(&db, &p_int_sec).expect("run interval + '1' SECOND")),
        vec![vec!["dt:1000000".to_string()]]
    );

    // Round 4 P2-1..P2-4 regressions:
    // P2-1: Postfix `::INTERVAL <unit> TO` as column alias (no brittle keyword whitelist)
    let p_day_to = compile_sql_with_views("SELECT '1'::INTERVAL DAY TO", &views, conf.clone())
        .expect("compile '1'::INTERVAL DAY TO");
    assert_eq!(p_day_to.output_fields[0].name, "TO");
    assert_eq!(p_day_to.output_fields[0].ty, T::DayTimeInterval(DT::Day, DT::Day));
    assert_eq!(flatten_rows_display(&run_embedded(&db, &p_day_to).unwrap())[0][0], "dt:86400000000");
    let p_sec_minus = compile_sql_with_views(
        "SELECT '1'::INTERVAL SECOND TO MINUS SELECT INTERVAL 2 SECOND",
        &views,
        conf.clone(),
    )
    .expect("compile SECOND TO MINUS");
    assert_eq!(p_sec_minus.output_fields[0].name, "TO");
    assert_eq!(flatten_rows_display(&run_embedded(&db, &p_sec_minus).unwrap())[0][0], "dt:1000000");
    let p_month_win = compile_sql_with_views(
        "SELECT '1'::INTERVAL MONTH TO WINDOW w AS (ORDER BY 1)",
        &views,
        conf.clone(),
    )
    .expect("compile MONTH TO WINDOW w AS (ORDER BY 1)");
    assert_eq!(p_month_win.output_fields[0].name, "TO");
    assert_eq!(p_month_win.output_fields[0].ty, T::YearMonthInterval(YM::Month, YM::Month));
    assert_eq!(flatten_rows_display(&run_embedded(&db, &p_month_win).unwrap())[0][0], "ym:1");
    // P2-2: IF predicate-first ordering (never fake DATA_DIFF_TYPES)
    for c in [&conf, &legacy_conf] {
        for sql in [
            "SELECT IF(1, INTERVAL 1 DAY, INTERVAL 1 YEAR)",
            "SELECT IF(1, INTERVAL 1 DAY, DATE '2020-01-01')",
        ] {
            let err = compile_sql_with_views(sql, &views, c.clone()).expect_err(sql);
            assert_eq!(err.code(), Code::Unimplemented, "{sql}: {err}");
            assert!(err.message().contains("U-case-predicate"), "{sql}: {err}");
        }
        assert_spark_err(
            "SELECT IF(NULL, INTERVAL 1 DAY, INTERVAL 1 YEAR)",
            c,
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "first"), ("requiredType", "\"BOOLEAN\""), ("inputType", "\"VOID\"")],
        );
        let p_if_ok = compile_sql_with_views("SELECT IF(NULL, INTERVAL 1 DAY, INTERVAL 2 DAY)", &views, c.clone())
            .expect("IF(NULL, 1D, 2D)");
        assert_eq!(flatten_rows_display(&run_embedded(&db, &p_if_ok).unwrap())[0][0], "dt:172800000000");
    }
    // P2-3: CASE with Spark-valid result promotion still checks WHEN predicates before UNIMPLEMENTED
    for (sql, c) in [
        ("SELECT CASE WHEN 1 THEN 1 ELSE '1' END", &conf),
        ("SELECT CASE WHEN 1 THEN 1 ELSE '1' END", &legacy_conf),
        ("SELECT CASE WHEN 1 THEN INTERVAL 1 DAY ELSE '1' END", &legacy_conf),
    ] {
        assert_spark_err(
            sql,
            c,
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            Some("42K09"),
            &[("paramIndex", "first"), ("requiredType", "\"BOOLEAN\""), ("inputType", "\"INT\"")],
        );
    }
    // P2-4: ANSI TIME + INT + STRING -> DATA_DIFF_TYPES; Complex + Interval IN (all 6 perms) -> DATA_DIFF_TYPES
    assert_spark_err(
        "SELECT COALESCE(CAST(NULL AS TIME), 1, '1')",
        &conf,
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
        Some("42K09"),
        &[],
    );
    const COMPLEX_IN_PERMS: &[(&str, &str, &str)] = &[
        ("array(1)", "array('1')", "INTERVAL 1 DAY"),
        ("array(1)", "INTERVAL 1 DAY", "array('1')"),
        ("array('1')", "array(1)", "INTERVAL 1 DAY"),
        ("array('1')", "INTERVAL 1 DAY", "array(1)"),
        ("INTERVAL 1 DAY", "array(1)", "array('1')"),
        ("INTERVAL 1 DAY", "array('1')", "array(1)"),
    ];
    for &(a, b, c) in COMPLEX_IN_PERMS {
        let q = format!("SELECT {a} IN ({b}, {c})");
        for mc in [&conf, &legacy_conf] {
            assert_spark_err(&q, mc, "DATATYPE_MISMATCH.DATA_DIFF_TYPES", Some("42K09"), &[]);
        }
    }

    // Round 5 regressions (Opus P1 / Astra P2-1, P2-2):
    // 1) IF(NULL, compatible_via_string_promotion) must NOT emit fake UNEXPECTED_INPUT_TYPE!
    for c in [&conf, &legacy_conf] {
        let err = compile_sql_with_views("SELECT IF(NULL, 1, '1')", &views, c.clone())
            .expect_err("IF(NULL, 1, '1') fails closed with U-branch-types");
        assert_eq!(err.code(), Code::Unimplemented, "{err}");
        assert!(err.message().contains("U-branch-types"), "{err}");
    }
    let err_if_leg = compile_sql_with_views(
        "SELECT IF(NULL, INTERVAL 1 DAY, '1')",
        &views,
        legacy_conf.clone(),
    )
    .expect_err("Legacy IF(NULL, INTERVAL 1 DAY, '1') fails closed with U-branch-types");
    assert_eq!(err_if_leg.code(), Code::Unimplemented, "{err_if_leg}");
    assert!(err_if_leg.message().contains("U-branch-types"), "{err_if_leg}");
    assert_spark_err(
        "SELECT IF(NULL, INTERVAL 1 DAY, '1')",
        &conf,
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        Some("42K09"),
        &[("paramIndex", "first"), ("requiredType", "\"BOOLEAN\""), ("inputType", "\"VOID\"")],
    );
    // 2) 3-state SparkMultiTypeCompat: BOOLEAN incompatibility in CASE & COALESCE
    for c in [&conf, &legacy_conf] {
        assert_spark_err(
            "SELECT CASE WHEN 1 THEN 1 ELSE TRUE END",
            c,
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("dataType", "[\"INT\", \"BOOLEAN\"]")],
        );
        assert_spark_err(
            "SELECT CASE WHEN TRUE THEN 1 WHEN TRUE THEN FALSE WHEN 1 THEN 2 END",
            c,
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            Some("42K09"),
            &[("dataType", "[\"INT\", \"BOOLEAN\", \"INT\"]")],
        );
    }
    // COALESCE(TRUE, '1'): ANSI succeeds in Spark -> U-branch-types; Legacy -> DATA_DIFF_TYPES.
    let err_coal_ansi = compile_sql_with_views("SELECT COALESCE(TRUE, '1')", &views, conf.clone())
        .expect_err("ANSI COALESCE(TRUE, '1') fails closed with U-branch-types");
    assert_eq!(err_coal_ansi.code(), Code::Unimplemented, "{err_coal_ansi}");
    assert!(err_coal_ansi.message().contains("U-branch-types"), "{err_coal_ansi}");
    assert_spark_err(
        "SELECT COALESCE(TRUE, '1')",
        &legacy_conf,
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
        Some("42K09"),
        &[("dataType", "(\"BOOLEAN\" or \"STRING\")")],
    );
    // CASE WHEN 1 THEN DATE '2020-01-01' ELSE 1 END: Unknown compat must fail closed with
    // U-branch-types (never fall through to Pass 2 and emit a false predicate UNEXPECTED_INPUT_TYPE).
    for c in [&conf, &legacy_conf] {
        let err = compile_sql_with_views(
            "SELECT CASE WHEN 1 THEN DATE '2020-01-01' ELSE 1 END",
            &views,
            c.clone(),
        )
        .expect_err("Unknown compat must fail closed");
        assert_eq!(err.code(), Code::Unimplemented, "{err}");
        assert!(err.message().contains("U-branch-types"), "{err}");
    }

    // P1-1, P1-2, P1-3, P2-5, P2-6, P2-7, P2-11 runtime & lazy-evaluation regressions (ANSI + Legacy):
    for ansi in ["true", "false"] {
        let mut c_map = crate::default_conf();
        c_map.insert("spark.sql.ansi.enabled".into(), ansi.into());

        // P1-1: intermediate i32 overflow on make_ym_interval (including literals!)
        for sql in [
            "SELECT make_ym_interval(178956971, -5)",
            "SELECT make_ym_interval(-178956971, 4)",
            "SELECT make_ym_interval(178956971, -11)",
        ] {
            let plan = compile_sql_with_views(sql, &views, c_map.clone()).expect(sql);
            let err = run_embedded(&db, &plan).expect_err(sql);
            assert!(
                err.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION"),
                "{sql} ansi={ansi}: got {err}"
            );
        }

        // P1-2: multi-byte UTF-8 boundary strings never panic
        let p_utf8 = compile_sql_with_views(
            "SELECT TRY_CAST('1234567€' AS INTERVAL MONTH), TRY_CAST('1234567€' AS INTERVAL DAY), CAST('1-2\x7f' AS INTERVAL YEAR TO MONTH), TRY_CAST('INTERVAL\u{00a0}''1''\u{00a0}DAY' AS INTERVAL DAY), TRY_CAST('106751992' AS INTERVAL DAY), TRY_CAST('|1' AS INTERVAL MONTH), INTERVAL '1' '2' YEAR, CAST('-0.5' AS INTERVAL SECOND)",
            &views,
            c_map.clone(),
        )
        .expect("utf8/ws/coalesce");
        let rows = flatten_rows_display(&run_embedded(&db, &p_utf8).expect("run utf8/ws/coalesce"));
        assert_eq!(
            rows,
            vec![vec![
                "NULL",
                "NULL",
                "ym:14",
                "NULL",
                "NULL",
                "NULL",
                "ym:144",
                "dt:-500000",
            ]]
        );
        let p_bad_utf8 = compile_sql_with_views("SELECT CAST('1234567€' AS INTERVAL DAY)", &views, c_map.clone())
            .expect("compile bad utf8");
        let err_utf8 = run_embedded(&db, &p_bad_utf8).expect_err("bad utf8 cast");
        assert!(err_utf8.contains("INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING_WITH_NOTICE"));

        // P1-3: MAX(-TRY_CAST(...)) FILTER (WHERE keep) on VALUES with i32::MIN / i64::MIN!
        let p_flt_ym = compile_sql_with_views(
            "SELECT MAX(-TRY_CAST(s AS INTERVAL MONTH)) FILTER (WHERE keep) FROM VALUES ('-2147483648', false), ('1', true) AS t(s, keep)",
            &views,
            c_map.clone(),
        )
        .expect("compile flt ym");
        assert_eq!(
            flatten_rows_display(&run_embedded(&db, &p_flt_ym).expect("run flt ym")),
            vec![vec!["ym:-1".to_string()]]
        );
        let p_flt_dt = compile_sql_with_views(
            "SELECT MAX(-TRY_CAST(s AS INTERVAL DAY TO SECOND)) FILTER (WHERE keep) FROM VALUES ('-106751991 04:00:54.775808', false), ('0 00:00:01', true) AS t(s, keep)",
            &views,
            c_map.clone(),
        )
        .expect("compile flt dt");
        assert_eq!(
            flatten_rows_display(&run_embedded(&db, &p_flt_dt).expect("run flt dt")),
            vec![vec!["dt:-1000000".to_string()]]
        );
        // FIRST(-TRY_CAST(...)) must be recognized as fallible and rejected with U-first-last
        let first_err = compile_sql_with_views(
            "SELECT FIRST(-TRY_CAST(s AS INTERVAL MONTH)) FROM VALUES ('-2147483648'), ('1') AS t(s)",
            &views,
            c_map.clone(),
        )
        .expect_err("fallible FIRST must be guarded");
        assert_eq!(first_err.code(), Code::Unimplemented);

        // P2-6: DATE - INTERVAL '-178956970 years -8 months' -> runtime overflow & lazy under IF(false, ...)
        let p_date_ovf = compile_sql_with_views(
            "SELECT DATE '1970-01-01' - INTERVAL '-178956970 years -8 months'",
            &views,
            c_map.clone(),
        )
        .expect("compile date - min ym");
        let err_date_ovf = run_embedded(&db, &p_date_ovf).expect_err("run date - min ym");
        assert!(
            err_date_ovf.contains("INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION"),
            "ansi={ansi}: got {err_date_ovf}"
        );
        let p_date_lazy = compile_sql_with_views(
            "SELECT IF(false, DATE '1970-01-01' - INTERVAL '-178956970 years -8 months', DATE '1970-01-01')",
            &views,
            c_map.clone(),
        )
        .expect("compile lazy date - min ym");
        let rows_lazy = flatten_rows_display(&run_embedded(&db, &p_date_lazy).expect("run lazy date"));
        assert_eq!(rows_lazy, vec![vec!["date:0".to_string()]]);
    }

    // 3. Deferred Batch D2 & CalendarInterval features stay cleanly UNIMPLEMENTED
    for sql in [
        "SELECT INTERVAL '1' YEAR + INTERVAL '1' MONTH",
        "SELECT INTERVAL '1' YEAR * 2",
        "SELECT INTERVAL '1' DAY / 2",
        "SELECT ABS(INTERVAL '-1' YEAR)",
        "SELECT CAST(1 AS INTERVAL YEAR)",
        "SELECT CAST(INTERVAL '1' YEAR AS INT)",
        "SELECT make_interval(1, 2)",
        "SELECT CAST('1 second' AS INTERVAL)",
    ] {
        let err = compile_sql_with_views(sql, &views, conf.clone()).expect_err(sql);
        assert_eq!(err.code(), Code::Unimplemented, "{sql}: {err}");
    }
}

#[tokio::test]
async fn d1_live_pyspark_4_3_0_connect_e2e_parity() {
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
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession

queries = [
    "SELECT INTERVAL '1-2' YEAR TO MONTH, INTERVAL -'-1-2' YEAR TO MONTH, INTERVAL 1 YEAR - 2 MONTH, INTERVAL '178956970-7' YEAR TO MONTH, INTERVAL '-178956970-8' YEAR TO MONTH",
    "SELECT INTERVAL '1 02:03:04.567890' DAY TO SECOND, INTERVAL '1 02:03' DAY TO MINUTE, INTERVAL '1 02' DAY TO HOUR, INTERVAL '-106751991 04:00:54.775808' DAY TO SECOND, INTERVAL 3 WEEK 8 MILLISECOND 9 MICROSECOND, INTERVAL '-0.5' SECOND, CAST('-0 00:00:00.5' AS INTERVAL DAY TO SECOND), CAST('-1.5' AS INTERVAL SECOND)",
    "SELECT make_ym_interval(), make_ym_interval(2), make_ym_interval(-1, 2), make_dt_interval(), make_dt_interval(1, 2, 3, 4.005006)",
    "SELECT CAST(INTERVAL '1-5' YEAR TO MONTH AS INTERVAL YEAR), CAST(INTERVAL '-1-5' YEAR TO MONTH AS INTERVAL YEAR), CAST(INTERVAL '-1 02:03:04.5' DAY TO SECOND AS INTERVAL DAY TO MINUTE), CAST(INTERVAL '3-1' YEAR TO MONTH AS STRING), CAST('3 00:00:01' AS INTERVAL DAY TO SECOND), TRY_CAST('bad' AS INTERVAL YEAR TO MONTH)",
    "SELECT COALESCE(CAST(NULL AS INTERVAL YEAR), INTERVAL '2' MONTH), GREATEST(INTERVAL '1' YEAR, INTERVAL '14' MONTH), LEAST(INTERVAL '1' DAY, INTERVAL '25' HOUR), INTERVAL '1' DAY > INTERVAL '1' HOUR, -INTERVAL '-1 year 1 month'",
]

# 1. Run live stock Apache Spark 4.3.0 to obtain ground-truth schema (names, types, nullability)
#    and bijective ANSI string values + NULL validity for every column.
spark = (
    ClassicSparkSession.builder.master("local[1]")
    .appName("goose-d1-oracle")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("OFF")
oracle = []
try:
    for q in queries:
        df = spark.sql(q)
        fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in df.schema.fields]
        # Rename positionally via toDF so duplicate auto-generated column names don't collide,
        # then CAST each column to STRING (bijective ANSI representation across full i32/i64 range).
        col_names = [f"c{i}" for i in range(len(fields))]
        str_rows = [
            list(r)
            for r in df.toDF(*col_names)
            .selectExpr(*[f"CAST({c} AS STRING) AS {c}" for c in col_names])
            .collect()
        ]
        oracle.append((q, fields, str_rows))
finally:
    spark.stop()

# 2. Run identical queries on Goose Connect via PySpark Connect `_to_table()` and verify:
#    - Exact column names, Spark data types, and nullability match live Spark 4.3.0
#    - Exact Arrow validity bitmaps and bijective ANSI string round-trip match live Spark 4.3.0
session = ConnectSparkSession.builder.remote(sys.argv[1]).create()
try:
    for q, exp_fields, exp_str_rows in oracle:
        df = session.sql(q)
        table, schema = df._to_table()
        got_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in schema.fields]
        assert got_fields == exp_fields, f"{q}: schema mismatch\n  got={got_fields}\n  exp={exp_fields}"
        # Verify Arrow column validity bitmaps directly against Spark's NULLs
        for col_idx, col in enumerate(table.columns):
            valid_list = col.is_valid().to_pylist()
            for row_idx, got_valid in enumerate(valid_list):
                exp_valid = exp_str_rows[row_idx][col_idx] is not None
                assert got_valid == exp_valid, f"{q} col {col_idx} row {row_idx}: validity {got_valid} != {exp_valid}"
        # Directly verify raw Arrow physical values from the FIRST `_to_table()` response against
        # Spark 4.3.0 ground-truth values (not only via a second server-side CAST query!).
        raw_rows = runner.extract_arrow_table(table, schema)
        assert len(raw_rows) == len(exp_str_rows)
        def parse_spark_ansi_ym_months(s):
            # Parse Spark ANSI string: INTERVAL '[-]<y>-<m>' / INTERVAL '[-]<y>' YEAR / INTERVAL '[-]<m>' MONTH
            body = s.split("'")[1]
            sign = -1 if body.startswith("-") else 1
            body = body.lstrip("+-")
            if "-" in body:
                y, m = body.split("-")
                return sign * (int(y) * 12 + int(m))
            if s.endswith("YEAR"):
                return sign * int(body) * 12
            return sign * int(body)
        def parse_spark_ansi_dt_micros(s):
            body = s.split("'")[1]
            sign = -1 if body.startswith("-") else 1
            body = body.lstrip("+-")
            if " " in body:
                d_s, rest = body.split(" ")
                days = int(d_s)
            elif s.endswith("DAY"):
                return sign * int(body) * 86_400_000_000
            else:
                days, rest = 0, body
            if s.endswith("HOUR") and ":" not in rest:
                hours, mins, secs, frac = int(rest), 0, 0, 0
            elif s.endswith("MINUTE") and ":" not in rest:
                hours, mins, secs, frac = 0, int(rest), 0, 0
            elif s.endswith("SECOND") and ":" not in rest:
                hours, mins = 0, 0
                if "." in rest:
                    ss, fs = rest.split(".")
                    secs, frac = int(ss), int(fs.ljust(6, "0")[:6])
                else:
                    secs, frac = int(rest), 0
            else:
                parts = rest.split(":")
                if len(parts) == 3:
                    hours, mins = int(parts[0]), int(parts[1])
                    sf = parts[2]
                    if "." in sf:
                        ss, fs = sf.split(".")
                        secs, frac = int(ss), int(fs.ljust(6, "0")[:6])
                    else:
                        secs, frac = int(sf), 0
                elif len(parts) == 2 and s.endswith("MINUTE"):
                    hours, mins, secs, frac = int(parts[0]), int(parts[1]), 0, 0
                else:
                    hours, mins = 0, int(parts[0])
                    sf = parts[1]
                    if "." in sf:
                        ss, fs = sf.split(".")
                        secs, frac = int(ss), int(fs.ljust(6, "0")[:6])
                    else:
                        secs, frac = int(sf), 0
            return sign * (days * 86_400_000_000 + hours * 3_600_000_000 + mins * 60_000_000 + secs * 1_000_000 + frac)
        for row_idx, (raw_row, exp_row) in enumerate(zip(raw_rows, exp_str_rows)):
            for col_idx, (raw_val, exp_str, (_, typ, _)) in enumerate(zip(raw_row, exp_row, exp_fields)):
                if exp_str is None:
                    assert raw_val is None, f"{q} col {col_idx}: expected None, got {raw_val!r}"
                elif typ.startswith("interval year") or typ == "interval month":
                    exp_months = parse_spark_ansi_ym_months(exp_str)
                    assert raw_val == {"ym_interval": exp_months}, (
                        f"{q} col {col_idx}: raw YM Arrow {raw_val!r} != {exp_months} (Spark={exp_str})"
                    )
                elif typ.startswith("interval "):
                    exp_micros = parse_spark_ansi_dt_micros(exp_str)
                    assert raw_val == {"dt_interval": exp_micros}, (
                        f"{q} col {col_idx}: raw DT Arrow {raw_val!r} != {exp_micros} (Spark={exp_str})"
                    )
                elif typ == "boolean":
                    assert raw_val == (exp_str == "true"), f"{q} col {col_idx}: raw bool {raw_val!r} != {exp_str}"
                else:
                    assert raw_val == exp_str, f"{q} col {col_idx}: raw val {raw_val!r} != {exp_str!r}"
        # Also verify server-side CAST(... AS STRING) matches Spark 4.3.0 verbatim
        col_names = [f"c{i}" for i in range(len(exp_fields))]
        c_tbl, c_schema = (
            df.toDF(*col_names)
            .selectExpr(*[f"CAST({c} AS STRING) AS {c}" for c in col_names])
            ._to_table()
        )
        got_str_rows = runner.extract_arrow_table(c_tbl, c_schema)
        assert got_str_rows == exp_str_rows, f"{q}: values mismatch\n  got={got_str_rows}\n  exp={exp_str_rows}"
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
        "PySpark D1 E2E failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn d1_kernel_utf8_boundaries_bounded_alloc_and_overflow_invariants() {
    use crate::spark_kernels::{
        KernelDtField as KDT, KernelYmField as KYM, cast_string_to_dt_interval,
        cast_string_to_ym_interval, make_ym_interval_checked, string_to_interval,
        try_cast_string_to_dt_interval, try_cast_string_to_ym_interval,
    };

    // P1-1: intermediate i32 overflow
    assert_eq!(make_ym_interval_checked(178_956_971, -5), None);
    assert_eq!(make_ym_interval_checked(-178_956_971, 4), None);
    assert_eq!(make_ym_interval_checked(178_956_971, -11), None);
    assert_eq!(make_ym_interval_checked(178_956_970, 7), Some(i32::MAX));
    assert_eq!(make_ym_interval_checked(-178_956_970, -8), Some(i32::MIN));

    // P1-2: multi-byte UTF-8 boundary strings never panic
    for s in ["1234567€", "12345678€", "€123456789", "interval€", "1 €", "1€", "€"] {
        assert_eq!(try_cast_string_to_ym_interval(s, KYM::Month, KYM::Month), None);
        assert_eq!(try_cast_string_to_dt_interval(s, KDT::Day, KDT::Day), None);
        assert!(cast_string_to_ym_interval(s, KYM::Month, KYM::Month).is_err());
        assert!(cast_string_to_dt_interval(s, KDT::Day, KDT::Day).is_err());
        assert!(string_to_interval(s).is_err());
    }

    // P1-4: 100K-delimiter malformed strings fail swiftly with O(1) bounded memory
    let colons = ":".repeat(100_000);
    assert_eq!(try_cast_string_to_dt_interval(&colons, KDT::Hour, KDT::Second), None);
    let day_colons = format!("1 {colons}");
    assert_eq!(try_cast_string_to_dt_interval(&day_colons, KDT::Day, KDT::Second), None);
    let words = format!("INTERVAL '1' {}", "a ".repeat(100_000));
    assert_eq!(try_cast_string_to_ym_interval(&words, KYM::Year, KYM::Month), None);
    assert_eq!(try_cast_string_to_dt_interval(&words, KDT::Day, KDT::Second), None);

    // P2-5/11 + Opus P2-1: DEL 0x7F trim, NBSP rejection, and all 3 documented intentional divergences
    assert_eq!(cast_string_to_ym_interval("1-2\x7f", KYM::Year, KYM::Month).unwrap(), 14);
    assert_eq!(
        try_cast_string_to_dt_interval("INTERVAL\u{00a0}'1'\u{00a0}DAY", KDT::Day, KDT::Day),
        None
    );
    // Intentional divergence #1: single-field overflow checked (error under CAST, NULL under TRY_CAST)
    assert_eq!(try_cast_string_to_dt_interval("106751992", KDT::Day, KDT::Day), None);
    assert_eq!(try_cast_string_to_ym_interval("4611686018427387904", KYM::Year, KYM::Year), None);
    assert!(matches!(
        cast_string_to_dt_interval("106751992", KDT::Day, KDT::Day),
        Err(crate::spark_kernels::IntervalParseErr::SparkIllegalArgument {
            condition: "INVALID_INTERVAL_FORMAT.INTERVAL_PARSING",
            ..
        })
    ));
    // Intentional divergence #2: pipe `|` sign regex typo rejected
    assert_eq!(try_cast_string_to_ym_interval("|1", KYM::Month, KYM::Month), None);
    // Intentional divergence #3: negative sub-second `-0.5` preserves minus sign (-500_000 us)
    assert_eq!(cast_string_to_dt_interval("-0.5", KDT::Second, KDT::Second).unwrap(), -500_000);
    // Round 2 P1-1 defensive check: get_duration_micros rejects non-zero months
    assert!(crate::spark_kernels::get_duration_micros(crate::spark_kernels::CalendarInterval {
        months: 1,
        days: 1,
        micros: 0,
    })
    .is_err());
}
