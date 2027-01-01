//! Gate P1 end-to-end verification suite covering:
//! 1. TPC-H Q6 & Q1 over multi-file Parquet datasets (Embedded + 2-worker DistributedCluster),
//! 2. Forced tight-memory (256 KiB) radix spill for grouped `spark.sum` & `spark.avg`,
//! 3. Aggregate & Decimal scalar semantic edge cases (ANSI/TRY/LEGACY, overflow, NULLs,
//!    empty inputs, FILTER clauses, IcebergTable scan lowering),
//! 4. PySpark 4.3.0 parity export & Q1 warm performance comparison vs native GooseDB SQL.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use arrow_array::{
    Array, Date32Array, Decimal128Array, Int64Array, RecordBatch, StringArray, cast::AsArray,
};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer, RoutingMode};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_plan::{PlanNode, ScanBinding};
use parquet::arrow::ArrowWriter;

use super::{PlanBackend, RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::errors::{SparkError, SparkExceptionKind};
use crate::logical::{Read, Snapshot};
use crate::lower_plan::lower_read_to_plan;
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-gate-p1-{prefix}-{}-{}",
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
    control: ControlPlane,
    shutdown: async_shutdown::Shutdown,
    handle: Option<tokio::task::JoinHandle<Result<(), String>>>,
}

impl HttpServerGuard {
    async fn start(control: ControlPlane) -> Self {
        let server = HttpControlServer::bind("127.0.0.1:0", control.clone())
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
            control,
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
    _workers: Vec<WorkerNode>,
}

impl DistributedCluster {
    async fn start() -> Self {
        let registry = spark_udf_registry();
        let mut cfg = ControlPlaneConfig {
            num_threads: 2,
            mode: "coordinator".into(),
            // Force distributed scale-out even on moderate Parquet datasets so Gate P1 tests
            // exercise real 2-worker Partial -> Exchange -> Final UDAF execution.
            scale_out_threshold_bytes: 1,
            udf_registry: Arc::clone(&registry),
            ..Default::default()
        };
        cfg.allow_local_paths = true;
        let control = ControlPlane::new(cfg);

        let mut workers = Vec::new();
        for worker_name in ["p1_w1", "p1_w2"] {
            let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
            wcfg.udf_registry = Arc::clone(&registry);
            let worker = WorkerNode::start_with_storage(
                "127.0.0.1:0",
                wcfg,
                goose_lakehouse::io_storage_provider(),
            )
            .expect("start WorkerNode");
            control
                .register_worker(worker_name.into(), worker.addr(), None, 2)
                .expect("register worker");
            workers.push(worker);
        }

        let server = HttpServerGuard::start(control).await;
        Self {
            server,
            _workers: workers,
        }
    }

    fn client(&self) -> RemotePlanClient {
        RemotePlanClient::new(&self.server.url).expect("build RemotePlanClient")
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

fn analyze_sql_with_conf(sql: &str, settings: HashMap<String, String>) -> Read {
    let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    let requests = sources::collect(&plan, &settings);
    let cancelled = AtomicBool::new(false);
    let mut evidence = EvidenceMap::new();
    for (key, req) in requests {
        let ev = req.discovery.and_then(|disc| match disc {
            Discovery::None => Ok(Evidence::None),
            Discovery::LocalParquetFooters(raw) => {
                crate::files::discover(&raw, &cancelled).map(|d| Evidence::LocalParquetFooters(Arc::new(d)))
            }
            Discovery::Schema(_) => panic!("unexpected remote schema discovery in unit test"),
        });
        evidence.insert(key, ev);
    }
    let snap = Snapshot { settings, now: 0 };
    crate::analyze::analyze(plan, &snap, &evidence)
        .unwrap_or_else(|e| panic!("analyze {sql}: {e}"))
}

fn analyze_sql(sql: &str) -> Read {
    analyze_sql_with_conf(sql, HashMap::new())
}

/// Deterministic TPC-H `lineitem` row generator across `num_files` Parquet files.
/// Returns generated rows so tests can compute an independent exact reference answer.
#[derive(Clone, Debug)]
struct LineitemRow {
    quantity: i128,      // DECIMAL(12, 2) unscaled
    extendedprice: i128, // DECIMAL(12, 2) unscaled
    discount: i128,      // DECIMAL(12, 2) unscaled
    tax: i128,           // DECIMAL(12, 2) unscaled
    returnflag: &'static str,
    linestatus: &'static str,
    shipdate: i32, // days since 1970-01-01
}

fn civil_days(y: i32, m: u32, d: u32) -> i32 {
    let date = chrono::NaiveDate::from_ymd_opt(y, m, d).expect("valid date");
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    date.signed_duration_since(epoch).num_days() as i32
}

fn generate_lineitem_parquet(
    dir: &Path,
    num_files: usize,
    rows_per_file: usize,
) -> Vec<LineitemRow> {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("l_orderkey", ArrowType::Int64, false),
        ArrowField::new("l_quantity", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_extendedprice", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_discount", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_tax", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_returnflag", ArrowType::Utf8, false),
        ArrowField::new("l_linestatus", ArrowType::Utf8, false),
        ArrowField::new("l_shipdate", ArrowType::Date32, false),
        ArrowField::new("l_comment", ArrowType::Utf8, false),
    ]));

    let d_start = civil_days(1992, 1, 1);
    let d_span = (civil_days(1998, 12, 31) - d_start) as u64;
    let d_1995_06 = civil_days(1995, 6, 17);

    let mut all_rows = Vec::with_capacity(num_files * rows_per_file);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };

    for file_idx in 0..num_files {
        let mut orderkeys = Vec::with_capacity(rows_per_file);
        let mut quantities = Vec::with_capacity(rows_per_file);
        let mut prices = Vec::with_capacity(rows_per_file);
        let mut discounts = Vec::with_capacity(rows_per_file);
        let mut taxes = Vec::with_capacity(rows_per_file);
        let mut flags = Vec::with_capacity(rows_per_file);
        let mut statuses = Vec::with_capacity(rows_per_file);
        let mut shipdates = Vec::with_capacity(rows_per_file);
        let mut comments = Vec::with_capacity(rows_per_file);

        for r in 0..rows_per_file {
            let orderkey = (file_idx * rows_per_file + r + 1) as i64;
            let qty_units = (next_u64() % 50 + 1) as i128; // 1.00 .. 50.00
            let quantity = qty_units * 100;
            let unit_price_cents = (next_u64() % 100_000 + 90_000) as i128; // 900.00 .. 1899.99
            let extendedprice = qty_units * unit_price_cents;
            let discount = (next_u64() % 11) as i128; // 0.00 .. 0.10
            let tax = (next_u64() % 9) as i128; // 0.00 .. 0.08
            let shipdate = d_start + (next_u64() % d_span) as i32;
            let (returnflag, linestatus) = if shipdate <= d_1995_06 {
                let rf = if next_u64() % 2 == 0 { "A" } else { "R" };
                (rf, "F")
            } else {
                ("N", if next_u64() % 5 == 0 { "F" } else { "O" })
            };

            orderkeys.push(orderkey);
            quantities.push(quantity);
            prices.push(extendedprice);
            discounts.push(discount);
            taxes.push(tax);
            flags.push(returnflag);
            statuses.push(linestatus);
            shipdates.push(shipdate);
            comments.push(format!("lineitem-comment-{orderkey}"));

            all_rows.push(LineitemRow {
                quantity,
                extendedprice,
                discount,
                tax,
                returnflag,
                linestatus,
                shipdate,
            });
        }

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(orderkeys)),
                Arc::new(
                    Decimal128Array::from(quantities)
                        .with_precision_and_scale(12, 2)
                        .unwrap(),
                ),
                Arc::new(
                    Decimal128Array::from(prices)
                        .with_precision_and_scale(12, 2)
                        .unwrap(),
                ),
                Arc::new(
                    Decimal128Array::from(discounts)
                        .with_precision_and_scale(12, 2)
                        .unwrap(),
                ),
                Arc::new(
                    Decimal128Array::from(taxes)
                        .with_precision_and_scale(12, 2)
                        .unwrap(),
                ),
                Arc::new(StringArray::from(flags)),
                Arc::new(StringArray::from(statuses)),
                Arc::new(Date32Array::from(shipdates)),
                Arc::new(StringArray::from(comments)),
            ],
        )
        .expect("build lineitem batch");

        let file_path = dir.join(format!("part-{file_idx:02}.parquet"));
        let file = File::create(&file_path).expect("create parquet file");
        let mut writer = ArrowWriter::try_new(file, schema.clone(), None).expect("init ArrowWriter");
        writer.write(&batch).expect("write parquet batch");
        writer.close().expect("close parquet file");
    }

    all_rows
}

fn half_up_div_i128(sum: i128, count: i64, scale_mul: i128) -> i128 {
    let neg = sum < 0;
    let num = sum.unsigned_abs() * (scale_mul as u128);
    let den = count as u128;
    let mut q = num / den;
    let r = num % den;
    if r * 2 >= den {
        q += 1;
    }
    let v = q as i128;
    if neg { -v } else { v }
}

fn reference_tpch_q6(rows: &[LineitemRow]) -> i128 {
    let lo = civil_days(1994, 1, 1);
    let hi = civil_days(1995, 1, 1);
    let mut sum: i128 = 0;
    for r in rows {
        if r.shipdate >= lo
            && r.shipdate < hi
            && r.discount >= 5
            && r.discount <= 7
            && r.quantity < 2400
        {
            sum += r.extendedprice * r.discount;
        }
    }
    sum
}

#[derive(Debug, PartialEq, Eq)]
struct Q1ExpectedRow {
    returnflag: String,
    linestatus: String,
    sum_qty: i128,        // DECIMAL(22, 2)
    sum_base_price: i128, // DECIMAL(22, 2)
    sum_disc_price: i128, // DECIMAL(36, 4)
    sum_charge: i128,     // DECIMAL(38, 6)
    avg_qty: i128,        // DECIMAL(16, 6)
    avg_price: i128,      // DECIMAL(16, 6)
    avg_disc: i128,       // DECIMAL(16, 6)
    count_order: i64,
}

fn reference_tpch_q1(rows: &[LineitemRow]) -> Vec<Q1ExpectedRow> {
    let cutoff = civil_days(1998, 9, 2);
    let mut groups: BTreeMap<(String, String), (i128, i128, i128, i128, i128, i64)> =
        BTreeMap::new();
    for r in rows {
        if r.shipdate <= cutoff {
            let entry = groups
                .entry((r.returnflag.to_owned(), r.linestatus.to_owned()))
                .or_default();
            let disc_price = r.extendedprice * (100 - r.discount);
            let charge = disc_price * (100 + r.tax);
            entry.0 += r.quantity;
            entry.1 += r.extendedprice;
            entry.2 += disc_price;
            entry.3 += charge;
            entry.4 += r.discount;
            entry.5 += 1;
        }
    }
    groups
        .into_iter()
        .map(
            |((rf, ls), (sum_qty, sum_price, sum_disc_price, sum_charge, sum_disc, cnt))| {
                Q1ExpectedRow {
                    returnflag: rf,
                    linestatus: ls,
                    sum_qty,
                    sum_base_price: sum_price,
                    sum_disc_price,
                    sum_charge,
                    avg_qty: half_up_div_i128(sum_qty, cnt, 10_000),
                    avg_price: half_up_div_i128(sum_price, cnt, 10_000),
                    avg_disc: half_up_div_i128(sum_disc, cnt, 10_000),
                    count_order: cnt,
                }
            },
        )
        .collect()
}

fn extract_q1_rows(batches: &[RecordBatch]) -> Vec<Q1ExpectedRow> {
    let mut out = Vec::new();
    for b in batches {
        let rf_col = arrow_cast::cast(b.column(0), &ArrowType::Utf8).unwrap();
        let ls_col = arrow_cast::cast(b.column(1), &ArrowType::Utf8).unwrap();
        let rf = rf_col.as_string::<i32>();
        let ls = ls_col.as_string::<i32>();
        let c2 = b.column(2).as_primitive::<arrow_array::types::Decimal128Type>();
        let c3 = b.column(3).as_primitive::<arrow_array::types::Decimal128Type>();
        let c4 = b.column(4).as_primitive::<arrow_array::types::Decimal128Type>();
        let c5 = b.column(5).as_primitive::<arrow_array::types::Decimal128Type>();
        let c6 = b.column(6).as_primitive::<arrow_array::types::Decimal128Type>();
        let c7 = b.column(7).as_primitive::<arrow_array::types::Decimal128Type>();
        let c8 = b.column(8).as_primitive::<arrow_array::types::Decimal128Type>();
        let c9 = b.column(9).as_primitive::<arrow_array::types::Int64Type>();
        for r in 0..b.num_rows() {
            out.push(Q1ExpectedRow {
                returnflag: rf.value(r).to_owned(),
                linestatus: ls.value(r).to_owned(),
                sum_qty: c2.value(r),
                sum_base_price: c3.value(r),
                sum_disc_price: c4.value(r),
                sum_charge: c5.value(r),
                avg_qty: c6.value(r),
                avg_price: c7.value(r),
                avg_disc: c8.value(r),
                count_order: c9.value(r),
            });
        }
    }
    out
}

fn assert_spark_overflow(err: &SparkError, expected_alt: &str, label: &str) {
    assert_eq!(err.condition, "ARITHMETIC_OVERFLOW", "{label}: {err:?}");
    assert_eq!(err.sql_state.as_deref(), Some("22003"), "{label}: {err:?}");
    assert_eq!(err.exception_kind, SparkExceptionKind::Arithmetic, "{label}: {err:?}");
    assert!(
        err.params
            .iter()
            .any(|(k, v)| k == "alternative" && v.contains(expected_alt)),
        "{label}: expected alternative containing '{expected_alt}', got {:?}",
        err.params
    );
}

#[tokio::test]
async fn gate_p1_tpch_q6_and_q1_embedded_and_distributed() {
    let dir = TempDir::new("tpch");
    let rows = generate_lineitem_parquet(dir.path(), 4, 5_000);
    assert_eq!(rows.len(), 20_000);

    let parquet_ref = format!("parquet.`{}`", dir.path().display());

    // --- TPC-H Q6 ---
    let q6_sql = format!(
        "SELECT SUM(l_extendedprice * l_discount) AS revenue \
         FROM {parquet_ref} \
         WHERE l_shipdate >= DATE '1994-01-01' \
           AND l_shipdate < DATE '1995-01-01' \
           AND l_discount >= 0.05 \
           AND l_discount <= 0.07 \
           AND l_quantity < 24"
    );
    let q6_read = analyze_sql(&q6_sql);
    let q6_env = lower_read_to_plan(&q6_read).expect("lower TPC-H Q6");

    // Verify ParquetFiles binding + column projection skips unused columns (9 cols -> 4 cols).
    assert_eq!(q6_env.scans.len(), 1);
    match &q6_env.scans[0] {
        ScanBinding::ParquetFiles { locations } => assert_eq!(locations.len(), 4),
        other => panic!("expected ScanBinding::ParquetFiles, got {other:?}"),
    }
    let scan_proj = q6_env
        .nodes
        .iter()
        .find_map(|n| match n {
            PlanNode::TableScan { projection, .. } => projection.as_ref(),
            _ => None,
        })
        .expect("TableScan must carry projection");
    assert_eq!(
        scan_proj.len(),
        4,
        "Q6 should only project 4 of 9 columns, got {scan_proj:?}"
    );

    let expected_q6 = reference_tpch_q6(&rows);
    let db = open_embedded_db();
    let embedded = PlanBackend::Embedded(Arc::clone(&db));

    let emb_q6 = embedded
        .execute_envelope(&q6_env)
        .await
        .expect("execute embedded TPC-H Q6");
    assert_eq!(emb_q6.len(), 1);
    assert_eq!(emb_q6[0].num_rows(), 1);
    assert_eq!(emb_q6[0].schema().field(0).name(), "revenue");
    assert_eq!(
        emb_q6[0].schema().field(0).data_type(),
        &ArrowType::Decimal128(35, 4)
    );
    let emb_rev = emb_q6[0]
        .column(0)
        .as_primitive::<arrow_array::types::Decimal128Type>()
        .value(0);
    assert_eq!(emb_rev, expected_q6);

    // --- TPC-H Q1 ---
    let q1_sql = format!(
        "SELECT \
           l_returnflag, \
           l_linestatus, \
           SUM(l_quantity) AS sum_qty, \
           SUM(l_extendedprice) AS sum_base_price, \
           SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price, \
           SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge, \
           AVG(l_quantity) AS avg_qty, \
           AVG(l_extendedprice) AS avg_price, \
           AVG(l_discount) AS avg_disc, \
           COUNT(*) AS count_order \
         FROM {parquet_ref} \
         WHERE l_shipdate <= DATE '1998-09-02' \
         GROUP BY l_returnflag, l_linestatus \
         ORDER BY l_returnflag, l_linestatus"
    );
    let q1_read = analyze_sql(&q1_sql);
    let q1_env = lower_read_to_plan(&q1_read).expect("lower TPC-H Q1");

    // Verify column projection skips l_orderkey and l_comment (9 cols -> 7 cols).
    let q1_proj = q1_env
        .nodes
        .iter()
        .find_map(|n| match n {
            PlanNode::TableScan { projection, .. } => projection.as_ref(),
            _ => None,
        })
        .expect("Q1 TableScan projection");
    assert_eq!(
        q1_proj.len(),
        7,
        "Q1 should project 7 of 9 columns, got {q1_proj:?}"
    );

    let expected_q1 = reference_tpch_q1(&rows);
    let emb_q1 = embedded
        .execute_envelope(&q1_env)
        .await
        .expect("execute embedded TPC-H Q1");
    let q1_schema = emb_q1[0].schema();
    assert_eq!(q1_schema.field(2).data_type(), &ArrowType::Decimal128(22, 2));
    assert_eq!(q1_schema.field(3).data_type(), &ArrowType::Decimal128(22, 2));
    assert_eq!(q1_schema.field(4).data_type(), &ArrowType::Decimal128(36, 4));
    assert_eq!(q1_schema.field(5).data_type(), &ArrowType::Decimal128(38, 6));
    assert_eq!(q1_schema.field(6).data_type(), &ArrowType::Decimal128(16, 6));
    assert_eq!(q1_schema.field(7).data_type(), &ArrowType::Decimal128(16, 6));
    assert_eq!(q1_schema.field(8).data_type(), &ArrowType::Decimal128(16, 6));
    assert_eq!(q1_schema.field(9).data_type(), &ArrowType::Int64);
    assert_eq!(extract_q1_rows(&emb_q1), expected_q1);

    // --- Remote HTTP 2-worker DistributedCluster for Q6 & Q1 ---
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();

    let dist_q6_direct = cluster
        .server
        .control
        .execute_plan(&q6_env, None)
        .expect("control-plane distributed Q6");
    assert_eq!(dist_q6_direct.routing_mode, RoutingMode::DistributedCluster);

    let dist_q6_http = client
        .execute_plan_job_mode(&q6_env)
        .await
        .expect("HTTP job-mode distributed Q6");
    assert_eq!(
        dist_q6_http.routing_mode.as_deref(),
        Some("DistributedCluster")
    );
    let dist_rev = dist_q6_http.batches[0]
        .column(0)
        .as_primitive::<arrow_array::types::Decimal128Type>()
        .value(0);
    assert_eq!(dist_rev, expected_q6);

    let dist_q1_direct = cluster
        .server
        .control
        .execute_plan(&q1_env, None)
        .expect("control-plane distributed Q1");
    assert_eq!(dist_q1_direct.routing_mode, RoutingMode::DistributedCluster);

    let dist_q1_http = client
        .execute_plan_job_mode(&q1_env)
        .await
        .expect("HTTP job-mode distributed Q1");
    assert_eq!(
        dist_q1_http.routing_mode.as_deref(),
        Some("DistributedCluster")
    );
    assert_eq!(extract_q1_rows(&dist_q1_http.batches), expected_q1);

    // Verify HAVING above Aggregate on multi-file Parquet.
    let having_sql = format!(
        "SELECT l_returnflag, COUNT(*) AS cnt, SUM(l_quantity) AS total_qty \
         FROM {parquet_ref} \
         GROUP BY l_returnflag \
         HAVING COUNT(*) > 5000 \
         ORDER BY l_returnflag"
    );
    let having_env = lower_read_to_plan(&analyze_sql(&having_sql)).expect("lower HAVING");
    let emb_having = embedded.execute_envelope(&having_env).await.expect("embedded HAVING");
    let dist_having = client.execute_plan(&having_env).await.expect("distributed HAVING");
    assert_eq!(emb_having.len(), dist_having.batches.len());
    let emb_total_rows: usize = emb_having.iter().map(RecordBatch::num_rows).sum();
    let dist_total_rows: usize = dist_having.batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(emb_total_rows, dist_total_rows);
    assert!(emb_total_rows >= 1);

    cluster.stop().await;
}

#[test]
fn gate_p1_forced_tight_memory_spill_sum_and_avg() {
    let parquet_dir = TempDir::new("spill-data");
    let scratch_dir = TempDir::new("spill-scratch");

    // 3,000 groups x 2 rows + 1 overflowing row for group 0 (Decimal + Int64).
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("grp", ArrowType::Int64, false),
        ArrowField::new("ival", ArrowType::Int64, false),
        ArrowField::new("dval", ArrowType::Decimal128(38, 0), false),
    ]));
    let max_dec38: i128 = 99_999_999_999_999_999_999_999_999_999_999_999_999_i128;

    let mut grps = Vec::with_capacity(6_001);
    let mut ivals = Vec::with_capacity(6_001);
    let mut dvals = Vec::with_capacity(6_001);
    for g in 0..3_000_i64 {
        grps.push(g);
        ivals.push(g);
        dvals.push(i128::from(g));

        grps.push(g);
        ivals.push(10);
        dvals.push(10);
    }
    // Group 0 gets overflowing values for both Int64 and Decimal(38, 0).
    grps.push(0);
    ivals.push(i64::MAX);
    dvals.push(max_dec38);

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(grps)),
            Arc::new(Int64Array::from(ivals)),
            Arc::new(
                Decimal128Array::from(dvals)
                    .with_precision_and_scale(38, 0)
                    .unwrap(),
            ),
        ],
    )
    .unwrap();
    let pq_path = parquet_dir.path().join("spill.parquet");
    let mut writer =
        ArrowWriter::try_new(File::create(&pq_path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    // Tight 256 KiB memory pool forcing real radix spill & partial/final merge.
    let spill_db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_allow_local_paths(true)
            .with_scratch_dir(scratch_dir.path())
            .with_memory_limit_bytes(256 * 1024)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open tight-memory spill Database");
    let spill_session = spill_db
        .session(
            SessionOptions::new()
                .with_num_threads(2)
                .with_memory_limit_bytes(256 * 1024),
        )
        .expect("open tight-memory session");

    let unspilled_db = open_embedded_db();
    let unspilled_session = unspilled_db.session(SessionOptions::new()).unwrap();

    // 1. TRY_SUM(Int64), TRY_SUM(Decimal), TRY_AVG(Decimal) under 256 KiB spill:
    //    Group 0 overflows -> NULL; groups 1..2999 match unspilled run exactly!
    let try_sql = format!(
        "SELECT grp, TRY_SUM(ival) AS si, TRY_SUM(dval) AS sd, TRY_AVG(dval) AS ad \
         FROM parquet.`{}` \
         GROUP BY grp \
         ORDER BY grp",
        pq_path.display()
    );
    let try_env = lower_read_to_plan(&analyze_sql(&try_sql)).expect("lower TRY spill query");
    let spilled_batches =
        execute_plan_embedded(&spill_session, &try_env).expect("spilled TRY query must succeed");
    let unspilled_batches =
        execute_plan_embedded(&unspilled_session, &try_env).expect("unspilled TRY query");

    let extract_try = |batches: &[RecordBatch]| -> Vec<(i64, Option<i64>, Option<i128>, Option<i128>)> {
        let mut out = Vec::new();
        for b in batches {
            let g = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
            let si = b.column(1).as_primitive::<arrow_array::types::Int64Type>();
            let sd = b
                .column(2)
                .as_primitive::<arrow_array::types::Decimal128Type>();
            let ad = b
                .column(3)
                .as_primitive::<arrow_array::types::Decimal128Type>();
            for r in 0..b.num_rows() {
                out.push((
                    g.value(r),
                    (!si.is_null(r)).then(|| si.value(r)),
                    (!sd.is_null(r)).then(|| sd.value(r)),
                    (!ad.is_null(r)).then(|| ad.value(r)),
                ));
            }
        }
        out
    };

    let spilled_rows = extract_try(&spilled_batches);
    let unspilled_rows = extract_try(&unspilled_batches);
    assert_eq!(spilled_rows.len(), 3_000);
    assert_eq!(spilled_rows, unspilled_rows);
    // Group 0 overflowed across spill and stayed NULL for all 3 TRY aggregates!
    assert_eq!(spilled_rows[0], (0, None, None, None));
    // Group 1: (1 + 10) = 11, avg = 5.5000 (Decimal(38, 4) -> 55000).
    assert_eq!(spilled_rows[1], (1, Some(11), Some(11), Some(55_000)));
    // Group 2999: (2999 + 10) = 3009, avg = 1504.5000 -> 15045000.
    assert_eq!(
        spilled_rows[2999],
        (2999, Some(3009), Some(3009), Some(15_045_000))
    );

    // 2. ANSI SUM(Decimal) overflow under tight-memory spill:
    //    emit_state() never raises during spill; evaluate() raises structured ARITHMETIC_OVERFLOW!
    let ansi_dec_sum_sql = format!(
        "SELECT grp, SUM(dval) AS sd FROM parquet.`{}` GROUP BY grp",
        pq_path.display()
    );
    let ansi_dec_sum_env = lower_read_to_plan(&analyze_sql(&ansi_dec_sum_sql)).unwrap();
    let err = execute_plan_embedded(&spill_session, &ansi_dec_sum_env)
        .expect_err("ANSI SUM(Decimal) overflow must raise across spill");
    assert_spark_overflow(&err, "try_sum", "spill-ansi-sum-decimal");

    // 3. ANSI AVG(Decimal) overflow under tight-memory spill -> ARITHMETIC_OVERFLOW (try_avg).
    let ansi_dec_avg_sql = format!(
        "SELECT grp, AVG(dval) AS ad FROM parquet.`{}` GROUP BY grp",
        pq_path.display()
    );
    let ansi_dec_avg_env = lower_read_to_plan(&analyze_sql(&ansi_dec_avg_sql)).unwrap();
    let err = execute_plan_embedded(&spill_session, &ansi_dec_avg_env)
        .expect_err("ANSI AVG(Decimal) overflow must raise across spill");
    assert_spark_overflow(&err, "try_avg", "spill-ansi-avg-decimal");

    // 4. ANSI SUM(Int64) + AVG(Decimal) non-overflowing groups (WHERE grp > 0) under tight spill.
    let ansi_ok_sql = format!(
        "SELECT grp, SUM(ival) AS si, SUM(dval) AS sd, AVG(dval) AS ad \
         FROM parquet.`{}` \
         WHERE grp > 0 \
         GROUP BY grp \
         ORDER BY grp",
        pq_path.display()
    );
    let ansi_ok_env = lower_read_to_plan(&analyze_sql(&ansi_ok_sql)).unwrap();
    let ok_spilled = execute_plan_embedded(&spill_session, &ansi_ok_env).unwrap();
    let ok_unspilled = execute_plan_embedded(&unspilled_session, &ansi_ok_env).unwrap();
    assert_eq!(extract_try(&ok_spilled), extract_try(&ok_unspilled));
    assert_eq!(extract_try(&ok_spilled).len(), 2_999);
}

#[tokio::test]
async fn gate_p1_aggregate_and_decimal_semantic_edge_cases_embedded_and_distributed() {
    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();

    // Helper: run on both Embedded and 2-worker Distributed HTTP and assert matching overflow error.
    async fn check_overflow_both(
        embedded: &PlanBackend,
        client: &RemotePlanClient,
        sql: &str,
        alt: &str,
        label: &str,
    ) {
        let env = lower_read_to_plan(&analyze_sql(sql)).expect(label);
        let emb_err = embedded
            .execute_envelope(&env)
            .await
            .expect_err(&format!("{label} (embedded) must overflow"));
        assert_spark_overflow(&emb_err, alt, &format!("{label}-embedded"));

        let dist_err = client
            .execute_plan(&env)
            .await
            .expect_err(&format!("{label} (distributed) must overflow"));
        assert_spark_overflow(&dist_err, alt, &format!("{label}-distributed"));
        assert_eq!(emb_err.condition, dist_err.condition);
        assert_eq!(emb_err.sql_state, dist_err.sql_state);
    }

    // 1. ANSI SUM(BIGINT) overflow -> ARITHMETIC_OVERFLOW (22003, try_sum).
    check_overflow_both(
        &embedded,
        &client,
        "SELECT SUM(v) FROM VALUES (9223372036854775807L), (1L) AS t(v)",
        "try_sum",
        "sum-bigint-overflow",
    )
    .await;

    // 2. ANSI SUM(DECIMAL) overflow -> ARITHMETIC_OVERFLOW (22003, try_sum).
    check_overflow_both(
        &embedded,
        &client,
        "SELECT SUM(CAST(99999999999999999999999999999999999999 AS DECIMAL(38, 0))) FROM range(2)",
        "try_sum",
        "sum-decimal-overflow",
    )
    .await;

    // 3. ANSI AVG(DECIMAL) sum overflow -> ARITHMETIC_OVERFLOW (22003, try_avg).
    check_overflow_both(
        &embedded,
        &client,
        "SELECT AVG(CAST(99999999999999999999999999999999999999 AS DECIMAL(38, 0))) FROM range(2)",
        "try_avg",
        "avg-decimal-sum-overflow",
    )
    .await;

    // 4. ANSI AVG(DECIMAL) result precision overflow:
    //    DECIMAL(35, 0) -> AVG output DECIMAL(38, 4) holds at most 10^34 - 1.
    //    Matches Spark 4.3.0: final `toPrecision` overflow raises
    //    NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION (SQLSTATE 22003), distinct from
    //    accumulator sum overflow (ARITHMETIC_OVERFLOW / try_avg).
    let avg_prec_sql =
        "SELECT AVG(CAST(99999999999999999999999999999999999 AS DECIMAL(35, 0))) FROM range(1)";
    let avg_prec_env = lower_read_to_plan(&analyze_sql(avg_prec_sql)).expect("avg-prec-overflow");
    let emb_prec_err = embedded
        .execute_envelope(&avg_prec_env)
        .await
        .expect_err("avg-decimal-result-overflow (embedded) must fail");
    assert_eq!(
        emb_prec_err.condition,
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION"
    );
    assert_eq!(emb_prec_err.sql_state.as_deref(), Some("22003"));
    assert_eq!(emb_prec_err.exception_kind, SparkExceptionKind::Arithmetic);
    assert_eq!(
        emb_prec_err
            .params
            .iter()
            .find(|(k, _)| k.as_ref() == "value")
            .map(|(_, v)| v.as_str()),
        Some("99999999999999999999999999999999999.0000"),
        "expected exact rounded quotient decimal string in value param, got {:?}",
        emb_prec_err.params
    );

    let dist_prec_err = client
        .execute_plan(&avg_prec_env)
        .await
        .expect_err("avg-decimal-result-overflow (distributed) must fail");
    assert_eq!(dist_prec_err.condition, emb_prec_err.condition);
    assert_eq!(dist_prec_err.sql_state, emb_prec_err.sql_state);
    assert_eq!(dist_prec_err.exception_kind, emb_prec_err.exception_kind);

    // 5. All-NULL input -> NULL (NOT overflow!).
    let all_null_sql = "SELECT \
        SUM(CAST(NULL AS BIGINT)) AS s_i, \
        SUM(CAST(NULL AS DECIMAL(12, 2))) AS s_d, \
        AVG(CAST(NULL AS DECIMAL(12, 2))) AS a_d, \
        AVG(CAST(NULL AS BIGINT)) AS a_i \
      FROM range(5)";
    let all_null_env = lower_read_to_plan(&analyze_sql(all_null_sql)).unwrap();
    for (tag, batches) in [
        ("embedded", embedded.execute_envelope(&all_null_env).await.unwrap()),
        ("distributed", client.execute_plan(&all_null_env).await.unwrap().batches),
    ] {
        assert_eq!(batches.len(), 1, "{tag}");
        assert_eq!(batches[0].num_rows(), 1, "{tag}");
        for col_idx in 0..4 {
            assert!(
                batches[0].column(col_idx).is_null(0),
                "{tag}: all-NULL agg column {col_idx} must be NULL"
            );
        }
    }

    // 6. Empty input global aggregate -> 1 row (COUNT=0, SUM=NULL, AVG=NULL).
    let empty_global_sql = "SELECT \
        COUNT(*) AS c, \
        SUM(id) AS s_i, \
        SUM(CAST(id AS DECIMAL(10, 2))) AS s_d, \
        AVG(CAST(id AS DECIMAL(10, 2))) AS a_d \
      FROM range(0)";
    let empty_global_env = lower_read_to_plan(&analyze_sql(empty_global_sql)).unwrap();
    for (tag, batches) in [
        ("embedded", embedded.execute_envelope(&empty_global_env).await.unwrap()),
        ("distributed", client.execute_plan(&empty_global_env).await.unwrap().batches),
    ] {
        assert_eq!(batches.len(), 1, "{tag}");
        assert_eq!(batches[0].num_rows(), 1, "{tag}");
        assert_eq!(
            batches[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            0,
            "{tag}"
        );
        assert!(batches[0].column(1).is_null(0), "{tag}");
        assert!(batches[0].column(2).is_null(0), "{tag}");
        assert!(batches[0].column(3).is_null(0), "{tag}");
    }

    // 7. Empty input grouped aggregate -> 0 rows.
    let empty_grouped_sql = "SELECT id, COUNT(*) AS c, SUM(id) AS s FROM range(0) GROUP BY id";
    let empty_grouped_env = lower_read_to_plan(&analyze_sql(empty_grouped_sql)).unwrap();
    for (tag, batches) in [
        ("embedded", embedded.execute_envelope(&empty_grouped_env).await.unwrap()),
        ("distributed", client.execute_plan(&empty_grouped_env).await.unwrap().batches),
    ] {
        let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total, 0, "{tag}: empty grouped agg must return 0 rows");
    }

    // 8. FILTER (WHERE ...) skipping overflowing rows + all-filtered group returning NULL.
    let filter_sql = "SELECT \
        g, \
        COUNT(*) FILTER (WHERE keep) AS c, \
        SUM(v) FILTER (WHERE keep) AS s_i, \
        SUM(d) FILTER (WHERE keep) AS s_d, \
        AVG(d) FILTER (WHERE keep) AS a_d \
      FROM VALUES \
        (1, 10L, CAST(10.00 AS DECIMAL(38, 2)), true), \
        (1, 20L, CAST(20.00 AS DECIMAL(38, 2)), true), \
        (1, 9223372036854775807L, CAST(999999999999999999999999999999999999.00 AS DECIMAL(38, 2)), false), \
        (2, 9223372036854775807L, CAST(999999999999999999999999999999999999.00 AS DECIMAL(38, 2)), false) \
      AS t(g, v, d, keep) \
      GROUP BY g \
      ORDER BY g";
    let filter_env = lower_read_to_plan(&analyze_sql(filter_sql)).unwrap();
    for (tag, batches) in [
        ("embedded", embedded.execute_envelope(&filter_env).await.unwrap()),
        ("distributed", client.execute_plan(&filter_env).await.unwrap().batches),
    ] {
        let b = &batches[0];
        assert_eq!(b.num_rows(), 2, "{tag}");
        // Group 1: filtered out overflowing row -> count=2, sum=30, sum_d=30.00, avg_d=15.000000.
        assert_eq!(
            b.column(1)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            2,
            "{tag}"
        );
        assert_eq!(
            b.column(2)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            30,
            "{tag}"
        );
        assert_eq!(
            b.column(3)
                .as_primitive::<arrow_array::types::Decimal128Type>()
                .value(0),
            3000,
            "{tag}"
        );
        assert_eq!(
            b.column(4)
                .as_primitive::<arrow_array::types::Decimal128Type>()
                .value(0),
            15_000_000,
            "{tag}"
        );
        // Group 2: all rows filtered out -> count=0, sum=NULL, sum_d=NULL, avg_d=NULL.
        assert_eq!(
            b.column(1)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(1),
            0,
            "{tag}"
        );
        assert!(b.column(2).is_null(1), "{tag}");
        assert!(b.column(3).is_null(1), "{tag}");
        assert!(b.column(4).is_null(1), "{tag}");
    }

    // 9. LEGACY mode (`spark.sql.ansi.enabled = false`): wrapping SUM(BIGINT), NULL on Decimal overflow.
    let legacy_conf = HashMap::from([("spark.sql.ansi.enabled".into(), "false".into())]);
    let legacy_sql = "SELECT \
        SUM(v) AS wrap_sum, \
        SUM(d) AS null_dec_sum \
      FROM VALUES \
        (9223372036854775807L, CAST(99999999999999999999999999999999999999 AS DECIMAL(38, 0))), \
        (1L, CAST(1 AS DECIMAL(38, 0))) \
      AS t(v, d)";
    let legacy_env = lower_read_to_plan(&analyze_sql_with_conf(legacy_sql, legacy_conf)).unwrap();
    let legacy_batches = embedded.execute_envelope(&legacy_env).await.unwrap();
    assert_eq!(
        legacy_batches[0]
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>()
            .value(0),
        i64::MIN
    );
    assert!(legacy_batches[0].column(1).is_null(0));

    // 10. Decimal scalar arithmetic: HALF_UP rounding, precision-38 overflow, div-by-zero, TRY.
    let dec_arith_sql = "SELECT \
        CAST(1 AS DECIMAL(10, 0)) / CAST(2000000 AS DECIMAL(10, 0)) AS div_pos, \
        CAST(-1 AS DECIMAL(10, 0)) / CAST(2000000 AS DECIMAL(10, 0)) AS div_neg, \
        try_divide(CAST(1 AS DECIMAL(10, 2)), CAST(0 AS DECIMAL(10, 2))) AS try_div_zero, \
        try_multiply(CAST(99999999999999999999 AS DECIMAL(20, 0)), CAST(99999999999999999999 AS DECIMAL(20, 0))) AS try_mul_ovf";
    let dec_arith_env = lower_read_to_plan(&analyze_sql(dec_arith_sql)).unwrap();
    let dec_batches = embedded.execute_envelope(&dec_arith_env).await.unwrap();
    // Decimal(10,0) / Decimal(10,0) -> s = max(6, 0+10+1)=11, p = 10+11=21 -> Decimal(21, 11)
    assert_eq!(
        dec_batches[0].schema().field(0).data_type(),
        &ArrowType::Decimal128(21, 11)
    );
    // 1 / 2_000_000 = 0.00000050000 -> unscaled 50_000 at scale 11.
    assert_eq!(
        dec_batches[0]
            .column(0)
            .as_primitive::<arrow_array::types::Decimal128Type>()
            .value(0),
        50_000
    );
    assert_eq!(
        dec_batches[0]
            .column(1)
            .as_primitive::<arrow_array::types::Decimal128Type>()
            .value(0),
        -50_000
    );
    assert!(dec_batches[0].column(2).is_null(0));
    assert!(dec_batches[0].column(3).is_null(0));

    // Decimal division by zero in ANSI raises DIVIDE_BY_ZERO (22012).
    let div0_env = lower_read_to_plan(&analyze_sql(
        "SELECT CAST(1 AS DECIMAL(10, 2)) / CAST(0 AS DECIMAL(10, 2))",
    ))
    .unwrap();
    let div0_err = embedded.execute_envelope(&div0_env).await.unwrap_err();
    assert_eq!(div0_err.condition, "DIVIDE_BY_ZERO");
    assert_eq!(div0_err.sql_state.as_deref(), Some("22012"));

    // Decimal multiplication overflow in ANSI raises NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION (22003).
    let mul_ovf_env = lower_read_to_plan(&analyze_sql(
        "SELECT CAST(99999999999999999999 AS DECIMAL(20, 0)) * CAST(99999999999999999999 AS DECIMAL(20, 0))",
    ))
    .unwrap();
    let mul_ovf_err = embedded.execute_envelope(&mul_ovf_env).await.unwrap_err();
    assert_eq!(
        mul_ovf_err.condition, "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        "decimal-mul-overflow: {mul_ovf_err:?}"
    );
    assert_eq!(mul_ovf_err.sql_state.as_deref(), Some("22003"));
    assert_eq!(mul_ovf_err.exception_kind, SparkExceptionKind::Arithmetic);

    cluster.stop().await;
}

#[test]
fn gate_p1_iceberg_scan_lowering_with_projection() {
    let tmp = TempDir::new("iceberg");
    let ice_dir = tmp.path().join("tbl");
    let db = open_embedded_db();
    let session = db.session(SessionOptions::new()).unwrap();

    // Create a local Iceberg table via GooseDB COPY.
    let copy_sql = format!(
        "COPY (SELECT 1::BIGINT AS id, 10::BIGINT AS grp, CAST(12.50 AS DECIMAL(10, 2)) AS amt \
         UNION ALL SELECT 2::BIGINT, 10::BIGINT, CAST(7.50 AS DECIMAL(10, 2)) \
         UNION ALL SELECT 3::BIGINT, 20::BIGINT, CAST(5.00 AS DECIMAL(10, 2))) \
         TO '{}' WITH (FORMAT ICEBERG)",
        ice_dir.display()
    );
    let mut s = session.query(&copy_sql, &[]).unwrap();
    while s.next_batch().unwrap().is_some() {}

    // Lower a ScanInput::Remote(IcebergUri) with projection through lower_read_to_plan!
    let mut plan = crate::from_sql::parse_query(
        "SELECT grp, SUM(amt) AS total FROM iceberg_tbl GROUP BY grp ORDER BY grp",
    )
    .unwrap();
    // Replace Table node with Iceberg Files scan backed by RemoteSchema evidence.
    let raw = Arc::new(crate::ir::RawScan {
        format: "iceberg",
        paths: vec![format!("file://{}", ice_dir.display())],
        options: BTreeMap::from([("snapshot-id".into(), "1".into())]),
        schema: None,
    });
    let mut leaf = &mut plan;
    loop {
        match &mut leaf.node {
            crate::ir::Node::Project { input: Some(c), .. }
            | crate::ir::Node::Aggregate { input: c, .. }
            | crate::ir::Node::Sort { input: c, .. } => leaf = c,
            node @ crate::ir::Node::Table { .. } => {
                *node = crate::ir::Node::Files(Arc::clone(&raw));
                break;
            }
            other => panic!("unexpected node: {other:?}"),
        }
    }
    let key = sources::ScanKey::Files(raw);
    let req = sources::RemoteRequest::Uri {
        uri: format!("file://{}", ice_dir.display()),
        snapshot_id: 1,
    };
    let guard = crate::backend::RemoteSchemaGuard::for_test(
        req,
        sources::RemoteTarget::IcebergUri {
            uri: ice_dir.to_string_lossy().into_owned(),
            snapshot_id: 1,
        },
        vec![
            crate::ir::Field {
                name: "id".into(),
                ty: crate::ir::DataType::Long,
                nullable: true,
            },
            crate::ir::Field {
                name: "grp".into(),
                ty: crate::ir::DataType::Long,
                nullable: true,
            },
            crate::ir::Field {
                name: "amt".into(),
                ty: crate::ir::DataType::Decimal(10, 2),
                nullable: true,
            },
        ],
    );
    let mut evidence = EvidenceMap::new();
    evidence.insert(key, Ok(Evidence::RemoteSchema(guard)));
    let read = crate::analyze::analyze(plan, &Snapshot::default(), &evidence).unwrap();
    let mut env = lower_read_to_plan(&read).expect("lower Iceberg plan");

    // Verify ScanBinding::IcebergTable and column projection (2 of 3 columns: grp, amt).
    assert_eq!(env.scans.len(), 1);
    match &mut env.scans[0] {
        ScanBinding::IcebergTable {
            location,
            snapshot_id,
        } => {
            assert_eq!(location, &ice_dir.to_string_lossy().into_owned());
            assert_eq!(*snapshot_id, Some(1));
            // GooseDB COPY creates a timestamp-based snapshot id; clear to read latest snapshot.
            *snapshot_id = None;
        }
        other => panic!("expected ScanBinding::IcebergTable, got {other:?}"),
    }
    let batches = execute_plan_embedded(&session, &env).expect("execute Iceberg plan");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 2);
    let grp = batches[0]
        .column(0)
        .as_primitive::<arrow_array::types::Int64Type>();
    let total = batches[0]
        .column(1)
        .as_primitive::<arrow_array::types::Decimal128Type>();
    assert_eq!((grp.value(0), total.value(0)), (10, 2000));
    assert_eq!((grp.value(1), total.value(1)), (20, 500));
}

#[test]
fn gate_p1_q1_performance_and_pyspark_parity_fixture() {
    // 1. Performance check on 100,000 rows (4 Parquet files x 25,000 rows):
    //    Compare warm Spark UDAF `goose-plan` TPC-H Q1 vs native GooseDB SQL TPC-H Q1.
    let dir = TempDir::new("perf-100k");
    let rows = generate_lineitem_parquet(dir.path(), 4, 25_000);
    assert_eq!(rows.len(), 100_000);
    let expected_q1 = reference_tpch_q1(&rows);

    let parquet_ref = format!("parquet.`{}`", dir.path().display());
    let q1_sql = format!(
        "SELECT \
           l_returnflag, \
           l_linestatus, \
           SUM(l_quantity) AS sum_qty, \
           SUM(l_extendedprice) AS sum_base_price, \
           SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price, \
           SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge, \
           AVG(l_quantity) AS avg_qty, \
           AVG(l_extendedprice) AS avg_price, \
           AVG(l_discount) AS avg_disc, \
           COUNT(*) AS count_order \
         FROM {parquet_ref} \
         WHERE l_shipdate <= DATE '1998-09-02' \
         GROUP BY l_returnflag, l_linestatus \
         ORDER BY l_returnflag, l_linestatus"
    );
    let q1_env = lower_read_to_plan(&analyze_sql(&q1_sql)).expect("lower 100k Q1");

    let db = open_embedded_db();
    let session = db.session(SessionOptions::new()).unwrap();

    // Warm up Spark UDAF goose-plan execution and verify exact output.
    let warm_batches = execute_plan_embedded(&session, &q1_env).expect("warmup plan Q1");
    assert_eq!(extract_q1_rows(&warm_batches), expected_q1);

    let runs = 5;
    let t0 = Instant::now();
    for _ in 0..runs {
        let b = execute_plan_embedded(&session, &q1_env).expect("timed plan Q1");
        assert_eq!(b[0].num_rows(), expected_q1.len());
    }
    let spark_udaf_ms = t0.elapsed().as_secs_f64() * 1000.0 / runs as f64;

    // Register the same 4 Parquet files via GooseDB native SQL read_parquet glob.
    let native_sql = format!(
        "SELECT \
           l_returnflag, \
           l_linestatus, \
           SUM(l_quantity) AS sum_qty, \
           SUM(l_extendedprice) AS sum_base_price, \
           SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price, \
           SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge, \
           AVG(l_quantity) AS avg_qty, \
           AVG(l_extendedprice) AS avg_price, \
           AVG(l_discount) AS avg_disc, \
           COUNT(*) AS count_order \
         FROM read_parquet('{}/*.parquet') \
         WHERE l_shipdate <= DATE '1998-09-02' \
         GROUP BY l_returnflag, l_linestatus \
         ORDER BY l_returnflag, l_linestatus",
        dir.path().display()
    );
    let drain_sql = |sql: &str| {
        let mut s = session.query(sql, &[]).expect("native SQL Q1");
        let mut total = 0usize;
        while let Some(b) = s.next_batch().expect("native batch") {
            total += b.active_rows();
        }
        assert_eq!(total, expected_q1.len());
    };
    drain_sql(&native_sql);
    let t1 = Instant::now();
    for _ in 0..runs {
        drain_sql(&native_sql);
    }
    let native_sql_ms = t1.elapsed().as_secs_f64() * 1000.0 / runs as f64;
    let ratio = spark_udaf_ms / native_sql_ms.max(0.001);
    eprintln!(
        "[Gate P1 Q1 Perf 100k rows, avg of {runs} warm runs] spark_udaf_plan={spark_udaf_ms:.2}ms native_sql={native_sql_ms:.2}ms ratio={ratio:.2}x"
    );

    // 2. Real PySpark 4.3.0 parity check (when the local PySpark 4.3.0 venv is present):
    //    Runs BOTH TPC-H Q6 and Q1 against the EXACT same 4-file Parquet dataset in PySpark 4.3.0
    //    and asserts exact schema (field names + Decimal(p, s)) and 0 row-by-row diff!
    let pyspark_bin =
        Path::new("/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python");
    if pyspark_bin.exists() {
        let q6_sql = format!(
            "SELECT SUM(l_extendedprice * l_discount) AS revenue \
             FROM {parquet_ref} \
             WHERE l_shipdate >= DATE '1994-01-01' \
               AND l_shipdate < DATE '1995-01-01' \
               AND l_discount >= 0.05 \
               AND l_discount <= 0.07 \
               AND l_quantity < 24"
        );
        let q6_env = lower_read_to_plan(&analyze_sql(&q6_sql)).unwrap();
        let q6_batches = execute_plan_embedded(&session, &q6_env).unwrap();
        let q6_val = q6_batches[0]
            .column(0)
            .as_primitive::<arrow_array::types::Decimal128Type>()
            .value(0);
        let q6_type = format!("{:?}", q6_batches[0].schema().field(0).data_type());
        let q1_schema_types: Vec<String> = warm_batches[0]
            .schema()
            .fields()
            .iter()
            .map(|f| format!("{}:{:?}", f.name(), f.data_type()))
            .collect();
        let q1_rows = extract_q1_rows(&warm_batches);

        let py_script = r#"
import json, sys
from pyspark.sql import SparkSession

parquet_dir = sys.argv[1]
spark = (
    SparkSession.builder.master("local[2]")
    .appName("gate_p1_parity")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
df = spark.read.parquet(parquet_dir)
df.createOrReplaceTempView("lineitem")

q6 = spark.sql("""
SELECT SUM(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate < DATE '1995-01-01'
  AND l_discount >= 0.05
  AND l_discount <= 0.07
  AND l_quantity < 24
""")
q6_field = q6.schema[0]
q6_row = q6.collect()[0]

q1 = spark.sql("""
SELECT
  l_returnflag,
  l_linestatus,
  SUM(l_quantity) AS sum_qty,
  SUM(l_extendedprice) AS sum_base_price,
  SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
  SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
  AVG(l_quantity) AS avg_qty,
  AVG(l_extendedprice) AS avg_price,
  AVG(l_discount) AS avg_disc,
  COUNT(*) AS count_order
FROM lineitem
WHERE l_shipdate <= DATE '1998-09-02'
GROUP BY l_returnflag, l_linestatus
ORDER BY l_returnflag, l_linestatus
""")

def dec_unscaled(d, scale):
    return int(round(d * (10 ** scale)))

def type_str(dt):
    n = dt.simpleString()
    if n.startswith("decimal("):
        inner = n[len("decimal("):-1]
        p, s = inner.split(",")
        return f"Decimal128({p}, {s})"
    if n == "string":
        return "Utf8"
    if n == "bigint":
        return "Int64"
    return n

out = {
    "q6_type": type_str(q6_field.dataType),
    "q6_value": str(int(q6_row[0] * (10 ** 4))),
    "q1_schema": [f"{f.name}:{type_str(f.dataType)}" for f in q1.schema.fields],
    "q1_rows": [
        {
            "returnflag": r[0],
            "linestatus": r[1],
            "sum_qty": str(int(r[2] * (10 ** 2))),
            "sum_base_price": str(int(r[3] * (10 ** 2))),
            "sum_disc_price": str(int(r[4] * (10 ** 4))),
            "sum_charge": str(int(r[5] * (10 ** 6))),
            "avg_qty": str(int(r[6] * (10 ** 6))),
            "avg_price": str(int(r[7] * (10 ** 6))),
            "avg_disc": str(int(r[8] * (10 ** 6))),
            "count_order": int(r[9]),
        }
        for r in q1.collect()
    ],
}
print("PARITY_JSON:" + json.dumps(out))
spark.stop()
"#;
        let output = std::process::Command::new(pyspark_bin)
            .env("TZ", "UTC")
            .arg("-c")
            .arg(py_script)
            .arg(dir.path())
            .output()
            .expect("spawn PySpark 4.3.0 parity check");
        assert!(
            output.status.success(),
            "PySpark 4.3.0 failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let json_line = stdout
            .lines()
            .find_map(|l| l.strip_prefix("PARITY_JSON:"))
            .unwrap_or_else(|| panic!("missing PARITY_JSON in PySpark stdout:\n{stdout}"));
        let py: serde_json::Value = serde_json::from_str(json_line).expect("parse PySpark JSON");

        assert_eq!(q6_type, py["q6_type"].as_str().unwrap(), "Q6 schema mismatch vs PySpark 4.3.0");
        assert_eq!(
            q6_val.to_string(),
            py["q6_value"].as_str().unwrap(),
            "Q6 revenue value mismatch vs PySpark 4.3.0"
        );
        let py_q1_schema: Vec<String> = py["q1_schema"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(q1_schema_types, py_q1_schema, "Q1 schema mismatch vs PySpark 4.3.0");

        let py_q1_rows = py["q1_rows"].as_array().unwrap();
        assert_eq!(q1_rows.len(), py_q1_rows.len(), "Q1 row count mismatch vs PySpark 4.3.0");
        for (ours, theirs) in q1_rows.iter().zip(py_q1_rows) {
            assert_eq!(ours.returnflag, theirs["returnflag"].as_str().unwrap());
            assert_eq!(ours.linestatus, theirs["linestatus"].as_str().unwrap());
            assert_eq!(ours.sum_qty.to_string(), theirs["sum_qty"].as_str().unwrap());
            assert_eq!(
                ours.sum_base_price.to_string(),
                theirs["sum_base_price"].as_str().unwrap()
            );
            assert_eq!(
                ours.sum_disc_price.to_string(),
                theirs["sum_disc_price"].as_str().unwrap()
            );
            assert_eq!(ours.sum_charge.to_string(), theirs["sum_charge"].as_str().unwrap());
            assert_eq!(ours.avg_qty.to_string(), theirs["avg_qty"].as_str().unwrap());
            assert_eq!(ours.avg_price.to_string(), theirs["avg_price"].as_str().unwrap());
            assert_eq!(ours.avg_disc.to_string(), theirs["avg_disc"].as_str().unwrap());
            assert_eq!(ours.count_order, theirs["count_order"].as_i64().unwrap());
        }
        eprintln!(
            "[Gate P1 PySpark 4.3.0 Parity] Q6 (Decimal(35,4)={q6_val}) and Q1 ({} rows, 10 cols) matched PySpark 4.3.0 with 0 diff!",
            q1_rows.len()
        );
    }
}
