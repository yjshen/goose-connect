//! Gate P2 end-to-end verification suite covering:
//! 1. TPC-H Q3 (3-way multi-file Parquet Join + Aggregate + Sort + Limit) across Embedded,
//!    2-worker HTTP `DistributedCluster` (asserting `RoutingMode::DistributedCluster`), and
//!    live PySpark 4.3.0 parity (0 schema & row diff),
//! 2. Arithmetic & fallible JOINs (single-sided arithmetic join keys, multi-sided `INNER`
//!    residual with `ExternalScalar` + `ARITHMETIC_OVERFLOW`, multi-sided `LEFT OUTER` residual
//!    with `10 DIV r.b > 1` + unmatched-safe / matched `DIVIDE_BY_ZERO`, `LEFT JOIN ... WHERE
//!    r.k IS NULL` over NOT NULL inputs, `<=>` null-safe join, `LEFT SEMI`, `LEFT ANTI`,
//!    `RIGHT OUTER`, `FULL OUTER`, `CROSS`, and floating-point canonical join keys),
//! 3. Cross-source distributed JOINs (`InlineArrow` x multi-file `ParquetFiles` and
//!    `IcebergTable` x multi-file `ParquetFiles`) on Embedded and 2-worker `DistributedCluster`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::{
    Array, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray,
    cast::AsArray,
};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer, RoutingMode};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_plan::{PlanJoinKind, PlanNode, ScanBinding};
use parquet::arrow::ArrowWriter;

use super::{PlanBackend, RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::errors::{ANSI, SparkError, SparkExceptionKind};
use crate::ir::{
    DataType as SparkType, Expr as IrExpr, Field as IrField, JoinKind as IrJoinKind, Node, Plan,
    SortOrder,
};
use crate::logical::{Read, Snapshot};
use crate::lower_plan::lower_read_to_plan;
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-gate-p2-{prefix}-{}-{}",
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
            // Force distributed scale-out even on moderate datasets so Gate P2 tests exercise
            // real 2-worker distributed joins and aggregations over coordinator <-> worker RPC.
            scale_out_threshold_bytes: 1,
            udf_registry: Arc::clone(&registry),
            ..Default::default()
        };
        cfg.allow_local_paths = true;
        let control = ControlPlane::new(cfg);

        let mut workers = Vec::new();
        for worker_name in ["p2_w1", "p2_w2"] {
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

fn analyze_plan(plan: Plan, settings: HashMap<String, String>) -> Read {
    let requests = sources::collect(&plan, &settings);
    let cancelled = AtomicBool::new(false);
    let mut evidence = EvidenceMap::new();
    for (key, req) in requests {
        let ev = req.discovery.and_then(|disc| match disc {
            Discovery::None => Ok(Evidence::None),
            Discovery::LocalParquetFooters(raw) => crate::files::discover(&raw, &cancelled)
                .map(|d| Evidence::LocalParquetFooters(Arc::new(d))),
            Discovery::Schema(_) => panic!("unexpected remote schema discovery in unit test"),
        });
        evidence.insert(key, ev);
    }
    let snap = Snapshot { settings, now: 0 };
    crate::analyze::analyze(plan, &snap, &evidence).unwrap_or_else(|e| panic!("analyze plan: {e}"))
}

fn analyze_sql(sql: &str) -> Read {
    let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    analyze_plan(plan, HashMap::new())
}

fn civil_days(y: i32, m: u32, d: u32) -> i32 {
    let date = chrono::NaiveDate::from_ymd_opt(y, m, d).expect("valid date");
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    date.signed_duration_since(epoch).num_days() as i32
}

fn write_parquet_batch(path: &Path, batch: &RecordBatch) {
    let file = File::create(path).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("init ArrowWriter");
    writer.write(batch).expect("write batch");
    writer.close().expect("close parquet writer");
}

fn write_i64_pair_parquet_files(
    dir: &Path,
    col0: &str,
    col1: &str,
    partitions: &[&[(Option<i64>, Option<i64>)]],
) {
    fs::create_dir_all(dir).expect("create parquet dir");
    let nullable0 = partitions
        .iter()
        .flat_map(|p| p.iter())
        .any(|(a, _)| a.is_none());
    let nullable1 = partitions
        .iter()
        .flat_map(|p| p.iter())
        .any(|(_, b)| b.is_none());
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(col0, ArrowType::Int64, nullable0),
        ArrowField::new(col1, ArrowType::Int64, nullable1),
    ]));
    for (idx, rows) in partitions.iter().enumerate() {
        let a0: Int64Array = rows.iter().map(|(a, _)| *a).collect();
        let a1: Int64Array = rows.iter().map(|(_, b)| *b).collect();
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(a0), Arc::new(a1)]).unwrap();
        write_parquet_batch(&dir.join(format!("part-{idx:02}.parquet")), &batch);
    }
}

fn assert_divide_by_zero(err: &SparkError, context: &str) {
    assert_eq!(err.condition, "DIVIDE_BY_ZERO", "{context}: {err:?}");
    assert_eq!(err.sql_state.as_deref(), Some("22012"), "{context}: {err:?}");
    assert_eq!(
        err.exception_kind,
        SparkExceptionKind::Arithmetic,
        "{context}: {err:?}"
    );
    assert!(
        err.params.iter().any(|(k, v)| k == "config" && v == ANSI),
        "{context}: missing ANSI config param in {err:?}"
    );
}

fn assert_arithmetic_overflow(err: &SparkError, context: &str) {
    assert_eq!(err.condition, "ARITHMETIC_OVERFLOW", "{context}: {err:?}");
    assert_eq!(err.sql_state.as_deref(), Some("22003"), "{context}: {err:?}");
    assert_eq!(
        err.exception_kind,
        SparkExceptionKind::Arithmetic,
        "{context}: {err:?}"
    );
    assert!(
        err.params.iter().any(|(k, v)| k == "config" && v == ANSI),
        "{context}: missing ANSI config param in {err:?}"
    );
}

fn collect_i64_matrix(batches: &[RecordBatch]) -> Vec<Vec<Option<i64>>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.num_rows() {
            let mut row = Vec::with_capacity(b.num_columns());
            for c in 0..b.num_columns() {
                let col = b.column(c);
                if col.is_null(r) {
                    row.push(None);
                } else {
                    let v = match col.data_type() {
                        ArrowType::Int64 => {
                            col.as_primitive::<arrow_array::types::Int64Type>().value(r)
                        }
                        ArrowType::Int32 => i64::from(
                            col.as_primitive::<arrow_array::types::Int32Type>().value(r),
                        ),
                        other => panic!("unexpected integer column type {other}"),
                    };
                    row.push(Some(v));
                }
            }
            rows.push(row);
        }
    }
    rows
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Q3Row {
    orderkey: i64,
    revenue: i128, // DECIMAL(36, 4) unscaled
    orderdate: i32,
    shippriority: i32,
}

#[derive(Clone, Debug)]
struct CustomerRec {
    custkey: i64,
    mktsegment: &'static str,
}

#[derive(Clone, Debug)]
struct OrderRec {
    orderkey: i64,
    custkey: i64,
    orderdate: i32,
    shippriority: i32,
}

#[derive(Clone, Debug)]
struct LineitemRec {
    orderkey: i64,
    extendedprice: i128, // DECIMAL(12, 2) unscaled
    discount: i128,      // DECIMAL(12, 2) unscaled
    shipdate: i32,
}

fn generate_tpch_q3_dataset(
    base_dir: &Path,
) -> (PathBuf, PathBuf, PathBuf, Vec<Q3Row>) {
    let cust_dir = base_dir.join("customer");
    let ord_dir = base_dir.join("orders");
    let line_dir = base_dir.join("lineitem");
    fs::create_dir_all(&cust_dir).unwrap();
    fs::create_dir_all(&ord_dir).unwrap();
    fs::create_dir_all(&line_dir).unwrap();

    let segments = [
        "BUILDING",
        "AUTOMOBILE",
        "MACHINERY",
        "HOUSEHOLD",
        "FURNITURE",
    ];
    let cutoff = civil_days(1995, 3, 15);
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };

    // 1. Generate 60 customers across 2 Parquet files.
    let mut customers = Vec::with_capacity(60);
    for c_idx in 0..60 {
        let custkey = (c_idx as i64) + 1;
        // Ensure ~40% of customers are in BUILDING segment.
        let mktsegment = if c_idx % 5 < 2 {
            "BUILDING"
        } else {
            segments[(c_idx % 4) + 1]
        };
        customers.push(CustomerRec {
            custkey,
            mktsegment,
        });
    }
    let cust_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("c_custkey", ArrowType::Int64, false),
        ArrowField::new("c_mktsegment", ArrowType::Utf8, false),
        ArrowField::new("c_name", ArrowType::Utf8, false),
        ArrowField::new("c_nationkey", ArrowType::Int64, false),
    ]));
    for (file_idx, chunk) in customers.chunks(30).enumerate() {
        let keys: Vec<i64> = chunk.iter().map(|c| c.custkey).collect();
        let segs: Vec<&str> = chunk.iter().map(|c| c.mktsegment).collect();
        let names: Vec<String> = chunk
            .iter()
            .map(|c| format!("Customer#{:09}", c.custkey))
            .collect();
        let nations: Vec<i64> = chunk.iter().map(|c| c.custkey % 25).collect();
        let batch = RecordBatch::try_new(
            cust_schema.clone(),
            vec![
                Arc::new(Int64Array::from(keys)),
                Arc::new(StringArray::from(segs)),
                Arc::new(StringArray::from(names)),
                Arc::new(Int64Array::from(nations)),
            ],
        )
        .unwrap();
        write_parquet_batch(&cust_dir.join(format!("customer-{file_idx}.parquet")), &batch);
    }

    // 2. Generate 120 orders across 2 Parquet files (spanning before & after 1995-03-15).
    let mut orders = Vec::with_capacity(120);
    for o_idx in 0..120 {
        let orderkey = (o_idx as i64) * 4 + 1;
        let custkey = ((o_idx % 60) as i64) + 1;
        // 75% before 1995-03-15, 25% on or after 1995-03-15.
        let orderdate = if o_idx % 4 == 3 {
            cutoff + ((o_idx % 15) as i32)
        } else {
            cutoff - 1 - ((o_idx % 90) as i32)
        };
        let shippriority = (o_idx % 3) as i32;
        orders.push(OrderRec {
            orderkey,
            custkey,
            orderdate,
            shippriority,
        });
    }
    let ord_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("o_orderkey", ArrowType::Int64, false),
        ArrowField::new("o_custkey", ArrowType::Int64, false),
        ArrowField::new("o_orderdate", ArrowType::Date32, false),
        ArrowField::new("o_shippriority", ArrowType::Int32, false),
        ArrowField::new("o_orderstatus", ArrowType::Utf8, false),
    ]));
    for (file_idx, chunk) in orders.chunks(60).enumerate() {
        let okeys: Vec<i64> = chunk.iter().map(|o| o.orderkey).collect();
        let ckeys: Vec<i64> = chunk.iter().map(|o| o.custkey).collect();
        let dates: Vec<i32> = chunk.iter().map(|o| o.orderdate).collect();
        let prios: Vec<i32> = chunk.iter().map(|o| o.shippriority).collect();
        let statuses: Vec<&str> = chunk
            .iter()
            .map(|o| if o.orderkey % 2 == 0 { "F" } else { "O" })
            .collect();
        let batch = RecordBatch::try_new(
            ord_schema.clone(),
            vec![
                Arc::new(Int64Array::from(okeys)),
                Arc::new(Int64Array::from(ckeys)),
                Arc::new(Date32Array::from(dates)),
                Arc::new(Int32Array::from(prios)),
                Arc::new(StringArray::from(statuses)),
            ],
        )
        .unwrap();
        write_parquet_batch(&ord_dir.join(format!("orders-{file_idx}.parquet")), &batch);
    }

    // 3. Generate 600 lineitem rows across 4 Parquet files (5 lines per order).
    let mut lineitems = Vec::with_capacity(600);
    for (o_idx, ord) in orders.iter().enumerate() {
        for ln in 1..=5i32 {
            // Mix shipdates before, on, and after 1995-03-15.
            let shipdate = if (o_idx + ln as usize) % 3 == 0 {
                cutoff - ((ln * 5) as i32)
            } else {
                cutoff + ((ln * 7 + (o_idx as i32 % 20)) as i32)
            };
            // Deterministic varied prices and discounts; add unique offset per order so top-10
            // revenues have an unambiguous ordering (while still testing ORDER BY revenue DESC,
            // o_orderdate ASC).
            let base_price = 10_000i128 + ((next_u64() % 450_000) as i128) + (o_idx as i128) * 137;
            let discount = (next_u64() % 11) as i128; // 0.00 ..= 0.10
            lineitems.push(LineitemRec {
                orderkey: ord.orderkey,
                extendedprice: base_price,
                discount,
                shipdate,
            });
        }
    }
    let line_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("l_orderkey", ArrowType::Int64, false),
        ArrowField::new("l_linenumber", ArrowType::Int32, false),
        ArrowField::new("l_extendedprice", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_discount", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_shipdate", ArrowType::Date32, false),
        ArrowField::new("l_comment", ArrowType::Utf8, false),
    ]));
    for (file_idx, chunk) in lineitems.chunks(150).enumerate() {
        let okeys: Vec<i64> = chunk.iter().map(|l| l.orderkey).collect();
        let lnums: Vec<i32> = (1..=chunk.len() as i32).collect();
        let prices = Decimal128Array::from_iter_values(chunk.iter().map(|l| l.extendedprice))
            .with_precision_and_scale(12, 2)
            .unwrap();
        let discounts = Decimal128Array::from_iter_values(chunk.iter().map(|l| l.discount))
            .with_precision_and_scale(12, 2)
            .unwrap();
        let shipdates: Vec<i32> = chunk.iter().map(|l| l.shipdate).collect();
        let comments: Vec<String> = chunk
            .iter()
            .enumerate()
            .map(|(i, _)| format!("line-{file_idx}-{i}"))
            .collect();
        let batch = RecordBatch::try_new(
            line_schema.clone(),
            vec![
                Arc::new(Int64Array::from(okeys)),
                Arc::new(Int32Array::from(lnums)),
                Arc::new(prices),
                Arc::new(discounts),
                Arc::new(Date32Array::from(shipdates)),
                Arc::new(StringArray::from(comments)),
            ],
        )
        .unwrap();
        write_parquet_batch(&line_dir.join(format!("lineitem-{file_idx}.parquet")), &batch);
    }

    // 4. Compute exact independent Rust reference answer for TPC-H Q3.
    let building_custs: std::collections::HashSet<i64> = customers
        .iter()
        .filter(|c| c.mktsegment == "BUILDING")
        .map(|c| c.custkey)
        .collect();
    let qualifying_orders: HashMap<i64, &OrderRec> = orders
        .iter()
        .filter(|o| building_custs.contains(&o.custkey) && o.orderdate < cutoff)
        .map(|o| (o.orderkey, o))
        .collect();

    let mut groups: HashMap<(i64, i32, i32), i128> = HashMap::new();
    for li in &lineitems {
        if li.shipdate <= cutoff {
            continue;
        }
        if let Some(ord) = qualifying_orders.get(&li.orderkey) {
            let disc_price = li.extendedprice * (100 - li.discount);
            *groups
                .entry((li.orderkey, ord.orderdate, ord.shippriority))
                .or_insert(0) += disc_price;
        }
    }
    let mut expected: Vec<Q3Row> = groups
        .into_iter()
        .map(|((orderkey, orderdate, shippriority), revenue)| Q3Row {
            orderkey,
            revenue,
            orderdate,
            shippriority,
        })
        .collect();
    expected.sort_by(|a, b| {
        b.revenue
            .cmp(&a.revenue)
            .then_with(|| a.orderdate.cmp(&b.orderdate))
            .then_with(|| a.orderkey.cmp(&b.orderkey))
    });
    assert!(
        expected.len() >= 15,
        "expected >= 15 qualifying Q3 groups so LIMIT 10 is genuinely binding, got {}",
        expected.len()
    );
    // Verify no tie at the 10th/11th boundary so LIMIT 10 is deterministic.
    assert!(
        expected[9].revenue != expected[10].revenue
            || expected[9].orderdate != expected[10].orderdate,
        "top-10 Q3 boundary should not have an ambiguous tie"
    );
    expected.truncate(10);

    (cust_dir, ord_dir, line_dir, expected)
}

fn extract_q3_rows(batches: &[RecordBatch]) -> Vec<Q3Row> {
    let mut out = Vec::new();
    for b in batches {
        let orderkeys = b
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>();
        let revenues = b
            .column(1)
            .as_primitive::<arrow_array::types::Decimal128Type>();
        let orderdates = b
            .column(2)
            .as_primitive::<arrow_array::types::Date32Type>();
        let shippriorities = b
            .column(3)
            .as_primitive::<arrow_array::types::Int32Type>();
        for r in 0..b.num_rows() {
            out.push(Q3Row {
                orderkey: orderkeys.value(r),
                revenue: revenues.value(r),
                orderdate: orderdates.value(r),
                shippriority: shippriorities.value(r),
            });
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p2_tpch_q3_embedded_distributed_and_pyspark_parity() {
    let tmp = TempDir::new("tpch-q3");
    let (cust_dir, ord_dir, line_dir, expected) = generate_tpch_q3_dataset(tmp.path());

    let q3_sql = format!(
        "SELECT \
             l_orderkey, \
             SUM(l_extendedprice * (1 - l_discount)) AS revenue, \
             o_orderdate, \
             o_shippriority \
         FROM parquet.`{}` \
         JOIN parquet.`{}` ON c_custkey = o_custkey \
         JOIN parquet.`{}` ON l_orderkey = o_orderkey \
         WHERE c_mktsegment = 'BUILDING' \
           AND o_orderdate < DATE '1995-03-15' \
           AND l_shipdate > DATE '1995-03-15' \
         GROUP BY l_orderkey, o_orderdate, o_shippriority \
         ORDER BY revenue DESC, o_orderdate ASC \
         LIMIT 10",
        cust_dir.display(),
        ord_dir.display(),
        line_dir.display(),
    );

    let read = analyze_sql(&q3_sql);
    let env = lower_read_to_plan(&read).expect("lower TPC-H Q3 to PlanEnvelope");

    // Verify PlanEnvelope contains 2 Join nodes, 3 ParquetFiles scans, Aggregate, Sort, Limit.
    let join_count = env
        .nodes
        .iter()
        .filter(|n| matches!(n, PlanNode::Join { kind: PlanJoinKind::Inner, .. }))
        .count();
    assert_eq!(join_count, 2, "TPC-H Q3 must lower to 2 Inner Join nodes");
    let parquet_scans = env
        .scans
        .iter()
        .filter(|s| matches!(s, ScanBinding::ParquetFiles { .. }))
        .count();
    assert_eq!(parquet_scans, 3, "TPC-H Q3 must bind 3 multi-file Parquet scans");

    // 1. Embedded goose-plan execution.
    let embedded = PlanBackend::Embedded(open_embedded_db());
    let emb_batches = embedded
        .execute_envelope(&env)
        .await
        .expect("Embedded TPC-H Q3 execution");
    let emb_rows = extract_q3_rows(&emb_batches);
    assert_eq!(emb_rows, expected, "Embedded Q3 must match exact reference");
    let emb_schema: Vec<String> = emb_batches[0]
        .schema()
        .fields()
        .iter()
        .map(|f| format!("{}:{:?}", f.name(), f.data_type()))
        .collect();

    // 2. Remote HTTP 2-worker DistributedCluster execution (assert RoutingMode::DistributedCluster!).
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();

    let direct_exec = cluster
        .server
        .control
        .execute_plan(&env, None)
        .expect("ControlPlane::execute_plan Q3");
    assert_eq!(
        direct_exec.routing_mode,
        RoutingMode::DistributedCluster,
        "TPC-H Q3 must route to DistributedCluster"
    );

    let job_exec = client
        .execute_plan_job_mode(&env)
        .await
        .expect("Remote HTTP job-mode Q3 execution");
    assert_eq!(
        job_exec.routing_mode.as_deref(),
        Some("DistributedCluster"),
        "Remote HTTP job mode Q3 must report DistributedCluster routing"
    );
    let dist_rows = extract_q3_rows(&job_exec.batches);
    assert_eq!(
        dist_rows, expected,
        "DistributedCluster job-mode Q3 must match exact reference"
    );

    let stream_exec = client
        .execute_plan(&env)
        .await
        .expect("Remote HTTP direct-stream Q3 execution");
    assert_eq!(
        extract_q3_rows(&stream_exec.batches),
        expected,
        "DistributedCluster direct-stream Q3 must match exact reference"
    );
    let dist_schema: Vec<String> = job_exec.batches[0]
        .schema()
        .fields()
        .iter()
        .map(|f| format!("{}:{:?}", f.name(), f.data_type()))
        .collect();
    assert_eq!(emb_schema, dist_schema, "Embedded and Distributed Q3 schemas must match");

    cluster.stop().await;

    // 3. Live PySpark 4.3.0 parity check on the EXACT same multi-file Parquet datasets (0 diff!).
    let pyspark_bin =
        Path::new("/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python");
    assert!(
        pyspark_bin.exists(),
        "PySpark 4.3.0 venv must be present at {}",
        pyspark_bin.display()
    );

    let py_script = r#"
import datetime, json, sys
from pyspark.sql import SparkSession

cust_dir, ord_dir, line_dir = sys.argv[1], sys.argv[2], sys.argv[3]
spark = (
    SparkSession.builder.master("local[2]")
    .appName("gate_p2_q3_parity")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
spark.read.parquet(cust_dir).createOrReplaceTempView("customer")
spark.read.parquet(ord_dir).createOrReplaceTempView("orders")
spark.read.parquet(line_dir).createOrReplaceTempView("lineitem")

q3 = spark.sql("""
SELECT
    l_orderkey,
    SUM(l_extendedprice * (1 - l_discount)) AS revenue,
    o_orderdate,
    o_shippriority
FROM customer
JOIN orders ON c_custkey = o_custkey
JOIN lineitem ON l_orderkey = o_orderkey
WHERE c_mktsegment = 'BUILDING'
  AND o_orderdate < DATE '1995-03-15'
  AND l_shipdate > DATE '1995-03-15'
GROUP BY l_orderkey, o_orderdate, o_shippriority
ORDER BY revenue DESC, o_orderdate ASC
LIMIT 10
""")

epoch = datetime.date(1970, 1, 1)

def type_str(dt):
    n = dt.simpleString()
    if n.startswith("decimal("):
        inner = n[len("decimal("):-1]
        p, s = inner.split(",")
        return f"Decimal128({p}, {s})"
    if n == "bigint":
        return "Int64"
    if n == "int":
        return "Int32"
    if n == "date":
        return "Date32"
    if n == "string":
        return "Utf8"
    return n

out = {
    "schema": [f"{f.name}:{type_str(f.dataType)}" for f in q3.schema.fields],
    "rows": [
        {
            "orderkey": int(r[0]),
            "revenue": str(int(r[1] * (10 ** 4))),
            "orderdate": (r[2] - epoch).days,
            "shippriority": int(r[3]),
        }
        for r in q3.collect()
    ],
}
print("PARITY_Q3_JSON:" + json.dumps(out))
spark.stop()
"#;
    let output = std::process::Command::new(pyspark_bin)
        .env("TZ", "UTC")
        .arg("-c")
        .arg(py_script)
        .arg(&cust_dir)
        .arg(&ord_dir)
        .arg(&line_dir)
        .output()
        .expect("spawn PySpark 4.3.0 Q3 parity check");
    assert!(
        output.status.success(),
        "PySpark 4.3.0 Q3 failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json_line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("PARITY_Q3_JSON:"))
        .unwrap_or_else(|| panic!("missing PARITY_Q3_JSON in PySpark stdout:\n{stdout}"));
    let py: serde_json::Value = serde_json::from_str(json_line).expect("parse PySpark Q3 JSON");

    let py_schema: Vec<String> = py["schema"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(emb_schema, py_schema, "TPC-H Q3 schema mismatch vs PySpark 4.3.0");

    let py_rows: Vec<Q3Row> = py["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Q3Row {
            orderkey: r["orderkey"].as_i64().unwrap(),
            revenue: r["revenue"].as_str().unwrap().parse::<i128>().unwrap(),
            orderdate: r["orderdate"].as_i64().unwrap() as i32,
            shippriority: r["shippriority"].as_i64().unwrap() as i32,
        })
        .collect();
    assert_eq!(
        emb_rows, py_rows,
        "Embedded TPC-H Q3 rows must match PySpark 4.3.0 with 0 diff"
    );
    assert_eq!(
        dist_rows, py_rows,
        "DistributedCluster TPC-H Q3 rows must match PySpark 4.3.0 with 0 diff"
    );
    eprintln!(
        "[Gate P2 TPC-H Q3 PySpark 4.3.0 Parity] schema={emb_schema:?} rows={} — Embedded & 2-worker DistributedCluster matched PySpark 4.3.0 with 0 diff!",
        emb_rows.len()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p2_arithmetic_and_fallible_joins_embedded_and_distributed() {
    let tmp = TempDir::new("arith-joins");
    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();
    let remote = PlanBackend::Remote(client.clone());

    // Helper: run a PlanEnvelope on Embedded, Distributed direct-stream, and Distributed job-mode
    // (asserting RoutingMode::DistributedCluster when `require_distributed` is true).
    let run_both = |env: &goose_plan::PlanEnvelope,
                    require_distributed: bool,
                    label: &str| {
        let embedded = embedded.clone();
        let remote = remote.clone();
        let client = client.clone();
        let env = env.clone();
        let label = label.to_owned();
        async move {
            let emb = embedded
                .execute_envelope(&env)
                .await
                .unwrap_or_else(|e| panic!("[{label}] embedded failed: {e}"));
            let rem = remote
                .execute_envelope(&env)
                .await
                .unwrap_or_else(|e| panic!("[{label}] distributed direct failed: {e}"));
            let job = client
                .execute_plan_job_mode(&env)
                .await
                .unwrap_or_else(|e| panic!("[{label}] distributed job failed: {e}"));
            if require_distributed {
                assert_eq!(
                    job.routing_mode.as_deref(),
                    Some("DistributedCluster"),
                    "[{label}] expected DistributedCluster routing"
                );
            }
            let emb_rows = collect_i64_matrix(&emb);
            let rem_rows = collect_i64_matrix(&rem);
            let job_rows = collect_i64_matrix(&job.batches);
            assert_eq!(emb_rows, rem_rows, "[{label}] embedded vs remote direct mismatch");
            assert_eq!(emb_rows, job_rows, "[{label}] embedded vs remote job mismatch");
            emb_rows
        }
    };

    // 1. Single-sided arithmetic join key: `l.id + 1 = r.id` over multi-file Parquet.
    {
        let l_dir = tmp.path().join("arith_key_l");
        let r_dir = tmp.path().join("arith_key_r");
        write_i64_pair_parquet_files(
            &l_dir,
            "id",
            "la",
            &[&[(Some(1), Some(10)), (Some(2), Some(20))], &[(Some(5), Some(50))]],
        );
        write_i64_pair_parquet_files(
            &r_dir,
            "id",
            "val",
            &[&[(Some(2), Some(200)), (Some(3), Some(300))], &[(Some(9), Some(900))]],
        );
        let sql = format!(
            "SELECT l.id, r.val \
             FROM parquet.`{}` l \
             JOIN parquet.`{}` r ON l.id + 1 = r.id \
             ORDER BY l.id",
            l_dir.display(),
            r_dir.display()
        );
        let env = lower_read_to_plan(&analyze_sql(&sql)).expect("lower single-sided arith key");
        let rows = run_both(&env, true, "single-sided-arith-key").await;
        assert_eq!(rows, vec![vec![Some(1), Some(200)], vec![Some(2), Some(300)]]);

        // Overflow on single-sided arithmetic join key raises exact ARITHMETIC_OVERFLOW (22003).
        let l_ovf_dir = tmp.path().join("arith_key_ovf_l");
        write_i64_pair_parquet_files(
            &l_ovf_dir,
            "id",
            "la",
            &[&[(Some(i64::MAX), Some(1))], &[(Some(1), Some(2))]],
        );
        let ovf_sql = format!(
            "SELECT l.id, r.val \
             FROM parquet.`{}` l \
             JOIN parquet.`{}` r ON l.id + 1 = r.id",
            l_ovf_dir.display(),
            r_dir.display()
        );
        let ovf_env = lower_read_to_plan(&analyze_sql(&ovf_sql)).expect("lower arith key ovf");
        let emb_err = embedded.execute_envelope(&ovf_env).await.unwrap_err();
        let dist_err = client.execute_plan_job_mode(&ovf_env).await.unwrap_err();
        assert_arithmetic_overflow(&emb_err, "arith-key-ovf-embedded");
        assert_arithmetic_overflow(&dist_err, "arith-key-ovf-distributed");
    }

    // 2. Multi-sided INNER residual predicate with ExternalScalar:
    //    `ON l.k = r.k AND l.a + r.b > 10` (passing rows + matched ARITHMETIC_OVERFLOW).
    {
        let l_ok = tmp.path().join("inner_res_l_ok");
        let r_ok = tmp.path().join("inner_res_r_ok");
        // Key 99 has l.a = i64::MAX on left (unmatched!) — must NOT overflow since it never matches!
        write_i64_pair_parquet_files(
            &l_ok,
            "k",
            "a",
            &[
                &[(Some(1), Some(4)), (Some(2), Some(8))],
                &[(Some(3), Some(7)), (Some(99), Some(i64::MAX))],
            ],
        );
        write_i64_pair_parquet_files(
            &r_ok,
            "k",
            "b",
            &[&[(Some(1), Some(5)), (Some(2), Some(5))], &[(Some(3), Some(3))]],
        );
        let sql_ok = format!(
            "SELECT l.k, l.a, r.b \
             FROM parquet.`{}` l \
             INNER JOIN parquet.`{}` r ON l.k = r.k AND l.a + r.b > 10 \
             ORDER BY l.k",
            l_ok.display(),
            r_ok.display()
        );
        let env_ok = lower_read_to_plan(&analyze_sql(&sql_ok)).expect("lower inner residual ok");
        let rows = run_both(&env_ok, true, "inner-residual-ok").await;
        // k=1: 4+5=9 (no), k=2: 8+5=13 (yes), k=3: 7+3=10 (no), k=99: unmatched.
        assert_eq!(rows, vec![vec![Some(2), Some(8), Some(5)]]);

        // Matched candidate pair overflows: k=99 matches (i64::MAX + 1) -> ARITHMETIC_OVERFLOW (22003).
        let r_ovf = tmp.path().join("inner_res_r_ovf");
        write_i64_pair_parquet_files(
            &r_ovf,
            "k",
            "b",
            &[&[(Some(2), Some(5))], &[(Some(99), Some(1))]],
        );
        let sql_ovf = format!(
            "SELECT l.k, l.a, r.b \
             FROM parquet.`{}` l \
             INNER JOIN parquet.`{}` r ON l.k = r.k AND l.a + r.b > 10",
            l_ok.display(),
            r_ovf.display()
        );
        let env_ovf = lower_read_to_plan(&analyze_sql(&sql_ovf)).expect("lower inner residual ovf");
        let emb_err = embedded.execute_envelope(&env_ovf).await.unwrap_err();
        let dist_err = client.execute_plan_job_mode(&env_ovf).await.unwrap_err();
        assert_arithmetic_overflow(&emb_err, "inner-residual-ovf-embedded");
        assert_arithmetic_overflow(&dist_err, "inner-residual-ovf-distributed");
    }

    // 3. Multi-sided LEFT OUTER residual predicate:
    //    `ON l.k = r.k AND 10 DIV r.b > 1`
    //    - Unmatched right row with r.b = 0 MUST NOT raise DIVIDE_BY_ZERO, and unmatched left rows
    //      emit NULL-padded right columns.
    //    - Matched pair with r.b = 0 MUST raise exact DIVIDE_BY_ZERO (22012).
    {
        let l_dir = tmp.path().join("left_div_l");
        let r_safe = tmp.path().join("left_div_r_safe");
        let r_fail = tmp.path().join("left_div_r_fail");
        write_i64_pair_parquet_files(
            &l_dir,
            "k",
            "a",
            &[&[(Some(1), Some(10)), (Some(2), Some(20))], &[(Some(3), Some(30))]],
        );
        // k=9 has b=0 (unmatched!), k=2 has 10 DIV 5 = 2 > 1 (match), k=3 has 10 DIV 10 = 1 (not > 1).
        write_i64_pair_parquet_files(
            &r_safe,
            "k",
            "b",
            &[&[(Some(2), Some(5)), (Some(3), Some(10))], &[(Some(9), Some(0))]],
        );
        let sql_safe = format!(
            "SELECT l.k, l.a, r.k AS rk, r.b \
             FROM parquet.`{}` l \
             LEFT OUTER JOIN parquet.`{}` r ON l.k = r.k AND 10 DIV r.b > 1 \
             ORDER BY l.k",
            l_dir.display(),
            r_safe.display()
        );
        let env_safe = lower_read_to_plan(&analyze_sql(&sql_safe)).expect("lower left div safe");
        let rows = run_both(&env_safe, true, "left-outer-div-safe").await;
        assert_eq!(
            rows,
            vec![
                vec![Some(1), Some(10), None, None],
                vec![Some(2), Some(20), Some(2), Some(5)],
                vec![Some(3), Some(30), None, None],
            ]
        );

        // Matched key k=2 with r.b = 0 -> exact DIVIDE_BY_ZERO (22012).
        write_i64_pair_parquet_files(
            &r_fail,
            "k",
            "b",
            &[&[(Some(2), Some(0))], &[(Some(3), Some(5))]],
        );
        let sql_fail = format!(
            "SELECT l.k, l.a, r.k AS rk, r.b \
             FROM parquet.`{}` l \
             LEFT OUTER JOIN parquet.`{}` r ON l.k = r.k AND 10 DIV r.b > 1 \
             ORDER BY l.k",
            l_dir.display(),
            r_fail.display()
        );
        let env_fail = lower_read_to_plan(&analyze_sql(&sql_fail)).expect("lower left div fail");
        let emb_err = embedded.execute_envelope(&env_fail).await.unwrap_err();
        let dist_err = client.execute_plan_job_mode(&env_fail).await.unwrap_err();
        assert_divide_by_zero(&emb_err, "left-outer-div-fail-embedded");
        assert_divide_by_zero(&dist_err, "left-outer-div-fail-distributed");
    }

    // 4. `LEFT JOIN ... WHERE r.k IS NULL` over NOT NULL inputs (proving host-derived outer-join
    //    nullability never folds `r.k IS NULL` to `false`).
    {
        // Both Parquet (non-null schema) AND inline VALUES (non-null schema).
        let l_dir = tmp.path().join("left_isnull_l");
        let r_dir = tmp.path().join("left_isnull_r");
        write_i64_pair_parquet_files(
            &l_dir,
            "k",
            "a",
            &[&[(Some(1), Some(10)), (Some(2), Some(20))], &[(Some(3), Some(30))]],
        );
        write_i64_pair_parquet_files(&r_dir, "k", "b", &[&[(Some(2), Some(200))]]);

        let sql_pq = format!(
            "SELECT l.k, l.a, r.k AS rk \
             FROM parquet.`{}` l \
             LEFT JOIN parquet.`{}` r ON l.k = r.k \
             WHERE r.k IS NULL \
             ORDER BY l.k",
            l_dir.display(),
            r_dir.display()
        );
        let env_pq = lower_read_to_plan(&analyze_sql(&sql_pq)).expect("lower left isnull pq");
        let rows_pq = run_both(&env_pq, true, "left-join-is-null-parquet").await;
        assert_eq!(
            rows_pq,
            vec![
                vec![Some(1), Some(10), None],
                vec![Some(3), Some(30), None],
            ]
        );

        let sql_vals = "SELECT l.k, l.a, r.k AS rk \
                        FROM VALUES (1L, 10L), (2L, 20L), (3L, 30L) AS l(k, a) \
                        LEFT JOIN VALUES (2L, 200L) AS r(k, b) ON l.k = r.k \
                        WHERE r.k IS NULL \
                        ORDER BY l.k";
        let env_vals = lower_read_to_plan(&analyze_sql(sql_vals)).expect("lower left isnull vals");
        let rows_vals = run_both(&env_vals, false, "left-join-is-null-values").await;
        assert_eq!(
            rows_vals,
            vec![
                vec![Some(1), Some(10), None],
                vec![Some(3), Some(30), None],
            ]
        );
    }

    // 5. Null-safe `<=>` (IsNotDistinctFrom), LEFT SEMI, LEFT ANTI, RIGHT OUTER, FULL OUTER, CROSS.
    {
        let l_nulls = tmp.path().join("nullsafe_l");
        let r_nulls = tmp.path().join("nullsafe_r");
        write_i64_pair_parquet_files(
            &l_nulls,
            "k",
            "a",
            &[&[(None, Some(10)), (Some(1), Some(11))], &[(Some(2), Some(12))]],
        );
        write_i64_pair_parquet_files(
            &r_nulls,
            "k",
            "b",
            &[&[(None, Some(20)), (Some(2), Some(22))], &[(Some(3), Some(23))]],
        );

        // Null-safe `<=>`: NULL matches NULL, 2 matches 2.
        let sql_ns = format!(
            "SELECT l.k, l.a, r.k AS rk, r.b \
             FROM parquet.`{}` l \
             INNER JOIN parquet.`{}` r ON l.k <=> r.k \
             ORDER BY l.a",
            l_nulls.display(),
            r_nulls.display()
        );
        let env_ns = lower_read_to_plan(&analyze_sql(&sql_ns)).expect("lower null-safe join");
        let rows_ns = run_both(&env_ns, true, "null-safe-equi-join").await;
        assert_eq!(
            rows_ns,
            vec![
                vec![None, Some(10), None, Some(20)],
                vec![Some(2), Some(12), Some(2), Some(22)],
            ]
        );

        // LEFT SEMI: outputs only matching left rows with left columns only.
        let sql_semi = format!(
            "SELECT l.k, l.a \
             FROM parquet.`{}` l \
             LEFT SEMI JOIN parquet.`{}` r ON l.k = r.k \
             ORDER BY l.a",
            l_nulls.display(),
            r_nulls.display()
        );
        let env_semi = lower_read_to_plan(&analyze_sql(&sql_semi)).expect("lower left semi");
        assert!(
            env_semi
                .nodes
                .iter()
                .any(|n| matches!(n, PlanNode::Join { kind: PlanJoinKind::LeftSemi, .. })),
            "expected PlanJoinKind::LeftSemi"
        );
        let rows_semi = run_both(&env_semi, true, "left-semi-join").await;
        assert_eq!(rows_semi, vec![vec![Some(2), Some(12)]]);

        // LEFT ANTI: outputs non-matching left rows (NULL and 1) with left columns only.
        let sql_anti = format!(
            "SELECT l.k, l.a \
             FROM parquet.`{}` l \
             LEFT ANTI JOIN parquet.`{}` r ON l.k = r.k \
             ORDER BY l.a",
            l_nulls.display(),
            r_nulls.display()
        );
        let env_anti = lower_read_to_plan(&analyze_sql(&sql_anti)).expect("lower left anti");
        assert!(
            env_anti
                .nodes
                .iter()
                .any(|n| matches!(n, PlanNode::Join { kind: PlanJoinKind::LeftAnti, .. })),
            "expected PlanJoinKind::LeftAnti"
        );
        let rows_anti = run_both(&env_anti, true, "left-anti-join").await;
        assert_eq!(
            rows_anti,
            vec![vec![None, Some(10)], vec![Some(1), Some(11)]]
        );

        // RIGHT OUTER: outputs matched (2) + unmatched right (NULL, 3) with NULL-padded left.
        let sql_right = format!(
            "SELECT l.k, l.a, r.k AS rk, r.b \
             FROM parquet.`{}` l \
             RIGHT OUTER JOIN parquet.`{}` r ON l.k = r.k \
             ORDER BY r.b",
            l_nulls.display(),
            r_nulls.display()
        );
        let env_right = lower_read_to_plan(&analyze_sql(&sql_right)).expect("lower right outer");
        let rows_right = run_both(&env_right, true, "right-outer-join").await;
        assert_eq!(
            rows_right,
            vec![
                vec![None, None, None, Some(20)],
                vec![Some(2), Some(12), Some(2), Some(22)],
                vec![None, None, Some(3), Some(23)],
            ]
        );

        // FULL OUTER: outputs all left and right rows with NULL padding on unmatched sides.
        let sql_full = format!(
            "SELECT l.k, l.a, r.k AS rk, r.b \
             FROM parquet.`{}` l \
             FULL OUTER JOIN parquet.`{}` r ON l.k = r.k \
             ORDER BY COALESCE(l.a, 1000L), COALESCE(r.b, 1000L)",
            l_nulls.display(),
            r_nulls.display()
        );
        let env_full = lower_read_to_plan(&analyze_sql(&sql_full)).expect("lower full outer");
        let rows_full = run_both(&env_full, true, "full-outer-join").await;
        assert_eq!(
            rows_full,
            vec![
                vec![None, Some(10), None, None],
                vec![Some(1), Some(11), None, None],
                vec![Some(2), Some(12), Some(2), Some(22)],
                vec![None, None, None, Some(20)],
                vec![None, None, Some(3), Some(23)],
            ]
        );

        // CROSS JOIN: emits PlanJoinKind::Cross with condition: None.
        let sql_cross = "SELECT l.id, r.id AS rid \
                         FROM range(2) l \
                         CROSS JOIN range(3) r \
                         ORDER BY l.id, r.id";
        let env_cross = lower_read_to_plan(&analyze_sql(sql_cross)).expect("lower cross join");
        assert!(
            env_cross.nodes.iter().any(|n| matches!(
                n,
                PlanNode::Join {
                    kind: PlanJoinKind::Cross,
                    condition: None,
                    ..
                }
            )),
            "CROSS JOIN must emit PlanJoinKind::Cross with condition: None"
        );
        let rows_cross = run_both(&env_cross, true, "cross-join").await;
        assert_eq!(
            rows_cross,
            vec![
                vec![Some(0), Some(0)],
                vec![Some(0), Some(1)],
                vec![Some(0), Some(2)],
                vec![Some(1), Some(0)],
                vec![Some(1), Some(1)],
                vec![Some(1), Some(2)],
            ]
        );
    }

    cluster.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p2_cross_source_distributed_joins_inline_and_iceberg() {
    let tmp = TempDir::new("cross-source");
    let db = open_embedded_db();
    let embedded = PlanBackend::Embedded(Arc::clone(&db));
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();

    // Shared multi-file Parquet dataset (2 files).
    let pq_dir = tmp.path().join("pq_right");
    write_i64_pair_parquet_files(
        &pq_dir,
        "rk",
        "rval",
        &[
            &[(Some(1), Some(10)), (Some(2), Some(20))],
            &[(Some(2), Some(40)), (Some(3), Some(30))],
        ],
    );

    // 1. InlineArrow (LocalRelation) JOIN multi-file ParquetFiles on Embedded & 2-worker DistributedCluster.
    {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("lk", ArrowType::Int64, false),
            ArrowField::new("lval", ArrowType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1i64, 2, 4])),
                Arc::new(Int64Array::from(vec![100i64, 200, 400])),
            ],
        )
        .unwrap();
        let mut ipc_bytes = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut ipc_bytes, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        let local_plan = Plan::new(Node::LocalRelation {
            data: Some(ipc_bytes.into()),
            schema: Some(vec![
                IrField {
                    name: "lk".into(),
                    ty: SparkType::Long,
                    nullable: false,
                },
                IrField {
                    name: "lval".into(),
                    ty: SparkType::Long,
                    nullable: false,
                },
            ]),
        });
        let pq_plan = Plan::new(Node::Files(Arc::new(crate::ir::RawScan {
            format: "parquet",
            paths: vec![pq_dir.to_string_lossy().into_owned()],
            options: BTreeMap::new(),
            schema: None,
        })));
        let join_plan = Plan::new(Node::Join {
            left: Box::new(local_plan),
            right: Box::new(pq_plan),
            kind: IrJoinKind::LeftOuter,
            on: Some(IrExpr::Function {
                name: "==".into(),
                args: vec![
                    IrExpr::Column {
                        name: vec!["lk".into()],
                        plan_id: None,
                    },
                    IrExpr::Column {
                        name: vec!["rk".into()],
                        plan_id: None,
                    },
                ],
                distinct: false,
                filter: None,
            }),
            using: vec![],
            natural: false,
        });
        let sorted_plan = Plan::new(Node::Sort {
            input: Box::new(join_plan),
            order: vec![
                SortOrder {
                    expr: IrExpr::Column {
                        name: vec!["lk".into()],
                        plan_id: None,
                    },
                    desc: false,
                    nulls_first: Some(false),
                },
                SortOrder {
                    expr: IrExpr::Column {
                        name: vec!["rval".into()],
                        plan_id: None,
                    },
                    desc: false,
                    nulls_first: Some(false),
                },
            ],
            global: true,
            sql_ordinals: false,
        });

        let read = analyze_plan(sorted_plan, HashMap::new());
        let env = lower_read_to_plan(&read).expect("lower InlineArrow x ParquetFiles join");
        assert!(
            env.scans
                .iter()
                .any(|s| matches!(s, ScanBinding::InlineArrow { .. })),
            "expected ScanBinding::InlineArrow in cross-source join"
        );
        assert!(
            env.scans
                .iter()
                .any(|s| matches!(s, ScanBinding::ParquetFiles { locations } if locations.len() == 2)),
            "expected 2-file ScanBinding::ParquetFiles in cross-source join"
        );

        let expected = vec![
            vec![Some(1), Some(100), Some(1), Some(10)],
            vec![Some(2), Some(200), Some(2), Some(20)],
            vec![Some(2), Some(200), Some(2), Some(40)],
            vec![Some(4), Some(400), None, None],
        ];

        let emb_batches = embedded
            .execute_envelope(&env)
            .await
            .expect("Embedded InlineArrow x ParquetFiles join");
        assert_eq!(collect_i64_matrix(&emb_batches), expected);

        let job_exec = client
            .execute_plan_job_mode(&env)
            .await
            .expect("Distributed InlineArrow x ParquetFiles join");
        assert_eq!(
            job_exec.routing_mode.as_deref(),
            Some("DistributedCluster"),
            "InlineArrow x ParquetFiles must route to DistributedCluster"
        );
        assert_eq!(collect_i64_matrix(&job_exec.batches), expected);
    }

    // 2. IcebergTable JOIN multi-file ParquetFiles on Embedded & 2-worker DistributedCluster.
    {
        let ice_dir = tmp.path().join("ice_left");
        let session = db.session(SessionOptions::new()).unwrap();
        let copy_sql = format!(
            "COPY (SELECT 1::BIGINT AS ik, 100::BIGINT AS ival \
             UNION ALL SELECT 2::BIGINT, 200::BIGINT \
             UNION ALL SELECT 5::BIGINT, 500::BIGINT) \
             TO '{}' WITH (FORMAT ICEBERG)",
            ice_dir.display()
        );
        let mut s = session.query(&copy_sql, &[]).unwrap();
        while s.next_batch().unwrap().is_some() {}

        let ice_raw = Arc::new(crate::ir::RawScan {
            format: "iceberg",
            paths: vec![format!("file://{}", ice_dir.display())],
            options: BTreeMap::from([("snapshot-id".into(), "1".into())]),
            schema: None,
        });
        let pq_raw = Arc::new(crate::ir::RawScan {
            format: "parquet",
            paths: vec![pq_dir.to_string_lossy().into_owned()],
            options: BTreeMap::new(),
            schema: None,
        });
        let join_plan = Plan::new(Node::Join {
            left: Box::new(Plan::new(Node::Files(Arc::clone(&ice_raw)))),
            right: Box::new(Plan::new(Node::Files(Arc::clone(&pq_raw)))),
            kind: IrJoinKind::Inner,
            on: Some(IrExpr::Function {
                name: "==".into(),
                args: vec![
                    IrExpr::Column {
                        name: vec!["ik".into()],
                        plan_id: None,
                    },
                    IrExpr::Column {
                        name: vec!["rk".into()],
                        plan_id: None,
                    },
                ],
                distinct: false,
                filter: None,
            }),
            using: vec![],
            natural: false,
        });
        let sorted_plan = Plan::new(Node::Sort {
            input: Box::new(join_plan),
            order: vec![
                SortOrder {
                    expr: IrExpr::Column {
                        name: vec!["ik".into()],
                        plan_id: None,
                    },
                    desc: false,
                    nulls_first: Some(false),
                },
                SortOrder {
                    expr: IrExpr::Column {
                        name: vec!["rval".into()],
                        plan_id: None,
                    },
                    desc: false,
                    nulls_first: Some(false),
                },
            ],
            global: true,
            sql_ordinals: false,
        });

        let cancelled = AtomicBool::new(false);
        let pq_disc = crate::files::discover(&pq_raw, &cancelled).expect("discover parquet");
        let ice_guard = crate::backend::RemoteSchemaGuard::for_test(
            sources::RemoteRequest::Uri {
                uri: format!("file://{}", ice_dir.display()),
                snapshot_id: 1,
            },
            sources::RemoteTarget::IcebergUri {
                uri: ice_dir.to_string_lossy().into_owned(),
                snapshot_id: 1,
            },
            vec![
                IrField {
                    name: "ik".into(),
                    ty: SparkType::Long,
                    nullable: true,
                },
                IrField {
                    name: "ival".into(),
                    ty: SparkType::Long,
                    nullable: true,
                },
            ],
        );
        let mut evidence = EvidenceMap::new();
        evidence.insert(sources::ScanKey::Files(ice_raw), Ok(Evidence::RemoteSchema(ice_guard)));
        evidence.insert(
            sources::ScanKey::Files(pq_raw),
            Ok(Evidence::LocalParquetFooters(Arc::new(pq_disc))),
        );

        let read = crate::analyze::analyze(sorted_plan, &Snapshot::default(), &evidence)
            .expect("analyze Iceberg x Parquet join");
        let mut env = lower_read_to_plan(&read).expect("lower Iceberg x Parquet join");

        // Verify both ScanBinding::IcebergTable and 2-file ScanBinding::ParquetFiles are present;
        // clear synthetic snapshot_id=1 so GooseDB reads the latest snapshot written by COPY.
        let mut saw_iceberg = false;
        let mut saw_parquet = false;
        for scan in &mut env.scans {
            match scan {
                ScanBinding::IcebergTable { snapshot_id, .. } => {
                    saw_iceberg = true;
                    *snapshot_id = None;
                }
                ScanBinding::ParquetFiles { locations } if locations.len() == 2 => {
                    saw_parquet = true;
                }
                _ => {}
            }
        }
        assert!(saw_iceberg, "expected ScanBinding::IcebergTable");
        assert!(saw_parquet, "expected 2-file ScanBinding::ParquetFiles");

        let expected = vec![
            vec![Some(1), Some(100), Some(1), Some(10)],
            vec![Some(2), Some(200), Some(2), Some(20)],
            vec![Some(2), Some(200), Some(2), Some(40)],
        ];

        let emb_batches = execute_plan_embedded(&session, &env)
            .expect("Embedded IcebergTable x ParquetFiles join");
        assert_eq!(collect_i64_matrix(&emb_batches), expected);

        let job_exec = client
            .execute_plan_job_mode(&env)
            .await
            .expect("Distributed IcebergTable x ParquetFiles join");
        assert_eq!(
            job_exec.routing_mode.as_deref(),
            Some("DistributedCluster"),
            "IcebergTable x ParquetFiles must route to DistributedCluster"
        );
        assert_eq!(collect_i64_matrix(&job_exec.batches), expected);
    }

    cluster.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p2_float_canonical_coerced_keys_and_cross_on() {
    let embedded = PlanBackend::Embedded(open_embedded_db());
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();

    // 1. Floating-point canonical join keys: -0.0 matches +0.0 and NaN matches NaN without
    //    mutating output values.
    let float_sql = "SELECT l.id, r.id AS rid \
                     FROM (SELECT id, CASE WHEN id = 0 THEN -0.0e0 WHEN id = 1 THEN CAST('NaN' AS DOUBLE) ELSE 1.5e0 END AS k FROM range(3)) l \
                     JOIN (SELECT id, CASE WHEN id = 0 THEN 0.0e0 WHEN id = 1 THEN CAST('NaN' AS DOUBLE) ELSE 2.5e0 END AS k FROM range(3)) r \
                     ON l.k = r.k \
                     ORDER BY l.id";
    let float_env = lower_read_to_plan(&analyze_sql(float_sql)).expect("lower float key join");
    let emb_float = embedded.execute_envelope(&float_env).await.expect("embedded float join");
    let dist_float = client.execute_plan(&float_env).await.expect("remote float join");
    assert_eq!(
        collect_i64_matrix(&emb_float),
        vec![vec![Some(0), Some(0)], vec![Some(1), Some(1)]]
    );
    assert_eq!(collect_i64_matrix(&dist_float.batches), collect_i64_matrix(&emb_float));

    // 2. Coerced INT vs BIGINT equi-join key (`INT + 1 = BIGINT`) projects key cleanly on child.
    let coerce_sql = "SELECT l.k, r.v \
                      FROM VALUES (1, 100L), (2, 200L) AS l(k, lv) \
                      JOIN VALUES (2L, 20L), (3L, 30L) AS r(k, v) \
                      ON l.k + 1 = r.k \
                      ORDER BY l.k";
    let coerce_env = lower_read_to_plan(&analyze_sql(coerce_sql)).expect("lower coerced key join");
    let emb_coerce = embedded.execute_envelope(&coerce_env).await.expect("embedded coerced join");
    let dist_coerce = client.execute_plan(&coerce_env).await.expect("remote coerced join");
    assert_eq!(
        collect_i64_matrix(&emb_coerce),
        vec![vec![Some(1), Some(20)], vec![Some(2), Some(30)]]
    );
    assert_eq!(collect_i64_matrix(&dist_coerce.batches), collect_i64_matrix(&emb_coerce));

    // 3. CROSS JOIN with ON condition lowers to PlanJoinKind::Inner (since PlanJoinKind::Cross
    //    forbids a condition) and evaluates identically on Embedded and Remote.
    let cross_on_sql = "SELECT l.id, r.id AS rid \
                        FROM range(3) l \
                        CROSS JOIN range(3) r ON l.id = r.id \
                        ORDER BY l.id";
    let cross_on_env = lower_read_to_plan(&analyze_sql(cross_on_sql)).expect("lower cross on");
    assert!(
        cross_on_env.nodes.iter().any(|n| matches!(
            n,
            PlanNode::Join {
                kind: PlanJoinKind::Inner,
                condition: Some(_),
                ..
            }
        )),
        "CROSS JOIN with ON must lower to PlanJoinKind::Inner with Some(condition)"
    );
    let emb_cross_on = embedded.execute_envelope(&cross_on_env).await.expect("embedded cross on");
    let dist_cross_on = client.execute_plan(&cross_on_env).await.expect("remote cross on");
    assert_eq!(
        collect_i64_matrix(&emb_cross_on),
        vec![
            vec![Some(0), Some(0)],
            vec![Some(1), Some(1)],
            vec![Some(2), Some(2)],
        ]
    );
    assert_eq!(collect_i64_matrix(&dist_cross_on.batches), collect_i64_matrix(&emb_cross_on));

    // 4. Unconditional LEFT OUTER JOIN (`ON TRUE`) emits all combinations cleanly.
    let uncond_left_sql = "SELECT l.id, r.id AS rid \
                           FROM range(2) l \
                           LEFT OUTER JOIN range(2) r ON TRUE \
                           ORDER BY l.id, r.id";
    let uncond_env = lower_read_to_plan(&analyze_sql(uncond_left_sql)).expect("lower uncond left");
    let emb_uncond = embedded.execute_envelope(&uncond_env).await.expect("embedded uncond left");
    let dist_uncond = client.execute_plan(&uncond_env).await.expect("remote uncond left");
    assert_eq!(
        collect_i64_matrix(&emb_uncond),
        vec![
            vec![Some(0), Some(0)],
            vec![Some(0), Some(1)],
            vec![Some(1), Some(0)],
            vec![Some(1), Some(1)],
        ]
    );
    assert_eq!(collect_i64_matrix(&dist_uncond.batches), collect_i64_matrix(&emb_uncond));

    // 5. Volatile expression (`rand()`) in a join read is still cleanly rejected by place_for_plan.
    let volatile_read =
        analyze_sql("SELECT l.id, rand() FROM range(2) l JOIN range(2) r ON l.id = r.id");
    assert!(
        lower_read_to_plan(&volatile_read).is_err(),
        "volatile expression in a join read must still be rejected"
    );

    cluster.stop().await;
}

#[tokio::test]
async fn gate_p2_raise_error_in_arithmetic_and_case_preserved() {
    let embedded = PlanBackend::Embedded(open_embedded_db());

    for sql in [
        "SELECT raise_error('boom') + id FROM range(1)",
        "SELECT id + raise_error('boom') FROM range(1)",
    ] {
        let env = lower_read_to_plan(&analyze_sql(sql)).expect(sql);
        let err = embedded
            .execute_envelope(&env)
            .await
            .expect_err(&format!("{sql} must raise USER_RAISED_EXCEPTION"));
        assert_eq!(err.condition, "USER_RAISED_EXCEPTION", "{sql}: {err:?}");
    }

    let safe_case =
        "SELECT CASE WHEN id > 0 THEN raise_error('boom') + id ELSE 42 END FROM range(1)";
    let env = lower_read_to_plan(&analyze_sql(safe_case)).expect("lower safe case");
    let batches = embedded
        .execute_envelope(&env)
        .await
        .expect("unselected raise_error arm must not fire");
    assert_eq!(collect_i64_matrix(&batches), vec![vec![Some(42)]]);
}

#[tokio::test]
async fn gate_p2_join_residual_strict_null_short_circuit_all_modes() {
    let dir = TempDir::new("join-residual-strict-null");

    let write_left = |path: &Path, rows: &[(i64, Option<i64>, i64, &str)]| {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowType::Int64, false),
            ArrowField::new("x", ArrowType::Int64, true),
            ArrowField::new("d", ArrowType::Int64, false),
            ArrowField::new("pad", ArrowType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.1))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.3))),
            ],
        )
        .unwrap();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    };

    let write_right = |path: &Path, rows: &[(i64, i64, &str)]| {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowType::Int64, false),
            ArrowField::new("n", ArrowType::Int64, false),
            ArrowField::new("pad", ArrowType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.2))),
            ],
        )
        .unwrap();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    };

    // Small tables for Embedded + 2-worker Remote HTTP DistributedCluster.
    let l_null = dir.path().join("l_null.parquet");
    let l_nonnull = dir.path().join("l_nonnull.parquet");
    let r_small = dir.path().join("r_small.parquet");
    write_left(&l_null, &[(1, None, 0, "p")]);
    write_left(&l_nonnull, &[(1, Some(1), 0, "p")]);
    write_right(&r_small, &[(1, 7, "p")]);

    let make_sql = |l_path: &Path, r_path: &Path| {
        format!(
            "SELECT l.k, r.n \
             FROM parquet.`{}` l \
             LEFT JOIN parquet.`{}` r \
               ON l.k = r.k AND l.x + (r.n DIV l.d) > 0 \
             WHERE l.k = 1",
            l_path.display(),
            r_path.display()
        )
    };

    let safe_env = lower_read_to_plan(&analyze_sql(&make_sql(&l_null, &r_small)))
        .expect("lower safe strict-null join residual");
    let fail_env = lower_read_to_plan(&analyze_sql(&make_sql(&l_nonnull, &r_small)))
        .expect("lower failing strict-null join residual");

    // 1. Embedded execution.
    let embedded = PlanBackend::Embedded(open_embedded_db());
    let emb_safe = embedded
        .execute_envelope(&safe_env)
        .await
        .expect("embedded: NULL + (7 DIV 0) must short-circuit and return (1, NULL)");
    assert_eq!(collect_i64_matrix(&emb_safe), vec![vec![Some(1), None]]);

    let emb_err = embedded
        .execute_envelope(&fail_env)
        .await
        .expect_err("embedded: 1 + (7 DIV 0) must raise DIVIDE_BY_ZERO");
    assert_eq!(emb_err.condition, "DIVIDE_BY_ZERO");
    assert_eq!(emb_err.sql_state.as_deref(), Some("22012"));

    // 2. Remote HTTP 2-worker DistributedCluster execution.
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();
    let dist_safe = client
        .execute_plan(&safe_env)
        .await
        .expect("remote: NULL + (7 DIV 0) must short-circuit and return (1, NULL)");
    assert_eq!(
        collect_i64_matrix(&dist_safe.batches),
        vec![vec![Some(1), None]]
    );

    let dist_err = client
        .execute_plan(&fail_env)
        .await
        .expect_err("remote: 1 + (7 DIV 0) must raise DIVIDE_BY_ZERO");
    assert_eq!(dist_err.condition, "DIVIDE_BY_ZERO");
    assert_eq!(dist_err.sql_state.as_deref(), Some("22012"));
    cluster.stop().await;

    // 3. Forced tight-memory Grace spill execution (`GraceSource` replay of guarded residual).
    let spill_l_null = dir.path().join("spill_l_null.parquet");
    let spill_l_nonnull = dir.path().join("spill_l_nonnull.parquet");
    let spill_r = dir.path().join("spill_r.parquet");
    let pad_tail = "x".repeat(512);
    let pads: Vec<String> = (1..=8_001_i64)
        .map(|k| format!("{k:06}-{pad_tail}"))
        .collect();
    let mut left_null_rows: Vec<(i64, Option<i64>, i64, &str)> = Vec::with_capacity(8_001);
    let mut left_nonnull_rows: Vec<(i64, Option<i64>, i64, &str)> = Vec::with_capacity(8_001);
    let mut right_rows: Vec<(i64, i64, &str)> = Vec::with_capacity(8_001);
    left_null_rows.push((1, None, 0, pads[0].as_str()));
    left_nonnull_rows.push((1, Some(1), 0, pads[0].as_str()));
    right_rows.push((1, 7, pads[0].as_str()));
    for k in 2..=8_001_i64 {
        let p = pads[(k - 1) as usize].as_str();
        left_null_rows.push((k, Some(10), 2, p));
        left_nonnull_rows.push((k, Some(10), 2, p));
        right_rows.push((k, 6, p));
    }
    write_left(&spill_l_null, &left_null_rows);
    write_left(&spill_l_nonnull, &left_nonnull_rows);
    write_right(&spill_r, &right_rows);

    let scratch_dir = dir.path().join("spill-scratch");
    fs::create_dir_all(&scratch_dir).expect("create spill scratch dir");
    let spill_db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_allow_local_paths(true)
            .with_scratch_dir(&scratch_dir)
            .with_memory_limit_bytes(512 * 1024)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open tight-memory spill db");
    let spill_session = spill_db
        .session(
            SessionOptions::new()
                .with_num_threads(2)
                .with_memory_limit_bytes(512 * 1024),
        )
        .expect("open spill session");

    let spill_safe_sql = format!(
        "SELECT l.k, r.n, r.pad \
         FROM parquet.`{}` l \
         LEFT JOIN parquet.`{}` r \
           ON l.k = r.k AND l.x + (r.n DIV l.d) > 0",
        spill_l_null.display(),
        spill_r.display()
    );
    let spill_safe_env = lower_read_to_plan(&analyze_sql(&spill_safe_sql))
        .expect("lower spill safe join");
    let mut safe_stream = spill_session
        .execute_plan(&spill_safe_env)
        .expect("execute spill safe join");
    let mut row_k1 = None;
    let mut total_rows = 0usize;
    while let Some(batch) = safe_stream
        .next_batch()
        .expect("Grace spill replay must short-circuit NULL + (7 DIV 0)")
    {
        let batch = batch.into_compact();
        for r in 0..batch.num_rows {
            total_rows += 1;
            if let goose_ir::ScalarValue::Int64(1) = batch.columns[0].get_scalar(r) {
                row_k1 = Some(batch.columns[1].get_scalar(r));
            }
        }
    }
    assert_eq!(total_rows, 8_001);
    assert!(
        matches!(row_k1, Some(goose_ir::ScalarValue::Null(_))),
        "expected k=1 to emit NULL right column, got {row_k1:?}"
    );
    let spilled_bytes = safe_stream
        .profile()
        .map(|p| p.aggregate_spilled_bytes())
        .unwrap_or(0);
    assert!(
        spilled_bytes > 0,
        "expected HashJoin to spill to disk under 512 KiB memory limit, got spilled_bytes={spilled_bytes}, profile={:?}",
        safe_stream.profile()
    );

    let spill_fail_sql = format!(
        "SELECT l.k, r.n, r.pad \
         FROM parquet.`{}` l \
         LEFT JOIN parquet.`{}` r \
           ON l.k = r.k AND l.x + (r.n DIV l.d) > 0",
        spill_l_nonnull.display(),
        spill_r.display()
    );
    let spill_fail_env = lower_read_to_plan(&analyze_sql(&spill_fail_sql))
        .expect("lower spill fail join");
    let spill_err = execute_plan_embedded(&spill_session, &spill_fail_env)
        .expect_err("Grace spill replay must raise DIVIDE_BY_ZERO when l.x = 1 and l.d = 0");
    assert_eq!(spill_err.condition, "DIVIDE_BY_ZERO");
    assert_eq!(spill_err.sql_state.as_deref(), Some("22012"));
}

#[tokio::test]
async fn gate_p2_r3_regressions_join_raise_error_round_null_and_linear_div_chain() {
    let embedded = PlanBackend::Embedded(open_embedded_db());

    // 1. Astra R3 P1-2: `raise_error` inside JOIN ON residual (matched raises USER_RAISED_EXCEPTION;
    //    unmatched LEFT JOIN row emits NULL without raising).
    let env_match = lower_read_to_plan(&analyze_sql(
        "SELECT l.id, r.id FROM range(1) l LEFT JOIN range(1) r ON l.id = r.id AND l.id + raise_error('boom') > r.id",
    ))
    .expect("lower join raise_error matched");
    let err = embedded
        .execute_envelope(&env_match)
        .await
        .expect_err("matched join residual with raise_error must raise");
    assert_eq!(err.condition, "USER_RAISED_EXCEPTION");
    assert_eq!(err.sql_state.as_deref(), Some("P0001"));

    let env_unmatched = lower_read_to_plan(&analyze_sql(
        "SELECT l.id, r.id FROM range(1) l LEFT JOIN range(1) r ON l.id = r.id + 1 AND l.id + raise_error('boom') > r.id",
    ))
    .expect("lower join raise_error unmatched");
    let batches = embedded
        .execute_envelope(&env_unmatched)
        .await
        .expect("unmatched LEFT JOIN row must not evaluate raise_error");
    assert_eq!(collect_i64_matrix(&batches), vec![vec![Some(0), None]]);

    // Opus R3 Minor #3: `raise_error('x') + raise_error('y')` (both NullType) fails closed as
    // `U-arithmetic-operands` (matching `NULL + NULL`), never silently returning NULL.
    let both_plan = crate::from_sql::parse_query("SELECT raise_error('x') + raise_error('y') FROM range(1)")
        .expect("parse both raise_error");
    let err_both = crate::analyze::analyze(
        both_plan,
        &Snapshot {
            settings: HashMap::new(),
            now: 0,
        },
        &EvidenceMap::new(),
    )
    .err()
    .expect("Null + Null must fail closed");
    assert!(
        err_both.message().contains("[U-arithmetic-operands]"),
        "expected [U-arithmetic-operands], got {err_both}"
    );

    // 2. Astra R3 P2-1: `round(1 DIV id, NULL)` skips child evaluation per Spark RoundBase -> [NULL].
    let env_round =
        lower_read_to_plan(&analyze_sql("SELECT round(1 DIV id, NULL) FROM range(1)"))
            .expect("lower round null scale");
    let round_batches = embedded
        .execute_envelope(&env_round)
        .await
        .expect("round with NULL scale must return NULL without evaluating 1 DIV 0");
    assert_eq!(collect_i64_matrix(&round_batches), vec![vec![None]]);

    // 3. Astra R3 P2-2: 12-term left-deep ANSI DIV addition chain inside JOIN residual must grow
    //    linearly (well below 16,384 expr cap; previously 20,473 nodes!).
    let tmp = TempDir::new("r3_div_chain");
    let l_dir = tmp.path().join("chain_l");
    let r_dir = tmp.path().join("chain_r");
    write_i64_pair_parquet_files(&l_dir, "k", "x", &[&[(Some(1), Some(10))]]);
    write_i64_pair_parquet_files(&r_dir, "k", "d", &[&[(Some(1), Some(2))]]);
    let terms = (0..12)
        .map(|_| "(l.x DIV r.d)")
        .collect::<Vec<_>>()
        .join(" + ");
    let chain_sql = format!(
        "SELECT l.k, r.d FROM parquet.`{}` l LEFT JOIN parquet.`{}` r ON l.k = r.k AND ({terms}) > 10",
        l_dir.display(),
        r_dir.display()
    );
    let env_chain = lower_read_to_plan(&analyze_sql(&chain_sql))
        .expect("12-term left-deep ANSI DIV chain in join residual must not explode expr count");
    assert!(
        env_chain.exprs.len() < 1000,
        "expected linear expr count (<1000) for 12-term DIV chain, got {}",
        env_chain.exprs.len()
    );
    let chain_batches = embedded
        .execute_envelope(&env_chain)
        .await
        .expect("12-term DIV chain join executes cleanly");
    assert_eq!(
        collect_i64_matrix(&chain_batches),
        vec![vec![Some(1), Some(2)]]
    );

    // 4. Astra R4 P1: DivisorFirst order inside join residual guard —
    //    `(round(r.n DIV l.d) DIV l.x) > (r.n DIV l.k)` with l.x = NULL, l.d = 0, r.n = 7
    //    must check `l.x IS NOT NULL` BEFORE `round(r.n DIV l.d)` and return (1, NULL).
    let df_l = tmp.path().join("df_l");
    let df_r = tmp.path().join("df_r");
    std::fs::create_dir_all(&df_l).unwrap();
    write_parquet_batch(
        &df_l.join("part-0.parquet"),
        &RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("k", ArrowType::Int64, true),
                ArrowField::new("x", ArrowType::Int64, true),
                ArrowField::new("d", ArrowType::Int64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![None])),
                Arc::new(Int64Array::from(vec![Some(0)])),
            ],
        )
        .unwrap(),
    );
    write_i64_pair_parquet_files(&df_r, "k", "n", &[&[(Some(1), Some(7))]]);
    let df_sql = format!(
        "SELECT l.k, r.n FROM parquet.`{}` l LEFT JOIN parquet.`{}` r ON l.k = r.k AND (round(r.n DIV l.d) DIV l.x) > (r.n DIV l.k)",
        df_l.display(),
        df_r.display()
    );
    let df_env = lower_read_to_plan(&analyze_sql(&df_sql)).expect("lower DivisorFirst residual");
    let df_batches = embedded
        .execute_envelope(&df_env)
        .await
        .expect("DivisorFirst must short-circuit NULL divisor before evaluating inner 7 DIV 0");
    assert_eq!(collect_i64_matrix(&df_batches), vec![vec![Some(1), None]]);

    // 5. Astra R4 P2: 12-term `round(En) + (l.x DIV r.d)` wrapped chain must also stay linear!
    let mut wrapped = "(l.x DIV r.d)".to_string();
    for _ in 1..12 {
        wrapped = format!("round({wrapped}) + (l.x DIV r.d)");
    }
    let wrapped_sql = format!(
        "SELECT l.k, r.d FROM parquet.`{}` l LEFT JOIN parquet.`{}` r ON l.k = r.k AND ({wrapped}) > 10",
        l_dir.display(),
        r_dir.display()
    );
    let wrapped_env = lower_read_to_plan(&analyze_sql(&wrapped_sql))
        .expect("12-term round-wrapped DIV chain must stay linear");
    assert!(
        wrapped_env.exprs.len() < 1000,
        "expected linear expr count (<1000) for round-wrapped chain, got {}",
        wrapped_env.exprs.len()
    );
    let wrapped_batches = embedded
        .execute_envelope(&wrapped_env)
        .await
        .expect("12-term round-wrapped DIV chain executes cleanly");
    assert_eq!(
        collect_i64_matrix(&wrapped_batches),
        vec![vec![Some(1), Some(2)]]
    );
}
