//! End-to-end TPC-H 22 / 22 parity suite:
//! Runs ALL 22 official Spark 4.3.0 TPC-H queries (Q1–Q22) unmodified on a deterministic
//! multi-file Parquet dataset (with non-empty results on ALL 22 queries), verifying exact
//! schema (`name`, `data_type`, `nullable`), row count, and typed values across:
//! 1. Embedded Spark Connect `Server` (via `CreateDataframeViewCommand` + `SqlCommand` + `Root`)
//! 2. 2-worker `DistributedCluster` (`goose-plan` HTTP Coordinator + 2 `WorkerNode`s)
//! 3. Live PySpark 4.3.0 (`local[2]`, `TZ=UTC`, `spark.sql.ansi.enabled=true`)
//!
//! Also verifies session temp view lifecycle (`CREATE [OR REPLACE] TEMP VIEW`, `DROP VIEW`,
//! CTE shadowing, `session.v` / `system.session.v`, cycle detection, schema evolution),
//! `DATE ± INTERVAL` calendar math, `LIKE`/`NOT LIKE` (`ESCAPE`, DOTALL), and date part
//! extractors (`year`, `month`, `day`/`dayofmonth`, `quarter`, `dayofweek`, `dayofyear`,
//! `weekofyear`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Decimal128Type, Float64Type, Int32Type, Int64Type};
use arrow_array::{Array, Date32Array, Decimal128Array, Int32Array, RecordBatch, StringArray};
use arrow_ipc::reader::StreamReader;
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use chrono::NaiveDate;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;
use serde_json::Value;
use tokio_stream::StreamExt;
use tonic::Request;

use crate::backend::{CoordinatorClient, CoordinatorConfig, GooseBackend};
use crate::pb;
use crate::pb::spark_connect_service_server::SparkConnectService;
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-tpch22-{prefix}-{}-{}",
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
    http: reqwest::Client,
    _workers: Vec<WorkerNode>,
}

impl DistributedCluster {
    async fn start(data_dir: &Path) -> Self {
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

        // Mount the multi-file Parquet dataset directory as catalog `"tpch"`,
        // exposing `tpch.customer`, `tpch.lineitem`, ..., `tpch.supplier`.
        let mut spec = goose_lakehouse::workspace::WorkspaceSpec::default();
        spec.catalogs.insert(
            "tpch".into(),
            goose_lakehouse::workspace::CatalogSpec::Directory {
                description: None,
                uri: data_dir.to_string_lossy().into_owned(),
                auth: None,
                read_only: true,
                limits: None,
            },
        );
        control
            .reload_workspace(None, Some(&spec))
            .expect("mount tpch directory catalog");

        let mut workers = Vec::new();
        for worker_name in ["tpch_w1", "tpch_w2"] {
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
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("build HTTP client");
        Self {
            server,
            http,
            _workers: workers,
        }
    }

    async fn jobs(&self) -> HashMap<String, Value> {
        let body: Value = self
            .http
            .get(format!("{}/api/v1/jobs", self.server.url))
            .send()
            .await
            .expect("GET /api/v1/jobs")
            .json()
            .await
            .expect("parse /api/v1/jobs");
        body["jobs"]
            .as_array()
            .expect("jobs array")
            .iter()
            .map(|j| (j["job_id"].as_str().expect("job_id").to_owned(), j.clone()))
            .collect()
    }

    async fn stop(self) {
        self.server.stop().await;
    }
}

pub(super) type FullSchema = Vec<(String, String, bool)>;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TypedVal {
    Null,
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float64Micros(i64),
    Decimal(i128, i8),
    Date(i32),
    Utf8(String),
}

fn epoch_days(y: i32, m: u32, d: u32) -> i32 {
    let dt = NaiveDate::from_ymd_opt(y, m, d).expect("valid date");
    dt.signed_duration_since(NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
        .num_days() as i32
}

fn arrow_type_name(dt: &ArrowType) -> String {
    match dt {
        ArrowType::Boolean => "boolean".into(),
        ArrowType::Int32 => "int".into(),
        ArrowType::Int64 => "bigint".into(),
        ArrowType::Float64 => "double".into(),
        ArrowType::Utf8 | ArrowType::LargeUtf8 | ArrowType::Utf8View => "string".into(),
        ArrowType::Date32 => "date".into(),
        ArrowType::Decimal128(p, s) => format!("decimal({p},{s})"),
        other => format!("{other:?}"),
    }
}

fn extract_schema(schema: &arrow_schema::Schema) -> FullSchema {
    schema
        .fields()
        .iter()
        .map(|f| (f.name().clone(), arrow_type_name(f.data_type()), f.is_nullable()))
        .collect()
}

fn extract_typed_rows(batches: &[RecordBatch]) -> Vec<Vec<TypedVal>> {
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
                let v = match col.data_type() {
                    ArrowType::Boolean => TypedVal::Bool(col.as_boolean().value(r)),
                    ArrowType::Int32 => TypedVal::Int32(col.as_primitive::<Int32Type>().value(r)),
                    ArrowType::Int64 => TypedVal::Int64(col.as_primitive::<Int64Type>().value(r)),
                    ArrowType::Float64 => {
                        let f = col.as_primitive::<Float64Type>().value(r);
                        TypedVal::Float64Micros((f * 1_000_000.0).round() as i64)
                    }
                    ArrowType::Decimal128(_, s) => {
                        TypedVal::Decimal(col.as_primitive::<Decimal128Type>().value(r), *s)
                    }
                    ArrowType::Date32 => TypedVal::Date(col.as_primitive::<Date32Type>().value(r)),
                    ArrowType::Utf8 => TypedVal::Utf8(col.as_string::<i32>().value(r).to_owned()),
                    ArrowType::LargeUtf8 => {
                        TypedVal::Utf8(col.as_string::<i64>().value(r).to_owned())
                    }
                    ArrowType::Utf8View => {
                        TypedVal::Utf8(col.as_string_view().value(r).to_owned())
                    }
                    other => panic!("unexpected Arrow type in TPC-H output: {other:?}"),
                };
                row.push(v);
            }
            rows.push(row);
        }
    }
    rows
}

fn write_split_parquet(dir: &Path, batch: &RecordBatch) {
    fs::create_dir_all(dir).expect("create table dir");
    let mid = (batch.num_rows() / 2).max(1).min(batch.num_rows());
    let parts = if batch.num_rows() > 1 {
        vec![batch.slice(0, mid), batch.slice(mid, batch.num_rows() - mid)]
    } else {
        vec![batch.clone()]
    };
    for (idx, part) in parts.into_iter().enumerate() {
        let file = File::create(dir.join(format!("part-{idx:05}.parquet"))).unwrap();
        let mut writer = ArrowWriter::try_new(file, part.schema(), None).unwrap();
        writer.write(&part).unwrap();
        writer.close().unwrap();
    }
}

fn dec12_2(vals: &[i128]) -> Arc<Decimal128Array> {
    Arc::new(
        Decimal128Array::from(vals.to_vec())
            .with_precision_and_scale(12, 2)
            .unwrap(),
    )
}

fn write_tpch_dataset(root: &Path) -> BTreeMap<&'static str, PathBuf> {
    let mut tables = BTreeMap::new();

    // 1. region
    let region_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("r_regionkey", ArrowType::Int32, false),
        ArrowField::new("r_name", ArrowType::Utf8, false),
        ArrowField::new("r_comment", ArrowType::Utf8, false),
    ]));
    let region = RecordBatch::try_new(
        region_schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
            Arc::new(StringArray::from(vec![
                "AFRICA",
                "AMERICA",
                "ASIA",
                "EUROPE",
                "MIDDLE EAST",
            ])),
            Arc::new(StringArray::from(vec!["r0", "r1", "r2", "r3", "r4"])),
        ],
    )
    .unwrap();
    let p = root.join("region");
    write_split_parquet(&p, &region);
    tables.insert("region", p);

    // 2. nation
    let nation_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("n_nationkey", ArrowType::Int32, false),
        ArrowField::new("n_name", ArrowType::Utf8, false),
        ArrowField::new("n_regionkey", ArrowType::Int32, false),
        ArrowField::new("n_comment", ArrowType::Utf8, false),
    ]));
    let nation = RecordBatch::try_new(
        nation_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
            Arc::new(StringArray::from(vec![
                "BRAZIL",
                "CANADA",
                "FRANCE",
                "GERMANY",
                "JAPAN",
                "SAUDI ARABIA",
                "UNITED STATES",
            ])),
            Arc::new(Int32Array::from(vec![1, 1, 3, 3, 2, 4, 1])),
            Arc::new(StringArray::from(vec![
                "n1", "n2", "n3", "n4", "n5", "n6", "n7",
            ])),
        ],
    )
    .unwrap();
    let p = root.join("nation");
    write_split_parquet(&p, &nation);
    tables.insert("nation", p);

    // 3. supplier
    let supplier_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("s_suppkey", ArrowType::Int32, false),
        ArrowField::new("s_name", ArrowType::Utf8, false),
        ArrowField::new("s_address", ArrowType::Utf8, false),
        ArrowField::new("s_nationkey", ArrowType::Int32, false),
        ArrowField::new("s_phone", ArrowType::Utf8, false),
        ArrowField::new("s_acctbal", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("s_comment", ArrowType::Utf8, false),
    ]));
    let supplier = RecordBatch::try_new(
        supplier_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
            Arc::new(StringArray::from(vec![
                "Supplier#000000001",
                "Supplier#000000002",
                "Supplier#000000003",
                "Supplier#000000004",
                "Supplier#000000005",
                "Supplier#000000006",
                "Supplier#000000007",
            ])),
            Arc::new(StringArray::from(vec![
                "Addr1", "Addr2", "Addr3", "Addr4", "Addr5", "Addr6", "Addr7",
            ])),
            Arc::new(Int32Array::from(vec![3, 4, 5, 1, 2, 6, 6])),
            Arc::new(StringArray::from(vec![
                "13-111-1111",
                "17-222-2222",
                "18-333-3333",
                "23-444-4444",
                "29-555-5555",
                "30-666-6666",
                "31-777-7777",
            ])),
            dec12_2(&[
                5000_00, 6000_00, 4000_00, 7000_00, 8000_00, 9000_00, 1000_00,
            ]),
            Arc::new(StringArray::from(vec![
                "clean supplier",
                "clean germany",
                "clean asia",
                "clean brazil",
                "clean canada",
                "clean saudi",
                "bad Customer stuff Complaints here",
            ])),
        ],
    )
    .unwrap();
    let p = root.join("supplier");
    write_split_parquet(&p, &supplier);
    tables.insert("supplier", p);

    // 4. part
    let part_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("p_partkey", ArrowType::Int32, false),
        ArrowField::new("p_name", ArrowType::Utf8, false),
        ArrowField::new("p_mfgr", ArrowType::Utf8, false),
        ArrowField::new("p_brand", ArrowType::Utf8, false),
        ArrowField::new("p_type", ArrowType::Utf8, false),
        ArrowField::new("p_size", ArrowType::Int32, false),
        ArrowField::new("p_container", ArrowType::Utf8, false),
        ArrowField::new("p_retailprice", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("p_comment", ArrowType::Utf8, false),
    ]));
    let part = RecordBatch::try_new(
        part_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec![
                "forest green brass",
                "bright green steel",
                "forest oak metal",
                "plain silver",
                "deep green promo",
            ])),
            Arc::new(StringArray::from(vec![
                "Manufacturer#1",
                "Manufacturer#2",
                "Manufacturer#3",
                "Manufacturer#4",
                "Manufacturer#5",
            ])),
            Arc::new(StringArray::from(vec![
                "Brand#12", "Brand#23", "Brand#34", "Brand#45", "Brand#12",
            ])),
            Arc::new(StringArray::from(vec![
                "PROMO BRASS",
                "ECONOMY ANODIZED STEEL",
                "STANDARD POLISHED TIN",
                "MEDIUM POLISHED COPPER",
                "PROMO TIN",
            ])),
            Arc::new(Int32Array::from(vec![15, 9, 3, 14, 4])),
            Arc::new(StringArray::from(vec![
                "SM BOX", "MED BOX", "LG PACK", "SM PACK", "SM CASE",
            ])),
            dec12_2(&[100_00, 200_00, 300_00, 400_00, 150_00]),
            Arc::new(StringArray::from(vec!["p1", "p2", "p3", "p4", "p5"])),
        ],
    )
    .unwrap();
    let p = root.join("part");
    write_split_parquet(&p, &part);
    tables.insert("part", p);

    // 5. partsupp
    let partsupp_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("ps_partkey", ArrowType::Int32, false),
        ArrowField::new("ps_suppkey", ArrowType::Int32, false),
        ArrowField::new("ps_availqty", ArrowType::Int32, false),
        ArrowField::new("ps_supplycost", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("ps_comment", ArrowType::Utf8, false),
    ]));
    let partsupp = RecordBatch::try_new(
        partsupp_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2, 3, 3, 5, 5])),
            Arc::new(Int32Array::from(vec![1, 2, 5, 2, 4, 5, 7, 2, 3])),
            Arc::new(Int32Array::from(vec![
                100, 200, 500, 300, 150, 400, 100, 250, 180,
            ])),
            dec12_2(&[
                10_00, 12_00, 15_00, 20_00, 25_00, 30_00, 35_00, 18_00, 22_00,
            ]),
            Arc::new(StringArray::from(vec![
                "ps1", "ps2", "ps3", "ps4", "ps5", "ps6", "ps7", "ps8", "ps9",
            ])),
        ],
    )
    .unwrap();
    let p = root.join("partsupp");
    write_split_parquet(&p, &partsupp);
    tables.insert("partsupp", p);

    // 6. customer
    let customer_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("c_custkey", ArrowType::Int32, false),
        ArrowField::new("c_name", ArrowType::Utf8, false),
        ArrowField::new("c_address", ArrowType::Utf8, false),
        ArrowField::new("c_nationkey", ArrowType::Int32, false),
        ArrowField::new("c_phone", ArrowType::Utf8, false),
        ArrowField::new("c_acctbal", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("c_mktsegment", ArrowType::Utf8, false),
        ArrowField::new("c_comment", ArrowType::Utf8, false),
    ]));
    let customer = RecordBatch::try_new(
        customer_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
            Arc::new(StringArray::from(vec![
                "Customer#000000001",
                "Customer#000000002",
                "Customer#000000003",
                "Customer#000000004",
                "Customer#000000005",
                "Customer#000000006",
            ])),
            Arc::new(StringArray::from(vec![
                "CAddr1", "CAddr2", "CAddr3", "CAddr4", "CAddr5", "CAddr6",
            ])),
            Arc::new(Int32Array::from(vec![4, 5, 7, 3, 1, 2])),
            Arc::new(StringArray::from(vec![
                "13-100-0001",
                "17-200-0002",
                "18-300-0003",
                "23-400-0004",
                "29-500-0005",
                "31-600-0006",
            ])),
            dec12_2(&[1000_00, 2000_00, 3000_00, 500_00, 5000_00, 6000_00]),
            Arc::new(StringArray::from(vec![
                "BUILDING",
                "BUILDING",
                "MACHINERY",
                "AUTOMOBILE",
                "BUILDING",
                "HOUSEHOLD",
            ])),
            Arc::new(StringArray::from(vec![
                "c1", "c2", "c3", "c4", "c5", "c6",
            ])),
        ],
    )
    .unwrap();
    let p = root.join("customer");
    write_split_parquet(&p, &customer);
    tables.insert("customer", p);

    // 7. orders
    let orders_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("o_orderkey", ArrowType::Int32, false),
        ArrowField::new("o_custkey", ArrowType::Int32, false),
        ArrowField::new("o_orderstatus", ArrowType::Utf8, false),
        ArrowField::new("o_totalprice", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("o_orderdate", ArrowType::Date32, false),
        ArrowField::new("o_orderpriority", ArrowType::Utf8, false),
        ArrowField::new("o_clerk", ArrowType::Utf8, false),
        ArrowField::new("o_shippriority", ArrowType::Int32, false),
        ArrowField::new("o_comment", ArrowType::Utf8, false),
    ]));
    let orders = RecordBatch::try_new(
        orders_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
            Arc::new(Int32Array::from(vec![1, 1, 2, 3, 1, 3, 4])),
            Arc::new(StringArray::from(vec!["F", "O", "F", "O", "F", "F", "F"])),
            dec12_2(&[
                5000_00, 6000_00, 7000_00, 8000_00, 9000_00, 9500_00, 4500_00,
            ]),
            Arc::new(Date32Array::from(vec![
                epoch_days(1993, 8, 15),
                epoch_days(1993, 11, 10),
                epoch_days(1994, 5, 20),
                epoch_days(1995, 2, 10),
                epoch_days(1995, 6, 15),
                epoch_days(1996, 2, 1),
                epoch_days(1996, 7, 10),
            ])),
            Arc::new(StringArray::from(vec![
                "1-URGENT",
                "2-HIGH",
                "3-MEDIUM",
                "1-URGENT",
                "2-HIGH",
                "5-LOW",
                "1-URGENT",
            ])),
            Arc::new(StringArray::from(vec![
                "Clerk#1", "Clerk#2", "Clerk#3", "Clerk#4", "Clerk#5", "Clerk#6", "Clerk#7",
            ])),
            Arc::new(Int32Array::from(vec![0, 0, 0, 1, 0, 0, 0])),
            Arc::new(StringArray::from(vec![
                "regular order",
                "some special blue requests",
                "normal order",
                "building order",
                "shipping order",
                "q8/q9/q18/q21 order",
                "france order",
            ])),
        ],
    )
    .unwrap();
    let p = root.join("orders");
    write_split_parquet(&p, &orders);
    tables.insert("orders", p);

    // 8. lineitem (11 rows; order 6 has supp 6 solely late for Q21!)
    let lineitem_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("l_orderkey", ArrowType::Int32, false),
        ArrowField::new("l_partkey", ArrowType::Int32, false),
        ArrowField::new("l_suppkey", ArrowType::Int32, false),
        ArrowField::new("l_linenumber", ArrowType::Int32, false),
        ArrowField::new("l_quantity", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_extendedprice", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_discount", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_tax", ArrowType::Decimal128(12, 2), false),
        ArrowField::new("l_returnflag", ArrowType::Utf8, false),
        ArrowField::new("l_linestatus", ArrowType::Utf8, false),
        ArrowField::new("l_shipdate", ArrowType::Date32, false),
        ArrowField::new("l_commitdate", ArrowType::Date32, false),
        ArrowField::new("l_receiptdate", ArrowType::Date32, false),
        ArrowField::new("l_shipinstruct", ArrowType::Utf8, false),
        ArrowField::new("l_shipmode", ArrowType::Utf8, false),
        ArrowField::new("l_comment", ArrowType::Utf8, false),
    ]));
    let lineitem = RecordBatch::try_new(
        lineitem_schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 3, 4, 2, 5, 6, 6, 6, 7])),
            Arc::new(Int32Array::from(vec![1, 1, 1, 1, 5, 5, 1, 2, 2, 2, 2])),
            Arc::new(Int32Array::from(vec![1, 2, 3, 5, 1, 1, 1, 4, 2, 6, 2])),
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 1, 2, 1, 1, 2, 3, 1])),
            dec12_2(&[
                10_00, 15_00, 20_00, 10_00, 5_00, 8_00, 12_00, 1_00, 350_00, 15_00, 10_00,
            ]),
            dec12_2(&[
                1000_00, 1500_00, 2000_00, 1200_00, 750_00, 900_00, 1800_00, 200_00, 70000_00,
                3000_00, 2000_00,
            ]),
            dec12_2(&[5, 6, 6, 5, 4, 5, 5, 2, 5, 3, 4]),
            dec12_2(&[2, 3, 4, 2, 2, 1, 2, 1, 2, 2, 2]),
            Arc::new(StringArray::from(vec![
                "A", "R", "N", "N", "N", "N", "A", "A", "A", "A", "A",
            ])),
            Arc::new(StringArray::from(vec![
                "F", "F", "O", "O", "O", "O", "F", "F", "F", "F", "F",
            ])),
            Arc::new(Date32Array::from(vec![
                epoch_days(1993, 9, 1),
                epoch_days(1994, 3, 1),
                epoch_days(1994, 6, 1),
                epoch_days(1994, 7, 1),
                epoch_days(1995, 9, 10),
                epoch_days(1995, 4, 1),
                epoch_days(1995, 9, 15),
                epoch_days(1996, 2, 10),
                epoch_days(1996, 2, 12),
                epoch_days(1996, 2, 14),
                epoch_days(1996, 8, 1),
            ])),
            Arc::new(Date32Array::from(vec![
                epoch_days(1993, 9, 10),
                epoch_days(1994, 3, 10),
                epoch_days(1994, 6, 10),
                epoch_days(1994, 7, 10),
                epoch_days(1995, 9, 15),
                epoch_days(1995, 4, 5),
                epoch_days(1995, 9, 20),
                epoch_days(1996, 2, 20), // on-time for supp 4 so Q21 keeps supp 6
                epoch_days(1996, 2, 25), // on-time for supp 2
                epoch_days(1996, 2, 16), // late for supp 6 (receipt 1996-02-22 > commit)
                epoch_days(1996, 8, 5),
            ])),
            Arc::new(Date32Array::from(vec![
                epoch_days(1993, 9, 20),
                epoch_days(1994, 3, 20),
                epoch_days(1994, 6, 20),
                epoch_days(1994, 7, 20),
                epoch_days(1995, 9, 12),
                epoch_days(1995, 4, 10),
                epoch_days(1995, 9, 25),
                epoch_days(1996, 2, 15),
                epoch_days(1996, 2, 20),
                epoch_days(1996, 2, 22),
                epoch_days(1996, 8, 10),
            ])),
            Arc::new(StringArray::from(vec!["DELIVER IN PERSON"; 11])),
            Arc::new(StringArray::from(vec![
                "MAIL", "SHIP", "MAIL", "AIR", "AIR", "AIR", "AIR REG", "AIR", "AIR", "SHIP",
                "MAIL",
            ])),
            Arc::new(StringArray::from(vec![
                "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9", "l10", "l11",
            ])),
        ],
    )
    .unwrap();
    let p = root.join("lineitem");
    write_split_parquet(&p, &lineitem);
    tables.insert("lineitem", p);

    tables
}

/// Official Spark v4.3.0 TPC-H Q1–Q22 (`sql/core/src/test/resources/tpch/q{1..22}.sql`).
const TPCH_QUERIES: &[(&str, &str)] = &[
    (
        "Q1",
        "select
	l_returnflag,
	l_linestatus,
	sum(l_quantity) as sum_qty,
	sum(l_extendedprice) as sum_base_price,
	sum(l_extendedprice * (1 - l_discount)) as sum_disc_price,
	sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) as sum_charge,
	avg(l_quantity) as avg_qty,
	avg(l_extendedprice) as avg_price,
	avg(l_discount) as avg_disc,
	count(*) as count_order
from
	lineitem
where
	l_shipdate <= date '1998-12-01' - interval '90' day
group by
	l_returnflag,
	l_linestatus
order by
	l_returnflag,
	l_linestatus",
    ),
    (
        "Q2",
        "select
	s_acctbal,
	s_name,
	n_name,
	p_partkey,
	p_mfgr,
	s_address,
	s_phone,
	s_comment
from
	part,
	supplier,
	partsupp,
	nation,
	region
where
	p_partkey = ps_partkey
	and s_suppkey = ps_suppkey
	and p_size = 15
	and p_type like '%BRASS'
	and s_nationkey = n_nationkey
	and n_regionkey = r_regionkey
	and r_name = 'EUROPE'
	and ps_supplycost = (
		select
			min(ps_supplycost)
		from
			partsupp,
			supplier,
			nation,
			region
		where
			p_partkey = ps_partkey
			and s_suppkey = ps_suppkey
			and s_nationkey = n_nationkey
			and n_regionkey = r_regionkey
			and r_name = 'EUROPE'
	)
order by
	s_acctbal desc,
	n_name,
	s_name,
	p_partkey
limit 100",
    ),
    (
        "Q3",
        "select
	l_orderkey,
	sum(l_extendedprice * (1 - l_discount)) as revenue,
	o_orderdate,
	o_shippriority
from
	customer,
	orders,
	lineitem
where
	c_mktsegment = 'BUILDING'
	and c_custkey = o_custkey
	and l_orderkey = o_orderkey
	and o_orderdate < date '1995-03-15'
	and l_shipdate > date '1995-03-15'
group by
	l_orderkey,
	o_orderdate,
	o_shippriority
order by
	revenue desc,
	o_orderdate
limit 10",
    ),
    (
        "Q4",
        "select
	o_orderpriority,
	count(*) as order_count
from
	orders
where
	o_orderdate >= date '1993-07-01'
	and o_orderdate < date '1993-07-01' + interval '3' month
	and exists (
		select
			*
		from
			lineitem
		where
			l_orderkey = o_orderkey
			and l_commitdate < l_receiptdate
	)
group by
	o_orderpriority
order by
	o_orderpriority",
    ),
    (
        "Q5",
        "select
	n_name,
	sum(l_extendedprice * (1 - l_discount)) as revenue
from
	customer,
	orders,
	lineitem,
	supplier,
	nation,
	region
where
	c_custkey = o_custkey
	and l_orderkey = o_orderkey
	and l_suppkey = s_suppkey
	and c_nationkey = s_nationkey
	and s_nationkey = n_nationkey
	and n_regionkey = r_regionkey
	and r_name = 'ASIA'
	and o_orderdate >= date '1994-01-01'
	and o_orderdate < date '1994-01-01' + interval '1' year
group by
	n_name
order by
	revenue desc",
    ),
    (
        "Q6",
        "select
	sum(l_extendedprice * l_discount) as revenue
from
	lineitem
where
	l_shipdate >= date '1994-01-01'
	and l_shipdate < date '1994-01-01' + interval '1' year
	and l_discount between .06 - 0.01 and .06 + 0.01
	and l_quantity < 24",
    ),
    (
        "Q7",
        "select
	supp_nation,
	cust_nation,
	l_year,
	sum(volume) as revenue
from
	(
		select
			n1.n_name as supp_nation,
			n2.n_name as cust_nation,
			year(l_shipdate) as l_year,
			l_extendedprice * (1 - l_discount) as volume
		from
			supplier,
			lineitem,
			orders,
			customer,
			nation n1,
			nation n2
		where
			s_suppkey = l_suppkey
			and o_orderkey = l_orderkey
			and c_custkey = o_custkey
			and s_nationkey = n1.n_nationkey
			and c_nationkey = n2.n_nationkey
			and (
				(n1.n_name = 'FRANCE' and n2.n_name = 'GERMANY')
				or (n1.n_name = 'GERMANY' and n2.n_name = 'FRANCE')
			)
			and l_shipdate between date '1995-01-01' and date '1996-12-31'
	) as shipping
group by
	supp_nation,
	cust_nation,
	l_year
order by
	supp_nation,
	cust_nation,
	l_year",
    ),
    (
        "Q8",
        "select
	o_year,
	sum(case
		when nation = 'BRAZIL' then volume
		else 0
	end) / sum(volume) as mkt_share
from
	(
		select
			year(o_orderdate) as o_year,
			l_extendedprice * (1 - l_discount) as volume,
			n2.n_name as nation
		from
			part,
			supplier,
			lineitem,
			orders,
			customer,
			nation n1,
			nation n2,
			region
		where
			p_partkey = l_partkey
			and s_suppkey = l_suppkey
			and l_orderkey = o_orderkey
			and o_custkey = c_custkey
			and c_nationkey = n1.n_nationkey
			and n1.n_regionkey = r_regionkey
			and r_name = 'AMERICA'
			and s_nationkey = n2.n_nationkey
			and o_orderdate between date '1995-01-01' and date '1996-12-31'
			and p_type = 'ECONOMY ANODIZED STEEL'
	) as all_nations
group by
	o_year
order by
	o_year",
    ),
    (
        "Q9",
        "select
	nation,
	o_year,
	sum(amount) as sum_profit
from
	(
		select
			n_name as nation,
			year(o_orderdate) as o_year,
			l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity as amount
		from
			part,
			supplier,
			lineitem,
			partsupp,
			orders,
			nation
		where
			s_suppkey = l_suppkey
			and ps_suppkey = l_suppkey
			and ps_partkey = l_partkey
			and p_partkey = l_partkey
			and o_orderkey = l_orderkey
			and s_nationkey = n_nationkey
			and p_name like '%green%'
	) as profit
group by
	nation,
	o_year
order by
	nation,
	o_year desc",
    ),
    (
        "Q10",
        "select
	c_custkey,
	c_name,
	sum(l_extendedprice * (1 - l_discount)) as revenue,
	c_acctbal,
	n_name,
	c_address,
	c_phone,
	c_comment
from
	customer,
	orders,
	lineitem,
	nation
where
	c_custkey = o_custkey
	and l_orderkey = o_orderkey
	and o_orderdate >= date '1993-10-01'
	and o_orderdate < date '1993-10-01' + interval '3' month
	and l_returnflag = 'R'
	and c_nationkey = n_nationkey
group by
	c_custkey,
	c_name,
	c_acctbal,
	c_phone,
	n_name,
	c_address,
	c_comment
order by
	revenue desc
limit 20",
    ),
    (
        "Q11",
        "select
	ps_partkey,
	sum(ps_supplycost * ps_availqty) as value
from
	partsupp,
	supplier,
	nation
where
	ps_suppkey = s_suppkey
	and s_nationkey = n_nationkey
	and n_name = 'GERMANY'
group by
	ps_partkey having
		sum(ps_supplycost * ps_availqty) > (
			select
				sum(ps_supplycost * ps_availqty) * 0.0001000000
			from
				partsupp,
				supplier,
				nation
			where
				ps_suppkey = s_suppkey
				and s_nationkey = n_nationkey
				and n_name = 'GERMANY'
		)
order by
	value desc",
    ),
    (
        "Q12",
        "select
	l_shipmode,
	sum(case
		when o_orderpriority = '1-URGENT'
			or o_orderpriority = '2-HIGH'
			then 1
		else 0
	end) as high_line_count,
	sum(case
		when o_orderpriority <> '1-URGENT'
			and o_orderpriority <> '2-HIGH'
			then 1
		else 0
	end) as low_line_count
from
	orders,
	lineitem
where
	o_orderkey = l_orderkey
	and l_shipmode in ('MAIL', 'SHIP')
	and l_commitdate < l_receiptdate
	and l_shipdate < l_commitdate
	and l_receiptdate >= date '1994-01-01'
	and l_receiptdate < date '1994-01-01' + interval '1' year
group by
	l_shipmode
order by
	l_shipmode",
    ),
    (
        "Q13",
        "select
	c_count,
	count(*) as custdist
from
	(
		select
			c_custkey,
			count(o_orderkey) as c_count
		from
			customer left outer join orders on
				c_custkey = o_custkey
				and o_comment not like '%special%requests%'
		group by
			c_custkey
	) as c_orders
group by
	c_count
order by
	custdist desc,
	c_count desc",
    ),
    (
        "Q14",
        "select
	100.00 * sum(case
		when p_type like 'PROMO%'
			then l_extendedprice * (1 - l_discount)
		else 0
	end) / sum(l_extendedprice * (1 - l_discount)) as promo_revenue
from
	lineitem,
	part
where
	l_partkey = p_partkey
	and l_shipdate >= date '1995-09-01'
	and l_shipdate < date '1995-09-01' + interval '1' month",
    ),
    (
        "Q15",
        "with revenue0 as
	(select
		l_suppkey as supplier_no,
		sum(l_extendedprice * (1 - l_discount)) as total_revenue
	from
		lineitem
	where
		l_shipdate >= date '1996-01-01'
		and l_shipdate < date '1996-01-01' + interval '3' month
	group by
		l_suppkey)
select
	s_suppkey,
	s_name,
	s_address,
	s_phone,
	total_revenue
from
	supplier,
	revenue0
where
	s_suppkey = supplier_no
	and total_revenue = (
		select
			max(total_revenue)
		from
			revenue0
	)
order by
	s_suppkey",
    ),
    (
        "Q16",
        "select
	p_brand,
	p_type,
	p_size,
	count(distinct ps_suppkey) as supplier_cnt
from
	partsupp,
	part
where
	p_partkey = ps_partkey
	and p_brand <> 'Brand#45'
	and p_type not like 'MEDIUM POLISHED%'
	and p_size in (49, 14, 23, 45, 19, 3, 36, 9)
	and ps_suppkey not in (
		select
			s_suppkey
		from
			supplier
		where
			s_comment like '%Customer%Complaints%'
	)
group by
	p_brand,
	p_type,
	p_size
order by
	supplier_cnt desc,
	p_brand,
	p_type,
	p_size",
    ),
    (
        "Q17",
        "select
	sum(l_extendedprice) / 7.0 as avg_yearly
from
	lineitem,
	part
where
	p_partkey = l_partkey
	and p_brand = 'Brand#23'
	and p_container = 'MED BOX'
	and l_quantity < (
		select
			0.2 * avg(l_quantity)
		from
			lineitem
		where
			l_partkey = p_partkey
	)",
    ),
    (
        "Q18",
        "select
	c_name,
	c_custkey,
	o_orderkey,
	o_orderdate,
	o_totalprice,
	sum(l_quantity)
from
	customer,
	orders,
	lineitem
where
	o_orderkey in (
		select
			l_orderkey
		from
			lineitem
		group by
			l_orderkey having
				sum(l_quantity) > 300
	)
	and c_custkey = o_custkey
	and o_orderkey = l_orderkey
group by
	c_name,
	c_custkey,
	o_orderkey,
	o_orderdate,
	o_totalprice
order by
	o_totalprice desc,
	o_orderdate
limit 100",
    ),
    (
        "Q19",
        "select
	sum(l_extendedprice* (1 - l_discount)) as revenue
from
	lineitem,
	part
where
	(
		p_partkey = l_partkey
		and p_brand = 'Brand#12'
		and p_container in ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
		and l_quantity >= 1 and l_quantity <= 1 + 10
		and p_size between 1 and 5
		and l_shipmode in ('AIR', 'AIR REG')
		and l_shipinstruct = 'DELIVER IN PERSON'
	)
	or
	(
		p_partkey = l_partkey
		and p_brand = 'Brand#23'
		and p_container in ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
		and l_quantity >= 10 and l_quantity <= 10 + 10
		and p_size between 1 and 10
		and l_shipmode in ('AIR', 'AIR REG')
		and l_shipinstruct = 'DELIVER IN PERSON'
	)
	or
	(
		p_partkey = l_partkey
		and p_brand = 'Brand#34'
		and p_container in ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
		and l_quantity >= 20 and l_quantity <= 20 + 10
		and p_size between 1 and 15
		and l_shipmode in ('AIR', 'AIR REG')
		and l_shipinstruct = 'DELIVER IN PERSON'
	)",
    ),
    (
        "Q20",
        "select
	s_name,
	s_address
from
	supplier,
	nation
where
	s_suppkey in (
		select
			ps_suppkey
		from
			partsupp
		where
			ps_partkey in (
				select
					p_partkey
				from
					part
				where
					p_name like 'forest%'
			)
			and ps_availqty > (
				select
					0.5 * sum(l_quantity)
				from
					lineitem
				where
					l_partkey = ps_partkey
					and l_suppkey = ps_suppkey
					and l_shipdate >= date '1994-01-01'
					and l_shipdate < date '1994-01-01' + interval '1' year
			)
	)
	and s_nationkey = n_nationkey
	and n_name = 'CANADA'
order by
	s_name",
    ),
    (
        "Q21",
        "select
	s_name,
	count(*) as numwait
from
	supplier,
	lineitem l1,
	orders,
	nation
where
	s_suppkey = l1.l_suppkey
	and o_orderkey = l1.l_orderkey
	and o_orderstatus = 'F'
	and l1.l_receiptdate > l1.l_commitdate
	and exists (
		select
			*
		from
			lineitem l2
		where
			l2.l_orderkey = l1.l_orderkey
			and l2.l_suppkey <> l1.l_suppkey
	)
	and not exists (
		select
			*
		from
			lineitem l3
		where
			l3.l_orderkey = l1.l_orderkey
			and l3.l_suppkey <> l1.l_suppkey
			and l3.l_receiptdate > l3.l_commitdate
	)
	and s_nationkey = n_nationkey
	and n_name = 'SAUDI ARABIA'
group by
	s_name
order by
	numwait desc,
	s_name
limit 100",
    ),
    (
        "Q22",
        "select
	cntrycode,
	count(*) as numcust,
	sum(c_acctbal) as totacctbal
from
	(
		select
			substring(c_phone, 1, 2) as cntrycode,
			c_acctbal
		from
			customer
		where
			substring(c_phone, 1, 2) in
				('13', '31', '23', '29', '30', '18', '17')
			and c_acctbal > (
				select
					avg(c_acctbal)
				from
					customer
				where
					c_acctbal > 0.00
					and substring(c_phone, 1, 2) in
						('13', '31', '23', '29', '30', '18', '17')
			)
			and not exists (
				select
					*
				from
					orders
				where
					o_custkey = c_custkey
			)
	) as custsale
group by
	cntrycode
order by
	cntrycode",
    ),
];

pub(super) fn make_server() -> crate::Server {
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open embedded Database");
    crate::Server {
        backend: GooseBackend::Embedded(db),
        sessions: std::sync::Mutex::default(),
        ids: AtomicU64::new(0),
    }
}

fn make_remote_server(coordinator_url: &str) -> crate::Server {
    let cfg = CoordinatorConfig::for_test(coordinator_url, Some("tpch=tpch"))
        .expect("build CoordinatorConfig");
    let client = CoordinatorClient::new(cfg).expect("build CoordinatorClient");
    crate::Server {
        backend: GooseBackend::Remote(Arc::new(client)),
        sessions: std::sync::Mutex::default(),
        ids: AtomicU64::new(0),
    }
}

async fn set_session_conf(server: &crate::Server, session_id: &str, key: &str, value: &str) {
    let req = Request::new(pb::ConfigRequest {
        session_id: session_id.into(),
        operation: Some(pb::config_request::Operation {
            op_type: Some(pb::config_request::operation::OpType::Set(
                pb::config_request::Set {
                    pairs: vec![pb::KeyValue {
                        key: key.into(),
                        value: Some(value.into()),
                    }],
                    silent: None,
                },
            )),
        }),
        ..Default::default()
    });
    server.config(req).await.expect("Config Set");
}

async fn analyze_relation_schema(
    server: &crate::Server,
    session_id: &str,
    rel: pb::Relation,
) -> Result<pb::DataType, tonic::Status> {
    let req = Request::new(pb::AnalyzePlanRequest {
        session_id: session_id.into(),
        analyze: Some(pb::analyze_plan_request::Analyze::Schema(
            pb::analyze_plan_request::Schema {
                plan: Some(pb::Plan {
                    op_type: Some(pb::plan::OpType::Root(rel)),
                }),
            },
        )),
        ..Default::default()
    });
    let resp = server.analyze_plan(req).await?.into_inner();
    match resp.result {
        Some(pb::analyze_plan_response::Result::Schema(s)) => Ok(s.schema.expect("schema")),
        other => panic!("unexpected AnalyzePlan response: {other:?}"),
    }
}

async fn exec_relation(
    server: &crate::Server,
    session_id: &str,
    rel: pb::Relation,
) -> Result<(FullSchema, Vec<Vec<TypedVal>>), tonic::Status> {
    let req = Request::new(pb::ExecutePlanRequest {
        session_id: session_id.into(),
        plan: Some(pb::Plan {
            op_type: Some(pb::plan::OpType::Root(rel)),
        }),
        ..Default::default()
    });
    let mut stream = server.execute_plan(req).await?.into_inner();
    let mut batches = Vec::new();
    let mut schema: Option<FullSchema> = None;
    while let Some(item) = stream.next().await {
        let resp = item?;
        if let Some(pb::execute_plan_response::ResponseType::ArrowBatch(ab)) = resp.response_type {
            let reader = StreamReader::try_new(std::io::Cursor::new(ab.data), None).unwrap();
            if schema.is_none() {
                schema = Some(extract_schema(reader.schema().as_ref()));
            }
            for b in reader {
                batches.push(b.unwrap());
            }
        }
    }
    Ok((
        schema.expect("ArrowBatch schema"),
        extract_typed_rows(&batches),
    ))
}

fn named_table_relation(name: &str) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            is_streaming: false,
            read_type: Some(pb::read::ReadType::NamedTable(pb::read::NamedTable {
                unparsed_identifier: name.into(),
                ..Default::default()
            })),
        })),
        ..Default::default()
    }
}

fn parquet_relation(path: &Path) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            is_streaming: false,
            read_type: Some(pb::read::ReadType::DataSource(pb::read::DataSource {
                format: Some("parquet".into()),
                paths: vec![path.to_string_lossy().into_owned()],
                ..Default::default()
            })),
        })),
        ..Default::default()
    }
}

async fn exec_command(
    server: &crate::Server,
    session_id: &str,
    cmd: pb::Command,
) -> Result<Vec<pb::ExecutePlanResponse>, tonic::Status> {
    let req = Request::new(pb::ExecutePlanRequest {
        session_id: session_id.into(),
        plan: Some(pb::Plan {
            op_type: Some(pb::plan::OpType::Command(cmd)),
        }),
        ..Default::default()
    });
    let mut stream = server.execute_plan(req).await?.into_inner();
    let mut out = Vec::new();
    while let Some(item) = stream.next().await {
        out.push(item?);
    }
    Ok(out)
}

pub(super) async fn exec_sql_command(
    server: &crate::Server,
    session_id: &str,
    sql: &str,
) -> Result<Vec<pb::ExecutePlanResponse>, tonic::Status> {
    exec_command(
        server,
        session_id,
        pb::Command {
            command_type: Some(pb::command::CommandType::SqlCommand(pb::SqlCommand {
                #[allow(deprecated)]
                sql: sql.into(),
                input: Some(crate::tests::sql_relation(sql)),
                ..Default::default()
            })),
        },
    )
    .await
}

pub(super) async fn exec_sql_query(
    server: &crate::Server,
    session_id: &str,
    sql: &str,
) -> Result<(FullSchema, Vec<Vec<TypedVal>>), tonic::Status> {
    // First run SqlCommand (exact PySpark Connect wire sequence), then execute the returned relation.
    let cmd_resps = exec_sql_command(server, session_id, sql).await?;
    let rel = cmd_resps
        .into_iter()
        .find_map(|r| match r.response_type {
            Some(pb::execute_plan_response::ResponseType::SqlCommandResult(s)) => s.relation,
            _ => None,
        })
        .expect("SqlCommandResult relation");
    exec_relation(server, session_id, rel).await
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

fn run_pyspark_tpch_batch(
    tables: &BTreeMap<&'static str, PathBuf>,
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
from datetime import date
from decimal import Decimal
import pyspark
from pyspark.sql import SparkSession

assert pyspark.__version__.startswith("4.3.0"), f"expected PySpark 4.3.0, got {pyspark.__version__}"

tables = json.loads(sys.argv[1])
queries = json.loads(sys.argv[2])

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("tpch22-parity")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.ansi.enabled", "true")
    .getOrCreate()
)
assert spark.version.startswith("4.3.0"), f"expected Spark 4.3.0, got {spark.version}"
spark.sparkContext.setLogLevel("ERROR")

for name, path in tables.items():
    spark.read.parquet(path).createOrReplaceTempView(name)

EPOCH = date(1970, 1, 1)

def encode_val(v, dt_str):
    if v is None:
        return None
    if dt_str == "boolean":
        return ["bool", bool(v)]
    if dt_str == "int":
        return ["int32", int(v)]
    if dt_str == "bigint":
        return ["int64", int(v)]
    if dt_str == "double":
        return ["float64", int(round(float(v) * 1_000_000.0))]
    if dt_str == "string":
        return ["utf8", str(v)]
    if dt_str == "date":
        return ["date", (v - EPOCH).days]
    if dt_str.startswith("decimal("):
        scale = int(dt_str[8:-1].split(",")[1])
        unscaled = int((Decimal(v) * (Decimal(10) ** scale)).to_integral_exact())
        return ["decimal", str(unscaled), scale]
    raise ValueError(f"unsupported type {dt_str}")

out = {}
for label, sql in queries:
    df = spark.sql(sql)
    schema = [[f.name, f.dataType.simpleString(), bool(f.nullable)] for f in df.schema.fields]
    types = [s[1] for s in schema]
    rows = [[encode_val(x, t) for x, t in zip(r, types)] for r in df.collect()]
    out[label] = {"schema": schema, "rows": rows}

print("TPCH22_PYSPARK:" + json.dumps(out))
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
        .find_map(|l| l.strip_prefix("TPCH22_PYSPARK:"))
        .unwrap_or_else(|| panic!("missing TPCH22_PYSPARK in stdout:\n{stdout}"));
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
                        let parts = cell.as_array().unwrap();
                        match parts[0].as_str().unwrap() {
                            "bool" => TypedVal::Bool(parts[1].as_bool().unwrap()),
                            "int32" => TypedVal::Int32(parts[1].as_i64().unwrap() as i32),
                            "int64" => TypedVal::Int64(parts[1].as_i64().unwrap()),
                            "float64" => TypedVal::Float64Micros(parts[1].as_i64().unwrap()),
                            "utf8" => TypedVal::Utf8(parts[1].as_str().unwrap().to_owned()),
                            "date" => TypedVal::Date(parts[1].as_i64().unwrap() as i32),
                            "decimal" => TypedVal::Decimal(
                                parts[1].as_str().unwrap().parse::<i128>().unwrap(),
                                parts[2].as_i64().unwrap() as i8,
                            ),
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

#[tokio::test]
async fn tpch_22_of_22_embedded_distributed_and_pyspark_parity() {
    let dir = TempDir::new("all22");
    let tables = write_tpch_dataset(dir.path());

    // 1. Collect PySpark 4.3.0 ground truth for all 22 official TPC-H queries.
    let pyspark = run_pyspark_tpch_batch(&tables, TPCH_QUERIES);

    // 2. Register all 8 Parquet tables via CreateDataframeViewCommand on Embedded Server.
    let emb_server = make_server();
    let emb_sess = "tpch22-emb";
    for (name, path) in &tables {
        exec_command(
            &emb_server,
            emb_sess,
            pb::Command {
                command_type: Some(pb::command::CommandType::CreateDataframeView(
                    pb::CreateDataFrameViewCommand {
                        input: Some(parquet_relation(path)),
                        name: (*name).into(),
                        is_global: false,
                        replace: true,
                    },
                )),
            },
        )
        .await
        .unwrap_or_else(|e| panic!("embedded register temp view `{name}` failed: {e}"));
    }

    // 3. Start 2-worker DistributedCluster mounting `dir.path()` as catalog `"main"`,
    //    and attach a REAL Remote Connect Server (`GooseBackend::Remote(CoordinatorClient)`)
    //    with session Temp Views over `main.<table>`.
    let cluster = DistributedCluster::start(dir.path()).await;
    let remote_server = make_remote_server(&cluster.server.url);
    let remote_sess = "tpch22-dist";
    for name in tables.keys() {
        exec_command(
            &remote_server,
            remote_sess,
            pb::Command {
                command_type: Some(pb::command::CommandType::CreateDataframeView(
                    pb::CreateDataFrameViewCommand {
                        input: Some(named_table_relation(&format!("tpch.{name}"))),
                        name: (*name).into(),
                        is_global: false,
                        replace: true,
                    },
                )),
            },
        )
        .await
        .unwrap_or_else(|e| panic!("remote register temp view `{name}` failed: {e}"));
    }

    // 4. Execute ALL 22 UNMODIFIED official TPC-H SQL queries on BOTH Embedded AND
    //    Remote 2-worker Distributed Connect Servers, asserting ACTUAL executed client
    //    ArrowBatch schema `(name, data_type, nullable)` + typed rows + `DistributedCluster` routing.
    let mut seen_jobs: HashSet<String> = cluster.jobs().await.into_keys().collect();
    for &(label, sql) in TPCH_QUERIES {
        let (ref_schema, ref_rows) = pyspark
            .get(label)
            .unwrap_or_else(|| panic!("missing PySpark reference for {label}"));
        assert!(
            !ref_rows.is_empty(),
            "[{label}] test dataset must produce non-empty rows"
        );

        // 4a. Embedded via session temp views (unmodified official SQL).
        let (emb_schema, emb_rows) = exec_sql_query(&emb_server, emb_sess, sql)
            .await
            .unwrap_or_else(|e| panic!("[{label}] embedded execution failed: {e}"));
        assert_eq!(
            emb_schema, *ref_schema,
            "[{label}] embedded schema mismatch vs PySpark 4.3.0"
        );
        assert_eq!(
            emb_rows, *ref_rows,
            "[{label}] embedded rows mismatch vs PySpark 4.3.0"
        );

        // 4b. Real Remote Connect Server -> 2-worker DistributedCluster via session temp views
        //     (unmodified official SQL, checking ACTUAL client-received ArrowBatch schema!).
        let (dist_schema, dist_rows) = exec_sql_query(&remote_server, remote_sess, sql)
            .await
            .unwrap_or_else(|e| panic!("[{label}] remote distributed execution failed: {e}"));
        let jobs_after = cluster.jobs().await;
        let new_jobs: Vec<&Value> = jobs_after
            .iter()
            .filter(|(id, _)| !seen_jobs.contains(*id))
            .map(|(_, j)| j)
            .collect();
        assert_eq!(
            new_jobs.len(),
            1,
            "[{label}] expected exactly 1 Coordinator job, got {}",
            new_jobs.len()
        );
        assert_eq!(
            new_jobs[0]["routing_mode"].as_str(),
            Some("DistributedCluster"),
            "[{label}] expected DistributedCluster routing: {}",
            new_jobs[0]
        );
        seen_jobs.extend(jobs_after.into_keys());

        assert_eq!(
            dist_schema, *ref_schema,
            "[{label}] remote distributed client Arrow schema mismatch vs PySpark 4.3.0"
        );
        assert_eq!(
            dist_rows, *ref_rows,
            "[{label}] remote distributed rows mismatch vs PySpark 4.3.0"
        );
    }

    // 5. Verify classic Q15 workflow (`CREATE TEMP VIEW revenue0` + `SELECT` + `DROP VIEW revenue0`)
    //    AND empty 0-column DDL LocalRelation round-trip (`.schema` + `.collect()`) on BOTH
    //    Embedded and Remote 2-worker Distributed Connect Servers!
    let q15_create = "CREATE TEMP VIEW revenue0 AS
        SELECT l_suppkey AS supplier_no, sum(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= date '1996-01-01' AND l_shipdate < date '1996-01-01' + interval '3' month
        GROUP BY l_suppkey";
    let q15_select = "SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
        FROM supplier, revenue0
        WHERE s_suppkey = supplier_no AND total_revenue = (SELECT max(total_revenue) FROM revenue0)
        ORDER BY s_suppkey";

    for (mode_name, srv, sid) in [
        ("embedded", &emb_server, emb_sess),
        ("remote-distributed", &remote_server, remote_sess),
    ] {
        let create_resps = exec_sql_command(srv, sid, q15_create)
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] CREATE TEMP VIEW revenue0 failed: {e}"));
        let create_rel = create_resps
            .into_iter()
            .find_map(|r| match r.response_type {
                Some(pb::execute_plan_response::ResponseType::SqlCommandResult(s)) => s.relation,
                _ => None,
            })
            .expect("CREATE TEMP VIEW SqlCommandResult relation");
        // P1-7: Verify `.schema` and `.collect()` on the returned 0-column LocalRelation succeed!
        let ddl_schema = analyze_relation_schema(srv, sid, create_rel.clone())
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] DDL AnalyzePlan(Schema) failed: {e}"));
        match ddl_schema.kind {
            Some(pb::data_type::Kind::Struct(s)) => assert!(s.fields.is_empty()),
            other => panic!("[{mode_name}] expected empty StructType, got {other:?}"),
        }
        let (ddl_exec_schema, ddl_exec_rows) = exec_relation(srv, sid, create_rel)
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] DDL ExecutePlan(.collect) failed: {e}"));
        assert!(ddl_exec_schema.is_empty());
        assert!(ddl_exec_rows.is_empty());

        let (v_schema, v_rows) = exec_sql_query(srv, sid, q15_select)
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] SELECT from revenue0 failed: {e}"));
        assert_eq!(v_schema, pyspark["Q15"].0, "[{mode_name}] Q15 view schema");
        assert_eq!(v_rows, pyspark["Q15"].1, "[{mode_name}] Q15 view rows");

        let drop_resps = exec_sql_command(srv, sid, "DROP VIEW revenue0")
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] DROP VIEW revenue0 failed: {e}"));
        let drop_rel = drop_resps
            .into_iter()
            .find_map(|r| match r.response_type {
                Some(pb::execute_plan_response::ResponseType::SqlCommandResult(s)) => s.relation,
                _ => None,
            })
            .expect("DROP VIEW SqlCommandResult relation");
        let (drop_schema, drop_rows) = exec_relation(srv, sid, drop_rel)
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] DROP VIEW ExecutePlan(.collect) failed: {e}"));
        assert!(drop_schema.is_empty());
        assert!(drop_rows.is_empty());

        exec_sql_command(srv, sid, "DROP VIEW IF EXISTS revenue0")
            .await
            .unwrap_or_else(|e| panic!("[{mode_name}] DROP VIEW IF EXISTS revenue0 failed: {e}"));
    }

    cluster.stop().await;
}

#[tokio::test]
async fn tpch22_temp_views_intervals_like_and_date_parts_edge_cases() {
    let server = make_server();
    let sid = "edge-sess";

    // Global temp view rejected cleanly with [U-command].
    let err = exec_command(
        &server,
        sid,
        pb::Command {
            command_type: Some(pb::command::CommandType::CreateDataframeView(
                pb::CreateDataFrameViewCommand {
                    input: Some(crate::tests::sql_relation("SELECT 1 AS x")),
                    name: "gv".into(),
                    is_global: true,
                    replace: true,
                },
            )),
        },
    )
    .await
    .unwrap_err();
    assert!(err.message().contains("[U-command]"), "{err}");

    // Duplicate temp view when replace=false -> TEMP_TABLE_OR_VIEW_ALREADY_EXISTS.
    exec_sql_command(&server, sid, "CREATE TEMP VIEW tv1 AS SELECT 1 AS x")
        .await
        .unwrap();
    let dup = exec_sql_command(&server, sid, "CREATE TEMP VIEW tv1 AS SELECT 2 AS x")
        .await
        .unwrap_err();
    assert!(
        dup.message().contains("TEMP_TABLE_OR_VIEW_ALREADY_EXISTS"),
        "{dup}"
    );

    // P2-3: CREATE TEMP VIEW IF NOT EXISTS, CREATE OR REPLACE TEMP VIEW IF NOT EXISTS,
    // and DROP TEMPORARY VIEW must all be rejected matching Spark 4.3.0.
    assert!(
        exec_sql_command(&server, sid, "CREATE TEMP VIEW IF NOT EXISTS tv1 AS SELECT 99 AS x")
            .await
            .is_err()
    );
    let both = exec_sql_command(
        &server,
        sid,
        "CREATE OR REPLACE TEMP VIEW IF NOT EXISTS tv1 AS SELECT 99 AS x",
    )
    .await
    .unwrap_err();
    assert!(
        both.message()
            .contains("CREATE_VIEW_WITH_IF_NOT_EXISTS_AND_REPLACE"),
        "{both}"
    );
    assert!(
        exec_sql_command(&server, sid, "DROP TEMPORARY VIEW tv1")
            .await
            .is_err()
    );

    // P2-4: session.v, system.session.v, and quoted dotted view names work;
    // DROP VIEW on missing session/system.session/bare views returns TABLE_OR_VIEW_NOT_FOUND.
    exec_sql_command(&server, sid, "CREATE TEMP VIEW session.tv_sess AS SELECT 11 AS x")
        .await
        .unwrap();
    exec_sql_command(&server, sid, "CREATE TEMP VIEW system.session.tv_sys AS SELECT 22 AS x")
        .await
        .unwrap();
    exec_sql_command(&server, sid, "CREATE TEMP VIEW `a.b` AS SELECT 33 AS x")
        .await
        .unwrap();
    let (_, rows) = exec_sql_query(
        &server,
        sid,
        "SELECT a.x, b.x, c.x FROM tv_sess a CROSS JOIN tv_sys b CROSS JOIN `a.b` c",
    )
    .await
    .unwrap();
    assert_eq!(
        rows,
        vec![vec![
            TypedVal::Int32(11),
            TypedVal::Int32(22),
            TypedVal::Int32(33)
        ]]
    );
    for drop_sql in [
        "DROP VIEW missing_view",
        "DROP VIEW session.missing_view",
        "DROP VIEW system.session.missing_view",
    ] {
        let e = exec_sql_command(&server, sid, drop_sql).await.unwrap_err();
        assert!(
            e.message().contains("TABLE_OR_VIEW_NOT_FOUND"),
            "{drop_sql} -> {e}"
        );
    }

    // CTE shadows session temp view, while session.tv1 / system.session.tv1 bypass CTEs.
    let (_, rows) = exec_sql_query(
        &server,
        sid,
        "WITH tv1 AS (SELECT 77 AS x) SELECT a.x, b.x, c.x FROM tv1 a CROSS JOIN session.tv1 b CROSS JOIN system.session.tv1 c",
    )
    .await
    .unwrap();
    assert_eq!(
        rows,
        vec![vec![
            TypedVal::Int32(77),
            TypedVal::Int32(1),
            TypedVal::Int32(1)
        ]]
    );

    // P1-1: Self-referential and indirect recursive views rejected at CREATE OR REPLACE time
    // while keeping original `tv1` intact!
    let rec_self = exec_sql_command(
        &server,
        sid,
        "CREATE OR REPLACE TEMP VIEW tv1 AS SELECT x + 1 AS x FROM tv1",
    )
    .await
    .unwrap_err();
    assert!(rec_self.message().contains("RECURSIVE_VIEW"), "{rec_self}");
    let (_, rows) = exec_sql_query(&server, sid, "SELECT x FROM tv1")
        .await
        .unwrap();
    assert_eq!(rows, vec![vec![TypedVal::Int32(1)]]);

    exec_sql_command(&server, sid, "CREATE TEMP VIEW tv_a AS SELECT x FROM tv1")
        .await
        .unwrap();
    let rec_indirect = exec_sql_command(
        &server,
        sid,
        "CREATE OR REPLACE TEMP VIEW tv1 AS SELECT x FROM tv_a",
    )
    .await
    .unwrap_err();
    assert!(
        rec_indirect.message().contains("RECURSIVE_VIEW"),
        "{rec_indirect}"
    );
    let (_, rows) = exec_sql_query(&server, sid, "SELECT x FROM tv1")
        .await
        .unwrap();
    assert_eq!(rows, vec![vec![TypedVal::Int32(1)]]);

    // P1-2: Caller CTEs must NOT leak into SQL view bodies.
    exec_sql_command(&server, sid, "CREATE TEMP VIEW b_iso AS SELECT 1 AS x")
        .await
        .unwrap();
    exec_sql_command(&server, sid, "CREATE TEMP VIEW v_iso AS SELECT * FROM b_iso")
        .await
        .unwrap();
    exec_sql_command(&server, sid, "DROP VIEW b_iso")
        .await
        .unwrap();
    let cte_leak = exec_sql_query(
        &server,
        sid,
        "WITH b_iso AS (SELECT 42 AS x) SELECT * FROM v_iso",
    )
    .await
    .unwrap_err();
    assert!(
        cte_leak.message().contains("TABLE_OR_VIEW_NOT_FOUND")
            || cte_leak.message().contains("[U-source]"),
        "expected unresolved relation (not leaked caller CTE), got: {cte_leak}"
    );

    // P1-3: Creation-time semantic config capture (timeZone).
    set_session_conf(&server, sid, "spark.sql.session.timeZone", "UTC").await;
    exec_sql_command(
        &server,
        sid,
        "CREATE TEMP VIEW v_tz AS SELECT year(CAST(1577836800L AS TIMESTAMP)) AS x",
    )
    .await
    .unwrap();
    set_session_conf(&server, sid, "spark.sql.session.timeZone", "America/Los_Angeles").await;
    let (_, tz_view_rows) = exec_sql_query(&server, sid, "SELECT x FROM v_tz")
        .await
        .unwrap();
    assert_eq!(tz_view_rows, vec![vec![TypedVal::Int32(2020)]]);
    let (_, tz_direct_rows) = exec_sql_query(
        &server,
        sid,
        "SELECT year(CAST(1577836800L AS TIMESTAMP)) AS x",
    )
    .await
    .unwrap();
    assert_eq!(tz_direct_rows, vec![vec![TypedVal::Int32(2019)]]);
    set_session_conf(&server, sid, "spark.sql.session.timeZone", "UTC").await;

    // P2-1: Case-insensitive duplicate column names rejected at CREATE TEMP VIEW time.
    let dup_col = exec_sql_command(&server, sid, "CREATE TEMP VIEW v_dup AS SELECT 1 x, 2 X")
        .await
        .unwrap_err();
    assert!(
        dup_col.message().contains("COLUMN_ALREADY_EXISTS"),
        "{dup_col}"
    );

    // P2-2: Date -> String upcast across view schema evolution + extended-year formatting.
    exec_sql_command(&server, sid, "CREATE TEMP VIEW b_up AS SELECT 'abc' AS x")
        .await
        .unwrap();
    exec_sql_command(&server, sid, "CREATE TEMP VIEW v_up AS SELECT x FROM b_up")
        .await
        .unwrap();
    exec_sql_command(
        &server,
        sid,
        "CREATE OR REPLACE TEMP VIEW b_up AS SELECT DATE '2020-01-02' AS x",
    )
    .await
    .unwrap();
    let (up_schema, up_rows) = exec_sql_query(&server, sid, "SELECT * FROM v_up")
        .await
        .unwrap();
    assert_eq!(up_schema, vec![("x".into(), "string".into(), false)]);
    assert_eq!(up_rows, vec![vec![TypedVal::Utf8("2020-01-02".into())]]);
    let (_, ext_rows) = exec_sql_query(
        &server,
        sid,
        "SELECT CAST(DATE '9999-12-31' + INTERVAL '1' DAY AS STRING), CAST(DATE '0001-01-01' - INTERVAL '1' YEAR AS STRING), CAST(DATE '0001-01-01' - INTERVAL '2' YEAR AS STRING)",
    )
    .await
    .unwrap();
    assert_eq!(
        ext_rows,
        vec![vec![
            TypedVal::Utf8("+10000-01-01".into()),
            TypedVal::Utf8("0000-01-01".into()),
            TypedVal::Utf8("-0001-01-01".into()),
        ]]
    );

    // P1-4, P2-5, P2-6: LIKE raise_error propagation, lazy invalid patterns, UTF-16 ESCAPE, backslash escaping.
    for q in [
        "SELECT raise_error('boom') LIKE '%'",
        "SELECT 'x' NOT LIKE raise_error('boom')",
    ] {
        let e = exec_sql_query(&server, sid, q).await.unwrap_err();
        assert!(e.message().contains("USER_RAISED_EXCEPTION"), "{q} -> {e}");
    }
    let (_, lazy_like) = exec_sql_query(
        &server,
        sid,
        "SELECT NULL LIKE 'a!' ESCAPE '!', IF(false, 'a' LIKE '!' ESCAPE '!', true)",
    )
    .await
    .unwrap();
    assert_eq!(lazy_like, vec![vec![TypedVal::Null, TypedVal::Bool(true)]]);

    let bad_esc_mid = exec_sql_query(&server, sid, r"SELECT 'a' LIKE 'a\\b'")
        .await
        .unwrap_err();
    assert!(
        bad_esc_mid.message().contains("INVALID_FORMAT.ESC_IN_THE_MIDDLE"),
        "{bad_esc_mid}"
    );
    assert!(
        bad_esc_mid.message().contains(r"'a\\b'"),
        "expected escaped backslash in error: {bad_esc_mid}"
    );

    for q in [
        "SELECT 'abc' LIKE 'a%' ESCAPE '😃'",
        "SELECT 'abc' LIKE 'a%' ESCAPE 'ab'",
        "SELECT 'abc' LIKE 'a%' ESCAPE ''",
        "SELECT 'abc' ILIKE 'a%' ESCAPE '😃'",
    ] {
        let e = exec_sql_query(&server, sid, q).await.unwrap_err();
        assert!(e.message().contains("INVALID_ESC"), "{q} -> {e}");
    }
    let fn_esc = exec_sql_query(&server, sid, "SELECT like('abc', 'a%', '😃')")
        .await
        .unwrap_err();
    assert!(
        fn_esc.message().contains("INVALID_ESCAPE_CHAR"),
        "{fn_esc}"
    );

    // P1-5 & P2-7: INTERVAL i64::MIN overflow, ARITHMETIC_OVERFLOW on date_add_months (ANSI & legacy),
    // and unary minus/plus on string intervals.
    let min_iv = exec_sql_query(
        &server,
        sid,
        "SELECT DATE '1970-01-01' + INTERVAL '-9223372036854775808' DAY",
    )
    .await
    .unwrap_err();
    assert!(min_iv.message().contains("INVALID_INTERVAL_FORMAT.ARITHMETIC_EXCEPTION"), "{min_iv}");

    for ansi_val in ["true", "false"] {
        set_session_conf(&server, sid, "spark.sql.ansi.enabled", ansi_val).await;
        let ovf = exec_sql_query(
            &server,
            sid,
            "SELECT DATE '1970-01-01' + INTERVAL '100000000' MONTH",
        )
        .await
        .unwrap_err();
        assert!(
            ovf.message().contains("ARITHMETIC_OVERFLOW"),
            "ansi={ansi_val}: {ovf}"
        );
    }
    set_session_conf(&server, sid, "spark.sql.ansi.enabled", "true").await;

    let (_, neg_str_iv) = exec_sql_query(
        &server,
        sid,
        "SELECT DATE '2020-01-10' + INTERVAL -'1' DAY, DATE '2020-01-10' + INTERVAL +'1' DAY, DATE '2020-01-10' + INTERVAL -'-1' DAY, DATE '2020-01-10' + INTERVAL -'1-2' YEAR TO MONTH",
    )
    .await
    .unwrap();
    assert_eq!(
        neg_str_iv,
        vec![vec![
            TypedVal::Date(epoch_days(2020, 1, 9)),
            TypedVal::Date(epoch_days(2020, 1, 11)),
            TypedVal::Date(epoch_days(2020, 1, 11)),
            TypedVal::Date(epoch_days(2018, 11, 10)),
        ]]
    );

    // P2-8: year(TIMESTAMP_NTZ) is nullable INT; year(TIMESTAMP) is non-nullable INT.
    let (ntz_schema, ntz_rows) = exec_sql_query(
        &server,
        sid,
        "SELECT year(TIMESTAMP_NTZ '2020-01-01 00:00:00') AS a, year(TIMESTAMP '2020-01-01 00:00:00') AS b",
    )
    .await
    .unwrap();
    assert_eq!(
        ntz_schema,
        vec![
            ("a".into(), "int".into(), true),
            ("b".into(), "int".into(), false),
        ]
    );
    assert_eq!(
        ntz_rows,
        vec![vec![TypedVal::Int32(2020), TypedVal::Int32(2020)]]
    );

    // DATE +/- INTERVAL month-end clamping, leap years, YEAR TO MONTH, DAYS, WEEKS.
    let (_, rows) = exec_sql_query(
        &server,
        sid,
        "SELECT \
            DATE '2020-01-31' + INTERVAL '1' MONTH, \
            DATE '2021-01-31' + INTERVAL '1' MONTH, \
            DATE '2020-02-29' + INTERVAL '1' YEAR, \
            DATE '2020-01-31' + INTERVAL '1-1' YEAR TO MONTH, \
            DATE '2020-01-31' - INTERVAL '1-1' YEAR TO MONTH, \
            DATE '1998-12-01' - INTERVAL 90 DAYS, \
            DATE '2020-01-01' + INTERVAL 2 WEEKS",
    )
    .await
    .unwrap();
    assert_eq!(
        rows,
        vec![vec![
            TypedVal::Date(epoch_days(2020, 2, 29)),
            TypedVal::Date(epoch_days(2021, 2, 28)),
            TypedVal::Date(epoch_days(2021, 2, 28)),
            TypedVal::Date(epoch_days(2021, 2, 28)),
            TypedVal::Date(epoch_days(2018, 12, 31)),
            TypedVal::Date(epoch_days(1998, 9, 2)),
            TypedVal::Date(epoch_days(2020, 1, 15)),
        ]]
    );

    // Standalone ANSI and calendar intervals are supported; calendar interval arithmetic is not.
    let (_, iv_rows) = exec_sql_query(&server, sid, "SELECT CAST(INTERVAL '1' DAY AS STRING)")
        .await
        .unwrap();
    assert_eq!(iv_rows, vec![vec![TypedVal::Utf8("INTERVAL '1' DAY".into())]]);
    let (_, cal_rows) = exec_sql_query(&server, sid, "SELECT CAST(make_interval(1) AS STRING)")
        .await
        .unwrap();
    assert_eq!(cal_rows, vec![vec![TypedVal::Utf8("1 years".into())]]);
    let cal_err = exec_sql_query(&server, sid, "SELECT DATE '2020-01-01' + make_interval(1)")
        .await
        .unwrap_err();
    assert!(cal_err.message().contains("[U-type]"), "{cal_err}");

    // LIKE / NOT LIKE: case sensitivity, DOTALL newline matching, ESCAPE, NULLs.
    let (_, rows) = exec_sql_query(
        &server,
        sid,
        "SELECT \
            'a\nb' LIKE 'a%b', \
            'a\nb' LIKE 'a_b', \
            'ABC' LIKE 'a%', \
            'a%b' LIKE 'a!%b' ESCAPE '!', \
            'abc' NOT LIKE 'b%', \
            CAST(NULL AS STRING) LIKE 'a%'",
    )
    .await
    .unwrap();
    assert_eq!(
        rows,
        vec![vec![
            TypedVal::Bool(true),
            TypedVal::Bool(true),
            TypedVal::Bool(false),
            TypedVal::Bool(true),
            TypedVal::Bool(true),
            TypedVal::Null,
        ]]
    );

    // Date part extractors across leap day & ISO week boundaries.
    let (_, rows) = exec_sql_query(
        &server,
        sid,
        "SELECT \
            year(DATE '2020-02-29'), \
            month(DATE '2020-02-29'), \
            day(DATE '2020-02-29'), \
            dayofmonth(DATE '2020-02-29'), \
            quarter(DATE '2020-02-29'), \
            dayofweek(DATE '2020-02-29'), \
            dayofyear(DATE '2020-02-29'), \
            weekofyear(DATE '2020-02-29'), \
            weekofyear(DATE '2021-01-01'), \
            weekofyear(DATE '2019-12-31')",
    )
    .await
    .unwrap();
    assert_eq!(
        rows,
        vec![vec![
            TypedVal::Int32(2020),
            TypedVal::Int32(2),
            TypedVal::Int32(29),
            TypedVal::Int32(29),
            TypedVal::Int32(1),
            TypedVal::Int32(7),
            TypedVal::Int32(60),
            TypedVal::Int32(9),
            TypedVal::Int32(53),
            TypedVal::Int32(1),
        ]]
    );
}

#[tokio::test]
async fn tpch22_view_expansion_memory_and_depth_budgets() {
    let server = make_server();
    let sid = "budget-sess";

    // P1-6a: Chained 4 MiB DataFrame view diamond must fail BEFORE cloning > 64 MiB!
    let big_str = "x".repeat(4 << 20);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "payload",
        ArrowType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(vec![big_str.as_str()]))],
    )
    .unwrap();
    let ipc_data = crate::ipc(&schema, &[batch]).unwrap();
    assert!(ipc_data.len() >= (4 << 20));

    let local_rel = pb::Relation {
        rel_type: Some(pb::relation::RelType::LocalRelation(pb::LocalRelation {
            data: Some(ipc_data),
            schema: None,
        })),
        ..Default::default()
    };
    exec_command(
        &server,
        sid,
        pb::Command {
            command_type: Some(pb::command::CommandType::CreateDataframeView(
                pb::CreateDataFrameViewCommand {
                    input: Some(local_rel),
                    name: "v0".into(),
                    is_global: false,
                    replace: true,
                },
            )),
        },
    )
    .await
    .unwrap();

    // v1 = 8 MiB, v2 = 16 MiB, v3 = 32 MiB, v4 = 64 MiB -> v5 (128 MiB) must be rejected!
    let mut rejected = false;
    for k in 1..=8 {
        let prev = format!("v{}", k - 1);
        let cur = format!("v{k}");
        let res = exec_sql_command(
            &server,
            sid,
            &format!("CREATE TEMP VIEW {cur} AS SELECT * FROM {prev} UNION ALL SELECT * FROM {prev}"),
        )
        .await;
        if let Err(e) = res {
            assert!(
                e.message().contains("[U-local]"),
                "expected 64 MiB LocalRelation budget refusal at {cur}, got: {e}"
            );
            rejected = true;
            break;
        }
    }
    assert!(
        rejected,
        "4 MiB DataFrame view diamond must hit the 64 MiB byte budget before v8"
    );

    // P1-6b: Explicit view recursion depth limit (MAX_VIEW_EXPANSION_DEPTH = 64).
    // Test `resolve_views` directly at the exact 64 (OK) / 65 (rejected) boundary so it cannot
    // be masked by the analyzer's stage depth limit (32).
    {
        use crate::TempView;
        use crate::ir::{DataType as IrType, Field as IrField, Literal as IrLit, Node as IrNode, Plan as IrPlan};

        let mut views = HashMap::new();
        let empty_conf = Arc::new(HashMap::new());
        let schema: Arc<[IrField]> = Arc::from([IrField {
            name: "x".into(),
            ty: IrType::Int,
            nullable: false,
        }]);
        views.insert(
            "d0".to_string(),
            TempView::Sql {
                plan: Arc::new(IrPlan::new(IrNode::Project {
                    input: None,
                    exprs: vec![crate::ir::Expr::Alias {
                        expr: Box::new(crate::ir::Expr::Literal(IrLit::Int(1))),
                        name: "x".into(),
                    }],
                })),
                schema: Arc::clone(&schema),
                conf: Arc::clone(&empty_conf),
                node_count: 1,
                payload_bytes: 0,
            },
        );
        for k in 1..=64 {
            views.insert(
                format!("d{k}"),
                TempView::Sql {
                    plan: Arc::new(IrPlan::new(IrNode::Table {
                        name: vec![format!("d{}", k - 1)],
                    })),
                    schema: Arc::clone(&schema),
                    conf: Arc::clone(&empty_conf),
                    node_count: 1,
                    payload_bytes: 0,
                },
            );
        }

        // Depth 64 (d63 -> d62 -> ... -> d0: 64 expansions) must succeed.
        crate::read::resolve_views(
            IrPlan::new(IrNode::Table {
                name: vec!["d63".into()],
            }),
            &views,
        )
        .expect("64-level view expansion must succeed");

        // Depth 65 (d64 -> ... -> d0: 65th expansion) must fail specifically with view depth limit.
        let err = crate::read::resolve_views(
            IrPlan::new(IrNode::Table {
                name: vec!["d64".into()],
            }),
            &views,
        )
        .unwrap_err();
        assert!(
            err.message().contains("view expansion depth limit"),
            "expected explicit view expansion depth limit at depth 65, got: {err}"
        );

        // Pre-clone byte budget on TempView::Sql: a chain of 5 SQL views each carrying 16 MiB
        // (80 MiB total > 64 MiB) must fail BEFORE cloning the 5th view, while an unrelated query
        // carrying a large literal is NOT rejected merely because session temp views exist.
        let mut chain_views = HashMap::new();
        let sixteen_mib = 16usize << 20;
        chain_views.insert(
            "c0".to_string(),
            TempView::Sql {
                plan: Arc::new(IrPlan::new(IrNode::Project {
                    input: None,
                    exprs: vec![crate::ir::Expr::Literal(IrLit::Int(0))],
                })),
                schema: Arc::clone(&schema),
                conf: Arc::clone(&empty_conf),
                node_count: 1,
                payload_bytes: sixteen_mib,
            },
        );
        for k in 1..=4 {
            chain_views.insert(
                format!("c{k}"),
                TempView::Sql {
                    plan: Arc::new(IrPlan::new(IrNode::Project {
                        input: Some(Box::new(IrPlan::new(IrNode::Table {
                            name: vec![format!("c{}", k - 1)],
                        }))),
                        exprs: vec![crate::ir::Expr::Literal(IrLit::Int(k))],
                    })),
                    schema: Arc::clone(&schema),
                    conf: Arc::clone(&empty_conf),
                    node_count: 2,
                    payload_bytes: sixteen_mib,
                },
            );
        }
        // c3 expands 4 views = 64 MiB exactly (OK).
        crate::read::resolve_views(
            IrPlan::new(IrNode::Table {
                name: vec!["c3".into()],
            }),
            &chain_views,
        )
        .expect("4 x 16 MiB = 64 MiB exact boundary must succeed");
        // c4 expands 5 views = 80 MiB > 64 MiB (rejected pre-clone).
        let err = crate::read::resolve_views(
            IrPlan::new(IrNode::Table {
                name: vec!["c4".into()],
            }),
            &chain_views,
        )
        .unwrap_err();
        assert!(
            err.message().contains("[U-local]"),
            "expected pre-clone 64 MiB refusal on c4, got: {err}"
        );
        // Unrelated query with a >64 MiB literal is unaffected by unrelated session views.
        let unrelated = IrPlan::new(IrNode::Project {
            input: None,
            exprs: vec![crate::ir::Expr::Literal(IrLit::String(
                "z".repeat(crate::lower_plan::MAX_IMPORT_BYTES + 1),
            ))],
        });
        assert!(
            crate::read::resolve_views(unrelated, &chain_views).is_ok(),
            "top-level query without view references must not depend on unrelated session views"
        );
    }

    // P1-03: Variable-length string literal diamond (256 KiB * 2^9 = 128 MiB) must hit the 64 MiB
    // payload budget for BOTH SQL views and DataFrame views.
    let big_lit = "a".repeat(256 * 1024);
    exec_sql_command(
        &server,
        sid,
        &format!("CREATE TEMP VIEW lit_sql0 AS SELECT '{big_lit}' AS s"),
    )
    .await
    .unwrap();
    let mut sql_lit_rejected = false;
    for k in 1..=9 {
        let prev = format!("lit_sql{}", k - 1);
        let cur = format!("lit_sql{k}");
        let res = exec_sql_command(
            &server,
            sid,
            &format!("CREATE TEMP VIEW {cur} AS SELECT * FROM {prev} UNION ALL SELECT * FROM {prev}"),
        )
        .await;
        if let Err(e) = res {
            assert!(
                e.message().contains("[U-local]"),
                "expected 64 MiB payload budget refusal for SQL literal view at {cur}, got: {e}"
            );
            sql_lit_rejected = true;
            break;
        }
    }
    assert!(
        sql_lit_rejected,
        "256 KiB SQL literal view diamond must hit the 64 MiB byte budget by depth 9"
    );

    let df_lit_rel = pb::Relation {
        rel_type: Some(pb::relation::RelType::Sql(pb::Sql {
            query: format!("SELECT '{big_lit}' AS s"),
            ..Default::default()
        })),
        ..Default::default()
    };
    exec_command(
        &server,
        sid,
        pb::Command {
            command_type: Some(pb::command::CommandType::CreateDataframeView(
                pb::CreateDataFrameViewCommand {
                    input: Some(df_lit_rel),
                    name: "lit_df0".into(),
                    is_global: false,
                    replace: true,
                },
            )),
        },
    )
    .await
    .unwrap();
    let mut df_lit_rejected = false;
    for k in 1..=9 {
        let prev = format!("lit_df{}", k - 1);
        let cur = format!("lit_df{k}");
        let res = exec_sql_command(
            &server,
            sid,
            &format!("CREATE TEMP VIEW {cur} AS SELECT * FROM {prev} UNION ALL SELECT * FROM {prev}"),
        )
        .await;
        if let Err(e) = res {
            assert!(
                e.message().contains("[U-local]"),
                "expected 64 MiB payload budget refusal for DataFrame literal view at {cur}, got: {e}"
            );
            df_lit_rejected = true;
            break;
        }
    }
    assert!(
        df_lit_rejected,
        "256 KiB DataFrame literal view diamond must hit the 64 MiB byte budget by depth 9"
    );
}

#[tokio::test]
async fn tpch22_view_preserves_creation_time_ansi_for_aggregates() {
    let server = make_server();
    let sid = "agg-ansi-view-sess";

    // Case 1: View created under ANSI=true must still throw ARITHMETIC_OVERFLOW when queried
    // under ANSI=false (Spark Catalyst View.effectiveSQLConf + Sum.evalContext).
    set_session_conf(&server, sid, "spark.sql.ansi.enabled", "true").await;
    exec_sql_command(
        &server,
        sid,
        "CREATE TEMP VIEW v_sum_ansi AS \
         SELECT SUM(x) AS s FROM VALUES (9223372036854775807L), (1L) AS t(x)",
    )
    .await
    .unwrap();
    exec_sql_command(
        &server,
        sid,
        "CREATE TEMP VIEW v_dec_ansi AS \
         SELECT SUM(x) AS s FROM VALUES \
           (CAST(99999999999999999999999999999999999999 AS DECIMAL(38, 0))), \
           (CAST(1 AS DECIMAL(38, 0))) AS t(x)",
    )
    .await
    .unwrap();

    set_session_conf(&server, sid, "spark.sql.ansi.enabled", "false").await;
    let err = exec_sql_query(&server, sid, "SELECT s FROM v_sum_ansi")
        .await
        .unwrap_err();
    assert!(
        err.message().contains("ARITHMETIC_OVERFLOW"),
        "expected ARITHMETIC_OVERFLOW for ANSI=true view queried under ANSI=false, got: {err}"
    );
    let err = exec_sql_query(&server, sid, "SELECT s FROM v_dec_ansi")
        .await
        .unwrap_err();
    assert!(
        err.message().contains("ARITHMETIC_OVERFLOW"),
        "expected ARITHMETIC_OVERFLOW for ANSI=true decimal SUM view queried under ANSI=false, got: {err}"
    );

    // Case 2: View created under ANSI=false must preserve legacy wrapping/null behavior even when
    // queried under ANSI=true.
    exec_sql_command(
        &server,
        sid,
        "CREATE TEMP VIEW v_sum_legacy AS \
         SELECT SUM(x) AS s FROM VALUES (9223372036854775807L), (1L) AS t(x)",
    )
    .await
    .unwrap();
    exec_sql_command(
        &server,
        sid,
        "CREATE TEMP VIEW v_dec_legacy AS \
         SELECT SUM(x) AS s FROM VALUES \
           (CAST(99999999999999999999999999999999999999 AS DECIMAL(38, 0))), \
           (CAST(1 AS DECIMAL(38, 0))) AS t(x)",
    )
    .await
    .unwrap();

    set_session_conf(&server, sid, "spark.sql.ansi.enabled", "true").await;
    let (_, rows) = exec_sql_query(&server, sid, "SELECT s FROM v_sum_legacy")
        .await
        .unwrap();
    assert_eq!(rows, vec![vec![TypedVal::Int64(i64::MIN)]]);

    let (_, rows) = exec_sql_query(&server, sid, "SELECT s FROM v_dec_legacy")
        .await
        .unwrap();
    assert_eq!(rows, vec![vec![TypedVal::Null]]);
}
