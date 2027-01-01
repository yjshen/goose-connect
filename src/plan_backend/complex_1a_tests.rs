//! Track C Complex Types Batch 1A verification suite covering Spark 4.3.0 parity
//! across Embedded (`goose.variant_bin` C Stream / IPC) AND 2-worker `DistributedCluster`
//! (`HttpControlServer` + `WorkerNode` + `RemotePlanClient` HTTP Arrow IPC):
//! - Lossless `goose.variant_bin` transport for all primitive leaf types inside ARRAY/STRUCT/MAP
//!   (`NaN`, `+Inf`, `-Inf`, 38-digit `Decimal(38, 10)`, `Date`, `Timestamp`, `TimestampNtz`,
//!   `Binary`, `Boolean`, `Byte/Short/Int/Long`, `Float`, `Double`, `String`, deep nesting).
//! - Top-level SQL NULL container vs empty container vs nested NULL (`JsonNull`).
//! - Duplicate struct field names: logical schema `(a, a)` vs Arrow physical schema `(a_0, a_1)`.
//! - `MAP` insertion order, non-string keys, `NULL_MAP_KEY`, `DUPLICATED_MAP_KEY`, `LAST_WIN`.
//! - Signed-zero honesty (`U-signed-zero` on `-0.0`, no false rejections on `+0.0`/`NaN`/`±Inf`).
//! - Accessors (`[]`, `.field`, `.f1.f2`, `map.key`, `array_of_struct.field`, `element_at`,
//!   `try_element_at`, `get`) and sizing (`size`, `cardinality`, `array_size`) in ANSI & Legacy.
//! - Null/empty complex `CAST` and split `MAP` invalid-ordering / set-operation error gates.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, TimestampMicrosecondType,
};
use arrow_array::{Array, Float64Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-complex1a-{prefix}-{}-{}",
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
        for worker_name in ["c1a_w1", "c1a_w2"] {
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
        let http = HttpServerGuard::start(control).await;
        let client = RemotePlanClient::new(&http.url).expect("create remote client");
        Self { http, _workers: workers, client }
    }

    async fn stop(self) {
        self.http.stop().await;
    }
}

fn compile_sql(sql: &str, settings: &[(&str, &str)]) -> Result<CompiledPlan, tonic::Status> {
    let mut conf = crate::default_conf();
    for (k, v) in settings {
        conf.insert((*k).into(), (*v).into());
    }
    let ir_plan = crate::from_sql::parse_query(sql)?;
    let snap = Snapshot { settings: conf, now: 1_700_000_000_000_000 };
    let requests = sources::collect(&ir_plan, &snap.settings);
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
    let read = crate::analyze::analyze(ir_plan, &snap, &evidence)?;
    compile_embedded(read, &cancelled)
}

fn run_embedded(sql: &str, settings: &[(&str, &str)]) -> Result<(CompiledPlan, Vec<RecordBatch>), String> {
    let compiled = compile_sql(sql, settings).map_err(|s| s.to_string())?;
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let sess = db.session(SessionOptions::default()).expect("session");
    let raw = execute_plan_embedded(&sess, &compiled.envelope)
        .map_err(|e| format!("{}|{}", e.condition, e.sql_state.as_deref().unwrap_or("")))?;
    let decoded = raw
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|s| s.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((compiled, decoded))
}

async fn run_remote(
    cluster: &DistributedCluster,
    sql: &str,
    settings: &[(&str, &str)],
) -> Result<(CompiledPlan, Vec<RecordBatch>), String> {
    let compiled = compile_sql(sql, settings).map_err(|s| s.to_string())?;
    let exec = cluster
        .client
        .execute_plan(&compiled.envelope)
        .await
        .map_err(|e| format!("{}|{}", e.condition, e.sql_state.as_deref().unwrap_or("")))?;
    let decoded = exec
        .batches
        .into_iter()
        .map(|b| crate::spark_batch(b, &compiled.schema).map_err(|s| s.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((compiled, decoded))
}

fn assert_analysis_error(sql: &str, settings: &[(&str, &str)], expected_condition: &str) {
    let err = compile_sql(sql, settings).expect_err(&format!("expected error for: {sql}"));
    assert!(
        err.message().contains(expected_condition),
        "SQL `{sql}` expected `{expected_condition}`, got: {}",
        err.message()
    );
}

fn assert_runtime_error_both(
    embedded_res: Result<(CompiledPlan, Vec<RecordBatch>), String>,
    remote_res: Result<(CompiledPlan, Vec<RecordBatch>), String>,
    expected_prefix: &str,
    label: &str,
) {
    let e_err = embedded_res.expect_err(&format!("embedded expected error for {label}"));
    let r_err = remote_res.expect_err(&format!("remote expected error for {label}"));
    assert!(
        e_err.contains(expected_prefix),
        "embedded `{label}` expected `{expected_prefix}`, got `{e_err}`"
    );
    assert!(
        r_err.contains(expected_prefix),
        "remote `{label}` expected `{expected_prefix}`, got `{r_err}`"
    );
}

#[tokio::test]
async fn complex_1a_all_leaf_types_and_deep_nesting_embedded_and_distributed() {
    let cluster = DistributedCluster::start().await;

    let sql = "SELECT \
        array(CAST('NaN' AS DOUBLE), CAST('Infinity' AS DOUBLE), CAST('-Infinity' AS DOUBLE), 0.0d, 3.25d) AS arr_dbl, \
        array(CAST('NaN' AS FLOAT), CAST('Infinity' AS FLOAT), CAST('-Infinity' AS FLOAT), 1.5f) AS arr_flt, \
        array(CAST('1234567890123456789012345678.1234567890' AS DECIMAL(38, 10)), CAST('-0.0000000001' AS DECIMAL(38, 10))) AS arr_dec38, \
        named_struct( \
            'b', true, 'i8', 7Y, 'i16', 300S, 'i32', 42, 'i64', 9000000000L, \
            'd', DATE '2026-01-15', \
            'ts', TIMESTAMP '2026-01-15 12:34:56.789012', \
            'ntz', TIMESTAMP_NTZ '2026-01-15 12:34:56.789012', \
            'bin', X'DEADBEEF00FF', \
            'str', 'hello' \
        ) AS all_leaves, \
        array(named_struct('m', map(2, array('b', NULL), 1, array('a')))) AS deep";

    let (_, emb) = run_embedded(sql, &[]).expect("embedded all_leaf_types");
    let (_, rem) = run_remote(&cluster, sql, &[]).await.expect("remote all_leaf_types");

    for (tag, batches) in [("embedded", &emb), ("remote", &rem)] {
        assert_eq!(batches.len(), 1, "{tag}");
        let b = &batches[0];
        assert_eq!(b.num_rows(), 1, "{tag}");

        // 1. arr_dbl: NaN, +Inf, -Inf, +0.0, 3.25
        let arr_dbl = b.column(0).as_list::<i32>();
        let dvals = arr_dbl.value(0);
        let dprim = dvals.as_primitive::<Float64Type>();
        assert!(dprim.value(0).is_nan(), "{tag} NaN");
        assert!(dprim.value(1).is_infinite() && dprim.value(1).is_sign_positive(), "{tag} +Inf");
        assert!(dprim.value(2).is_infinite() && dprim.value(2).is_sign_negative(), "{tag} -Inf");
        assert_eq!(dprim.value(3).to_bits(), 0.0f64.to_bits(), "{tag} +0.0");
        assert_eq!(dprim.value(4), 3.25, "{tag} 3.25");

        // 2. arr_flt: Float32 NaN, +Inf, -Inf, 1.5
        let arr_flt = b.column(1).as_list::<i32>();
        let fvals = arr_flt.value(0);
        let fprim = fvals.as_primitive::<Float32Type>();
        assert!(fprim.value(0).is_nan(), "{tag} f32 NaN");
        assert!(fprim.value(1).is_infinite() && fprim.value(1).is_sign_positive(), "{tag} f32 +Inf");
        assert!(fprim.value(2).is_infinite() && fprim.value(2).is_sign_negative(), "{tag} f32 -Inf");
        assert_eq!(fprim.value(3), 1.5f32, "{tag} f32 1.5");

        // 3. 38-digit Decimal(38, 10)
        let arr_dec = b.column(2).as_list::<i32>();
        let decvals = arr_dec.value(0);
        let decprim = decvals.as_primitive::<Decimal128Type>();
        assert_eq!(decprim.value(0), 12345678901234567890123456781234567890i128, "{tag} dec38[0]");
        assert_eq!(decprim.value(1), -1i128, "{tag} dec38[1]");

        // 4. Struct with all scalar types (including non-UTF8 Binary & Timestamp/NTZ)
        let st = b.column(3).as_struct();
        assert!(st.column(0).as_boolean().value(0), "{tag} bool");
        assert_eq!(st.column(1).as_primitive::<Int8Type>().value(0), 7i8, "{tag} i8");
        assert_eq!(st.column(2).as_primitive::<Int16Type>().value(0), 300i16, "{tag} i16");
        assert_eq!(st.column(3).as_primitive::<Int32Type>().value(0), 42i32, "{tag} i32");
        assert_eq!(st.column(4).as_primitive::<Int64Type>().value(0), 9_000_000_000i64, "{tag} i64");
        assert_eq!(st.column(5).as_primitive::<Date32Type>().value(0), 20468, "{tag} date 2026-01-15");
        let ts_us = st.column(6).as_primitive::<TimestampMicrosecondType>().value(0);
        let ntz_us = st.column(7).as_primitive::<TimestampMicrosecondType>().value(0);
        assert_eq!(ts_us, ntz_us, "{tag} ts == ntz in UTC");
        assert_eq!(st.column(8).as_binary::<i32>().value(0), &[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF], "{tag} binary");
        assert_eq!(st.column(9).as_string::<i32>().value(0), "hello", "{tag} str");

        // 5. Deeply nested ARRAY<STRUCT<m: MAP<INT, ARRAY<STRING>>>> preserving map insertion order
        let deep = b.column(4).as_list::<i32>();
        let deep_s = deep.value(0);
        let deep_m = deep_s.as_struct().column(0).as_map();
        let entries = deep_m.value(0);
        let ks = entries.column(0).as_primitive::<Int32Type>();
        let vs = entries.column(1).as_list::<i32>();
        assert_eq!(ks.len(), 2, "{tag} map len");
        assert_eq!(ks.value(0), 2, "{tag} map insertion order key 0");
        assert_eq!(ks.value(1), 1, "{tag} map insertion order key 1");
        let v0 = vs.value(0);
        assert_eq!(v0.as_string::<i32>().value(0), "b");
        assert!(v0.is_null(1), "{tag} nested null inside array inside map");
        let v1 = vs.value(1);
        assert_eq!(v1.as_string::<i32>().value(0), "a");
    }

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1a_null_empty_duplicate_struct_and_map_semantics() {
    let cluster = DistributedCluster::start().await;

    // 1. SQL NULL container vs empty container vs container with nested NULL + non-nullable struct child
    let sql_nulls = "SELECT \
        CAST(NULL AS ARRAY<INT>) AS null_arr, \
        CAST(array() AS ARRAY<INT>) AS empty_arr, \
        array(1, NULL) AS arr_with_null, \
        CASE WHEN false THEN STRUCT(1 AS a, 'x' AS b) ELSE NULL END AS null_struct, \
        named_struct() AS empty_struct, \
        CAST(NULL AS STRUCT<a: INT, b: STRING>) AS cast_null_struct, \
        CAST(NULL AS MAP<INT, STRING>) AS null_map, \
        CAST(map() AS MAP<INT, STRING>) AS empty_map, \
        map(1, NULL, 2, 'ok') AS map_with_null_val";
    let (_, emb) = run_embedded(sql_nulls, &[]).expect("embedded nulls");
    let (_, rem) = run_remote(&cluster, sql_nulls, &[]).await.expect("remote nulls");
    for (tag, batches) in [("embedded", &emb), ("remote", &rem)] {
        let b = &batches[0];
        assert!(b.column(0).is_null(0), "{tag} null_arr");
        assert!(!b.column(1).is_null(0) && b.column(1).as_list::<i32>().value(0).is_empty(), "{tag} empty_arr");
        let aw = b.column(2).as_list::<i32>().value(0);
        assert_eq!(aw.as_primitive::<Int32Type>().value(0), 1);
        assert!(aw.is_null(1), "{tag} arr_with_null[1]");
        assert!(b.column(3).is_null(0), "{tag} null_struct");
        assert!(!b.column(4).is_null(0) && b.column(4).as_struct().num_columns() == 0, "{tag} empty_struct");
        assert!(b.column(5).is_null(0), "{tag} cast_null_struct");
        assert!(b.column(6).is_null(0), "{tag} null_map");
        assert!(!b.column(7).is_null(0) && b.column(7).as_map().value(0).len() == 0, "{tag} empty_map");
        let m = b.column(8).as_map().value(0);
        assert!(m.column(1).is_null(0), "{tag} map_with_null_val[0]");
        assert_eq!(m.column(1).as_string::<i32>().value(1), "ok", "{tag} map_with_null_val[1]");
    }

    // 2. Duplicate struct field names: logical schema preserves (a, a), Arrow physical disambiguates (a_0, a_1)
    let sql_dup = "SELECT STRUCT(1 AS a, 'mid' AS b, 2 AS a) AS s";
    let (plan_e, emb_d) = run_embedded(sql_dup, &[]).expect("embedded dup struct");
    let (plan_r, rem_d) = run_remote(&cluster, sql_dup, &[]).await.expect("remote dup struct");
    for (tag, plan, batches) in [("embedded", &plan_e, &emb_d), ("remote", &plan_r, &rem_d)] {
        let ArrowType::Struct(log_fs) = plan.logical_schema.field(0).data_type() else {
            panic!("expected logical struct");
        };
        let log_names: Vec<&str> = log_fs.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(log_names, vec!["a", "b", "a"], "{tag} logical preserves duplicate names");

        let ArrowType::Struct(phys_fs) = plan.schema.field(0).data_type() else {
            panic!("expected physical struct");
        };
        let phys_names: Vec<&str> = phys_fs.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(phys_names, vec!["a_0", "b", "a_1"], "{tag} Arrow physical disambiguates");

        let s = batches[0].column(0).as_struct();
        assert_eq!(s.column(0).as_primitive::<Int32Type>().value(0), 1);
        assert_eq!(s.column(1).as_string::<i32>().value(0), "mid");
        assert_eq!(s.column(2).as_primitive::<Int32Type>().value(0), 2);
    }

    // 3. MAP LAST_WIN preserves first-seen key insertion order
    let sql_lw = "SELECT map(2, 20, 1, 10, 2, 22)";
    let lw_conf = [("spark.sql.mapKeyDedupPolicy", "LAST_WIN")];
    let (_, emb_lw) = run_embedded(sql_lw, &lw_conf).expect("embedded LAST_WIN");
    let (_, rem_lw) = run_remote(&cluster, sql_lw, &lw_conf).await.expect("remote LAST_WIN");
    for (tag, batches) in [("embedded", &emb_lw), ("remote", &rem_lw)] {
        let entries = batches[0].column(0).as_map().value(0);
        let ks = entries.column(0).as_primitive::<Int32Type>();
        let vs = entries.column(1).as_primitive::<Int32Type>();
        assert_eq!((ks.len(), ks.value(0), vs.value(0), ks.value(1), vs.value(1)), (2, 2, 22, 1, 10), "{tag}");
    }

    // 4. MAP runtime errors: NULL_MAP_KEY & DUPLICATED_MAP_KEY (int & NaN)
    for (sql, expected) in [
        ("SELECT map(CAST(NULL AS INT), 1)", "NULL_MAP_KEY|2200E"),
        ("SELECT map(1, 'a', 1, 'b')", "DUPLICATED_MAP_KEY|23505"),
        ("SELECT map(CAST('NaN' AS DOUBLE), 1, CAST('NaN' AS DOUBLE), 2)", "DUPLICATED_MAP_KEY|23505"),
    ] {
        assert_runtime_error_both(
            run_embedded(sql, &[]),
            run_remote(&cluster, sql, &[]).await,
            expected,
            sql,
        );
    }

    // 5. Signed-zero guard: -0.0 inside complex value fails closed with U-signed-zero
    for sql in [
        "SELECT array(-0.0d)",
        "SELECT array(-x) FROM VALUES (0.0d) AS t(x)",
    ] {
        assert_runtime_error_both(
            run_embedded(sql, &[]),
            run_remote(&cluster, sql, &[]).await,
            "U-signed-zero",
            sql,
        );
    }

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1a_accessors_sizing_and_error_gates() {
    let cluster = DistributedCluster::start().await;

    // 1. Accessors: [], dot, nested dot, map.key, array<struct>.field, element_at, try_element_at, get
    let sql_acc = "SELECT \
        array(10, 20, 30)[0], \
        array(10, 20, 30)[2L], \
        map(1, 'a', 2, 'b')[1], \
        map(1, 'a', 2, 'b')[5], \
        map(1, 'a', 2, 'b')['2'], \
        map(CAST('NaN' AS DOUBLE), 99)[CAST('NaN' AS DOUBLE)], \
        map(array(1, 2), 'hit')[array(1, 2)], \
        (STRUCT(100 AS a, STRUCT(200 AS b) AS inner)).inner.b, \
        element_at(array(10, 20, 30), -1), \
        element_at(map(1, 'x'), 1), \
        element_at(map(1, 'x'), 9), \
        try_element_at(array(10, 20), 5), \
        try_element_at(array(10, 20), -2147483648), \
        get(array(10, 20), 0), \
        get(array(10, 20), -1), \
        get(array(10, 20), 5)";
    let (_, emb) = run_embedded(sql_acc, &[]).expect("embedded acc");
    let (_, rem) = run_remote(&cluster, sql_acc, &[]).await.expect("remote acc");
    for (tag, batches) in [("embedded", &emb), ("remote", &rem)] {
        let b = &batches[0];
        assert_eq!(b.column(0).as_primitive::<Int32Type>().value(0), 10, "{tag}[0]");
        assert_eq!(b.column(1).as_primitive::<Int32Type>().value(0), 30, "{tag}[2L]");
        assert_eq!(b.column(2).as_string::<i32>().value(0), "a", "{tag} map[1]");
        assert!(b.column(3).is_null(0), "{tag} map[5]");
        assert_eq!(b.column(4).as_string::<i32>().value(0), "b", "{tag} map['2']");
        assert_eq!(b.column(5).as_primitive::<Int32Type>().value(0), 99, "{tag} map[NaN]");
        assert_eq!(b.column(6).as_string::<i32>().value(0), "hit", "{tag} map[array]");
        assert_eq!(b.column(7).as_primitive::<Int32Type>().value(0), 200, "{tag} nested dot");
        assert_eq!(b.column(8).as_primitive::<Int32Type>().value(0), 30, "{tag} element_at -1");
        assert_eq!(b.column(9).as_string::<i32>().value(0), "x", "{tag} element_at map hit");
        assert!(b.column(10).is_null(0), "{tag} element_at map miss");
        assert!(b.column(11).is_null(0), "{tag} try_element_at OOB");
        assert!(b.column(12).is_null(0), "{tag} try_element_at INT_MIN");
        assert_eq!(b.column(13).as_primitive::<Int32Type>().value(0), 10, "{tag} get 0");
        assert!(b.column(14).is_null(0), "{tag} get -1");
        assert!(b.column(15).is_null(0), "{tag} get 5");
    }

    // 2. Column dot extraction: case-insensitive struct, map.key, array<struct>.field
    let sql_dot = "SELECT s.a, s.A, m.k, m.K, a.x \
        FROM VALUES (named_struct('a', 7), map('k', 9), array(named_struct('x', 1), named_struct('x', 2))) AS t(s, m, a)";
    let (_, emb_dot) = run_embedded(sql_dot, &[]).expect("embedded dot");
    let (_, rem_dot) = run_remote(&cluster, sql_dot, &[]).await.expect("remote dot");
    for (tag, batches) in [("embedded", &emb_dot), ("remote", &rem_dot)] {
        let b = &batches[0];
        assert_eq!(b.column(0).as_primitive::<Int32Type>().value(0), 7, "{tag} s.a");
        assert_eq!(b.column(1).as_primitive::<Int32Type>().value(0), 7, "{tag} s.A");
        assert_eq!(b.column(2).as_primitive::<Int32Type>().value(0), 9, "{tag} m.k");
        assert!(b.column(3).is_null(0), "{tag} m.K case-sensitive miss");
        let ax = b.column(4).as_list::<i32>().value(0);
        assert_eq!(ax.as_primitive::<Int32Type>().values(), &[1, 2], "{tag} a.x");
    }

    // 3. Sizing in ANSI vs Legacy(sizeOfNull=true) vs Legacy(sizeOfNull=false)
    let sql_sz = "SELECT size(array(1,2)), size(map(1,'a')), size(CAST(NULL AS ARRAY<INT>)), \
        cardinality(CAST(NULL AS MAP<INT,INT>)), array_size(CAST(NULL AS ARRAY<INT>))";
    let (_, emb_ansi) = run_embedded(sql_sz, &[]).expect("ansi size");
    let (_, rem_ansi) = run_remote(&cluster, sql_sz, &[]).await.expect("remote ansi size");
    for batches in [&emb_ansi, &rem_ansi] {
        let b = &batches[0];
        assert_eq!(b.column(0).as_primitive::<Int32Type>().value(0), 2);
        assert_eq!(b.column(1).as_primitive::<Int32Type>().value(0), 1);
        assert!(b.column(2).is_null(0));
        assert!(b.column(3).is_null(0));
        assert!(b.column(4).is_null(0));
    }
    let leg_conf = [("spark.sql.ansi.enabled", "false"), ("spark.sql.legacy.sizeOfNull", "true")];
    let (_, emb_leg) = run_embedded(sql_sz, &leg_conf).expect("legacy size");
    let (_, rem_leg) = run_remote(&cluster, sql_sz, &leg_conf).await.expect("remote legacy size");
    for batches in [&emb_leg, &rem_leg] {
        let b = &batches[0];
        assert_eq!(b.column(2).as_primitive::<Int32Type>().value(0), -1);
        assert_eq!(b.column(3).as_primitive::<Int32Type>().value(0), -1);
        assert!(b.column(4).is_null(0));
    }

    // 4. Runtime index errors (ANSI vs Legacy, try_element_at 0)
    for (sql, conf, expected) in [
        ("SELECT array(10, 20)[-1]", &[][..], "INVALID_ARRAY_INDEX|22003"),
        ("SELECT array(10, 20)[2]", &[][..], "INVALID_ARRAY_INDEX|22003"),
        ("SELECT element_at(array(10, 20), 0)", &[][..], "INVALID_INDEX_OF_ZERO|22003"),
        ("SELECT element_at(array(10, 20), 0)", &[("spark.sql.ansi.enabled", "false")][..], "INVALID_INDEX_OF_ZERO|22003"),
        ("SELECT try_element_at(array(10, 20), 0)", &[][..], "INVALID_INDEX_OF_ZERO|22003"),
        ("SELECT element_at(array(10, 20), 5)", &[][..], "INVALID_ARRAY_INDEX_IN_ELEMENT_AT|22003"),
        ("SELECT element_at(array(10, 20), -2147483648)", &[][..], "INVALID_ARRAY_INDEX_IN_ELEMENT_AT|22003"),
    ] {
        assert_runtime_error_both(
            run_embedded(sql, conf),
            run_remote(&cluster, sql, conf).await,
            expected,
            sql,
        );
    }

    // Legacy OOB returns NULL
    let leg = [("spark.sql.ansi.enabled", "false")];
    for sql in ["SELECT array(10, 20)[-1]", "SELECT element_at(array(10, 20), 5)"] {
        let (_, emb_o) = run_embedded(sql, &leg).expect("legacy OOB embedded");
        let (_, rem_o) = run_remote(&cluster, sql, &leg).await.expect("legacy OOB remote");
        assert!(emb_o[0].column(0).is_null(0));
        assert!(rem_o[0].column(0).is_null(0));
    }

    // 5. Analysis errors: named_struct, map key type, struct fields, MAP ordering/set ops
    assert_analysis_error("SELECT named_struct('a')", &[], "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT named_struct(1, 2)", &[], "DATATYPE_MISMATCH.CREATE_NAMED_STRUCT_WITHOUT_FOLDABLE_STRING");
    assert_analysis_error("SELECT named_struct(NULL, 1)", &[], "DATATYPE_MISMATCH.CREATE_NAMED_STRUCT_WITHOUT_FOLDABLE_STRING");
    assert_analysis_error("SELECT map(1)", &[], "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT map(map(1, 2), 'a')", &[], "DATATYPE_MISMATCH.INVALID_MAP_KEY_TYPE");
    assert_analysis_error("SELECT map(array(map(1, 2)), 'a')", &[], "DATATYPE_MISMATCH.INVALID_MAP_KEY_TYPE");
    assert_analysis_error("SELECT s.missing FROM VALUES (named_struct('a', 1)) AS t(s)", &[], "FIELD_NOT_FOUND");
    assert_analysis_error("SELECT s.a FROM VALUES (named_struct('a', 1, 'a', 2)) AS t(s)", &[], "AMBIGUOUS_REFERENCE_TO_FIELDS");
    assert_analysis_error("SELECT get(1, 0)", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT get(NULL, 0)", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT array_size(map(1, 2))", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT element_at(map(1, 'a'), '1')", &[], "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, 2) = map(1, 2)", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT map(1, 2) <=> map(1, 2)", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT map(1, 2) < map(1, 2)", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT array(map(1, 2)) = array(map(1, 2))", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT * FROM VALUES (map(1, 2)) ORDER BY col1", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT MIN(map(1, 2))", &[], "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE");
    assert_analysis_error("SELECT DISTINCT map(1, 2)", &[], "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE");
    assert_analysis_error("SELECT map(1, 2) UNION SELECT map(1, 2)", &[], "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE");
    assert_analysis_error("SELECT map(1, 2) INTERSECT SELECT map(1, 2)", &[], "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE");
    assert_analysis_error("SELECT map(1, 2) EXCEPT SELECT map(1, 2)", &[], "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE");

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1a_multi_row_parquet_embedded_and_distributed_parity() {
    let dir = TempDir::new("parquet");
    let pq_path = dir.path().join("items.parquet");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int32, false),
        ArrowField::new("label", ArrowType::Utf8, true),
        ArrowField::new("score", ArrowType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec![Some("alpha"), None, Some("gamma"), Some("delta")])),
            Arc::new(Float64Array::from(vec![Some(1.5), Some(f64::NAN), Some(f64::INFINITY), None])),
        ],
    )
    .expect("build parquet batch");
    let file = File::create(&pq_path).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("writer");
    writer.write(&batch).expect("write");
    writer.close().expect("close");

    let cluster = DistributedCluster::start().await;
    let pq_str = pq_path.to_string_lossy();
    let sql = format!(
        "SELECT id, \
            named_struct('id', id, 'lbl', label, 'sc', score) AS st, \
            map(id, label, id + 100, 'sentinel') AS mp, \
            array(score, 0.0d) AS arr, \
            size(map(id, label, id + 100, 'sentinel')) AS msz \
         FROM parquet.`{pq_str}` ORDER BY id"
    );

    let (_, emb) = run_embedded(&sql, &[]).expect("embedded parquet complex");
    let (_, rem) = run_remote(&cluster, &sql, &[]).await.expect("remote parquet complex");

    let mut emb_rows: HashMap<i32, (Option<String>, Option<u64>, i32)> = HashMap::new();
    let mut rem_rows: HashMap<i32, (Option<String>, Option<u64>, i32)> = HashMap::new();
    for (target, batches) in [(&mut emb_rows, &emb), (&mut rem_rows, &rem)] {
        for b in batches {
            let ids = b.column(0).as_primitive::<Int32Type>();
            let st = b.column(1).as_struct();
            let lbls = st.column(1).as_string::<i32>();
            let arrs = b.column(3).as_list::<i32>();
            let msz = b.column(4).as_primitive::<Int32Type>();
            for r in 0..b.num_rows() {
                let id = ids.value(r);
                let lbl = (!lbls.is_null(r)).then(|| lbls.value(r).to_string());
                let a = arrs.value(r);
                let sc = (!a.is_null(0)).then(|| {
                    let v = a.as_primitive::<Float64Type>().value(0);
                    if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() }
                });
                target.insert(id, (lbl, sc, msz.value(r)));
            }
        }
    }
    assert_eq!(emb_rows.len(), 4);
    assert_eq!(emb_rows, rem_rows, "Embedded and 2-worker Distributed must match identically");

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1a_round1_review_p1_and_p2_regressions() {
    let cluster = DistributedCluster::start().await;

    // P1-1: BIGINT array subscript nullability uses Spark's Number.intValue() (`as i32`)
    let sql_p1_1 = "SELECT array(1, NULL)[4294967297L] IS NULL, coalesce(array(1, NULL)[4294967297L], 7)";
    for (tag, batches) in [
        ("embedded", run_embedded(sql_p1_1, &[]).expect("p1-1 emb").1),
        ("remote", run_remote(&cluster, sql_p1_1, &[]).await.expect("p1-1 rem").1),
    ] {
        assert!(batches[0].column(0).as_boolean().value(0), "{tag} IS NULL");
        assert_eq!(batches[0].column(1).as_primitive::<Int32Type>().value(0), 7, "{tag} coalesce");
    }

    // P1-2: get() uses Spark implicit CAST(idx AS INT) (ANSI CAST_OVERFLOW, Legacy wrap, 0.9D -> 1)
    let err = run_embedded("SELECT get(array(1), 4294967296L)", &[]).unwrap_err();
    assert!(err.contains("CAST_OVERFLOW"), "ANSI get overflow: {err}");
    let (_, leg_get) =
        run_embedded("SELECT get(array(1), 4294967296L)", &[("spark.sql.ansi.enabled", "false")])
            .expect("legacy get wrap");
    assert_eq!(leg_get[0].column(0).as_primitive::<Int32Type>().value(0), 1);
    let (_, dbl_get) = run_embedded("SELECT get(array(1), 0.9D)", &[]).expect("get double");
    assert_eq!(dbl_get[0].column(0).as_primitive::<Int32Type>().value(0), 1);
    assert_analysis_error("SELECT get(array(1), true)", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");

    // P1-3: VOID / NullType never swallows fallible expressions
    for (q, expected_err) in [
        ("SELECT element_at(map(NULL, 1), 1)", "NULL_MAP_KEY"),
        ("SELECT try_element_at(map(NULL, 'x'), 2)", "NULL_MAP_KEY"),
        ("SELECT element_at(map(), CAST(raise_error('key') AS INT))", "USER_RAISED_EXCEPTION"),
        ("SELECT array_size(raise_error('boom'))", "USER_RAISED_EXCEPTION"),
        ("SELECT map()[1]", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
    ] {
        let err = run_embedded(q, &[]).unwrap_err();
        assert!(err.contains(expected_err), "{q}: expected {expected_err}, got {err}");
    }
    let (_, empty_map_ok) =
        run_embedded("SELECT map()[NULL], element_at(map(), 1)", &[]).expect("pure empty map lookups");
    assert_eq!(empty_map_ok[0].num_rows(), 1);
    assert_eq!(empty_map_ok[0].column(0).data_type(), &ArrowType::Null);
    assert_eq!(empty_map_ok[0].column(0).logical_null_count(), 1);
    assert_eq!(empty_map_ok[0].column(1).data_type(), &ArrowType::Null);
    assert_eq!(empty_map_ok[0].column(1).logical_null_count(), 1);

    // P1-4: Exact MAP lookup implicit coercion contracts
    assert_analysis_error("SELECT map(true, 'yes')[1]", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT element_at(map(1D, 'x'), 1.0)", &[], "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES");
    for (tag, batches) in [
        ("embedded", run_embedded("SELECT element_at(map(1, 'x'), 1L), element_at(map(1, 'x'), 4294967297L)", &[]).expect("p1-4 emb").1),
        ("remote", run_remote(&cluster, "SELECT element_at(map(1, 'x'), 1L), element_at(map(1, 'x'), 4294967297L)", &[]).await.expect("p1-4 rem").1),
    ] {
        assert_eq!(batches[0].column(0).as_string::<i32>().value(0), "x", "{tag} map(1,'x')[1L]");
        assert!(batches[0].column(1).is_null(0), "{tag} map(1,'x')[4294967297L]");
    }

    // P1-5: Scope-first multi-part field resolution (ORDER BY output & correlated subquery)
    let sql_order_scope =
        "SELECT named_struct('f', g) AS s FROM VALUES (1, 2), (2, 1) AS s(f, g) ORDER BY s.f";
    for (tag, batches) in [
        ("embedded", run_embedded(sql_order_scope, &[]).expect("p1-5a emb").1),
        ("remote", run_remote(&cluster, sql_order_scope, &[]).await.expect("p1-5a rem").1),
    ] {
        let s = batches[0].column(0).as_struct();
        let f_col = s.column(0).as_primitive::<Int32Type>();
        assert_eq!((f_col.value(0), f_col.value(1)), (1, 2), "{tag} ORDER BY s.f sorts by output struct");
    }
    let sql_subq_scope =
        "SELECT (SELECT s.f FROM VALUES (named_struct('f', 1)) AS t(s)) AS got FROM VALUES (9) AS s(f)";
    for (tag, batches) in [
        ("embedded", run_embedded(sql_subq_scope, &[]).expect("p1-5b emb").1),
        ("remote", run_remote(&cluster, sql_subq_scope, &[]).await.expect("p1-5b rem").1),
    ] {
        assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().value(0), 1, "{tag} local struct beats outer");
    }

    // P1-6: resolvableNullability enforced on ARRAY and MAP CAST (proto DataType API)
    {
        use crate::ir::{DataType as T, EvalMode, Expr as IrExpr, Node, Plan as IrPlan};
        let snap = crate::logical::Snapshot::default();
        let arr_with_null = IrExpr::Function {
            name: "array".into(),
            args: vec![IrExpr::Literal(crate::ir::Literal::Int(1)), IrExpr::Literal(crate::ir::Literal::Null(T::Null))],
            distinct: false,
            filter: None,
        };
        let bad_arr_cast = IrPlan::new(Node::Project {
            input: None,
            exprs: vec![IrExpr::Cast {
                expr: Box::new(arr_with_null),
                to: T::Array(Box::new(T::Int), false),
                mode: EvalMode::Ansi,
                keep_name: false,
            }],
        });
        let err = crate::analyze::analyze(bad_arr_cast, &snap, &Default::default()).err().unwrap();
        assert!(err.message().contains("CAST_WITHOUT_SUGGESTION"), "narrow array containsNull: {err}");

        let map_with_null = IrExpr::Function {
            name: "map".into(),
            args: vec![
                IrExpr::Literal(crate::ir::Literal::Int(1)),
                IrExpr::Literal(crate::ir::Literal::Null(T::Null)),
            ],
            distinct: false,
            filter: None,
        };
        let bad_map_cast = IrPlan::new(Node::Project {
            input: None,
            exprs: vec![IrExpr::Cast {
                expr: Box::new(map_with_null),
                to: T::Map(Box::new(T::Int), Box::new(T::Int), false),
                mode: EvalMode::Ansi,
                keep_name: false,
            }],
        });
        let err = crate::analyze::analyze(bad_map_cast, &snap, &Default::default()).err().unwrap();
        assert!(err.message().contains("CAST_WITHOUT_SUGGESTION"), "narrow map valueContainsNull: {err}");
    }

    // P1-7: Exact Spark collection constructor wider-type coercion
    let (_, p1_7) = run_embedded(
        "SELECT array(true, 'false'), array('1', X'FF'), array(TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP_NTZ '2020-01-02 00:00:00')",
        &[],
    )
    .expect("p1-7 ANSI");
    assert_eq!(p1_7[0].column(0).as_list::<i32>().value(0).as_boolean().value(1), false);
    assert_eq!(p1_7[0].column(1).as_list::<i32>().value(0).as_binary::<i32>().value(0), b"1");
    assert_eq!(p1_7[0].column(1).as_list::<i32>().value(0).as_binary::<i32>().value(1), &[0xff]);
    assert_analysis_error(
        "SELECT array(true, 'false')",
        &[("spark.sql.ansi.enabled", "false")],
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
    );
    assert_analysis_error(
        "SELECT array('1', X'FF')",
        &[("spark.sql.ansi.enabled", "false")],
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
    );

    // P2-1: ANSI [] nullable index -> U-element-at-null-index (never INTERNAL), untyped NULL -> UNEXPECTED_INPUT_TYPE
    let err = run_embedded("SELECT array(10)[CAST(NULL AS INT)]", &[]).unwrap_err();
    assert!(err.contains("U-element-at-null-index"), "ANSI [] null idx: {err}");
    assert_analysis_error("SELECT element_at(array(1), NULL)", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT try_element_at(array(1), NULL)", &[], "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");

    // P2-2: Unified ExtractValue: array(struct(1 AS f))['f'] -> [1], struct(1 AS f)[1] -> INVALID_EXTRACT_FIELD_TYPE
    let (_, p2_2) = run_embedded("SELECT array(struct(1 AS f))['f']", &[]).expect("p2-2");
    assert_eq!(p2_2[0].column(0).as_list::<i32>().value(0).as_primitive::<Int32Type>().value(0), 1);
    assert_analysis_error("SELECT struct(1 AS f)[1]", &[], "INVALID_EXTRACT_FIELD_TYPE");

    // P2-3: plan_id nested field fallback (`df.select(df["s.f"])`)
    {
        use crate::ir::{Expr as IrExpr, Node, Plan as IrPlan};
        let mut child = IrPlan::new(Node::Project {
            input: None,
            exprs: vec![IrExpr::Alias {
                name: "s".into(),
                expr: Box::new(IrExpr::Function {
                    name: "named_struct".into(),
                    args: vec![
                        IrExpr::Literal(crate::ir::Literal::String("f".into())),
                        IrExpr::Literal(crate::ir::Literal::Int(42)),
                    ],
                    distinct: false,
                    filter: None,
                }),
            }],
        });
        child.plan_id = Some(77);
        let plan = IrPlan::new(Node::Project {
            input: Some(Box::new(child)),
            exprs: vec![IrExpr::Column { name: vec!["s".into(), "f".into()], plan_id: Some(77) }],
        });
        let read = match crate::analyze::analyze(
            plan,
            &crate::logical::Snapshot::default(),
            &Default::default(),
        ) {
            Ok(r) => r,
            Err(e) => panic!("df['s.f'] with plan_id must resolve: {e}"),
        };
        assert_eq!(read.plan.output[0].name, "f");
        assert_eq!(read.plan.output[0].ty, crate::ir::DataType::Int);
    }

    // P2-4: Unicode case ambiguity fails closed with U-case-collision
    let err = run_embedded("SELECT named_struct('K', 1, '\u{212a}', 2)['k']", &[]).unwrap_err();
    assert!(err.contains("[U-case-collision]"), "Unicode struct lookup: {err}");

    // P2-5: Constructor + direct extract sibling fallibility (SimplifyExtractValueOps)
    let sql_p2_5 = "SELECT \
        named_struct('ok', 1, 'bad', raise_error('boom')).ok, \
        array(1, CAST(raise_error('boom') AS INT))[0], \
        map(1, 1, 2, CAST(raise_error('boom') AS INT))[1]";
    for (tag, batches) in [
        ("embedded", run_embedded(sql_p2_5, &[]).expect("p2-5 emb").1),
        ("remote", run_remote(&cluster, sql_p2_5, &[]).await.expect("p2-5 rem").1),
    ] {
        assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().value(0), 1, "{tag} struct.ok");
        assert_eq!(batches[0].column(1).as_primitive::<Int32Type>().value(0), 1, "{tag} arr[0]");
        assert_eq!(batches[0].column(2).as_primitive::<Int32Type>().value(0), 1, "{tag} map[1]");
    }
    let err = run_embedded("SELECT map(NULL, 1, 1, 2)[1]", &[]).unwrap_err();
    assert!(err.contains("NULL_MAP_KEY"), "map(NULL,1,1,2)[1]: {err}");
    let err = run_embedded("SELECT map(1, 1, 1, 2)[1]", &[]).unwrap_err();
    assert!(err.contains("DUPLICATED_MAP_KEY"), "map(1,1,1,2)[1]: {err}");

    // P2-6: Strict variant_arrow decoder schema representability + Parquet nested scan rejection
    {
        use arrow_array::BinaryArray;
        use goose_variant::VariantBuilder;

        // 1. Float32 finite overflow (1e100 -> +Inf) rejected
        let mut vb = VariantBuilder::new();
        vb.begin_array();
        vb.add_f64(1e100);
        vb.end_array().unwrap();
        let bytes = vb.finish_into_vec().unwrap();
        let col: arrow_array::ArrayRef = Arc::new(BinaryArray::from(vec![Some(bytes.as_slice())]));
        let field = Arc::new(ArrowField::new(
            "a",
            ArrowType::List(Arc::new(ArrowField::new("element", ArrowType::Float32, true))),
            true,
        ));
        assert!(crate::variant_arrow::decode_variant_bin_column(&col, &field).is_err());

        // 2. Decimal(2, 0) precision overflow (123) rejected
        let mut vb = VariantBuilder::new();
        vb.begin_array();
        vb.add_decimal128(123, 0);
        vb.end_array().unwrap();
        let bytes = vb.finish_into_vec().unwrap();
        let col: arrow_array::ArrayRef = Arc::new(BinaryArray::from(vec![Some(bytes.as_slice())]));
        let field = Arc::new(ArrowField::new(
            "d",
            ArrowType::List(Arc::new(ArrowField::new("element", ArrowType::Decimal128(2, 0), true))),
            true,
        ));
        assert!(crate::variant_arrow::decode_variant_bin_column(&col, &field).is_err());

        // 3. Root JsonNull in non-null binary slot rejected
        let mut vb = VariantBuilder::new();
        vb.add_json_null();
        let bytes = vb.finish_into_vec().unwrap();
        let col: arrow_array::ArrayRef = Arc::new(BinaryArray::from(vec![Some(bytes.as_slice())]));
        let field = Arc::new(ArrowField::new(
            "n",
            ArrowType::List(Arc::new(ArrowField::new("element", ArrowType::Int32, true))),
            true,
        ));
        assert!(crate::variant_arrow::decode_variant_bin_column(&col, &field).is_err());

        // 4. Sliced BinaryArray decodes exact slice
        let mut vb1 = VariantBuilder::new();
        vb1.begin_array();
        vb1.add_i64(10);
        vb1.end_array().unwrap();
        let b1 = vb1.finish_into_vec().unwrap();
        let mut vb2 = VariantBuilder::new();
        vb2.begin_array();
        vb2.add_i64(20);
        vb2.end_array().unwrap();
        let b2 = vb2.finish_into_vec().unwrap();
        let full: arrow_array::ArrayRef =
            Arc::new(BinaryArray::from(vec![Some(b1.as_slice()), Some(b2.as_slice())]));
        let sliced = full.slice(1, 1);
        let field = Arc::new(ArrowField::new(
            "s",
            ArrowType::List(Arc::new(ArrowField::new("element", ArrowType::Int32, false))),
            false,
        ));
        let decoded = crate::variant_arrow::decode_variant_bin_column(&sliced, &field).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded.as_list::<i32>().value(0).as_primitive::<Int32Type>().value(0), 20);

        // 5. Parquet scan of nested STRUCT/MAP fails closed cleanly (Opus P2-5)
        let dir = TempDir::new("parquet_nested_reject");
        let pq_path = dir.path().join("nested.parquet");
        let st_fields = arrow_schema::Fields::from(vec![ArrowField::new("x", ArrowType::Float64, true)]);
        let pq_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "st",
            ArrowType::Struct(st_fields.clone()),
            true,
        )]));
        let st_arr = arrow_array::StructArray::try_new(
            st_fields,
            vec![Arc::new(Float64Array::from(vec![Some(-0.0)]))],
            None,
        )
        .unwrap();
        let pq_batch = RecordBatch::try_new(pq_schema.clone(), vec![Arc::new(st_arr)]).unwrap();
        let f = File::create(&pq_path).unwrap();
        let mut w = ArrowWriter::try_new(f, pq_schema, None).unwrap();
        w.write(&pq_batch).unwrap();
        w.close().unwrap();
        let q = format!("SELECT * FROM parquet.`{}`", pq_path.to_string_lossy());
        let err = run_embedded(&q, &[]).unwrap_err();
        assert!(err.contains("[U-parquet-type]"), "nested parquet must reject: {err}");
    }

    // P2-8: Exact Spark error classes & validation order for MAP gates & constructors
    assert_analysis_error("SELECT map(1, 2, true, 3)", &[], "DATATYPE_MISMATCH.CREATE_MAP_KEY_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, 2, 3, true)", &[], "DATATYPE_MISMATCH.CREATE_MAP_VALUE_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, 2) = 1", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error("SELECT map(1, 2) UNION SELECT 1", &[], "INCOMPATIBLE_COLUMN_TYPE");
    assert_analysis_error("SELECT map(1, 2) INTERSECT SELECT 1", &[], "INCOMPATIBLE_COLUMN_TYPE");
    assert_analysis_error("SELECT named_struct(CAST(NULL AS STRING), 1)", &[], "DATATYPE_MISMATCH.UNEXPECTED_NULL");

    // P2-9: Struct field names, accessor labels, TRY_CAST labels, array_of_struct.f[0], array(1,NULL)[0+0]
    let (sch1, _) = run_embedded("SELECT struct(named_struct('a', 1)['a'])", &[]).expect("p2-9a");
    let ArrowType::Struct(s1_fields) = sch1.logical_schema.fields()[0].data_type() else {
        panic!("expected Struct, got {:?}", sch1.logical_schema.fields()[0].data_type());
    };
    assert_eq!(s1_fields[0].name(), "a");
    assert_eq!(s1_fields[0].data_type(), &ArrowType::Int32);
    assert!(!s1_fields[0].is_nullable());
    let (sch2, _) = run_embedded("SELECT named_struct('a', 1)['a']", &[]).expect("p2-9b");
    assert_eq!(sch2.logical_schema.fields()[0].name(), "named_struct(a, 1).a");
    let (sch3, _) = run_embedded(
        "SELECT try_cast(array() AS array<int>), try_cast(map() AS map<int,int>), array(struct(1 AS f), NULL).f[0], array(1, NULL)[0+0]",
        &[],
    )
    .expect("p2-9c");
    assert_eq!(sch3.logical_schema.fields()[0].name(), "array()");
    assert_eq!(sch3.logical_schema.fields()[1].name(), "map()");
    assert!(!sch3.logical_schema.fields()[2].is_nullable(), "array(struct(1 AS f), NULL).f[0] must be non-nullable");
    assert!(!sch3.logical_schema.fields()[3].is_nullable(), "array(1, NULL)[0+0] must be non-nullable");

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1a_round2_review_regressions() {
    let cluster = DistributedCluster::start().await;

    // P1-1: Constant ordinal evaluation never bypasses ANSI overflow and respects Legacy width wrap
    let err = run_embedded("SELECT array(99)[CAST(4294967296L AS INT)]", &[]).unwrap_err();
    assert!(err.contains("CAST_OVERFLOW"), "CAST(4294967296L AS INT) must overflow: {err}");
    let err = run_embedded("SELECT array(99)[4294967296L * 4294967296L]", &[]).unwrap_err();
    assert!(err.contains("ARITHMETIC_OVERFLOW"), "BIGINT mul overflow: {err}");
    let err = run_embedded("SELECT get(array(1), 4294967296L) IS NULL", &[]).unwrap_err();
    assert!(err.contains("CAST_OVERFLOW"), "get + IS NULL must raise CAST_OVERFLOW: {err}");
    let arr45: String = (0..=44).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let (_, leg_wrap) = run_embedded(
        &format!("SELECT array({arr45})[CAST(300 AS TINYINT)]"),
        &[("spark.sql.ansi.enabled", "false")],
    )
    .expect("Legacy CAST(300 AS TINYINT) wraps to 44");
    assert_eq!(leg_wrap[0].column(0).as_primitive::<Int32Type>().value(0), 44);
    let (sch_abs, b_abs) = run_embedded("SELECT array(1, NULL)[abs(0)]", &[]).expect("array[abs(0)]");
    assert!(!sch_abs.logical_schema.fields()[0].is_nullable(), "array(1, NULL)[abs(0)] non-nullable");
    assert_eq!(b_abs[0].column(0).as_primitive::<Int32Type>().value(0), 1);
    let err = run_embedded("SELECT array(1, NULL)[abs(-2147483648)]", &[]).unwrap_err();
    assert!(err.contains("ARITHMETIC_OVERFLOW"), "abs(INT_MIN) must overflow: {err}");

    // P1-2: Nullable-index rejection is NEVER elided by parent IS NULL / COALESCE
    for q in [
        "SELECT array(10)[CAST(NULL AS INT)] IS NULL",
        "SELECT element_at(array(10), CAST(NULL AS INT)) IS NULL",
        "SELECT coalesce(array(10)[CAST(NULL AS INT)], 7)",
    ] {
        let err = run_embedded(q, &[]).unwrap_err();
        assert!(err.contains("U-element-at-null-index"), "{q} must retain rejection: {err}");
    }

    // P1-3: element_at(map, key) uses TypeCoercion.findTightestCommonType (Float + Int -> Float);
    // GetMapValue rejects String -> Boolean in Legacy mode
    let sql_fi = "SELECT element_at(map(16777216F, 'x'), 16777217)";
    for (tag, batches) in [
        ("embedded", run_embedded(sql_fi, &[]).expect("p1-3 emb").1),
        ("remote", run_remote(&cluster, sql_fi, &[]).await.expect("p1-3 rem").1),
    ] {
        assert_eq!(batches[0].column(0).as_string::<i32>().value(0), "x", "{tag} float+int map lookup");
    }
    assert_analysis_error(
        "SELECT map(true, 'yes')[k] FROM VALUES ('true') AS t(k)",
        &[("spark.sql.ansi.enabled", "false")],
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
    );
    let (_, ansi_bool_k) =
        run_embedded("SELECT map(true, 'yes')[k] FROM VALUES ('true') AS t(k)", &[])
            .expect("ANSI map(bool)[string]");
    assert_eq!(ansi_bool_k[0].column(0).as_string::<i32>().value(0), "yes");

    // P1-4: Inner scalar prefix stops outer-scope fallback with INVALID_EXTRACT_BASE_FIELD_TYPE
    assert_analysis_error(
        "SELECT (SELECT s.f FROM VALUES (1) AS t(s)) AS got FROM VALUES (9) AS s(f)",
        &[],
        "INVALID_EXTRACT_BASE_FIELD_TYPE",
    );

    // P1-5: DECIMAL wider type > 38 digits trims fractional scale to preserve integral digits
    let (sch_dec, b_dec) =
        run_embedded("SELECT array(0L, 0.12345678901234567891)[1]", &[]).expect("p1-5 array dec");
    assert_eq!(sch_dec.logical_schema.fields()[0].data_type(), &ArrowType::Decimal128(38, 18));
    assert_eq!(
        b_dec[0].column(0).as_primitive::<arrow_array::types::Decimal128Type>().value(0),
        123_456_789_012_345_679i128
    );
    let err = run_embedded("SELECT map(0L, 1, 0.00000000000000000001, 2)", &[]).unwrap_err();
    assert!(err.contains("DUPLICATED_MAP_KEY"), "map decimal truncation dup key: {err}");

    // P2-A: VOID / NULL resolution-time rules (`NULL[raise_error]`, `size(raise_error)`)
    let (_, nsub) = run_embedded("SELECT NULL[raise_error('boom')]", &[]).expect("NULL[raise_error]");
    assert_eq!(nsub[0].column(0).data_type(), &ArrowType::Null);
    let (_, sz_ansi) = run_embedded("SELECT size(raise_error('boom'))", &[]).expect("ANSI size(raise_error)");
    assert!(sz_ansi[0].column(0).is_null(0));
    let (_, sz_leg) = run_embedded(
        "SELECT size(raise_error('boom'))",
        &[("spark.sql.ansi.enabled", "false")],
    )
    .expect("Legacy size(raise_error)");
    assert_eq!(sz_leg[0].column(0).as_primitive::<Int32Type>().value(0), -1);

    // P2-B: SimplifyExtractValueOps for Get and ArrayStructExtract
    let sql_p2_b = "SELECT \
        get(array(1, CAST(raise_error('boom') AS INT)), 0), \
        array(named_struct('ok', 1, 'bad', raise_error('boom'))).ok";
    for (tag, batches) in [
        ("embedded", run_embedded(sql_p2_b, &[]).expect("p2-b emb").1),
        ("remote", run_remote(&cluster, sql_p2_b, &[]).await.expect("p2-b rem").1),
    ] {
        assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().value(0), 1, "{tag} get fold");
        assert_eq!(
            batches[0].column(1).as_list::<i32>().value(0).as_primitive::<Int32Type>().value(0),
            1,
            "{tag} array<struct>.ok fold"
        );
    }

    // P2-C: Exact Float32 round-trip representability (rejects 1e-50 underflow to 0.0)
    {
        use arrow_array::BinaryArray;
        use goose_variant::VariantBuilder;
        let mut vb = VariantBuilder::new();
        vb.begin_array();
        vb.add_f64(1e-50);
        vb.end_array().unwrap();
        let bytes = vb.finish_into_vec().unwrap();
        let col: arrow_array::ArrayRef = Arc::new(BinaryArray::from(vec![Some(bytes.as_slice())]));
        let field = Arc::new(ArrowField::new(
            "f",
            ArrowType::List(Arc::new(ArrowField::new("element", ArrowType::Float32, true))),
            true,
        ));
        assert!(crate::variant_arrow::decode_variant_bin_column(&col, &field).is_err());
    }

    // P2-D: Exact validation order & error params
    assert_analysis_error("SELECT map(1, 2) UNION SELECT 1, 2", &[], "NUM_COLUMNS_MISMATCH");
    assert_analysis_error("SELECT map(1, 2) = map('1', 2)", &[], "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES");
    assert_analysis_error(
        "SELECT named_struct(1, 2, CAST(NULL AS STRING), 3)",
        &[],
        "DATATYPE_MISMATCH.CREATE_NAMED_STRUCT_WITHOUT_FOLDABLE_STRING",
    );
    let err = compile_sql("SELECT struct(1 AS f)[1]", &[]).unwrap_err();
    assert!(err.message().contains("INVALID_EXTRACT_FIELD_TYPE"), "{err}");
    assert!(err.message().contains("\"1\""), "extraction param should be \"1\", got: {err}");

    // P2-E: Struct field naming (case-preserving requested name, map['x'], array<struct>['x']) + Legacy has_string_type
    let (sch_nm, _) = run_embedded(
        "SELECT struct(named_struct('A', 1)['a']), struct(map('x', 1)['x']), struct(array(named_struct('x', 1))['x'])",
        &[],
    )
    .expect("p2-e struct names");
    for (idx, expected_name) in [(0, "a"), (1, "x"), (2, "x")] {
        let ArrowType::Struct(fs) = sch_nm.logical_schema.fields()[idx].data_type() else {
            panic!("expected Struct at col {idx}");
        };
        assert_eq!(fs[0].name(), expected_name, "col {idx} struct field name");
    }
    assert_analysis_error(
        "SELECT array(map(1, TIMESTAMP '2020-01-01 00:00:00'), map(1, 1), map(1, 'x'))",
        &[("spark.sql.ansi.enabled", "false")],
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
    );

    // P3-1: Java Double.toString scientific notation in DUPLICATED_MAP_KEY
    let err = run_embedded("SELECT map(1.0e7, 1, 1.0e7, 2)", &[]).unwrap_err();
    assert!(err.contains("DUPLICATED_MAP_KEY"), "{err}");

    // Parquet MAP scan rejection + LocalRelation STRUCT/MAP rejection
    {
        let dir = TempDir::new("parquet_map_reject");
        let pq_path = dir.path().join("map.parquet");
        let entries_fields = arrow_schema::Fields::from(vec![
            ArrowField::new("key", ArrowType::Int32, false),
            ArrowField::new("value", ArrowType::Utf8, true),
        ]);
        let entries_field = Arc::new(ArrowField::new(
            "entries",
            ArrowType::Struct(entries_fields.clone()),
            false,
        ));
        let pq_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "m",
            ArrowType::Map(entries_field.clone(), false),
            true,
        )]));
        let entries_arr = arrow_array::StructArray::try_new(
            entries_fields,
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec![Some("a")])),
            ],
            None,
        )
        .unwrap();
        let map_arr = arrow_array::MapArray::try_new(
            entries_field,
            arrow_buffer::OffsetBuffer::new(vec![0i32, 1].into()),
            entries_arr,
            None,
            false,
        )
        .unwrap();
        let pq_batch = RecordBatch::try_new(pq_schema.clone(), vec![Arc::new(map_arr)]).unwrap();
        let f = File::create(&pq_path).unwrap();
        let mut w = ArrowWriter::try_new(f, pq_schema, None).unwrap();
        w.write(&pq_batch).unwrap();
        w.close().unwrap();
        let q = format!("SELECT * FROM parquet.`{}`", pq_path.to_string_lossy());
        let err = run_embedded(&q, &[]).unwrap_err();
        assert!(err.contains("[U-parquet-type]"), "nested MAP parquet must reject: {err}");

        // LocalRelation with STRUCT/MAP must fail closed with U-local
        use crate::ir::{DataType as T, Field as IrField, Node, Plan as IrPlan};
        for ty in [
            T::Struct(vec![IrField { name: "x".into(), ty: T::Double, nullable: true }]),
            T::Map(Box::new(T::Int), Box::new(T::Double), true),
        ] {
            let lr = IrPlan::new(Node::LocalRelation {
                data: None,
                schema: Some(vec![IrField { name: "c".into(), ty, nullable: true }]),
            });
            let err = crate::analyze::analyze(lr, &crate::logical::Snapshot::default(), &Default::default())
                .err()
                .expect("LocalRelation STRUCT/MAP must reject");
            assert!(err.message().contains("[U-local]"), "LocalRelation must reject with U-local: {err}");
        }
    }

    cluster.stop().await;
}

#[tokio::test]
async fn complex_1a_round3_review_regressions() {
    // P1-1: Recursive nullable-index rejection guards indirect parents, mul-zero, and self-cmp
    for q in [
        "SELECT abs(array(10)[CAST(NULL AS INT)]) IS NULL",
        "SELECT abs(element_at(array(10), CAST(NULL AS INT))) IS NOT NULL",
        "SELECT (array(10)[CAST(NULL AS INT)] + 1) IS NULL",
        "SELECT coalesce(array(10)[CAST(NULL AS INT)] + 1, 7)",
        "SELECT array(10)[CAST(NULL AS INT)] * 0",
        "SELECT array(10)[CAST(NULL AS INT)] = array(10)[CAST(NULL AS INT)]",
    ] {
        let err = run_embedded(q, &[]).unwrap_err();
        assert!(err.contains("U-element-at-null-index"), "{q} must retain rejection: {err}");
    }

    // P1-2: Legacy GetMapValue allows STRING literal -> BOOLEAN, rejects column / CAST
    let (_, leg_lit) = run_embedded(
        "SELECT map(true, 'yes')['true']",
        &[("spark.sql.ansi.enabled", "false")],
    )
    .expect("Legacy map(bool)['true']");
    assert_eq!(leg_lit[0].column(0).as_string::<i32>().value(0), "yes");
    let (_, leg_bad_lit) = run_embedded(
        "SELECT map(true, 'yes')['not_a_bool']",
        &[("spark.sql.ansi.enabled", "false")],
    )
    .expect("Legacy map(bool)['not_a_bool']");
    assert!(leg_bad_lit[0].column(0).is_null(0));
    for q in [
        "SELECT map(true, 'yes')[k] FROM VALUES ('true') AS t(k)",
        "SELECT map(true, 'yes')[CAST('true' AS STRING)]",
    ] {
        assert_analysis_error(
            q,
            &[("spark.sql.ansi.enabled", "false")],
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        );
    }

    // P1-3: ORDER BY scalar output alias falls back to qualified order_input; complex alias wins;
    // correlated subquery local scalar still fails immediately
    let (_, ord_scalar) = run_embedded(
        "SELECT g AS s FROM VALUES (1, 2), (2, 1) AS s(f, g) ORDER BY s.f",
        &[],
    )
    .expect("ORDER BY qualified s.f past scalar output alias s");
    let col = ord_scalar[0].column(0).as_primitive::<Int32Type>();
    assert_eq!((col.value(0), col.value(1)), (2, 1));
    assert_analysis_error(
        "SELECT g AS s FROM VALUES (1, 2) AS t(f, g) ORDER BY s.f",
        &[],
        "UNRESOLVED_COLUMN",
    );
    let (_, ord_complex) = run_embedded(
        "SELECT named_struct('f', g) AS s FROM VALUES (1, 2), (2, 1) AS s(f, g) ORDER BY s.f",
        &[],
    )
    .expect("ORDER BY output struct s.f");
    let sf = ord_complex[0].column(0).as_struct().column(0).as_primitive::<Int32Type>();
    assert_eq!((sf.value(0), sf.value(1)), (1, 2));
    assert_analysis_error(
        "SELECT (SELECT s.f FROM VALUES (1) AS t(s)) AS got FROM VALUES (9) AS s(f)",
        &[],
        "INVALID_EXTRACT_BASE_FIELD_TYPE",
    );

    // P2-1: Out-of-bounds / negative constant index folds to NULL for get() and Legacy []
    for (q, ansi) in [
        ("SELECT get(array(1, CAST(raise_error('boom') AS INT)), 2)", "true"),
        ("SELECT get(array(1, CAST(raise_error('boom') AS INT)), -1)", "true"),
        ("SELECT array(1, CAST(raise_error('boom') AS INT))[2]", "false"),
        ("SELECT array(1, CAST(raise_error('boom') AS INT))[-1]", "false"),
    ] {
        let (_, b) = run_embedded(q, &[("spark.sql.ansi.enabled", ansi)])
            .unwrap_or_else(|e| panic!("{q} (ansi={ansi}) failed: {e}"));
        assert!(b[0].column(0).is_null(0), "{q} must return NULL");
    }

    // P2-2: Any NullType base in [] resolves to NULL (ExtractValue.applyOrNull)
    for q in ["SELECT raise_error('boom')[0]", "SELECT CAST(NULL AS VOID)[rand()]"] {
        let (_, b) = run_embedded(q, &[]).unwrap_or_else(|e| panic!("{q} failed: {e}"));
        let col = b[0].column(0);
        assert!(
            matches!(col.data_type(), ArrowType::Null) || col.is_null(0),
            "{q} must return NULL (got {:?})",
            col.data_type()
        );
    }

    // P2-3: struct(map(1, 2)['1'])['1'] preserves raw string key name '1'
    let (_, b_map_field) = run_embedded("SELECT struct(map(1, 2)['1'])['1']", &[])
        .expect("struct(map(1, 2)['1'])['1']");
    assert_eq!(b_map_field[0].column(0).as_primitive::<Int32Type>().value(0), 2);

    // P2-4: INVALID_EXTRACT_FIELD_TYPE carries expression SQL text `"(1 + 1)"`
    let status = compile_sql("SELECT struct(1 AS f)[1 + 1]", &[]).unwrap_err();
    let msg = status.message();
    assert!(
        msg.contains("INVALID_EXTRACT_FIELD_TYPE") && msg.contains("\"(1 + 1)\""),
        "expected SQL text \"(1 + 1)\" in INVALID_EXTRACT_FIELD_TYPE: {msg}"
    );

    // P3: Exact Java Float.toString and BigDecimal.toString formatting in DUPLICATED_MAP_KEY
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open db");
    let sess = db.session(SessionOptions::default()).expect("session");
    for (q, expected_key) in [
        ("SELECT map(1.0E-4F, 1, 1.0E-4F, 2)", "1.0E-4"),
        ("SELECT map(1.0E7F, 1, 1.0E7F, 2)", "1.0E7"),
        ("SELECT map(1.4E-45F, 1, 1.4E-45F, 2)", "1.4E-45"),
        ("SELECT map(0.000000000000000000, 1, 0.000000000000000000, 2)", "0E-18"),
        ("SELECT map(0.0000001, 1, 0.0000001, 2)", "1E-7"),
        ("SELECT map(0.000001, 1, 0.000001, 2)", "0.000001"),
    ] {
        let compiled = compile_sql(q, &[]).expect("compile map dup");
        let err = execute_plan_embedded(&sess, &compiled.envelope).unwrap_err();
        assert_eq!(err.condition, "DUPLICATED_MAP_KEY", "{q} condition");
        assert!(
            err.message.contains(&format!("Duplicate map key {expected_key} was found")),
            "{q} must format key as {expected_key}, got: {}",
            err.message
        );
    }

    // Round 4 P1-1: IN / BETWEEN (`With` + `Ref` aliases) retain nullable-index rejection
    for q in [
        "SELECT 1 WHERE array(10)[CAST(NULL AS INT)] IN (array(10)[CAST(NULL AS INT)])",
        "SELECT array(10)[CAST(NULL AS INT)] BETWEEN array(10)[CAST(NULL AS INT)] AND array(10)[CAST(NULL AS INT)]",
    ] {
        let err = run_embedded(q, &[]).unwrap_err();
        assert!(err.contains("U-element-at-null-index"), "{q} must retain rejection: {err}");
    }

    // Round 4 P1-3: ORDER BY output alias with NullType fails closed (never falls back to input)
    let err = run_embedded(
        "SELECT g, NULL AS s FROM VALUES (1, 2), (2, 1) AS s(f, g) ORDER BY s.f, g LIMIT 1",
        &[],
    )
    .unwrap_err();
    assert!(
        err.contains("[U-field-extract]"),
        "ORDER BY s.f with NULL AS s must fail closed with U-field-extract, got: {err}"
    );

    // Round 4/5 P2-1: Exact Spark `SimplifyExtractValueOps` IntegerLiteral rule for `[]` vs `get()`
    // Across BOTH ANSI and Legacy:
    // - `[]` only folds originally-`INT` constant indices (`0`, `2`, `-1`, `CAST(2S AS INT)`, `1 + 1`),
    //   NEVER `Byte` (`Y`), `Short` (`S`), or `Long` (`L`) ordinals (neither in-bounds nor OOB).
    // - `get()` casts to `INT` first, so `get(..., 2S)` -> NULL and `get(..., 0S)` -> 1 in both modes.
    for ansi in ["true", "false"] {
        let cfg = [("spark.sql.ansi.enabled", ansi)];
        for q in [
            "SELECT array(1, CAST(raise_error('boom') AS INT))[2S]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[2Y]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[2L]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[-1S]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[-1Y]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[-1L]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[0S]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[0Y]",
            "SELECT array(1, CAST(raise_error('boom') AS INT))[0L]",
        ] {
            let err = run_embedded(q, &cfg).unwrap_err();
            assert!(
                err.contains("USER_RAISED_EXCEPTION"),
                "{q} (ansi={ansi}) must not fold non-INT ordinal: {err}"
            );
        }
        let (_, b0) = run_embedded("SELECT array(1, CAST(raise_error('boom') AS INT))[0]", &cfg)
            .expect("[0] folds in both modes");
        assert_eq!(b0[0].column(0).as_primitive::<Int32Type>().value(0), 1);
        let (_, g2) =
            run_embedded("SELECT get(array(1, CAST(raise_error('boom') AS INT)), 2S)", &cfg)
                .expect("get(..., 2S) folds to NULL");
        assert!(g2[0].column(0).is_null(0));
        let (_, g0) =
            run_embedded("SELECT get(array(1, CAST(raise_error('boom') AS INT)), 0S)", &cfg)
                .expect("get(..., 0S) folds to 1");
        assert_eq!(g0[0].column(0).as_primitive::<Int32Type>().value(0), 1);
    }
    for q in [
        "SELECT array(1, CAST(raise_error('boom') AS INT))[2]",
        "SELECT array(1, CAST(raise_error('boom') AS INT))[-1]",
        "SELECT array(1, CAST(raise_error('boom') AS INT))[CAST(2S AS INT)]",
        "SELECT array(1, CAST(raise_error('boom') AS INT))[1 + 1]",
    ] {
        let err = run_embedded(q, &[("spark.sql.ansi.enabled", "true")]).unwrap_err();
        assert!(err.contains("USER_RAISED_EXCEPTION"), "ANSI OOB {q}: {err}");
        let (_, b) = run_embedded(q, &[("spark.sql.ansi.enabled", "false")])
            .unwrap_or_else(|e| panic!("Legacy INT OOB {q} must fold to NULL: {e}"));
        assert!(b[0].column(0).is_null(0), "Legacy INT OOB {q} must be NULL");
    }

    // Round 5/6 P1-1: Projection-aliased nullable-index rejection propagates via `Fact`/`Columns`
    for q in [
        "SELECT 1 FROM (SELECT array(10)[CAST(NULL AS INT)] AS x) t WHERE x IN (x)",
        "SELECT 1 FROM (SELECT array(10)[CAST(NULL AS INT)] AS x) t WHERE x BETWEEN x AND x",
        "SELECT 1 FROM (SELECT array(10)[CAST(NULL AS INT)] AS x) t WHERE x = x",
        "SELECT 1 FROM (SELECT array(10)[CAST(NULL AS INT)] AS x) t WHERE x IS NOT NULL",
        "SELECT coalesce(x, 1) FROM (SELECT array(10)[CAST(NULL AS INT)] AS x) t",
        "SELECT x * 0 FROM (SELECT array(10)[CAST(NULL AS INT)] AS x) t",
    ] {
        let err = run_embedded(q, &[]).unwrap_err();
        assert!(
            err.contains("U-element-at-null-index"),
            "projected alias query must retain rejection ({q}): {err}"
        );
    }
    let (_, b_between_ok) = run_embedded(
        "SELECT 1 FROM (SELECT array(10)[IF(id = 1, CAST(NULL AS INT), 0)] AS x FROM range(1)) t WHERE x BETWEEN x AND x",
        &[],
    )
    .expect("projected BETWEEN with valid runtime index must succeed");
    assert_eq!(b_between_ok[0].num_rows(), 1);
    assert_eq!(b_between_ok[0].column(0).as_primitive::<Int32Type>().value(0), 1);
}
