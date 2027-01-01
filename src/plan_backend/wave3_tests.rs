//! Track B Wave 3 Spark 4.3.0 compatibility verification suite covering Embedded AND
//! 2-worker `DistributedCluster` parity across all 4 pillars:
//! - Pillar 1: `try_to_binary` (all 35 `try-string-functions.sql.out` cases bit-for-bit) & `to_binary`
//! - Pillar 2: Float vector functions (`vector_norm`, `vector_normalize`,
//!   `vector_cosine_similarity`, `vector_inner_product`, `vector_l2_distance`)
//! - Pillar 3: String-to-array regex functions (`split`, `regexp_extract_all`)
//! - Pillar 4: JSON scalar functions (`json_array_length`, `json_object_keys`) &
//!   numeric `to_char` / `to_varchar` (`ToCharacter` / `ToNumberParser`)

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{Array, Decimal128Array, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

use super::{RemotePlanClient, execute_plan_embedded};
use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::sources::{self, EvidenceMap};
use crate::spark_kernels::spark_udf_registry;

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
        for worker_name in ["w3_w1", "w3_w2"] {
            let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
            wcfg.udf_registry = Arc::clone(&registry);
            let worker = WorkerNode::start_with_storage(
                "127.0.0.1:0",
                wcfg,
                goose_lakehouse::io_storage_provider(),
            )
            .expect("start WorkerNode");
            worker_addrs.push(worker.addr().to_string());
            control
                .register_worker(worker_name.into(), worker.addr(), None, 2)
                .expect("register worker");
            workers.push(worker);
        }
        let http = HttpServerGuard::start(control).await;
        let client = RemotePlanClient::new(&http.url).expect("create remote client");
        Self { http, _workers: workers, worker_addrs, client }
    }

    async fn fetch_job_record(&self, job_id: &str) -> Value {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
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
            "[{label}] expected both workers to scan rows"
        );
        exec.batches
            .into_iter()
            .map(|b| crate::spark_batch(b, &compiled.schema).expect("spark_batch"))
            .collect()
    }

    async fn stop(self) {
        self.http.stop().await;
    }
}

struct Wave3TempDir {
    path: PathBuf,
}

impl Wave3TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "goose_connect_wave3_{tag}_{}_{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&path).expect("create wave3 temp dir");
        Self { path }
    }
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Wave3TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn write_wave3_parquet(dir: &Path, filename: &str, ids: &[i64]) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowDataType::Int64, false),
        ArrowField::new("hex_s", ArrowDataType::Utf8, true),
        ArrowField::new("b64_s", ArrowDataType::Utf8, true),
        ArrowField::new("txt_s", ArrowDataType::Utf8, true),
        ArrowField::new("json_s", ArrowDataType::Utf8, true),
        ArrowField::new("num_d", ArrowDataType::Decimal128(10, 2), true),
        ArrowField::new("v1", ArrowDataType::Float32, true),
        ArrowField::new("v2", ArrowDataType::Float32, true),
        ArrowField::new("v3", ArrowDataType::Float32, true),
    ]));

    let hex_s: Vec<Option<String>> = ids
        .iter()
        .map(|&id| match id % 4 {
            0 => None,
            1 => Some("737472696E67".into()),
            2 => Some("GG_INVALID".into()),
            _ => Some("12345".into()),
        })
        .collect();
    let b64_s: Vec<Option<String>> = ids
        .iter()
        .map(|&id| match id % 3 {
            0 => None,
            1 => Some(" ab cd ".into()),
            _ => Some("a?bad".into()),
        })
        .collect();
    let txt_s: Vec<Option<String>> = ids
        .iter()
        .map(|&id| match id % 4 {
            0 => None,
            1 => Some(format!("{id}a 2b 14m")),
            2 => Some("aa1cc2ee3".into()),
            _ => Some("hello".into()),
        })
        .collect();
    let json_s: Vec<Option<String>> = ids
        .iter()
        .map(|&id| match id % 5 {
            0 => None,
            1 => Some(format!("[1,2,{id}]")),
            2 => Some("{\"b\":1,\"a\":2,\"b\":3}".into()),
            3 => Some("{\"k1\":1,\"k2\":[10,20]}".into()),
            _ => Some("[unclosed".into()),
        })
        .collect();
    let num_d: Vec<Option<i128>> = ids
        .iter()
        .map(|&id| match id % 4 {
            0 => None,
            1 => Some(7812),
            2 => Some(-1245480),
            _ => Some(id as i128 * 100 + 25),
        })
        .collect();
    let v1: Vec<Option<f32>> = ids
        .iter()
        .map(|&id| if id % 6 == 0 { None } else { Some((id % 5) as f32) })
        .collect();
    let v2: Vec<Option<f32>> = ids.iter().map(|&id| Some(((id + 1) % 5) as f32)).collect();
    let v3: Vec<Option<f32>> = ids.iter().map(|&id| Some(((id + 2) % 5) as f32)).collect();

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(hex_s)),
            Arc::new(StringArray::from(b64_s)),
            Arc::new(StringArray::from(txt_s)),
            Arc::new(StringArray::from(json_s)),
            Arc::new(Decimal128Array::from(num_d).with_precision_and_scale(10, 2).unwrap()),
            Arc::new(Float32Array::from(v1)),
            Arc::new(Float32Array::from(v2)),
            Arc::new(Float32Array::from(v3)),
        ],
    )
    .expect("build wave3 parquet batch");

    let file = File::create(dir.join(filename)).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
}

fn col_display_values(batches: &[RecordBatch], col: usize) -> Vec<Option<String>> {
    let mut out = Vec::new();
    for b in batches {
        let a = b.column(col);
        for i in 0..b.num_rows() {
            if a.is_null(i) {
                out.push(None);
            } else {
                out.push(Some(
                    arrow_cast::display::array_value_to_string(a, i).expect("format cell"),
                ));
            }
        }
    }
    out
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

fn assert_analysis_error(sql: &str, expected: &str) {
    let err = compile_sql(sql, &[]).expect_err(&format!("expected error for: {sql}"));
    assert!(
        err.message().contains(expected),
        "SQL `{sql}` expected `{expected}`, got: {}",
        err.message()
    );
}

fn assert_runtime_error_both(
    emb: Result<(CompiledPlan, Vec<RecordBatch>), String>,
    rem: Result<(CompiledPlan, Vec<RecordBatch>), String>,
    expected: &str,
    label: &str,
) {
    let e_err = emb.expect_err(&format!("embedded expected error for {label}"));
    let r_err = rem.expect_err(&format!("remote expected error for {label}"));
    assert!(e_err.contains(expected), "embedded `{label}` expected `{expected}`, got `{e_err}`");
    assert!(r_err.contains(expected), "remote `{label}` expected `{expected}`, got `{r_err}`");
}

fn single_binary(batches: &[RecordBatch]) -> Option<Vec<u8>> {
    assert_eq!(batches.len(), 1);
    let col = batches[0].column(0).as_binary::<i32>();
    if col.is_null(0) { None } else { Some(col.value(0).to_vec()) }
}

fn single_f32(batches: &[RecordBatch]) -> Option<f32> {
    assert_eq!(batches.len(), 1);
    let col = batches[0].column(0).as_primitive::<Float32Type>();
    if col.is_null(0) { None } else { Some(col.value(0)) }
}

fn single_i32(batches: &[RecordBatch]) -> Option<i32> {
    assert_eq!(batches.len(), 1);
    let col = batches[0].column(0).as_primitive::<Int32Type>();
    if col.is_null(0) { None } else { Some(col.value(0)) }
}

fn single_str(batches: &[RecordBatch]) -> Option<String> {
    assert_eq!(batches.len(), 1);
    let col = batches[0].column(0).as_string::<i32>();
    if col.is_null(0) { None } else { Some(col.value(0).to_owned()) }
}

fn single_str_list(batches: &[RecordBatch]) -> Option<Vec<String>> {
    assert_eq!(batches.len(), 1);
    let list = batches[0].column(0).as_list::<i32>();
    if list.is_null(0) {
        return None;
    }
    let vals = list.value(0);
    let s = vals.as_string::<i32>();
    Some((0..s.len()).map(|i| s.value(i).to_owned()).collect())
}

fn single_f32_list(batches: &[RecordBatch]) -> Option<Vec<f32>> {
    assert_eq!(batches.len(), 1);
    let list = batches[0].column(0).as_list::<i32>();
    if list.is_null(0) {
        return None;
    }
    let vals = list.value(0);
    let f = vals.as_primitive::<Float32Type>();
    Some((0..f.len()).map(|i| f.value(i)).collect())
}

// ---------------------------------------------------------------------------
// Pillar 1: try_to_binary (all 35 Spark 4.3.0 golden cases) + to_binary
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wave3_try_to_binary_all_35_cases_and_to_binary_embedded_and_distributed() {
    let cluster = DistributedCluster::start().await;

    let long_b64_sql = "SELECT try_to_binary(concat(\
        ' b25lIHR3byB0aHJlZSBmb3VyIGZpdmUgc2l4IHNldmVuIGVpZ2h0IG5pbmUgdGVuIGVsZXZlbiB0',\
        'd2VsdmUgdGhpcnRlZW4gZm91cnRlZW4gZml2dGVlbiBzaXh0ZWVuIHNldmVudGVlbiBlaWdodGVl'), 'base64')";
    let long_b64_expected = b"one two three four five six seven eight nine ten eleven twelve thirteen fourteen fivteen sixteen seventeen eightee".to_vec();
    let math_utf8 = "∮ E⋅da = Q,  n → ∞, ∑ f(i) = ∏ g(i), ∀x∈ℝ: ⌈x⌉ = −⌊−x⌋, α ∧ ¬β = ¬(¬α ∨ β)";

    let cases: Vec<(&str, Option<Vec<u8>>)> = vec![
        ("select try_to_binary('', 'base64')", Some(vec![])),
        ("select try_to_binary('  ', 'base64')", Some(vec![])),
        ("select try_to_binary(' ab cd ', 'base64')", Some(vec![0x69, 0xb7, 0x1d])),
        ("select try_to_binary(' ab c=', 'base64')", Some(vec![0x69, 0xb7])),
        ("select try_to_binary(' ab cdef= = ', 'base64')", None),
        (long_b64_sql, Some(long_b64_expected)),
        ("select try_to_binary('a', 'base64')", None),
        ("select try_to_binary('a?', 'base64')", None),
        ("select try_to_binary('abcde', 'base64')", None),
        ("select try_to_binary('abcd=', 'base64')", None),
        ("select try_to_binary('a===', 'base64')", None),
        ("select try_to_binary('ab==f', 'base64')", None),
        (
            "select try_to_binary('∮ E⋅da = Q,  n → ∞, ∑ f(i) = ∏ g(i), ∀x∈ℝ: ⌈x⌉ = −⌊−x⌋, α ∧ ¬β = ¬(¬α ∨ β)', 'utf-8')",
            Some(math_utf8.as_bytes().to_vec()),
        ),
        ("select try_to_binary('大千世界', 'utf8')", Some("大千世界".as_bytes().to_vec())),
        ("select try_to_binary('', 'utf-8')", Some(vec![])),
        ("select try_to_binary('  ', 'utf8')", Some(b"  ".to_vec())),
        ("select try_to_binary('737472696E67')", Some(b"string".to_vec())),
        ("select try_to_binary('737472696E67', 'hex')", Some(b"string".to_vec())),
        ("select try_to_binary('')", Some(vec![])),
        ("select try_to_binary('1', 'hex')", Some(vec![0x01])),
        ("select try_to_binary('FF')", Some(vec![0xff])),
        ("select try_to_binary('123')", Some(vec![0x01, 0x23])),
        ("select try_to_binary('12345')", Some(vec![0x01, 0x23, 0x45])),
        ("select try_to_binary('GG')", None),
        ("select try_to_binary('01 AF', 'hex')", None),
        ("select try_to_binary('abc', concat('utf', '-8'))", Some(b"abc".to_vec())),
        ("select try_to_binary(' ab cdef= = ', substr('base64whynot', 0, 6))", None),
        ("select try_to_binary(' ab cdef= = ', replace('HEX0', '0'))", None),
        ("select try_to_binary('abc', 'Hex')", Some(vec![0x0a, 0xbc])),
        ("select try_to_binary('abc', null)", None),
        ("select try_to_binary(null, 'utf-8')", None),
        ("select try_to_binary(null, null)", None),
        ("select try_to_binary(null, cast(null as string))", None),
        ("select try_to_binary('abc', 1)", None),
        ("select try_to_binary('abc', 'invalidFormat')", None),
    ];
    assert_eq!(cases.len(), 35);

    for (sql, expected) in &cases {
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        assert_eq!(single_binary(&emb), *expected, "embedded mismatch for `{sql}`");
        assert_eq!(single_binary(&rem), *expected, "remote mismatch for `{sql}`");
    }

    // Non-foldable format raises DATATYPE_MISMATCH.NON_FOLDABLE_INPUT
    assert_analysis_error(
        "SELECT try_to_binary('abc', col0) FROM VALUES ('hex') AS t(col0)",
        "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
    );
    // to_binary strict errors
    assert_analysis_error(
        "SELECT to_binary('abc', 'invalidFormat')",
        "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
    );
    assert_runtime_error_both(
        run_embedded("SELECT to_binary('GG', 'hex')", &[]),
        run_remote(&cluster, "SELECT to_binary('GG', 'hex')", &[]).await,
        "CONVERSION_INVALID_INPUT|22018",
        "to_binary invalid hex",
    );
    assert_runtime_error_both(
        run_embedded("SELECT to_binary('a?', 'base64')", &[]),
        run_remote(&cluster, "SELECT to_binary('a?', 'base64')", &[]).await,
        "CONVERSION_INVALID_INPUT|22018",
        "to_binary invalid base64",
    );

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// Pillar 2: Spark 4.3.0 vector similarity, distance, norm & normalize
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wave3_vector_norm_and_distance_embedded_and_distributed() {
    let cluster = DistributedCluster::start().await;

    let scalar_cases: &[(&str, Option<f32>)] = &[
        ("SELECT vector_norm(array(3.0F, 4.0F))", Some(5.0)),
        ("SELECT vector_norm(array(3.0F, -4.0F), 1.0F)", Some(7.0)),
        ("SELECT vector_norm(array(3.0F, -5.0F), float('inf'))", Some(5.0)),
        ("SELECT vector_norm(CAST(array() AS ARRAY<FLOAT>), 2.0F)", Some(0.0)),
        ("SELECT vector_norm(array(0.0F, 0.0F), 2.0F)", Some(0.0)),
        ("SELECT vector_norm(array(3.0F, 4.0F), CAST(NULL AS FLOAT))", None),
        ("SELECT vector_norm(array(1.0F, CAST(NULL AS FLOAT), 3.0F), 2.0F)", None),
        ("SELECT vector_norm(array(float('nan'), CAST(NULL AS FLOAT)), float('inf'))", None),
        ("SELECT vector_norm(array(3.0e19F, 4.0e19F), 2.0F)", Some(5.0e19_f32)),
        ("SELECT vector_norm(array(3.0e38F, 3.0e38F), 1.0F)", Some(f32::INFINITY)),
        ("SELECT vector_norm(array(1.0e-23F, 0.0F), 2.0F)", Some(1.0e-23_f32)),
        ("SELECT vector_cosine_similarity(array(1.0F, 2.0F, 3.0F), array(4.0F, 5.0F, 6.0F))", Some(0.97463185_f32)),
        ("SELECT vector_cosine_similarity(array(3.0e19F, 4.0e19F), array(-3.0e19F, -4.0e19F))", Some(-1.0)),
        ("SELECT vector_cosine_similarity(array(1.0e-23F, 0.0F), array(1.0e-23F, 0.0F))", Some(1.0)),
        ("SELECT vector_cosine_similarity(array(0.0F, 0.0F), array(1.0F, 2.0F))", None),
        ("SELECT vector_cosine_similarity(CAST(array() AS ARRAY<FLOAT>), CAST(array() AS ARRAY<FLOAT>))", None),
        ("SELECT vector_inner_product(array(1.0F, 2.0F, 3.0F), array(4.0F, 5.0F, 6.0F))", Some(32.0)),
        ("SELECT vector_inner_product(array(1.0e20F, 1.0e20F), array(1.0e20F, -1.0e20F))", Some(0.0)),
        ("SELECT vector_inner_product(CAST(array() AS ARRAY<FLOAT>), CAST(array() AS ARRAY<FLOAT>))", Some(0.0)),
        ("SELECT vector_l2_distance(array(1.0F, 2.0F, 3.0F), array(4.0F, 5.0F, 6.0F))", Some(5.196152_f32)),
        ("SELECT vector_l2_distance(array(3.0e19F, 4.0e19F), array(0.0F, 0.0F))", Some(5.0e19_f32)),
        ("SELECT vector_l2_distance(CAST(array() AS ARRAY<FLOAT>), CAST(array() AS ARRAY<FLOAT>))", Some(0.0)),
    ];
    for (sql, expected) in scalar_cases {
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        let ev = single_f32(&emb);
        let rv = single_f32(&rem);
        assert_eq!(ev.map(f32::to_bits), expected.map(f32::to_bits), "emb `{sql}`: got {ev:?} exp {expected:?}");
        assert_eq!(rv.map(f32::to_bits), expected.map(f32::to_bits), "rem `{sql}`: got {rv:?} exp {expected:?}");
    }

    // NaN propagation for inf norm and cosine similarity
    for sql in [
        "SELECT vector_norm(array(float('nan'), 5.0F), float('inf'))",
        "SELECT vector_norm(array(5.0F, float('nan')), float('inf'))",
        "SELECT vector_cosine_similarity(array(float('inf'), 1.0F), array(1.0F, 1.0F))",
    ] {
        let (_, emb) = run_embedded(sql, &[]).expect("emb nan");
        let (_, rem) = run_remote(&cluster, sql, &[]).await.expect("rem nan");
        assert!(single_f32(&emb).unwrap().is_nan(), "emb `{sql}`");
        assert!(single_f32(&rem).unwrap().is_nan(), "rem `{sql}`");
    }

    // vector_normalize
    let norm_cases: &[(&str, Option<Vec<f32>>)] = &[
        ("SELECT vector_normalize(array(3.0F, 4.0F))", Some(vec![0.6, 0.8])),
        ("SELECT vector_normalize(array(3.0F, 4.0F), 1.0F)", Some(vec![3.0 / 7.0, 4.0 / 7.0])),
        ("SELECT vector_normalize(array(3.0F, 4.0F), float('inf'))", Some(vec![0.75, 1.0])),
        ("SELECT vector_normalize(array(3.0e38F, 3.0e38F), 1.0F)", Some(vec![0.5, 0.5])),
        ("SELECT vector_normalize(CAST(array() AS ARRAY<FLOAT>), 2.0F)", Some(vec![])),
        ("SELECT vector_normalize(array(0.0F, 0.0F), 2.0F)", None),
        ("SELECT vector_normalize(array(1.0F, CAST(NULL AS FLOAT)), 2.0F)", None),
    ];
    for (sql, expected) in norm_cases {
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        assert_eq!(single_f32_list(&emb), *expected, "emb `{sql}`");
        assert_eq!(single_f32_list(&rem), *expected, "rem `{sql}`");
    }

    // Exact Spark error classes
    assert_analysis_error("SELECT vector_norm(NULL, 2.0F)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT vector_norm(array(3, 4), 2.0F)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT vector_norm(array(3.0F, 4.0F), 2.0D)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT vector_cosine_similarity(array(), array())", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");

    assert_runtime_error_both(
        run_embedded("SELECT vector_norm(array(3.0F, 4.0F), 3.0F)", &[]),
        run_remote(&cluster, "SELECT vector_norm(array(3.0F, 4.0F), 3.0F)", &[]).await,
        "INVALID_VECTOR_NORM_DEGREE|22023",
        "vector_norm degree 3",
    );
    assert_runtime_error_both(
        run_embedded("SELECT vector_cosine_similarity(array(1.0F, 2.0F, 3.0F), array(1.0F, 2.0F))", &[]),
        run_remote(&cluster, "SELECT vector_cosine_similarity(array(1.0F, 2.0F, 3.0F), array(1.0F, 2.0F))", &[]).await,
        "VECTOR_DIMENSION_MISMATCH|22000",
        "vector_cosine_similarity dim mismatch",
    );
    // Signed-zero fail-closed honesty in vector_normalize (-1.0 / inf == -0.0)
    assert_runtime_error_both(
        run_embedded("SELECT vector_normalize(array(float('inf'), -1.0F), 2.0F)", &[]),
        run_remote(&cluster, "SELECT vector_normalize(array(float('inf'), -1.0F), 2.0F)", &[]).await,
        "U-signed-zero",
        "vector_normalize signed zero",
    );

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// Pillar 3: split & regexp_extract_all
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wave3_split_and_regexp_extract_all_embedded_and_distributed() {
    let cluster = DistributedCluster::start().await;

    let cases: &[(&str, Option<Vec<&str>>)] = &[
        ("SELECT split('aa1cc2ee3', '[1-9]+')", Some(vec!["aa", "cc", "ee", ""])),
        ("SELECT split('aa1cc2ee3', '[1-9]+', 2)", Some(vec!["aa", "cc2ee3"])),
        ("SELECT split('hello', '')", Some(vec!["h", "e", "l", "l", "o"])),
        ("SELECT split('hello', '', 0)", Some(vec!["h", "e", "l", "l", "o"])),
        ("SELECT split('hello', '', 1)", Some(vec!["hello"])),
        ("SELECT split('hello', '', 3)", Some(vec!["h", "e", "llo"])),
        ("SELECT split('hello', '', 100)", Some(vec!["h", "e", "l", "l", "o"])),
        ("SELECT split('', '')", Some(vec![""])),
        ("SELECT split('abc', null)", None),
        ("SELECT split(null, 'b')", None),
        ("SELECT regexp_extract_all('1a 2b 14m', '\\\\d+', 0)", Some(vec!["1", "2", "14"])),
        ("SELECT regexp_extract_all('1a 2b 14m', '(\\\\d+)?', 1)", Some(vec!["1", "", "", "2", "", "", "14", "", ""])),
        ("SELECT regexp_extract_all('a 2b 14m', '(\\\\d+)?', 1)", Some(vec!["", "", "2", "", "", "14", "", ""])),
        ("SELECT regexp_extract_all('1a 2b 14m', '(\\\\d+)([a-z]+)')", Some(vec!["1", "2", "14"])),
        ("SELECT regexp_extract_all('1a 2b 14m', '(\\\\d+)([a-z]+)', 2)", Some(vec!["a", "b", "m"])),
        ("SELECT regexp_extract_all('a 2b 14m', '(\\\\d+)?([a-z]+)', 1)", Some(vec!["", "2", "14"])),
    ];
    for (sql, expected) in cases {
        let exp_owned = expected.as_ref().map(|v| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>());
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        assert_eq!(single_str_list(&emb), exp_owned, "emb `{sql}`");
        assert_eq!(single_str_list(&rem), exp_owned, "rem `{sql}`");
    }

    assert_runtime_error_both(
        run_embedded("SELECT regexp_extract_all('1a 2b 14m', '\\\\d+')", &[]),
        run_remote(&cluster, "SELECT regexp_extract_all('1a 2b 14m', '\\\\d+')", &[]).await,
        "INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX|22023",
        "regexp_extract_all bad group index",
    );
    assert_runtime_error_both(
        run_embedded("SELECT regexp_extract_all('abc', col0, 1) FROM VALUES('], [') AS t(col0)", &[]),
        run_remote(&cluster, "SELECT regexp_extract_all('abc', col0, 1) FROM VALUES('], [') AS t(col0)", &[]).await,
        "INVALID_PARAMETER_VALUE.PATTERN|22023",
        "regexp_extract_all invalid pattern",
    );
    // Fail-closed U-regexp on unsupported lookahead
    assert_analysis_error("SELECT split('abc', '(?=b)')", "U-regexp");
    assert_analysis_error("SELECT regexp_extract_all('abc', '(?=b)', 0)", "U-regexp");

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// Pillar 4: json_array_length, json_object_keys, and numeric to_char/to_varchar
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wave3_json_and_to_varchar_embedded_and_distributed() {
    let cluster = DistributedCluster::start().await;

    let arr_len_cases: &[(&str, Option<i32>)] = &[
        ("SELECT json_array_length(null)", None),
        ("SELECT json_array_length('')", None),
        ("SELECT json_array_length('[]')", Some(0)),
        ("SELECT json_array_length('[1,2,3]')", Some(3)),
        ("SELECT json_array_length('[1,2,3,[33,44],{\"key\":[2,3,4]}]')", Some(5)),
        ("SELECT json_array_length('{\"key\":\"not an array\"}')", None),
        ("SELECT json_array_length('[1,2,3')", None),
        ("SELECT json_array_length('[1,2] trailing')", Some(2)),
        ("SELECT json_array_length(\"['a','b']\")", Some(2)),
    ];
    for (sql, expected) in arr_len_cases {
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        assert_eq!(single_i32(&emb), *expected, "emb `{sql}`");
        assert_eq!(single_i32(&rem), *expected, "rem `{sql}`");
    }

    let obj_keys_cases: &[(&str, Option<Vec<&str>>)] = &[
        ("SELECT json_object_keys(null)", None),
        ("SELECT json_object_keys('')", None),
        ("SELECT json_object_keys('{}')", Some(vec![])),
        ("SELECT json_object_keys('{\"b\":1,\"a\":2,\"b\":3}')", Some(vec!["b", "a", "b"])),
        ("SELECT json_object_keys('{\"f1\":\"abc\",\"f2\":{\"f3\":\"a\",\"f4\":\"b\"}}')", Some(vec!["f1", "f2"])),
        ("SELECT json_object_keys(\"{'k1':1,'k2':2}\")", Some(vec!["k1", "k2"])),
        ("SELECT json_object_keys('{\"a\":1} trailing')", Some(vec!["a"])),
        ("SELECT json_object_keys('{\"a\":1,}')", None),
        ("SELECT json_object_keys('{[1,2]}')", None),
        ("SELECT json_object_keys('[1, 2, 3]')", None),
    ];
    for (sql, expected) in obj_keys_cases {
        let exp_owned = expected.as_ref().map(|v| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>());
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        assert_eq!(single_str_list(&emb), exp_owned, "emb `{sql}`");
        assert_eq!(single_str_list(&rem), exp_owned, "rem `{sql}`");
    }

    let to_char_cases: &[(&str, Option<&str>)] = &[
        ("SELECT to_varchar(78.12, '$99.99')", Some("$78.12")),
        ("SELECT to_varchar(111.11, '99.9')", Some("##.#")),
        ("SELECT to_varchar(12454.8, '99,999.9S')", Some("12,454.8+")),
        ("SELECT to_char(-12454.8, '99,999.9S')", Some("12,454.8-")),
        ("SELECT to_char(-78.12, '99.99PR')", Some("<78.12>")),
        ("SELECT to_char(42, '0000')", Some("0042")),
        ("SELECT to_char(CAST(NULL AS DECIMAL(5,2)), '$99.99')", None),
        ("SELECT to_char(78.12, CAST(NULL AS STRING))", None),
    ];
    for (sql, expected) in to_char_cases {
        let exp_owned = expected.map(str::to_owned);
        let (_, emb) = run_embedded(sql, &[]).unwrap_or_else(|e| panic!("emb `{sql}`: {e}"));
        let (_, rem) = run_remote(&cluster, sql, &[]).await.unwrap_or_else(|e| panic!("rem `{sql}`: {e}"));
        assert_eq!(single_str(&emb), exp_owned, "emb `{sql}`");
        assert_eq!(single_str(&rem), exp_owned, "rem `{sql}`");
    }

    assert_analysis_error("SELECT json_array_length()", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT json_array_length(2)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT json_object_keys()", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    assert_analysis_error("SELECT json_object_keys(200)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    assert_analysis_error("SELECT to_char(12.3, '')", "INVALID_FORMAT.EMPTY");
    assert_analysis_error("SELECT to_char(12.3, '$')", "INVALID_FORMAT.WRONG_NUM_DIGIT");
    assert_analysis_error("SELECT to_char(12.3, col0) FROM VALUES ('$99.9') AS t(col0)", "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT");

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// Review-fix regression suite (P1/P2/P3 edge cases)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wave3_review_fixes_vector_chunking_try_eval_regex_json_to_char() {
    let cluster = DistributedCluster::start().await;

    // P1-1: Exact 8-element chunked accumulation (lengths 7, 8, 9, 15, 16, 17 + cancellation).
    // 16-element cancellation counterexample: chunk0 sums to +1e20, chunk1 sums to (-1e20 + 1) == -1e20,
    // so chunk0 + chunk1 == 0.0F (matching Spark 4.3.0 VectorFunctionImplUtils.java, NOT 1.0F!).
    let cancel_sql = "SELECT vector_inner_product(\
        array(1e20F, 0F, 0F, 0F, 0F, 0F, 0F, 0F, -1e20F, 1F, 0F, 0F, 0F, 0F, 0F, 0F),\
        array(1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F, 1F))";
    let (_, emb) = run_embedded(cancel_sql, &[]).expect("emb cancel");
    let (_, rem) = run_remote(&cluster, cancel_sql, &[]).await.expect("rem cancel");
    assert_eq!(single_f32(&emb).unwrap().to_bits(), 0.0_f32.to_bits());
    assert_eq!(single_f32(&rem).unwrap().to_bits(), 0.0_f32.to_bits());

    // Exact to_bits() check across lengths 7, 8, 9, 15, 16, 17 for all 5 vector functions.
    for len in [7usize, 8, 9, 15, 16, 17] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 0.125 + 0.1).collect();
        let b: Vec<f32> = (0..len).map(|i| ((len - i) as f32) * 0.25 - 0.3).collect();
        let fmt_arr = |v: &[f32]| -> String {
            let elems: Vec<String> = v.iter().map(|x| format!("{x:.9}F")).collect();
            format!("array({})", elems.join(", "))
        };
        let a_sql = fmt_arr(&a);
        let b_sql = fmt_arr(&b);
        let chunk8 = |t: [f64; 8]| -> f64 {
            ((((((t[0] + t[1]) + t[2]) + t[3]) + t[4]) + t[5]) + t[6]) + t[7]
        };

        // Reference L1 norm
        let mut l1 = 0.0_f64;
        let mut ch = a.chunks_exact(8);
        for c in &mut ch {
            l1 += chunk8([
                f64::from(c[0]).abs(), f64::from(c[1]).abs(), f64::from(c[2]).abs(), f64::from(c[3]).abs(),
                f64::from(c[4]).abs(), f64::from(c[5]).abs(), f64::from(c[6]).abs(), f64::from(c[7]).abs(),
            ]);
        }
        for &x in ch.remainder() { l1 += f64::from(x).abs(); }

        // Reference L2 norm
        let mut l2_sq = 0.0_f64;
        let mut ch = a.chunks_exact(8);
        for c in &mut ch {
            l2_sq += chunk8([
                f64::from(c[0]) * f64::from(c[0]), f64::from(c[1]) * f64::from(c[1]),
                f64::from(c[2]) * f64::from(c[2]), f64::from(c[3]) * f64::from(c[3]),
                f64::from(c[4]) * f64::from(c[4]), f64::from(c[5]) * f64::from(c[5]),
                f64::from(c[6]) * f64::from(c[6]), f64::from(c[7]) * f64::from(c[7]),
            ]);
        }
        for &x in ch.remainder() { l2_sq += f64::from(x) * f64::from(x); }
        let l2 = l2_sq.sqrt();

        // Reference dot, n1, n2, l2_dist
        let mut dot = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        let mut dsq = 0.0_f64;
        let mut ca = a.chunks_exact(8);
        let mut cb = b.chunks_exact(8);
        for (la, rb) in (&mut ca).zip(&mut cb) {
            let mut td = [0.0; 8];
            let mut t1 = [0.0; 8];
            let mut t2 = [0.0; 8];
            let mut tdiff = [0.0; 8];
            for k in 0..8 {
                let da = f64::from(la[k]);
                let db = f64::from(rb[k]);
                td[k] = da * db;
                t1[k] = da * da;
                t2[k] = db * db;
                let df = da - db;
                tdiff[k] = df * df;
            }
            dot += chunk8(td);
            n1 += chunk8(t1);
            n2 += chunk8(t2);
            dsq += chunk8(tdiff);
        }
        for (&xa, &xb) in ca.remainder().iter().zip(cb.remainder()) {
            let da = f64::from(xa);
            let db = f64::from(xb);
            dot += da * db;
            n1 += da * da;
            n2 += db * db;
            let df = da - db;
            dsq += df * df;
        }
        let exp_cos = (dot / (n1 * n2).sqrt()) as f32;
        let exp_dot = dot as f32;
        let exp_dist = dsq.sqrt() as f32;
        let exp_normed: Vec<f32> = a.iter().map(|&x| (f64::from(x) / l2) as f32).collect();

        let checks: Vec<(String, f32)> = vec![
            (format!("SELECT vector_norm({a_sql}, 1.0F)"), l1 as f32),
            (format!("SELECT vector_norm({a_sql}, 2.0F)"), l2 as f32),
            (format!("SELECT vector_cosine_similarity({a_sql}, {b_sql})"), exp_cos),
            (format!("SELECT vector_inner_product({a_sql}, {b_sql})"), exp_dot),
            (format!("SELECT vector_l2_distance({a_sql}, {b_sql})"), exp_dist),
        ];
        for (sql, exp) in checks {
            let (_, e) = run_embedded(&sql, &[]).expect("emb vec");
            let (_, r) = run_remote(&cluster, &sql, &[]).await.expect("rem vec");
            assert_eq!(single_f32(&e).unwrap().to_bits(), exp.to_bits(), "len={len} emb `{sql}`");
            assert_eq!(single_f32(&r).unwrap().to_bits(), exp.to_bits(), "len={len} rem `{sql}`");
        }
        let norm_sql = format!("SELECT vector_normalize({a_sql}, 2.0F)");
        let (_, e) = run_embedded(&norm_sql, &[]).expect("emb norm");
        let (_, r) = run_remote(&cluster, &norm_sql, &[]).await.expect("rem norm");
        let eb: Vec<u32> = single_f32_list(&e).unwrap().into_iter().map(f32::to_bits).collect();
        let rb: Vec<u32> = single_f32_list(&r).unwrap().into_iter().map(f32::to_bits).collect();
        let xb: Vec<u32> = exp_normed.into_iter().map(f32::to_bits).collect();
        assert_eq!(eb, xb, "len={len} emb normalize");
        assert_eq!(rb, xb, "len={len} rem normalize");
    }

    // P1-2: Fallible T::Null expressions (raise_error('x')) must NEVER be dropped as literal NULL.
    for sql in [
        "SELECT split(raise_error('x'), 'a')",
        "SELECT regexp_extract_all('a', raise_error('x'))",
        "SELECT to_binary(raise_error('x'), 'utf8')",
        "SELECT to_char(raise_error('x'), '99')",
    ] {
        assert_runtime_error_both(
            run_embedded(sql, &[]),
            run_remote(&cluster, sql, &[]).await,
            "USER_RAISED_EXCEPTION|P0001",
            sql,
        );
    }

    // Round-2 P1-1: Spark 4.3.0 folds NullType inputs in json_array_length/json_object_keys
    // (including `raise_error('x')`) to NULL.
    let (_, e_jarr) = run_embedded("SELECT json_array_length(raise_error('x'))", &[]).expect("emb json_arr raise");
    let (_, r_jarr) = run_remote(&cluster, "SELECT json_array_length(raise_error('x'))", &[]).await.expect("rem json_arr raise");
    assert_eq!(single_i32(&e_jarr), None);
    assert_eq!(single_i32(&r_jarr), None);
    let (_, e_jobj) = run_embedded("SELECT json_object_keys(raise_error('x'))", &[]).expect("emb json_obj raise");
    let (_, r_jobj) = run_remote(&cluster, "SELECT json_object_keys(raise_error('x'))", &[]).await.expect("rem json_obj raise");
    assert_eq!(single_str_list(&e_jobj), None);
    assert_eq!(single_str_list(&r_jobj), None);

    // Round-2 P1-2: Never let is_null_lit bypass type checking on typed NULLs (`CAST(NULL AS INT/DATE)`).
    for ansi in ["true", "false"] {
        for bad_typed_null in [
            "SELECT json_array_length(CAST(NULL AS INT))",
            "SELECT json_object_keys(CAST(NULL AS INT))",
            "SELECT split('a', ',', CAST(NULL AS DATE))",
            "SELECT regexp_extract_all('a', 'a', CAST(NULL AS DATE))",
            "SELECT to_binary(CAST(NULL AS ARRAY<INT>), 'hex')",
            "SELECT to_char(42, CAST(NULL AS ARRAY<INT>))",
        ] {
            let err = compile_sql(bad_typed_null, &[("spark.sql.ansi.enabled", ansi)])
                .expect_err(&format!("expected type error for `{bad_typed_null}` (ansi={ansi})"));
            assert!(
                err.message().contains("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
                "SQL `{bad_typed_null}` (ansi={ansi}) got: {}",
                err.message()
            );
        }
    }

    // P1-3: try_to_binary fails closed with U-try-eval on fallible input expression.
    assert_analysis_error(
        "SELECT try_to_binary(CAST(raise_error('x') AS STRING), 'utf8')",
        "U-try-eval",
    );
    assert_analysis_error(
        "SELECT try_to_binary(CAST(CAST(v AS INT) AS STRING), 'utf8') FROM VALUES ('x') AS t(v)",
        "U-try-eval",
    );

    // P1-4 + Round-2 P1-3 + P2-2 + Round-3 P2: Exact Spark 4.3.0 ToBinary validation order & fallible foldable format.
    assert_analysis_error(
        "SELECT to_binary('ff', CAST(NULL AS ARRAY<INT>))",
        "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
    );
    assert_analysis_error(
        "SELECT try_to_binary('ff', CAST(NULL AS ARRAY<INT>))",
        "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
    );
    assert_analysis_error(
        "SELECT to_binary(array(1), concat('b', 'ad'))",
        "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
    );
    assert_analysis_error(
        "SELECT to_binary(array(1), concat('he', 'x'))",
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
    );
    assert_analysis_error(
        "SELECT to_binary(array(1), substr('hex123', 1, 3))",
        "U-constant-fold",
    );
    let (_, e_concat_utf8) = run_embedded("SELECT to_binary('a', concat('utf', '8'))", &[]).expect("emb concat utf8");
    let (_, r_concat_utf8) = run_remote(&cluster, "SELECT to_binary('a', concat('utf', '8'))", &[]).await.expect("rem concat utf8");
    assert_eq!(single_binary(&e_concat_utf8), Some(vec![0x61]));
    assert_eq!(single_binary(&r_concat_utf8), Some(vec![0x61]));
    assert_analysis_error(
        "SELECT to_binary(array(1), 'bad')",
        "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
    );
    assert_analysis_error(
        "SELECT try_to_binary(array(1), 'bad')",
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
    );
    assert_analysis_error(
        "SELECT to_binary(array(1), NULL)",
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
    );
    // ANSI=true: fallible foldable format fails closed at bind time even inside dead branch `IF(false, ...)`.
    assert_analysis_error(
        "SELECT try_to_binary(NULL, CAST(CAST('x' AS INT) AS STRING))",
        "U-constant-fold",
    );
    assert_analysis_error(
        "SELECT IF(false, try_to_binary(NULL, CAST(CAST('x' AS INT) AS STRING)), NULL)",
        "U-constant-fold",
    );
    assert_analysis_error(
        "SELECT to_binary('ff', concat(CAST(NULL AS STRING), CAST(CAST('x' AS INT) AS STRING)))",
        "U-constant-fold",
    );
    assert_analysis_error(
        "SELECT try_to_binary('ff', concat(CAST(NULL AS STRING), CAST(CAST('x' AS INT) AS STRING)))",
        "U-constant-fold",
    );
    // ANSI=false: CAST('x' AS INT) is infallible -> evaluates cleanly to NULL (including inside IF(false, ...)).
    let (_, emb_leg) = run_embedded(
        "SELECT try_to_binary(NULL, CAST(CAST('x' AS INT) AS STRING))",
        &[("spark.sql.ansi.enabled", "false")],
    )
    .expect("legacy null");
    assert_eq!(single_binary(&emb_leg), None);
    let (_, emb_leg_if) = run_embedded(
        "SELECT IF(false, try_to_binary(NULL, CAST(CAST('x' AS INT) AS STRING)), NULL)",
        &[("spark.sql.ansi.enabled", "false")],
    )
    .expect("legacy if false");
    assert_eq!(single_binary(&emb_leg_if), None);

    // Round-2 P2-2: Spark toSQLValue single-quote and backslash escaping in CONVERSION_INVALID_INPUT / INVALID_ARG_VALUE.
    assert_eq!(
        crate::spark_kernels::spark_sql_string_param(r"a'b\c"),
        r"'a\'b\\c'"
    );
    let bad_fmt_err = compile_sql(r"SELECT to_binary('abc', 'a\'b\\c')", &[]).expect_err("bad fmt quote");
    assert!(
        bad_fmt_err.message().contains(r"'a\'b\\c'"),
        "expected Spark toSQLValue escaping, got: {}",
        bad_fmt_err.message()
    );

    // P1-5 + Round-2 P1-4: Nested/POSIX character classes -> U-regexp; lone \E -> invalid pattern;
    // split invalid regex; negated caret class `[^^]` matches Spark 4.3.0.
    assert_analysis_error("SELECT regexp_extract_all('1d2', '[[:digit:]]', 0)", "U-regexp");
    assert_analysis_error("SELECT split('1d2', '[[:digit:]]')", "U-regexp");
    assert_runtime_error_both(
        run_embedded("SELECT regexp_extract_all('1d2', p, 0) FROM VALUES ('[[:digit:]]') AS t(p)", &[]),
        run_remote(&cluster, "SELECT regexp_extract_all('1d2', p, 0) FROM VALUES ('[[:digit:]]') AS t(p)", &[]).await,
        "U-regexp",
        "dynamic POSIX class",
    );
    assert_runtime_error_both(
        run_embedded("SELECT regexp_extract_all('a', '\\\\E', 0)", &[]),
        run_remote(&cluster, "SELECT regexp_extract_all('a', '\\\\E', 0)", &[]).await,
        "INVALID_PARAMETER_VALUE.PATTERN|22023",
        "lone \\E in regexp_extract_all",
    );
    let (_, e_caret_ex) = run_embedded("SELECT regexp_extract_all('a^b', '[^^]', 0)", &[]).expect("emb [^^] extract_all");
    let (_, r_caret_ex) = run_remote(&cluster, "SELECT regexp_extract_all('a^b', '[^^]', 0)", &[]).await.expect("rem [^^] extract_all");
    assert_eq!(single_str_list(&e_caret_ex), Some(vec!["a".into(), "b".into()]));
    assert_eq!(single_str_list(&r_caret_ex), Some(vec!["a".into(), "b".into()]));
    let (_, e_caret_sp) = run_embedded("SELECT split('a^b', '[^^]')", &[]).expect("emb [^^] split");
    let (_, r_caret_sp) = run_remote(&cluster, "SELECT split('a^b', '[^^]')", &[]).await.expect("rem [^^] split");
    assert_eq!(single_str_list(&e_caret_sp), Some(vec!["".into(), "^".into(), "".into()]));
    assert_eq!(single_str_list(&r_caret_sp), Some(vec!["".into(), "^".into(), "".into()]));
    // Spark `split('abc', '[')` throws Java PatternSyntaxException (plain IllegalArgumentException).
    let split_bad_e = run_embedded("SELECT split('abc', '[')", &[]).expect_err("split bad regex emb");
    let split_bad_r = run_remote(&cluster, "SELECT split('abc', '[')", &[]).await.expect_err("split bad regex rem");
    assert_eq!(split_bad_e, "|", "expected plain IllegalArgumentException (empty error_class/sqlstate)");
    assert_eq!(split_bad_r, "|", "expected plain IllegalArgumentException remotely");

    // P2-1: JSON lone surrogates ('?' vs genuine U+FFFD) & Jackson 2.21 StreamReadConstraints.
    let surr_sql = r#"SELECT json_object_keys('{"\uD800":1,"\uDFFF":2,"\uD83D\uDE00":3,"\uFFFD":4}')"#;
    let (_, e_surr) = run_embedded(surr_sql, &[]).expect("emb surr");
    let (_, r_surr) = run_remote(&cluster, surr_sql, &[]).await.expect("rem surr");
    let exp_surr = Some(vec!["?".into(), "?".into(), "😀".into(), "\u{FFFD}".into()]);
    assert_eq!(single_str_list(&e_surr), exp_surr);
    assert_eq!(single_str_list(&r_surr), exp_surr);

    // Depth 1000 passes; depth 1001 -> NULL.
    let d1000 = format!("SELECT json_array_length('{}{}')", "[".repeat(1000), "]".repeat(1000));
    let d1001 = format!("SELECT json_array_length('{}{}')", "[".repeat(1001), "]".repeat(1001));
    assert_eq!(single_i32(&run_embedded(&d1000, &[]).expect("d1000").1), Some(1));
    assert_eq!(single_i32(&run_embedded(&d1001, &[]).expect("d1001").1), None);

    // Round-2 P2-1: Number length counts ASCII digits only (`-`, `.`, `e`, `+` excluded).
    let n1000 = format!("SELECT json_array_length('[{}]')", "1".repeat(1000));
    let n1001 = format!("SELECT json_array_length('[{}]')", "1".repeat(1001));
    let neg1000 = format!("SELECT json_array_length('[-{}]')", "9".repeat(1000));
    let neg1001 = format!("SELECT json_array_length('[-{}]')", "9".repeat(1001));
    let exp1000 = format!("SELECT json_array_length('[1.{}e+1]')", "9".repeat(998));
    assert_eq!(single_i32(&run_embedded(&n1000, &[]).expect("n1000").1), Some(1));
    assert_eq!(single_i32(&run_embedded(&n1001, &[]).expect("n1001").1), None);
    assert_eq!(single_i32(&run_embedded(&neg1000, &[]).expect("neg1000").1), Some(1));
    assert_eq!(single_i32(&run_embedded(&neg1001, &[]).expect("neg1001").1), None);
    assert_eq!(single_i32(&run_embedded(&exp1000, &[]).expect("exp1000").1), Some(1));

    // Key name length 50000 passes; 50001 -> NULL.
    let k50000 = format!("SELECT json_object_keys('{{\"a{}\":1}}')", "x".repeat(49_999));
    let k50001 = format!("SELECT json_object_keys('{{\"a{}\":1}}')", "x".repeat(50_000));
    assert_eq!(single_str_list(&run_embedded(&k50000, &[]).expect("k50000").1).map(|v| v.len()), Some(1));
    assert_eq!(single_str_list(&run_embedded(&k50001, &[]).expect("k50001").1), None);

    // P2-2: Strict Spark implicit-cast rules for split & regexp_extract_all (both ANSI=true and ANSI=false).
    for ansi in ["true", "false"] {
        for bad_sql in [
            "SELECT split('a,b', ',', DATE '2000-01-01')",
            "SELECT split('a,b', ',', true)",
            "SELECT split(array(1), ',')",
            "SELECT regexp_extract_all('a', 'a', DATE '2000-01-01')",
            "SELECT regexp_extract_all(array(1), 'a', 0)",
        ] {
            let err = compile_sql(bad_sql, &[("spark.sql.ansi.enabled", ansi)])
                .expect_err(&format!("expected type error for `{bad_sql}` (ansi={ansi})"));
            assert!(
                err.message().contains("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
                "SQL `{bad_sql}` (ansi={ansi}) got: {}",
                err.message()
            );
        }
    }

    // P2-4 & P2-6 & P3-1 & P3-2:
    // - Long (>5000 byte) invalid to_binary input still surfaces CONVERSION_INVALID_INPUT (not dropped).
    let long_bad_hex = format!("SELECT to_binary('{}', 'hex')", "Z".repeat(5000));
    assert_runtime_error_both(
        run_embedded(&long_bad_hex, &[]),
        run_remote(&cluster, &long_bad_hex, &[]).await,
        "CONVERSION_INVALID_INPUT|22018",
        "long invalid hex input",
    );
    // - Strict to_binary nullability: base64 non-nullable input -> nullable = false; try_to_binary -> true.
    let (plan_b64, _) = run_embedded("SELECT to_binary('YQ==', 'base64')", &[]).expect("b64");
    assert!(!plan_b64.schema.field(0).is_nullable(), "to_binary('YQ==', 'base64') must be non-nullable");
    let (plan_try_b64, _) = run_embedded("SELECT try_to_binary('YQ==', 'base64')", &[]).expect("try b64");
    assert!(plan_try_b64.schema.field(0).is_nullable(), "try_to_binary must be nullable");
    // - Unicode Locale.ROOT uppercasing in to_char (`ſ` -> `S`).
    let (_, e_u) = run_embedded("SELECT to_char(42, 'ſ99')", &[]).expect("emb long-s");
    let (_, r_u) = run_remote(&cluster, "SELECT to_char(42, 'ſ99')", &[]).await.expect("rem long-s");
    assert_eq!(single_str(&e_u), Some("+42".into()));
    assert_eq!(single_str(&r_u), Some("+42".into()));
    // - Oversized ToCharNumPayload (>4096 bytes) fails closed cleanly.
    let huge_fmt = format!("SELECT to_char(42, '{}')", "9".repeat(4100));
    assert_analysis_error(&huge_fmt, "U-format");

    cluster.stop().await;
}

// ---------------------------------------------------------------------------
// P2-7: Real 2-worker DistributedCluster multi-partition Parquet scan tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wave3_two_worker_distributed_parquet_scan_all_pillars_parity() {
    let dir = Wave3TempDir::new("dist_all");
    let p1: Vec<i64> = (1..=24).collect();
    let p2: Vec<i64> = (25..=48).collect();
    write_wave3_parquet(dir.path(), "part-000.parquet", &p1);
    write_wave3_parquet(dir.path(), "part-001.parquet", &p2);
    let path = dir.path().to_string_lossy();

    let cluster = DistributedCluster::start().await;

    let query = format!(
        "SELECT id, \
                try_to_binary(hex_s, 'hex') AS bin_hex, \
                try_to_binary(b64_s, 'base64') AS bin_b64, \
                to_binary(CASE WHEN hex_s = 'GG_INVALID' THEN 'FF' ELSE hex_s END, 'hex') AS strict_hex, \
                vector_norm(array(v1, v2, v3), 2.0F) AS vnorm, \
                vector_normalize(array(v1, v2, v3), 1.0F) AS vnormed, \
                vector_cosine_similarity(array(v1, v2, v3), array(v3, v2, v1)) AS vcos, \
                vector_inner_product(array(v1, v2, v3), array(v3, v2, v1)) AS vdot, \
                vector_l2_distance(array(v1, v2, v3), array(v3, v2, v1)) AS vdist, \
                split(txt_s, '[1-9]+', 2) AS sp, \
                regexp_extract_all(txt_s, '(\\\\d+)([a-z]+)', 2) AS re_all, \
                json_array_length(json_s) AS jlen, \
                json_object_keys(json_s) AS jkeys, \
                to_char(num_d, '$99,999.99') AS fmt_char, \
                to_varchar(num_d, '99,999.99PR') AS fmt_varchar \
         FROM parquet.`{path}` \
         ORDER BY id"
    );

    for ansi in ["true", "false"] {
        let label = format!("wave3_2worker_ansi_{ansi}");
        let (compiled, emb_batches) =
            run_embedded(&query, &[("spark.sql.ansi.enabled", ansi)]).expect("embedded 2-worker query");
        let dist_batches = cluster.execute_and_assert_two_workers(&compiled, &label).await;

        assert_eq!(emb_batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 48);
        assert_eq!(dist_batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 48);
        assert_eq!(emb_batches[0].schema(), dist_batches[0].schema(), "[{label}] schema mismatch");

        // Round-2 P2-3: Verify exact recursive field names, Arrow/Spark data types, outer nullability,
        // and inner List `containsNull` flags against live PySpark 4.3.0 `frame.schema`.
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("id", ArrowDataType::Int64, true),
            ArrowField::new("bin_hex", ArrowDataType::Binary, true),
            ArrowField::new("bin_b64", ArrowDataType::Binary, true),
            ArrowField::new("strict_hex", ArrowDataType::Binary, true),
            ArrowField::new("vnorm", ArrowDataType::Float32, true),
            ArrowField::new(
                "vnormed",
                ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Float32, true))),
                true,
            ),
            ArrowField::new("vcos", ArrowDataType::Float32, true),
            ArrowField::new("vdot", ArrowDataType::Float32, true),
            ArrowField::new("vdist", ArrowDataType::Float32, true),
            ArrowField::new(
                "sp",
                ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Utf8, false))),
                true,
            ),
            ArrowField::new(
                "re_all",
                ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Utf8, true))),
                true,
            ),
            ArrowField::new("jlen", ArrowDataType::Int32, true),
            ArrowField::new(
                "jkeys",
                ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Utf8, true))),
                true,
            ),
            ArrowField::new("fmt_char", ArrowDataType::Utf8, true),
            ArrowField::new("fmt_varchar", ArrowDataType::Utf8, true),
        ]);
        assert_eq!(
            emb_batches[0].schema().as_ref(),
            &expected_schema,
            "[{label}] embedded schema diverges from live PySpark 4.3.0 schema"
        );
        assert_eq!(
            dist_batches[0].schema().as_ref(),
            &expected_schema,
            "[{label}] distributed schema diverges from live PySpark 4.3.0 schema"
        );

        for c in 0..emb_batches[0].num_columns() {
            assert_eq!(
                col_display_values(&emb_batches, c),
                col_display_values(&dist_batches, c),
                "[{label}] column {c} ({}) mismatch",
                compiled.schema.field(c).name()
            );
        }
    }

    // Also verify non-nullable literal schemas against live PySpark 4.3.0 `frame.schema`.
    let lit_schema_sql = "SELECT \
        to_binary('YQ==', 'base64') AS b64_lit, \
        to_binary('FF', 'hex') AS hex_lit, \
        try_to_binary('YQ==', 'base64') AS try_b64_lit, \
        split('a,b', ',') AS sp_lit, \
        regexp_extract_all('1a', '(\\\\d+)', 1) AS re_lit, \
        to_char(42, '000') AS ch_lit, \
        json_array_length('[1]') AS jlen_lit, \
        json_object_keys('{\"a\":1}') AS jkeys_lit";
    let (lit_plan, _) = run_embedded(lit_schema_sql, &[]).expect("lit schema");
    let expected_lit_schema = ArrowSchema::new(vec![
        ArrowField::new("b64_lit", ArrowDataType::Binary, false),
        ArrowField::new("hex_lit", ArrowDataType::Binary, true),
        ArrowField::new("try_b64_lit", ArrowDataType::Binary, true),
        ArrowField::new(
            "sp_lit",
            ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Utf8, false))),
            false,
        ),
        ArrowField::new(
            "re_lit",
            ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Utf8, true))),
            false,
        ),
        ArrowField::new("ch_lit", ArrowDataType::Utf8, false),
        ArrowField::new("jlen_lit", ArrowDataType::Int32, true),
        ArrowField::new(
            "jkeys_lit",
            ArrowDataType::List(Arc::new(ArrowField::new("element", ArrowDataType::Utf8, true))),
            true,
        ),
    ]);
    assert_eq!(
        lit_plan.schema.as_ref(),
        &expected_lit_schema,
        "literal Wave 3 schema diverges from live PySpark 4.3.0 schema"
    );

    // Verify distributed runtime errors across multi-partition Parquet scan!
    for (label, err_sql, expected_err) in [
        (
            "dist_to_binary_err",
            format!("SELECT to_binary(hex_s, 'hex') FROM parquet.`{path}`"),
            "CONVERSION_INVALID_INPUT|22018",
        ),
        (
            "dist_vector_degree_err",
            format!("SELECT vector_norm(array(v1, v2, v3), 3.0F) FROM parquet.`{path}`"),
            "INVALID_VECTOR_NORM_DEGREE|22023",
        ),
        (
            "dist_regexp_group_err",
            format!("SELECT regexp_extract_all(txt_s, '\\\\d+', 2) FROM parquet.`{path}`"),
            "INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX|22023",
        ),
    ] {
        let compiled = compile_sql(&err_sql, &[]).expect("compile err query");
        let dist_err = cluster
            .client
            .execute_plan_job_mode(&compiled.envelope)
            .await
            .map_err(|e| format!("{}|{}", e.condition, e.sql_state.as_deref().unwrap_or("")))
            .expect_err(&format!("[{label}] expected distributed runtime error"));
        assert!(
            dist_err.contains(expected_err),
            "[{label}] expected `{expected_err}`, got `{dist_err}`"
        );
    }

    cluster.stop().await;
}
