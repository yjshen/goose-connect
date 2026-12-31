use super::*;
use crate::{
    ir::{DataType as T, Node, Plan},
    tests::{sql_relation, test_server},
};
use arrow_array::{Float64Array, Int32Array, StringArray};
use arrow_schema::TimeUnit;
use bytes::Bytes;
use goose_dataframe::internal::DataType as Phys;
use pb::execute_plan_response::ResponseType;
use reqwest::Body;
use std::{collections::VecDeque, io};
use tokio_stream::StreamExt;
use tonic::Code;

type RequestsLog = Arc<Mutex<Vec<reqwest::Request>>>;
pub(super) type Reply = Pin<Box<dyn Future<Output = Response> + Send>>;

fn config() -> CoordinatorConfig {
    CoordinatorConfig::parse("https://example.invalid/base/", Some("fixture".into()), None).unwrap()
}

fn mock(config: CoordinatorConfig, replies: Vec<Response>) -> (Server, RequestsLog) {
    mock_async(config, replies.into_iter().map(|r| Box::pin(std::future::ready(r)) as Reply).collect())
}

fn mock_async(config: CoordinatorConfig, replies: Vec<Reply>) -> (Server, RequestsLog) {
    let log = RequestsLog::default();
    let requests = log.clone();
    let replies = Mutex::new(VecDeque::from(replies));
    let mut client = CoordinatorClient::new(config).unwrap();
    client.transport = Some(Box::new(move |req| {
        requests.lock().unwrap().push(req);
        replies.lock().unwrap().pop_front().expect("unexpected Coordinator request")
    }));
    (
        Server {
            backend: GooseBackend::Remote(Arc::new(client)),
            sessions: Mutex::default(),
            ids: AtomicU64::new(0),
        },
        log,
    )
}

fn response(code: u16, mime: &str, body: impl Into<Body>) -> Response {
    http::Response::builder()
        .status(code)
        .header(header::CONTENT_TYPE, mime)
        .body(body.into())
        .unwrap()
        .into()
}

fn control(code: u16, value: Value) -> Response {
    response(code, "application/json", value.to_string())
}

fn record(state: &str) -> Value {
    json!({"job_id":"job_123","coordinator_id":"node-1","state":state})
}

fn pending() -> Response {
    control(202, record("RUNNING"))
}
fn success(rows: u64) -> Response {
    let mut job = record("SUCCEEDED");
    job["total_rows"] = json!(rows);
    control(200, job)
}

fn marker() -> Value {
    json!({"code":"type_mismatch","message":"Cannot cast Utf8 'test#0!' to Int32",
        "detail":{"category":"user","truncated":false}})
}

fn batch(n: i64) -> RecordBatch {
    RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from_iter_values(0..n)) as ArrayRef)]).unwrap()
}

fn data() -> Vec<u8> {
    let b = batch(3);
    ipc(&b.schema(), &[b]).unwrap()
}

fn executable(op: &Operation, sql: &str) -> Executable {
    let read = analyze::analyze(from_sql::parse_query(sql).unwrap(), &op.conf, &Default::default()).unwrap();
    CoordinatorClient::new(config()).unwrap().emit(read, "test".into(), &AtomicBool::new(false)).unwrap()
}

// Coordinator SQL must also run unchanged in stock Goose.
fn in_stock_goose(mut q: Executable) -> Result<Vec<RecordBatch>, Status> {
    q.transport = emit::Transport::Embedded;
    read::tests::run_query(q)
}

fn local_query(batches: &[RecordBatch]) -> Executable {
    local_with_nonce(batches, "test".into())
}

fn local_import(batches: &[RecordBatch]) -> Import {
    local_read(batches).imports.pop().unwrap()
}

fn local_read(batches: &[RecordBatch]) -> logical::Read {
    let schema = batches.first().map(RecordBatch::schema).unwrap_or_else(|| batch(0).schema());
    let plan = Plan::new(Node::LocalRelation { data: Some(ipc(&schema, batches).unwrap()), schema: None });
    analyze::analyze(plan, &Default::default(), &Default::default()).unwrap()
}

fn local_with_nonce(batches: &[RecordBatch], nonce: String) -> Executable {
    let read = local_read(batches);
    CoordinatorClient::new(config()).unwrap().emit(read, nonce, &AtomicBool::new(false)).unwrap()
}

fn stream(server: &Server, sql: &str) -> ResponseStream {
    let sess = server.session("remote").unwrap();
    assert!(sess.goose.is_none());
    read::stream(
        server.backend.clone(),
        sess,
        "remote".into(),
        "op".into(),
        pb::plan::OpType::Root(sql_relation(sql)),
        "test".into(),
    )
}

async fn observe(server: &Server, sql: &str) -> (Vec<i64>, Result<(), Status>) {
    let mut reads = stream(server, sql);
    let mut rows = vec![];
    let outcome = loop {
        match reads.next().await.expect("missing terminal response") {
            Ok(r) => match r.response_type.unwrap() {
                ResponseType::ArrowBatch(batch) => rows.push(batch.row_count),
                ResponseType::ResultComplete(_) => break Ok(()),
                _ => panic!("unexpected response"),
            },
            Err(status) => break Err(status),
        }
    };
    assert!(reads.next().await.is_none());
    (rows, outcome)
}

fn request_body(request: &reqwest::Request) -> Value {
    serde_json::from_slice(request.body().unwrap().as_bytes().unwrap()).unwrap()
}

fn check_requests(log: &RequestsLog, expected: &[&str]) {
    let log = log.lock().unwrap();
    let paths = log
        .iter()
        .map(|req| {
            let path = req.url().as_str().strip_prefix("https://example.invalid/base/api/v1/").unwrap();
            assert_eq!(req.headers()[header::AUTHORIZATION], "Bearer fixture");
            let needs_owner = path.starts_with("jobs/")
                || path.starts_with("uploads/")
                || (path == "jobs" && !request_body(req)["inputs"].is_null());
            assert_eq!(
                req.headers().get(OWNER).map(|v| v.to_str().unwrap()),
                needs_owner.then_some("node-1")
            );
            if path.contains("/results") {
                assert_eq!(req.headers()[header::ACCEPT], ARROW);
            }
            format!("{} {path}", req.method())
        })
        .collect::<Vec<_>>();
    assert_eq!(paths, expected);
}

const SUBMIT: &str = "POST jobs";
const RESULTS: &str = "GET jobs/job_123/results?wait_ms=1000";
const STATUS: &str = "GET jobs/job_123?wait_ms=1000";
const PEEK: &str = "GET jobs/job_123";
const CANCEL: &str = "DELETE jobs/job_123";
const UPLOAD: &str = "POST uploads?format=arrow";
const REMOVE: &str = "DELETE uploads/upl_1";
const RANGE: &str = "SELECT id FROM range(3)";
const DIVIDE: &str = "SELECT 1/id FROM range(3)";

#[test]
fn validates_config_without_echoing_secrets() {
    for url in [
        "",
        "no-url",
        "file:///tmp",
        "http:///host",
        "https://user:secret@host",
        "http://host/?query",
        "http://host/#x",
    ] {
        let error = CoordinatorConfig::parse(url, None, None).err().unwrap();
        assert!(!error.contains("secret"));
    }
    for timeout in ["0", "NaN", "-2", "1.2", "18446744073709551615"] {
        assert!(CoordinatorConfig::parse("http://host", None, Some(timeout)).is_err());
    }
    assert!(CoordinatorConfig::parse("http://host", Some("bad\nvalue".into()), None).is_err());
    for host in ["127.0.0.1", "[::1]", "localhost"] {
        let url = format!("http://{host}:9090");
        assert!(CoordinatorConfig::parse(&url, Some("fixture".into()), None).is_ok());
    }
    for host in ["host", "localhost.example", "127.0.0.1.example", "[::2]"] {
        let url = format!("http://{host}");
        let error = CoordinatorConfig::parse(&url, Some("fixture".into()), None).err().unwrap();
        assert!(error.contains("HTTPS") && !error.contains("fixture"));
        assert!(CoordinatorConfig::parse(&url, None, None).is_ok());
    }
    let c = CoordinatorConfig::parse("https://host", None, Some("17")).unwrap();
    assert_eq!(c.base_url.as_str(), "https://host/api/v1/");
    assert_eq!(c.timeout_ms, 17);
    assert!(c.bearer_token.is_none());
}

#[test]
fn poll_attach_drain_and_confirm_with_one_blocking_thread() {
    let rt =
        tokio::runtime::Builder::new_current_thread().max_blocking_threads(1).enable_all().build().unwrap();
    rt.block_on(async {
        let batches = vec![batch(3); 12];
        let bytes = ipc(&batches[0].schema(), &batches).unwrap();
        let chunks: Vec<_> =
            bytes.chunks(17).map(|b| Ok::<_, io::Error>(Bytes::copy_from_slice(b))).collect();
        let arrow = response(200, ARROW, Body::wrap_stream(tokio_stream::iter(chunks)));
        let (server, log) =
            mock(config(), vec![pending(), pending(), arrow, control(200, record("RUNNING")), success(36)]);
        let started = Instant::now();
        let (rows, end) = timeout(Duration::from_secs(5), observe(&server, RANGE)).await.unwrap();
        assert!(started.elapsed() >= MIN_POLL * 2);
        end.unwrap();
        assert_eq!(rows, [3; 12]);
        check_requests(&log, &[SUBMIT, RESULTS, RESULTS, STATUS, STATUS]);
        let body = request_body(&log.lock().unwrap()[0]);
        let expected = executable(&Operation::new(default_conf()).unwrap(), RANGE);
        assert_eq!(
            body,
            json!({"sql":expected.sql, "read_only":true, "result_mode":"stream_arrow",
            "wait_ms":0,"limits":{"timeout_ms":30000}})
        );
    });
}

#[tokio::test]
async fn empty_stream_still_requires_matching_physical_schema_and_terminal_success() {
    for (ty, valid) in [(ArrowType::Int64, true), (ArrowType::Int32, false)] {
        let schema = Arc::new(Schema::new(vec![Field::new("id", ty, false)]));
        let body = response(200, ARROW, ipc(&schema, &[]).unwrap());
        let (server, log) = mock(config(), vec![control(200, record("RUNNING")), body, success(0)]);
        let (rows, result) = observe(&server, "SELECT id FROM range(0)").await;
        if valid {
            result.unwrap();
            assert_eq!(rows, [0]);
        } else {
            assert_eq!(result.unwrap_err().code(), Code::DataLoss);
            assert!(rows.is_empty());
        }
        wait_for(&log, 3).await;
        check_requests(&log, &[SUBMIT, RESULTS, if valid { STATUS } else { CANCEL }]);
    }
}

#[tokio::test]
async fn schema_error_drops_stalled_body_and_beats_server_cancellation() {
    let chunks = tokio_stream::once(Ok::<_, io::Error>(Bytes::from(data()))).chain(tokio_stream::pending());
    let (server, log) = mock(
        config(),
        vec![pending(), response(200, ARROW, Body::wrap_stream(chunks)), control(200, record("CANCELLED"))],
    );
    let (rows, result) =
        timeout(Duration::from_secs(1), observe(&server, "SELECT CAST(id AS INT) FROM range(3)"))
            .await
            .unwrap();
    assert!(rows.is_empty());
    assert_eq!(result.unwrap_err().code(), Code::DataLoss);
    wait_for(&log, 3).await;
    check_requests(&log, &[SUBMIT, RESULTS, CANCEL]);
}

#[tokio::test]
async fn succeeded_requires_exact_total_even_with_valid_eos() {
    let b = batch(3);
    let mut bytes = ipc(&b.schema(), &[b.clone(), b]).unwrap();
    // Remove just the second record batch, leaving the EOS intact.
    let end = bytes.len() - 8;
    bytes.drain(data().len() - 8..end);
    assert_eq!(bytes, data());
    for terminal in [success(6), success(2), control(200, record("SUCCEEDED"))] {
        let (server, log) = mock(config(), vec![pending(), response(200, ARROW, bytes.clone()), terminal]);
        let (rows, result) = observe(&server, "SELECT id FROM range(6)").await;
        assert_eq!(rows, [3]);
        assert_eq!(result.unwrap_err().code(), Code::DataLoss);
        check_requests(&log, &[SUBMIT, RESULTS, STATUS]);
    }
}

#[tokio::test]
async fn oversized_metadata_or_body_fails_before_waiting_for_payload() {
    let mut bytes = data();
    let schema_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let offset = 8 + schema_len + 8;
    let msg = arrow_ipc::root_as_message(&bytes[offset..]).unwrap();
    let length = offset + msg._tab.loc() + msg._tab.vtable().get(arrow_ipc::Message::VT_BODYLENGTH) as usize;
    bytes[length..length + 8].copy_from_slice(&(64_i64 << 20).to_le_bytes());
    let large = (65_u32 << 20).to_le_bytes();
    for prefix in [large.to_vec(), [[0xff; 4], large].concat(), bytes] {
        let chunks =
            tokio_stream::once(Ok::<_, io::Error>(Bytes::from(prefix))).chain(tokio_stream::pending());
        let (server, log) = mock(
            config(),
            vec![
                pending(),
                response(200, ARROW, Body::wrap_stream(chunks)),
                control(200, record("CANCELLED")),
            ],
        );
        let (rows, result) = timeout(Duration::from_secs(1), observe(&server, RANGE)).await.unwrap();
        assert!(rows.is_empty());
        assert_eq!(result.unwrap_err().code(), Code::DataLoss);
        wait_for(&log, 3).await;
        check_requests(&log, &[SUBMIT, RESULTS, CANCEL]);
    }
}

#[test]
fn schema_checks_utc_unit_variant_decimal_and_order() {
    let field = |ty| Field::new("physical", ty, true);
    for (unit, zone, valid) in [
        (TimeUnit::Microsecond, Some("UTC"), true),
        (TimeUnit::Millisecond, Some("UTC"), false),
        (TimeUnit::Microsecond, None, false),
        (TimeUnit::Microsecond, Some("Asia/Tokyo"), false),
    ] {
        let schema = Schema::new(vec![field(ArrowType::Timestamp(unit, zone.map(Into::into)))]);
        assert_eq!(arrow::validate(&schema, &[Phys::TimestampMicros]).is_ok(), valid);
    }
    let variant = field(ArrowType::Utf8)
        .with_metadata(HashMap::from([("ARROW:extension:name".into(), "goose.variant_json".into())]));
    let schema = Schema::new(vec![variant, field(ArrowType::Decimal128(9, 2))]);
    arrow::validate(&schema, &[Phys::Variant, Phys::Decimal(9, 2)]).unwrap();
    for fields in [
        vec![Phys::Variant],
        vec![Phys::Utf8, Phys::Decimal(9, 2)],
        vec![Phys::Variant, Phys::Decimal(8, 2)],
        vec![Phys::Variant, Phys::Decimal(9, 3)],
        vec![Phys::Decimal(9, 2), Phys::Variant],
    ] {
        assert!(arrow::validate(&schema, &fields).is_err());
    }
    assert!(arrow::validate(&Schema::new(vec![field(ArrowType::Utf8)]), &[Phys::Variant]).is_err());
    for (actual, expected) in [
        (ArrowType::LargeUtf8, Phys::Utf8),
        (ArrowType::Utf8View, Phys::Utf8),
        (ArrowType::Dictionary(Box::new(ArrowType::Int32), Box::new(ArrowType::Utf8)), Phys::Utf8),
        (ArrowType::LargeBinary, Phys::Binary),
        (ArrowType::Decimal256(9, 2), Phys::Decimal(9, 2)),
    ] {
        let result = arrow::validate(&Schema::new(vec![field(actual)]), &[expected]);
        assert_eq!(result.unwrap_err().code(), Code::DataLoss);
    }
}

#[tokio::test]
async fn parser_depth_is_a_structured_expansion_refusal() {
    let error = json!({"code":"invalid_sql", "message":"SQL parse error: SQL nesting limit exceeded at 42"});
    let mut failed = record("FAILED");
    failed["error_envelope"] = error.clone();
    for reply in [control(400, json!({"error": error})), control(200, failed)] {
        let (server, _) = mock(config(), vec![reply]);
        let status = observe(&server, RANGE).await.1.unwrap_err();
        assert_eq!(status.metadata().get("goose-phase").unwrap(), "plan");
        crate::errors::tests::assert_same_error(
            status,
            unsupported("expansion", "emitted SQL exceeds parser depth"),
        );
    }
    // Stock Coordinator rewrites parser errors to "Invalid SQL statement ...".
    let rewritten = json!({"code":"invalid_sql", "message":"Invalid SQL statement at Line: 1, Column: 135"});
    let mut q = executable(&Operation::new(default_conf()).unwrap(), RANGE);
    let shallow = super::diagnostic(Some(&q), &rewritten);
    assert!(shallow.is_none(), "shallow syntax error must stay INTERNAL_ERROR: {shallow:?}");
    q.sql = format!("SELECT {}1{}", "(".repeat(130), ")".repeat(130));
    let deep = super::diagnostic(Some(&q), &rewritten).unwrap().execute_status(&q);
    assert_eq!(deep.metadata().get("goose-phase").unwrap(), "plan");
    crate::errors::tests::assert_same_error(
        deep,
        unsupported("expansion", "emitted SQL exceeds parser depth"),
    );
}

#[tokio::test]
async fn decoded_runtime_refusals_preserve_runtime_phase() {
    let op = Operation::new(default_conf()).unwrap();
    let q =
        executable(&op, "SELECT CAST(CASE WHEN id = 0 THEN '0x1p0' ELSE '1.0' END AS DOUBLE) FROM range(1)");
    let error = json!({
        "code": "type_mismatch",
        "message": format!("Cannot cast Utf8 '{}#0!' to Int32", q.nonce),
        "detail": {"category": "user", "truncated": false},
    });
    let status = super::diagnostic(Some(&q), &error).unwrap().execute_status(&q);
    assert_eq!(status.code(), Code::Unimplemented);
    assert!(status.message().contains("[U-hex-float]"), "{status}");
    assert_eq!(status.metadata().get("goose-phase").unwrap(), "runtime");
}

#[tokio::test]
async fn pre_stream_failure_and_failed_submission_decode_only_verified_markers() {
    let mut job = record("FAILED");
    job["error_envelope"] = marker();
    for replies in [
        vec![control(200, job.clone())],
        vec![control(400, json!({"error":marker()}))],
        vec![pending(), control(400, json!({"error":marker()}))],
        vec![pending(), control(500, Value::Null), control(200, job.clone())],
    ] {
        let (server, _) = mock(config(), replies);
        let (rows, result) = observe(&server, DIVIDE).await;
        assert!(rows.is_empty());
        assert!(result.unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
    }
    let q = executable(&Operation::new(default_conf()).unwrap(), DIVIDE);
    for (key, value) in [
        ("detail", json!({"category":"user","truncated":true})),
        ("detail", json!({"category":"user"})),
        ("detail", json!({"category":"internal","truncated":false})),
        ("code", json!("invalid_sql")),
        ("message", json!("echo: Cannot cast Utf8 'test#0!' to Int32")),
        ("message", json!("Cannot cast Utf8 'other#0!' to Int32")),
    ] {
        let mut envelope = marker();
        envelope[key] = value;
        envelope["detail"]["causes"] = json!([marker()]);
        let record = json!({"state":"FAILED", "error_envelope":envelope,
            "error_code":"type_mismatch","error":marker()["message"],"error_detail":marker()["detail"]});
        crate::errors::tests::assert_same_error(
            job_error(&record, Some(&q)).execute_status(&q),
            SparkError::internal_error("Coordinator job failed").into_status(),
        );
    }
}

fn abort_body(bytes: Vec<u8>) -> Body {
    Body::wrap_stream(tokio_stream::iter([
        Ok(Bytes::from(bytes)),
        Err(io::Error::other("connection aborted")),
    ]))
}

#[tokio::test]
async fn late_failure_recovers_spark_error_even_after_partial_delivery() {
    for legacy in [false, true] {
        let mut job = record("FAILED");
        if legacy {
            job["error_code"] = marker()["code"].clone();
            job["error"] = marker()["message"].clone();
            job["error_detail"] = marker()["detail"].clone();
        } else {
            job["error_envelope"] = marker();
        }
        // Division produces doubles. A complete first batch precedes the failure.
        let b =
            RecordBatch::try_from_iter([("x", Arc::new(Float64Array::from(vec![1.0])) as ArrayRef)]).unwrap();
        let mut bytes = ipc(&b.schema(), &[b]).unwrap();
        bytes.truncate(bytes.len() - 8);
        let body = if legacy { Body::from(bytes) } else { abort_body(bytes) };
        let (server, log) =
            mock(config(), vec![pending(), response(200, ARROW, body), pending(), control(200, job)]);
        let (rows, result) = observe(&server, DIVIDE).await;
        assert_eq!(rows, [1]);
        assert!(result.unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
        check_requests(&log, &[SUBMIT, RESULTS, STATUS, STATUS]);
    }
}

#[tokio::test]
async fn failed_delivery_never_completes_even_if_the_job_succeeded() {
    for missing in [1, 6, 8, 12, 80] {
        let mut bytes = data();
        bytes.truncate(bytes.len() - missing);
        let (server, log) = mock(config(), vec![pending(), response(200, ARROW, bytes), success(3)]);
        let (rows, result) = observe(&server, RANGE).await;
        if missing <= 8 {
            assert_eq!(rows, [3]);
        }
        assert_eq!(result.unwrap_err().code(), Code::DataLoss);
        check_requests(&log, &[SUBMIT, RESULTS, STATUS]);
    }
    let mut extra = data();
    extra.push(1);
    for (body, last, code) in
        [(Body::from(extra), CANCEL, Code::DataLoss), (abort_body(data()), STATUS, Code::Unavailable)]
    {
        let (server, log) = mock(config(), vec![pending(), response(200, ARROW, body), success(3)]);
        assert_eq!(observe(&server, RANGE).await.1.unwrap_err().code(), code);
        wait_for(&log, 3).await;
        check_requests(&log, &[SUBMIT, RESULTS, last]);
    }
    for state in ["FAILED", "CANCELLED"] {
        let (server, _) =
            mock(config(), vec![pending(), response(200, ARROW, data()), control(200, record(state))]);
        assert!(observe(&server, RANGE).await.1.is_err());
    }
}

#[tokio::test]
async fn http_errors_are_classified_without_leaking_response_text() {
    for (code, expected) in [
        (401, Code::Unavailable),
        (403, Code::Unavailable),
        (409, Code::Aborted),
        (410, Code::FailedPrecondition),
        (504, Code::DeadlineExceeded),
    ] {
        let (server, _) = mock(
            config(),
            vec![pending(), control(code, json!({"error":{"message":"fixture"}})), success(3)],
        );
        let error = observe(&server, RANGE).await.1.unwrap_err();
        assert_eq!(error.code(), expected);
        assert!(!error.message().contains("fixture"));
    }
}

#[tokio::test]
async fn structured_conflicts_fail_precondition_on_submission_and_terminal_records_only() {
    let conflict = |reason: &str| json!({"code":"conflict","reason":reason,"message":"private Job belongs to another coordinator"});
    let mut legacy = record("FAILED");
    legacy["error_code"] = json!("conflict");
    legacy["error"] = json!("private");
    let mut cases = vec![(vec![control(200, legacy)], "Coordinator conflict")];
    for (reason, message) in [
        ("state_id_mismatch", "Coordinator conflict (state_id_mismatch)"),
        ("idempotency_mismatch", "Coordinator conflict (idempotency_mismatch)"),
        ("private_reason", "Coordinator conflict"),
    ] {
        let mut failed = record("FAILED");
        failed["error_envelope"] = conflict(reason);
        cases.extend([
            (vec![control(409, json!({"error":conflict(reason)}))], message),
            (vec![control(200, failed.clone())], message),
            (vec![pending(), control(500, Value::Null), control(200, failed)], message),
        ]);
    }
    for (replies, message) in cases {
        let (server, _) = mock(config(), replies);
        let error = observe(&server, RANGE).await.1.unwrap_err();
        assert_eq!(error.code(), Code::FailedPrecondition, "{error}");
        assert_eq!(error.message(), message);
    }
    // A second attach is refused with the same code while the job is live.
    // Never treat it as a job failure: the delivery is only interrupted.
    let (server, log) =
        mock(config(), vec![pending(), control(409, json!({"error":conflict("conflict")})), success(3)]);
    assert_eq!(observe(&server, RANGE).await.1.unwrap_err().code(), Code::Aborted);
    check_requests(&log, &[SUBMIT, RESULTS, PEEK]);
}

#[tokio::test]
async fn results_conflict_on_a_running_job_aborts_promptly_and_deletes_it() {
    let busy = || control(409, json!({"error":{"code":"conflict","message":"private"}}));
    // The other consumer keeps the job RUNNING: never wait for it to finish.
    let (server, log) =
        mock(config(), vec![pending(), busy(), control(200, record("RUNNING")), control(200, record("CANCELLED"))]);
    let outcome = timeout(Duration::from_secs(2), observe(&server, RANGE)).await.expect("ABORTED promptly");
    let error = outcome.1.unwrap_err();
    assert_eq!(error.code(), Code::Aborted);
    assert!(!error.message().contains("private"));
    wait_for(&log, 4).await;
    check_requests(&log, &[SUBMIT, RESULTS, PEEK, CANCEL]);
    // A job that already failed surfaces its structured error and needs no DELETE.
    let mut failed = record("FAILED");
    failed["error_envelope"] = json!({"code":"access_denied","message":"private"});
    let (server, log) = mock(config(), vec![pending(), busy(), control(200, failed)]);
    assert_eq!(observe(&server, RANGE).await.1.unwrap_err().code(), Code::PermissionDenied);
    check_requests(&log, &[SUBMIT, RESULTS, PEEK]);
}

async fn wait_for(log: &RequestsLog, count: usize) {
    timeout(Duration::from_secs(3), async {
        while log.lock().unwrap().len() < count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

fn stalled(mime: &str) -> Response {
    response(200, mime, Body::wrap_stream(tokio_stream::pending::<io::Result<Bytes>>()))
}

#[tokio::test]
async fn backends_refuse_an_executable_for_the_other_transport() {
    let (server, log) = mock(config(), vec![]);
    let op = Operation::new(default_conf()).unwrap();
    let embedded = crate::backend::tests::executable(&op, RANGE);
    let err = server.backend.start(&op, server.session("t").unwrap(), embedded).await.err().unwrap();
    assert_eq!(err.message(), "executable emitted for another transport");
    let local = test_server();
    let remote = executable(&op, RANGE);
    let err = local.backend.start(&op, local.session("t").unwrap(), remote).await.err().unwrap();
    assert_eq!(err.message(), "executable emitted for another transport");
    check_requests(&log, &[]);
}

#[tokio::test]
async fn cancellation_drop_operation_and_deadline_close_the_body_and_delete_once() {
    for action in ["cancel", "drop", "operation", "deadline", "disconnect"] {
        let mut config = config();
        if action == "deadline" {
            config.timeout_ms = 200;
        }
        let (server, log) = mock(config, vec![pending(), stalled(ARROW), control(200, record("CANCELLED"))]);
        if action == "disconnect" {
            let responses = stream(&server, RANGE);
            wait_for(&log, 2).await;
            drop(responses);
        } else {
            let sess = server.session("cancel").unwrap();
            let op = Operation::snapshot(&sess).unwrap();
            let q = executable(&op, RANGE);
            let mut running = server.backend.start(&op, sess, q).await.unwrap();
            wait_for(&log, 2).await;
            match action {
                "cancel" => {
                    running.cancel();
                    running.cancel();
                    assert_eq!(running.finish().await.unwrap_err().code(), Code::Cancelled);
                }
                "drop" => drop(running),
                "operation" => {
                    drop(op);
                    assert_eq!(running.finish().await.unwrap_err().code(), Code::Cancelled);
                }
                _ => assert_eq!(running.finish().await.unwrap_err().code(), Code::DeadlineExceeded),
            }
        }
        wait_for(&log, 3).await;
        check_requests(&log, &[SUBMIT, RESULTS, CANCEL]);
    }
}

#[tokio::test]
async fn remote_discovery_refuses_gateway_files_and_catalog_without_io() {
    use crate::sources::ScanKey;
    let (server, log) = mock(config(), vec![]);
    let op = Operation::new(default_conf()).unwrap();
    for path in ["missing.parquet", "/no/such/input", "file:///no/such/input"] {
        let raw = Arc::new(ir::RawScan {
            format: "parquet",
            paths: vec![path.into()],
            options: Default::default(),
            schema: Some(vec![ir::Field { name: "x".into(), ty: T::Long, nullable: true }]),
        });
        let plan = Plan::new(Node::Files(raw));
        let requests = sources::collect(&plan, &op.conf.settings);
        let map = server.backend.discover(&op, requests).await;
        let status = analyze::analyze(plan, &op.conf, &map).err().unwrap();
        assert!(status.message().contains("[U-source]") && status.message().contains("gateway"));
    }
    let key = ScanKey::Table(vec!["shadow".into()]);
    let other = ScanKey::Table(vec!["mock".into()]);
    let request = |d| sources::ScanRequest { discovery: Ok(d), leaf_count: 1 };
    let requests = HashMap::from([
        (
            key.clone(),
            request(Discovery::Schema(RemoteRequest::Named {
                parts: vec!["shadow".into()],
                snapshot_id: None,
            })),
        ),
        (other.clone(), request(Discovery::None)),
    ]);
    let map = server.backend.discover(&op, requests).await;
    assert!(map[&key].as_ref().unwrap_err().message().contains("catalog"));
    assert!(matches!(map[&other], Ok(Evidence::None)));
    analyze::analyze(from_sql::parse_query("SELECT 1").unwrap(), &op.conf, &map).unwrap();
    check_requests(&log, &[]);
}

#[tokio::test]
async fn remote_never_rechecks_embedded_guards() {
    // Obtain a real guard via Embedded, then remove its file before Remote sees it.
    let (server, log) = mock(config(), vec![]);
    let op = Operation::new(default_conf()).unwrap();
    let path = std::env::temp_dir().join(format!("{}.parquet", server.new_id()));
    let file = std::fs::File::create_new(&path).unwrap();
    let b = batch(1);
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, b.schema(), None).unwrap();
    writer.write(&b).unwrap();
    writer.close().unwrap();
    let plan = Plan::new(Node::Files(Arc::new(ir::RawScan {
        format: "parquet",
        paths: vec![path.display().to_string()],
        options: Default::default(),
        schema: None,
    })));
    let map = test_server().backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    std::fs::remove_file(&path).unwrap();
    let read = analyze::analyze(plan, &op.conf, &map).unwrap();
    let q = server.backend.emit(read, "test".into(), &op.cancelled).unwrap();
    assert!(!q.guards.is_empty());
    let error = server.backend.start(&op, server.session("guard").unwrap(), q).await.err().unwrap();
    assert!(error.message().contains("[U-source]") && error.message().contains("guards"));
    check_requests(&log, &[]);
}

fn upload(q: &mut Executable) -> local::Upload {
    local::prepare(q.imports.pop().unwrap(), &AtomicBool::new(false), emit::local_alias(&q.nonce)).unwrap()
}

#[test]
fn typed_empty_and_tiny_values_execute_in_stock_goose_with_global_ordinals() {
    let empty = local_query(&[]);
    assert!(
        empty.imports.is_empty()
            && empty.sql.contains("CAST(NULL AS BIGINT)")
            && empty.sql.contains("WHERE FALSE")
    );
    assert_eq!(in_stock_goose(empty).unwrap()[0].num_rows(), 0);
    for batches in [vec![], vec![batch(2), batch(1)], vec![batch(32)]] {
        let q = local_query(&batches);
        assert!(q.imports.is_empty());
        if batches.is_empty() {
            let mut import = local_query(&[batch(33)]).imports.pop().unwrap();
            import.data = None;
            let cte = local::inline(&config(), &import, "empty", &AtomicBool::new(false)).unwrap().unwrap();
            assert!(cte.contains("SELECT CAST(NULL AS BIGINT),CAST(NULL AS BIGINT) WHERE FALSE"));
        } else {
            assert!(q.sql.starts_with("WITH __gc_local_test(v0,__ord) AS ("));
            assert!(q.sql.contains("VALUES (CAST(0 AS BIGINT),CAST(0 AS BIGINT))"));
            assert!(q.sql.contains("CAST(2 AS BIGINT)"));
        }
        let actual = in_stock_goose(q).unwrap();
        let values = |batches: &[RecordBatch]| {
            batches
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<arrow_array::types::Int64Type>().iter())
                .collect::<Vec<_>>()
        };
        assert_eq!(values(&actual), values(&batches));
    }
    let batch = RecordBatch::try_from_iter([
        ("i", Arc::new(Int32Array::from(vec![Some(i32::MIN), None])) as ArrayRef),
        ("l", Arc::new(Int64Array::from(vec![i64::MIN, i64::MAX]))),
        ("b", Arc::new(arrow_array::BooleanArray::from(vec![true, false]))),
        ("f", Arc::new(arrow_array::Float32Array::from(vec![0.1, -1.5]))),
        ("d", Arc::new(Float64Array::from(vec![f64::MAX, -0.0]))),
    ])
    .unwrap();
    let q = local_query(std::slice::from_ref(&batch));
    assert!(q.sql.contains("CAST('-9223372036854775808' AS BIGINT)"));
    let actual = in_stock_goose(q).unwrap();
    let mut offset = 0;
    for part in &actual {
        assert_eq!(part.columns(), batch.slice(offset, part.num_rows()).columns());
        offset += part.num_rows();
    }
    assert_eq!(offset, batch.num_rows());
    let last = actual.last().unwrap();
    assert!(
        last.column(4)
            .as_primitive::<arrow_array::types::Float64Type>()
            .value(last.num_rows() - 1)
            .is_sign_negative()
    );
}

#[test]
fn only_small_safe_inputs_can_enter_sql() {
    for col in [
        Arc::new(StringArray::from(vec!["private"])) as ArrayRef,
        Arc::new(Float64Array::from(vec![f64::NAN, f64::INFINITY])),
        Arc::new(Int64Array::from_iter_values(0..33)),
    ] {
        let batch = RecordBatch::try_from_iter([("x", col)]).unwrap();
        let mut q = local_query(&[batch]);
        let before = q.sql.clone();
        assert_eq!(q.imports.len(), 1);
        let _upload = upload(&mut q);
        assert_eq!(q.sql, before);
    }
    let mut c = config();
    c.inline_local_max_bytes = 16;
    let import = local_import(&[batch(1)]);
    assert!(local::inline(&c, &import, "tiny", &AtomicBool::new(false)).unwrap().is_none());
}

#[test]
fn existing_local_table_does_not_shadow_inline_or_uploaded_inputs() {
    let server = test_server();
    let session = server.session("catalog").unwrap();
    let engine = session.goose.as_ref().unwrap();
    let bind = |name: &str, rows| {
        let import = local_import(&[batch(rows)]);
        embedded::import(engine, name, import, &AtomicBool::new(false)).unwrap();
    };
    bind("__gc_local", 1);
    let mut aliases = std::collections::HashSet::new();
    for rows in [2, 33, 33] {
        let mut q = local_with_nonce(&[batch(rows)], server.new_id());
        let alias = emit::local_alias(&q.nonce);
        assert!(alias.len() <= 64 && alias.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        assert!(aliases.insert(alias.clone()));
        assert!(q.sql.contains(&format!(" FROM {alias})")));
        if rows > 32 {
            let upload = upload(&mut q);
            assert_eq!(upload.alias, alias);
            bind(&upload.alias, rows);
        } else {
            assert!(q.imports.is_empty());
            assert!(q.sql.starts_with(&format!("WITH {alias}(")));
        }
        let count: usize = engine.query(&q.sql, &[]).unwrap().map(|b| b.unwrap().num_rows).sum();
        assert_eq!(count, rows as usize);
    }
}

#[tokio::test]
async fn oversized_packed_boolean_inputs_are_rejected_before_upload() {
    let (server, log) = mock(config(), vec![]);
    let sess = server.session("packed").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    let packed = |rows: usize| {
        let col = arrow_array::BooleanArray::new_from_packed(vec![0u8; rows.div_ceil(8)], 0, rows);
        RecordBatch::try_from_iter([("b", Arc::new(col) as ArrayRef)]).unwrap()
    };
    for batches in [vec![packed(4_194_305)], vec![packed(1), packed(4_194_304)]] {
        let query = local_query(&batches);
        assert!(query.imports.first().unwrap().data.as_ref().unwrap().len() < 1 << 20);
        let status = server.backend.start(&op, sess.clone(), query).await.err().unwrap();
        assert!(status.message().contains("[U-local]") && status.message().contains("4194304"));
    }
    check_requests(&log, &[]);
}

#[test]
fn repeated_string_views_are_charged_before_cast_to_utf8() {
    let text = "x".repeat(1 << 20);
    let mut builder = arrow_array::builder::StringViewBuilder::new();
    let block = builder.append_block(text.into_bytes().into());
    for _ in 0..65 {
        builder.try_append_view(block, 0, 1 << 20).unwrap();
    }
    let batch = RecordBatch::try_from_iter([("s", Arc::new(builder.finish()) as ArrayRef)]).unwrap();
    let import = local_import(&[batch]);
    assert!(import.data.as_ref().unwrap().len() < 2 << 20);
    let status = local::prepare(import, &AtomicBool::new(false), "input".into()).err().unwrap();
    assert!(status.message().contains("[U-local]") && status.message().contains("64 MiB"));
}

#[test]
fn unsupported_import_types_fail_before_placement_and_during_preparation() {
    for ty in [T::Map(Box::new(T::Int), Box::new(T::Int), true), T::Struct(vec![]), T::TimestampNtz] {
        let mut import = local_import(&[batch(1)]);
        import.data = None;
        import.fields[0].ty = ty;
        let analysis = validate_import(&import).unwrap_err();
        assert!(analysis.message().contains("[U-local]"));
        let execution = local::prepare(import, &AtomicBool::new(false), "input".into()).err().unwrap();
        crate::errors::tests::assert_same_error(analysis, execution);
    }
    let mut import = local_import(&[batch(1)]);
    let dict = ArrowType::Dictionary(Box::new(ArrowType::Int32), Box::new(ArrowType::Utf8));
    let schema = Arc::new(Schema::new(vec![Field::new("x", dict, true)]));
    import.data = Some(ipc(&schema, &[]).unwrap());
    assert!(validate_import(&import).unwrap_err().message().contains("[U-local]"));
}

fn receipt_body(upload: &local::Upload) -> Value {
    json!({"upload_id":"upl_1","coordinator_id":"node-1","format":"arrow",
        "expires_at_ms": 4102444800000_u64,"bytes":upload.bytes.len(),"sha256":upload.digest})
}

fn receipt(upload: &local::Upload) -> Response {
    control(201, receipt_body(upload))
}

fn upload_fixture() -> local::Upload {
    let mut q = local_query(&[batch(20), batch(13)]);
    upload(&mut q)
}

async fn run_local(server: &Server) -> Result<(), Status> {
    let sess = server.session("local")?;
    let op = Operation::snapshot(&sess)?;
    let mut running = server.backend.start(&op, sess, local_query(&[batch(20), batch(13)])).await?;
    while let Some(batch) = running.batches.recv().await {
        batch?;
    }
    running.finish().await
}

#[tokio::test]
async fn cancelled_job_keeps_its_upload_until_terminal() {
    let (server, log) = mock(
        config(),
        vec![
            receipt(&upload_fixture()),
            pending(),
            stalled(ARROW),
            control(200, record("RUNNING")),
            pending(),
            control(200, record("CANCELLED")),
            control(204, Value::Null),
        ],
    );
    let sess = server.session("cancel").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    let running = server.backend.start(&op, sess, local_query(&[batch(20), batch(13)])).await.unwrap();
    wait_for(&log, 3).await;
    drop(running);
    wait_for(&log, 7).await;
    check_requests(&log, &[UPLOAD, SUBMIT, RESULTS, CANCEL, STATUS, STATUS, REMOVE]);
}

#[tokio::test]
async fn cancellation_during_submission_leaves_input_to_expiry_and_job_to_timeout() {
    let mut c = config();
    c.timeout_ms = 12_345;
    let (tx, rx) = mpsc::channel::<io::Result<Bytes>>(1);
    let response =
        response(202, "application/json", Body::wrap_stream(tokio_stream::wrappers::ReceiverStream::new(rx)));
    let (server, log) = mock(c, vec![receipt(&upload_fixture()), response]);
    let sess = server.session("submit").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    let mut running = server.backend.start(&op, sess, local_query(&[batch(20), batch(13)])).await.unwrap();
    wait_for(&log, 2).await;
    running.cancel();
    assert_eq!(running.finish().await.unwrap_err().code(), Code::Cancelled);
    timeout(Duration::from_secs(1), tx.closed()).await.unwrap();
    check_requests(&log, &[UPLOAD, SUBMIT]);
    assert_eq!(request_body(&log.lock().unwrap()[1])["limits"]["timeout_ms"], 12_345);
}

#[tokio::test]
async fn cancelled_post_recovers_late_job_id_without_delaying_the_caller() {
    let (send, receive) = tokio::sync::oneshot::channel();
    let (server, log) = mock_async(
        config(),
        vec![
            Box::pin(std::future::ready(receipt(&upload_fixture()))),
            Box::pin(async move { receive.await.unwrap() }),
            Box::pin(std::future::ready(control(200, record("CANCELLED")))),
            Box::pin(std::future::ready(control(204, Value::Null))),
        ],
    );
    let sess = server.session("submit").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    let mut running = server.backend.start(&op, sess, local_query(&[batch(20), batch(13)])).await.unwrap();
    wait_for(&log, 2).await;
    running.cancel();
    assert_eq!(running.finish().await.unwrap_err().code(), Code::Cancelled);
    send.send(pending()).unwrap();
    wait_for(&log, 4).await;
    check_requests(&log, &[UPLOAD, SUBMIT, CANCEL, REMOVE]);
}

#[tokio::test]
async fn owner_mismatch_cancels_at_returned_owner_before_releasing_upload() {
    let other = |state| {
        let mut job = record(state);
        job["coordinator_id"] = json!("node-2");
        control(200, job)
    };
    let (server, log) = mock(
        config(),
        vec![
            receipt(&upload_fixture()),
            other("RUNNING"),
            other("RUNNING"),
            other("CANCELLED"),
            control(204, Value::Null),
        ],
    );
    assert_eq!(run_local(&server).await.unwrap_err().code(), Code::FailedPrecondition);
    wait_for(&log, 5).await;
    let requests = log.lock().unwrap();
    assert_eq!(requests[2].method(), Method::DELETE);
    assert!(requests[2].url().path().ends_with("/jobs/job_123"));
    assert_eq!(requests[2].headers()[OWNER], "node-2");
    assert_eq!(requests[3].method(), Method::GET);
    assert_eq!(requests[3].headers()[OWNER], "node-2");
    assert_eq!(requests[4].method(), Method::DELETE);
    assert!(requests[4].url().path().ends_with("/uploads/upl_1"));
    assert_eq!(requests[4].headers()[OWNER], "node-1");
}

#[tokio::test]
async fn stalled_upload_delete_cannot_extend_read_deadline() {
    let mut c = config();
    c.timeout_ms = 300;
    let (send, receive) = tokio::sync::oneshot::channel();
    let (server, log) = mock_async(
        c,
        vec![
            Box::pin(std::future::ready(receipt(&upload_fixture()))),
            Box::pin(std::future::ready(pending())),
            Box::pin(std::future::ready(response(200, ARROW, data()))),
            Box::pin(std::future::ready(success(3))),
            Box::pin(async move { receive.await.unwrap() }),
        ],
    );
    let deadline = Instant::now() + Duration::from_millis(300);
    let mut read = Box::pin(run_local(&server));
    // Give a healthy DELETE a chance to complete before returning success.
    tokio::select! {
        result = &mut read => panic!("did not wait for upload cleanup: {result:?}"),
        _ = wait_for(&log, 5) => {}
    }
    assert!(timeout(Duration::from_millis(10), &mut read).await.is_err());
    timeout_at(deadline, read).await.unwrap().unwrap();
    check_requests(&log, &[UPLOAD, SUBMIT, RESULTS, STATUS, REMOVE]);
    // The original DELETE is still alive after the caller has finished.
    send.send(control(204, Value::Null)).unwrap();
}

#[tokio::test]
async fn upload_binds_owner_checks_digest_and_cleans_after_terminal_status() {
    let upload = upload_fixture();
    let (server, log) = mock(
        config(),
        vec![
            receipt(&upload),
            pending(),
            response(200, ARROW, data()),
            pending(),
            success(3),
            control(204, Value::Null),
        ],
    );
    run_local(&server).await.unwrap();
    check_requests(&log, &[UPLOAD, SUBMIT, RESULTS, STATUS, STATUS, REMOVE]);
    let requests = log.lock().unwrap();
    let headers = requests[0].headers();
    assert_eq!(headers[header::CONTENT_TYPE], ARROW);
    assert_eq!(headers[header::CONTENT_LENGTH], upload.bytes.len().to_string());
    assert_eq!(headers["x-content-sha256"], upload.digest);
    let data = requests[0].body().unwrap().as_bytes().unwrap();
    use sha2::{Digest, Sha256};
    assert_eq!(upload.digest, format!("{:x}", Sha256::digest(data)));
    let mut input = goose_io::arrow_ipc::ArrowIpcStreamReader::with_batch_limit(data, 128 << 20).unwrap();
    assert_eq!(input.next_batch().unwrap().unwrap().num_rows, 20);
    assert_eq!(input.next_batch().unwrap().unwrap().num_rows, 13);
    assert!(input.next_batch().unwrap().is_none());
    let ord = StreamReader::try_new(data, None)
        .unwrap()
        .flat_map(|b| {
            let b = b.unwrap();
            assert_eq!(b.schema().field(1).name(), "__ord");
            b.column(1).as_primitive::<arrow_array::types::Int64Type>().values().to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(ord, (0..33).collect::<Vec<_>>());
    let body = request_body(&requests[1]);
    assert_eq!(body["inputs"], json!({"__gc_local_test":"upload:upl_1"}));
    assert!(body["sql"].as_str().unwrap().contains(" FROM __gc_local_test)"));
    assert!(!body["sql"].as_str().unwrap().contains("VALUES"));
}

#[test]
fn variable_width_upload_is_rebatched_before_encoding() {
    let texts = vec!["x".repeat(1 << 20); 10];
    let b = RecordBatch::try_from_iter([("x", Arc::new(StringArray::from(texts)) as ArrayRef)]).unwrap();
    let mut q = local_query(&[b]);
    let upload = upload(&mut q);
    let mut reader =
        goose_io::arrow_ipc::ArrowIpcStreamReader::with_batch_limit(&upload.bytes[..], 16 << 20).unwrap();
    assert_eq!(reader.next_batch().unwrap().unwrap().num_rows, 5);
    assert_eq!(reader.next_batch().unwrap().unwrap().num_rows, 5);
    assert!(reader.next_batch().unwrap().is_none());
}

#[tokio::test]
async fn upload_denied_wrong_receipt_and_ambiguous_submission_never_retry_inline() {
    for code in [401, 403] {
        let (server, log) = mock(config(), vec![control(code, Value::Null)]);
        let error = run_local(&server).await.unwrap_err();
        assert_eq!(error.code(), Code::Unavailable);
        assert_eq!(error.message(), "Coordinator authentication or gateway access failure");
        check_requests(&log, &[UPLOAD]);
    }
    let upload = upload_fixture();
    let (server, log) =
        mock(config(), vec![receipt(&upload), control(403, Value::Null), control(204, Value::Null)]);
    assert_eq!(run_local(&server).await.unwrap_err().code(), Code::Unavailable);
    check_requests(&log, &[UPLOAD, SUBMIT, REMOVE]);
    let (server, log) = mock(config(), vec![receipt(&upload), response(202, "application/json", "{")]);
    assert_eq!(run_local(&server).await.unwrap_err().code(), Code::DataLoss);
    check_requests(&log, &[UPLOAD, SUBMIT]);
    for (key, value) in [("sha256", json!("invalid")), ("bytes", json!(0)), ("expires_at_ms", json!(1))] {
        let mut invalid = receipt_body(&upload);
        invalid[key] = value;
        let (server, log) = mock(config(), vec![control(201, invalid), control(204, Value::Null)]);
        assert_eq!(run_local(&server).await.unwrap_err().code(), Code::DataLoss);
        check_requests(&log, &[UPLOAD, REMOVE]);
    }
}

#[tokio::test]
async fn list_inputs_are_refused_before_any_request() {
    let (server, log) = mock(config(), vec![]);
    let element = Arc::new(Field::new("item", ArrowType::Int64, true));
    for ty in [
        ArrowType::List(element.clone()),
        ArrowType::LargeList(element.clone()),
        ArrowType::FixedSizeList(element, 3),
    ] {
        for rows in [0, 1] {
            let batch = RecordBatch::try_from_iter([("a", arrow_array::new_null_array(&ty, rows))]).unwrap();
            let data = ipc(&batch.schema(), &[batch]).unwrap();
            let rel = pb::Relation {
                rel_type: Some(pb::relation::RelType::LocalRelation(pb::LocalRelation {
                    data: Some(data),
                    schema: None,
                })),
                ..Default::default()
            };
            let plan = pb::Plan { op_type: Some(pb::plan::OpType::Root(rel.clone())) };
            let analysis = read::analyze_plan(
                &server,
                Request::new(pb::AnalyzePlanRequest {
                    session_id: "list".into(),
                    analyze: Some(areq::Analyze::Schema(areq::Schema { plan: Some(plan) })),
                    ..Default::default()
                }),
            )
            .await
            .unwrap_err();
            let mut replies = read::stream(
                server.backend.clone(),
                server.session("list").unwrap(),
                "list".into(),
                "op".into(),
                pb::plan::OpType::Root(rel),
                "test".into(),
            );
            let status = replies.next().await.unwrap().unwrap_err();
            assert!(status.message().contains("[U-local]") && status.message().contains("list"), "{status}");
            crate::errors::tests::assert_same_error(analysis, status);
            assert!(replies.next().await.is_none());
        }
    }
    check_requests(&log, &[]);
}

mod catalog_reads;
mod log_output;
