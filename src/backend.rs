//! Embedded discovery and execution. No engine session or cancellation handle
//! crosses the running read boundary.
use super::*;
use crate::{
    emit::Executable,
    errors::SparkError,
    files::{LocalFile, ParquetEvidence},
    logical::{Import, Snapshot},
    reject::runtime,
    sources::{EvidenceMap, Requests, ScanInput},
};
use arrow_array::{Int64Array, RecordBatchIterator};
use std::sync::atomic::AtomicBool;
use tokio::{
    sync::mpsc,
    task::{JoinHandle, spawn_blocking},
};

pub struct Operation {
    pub conf: Arc<Snapshot>,
    cancelled: Arc<AtomicBool>,
}

impl Operation {
    pub fn new(settings: HashMap<String, String>) -> Result<Self, Status> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| Status::internal("clock before epoch"))?
            .as_micros() as i64;
        Ok(Self { conf: Arc::new(Snapshot { settings, now }), cancelled: Arc::default() })
    }

    pub fn snapshot(sess: &Sess) -> Result<Self, Status> {
        Self::new(sess.conf.lock().map_err(err)?.clone())
    }
}

impl Drop for Operation {
    fn drop(&mut self) {
        // A disconnected RPC can also be dropped during blocking discovery or startup.
        self.cancelled.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
pub enum Discovery {
    Schema(ScanInput),
    LocalParquetFooters(Arc<ir::RawScan>),
    None,
}

#[derive(Clone, Debug)]
pub enum Evidence {
    LocalParquetFooters(Arc<ParquetEvidence>),
    None,
}

pub async fn discover_embedded(op: &Operation, requests: Requests) -> EvidenceMap {
    let mut evidence = EvidenceMap::with_capacity(requests.len());
    // One job per distinct footer request. The blocking pool bounds active jobs,
    // but there is no additional per-operation limit on queued requests.
    let mut jobs = vec![];
    for (key, request) in requests {
        let result = match request {
            Err(e) => Err(e),
            Ok(Discovery::None) => Ok(Evidence::None),
            // Phase 0 has no catalog reader. Do not issue a schema probe.
            Ok(Discovery::Schema(ScanInput::NamedRelation(_))) => Err(unsupported("source", "catalog")),
            Ok(Discovery::Schema(_)) => Err(Status::internal("invalid schema discovery input")),
            Ok(Discovery::LocalParquetFooters(raw)) => {
                let cancelled = op.cancelled.clone();
                jobs.push((
                    key,
                    spawn_blocking(move || {
                        check_cancelled(&cancelled)?;
                        files::discover(&raw, &cancelled)
                            .map(|data| Evidence::LocalParquetFooters(Arc::new(data)))
                    }),
                ));
                continue;
            }
        };
        evidence.insert(key, result);
    }
    for (key, job) in jobs {
        evidence.insert(key, job.await.map_err(err).and_then(|result| result));
    }
    evidence
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionGuard {
    LocalFileFingerprint(LocalFile),
}

fn check_guards(guards: &[ExecutionGuard]) -> Result<(), Status> {
    for guard in guards {
        match guard {
            ExecutionGuard::LocalFileFingerprint(file) => file.check()?,
        }
    }
    Ok(())
}

pub(crate) fn check_cancelled(cancelled: &AtomicBool) -> Result<(), Status> {
    if cancelled.load(Ordering::Acquire) {
        return Err(Status::cancelled("client disconnected"));
    }
    Ok(())
}

pub struct RunningRead {
    query: Arc<Executable>,
    pub batches: mpsc::Receiver<Result<RecordBatch, Status>>,
    cancelled: Arc<AtomicBool>,
    handle: Option<goose_dataframe::QueryCancelHandle>,
    terminal: JoinHandle<Result<(), Status>>,
}

impl RunningRead {
    pub fn schema(&self) -> &SchemaRef {
        &self.query.schema
    }

    pub fn conversion_error(&self, status: Status) -> Status {
        if status.code() == tonic::Code::Internal {
            runtime_error(&self.query, status.message())
        } else {
            status
        }
    }

    pub fn cancel(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.cancelled.store(true, Ordering::Release);
            self.batches.close();
            if !self.terminal.is_finished() {
                handle.cancel();
            }
        }
    }

    /// A closed batch channel alone cannot distinguish success from a failed producer.
    pub async fn finish(mut self) -> Result<(), Status> {
        let result = (&mut self.terminal).await.map_err(err)?;
        self.handle = None;
        result
    }
}

impl Drop for RunningRead {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Keep `op` alive through the read. Dropping it signals cancellation to the producer.
pub async fn start_embedded(
    op: &Operation,
    sess: Arc<Sess>,
    db: Arc<Database>,
    mut q: Executable,
) -> Result<RunningRead, Status> {
    let cancelled = op.cancelled.clone();
    let (stream, sess, private, q) = spawn_blocking(move || {
        check_cancelled(&cancelled)?;
        check_guards(&q.guards).map_err(runtime)?;
        let private = if let Some(local) = q.import.take() {
            let private = db.session(SessionOptions::default()).map_err(err)?;
            import(&private, local, &cancelled).map_err(runtime)?;
            Some(private)
        } else {
            None
        };
        let engine = private.as_ref().unwrap_or(&sess.goose);
        check_cancelled(&cancelled)?;
        let stream = engine.query(&q.sql, &[]).map_err(|e| {
            // The native parser runs inside query(), before execution.
            let status = failure(&q, &e);
            if e.code == goose_dataframe::internal::ErrorCode::InvalidSql { status } else { runtime(status) }
        })?;
        if !stream.schema().fields.iter().map(|f| &f.data_type).eq(&q.physical) {
            return Err(runtime(runtime_error(
                &q,
                format!(
                    "unexpected physical types {:?}, expected {:?}",
                    stream.schema().fields.iter().map(|f| &f.data_type).collect::<Vec<_>>(),
                    q.physical
                ),
            )));
        }
        Ok((stream, sess, private, q))
    })
    .await
    .map_err(err)??;

    let query = Arc::new(q);
    let producer_query = query.clone();
    let handle = stream.cancel_handle();
    let (tx, batches) = mpsc::channel(2);
    let cancelled = op.cancelled.clone();
    let terminal = spawn_blocking(move || {
        // Retain the session and any imported table through the final pull.
        let _sessions = (sess, private);
        produce(stream, &producer_query, &cancelled, tx)
    });
    Ok(RunningRead { query, batches, handle: Some(handle), cancelled: op.cancelled.clone(), terminal })
}

fn produce(
    stream: goose_dataframe::QueryStream,
    q: &Executable,
    cancelled: &AtomicBool,
    tx: mpsc::Sender<Result<RecordBatch, Status>>,
) -> Result<(), Status> {
    check_cancelled(cancelled)?;
    let stream = stream.into_arrow_c_stream().map_err(|e| failure(q, &e))?;
    // SAFETY: GooseDB transfers one owned Arrow C stream with its release callback.
    let ffi: FFI_ArrowArrayStream = unsafe { std::mem::transmute(stream) };
    let reader = RecordBatchStreamReader::try_new(ffi).map_err(|e| arrow_failure(q, e))?;
    for batch in reader {
        check_cancelled(cancelled)?;
        let result = batch.map_err(|e| arrow_failure(q, e));
        let failure = result.as_ref().err().cloned();
        tx.blocking_send(result).map_err(|_| Status::cancelled("client disconnected"))?;
        if let Some(e) = failure {
            return Err(e);
        }
    }
    Ok(())
}

fn runtime_error(q: &Executable, detail: impl AsRef<str>) -> Status {
    if !q.has_scan {
        return SparkError::internal_error(detail.as_ref()).into_status();
    }
    // Even scans without file guards use U-scan-runtime for unknown failures.
    // A path that disappeared during binding or streaming takes precedence.
    check_guards(&q.guards).err().unwrap_or_else(|| unsupported("scan-runtime", detail.as_ref()))
}

pub(crate) fn failure(q: &Executable, error: &goose_dataframe::DataFrameError) -> Status {
    if error.code == goose_dataframe::internal::ErrorCode::TypeMismatch
        && let Some(status) = q.decode(&error.message)
    {
        return status;
    }
    if error.message.starts_with("SQL parse error: SQL nesting limit exceeded") {
        return unsupported("expansion", "emitted SQL exceeds parser depth");
    }
    runtime_error(q, &error.message)
}

pub(crate) fn arrow_failure(q: &Executable, error: arrow_schema::ArrowError) -> Status {
    // Only Arrow's producer diagnostic carries a GooseError report.
    // Panic text, SQL echoes and nested causes are never marker carriers.
    if let arrow_schema::ArrowError::CDataInterface(message) = &error
        && let Some(report) = message.strip_prefix(
            "Cannot get next batch from input stream. Error code: 5. Producer error: GooseError:",
        )
        && let Ok(report) = serde_json::from_str::<serde_json::Value>(report)
        && report["error_code"] == "type_mismatch"
        && report["category"] == "user"
        && let Some(message) = report["error"].as_str()
        && let Some(status) = q.decode(message)
    {
        return status;
    }
    runtime_error(q, error.to_string())
}

fn import(session: &goose_dataframe::Session, import: Import, cancelled: &AtomicBool) -> Result<(), Status> {
    let mut batches = vec![];
    let mut total = 0i64;
    let mut fields = import
        .fields
        .iter()
        .enumerate()
        .map(|(i, f)| Ok(Field::new(format!("v{i}"), types::to_arrow(&f.ty, "UTC")?, f.nullable)))
        .collect::<Result<Vec<_>, Status>>()?;
    fields.push(Field::new("__ord", ArrowType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    if let Some(data) = import.data {
        let mut input = StreamReader::try_new(std::io::Cursor::new(data), None).map_err(err)?;
        loop {
            check_cancelled(cancelled)?;
            let Some(batch) = input.next() else { break };
            let batch = batch.map_err(err)?;
            let mut cols = vec![];
            for (col, f) in batch.columns().iter().zip(schema.fields()) {
                check_cancelled(cancelled)?;
                // Normalize LargeList and FixedSizeList to the declared
                // Arrow List before checking lossy VARIANT inputs.
                let col = arrow_cast::cast(col, f.data_type()).map_err(err)?;
                // The importer is the first VARIANT encoder. Reject before
                // transferring even the first batch to the C stream.
                if let ArrowType::List(_) = col.data_type() {
                    for list in col.as_list::<i32>().iter().flatten() {
                        check_cancelled(cancelled)?;
                        let check = |v: f64| {
                            if !v.is_finite() {
                                Err(unsupported("nested-nonfinite", "nonfinite float in nested value"))
                            } else if v == 0.0 && v.is_sign_negative() {
                                Err(unsupported("signed-zero", "signed zero in nested value"))
                            } else {
                                Ok(())
                            }
                        };
                        match list.data_type() {
                            ArrowType::Float64 => list
                                .as_primitive::<arrow_array::types::Float64Type>()
                                .iter()
                                .flatten()
                                .try_for_each(check)?,
                            ArrowType::Float32 => list
                                .as_primitive::<arrow_array::types::Float32Type>()
                                .iter()
                                .flatten()
                                .map(f64::from)
                                .try_for_each(check)?,
                            _ => {}
                        }
                    }
                }
                cols.push(col);
            }
            let next = total + batch.num_rows() as i64;
            cols.push(Arc::new(Int64Array::from_iter_values(total..next)));
            total = next;
            batches.push(Ok(RecordBatch::try_new(schema.clone(), cols).map_err(err)?));
        }
    }
    check_cancelled(cancelled)?;
    if batches.is_empty() {
        batches.push(Ok(RecordBatch::new_empty(schema.clone())))
    }
    let ffi = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
    // SAFETY: both descriptors use the Arrow C stream ABI. Ownership transfers
    // to the private session, which also owns the registered memory table.
    let stream: goose_io::ArrowArrayStream = unsafe { std::mem::transmute(ffi) };
    unsafe { session.import_arrow_stream("__gc_local", stream) }.map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::test_server;
    use std::time::Duration;

    fn executable(op: &Operation, sql: &str) -> Executable {
        let plan = from_sql::parse_query(sql).unwrap();
        let read = analyze::analyze(plan, &op.conf, &EvidenceMap::new()).unwrap();
        emit::emit(read, "test".into()).unwrap()
    }

    #[test]
    fn cancelled_local_import_stops_before_batch_conversion() {
        let server = test_server();
        let sess = server.session("import").unwrap();
        let batch =
            RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from(vec![1])) as ArrayRef)]).unwrap();
        let data = ipc(&batch.schema(), &[batch.clone(), batch]).unwrap();
        let fields = vec![ir::Field { name: "x".into(), ty: ir::DataType::Long, nullable: false }];
        let local = Import { data: Some(data), fields };
        let error = import(&sess.goose, local, &AtomicBool::new(true)).unwrap_err();
        assert_eq!(error.code(), tonic::Code::Cancelled);
    }

    #[tokio::test]
    async fn disconnect_cancels_before_first_pull() {
        let server = test_server();
        let sess = server.session("disconnect").unwrap();
        for explicit in [false, true] {
            let mut query = sess.goose.query("SELECT * FROM range(1000)", &[]).unwrap();
            let op = Operation::snapshot(&sess).unwrap();
            let (tx, batches) = mpsc::channel(1);
            let mut running = RunningRead {
                query: Arc::new(executable(&op, "SELECT 1")),
                batches,
                cancelled: op.cancelled.clone(),
                handle: Some(query.cancel_handle()),
                terminal: tokio::spawn(std::future::pending()),
            };
            if explicit {
                running.cancel();
                running.cancel();
            }
            drop(running);
            assert!(tx.is_closed());
            assert!(op.cancelled.load(Ordering::Acquire));
            let Some(Err(error)) = query.next() else { panic!("query survived disconnect") };
            assert!(format!("{error:?}").to_lowercase().contains("cancel"), "{error:?}");
        }
    }

    #[tokio::test]
    async fn cancelling_a_finished_producer_does_not_interrupt_the_handle() {
        let server = test_server();
        let sess = server.session("finished").unwrap();
        let op = Operation::snapshot(&sess).unwrap();
        let mut query = sess.goose.query("SELECT 1", &[]).unwrap();
        let (tx, batches) = mpsc::channel(1);
        let mut running = RunningRead {
            query: Arc::new(executable(&op, "SELECT 1")),
            batches,
            cancelled: op.cancelled.clone(),
            handle: Some(query.cancel_handle()),
            terminal: tokio::spawn(async { Ok(()) }),
        };
        (&mut running.terminal).await.unwrap().unwrap();
        running.cancel();
        assert!(tx.is_closed());
        assert!(query.next().unwrap().is_ok());
    }

    #[tokio::test]
    async fn dropping_running_read_cancels_a_live_bounded_producer() {
        let server = test_server();
        let sess = server.session("drop").unwrap();
        let op = Operation::snapshot(&sess).unwrap();
        let q = executable(&op, "SELECT NULL AS n, id FROM range(1000000)");
        let mut running = start_embedded(&op, sess, server.db, q).await.unwrap();
        assert_eq!(running.batches.max_capacity(), 2);
        let batch = running.batches.recv().await.unwrap().unwrap();
        // An untyped Spark NULL still has its physical type on the backend channel.
        assert_eq!(batch.column(0).data_type(), &ArrowType::Int32);
        assert_eq!(running.schema().field(0).data_type(), &ArrowType::Null);
        assert!(!op.cancelled.load(Ordering::Acquire));
        let producer = running.terminal.abort_handle();
        drop(running);
        assert!(op.cancelled.load(Ordering::Acquire));
        tokio::time::timeout(Duration::from_secs(5), async {
            while !producer.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("producer did not exit after its receiver was dropped");
    }

    #[tokio::test]
    async fn consumer_preserves_refusals_and_classifies_internal_conversion_errors() {
        let server = test_server();
        let sess = server.session("conversion").unwrap();
        for (has_scan, condition) in [(false, "INTERNAL_ERROR"), (true, "U-scan-runtime")] {
            let op = Operation::snapshot(&sess).unwrap();
            let mut q = executable(&op, "SELECT 1");
            q.has_scan = has_scan;
            // Keep the native schema valid but make Spark batch construction fail.
            q.schema = Arc::new(Schema::empty());
            let running = start_embedded(&op, sess.clone(), server.db.clone(), q).await.unwrap();
            let refusal = unsupported("signed-zero", "negative zero");
            crate::errors::tests::assert_same_error(running.conversion_error(refusal.clone()), refusal);
            let status = read::stream_batches(running, None, |_| async {
                panic!("conversion failure must precede the first response")
            })
            .await
            .unwrap_err();
            assert!(status.message().contains(condition), "{status}");
            if has_scan {
                assert_eq!(status.metadata().get("goose-phase").unwrap(), "runtime");
            }
        }
    }

    #[tokio::test]
    async fn closed_batches_do_not_imply_a_successful_terminal_outcome() {
        let (tx, batches) = mpsc::channel(1);
        drop(tx);
        let op = Operation::new(HashMap::new()).unwrap();
        let running = RunningRead {
            query: Arc::new(executable(&op, "SELECT 1")),
            batches,
            cancelled: op.cancelled.clone(),
            handle: None,
            terminal: tokio::spawn(async { Err(Status::aborted("failed after EOF")) }),
        };
        let status = read::stream_batches(running, None, |_| async {
            panic!("no empty batch may precede a failed terminal outcome")
        })
        .await
        .unwrap_err();
        assert_eq!(status.code(), tonic::Code::Aborted);
        assert_eq!(status.message(), "failed after EOF");
    }

    #[test]
    fn analysis_uses_the_original_settings_and_query_instant() {
        let server = test_server();
        let sess = server.session("snapshot").unwrap();
        let op = Operation::snapshot(&sess).unwrap();
        sess.conf.lock().unwrap().insert("spark.sql.caseSensitive".into(), "true".into());
        let plan = from_sql::parse_query("SELECT current_timestamp()").unwrap();
        let bind = || analyze::analyze(plan.clone(), &op.conf, &EvidenceMap::new()).unwrap();
        assert_eq!(bind().rules.ctx.now, op.conf.now);
        assert_eq!(bind().plan, bind().plan);
        let changed = Operation::snapshot(&sess).unwrap();
        let error = analyze::analyze(plan, &changed.conf, &EvidenceMap::new()).err().unwrap();
        assert!(error.message().contains("[U-configuration]"));
    }
}
