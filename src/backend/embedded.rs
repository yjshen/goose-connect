//! Local footer discovery, private imports and Arrow C streams.
use super::*;
use crate::errors::SparkError;
use arrow_array::RecordBatchIterator;

pub async fn discover_embedded(op: &Operation, requests: Requests) -> EvidenceMap {
    let started = std::time::Instant::now();
    let mut leaf_count = 0;
    let mut evidence = EvidenceMap::with_capacity(requests.len());
    // One job per distinct footer request. The blocking pool bounds active jobs,
    // but there is no additional per-operation limit on queued requests.
    let mut jobs = vec![];
    for (key, request) in requests {
        leaf_count += request.leaf_count;
        let result = match request.discovery {
            Err(e) => Err(e),
            Ok(Discovery::None) => Ok(Evidence::None),
            Ok(Discovery::Schema(RemoteRequest::Named { snapshot_id: None, .. })) => {
                Err(unsupported("source", "catalog"))
            }
            Ok(Discovery::Schema(
                RemoteRequest::Named { snapshot_id: Some(_), .. } | RemoteRequest::Uri { .. },
            )) => Err(unsupported("source", "Iceberg requires a remote Coordinator")),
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
    let unique_targets = jobs.len();
    for (key, job) in jobs {
        evidence.insert(key, job.await.map_err(err).and_then(|result| result));
    }
    logging::discovery_finished(unique_targets, leaf_count, started.elapsed());
    evidence
}

fn check_guards(guards: &[ExecutionGuard]) -> Result<(), Status> {
    for guard in guards {
        match guard {
            ExecutionGuard::LocalFileFingerprint(file) => file.check()?,
            ExecutionGuard::RemoteSchema(_) => {
                return Err(unsupported("source", "remote schema guard on Embedded"));
            }
        }
    }
    Ok(())
}

/// Keep `op` alive through the read. Dropping it signals cancellation to the producer.
pub async fn start_embedded(
    op: &Operation,
    sess: Arc<Sess>,
    db: Arc<Database>,
    mut q: Executable,
) -> Result<RunningRead, Status> {
    let cancelled = op.cancelled.clone();
    if q.transport != emit::Transport::Embedded {
        return Err(Status::internal("executable emitted for another transport"));
    }
    let (stream, sess, private, q) = spawn_blocking(move || {
        check_cancelled(&cancelled)?;
        check_guards(&q.guards).map_err(runtime)?;
        let private = if !q.imports.is_empty() {
            let private = db.session(SessionOptions::default()).map_err(err)?;
            for (i, local) in q.imports.drain(..).enumerate() {
                let name = emit::embedded_alias(&q.nonce, logical::ImportId(i));
                import(&private, &name, local, &cancelled).map_err(runtime)?;
            }
            Some(private)
        } else {
            None
        };
        let engine = private
            .as_ref()
            .or(sess.goose.as_ref())
            .ok_or_else(|| Status::internal("missing embedded session"))?;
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
        produce(stream, &producer_query, &cancelled, tx).map_err(runtime)
    });
    Ok(RunningRead {
        query,
        batches,
        handle: Some(CancelAction::Embedded(handle)),
        cancelled: op.cancelled.clone(),
        terminal,
    })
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

pub(super) fn runtime_error(q: &Executable, detail: impl AsRef<str>) -> Status {
    if q.local_scans == 0 && q.remote_sites.is_empty() {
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

pub(super) fn import(
    session: &goose_dataframe::Session,
    alias: &str,
    import: Import,
    cancelled: &AtomicBool,
) -> Result<(), Status> {
    let (schema, batches) = normalize(import, cancelled)?;
    let ffi =
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches.into_iter().map(Ok), schema)));
    // SAFETY: both descriptors use the Arrow C stream ABI. Ownership transfers
    // to the private session, which also owns the registered memory table.
    let stream: goose_io::ArrowArrayStream = unsafe { std::mem::transmute(ffi) };
    unsafe { session.import_arrow_stream(alias, stream) }.map_err(err)
}
