//! Local footer discovery, direct Plan IR execution, and Arrow C streams.
use super::*;
use crate::errors::SparkError;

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
    _db: Arc<Database>,
    q: CompiledPlan,
) -> Result<RunningRead, Status> {
    let cancelled = op.cancelled.clone();
    if q.transport != Transport::Embedded {
        return Err(Status::internal("plan compiled for another transport"));
    }
    let (stream, sess, q) = spawn_blocking(move || {
        check_cancelled(&cancelled)?;
        check_guards(&q.guards).map_err(runtime)?;
        let engine = sess.goose.as_ref().ok_or_else(|| Status::internal("missing embedded session"))?;
        check_cancelled(&cancelled)?;
        let stream = engine.execute_plan(&q.envelope).map_err(|e| runtime(failure(&q, &e)))?;
        let empty_dummy = q.physical.is_empty()
            && matches!(
                stream.schema().fields.as_slice(),
                [f] if f.name == "_empty" && f.data_type == goose_dataframe::internal::DataType::Int32
            );
        if !empty_dummy && !stream.schema().fields.iter().map(|f| &f.data_type).eq(&q.physical) {
            return Err(runtime(runtime_error(
                &q,
                format!(
                    "unexpected physical types {:?}, expected {:?}",
                    stream.schema().fields.iter().map(|f| &f.data_type).collect::<Vec<_>>(),
                    q.physical
                ),
            )));
        }
        Ok((stream, sess, q))
    })
    .await
    .map_err(err)??;

    let query = Arc::new(q);
    let producer_query = query.clone();
    let handle = stream.cancel_handle();
    let (tx, batches) = mpsc::channel(2);
    let cancelled = op.cancelled.clone();
    let terminal = spawn_blocking(move || {
        // Retain the embedded session through the final pull.
        let _session = sess;
        produce(stream, producer_query, &cancelled, tx).map_err(runtime)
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
    q: Arc<CompiledPlan>,
    cancelled: &AtomicBool,
    tx: mpsc::Sender<Result<RecordBatch, Status>>,
) -> Result<(), Status> {
    check_cancelled(cancelled)?;
    // Export via GooseDB's zero-copy Arrow C stream ABI while capturing the exact
    // DataFrameError (including structured `error_report().user_error`) before IoError wrapping.
    let schema = stream.schema().clone();
    let variant_format = stream.variant_wire_format();
    let captured: Arc<Mutex<Option<Status>>> = Arc::default();
    let captured_err = Arc::clone(&captured);
    let query_snapshot = Arc::clone(&q);
    let batches = stream.filter_map(move |r| match r {
        Ok(batch) if batch.active_rows() == 0 => None,
        Ok(batch) => Some(Ok(batch)),
        Err(e) => {
            if let Ok(mut slot) = captured_err.lock() {
                *slot = Some(failure(&query_snapshot, &e));
            }
            let error = goose_io::IoError::new(e.code, e.message.clone());
            Some(Err(e.raise(error)))
        }
    });
    let stream = goose_io::arrow_ffi::export_arrow_stream_from_iter_with_options(
        schema,
        batches,
        variant_format,
    );
    // SAFETY: GooseDB transfers one owned Arrow C stream with its release callback.
    let ffi: FFI_ArrowArrayStream = unsafe { std::mem::transmute(stream) };
    let decode_err = |e: arrow_schema::ArrowError| {
        captured
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .unwrap_or_else(|| arrow_failure(&q, e))
    };
    let reader = RecordBatchStreamReader::try_new(ffi).map_err(decode_err)?;
    for batch in reader {
        check_cancelled(cancelled)?;
        let result = batch.map_err(decode_err);
        let failure = result.as_ref().err().cloned();
        tx.blocking_send(result).map_err(|_| Status::cancelled("client disconnected"))?;
        if let Some(e) = failure {
            return Err(e);
        }
    }
    Ok(())
}

pub(super) fn runtime_error(q: &CompiledPlan, detail: impl AsRef<str>) -> Status {
    if q.local_scans == 0 && q.remote_scans.is_empty() {
        return SparkError::internal_error(detail.as_ref()).into_status();
    }
    // Even scans without file guards use U-scan-runtime for unknown failures.
    // A path that disappeared during binding or streaming takes precedence.
    check_guards(&q.guards).err().unwrap_or_else(|| unsupported("scan-runtime", detail.as_ref()))
}

pub(crate) fn failure(q: &CompiledPlan, error: &goose_dataframe::DataFrameError) -> Status {
    let report = error.error_report();
    if let Some(detail) = &report.user_error {
        return user_error_status(detail, &report.message);
    }
    if report.code == goose_common::ErrorCode::InvalidSql
        && let Some(spark) = crate::errors::scalar_subquery_too_many_rows_if_match(&report.message)
    {
        return spark.into_status();
    }
    runtime_error(q, &report.message)
}

pub(crate) fn arrow_failure(q: &CompiledPlan, error: arrow_schema::ArrowError) -> Status {
    // Only Arrow's producer diagnostic carries a GooseError JSON report with structured user_error.
    if let arrow_schema::ArrowError::CDataInterface(message) = &error
        && let Some(report) = message.strip_prefix(
            "Cannot get next batch from input stream. Error code: 5. Producer error: GooseError:",
        )
        && let Ok(report) = serde_json::from_str::<serde_json::Value>(report)
    {
        if matches!(
            report["error_code"].as_str(),
            Some("user_error" | "division_by_zero" | "overflow" | "type_mismatch")
        ) && report["category"] == "user"
            && let Some(detail) = parse_user_error_detail(&report["user_error"])
        {
            return user_error_status(&detail, report["error"].as_str().unwrap_or(""));
        }
        if report["error_code"].as_str() == Some("invalid_sql")
            && let Some(msg) = report["error"].as_str()
            && let Some(spark) = crate::errors::scalar_subquery_too_many_rows_if_match(msg)
        {
            return spark.into_status();
        }
    }
    runtime_error(q, error.to_string())
}
