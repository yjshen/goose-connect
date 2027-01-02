//! Closed execution boundary shared by AnalyzePlan and ExecutePlan.
mod embedded;
mod remote;
#[cfg(test)]
mod tests;

use super::*;
use crate::{
    files::{LocalFile, ParquetEvidence},
    logical::{Import, Snapshot},
    lower_plan::CompiledPlan,
    reject::runtime,
    sources::{EvidenceMap, RemoteRequest, RemoteTarget, Requests},
};
use arrow_array::Int64Array;
use std::sync::atomic::AtomicBool;
use tokio::{
    sync::mpsc,
    task::{JoinHandle, spawn_blocking},
};
use tokio_util::sync::CancellationToken;

#[cfg(test)]
pub(crate) use embedded::{arrow_failure, discover_embedded};
pub use crate::lower_plan::Transport;
pub use remote::{CoordinatorClient, CoordinatorConfig};

#[derive(Clone)]
pub enum GooseBackend {
    Embedded(Arc<Database>),
    Remote(Arc<CoordinatorClient>),
}

impl GooseBackend {
    pub fn compile(&self, read: logical::Read, cancelled: &AtomicBool) -> Result<CompiledPlan, Status> {
        match self {
            GooseBackend::Embedded(_) => lower_plan::compile_embedded(read, cancelled),
            GooseBackend::Remote(client) => client.compile(read, cancelled),
        }
    }

    pub async fn discover(&self, op: &Operation, requests: Requests) -> EvidenceMap {
        match self {
            Self::Embedded(_) => embedded::discover_embedded(op, requests).await,
            Self::Remote(client) => client.discover(op, requests).await,
        }
    }

    /// Keep the operation alive through the final pull.
    pub async fn start(&self, op: &Operation, sess: Arc<Sess>, q: CompiledPlan) -> Result<RunningRead, Status> {
        match self {
            Self::Embedded(db) => embedded::start_embedded(op, sess, db.clone(), q).await,
            Self::Remote(client) => client.start(op, q).await,
        }
    }
}

// Placement can erase an empty import entirely. Check source capabilities
// while the original declared types are still available to both RPCs.
pub(crate) fn validate_import(backend: &GooseBackend, import: &Import) -> Result<(), Status> {
    match backend {
        GooseBackend::Embedded(_) => Ok(()),
        GooseBackend::Remote(_) => remote::validate_import(import),
    }
}

pub struct Operation {
    pub conf: Arc<Snapshot>,
    pub views: Arc<HashMap<String, TempView>>,
    // File discovery and normalization poll the flag. The token also wakes
    // async requests when no bytes or status updates are arriving.
    pub(crate) cancelled: Arc<AtomicBool>,
    remote_cancel: CancellationToken,
}

impl Operation {
    pub fn new(settings: HashMap<String, String>) -> Result<Self, Status> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| Status::internal("clock before epoch"))?
            .as_micros() as i64;
        Ok(Self {
            conf: Arc::new(Snapshot { settings, now }),
            views: Arc::default(),
            cancelled: Arc::default(),
            remote_cancel: CancellationToken::new(),
        })
    }

    pub fn snapshot(sess: &Sess) -> Result<Self, Status> {
        let settings = sess.conf.lock().map_err(err)?.clone();
        let views = sess.views.lock().map_err(err)?.clone();
        let mut op = Self::new(settings)?;
        op.views = Arc::new(views);
        Ok(op)
    }
}

impl Drop for Operation {
    fn drop(&mut self) {
        // A disconnected RPC can also be dropped during blocking discovery or startup.
        self.cancelled.store(true, Ordering::Release);
        self.remote_cancel.cancel();
    }
}

#[derive(Debug)]
pub enum Discovery {
    Schema(RemoteRequest),
    LocalParquetFooters(Arc<ir::RawScan>),
    None,
}

#[derive(Clone, Debug)]
pub enum Evidence {
    RemoteSchema(RemoteSchemaGuard),
    LocalParquetFooters(Arc<ParquetEvidence>),
    None,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RemoteSchemaGuard {
    pub request: RemoteRequest,
    pub target: RemoteTarget,
    pub fields: Arc<[ir::Field]>,
    base_url: String,
    owner: Option<String>,
}

#[cfg(test)]
impl RemoteSchemaGuard {
    pub(crate) fn for_test(
        request: RemoteRequest,
        target: RemoteTarget,
        fields: Vec<ir::Field>,
    ) -> Self {
        Self {
            request,
            target,
            fields: fields.into(),
            base_url: String::new(),
            owner: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionGuard {
    RemoteSchema(RemoteSchemaGuard),
    LocalFileFingerprint(LocalFile),
}

pub(crate) fn check_cancelled(cancelled: &AtomicBool) -> Result<(), Status> {
    if cancelled.load(Ordering::Acquire) {
        return Err(Status::cancelled("client disconnected"));
    }
    Ok(())
}

/// Converts a structured GooseDB [`goose_common::UserErrorDetail`] into a gRPC [`Status`].
/// Runtime refusal classes (`U-*`) preserve `UNIMPLEMENTED` rejection identity; all other
/// Spark error classes map losslessly through [`errors::SparkError::from_user_error`].
pub(crate) fn user_error_status(detail: &goose_common::UserErrorDetail, fallback_message: &str) -> Status {
    errors::SparkError::from_user_error(detail, fallback_message).into_status()
}

/// Parses and validates a structured `user_error` JSON object from either an embedded
/// Arrow C stream `GooseError:` report or a Coordinator HTTP error envelope.
pub(crate) fn parse_user_error_detail(val: &serde_json::Value) -> Option<goose_common::UserErrorDetail> {
    let obj = val.as_object()?;
    let error_class = obj.get("error_class")?.as_str()?.to_owned();
    let sqlstate = match obj.get("sqlstate") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(_) => return None,
    };
    let exception_kind = match obj.get("exception_kind") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(_) => return None,
    };
    // Allow empty error_class only when an explicit exception_kind (e.g. PlainArithmeticException) is present.
    if error_class.is_empty() && exception_kind.is_none() {
        return None;
    }
    let mut parameters = Vec::new();
    match obj.get("parameters") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Object(map)) => {
            for (k, v) in map {
                let s = v.as_str()?.to_owned();
                parameters.push((k.clone(), s));
            }
        }
        Some(_) => return None,
    }
    let detail = goose_common::UserErrorDetail {
        error_class,
        sqlstate,
        exception_kind,
        parameters,
    };
    detail.validate().ok()?;
    Some(detail)
}

enum CancelAction {
    Embedded(goose_dataframe::QueryCancelHandle),
    Remote(CancellationToken),
}

pub struct RunningRead {
    query: Arc<CompiledPlan>,
    pub batches: mpsc::Receiver<Result<RecordBatch, Status>>,
    cancelled: Arc<AtomicBool>,
    handle: Option<CancelAction>,
    terminal: JoinHandle<Result<(), Status>>,
}

impl RunningRead {
    pub fn schema(&self) -> &SchemaRef {
        &self.query.schema
    }

    pub fn output_fields(&self) -> &[ir::Field] {
        &self.query.output_fields
    }

    pub fn conversion_error(&self, status: Status) -> Status {
        // A status with details is already a structured Spark error (the Arrow
        // `DATETIME_OVERFLOW` of a calendar interval) and passes through unchanged.
        if status.code() == tonic::Code::Internal && status.details().is_empty() {
            match self.handle {
                Some(CancelAction::Remote(_)) => {
                    errors::SparkError::internal_error("Coordinator output conversion failed").into_status()
                }
                Some(CancelAction::Embedded(_)) | None => {
                    embedded::runtime_error(&self.query, status.message())
                }
            }
        } else {
            status
        }
    }

    pub fn cancel(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.cancelled.store(true, Ordering::Release);
            self.batches.close();
            if !self.terminal.is_finished() {
                match handle {
                    CancelAction::Embedded(handle) => handle.cancel(),
                    CancelAction::Remote(token) => token.cancel(),
                }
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

/// Both transports use the same physical columns, timezone and global row ordinal.
pub(crate) fn import_schema(import: &Import) -> Result<SchemaRef, Status> {
    let mut fields = import
        .fields
        .iter()
        .enumerate()
        .map(|(i, f)| Ok(Field::new(format!("v{i}"), types::to_arrow(&f.ty, "UTC")?, f.nullable)))
        .collect::<Result<Vec<_>, Status>>()?;
    fields.push(Field::new("__ord", ArrowType::Int64, false));
    Ok(Arc::new(Schema::new(fields)))
}

pub(crate) fn normalize_batch(
    batch: &RecordBatch,
    schema: &SchemaRef,
    total: i64,
    cancelled: &AtomicBool,
) -> Result<RecordBatch, Status> {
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
    RecordBatch::try_new(schema.clone(), cols).map_err(err)
}
