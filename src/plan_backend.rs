//! Unified Gate P0 `goose-plan` execution client supporting both Embedded
//! (`Session::execute_plan` + streaming `QueryStream::next_batch`) and Remote HTTP
//! (`POST /api/v1/plan` + Arrow IPC streaming / job mode fallback) backends.
//!
//! Both paths map structured GooseDB `user_error` metadata directly into the exact same
//! [`SparkError`] with zero SQL marker parsing.

#[cfg(test)]
mod calendar_interval_tests;
#[cfg(test)]
mod collation_tests;
#[cfg(test)]
mod complex_1a_tests;
#[cfg(test)]
mod complex_1b_tests;
#[cfg(test)]
mod complex_temporal_tests;
#[cfg(test)]
mod datetime_interval_tests;
#[cfg(test)]
mod gate_p1_tests;
#[cfg(test)]
mod gate_p2_tests;
#[cfg(test)]
mod gate_p3_tests;
#[cfg(test)]
mod hof_bind_tests;
#[cfg(test)]
mod interval_arith_tests;
#[cfg(test)]
mod interval_d1_tests;
#[cfg(test)]
mod json_temporal_tests;
#[cfg(test)]
mod json_window_tests;
#[cfg(test)]
mod temporal_wave0_tests;
#[cfg(test)]
mod time_e1_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timestamp_make_tests;
#[cfg(test)]
mod timestamp_nanos_tests;
#[cfg(test)]
mod tpch22_tests;
#[cfg(test)]
mod wave1_tests;
#[cfg(test)]
mod wave2_tests;
#[cfg(test)]
mod random_suite_tests;
#[cfg(test)]
mod wave3_tests;

use std::sync::Arc;
use std::time::Duration;

use arrow_array::RecordBatch;
use arrow_ipc::reader::StreamReader;
use goose_common::{ErrorCode, UserErrorDetail};
use goose_dataframe::{DataFrameError, Database, QueryStream, Session, SessionOptions};
use goose_plan::PlanEnvelope;
use reqwest::Client;
use serde_json::{Value, json};

use crate::errors::SparkError;
use crate::logical;
use crate::lower_plan::lower_read_to_plan;

const ARROW_STREAM_MEDIA: &str = "application/vnd.apache.arrow.stream";
const JOB_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Converts a GooseDB [`DataFrameError`] into [`SparkError`] using structured `user_error`
/// metadata when present (zero SQL marker parsing).
pub fn dataframe_error_to_spark(err: &DataFrameError) -> SparkError {
    let report = err.error_report();
    if let Some(detail) = &report.user_error {
        return SparkError::from_user_error(detail, &report.message);
    }
    if report.code == ErrorCode::InvalidSql
        && let Some(spark) = crate::errors::scalar_subquery_too_many_rows_if_match(&report.message)
    {
        return spark;
    }
    SparkError::internal_error(report.message)
}

/// Decodes a GooseDB HTTP JSON error body (`POST /api/v1/plan` or failed job JSON) into
/// [`SparkError`] using structured `user_error` metadata when present.
pub fn http_error_json_to_spark(body: &Value) -> SparkError {
    let user_err_val = body
        .pointer("/error/detail/user_error")
        .or_else(|| body.pointer("/error/user_error"))
        .or_else(|| body.pointer("/error_detail/user_error"))
        .or_else(|| body.pointer("/detail/user_error"))
        .or_else(|| body.pointer("/user_error"));

    let fallback_msg = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| body.get("error").and_then(Value::as_str))
        .or_else(|| body.get("message").and_then(Value::as_str))
        .unwrap_or("Coordinator plan execution failed");

    if let Some(val) = user_err_val
        && let Some(detail) = parse_user_error_detail_json(val)
    {
        return SparkError::from_user_error(&detail, fallback_msg);
    }
    let error_code = body
        .pointer("/error/code")
        .and_then(Value::as_str)
        .or_else(|| body.pointer("/error/error_code").and_then(Value::as_str))
        .or_else(|| body.get("error_code").and_then(Value::as_str));
    if error_code == Some("invalid_sql")
        && let Some(spark) = crate::errors::scalar_subquery_too_many_rows_if_match(fallback_msg)
    {
        return spark;
    }
    SparkError::internal_error(fallback_msg)
}

fn parse_user_error_detail_json(val: &Value) -> Option<UserErrorDetail> {
    let error_class = val.get("error_class")?.as_str()?.to_owned();
    let sqlstate = val
        .get("sqlstate")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let exception_kind = val
        .get("exception_kind")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut parameters = Vec::new();
    if let Some(obj) = val.get("parameters").and_then(Value::as_object) {
        for (k, v) in obj {
            let s = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            parameters.push((k.clone(), s));
        }
    }
    Some(UserErrorDetail {
        error_class,
        sqlstate,
        exception_kind,
        parameters,
    })
}

/// Streaming iterator over an embedded GooseDB [`QueryStream`] that converts each
/// [`goose_vector::RowVector`] batch incrementally into an Arrow [`RecordBatch`] without
/// materializing all rows inside GooseDB.
pub struct EmbeddedPlanStream {
    stream: QueryStream,
}

impl EmbeddedPlanStream {
    pub fn open(session: &Session, envelope: &PlanEnvelope) -> Result<Self, SparkError> {
        let stream = session
            .execute_plan(envelope)
            .map_err(|e| dataframe_error_to_spark(&e))?;
        Ok(Self { stream })
    }

    /// Pulls the next non-empty Arrow [`RecordBatch`] from GooseDB.
    pub fn next_batch(&mut self) -> Result<Option<RecordBatch>, SparkError> {
        loop {
            let Some(row_batch) = self
                .stream
                .next_batch()
                .map_err(|e| dataframe_error_to_spark(&e))?
            else {
                return Ok(None);
            };
            if row_batch.active_rows() == 0 {
                continue;
            }
            let ipc = goose_io::arrow_ipc::encode_batches_to_arrow_ipc_with_options(
                self.stream.schema(),
                &[row_batch],
                self.stream.variant_wire_format(),
            )
            .map_err(|e| SparkError::internal_error(format!("encode batch to Arrow IPC: {e}")))?;
            let mut reader = StreamReader::try_new(std::io::Cursor::new(ipc), None)
                .map_err(|e| SparkError::internal_error(format!("decode Arrow IPC stream: {e}")))?;
            if let Some(batch) = reader.next() {
                let batch = batch.map_err(|e| {
                    SparkError::internal_error(format!("read Arrow IPC batch: {e}"))
                })?;
                return Ok(Some(batch));
            }
        }
    }

    /// Drains all batches from this streaming query.
    pub fn collect(mut self) -> Result<Vec<RecordBatch>, SparkError> {
        let mut batches = Vec::new();
        while let Some(batch) = self.next_batch()? {
            batches.push(batch);
        }
        Ok(batches)
    }
}

/// Executes a [`PlanEnvelope`] on an embedded GooseDB [`Session`] using streaming
/// `QueryStream::next_batch()`.
pub fn execute_plan_embedded(
    session: &Session,
    envelope: &PlanEnvelope,
) -> Result<Vec<RecordBatch>, SparkError> {
    EmbeddedPlanStream::open(session, envelope)?.collect()
}

/// Metadata captured from a remote HTTP plan execution (used for observability and tests).
#[derive(Debug, Clone, Default)]
pub struct RemotePlanExecution {
    pub job_id: Option<String>,
    pub routing_mode: Option<String>,
    pub batches: Vec<RecordBatch>,
}

/// HTTP client executing [`PlanEnvelope`] directly against GooseDB Coordinator's
/// `POST /api/v1/plan` endpoint.
#[derive(Clone)]
pub struct RemotePlanClient {
    http: Client,
    base_url: String,
    timeout_ms: u64,
}

impl RemotePlanClient {
    pub fn new(base_url: impl Into<String>) -> Result<Self, SparkError> {
        let http = Client::builder()
            .no_proxy()
            .build()
            .map_err(|e| SparkError::internal_error(format!("init HTTP client: {e}")))?;
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        Ok(Self {
            http,
            base_url,
            timeout_ms: 30_000,
        })
    }

    #[allow(dead_code)]
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Submits `envelope` via `POST /api/v1/plan` requesting direct Arrow IPC streaming,
    /// transparently falling back to job polling (`/api/v1/jobs/{id}/results`) on `202`.
    pub async fn execute_plan(
        &self,
        envelope: &PlanEnvelope,
    ) -> Result<RemotePlanExecution, SparkError> {
        let body = json!({
            "plan": envelope,
            "timeout_ms": self.timeout_ms,
        });
        let resp = self
            .http
            .post(format!("{}/api/v1/plan", self.base_url))
            .header("Accept", ARROW_STREAM_MEDIA)
            .json(&body)
            .send()
            .await
            .map_err(|e| SparkError::internal_error(format!("HTTP POST /api/v1/plan failed: {e}")))?;

        let status = resp.status();
        let job_id = resp
            .headers()
            .get("x-goose-job-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| SparkError::internal_error(format!("read plan response body: {e}")))?;

        if status.is_success() && content_type.starts_with(ARROW_STREAM_MEDIA) {
            let batches = decode_arrow_ipc_stream(&bytes)?;
            return Ok(RemotePlanExecution {
                job_id,
                routing_mode: None,
                batches,
            });
        }

        let json_body: Value = serde_json::from_slice(&bytes).map_err(|e| {
            SparkError::internal_error(format!(
                "unexpected response (HTTP {}): {e}",
                status.as_u16()
            ))
        })?;

        if !status.is_success() {
            return Err(http_error_json_to_spark(&json_body));
        }

        // Job-mode JSON response (200 or 202): poll until terminal, then fetch Arrow results.
        self.finish_job(json_body).await
    }

    /// Submits `envelope` explicitly in JSON job mode (`POST /api/v1/plan` ->
    /// `GET /api/v1/jobs/{id}/results`), returning both job metadata (including `routing_mode`)
    /// and decoded Arrow batches.
    pub async fn execute_plan_job_mode(
        &self,
        envelope: &PlanEnvelope,
    ) -> Result<RemotePlanExecution, SparkError> {
        let body = json!({
            "plan": envelope,
            "wait_ms": self.timeout_ms,
            "timeout_ms": self.timeout_ms,
        });
        let resp = self
            .http
            .post(format!("{}/api/v1/plan", self.base_url))
            .header("Accept", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| SparkError::internal_error(format!("HTTP POST /api/v1/plan failed: {e}")))?;

        let status = resp.status();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| SparkError::internal_error(format!("read job response body: {e}")))?;
        let json_body: Value = serde_json::from_slice(&bytes).map_err(|e| {
            SparkError::internal_error(format!(
                "invalid job JSON (HTTP {}): {e}",
                status.as_u16()
            ))
        })?;

        if !status.is_success() {
            return Err(http_error_json_to_spark(&json_body));
        }

        self.finish_job(json_body).await
    }

    async fn finish_job(&self, mut record: Value) -> Result<RemotePlanExecution, SparkError> {
        let job_id = record
            .get("job_id")
            .and_then(Value::as_str)
            .ok_or_else(|| SparkError::internal_error("job response missing job_id"))?
            .to_owned();

        loop {
            let state = record
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("UNKNOWN");
            match state {
                "SUCCEEDED" => break,
                "FAILED" | "CANCELLED" => {
                    return Err(http_error_json_to_spark(&record));
                }
                _ => {
                    tokio::time::sleep(JOB_POLL_INTERVAL).await;
                    let poll = self
                        .http
                        .get(format!("{}/api/v1/jobs/{job_id}", self.base_url))
                        .header("Accept", "application/json")
                        .send()
                        .await
                        .map_err(|e| {
                            SparkError::internal_error(format!("poll job {job_id} failed: {e}"))
                        })?;
                    let status = poll.status();
                    let body = poll.bytes().await.map_err(|e| {
                        SparkError::internal_error(format!("read poll response failed: {e}"))
                    })?;
                    record = serde_json::from_slice(&body).map_err(|e| {
                        SparkError::internal_error(format!(
                            "invalid poll JSON (HTTP {}): {e}",
                            status.as_u16()
                        ))
                    })?;
                    if !status.is_success() {
                        return Err(http_error_json_to_spark(&record));
                    }
                }
            }
        }

        let routing_mode = record
            .get("routing_mode")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let results = self
            .http
            .get(format!("{}/api/v1/jobs/{job_id}/results", self.base_url))
            .header("Accept", ARROW_STREAM_MEDIA)
            .send()
            .await
            .map_err(|e| {
                SparkError::internal_error(format!("fetch job {job_id} results failed: {e}"))
            })?;
        let status = results.status();
        let bytes = results.bytes().await.map_err(|e| {
            SparkError::internal_error(format!("read job {job_id} results failed: {e}"))
        })?;
        if !status.is_success() {
            let err_json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            return Err(http_error_json_to_spark(&err_json));
        }
        let batches = decode_arrow_ipc_stream(&bytes)?;
        Ok(RemotePlanExecution {
            job_id: Some(job_id),
            routing_mode,
            batches,
        })
    }
}

fn decode_arrow_ipc_stream(bytes: &[u8]) -> Result<Vec<RecordBatch>, SparkError> {
    let reader = StreamReader::try_new(std::io::Cursor::new(bytes), None)
        .map_err(|e| SparkError::internal_error(format!("decode Arrow IPC stream: {e}")))?;
    let mut batches = Vec::new();
    for batch in reader {
        let batch = batch
            .map_err(|e| SparkError::internal_error(format!("read Arrow IPC batch: {e}")))?;
        if batch.num_rows() > 0 {
            batches.push(batch);
        }
    }
    Ok(batches)
}

/// Unified Gate P0 execution backend supporting both Embedded and Remote HTTP Coordinator paths.
#[derive(Clone)]
pub enum PlanBackend {
    Embedded(Arc<Database>),
    Remote(RemotePlanClient),
}

impl PlanBackend {
    /// Lowers a resolved [`logical::Read`] directly to [`PlanEnvelope`] and executes it.
    pub async fn execute_read(&self, read: &logical::Read) -> Result<Vec<RecordBatch>, SparkError> {
        let envelope = lower_read_to_plan(read)?;
        self.execute_envelope(&envelope).await
    }

    /// Executes an already-lowered [`PlanEnvelope`] on either Embedded or Remote HTTP.
    pub async fn execute_envelope(
        &self,
        envelope: &PlanEnvelope,
    ) -> Result<Vec<RecordBatch>, SparkError> {
        match self {
            Self::Embedded(db) => {
                let db = Arc::clone(db);
                let env = envelope.clone();
                tokio::task::spawn_blocking(move || {
                    let session = db
                        .session(SessionOptions::new())
                        .map_err(|e| dataframe_error_to_spark(&e))?;
                    execute_plan_embedded(&session, &env)
                })
                .await
                .map_err(|e| SparkError::internal_error(format!("embedded task join failed: {e}")))?
            }
            Self::Remote(client) => client.execute_plan(envelope).await.map(|r| r.batches),
        }
    }
}
