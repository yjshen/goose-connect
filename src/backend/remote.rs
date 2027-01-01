//! One single-consumer Coordinator job per read via `POST /api/v1/plan`.
//! No untrusted response bodies are included in diagnostics, except verified
//! structured `user_error` metadata and attributed missing-table diagnostics.
mod arrow;
mod catalog;
mod local;
#[cfg(test)]
mod tests;

use super::*;
use crate::errors::SparkError;
use reqwest::{Client, Method, RequestBuilder, Response, Url, header};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::{Instant, timeout, timeout_at};

const ARROW: &str = "application/vnd.apache.arrow.stream";
const OWNER: &str = "x-goose-coordinator-id";
const MIN_POLL: Duration = Duration::from_millis(25);
// Stock GooseDB's Arrow IPC batch limit. Also bound each whole local upload to this many rows.
const MAX_ROWS: usize = 4_194_304;

pub struct CoordinatorConfig {
    base_url: Url,
    catalog: catalog::Catalog,
    bearer_token: Option<header::HeaderValue>,
    timeout_ms: u64,
}

impl CoordinatorConfig {
    pub fn from_env() -> Result<Option<Self>, String> {
        fn setting(name: &str) -> Result<Option<String>, String> {
            std::env::var_os(name).map(|v| v.into_string().map_err(|_| format!("invalid {name}"))).transpose()
        }
        let Some(url) = setting("GOOSE_CONNECT_COORDINATOR_URL")? else {
            return Ok(None);
        };
        let mut config = Self::parse(
            &url,
            setting("GOOSE_CONNECT_TOKEN")?,
            setting("GOOSE_CONNECT_TIMEOUT_MS")?.as_deref(),
        )?;
        config.catalog = catalog::Catalog::parse(
            setting("GOOSE_CONNECT_CATALOG_MAP")?.as_deref(),
            setting("GOOSE_CONNECT_ICEBERG_URI_ALLOWLIST")?.as_deref(),
        )?;
        Ok(Some(config))
    }

    fn parse(url: &str, token: Option<String>, timeout: Option<&str>) -> Result<Self, &'static str> {
        let invalid = "GOOSE_CONNECT_COORDINATOR_URL must be an HTTP(S) base URL without credentials, query or fragment";
        let mut base_url = Url::parse(url).map_err(|_| invalid)?;
        if !url.split_once("://").is_some_and(|(_, rest)| !rest.starts_with('/'))
            || url.contains('\\')
            || !matches!(base_url.scheme(), "http" | "https")
            || !base_url.has_host()
            || !base_url.username().is_empty()
            || base_url.password().is_some()
            || base_url.query().is_some()
            || base_url.fragment().is_some()
            || url.chars().any(char::is_whitespace)
        {
            return Err(invalid);
        }
        base_url.path_segments_mut().map_err(|_| invalid)?.pop_if_empty().extend(["api", "v1", ""]);
        let timeout_ms = timeout
            .unwrap_or("30000")
            .parse::<u64>()
            .ok()
            .filter(|&n| {
                n > 0
                    && n <= i64::MAX as u64
                    && Instant::now().checked_add(Duration::from_millis(n)).is_some()
            })
            .ok_or("GOOSE_CONNECT_TIMEOUT_MS must be a positive finite millisecond count")?;
        let bearer_token = token
            .map(|token| {
                if token.is_empty() || !token.bytes().all(|b| b.is_ascii_graphic()) {
                    return Err("invalid GOOSE_CONNECT_TOKEN");
                }
                let mut value = header::HeaderValue::from_str(&format!("Bearer {token}"))
                    .map_err(|_| "invalid GOOSE_CONNECT_TOKEN")?;
                value.set_sensitive(true);
                Ok(value)
            })
            .transpose()?;
        if bearer_token.is_some()
            && base_url.scheme() == "http"
            && !matches!(base_url.host_str(), Some("127.0.0.1" | "[::1]" | "localhost"))
        {
            return Err("GOOSE_CONNECT_TOKEN requires HTTPS outside loopback");
        }
        Ok(Self {
            base_url,
            catalog: catalog::Catalog::parse(None, None)?,
            bearer_token,
            timeout_ms,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(url: &str, catalog_map: Option<&str>) -> Result<Self, &'static str> {
        let mut cfg = Self::parse(url, None, Some("60000"))?;
        cfg.catalog = catalog::Catalog::parse(catalog_map, None)?;
        Ok(cfg)
    }
}

// Resolve a structured missing-table diagnostic against the original Spark request
// only after the call or job has finished.
#[derive(Debug)]
enum RunError {
    TableNotFound(Option<String>),
    Status(Status),
}

impl From<Status> for RunError {
    fn from(status: Status) -> Self {
        Self::Status(status)
    }
}

impl RunError {
    // A describe call reads exactly one target, so the missing relation is its request.
    fn probe_status(&self, source: &RemoteRequest) -> Status {
        match self {
            Self::TableNotFound(_) => source.table_not_found(),
            Self::Status(status) => status.clone(),
        }
    }

    // A single-scan plan always names its only remote target. Otherwise match the
    // structured `"Table '{name}' not found"` target name against `q.remote_scans`
    // and require every matching scan to resolve to the same Spark request.
    fn execute_status(&self, q: &CompiledPlan) -> Status {
        let missing_name = match self {
            Self::TableNotFound(name) => name.as_deref(),
            Self::Status(status) => return status.clone(),
        };
        let unattributable = || {
            SparkError::internal_error("Coordinator reported an unattributable missing table").into_status()
        };
        let guard_request = |scan: &crate::lower_plan::RemoteScanRef| match q.guards.get(scan.guard_index) {
            Some(ExecutionGuard::RemoteSchema(guard)) => Some(&guard.request),
            _ => None,
        };
        match (q.remote_scans.as_slice(), missing_name) {
            ([only], _) => {
                guard_request(only).map(RemoteRequest::table_not_found).unwrap_or_else(unattributable)
            }
            (scans, Some(name)) => {
                let mut matched: Option<&RemoteRequest> = None;
                for scan in scans.iter().filter(|s| s.table_name == name) {
                    let Some(req) = guard_request(scan) else {
                        return unattributable();
                    };
                    match matched {
                        None => matched = Some(req),
                        Some(prev) if prev == req => {}
                        Some(_) => return unattributable(),
                    }
                }
                matched.map(RemoteRequest::table_not_found).unwrap_or_else(unattributable)
            }
            (_, None) => unattributable(),
        }
    }
}

pub(super) fn validate_import(import: &Import) -> Result<(), Status> {
    local::input(import).map(|_| ())
}

pub struct CoordinatorClient {
    config: CoordinatorConfig,
    http: Client,
    #[cfg(test)]
    transport: Option<Box<dyn Fn(reqwest::Request) -> tests::Reply + Send + Sync>>,
}

impl CoordinatorClient {
    pub fn new(config: CoordinatorConfig) -> Result<Self, &'static str> {
        // Neither submitting a job nor attaching its result is replayable.
        let http = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| "cannot initialize Coordinator HTTP client")?;
        Ok(Self {
            config,
            http,
            #[cfg(test)]
            transport: None,
        })
    }

    pub(crate) fn compile(
        &self,
        read: logical::Read,
        cancelled: &AtomicBool,
    ) -> Result<CompiledPlan, Status> {
        lower_plan::compile(read, Transport::Remote, cancelled)
    }

    pub(super) async fn start(
        self: &Arc<Self>,
        op: &Operation,
        mut q: CompiledPlan,
    ) -> Result<RunningRead, Status> {
        if q.transport != Transport::Remote {
            return Err(Status::internal("plan compiled for another transport"));
        }
        let owner = self.guard(&q)?;
        check_cancelled(&op.cancelled)?;
        let deadline = Instant::now() + Duration::from_millis(self.config.timeout_ms);
        let pending = std::mem::take(&mut q.pending_uploads);
        let uploads = if !pending.is_empty() {
            let flag = op.cancelled.clone();
            let prepared = spawn_blocking(move || {
                pending
                    .into_iter()
                    .map(|(scan_id, import)| Ok((scan_id, local::prepare(import, &flag)?)))
                    .collect::<Result<Vec<_>, Status>>()
            });
            timeout_at(deadline, prepared).await.map_err(|_| deadline_error())?.map_err(err)??
        } else {
            Vec::new()
        };
        let query = Arc::new(q);
        let (tx, batches) = mpsc::channel(2);
        let client = self.clone();
        let cancel = op.remote_cancel.child_token();
        let token = cancel.clone();
        let run_query = Arc::clone(&query);
        let sites = Arc::clone(&query);
        let terminal = tokio::spawn(async move {
            client
                .run(run_query, tx, owner, uploads, token, deadline)
                .await
                .map(|_| ())
                .map_err(|e| e.execute_status(&sites))
        });
        Ok(RunningRead {
            query,
            batches,
            cancelled: op.cancelled.clone(),
            handle: Some(CancelAction::Remote(cancel)),
            terminal,
        })
    }

    fn request(&self, method: Method, path: &str, owner: Option<&str>) -> Result<RequestBuilder, Status> {
        let url = self.config.base_url.join(path).map_err(|_| protocol())?;
        let mut req = self.http.request(method, url);
        if let Some(token) = &self.config.bearer_token {
            req = req.header(header::AUTHORIZATION, token.clone());
        }
        if let Some(id) = owner {
            req = req.header(OWNER, id);
        }
        Ok(req)
    }

    async fn send(&self, request: RequestBuilder) -> Result<Response, Status> {
        #[cfg(test)]
        if let Some(send) = &self.transport {
            return Ok(send(request.build().map_err(transport)?).await);
        }
        request.send().await.map_err(transport)
    }

    async fn run(
        self: Arc<Self>,
        query: Arc<CompiledPlan>,
        tx: mpsc::Sender<Result<RecordBatch, Status>>,
        owner: Option<String>,
        uploads: Vec<(u32, local::Upload)>,
        token: CancellationToken,
        deadline: Instant,
    ) -> Result<(SchemaRef, Value), RunError> {
        // The task owns cleanup even if the RPC drops its JoinHandle during submission.
        let started = Instant::now();
        let mut resources = Resources::default();
        let outcome = tokio::select! {
            biased;
            _ = token.cancelled() => Err(Status::cancelled("client disconnected").into()),
            _ = tokio::time::sleep_until(deadline) => Err(deadline_error().into()),
            result = self.submit(&query, &tx, owner.as_deref(), uploads, &mut resources, &token) => result,
        };
        // Wake a decoder blocked on a full batch queue after a deadline.
        let cancelled = token.is_cancelled();
        token.cancel();
        let code = match &outcome {
            Ok(_) => tonic::Code::Ok,
            Err(RunError::Status(status)) => status.code(),
            Err(RunError::TableNotFound(_)) => tonic::Code::NotFound,
        };
        log::debug!(target: "goose_connect", routing_mode = resources.routing_mode.unwrap_or("unknown"),
            elapsed_ms = started.elapsed().as_millis(), status_code = code as i32; "remote_job_finished");
        if resources.job.is_some() || resources.submission.is_some() {
            tokio::spawn(self.cleanup(resources));
        } else if !resources.uploads.is_empty() {
            // Normally wait for DELETE, but leave time for the terminal RPC response.
            // Hand off the same future on timeout, without replaying the request.
            let remaining = deadline.saturating_duration_since(Instant::now());
            let budget = (remaining / 2).min(Duration::from_secs(2));
            let mut cleanup = Box::pin(self.cleanup(resources));
            if cancelled || budget < Duration::from_millis(25) || timeout(budget, &mut cleanup).await.is_err()
            {
                tokio::spawn(cleanup);
            }
        }
        outcome
    }

    async fn submit(
        self: &Arc<Self>,
        query: &Arc<CompiledPlan>,
        tx: &mpsc::Sender<Result<RecordBatch, Status>>,
        owner_hint: Option<&str>,
        uploads: Vec<(u32, local::Upload)>,
        resources: &mut Resources,
        token: &CancellationToken,
    ) -> Result<(SchemaRef, Value), RunError> {
        let mut patched_envelope = if uploads.is_empty() { None } else { Some(query.envelope.clone()) };
        for (scan_id, upload) in uploads {
            let envelope = patched_envelope.as_mut().expect("patched envelope");
            if (scan_id as usize) >= envelope.scans.len() {
                return Err(Status::internal("invalid upload scan_id").into());
            }
            let pinned_owner = resources.uploads.first().and_then(|u| u.owner.clone());
            let req = self
                .request(Method::POST, "uploads?format=arrow", pinned_owner.as_deref())?
                .header(header::CONTENT_TYPE, ARROW)
                .header(header::CONTENT_LENGTH, upload.bytes.len())
                .header("x-content-sha256", &upload.digest);
            let size = upload.bytes.len();
            let response = self.send(req.body(upload.bytes)).await?;
            if response.status().as_u16() != 201 {
                return Err(http_error(response.status().as_u16()).into());
            }
            let receipt = json_body(response).await?;
            let input = Resource::parse(&receipt, "upload_id")?;
            let upload_id = input.id.clone();
            let upload_owner = input.owner.clone();
            resources.uploads.push(input);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|_| Status::internal("clock before epoch"))?;
            if receipt["bytes"].as_u64() != Some(size as u64)
                || receipt["sha256"] != upload.digest
                || receipt["format"] != "arrow"
                || !receipt["expires_at_ms"].as_u64().is_some_and(|n| u128::from(n) > now.as_millis())
            {
                return Err(Status::data_loss("invalid Coordinator upload receipt").into());
            }
            if pinned_owner.is_some() && pinned_owner != upload_owner {
                return Err(Status::failed_precondition("Coordinator upload owner changed").into());
            }
            envelope.scans[scan_id as usize] = goose_plan::ScanBinding::UploadRef { upload_id };
        }

        let envelope = patched_envelope.as_ref().unwrap_or(&query.envelope);
        let body = json!({
            "plan": envelope,
            "result_mode": "stream_arrow",
            "wait_ms": 0,
            "limits": { "timeout_ms": self.config.timeout_ms }
        });

        // Discovery and Execute are independent. Only staged uploads require the same owner.
        let owner = resources.uploads.first().and_then(|u| u.owner.as_deref()).or(owner_hint);
        let req = self.request(Method::POST, "plan", owner)?.json(&body);
        // Keep the POST and its response body alive for cleanup if the read is cancelled.
        let client = self.clone();
        resources.submission = Some(Box::pin(async move {
            let response = client.send(req).await?;
            match response.status().as_u16() {
                200 | 202 => {
                    let record = json_body(response).await?;
                    Ok(Submission::Accepted(Resource::parse(&record, "job_id")?, record))
                }
                code @ 400..=499 if code != 408 => Ok(Submission::Refused(response)),
                code => Err(http_error(code)),
            }
        }));
        let (job, record) = match resources.submitted().await? {
            Submission::Accepted(job, record) => (resources.job.insert(job), record),
            Submission::Refused(response) => {
                let code = response.status().as_u16();
                return Err(response_diagnostic(response, Some(query), Phase::Submit)
                    .await
                    .unwrap_or_else(|| http_error(code).into()));
            }
        };
        resources.routing_mode = routing_mode(&record);
        if resources.uploads.iter().any(|input| input.owner != job.owner) {
            return Err(Status::failed_precondition("Coordinator upload owner changed").into());
        }
        match record["state"].as_str() {
            Some("FAILED" | "CANCELLED") => {
                resources.job = None;
                return Err(job_error(&record, Some(query)));
            }
            Some("RUNNING" | "QUEUED" | "SUCCEEDED") => {}
            _ => return Err(protocol().into()),
        }

        // Never attach twice. Recover late server errors only for interrupted
        // deliveries. Local protocol errors go straight to cancellation.
        let delivery = match self.results(job, query, tx, token).await? {
            Delivery::Complete(rows, schema) => Ok((rows, schema)),
            Delivery::Interrupted(status) => Err(status),
            Delivery::Conflict => {
                // Another consumer holds /results. Check the job once instead of
                // waiting for it to finish; a live job is left for cleanup DELETE.
                let conflict = http_error(409);
                // A failed status check cannot change the outcome: still ABORTED,
                // and the job stays set so cleanup deletes it.
                let record = self.record(job, "").await.map_err(|_| conflict.clone())?;
                match record["state"].as_str() {
                    Some("RUNNING" | "QUEUED") => {}
                    Some("FAILED") => {
                        resources.job = None;
                        return Err(job_error(&record, Some(query)));
                    }
                    Some("SUCCEEDED" | "CANCELLED") => resources.job = None,
                    _ => return Err(protocol().into()),
                }
                return Err(conflict.into());
            }
            Delivery::JobFailure(status) => {
                if resources.uploads.is_empty() || self.terminal(job).await.is_ok() {
                    resources.job = None;
                }
                return Err(status);
            }
        };
        let record = match self.terminal(job).await {
            Ok(record) => record,
            Err(status) => return Err(delivery.err().unwrap_or(status).into()),
        };
        resources.routing_mode = routing_mode(&record).or(resources.routing_mode);
        resources.job = None;
        match record["state"].as_str() {
            Some("SUCCEEDED") => {
                let (decoded_rows, schema) = delivery?;
                if record["total_rows"].as_u64() != Some(decoded_rows) {
                    return Err(Status::data_loss("Coordinator result row count mismatch").into());
                }
                Ok((schema, record))
            }
            Some("FAILED" | "CANCELLED") => Err(job_error(&record, Some(query))),
            _ => Err(protocol().into()),
        }
    }

    async fn results(
        &self,
        job: &mut Resource,
        query: &Arc<CompiledPlan>,
        tx: &mpsc::Sender<Result<RecordBatch, Status>>,
        token: &CancellationToken,
    ) -> Result<Delivery, Status> {
        let path = format!("jobs/{}/results?wait_ms=1000", job.id);
        loop {
            let next_poll = Instant::now() + MIN_POLL;
            let req = self.request(Method::GET, &path, job.owner.as_deref())?.header(header::ACCEPT, ARROW);
            let response = match self.send(req).await {
                Ok(response) => response,
                Err(status) => return Ok(Delivery::Interrupted(status)),
            };
            match response.status().as_u16() {
                202 => {
                    job.check(&json_body(response).await?)?;
                    tokio::time::sleep_until(next_poll).await;
                }
                200 => {
                    let mime = response
                        .headers()
                        .get(header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.split(';').next());
                    if !mime.is_some_and(|v| v.trim().eq_ignore_ascii_case(ARROW)) {
                        return Err(Status::data_loss("expected Coordinator Arrow stream"));
                    }
                    return arrow::stream(response, Arc::clone(query), tx.clone(), token.clone()).await;
                }
                code => {
                    if code == 401 {
                        return Err(http_error(code));
                    }
                    if code == 403 {
                        // Stock GooseDB returns HTTP 403 on /results when a submitted job failed
                        // with access_denied before Arrow output. Confirm on the terminal job
                        // record so table permission denials map to PERMISSION_DENIED while
                        // gateway 403s fall back to UNAVAILABLE.
                        return Ok(Delivery::Interrupted(http_error(code)));
                    }
                    if let Some(status) = response_diagnostic(response, Some(query), Phase::Results).await {
                        return Ok(Delivery::JobFailure(status));
                    }
                    if code == 409 {
                        return Ok(Delivery::Conflict);
                    }
                    return Ok(Delivery::Interrupted(http_error(code)));
                }
            }
        }
    }

    async fn record(&self, job: &mut Resource, query: &str) -> Result<Value, Status> {
        let path = format!("jobs/{}{query}", job.id);
        let response = self.send(self.request(Method::GET, &path, job.owner.as_deref())?).await?;
        match response.status().as_u16() {
            200 | 202 => {}
            code => return Err(http_error(code)),
        }
        let record = json_body(response).await?;
        job.check(&record)?;
        Ok(record)
    }

    async fn terminal(&self, job: &mut Resource) -> Result<Value, Status> {
        loop {
            let next_poll = Instant::now() + MIN_POLL;
            let record = self.record(job, "?wait_ms=1000").await?;
            match record["state"].as_str() {
                Some("RUNNING" | "QUEUED") => tokio::time::sleep_until(next_poll).await,
                Some("SUCCEEDED" | "FAILED" | "CANCELLED") => return Ok(record),
                _ => return Err(protocol()),
            }
        }
    }

    async fn cleanup(self: Arc<Self>, resources: Resources) {
        let mut resource_kind = "submission";
        if let Err(status) = timeout(Duration::from_secs(5), self.release(resources, &mut resource_kind))
            .await
            .unwrap_or_else(|_| Err(deadline_error()))
        {
            // Expiry is the fallback. Cleanup failure cannot change the query outcome.
            log::warn!(target: "goose_connect", resource_kind, status_code = status.code() as i32;
                "remote_cleanup_failed");
        }
    }

    async fn release(&self, mut resources: Resources, resource_kind: &mut &'static str) -> Result<(), Status> {
        if resources.submission.is_some() {
            let reply = timeout(Duration::from_millis(250), resources.submitted())
                .await
                .map_err(|_| deadline_error())??;
            if let Submission::Accepted(job, _) = reply {
                resources.job = Some(job);
            }
        }
        if let Some(mut job) = resources.job {
            *resource_kind = "job";
            let req = self.request(Method::DELETE, &format!("jobs/{}", job.id), job.owner.as_deref())?;
            let response = self.send(req).await?;
            if !response.status().is_success() {
                return Err(http_error(response.status().as_u16()));
            }
            let record = json_body(response).await?;
            job.check(&record)?;
            match record["state"].as_str() {
                Some("SUCCEEDED" | "FAILED" | "CANCELLED") => {}
                Some("RUNNING" | "QUEUED") => {
                    timeout(Duration::from_secs(2), self.terminal(&mut job))
                        .await
                        .map_err(|_| deadline_error())??;
                }
                _ => return Err(protocol()),
            }
        }
        for upload in resources.uploads {
            *resource_kind = "upload";
            let req =
                self.request(Method::DELETE, &format!("uploads/{}", upload.id), upload.owner.as_deref())?;
            let response = self.send(req).await?;
            if response.status().as_u16() != 204 {
                return Err(http_error(response.status().as_u16()));
            }
        }
        Ok(())
    }
}

enum Delivery {
    Complete(u64, SchemaRef),
    Interrupted(Status),
    // HTTP 409 on /results without a job-failure diagnostic: another consumer is attached.
    Conflict,
    JobFailure(RunError),
}

enum Submission {
    Accepted(Resource, Value),
    Refused(Response),
}

#[derive(Default)]
struct Resources {
    routing_mode: Option<&'static str>,
    uploads: Vec<Resource>,
    submission: Option<Pin<Box<dyn Future<Output = Result<Submission, Status>> + Send>>>,
    job: Option<Resource>,
}

// Coordinator records are untrusted. Never pass their strings through to the logger.
fn routing_mode(record: &Value) -> Option<&'static str> {
    match record["routing_mode"].as_str()? {
        "LocalScaleUp" => Some("LocalScaleUp"),
        "DistributedCluster" => Some("DistributedCluster"),
        _ => None,
    }
}

impl Resources {
    async fn submitted(&mut self) -> Result<Submission, Status> {
        let reply = self.submission.as_mut().expect("pending submission").await;
        self.submission = None;
        if reply.is_err() {
            // Ambiguous submission: the job timeout and upload expiry are the only safe cleanup.
            self.uploads.clear();
        }
        reply
    }
}

struct Resource {
    id: String,
    owner: Option<String>,
}

impl Resource {
    fn parse(record: &Value, key: &str) -> Result<Self, Status> {
        let id = record[key]
            .as_str()
            .filter(|s| {
                !s.is_empty()
                    && s.len() <= 64
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            })
            .ok_or_else(protocol)?;
        // Without an assigned coordinator ID, requests stay on the configured base URL.
        // Upload receipts still require an explicit owner.
        let owner = match &record["coordinator_id"] {
            Value::Null if key == "job_id" => None,
            Value::String(id) if !id.is_empty() && id.bytes().all(|b| b.is_ascii_graphic()) => {
                Some(id.clone())
            }
            _ => return Err(protocol()),
        };
        Ok(Self { id: id.into(), owner })
    }

    fn check(&mut self, record: &Value) -> Result<(), Status> {
        let current = Self::parse(record, "job_id")?;
        if current.id != self.id || (self.owner.is_some() && self.owner != current.owner) {
            return Err(Status::failed_precondition("Coordinator job identity changed"));
        }
        // Pin the first reported owner, even when it arrives after submission.
        self.owner = current.owner;
        Ok(())
    }
}

async fn json_body(mut response: Response) -> Result<Value, Status> {
    // Only control records may be buffered. Bound them even for chunked responses.
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(transport)? {
        if body.len() + chunk.len() > 16 << 20 {
            return Err(Status::resource_exhausted("Coordinator control record too large"));
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|_| protocol())
}

fn protocol() -> Status {
    Status::data_loss("invalid Coordinator response")
}

fn deadline_error() -> Status {
    Status::deadline_exceeded("Coordinator read timed out")
}

fn transport(error: reqwest::Error) -> Status {
    if error.is_timeout() { deadline_error() } else { Status::unavailable("Coordinator transport failure") }
}

fn http_error(code: u16) -> Status {
    match code {
        401 | 403 => Status::unavailable("Coordinator authentication or gateway access failure"),
        408 | 504 => deadline_error(),
        409 => Status::aborted("Coordinator owner or single-consumer conflict"),
        410 => Status::failed_precondition("Coordinator result consumed or expired"),
        413 | 429 => Status::resource_exhausted("Coordinator limit exceeded"),
        500..=599 => Status::unavailable("Coordinator unavailable"),
        _ => Status::internal(format!("Coordinator request failed (HTTP {code})")),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Describe,
    Submit,
    Results,
}

async fn response_diagnostic(response: Response, q: Option<&CompiledPlan>, phase: Phase) -> Option<RunError> {
    let code = response.status().as_u16();
    if !matches!(code, 400 | 403 | 404 | 409 | 504) {
        return None;
    }
    // A gateway can return non-JSON errors. Fall back to the HTTP status
    // and recover the job record instead of exposing its response body.
    let body = json_body(response).await.ok()?;
    let envelope = &body["error"];
    // Use stock GooseDB's HTTP/code pairs. In particular, a proxy timeout
    // or a missing job endpoint cannot identify a missing Spark relation.
    // Stock also answers a second /results attach with 409 "conflict"; that
    // job is still live, so it must stay an interrupted delivery (ABORTED).
    match (code, envelope["code"].as_str()?) {
        (400, "user_error" | "division_by_zero" | "overflow" | "type_mismatch" | "invalid_sql" | "invalid_request")
        | (404, "table_not_found")
        | (409, "cancelled")
        | (504, "timeout") => diagnostic(q, envelope),
        (403, "access_denied") if phase == Phase::Describe => diagnostic(q, envelope),
        (409, "conflict") if matches!(phase, Phase::Submit | Phase::Describe) => diagnostic(q, envelope),
        _ => None,
    }
}

fn job_error(record: &Value, q: Option<&CompiledPlan>) -> RunError {
    let envelope = &record["error_envelope"];
    let status = if envelope.is_null() {
        let legacy = json!({"code": record["error_code"], "message": record["error"],
            "detail": record["error_detail"]});
        diagnostic(q, &legacy)
    } else {
        diagnostic(q, envelope)
    };
    status.unwrap_or_else(|| {
        if record["state"] == "CANCELLED" {
            Status::cancelled("Coordinator job cancelled").into()
        } else {
            SparkError::internal_error("Coordinator job failed").into_status().into()
        }
    })
}

fn diagnostic(q: Option<&CompiledPlan>, envelope: &Value) -> Option<RunError> {
    let (message, detail) = (&envelope["message"], &envelope["detail"]);
    let status = match envelope["code"].as_str()? {
        // Only this structured code denotes a missing relation. A missing job
        // or endpoint uses "not_found" and must never become a Spark table error.
        "table_not_found" => {
            let table_name = message
                .as_str()
                .and_then(|msg| msg.strip_prefix("Table '").and_then(|s| s.strip_suffix("' not found")))
                .map(str::to_owned);
            return Some(RunError::TableNotFound(table_name));
        }
        "invalid_request" => Status::invalid_argument("invalid Coordinator request"),
        "invalid_sql" if q.is_none() => {
            Status::invalid_argument("invalid remote table or Iceberg snapshot request")
        }
        "invalid_sql" => {
            let msg = message.as_str().unwrap_or("");
            let spark = crate::errors::scalar_subquery_too_many_rows_if_match(msg)?;
            reject::runtime(spark.into_status())
        }
        "user_error" | "division_by_zero" | "overflow" | "type_mismatch"
            if detail["category"] == "user" && detail["truncated"].is_boolean() =>
        {
            let user_error = parse_user_error_detail(&detail["user_error"])?;
            reject::runtime(user_error_status(&user_error, message.as_str().unwrap_or("")))
        }
        "transport" => Status::unavailable("Coordinator transport failure"),
        "auth_required" => http_error(401),
        "timeout" => deadline_error(),
        "cancelled" => Status::cancelled("Coordinator job cancelled"),
        "access_denied" => Status::permission_denied("Coordinator table access denied"),
        // Owner or idempotency state disagrees. Only stock's enum reason is echoed.
        "conflict" => match envelope["reason"].as_str() {
            Some(reason @ ("state_id_mismatch" | "idempotency_mismatch")) => {
                Status::failed_precondition(format!("Coordinator conflict ({reason})"))
            }
            _ => Status::failed_precondition("Coordinator conflict"),
        },
        _ => return None,
    };
    Some(status.into())
}
