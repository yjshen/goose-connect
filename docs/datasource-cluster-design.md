# DataSource Extensibility & Dual-Backend Architecture (Approved — Track A)

Status: **Approved** (Design Roundtable: Lead + Claude Fable 5.2 + GPT-6.3 Astra; Fable 5.2 Gate `APPROVE-WITH-MINOR-NOTES`, all notes N1–N4 incorporated).
Principle: **Match Spark's contract, not its implementation artifacts — and run the same Spark Connect frontend across embedded GooseDB and distributed GooseDB clusters.**

---

## 1. Execution Backend Abstraction (`GooseBackend`)

One shared Spark semantic layer (decode, bind, normalize, place, verify, emit, Arrow result conversion, preview) sits above a closed two-operation execution boundary:

- **Phase 0 (Embedded refactor only — no `Remote` variant yet)**:
  - Introduce `Operation` (immutable session conf snapshot + shared cancellation token), `Discovery` / `Evidence`, `Executable` (with closed data-only `ExecutionGuard` enum — NEVER closures!), and `RunningRead` (bounded `mpsc::Receiver<Result<RecordBatch>>`, single cancel action, terminal outcome; `Drop` triggers cancellation without awaiting).
  - Decouple `src/read.rs` response loop from concrete `goose_dataframe::Session` and `QueryCancelHandle` types via `discover_embedded` and `start_embedded`.
  - Keep the operation alive until the read finishes. The producer sends physical Arrow batches after schema validation. The shared consumer performs Spark conversion, preview formatting and IPC encoding without waiting on the producer's blocking pool.
- **Phase 1 (Remote Coordinator HTTP backend)**:
  - Introduce closed enum `GooseBackend { Embedded(Arc<Database>), Remote(Arc<CoordinatorClient>) }` with two operations:
    - `discover(&self, op: &Operation, req: Discovery) -> Result<Evidence>`
    - `start(&self, op: &Operation, query: Executable) -> Result<RunningRead>`
  - **First Phase 1 spike (N3)**: Verify `type_mismatch` nonce/site error markers survive Coordinator `error_envelope` formatting/truncation/redaction before wiring full remote reads.
  - **Live Arrow streaming protocol**: `POST /api/v1/jobs` (`read_only=true`, `result_mode="stream_arrow"`, `wait_ms=0`, mandatory finite `limits.timeout_ms`) → attach `GET /api/v1/jobs/{id}/results?wait_ms=1000` (`Accept: application/vnd.apache.arrow.stream`) → verify physical schema before batch 1 → require clean HTTP EOF + Arrow EOS + terminal `SUCCEEDED` before Spark `ResultComplete`. Cancel via `DELETE /api/v1/jobs/{id}` spawned on disconnect/deadline/drop; rely on finite `timeout_ms` if submission ID is lost.
  - **`LocalRelation` on Remote**: One deterministic size threshold: tiny safe scalar inputs use explicitly `CAST`-typed inline `VALUES` (with `__ord`); larger scalar inputs re-batch below 128 MiB per batch and stage via `POST /api/v1/uploads?format=arrow` + `DELETE /api/v1/uploads/{id}` on completion (expiry fallback on ambiguity). If `query:write` is unavailable or input contains unsupported remote Arrow types (e.g. `List`), reject with a named capability error — never silently downgrade.
  - **Capability-scoped consistency**: Remote mode MUST reject `file://` and bare local paths cleanly (never reading gateway local disk) and reject unfulfilled data guards (`ExecutionGuard::LocalFileFingerprint`).
  - **Verification**: Run the same query test suite against BOTH Embedded and a real `goose serve` Coordinator process (`LocalScaleUp` proves live HTTP single-consumer, 409/410, and post-first-batch error semantics; distributed scale-out verified via `routing_mode=DistributedCluster` on multi-worker cluster).

---

## 2. Pluggable Source Registry & Sync/Async Discovery Boundary

Keep `src/analyze/` **100% pure and synchronous** by splitting async discovery into a dedicated pre-pass:

```text
decode (sync) -> collect unresolved scans (sync pre-pass)
              -> backend.discover(all, deduped, concurrent) (async)
              -> analyze(plan, &HashMap<ScanKey, Result<Evidence>>) (sync, pure)
```

- **Deferred errors (N4)**: The pre-pass may over-collect names shadowed by CTEs or views; storing `Result<Evidence>` in the map ensures errors are raised ONLY when synchronous analysis actually resolves that scan.
- **Static provider table**: Built-in formats live in a static `&[&dyn Provider]` table (tested for duplicate names/aliases in unit tests; no runtime registration state).
- **Named prepared scan**: `Provider::prepare(raw, spark_conf) -> Result<Box<dyn PreparedScan>>`, where `PreparedScan` exposes `discovery() -> Discovery` and `bind(self: Box<Self>, evidence: Evidence, budget: &mut Budget) -> Result<BoundScan>`. Each occurrence allocates fresh column IDs from the analyzer's budget even when it shares discovery evidence.
- **Invariants**:
  - Discovery NEVER depends on analyzed expressions (only raw options/paths/schema).
  - Freeze `Op::Scan`'s contract (column IDs, nullable fields, cardinality/order facts, no implicit ordinal, physical anchor candidates) and isolate scan SQL rendering into its own module (`src/files/emit.rs` or `src/scan_emit.rs`) so `Op::Aggregate` (Track B) and `SourceRegistry` (Track A) do not conflict.
  - `ScanInput` covers `NativeCall` (Parquet, future native CSV/JSON/Iceberg), `NamedRelation` (managed tables via ephemeral `LIMIT 0` Arrow schema), and bounded embedded `LocalBatches`.

---

## 3. Phased Rollout & Upstream Alignment

| Phase | Deliverable | Upstream Dependency |
|---|---|---|
| **Phase 0** | `SourceRegistry`, `PreparedScan`, `ExecutionGuard` data enum, sync/async discovery split, `RunningRead`, isolated scan emitter (Embedded only, zero behavior change) | None |
| **Phase 1** | `GooseBackend::Remote(CoordinatorClient)` over stock Coordinator HTTP API (error-marker spike first, computed queries, scalar `LocalRelation`, remote local-path refusal, real Coordinator tests) | None (unless N3 spike reveals marker truncation) |
| **Phase 2** | Embedded S3/GCS via `goose-io` `ObjectStore` (shared session credentials only) + Remote managed tables / Iceberg via ephemeral `LIMIT 0` | None / minimal |
| **Phase 3** | Strict remote Parquet file URIs/globs on Coordinator clusters | Focused GooseDB remote file/Parquet metadata discovery route |
| **Phase 4** | Cluster-native CSV & JSON via stock GooseDB `read_csv` / `read_jsonl` (since stock `goose worker` cannot load external `FormatDriver`s) | Focused GooseDB opt-in `read_csv` exact `nullstr` & `read_jsonl` declared-schema / inference options |
