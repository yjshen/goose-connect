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
| **Phase 3A** | Structured logging (`logforth`, `goose_connect` target only) + Multi-table remote managed/Iceberg scans (supporting Stage-Tree `UNION ALL` and distributed `orders JOIN lineitem` across multi-worker `DistributedCluster`, exact `sql_location.primary` table-not-found attribution, bounded inline `VALUES` mixed queries) — see [multi-input-design.md](multi-input-design.md) | None |
| **Phase 3B** | SQL CTEs (`CteDef`/`CteRef` DAG) and Session Temp Views (`Captured` + `Sql`) | None (volatile CTEs gated on verified forms / upstream volatile pushdown fix) |
| **Phase 4** | Strict remote Parquet file URIs/globs on Coordinator clusters | Focused GooseDB remote file/Parquet metadata discovery route |
| **Phase 5** | Cluster-native CSV & JSON via stock GooseDB `read_csv` / `read_jsonl` (since stock `goose worker` cannot load external `FormatDriver`s) | Focused GooseDB opt-in `read_csv` exact `nullstr` & `read_jsonl` declared-schema / inference options |

---

## 4. Phase 2B + 2C Design Addendum (Approved — Remote Managed Tables, Explicit-Snapshot Iceberg & Multi-Worker Cluster)

Status: **Approved** (Design Roundtable: Lead + Claude Fable 5.2 + GPT-6.3 Astra; Fable 5.2 Gate `APPROVE-WITH-MINOR-NOTES`, all 12 binding conditions incorporated; live 3-process `DistributedCluster` + ephemeral `LIMIT 0` verified against stock GooseDB `c2f8d660`).
Deferred without hacks: **Phase 2A (Embedded S3/GCS Parquet)** is deferred pending upstream GooseDB session read-scope export, raw provider object version pinning, and bounded prefix listing; automatic current-snapshot Iceberg resolution is deferred pending a principal-scoped metadata resolve route.

### 4.1 Type Contract, Discovery & Execute Revalidation
1. **GooseDB SQL type view (Fable #1)**: Remote catalog/Iceberg reads expose GooseDB's SQL type view via an explicit Arrow `DataType` whitelist (signed integers, `Boolean`, `Float32`, `Float64`, `Decimal128(p,s)`, `Utf8`, `Binary`, `Date32`). Columns carrying Arrow extension metadata (including `goose.variant_json` / `Variant`) are rejected. `Timestamp` columns are rejected unless unambiguous timezone semantics are proved from `JobRecord.schema.data_type` (never guess between `TIMESTAMP` and `TIMESTAMP_NTZ`).
2. **Nullable parity (Fable #2)**: Discovery submits one ephemeral read-only streaming job (`ephemeral: true`, `read_only: true`, `result_mode: "stream_arrow"`, `LIMIT 0`). Success requires 0 rows, clean Arrow EOS, clean HTTP EOF, terminal `SUCCEEDED`, AND exact column-by-column equality (name, order, type, nullability) between the Arrow IPC schema and terminal `JobRecord.schema`. Treat remote non-nullability as reported output schema only; do not drive semantic simplifications unless confirmed on the current Execute probe.
3. **Explicit column projection on Execute (Fable #3)**: Emit explicit quoted column projections (never `SELECT *` or positional refs) using the bound discovery target, and validate output Arrow schema on Execute. Execute performs one fresh discovery (no redundant second probe). Residual limitation: a drop-and-recreate table swap with identical column names and types between discovery and execution is undetectable without an upstream binding-identity token.
4. **Structured error classification (Fable #4)**: Classify discovery and execution failures strictly by stock GooseDB structured `error_code` (never scraping error message text), covering both synchronous 4xx and asynchronous `FAILED` jobs: table-not-found → `TABLE_OR_VIEW_NOT_FOUND`, access denied → permission error, invalid snapshot → user error, and timeout / transport / gateway bearer 401/403 → server/unavailable error (never `TABLE_OR_VIEW_NOT_FOUND`).

### 4.2 Name Resolution, Iceberg Entry & Backend Boundaries
5. **Catalog & namespace mapping (Fable #5)**: Represent a resolved remote table as `(mount, namespace: Vec<String>, table)` (allowing empty `namespace` so 2-part `"main"."orders"` works cleanly). Accept only explicitly configured Spark catalog → Goose mount mappings (env/config, defaulting `"main"` → `"main"` when explicitly configured or operator-mapped; reject unmapped catalogs and ambiguous 1-part remote names while preserving single-part temp view precedence). Fix unclosed backtick validation in `ir::split_name`. Document the residual GooseDB fallback risk if an operator removes a configured mount at runtime.
6. **Iceberg provider (`format("iceberg")`, Fable #6)**:
   - Normalize option keys to lowercase and reject case-colliding duplicate option keys.
   - Require explicit `snapshot-id` parsed as non-negative `i64` and re-rendered from the integer (never silently read current snapshot when omitted). Reject `as-of-timestamp`, `branch`, `tag`, user schemas, multi-path loads, and unknown options.
   - Paths containing `://` are URI targets and MUST match an operator-configured URI prefix allowlist (empty = disabled by default to prevent confused-deputy reads); single quotes in URI literals are escaped. Identifiers without `://` resolve through the catalog mapping (`AT (VERSION => <id>)`); bare filesystem paths are rejected.
   - Include negative test proving `format("iceberg")` against a non-Iceberg managed table fails cleanly.
7. **Exhaustive `ExecutionGuard` & backend isolation (Fable #7)**: Use exhaustive `match` on `ExecutionGuard` (no wildcard `_`). Remote accepts `ExecutionGuard::RemoteSchema` only and rejects local guards; Embedded rejects `ExecutionGuard::RemoteSchema` and `IcebergProvider` cleanly without falling back to local file paths. Existing Embedded tests pass unchanged.
8. **Sync/async boundary (Fable #8)**: All HTTP discovery runs in async `discover()`; `src/analyze/` stays 100% pure and synchronous. `ScanInput` carries typed `RemoteTarget` (never raw SQL strings); neither evidence nor logical plans carry bearer tokens. Deduplicate identical targets (keyed including snapshot ID) per plan while allocating fresh column IDs per bind. Cancel in-flight discovery jobs on operation cancellation. Use configured base URL as coordinator affinity fallback when no coordinator ID is returned yet.

### 4.3 Real 3-Process Multi-Worker `DistributedCluster` Verification (Phase 2C, Fable #9–#12)
9. **High-headroom scan workload (Fable #9)**: Run against stock `goose serve --catalog 'sample://tpch?sf=12' --scale-out-threshold 0 --max-local-scan 0 --default-max-scan 4GiB --result-cache-bytes 0` with 2 loopback workers (`w1`, `w2`, `--transport direct --direct-bind 127.0.0.1:0 --threads 2`), projecting 5 columns (`COUNT(*)`, `MAX(o_orderkey)`, `MAX(o_custkey)`, `MAX(o_orderstatus)`, `MAX(o_comment)`) for ~1.15 GB estimated / 1.67 GB actual scan (>4.5× the 256 MiB per-worker threshold). Document GooseDB's split assignment mechanism from source in the test file.
10. **Strict distributed assertions (Fable #10)**: Assert exact result (`n == 18_000_000`, `k == 71_999_976`, `c == 1_799_999`, `s == "P"`), `state == "SUCCEEDED"`, `routing_mode == "DistributedCluster"`, `result_cache_hit == false`, `charged_scan_bytes >= 1_000_000_000`, AND confirm **both `w1` and `w2`** executed completed fragments matching `progress.distributed_execution_id` (via worker JSON `fragment_finished` logs and/or `fragment_attempts`). Verify stability across repeated runs.
11. **Harness hygiene (Fable #11)**: Dynamic loopback ports, isolated Coordinator + worker processes per test, guaranteed process-group cleanup, dump all 3 process logs on failure, explicit fail/skip if binary missing or loopback bind denied.
12. **End-to-end PySpark Connect correlation (Fable #12)**: Verify ephemeral `LIMIT 0` discovery succeeds under `--max-local-scan 0`, diff non-ephemeral Coordinator job list before and after PySpark `spark.table("main.orders").agg(...)` to assert exactly 1 new non-ephemeral job was created, and apply all distributed assertions to that exact job.
