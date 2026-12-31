# Multi-Input Relational Operators (Slice 3) & Multi-Table Distributed Phase 3 Design

Status: **Approved** (Design Roundtable: Lead + Claude Fable 5.2 + GPT-6.3 Astra; Fable 5.2 Gate `APPROVE-WITH-MINOR-NOTES`, all 36 binding conditions incorporated; Step 0 live Spark 4.3.0 grammar probes and stock GooseDB `c2f8d660` 3-process `DistributedCluster` HTTP spikes completed and recorded below).

---

## 1. Live Step 0 Verification Facts (Spark 4.3.0 & Stock GooseDB `c2f8d660`)

### 1.1 Spark 4.3.0 Live SQL Grammar Probes (Fable #12 & #21)
- `SELECT 1 a UNION BY NAME SELECT 1 a` → **`ParseException`** (Spark 4.3.0 SQL does NOT accept `UNION [ALL] BY NAME`; only Spark Connect `unionByName()` supports it).
- `SELECT a.id, b.id FROM range(2) a CROSS JOIN range(2) b ON a.id = b.id` → **OK** (`[(0, 0), (1, 1)]`; identical to inner join with `ON`).
- `SELECT id FROM range(2) a CROSS JOIN range(2) b USING (id)` → **OK** (`[(0,), (1,)]`).

### 1.2 Stock GooseDB `c2f8d660` 3-Process `DistributedCluster` HTTP Spikes (Fable #28)
Verified against stock `goose serve --catalog 'sample://tpch?sf=1' --scale-out-threshold 0 --max-local-scan 0 --default-max-scan 4GiB --result-cache-bytes 0` with 2 workers (`w1`, `w2`):
1. **Distributed `orders JOIN lineitem`**: `200 SUCCEEDED`, `routing_mode = "DistributedCluster"`, 3 shuffle stages, both workers executed positive scan rows (`779,104 + 720,896 = 1,500,000` on `orders`; `4,514,656 + 4,485,344` on the join/lineitem shuffle stage; `2` on final agg).
2. **Multi-table `table_not_found` `sql_location.primary`**: Stock GooseDB populates `error_envelope.sql_location.primary.{start, end}` pointing to the **exact byte range of the missing quoted table identifier** (e.g., `'"no_such_right"'`, `'"no_such_left"'`, `'"no_such_join"'`), NOT the full `"mount"."table"` prefix. `RemoteSite` byte spans in `Executable` MUST record the exact table-identifier span (and verify Iceberg URI span format) for exact-equality attribution.
3. **Bounded inline `VALUES` + remote table**: `SELECT COUNT(*) FROM "main"."orders" o JOIN (VALUES (1), (2), (3)) v(k) ON o.o_orderkey = v.k` → `200 SUCCEEDED`, **`routing_mode = "DistributedCluster"`** under `--max-local-scan 0`.

---

## 2. Execution Order & File Ownership (Fable #33)

| Step | Scope | Concurrency & File Ownership |
|---|---|---|
| **Step 0** | `logforth` structured logging (Track A, #29–#32) + Step 0 live spikes (#28, done above) | Isolated worktree (`Cargo.toml`, `src/logging.rs`, `src/main.rs`, `src/read.rs:274`, `src/backend/remote.rs:461`) |
| **Step 1** | Track B: **A1** pure `Stage`/`Input::Leaf` refactor (separate commit, byte-identical 4,627 Golden / 6,605 Diff / 48 Probes) → **A2** resource registry (`imports: Vec<Import>`, `ImportId`, typed leaf metadata, fragment emit with byte spans, compositional `verify_stage`, depth budget) → **A3** positional `UNION ALL` | Exclusive ownership of core IR/analyze/emit files (`src/logical.rs`, `src/analyze/**`, `src/emit.rs`) |
| **Step 2** | **WT-B**: A4 (`unionByName` + Spark SQL `UNION BY NAME` ParseException) → `UNION DISTINCT` → branch-aware `UNION ALL` order → B1 (branch-aware resolution, `plan_id`, duplicate names, qualified star) → B2 (`INNER`/`CROSS` equi & null-safe joins) **∥** **WT-A**: Multi-table remote scans (`guard()`, `sql_location.primary` span attribution, bounded inline `VALUES` mixed queries, multi-stage `DistributedCluster` harness tested with 2-table `UNION ALL`) | Parallel worktrees: WT-B owns `src/logical.rs`, `src/analyze/**`, `src/emit.rs`; WT-A owns `src/backend/remote/**`, `src/sources/remote.rs`, `scripts/diff/live_coordinator.py` |
| **Step 3** | Joint distributed `orders JOIN lineitem` E2E milestone on 3-process 2-worker `DistributedCluster` | After Step 2 WT-B (B2) + WT-A merge |
| **Step 4** | WT-B: B3 (`LEFT`/`RIGHT`/`FULL OUTER`, `USING`, `NATURAL`) → B4 (`LEFT SEMI`/`LEFT ANTI`, total theta predicates) → B5 (cardinality transfer, aggregate proof replay, volatile/partial admission); `INTERSECT`/`EXCEPT` added once Spark 4.3.0 local[1]/local[4] snapshots exist; B6 (fallible JOIN demand) as an independent follow-up | WT-B serial |
| **Next Cycle** | Phase 3B: SQL CTEs & Session Temp Views (`Captured` + `Sql`, `Input::CteRef` DAG, verified volatile CTEs only) | Deferred per Fable #34 |

---

## 3. Locked Binding Conditions (Fable #1–#36)

### 3.1 Stage-Tree IR & Resource Registry (#1–#9)
1. **Single IR**: `Stage { input: Input, ops: Vec<Op>, output, aggregates, order }` with `Input::{Leaf(Leaf), Set { op, left: Box<Stage>, right: Box<Stage> }}` (`Join` added in B1/B2). Moving leaves out of `Op` into `Leaf` enforces "leaf only at root of stage" by type.
2. **A1 pure refactor commit**: Separate commit with byte-identical results and rejection histogram on all 4,627 Goldens, 6,605 Diff cases, and 48 Probes. Splitting `U-multi` into `U-join` / `U-set-op` / `U-cte` lands in a subsequent commit.
3. **Shared query budget**: Single `Budget` and ID allocator across the whole query; never merge IDs or SQL from separate binders.
4. **Compositional `verify_stage`**: Independently reconstructs proofs; child stages export only declared outputs; binary boundaries start fresh evaluation domains. Negative tests required for: parent referencing child-private ID, right branch referencing left definition, wrong nullable on NULL-padded side, wrong `rows`, borrowing child `_0`.
5. **Explicit recursion depth budget**: Checked before recursing in analyze, place, verify, emit, and `Drop`; verified on a minimum-size thread stack. No n-ary flattening (Spark type coercion is left-deep binary).
6. **Resource registry**: `Read.imports: Vec<Import>` indexed by `ImportId`; `Executable` carries typed leaf metadata replacing `has_scan` and `ops.first()` scraping. Keep `Placement.guards` and `Executable.guards` distinct. Unsupported backend combinations fail closed (never fall back to Embedded).
7. **Single-pass fragment emit**: Every child stage emits as an explicit derived-table boundary; fragments carry exact leaf `RemoteSite` byte spans (recording the table-identifier span matching stock `sql_location.primary`). No post-composition string rewriting (`local::prepare` prefixing or alias-suffix patching forbidden).
8. **CTE-ready extension point**: IDs come solely from `Budget`; `VerifiedOutput` is self-contained and cacheable; future `Input::CteRef` slots in cleanly without writing it now.
9. **Fail-closed `plan_id`**: Detect duplicate `plan_id` in `plans.insert` instead of overwriting. In 3A, reject cross-Set or duplicate `plan_id` references; B1 implements full `ColumnResolutionHelper`.

### 3.2 Set Operations — Slice 3A (#10–#15)
10. **Analyzer-owned schema alignment**: Explicit casts, left-branch column names, fresh output IDs, nullability (`UNION`: `L || R`, `INTERSECT`: `L && R`, `EXCEPT`: `L`). Refuse unproved `common_type` pairs until backed by Spark snapshots.
11. **`UNION DISTINCT` & `INTERSECT`/`EXCEPT`**: `UNION DISTINCT` lowers to `UNION ALL` + existing `Distinct` (no new op). `INTERSECT`/`EXCEPT` use stock GooseDB native operators, gated per `(op, type_class)` on newly captured Spark 4.3.0 `local[1]` + `local[4]` snapshots (including NULLs and duplicates). Float/Double `INTERSECT`/`EXCEPT` stay closed until signed-zero representative snapshots exist.
12. **`unionByName`**: Resolved entirely in analyzer to aligned positional `Set` (never emit `BY NAME`); flat scalars only; Spark error classes (`COLUMN_ALREADY_EXISTS`, `UNRESOLVED_COLUMN_AMONG_FIELD_NAMES`, `NUM_COLUMNS_MISMATCH`). Per Step 0 live Spark 4.3.0 probe, reject SQL `UNION [ALL] BY NAME` with `ParseException` (`PARSE_SYNTAX_ERROR`) and remove current parser acceptance.
13. **`UNION ALL` order**: Defined as `(branch, child_order...)` ONLY when every child has a proven total order, emitted via literal branch column + explicit `ORDER BY` at observation points; otherwise `Unknown`. Never rely on physical union order or unordered `ROW_NUMBER()`.
14. **Cross-Set demand**: Fallible expressions inside `UNION ALL` branches are admitted only when the parent stage demands all rows and columns of that branch (no Filter, Limit, or column pruning above). Multiple fallible branches require order-independent error class proof, else refuse. `INTERSECT`/`EXCEPT` branches must be total. Refuse `volatile` and seeded draws inside Set children.
15. **Cardinality (`Rows`)**: Checked arithmetic; overflow yields explicit `Unknown` which can never satisfy any finite upper-bound proof. Preserve exact special cases (`0`, `min(L, Unknown) = L`, semi/anti/except bounded by `L`).

### 3.3 JOIN — Slice 3B (#16–#21)
16. **Emit native `JOIN ... ON` + explicit projection only**: Never emit `USING` or `NATURAL`; analyzer expands `NATURAL` (Spark multiset intersection), `USING` (left key type for inner/left, new `COALESCE` ID for full, hidden original keys still qualifier-accessible). Target witnesses: `natural_join_32–34`, `using_join_42`, `c_r2_identity`.
17. **Join key comparison**: Explicit casts via Spark comparison coercion; `<=>` lowers to `IS NOT DISTINCT FROM`. Float/Double keys use shared canonicalization from `emit.rs` on comparison keys only (never mutating output values).
18. **Strict totality (B1–B5)**: Any `Read` containing a `JOIN` requires all expressions and transitive dependencies to be proven total and deterministic. Fallible join predicates (B6) are opened incrementally per class with Spark source, stock source, and `local[1]`/`local[4]` snapshots.
19. **Volatile & seeded draws**: Refuse any `volatile` expression in a `Read` containing `JOIN` (due to stock volatile predicate pushdown), and refuse seeded draws after `JOIN`.
20. **Facts transfer**: Clear `unique`, order, ordinal, and group keys across join boundaries; clear `nonnull` and `constant` on NULL-padded sides; replay aggregate proofs with new `Rows`.
21. **Spark error classes**: Produce `AMBIGUOUS_REFERENCE`, `AMBIGUOUS_COLUMN_REFERENCE`, `CANNOT_RESOLVE_DATAFRAME_COLUMN` in analyzer (never leak stock ambiguity errors). Per Step 0 live Spark 4.3.0 probe, `CROSS JOIN ... ON` and `CROSS JOIN ... USING` behave as inner join with `ON`/`USING`.

### 3.4 Multi-Table Remote Distributed Scans — Track A Phase 3A (#22–#28)
22. **Separation of concerns**: Track A writes zero binder/placement code; JOIN belongs solely to Track B.
23. **Multi-scan `guard()`**: Validate all remote guards from typed leaf metadata; self-join allowed; differing probe owners omit affinity hint instead of failing.
24. **Exact `table_not_found` attribution**: Map to Spark `TABLE_OR_VIEW_NOT_FOUND(relation)` ONLY when `sql_location.primary` matches exactly one `RemoteSite` byte span (or when the executable has exactly one remote site). Otherwise return redacted internal error (never parse error text, guess the first table, map HTTP 404, or re-probe).
25. **Mixed inputs**: Refuse Remote + Arrow upload or local files (never degrade to `LocalScaleUp`). Allow at most one bounded inline `VALUES` import (≤32 rows, ≤8 KiB, no strings) alongside remote scans (Step 0 Spike 3 verified `DistributedCluster` routing holds under `--max-local-scan 0`).
26. **Discovery**: Per-operation, once per canonical target, fresh scan & guard per bind, bounded concurrency and target budget.
27. **Multi-stage cluster harness**: Update `scripts/diff/live_coordinator.py` for multi-stage assertions, independent left-table and right-table deletion failure tests, and SF12 scan-quota sizing.

### 3.5 Structured Logging (`logforth`) (#29–#32)
29. **Zero `RUST_LOG` leakage**: Allow ONLY `goose_connect` target (all other targets unconditionally `Off`); level configured solely via `GOOSE_CONNECT_LOG_LEVEL`. Verify against `logforth 0.30.1` source that `starter_log` does not wire an env filter. Test: `RUST_LOG=trace` + sentinel token must emit zero token bytes and zero `reqwest`/`hyper` logs.
30. **Readiness untouched**: `goose-connect listening on <addr>` stays direct stdout/stderr output (never through logger), byte-identical across all log levels and formats.
31. **Strict field allowlist**: Only enums and numbers (`read_finished`, `discovery_finished`, `remote_job_finished`, `remote_cleanup_failed`, `response_channel_closed`); never log `Debug` errors, `Status.message()`, SQL, URIs, paths, tokens, or user IDs. Verify with sentinel leakage tests across all levels.
32. **Lock version & init**: `log = { version = "0.4", features = ["kv"] }` and `logforth = { version = "0.30", features = ["starter-log"] }` matching stock GooseDB; initialize with `try_apply()` (fail startup on error); replace existing 3 `eprintln!` sites (keeping readiness direct).
