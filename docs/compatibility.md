# goose-connect compatibility guide

## 1. Client and execution mode

Use the [default PySpark 4.3.0 Connect client](../README.md#run). The server
accepts reattachable `ExecutePlan` requests. A successful stream ends with
`ResultComplete`, and `ReleaseExecute` acknowledges the session and operation
IDs. A failed query ends with an error status. Closing a stream cancels
the query. The server keeps no replay buffer or operation registry, so
`ReattachExecute` and `Interrupt` return `UNIMPLEMENTED [U-command]`.

The server runs reads in embedded GooseDB. Unsupported operations, including
writes and DDL, return numbered gRPC `UNIMPLEMENTED` errors. There is no JVM
fallback. See [evaluation semantics](eval-semantics.md) for error and
evaluation rules.

---

## 2. Supported queries

> The [divergence ledger](divergences.md) lists unsupported features, their rejection IDs and executable repros. Most refusals happen at binding. Value-dependent guards can also refuse a row during execution.

| Subsystem | Implemented | Not Yet Implemented (`UNIMPLEMENTED`) |
|---|---|---|
| **Sources** | `Range`, single-row (`One`), literal `VALUES`, `LocalRelation`, [local Parquet](file-reading-design.md) | JSON, CSV, text, catalog tables, Iceberg/Delta |
| **Operators** | `Project`, `Filter`, `Sort`, `Limit`, `Offset` | `Join`, `Aggregate` / `GROUP BY`, `Window`, `Generate` (`explode`), scalar and predicate subqueries, CTEs, set ops (`UNION`) |
| **Actions** | `collect()`, `toLocalIterator()`, `take()`, `show()` on local Parquet | `show()` on other sources, writes, artifact upload |
| **Data types** | `BOOLEAN`, `TINYINT`, `SMALLINT`, `INT`, `BIGINT`, `FLOAT`, `DOUBLE`, `DECIMAL(p, s)`, `STRING` (default binary collation), `DATE`, `TIMESTAMP`, `TIMESTAMP_NTZ`, `NULL`, `BINARY`, `ARRAY`, `STRUCT`, `MAP` (constructors, accessors, sizing, null/empty casts, lossless `goose.variant_bin` output) | Complex-type comparisons/sorting/grouping, complex element casts, Parquet/LocalRelation nested scans, `INTERVAL`, `VARIANT`, non-default collations |
| **Expressions** | Arithmetic (`+ - * / div % pmod`), unary `+/-`, comparisons (`= != < <= > >= <=>`), logic (`AND OR NOT`), `IS [NOT] NULL`, `IF`, `CASE`, `COALESCE`, `BETWEEN`, `CAST`, `rand`, complex constructors/accessors/sizing (`array`, `struct`, `named_struct`, `map`, `[]`, `.field`, `c.*`, `element_at`, `try_element_at`, `get`, `size`, `cardinality`, `array_size`), plus bound scalars (`abs`, `round`, `ln`/`log` with E1, `substring`, `concat_ws`, `to_date` subset, `date_add`, `current_timestamp`, `current_date`, etc.) | Remaining Spark built-ins, Python/Scala UDFs, higher-order lambdas (`transform`, `filter`, `aggregate`) |

The following limits apply within the implemented scalar families.

| Input or operation | Rejection IDs |
|---|---|
| Datetime unit keywords, extended years, generator aliases and field access on untyped NULL | `U-timestamp-unit`, `U-literal`, `U-generator`, `U-field-extract` |
| Unsupported DDL types, named arguments and TRY over implicit nonnumeric conversions | `U-type`, `U-named-arg`, `U-try-eval` |
| Binary substring and array arguments to concat_ws | `U-binary-substring`, `U-concat-ws-array` |
| Dynamic date formats, unsupported patterns, formatted date inputs and legacy string day counts | `U-constant-argument`, `U-datetime-pattern`, `U-to-date-input`, `U-date-add-string-days` |
| Out-of-range rounding scale, decimal precision or floating magnitude | `U-round-scale`, `U-round-precision`, `U-round-double-range` |
| Shared Boolean factors with unproved failure order | `U-boolean-factor` |

---

## 3. Value Semantics

For every query `goose-connect` answers without error or rejection, column names, Spark data types, nullability, row multiplicity, and top-level `ORDER BY` ordering follow Apache Spark 4.3.0's documented and tested specification:

- **ANSI mode (default `spark.sql.ansi.enabled=true`)**: checked integral and decimal arithmetic (`ARITHMETIC_OVERFLOW`, `DIVIDE_BY_ZERO`), strict casts (`CAST_INVALID_INPUT`, `CAST_OVERFLOW`), strict array indexing (`INVALID_ARRAY_INDEX_IN_ELEMENT_AT`).
- **Legacy mode (`spark.sql.ansi.enabled=false`)**: supported for the bound slice and gated against Spark 4.3.0's non-ANSI golden tests (`U-legacy-narrowing` rejects unproved narrowing cases).
- **Floating point**: `NaN = NaN` in equality and sorting; `-0.0` is preserved in output values (including `IF`/`CASE` branches, where `goose-connect` requires bit-exact contextual equivalence instead of imitating Spark's Scala `Any ==` `SimplifyConditionals` folding bug that produces `[-0.0, -0.0]` for `IF` vs `[0.0, 0.0]` for `CASE`) while remaining equal to `0.0` in `=`, `ORDER BY`, and (once implemented) `GROUP BY` and `JOIN`.
- **Decimals**: Spark precision/scale promotion and `HALF_UP` rounding.
- Unbounded `collect()` and `toLocalIterator()` without a top-level `ORDER BY` guarantee the row multiset, including duplicates. `take`, `LIMIT` and `OFFSET` use the source ordinal for an unsorted prefix. Explicit sort peers can appear in any order.
- `IF(NULL, 1, 2)` returns `2`. An untyped NULL predicate in `WHERE` or `CASE WHEN` still fails analysis.
- Under full demand, a deterministic filter runs before a sort. The planner rechecks partial keys after filtering and rejects unproved comparator demand with `U-sort-key-lazy`.
- **Value-sensitive rejections**: `U-range-overflow`, `U-element-at-null-index`. See the [ledger](divergences.md) for examples.

---

## 4. Evaluation & Error Semantics ("Match Spark's Contract, Not Its Implementation Artifacts")

`goose-connect` follows three operational rules:
1. **Specified semantics and wire identity**: strict Spark 4.3.0 parity (values, types, nullability, ANSI/legacy/`TRY` behavior, and wire `ErrorInfo`).
2. **Unspecified evaluation, optimizer, and physical artifacts**: sound, deterministic own semantics (**a query raises if and only if an expression whose value is needed fails**), independent of Spark's `local[1]` vs `local[4]`, `codegen`, `subexpressionElimination`, or Scala runtime quirks.
3. **Asymmetric migration safety**: never silently break a working Spark query; where GooseDB cannot yet realize need-based evaluation safely, reject cleanly with a numbered `UNIMPLEMENTED` (`U-...`).

### 4.1 Where Spark Raises and `goose-connect` Returns Values (Safer Behavior)

| Pattern | Minimal SQL Repro | Spark 4.3.0 | `goose-connect` | Why |
|---|---|---|---|---|
| **Dead-branch constant folding** | `SELECT id FROM range(0) WHERE id > 5 AND 1 / 0 = 1` | May raise `DIVIDE_BY_ZERO` during Catalyst `ConstantFolding` | Returns 0 rows | Failed constant folds never raise at plan time; evaluated only if reached |
| **Short-circuited CSE hoisting** | `SELECT id <> 0 AND (1 / id + 1 / id) > 0 FROM range(1)` | Raises `DIVIDE_BY_ZERO` with default `skipForShortcutExpr=false` | Returns `FALSE` | Never hoists a fallible expression out of a short-circuited branch |
| **Eager `ConvertToLocalRelation`** | `SELECT id FROM (SELECT id, 10 DIV id AS x FROM VALUES (0),(1) t(id)) WHERE id > 0` | May raise on unused row 0 during optimization | Returns `[1]` | Unused/filtered-out rows do not evaluate output-only expressions |
| **Signed-zero `IF`/`CASE` branch folding** | `SELECT IF(id = 0, -0e0, 0e0), CASE WHEN id = 0 THEN -0e0 ELSE 0e0 END FROM range(2)` | Folds to `[-0.0, -0.0]` for `IF` and `[0.0, 0.0]` for `CASE` (Scala `Literal.equals` boxed `Any ==` bug) | Returns `[-0.0, 0.0]` for both | S6 requires bit-exact contextual equivalence (`to_bits()`), preserving `CAST(x AS STRING)` and `atan2(x, -1e0)` |
| **Non-associative checked/`TRY` & float arithmetic** | `SELECT try_add(try_add(id, 9223372036854775807), 1) FROM range(-1, 0)` or `((a + c) + b) = (a + (c + b))` on `(1e16, 1e0, -1e16)` | `ReorderAssociativeOperator` folds `try_add(MAX, 1)` to `NULL` (or throws on `(id + MAX) + 1`); `Add.canonicalized` folds float/TRY comparisons to `TRUE` | Returns `9223372036854775807` and `FALSE` | Preserves strict left-to-right ANSI/TRY and IEEE-754 semantics instead of imitating Spark's pre-ANSI associativity bugs (see [eval-semantics.md](eval-semantics.md)) |

### 4.2 Where `goose-connect` Rejects or May Differ Where Spark Succeeds (Migration Hazards)

| Pattern | Minimal SQL Repro | Spark 4.3.0 | `goose-connect` | Workaround |
|---|---|---|---|---|
| **Fallible filter under binding `LIMIT` (`take()`, `head()`, `first()`)** | `SELECT id FROM range(100) WHERE 100 DIV (id - 50) <> 0 LIMIT 1` | May return row 0 before hitting row 50 (`local[1]`) | Rejects with `[U-limit-prefix]` (pending GooseDB K4) | Add `ORDER BY`, use `try_divide(...)`, or make predicate provably total |
| **Unproved fallible sort key** | `SELECT id FROM range(1, 5) ORDER BY id DIV 4, 10 DIV (id - 4)` | Skips secondary key on non-tied rows (`local[1]`) | Rejects with `[U-sort-key-lazy]` (pending GooseDB K5) | Use `try_divide` or filter invalid rows before `ORDER BY` |
| **Peer-sensitive `LIMIT` above fallible projection** | `SELECT 10 DIV id FROM range(4) ORDER BY id % 2 LIMIT 1` | Depends on peer order | Rejects with `[U-peer-limit]` | Add a unique tie-breaker key to `ORDER BY` |
| **Volatile-guarded fallible expression** | `SELECT IF(rand() < 0.5, 10 DIV id, 0) FROM range(1)` | Non-deterministic | Rejects with `[U-random-guard]` | Remove fallible op from random-guarded branch or use `try_*` |
| **Fallible `VALUES` cells** | `SELECT * FROM VALUES (1, 1/0), (2, 1/1) t(a, b) WHERE a = 2` | Raises `INVALID_INLINE_TABLE.FAILED_SQL_EXPRESSION_EVALUATION` | Rejects with `[U-local]` | Compute expressions in a `SELECT` over valid literals |
| **Same-row competing division errors** | `SELECT (id + 9223372036854775807) DIV (id - 1) FROM range(1, 2)` | Codegen reports `DIVIDE_BY_ZERO`; interpreted reports `ARITHMETIC_OVERFLOW` | Follows Spark's interpreted contract (`ARITHMETIC_OVERFLOW`) | Do not depend on which error wins when two subexpressions fail on the same row |
| **ANSI overflow bypassed by Spark `ReorderAssociativeOperator`** | `SELECT (id + 9223372036854775807) + (-1) FROM range(1, 2)` | Returns `9223372036854775807` (while `(id + 9223372036854775807) - 1` raises `ARITHMETIC_OVERFLOW`) | Raises `ARITHMETIC_OVERFLOW` (`D10-ansi-overflow-reassoc`) | Parenthesize constants explicitly (`id + (9223372036854775807 + (-1))`) or use `try_add` |

---

## 5. Nondeterministic & Partition-Dependent Functions

A projection materializes each random draw once. A later expression reading that value stays lazy. Cast-chain checks still inspect its producer. If a fallible input or its evaluation depends on a draw, the planner returns `U-random-guard`.

- **`rand(seed)` / `randn(seed)`**: Spark initializes seeded RNG per physical partition (`XORShiftRandom(seed + partitionIndex)`), so Spark produces different values between `local[1]` and `local[4]`. Seeded `rand`, `randn`, `uniform` and `randstr` draw Spark's `XORShiftRandom(seed + partitionIndex)` stream, so a draw on a one-row source (partition 0) is bit-exact. Over more rows the partition index is GooseDB's driver index, which need not match Spark's session layout (D8). D8 checks domain, sharing of equal seeds, schema and deterministic outputs for the named SEEDED probes. It does not certify bit-for-bit equality.

---

## 6. Wire Errors & Diagnostic Limitations

When a query fails with a deterministic Spark error:
- `goose-connect` returns gRPC `INTERNAL` with `google.rpc.ErrorInfo` (`domain = "org.apache.spark"`, `reason`, `classes`, `errorClass`, optional `sqlState`, and `messageParameters`).
- PySpark reconstructs the standard exception subclass (`ArithmeticException`, `NumberFormatException`, `AnalysisException`, `DateTimeException`, etc.) with working `e.getCondition()` and `e.getSqlState()`.
- Resolution failures `AMBIGUOUS_REFERENCE` and `FAILED_FUNCTION_CALL` use plain `AnalysisException`. CheckAnalysis errors use `ExtendedAnalysisException`.
- A zero step in a protobuf Range produces a plain JVM `IllegalArgumentException` without condition, SQLSTATE or message parameters. A condition-bearing argument error uses `SparkIllegalArgumentException`.
- **Known diagnostic limitations**:
  - `FetchErrorDetails` (`errorId`), Spark `QueryContext` source snippets, and JVM stack traces are not emitted.
  - Message prose is rendered from Spark 4.3.0 templates; long messages (>2048 B) and parameter values (>1024 B metadata budget) are safely truncated at UTF-8 boundaries while preserving `classes`, `errorClass`, and `sqlState`.
  - Literal parameters stay in the compiled statement. A dynamic string longer than 20 characters carries an explicit trailing ellipsis in the interim error marker. Numeric parameters have 40 characters available.
  - When multiple independent rows fail concurrently, any one of the needed failures may be reported.
  - `UNIMPLEMENTED [U-<id>]` returns gRPC `UNIMPLEMENTED` with `ErrorInfo` (`domain = "goose-connect"`, `rejectionId = "U-<id>"`), outside Spark's exception hierarchy.

---

## 7. Engine-Dialect Risks & Configuration Policy

- **Engine-dialect areas audited per function**: Java regex vs Rust regex, Java `DateTimeFormatter` patterns (`U-datetime-pattern`), `StrictMath` (fdlibm via E1; `U-strict-math` otherwise) vs `java.lang.Math` (rejected until a tolerance policy exists), Unicode case mapping, float-to-string formatting, and hash functions.
- **Configuration policy (default-deny)**:
  - **Honored**: `spark.sql.ansi.enabled`, `spark.sql.session.timeZone`, `spark.sql.legacy.sizeOfNull` (when ANSI is off).
  - **Accepted no-ops** (physical execution flags): `spark.sql.codegen.*`, `spark.sql.subexpressionElimination.*`, `spark.sql.optimizer.collapseProjectAlwaysInline`, `spark.sql.optimizer.avoidDoubleFilterEval`.
  - **All other non-default `spark.sql.*` keys**: rejected fail-closed with `[U-configuration]`.

---

## 8. How Compatibility Is Measured

Compatibility is gated continuously against:
1. **Spark 4.3.0 `SQLQueryTestSuite` golden files** (4,627 extracted SQL cases including ANSI-on and ANSI-off suites).
2. **Ported Spark 4.3.0 expression test suites** (per-function unit tests).
3. **PySpark 4.3.0 Wire Error integration tests** (exception classes, `getCondition()`, `getSqlState()`, `UNIMPLEMENTED` separation).
4. **Differential probe suite** against Spark 4.3.0 `local[1]` and `local[4]` with Needness Witness verification (0 value mismatches and 0 C regressions required).
