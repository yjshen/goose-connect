# File Reading Design Specification (Approved — Slices 1A / 1B / 1C)

Status: **Approved** (Design Roundtable: Lead + Claude Fable 5.2 + GPT-6.3 Astra; Fable 5.2 Gate `APPROVE-WITH-MINOR-NOTES`, all Section A & B notes incorporated and verified against Spark 4.3.0).
Principle: **Match Spark's contract, not its implementation artifacts.**

---

## 1. Core Architecture (`Op::Scan` & Decoupled Source Properties)

### 1.1 Decoupled Cardinality (`Rows`) and Ordering (`has_ordinal`)
`src/analyze/facts.rs::source(&Op, &mut Columns)` returns `SourceProperties`:
```rust
pub(super) struct SourceProperties {
    pub rows: Rows,        // { static_min_rows, static_max_rows }
    pub has_ordinal: bool, // true for Range, One, Local, Values; false for Op::Scan, Op::Empty
}
```
- Both `normalize()` and `schedule()` consume `SourceProperties` directly (no `Rows::exact(facts::source(...))`).
- `Op::Empty(cols)` registers `(id, Fact::default())` for every column in `cols`, with `rows = Rows::exact(0)` and `has_ordinal = false`. Because `normalize()` collapses any `static_max_rows == 0` plan to `Op::Empty` before `schedule()`, `Op::Empty` never triggers spurious `U-seed-source` or `U-peer-limit` rejections on 0-row queries.
- `Op::Scan(FileScan)` starts with `rows = Rows { static_min_rows: 0, static_max_rows: u64::MAX }`, `has_ordinal = false`, `unique = false`, and all output columns registered with `Fact::default()` (nullable, non-unique, non-constant).
- `src/read.rs::analyze()` snapshots `sess.conf.lock()?.clone()` BEFORE calling `analyze::analyze()`, so file I/O never holds the session config mutex.
- `docs/eval-semantics.md` Rule E documents unordered sources (`has_ordinal = false`) alongside ordered sources.

### 1.2 `Limit`, `Offset`, `peer_rows`, and Explicit Tradeoff
In `schedule()`:
```rust
let binding = count.is_some_and(|n| n.saturating_add(offset) < rows.static_max_rows);
if binding && p.prefix_risk {
    return Err(unsupported("limit-prefix", "unproved stopping row for a partial input"));
}
if binding || offset > 0 {
    p.peer_rows |= !unique;       // sticky across subsequent ops
    p.random_rows |= random_order;
}
let mut keys = order.clone();
if has_ordinal && (!unique || keys.is_empty()) {
    keys.push(SortKey { id: 0, desc: false, first: true });
}
```
- **Exact gate mapping**:
  - `df.select(a / b).show()` (ANSI on, `b` not proven non-zero): Rule S lifts deterministic `Project` above `Limit`; `Limit` sets `p.peer_rows = true`; lowering `a / b` hits **`U-peer-limit`**.
  - `df.where("a / b > 1").limit(5)` (fallible filter before binding limit): hits **`U-limit-prefix`**.
  - `df.select(a, b).show()`, `df.where("b != 0").select(a / b).show()`, `df.select(a / b).collect()` all run natively.
  - For FLOAT and DOUBLE, a surviving `b != 0` or `b != 0.0` excludes NULL and both signed zeros. Spark permits NaN through this comparison. It cannot cause a division-by-zero error. The proof covers direct columns and lossless FLOAT-to-DOUBLE widening. It implies no ordering or finiteness guarantee.
- **Explicit product tradeoff**: Rejecting fallible expressions above unsorted `LIMIT`/`show()` on `Op::Scan` is intentional until GooseDB provides a deterministic file-row ordinal virtual column.
- **Unordered `LIMIT` differential comparator**: For unordered `LIMIT n`, verify exact cardinality `min(n, full_len)` and multiset inclusion in the full result; for `ORDER BY k LIMIT n` with ties, compare the ordered key sequence with Spark. NULL and NaN each match their own kind. Signed zeros tie for sorting and remain distinct for row membership.

### 1.3 Seeded draws, `Op::Boundary`, and `verify_placed`
- **Seeded draws**: A seeded `rand` / `randn` / `uniform` / `randstr` is rejected in `schedule()` with `U-seed-source` whenever `!has_ordinal` (even after `Op::Sort`), unless it sits on a global aggregate's single row.
- **`Op::Boundary`**: Volatile projections (`rand()`, `uuid()`, etc.) over `Op::Scan` are rejected in Slice 1A with `U-draw-scan` rather than silently materializing arbitrarily large files via `AS MATERIALIZED`.
- **`verify_placed`**: Independently reconstructs `(has_ordinal, effective_order)` from `ops[0]`:
  - `Op::Scan` may appear ONLY at `ops[0]`, with unique non-zero column IDs.
  - When `!has_ordinal`: `Limit.order` must not contain `id == 0`; `Limit.order` may be empty if no `Op::Sort` precedes it; neither a seeded draw (outside a global aggregate's row) nor `Op::Boundary` may appear.
  - When `has_ordinal`: `Limit.order` must be non-empty, and `id == 0` is permitted only in `Limit.order`.
  - On ordered sources, unsorted slices and non-unique sort prefixes require the ascending source ordinal as their last key. The verifier reconstructs uniqueness from source and expression facts.
  - A filter consumes its last boolean slot directly or under a TRUE guard on a previously passed filter. Only truth of the terminal slot discharges its predecessor guards. Other consumers still require ordinary guard dominance.
  - If `Op::Scan` carries a hidden `row_anchor`, verifies it is a declared physical scan column with non-zero ID.

### 1.4 `dead_constant_raise` / `row_anchor` and 0-Column Projections
- **Locked policy for unconditional foldable raises on empty/filtered scans (probed against Spark 4.3.0)**:
  - `goose-connect` preserves uniform Rule E row-demand semantics (matching our existing `range(0)` contract): **every** `Tpl::Raise` on `Op::Scan` is row-anchored, so errors are raised only when a row actually reaches that operator.
  - Explicit 4-probe contract:
    1. `SELECT 1 DIV 0 FROM empty.parquet` → returns `[]` (Spark 4.3.0 eager `ConstantFolding` throws `DIVIDE_BY_ZERO`; documented as a known Spark over-evaluation difference in `docs/divergences.md`, identical to `SELECT 1 DIV 0 FROM range(0)`).
    2. `SELECT IF(a < 0, 1 DIV 0, 7) FROM empty.parquet` → returns `[]` (matches Spark 4.3.0).
    3. `SELECT 1 DIV 0 FROM one_row.parquet WHERE id < 0` → returns `[]` (same Rule E row-demand contract as probe 1).
    4. `SELECT 1 DIV id FROM one_row.parquet WHERE id < 0` → returns `[]` (matches Spark 4.3.0).
    5. `SELECT 1 DIV 0 FROM one_row.parquet` → throws `DIVIDE_BY_ZERO` (matches Spark 4.3.0).
- **`row_anchor` selection (ONLY when emitted plan contains at least one `Tpl::Raise`)**:
  1. Never pick column 0 blindly (could be missing/NULL literal, `Binary`/`Variant`, or unread).
  2. Choose a physical column present in **every** resolved file of the scan whose Spark type is a conversion-safe scalar (`Boolean`, `Byte`, `Short`, `Int`, `Long`, `Float`, `Double`, `Date`, `Timestamp`, `Decimal`, `String`), preferring an already-live column; if none is live, project one such physical column internally as the hidden anchor.
  3. If no such physical column exists in every file (e.g. all declared columns are missing), reject with `U-scan-raise-anchor`.
  4. Emit `substring(coalesce(CAST(_anchor AS VARCHAR), ''), 1, 0)`.
  5. Mandatory Slice 1A regression tests proving GooseDB does NOT constant-fold the anchor: 0-row Parquet, `REQUIRED` non-null Parquet column, single-value constant Parquet column (`min == max` stats).
- **0-column projections & 0-column schemas**:
  - `SELECT 1 FROM scan` (0 physical data columns needed, >= 1 output columns): emit `SELECT 1 AS _row FROM read_parquet(...)` (no payload column projected, enabling GooseDB `projection_pruning` / `ZeroColumnCursor`).
  - Truly 0-column schemas (e.g. empty CSV/JSON file returning `struct<>`): reject with `U-scan-empty-schema`.

---

## 2. File Enumeration & Wire Errors (`src/files/paths.rs`, `src/errors.rs`)

### 2.1 Server-Side Path Resolution
All path discovery runs in Rust; GooseDB only receives validated literal local file paths.
- **URI & root handling**:
  - Accept local paths, `file:/abs/path`, `file:///abs/path` (relative paths resolved against server cwd; NO `%20` percent-decoding during resolution OR error formatting).
  - Remote URI schemes (`s3://`, `gs://`, `abfs://`, `hdfs://`, `http://`, `https://`) → `U-source-uri`.
  - Optional `GOOSE_CONNECT_ROOT` allowlist: validated AFTER `canonicalize()` (symlink resolution), rejecting escapes with `U-source-root` while keeping user-provided paths in diagnostics.
- **Glob & existence checks (BEFORE hidden-file filtering)**:
  - Inputs are always treated as globs (`*`, `?`, `[...]`); any opening brace or backslash rejects with `U-scan-glob`.
  - Missing path or glob matching 0 paths → **`PATH_NOT_FOUND`** (`SparkExceptionKind::PlainAnalysis`, SQLSTATE `42K03`, `path = "file:/abs/path"` single-slash Hadoop format), **regardless** of whether `.schema(...)` was supplied.
  - Globs matching directories expand those directories. Keep input-root order and sort matches lexically within each root. Repeated roots, overlaps and symlink aliases each contribute a separate scan. The 128-file cap counts occurrences.
  - Check the listed path and canonical target at bind time and again before native execution. Compare file kind, length, modification time and Unix device/inode. Missing files report `FAILED_READ_FILE.FILE_NOT_EXIST`. Replacement reports `U-scan-runtime`. A check and the engine's subsequent open are separate operations. Metadata cannot detect all concurrent changes or rewrites preserving every recorded attribute.
  - After glob resolution, if any **resolved file path** still contains glob metacharacters (`*`, `?`, `[`, `{`), reject with `U-scan-path` so GooseDB never re-interprets a literal filename as a glob.
- **Spark hidden-file, summary-file, zero-byte, and directory rules (verified against live Spark 4.3.0)**:
  - Hidden/ignored names: starting with `.`, starting with `_` (when NOT containing `=`), or ending with `._COPYING_`. Applied consistently BOTH inside directories AND to explicitly targeted hidden files/globs (e.g. `/ds/_x.parquet`, `/ds/_*.parquet`: path exists → hidden filter drops it → 0 data files → `UNABLE_TO_INFER_SCHEMA` without schema, `[]` with schema — verified live on Spark 4.3.0!).
  - Explicitly named hidden directories are listing roots. Ignore hidden children before following symlinks or checking the allowlist. A streaming commit log (`_spark_metadata`) requires a metadata-aware index and rejects with `U-parquet-summary`.
  - Parquet summary files (`_common_metadata`, `_metadata`): detected separately; if present in a directory in Slice 1A, reject with `U-parquet-summary`.
  - Subdirectories under a directory input root:
    - Any non-hidden `k=v` subdirectory under input root → `U-hive-partition`.
    - Any other non-hidden subdirectory under input root → `U-scan-subdir`.
    - If the input root ITSELF is `/ds/p=1` or `/ds/p=1/part.parquet`, it is NOT treated as a Hive partition (matching Spark `PartitioningAwareFileIndex`).
  - Zero-byte Parquet files (verified live on Spark 4.3.0): skipped during both schema inference and execution! If all resolved Parquet files are zero-byte: without `.schema(...)` → `UNABLE_TO_INFER_SCHEMA`; with `.schema(...)` → `Op::Empty`.
  - Empty directory (0 non-hidden data files): without `.schema(...)` → **`UNABLE_TO_INFER_SCHEMA`** (`SparkExceptionKind::PlainAnalysis`, SQLSTATE `42KD9`, `format` = `"Parquet"` / `"CSV"` / `"JSON"`); with `.schema(...)` → `Op::Empty(cols)`.
  - File count cap: default 128 files (`U-scan-files`); if emitted multi-file SQL exceeds the 1 MiB budget, it fails cleanly with `U-expansion`.
- **Format normalization**:
  - Case-insensitive short names (`parquet`, `csv`, `json`); empty/omitted format in `load()` uses `spark.sql.sources.default` (default `"parquet"`).
  - Unimplemented Spark formats (`orc`, `text`, `xml`, `avro`, `iceberg`, etc.) → `U-format`.

### 2.2 Wire Errors (`src/errors.rs`, `src/from_proto.rs`, `src/read.rs`)
- Add `PATH_NOT_FOUND` (`PlainAnalysis`, `42K03`, `path`, `"Path does not exist: <path>."`).
- Add `UNABLE_TO_INFER_SCHEMA` (`PlainAnalysis`, `42KD9`, `format`, `"Unable to infer schema for <format>. It must be specified manually."`).
- Add `FAILED_READ_FILE.CANNOT_READ_FILE_FOOTER` (`SparkException`, `KD001`, `path`) and `FAILED_READ_FILE.FILE_NOT_EXIST` (`SparkException`, `KD001`, `path`) for corrupt footers / TOCTOU disappearance at execute time; other unproved runtime scan errors map cleanly to `U-scan-runtime` (including `read.rs:236` physical type mismatch, never `INTERNAL_ERROR`).
- Fix `src/from_proto.rs:51-60`: `COLUMN_ALREADY_EXISTS` uses `PlainAnalysis`; file schemas apply `asNullable` recursively.

---

## 3. Slice 1A — Native Parquet Specification

### 3.1 Footer-Based Schema Discovery & Strict Whitelist
- Inspect each resolved non-zero-byte file's footer directly with `parquet` (`60.3.0`, already in `Cargo.lock`).
- **Spark metadata (`org.apache.spark.sql.parquet.row.metadata`)**: when present, parse it as authoritative; if it disagrees with the footer-derived schema (names, types, or order) or contains non-empty field metadata (e.g. `CHAR`/`VARCHAR` annotations), reject with `U-parquet-type`.
- **Legacy calendar metadata**: if footer key-value metadata carries `org.apache.spark.legacyDateTime` or `org.apache.spark.legacyINT96`, reject cleanly with `U-parquet-legacy-datetime`. Compare `org.apache.spark.version` as a string. Reject versions below `3.0.0` and INT96 files below `3.1.0` with the same refusal. Non-Spark-written pre-1582/1900 dates are documented as an explicit rebase exemption in `docs/divergences.md`.
- **Non-default session confs**: reject non-default `spark.sql.caseSensitive=true`, `spark.sql.parquet.binaryAsString=true`, `spark.sql.parquet.int96AsTimestamp=false`, or unsupported rebase settings with `U-parquet-conf`. Both read modes default to Spark v4.3.0's `CORRECTED` and accept `CORRECTED` or `EXCEPTION` (rejecting `LEGACY`). The ancient-date exemption above applies to `EXCEPTION` on non-Spark writers.
- **Strict `(Parquet Physical + Logical) → (Spark T, GooseDB Phys)` Whitelist** (every supported row has a dedicated test fixture):
  - `BOOLEAN` → `(T::Boolean, Phys::Boolean)`
  - `INT32` + `INT(8, signed)` → `(T::Byte, Phys::Int8)`
  - `INT32` + `INT(16, signed)` → `(T::Short, Phys::Int16)`
  - `INT32` (unannotated or `INT(32, signed)`) → `(T::Int, Phys::Int32)`
  - `INT64` (unannotated or `INT(64, signed)`) → `(T::Long, Phys::Int64)`
  - `FLOAT` → `(T::Float, Phys::Float32)`
  - `DOUBLE` → `(T::Double, Phys::Float64)`
  - `DECIMAL(p, s)` with `0 <= s <= p <= 38` and valid physical width (`INT32` `p <= 9`, `INT64` `p <= 18`, `FIXED_LEN_BYTE_ARRAY` width 1 through 16 bytes with the corresponding maximum precision, or `BYTE_ARRAY`) → `(T::Decimal(p, s), Phys::Decimal(p, s))`
  - `BYTE_ARRAY` + `STRING`/`UTF8` → `(T::String, Phys::Utf8)`
  - `BYTE_ARRAY` / `FIXED_LEN_BYTE_ARRAY` (unannotated) → `(T::Binary, Phys::Binary)` (add `T::Binary => Phys::Binary` to `emit::physical()` and verify Arrow binary passthrough)
  - `INT32` + `DATE` → `(T::Date, Phys::Date32)`
  - `INT64` + `TIMESTAMP(isAdjustedToUTC=true, MILLIS|MICROS)` → `(T::Timestamp, Phys::TimestampMicros)`
  - `INT96` → `(T::Timestamp, Phys::TimestampMicros)`. The physical value represents a UTC instant. Apply the session time zone before `hour(ts)` or `CAST(ts AS DATE)`.
  - **Rejected with `U-parquet-type`**: `TIMESTAMP(isAdjustedToUTC=false, *)` (`TIMESTAMP_NTZ`), `TIMESTAMP(NANOS)`, `UINT8/16/32/64`, `TIME`, `UUID`, `FLOAT16`, `ENUM`, `JSON`, `BSON`, `UNKNOWN`/`Null`, invalid/oversized `Decimal`, `LIST`/`STRUCT`/`MAP`/`VARIANT`, repeated groups.

### 3.2 Multi-File Alignment, Explicit `.schema(...)`, and SQL Quoting
- **Multi-file schema check (without explicit `.schema(...)`)**:
  - Compare ordered `(exact_name, Spark T)` lists across all resolved non-zero-byte files. Any difference in column names, casing, order, or types rejects with `U-parquet-schema-merge` (making local FS listing order irrelevant!).
  - Case-colliding duplicate columns within a single file (`a` and `A`) reject with `U-case-collision`.
- **Explicit `.schema(...)`**:
  - Require a struct with scalar fields from the whitelist above. Reject nonempty field metadata, DDL comments and CHAR/VARCHAR before conversion to the internal schema. Check for duplicate names after resolving paths and report the first sorted lowercase duplicate.
  - Both declared and physical fields require nonempty ASCII names without NUL. Reserve `_tmp_metadata_row_index` in every casing. Violations return `U-parquet-type`.
  - Case-insensitive match against each file's physical columns; multiple physical case variants matching one declared column → `U-case-collision`.
  - Missing column in a file → `CAST(NULL AS <goose_type>) AS _<id>`.
  - Extra column in a file → ignored.
  - Physical-vs-declared type mismatch → `U-parquet-schema-cast`.
  - Note: validating footers during `analyze` even when `.schema(...)` is supplied (whereas Spark validates at `execute`) is documented in `docs/divergences.md`.
- **SQL emission & quoting**:
  - Normally emit each non-zero-byte file as a single literal `read_parquet('<quoted_path>')` (validated literal files only), projecting aligned columns and combining multiple files with `UNION ALL`.
  - A file containing only zero-row groups can have no data page (PyArrow uses offset 0). When the footer and all groups agree on zero rows, emit a typed empty branch and retain the file for fingerprint checks. Files with no row groups still use the native reader.
  - Quote all Parquet column identifiers with `quote_ident` (`"..."` with `""` escaping, rejecting empty names and `\0`); test with `"`, `;`, spaces, and SQL keywords in column names and spaces/quotes in paths.
- Slice 1A requires explicit paths. All reader options, including `path` and `mergeSchema=false`, return `U-parquet-option`.

### 3.3 Scalar preview

`ShowString` accepts scalar fields with an explicit time zone for microsecond timestamps. Supported zones include IANA names, fixed offsets, UTC and Z. Unsupported types, invalid date ranges and budget exhaustion return `U-show`. Retained rows and rendered UTF-8 output each have an 8 MiB budget. Truncation measures UTF-16 units as text is escaped or binary is encoded. Output padding consumes the byte budget before allocation.

Spark v4.3.0 `Dataset.showString` emits a single footer without a trailing newline. Vertical previews with zero displayed rows emit `(0 rows)` even when another row exists.

---

## 4. Phased Delivery Plan (Slice 1A → Slice 1B → Slice 1C)

1. **Slice 1A (Now)**: Unified `Op::Scan`, `SourceProperties`, `verify_placed`, `row_anchor`, `Phys::Binary`, wire errors, `src/files/paths.rs`, and **Native Parquet** + dedicated Parquet unit/integration/Spark 4.3.0 diff fixtures + multiset-subset diff comparator.
2. **Slice 1B (Next)**: **CSV (C2)** — Spark-exact Rust CSV tokenizer, full-file `inferSchema`, Spark CSV converters, `.csv.gz` (`flate2`), running over a shared bounded-memory `ParsedFile` adapter on `Op::Scan` (`Analyze`-only inference vs `Execute`-time batch decode + `import_arrow_stream`, explicit size/row/column caps → `U-scan-size`, cancellation).
3. **Slice 1C (After 1B)**: **JSON (J1)** — Spark-exact Rust JSON inference + raw-token decoder (`serde_json` `raw_value`, Jackson-compatible single quotes / bare `NaN`/`Infinity`, strict token rules, `1.50 -> "1.50"`, Decimal(38), `_corrupt_record`, `QUERY_ONLY_CORRUPT_RECORD_COLUMN`, `COLUMN_ALREADY_EXISTS`, `.json.gz`, preserving `multiLine` in `ir::FileFormat::Json`) sharing the same `ParsedFile` adapter.
