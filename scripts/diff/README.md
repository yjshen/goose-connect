# Spark Connect differential suite

Use the [compat environment](../compat/README.md) with PySpark 4.3.0.
Run against disposable local servers. Some cases create and drop tables,
manage views, or access local files on servers that support those operations.
The client and reference servers must see the same paths.

Build and start Goose from the repository root.

```bash
cargo +1.101 build
TZ=UTC GOOSE_CONNECT_ADDR=127.0.0.1:15321 target/debug/goose-connect
```

In a second terminal, run the full suite and check the results against the
[divergence ledger](../../docs/divergences.md) and checked-in Spark snapshots.

```bash
scripts/diff/run sc://localhost:15321 tmp/goose.jsonl
scripts/diff/compare tmp/goose.jsonl \
  --ansi-witness scripts/diff/snapshots/ansi-witness.jsonl \
  --b-mechanisms scripts/diff/snapshots/b-mechanisms.json
tmp/compat/venv-4.3.0/bin/python -B scripts/diff/test_diff.py
```

A full run records 6,665 observations. The comparator checks 6,605 cases
against both Spark masters. It reports the [60 standalone probes](probes.py)
separately. The default build must produce the exact refusal ID and phase
for 53 probes and the expected typed rows for seven controls.

The file probes write temporary fixtures under the client temp directory.
The default server can leave `GOOSE_CONNECT_ROOT` unset. The Rust test
`files::tests::configured_root_is_enforced_during_binding` sets the variable
in an isolated process and checks a symlink pointing outside the root.

Run the [live Parquet comparison](parquet_scan.py) against a Spark 4.3.0
reference and Goose on the same filesystem. Use the authentication environment
of the reference server. The comparison checks schema and row multiplicity,
including repeated paths, overlapping globs, hidden files, zero-byte inputs,
empty projections, unordered limits and ordered limits that split a tie.
The comparator preserves exact row types and signed zeros. Sort-key ties
include both signs of zero. It compares ordered NULL and NaN keys with Spark.

```bash
tmp/compat/venv-4.3.0/bin/python -B scripts/diff/parquet_scan.py sc://localhost:15322 sc://localhost:15321
```

For a focused repro, append one or more names to the command. Inspect the
JSONL directly. The comparison gate requires a complete run.

```bash
scripts/diff/run sc://localhost:15321 tmp/probe.jsonl c_probe_sort_key_lazy
```

The range probes retain their compact snapshot format. The unbounded iterator
checks every ID once and reports the minimum. The collection validates the
complete sorted multiset. Both `take(3)` calls preserve observed order.

The report also shows a [read slice](slice.txt). This fixed list covers
Range, LocalRelation, VALUES, projection, filters, ordering and limited prefixes,
scalar arithmetic, casts, conditions and random placement. It includes the
configuration, iteration, nested-cast and signed-zero refusal probes. An
unsupported signature stays in the denominator. Cases requiring joins, CTEs,
grouping, windows, other functions, file sources or writes remain in the
full run only. Keep the list independent of planner results. The gate rejects
duplicate or missing case names. Unseeded probes summarize the random column
and preserve the ordered deterministic columns. Equal-seed identities remain
strict. D8 records observable seeded draws and their effects on filtering and
sorting until E1 implements Spark's partition-specific stream. Even a chance
match stays D8. The comparator checks the schema, value domain, row membership
and same-seed sharing where applicable.

## Stock Coordinator

Set `GOOSE_CONNECT_COORDINATOR_URL` to the HTTP(S) base URL of a stock
Coordinator to run reads remotely. Omit it for Embedded. The optional
`GOOSE_CONNECT_TOKEN` supplies bearer authentication. With a token, HTTP
is allowed only on `127.0.0.1`, `::1` and `localhost`. Other hosts require
HTTPS. Requests bypass system proxies. Remote cannot use the Embedded-only
`e1` feature. A positive
`GOOSE_CONNECT_TIMEOUT_MS` sets the read deadline and server job timeout
(default 30000 ms). Completion requires a matching physical schema, explicit
Arrow EOS, HTTP EOF and a successful job with the exact decoded row count.
Each Arrow frame is limited to 64 MiB, including at most 16 MiB of metadata.

Remote accepts qualified table names through SQL and `spark.table()`.
`GOOSE_CONNECT_CATALOG_MAP=main=main,lake=warehouse` maps Spark catalog
names to Goose mounts. The first component selects a configured mount,
the last names the table and any intervening components form the namespace.
The map is empty by default. An unset or empty variable disables named
remote reads, including `main.orders`. Unqualified names stay local.
Relation components cannot contain quotes, wildcards, dots, path separators,
colons, whitespace or control characters. Names that GooseDB could interpret
as data locations, such as `main.parquet`, are rejected before discovery.
Keep mapped mounts present while serving requests. If a mount disappears,
GooseDB can reinterpret its name as a namespace on the default mount.

`spark.read.format("iceberg")` requires one mapped identifier or allowed URI
and exactly one option, a non-negative 64-bit `snapshot-id`. The gateway
pins that ID in discovery and execution. Ordinary managed reads follow the
catalog's current binding. URI reads are disabled by default. Set
`GOOSE_CONNECT_ICEBERG_URI_ALLOWLIST` to comma-separated directory prefixes,
for example `s3://bucket/warehouse,gs://other/data`. Matching is literal at
path boundaries. Unknown schemes, local paths, credentials, query strings, fragments, escaped
paths and dot segments are rejected. Choose prefixes and mount grants for
every caller of this gateway. All Spark sessions share the gateway bearer.
HTTP 401/403 and `auth_required` return `UNAVAILABLE`. A job reporting
`access_denied` returns `PERMISSION_DENIED`. Only a structured
`table_not_found` identifies a missing Spark table.

Analyze and Execute each run a fresh ephemeral read-only `LIMIT 0` per
distinct target and snapshot. The gateway checks the Arrow schema against
the terminal job record, including column order and nullability. It exposes
the GooseDB SQL type view of signed integers, booleans, floats, doubles,
Spark-compatible Decimal128, strings, binary and dates. Original Iceberg
logical distinctions such as UUID versus string may be lost. Timestamps
and extension-typed columns are rejected. Column names must be nonempty,
ASCII and unique ignoring case. The analyzer treats remote columns as
nullable because a table can change after discovery. Case-sensitive
resolution is unsupported. Execution projects quoted source names and
checks the output types and width. Replacing a table between the probe and
execution with one having identical names and types can go undetected.

Remote rejects gateway Parquet paths with `U-source` and list inputs with
`U-local`. Empty inputs use typed SQL. Remote can
inline up to 32 rows of booleans, integers, finite floats and typed nulls
when the typed CTE fits in 8192 bytes and the final SQL fits the query
budget. Other supported inputs, including non-null strings, require Arrow
upload and `query:write`. Remote limits a LocalRelation to 4,194,304 rows
and 64 MiB each for source IPC, normalized buffers including the row ordinal,
and encoded IPC. Exceeding a limit returns `U-local`.
Uploads are removed after terminal job status or a definitive submission
refusal. Cleanup can finish in the background near the deadline. On cancellation
the gateway waits up to 250 ms in the background for a pending job ID.
An unconfirmed submission relies on the server job timeout and upload expiry.

Run the [live suite](live_coordinator.py) from the worktree root on a host
with loopback access. It launches disposable Embedded and Remote gateways
and stock token-protected servers, including a read-only server. Override
`GOOSE_CONNECT_BIN` to use another gateway build.

```bash
cargo +1.101 build --bin goose-connect --locked
ROOT=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
GOOSE_TEST_BIN="$ROOT/tmp/lead/goosedb-stock-target/debug/goose" \
  "$ROOT/tmp/compat/venv-4.3.0/bin/python" -B scripts/diff/live_coordinator.py
```

The suite compares both gateways with selected PySpark 4.3.0 snapshots,
checks live failures and disconnects, and uses a local relay to inspect
upload cleanup and inject response faults. The `Coordinator` class exercises
`LocalScaleUp`. Each `DistributedCoordinator` test starts a fresh stock server
and two workers on loopback. The suite checks discovery with local scans
disabled and verifies the exact results of two HTTP runs and both PySpark
APIs. Each worker must have a successful scan with positive input rows.
The two scans must total 18,000,000 rows and match completed worker log
events by execution, stage, shard and attempt. An `orders JOIN lineitem`
aggregate, from SQL and the DataFrame API, must scan 90,000,000 rows on both
workers and shuffle all of them into a join stage. A bounded `createDataFrame`
joined with `orders` must run as one distributed job with no upload. The suite also checks
missing tables, unmapped catalogs and a non-Iceberg snapshot request.

Run the distributed acceptance gate 20 consecutive times on a host with
loopback access. Use the same `ROOT` and gateway build as above.

```bash
export GOOSE_TEST_BIN="$ROOT/tmp/lead/goosedb-stock-target/debug/goose"
for run in {1..20}; do
  "$ROOT/tmp/compat/venv-4.3.0/bin/python" -B scripts/diff/live_coordinator.py DistributedCoordinator || exit 1
done
```

Each successful run writes four JSON files under the worktree's `tmp/distributed-coordinator`
(override with `GOOSE_TEST_ARCHIVE`). Each file contains the terminal job,
rows, worker addresses and matched log events. Stock can omit empty
`fragment_attempts`. When populated, committed attempts must show scanned
splits on both workers. Skipped tests or denied loopback binds do not count.

## Cases and observations

The 222 named rt1 integration cases include all 33 original rt1 cases and the
rt2 and rt3 additions. Another 173 probes cover the pd1–pd3 and rt1–rt4
reviews, individual aggregates and the strict translation gates. The CTE and
DROP fixtures use `saveAsTable` for setup on Spark. Goose can reject the
setup command first. Dedicated CTAS cases exercise the rejected command.
The 309 probes from the second code review and 55 focused counterexamples
are in [review.py](review.py). P1 through P4 retain their zero-based probe numbers.
Round three adds 230 cases, including controls and rejection repros. See
[review3.py](review3.py) and the two random-column probes in [cases.py](cases.py).
The original `c_r3_limits` name covers var_pop and the other four aggregates
run independently.

[Round four](review4.py) adds 458 cases. Codex names preserve the input
file and one-based record number. The Fable names keep the probe key. The
Opus cases include generated and interpreted controls. The 28 declared
peer queries pair SQL with DataFrame forms. The original third reference
covers 94 explicit CSE probes, including controls that still raise with CSE disabled.

### Standing matrix and review imports

The Spark comparison covers 6,605 cases. The 1,447 existing cases include the cr4
differences. [review5.py](review5.py) adds 493 fixtures from cr5 and controls.
The sources were the 247 and 407 records in the two Codex differences files
and the Fable and Opus difference logs, including CSE observations. Keep a
single copy of each SQL text under each configuration. DataFrame cases are
executable builders. In particular, cr5 frames 197–248 are covered by the
plan ID matrix, frame 274 has its own row and the repeated DataFrame BETWEEN
probe is `c_cr4_opus_cse_between_df`. No reviewer directory is needed to run CI.

[review6.py](review6.py) adds 878 cases from the fifth review, including
734 distinct Codex differences from 735 records, plus controls, CSE candidates
and the Fable and Opus fixtures. Three unseeded controls in [cases.py](cases.py)
check the random domain or verify parity order before comparing the complete
row multiset. The read slice now covers 6,324 cases. The two new catalog and
session probes, `TABLE range` and `current_user`, remain full-suite only.
The optional CSE-disabled control has 137 explicit names. The five Opus local
and DataFrame witnesses have individual entries.

[gen.py](gen.py) contributes 3,784 cases. It enumerates products in
fixed order, uses a private seed of 43004 for lexer samples, and skips SQL
already in the fixed corpus. Every case has a stable family and ordinal.
The source axes include Range, VALUES, bounded subqueries and OFFSET 0.
Division, invalid casts, overflow and remainder fail at different row positions.

| Family | Cases | Positions and controls |
| --- | ---: | --- |
| project | 720 | Direct output, IF, CASE, COALESCE, nested BETWEEN and conditional arguments |
| filter | 320 | AND, OR, shared input and a null lower bound |
| sort | 740 | First and later keys, peers, unique Range ids, singletons and Top-K |
| chain | 967 | Nested LIMIT and OFFSET, intervening Projects and Filters, guards, Range and local inputs |
| boolean | 240 | Both conjunct orders, complements, arithmetic identities, pmod and decimal remainder |
| decimal | 80 | Signed thresholds, CAST and TRY_CAST to four integral widths |
| between | 90 | Decimal coercion, nullability, reversed comparisons and NOT |
| lexer | 89 | Numeric boundaries, suffixes, quotes, comments, escapes and names |
| df | 206 | Range and imported DataFrames, including chained limit, head, take and first |
| planid | 60 | Alias changes, case, qualified columns and stars |
| singleton | 35 | Empty and single-row sources, propagated constants and slice controls |
| localrows | 48 | Early and late local filters over VALUES, with an intervening OFFSET or Sort |
| offsetrows | 36 | Skip below, at or beyond cardinality with and without a count |
| multiref | 63 | Single and repeated Project inputs under Limit with downstream filters and sorting |
| shared | 36 | Nested BETWEEN and multiple shared keys in one Sort |
| scope | 30 | ORDER BY across subqueries, renamed outputs and input columns |
| unique | 15 | Exact transforms, literal uniqueness and filtered Top-K |
| page | 9 | Adjacent counts and offsets with bounded and fallible Projects |

To regenerate, inspect the matrix counts with the command below, then run
the commands under [Refresh the references](#refresh-the-references).
The runner regenerates the matrix in memory on every run. There is no
separate generated SQL file. Preserve existing ordinals when adding axes.

```bash
tmp/compat/venv-4.3.0/bin/python scripts/diff/gen.py
```

Re-run Goose and review each ledger change against the actual queries and
Spark witnesses. Keep the read slice in sync. A case ID or a newly different
result alone grants no exception.

Every case creates and closes a fresh client. The three cross-session view
cases also open a peer. Clients use PySpark's default execution mode.
[runner.py](runner.py) requires a single terminal `ResultComplete` on each
successful Goose `ExecutePlan` stream. Protocol or harness failures stop the run.

Frame observations retain positional names, Spark data types, nullability
and ordered rows, including duplicates and signed zero. Compact observations
of random draws and large results preserve the schema alongside the summary.
Wire-only probes include the writer input schema. Only cases explicitly in
`UNORDERED` compare outer rows as multisets. The unsorted CTE join is one such case. The read
slice keeps the full key sequence. Partition-dependent probes always check
ordered outcomes. D7 is limited to cases in `ERROR_CHOICE` with two
independent failing sites on different rows and the exact pair of classes.
A success, a missing class or an unrelated error never qualifies.

The declarations in `review4.peers()` provide a key function, offset, tested
query and uncut query. For the 16 cuts, run the uncut query on the tested
planner and on each Spark master. The comparator verifies monotone ranks
on each Spark result independently, including descending direction and null
placement. All three uncut results must agree on key sequence and row
multisets. Compare complete groups as bags. Each boundary group must have
the expected key and count. Every selected occurrence must be available
in that key's uncut Spark group on both masters. A missing or failed uncut
query fails the comparison.
This is D0 equality, with no requirement for deterministic peer selection.

The gate compares each master independently. A matching ANSI-on local[1]
result witnesses a local[4] runtime error. Supply an additional trusted
ANSI-on control with the --ansi-witness option. The no-ansi snapshot can
corroborate a result but cannot verify B. Analysis and parse failures never
qualify. A new failure against two successful masters is a C-regression
(except the closed D10 set for Spark's `ReorderAssociativeOperator` ANSI
overflow-bypass bug). Mismatches, internal errors, error-class differences and
unverified B cases remain blocking even if listed in the ledger.

The [ledger](../../docs/divergences.md) tracks plan and runtime refusals and
the closed D7, D8, D9 and D10 sets. The comparator scans every Rust file under
`src/`. All refusals go through `crate::unsupported` in `src/reject.rs`,
which calls the structured status constructor in `src/errors.rs`. Every
rejection ID needs a live snapshot case or an exact standalone probe, with
the configured-root Rust test covering `U-source-root`. The runner records
the `goose-phase` gRPC trailer independently of the refusal ID. The gate
rejects missing or incorrect phases. Regenerate old Goose observations
without this trailer before comparing them. Native SQL parsing belongs to
planning. Arrow import, file rechecks and stream processing occur at runtime.

## Refresh the references

Start each Spark server in a separate terminal, wait for it to report ready
and stop it after its run.

```bash
SPARK_MASTER='local[1]' scripts/compat/spark-server 15322
SPARK_MASTER='local[4]' scripts/compat/spark-server 15325
SPARK_MASTER='local[1]' scripts/compat/spark-server 15324
```

Generate all three snapshots from the same case definitions. Set `DIFF_SPARK=1`
only for reference runs. Spark can split a result across streams. The wrapper
still rejects responses after a completion marker. Keep the standalone probes
out of the reference snapshots so they remain independent checks.

```bash
DIFF_SPARK=1 scripts/diff/run sc://localhost:15322 tmp/local1.jsonl
DIFF_SPARK=1 DIFF_NO_ANSI=1 scripts/diff/run sc://localhost:15324 tmp/no-ansi.jsonl
DIFF_SPARK=1 scripts/diff/run sc://localhost:15325 tmp/local4.jsonl
for name in local1 no-ansi local4; do
  grep -v '^{"case":"c_probe_' "tmp/$name.jsonl" > "scripts/diff/snapshots/$name.jsonl"
done
```
