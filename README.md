# goose-connect

A Spark Connect server for PySpark 4.3.0 backed by embedded
[GooseDB](https://github.com/GeeseLabs/goosedb) or a remote GooseDB Coordinator.
It runs a subset of DataFrame and Spark SQL reads without a JVM.

## Run

Build with Rust 1.100.1 or later and `protoc` on your path. Start the server
from the repository root.

```bash
cargo build --release
target/release/goose-connect
```

The server listens on `127.0.0.1:15002` by default. Set `GOOSE_CONNECT_ADDR`
to change the address. In a Python environment with PySpark Connect 4.3.0,
use the default client settings.

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder.remote("sc://localhost:15002").getOrCreate()
try:
    print(spark.range(5).filter("id > 2").selectExpr("id * 2 AS doubled").collect())
    print(spark.sql("SELECT id FROM range(5) ORDER BY id DESC LIMIT 2").collect())
finally:
    spark.stop()
```

Successful `ExecutePlan` streams end with `ResultComplete`. The server accepts
PySpark's default reattachable requests and acknowledges `ReleaseExecute`.
It retains no response buffer, so a disconnected stream cannot be resumed
with `ReattachExecute`. Closing the stream cancels the running query.

## Query support

The server reads ranges, literal `VALUES`, single-row queries and inline Arrow
data. It supports projection, filtering, sorting, limits, offsets and a subset
of Spark scalar and aggregate functions. Writes, DDL, joins and windows
return numbered gRPC `UNIMPLEMENTED` errors.

Set `GOOSE_CONNECT_COORDINATOR_URL` to enable Remote. Catalog mappings are
empty by default. Set `GOOSE_CONNECT_CATALOG_MAP=main=main` to enable
`spark.table("main.orders")` and SQL reads from the same `main` mount.
Iceberg reads require an explicit snapshot. For example,
`spark.read.format("iceberg").option("snapshot-id", "123").load("main.sales.orders")`
requests snapshot 123. See [Coordinator configuration](scripts/diff/README.md#stock-coordinator)
for authentication, mapping, URI policy and schema limits.

In Embedded mode, `spark.read.parquet(path)` resolves paths on the server. Set
`GOOSE_CONNECT_ROOT` to restrict reads to one directory tree after symlink
resolution. A read can include up to 128 non-empty files with flat scalar
schemas. Parquet supports `show()`. An unordered limit or preview can reject
a projection that might fail on a selected row with `U-peer-limit`.

DataFrames and SQL share one planner. The Connect and SQL front ends build
the same unresolved representation. The analyzer resolves names, types and
nullability, then determines which expressions each row needs. The emitter
generates the execution query. Remote catalog and Iceberg reads also run a
schema probe. The server returns Spark Connect Arrow IPC batches.

- [Compatibility guide](docs/compatibility.md) covers supported operations and client limitations.
- [Evaluation semantics](docs/eval-semantics.md) defines row demand, error handling and placement.
- [Divergence ledger](docs/divergences.md) lists rejection IDs and executable cases.
- [Function registry design](docs/function-registry-design.md) describes scalar binding and evaluation.

## Verification

Run `cargo +1.101 test --quiet` for Rust unit and embedded-engine tests.
The [differential suite](scripts/diff/README.md) compares live results with
two Spark masters and checks standalone probes. The [golden suite](scripts/golden/README.md)
checks Spark SQL reference results. The [compatibility harness](scripts/compat/README.md)
runs upstream PySpark test suites.

## License

Apache License 2.0. The Spark Connect protocol files under `proto/` come from
Apache Spark 4.3.0. See [NOTICE](NOTICE).
