# PySpark 4.3.0 Connect compatibility

Use a disposable server on the same Mac. These are integration tests. They create
and drop objects, write local files, cancel operations and run Python code.
Start with a fresh process, catalog and working directory for **each** run.

## Quick start

Install uv, Python 3.11 and JDK 17. The default Spark source checkout is
`~/code/spark`. Set `SPARK_SRC` to use a different clone containing tag `v4.3.0`.
The checkout and its current branch are never modified.

```bash
scripts/compat/setup
scripts/compat/spark-server 15202
```

Wait for "Spark Connect server started" in the foreground server terminal.
The server uses `local[4]` by default. Set `SPARK_MASTER` to override it.
From a second terminal at the repository root run

```bash
COMPAT_REMOTE=sc://localhost:15202 COMPAT_RUN=spark-4.3.0 scripts/compat/run
```

Stop the server with Ctrl-C. The local reference starts its own JVMs.

```bash
COMPAT_REMOTE=local COMPAT_RUN=local-4.3.0 scripts/compat/run
scripts/compat/report spark-4.3.0 local-4.3.0
```

For another server, use UTC, accept the bearer token `deadbeef`, reject
other tokens, and make the same relative test files visible to the server.
For example, launch Goose in the foreground from the repository root with

```bash
base=$PWD/tmp/compat
pkg=$base/venv-4.3.0/lib/python3.11/site-packages/pyspark
(
  set -e
  cd "$(mktemp -d "$base/goose.XXXXXXXX")"
  ln -s "$pkg/python" python
  ln -s "$pkg/data" data
  exec env GOOSE_CONNECT_ADDR=127.0.0.1:15203 TZ=UTC "$OLDPWD/target/debug/goose-connect"
)
```

Use a separate terminal for the client. Stop and relaunch Goose between commands.

```bash
COMPAT_REMOTE=sc://localhost:15203 COMPAT_RUN=goose scripts/compat/run
COMPAT_UNORDERED=1 COMPAT_REMOTE=sc://localhost:15203 COMPAT_RUN=goose-unordered scripts/compat/run
scripts/compat/report goose-unordered goose
```

Any pytest arguments select a single `adhoc` suite. For example

```bash
COMPAT_REMOTE=local COMPAT_RUN=auth scripts/compat/run \
  --pyargs pyspark.sql.tests.connect.test_connect_session -k test_authentication
scripts/compat/report auth
```

Results are under `tmp/compat/runs/<name>/`. Reusing a name replaces that run's
metadata and suite logs. Rename the directory to keep a stability baseline.
`meta` records the target, PySpark version, ordering mode and suite names.
Each suite produces a pytest transcript and a pytest-reportlog JSONL file.
Test failures return zero. Fixture, collection, usage and runner errors return
nonzero. Check the log for the failing phase.

`report RUN [BASELINE]` shows RUN counts and signed changes from BASELINE,
frequent one-line failures and the two passed-set differences. Each node ID
counts once. A failed unittest subtest fails its parent even if the parent
reports success. Fixture errors take precedence. Doctests count by docstring,
not by individual prompt. Raw pytest summaries can include subtests.

## Reference runs

All runs use the same 3,740 node IDs. There are 35 catalog doctests, 794 other
doctests, 189 shared tests and 2,722 remaining unit tests. The worker count
below applies to `units` only.

| Run | Workers | Passed | Failed | Skipped | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| local-4.3.0 | 3 | 3,608 | 5 | 127 | 0 |
| spark-4.3.0 | 2 | 3,600 | 5 | 135 | 0 |
| spark-previous | 2 | 3,600 | 5 | 135 | 0 |

The [differential suite](../diff/README.md) checks the current Goose server
against the [divergence ledger](../../docs/divergences.md). Run the commands
above to measure upstream PySpark coverage for the build under test.

Two clean Spark 4.3.0 starts on port 15202 gave identical outcomes for
every node ID. The first run was moved to `spark-previous` before repeating
`spark-4.3.0`. Compare them with `scripts/compat/report spark-4.3.0 spark-previous`.
The eight external skips below account for the entire difference from local.

The wheel lacks the optional Avro and Protobuf implementations used by the
four `from_avro`, `to_avro`, `from_protobuf` and `to_protobuf` doctests.
`DataFrameParityTests.test_metadata_column` requires the SQL test class
`org.apache.spark.sql.connector.catalog.InMemoryCatalog`. These five failures
remain visible in the report.

No Goose failures are marked as expected or skipped specifically for Goose.

## Scope

Source: Apache Spark [v4.3.0 modules.py](https://github.com/apache/spark/blob/v4.3.0/dev/sparktestsupport/modules.py),
commit `98bc0212c94705434471627068f41e374ccab143`, `pyspark_connect.python_test_goals`.
Setup extracts the 95 SQL goals below into `tmp/compat/goals` and restores the
tag's `python/pyspark/{sql/tests,tests}` and `python/test_support` in the wheel.
The PySpark library and JARs come from PyPI.

Only goals under `pyspark.sql` are eligible. The pandas entries here test
SQL's pandas API integrations and UDFs. pandas-on-Spark and ML are outside
the list. Omit the two `connect.streaming` modules and the examples that start
queries (`SparkSession.readStream`, `SparkSession.streams`, `DataFrame.writeStream`,
`DataFrame.withWatermark`, `DataFrame.observe`), plus
`test_observe_str` and `test_stream_reader_name_persists_through_query`.
Plan construction and validation that never start a streaming query remain.
As in the Connect modules' `_test()` functions, use the parent SQL module
for column, dataframe and window. Exclude the classic-only SparkSession class
example, Builder.master, DataFrame.rdd and DataFrame.toJSON. Merge has no
runnable examples. Imported unittest classes are not separate test classes
in their importing file. Inherited tests on the declared classes still run.

### Exact module list

Append each suffix to the prefix in its heading.

**catalog**  `pyspark.sql.connect.`  (1)

```text
catalog
```

**docs**  `pyspark.sql.connect.`  (14)

```text
conf group session window column merge readwriter dataframe functions.builtin
functions.partitioning observation avro.functions protobuf.functions tvf
```

**shared**  `pyspark.sql.tests.connect.`  (6)

```text
test_parity_catalog test_connect_basic test_connect_clone_session test_connect_function
test_connect_readwriter test_connect_stat
```

**units**  `pyspark.sql.tests.connect.`  (74)

```text
test_connect_plan test_connect_dataframe_property test_connect_channel
test_connect_error test_connect_collection test_connect_column test_connect_creation
test_connect_retry test_connect_session test_connect_local_server
test_parity_geographytype test_parity_geometrytype test_parity_datasources
test_parity_errors test_connect_context test_parity_sql_context
test_parity_conf test_parity_serde test_parity_functions test_parity_group
test_parity_sql test_parity_job_cancellation test_parity_dataframe
test_parity_dataframe_query_context test_parity_collection test_parity_creation
test_parity_observation test_parity_repartition test_parity_stat
test_parity_nearest_by_join test_parity_zip test_parity_subquery test_parity_types
test_parity_column test_parity_readwriter test_parity_udf test_parity_udf_combinations
test_parity_udf_profiler test_parity_unified_udf test_parity_memory_profiler
test_parity_udtf test_parity_tvf test_parity_python_datasource test_parity_frame_plot
test_parity_frame_plot_plotly test_parity_utils client.test_artifact
client.test_artifact_localcluster client.test_client
client.test_client_call_stack_trace client.test_client_retries client.test_reattach
test_parity_resources shell.test_progress test_df_debug arrow.test_parity_arrow
arrow.test_parity_arrow_map arrow.test_parity_arrow_grouped_map
arrow.test_parity_arrow_cogrouped_map arrow.test_parity_arrow_cogrouped_map_misc
arrow.test_parity_arrow_python_udf arrow.test_parity_arrow_udf
arrow.test_parity_arrow_udf_scalar arrow.test_parity_arrow_udf_grouped_agg
arrow.test_parity_arrow_udf_window arrow.test_parity_arrow_udtf
pandas.test_parity_pandas_map pandas.test_parity_pandas_grouped_map
pandas.test_parity_pandas_cogrouped_map pandas.test_parity_pandas_cogrouped_map_misc
pandas.test_parity_pandas_udf pandas.test_parity_pandas_udf_scalar
pandas.test_parity_pandas_udf_grouped_agg pandas.test_parity_pandas_udf_window
```

## Execution and isolation

* Run `catalog` on an empty catalog, then `docs` on three workers. Use pytest's
  doctest collector with SparkSession and spark in its namespace and Spark's
  ellipsis, whitespace and exception-detail flags. Drop the function left by
  Catalog.getFunction after that example succeeds.
* Run `shared` serially. Clean up `parquet_test` after the write test so catalog
  parity checks see an empty catalog. Four files share the same fixture table names.
  Running test_connect_function here also isolates classic UDFs from the
  module-level class replacements in test_parity_udf and test_parity_udtf.
  Restore the classic UDF factory for mixed dataframe property tests. Clear
  stale default and active Connect sessions at module boundaries so clients
  closed in a launcher test cannot become the next file's session.
* Run `units` with `COMPAT_WORKERS` (default 2). xdist schedules whole files.
  Workers share one external catalog. Each has its own classic working
  directory. Thread timeouts (`COMPAT_TIMEOUT`, default 180 seconds) terminate
  the worker even inside gRPC. The pinned xdist scheduler reports a crash
  once and requeues just the unfinished tests. The replacement gets fresh
  fixtures. Partially written remote data can survive a timeout.
* Both ends use UTC. `SPARK_TESTING=1` enables ephemeral ports for local JVMs.
  The clients use `SPARK_CONNECT_AUTHENTICATE_TOKEN`. Explicit URL tokens
  take precedence. Two mock-host parser tests check the no-token default
  with the variable temporarily unset. No network requests are made there.
* `SPARK_REMOTE` is unset. Doctests use the supplied endpoint directly.
  `SPARK_CONNECT_TESTING_REMOTE=local[4]` lets the upstream unittest fixtures
  create the JVM that supplies `_legacy_sc` and the mixed tests' classic
  session. For external runs the plugin changes the resolved localhost port
  in DefaultChannelBuilder.toChannel, including explicit ports, while leaving
  dummy hosts and mocked services alone. Local launcher tests still exercise
  discovery and daemon startup. Their Python subprocesses inherit the same
  routing via a temporary sitecustomize. Local mode uses PySpark's own port.
* Replay SparkConnectSQLTestCase's seed and cleanup against both sessions.
  The remote version uses an empty Python list with the upstream schema in
  place of an RDD. A server without `saveAsTable` fails this setup; the
  harness does not adapt fixtures to the server under test. ExamplePointUDT.module resolves to
  `pyspark.testing.objects` in both modes.
* The upstream tearDown clears Python worker logs only in the local JVM.
  External worker-log tests get a separate session using their original class
  setup to avoid reading earlier tests' records.
* Only in local mode, use the client's non-reattachable execution for
  `test_timeout_util_with_udf` and re-enable reattachment afterwards. Its
  one-second SIGALRM coincides with Spark's local one-second reattach interval.
  Two subsequent Arrow tests timed out in the full run. A stack dump during
  reproduction showed the next setUp waiting in gRPC during ML cache cleanup.
  The UDF, alarm and assertion are unchanged. External clients use the normal
  transport throughout.
* Ordered comparisons are the default. `COMPAT_UNORDERED=1` enables multiset
  comparisons for unittest assertEqual and assertListEqual on lists of Row and for horizontal
  show() tables in unittest and doctest output. It preserves duplicates and
  headers. It does not change query plans, plain Python asserts, pandas
  comparisons, vertical display or arbitrary printed Python expressions.
  It can hide genuine ordering regressions.

## Skips and limitations

The harness skips only the following tests, only for external targets. Each
failed against a separate Spark 4.3.0 process before being marked. The three
shared failures were recorded in `spark-pilot/shared.jsonl` and the remaining
five in `spark-diagnostic/units.jsonl` under `tmp/compat/runs`. Full node IDs
and reasons for all skips are also in the JSONL `longrepr` fields.

| Test | Evidence from the external reference |
| --- | --- |
| SparkConnectBasicTests.test_create_global_temp_view | The classic catalog cannot see the Connect server's global view. |
| SparkConnectGCTests.test_garbage_collection_checkpoint | The classic JVM returned no cached entry for the remote checkpoint ID. |
| SparkConnectGCTests.test_garbage_collection_derived_checkpoint | The derived checkpoint's cache entry was also missing in the classic JVM. |
| SparkConnectSessionTests.test_error_stack_trace | Restarting the local JVM with a 128-byte gRPC metadata limit left the external stack trace untruncated. |
| LocalConnectServerReuseTests.test_start_seeds_static_conf_on_the_server | The target's warehouse differs from the directory set on the test's own launcher. |
| ArtifactTests.test_add_archive | Looking up the server's JobArtifactSet UUID through the local JVM raised NoSuchElementException. |
| ArtifactTests.test_add_file | The local JVM had no lastSeenState for the file uploaded to the external process. |
| SparkConnectReattachTestCase.test_release_sessions | The local execution manager reported zero remote RPC holders instead of two. |

The client uses an explicit assertion for a nonpositive Arrow chunk count in
`test_arrow_batch_result_chunking`. The upstream loop advances by that field.
Goose returned zero for 2,000 rows and the test allocated empty lists without
advancing. This is reported as a failure. No server-specific pass is substituted.

### Upstream skips

The 14 doctests whose examples all carry Spark's `+SKIP` are
`DataFrameReader.changes`, `DataFrame.semanticHash`, `SparkSession.__enter__`,
`SparkSession.__exit__` and each of `bucket`, `days`, `hours`, `months`, `years`
in both `functions.builtin` and `functions.partitioning`.

The following are the 113 upstream unittest skips, grouped by reason.
Names omit the common `test_` prefix. Counts include inherited instances.

| Count | Reason | Methods |
| ---: | --- | --- |
| 26 | Requires RDDs | `apply_schema`, `apply_schema_to_dict_and_rows`, `apply_schema_to_row`, `create_dataframe_schema_mismatch`, `csv_sampling_ratio`, `geospatial_create_dataframe_rdd`, `infer_array_element_type_empty_rdd`, `infer_array_merge_element_types_with_rdd`, `infer_binary_type`, `infer_long_type`, `infer_map_merge_pair_types_with_rdd`, `infer_map_pair_type_empty_rdd`, `infer_nested_dict_as_struct_with_rdd`, `infer_nested_schema`, `infer_schema`, `infer_schema_to_local`, `infer_schema_upcast_int_to_string`, `int_array_serialization`, `json_sampling_ratio`, `no_partition_frame`, `no_partition_toPandas`, `rdd_with_udt`, `serialize_nested_array_and_map`, `toDF_with_schema_string`, `toPandas_batch_order`, `xml_sampling_ratio` |
| 12 | Requires SQLContext | `non_existed_udf_with_sql_context`, `udf_on_sql_context`, `udf_registration_returns_udf_on_sql_context` |
| 12 | Requires direct JVM access | `nondeterministic_udf3`, `schema_with_collations_json_ser_de`, `udf_defers_judf_initialization`, `udt`, `validate_column_types` |
| 7 | Requires broadcast variables | `broadcast_in_udf`, `udtf_with_analyze_using_broadcast` |
| 7 | Wheel lacks compiled SQL test classes | `datasource_with_udf`, `register_java_function`, `register_java_udaf` |
| 7 | Requires accumulators | `same_accumulator_in_udfs`, `udtf_with_analyze_using_accumulator` |
| 6 | Duplicate Java function tests | `register_java_function`, `register_java_udaf` |
| 4 | Requires Hadoop RDD input | `udf_with_input_file_name_for_hadooprdd` |
| 4 | Requires classic fallback | `createDataFrame_fallback_disabled`, `createDataFrame_fallback_enabled`, `toPandas_fallback_disabled`, `toPandas_fallback_enabled` |
| 4 | Requires mapPartitions | `worker_original_stdin_closed` |
| 3 | Requires SparkContext | `basic_functions`, `function_parity`, `input_file_name_reset_for_rdd` |
| 3 | Covered by Arrow legacy tests | `udf_binary_type`, `udf_binary_type_in_nested_structures` |
| 3 | SparkSession unavailable on executors | `udtf_access_spark_session` |
| 3 | Unresolved subquery | `udtf_with_table_argument_lateral_join` |
| 2 | Classic execution only | `query_execution_unsupported_in_classic`, `to_json` |
| 2 | Pandas is installed | `create_dataframe_required_pandas_not_found`, `to_pandas_required_pandas_not_found` |
| 1 | Classic calendar interval only | `cal_interval_in_collect` |
| 1 | Arrow cannot return legacy integer months | `ym_interval_in_collect` |
| 1 | Classic imports only | `wildcard_import` |
| 1 | Covered by Arrow nonlegacy tests | `udf_binary_type` |
| 1 | Missing InMemoryRowLevelOperationTableCatalog | `df_merge_into` |
| 1 | Limit pushdown prevents early close | `scalar_iter_udf_close_early` |
| 1 | Disabled upstream by SPARK-52054 | `interrupt_tag` |
| 1 | Optional graphviz package missing | `df_query_execution_metrics_to_dot` |
