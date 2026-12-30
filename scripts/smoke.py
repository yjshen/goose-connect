"""M0 smoke test: run against a live goose-connect server."""
import sys
from pyspark.sql import SparkSession

remote = sys.argv[1] if len(sys.argv) > 1 else "sc://localhost:15002"
spark = SparkSession.builder.remote(remote).getOrCreate()

checks = {
    "version": lambda: spark.version,
    "range_count": lambda: spark.range(10).count(),
    "sql_select_1": lambda: spark.sql("SELECT 1 AS x").collect(),
    "range_collect": lambda: spark.range(0, 5, 2).collect(),
    "schema": lambda: spark.sql("SELECT 1 AS x, 'a' AS s").schema,
    "create_df": lambda: spark.createDataFrame([(1, "a"), (2, "b")], ["id", "s"]).collect(),
    "filter_select": lambda: spark.range(10).filter("id > 6").selectExpr("id * 2 AS y").collect(),
    "groupby": lambda: spark.sql("SELECT id % 2 AS k, id FROM range(6) t(id)").groupBy("k").count().collect(),
    "ddl": lambda: spark.sql("CREATE TEMP TABLE t AS SELECT 1 AS a").collect(),
}
failed = 0
for name, fn in checks.items():
    try:
        print(f"PASS {name}: {fn()}")
    except Exception as e:
        failed += 1
        print(f"FAIL {name}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
spark.stop()
sys.exit(1 if failed else 0)
