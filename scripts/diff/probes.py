"""Standalone contract probes, separate from the two-master Spark snapshots."""

from functools import partial
from parquet_scan import rejection as parquet_rejection


def typed_null(ty):
    # A cast or a local import would be rejected before the function binds.
    # Connect supports a typed null even for types without a Python literal.
    from pyspark.sql.connect.column import Column
    from pyspark.sql.connect.expressions import Expression
    from pyspark.sql.connect.types import pyspark_types_to_proto_types

    class Null(Expression):
        def to_plan(self, session):
            expr = self._create_proto_expression()
            expr.literal.null.CopyFrom(pyspark_types_to_proto_types(ty))
            return expr

    return Column(Null())


def binary_substring(s):
    from pyspark.sql.connect import functions as F
    from pyspark.sql.types import BinaryType

    return s.range(1).select(F.substring(typed_null(BinaryType()), 1, 2))


def required_array(s, expr):
    from pyspark.sql.types import ArrayType, IntegerType, StructField, StructType

    schema = StructType([StructField("a", ArrayType(IntegerType(), False), False)])
    return s.createDataFrame([([1, 2],)], schema).selectExpr(expr)


def legacy_days(s):
    # runner.py creates a fresh SparkSession per case; keep ANSI off while the lazy DataFrame runs.
    s.conf.set("spark.sql.ansi.enabled", "false")
    return s.sql("SELECT date_add(DATE '2024-01-01', CAST(id AS STRING)) FROM range(2)")


def legacy_narrowing(s):
    s.conf.set("spark.sql.ansi.enabled", "false")
    return s.sql("SELECT CAST(1.5D AS INT)")


def proto_named_arg(s):
    from pyspark.sql.connect import functions as F
    from pyspark.sql.connect.column import Column
    from pyspark.sql.connect.expressions import Expression

    class NamedArg(Expression):
        def to_plan(self, session):
            expr = self._create_proto_expression()
            expr.named_argument_expression.key = "x"
            expr.named_argument_expression.value.CopyFrom(F.lit(1)._expr.to_plan(session))
            return expr

    return s.range(1).select(F.call_function("abs", Column(NamedArg())))


# Each probe must return its exact numbered refusal. None counts as a Spark pass.
REJECTIONS = {
    "U-agg-filter": "SELECT lag(id) FILTER (WHERE id > 0) OVER (ORDER BY id) FROM range(3)",
    "U-aggregate-call": "SELECT COUNT(id + 9223372036854775807) FROM range(2)",
    "U-binary-operator": "SELECT abs(expr := 1)",
    "U-collation": "SELECT 'a' COLLATE UTF8_LCASE = 'A'",
    "U-constant-fold": "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (lower('A') = 'b')",
    "U-expansion": "SELECT '" + "x" * (1 << 20) + "'",
    "U-star": "SELECT count(t.*) FROM range(2) t",
    "U-binary-substring": binary_substring,
    "U-concat-ws-array": lambda s: required_array(s, "concat_ws(',', a)"),
    "U-constant-argument": "SELECT to_date('2000-01-01', fmt) FROM VALUES ('yyyy-MM-dd') t(fmt)",
    "U-date-add-string-days": legacy_days,
    "U-datetime-pattern": "SELECT to_date('2024-01-01 +08:00', 'yyyy-MM-dd XXX')",
    "U-distinct-call": "SELECT count(DISTINCT id, id), sum(id) FROM range(2)",
    "U-element-at-null-index": lambda s: required_array(s, "element_at(a, CAST(NULL AS INT))"),
    "U-field-extract": "SELECT col.a FROM (SELECT NULL AS col) t",
    "U-generator": "SELECT col+1 AS col2, explode(array(1,2,3)) AS col",
    "U-group-all": "SELECT t.* FROM range(1) t GROUP BY ALL",
    "U-in-subquery": "SELECT (1, 2) IN (SELECT 1, 2)",
    "U-json-option": "SELECT from_json('{\"a\":1}', 'a INT', map('mode', 'FAILFAST'))",
    "U-json-schema": "SELECT from_json('{\"a\":1}', '{\"type\":\"struct\",\"fields\":[]}')",
    "U-json-value": "SELECT from_json('{\"a\":[1]}', 'a VOID')",
    "U-legacy-narrowing": legacy_narrowing,
    "U-literal": "SELECT TIMESTAMP '+294247-01-10 04:00:54.775808'",
    "U-named-arg": proto_named_arg,
    "U-overflow": "SELECT width_bucket(INTERVAL '0' SECOND, make_dt_interval(0, 0, 0, -9007199254.740992), "
                  "INTERVAL '0.000001' SECOND, 9223372036854775806)",
    "U-peer-limit": "SELECT 10 DIV id FROM range(4) ORDER BY id % 2 LIMIT 1",
    "U-randstr-size": "SELECT randstr(2000000, 0)",
    "U-regexp": "SELECT rlike('ab', '(?=b)\\\\w+')",
    "U-round-double-range": "SELECT round(1e16, -1)",
    "U-round-precision": "SELECT round(CAST(1 AS DECIMAL(38,0)), 0)",
    "U-round-scale": "SELECT round(1.5e0, 19)",
    "U-sort-key-lazy": "SELECT id FROM (SELECT id FROM range(3) ORDER BY 1 DIV id) "
                       "WHERE CAST(CAST(id AS STRING) AS INT) > 0",
    "U-sql-expr": "SELECT upper(x -> x, 1)",
    "U-strict-math": "SELECT ln(3e0)",
    "U-subquery": "SELECT (SELECT rand())",
    "U-to-date-input": "SELECT to_date(1, 'yyyy')",
    "U-timestamp-precision": "SELECT TIMESTAMP '2000-01-01 00:00:00.1234567891'",
    "U-try-eval": "SELECT try_add(true, 1)",
}
REJECTIONS.update({
    "U-" + reason: partial(parquet_rejection, reason=reason)
    for reason in (
        "case-collision",
        "draw-scan",
        "format",
        "hive-partition",
        "parquet-conf",
        "parquet-legacy-datetime",
        "parquet-option",
        "parquet-schema-cast",
        "parquet-schema-merge",
        "parquet-summary",
        "parquet-type",
        "scan-empty-schema",
        "scan-files",
        "scan-glob",
        "scan-path",
        "scan-runtime",
        "scan-subdir",
        "seed-source",
        "source-uri",
    )
})
REASONS = {"c_probe_" + reason[2:].replace("-", "_"): reason for reason in REJECTIONS}

# These small ordered controls check values independently of the refusal inventory.
CONTROLS = {
    "c_probe_if_null": ("SELECT IF(NULL, 1, 2)", [[2]]),
    "c_probe_absorb_or": ("SELECT id FROM range(3) WHERE (10 DIV id>5 AND id<>0) OR id<>0 ORDER BY id", [[1], [2]]),
    "c_probe_absorb_and": ("SELECT id FROM range(3) WHERE (10 DIV id>5 OR id=0) AND id=0", [[0]]),
    "c_probe_random_alias": ("SELECT x FROM (SELECT id, (1 DIV id>0 OR r>=0e0) x FROM "
                          "(SELECT id, rand() r FROM range(2))) WHERE id>0", [[True]]),
    # Exact IEEE narrowing (Spark SimplifyCasts drops lossy INT->FLOAT->DOUBLE).
    "c_probe_cast_chain": ("SELECT CAST(f AS DOUBLE) FROM (SELECT CAST(id + 16777217 AS FLOAT) f FROM range(1))", [[16777216.0]]),
    # Exact FILTER semantics (Spark HashAggregateExec CSE hoists shared CAST above false FILTERs).
    "c_probe_agg_filter_cse": ("SELECT SUM(CAST(s AS INT)) FILTER (WHERE p), MAX(CAST(s AS INT)) FILTER (WHERE q) "
                               "FROM VALUES (false,false,'bad'),(true,true,'1') t(p,q,s)", [[1, 1]]),
    # Float MIN/MAX with mixed signed zeros follows first-seen semantics (-0.0 == +0.0).
    "c_probe_float_extremum": ("SELECT min(x) FROM VALUES (-0e0),(0e0) t(x)", [[-0.0]]),
}
