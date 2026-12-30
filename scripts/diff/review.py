"""Spark 4.3.0 review probes, grouped by original script and zero-based index."""

import review3
import review4
from pyspark.sql.connect.functions import col, lit, when, rand, coalesce, expr

MAX = "9223372036854775807"
nan = float("nan")

P1 = [
    "SELECT id AS a FROM range(3) ORDER BY id+1 DESC",
    "SELECT id AS a FROM range(3) ORDER BY id DESC",
    "SELECT * FROM (SELECT * FROM range(5) ORDER BY id DESC) WHERE id > 1",
    "SELECT * FROM (SELECT * FROM range(5) ORDER BY id DESC) LIMIT 2",
    "SELECT id FROM range(5) ORDER BY id DESC LIMIT 2 OFFSET 1",
    "SELECT -id AS n FROM range(5) ORDER BY n LIMIT 2",
    "SELECT CAST('1.5' AS INT), CAST(' 12 ' AS INT), CAST('1e2' AS INT)",
    "SELECT CAST('1.5' AS INT)",
    "SELECT TRY_CAST('1.5' AS INT), TRY_CAST('1e2' AS INT), TRY_CAST('0x10' AS INT), TRY_CAST('1_000' AS INT), TRY_CAST('+7' AS INT), TRY_CAST('\t8\n' AS INT), TRY_CAST('' AS INT), TRY_CAST('-' AS INT), TRY_CAST('1.' AS INT), TRY_CAST('.5' AS INT)",
    "SELECT TRY_CAST('1d' AS DOUBLE), TRY_CAST('1f' AS DOUBLE), TRY_CAST('NaN' AS DOUBLE), TRY_CAST('inf' AS DOUBLE), TRY_CAST('-Infinity' AS DOUBLE), TRY_CAST('0x1p3' AS DOUBLE), TRY_CAST('1e400' AS DOUBLE), TRY_CAST(' 1.5 ' AS DOUBLE), TRY_CAST('.' AS DOUBLE), TRY_CAST('1,5' AS DOUBLE), TRY_CAST('infinity' AS DOUBLE), TRY_CAST('+inf' AS DOUBLE), TRY_CAST('nan' AS DOUBLE)",
    "SELECT TRY_CAST('1.5' AS FLOAT), TRY_CAST('3.4e39' AS FLOAT), TRY_CAST('1e-50' AS FLOAT)",
    "SELECT CAST(1.5D AS INT), CAST(-1.5D AS INT), CAST(2.5D AS BIGINT), CAST(CAST(1.9 AS FLOAT) AS INT)",
    "SELECT CAST(3e10D AS INT)",
    "SELECT CAST(CAST('NaN' AS DOUBLE) AS INT)",
    "SELECT TRY_CAST(CAST('NaN' AS DOUBLE) AS INT), TRY_CAST(3e10D AS INT), TRY_CAST(9.3e18D AS BIGINT), TRY_CAST(-9223372036854775808D AS BIGINT), TRY_CAST(9223372036854775807D AS BIGINT)",
    "SELECT CAST(id AS INT), CAST(id AS SMALLINT), CAST(id AS TINYINT), CAST(id AS STRING), CAST(id AS DOUBLE), CAST(id AS FLOAT) FROM range(2)",
    "SELECT CAST(id AS TINYINT) FROM range(127,129)",
    "SELECT CAST(id AS BOOLEAN) FROM range(2)",
    "SELECT CAST(id AS DECIMAL(5,2)), CAST(id AS DECIMAL(20,0)) FROM range(2)",
    "SELECT CAST(1.25 AS DECIMAL(3,1)), CAST(1.35 AS DECIMAL(3,1)), CAST(-1.25 AS DECIMAL(3,1))",
    "SELECT CAST(1.5 AS INT), CAST(-1.5 AS INT), CAST(99.99 AS DECIMAL(3,1))",
    "SELECT CAST(16777217 AS FLOAT), CAST(9007199254740993 AS DOUBLE), CAST(CAST(0.1 AS FLOAT) AS DOUBLE)",
    "SELECT CAST(1.5D AS STRING)",
    "SELECT CAST(true AS INT)",
    "SELECT CAST('true' AS BOOLEAN)",
]

P2 = [
    "SELECT TRY_CAST('1d' AS DOUBLE), TRY_CAST('1f' AS DOUBLE), TRY_CAST('0x1p3' AS DOUBLE), TRY_CAST('1e400' AS DOUBLE), TRY_CAST('.' AS DOUBLE), TRY_CAST('1,5' AS DOUBLE)",
    "SELECT TRY_CAST('infinity' AS DOUBLE), TRY_CAST('+inf' AS DOUBLE), TRY_CAST('nan' AS DOUBLE), TRY_CAST('NaN' AS DOUBLE), TRY_CAST('inf' AS DOUBLE), TRY_CAST('-Infinity' AS DOUBLE), TRY_CAST('+NaN' AS DOUBLE), TRY_CAST('-nan' AS DOUBLE), TRY_CAST('INFINITY' AS DOUBLE),TRY_CAST('1.' AS DOUBLE),TRY_CAST('1e' AS DOUBLE), TRY_CAST('1_0' AS DOUBLE), TRY_CAST('' AS DOUBLE)",
    "SELECT CAST(s AS DOUBLE) = CAST(s AS DOUBLE), CAST(s AS DOUBLE) > 1e308, CAST(s AS DOUBLE) < 0, CAST(s AS DOUBLE) <=> CAST(s AS DOUBLE), CAST(s AS DOUBLE) != CAST(s AS DOUBLE) FROM VALUES ('NaN') t(s)",
    "SELECT id FROM (SELECT id, CAST(CASE WHEN id=1 THEN 'NaN' ELSE '1' END AS DOUBLE) x FROM range(3)) ORDER BY x DESC, id",
    "SELECT x FROM (SELECT CAST(CASE WHEN id=1 THEN 'NaN' WHEN id=2 THEN 'inf' ELSE '1' END AS DOUBLE) x FROM range(3)) WHERE x > 5",
    "SELECT 0.0D = -0.0D",
    "SELECT CAST('-0' AS DOUBLE), CAST('-0.0' AS DOUBLE)",
    "SELECT 1 / CAST('-0.0' AS DOUBLE)",
    "SELECT CAST(s AS DOUBLE) / CAST('inf' AS DOUBLE), -CAST(s AS DOUBLE), CAST(s AS DOUBLE)*-1, 0 - CAST(s AS DOUBLE) FROM VALUES ('0'),('-0.0') t(s)",
    "SELECT -CAST(id AS DOUBLE), -(CAST(id AS DOUBLE)) = 0 FROM range(1)",
    "SELECT CAST(-2147483648 AS INT) % -1, -9223372036854775808 % -1, (-9223372036854775807 - 1) % -1",
    "SELECT (id - 9223372036854775807 - 1) % -1, pmod(id - 9223372036854775807 - 1, -1), (id - 9223372036854775807 - 1) DIV -1 FROM range(1)",
    "SELECT (id - 9223372036854775807 - 1) % (id-1) FROM range(1)",
    "SELECT pmod(id - 9223372036854775807 - 1, id-1), pmod(-7, id-3), pmod(7, id-3), pmod(-7,3), pmod(7,-3), -7 % 3, 7 % -3, -7 DIV 2, 7 DIV -2 FROM range(1)",
    "SELECT pmod(9223372036854775807, id - 9223372036854775807 - 1), pmod(id - 9223372036854775807-1, 9223372036854775807), pmod(-9223372036854775807, id+9223372036854775807) FROM range(1)",
    "SELECT pmod(CAST(-7 AS TINYINT), CAST(100 AS TINYINT)), pmod(CAST(-100 AS TINYINT), CAST(127 AS TINYINT)), CAST(100 AS TINYINT) % CAST(-128 AS TINYINT)",
    "SELECT pmod(-7.5D, 2D), -7.5D % 2D, pmod(CAST(id AS DOUBLE)-7.5, 2), (CAST(id AS DOUBLE)-7.5) % 2, CAST(id AS DOUBLE) % 0 FROM range(1)",
    "SELECT CAST(id AS DOUBLE) / 0 FROM range(1)",
    "SELECT CAST(id AS DOUBLE) % (id) FROM range(1)",
    "SELECT CAST(id AS FLOAT) + CAST(0.1 AS FLOAT), CAST(id AS FLOAT) * CAST(3 AS FLOAT), CAST(1 AS FLOAT)/CAST(3 AS FLOAT), CAST(16777216 AS FLOAT) + CAST(1 AS FLOAT) FROM range(2)",
    "SELECT CAST(id AS TINYINT) + CAST(100 AS TINYINT) FROM range(27, 29)",
    "SELECT CAST(id AS SMALLINT) * CAST(id AS SMALLINT) FROM range(181,183)",
    "SELECT CAST(id AS INT) * 65536 FROM range(32767, 32769)",
    "SELECT -CAST(id AS TINYINT) FROM range(1)",
    "SELECT -(id - 9223372036854775807 - 1) FROM range(1)",
    "SELECT id * 4611686018427387904 FROM range(3)",
    "SELECT (id-9223372036854775807-1) * -1 FROM range(1)",
    "SELECT id - 9223372036854775807 - 2 FROM range(1)",
    "SELECT 1 + '1', '2' * 3, 1 + '1.5'",
    "SELECT '1' + 1.5D",
    "SELECT 'a' = 1",
    "SELECT '1' = 1, '1' < 2, 1 = 1.0, 1 = 1.0D, CAST(1 AS BIGINT) = CAST(1 AS FLOAT), 'a' < 'b', 'a' = 'A', true > false, 'ab' < 'abc', 'é' > 'z', 'a ' = 'a'",
    "SELECT 16777217 = CAST(16777216 AS FLOAT), CAST(16777217 AS BIGINT) = CAST(16777216 AS FLOAT), 9007199254740993 = 9007199254740992D, 0.1 = 0.1D, CAST(0.1 AS FLOAT) = 0.1D, CAST(0.1 AS FLOAT) = 0.1",
    "SELECT 1.5 + 1, 1.5 * 2.25, 1.5 - 2, 1.5 % 0.4, 10.5 DIV 3, 10.5 / 3, CAST(1 AS DECIMAL(10,0)) / 3, 7.5 % 2, -7.5 % 2, pmod(-7.5, 2), -7.5 DIV 2",
    "SELECT 1.5 / 0",
    "SELECT 1.5 % 0",
    "SELECT 10.5 DIV 0",
    "SELECT CAST(id AS DECIMAL(10,2)) / 3, CAST(id AS DECIMAL(10,2)) / 7.0, CAST(id+1 AS DECIMAL(10,2)) / CAST(id+3 AS DECIMAL(4,3)), CAST(-id-1 AS DECIMAL(10,2)) / 3 FROM range(3)",
    "SELECT CAST(2 AS DECIMAL(10,2)) / 3, CAST(1 AS DECIMAL(10,2)) / 6, CAST(-1 AS DECIMAL(10,2)) / 6, CAST(5 AS DECIMAL(10,0)) / CAST(1000000 AS DECIMAL(10,0)) ",
    "SELECT CAST(id AS DECIMAL(10,2)) / 1.0, CAST(id AS DECIMAL(10,2)) / 10, CAST(id AS DECIMAL(10,2)) / 1, CAST(id AS DECIMAL(10,2)) / CAST(1 AS DECIMAL(5,0)) FROM range(1,3)",
    "SELECT CAST(id AS DECIMAL(10,2)) / (id-1) FROM range(1,3)",
    "SELECT CAST(99999999.99 AS DECIMAL(10,2)) * CAST(99999999.99 AS DECIMAL(10,2)), CAST(99999999.99 AS DECIMAL(10,2)) + CAST(99999999.99 AS DECIMAL(10,2)), 1.5 + id, 1.5 * id, id / 1.5 FROM range(2)",
]

P3 = [
    "SELECT CAST(s AS DOUBLE) = CAST(s AS DOUBLE), CAST(s AS DOUBLE) > 1e308, CAST(s AS DOUBLE) < 0, CAST(s AS DOUBLE) <=> CAST(s AS DOUBLE), CAST(s AS DOUBLE) != CAST(s AS DOUBLE) FROM VALUES ('NaN') t(s)",
    "SELECT x FROM (SELECT CAST(CASE WHEN id=1 THEN 'NaN' WHEN id=2 THEN 'inf' ELSE '1' END AS DOUBLE) x FROM range(3)) WHERE x > 5",
    "SELECT pmod(-7, id-3), -7 DIV 2, 7 DIV -2 FROM range(1)",
    "SELECT 10.5 / 3, CAST(1 AS DECIMAL(10,0)) / 3",
    "SELECT CAST(id AS DECIMAL(10,2)) / 1.0, CAST(id AS DECIMAL(10,2)) / 10, CAST(id AS DECIMAL(10,2)) / 1 FROM range(1,3)",
    "SELECT CAST('1d' AS DOUBLE)",
    "SELECT 1.5 + 1, 1.5 * 2, 1.5 - 2, 7.5 % 2, 1.5 = 1, 1.5 > 1, coalesce(1.5, 1), CASE WHEN true THEN 1.5 ELSE 1 END",
    "SELECT id + 1.5, id * 1.5, id % 1.5, 1.5 > id, coalesce(id, 1.5) FROM range(2)",
    "SELECT a AND b, a OR b, NOT a, a = b, a <=> b, a IS NULL, coalesce(a, b), IF(a, 1, 2), CASE WHEN a THEN 1 WHEN b THEN 2 END FROM VALUES (true, NULL), (NULL, false), (false, NULL), (NULL, true), (NULL, NULL) t(a, b)",
    "SELECT id, id > 1 AND id < 3, (id > 1) & (id < 3) FROM range(4)",
    "SELECT mod(id, 2), id % 2, pmod(id, 2), id div 2, -id, NOT (id = 1), id != 1, id <> 1, isnull(id), isnotnull(id), id IS NULL, id IS NOT NULL, if(id=1, 1, 2), coalesce(id, 2), nvl(id, 2), ifnull(id, 3) FROM range(2)",
    "SELECT CASE WHEN id = 0 THEN 'a' WHEN id = 1 THEN 'b' END, CASE id WHEN 0 THEN 1 ELSE 2 END FROM range(3)",
    "SELECT rand(1) < 2, random(1) >= 0 FROM range(2)",
    "SELECT CASE WHEN id=0 THEN 1 WHEN id=1 THEN 2.5 ELSE 3L END, CASE WHEN id=0 THEN 1 ELSE '2' END FROM range(3)",
    "SELECT coalesce(NULL, id, 5), coalesce(NULL, NULL), coalesce(CASE WHEN id=0 THEN NULL ELSE 1 END, CASE WHEN id=1 THEN NULL ELSE 2.5 END, id) FROM range(3)",
    "SELECT id BETWEEN 1 AND 2, id IN (1,2), id NOT IN (1) FROM range(3)",
    "SELECT 1 WHERE NULL",
    "SELECT id FROM range(3) WHERE NULL",
    "SELECT id FROM range(3) WHERE CASE WHEN id = 1 THEN NULL ELSE id > 0 END",
    "SELECT id FROM range(3) WHERE NOT (CASE WHEN id = 1 THEN NULL ELSE id > 0 END)",
    "SELECT 1 AS a, 2 AS a",
    "SELECT a FROM (SELECT 1 AS a, 2 AS a)",
    "SELECT * FROM (SELECT id, id AS b, id+1 AS c FROM range(2)) t WHERE t.b = 1",
    "SELECT t.* , t.id FROM range(2) t",
    "SELECT x.id FROM range(2) t",
    "SELECT ID, Id AS iD FROM range(1)",
    "SELECT id FROM range(5) LIMIT 2 OFFSET 1",
    "SELECT id FROM range(5) OFFSET 3",
    "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) LIMIT 2 OFFSET 1",
    "SELECT id FROM (SELECT id FROM range(10) LIMIT 5 OFFSET 2) LIMIT 4 OFFSET 1",
    "SELECT id FROM (SELECT id FROM range(10) ORDER BY id DESC LIMIT 5) ORDER BY id LIMIT 2",
    "SELECT id FROM (SELECT id FROM range(10) ORDER BY id DESC LIMIT 5) WHERE id % 2 = 0 LIMIT 2",
    "SELECT id FROM (SELECT id FROM range(10) ORDER BY id DESC) LIMIT 3",
    "SELECT id FROM (SELECT id FROM range(10) ORDER BY id DESC LIMIT 5) t",
    "SELECT id FROM (SELECT id, -id n FROM range(10) ORDER BY n LIMIT 5) t LIMIT 2",
    "SELECT id % 3 k, id FROM range(7) ORDER BY k DESC, id LIMIT 4",
    "SELECT id % 3 k FROM range(7) ORDER BY 1 DESC, id DESC",
    "SELECT CASE WHEN id % 2 = 0 THEN NULL ELSE id END k FROM range(6) ORDER BY k",
    "SELECT CASE WHEN id % 2 = 0 THEN NULL ELSE id END k FROM range(6) ORDER BY k DESC",
    "SELECT CASE WHEN id % 2 = 0 THEN NULL ELSE id END k FROM range(6) ORDER BY k NULLS LAST, id DESC",
    "SELECT id FROM range(10, 0, -3)",
    "SELECT id FROM range(10, 0, -3) LIMIT 2",
    "SELECT * FROM range(3, 10, 2) WHERE id > 4",
    "SELECT * FROM range(5, 2)",
    "SELECT id FROM range(0, 10, 3, 4) LIMIT 3",
    "SELECT id FROM range(-9223372036854775808, 9223372036854775807, 4611686018427387904)",
    "SELECT * FROM range(1, 5) LIMIT 10",
    "SELECT * FROM range(3) LIMIT 0",
    "SELECT id FROM range(3) ORDER BY id DESC LIMIT 0",
]

P4 = [
    # division path with Spark-nullable cast operand
    f"SELECT (id+{MAX}) DIV CAST(CASE WHEN id=1 THEN '0' ELSE '1' END AS BIGINT) FROM range(1,2)",
    f"SELECT (id+{MAX}) DIV CAST(id-1 AS DECIMAL(20,0)) FROM range(1,2)",
    # constant propagation stale nullable path
    f"SELECT id FROM (SELECT id, CASE WHEN id>100 THEN NULL ELSE id-1 END n FROM range(3) LIMIT 2) WHERE n = 0 AND (id+{MAX}) DIV n > 0",
    # FilterExec per-conjunct null skip
    "SELECT id FROM (SELECT id, CASE WHEN id < 100 THEN NULL ELSE true END x FROM range(3) LIMIT 2) WHERE IF(id=1, x, true) AND 10 DIV (id-1) > 0",
    "SELECT id FROM range(3) WHERE (CASE WHEN id=1 THEN NULL ELSE true END) AND 10 DIV (id-1) > 0",
    # FilterExec null-check interleaving
    "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE 10 DIV id > 0 AND n > 0",
    "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE n > 0 AND 10 DIV id > 0",
    # BooleanSimplification common factor
    "SELECT (10 DIV id > 5 AND id <> 0) OR (10 DIV id < 3 AND id <> 0) FROM range(3)",
    "SELECT id FROM range(3) WHERE (10 DIV id > 5 AND id <> 0) OR (10 DIV id < 3 AND id <> 0)",
    # SimplifyBinaryComparison
    f"SELECT (id + {MAX}) = (id + {MAX}) FROM range(1,2)",
    "SELECT (10 DIV id) <=> (10 DIV id) FROM range(2)",
    f"SELECT (id + {MAX}) >= (id + {MAX}), (id + {MAX}) < (id + {MAX}) FROM range(1,2)",
    # ReorderAssociativeOperator
    f"SELECT (id + {MAX}) + (-1) FROM range(1,2)",
    f"SELECT (id + {MAX}) - 1 FROM range(1,2)",
    f"SELECT ({MAX} + id) + CAST(-1 AS BIGINT) FROM range(1,2)",
    # EliminateSorts
    "SELECT * FROM (SELECT * FROM range(3) ORDER BY 10 DIV id) ORDER BY id",
    "SELECT id FROM range(1) ORDER BY 10 DIV id",
    "SELECT id FROM range(2) ORDER BY 10 DIV id",
    # filter through sort
    "SELECT * FROM (SELECT id FROM range(3) ORDER BY 10 DIV id) WHERE id > 0",
    # FoldablePropagation
    "SELECT 10 DIV x FROM (SELECT id, 0 AS x FROM range(3) WHERE id < 0 LIMIT 2)",
    "SELECT 10 DIV x FROM (SELECT id, 0 AS x FROM range(3) LIMIT 2) WHERE id < 0",
    "SELECT id FROM (SELECT id, 0 AS x FROM range(3) ORDER BY id DESC) WHERE id < 0 AND 10 DIV x > 0",
    # EliminateOffsets / empty propagation
    "SELECT 10 DIV id FROM range(3) OFFSET 5",
    "SELECT 10 DIV id FROM range(3) OFFSET 1",
    "SELECT 10 DIV id FROM range(3) WHERE 1 = 0",
    "SELECT CAST('bad' AS INT) FROM range(3) WHERE 1 = 0",
    "SELECT 10 DIV id FROM range(3) WHERE false",
    "SELECT x FROM (SELECT 10 DIV id x FROM range(3) LIMIT 3) WHERE false",
    # limit shapes
    "SELECT * FROM (SELECT 10 DIV (id-5) x FROM range(10) LIMIT 3) WHERE x < 0",
    "SELECT x FROM (SELECT 10 DIV (id-5) x, id FROM range(10) LIMIT 3) WHERE id < 2",
    "SELECT 10 DIV (id-5) FROM range(10) ORDER BY id LIMIT 3",
    "SELECT 10 DIV (id-5) FROM (SELECT id FROM range(10) ORDER BY id DESC) LIMIT 3",
    "SELECT 10 DIV (id-5) FROM (SELECT id FROM range(10) ORDER BY id) LIMIT 3",
    "SELECT 10 DIV (id-5) x FROM range(10) LIMIT 3",
    "SELECT x+1 FROM (SELECT 10 DIV (id-5) x FROM range(10)) LIMIT 3",
    "SELECT x FROM (SELECT 10 DIV (id-5) x FROM range(10) LIMIT 8) LIMIT 3",
    "SELECT x FROM (SELECT 10 DIV (id-5) x FROM range(10) LIMIT 3) LIMIT 8",
    "SELECT 10 DIV (id-5) x FROM range(10) LIMIT 3 OFFSET 4",
    "SELECT x FROM (SELECT 10 DIV (id-5) x FROM range(10) ORDER BY id DESC LIMIT 3) ORDER BY x",
    "SELECT 10 DIV (id-5) x FROM range(10) WHERE id > 5 LIMIT 2",
    "SELECT id FROM range(10) WHERE id > 5 LIMIT 2",
    "SELECT id FROM range(10) WHERE id % 2 = 0 LIMIT 2",
    # local + limit
    "SELECT 10 DIV a FROM (SELECT a FROM VALUES (1),(0),(2) t(a) LIMIT 3) LIMIT 1",
    "SELECT 10 DIV a FROM (SELECT a FROM VALUES (1),(0),(2) t(a) LIMIT 2) LIMIT 1",
    "SELECT 10 DIV a FROM VALUES (1),(0),(2) t(a) LIMIT 1",
    "SELECT a FROM (SELECT a, 10 DIV a x FROM VALUES (1),(0),(2) t(a)) LIMIT 1",
    "SELECT a FROM VALUES (1),(0),(2) t(a) WHERE 10 DIV a > 0 LIMIT 1",
    "SELECT a FROM (SELECT a FROM VALUES (1),(0),(2) t(a) ORDER BY a DESC) WHERE 10 DIV a > 0 LIMIT 1",
    "SELECT 10 DIV a FROM (SELECT a FROM VALUES (1),(0),(2) t(a) ORDER BY a DESC LIMIT 3) LIMIT 1",
    "SELECT a FROM VALUES (0, NULL), (1, 1) t(a, n) WHERE 10 DIV a > 0 AND n > 0",
    "SELECT a FROM VALUES (0, NULL), (1, 1) t(a, n) WHERE n > 0 AND 10 DIV a > 0",
    # rand
    "SELECT r = rand(3) FROM (SELECT id, rand(3) r FROM range(10)) WHERE id >= 5",
    "SELECT rand(3) = rand(3), r = rand(3) FROM (SELECT id, rand(3) r FROM range(10))",
    "SELECT id FROM (SELECT id, rand(3) r FROM range(10)) WHERE id >= 5 AND r = rand(3)",
    "SELECT id, x FROM (SELECT id, rand(1) r, 10 DIV id x FROM range(3)) WHERE id > 0 AND r >= 0",
    "SELECT id FROM (SELECT id, rand(1) r FROM range(3)) WHERE r >= 0 AND 10 DIV id > 0",
    "SELECT id FROM (SELECT id, rand(1) r, 10 DIV id x FROM range(3)) WHERE id > 0",
    "SELECT id FROM (SELECT id, 10 DIV id + rand(1) r FROM range(3)) WHERE id > 0 AND r > -100",
    "SELECT id FROM (SELECT id, rand(1) r FROM range(3)) WHERE id > 0 AND 10 DIV id > r - 100",
    "SELECT count_r FROM (SELECT rand() < 2 AS count_r FROM range(3))",
]

P5 = [
    ("filter_hidden", lambda s: s.range(3).select(col("id").alias("a")).filter("id > 1")),
    ("sort_hidden", lambda s: s.range(3).select((col("id") + 1).alias("a")).sort(col("id").desc())),
    ("sort_planid", lambda s: (lambda df: df.select((df.id * 2).alias("v")).sort(df.id.desc()))(s.range(3))),
    ("withcol_dup", lambda s: s.range(2).select("id", col("id").alias("id")).withColumn("id", lit(7))),
    ("withcol_replace", lambda s: s.range(2).withColumn("id", col("id") + 1).withColumn("b", col("id") * 2)),
    ("withcols", lambda s: s.range(2).withColumns({"a": col("id") + 1, "b": col("id") * 2})),
    ("renamed", lambda s: s.range(2).withColumnRenamed("id", "x").toDF("y")),
    (
        "names",
        lambda s: s.range(2).select(
            (col("id") > 0) & (col("id") < 5),
            ~(col("id") > 0),
            col("id").isNull(),
            when(col("id") > 0, 1).otherwise(2),
            col("id").cast("int"),
            col("id") != 1,
            -col("id"),
            col("id") % 2,
            coalesce(col("id"), lit(1)),
            col("id").eqNullSafe(1),
            (col("id") > 0) | (col("id") < 5),
            col("id").isNotNull(),
            lit(1.5),
            lit("a"),
            lit(None),
            lit(True),
        ),
    ),
    (
        "nan_eq",
        lambda s: s.range(1).select(
            lit(nan) == lit(nan),
            lit(nan) > lit(1.0),
            lit(0.0) == lit(-0.0),
            lit(nan).eqNullSafe(lit(nan)),
            lit(float("inf")) > lit(nan),
        ),
    ),
    ("nan_filter", lambda s: s.range(1).filter(lit(nan) == lit(nan))),
    ("neg0", lambda s: s.range(1).select(-lit(0.0), lit(-0.0), lit(-0.0) * 1)),
    (
        "local_basic",
        lambda s: s.createDataFrame(
            [(3, "a", 1.5, True), (1, None, nan, False), (2, "é", -0.0, None)], "i INT, s STRING, d DOUBLE, b BOOLEAN"
        ),
    ),
    (
        "local_infer",
        lambda s: s.createDataFrame(
            [(3, "a", 1.5, True), (1, None, nan, False), (2, "é", -0.0, None)], ["i", "s", "d", "b"]
        ),
    ),
    (
        "local_filter",
        lambda s: s.createDataFrame([(3, "a"), (1, None), (2, "b")], "i INT, s STRING")
        .filter("s > 'a' OR i = 3")
        .select("i"),
    ),
    (
        "local_neg0",
        lambda s: s.createDataFrame([(-0.0,), (0.0,)], "d DOUBLE").select(col("d"), col("d") == 0, -col("d")),
    ),
    (
        "local_sort_limit",
        lambda s: s.createDataFrame([(3,), (1,), (2,), (None,)], "v INT").sort(col("v").desc()).limit(2),
    ),
    ("local_offset", lambda s: s.createDataFrame([(3,), (1,), (2,), (5,)], "v INT").offset(1).limit(2)),
    ("local_div_limit", lambda s: s.createDataFrame([(1,), (0,), (2,)], "v INT").select(10 / col("v")).limit(1)),
    (
        "local_limit_div_limit",
        lambda s: s.createDataFrame([(1,), (0,), (2,)], "v INT").limit(3).select(lit(10) / col("v")).limit(1),
    ),
    (
        "local_long_float",
        lambda s: s.createDataFrame([(2**53 + 1, 1.5)], "l LONG, f FLOAT").select(
            col("l") + 1, col("f") * 2, col("l") == col("f")
        ),
    ),
    ("local_arr", lambda s: s.createDataFrame([([1, None, 3],), (None,), ([],)], "a ARRAY<INT>")),
    ("local_arr_nan", lambda s: s.createDataFrame([([nan, float("inf"), 1e-320],)], "a ARRAY<DOUBLE>")),
    ("local_empty", lambda s: s.createDataFrame([], "v INT")),
    ("local_empty_proj", lambda s: s.createDataFrame([], "v INT").select(lit(10) / col("v"), lit("bad").cast("int"))),
    (
        "local_strs",
        lambda s: s.createDataFrame(
            [("b",), ("a",), ("é",), ("z",), ("𝄞",), ("\uffff",), ("A",), ("",), (None,)], "s STRING"
        ).sort("s"),
    ),
    (
        "local_str_cmp",
        lambda s: s.createDataFrame([("𝄞", "\uffff"), ("a", "a "), ("é", "z")], "x STRING, y STRING").select(
            col("x") < col("y"), col("x") == col("y")
        ),
    ),
    ("local_big", lambda s: s.createDataFrame([(i,) for i in range(5000)], "v INT").filter("v % 1000 = 7").select("v")),
    ("local_decl_mismatch", lambda s: s.createDataFrame([(1,)], "v INT").select(col("v").cast("long") + 2**62)),
    ("range_parts", lambda s: s.range(0, 10, 1, 4).limit(3)),
    ("range_parts_div", lambda s: s.range(0, 10, 1, 4).select(lit(10) / (col("id") - 5)).limit(3)),
    ("df_sort_sel_limit", lambda s: s.range(10).orderBy(col("id").desc()).select(lit(10) / (col("id") - 5)).limit(3)),
    ("df_offset_only", lambda s: s.range(5).offset(2)),
    ("df_limit_offset", lambda s: s.range(5).limit(4).offset(1)),
    ("df_take_like", lambda s: s.range(5).filter(col("id") > 1).limit(2)),
    ("df_rand", lambda s: s.range(5).select(rand(7).alias("r")).filter("r >= 0 AND r < 1").select(lit(1))),
    ("df_rand_noseed_eq", lambda s: s.range(5).select((rand() == rand()).alias("e"))),
    ("df_cast_modes", lambda s: s.range(1).select(lit("x").try_cast("int"), lit("12").cast("int"))),
    ("df_try_cast_long", lambda s: s.range(2, 4).select((col("id") * 1500000000).try_cast("int"))),
    ("df_sortWithin", lambda s: s.range(3).sortWithinPartitions(col("id").desc())),
    ("df_dropdup", lambda s: s.range(3).distinct()),
    ("df_selectExpr_star", lambda s: s.range(2).selectExpr("*", "id + 1 AS b").select("b", "*")),
    ("df_alias_q", lambda s: s.range(2).alias("t").select("t.id", col("t.id") + 1)),
    ("df_drop", lambda s: s.range(2).withColumn("b", col("id") + 1).drop("id")),
    (
        "df_when_types",
        lambda s: s.range(3).select(
            when(col("id") == 0, 1).when(col("id") == 1, 2.5), when(col("id") == 0, lit(None)).otherwise(col("id"))
        ),
    ),
]

P6 = [
    ("arr_nan_only", lambda s: s.createDataFrame([([nan],)], "a ARRAY<DOUBLE>")),
    ("arr_inf_only", lambda s: s.createDataFrame([([float("inf")],)], "a ARRAY<DOUBLE>")),
    ("arr_float", lambda s: s.createDataFrame([([1.5, 0.1],)], "a ARRAY<FLOAT>")),
    ("arr_long", lambda s: s.createDataFrame([([2**63 - 1, -(2**63), 2**53 + 1],)], "a ARRAY<BIGINT>")),
    ("arr_infer", lambda s: s.createDataFrame([([1, 2],), ([3],)], ["a"])),
    (
        "d2l",
        "SELECT CAST(CAST('9223372036854775807' AS DOUBLE) AS BIGINT), CAST(CAST('-9223372036854775808' AS DOUBLE) AS BIGINT), CAST(CAST('2147483647.9' AS DOUBLE) AS INT), CAST(CAST('-2147483648.9' AS DOUBLE) AS INT), CAST(CAST('9223372036854775807' AS FLOAT) AS BIGINT), CAST(CAST('127.9' AS DOUBLE) AS TINYINT)",
    ),
    ("d2l_over", "SELECT CAST(CAST('9223372036854777856' AS DOUBLE) AS BIGINT)"),
    (
        "dec2int",
        "SELECT CAST(2147483647.9 AS INT), CAST(-2147483648.9 AS INT), CAST(-0.5 AS INT), CAST(127.99 AS TINYINT)",
    ),
    ("int2dec", "SELECT CAST(id AS DECIMAL(3,1)) FROM range(99,101)"),
    (
        "dec2dec",
        "SELECT CAST(CAST(id AS DECIMAL(10,3)) / 8 AS DECIMAL(10,2)), CAST(1.005 AS DECIMAL(10,2)), CAST(-1.005 AS DECIMAL(10,2)), CAST(0.5 AS DECIMAL(1,0)), CAST(1.5 AS DECIMAL(5,0)), CAST(2.5 AS DECIMAL(5,0)) FROM range(1,2)",
    ),
    ("str2dec", "SELECT CAST('1.5' AS DECIMAL(5,2))"),
    ("str2int_ws", "SELECT CAST(s AS INT) FROM VALUES ('\t8\n'), (' 9 '), ('\u00a010') t(s)"),
    (
        "str2int_legacy_like",
        "SELECT TRY_CAST(s AS BIGINT), TRY_CAST(s AS DOUBLE), TRY_CAST(s AS FLOAT) FROM VALUES ('9223372036854775807'),('9223372036854775808'),('-9223372036854775808'),('00012'),('1.0'),('1e3'),('１２'),('+ 1'),('--1'),('0.1'),('1E-2'),('1e'),('Infinity '),('  inf'),('1D'),('.5'),('5.'),('+.5e1'),('1e309'),('4.9e-325'), ('1_0'), ('٣') t(s)",
    ),
    ("ts", "SELECT CAST(CAST(id AS TIMESTAMP) AS BIGINT), CAST(CAST(-id AS TIMESTAMP) AS BIGINT) FROM range(3)"),
    ("ts_out", "SELECT CAST(id AS TIMESTAMP) FROM range(2)"),
    ("ts_cmp", "SELECT CAST(id AS TIMESTAMP) < CAST(1 AS TIMESTAMP) FROM range(3)"),
    ("ts_int", "SELECT CAST(CAST(id AS INT) AS TIMESTAMP), CAST(CAST(id AS TIMESTAMP) AS INT) FROM range(2)"),
    (
        "int_str",
        "SELECT CAST(id AS STRING) || 'x', CAST(-id AS STRING), CAST(CAST(id AS TINYINT) AS STRING) FROM range(2)",
    ),
    ("str_cmp_num", "SELECT CAST(id AS STRING) < '10', '2' > CAST(id AS STRING) FROM range(12, 13)"),
    ("str_eq_int", "SELECT '1' = id, id = '1', id < '2', '01' = id, ' 1' = id FROM range(1,2)"),
    ("bool_cmp", "SELECT true = 1"),
    (
        "null_typed",
        "SELECT NULL + 1, NULL = NULL, NULL AND NULL, CAST(NULL AS INT) / 0, 1 / NULL, NULL DIV 0, -NULL, NULL IS NULL, coalesce(NULL, 1), if(NULL, 1, 2), CASE WHEN NULL THEN 1 ELSE 2 END",
    ),
    ("null_div0", "SELECT CAST(NULL AS INT) DIV 0, 1 DIV CAST(NULL AS INT), id DIV 0 FROM range(0)"),
    ("div0_const", "SELECT 1 DIV 0"),
    ("div0_const_empty", "SELECT 1 DIV 0 FROM range(0)"),
    ("div0_case", "SELECT CASE WHEN id > 5 THEN 1 DIV 0 ELSE 1 END FROM range(3)"),
    ("div0_and", "SELECT id FROM range(3) WHERE id > 5 AND 1 DIV 0 > 0"),
    ("div0_or", "SELECT id FROM range(3) WHERE id < 5 OR 1 DIV 0 > 0"),
    ("div0_coalesce", "SELECT coalesce(id, 1 DIV 0) FROM range(3)"),
    (
        "div0_if_fold",
        "SELECT IF(1 = 1, 1, 1 DIV 0), IF(1 = 2, 1 DIV 0, 2), CASE WHEN 1 = 1 THEN 1 WHEN 1 DIV 0 > 0 THEN 2 END",
    ),
    ("case_cond_fold", "SELECT CASE WHEN id > 5 THEN 1 WHEN 1 DIV 0 > 0 THEN 2 ELSE 3 END FROM range(3)"),
    (
        "nested_guard",
        "SELECT CASE WHEN id=0 THEN 0 ELSE (CASE WHEN 10 DIV id > 5 THEN 100 DIV (id-1) ELSE 2 END) END FROM range(4)",
    ),
    (
        "guard_reuse",
        "SELECT x, x + 1, CASE WHEN id = 0 THEN 0 ELSE x END FROM (SELECT id, 10 DIV id x FROM range(1, 3))",
    ),
    ("multi_use", "SELECT x + x FROM (SELECT 10 DIV id x FROM range(0, 3)) WHERE false"),
    ("multi_use2", "SELECT CASE WHEN id = 0 THEN 0 ELSE x + x END FROM (SELECT id, 10 DIV id x FROM range(0, 3))"),
    (
        "multi_use3",
        "SELECT CASE WHEN id = 0 THEN 0 ELSE x END, CASE WHEN id = 0 THEN 1 ELSE x END FROM (SELECT id, 10 DIV id x FROM range(0, 3))",
    ),
    (
        "coalesce3",
        "SELECT coalesce(CASE WHEN id=0 THEN NULL ELSE id END, CASE WHEN id=0 THEN 5 ELSE 10 DIV (id-1) END, 10 DIV id) FROM range(2)",
    ),
    ("or_guard", "SELECT id=0 OR (id=1 AND 10 DIV (id-1) > 0) OR 10 DIV id > 3 FROM range(4)"),
    ("filter_order", "SELECT id FROM range(4) WHERE 10 DIV id > 3 AND id > 0"),
    ("filter_order2", "SELECT id FROM (SELECT id FROM range(4) WHERE id > 0) WHERE 10 DIV id > 3"),
    ("filter_order3", "SELECT id FROM (SELECT id FROM range(4) WHERE 10 DIV id > 3) WHERE id > 0"),
    ("filter_proj", "SELECT x FROM (SELECT id, 10 DIV id x FROM range(4)) WHERE id > 0"),
    ("filter_proj2", "SELECT x FROM (SELECT id, 10 DIV id x FROM range(4)) WHERE id > 0 AND x > 3"),
    ("filter_proj3", "SELECT x FROM (SELECT id, 10 DIV id x FROM range(4)) WHERE x > 3 AND id > 0"),
    ("filter_proj4", "SELECT x, x+1 FROM (SELECT id, 10 DIV id x FROM range(4)) WHERE id > 0 AND x > 3"),
    (
        "isnotnull_expr",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE 10 DIV id > 0 AND (n + 1) IS NOT NULL",
    ),
    (
        "not_null_div",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE n IS NOT NULL AND 10 DIV id > 0",
    ),
    (
        "null_div_isnull",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE n IS NULL OR 10 DIV id > 0",
    ),
]


def wrap(f):
    def g(s):
        v = f(s)
        return s.range(1).select(lit(repr(v)).alias("v"))

    return g


P7 = [
    ("sql_args", lambda s: s.sql("SELECT :x + id AS y FROM range(2)", args={"x": 5})),
    ("sql_pos_args", lambda s: s.sql("SELECT ? + id AS y FROM range(2)", args=[5])),
    ("count", wrap(lambda s: s.range(3).count())),
    ("isEmpty", wrap(lambda s: s.range(3).isEmpty())),
    ("tail", wrap(lambda s: s.range(3).tail(1))),
    ("first", wrap(lambda s: s.range(3).first())),
    ("show", wrap(lambda s: s.range(3)._show_string())),
    ("explain", wrap(lambda s: len(s.range(3)._explain_string()) > 0)),
    ("view", wrap(lambda s: (s.range(3).createOrReplaceTempView("v"), s.sql("SELECT * FROM v").collect())[1])),
    ("columns_unimpl", wrap(lambda s: s.range(3).groupBy().count().columns)),
    ("semantic", wrap(lambda s: s.range(3).sameSemantics(s.range(3)))),
    ("sql_cmd", wrap(lambda s: s.sql("SET spark.sql.ansi.enabled=false").collect())),
    ("sql_show", wrap(lambda s: s.sql("SHOW TABLES").collect())),
    ("to_pandas_names", wrap(lambda s: s.sql("SELECT 1 AS a, 2 AS a").columns)),
    ("multi_stmt", lambda s: s.sql("SELECT 1; SELECT 2")),
    ("with_cte", lambda s: s.sql("WITH t AS (SELECT 1 x) SELECT * FROM t")),
    ("subq", lambda s: s.sql("SELECT (SELECT 1)")),
    ("tablesample", lambda s: s.sql("SELECT * FROM range(10) TABLESAMPLE (50 PERCENT)")),
    ("distinct", lambda s: s.sql("SELECT DISTINCT id FROM range(3)")),
    ("qualify_star_except", lambda s: s.sql("SELECT * EXCEPT (id) FROM (SELECT id, id+1 b FROM range(2))")),
    ("lateral_alias", lambda s: s.sql("SELECT id + 1 AS a, a + 1 AS b FROM range(2)")),
    ("order_alias_expr", lambda s: s.sql("SELECT id AS a FROM range(3) ORDER BY a + 1 DESC")),
    ("order_agg", lambda s: s.sql("SELECT id FROM range(3) ORDER BY max(id)")),
    ("having", lambda s: s.sql("SELECT id FROM range(3) HAVING id > 1")),
    ("limit_expr", lambda s: s.sql("SELECT id FROM range(5) LIMIT 1+1")),
    ("values_expr", lambda s: s.sql("SELECT * FROM VALUES (1, 'a'), (2, NULL) AS t(x, y) WHERE y IS NULL")),
    ("values_mixed", lambda s: s.sql("SELECT * FROM VALUES (1), (2.5), (NULL)")),
    ("values_long", lambda s: s.sql("SELECT col1 + 1 FROM VALUES (1), (3000000000)")),
    ("inline_noalias", lambda s: s.sql("VALUES (1, 2), (3, 4)")),
    ("select_noFrom_where", lambda s: s.sql("SELECT 1 AS x WHERE 1 = 1")),
    ("nested_alias_scope", lambda s: s.sql("SELECT t.id, u.id FROM (SELECT * FROM range(2) t) u")),
    ("backtick", lambda s: s.sql("SELECT `id` AS `a b`, id AS `A B2` FROM range(1)")),
    ("case_sens_alias", lambda s: s.sql("SELECT A FROM (SELECT id AS a FROM range(1))")),
    (
        "legacy_arith",
        lambda s: (
            s.conf.set("spark.sql.ansi.enabled", "false"),
            s.sql(
                "SELECT id + 9223372036854775807, id * 4611686018427387904, 10 DIV (id-1), 10 / (id-1), 10 % (id-1), -(id - 9223372036854775807 - 2), CAST(id AS INT) * 2147483647 * 3, CAST(id+127 AS TINYINT) + CAST(1 AS TINYINT) FROM range(1, 3)"
            ),
        )[1],
    ),
    (
        "legacy_cast",
        lambda s: (
            s.conf.set("spark.sql.ansi.enabled", "false"),
            s.sql(
                "SELECT CAST(s AS INT), CAST(s AS BIGINT), CAST(s AS DOUBLE), CAST(s AS TINYINT) FROM VALUES ('1.9'),('-1.9'),('.5'),('5.'),('abc'),('1e2'),(' 7 '),('300'),('-.'),('.'),('+.5'),('1.2.3'),('9999999999'),('1.9e0'),('-0.5'),('1 .5') t(s)"
            ),
        )[1],
    ),
    (
        "legacy_cmp",
        lambda s: (
            s.conf.set("spark.sql.ansi.enabled", "false"),
            s.sql("SELECT '1' = id, 'a' = id, '1.0' = id, id = '1', 1 + '1', '1.5' + id FROM range(1,2)"),
        )[1],
    ),
    (
        "legacy_div_null",
        lambda s: (
            s.conf.set("spark.sql.ansi.enabled", "false"),
            s.sql(
                "SELECT (id + 9223372036854775807) DIV (id-1), CASE WHEN id=1 THEN NULL ELSE id END / (id-1) FROM range(1,3)"
            ),
        )[1],
    ),
    (
        "nocodegen",
        lambda s: (
            s.conf.set("spark.sql.codegen.wholeStage", "false"),
            s.sql(
                "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE n IS NOT NULL AND 10 DIV id > 0"
            ),
        )[1],
    ),
    (
        "nocodegen2",
        lambda s: (
            s.conf.set("spark.sql.codegen.wholeStage", "false"),
            s.sql("SELECT (id+9223372036854775807) DIV (id-1) FROM range(1,2)"),
        )[1],
    ),
    (
        "nocodegen_limit",
        lambda s: (
            s.conf.set("spark.sql.codegen.wholeStage", "false"),
            s.sql("SELECT 10 DIV (id-5) FROM range(10) LIMIT 3"),
        )[1],
    ),
    (
        "tz",
        lambda s: (
            s.conf.set("spark.sql.session.timeZone", "Asia/Shanghai"),
            s.sql("SELECT CAST(id AS TIMESTAMP) FROM range(1)"),
        )[1],
    ),
]

# Individual counterexamples from all three reviews, including the two
# independent failure sites for each error-choice case.
EXTRA = [
    (
        "np9",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) WHERE 10 DIV id > 0 AND n > 1",
    ),
    ("np9_independent", "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE 1 DIV id>0 AND n>0"),
    (
        "np4_explicit",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE (1 DIV id+n) IS NOT NULL",
    ),
    ("cast_force", "SELECT id FROM range(2) WHERE CAST(IF(id=0,'x','1') AS INT) IS NOT NULL"),
    ("cast_java", "SELECT TRY_CAST(s AS DOUBLE) FROM VALUES ('1d'),('1f'),('0x1p3') t(s)"),
    ("cast_java_ansi", "SELECT CAST(s AS DOUBLE) FROM VALUES ('1d'),('1f'),('0x1p3') t(s)"),
    ("cast_nan", "SELECT TRY_CAST('-nan' AS DOUBLE)"),
    ("cast_space", "SELECT CAST('\u00a010' AS INT)"),
    (
        "cast_dot",
        lambda s: (
            s.conf.set("spark.sql.ansi.enabled", "false"),
            s.sql("SELECT CAST('.' AS INT), CAST('1 .5' AS INT)"),
        )[1],
    ),
    ("cast_long", "SELECT CAST(CAST('9223372036854775807' AS DOUBLE) AS BIGINT)"),
    ("decimal_min", "SELECT 1.0/3, 1.0/3=0.333333"),
    ("decimal_mixed", "SELECT 10.5/3, 1.5+1"),
    ("decimal_sub", "SELECT (CAST(id AS DECIMAL(10,2)) - 5) / CAST(3 AS DECIMAL(3,0)) FROM range(2)"),
    ("decimal_overflow", "SELECT CAST(999 AS DECIMAL(2,0))"),
    ("pmod", "SELECT pmod(-2147483646,-2147483647)"),
    ("nan", lambda s: s.range(2).select(col("id") + lit(nan))),
    ("nan_equal", lambda s: s.range(1).select(lit(nan) == lit(nan))),
    ("nan_literal", lambda s: s.range(1).select(lit(nan), lit(-0.0))),
    ("float_negate", "SELECT -CAST(id AS DOUBLE) FROM range(1)"),
    ("double_name", "SELECT CAST(id AS DOUBLE) + 1e308, IF(id=1,1,0), NOT(id=1), id div 2, isnull(id) FROM range(2)"),
    ("cast_name", "SELECT id FROM (SELECT CAST(id AS INT) FROM range(3))"),
    ("array_float", lambda s: s.createDataFrame([([nan, float("inf"), float("-inf")],)], "a ARRAY<FLOAT>")),
    ("array_double", lambda s: s.createDataFrame([([nan, float("inf"), float("-inf")],)], "a ARRAY<DOUBLE>")),
    ("array_pair", lambda s: s.createDataFrame([([nan, float("inf")],)], "a ARRAY<DOUBLE>")),
    ("dup", lambda s: s.range(2).select("id", "id").withColumn("id", lit(9))),
    ("todf", lambda s: s.range(2).select("id", "id").toDF("x", "y").select("y")),
    ("hidden", "SELECT id AS a FROM range(3) ORDER BY id+1"),
    ("hidden_sort", lambda s: s.range(3).select((col("id") * 2).alias("x")).sort(col("id") + 1)),
    ("hidden_filter", lambda s: s.range(3).select((col("id") * 2).alias("x")).filter(col("id") > 0)),
    ("ordinal", lambda s: s.range(3).orderBy(lit(1).desc()).limit(1)),
    ("long_order", "SELECT id FROM range(2) ORDER BY 1L DESC LIMIT 1"),
    (
        "tz_literal",
        lambda s: (
            s.conf.set("spark.sql.session.timeZone", "America/Los_Angeles"),
            s.sql("SELECT CAST(TIMESTAMP '1970-01-01 00:00:00' AS BIGINT)"),
        )[1],
    ),
    ("prop_eq", "SELECT id FROM range(3) WHERE id=9 AND 1 DIV (id-9)=1"),
    ("prop_nullsafe", "SELECT id FROM range(3) WHERE id<=>9 AND 1 DIV (id-9)=1"),
    ("prop_isnull", "SELECT id FROM range(3) WHERE id=9 AND (10 DIV (id-9)) IS NULL"),
    ("prop_cmp", "SELECT id FROM range(3) WHERE 1 DIV id>0 AND 1>2"),
    (
        "local_limit",
        lambda s: s.createDataFrame([(0,), (1,)], "i INT").limit(1).selectExpr("i", "1 DIV i AS x").select("i"),
    ),
    ("range_parts", "SELECT 10 DIV (id-3) FROM range(0,10,1,4) LIMIT 3"),
    ("range_single", "SELECT 10 DIV (id-3) FROM range(0,10,1,1) LIMIT 3"),
    ("range_parts_df", lambda s: s.range(0, 10, 1, 4).selectExpr("10 DIV (id-3)").limit(3)),
    ("topk", "SELECT 1 DIV (id-2) FROM (SELECT id FROM range(3) ORDER BY id DESC) LIMIT 1 OFFSET 1"),
    ("prefix", "SELECT id FROM (SELECT id,1 DIV (id-2) x FROM range(0,3,1,1) LIMIT 1) WHERE x<=0"),
    (
        "prefix_filter",
        lambda s: s.range(10).select((lit(10) / (col("id") - 3)).alias("x")).limit(5).filter("x < 0").limit(2),
    ),
    ("rand_filter", "SELECT id FROM (SELECT id,rand(3) r FROM range(3)) WHERE id>0 AND r=rand(3)"),
    ("rand_case", "SELECT IF(id>0,rand(1),0)=rand(1) FROM range(3)"),
    ("rand_when", lambda s: s.range(4).select(when(col("id") % 2 == 0, rand(7)).otherwise(rand(7)) == rand(7))),
    ("lazy_project", "SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand(3) r FROM range(2))"),
    ("lazy_filter", "SELECT id FROM (SELECT id,1 DIV id x FROM range(2)) WHERE rand(1)=rand(1) OR x>0"),
    ("div_rebind", f"SELECT (id+{MAX}) DIV IF(true,id-1,NULL) FROM range(1,2)"),
    ("div_interpreted", f"SELECT (id+{MAX}) DIV (id-1) FROM VALUES (1) t(id)"),
    ("if_empty", "SELECT IF(1 DIV 0>0,id,0) FROM range(0)"),
    ("coalesce_empty", "SELECT coalesce(1 DIV 0,id) FROM range(0)"),
    ("choice_rows", lambda s: s.range(3).select(expr(f"(id + {MAX}) div (id - 1)"))),
    ("choice_cols", lambda s: s.range(2).select(expr("10 div (id-1)"), expr("CAST(id AS INT) - 2147483647 - 2"))),
    ("choice_cast", "SELECT CAST(IF(id=2,'bad','1') AS INT), 10 DIV id FROM range(3)"),
]


def previous():
    for i, queries in enumerate((P1, P2, P3, P4), 1):
        for j, sql in enumerate(queries):
            yield f"c_cr2_p{i}_{j:02}", sql
    for prefix, group in [("p5_", P5), ("p6_", P6), ("p7_", P7), ("", EXTRA)]:
        for name, case in group:
            yield f"c_cr2_{prefix}{name}", case
    yield from review3.cases()
    yield from review4.cases()


def cases():
    import cases as original
    import gen
    import review5
    import review6

    seen = set(original.SQL.values())
    for group in (previous(), review5.cases(), review6.cases()):
        for name, probe in group:
            if isinstance(probe, str):
                seen.add(probe)
            yield name, probe
    yield from gen.cases(seen)
