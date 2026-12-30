"""Round-three differential repros. Keep SQL probe numbers stable across reruns."""

from pyspark.sql.connect import functions as F


def configured(key, value, query):
    def run(s):
        s.conf.set("spark.sql." + key, value)
        return s.sql(query) if isinstance(query, str) else query(s)

    run.query = query
    return run


def frame(f):
    return lambda s: f(s.range(5))


def cases():
    yield "c_cr3_codex_a08", "SELECT 1 DIV id FROM (SELECT id FROM range(3) LIMIT 1) OFFSET 1"
    yield "c_cr3_codex_a09", "SELECT 1 DIV id FROM (SELECT id FROM range(3) LIMIT 2) OFFSET 2"
    yield "c_cr3_codex_a10", "SELECT id FROM range(3) WHERE 1 DIV id>0 AND 1+1=3"
    yield "c_cr3_codex_a11", "SELECT id FROM range(3) WHERE 1 DIV id>0 AND 1=2-2"
    yield "c_cr3_codex_a12", "SELECT id FROM range(3) WHERE id=5+4 AND 1 DIV (id-9)=1"
    yield "c_cr3_codex_a13", "SELECT id FROM range(3) WHERE id=2 AND id=1 AND 1 DIV (id-2)=1"
    yield "c_cr3_codex_a16", "SELECT id FROM range(3) WHERE 1 DIV id>0 AND (id=0 AND id=1)"
    yield "c_cr3_codex_a19", "SELECT id FROM range(3) WHERE 1 DIV id>0 AND NOT(true)"
    yield "c_cr3_codex_a31", "SELECT x,r>=0 FROM (SELECT id,1 DIV id x,rand(7) r FROM range(3)) WHERE id>0 AND x>0"
    yield "c_cr3_codex_a34", "SELECT id FROM range(3) LIMIT 1L"
    yield "c_cr3_codex_a35", "SELECT id FROM range(3) OFFSET 1L"
    yield "c_cr3_codex_a36", "SELECT id FROM range(3) LIMIT 2147483648"
    yield "c_cr3_codex_a37", "SELECT id FROM range(3) LIMIT 1 OFFSET 2147483647"
    yield "c_cr3_codex_a39", "SELECT id FROM range(3) SORT BY id DESC"
    yield "c_cr3_codex_a40", "SELECT id FROM range(3) DISTRIBUTE BY id"
    yield "c_cr3_codex_a51", "SELECT 9223372036854775808.0 DIV 1.0"
    yield "c_cr3_codex_a56", "SELECT 99999999999999999999.0 DIV 0.1"
    yield "c_cr3_codex_a58", "SELECT 1.2 + -2,1.2 + -2L, 1.2 + cast(2 AS TINYINT)"
    yield "c_cr3_codex_a74", "SELECT 'a\\nb','a\\tb','a''b'"
    yield "c_cr3_codex_a75", "SELECT CASE WHEN true THEN 1 END"
    yield "c_cr3_codex_a76", "SELECT CASE WHEN true THEN 1 ELSE NULL END"
    yield "c_cr3_codex_a77", "SELECT CASE WHEN id=0 THEN 1 WHEN true THEN 2 END FROM range(3)"
    yield "c_cr3_star_filtered", lambda s: (lambda d: d.select("id").select(d["*"]))(
        s.createDataFrame([(1, 2)], "id INT,x INT")
    )
    yield "c_cr3_star_replaced", lambda s: (lambda d: d.withColumn("x", F.lit(3)).select(d["*"]))(
        s.createDataFrame([(1, 2)], "id INT,x INT")
    )
    yield "c_cr3_star_renamed", lambda s: (lambda d: d.toDF("x").select(d["*"]))(s.range(3))
    yield "c_cr3_replaced", lambda s: (lambda d: d.withColumn("id", F.lit(3)).select(d["id"]))(s.range(2))
    yield "c_cr3_replaced_hidden", lambda s: (lambda d: d.withColumn("id", F.lit(3)).filter(d["id"] > 0))(
        s.range(2)
    )
    yield "c_cr3_dupe_with", lambda s: s.range(3).withColumns({"A": F.lit(3), "a": F.lit(2)})
    yield "c_cr3_dupwith_2", lambda s: s.range(3).withColumns({"ID": F.lit(3), "id": F.lit(2)})
    yield "c_cr3_df_double", lambda s: s.range(3).select(F.lit(1e23), F.lit(5e-324), F.lit(0.3))
    yield "c_cr3_df_meta", lambda s: s.range(3).select(F.col("id").alias("n", metadata={"x": "test"}))
    yield "c_cr3_df_sample", lambda s: s.range(3).sample(1.0, seed=12)
    yield "c_cr3_local_after_offset", lambda s: s.createDataFrame([(0,), (1,)], "a INT").offset(0).selectExpr(
        "1 DIV a x", "a"
    ).select("a")
    yield "c_cr3_df_limit_offset", lambda s: s.range(3).offset(2147483647).limit(1)
    yield "c_cr3_df_sort_hidden", lambda s: s.range(2).selectExpr("id+1 as x").selectExpr("x+1 as y").filter("id>0")
    yield "c_cr3_codex_b64", "SELECT (id+9223372036854775807) DIV CAST(IF(id>0,'0','1') AS INT) FROM range(1,2)"
    yield "c_cr3_codex_b65", "SELECT (id+9223372036854775807) DIV CAST('0' AS INT) FROM range(1,2)"
    yield "c_cr3_codex_b66", "SELECT (id+9223372036854775807) DIV CAST('0' AS BIGINT) FROM range(1,2)"
    yield "c_cr3_codex_b67", "SELECT (id+9223372036854775807) DIV TRY_CAST('0' AS BIGINT) FROM range(1,2)"
    yield "c_cr3_codex_b68", "SELECT (id+9223372036854775807) DIV CAST(0.0 AS BIGINT) FROM range(1,2)"
    yield "c_cr3_codex_b71", "SELECT (id+9223372036854775807) % CAST('0' AS BIGINT) FROM range(1,2)"
    yield "c_cr3_codex_b72", "SELECT (id+9223372036854775807) / CAST('0' AS DOUBLE) FROM range(1,2)"
    yield "c_cr3_codex_b73", "SELECT pmod(id+9223372036854775807,CAST('0' AS BIGINT)) FROM range(1,2)"
    yield "c_cr3_codex_b88", configured(
        "codegen.wholeStage",
        "false",
        "SELECT (id+9223372036854775807) DIV CAST(IF(id>0,'0','1') AS INT) FROM range(1,2)",
    )
    yield "c_cr3_codex_b89", configured(
        "codegen.wholeStage", "false", "SELECT (id+9223372036854775807) DIV CAST('0' AS INT) FROM range(1,2)"
    )
    yield "c_cr3_codex_b90", configured(
        "codegen.wholeStage", "false", "SELECT (id+9223372036854775807) DIV CAST('0' AS BIGINT) FROM range(1,2)"
    )
    yield "c_cr3_codex_b91", configured(
        "codegen.wholeStage", "false", "SELECT (id+9223372036854775807) DIV TRY_CAST('0' AS BIGINT) FROM range(1,2)"
    )
    yield "c_cr3_codex_b92", configured(
        "codegen.wholeStage", "false", "SELECT (id+9223372036854775807) DIV CAST(0.0 AS BIGINT) FROM range(1,2)"
    )
    yield "c_cr3_codex_b95", configured(
        "codegen.wholeStage", "false", "SELECT (id+9223372036854775807) % CAST('0' AS BIGINT) FROM range(1,2)"
    )
    yield "c_cr3_codex_b96", configured(
        "codegen.wholeStage", "false", "SELECT (id+9223372036854775807) / CAST('0' AS DOUBLE) FROM range(1,2)"
    )
    yield "c_cr3_codex_b97", configured(
        "codegen.wholeStage", "false", "SELECT pmod(id+9223372036854775807,CAST('0' AS BIGINT)) FROM range(1,2)"
    )
    yield "c_cr3_codex_b105", configured(
        "codegen.wholeStage",
        "false",
        "SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand(3) r FROM range(2))",
    )
    yield "c_cr3_codex_b129", configured(
        "codegen.factoryMode",
        "NO_CODEGEN",
        "SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand(3) r FROM range(2))",
    )
    yield "c_cr3_codex_c07", "SELECT 1e309"
    yield "c_cr3_codex_c09", "SELECT 1.0 / 1e309"
    yield "c_cr3_codex_c21", "SELECT 12345678901234567890123456789012345678. / 1.0"
    yield "c_cr3_codex_c22", "SELECT 12345678901234567890123456789012345678 / 1.0"
    yield "c_cr3_codex_c39", "SELECT CAST(CAST(NULL AS DATE) AS INT)"
    yield "c_cr3_codex_c40", "SELECT TRY_CAST(CAST(NULL AS DATE) AS INT)"
    yield "c_cr3_codex_c41", "SELECT CAST(CAST(NULL AS BOOLEAN) AS TIMESTAMP)"
    yield "c_cr3_codex_c45", "SELECT CASE WHEN NULL THEN 1 ELSE 2 END"
    yield "c_cr3_codex_c54", "SELECT 1.0 + CAST(NULL AS INT)"
    yield "c_cr3_codex_c55", "SELECT CAST(NULL AS BIGINT)+2.3"
    yield "c_cr3_codex_c57", "SELECT NULL/1.0"
    yield "c_cr3_codex_c64", "SELECT cast('\\t1' AS INT)"
    yield "c_cr3_codex_c65", "SELECT cast('\\u0031' AS INT)"
    yield "c_cr3_codex_c70", "SELECT CAST(TIMESTAMP '2020-01-01 01:00:00+01:00' AS BIGINT)"
    yield "c_cr3_codex_c76", "SELECT CASE WHEN id=0 THEN 1.0 WHEN true THEN 1 WHEN id=1 THEN NULL END FROM range(3)"
    yield "c_cr3_codex_c91", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) LIMIT 2)"
    yield "c_cr3_codex_c92", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id)"
    yield "c_cr3_codex_d01", "SELECT 1.0 / coalesce(CAST(NULL AS INT) + 1.0,3.0)"
    yield "c_cr3_codex_d02", "SELECT 1.0 / coalesce(CAST(NULL AS BIGINT) + 1.0,3.0)"
    yield "c_cr3_codex_d03", "SELECT 1.0 / coalesce(CAST(NULL AS INT) + 1.0,3.0) = 0.33333333"
    yield "c_cr3_codex_d04", "SELECT 1.0 / coalesce(CAST(NULL AS INT) + 1.0,3.0) = 0.33333333333333"
    yield "c_cr3_codex_d08", "SELECT 1.0 / coalesce(1.0+CAST(1 AS INT),3.0)"
    yield "c_cr3_codex_d09", "SELECT 1.0 / coalesce(1.0+CAST(2 AS INT),3.0)"
    yield "c_cr3_codex_d11", "SELECT -1.0 / coalesce(1.0+CAST(2 AS INT),3.0)"
    yield "c_cr3_codex_d14", "SELECT id FROM range(2) WHERE 1.0 / coalesce(CAST(NULL AS INT)+1.0,3.0) = 0.33333333"
    yield "c_cr3_codex_d25", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) LIMIT 2) WHERE id = 0"
    yield "c_cr3_codex_d26", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) LIMIT 2) WHERE id = 1"
    yield "c_cr3_codex_d27", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) LIMIT 2) WHERE id > 0"
    yield "c_cr3_codex_d28", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) LIMIT 2) WHERE id >= 0"
    yield "c_cr3_codex_d44", "SELECT 1 DIV 0 FROM (SELECT id FROM range(3) LIMIT 0)"
    yield "c_cr3_codex_d46", "SELECT 1 DIV 0 FROM (SELECT id FROM range(3) OFFSET 3)"
    yield "c_cr3_codex_d70", "SELECT x,r>=0 FROM (SELECT id,1 DIV id x,rand(7) r FROM range(3)) WHERE id>0 AND x IS NOT NULL"
    yield "c_cr3_codex_d75", "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE NOT(n IS NULL) AND 1 DIV id>0"
    yield "c_cr3_codex_d77", "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE NOT(n<=>NULL) AND 1 DIV id>0"
    yield "c_cr3_codex_e01", "SELECT 1.0 / CAST(3 AS INT)"
    yield "c_cr3_codex_e02", "SELECT 1.0 / CAST(3 AS INT) = 0.333333"
    yield "c_cr3_codex_e03", "SELECT id FROM range(2) WHERE 1.0 / CAST(3 AS INT) = 0.333333"
    yield "c_cr3_codex_e06", "SELECT 1.0 / CAST(3 AS INT) FROM range(2)"
    yield "c_cr3_codex_e13", "SELECT 'a\\nb'"
    yield "c_cr3_codex_e14", "SELECT '\\t1'"
    yield "c_cr3_codex_e15", "SELECT CAST('\\t1' AS INT)"
    yield "c_cr3_codex_f08", "SELECT (id+9223372036854775807) = ((1 DIV (id-1))+1) FROM range(1,2)"
    yield "c_cr3_codex_f09", "SELECT (id+9223372036854775807) <=> ((1 DIV (id-1))+1) FROM range(1,2)"
    yield "c_cr3_codex_f10", "SELECT (id+9223372036854775807) < ((1 DIV (id-1))+1) FROM range(1,2)"
    yield "c_cr3_codex_f15", "SELECT (id+9223372036854775807) = (CAST(IF(id=1,'bad','2') AS INT)+1) FROM range(1,2)"
    yield "c_cr3_codex_f16", "SELECT (id+9223372036854775807) <=> (CAST(IF(id=1,'bad','2') AS INT)+1) FROM range(1,2)"
    yield "c_cr3_codex_f17", "SELECT (id+9223372036854775807) < (CAST(IF(id=1,'bad','2') AS INT)+1) FROM range(1,2)"
    yield "c_cr3_codex_f22", "SELECT (id+9223372036854775807) = (2 DIV (1 DIV (id-1))) FROM range(1,2)"
    yield "c_cr3_codex_f23", "SELECT (id+9223372036854775807) <=> (2 DIV (1 DIV (id-1))) FROM range(1,2)"
    yield "c_cr3_codex_f24", "SELECT (id+9223372036854775807) < (2 DIV (1 DIV (id-1))) FROM range(1,2)"
    yield "c_cr3_codex_f29", "SELECT (id+9223372036854775807) = -(1 DIV (id-1)) FROM range(1,2)"
    yield "c_cr3_codex_f30", "SELECT (id+9223372036854775807) <=> -(1 DIV (id-1)) FROM range(1,2)"
    yield "c_cr3_codex_f31", "SELECT (id+9223372036854775807) < -(1 DIV (id-1)) FROM range(1,2)"
    yield "c_cr3_codex_f36", "SELECT (id+9223372036854775807) = CAST((1 DIV (id-1)) AS INT) FROM range(1,2)"
    yield "c_cr3_codex_f37", "SELECT (id+9223372036854775807) <=> CAST((1 DIV (id-1)) AS INT) FROM range(1,2)"
    yield "c_cr3_codex_f38", "SELECT (id+9223372036854775807) < CAST((1 DIV (id-1)) AS INT) FROM range(1,2)"
    yield "c_cr3_codex_f44", "SELECT CAST(IF(id=1,'bad','2') AS INT) <=> ((1 DIV (id-1))+1) FROM range(1,2)"
    yield "c_cr3_codex_f51", "SELECT CAST(IF(id=1,'bad','2') AS INT) <=> ((id+9223372036854775807)-1) FROM range(1,2)"
    yield "c_cr3_codex_f67", "SELECT (id+9223372036854775807)+1e0+((1 DIV (id-1))+1) FROM range(1,2)"
    yield "c_cr3_codex_f68", "SELECT (id+9223372036854775807),((1 DIV (id-1))+1) FROM range(1,2)"
    yield "c_cr3_codex_f69", "SELECT (id+9223372036854775807),(CAST(IF(id=1,'bad','2') AS INT)+1) FROM range(1,2)"

    n = "(SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3)"
    wide = ", ".join(f"id+{i} c{i}" for i in range(1, 101))
    yield "c_cr3_infer_eq_attr", "SELECT a FROM (SELECT id a, 2 - id b FROM range(5) LIMIT 3) WHERE a = b AND 10 DIV a > 0"
    yield "c_cr3_infer_eq_attr2", "SELECT a FROM (SELECT id a, 2 - id b FROM range(5) LIMIT 3) WHERE a = b AND 10 DIV b > 5"
    yield "c_cr3_infer_eq_cast", "SELECT a FROM (SELECT CAST(id AS INT) a, 2 - id b FROM range(5) LIMIT 3) WHERE a = b AND 10 DIV b > 5"
    yield "c_cr3_wide_project_lazy", f"SELECT IF(id=0,0,x) y, r>=0 z, {wide} FROM (SELECT id, 1 DIV id x, rand() r FROM range(2))"
    yield "c_cr3_litbind_isnull", "SELECT a FROM (SELECT id a, 2 - id b FROM range(5) LIMIT 3) WHERE a = 1 AND (10 DIV (b - a - 1)) IS NULL"
    yield "c_cr3_wide_np9", f"SELECT * FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n, {wide} FROM range(5) LIMIT 3) WHERE 10 DIV id > 0 AND n > 1"
    yield "c_cr3_rand_seed_val", "SELECT rand(3) FROM range(3)"
    yield "c_cr3_rand_seed_cmp", "SELECT rand(3) = rand(3), rand(3) < rand(4), rand(3) <=> rand(3) FROM range(3)"
    yield "c_cr3_inf_or", "SELECT a FROM (SELECT id a, 2 - id b FROM range(5) LIMIT 3) WHERE a = b AND (a > 5 OR 10 DIV a > 0)"
    yield "c_cr3_inf_lit_rev", "SELECT a FROM (SELECT id a, 2 - id b FROM range(5) LIMIT 3) WHERE (10 DIV (b - a - 1)) IS NULL AND 1 = a"
    yield "c_cr3_inf_two_filters", "SELECT a FROM (SELECT * FROM (SELECT id a, 2 - id b FROM range(5) LIMIT 3) WHERE a = b) WHERE 10 DIV a > 0"
    yield "c_cr3_lim7", "SELECT x FROM (SELECT 10 DIV (id - 2) x FROM range(5) LIMIT 4 OFFSET 1) LIMIT 1"
    yield "c_cr3_v7", "SELECT 10 DIV a FROM (SELECT a FROM VALUES (0),(1),(2) t(a) LIMIT 2 OFFSET 1)"
    yield "c_cr3_v8", "SELECT 10 DIV a FROM (SELECT a FROM VALUES (0),(1),(2) t(a) OFFSET 1)"
    yield "c_cr3_r47", "SELECT * FROM range(0, 5, 0)"
    yield "c_cr3_r89", "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE (n + 1) IS NOT NULL AND 10 DIV id > 0"
    yield "c_cr3_p1", frame(lambda d: d.select((d.id + 1).alias("id")).filter(d.id > 2))
    yield "c_cr3_p2", frame(lambda d: d.select((d.id + 1).alias("id")).select(d.id))
    yield "c_cr3_p4", frame(lambda d: d.withColumn("id", d.id + 10).filter(d.id > 12))
    yield "c_cr3_p8", frame(
        lambda d: (lambda e: e.filter(d.id > 12))(d.select((d.id + 10).alias("id")).select("id"))
    )
    yield "c_cr3_p9", frame(lambda d: (lambda e: e.select(e.id, d.id))(d.select((d.id + 10).alias("id"))))
    yield "c_cr3_p10", frame(lambda d: (lambda e: e.filter(e.id > 12).select(d.id))(d.withColumn("id", d.id + 10)))
    yield "c_cr3_lim7f", lambda s: s.range(5).selectExpr("10 DIV (id - 2) x").offset(1).limit(4).limit(1)
    yield "c_cr3_v8b", "SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT a FROM VALUES (0),(1),(2) t(a) OFFSET 1)) WHERE x > 5"
    yield "c_cr3_v8c", lambda s: s.createDataFrame([(0,), (1,), (2,)], "a INT").offset(1).select(F.expr("10 DIV a"))
    yield "c_cr3_v8f", "SELECT 10 DIV a FROM (SELECT a FROM VALUES (0),(1),(2) t(a) ORDER BY a LIMIT 5 OFFSET 1)"
    yield "c_cr3_r89b", "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE (n * 2) IS NOT NULL AND 10 DIV id > 0"
    yield "c_cr3_r89g", "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE (n = 1) IS NOT NULL AND 10 DIV id > 0"
    yield "c_cr3_seed_twice", "SELECT rand(7) < 0.5 FROM range(4)"
    yield "c_cr3_seed_filter_out", "SELECT id FROM (SELECT id, rand(7) r FROM range(6)) WHERE r < 0.5"
    yield "c_cr3_seed_df", lambda s: s.range(6).select("id", F.rand(7).alias("r")).filter("r < 0.5").select("id")
    yield "c_cr3_seed_sort", "SELECT id FROM (SELECT id, rand(7) r FROM range(6)) ORDER BY r"
    yield "c_cr3_dec2d_frac", "SELECT CAST(CAST(id AS DECIMAL(30,20)) + 0.1000000000000000055511151231257827 AS DOUBLE) a FROM range(1)"
    yield "c_cr3_dec_div_int", "SELECT CAST(id AS DECIMAL(5,1)) + 7.5 DIV 2 a, (CAST(id AS DECIMAL(5,1)) + 7.5) DIV 2 b FROM range(2)"
    yield "c_cr3_dec_div_big", "SELECT CAST(id AS DECIMAL(25,0)) + 99999999999999999999 DIV 1 a FROM range(1)"
    yield "c_cr3_dec_div_big2", "SELECT (CAST(id AS DECIMAL(25,0)) + 99999999999999999999) DIV 1 a FROM range(1)"
    yield "c_cr3_dec_div_wrap", "SELECT (CAST(id AS DECIMAL(25,0)) + 9223372036854775808) DIV 1 a FROM range(1)"
    yield "c_cr3_dec_div_neg", "SELECT (CAST(id AS DECIMAL(5,1)) - 7.5) DIV 2 a, (CAST(id AS DECIMAL(5,2)) - 0.45) DIV 0.1 b FROM range(2)"
    yield "c_cr3_dec_div_zero", "SELECT CAST(id AS DECIMAL(5,1)) DIV CAST(id-1 AS DECIMAL(5,1)) a FROM range(3)"
    yield "c_cr3_sort_neg_zero", "SELECT x, id FROM (SELECT id, IF(id%2=0, CAST('-0' AS DOUBLE), 0.0) x FROM range(4)) ORDER BY x, id DESC"
    yield "c_cr3_offset_proj_filter", "SELECT * FROM (SELECT id, 10 DIV (id-1) x FROM range(3) OFFSET 2) WHERE id > 0"
    yield "c_cr3_values_offset_div", "SELECT 10 DIV a FROM (SELECT a FROM VALUES (1),(0),(2) t(a) LIMIT 5 OFFSET 2)"
    yield "c_cr3_lazy_limit_filter", "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id <> 2"
    yield "c_cr3_lazy_offset_filter", "SELECT * FROM (SELECT id, 10 DIV (id-1) x FROM range(3) OFFSET 2) WHERE id > 0"
    yield "c_cr3_lazy_offset_sort", "SELECT * FROM (SELECT id, 10 DIV (id-1) x FROM range(3) OFFSET 2) ORDER BY id"
    yield "c_cr3_lazy_offset_proj", "SELECT x + 1 y FROM (SELECT id, 10 DIV (id-1) x FROM range(3) OFFSET 2)"
    yield "c_cr3_lazy_limoff_filter", "SELECT * FROM (SELECT id, 10 DIV (id-1) x FROM range(3) LIMIT 5 OFFSET 2) WHERE id > 0"
    yield "c_cr3_lazy_offset_df", lambda s: s.range(3).select("id", F.expr("10 div (id-1)").alias("x")).offset(
        2
    ).filter("id > 0")
    yield "c_cr3_lazy_offset_df_root", lambda s: s.range(3).select("id", F.expr("10 div (id-1)").alias("x")).offset(
        2
    )
    yield "c_cr3_proj_over_offset_root", "SELECT 10 DIV (id-1) FROM (SELECT id FROM range(3) OFFSET 2)"
    yield "c_cr3_proj_over_offset_filter", "SELECT * FROM (SELECT 10 DIV (id-1) x, id FROM (SELECT id FROM range(3) OFFSET 2)) WHERE id > 0"
    yield "c_cr3_local_offset_proj", "SELECT 10 DIV a FROM (SELECT a FROM VALUES (1),(0),(2) t(a) OFFSET 2)"
    yield "c_cr3_local_df_offset", lambda s: s.createDataFrame([(1,), (0,), (2,)], "a INT").offset(2).selectExpr(
        "10 div a"
    )
    yield "c_cr3_negzero_if", "SELECT IF(id%2=0, CAST('-0' AS DOUBLE), 0.0) x FROM range(2)"
    yield "c_cr3_negzero_df", lambda s: s.range(2).select(
        F.when(F.col("id") == 0, F.lit(-0.0)).otherwise(F.lit(0.0)).alias("x")
    )
    yield "c_cr3_root_limoff_proj", "SELECT 10 DIV id FROM (SELECT id FROM range(3) LIMIT 2 OFFSET 1)"
    yield "c_cr3_root_limoff_proj_df", lambda s: s.range(3).offset(1).limit(2).selectExpr("10 div id")
    yield "c_cr3_root_offset_proj_df", lambda s: s.range(3).offset(2).selectExpr("10 div (id-1)")
    yield "c_cr3_root_offset_proj_withcol", lambda s: s.range(3).offset(2).withColumn("x", F.expr("10 div (id-1)"))
    yield "c_cr3_lazy_limit_filter_df", lambda s: s.range(5).select("id", F.expr("10 div (id-2)").alias("x")).limit(
        3
    ).filter("id <> 2")
    yield "c_cr3_lazy_limit_filter_twocols", "SELECT * FROM (SELECT id, 10 DIV (id-2) x, 10 DIV (id-1) y FROM range(5) LIMIT 3) WHERE y > 0"
    yield "c_cr3_lazy_limit_filter_sorted", "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id <> 2 ORDER BY id DESC"
    yield "c_cr3_lazy_limit_filter_limit", "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id <> 2 LIMIT 5"
    yield "c_cr3_lazy_local_limit_filter", "SELECT * FROM (SELECT a, 10 DIV (a-2) x FROM VALUES (0),(1),(2) t(a) LIMIT 3) WHERE a <> 2"
    yield "c_cr3_lazy_proj_twice", "SELECT * FROM (SELECT id, x, x + 1 z FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 3)) WHERE id <> 2"
    yield "c_cr3_lazy_filter_uses_cast", "SELECT * FROM (SELECT id, CAST(id AS INT) - 2147483647 - 2 x FROM range(3) LIMIT 3) WHERE id > 5"
    yield "c_cr3_lazy_topk_filter", "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) ORDER BY id LIMIT 3) WHERE id <> 2"
    yield "c_cr3_lazy_topk_filter_desc", "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) ORDER BY id DESC LIMIT 3) WHERE id <> 2"
    yield "c_cr3_lazy_limit_sort_root", "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 2) ORDER BY id DESC"
    yield "c_cr3_root_limit_proj", "SELECT 10 DIV (id-1) FROM (SELECT id FROM range(3) LIMIT 2)"
    yield "c_cr3_root_limit_proj_ok", "SELECT 10 DIV (id-2) FROM (SELECT id FROM range(3) LIMIT 2)"
    yield "c_cr3_nonroot_offset_proj_sort", "SELECT * FROM (SELECT 10 DIV (id-1) x FROM (SELECT id FROM range(3) OFFSET 2)) ORDER BY x"
    yield "c_cr3_lazy_filter_partial_ref", "SELECT * FROM (SELECT id, id + 1 y, 10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE y <> 3"
    yield "c_cr3_lazy_limit_filter_nonfallible_ref", "SELECT id FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id <> 2"

    for mode, key, value in [
        ("off", "codegen.wholeStage", "false"),
        ("factory", "codegen.factoryMode", "NO_CODEGEN"),
    ]:
        for name, query in [
            ("lazy", "SELECT IF(id=0,0,x) y, r>=0 z FROM (SELECT id, 1 DIV id x, rand() r FROM range(2))"),
            (
                "volatile",
                "SELECT id, x FROM (SELECT id, 10 DIV id x, rand() r FROM range(3)) WHERE r >= 0 AND id > 0",
            ),
            ("and", f"SELECT id FROM {n} WHERE (n > 0 OR id > 9) AND 10 DIV id > 0"),
            ("constraint", "SELECT a FROM (SELECT id a, 2-id b FROM range(5) LIMIT 3) WHERE a=b AND 10 DIV a > 0"),
        ]:
            yield f"c_cr3_{mode}_{name}", configured(key, value, query)

    for i, v in enumerate(["\x015", "5\x7f"]):
        yield f"c_cr3_trim_{i}", lambda s, v=v: s.range(1).select(F.lit(v).cast("int").alias("x"))
        yield f"c_cr3_try_trim_{i}", lambda s, v=v: s.range(1).select(F.lit(v).try_cast("int").alias("x"))
    yield "c_cr3_trim_long", lambda s: s.range(1).select(F.lit("\x009").cast("long").alias("x"))
    yield "c_cr3_legacy_trim", configured(
        "ansi.enabled",
        "false",
        lambda s: s.range(1).select(*(F.lit("\x015.2").cast(t).alias(t) for t in ("int", "long", "tinyint"))),
    )
    yield "c_cr3_same_star", frame(lambda d: d.select("id", (d.id + 1).alias("y")).select(d["*"]))
    yield "c_cr3_order_hidden", frame(lambda d: d.withColumn("id", d.id + 10).orderBy(d.id.desc()).limit(2))
    yield "c_cr3_multi_alias", lambda s: s.range(2).select(F.col("id").alias("x", "y"))
    yield "c_cr3_literal_zone", configured(
        "session.timeZone", "America/Los_Angeles", "SELECT TIMESTAMP '2024-03-10 02:30:00'"
    )
    yield "c_cr3_max_fields", configured(
        "codegen.maxFields", "2", "SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand() r FROM range(2))"
    )
    yield "c_cr3_sort_hidden", frame(lambda d: d.select((d.id + 1).alias("x")).limit(2).orderBy(d.id))
    yield "c_cr3_negative_zero", "SELECT IF(id%2=0, CAST('-0' AS DOUBLE), 0.0) FROM range(2)"
    yield "c_cr3_seed", "SELECT rand(id) FROM range(3)"
    yield "c_cr3_arity", "SELECT pmod(1)"
    yield "c_cr3_case_type", "SELECT IF(id, 1, 2) FROM range(1)"
    yield "c_cr3_bool_type", "SELECT NOT id FROM range(2)"
    yield "c_cr3_decimal_threshold", "SELECT id > 9223372036854775808.0 FROM range(1)"
    yield "c_cr3_precision", "SELECT CAST(id AS DECIMAL(30,20)) + 0.1000000000000000055511151231257827 FROM range(1)"
    yield "c_cr3_date", "SELECT DATE '2020-01-01'"
    yield "c_cr3_range_arg", "SELECT * FROM range(1+1)"
    yield "c_cr3_range_arity", "SELECT * FROM range(1,2,3,1,1)"
    yield "c_cr3_range_overflow", "SELECT * FROM range(0,9223372036854775807,5000000000000000000,2)"
    yield "c_cr3_sort_key", "SELECT id FROM range(2) ORDER BY missing"
    yield "c_cr3_table_func", "SELECT * FROM explode(array(1))"
    yield "c_cr3_generator", "SELECT explode(id) FROM range(3)"
    yield "c_cr3_lateral", "SELECT * FROM range(2) LATERAL VIEW explode(array(id)) t AS x"
    yield "c_cr3_suffix", "SELECT 1.5D"
    yield "c_cr3_order_fold", "SELECT id FROM range(3) ORDER BY 1 + 1, id DESC"
    yield "c_cr3_add_chain", "SELECT id + 1 + 2 FROM range(2)"
    yield "c_cr3_limit_zero", "SELECT 1 DIV 0 FROM range(5) LIMIT 0"
    yield "c_cr3_cluster", "SELECT id FROM range(1) CLUSTER BY id"
