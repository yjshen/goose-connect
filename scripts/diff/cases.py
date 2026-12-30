"""Roundtable repros. Each case runs in its own Connect session and file directory."""

from pathlib import Path
import os

from pyspark.sql.connect import functions as F

# The runner supplies the session and a temporary folder for each case.
spark = sql = out = new_session = None


def schema(df):
    return [[f.name, f.dataType.simpleString(), f.nullable] for f in df.schema]


# Preserve schemas even for compact observations of large or random outputs.
summaries = []


def values(df):
    data = [tuple(r) for r in df.collect()]
    summaries.append(schema(df))
    return data


def rows(df):
    data = [tuple(r) for r in df.collect()]
    return {"schema": schema(df), "rows": data}


# Only the outer rows of these unordered relational operations are bags.
UNORDERED = {"c_full_join_using", "c_r2_cte_join", "c_r2_using_sql", "c_grouped_first", "c_r2_mixed_paths"}


SQL = {
    "c_nan_nested": "SELECT array(array(CAST('NaN' AS DOUBLE), NULL)) AS a",
    "c_nested_cast": "SELECT array_contains(CAST(array('1') AS ARRAY<INT>), 1)",
    "c_group_by_all_index": "SELECT CAST(array(10,20)[1] AS INT) AS x, count(*) FROM (SELECT 1) t GROUP BY ALL",
    "c_range_frame": "SELECT count(*) OVER (ORDER BY id RANGE BETWEEN 0.5 FOLLOWING AND UNBOUNDED FOLLOWING) FROM range(3) ORDER BY id",
    "c_posexplode_map": "SELECT posexplode(map('z',1,'a',2))",
    "c_int_to_ts": "SELECT CAST(CAST(id AS TIMESTAMP) AS BIGINT) FROM range(1,2)",
    "c_int_float_cmp": "SELECT 16777217 = CAST(16777216 AS FLOAT)",
    "c_div": "SELECT 7 DIV 2, CAST(1.9 AS INT), CAST(-1.9 AS INT)",
    "c_element_at_bigint": "SELECT element_at(array(7), 1L)",
    "c_div_zero": "SELECT 1/0",
    "c_cast_double_int": "SELECT CAST(CAST(2.7 AS DOUBLE) AS INT), CAST(CAST(-2.5 AS DOUBLE) AS INT), -7 div 2",
    "c_multi_generator": "SELECT explode(array(1,2)), explode(array(3,4))",
    "c_map_order": "SELECT explode(map('b',1,'a',2))",
    "c_mod_zero": "SELECT 5 % 0",
    "c_mod_call_zero": "SELECT mod(5, 0)",
    "c_pmod_zero": "SELECT pmod(5, 0)",
    "c_idiv_zero": "SELECT 0 div 0",
    "c_double_zero": "SELECT 0 / 0",
    "c_div_more": "SELECT 9007199254740993L DIV 1, -7.5 DIV 2.1, pmod(-5,3), pmod(-5,-3), cast(null as int) / 0",
    "c_div_float": "SELECT cast(7.9 AS DOUBLE) DIV cast(1.9 AS DOUBLE)",
    "c_having_literal": "SELECT count(*) AS n FROM range(1) HAVING n > 0 AND 't._c2' = concat('t.', '_c2')",
    "c_first_more": "SELECT first(x),first(x,true),last(x),last(x,true),last(x) IGNORE NULLS FROM (SELECT x FROM VALUES (1,NULL),(2,5),(3,2),(4,NULL) t(i,x) ORDER BY i)",
    "c_nested_more": "SELECT cast(map('k','2') as map<string,int>), cast(named_struct('x','3') as struct<y:int>), cast(array('4',null) as array<int>)",
    "c_nested_order": "select id, array(array(cast(id as double), cast('NaN' as double))) from range(8) order by id desc",
    "c_nested_shapes": "select array(named_struct('m',map('k',array(cast('NaN' as double))), 'a',array(cast('-Infinity' as double))),null), map('a',array(cast('Infinity' as double),null)), array_repeat(cast('NaN' as double),2)",
    "c_nested_dynamic": "select cast(arr as array<int>), cast(map('1', '3') as map<int, int>) from values (1,array('2','4')), (2,array(null,'5')), (3,array()), (4,null) t(i,arr) order by i",
    "c_grouped_first": "select k,first(x),last(x),first(x,true),last(x,true) from (select * from values (1,1,null),(2,1,7),(3,1,3),(4,1,null),(5,2,null) t(i,k,x) order by i) group by k",
    "c_frame_typed": "select count(*) over (order by cast(id as decimal(10,1)) range between 0.95 following and unbounded following), count(*) over (order by cast(id as double) range between 0.99 preceding and current row) from range(3) order by id",
    "c_cte_self_crash": "WITH zz_nope AS (SELECT * FROM zz_nope) SELECT * FROM zz_nope",
    "c_cte_outer": "WITH a AS (SELECT 3 AS x), b AS (WITH a AS (SELECT x+1 AS x FROM a) SELECT * FROM a) SELECT * FROM b",
    "c_group_by_all_cast": "SELECT CAST(1.9 AS INT) AS x, count(*) FROM (SELECT 1) t GROUP BY ALL",
    "c_r2_dec_zero": "SELECT 1.0/0.0",
    "c_r2_using_sql": "SELECT k, l.k, r.k FROM (SELECT 1 AS k) l FULL JOIN (SELECT 2 AS k) r USING(k)",
    "c_r2_rsql": "SELECT * FROM range(1000000) LIMIT 5",
    "c_r2_aggcast": "SELECT CAST(collect_list(id) AS ARRAY<STRING>) FROM range(3)",
    "c_r2_aggrep": "SELECT array_repeat(sum(id),2),array_repeat(max(id),2) FROM range(4)",
    "c_r2_win": "SELECT CAST(collect_list(id) OVER (ORDER BY id) AS ARRAY<STRING>), array_repeat(max(id) OVER (ORDER BY id),2) FROM range(3) ORDER BY id",
    "c_r2_having": "SELECT sum(x) AS x FROM VALUES (1),(2) t(x) HAVING x > 2",
    "c_r2_baddec": "SELECT count(*) OVER (ORDER BY CAST(id AS DECIMAL(39,0)) RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM range(3)",
    "c_r2_frange": "SELECT count(*) OVER (ORDER BY CAST(id AS FLOAT) RANGE BETWEEN 16777217 FOLLOWING AND 16777216 FOLLOWING) FROM range(3)",
    "c_r2_ctedup": "WITH a AS (SELECT 1),a AS (SELECT 2) SELECT * FROM a",
    "c_r2_ctemiss": "WITH a AS (SELECT * FROM missing_cte_table) SELECT 1",
    "c_r2_str": "SELECT CAST('1.9' AS INT), TRY_CAST('1.9' AS INT), TRY_CAST('-2.8' AS INT)",
    "c_r2_str_try": "SELECT TRY_CAST('1.9' AS INT)",
    "c_r2_win_supported": "SELECT CAST(first_value(array(id)) OVER (ORDER BY id) AS ARRAY<STRING>),array_repeat(max(id) OVER (ORDER BY id),2) FROM range(3) ORDER BY id",
    "c_r2_nonfinite_guard": "select id, array(cast(id as double),case when id=1 then cast('Infinity' as double) else cast(null as double) end) as a from range(3) order by id",
    "c_r2_div_agg": "SELECT sum(id)/count(*)/2 FROM range(4)",
    "c_r2_having_group": "SELECT sum(x) AS x FROM VALUES(1),(1),(3) t(x) GROUP BY x HAVING x > 1 ORDER BY x",
    "c_r2_frame_ov": "SELECT count(*) OVER (ORDER BY CAST(id AS DECIMAL(38,38)) RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) from range(3)",
    "c_r2_having_agg": "SELECT sum(x) AS x FROM VALUES (1), (2) t(x) HAVING sum(x)/count(*) > 1",
    "c_r2_revsql": "SELECT id+1 AS x FROM range(9,-2000000,-3) WHERE id < 5 LIMIT 3",
    "c_r2_cte_join": "WITH t AS (SELECT * FROM VALUES (1), (2) AS t(k)) SELECT a.k, b.k FROM t a JOIN t b ON a.k=b.k",
    "c_r3_nullrhs": "select (1/0)/cast(null as double), cast(null as double)/0, cast(null as bigint)%0",
    "c_r3_group": "select (id+1)/2,count(*) from range(5) group by (id+1)/2",
    "c_r3_groupmod": "select pmod(id-5,3), count(*) from range(6) group by pmod(id-5,3)",
    "c_r3_hash": "select pmod(hash(id),10),count(*) from range(6) group by pmod(hash(id),10)",
    "c_r3_order": "select id from range(6) order by (id+1)%3,id",
    "c_r3_aggs": "select stddev(id)/2,stddev(id)/avg(id),sum((id+1)/2),max_by(id,id)/2 from range(6)",
    "c_r3_compound": "select id%2 as k,(id%2)+sum(id)/2 from range(6) group by id%2",
    "c_r3_window": "select count(*) over () from range(12) limit 2",
    "c_r3_ts_bounds": "select cast(cast(x as timestamp) as bigint) from values (9223372036855L), (-9223372036855L),(null),(2L) t(x)",
    "c_r3_having": "select sum(t.x) as x from values(1),(1),(3) t(x) group by t.x having x>1",
    "c_r3_short": "select (5 % 0) % cast(null as int), (1 div 0) div cast(null as int), pmod(1 % 0,cast(null as int)), (1.0/0.0)/cast(null as decimal(3,1))",
    "c_r3_rowdiv": "select (10/(id-1))/case when id=1 then null else id+1 end from range(4) order by id",
    "c_r3_divfloat": "select cast(null as double)/id, cast(null as double)%id from range(3)",
    "c_r3_agglimit": "select stddev(id)/avg(id), var_pop(id), median(id),corr(id,id) from range(10) limit 1",
    "c_r3_cteprobe": "with a as (select * from range(10)), b as (select stddev(id) d from a) select d from b",
    "c_r3_aggmod": "select stddev(id)/2,median(id)/2, variance(id)/2, corr(id,id)/2, approx_count_distinct(id)/2 from range(6)",
    "c_r3_aggpct": "select percentile_approx(id,0.5)/2 from range(6)",
    "c_r3_agghaving": "select sum(x) as x from values(1),(1),(3) t(x) group by x having t.x>1",
    "c_r3_pmvar": "select pmod(id-4,id+1),pmod(id-4,-3),pmod(id-4,3) from range(8) order by id",
    "c_r3_divpartial": "select (1/0)/case when id>=0 then cast(null as double) else id end from range(2)",
    "c_r3_null_lit": "select (1/0)/null, (5%0)%null, (1 div 0) div null, pmod(5%0,null)",
    "c_r3_dates": "select cast(cast(x as timestamp) as bigint) from values (9223372036854775807L),(-9223372036854775808L),(-9223372036854L), (9223372036854L), (-1L),(null) t(x)",
    "c_r3_cast_group": "select cast(cast(id as timestamp) as bigint) as t,count(*) from range(3) group by cast(cast(id as timestamp) as bigint) order by t",
    "c_r3_dynamic": "select (id / (id-1)) / case when id=1 then null else id+1 end from range(4) order by id",
    "c_r3_decimal_round": "select 1.0 / 128.0, -1.0/128.0, (1.5+0.5)/3.0, 1.0/0.02, 999.999/0.1",
    "c_r3_nullzero": "select cast(null as double)/0, cast(null as int)%0, pmod(cast(null as double),0), cast(null as decimal(8,2))/0.0",
    "c_r3_pmod_decimal": "select pmod(-1.23, 1.0),pmod(cast(-1.23 as double),1)",
    "c_r3_cte_unused_external": "with a as (select * from missing_cte_source), b as (select * from a) select 42",
    "c_r3_cte_use_twice": "with a as (select random() r) select a.r = b.r from a cross join a b",
    "c_r3_date_values": "select cast(cast(x as timestamp) as bigint) from values (9223372036854775807),(-9223372036854775808),(-9223372036854), (9223372036854), (-1),(null) t(x)",
    "c_r3_foldable": "select (1/0)/cast(null as double) from range(3)",
    "c_r3_float_var": "select 5.0e0 % id, (id+1)/id, 1.0e0/(id+1) from range(1,4) order by id",
    "c_r3_late_rhs": "select (5%0)%case when id>=0 then cast(null as int) else id end from range(2)",
}


def p(name):
    return os.path.join(out, name)


def write_text(name, text):
    path = p(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def c_parquet_nested():
    writer(sql("SELECT array(1) AS a")).mode("overwrite").parquet(p("pq"))
    # Inspect the physical file with Connect's Arrow dependency, outside the schema cache.
    import pyarrow.parquet as pq

    return str(pq.read_table(p("pq")).schema.field("a").type)


def c_json_append():
    sql("SELECT named_struct('a',1) AS s").write.mode("overwrite").json(p("ja"))
    sql("SELECT named_struct('a',2,'b',3) AS s").write.mode("append").json(p("ja"))
    return rows(spark.read.json(p("ja")).selectExpr("to_json(s)"))


def c_cte_scope():
    sql("SELECT 1 AS x").write.saveAsTable("t_cte")
    return rows(sql("WITH a AS (SELECT * FROM t_cte), t_cte AS (SELECT 2 AS x) SELECT * FROM a"))


def c_cte_self():
    sql("SELECT 1 AS x").write.saveAsTable("t_self")
    return rows(sql("WITH t_self AS (SELECT x + 1 AS x FROM t_self) SELECT * FROM t_self"))


def c_json_multipath():
    a = write_text("jm/a.json", '{"a":1}\n')
    b = write_text("jm2/b.json", '{"b":2}\n')
    df = spark.read.json([a, b])
    return [df.columns, rows(df)]


def c_json_schema_late_field():
    write_text("jl/x.json", '{"a":0}\n' * 9000 + '{"a":1,"b":7}\n')
    return rows(spark.read.schema("a INT, b INT").json(p("jl")).where("b IS NOT NULL"))


def c_csv_null():
    write_text("cn/x.csv", "1,null\n")
    return rows(spark.read.option("nullValue", "NA").schema("a INT, b STRING").csv(p("cn")))


def c_csv_quote():
    sql("SELECT 'a\"b' AS s").write.mode("overwrite").csv(p("cq"))
    return rows(spark.read.csv(p("cq")))


def c_join_literal():
    left = spark.createDataFrame([("t._c1",)], "x STRING")
    right = spark.createDataFrame([("t._c1",)], "y STRING")
    return rows(left.join(right, (left.x == right.y) & (left.x == F.lit("t._c1"))))


def c_union_by_name():
    a = spark.range(1).toDF("id")
    b = spark.range(1).selectExpr("id", "id AS extra")
    return [a.unionByName(b).columns, rows(a.unionByName(b))]


def c_full_join_using():
    left = sql("SELECT 1 AS k")
    right = sql("SELECT CAST(3000000000 AS BIGINT) AS k")
    df = left.join(right, "k", "full")
    return typed(df)


def c_drop_qualified():
    sql("SELECT 1 AS x").write.saveAsTable("t_drop")
    sql("SELECT 2 AS x").createOrReplaceTempView("t_drop")
    sql("DROP TABLE default.t_drop")
    return [rows(sql("SELECT * FROM t_drop")), [t.name for t in spark.catalog.listTables() if t.name == "t_drop"]]


def c_global_view():
    sql("SELECT 7 AS x").createOrReplaceGlobalTempView("g_rt1")
    return rows(sql("SELECT * FROM global_temp.g_rt1"))


def c_first_last():
    df = spark.createDataFrame([(None,), (5,)], "x INT").coalesce(1)
    return rows(df.agg(F.first("x"), F.first("x", True), F.last("x"), F.last("x", True)))


def c_local_relation_schema():
    df = spark.createDataFrame([(1,)], "id BIGINT")
    return [df.schema.simpleString(), rows(df.select("id"))]


def c_json_date_infer():
    write_text("jd/x.json", '{"d":"2020-01-01","t":"2020-01-01T10:00:00"}\n')
    return schema(spark.read.json(p("jd")))


def c_session_tz():
    spark.conf.set("spark.sql.session.timeZone", "America/Los_Angeles")
    return rows(sql("SELECT CAST(TIMESTAMP '2020-01-01 00:00:00' AS STRING)"))


def c_todf_prefix():
    return schema(spark.range(3).selectExpr("id", "id AS x").toDF("a"))


def c_view_self_ref():
    spark.range(3).createOrReplaceTempView("v_self")
    spark.table("v_self").where("id > 1").createOrReplaceTempView("v_self")
    return rows(spark.table("v_self"))


def c_non_ansi():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT 1 / 0, 0 / 0, 1 DIV 0, 1 % 0, mod(1,0), pmod(1,0), 16777217 = cast(16777216 AS float)"))


def c_frame_extra():
    df = sql(
        "SELECT count(*) OVER (ORDER BY id RANGE BETWEEN 2.5 PRECEDING AND 0.5 FOLLOWING) FROM range(4) ORDER BY id"
    )
    return [df.columns, rows(df)]


def c_join_right():
    left = sql("SELECT 1 AS k")
    right = sql("SELECT CAST(NULL AS BIGINT) AS k")
    df = left.join(right, "k", "right")
    return [df.schema.simpleString(), df.schema[0].nullable, rows(df)]


def c_union_names():
    return rows(spark.range(1).unionByName(spark.range(1).toDF("x")))


def c_nested_nonfinite():
    df = sql(
        "SELECT array(array(cast('NaN' as double),null), array(cast('-Infinity' as double))) a, named_struct('x',cast('Infinity' as float)) s, map('k',cast('NaN' as double)) m"
    )
    df.write.mode("overwrite").parquet(p("nf"))
    df.write.mode("overwrite").json(p("nfj"))
    import json
    import glob

    with open(glob.glob(p("nfj/part-*"))[0]) as f:
        data = json.load(f)
    return [rows(df), rows(spark.read.parquet(p("nf"))), data]


def c_local_nonfinite():
    df = spark.createDataFrame(
        [([[float("nan"), None], [float("inf")]], (float("-inf"),), {"v": float("nan")})],
        "a ARRAY<ARRAY<DOUBLE>>, s STRUCT<x:FLOAT>, m MAP<STRING,DOUBLE>",
    )
    return rows(df)


def exact_range(data, expected):
    # Each value has a unique expected position. Exhaust the stream and check
    # every occurrence, even when parallel morsels arrive out of order.
    seen = bytearray(len(expected))
    lowest = None
    for v in data:
        if type(v) is not int or v not in expected or seen[expected.index(v)]:
            raise AssertionError(f"unexpected or duplicate range value: {v!r}")
        seen[expected.index(v)] = 1
        if lowest is None or v < lowest:
            lowest = v
    if 0 in seen:
        raise AssertionError(f"missing range value: {expected[seen.index(0)]}")
    return lowest


def c_range_take():
    df = spark.range(1 << 20)
    rev = spark.range(10, -1048576, -3)
    summaries.extend([schema(df), schema(rev)])
    lowest = exact_range((row.id for row in df.toLocalIterator()), range(1 << 20))
    return [[x.id for x in df.take(3)], [x.id for x in rev.take(3)], lowest]


def c_csv_wire():
    import glob

    values = ['a"b', "a,b", "ab\\cd", "a,\\b", 'a\\"b', "null", "NULL", " NA ", "", None]
    spark.createDataFrame([(i, v) for i, v in enumerate(values)], "i INT, v STRING").coalesce(1).write.mode(
        "overwrite"
    ).csv(p("wire"), header=True, nullValue="NA")
    with open(glob.glob(p("wire/part-*"))[0]) as f:
        wire = f.read()
    return [wire, rows(spark.read.csv(p("wire"), header=True, nullValue="NA").orderBy("i"))]


def c_global_sessions():
    other = new_session()
    spark.createDataFrame([(3,)], "x INT").createOrReplaceGlobalTempView("g_arrow")
    sql("CREATE OR REPLACE GLOBAL TEMP VIEW g_sql AS SELECT 8 AS x")
    values = [rows(other.table("global_temp.g_arrow")), rows(other.table("global_temp.g_sql"))]
    values += [
        other.catalog.tableExists("global_temp.g_arrow"),
        other.catalog.dropGlobalTempView("g_arrow"),
        spark.catalog.tableExists("global_temp.g_arrow"),
    ]
    return values


def c_view_capture():
    sql("SELECT 3 AS x").createOrReplaceTempView("v_seed")
    spark.table("v_seed").createOrReplaceTempView("v_snap")
    sql("SELECT 4 AS x").createOrReplaceTempView("v_seed")
    return rows(sql("WITH v_seed AS (SELECT 5 AS x) SELECT * FROM v_snap"))


def c_drop_unqualified():
    sql("SELECT 2 AS x").write.saveAsTable("t_unqual")
    sql("SELECT 3 AS x").createOrReplaceTempView("t_unqual")
    sql("DROP TABLE t_unqual")
    return rows(spark.table("t_unqual"))


def c_json_named_types():
    a = write_text("jt/x.json", '{"x":1,"t":"2020-10-01T10:00:00.000Z"}\n')
    b = write_text("jt/y.json", '{"a":3,"x":1.5}\n')
    df = spark.read.json([a, b])
    return typed(df)


def c_group_by_all_write():
    sql("SELECT CAST(array(10,20)[1] AS INT) AS x, count(*) AS n FROM (SELECT 1) t GROUP BY ALL").write.mode(
        "overwrite"
    ).parquet(p("gbw"))
    return rows(spark.read.parquet(p("gbw")))


def c_fallback_expr():
    return rows(spark.range(1).selectExpr("CAST(array(10,20)[1] AS INT) AS x", "(SELECT 1) AS one"))


def c_fallback_filter():
    return rows(spark.range(1).where("array(10,20)[1] = (SELECT 20)"))


def typed(df):
    return [df.schema.simpleString(), rows(df)]


def c_r2_chain():
    n = 30
    return rows(sql("SELECT 1" + "/1" * n + ", 5" + "%3" * n))


def c_r2_pmod():
    n = 30
    return rows(sql("SELECT " + "pmod(5," * n + "7" + ")" * n))


def c_r2_dec():
    return typed(sql("SELECT 1.0/2.0 AS d, 5.3%2.0 AS m, pmod(-5.3,2.0) AS p, -5.3 DIV 2.0 AS i"))


def c_r2_json_dec():
    return rows(
        spark.read.schema("a DECIMAL(25,19), d DECIMAL(38,2), i DECIMAL(38,0)").json(
            write_text(
                "d.json",
                '{"a":1.2345678901234567890,"d":12345678901234567890.12,"i":12345678901234567890123456789012345678}\n',
            )
        )
    )


def c_r2_json_stream():
    return rows(spark.read.json(write_text("stream.json", '{"v":1}\n' * 20000)).limit(1))


def c_r2_csv_stream():
    return rows(
        spark.read.csv(write_text("stream.csv", "is_nullable\n" + "annulled\n" * 20000), header=True).limit(1)
    )


def c_r2_identity():
    left = sql("SELECT 1 AS k")
    right = sql("SELECT CAST(2 AS BIGINT) AS k")
    return [rows(left.join(right, "k", how).select(left.k, right.k)) for how in ["full", "left", "right"]]


def c_r2_views():
    sql("CREATE TEMP VIEW src AS SELECT 1 x")
    sql("CREATE TEMP VIEW child AS SELECT * FROM src")
    spark.table("child").createOrReplaceTempView("snap")
    sql("CREATE OR REPLACE TEMP VIEW src AS SELECT 5 x")
    return (rows(spark.table("child")), rows(spark.table("snap")))


def c_r2_drop():
    sql("CREATE TEMP VIEW srcd AS SELECT 1 x")
    sql("CREATE TEMP VIEW childd AS SELECT * FROM srcd")
    sql("DROP VIEW srcd")
    return rows(spark.table("childd"))


def c_r2_rec():
    sql("CREATE TEMP VIEW vr AS SELECT 1 x")
    sql("CREATE OR REPLACE TEMP VIEW vr AS SELECT x+1 x FROM vr")
    return rows(spark.table("vr"))


def c_r2_indirect():
    sql("CREATE TEMP VIEW via AS SELECT 1 x")
    sql("CREATE TEMP VIEW vib AS SELECT * FROM via")
    sql("CREATE OR REPLACE TEMP VIEW via AS SELECT * FROM vib")
    return rows(spark.table("via"))


def c_r2_global():
    b = new_session()
    sql("CREATE TEMP VIEW srcg AS SELECT 1 x")
    sql("CREATE OR REPLACE GLOBAL TEMP VIEW vg AS SELECT * FROM srcg")
    b.sql("CREATE TEMP VIEW srcg AS SELECT 5 x")
    return rows(b.table("global_temp.vg"))


def c_r2_ansi():
    b = new_session()
    b.conf.set("spark.sql.ansi.enabled", "true")
    spark.conf.set("spark.sql.ansi.enabled", "false")
    sql("CREATE OR REPLACE GLOBAL TEMP VIEW vs AS SELECT 1/0 x")
    sql("SELECT 1/0 x").createOrReplaceGlobalTempView("vd")
    return [rows(b.table("global_temp." + name)) for name in ("vs", "vd")]


def c_r2_rproj():
    return rows(spark.range(2000000).select("id").limit(5))


def c_r2_rfilter():
    return rows(spark.range(20, -2000000, -2).where("id < 12").selectExpr("id+1 as k").limit(5))


def c_r2_rcollect():
    a = values(spark.range(500000).where("id % 2 = 0").selectExpr("id+1 as k"))
    a.sort()
    return [len(a), a[:3], a[-3:], len(a) == 250000 and all(
        type(x) is int and x == 2 * i + 1 for i, (x,) in enumerate(a)
    )]


def c_r2_roffset():
    return rows(spark.range(2000000).offset(3).limit(4))


def c_r2_json_int():
    return rows(spark.read.schema("a INT").json(write_text("jint.json", '{"a":"12"}\n')))


def c_r2_json_ts():
    return rows(spark.read.schema("t TIMESTAMP").json(write_text("jts.json", '{"t":1}\n')))


def c_r2_json_arr():
    return rows(spark.read.schema("a ARRAY<INT>").json(write_text("jarr.json", '{"a":[1,"2",3]}\n')))


def c_r2_json_st():
    return rows(spark.read.schema("s STRUCT<a:INT>").json(write_text("jst.json", '{"s":"oops"}\n')))


def c_r2_json_nested():
    return typed(spark.read.json(write_text("jn.json", '{"s":{"b":1,"a":2,"n":null},"e":[]}\n')))


def c_r2_glob():
    write_text("jglob/x.json", '{"d":"2010-01-01"}\n')
    return typed(spark.read.json(p("jglob/*.json")))


def c_r2_csv():
    return rows(
        spark.read.option("nullValue", "NA")
        .schema("a INT, b STRING")
        .csv(write_text("rn.csv", '1,"a\\q"\n2,\n3,null\n'))
    )


def writer(df):
    # Wire probes have no result frame. Keep the exact input schema too.
    summaries.append(schema(df))
    return df.write


def wire(name):
    import glob

    parts = [Path(f) for f in glob.glob(p(name + "/**/part-*"), recursive=True) if os.path.isfile(f)]
    if not parts:
        raise FileNotFoundError(f"No part files in {name}")
    return sorted((f.read_text() for f in parts))


def c_r2_csvnull():
    writer(sql("SELECT 1 AS a, CAST(NULL AS STRING) AS b, 2 AS c")).csv(p("cnull"), nullValue="N,A")
    return wire("cnull")


def c_r2_csvts():
    writer(sql("SELECT TIMESTAMP '2020-01-02 03:04:05' AS t")).csv(p("cts"))
    return wire("cts")


def c_r2_csvpart():
    writer(sql("SELECT 1 AS id, 2 AS v")).partitionBy("id").csv(p("cpart"))
    return wire("cpart")


def c_r2_trim():
    writer(spark.createDataFrame([(" \xa0a\xa0 ",), ("\x01b\x02",)], [" x "]).coalesce(1)).csv(p("ctrim"), header=True)
    return wire("ctrim")


def c_r2_group():
    return rows(
        spark.range(3)
        .selectExpr("1 as k", "id as v")
        .groupBy("k")
        .agg(F.collect_list("v").cast("array<string>"), F.array_repeat(F.max("v"), 2))
    )


def c_r2_cmd():
    sql("CREATE TEMP VIEW vbad AS SELECT CAST(1 AS INT4) x")
    return rows(spark.table("vbad"))


def c_r2_values():
    return typed(sql("VALUES (CAST(1 AS FLOAT)),(16777217)"))


def c_r2_div():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT CAST(5.5 AS DOUBLE) DIV 2, -5 DIV CAST(1.9 AS DOUBLE)"))


def c_r2_floats():
    df = sql(
        "SELECT array("
        + ",".join(("cast(" + str(i) + " as double)" for i in range(100)))
        + ") AS a FROM range(50000)"
    )
    df.limit(1).collect()
    data = df.collect()
    summaries.append(schema(df))
    return (len(data), len(data[0].a), data[-1].a[-1])


def c_r2_div_single():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return [spark.conf.get("spark.sql.ansi.enabled"), rows(sql("SELECT CAST(5.5 AS DOUBLE) DIV 2"))]


def c_r2_str_legacy():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT CAST('1.9' AS INT), CAST('-1.9' AS INT), CAST('1.2.3' AS INT), CAST('1.9' AS BIGINT)"))


def c_r2_pmod_ok():
    n = 30
    return rows(sql("SELECT " + "pmod(-1," * n + "50" + ")" * n))


def c_r2_div_both():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT CAST(5.5 AS DOUBLE) DIV CAST(2.0 AS DOUBLE)"))


def c_r2_dec_scale():
    return typed(sql("SELECT 1.00 / 3.0 as d, 5.24 % 2.1 as m, pmod(-5.24,2.1) as p, 2.6 + 1.01 as a"))


def c_r2_div_rows():
    n = 30
    return rows(sql("SELECT id" + "/1" * n + " AS v FROM range(4) ORDER BY id"))


def c_r2_vectors():
    df = sql(
        "SELECT array("
        + ",".join(("cast(id+" + str(i) + " as double)" for i in range(100)))
        + ") AS a FROM range(50000)"
    )
    df.limit(1).collect()
    data = df.collect()
    summaries.append(schema(df))
    return (len(data), len(data[0].a), data[-1].a[-1], sum((row.a[0] for row in data)))


def c_r2_gzip():
    import gzip

    with gzip.open(p("gz.json.gz"), "wt") as f:
        f.write('{"s":"normal"}\n')
    return typed(spark.read.json(p("gz.json.gz")))


def c_r2_malformed():
    return typed(spark.read.json(write_text("malformed.json", '{"a":1}\noops\n')))


def c_r2_primitive():
    return typed(spark.read.json(write_text("prim.json", '{"a":1}\n123\n')))


def c_r2_conflict():
    return typed(spark.read.json(write_text("conflict.json", '{"a":1}\n{"a":"x"}\n')))


def c_r2_csvna():
    return rows(
        spark.read.option("nullValue", "NA").schema("a INT, b STRING").csv(write_text("na.csv", '1,"a\\q"\n2,NA\n'))
    )


def c_r2_csv_default_null():
    return rows(spark.read.schema("a INT, b STRING").csv(write_text("def.csv", "1,null\n2,Null\n")))


def c_r2_csv_double():
    writer(sql("SELECT 'a\"b' AS s")).csv(p("dbl"), escape='"')
    return (wire("dbl"), rows(spark.read.csv(p("dbl"), escape='"')))


def c_r2_csv_quoteheader():
    writer(sql('SELECT 1 AS `a"b`')).csv(p("qhead"), header=True)
    return wire("qhead")


def c_r2_csv_tz():
    spark.conf.set("spark.sql.session.timeZone", "America/Los_Angeles")
    writer(sql("SELECT TIMESTAMP '2020-01-02 03:04:05' AS t")).csv(p("ctz"))
    return wire("ctz")


def c_r2_mixed_paths():
    a = write_text("int.json", '{"x":1,"a":1}\n')
    b = write_text("flt.json", '{"x":1.5,"b":2}\n')
    df = spark.read.json([a, b])
    return (df.schema.simpleString(), rows(df))


def c_r2_decimal_exact():
    return typed(sql("SELECT 12345678901234567890.12 / 1.0 AS v, 1.0 / 6.0 AS n, -1.0/6.0 AS m"))


def c_r2_decimal_wide():
    return typed(sql("SELECT CAST(0.1 AS DECIMAL(38,38)) / 1.0 AS x"))


def c_r2_withcol():
    return rows(spark.range(3).withColumn("arr", F.expr("array_repeat(max(id) OVER (ORDER BY id),2)")).orderBy("id"))


def c_r2_withcast():
    return rows(
        spark.range(3).withColumn("id", F.expr("cast(first_value(array(id)) over (order by id) as array<string>)"))
    )


def c_r2_dec_limit():
    return typed(sql("SELECT 1.0 / CAST(1.234567891234567891 AS DECIMAL(38,18)) AS x"))


def c_r2_csvslash():
    writer(spark.createDataFrame([("a\\q",)], "s STRING")).csv(p("slash"))
    return wire("slash")


def c_r2_dec_extreme():
    return typed(sql("SELECT CAST(0.1 AS DECIMAL(38,38))/CAST(0.11 AS DECIMAL(38,38)) AS x"))


def c_r3_random():
    return len(set(values(sql("select random()/2 from range(4)"))))


# Keep the original name for the first probe. A rejection must not mask the other four.
SQL["c_r3_limits"] = "SELECT var_pop(id) FROM range(10) LIMIT 1"
for func, args in [("median", "id"), ("corr", "id,id"), ("variance", "id"), ("max_by", "id,id")]:
    SQL["c_r3_limit_" + func] = f"SELECT {func}({args}) FROM range(10) LIMIT 1"


def c_r3_stddev():
    return rows(sql("select stddev(id) from range(1000) limit 1"))


def c_r3_cte():
    n = 25
    return rows(
        sql(
            "with c0 as (select 1)"
            + "".join((f", c{i + 1} as (select * from c{i} union all select * from c{i})" for i in range(n)))
            + " select 42"
        )
    )


def c_r3_cte_used():
    n = 7
    return rows(
        sql(
            "with c0 as (select 1)"
            + "".join((f", c{i + 1} as (select * from c{i} union all select * from c{i})" for i in range(n)))
            + f" select count(*) from c{n}"
        )
    )


def c_r3_ts():
    n = 16
    return rows(sql("select " + "cast(cast(" * n + "id" + " as timestamp) as bigint)" * n + " from range(1)"))


def r3view(n, replacement):
    sql(f"create or replace temp view src{n} as select 1 a")
    sql(f"create or replace temp view dep{n} as select * from src{n}")
    sql(f"create or replace temp view src{n} as select {replacement}")
    return typed(sql(f"select * from dep{n}"))


def c_r3_view():
    return r3view(1, "2 a,3 b")


def c_r3_type():
    return r3view(2, "'x' a")


def c_r3_rename():
    return r3view(3, "2 b")


def c_r3_view_narrow():
    return r3view(4, "cast(2 as smallint) a")


def c_r3_view_wide():
    return r3view(5, "2L a")


def c_r3_view_order():
    return r3view(6, "3 b,2 a")


def c_r3_csv():
    return typed(spark.read.csv(write_text("ci.csv", "1,2\n2,null\n"), inferSchema=True))


def c_r3_csv2():
    return typed(spark.read.csv(write_text("ci2.csv", "1,null\n2,3\n"), inferSchema=True))


def c_r3_csvblank():
    return typed(spark.read.csv(write_text("cb.csv", "a,b\n1,\n\n2,x\n"), header=True))


def c_r3_csvexact():
    return [
        typed(spark.read.csv(write_text("ce.csv", f"1,2\n2,{v}\n"), inferSchema=True, nullValue=v))
        for v in ("null", "NULL", "Null")
    ]


def c_r3_csvcase():
    return typed(spark.read.csv(write_text("cc.csv", "1,2\n2,null\n"), inferSchema=True, nullValue="NULL"))


def c_r3_csvslash():
    writer(sql("select 1 a, cast(null as string) b")).csv(p("cs"), nullValue="missing,\\")
    return wire("cs")


def c_r3_jsonint():
    return typed(spark.read.schema("a INT").json(write_text("ji.json", '{"a":1}\n{"a":2.5}\n')))


def c_r3_jsonstr():
    return typed(spark.read.schema("a STRING").json(write_text("js.json", '{"a":1.50}\n')))


def c_r3_jsonfloat():
    return typed(spark.read.schema("a DOUBLE").json(write_text("jf.json", '{"a":"1.5"}\n')))


def c_r3_jsonlong():
    return typed(spark.read.schema("a DOUBLE").json(write_text("jb.json", '{"a":9007199254740993}\n')))


def c_r3_jsonmix():
    return typed(spark.read.schema("a INT").json(write_text("jm.json", '{"a":1}\n{"a":"12"}\n')))


def c_r3_ctas():
    sql("create table r3ctas using parquet as select cast(1.9 as int) a, 1.0/3.0 b")
    return typed(sql("select * from r3ctas"))


def c_r3_legacy():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("select cast(array('1.9','x') as array<int>)"))


def c_r3_csvslashes():
    for i, v in enumerate(["n\\a,", "n,\\a", "n,\\\\", "x\\"]):
        writer(sql("select 1 a, cast(null as string) b")).csv(p("csm" + str(i)), nullValue=v)
    return [wire("csm" + str(i)) for i in range(4)]


def c_r3_csvone():
    return typed(spark.read.csv(write_text("co.csv", "x\n\ny\n")))


def c_r3_csvnulls():
    return typed(spark.read.csv(write_text("co.csv", "x\nnull\ny\n"), nullValue="null"))


def c_r3_csvcustom():
    return typed(spark.read.csv(write_text("ct.csv", "1,foo\n2,nUll\n"), nullValue="nUll"))


def c_r3_csvambig():
    return typed(spark.read.csv(write_text("cc.csv", "1,nUll\n2,null\n"), nullValue="nUll"))


def c_r3_jsonbool():
    return typed(spark.read.schema("a DOUBLE").json(write_text("jc.json", '{"a":true}\n')))


def c_r3_rightrandom():
    return len(set(values(sql("select 1/random() from range(4)"))))


def c_r3_ctas_dec():
    sql("create table r3d using parquet as select 1.0/3.0 a")
    return typed(sql("select * from r3d"))


def c_r3_legacy_more():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(
        sql("select cast(named_struct('x','1.9') as struct<a:int>),cast(map('a','1.9') as map<string,bigint>)")
    )


def c_r3_pmvolatile():
    data = values(sql("select pmod(random()-0.5,1) from range(100)"))
    return all((0 <= v < 1 for (v,) in data))


def c_r3_rhsvolatile():
    data = values(sql("select 1.0/case when random() < 0.5 then 1 else null end from range(100)"))
    return (all((v is None or v == 1 for (v,) in data)), len(set(data)))


def c_r3_divchain():
    return rows(sql("select id" + "/id" * 16 + " from range(1,4) order by id"))


def c_r3_right():
    return rows(sql("select " + "1/(" * 18 + "id" + ")" * 18 + " from range(1,4)"))


def c_r3_legacy_rhs():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(
        sql("select sum(id)/count(*), 1/id, id%id, pmod(id,id), 1 div id from range(3) group by id order by id")
    )


def c_r3_csvblanknull():
    return typed(spark.read.csv(write_text("con.csv", "x\nnull\n\ny\n"), nullValue="null"))


def c_r3_pmchain():
    return rows(sql("select " + "pmod(" * 30 + "id" + ",3)" * 30 + " from range(4) order by id"))


def c_r3_decimalchain():
    return rows(sql("select cast(id as decimal(4,1))" + "/1.0" * 15 + " from range(4) order by id"))


def c_r3_ctealias():
    sql("select 7 x").write.saveAsTable("_cte2")
    return rows(sql("with a as (select 1 x) select a.x,b.x from a join _cte2 b on true"))


def c_r3_legacy_group():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(
        sql("select id,sum(id)/count(*), 1/id, id%id, pmod(id,id), 1 div id from range(3) group by id order by id")
    )


def c_r3_viewcase():
    return r3view(7, "3 A,2 b")


def c_r3_randomgroup():
    return rows(sql("select (id+1)/2, count(*) from range(6) group by (id+1)/2"))


# Step 1 gates and the remaining rt3 / rt4 review examples.
SQL.update(
    {
        "c_statement": "CREATE TABLE strict_ddl (a INT) USING parquet",
        "c_drop_index": "DROP INDEX strict_idx",
        "c_sum_type": "SELECT sum('2')",
        "c_avg_type": "SELECT mean('2')",
        "c_round_type": "SELECT floor('2')",
        "c_arith_type": "SELECT '2' + 1",
        "c_sql_hint": "SELECT /*+ REPARTITION(missing) */ id FROM range(2)",
        "c_hint_literal": "SELECT /* ordinary */ '/*+ not a hint */'",
        "c_rt3_float_range": "SELECT count(*) OVER (ORDER BY CAST(x AS FLOAT) RANGE BETWEEN CURRENT ROW AND 0.2 FOLLOWING) FROM VALUES (0.1),(0.3) t(x)",
        "c_rt4_having": "SELECT count(*) AS x FROM VALUES (1),(1),(2) t(x) GROUP BY t.x+1 HAVING x+1=2",
        "c_rt4_repeat": "SELECT count(DISTINCT get(a,0)) FROM (SELECT array_repeat(random(),1) a FROM range(4))",
        "c_rt4_nested": "SELECT count(DISTINCT get(a,0)) FROM (SELECT CAST(array(random()) AS ARRAY<DOUBLE>) a FROM range(4))",
        "c_rt4_chain": "SELECT " + "CAST(" * 6 + "array(1)" + " AS ARRAY<BIGINT>) AS ARRAY<INT>)" * 3,
        "c_rt4_decimal": "SELECT 1/CAST(2 AS DECIMAL(37,33))",
        "c_rt4_filter": "SELECT count(*) FROM range(4) WHERE (id/1)/(random()+1)>=0",
        "c_rt4_distinct": "SELECT first(DISTINCT x) FROM VALUES (2),(2) t(x)",
        "c_rt4_div_nullif": "SELECT id FROM range(3) WHERE 1/nullif(random(),2.0)>0",
        "c_rt4_div_decimal": "SELECT id FROM range(3) WHERE CAST(1 AS DECIMAL(10,2))/(CAST(random() AS DECIMAL(10,2))+1)>0",
        "c_rt4_div_window": "SELECT id,max(id/(random()+1)) OVER () >= 0 FROM range(2)",
        "c_rt4_map_key": "SELECT try_cast(map('x','1') AS MAP<INT,INT>)",
        "c_rt4_map_value": "SELECT try_cast(map('1','x') AS MAP<INT,INT>)",
    }
)

for name, operand, depth in [("int", "1", 10), ("double", "2.0E0", 10), ("decimal", "CAST(1 AS DECIMAL(5,1))", 8)]:
    SQL["c_rt4_right_" + name] = "SELECT " + (operand + "/(") * depth + "id" + ")" * depth + " FROM range(1,4)"


def c_hint():
    return rows(spark.range(2).hint("broadcast"))


def c_repartition():
    return rows(spark.range(3).repartition(2))


def c_repartition_expr():
    return rows(spark.range(3).repartition(2, "id", F.expr("10 DIV id")))


def c_repartition_missing():
    return rows(spark.range(3).repartition(2, "missing"))


def c_repartition_column():
    df = spark.range(3)
    part = df.repartition(2, df.id)
    return rows(part.select(df.id, part.id))


def c_json_late():
    file = write_text("late.json", '{"a":0}\n' * 30000 + '{"a":1,"b":7}\n')
    return typed(spark.read.json(file).where("a=1"))


def c_json_late_type():
    file = write_text("late.json", '{"a":0}\n' * 30000 + '{"a":1.5}\n')
    return typed(spark.read.json(file).where("a>0"))


def c_csv_quoted_null():
    return rows(spark.read.csv(write_text("quoted.csv", '1,"foo,null,bar"\n2,\n')))


def c_csv_quoted_schema():
    return rows(spark.read.schema("a INT,b STRING").csv(write_text("quoted.csv", '1,"a,null,b"\n2,\n')))


def c_csv_numeric_null():
    return rows(spark.read.schema("a INT").csv(write_text("null.csv", "1\nnull\n2\n")))


def c_rt3_legacy_dot():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT CAST('.5' AS INT)"))


def c_rt4_legacy_map():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT CAST(map(1.5,'2') AS MAP<INT,INT>)"))


def c_rt4_legacy_div():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT id FROM range(3) WHERE 1/(random()+1)>0"))


def c_rt4_legacy_mod():
    spark.conf.set("spark.sql.ansi.enabled", "false")
    return rows(sql("SELECT id FROM range(3) WHERE id%(random()+1)>=0"))


def c_rt4_random_order():
    data = values(
        sql("SELECT id FROM range(3) ORDER BY CAST(1 AS DECIMAL(10,2))/(CAST(random() AS DECIMAL(10,2))+1)")
    )
    return sorted(data)  # A random permutation must contain each id once.


# pd1-pd3. Keep the input shape (LocalRelation vs Range), alias and limit boundaries.
bad = "CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS INT)"
bad_one = "CAST(CASE WHEN id=1 THEN 'bad' ELSE '1' END AS INT)"
SQL.update(
    {
        "c_pd_dead_count": f"SELECT count(*) FROM (SELECT {bad} x FROM range(3))",
        "c_pd_dead_cast": "SELECT a FROM (SELECT a,CAST(s AS INT) c FROM VALUES (1,'x') t(a,s))",
        "c_pd_case": f"SELECT CASE WHEN id=0 THEN 0 ELSE x END FROM (SELECT id,{bad} x FROM range(2))",
        "c_pd_prune_collapse": f"SELECT a FROM (SELECT id,CASE WHEN id=0 THEN 0 ELSE x END a,x+1 b FROM (SELECT id,{bad} x FROM range(2)) LIMIT 2)",
        "c_pd_when": "SELECT CASE WHEN false THEN CAST('boom' AS INT) ELSE 1 END",
        "c_pd_and": "SELECT id FROM range(3) WHERE id<>0 AND 10 DIV id>1",
        "c_pd_or": f"SELECT id FROM (SELECT id,{bad_one} c FROM range(2)) WHERE id=1 OR c>0",
        "c_pd_or_prune": f"SELECT id FROM (SELECT id,{bad_one} c,rand() r FROM range(2)) WHERE id=1 OR c>0",
        "c_pd_coalesce": f"SELECT coalesce(id,c) FROM (SELECT id,{bad_one} c FROM range(2))",
        "c_pd_short_add": "SELECT a+CAST(s AS INT) FROM VALUES (NULL,'x'),(1,'2') t(a,s)",
        "c_pd_nullable_add": f"SELECT CASE WHEN id=0 THEN NULL ELSE 1 END+{bad} FROM range(2)",
        "c_pd_nullable_div": "SELECT CASE WHEN id=0 THEN NULL ELSE 6 END/id FROM range(2)",
        "c_pd_cast_div": "SELECT CAST(CASE WHEN id=0 THEN 'x' ELSE NULL END AS INT)/id FROM range(2)",
        "c_pd_div_priority": "SELECT (id+9223372036854775807) DIV (id-1) FROM range(1,2)",
        "c_pd_agg_filter": "SELECT sum(CAST(s AS INT)) FILTER (WHERE valid) FROM VALUES (true,'1'),(false,'bad') t(valid,s)",
        "c_pd_agg_filter_div": "SELECT sum(1/CAST(s AS DOUBLE)) FILTER (WHERE valid) FROM VALUES (true,'1'),(false,'bad') t(valid,s)",
        "c_pd_first_lazy": "SELECT first(CAST(CASE WHEN id=0 THEN '1' ELSE 'bad' END AS INT)) FROM range(0,2,1,1)",
        "c_pd_first": "SELECT first(id),last(id) FROM range(10)",
        "c_pd_cte_union": "WITH c AS (SELECT x,10 DIV (x-1) r FROM range(3) t(x)) SELECT * FROM c WHERE x<>1 UNION ALL SELECT * FROM c WHERE x<>1",
        "c_pd_cte_self": "WITH c AS (SELECT id,10 DIV (id-1) r FROM range(3)) SELECT a.r,b.r FROM c a JOIN c b ON a.id=b.id WHERE a.id<>1",
        "c_pd_cte_filters": f"WITH c AS (SELECT id,{bad} x FROM range(3)) SELECT x FROM c WHERE id=1 UNION ALL SELECT x FROM c WHERE id=2",
        "c_pd_cte_prune": "WITH c AS (SELECT id,CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS BIGINT) x FROM range(2)) SELECT id FROM c UNION ALL SELECT x FROM c WHERE id>0",
        "c_pd_cte_random": f"WITH c AS (SELECT id,rand() r,{bad} x FROM range(2)) SELECT a.r=b.r FROM c a JOIN c b ON a.id=b.id",
        "c_pd_subquery": "SELECT * FROM (SELECT (SELECT CAST('bad' AS INT)) x) q LIMIT 0",
        "c_pd_subquery_eager": "SELECT id FROM range(3) WHERE id<(SELECT max(10 DIV (id-1)) FROM range(3)) AND id<0",
        "c_pd_fold": "SELECT CAST('x' AS INT) FROM range(2) WHERE id<0",
        "c_pd_fold_and": "SELECT id FROM range(2) WHERE id<0 AND CAST('x' AS INT)>0",
        "c_pd_false": f"SELECT id FROM range(2) WHERE {bad}>0 AND 1=0",
        "c_pd_null": f"SELECT {bad}+CAST(NULL AS INT) FROM range(2)",
        "c_pd_null_div": "SELECT 10 DIV id + CAST(NULL AS BIGINT) FROM range(2)",
        "c_pd_propagate": "SELECT id FROM range(1,3) WHERE id=0 AND 10 DIV id>0",
        "c_pd_isnull": "SELECT id FROM (SELECT id,CASE WHEN id=0 THEN NULL ELSE id END n FROM range(3) LIMIT 2) q WHERE 10 DIV id>n",
        "c_pd_isnull_order": "SELECT id FROM (SELECT id,CASE WHEN id>0 THEN id END n FROM range(3) LIMIT 3) WHERE (CASE WHEN n IS NULL THEN CAST('bad' AS INT) ELSE 1 END)>0 AND n IS NOT NULL",
        "c_pd_isnull_volatile": "SELECT y FROM (SELECT IF(id=0,NULL,id) x,id y,random() r FROM range(3)) WHERE (10 DIV y)+x>0",
        "c_pd_limit": "SELECT 10 DIV (id-5) FROM range(100) LIMIT 3",
        "c_pd_limit_parts": "SELECT 10/(id-5) FROM range(10) LIMIT 3",
        "c_pd_limit_extra": "SELECT 10 DIV (id-3) FROM range(10) LIMIT 3",
        "c_pd_limit_zero": "SELECT CAST('bad' AS INT) FROM range(2) LIMIT 0",
        "c_pd_limit_div_zero": "SELECT 10 DIV (id-1) FROM range(2) LIMIT 0",
        "c_pd_limit_cast": f"SELECT 1/{bad_one} FROM range(0,2,1,1) LIMIT 1",
        "c_pd_limit_filter": "SELECT id FROM range(0,3,1,1) WHERE id=0 OR 10 DIV (id-1)>0 LIMIT 1",
        "c_pd_limit_local": "SELECT CAST(s AS INT) FROM VALUES ('1'),('bad') t(s) LIMIT 1",
        "c_pd_local_filter": "SELECT count(*) FROM (SELECT k,CAST(s AS INT) c FROM VALUES (0,'bad'),(1,'1') t(k,s)) WHERE k>0",
        "c_pd_offset": f"SELECT {bad} FROM range(3) LIMIT 1 OFFSET 1",
        "c_pd_topk": f"SELECT x FROM (SELECT id,{bad} x FROM range(2)) ORDER BY id DESC LIMIT 1",
        "c_pd_join_using": "SELECT r.* FROM (SELECT 1 k) l FULL JOIN (SELECT 2 k) r USING(k)",
        "c_pd_join_key": "SELECT * FROM (SELECT k,CAST(s AS INT) v FROM VALUES (NULL,'x'),(1,'1') t(k,s)) a JOIN (SELECT 1 k) b USING(k)",
        "c_pd_join_side": "SELECT * FROM range(2) a JOIN VALUES (0,'1'),(5,'bad') b(k,s) ON a.id=b.k WHERE CAST(b.s AS INT)>0",
        "c_pd_join_transitive": "SELECT a.r FROM (SELECT id,10 DIV (id-1) r FROM range(3)) a JOIN range(3) b ON a.id=b.id WHERE b.id<>1",
        "c_pd_semi": "SELECT a.r FROM (SELECT id,10 DIV (id-1) r FROM range(3)) a WHERE a.id IN (SELECT id FROM range(3) WHERE id<>1)",
        "c_pd_join_guard": "SELECT a.id FROM VALUES (0,'1'),(1,'bad') a(id,s) JOIN range(2) b ON a.id=b.id AND CASE WHEN b.id=0 THEN 1/CAST(a.s AS INT)>0 ELSE TRUE END",
        "c_pd_join_or": "SELECT a.id FROM range(2) a JOIN VALUES (0,'1'),(5,'bad') b(id,s) ON a.id=b.id AND ((a.id=0 AND CAST(b.s AS INT)>0) OR (a.id=1 AND b.s='ok'))",
        "c_pd_join_div": "SELECT a.x,b.r FROM VALUES (3,1) a(x,y) LEFT JOIN VALUES (1),(2) b(r) ON a.x/(a.y+b.r)>1",
        "c_pd_decimal": "SELECT CAST(9007199254740993 AS DECIMAL(20,0))/CAST(1 AS DECIMAL(2,0))",
        "c_pd_compare": "SELECT CAST(9007199254740993 AS BIGINT)=CAST(9007199254740992 AS DOUBLE)",
        "c_pd_sum": "SELECT sum(CASE id WHEN 0 THEN 9223372036854775807 WHEN 1 THEN 1 ELSE -1 END) FROM range(0,3,1,1)",
        "c_pd_sum_overflow": "SELECT sum(CASE id WHEN 0 THEN 9223372036854775807 ELSE 1 END) FROM range(0,2,1,1)",
        "c_pd_zero": "SELECT CAST('-0.0' AS DOUBLE),array(CAST('-0.0' AS DOUBLE)),get(array(CAST('-0.0' AS DOUBLE)),0)",
        "c_pd_nested_empty": "SELECT CAST(array(array('1','2'),array(),NULL,array(NULL),array('3')) AS ARRAY<ARRAY<INT>>)",
        "c_pd_element_rand": "SELECT size(transform(array(1,1), x -> rand())) FROM range(2)",
        "c_pd_union_limit": "SELECT id FROM range(2) UNION ALL SELECT id FROM range(3,1,-1) LIMIT 3",
        "c_pd_join_on": "SELECT * FROM range(2) a JOIN VALUES (0,'1'),(5,'bad') b(k,s) ON a.id=b.k AND CAST(b.s AS INT)>0",
        "c_pd_prune_cast": f"SELECT id FROM (SELECT id,{bad} c FROM range(2))",
        "c_pd_project_lit": "SELECT 1 FROM range(5)",
        "c_pd_if": f"SELECT IF({bad}>0,1,1) FROM range(2)",
        "c_pd_local_first": "SELECT first(CAST(s AS INT)) FROM VALUES ('1'),('bad') t(s)",
        "c_interval": "SELECT INTERVAL '1' DAY",
        "c_limit_all": "SELECT id FROM range(2) LIMIT ALL",
        "c_suffix": "SELECT 10Y",
        "c_ignore_nulls": "SELECT first(id IGNORE NULLS) FROM range(2)",
    }
)



def c_pd_duplicate():
    return typed(sql("SELECT id,id FROM range(3) ORDER BY 1 DESC"))


def c_pd_topk_project():
    return rows(spark.range(2).orderBy(F.desc("id")).selectExpr(bad).limit(1))


def c_pd_local_project():
    df = spark.createDataFrame([(0, "x"), (1, "1")], "id INT, s STRING")
    return rows(df.selectExpr("id", "CAST(s AS INT) AS c").where("id>0"))


def c_json_nested_late():
    file = write_text("nested.json", "".join('{"s":{"k%d":1}}\n' % i for i in range(1, 1026)))
    return schema(spark.read.json(file))


def c_json_nested_nullable():
    from pyspark.sql.types import ArrayType, IntegerType, StructField, StructType

    schema = StructType([StructField("a", ArrayType(IntegerType(), False), False)])
    return spark.read.schema(schema).json(write_text("nested.json", '{"a":[1]}\n')).schema.jsonValue()


def c_json_append_fields():
    sql("SELECT named_struct('a',1) AS s").write.json(p("ja"))
    sql("SELECT named_struct('a',2,'b',3) AS s").write.mode("append").json(p("ja"))
    return typed(spark.read.json(p("ja")))


def c_pd_union_keys():
    a = spark.range(12).orderBy("id").selectExpr("id AS v")
    b = spark.range(3).selectExpr("CAST(id AS STRING) AS v").orderBy("v")
    return rows(a.union(b).limit(4))


def c_pd_union_precision():
    a = spark.range(9007199254740992, 9007199254740994).orderBy(F.desc("id")).selectExpr("id%2 AS v")
    return rows(a.union(sql("SELECT 2.0E0 AS v")).limit(1))


def c_pd_plan_sort():
    df = spark.range(3).withColumn("v", -F.col("id"))
    return rows(df.select(df.v).sort(df.id))


def c_pd_hidden_sort():
    return rows(spark.range(3).orderBy(F.desc("id")).selectExpr("id+1 AS v"))


def c_pd_self_join():
    a = spark.range(3)
    b = a.where("id>0")
    return rows(a.join(b, a.id == b.id).select(a.id, b.id))


def c_pd_view_path():
    sql("SELECT 1 x").write.saveAsTable("pd_src")
    sql("CREATE TEMP VIEW pd_dep AS SELECT * FROM pd_src")
    sql("CREATE TEMP VIEW pd_src AS SELECT 2 x")
    return rows(spark.table("pd_dep"))


def c_pd_view_random():
    sql("CREATE TEMP VIEW pd_random AS SELECT rand() r")
    return rows(sql("SELECT a.r=b.r FROM pd_random a CROSS JOIN pd_random b"))


def c_pd_session():
    sql("CREATE TEMP VIEW v AS SELECT 1 x")
    return rows(sql("SELECT * FROM session.v"))


def c_pd_system_session():
    sql("CREATE TEMP VIEW v AS SELECT 1 x")
    return rows(sql("SELECT * FROM system.session.v"))


def c_pd_rand_ordinal():
    data = values(sql("SELECT rand() FROM range(10) ORDER BY 1"))
    return len(set(data)), data == sorted(data)


def random_column(df, index):
    data = values(df)
    draws = [row[index] for row in data]
    return [row[:index] + row[index+1:] for row in data], len(set(draws)), all(
        isinstance(x, float) and 0 <= x < 1 for x in draws)


def c_pd_rand_limit():
    return random_column(spark.range(10).select(F.rand().alias("r"), F.expr("10/(id-5)")).limit(3), 0)


def c_pd_rand_topk():
    return random_column(spark.range(2).orderBy(F.desc("id")).selectExpr("rand()", bad).limit(1), 0)


def c_pd_rand_filter():
    return random_column(sql(f"SELECT * FROM (SELECT id,rand() r,{bad} x FROM range(2)) q WHERE id>0"), 1)


def c_cr3_sort28():
    return random_column(sql("SELECT * FROM (SELECT *, rand() r FROM range(3) ORDER BY 10 DIV id) ORDER BY id"), 1)


def c_cr3_r63():
    return random_column(sql("SELECT * FROM (SELECT id, rand() r FROM range(3)) ORDER BY id DESC"), 1)


def c_pd_rand_cast():
    return len(
        values(
            sql(
                "SELECT x FROM (SELECT id,random()+CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS DOUBLE) x FROM range(3)) WHERE id>0"
            )
        )
    )


def c_pd_local_zero():
    return rows(spark.createDataFrame([([-0.0],)], "a ARRAY<DOUBLE>"))


def c_pd_empty():
    return rows(spark.createDataFrame([], "a INT").selectExpr("CAST('x' AS INT)"))


def c_pd_prune():
    return rows(spark.range(3).withColumn("r", F.lit(10) / (F.col("id") - 1)).select("id"))


def c_pd_drop_column():
    df = spark.range(3).selectExpr("id", "CASE WHEN id=0 THEN 'x' ELSE '1' END AS s")
    return rows(df.withColumn("c", F.col("s").cast("int")).groupBy().count())


def c_pd_dead_limit():
    return rows(spark.range(2).selectExpr("id", "CAST('x' AS INT) AS c").limit(5).select("id"))


def c_pd_when_alias():
    df = spark.range(2).withColumn("c", F.expr(bad_one))
    return rows(df.select(F.when(F.col("id") != 1, F.col("c"))))


def c_pd_union():
    return values(spark.range(3).union(spark.range(3))) == [(0,), (1,), (2,)] * 2


def c_pd_dedup():
    return rows(spark.range(10).selectExpr("id%2 AS k", "id").dropDuplicates(["k"]))


def json_cases():
    def declared(data, schema):
        return rows(spark.read.schema(schema).json(write_text("declared.json", data + "\n")))

    for name, data, schema in [
        ("int_double", '{"a":1}', "a DOUBLE"),
        ("int_float", '{"a":1}', "a FLOAT"),
        ("int_decimal", '{"a":1}', "a DECIMAL(10,2)"),
        ("int_string", '{"a":1}', "a STRING"),
        ("float", '{"a":1.5}', "a FLOAT"),
        ("date", '{"a":"2020-01-01"}', "a DATE"),
        ("time", '{"t":"2020-01-01 10:00:00"}', "t STRING"),
        ("bool", '{"a":true}', "a STRING"),
        ("date_string", '{"d":"2020-01-02"}', "d STRING"),
        ("date_time", '{"d":"2020-01-02"}', "d TIMESTAMP"),
        ("missing", '{"a":1}', "b INT"),
        ("array", '{"a":[1,2]}', "a ARRAY<BIGINT>"),
        ("map", '{"a":{"k":1}}', "a MAP<STRING,INT>"),
    ]:
        yield "c_rt4_json_" + name, lambda d=data, s=schema: declared(d, s)


# Read-path contracts not covered by the original placement examples.
SQL.update({
    "c_np_empty_range": "SELECT CAST('bad' AS INT) FROM range(0)",
    "c_np_alias_guard": f"SELECT x + y FROM (SELECT CASE WHEN id=0 THEN NULL ELSE 2 END x,{bad} y FROM range(2))",
    "c_np_nullable_zero": "SELECT (CASE WHEN id=0 THEN NULL ELSE id END) DIV id FROM range(2)",
    "c_np_offset": "SELECT 10 DIV (id-2) FROM range(4) LIMIT 1 OFFSET 1",
    "c_np_transitive": "SELECT id FROM range(3) WHERE id=1 AND id=CAST(CASE WHEN id=0 THEN 'x' ELSE '1' END AS BIGINT)",
    "c_np_overflow": "SELECT id+9223372036854775807 FROM range(1,2)",
    "c_np_null_logic": "SELECT NULL AND false, NULL OR true, NULL <=> NULL, NOT NULL",
    "c_np_legacy_guard": "SELECT TRY_CAST('x' AS INT), TRY_CAST('2' AS INT)",
})


def c_np_seed():
    data = values(sql("SELECT id,rand(23),rand(23) FROM range(8)"))
    return [(r[0], r[1] == r[2]) for r in data], len({r[1] for r in data})


def c_np_local_order():
    return rows(spark.createDataFrame([(3,), (1,), (2,)], "v INT").limit(2))




def c_np_conf():
    spark.conf.set("spark.sql.caseSensitive", "true")
    return rows(spark.range(2))


def c_np_iterations():
    spark.conf.set("spark.sql.optimizer.maxIterations", "1")
    return rows(spark.range(2).select("id"))


def c_np_local_array():
    return rows(spark.createDataFrame([([0.0, 1.5],), ([],), (None,)], "a ARRAY<DOUBLE>"))


SQL.update({
    "c_np_nested_cast": "SELECT CAST(NULL AS ARRAY<INT>)",
    "c_np_and_fold": "SELECT id FROM range(0) WHERE id>0 AND CAST('bad' AS INT)>0",
    "c_np_cast_bounds": "SELECT CAST('2147483647' AS INT), TRY_CAST('2147483648' AS INT), CAST('-2147483648' AS INT)",
    "c_np_add_boundary": "SELECT 9223372036854775806L + id FROM range(1,2)",
    "c_np_branch_guard": "SELECT CASE WHEN id=0 THEN 0 WHEN id=1 THEN 1 ELSE 1 DIV (id-1) END FROM range(3)",
    "c_np_null_rhs": "SELECT (10 DIV id) DIV (CASE WHEN id=0 THEN NULL ELSE id END) FROM range(2)",
})


def c_cr6_fable_x_158():
    return [type(x) is float and 0 <= x < 1 for (x,) in values(sql("SELECT rand()"))]


def c_cr6_fable_x_163():
    return [type(x) is float and 0 <= x < 1 for (x,) in values(sql("SELECT random()"))]


def c_cr6_random_sort():
    rows = values(sql("SELECT id FROM range(5) ORDER BY id%2,rand(),id"))
    # The random suffix permits permutations within a parity group only.
    if [i % 2 for (i,) in rows] != [0, 0, 0, 1, 1]:
        raise AssertionError(f"invalid parity order: {rows}")
    return sorted(rows)
