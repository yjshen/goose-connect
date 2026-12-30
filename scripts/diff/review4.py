"""Review repros indexed by probe file and line, plus paired controls."""

import re

M = 9223372036854775807
A = f"(id+{M})"
V = "VALUES (0),(1),(2) t(a)"


def ldf(s):
    return s.createDataFrame([(0,), (1,), (2,)], ["a"])


def cases():
    from review3 import configured
    from pyspark.sql.connect import functions as F

    yield "c_cr4_frames_001", lambda s: s.range(0, 5, 0)
    yield "c_cr4_frames_004", lambda s: (lambda d: d.select("ID").select(d["*"]))(s.range(2))
    yield "c_cr4_frames_010", lambda s: (lambda d: d.alias("y").select(d["x.id"]))(s.range(2).alias("x"))
    yield "c_cr4_frames_011", lambda s: (lambda d: d.alias("y").select(d["y.id"]))(s.range(2).alias("x"))
    yield (
        "c_cr4_frames_014",
        lambda s: s.createDataFrame([(0,), (1,)], "a INT").offset(1).selectExpr("1 DIV a x", "a").select("a"),
    )
    yield "c_cr4_frames_016", lambda s: s.createDataFrame([(0,), (1,)], "a INT").offset(2).selectExpr("1 DIV 0")
    yield "c_cr4_frames_017", lambda s: s.createDataFrame([(0,), (1,)], "a INT").offset(2).selectExpr("1 DIV a")
    yield (
        "c_cr4_frames_021",
        lambda s: s.range(1).select(
            *[F.lit(i) for i in (1e23, 5e-324, 1e20, 1.2345678901234568e17, 1.2345678901234568e18, 1234567890123456.8)]
        ),
    )
    yield "c_cr4_pred_004", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (id>0 AND NOT(id>0))"
    yield "c_cr4_pred_011", "SELECT id FROM range(3) WHERE 1 DIV id > 0 OR ((id>0) OR NOT(id>0))"
    yield "c_cr4_pred_013", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND ((id>0) AND id<=0)"
    yield "c_cr4_pred_016", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND ((id>0)=false AND (id>0))"
    yield "c_cr4_pred_019", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (pmod(1,2)=0)"
    yield "c_cr4_pred_022", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND ((2.0 / 1.0)=3.0)"
    yield "c_cr4_pred_025", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND ((1.0/2.0)=1.0)"
    yield "c_cr4_pred_028", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND ((1.0 DIV 2.0)=1)"
    yield "c_cr4_pred_031", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (cast(1.2 AS DECIMAL(4,0))=2)"
    yield "c_cr4_pred_034", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (cast(1 AS STRING)='2')"
    yield "c_cr4_pred_037", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (try_cast('xyz' AS INT)>0)"
    yield "c_cr4_pred_040", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (try_cast('xyz' AS INT) IS NOT NULL)"
    yield "c_cr4_pred_049", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (cast(1 AS FLOAT)+cast(1 AS FLOAT)=3)"
    yield "c_cr4_pred_065", "SELECT id FROM range(3) WHERE 1 DIV id > 0 OR (id+1=1+id)"
    yield "c_cr4_pred_067", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (id+1<>1+id)"
    yield (
        "c_cr4_pred_073",
        "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (IF(id=1,id>0,id=0) AND NOT(IF(id=1,id>0,id=0)))",
    )
    yield "c_cr4_pred_094", "SELECT id FROM (SELECT id,id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (n>0 AND n<=0)"
    yield (
        "c_cr4_pred_133",
        "SELECT id FROM (SELECT id,id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (n>0 AND NOT(n>0))",
    )
    yield (
        "c_cr4_pred_167",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (n>0 OR n<=0) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_pred_169",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (n>0 AND n<=0)",
    )
    yield (
        "c_cr4_pred_176",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE ((n IS NULL) = false) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_pred_179",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (true = (n IS NOT NULL)) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_pred_182",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (IF(n IS NULL,false,true)) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_pred_208",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (n>0 AND NOT(n>0))",
    )
    yield (
        "c_cr4_pred_215",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE ((n IS NOT NULL) <=> true) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_pred_221",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (NOT(n>0) OR n>0) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_pred_224",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (NOT(n>0 AND n<=0)) AND 1 DIV id>0",
    )
    yield (
        "c_cr4_prefix_033",
        "SELECT id, x FROM (SELECT id,10 DIV (id-0) x FROM range(5) OFFSET 1) ORDER BY id DESC LIMIT 1",
    )
    yield "c_cr4_prefix_055", "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1"
    yield (
        "c_cr4_prefix_057",
        "SELECT id, x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 3 OFFSET 1) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr4_prefix_124",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id DESC) WHERE id<>2 AND id<>0 AND x>0",
    )
    yield (
        "c_cr4_prefix_125",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id DESC) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_126",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id DESC) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_136",
        "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id DESC) WHERE id<>2 AND id<>0 AND x>0",
    )
    yield (
        "c_cr4_prefix_137",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id DESC) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_138",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id DESC) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_149",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_150",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_161",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_162",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_172",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id, id+1) WHERE id<>2 AND id<>0 AND x>0",
    )
    yield (
        "c_cr4_prefix_173",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id, id+1) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_174",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id, id+1) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_184",
        "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id, id+1) WHERE id<>2 AND id<>0 AND x>0",
    )
    yield (
        "c_cr4_prefix_185",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id, id+1) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_186",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id, id+1) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_193",
        "SELECT IF(id=2 OR id=0,0,x) FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id NULLS LAST) ",
    )
    yield (
        "c_cr4_prefix_197",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id NULLS LAST) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_198",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(5) ORDER BY id NULLS LAST) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_205",
        "SELECT IF(id=2 OR id=0,0,x) FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id NULLS LAST) ",
    )
    yield (
        "c_cr4_prefix_209",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id NULLS LAST) WHERE id=0 OR id=2 OR x>0",
    )
    yield (
        "c_cr4_prefix_210",
        "SELECT id FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id NULLS LAST) WHERE IF(id=2 OR id=0,true,x>0)",
    )
    yield (
        "c_cr4_prefix_225",
        "SELECT id, x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 5 OFFSET 1) ORDER BY id DESC LIMIT 1",
    )
    yield "c_cr4_prefix_252", "SELECT 1 DIV 0 FROM (SELECT a FROM VALUES (0),(1),(2) t(a) LIMIT 1 OFFSET 3)"
    yield (
        "c_cr4_prefix_254",
        "SELECT a FROM (SELECT a, 1 DIV a x FROM (SELECT a FROM VALUES (0),(1),(2) t(a) LIMIT 1 OFFSET 0))",
    )
    yield (
        "c_cr4_prefix_262",
        "SELECT a FROM (SELECT a, 1 DIV a x FROM (SELECT a FROM VALUES (0),(1),(2) t(a) OFFSET 1))",
    )
    yield (
        "c_cr4_prefix_266",
        "SELECT a FROM (SELECT a, 1 DIV a x FROM (SELECT a FROM VALUES (0),(1),(2) t(a) LIMIT 2 OFFSET 1))",
    )
    yield "c_cr4_prefix_288", "SELECT 1 DIV 0 FROM (SELECT a FROM (SELECT id a FROM range(3)) LIMIT 1 OFFSET 3)"
    yield "c_cr4_num_007", "SELECT TRY_CAST(127.9 AS FLOAT) AS x"
    yield "c_cr4_num_008", "SELECT TRY_CAST(IF(id=0,127.9,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_009", "SELECT TRY_CAST(127.9 AS DOUBLE) AS x"
    yield "c_cr4_num_010", "SELECT TRY_CAST(IF(id=0,127.9,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_017", "SELECT TRY_CAST(-128.9 AS FLOAT) AS x"
    yield "c_cr4_num_018", "SELECT TRY_CAST(IF(id=0,-128.9,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_019", "SELECT TRY_CAST(-128.9 AS DOUBLE) AS x"
    yield "c_cr4_num_020", "SELECT TRY_CAST(IF(id=0,-128.9,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_027", "SELECT TRY_CAST(2147483647.5 AS FLOAT) AS x"
    yield "c_cr4_num_028", "SELECT TRY_CAST(IF(id=0,2147483647.5,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_029", "SELECT TRY_CAST(2147483647.5 AS DOUBLE) AS x"
    yield "c_cr4_num_030", "SELECT TRY_CAST(IF(id=0,2147483647.5,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_037", "SELECT TRY_CAST(-2147483648.5 AS FLOAT) AS x"
    yield "c_cr4_num_038", "SELECT TRY_CAST(IF(id=0,-2147483648.5,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_039", "SELECT TRY_CAST(-2147483648.5 AS DOUBLE) AS x"
    yield "c_cr4_num_040", "SELECT TRY_CAST(IF(id=0,-2147483648.5,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_047", "SELECT TRY_CAST(9223372036854775807.5 AS FLOAT) AS x"
    yield "c_cr4_num_048", "SELECT TRY_CAST(IF(id=0,9223372036854775807.5,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_049", "SELECT TRY_CAST(9223372036854775807.5 AS DOUBLE) AS x"
    yield "c_cr4_num_050", "SELECT TRY_CAST(IF(id=0,9223372036854775807.5,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_057", "SELECT TRY_CAST(9007199254740993.1 AS FLOAT) AS x"
    yield "c_cr4_num_058", "SELECT TRY_CAST(IF(id=0,9007199254740993.1,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_059", "SELECT TRY_CAST(9007199254740993.1 AS DOUBLE) AS x"
    yield "c_cr4_num_060", "SELECT TRY_CAST(IF(id=0,9007199254740993.1,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_067", "SELECT TRY_CAST(1234567890123456789.12345 AS FLOAT) AS x"
    yield "c_cr4_num_068", "SELECT TRY_CAST(IF(id=0,1234567890123456789.12345,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_069", "SELECT TRY_CAST(1234567890123456789.12345 AS DOUBLE) AS x"
    yield "c_cr4_num_070", "SELECT TRY_CAST(IF(id=0,1234567890123456789.12345,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_077", "SELECT TRY_CAST(-1234567890123456789.12345 AS FLOAT) AS x"
    yield "c_cr4_num_078", "SELECT TRY_CAST(IF(id=0,-1234567890123456789.12345,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_079", "SELECT TRY_CAST(-1234567890123456789.12345 AS DOUBLE) AS x"
    yield "c_cr4_num_080", "SELECT TRY_CAST(IF(id=0,-1234567890123456789.12345,1.0) AS DOUBLE) x FROM range(2)"
    yield (
        "c_cr4_num_082",
        "SELECT TRY_CAST(IF(id=0,-0.12345678901234567890123456789123456789,1.0) AS TINYINT) x FROM range(2)",
    )
    yield (
        "c_cr4_num_084",
        "SELECT TRY_CAST(IF(id=0,-0.12345678901234567890123456789123456789,1.0) AS INT) x FROM range(2)",
    )
    yield (
        "c_cr4_num_086",
        "SELECT TRY_CAST(IF(id=0,-0.12345678901234567890123456789123456789,1.0) AS BIGINT) x FROM range(2)",
    )
    yield "c_cr4_num_087", "SELECT TRY_CAST(-0.12345678901234567890123456789123456789 AS FLOAT) AS x"
    yield (
        "c_cr4_num_088",
        "SELECT TRY_CAST(IF(id=0,-0.12345678901234567890123456789123456789,1.0) AS FLOAT) x FROM range(2)",
    )
    yield "c_cr4_num_089", "SELECT TRY_CAST(-0.12345678901234567890123456789123456789 AS DOUBLE) AS x"
    yield (
        "c_cr4_num_090",
        "SELECT TRY_CAST(IF(id=0,-0.12345678901234567890123456789123456789,1.0) AS DOUBLE) x FROM range(2)",
    )
    yield "c_cr4_num_097", "SELECT TRY_CAST(0.00000000000001 AS FLOAT) AS x"
    yield "c_cr4_num_098", "SELECT TRY_CAST(IF(id=0,0.00000000000001,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_099", "SELECT TRY_CAST(0.00000000000001 AS DOUBLE) AS x"
    yield "c_cr4_num_100", "SELECT TRY_CAST(IF(id=0,0.00000000000001,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_107", "SELECT TRY_CAST(9223372036854775808.0 AS FLOAT) AS x"
    yield "c_cr4_num_108", "SELECT TRY_CAST(IF(id=0,9223372036854775808.0,1.0) AS FLOAT) x FROM range(2)"
    yield "c_cr4_num_109", "SELECT TRY_CAST(9223372036854775808.0 AS DOUBLE) AS x"
    yield "c_cr4_num_110", "SELECT TRY_CAST(IF(id=0,9223372036854775808.0,1.0) AS DOUBLE) x FROM range(2)"
    yield "c_cr4_num_113", "SELECT TRY_CAST(-9.95 AS decimal(2,0)) AS x"
    yield "c_cr4_num_116", "SELECT TRY_CAST(-1.555 AS decimal(2,0)) AS x"
    yield "c_cr4_num_119", "SELECT TRY_CAST(1.555 AS decimal(2,0)) AS x"
    yield "c_cr4_num_122", "SELECT TRY_CAST(9.95 AS decimal(2,0)) AS x"
    yield "c_cr4_num_125", "SELECT TRY_CAST(1.005 AS decimal(2,0)) AS x"
    yield "c_cr4_num_126", "SELECT TRY_CAST(0.015 AS decimal(3,2)) AS x"
    yield "c_cr4_num_127", "SELECT TRY_CAST(0.015 AS decimal(2,1)) AS x"
    yield "c_cr4_num_128", "SELECT TRY_CAST(0.015 AS decimal(2,0)) AS x"
    yield "c_cr4_num_129", "SELECT TRY_CAST(0.255 AS decimal(3,2)) AS x"
    yield "c_cr4_num_130", "SELECT TRY_CAST(0.255 AS decimal(2,1)) AS x"
    yield "c_cr4_num_131", "SELECT TRY_CAST(0.255 AS decimal(2,0)) AS x"
    yield "c_cr4_num_132", "SELECT TRY_CAST(0.005 AS decimal(3,2)) AS x"
    yield "c_cr4_num_133", "SELECT TRY_CAST(0.005 AS decimal(2,1)) AS x"
    yield "c_cr4_num_134", "SELECT TRY_CAST(0.005 AS decimal(2,0)) AS x"
    yield "c_cr4_num_135", "SELECT TRY_CAST(0.99999999999999999999999999999999999999 AS decimal(3,2)) AS x"
    yield "c_cr4_num_136", "SELECT TRY_CAST(0.99999999999999999999999999999999999999 AS decimal(2,1)) AS x"
    yield "c_cr4_num_137", "SELECT TRY_CAST(0.99999999999999999999999999999999999999 AS decimal(2,0)) AS x"
    yield "c_cr4_num_250", "SELECT IF(id=0,CAST(1 AS DECIMAL(38,30)),9223372036854775807) y FROM range(2)"
    yield "c_cr4_num_252", "SELECT CAST(1 AS DECIMAL(38,30))<9223372036854775807 y FROM range(2)"
    yield "c_cr4_num_265", "SELECT IF(id=0,CAST(1 AS DECIMAL(38,30)),123456789012345678901234567890.0) y FROM range(2)"
    yield "c_cr4_num_267", "SELECT CAST(1 AS DECIMAL(38,30))<123456789012345678901234567890.0 y FROM range(2)"
    yield "c_cr4_num_298", "SELECT IF(id=0,CAST(1 AS BIGINT),0.123456789012345678901234567890) y FROM range(2)"
    yield "c_cr4_num_316", "SELECT IF(id=0,CAST(1 AS DECIMAL(35,0)),0.123456789012345678901234567890) y FROM range(2)"
    yield "c_cr4_num_318", "SELECT CAST(1 AS DECIMAL(35,0))<0.123456789012345678901234567890 y FROM range(2)"
    yield "c_cr4_cross_001", "SELECT 1 DIV 0 FROM (SELECT id FROM range(3) LIMIT 1 OFFSET 3)"
    yield "c_cr4_cross_008", "SELECT x FROM (SELECT 10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1"
    yield "c_cr4_cross_010", "SELECT id FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id) WHERE id=0 OR x>0"
    yield "c_cr4_cross_011", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id NULLS LAST)"
    yield "c_cr4_cross_012", "SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id, id DESC)"
    yield (
        "c_cr4_cross_013",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (n IS NULL)=false AND 1 DIV id>0",
    )
    yield "c_cr4_cross_014", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (id>0 AND id<=0)"
    yield "c_cr4_cross_015", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND pmod(1,2)=0"
    yield "c_cr4_cross_017", "SELECT IF(id=0,CAST(1 AS DECIMAL(35,0)),0.1234) x FROM range(2)"
    yield "c_cr4_cross_018", "SELECT IF(id=0,CAST(1 AS DECIMAL(35,0)),0.1234)=0.123 FROM range(2)"
    yield "c_cr4_cross_019", "SELECT CAST(0 AS DECIMAL(38,0)) = 0.1"
    yield "c_cr4_cross_020", "SELECT CAST(0 AS DECIMAL(38,0)) < 0.1"
    yield "c_cr4_cross_031", "SELECT X'11'"
    yield "c_cr4_cross_032", "SELECT X'01' = X'01'"
    yield "c_cr4_cross_035", "SELECT 1.0 / +3"
    yield "c_cr4_cross_039", "SELECT +true, +'s'"
    yield "c_cr4_cross_042", "SELECT 1.5e-8,0.00000001,0.0000000"
    yield "c_cr4_cross_044", "SELECT 'a' 'b'"
    yield "c_cr4_cross_045", "SELECT 'a\\'b'"
    yield "c_cr4_cross_046", "SELECT 'a\\ubad'"
    yield "c_cr4_cross_047", "SELECT '\\uD83D\\uDE03'"
    yield "c_cr4_cross_053", "SELECT 999999999999999999999999999999999999999"
    yield "c_cr4_cross_055", "SELECT 1 BETWEEN 0 AND 2"
    yield "c_cr4_cross_059", "SELECT +id FROM range(3)"
    yield "c_cr4_cross_067", lambda s: s.range(1).select(F.lit(b"x"))
    yield "c_cr4_cross_069", lambda s: s.createDataFrame([(None,)], "x INTERVAL DAY TO SECOND")
    yield "c_cr4_cross_082", configured("ansi.enabled", "false", "SELECT CAST(CAST(NULL AS DATE) AS INT)")
    yield "c_cr4_cross_083", configured("ansi.enabled", "false", "SELECT CAST(DATE '2000-01-01' AS INT)")
    yield "c_cr4_effects_001", "SELECT id FROM range(32) WHERE rand() BETWEEN 0.6 AND 0.4"
    yield "c_cr4_effects_002", "SELECT id FROM range(32) WHERE random() BETWEEN 0.5 AND 0.5"
    yield "c_cr4_effects_013", "SELECT id FROM range(2) WHERE id=0 OR ((1 DIV id)>0 AND (1 DIV id)<2)"
    yield "c_cr4_effects_014", "SELECT CASE WHEN id=2 THEN 3 WHEN 1 DIV id=0 THEN 1 ELSE 1 END FROM range(3)"
    yield "c_cr4_effects_015", "SELECT CASE WHEN id=2 THEN 3 WHEN 1 DIV id=0 THEN NULL ELSE NULL END FROM range(3)"
    yield "c_cr4_effects_018", "SELECT CASE WHEN id=2 THEN 2 WHEN 1 DIV id=0 THEN 3 ELSE 3 END FROM range(3)"
    yield (
        "c_cr4_effects_020",
        "SELECT CASE WHEN id=2 THEN 3 WHEN CAST(IF(id=0,'bad','1') AS INT)>0 THEN 1 ELSE 1 END FROM range(3)",
    )
    yield (
        "c_cr4_effects_021",
        "SELECT CASE WHEN id=2 THEN 3 WHEN CAST(IF(id=0,'bad','1') AS INT)>0 THEN NULL ELSE NULL END FROM range(3)",
    )
    yield (
        "c_cr4_effects_024",
        "SELECT CASE WHEN id=2 THEN 2 WHEN CAST(IF(id=0,'bad','1') AS INT)>0 THEN 3 ELSE 3 END FROM range(3)",
    )
    yield (
        "c_cr4_effects_026",
        "SELECT CASE WHEN id=2 THEN 3 WHEN id+9223372036854775807>0 THEN 1 ELSE 1 END FROM range(3)",
    )
    yield (
        "c_cr4_effects_027",
        "SELECT CASE WHEN id=2 THEN 3 WHEN id+9223372036854775807>0 THEN NULL ELSE NULL END FROM range(3)",
    )
    yield (
        "c_cr4_effects_030",
        "SELECT CASE WHEN id=2 THEN 2 WHEN id+9223372036854775807>0 THEN 3 ELSE 3 END FROM range(3)",
    )
    yield "c_cr4_effects_064", "SELECT (id+9223372036854775807) DIV pmod(4,2) AS z FROM range(1,2)"
    yield "c_cr4_effects_065", "SELECT (id+9223372036854775807) / pmod(4,2) AS z FROM range(1,2)"
    yield "c_cr4_effects_066", "SELECT (id+9223372036854775807) % pmod(4,2) AS z FROM range(1,2)"
    yield "c_cr4_effects_067", "SELECT pmod((id+9223372036854775807),pmod(4,2)) AS z FROM range(1,2)"
    yield "c_cr4_effects_075", "SELECT pmod((id+9223372036854775807),0.0/1.0) AS z FROM range(1,2)"
    yield "c_cr4_effects_081", "SELECT (id+9223372036854775807) / CAST('0f' AS DOUBLE) AS z FROM range(1,2)"
    yield "c_cr4_effects_082", "SELECT (id+9223372036854775807) % CAST('0f' AS DOUBLE) AS z FROM range(1,2)"
    yield "c_cr4_effects_083", "SELECT pmod((id+9223372036854775807),CAST('0f' AS DOUBLE)) AS z FROM range(1,2)"
    yield "c_cr4_effects_136", "SELECT id+9223372036854775807, 1 DIV (id-1), 1 DIV (id-1) FROM range(1,2)"
    yield "c_cr4_effects_137", "SELECT id+9223372036854775807, 1 DIV (id-1) + 1 DIV (id-1) FROM range(1,2)"
    yield "c_cr4_effects_138", "SELECT (id+9223372036854775807) = ((1 DIV (id-1))-(1 DIV (id-1))) FROM range(1,2)"
    yield "c_cr4_effects_139", "SELECT (id+9223372036854775807) = (1 DIV (id-1)), 1 DIV (id-1) FROM range(1,2)"
    yield (
        "c_cr4_effects_144",
        "SELECT id+9223372036854775807, cast(IF(id=1,'z','2') AS BIGINT), cast(IF(id=1,'z','2') AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_145",
        "SELECT id+9223372036854775807, cast(IF(id=1,'z','2') AS BIGINT) + cast(IF(id=1,'z','2') AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_146",
        "SELECT (id+9223372036854775807) = ((cast(IF(id=1,'z','2') AS BIGINT))-(cast(IF(id=1,'z','2') AS BIGINT))) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_147",
        "SELECT (id+9223372036854775807) = (cast(IF(id=1,'z','2') AS BIGINT)), cast(IF(id=1,'z','2') AS BIGINT) FROM range(1,2)",
    )
    yield "c_cr4_effects_148", "SELECT cast(IF(id=1,'b','2') AS BIGINT), 1 DIV (id-1), 1 DIV (id-1) FROM range(1,2)"
    yield "c_cr4_effects_149", "SELECT cast(IF(id=1,'b','2') AS BIGINT), 1 DIV (id-1) + 1 DIV (id-1) FROM range(1,2)"
    yield (
        "c_cr4_effects_150",
        "SELECT (cast(IF(id=1,'b','2') AS BIGINT)) = ((1 DIV (id-1))-(1 DIV (id-1))) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_151",
        "SELECT (cast(IF(id=1,'b','2') AS BIGINT)) = (1 DIV (id-1)), 1 DIV (id-1) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_152",
        "SELECT cast(IF(id=1,'b','2') AS BIGINT), id+9223372036854775807, id+9223372036854775807 FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_154",
        "SELECT (cast(IF(id=1,'b','2') AS BIGINT)) = ((id+9223372036854775807)-(id+9223372036854775807)) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_155",
        "SELECT (cast(IF(id=1,'b','2') AS BIGINT)) = (id+9223372036854775807), id+9223372036854775807 FROM range(1,2)",
    )
    yield "c_cr4_effects_164", "SELECT 1 DIV (id-1), id+9223372036854775807, id+9223372036854775807 FROM range(1,2)"
    yield (
        "c_cr4_effects_166",
        "SELECT (1 DIV (id-1)) = ((id+9223372036854775807)-(id+9223372036854775807)) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_167",
        "SELECT (1 DIV (id-1)) = (id+9223372036854775807), id+9223372036854775807 FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_168",
        "SELECT 1 DIV (id-1), cast(IF(id=1,'z','2') AS BIGINT), cast(IF(id=1,'z','2') AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_169",
        "SELECT 1 DIV (id-1), cast(IF(id=1,'z','2') AS BIGINT) + cast(IF(id=1,'z','2') AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_170",
        "SELECT (1 DIV (id-1)) = ((cast(IF(id=1,'z','2') AS BIGINT))-(cast(IF(id=1,'z','2') AS BIGINT))) FROM range(1,2)",
    )
    yield (
        "c_cr4_effects_171",
        "SELECT (1 DIV (id-1)) = (cast(IF(id=1,'z','2') AS BIGINT)), cast(IF(id=1,'z','2') AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_bindings_001",
        "SELECT (id+9223372036854775807) DIV n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL",
    )
    yield (
        "c_cr4_bindings_002",
        "SELECT (id+9223372036854775807) % n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL",
    )
    yield (
        "c_cr4_bindings_003",
        "SELECT (id+9223372036854775807) / n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL",
    )
    yield (
        "c_cr4_bindings_004",
        "SELECT pmod(id+9223372036854775807,n) x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL",
    )
    yield (
        "c_cr4_bindings_005",
        "SELECT (id+9223372036854775807) DIV n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n>=0",
    )
    yield (
        "c_cr4_bindings_006",
        "SELECT (id+9223372036854775807) % n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n>=0",
    )
    yield (
        "c_cr4_bindings_007",
        "SELECT (id+9223372036854775807) / n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n>=0",
    )
    yield (
        "c_cr4_bindings_008",
        "SELECT pmod(id+9223372036854775807,n) x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n>=0",
    )
    yield (
        "c_cr4_bindings_009",
        "SELECT (id+9223372036854775807) DIV n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_010",
        "SELECT (id+9223372036854775807) % n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_011",
        "SELECT (id+9223372036854775807) / n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_012",
        "SELECT pmod(id+9223372036854775807,n) x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_013",
        "SELECT (id+9223372036854775807) DIV n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_014",
        "SELECT (id+9223372036854775807) % n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_015",
        "SELECT (id+9223372036854775807) / n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_016",
        "SELECT pmod(id+9223372036854775807,n) x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_025",
        "SELECT (id+9223372036854775807) DIV n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_026",
        "SELECT (id+9223372036854775807) % n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_027",
        "SELECT (id+9223372036854775807) / n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_028",
        "SELECT pmod(id+9223372036854775807,n) x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n=0",
    )
    yield (
        "c_cr4_bindings_029",
        "SELECT (id+9223372036854775807) DIV n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_030",
        "SELECT (id+9223372036854775807) % n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_031",
        "SELECT (id+9223372036854775807) / n x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_032",
        "SELECT pmod(id+9223372036854775807,n) x FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) ORDER BY id DESC LIMIT 2) WHERE n IS NOT NULL AND id=1",
    )
    yield (
        "c_cr4_bindings_051",
        "SELECT CASE WHEN id=0 THEN CAST(1 AS DECIMAL(35,0)) WHEN id=1 THEN CAST(1 AS DECIMAL(35,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_052",
        "SELECT coalesce(IF(id=0,CAST(1 AS DECIMAL(35,0)),NULL),IF(id=1,CAST(1 AS DECIMAL(35,0)),NULL),0.1234) x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_053",
        "SELECT CASE WHEN id=0 THEN CAST(1 AS DECIMAL(35,0)) WHEN id=1 THEN CAST(1 AS DECIMAL(38,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_054",
        "SELECT coalesce(IF(id=0,CAST(1 AS DECIMAL(35,0)),NULL),IF(id=1,CAST(1 AS DECIMAL(38,0)),NULL),0.1234) x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_057",
        "SELECT CASE WHEN id=0 THEN CAST(1 AS BIGINT) WHEN id=1 THEN CAST(1 AS DECIMAL(35,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_058",
        "SELECT coalesce(IF(id=0,CAST(1 AS BIGINT),NULL),IF(id=1,CAST(1 AS DECIMAL(35,0)),NULL),0.1234) x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_059",
        "SELECT CASE WHEN id=0 THEN CAST(1 AS BIGINT) WHEN id=1 THEN CAST(1 AS DECIMAL(38,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_060",
        "SELECT coalesce(IF(id=0,CAST(1 AS BIGINT),NULL),IF(id=1,CAST(1 AS DECIMAL(38,0)),NULL),0.1234) x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_063",
        "SELECT CASE WHEN id=0 THEN 0.123456789012345678901234 WHEN id=1 THEN CAST(1 AS DECIMAL(35,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_064",
        "SELECT coalesce(IF(id=0,0.123456789012345678901234,NULL),IF(id=1,CAST(1 AS DECIMAL(35,0)),NULL),0.1234) x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_065",
        "SELECT CASE WHEN id=0 THEN 0.123456789012345678901234 WHEN id=1 THEN CAST(1 AS DECIMAL(38,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_066",
        "SELECT coalesce(IF(id=0,0.123456789012345678901234,NULL),IF(id=1,CAST(1 AS DECIMAL(38,0)),NULL),0.1234) x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_069",
        "SELECT CASE WHEN id=0 THEN 1.0e0 WHEN id=1 THEN CAST(1 AS DECIMAL(35,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_071",
        "SELECT CASE WHEN id=0 THEN 1.0e0 WHEN id=1 THEN CAST(1 AS DECIMAL(38,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_075",
        "SELECT CASE WHEN id=0 THEN CAST(1 AS FLOAT) WHEN id=1 THEN CAST(1 AS DECIMAL(35,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield (
        "c_cr4_bindings_077",
        "SELECT CASE WHEN id=0 THEN CAST(1 AS FLOAT) WHEN id=1 THEN CAST(1 AS DECIMAL(38,0)) ELSE 0.1234 END x FROM range(3)",
    )
    yield "c_cr4_fable_z2", "SELECT CASE WHEN id=0 THEN 1.0E0 WHEN id=3 THEN -0.0E0 ELSE 0.0E0 END x FROM range(5)"
    yield (
        "c_cr4_fable_z6",
        "SELECT CASE WHEN id=0 THEN CAST('NaN' AS DOUBLE) WHEN id=1 THEN NULL WHEN id=2 THEN CAST('inf' AS DOUBLE) WHEN id=3 THEN -0.0E0 ELSE 0.0E0 END x, id FROM range(5)",
    )
    yield (
        "c_cr4_fable_v10",
        "SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM VALUES (0),(1),(2) t(a) OFFSET 1))",
    )
    yield (
        "c_cr4_fable_v10b",
        "SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM VALUES (0),(1),(2) t(a) LIMIT 2 OFFSET 1))",
    )
    yield (
        "c_cr4_fable_v10e",
        "SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM VALUES (0),(1),(2) t(a) OFFSET 1)) WHERE a > 0",
    )
    yield (
        "c_cr4_fable_v10f",
        "SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM VALUES (0),(1),(2) t(a) OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr4_fable_v10i",
        "SELECT a+1 FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM VALUES (0),(1),(2) t(a) OFFSET 1))",
    )
    yield (
        "c_cr4_fable_v10m",
        lambda s: s.createDataFrame([(0,), (1,), (2,)], "a int").offset(1).selectExpr("a", "10 div a x").select("a"),
    )
    yield (
        "c_cr4_fable_f49",
        "SELECT a FROM (SELECT id a, 2-id b FROM range(5) LIMIT 3) WHERE a + 0 = b AND 10 DIV a > 0",
    )
    yield (
        "c_cr4_fable_n28",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE NOT (n <= 0 OR 10 DIV id <= 0)",
    )
    yield (
        "c_cr4_fable_l27",
        "SELECT id,x,r>=0 FROM (SELECT id, 10 DIV (id-2) x, rand() r FROM range(5) LIMIT 3) WHERE id <> 2",
    )
    yield "c_cr4_fable_s0", "SELECT 'a\\tb', 'a\\\\b', 'it''s', 'a\\'b', '\\u0041', '\\x41', '\\101', '\\0'"
    yield "c_cr4_fable_s2", 'SELECT "dq", "a\\"b", "a""b"'
    yield "c_cr4_fable_s3", "SELECT r'a\\nb', R'\\t', 'a' 'b'"
    yield "c_cr4_fable_s8", "SELECT 123456789012345678901234567890.12345678, 0.00000000000000000000000000000000000001"
    yield "c_cr4_fable_s9", "SELECT 1234567890123456789012345678901234567890"
    yield "c_cr4_fable_s12", "SELECT 0x10, X'41'"
    yield "c_cr4_fable_q0", "SELECT 'a\\'b'"
    yield "c_cr4_fable_q8", 'SELECT "a\\"b"'
    yield "c_cr4_fable_q11", "SELECT r'a\\nb'"
    yield "c_cr4_fable_q12", "SELECT 'a' 'b'"
    yield "c_cr4_fable_q13", "SELECT X'41'"
    yield "c_cr4_fable_q14", "SELECT 0x10"
    yield "c_cr4_fable_q17", "SELECT '\\'' = ''''"
    yield "c_cr4_fable_q18", "SELECT id FROM range(3) WHERE 'a\\'b' = 'a''b' AND 10 DIV id > 0"
    yield "c_cr4_fable_q21", "SELECT 0.0000001"
    yield "c_cr4_fable_q22", "SELECT 0.0000001 + 1"
    yield "c_cr4_fable_q23", "SELECT -0.0000001, 1.0E-7, 123.0000000"
    yield "c_cr4_fable_q24", "SELECT 0.00000000"
    yield "c_cr4_fable_q26", "SELECT 1234567890123456789012345678901234567890"
    yield "c_cr4_fable_q27", "SELECT 1234567890123456789012345678901234567890.5"
    yield "c_cr4_fable_q28", "SELECT 0.123456789012345678901234567890123456789"
    yield "c_cr4_fable_a1", "SELECT (id + 9223372036854775807) * 0 FROM range(3)"
    yield "c_cr4_fable_a2", "SELECT 0 * (id + 9223372036854775807) FROM range(3)"
    yield "c_cr4_fable_a11", "SELECT id FROM range(3) WHERE (id + 9223372036854775807) * 0 = 0"
    yield (
        "c_cr4_fable_a16",
        "SELECT a FROM (SELECT id a, 2-id b FROM range(5) LIMIT 3) WHERE a * 1 = b AND 10 DIV a > 0",
    )
    yield (
        "c_cr4_fable_a17",
        "SELECT a FROM (SELECT id a, 2-id b FROM range(5) LIMIT 3) WHERE 0 + a = b AND 10 DIV a > 0",
    )
    yield (
        "c_cr4_fable_a18",
        "SELECT a FROM (SELECT id a, 2-id b FROM range(5) LIMIT 3) WHERE a = b + 0 AND 10 DIV a > 0",
    )
    yield (
        "c_cr4_fable_a25",
        "SELECT (id + 9223372036854775807) * 0 + 1, ((id + 9223372036854775807) * 0) = 0, IF((id + 9223372036854775807) * 0 = 0, 1, 2) FROM range(3)",
    )
    yield (
        "c_cr4_fable_a26",
        "SELECT (id + 9223372036854775807) * CAST(0 AS BIGINT), (id + 9223372036854775807) * (1 - 1) FROM range(3)",
    )
    yield "c_cr4_fable_a27", "SELECT id FROM range(3) ORDER BY (id + 9223372036854775807) * 0, id DESC"
    yield (
        "c_cr4_fable_b10",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE NOT (n <= 0 OR 10 DIV id <= 0)",
    )
    yield (
        "c_cr4_fable_b11",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE NOT (NOT (n > 0 AND 10 DIV id > 0))",
    )
    yield (
        "c_cr4_fable_b12",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE NOT (n IS NULL OR 10 DIV id <= 0)",
    )
    yield (
        "c_cr4_fable_b13",
        "SELECT id FROM (SELECT id, CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3) WHERE (n > 0 AND 10 DIV id > 0) = true",
    )
    yield (
        "c_cr4_opus_nan_sort_orig",
        "SELECT x FROM (SELECT CASE WHEN id=0 THEN CAST('NaN' AS DOUBLE) WHEN id=1 THEN NULL WHEN id=2 THEN CAST('inf' AS DOUBLE) WHEN id=3 THEN -0.0E0 ELSE 0.0E0 END x, id FROM range(5)) ORDER BY x DESC, id",
    )
    yield (
        "c_cr4_opus_nan_sort_noorder",
        "SELECT x FROM (SELECT CASE WHEN id=0 THEN CAST('NaN' AS DOUBLE) WHEN id=1 THEN NULL WHEN id=2 THEN CAST('inf' AS DOUBLE) WHEN id=3 THEN -0.0E0 ELSE 0.0E0 END x, id FROM range(5))",
    )
    yield "c_cr4_opus_v10", f"SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} OFFSET 1))"
    yield "c_cr4_opus_v10_where", f"SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} OFFSET 1)) WHERE a > 0"
    yield "c_cr4_opus_v10_lim", f"SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} LIMIT 3 OFFSET 1))"
    yield "c_cr4_opus_v10_used", f"SELECT a, x FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} OFFSET 1))"
    yield "c_cr4_opus_v10_df", lambda s: ldf(s).offset(1).select("a", F.expr("10 div a").alias("x")).select("a")
    yield "c_cr4_opus_v10_cond", f"SELECT IF(a=0, 0, x) FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} OFFSET 1))"
    yield "c_cr4_opus_v10_cond2", f"SELECT IF(a>0, x, 0) FROM (SELECT a, 10 DIV a x FROM {V})"
    yield "c_cr4_opus_v10_cond3", f"SELECT IF(a>0, x, 0) FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} OFFSET 1))"
    yield "c_cr4_opus_v10_cond4", f"SELECT IF(a>0, x, 0) FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} LIMIT 3))"
    yield (
        "c_cr4_opus_v10_filter",
        f"SELECT a FROM (SELECT a, 10 DIV a x FROM (SELECT * FROM {V} OFFSET 1)) WHERE x > 0 OR a > 0",
    )
    yield (
        "c_cr4_opus_case_tail_negz",
        "SELECT CASE WHEN id=0 THEN 5.0E0 WHEN id=1 THEN -0.0E0 ELSE 0.0E0 END x FROM range(3)",
    )
    yield (
        "c_cr4_opus_case_tail_err",
        "SELECT CASE WHEN id=5 THEN 1 WHEN 10 DIV id > 0 THEN 2 ELSE 2 END x FROM range(3)",
    )
    yield (
        "c_cr4_opus_case_tail_err2",
        "SELECT CASE WHEN id=5 THEN 1 WHEN 10 DIV id > 0 THEN id+1 ELSE id+1 END x FROM range(3)",
    )
    yield (
        "c_cr4_opus_case_all_eq",
        "SELECT CASE WHEN 10 DIV id > 0 THEN 2 WHEN id = 1 THEN 2 ELSE 2 END x FROM range(3)",
    )
    yield "c_cr4_opus_case_mid_eq", "SELECT CASE WHEN id=0 THEN 2 WHEN 10 DIV id > 0 THEN 3 ELSE 2 END x FROM range(3)"
    yield (
        "c_cr4_opus_case_true_mid",
        "SELECT CASE WHEN id=0 THEN 0 WHEN true THEN 1 WHEN 10 DIV id > 0 THEN 2 END x FROM range(3)",
    )
    yield (
        "c_cr4_opus_case_false_first",
        "SELECT CASE WHEN false THEN 10 DIV id WHEN id=0 THEN 0 ELSE 1 END x FROM range(3)",
    )
    yield "c_cr4_opus_case_null_cond", "SELECT CASE WHEN NULL THEN 10 DIV id ELSE 1 END x FROM range(3)"
    yield "c_cr4_opus_case_names", "SELECT CASE WHEN id=0 THEN 5.0E0 WHEN id=1 THEN -0.0E0 ELSE 0.0E0 END FROM range(3)"
    yield "c_cr4_opus_case_simple_eq", "SELECT CASE id WHEN 0 THEN 1 WHEN 10 DIV id THEN 2 ELSE 2 END x FROM range(3)"
    yield "c_cr4_opus_case_simple_null", "SELECT CASE id WHEN NULL THEN 1 ELSE 2 END x FROM range(2)"
    yield (
        "c_cr4_opus_case_nan_tail",
        "SELECT CASE WHEN id=0 THEN 1.0E0 WHEN id=1 THEN CAST('NaN' AS DOUBLE) ELSE CAST('-NaN' AS DOUBLE) END x FROM range(3)",
    )
    yield "c_cr4_opus_coalesce_nonnull_first", "SELECT coalesce(id, 10 DIV 0) x FROM range(2)"
    yield "c_cr4_opus_coalesce3_lazy", "SELECT coalesce(IF(id=0,NULL,id), 10 DIV id, 7) x FROM range(2)"
    yield "c_cr4_opus_coalesce_nulls", "SELECT coalesce(NULL, IF(id=0,NULL,id), NULL) x FROM range(2)"
    yield (
        "c_cr4_opus_case_nested_else",
        "SELECT CASE WHEN id=5 THEN 1 ELSE CASE WHEN 10 DIV id > 0 THEN 2 ELSE 2 END END x FROM range(3)",
    )
    yield (
        "c_cr4_opus_case_nested_else_negz",
        "SELECT CASE WHEN id=0 THEN 5.0E0 ELSE CASE WHEN id=1 THEN -0.0E0 ELSE 0.0E0 END END x FROM range(3)",
    )
    yield (
        "c_cr4_opus_df_when_chain",
        lambda s: s.range(3).select(
            F.when(F.col("id") == 5, 1).when(F.expr("10 div id") > 0, 2).otherwise(2).alias("x")
        ),
    )
    yield (
        "c_cr4_opus_df_when_negz",
        lambda s: s.range(3).select(
            F.when(F.col("id") == 0, 5.0).when(F.col("id") == 1, F.lit(-0.0)).otherwise(F.lit(0.0)).alias("x")
        ),
    )
    yield (
        "c_cr4_opus_m_two_cols",
        f"SELECT (id+{M}) / CAST('0' AS BIGINT), (id+{M}) % CAST('0' AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_opus_m_two_cols2",
        f"SELECT (id+{M}) % CAST('0' AS BIGINT), (id+{M}) / CAST('0' AS BIGINT) FROM range(1,2)",
    )
    yield (
        "c_cr4_opus_m_two_cols3",
        f"SELECT (id+{M}) DIV CAST('0' AS BIGINT), (id+{M}) % CAST('0' AS BIGINT) FROM range(1,2)",
    )
    yield "c_cr4_opus_cse_and_proj", f"SELECT id > 5 AND ({A} > 0 OR {A} < 0) x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_and_proj",
        configured("codegen.wholeStage", "false", f"SELECT id > 5 AND ({A} > 0 OR {A} < 0) x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_and_proj",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT id > 5 AND ({A} > 0 OR {A} < 0) x FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_and_proj2", f"SELECT id > 5 AND {A} > 0 AND {A} < 0 x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_and_proj2",
        configured("codegen.wholeStage", "false", f"SELECT id > 5 AND {A} > 0 AND {A} < 0 x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_and_proj2",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT id > 5 AND {A} > 0 AND {A} < 0 x FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_or_proj", f"SELECT id < 5 OR ({A} > 0 AND {A} < 0) x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_or_proj",
        configured("codegen.wholeStage", "false", f"SELECT id < 5 OR ({A} > 0 AND {A} < 0) x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_or_proj",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT id < 5 OR ({A} > 0 AND {A} < 0) x FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_and_two_cols", f"SELECT id > 5 AND {A} > 0 x, id > 5 AND {A} < 0 y FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_and_two_cols",
        configured("codegen.wholeStage", "false", f"SELECT id > 5 AND {A} > 0 x, id > 5 AND {A} < 0 y FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_and_two_cols",
        configured(
            "codegen.factoryMode", "NO_CODEGEN", f"SELECT id > 5 AND {A} > 0 x, id > 5 AND {A} < 0 y FROM range(1,2)"
        ),
    )
    yield "c_cr4_opus_cse_if_branches", f"SELECT IF(id > 5, {A} + 1, {A} + 2) x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_if_branches",
        configured("codegen.wholeStage", "false", f"SELECT IF(id > 5, {A} + 1, {A} + 2) x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_if_branches",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT IF(id > 5, {A} + 1, {A} + 2) x FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_if_cond_first", f"SELECT IF(1 DIV (id-1) > 0, {A} + 1, {A} + 2) x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_if_cond_first",
        configured("codegen.wholeStage", "false", f"SELECT IF(1 DIV (id-1) > 0, {A} + 1, {A} + 2) x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_if_cond_first",
        configured(
            "codegen.factoryMode", "NO_CODEGEN", f"SELECT IF(1 DIV (id-1) > 0, {A} + 1, {A} + 2) x FROM range(1,2)"
        ),
    )
    yield "c_cr4_opus_cse_case", f"SELECT CASE WHEN id > 5 THEN {A} WHEN id > 6 THEN {A} ELSE 0 END x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_case",
        configured(
            "codegen.wholeStage",
            "false",
            f"SELECT CASE WHEN id > 5 THEN {A} WHEN id > 6 THEN {A} ELSE 0 END x FROM range(1,2)",
        ),
    )
    yield (
        "c_cr4_interpreted_cse_case",
        configured(
            "codegen.factoryMode",
            "NO_CODEGEN",
            f"SELECT CASE WHEN id > 5 THEN {A} WHEN id > 6 THEN {A} ELSE 0 END x FROM range(1,2)",
        ),
    )
    yield "c_cr4_opus_cse_coalesce", f"SELECT coalesce(id, {A}, {A}) x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_coalesce",
        configured("codegen.wholeStage", "false", f"SELECT coalesce(id, {A}, {A}) x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_coalesce",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT coalesce(id, {A}, {A}) x FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_and_filter", f"SELECT id FROM range(1,2) WHERE id > 5 AND ({A} > 0 OR {A} < 0)"
    yield (
        "c_cr4_unfused_cse_and_filter",
        configured("codegen.wholeStage", "false", f"SELECT id FROM range(1,2) WHERE id > 5 AND ({A} > 0 OR {A} < 0)"),
    )
    yield (
        "c_cr4_interpreted_cse_and_filter",
        configured(
            "codegen.factoryMode", "NO_CODEGEN", f"SELECT id FROM range(1,2) WHERE id > 5 AND ({A} > 0 OR {A} < 0)"
        ),
    )
    yield "c_cr4_opus_cse_and_filter2", f"SELECT id FROM range(1,2) WHERE id < 5 OR ({A} > 0 AND {A} < 0)"
    yield (
        "c_cr4_unfused_cse_and_filter2",
        configured("codegen.wholeStage", "false", f"SELECT id FROM range(1,2) WHERE id < 5 OR ({A} > 0 AND {A} < 0)"),
    )
    yield (
        "c_cr4_interpreted_cse_and_filter2",
        configured(
            "codegen.factoryMode", "NO_CODEGEN", f"SELECT id FROM range(1,2) WHERE id < 5 OR ({A} > 0 AND {A} < 0)"
        ),
    )
    yield "c_cr4_opus_cse_div_priority", f"SELECT {A} DIV CAST('0' AS BIGINT) + {A} x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_div_priority",
        configured("codegen.wholeStage", "false", f"SELECT {A} DIV CAST('0' AS BIGINT) + {A} x FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_div_priority",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT {A} DIV CAST('0' AS BIGINT) + {A} x FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_cols_div", f"SELECT {A} DIV (id-1) a, {A} b FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_cols_div",
        configured("codegen.wholeStage", "false", f"SELECT {A} DIV (id-1) a, {A} b FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_cols_div",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT {A} DIV (id-1) a, {A} b FROM range(1,2)"),
    )
    yield "c_cr4_opus_cse_cols_div2", f"SELECT {A} b, {A} DIV (id-1) a FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_cols_div2",
        configured("codegen.wholeStage", "false", f"SELECT {A} b, {A} DIV (id-1) a FROM range(1,2)"),
    )
    yield (
        "c_cr4_interpreted_cse_cols_div2",
        configured("codegen.factoryMode", "NO_CODEGEN", f"SELECT {A} b, {A} DIV (id-1) a FROM range(1,2)"),
    )
    yield (
        "c_cr4_opus_cse_and_proj_lazy_sub",
        f"SELECT id > 5 AND (x > 0 OR x < 0) FROM (SELECT id, {A} x FROM range(1,2))",
    )
    yield (
        "c_cr4_unfused_cse_and_proj_lazy_sub",
        configured(
            "codegen.wholeStage", "false", f"SELECT id > 5 AND (x > 0 OR x < 0) FROM (SELECT id, {A} x FROM range(1,2))"
        ),
    )
    yield (
        "c_cr4_interpreted_cse_and_proj_lazy_sub",
        configured(
            "codegen.factoryMode",
            "NO_CODEGEN",
            f"SELECT id > 5 AND (x > 0 OR x < 0) FROM (SELECT id, {A} x FROM range(1,2))",
        ),
    )
    yield "c_cr4_opus_cse_and_div", "SELECT id > 5 AND (10 DIV (id-1) > 0 OR 10 DIV (id-1) < 0) x FROM range(1,2)"
    yield (
        "c_cr4_unfused_cse_and_div",
        configured(
            "codegen.wholeStage",
            "false",
            "SELECT id > 5 AND (10 DIV (id-1) > 0 OR 10 DIV (id-1) < 0) x FROM range(1,2)",
        ),
    )
    yield (
        "c_cr4_interpreted_cse_and_div",
        configured(
            "codegen.factoryMode",
            "NO_CODEGEN",
            "SELECT id > 5 AND (10 DIV (id-1) > 0 OR 10 DIV (id-1) < 0) x FROM range(1,2)",
        ),
    )
    yield (
        "c_cr4_opus_cse_and_div_filter",
        "SELECT id FROM range(1,2) WHERE id > 5 AND (10 DIV (id-1) > 0 OR 10 DIV (id-1) < 0)",
    )
    yield (
        "c_cr4_unfused_cse_and_div_filter",
        configured(
            "codegen.wholeStage",
            "false",
            "SELECT id FROM range(1,2) WHERE id > 5 AND (10 DIV (id-1) > 0 OR 10 DIV (id-1) < 0)",
        ),
    )
    yield (
        "c_cr4_interpreted_cse_and_div_filter",
        configured(
            "codegen.factoryMode",
            "NO_CODEGEN",
            "SELECT id FROM range(1,2) WHERE id > 5 AND (10 DIV (id-1) > 0 OR 10 DIV (id-1) < 0)",
        ),
    )
    yield (
        "c_cr4_opus_cse_and_df",
        lambda s: s.range(1, 2).select(
            ((F.col("id") > 5) & ((F.expr(f"id+{M}") > 0) | (F.expr(f"id+{M}") < 0))).alias("x")
        ),
    )
    yield (
        "c_cr4_unfused_cse_and_df",
        configured(
            "codegen.wholeStage",
            "false",
            lambda s: s.range(1, 2).select(
                ((F.col("id") > 5) & ((F.expr(f"id+{M}") > 0) | (F.expr(f"id+{M}") < 0))).alias("x")
            ),
        ),
    )
    yield (
        "c_cr4_interpreted_cse_and_df",
        configured(
            "codegen.factoryMode",
            "NO_CODEGEN",
            lambda s: s.range(1, 2).select(
                ((F.col("id") > 5) & ((F.expr(f"id+{M}") > 0) | (F.expr(f"id+{M}") < 0))).alias("x")
            ),
        ),
    )
    yield (
        "c_cr4_opus_cse_lazy_proj",
        "SELECT * FROM (SELECT id, 10 DIV (id-2) x, (10 DIV (id-2)) + 1 y FROM range(5) LIMIT 3) WHERE id <> 2",
    )
    yield (
        "c_cr4_opus_cse_lazy_proj_one",
        "SELECT * FROM (SELECT id, 10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id <> 2",
    )
    yield "c_cr4_opus_cse_lazy_if", "SELECT IF(id=2, 0, 10 DIV (id-2)) a, IF(id=2, 1, 10 DIV (id-2)) b FROM range(3)"
    yield (
        "c_cr4_opus_cse_case_all_branches",
        "SELECT CASE WHEN id=2 THEN (10 DIV (id-2)) + 1 ELSE (10 DIV (id-2)) + 2 END a FROM range(3)",
    )
    yield "c_cr4_opus_cse_coalesce_first", "SELECT coalesce(10 DIV (id-2), 1) a, 10 DIV (id-2) b FROM range(2)"
    yield (
        "c_cr4_opus_cse_filter_two_conj",
        "SELECT id FROM range(3) WHERE id <> 2 AND 10 DIV (id-2) > 0 AND 10 DIV (id-2) < 100",
    )
    yield (
        "c_cr4_opus_cse_filter_two_conj_or",
        "SELECT id FROM range(3) WHERE id = 2 OR (10 DIV (id-2) > 0 AND 10 DIV (id-2) < 100)",
    )
    yield (
        "c_cr4_opus_cse_proj_cond_guard",
        "SELECT id <> 2 AND 10 DIV (id-2) > -100 AND 10 DIV (id-2) < 100 FROM range(3)",
    )
    yield "c_cr4_opus_cse_proj_cond_guard_one", "SELECT id <> 2 AND 10 DIV (id-2) > -100 FROM range(3)"
    yield (
        "c_cr4_opus_cse_nested_and_if",
        "SELECT IF(id = 2, false, 10 DIV (id-2) > 0 AND 10 DIV (id-2) < 100) FROM range(3)",
    )
    yield (
        "c_cr4_opus_cse_cast",
        "SELECT id = 1 OR (CAST(s AS INT) > 0 AND CAST(s AS INT) < 9) FROM (SELECT id, IF(id=1, 'x', '1') s FROM range(2))",
    )
    yield (
        "c_cr4_opus_cse_cast_filter",
        "SELECT id FROM (SELECT id, IF(id=1, 'x', '1') s FROM range(2)) WHERE id = 1 OR (CAST(s AS INT) > 0 AND CAST(s AS INT) < 9)",
    )
    yield "c_cr4_opus_cse_between_proj", "SELECT id <> 2 AND (10 DIV (id-2)) BETWEEN -100 AND 100 FROM range(3)"
    yield (
        "c_cr4_opus_cse_between_filter_or",
        "SELECT id FROM range(3) WHERE id = 2 OR (10 DIV (id-2)) BETWEEN -100 AND 100",
    )
    yield (
        "c_cr4_opus_cse_between_df",
        lambda s: s.range(3).select(((F.col("id") != 2) & F.expr("10 div (id-2)").between(-100, 100)).alias("x")),
    )
    yield "c_cr4_opus_cse_legacy_off", "SELECT id <> 2 AND 10 DIV (id-2) > -100 AND 10 DIV (id-2) < 100 FROM range(3)"
    yield "c_cr4_opus_between_name", "SELECT id BETWEEN 1 AND 2, id NOT BETWEEN 1 AND 2 FROM range(3)"
    yield "c_cr4_opus_between_name_df", lambda s: s.range(3).select(F.col("id").between(1, 2))
    yield "c_cr4_offset_first", "SELECT id FROM range(10) OFFSET 2 LIMIT 3"
    yield "c_cr4_offset_first_sort", "SELECT id FROM range(5000) ORDER BY id % 3 OFFSET 1660 LIMIT 20"
    yield "c_cr4_expansion", "SELECT '" + "x" * 1_048_576 + "' AS x FROM range(0)"
    yield "c_cr4_btw_mixed_lo", "SELECT 9007199254740992 BETWEEN 9007199254740993 AND 1e20"
    yield "c_cr4_btw_mixed_hi", "SELECT 9007199254740993 BETWEEN 0e0 AND 9007199254740992"
    yield "c_cr4_btw_fold", "SELECT id FROM range(3) WHERE 10 DIV id > 0 AND 1 BETWEEN 2 AND 3"
    yield "c_cr4_btw_fold_true", "SELECT id FROM range(3) WHERE 10 DIV id > 0 OR 2 BETWEEN 1 AND 3"
    yield "c_cr4_btw_bounds", "SELECT id BETWEEN 1 AND 2, id NOT BETWEEN 1 AND 2 FROM range(4)"
    yield "c_cr4_btw_skip", "SELECT id BETWEEN 3 AND 10 DIV id FROM range(3)"
    yield "c_cr4_btw_null", "SELECT CAST(NULL AS BIGINT) BETWEEN 3 AND 10 DIV id FROM range(3)"
    yield "c_cr4_unary_string", "SELECT +'1', +NULL"
    yield "c_cr4_explicit_default", configured("optimizer.maxIterations", "100", "SELECT id FROM range(2)")
    yield (
        "c_cr4_case_guard",
        "SELECT CASE WHEN id=0 THEN 0 WHEN 10 DIV id>1 THEN 10 DIV id ELSE 1 DIV (id-2) END FROM range(5)",
    )
    yield "c_cr4_coalesce_guard", "SELECT coalesce(IF(id=0,0,NULL), IF(id=1,1,NULL), 10 DIV id, 1 DIV 0) FROM range(3)"
    yield "c_cr4_btw_single", "SELECT id FROM range(100) WHERE rand() BETWEEN 0.9 AND 0.1"
    yield "c_cr4_nested_shared", "SELECT IF(id=0, 0, 10 DIV id), IF(id=0,1,10 DIV id) FROM range(3)"
    yield (
        "c_cr4_iterations",
        configured("optimizer.maxIterations", "2", "SELECT IF(id=0, 0, x) FROM (SELECT id, 1 DIV id x FROM range(3))"),
    )
    yield "c_cr4_min_double", "SELECT 1e-323"
    yield "c_cr4_plus_string", "SELECT +'s'"
    yield "c_cr4_plus_bool", "SELECT +true"
    yield "c_cr4_nested", "SELECT CASE WHEN id=2 THEN 3 ELSE CASE WHEN 1 DIV id=0 THEN 1 ELSE 1 END END FROM range(3)"
    yield "c_cr4_coalesce", "SELECT coalesce(NULL, IF(id=1, NULL, id), id+2, 1 DIV id) FROM range(3)"
    yield "c_cr4_dec_coalesce", "SELECT coalesce(IF(id=0, CAST(1 AS DECIMAL(35,0)), NULL), 0.1234) FROM range(2)"
    yield "c_cr4_df_coalesce", lambda s: s.range(3).select(F.coalesce(F.lit(None), F.col("id"), F.expr("10 div id")))
    yield "c_cr4_cse_control", f"SELECT id+{M},1 DIV (id-1) FROM range(1,2)"
    yield "c_cr4_outer_offset", "SELECT 1 DIV 0 FROM (SELECT id FROM range(3) OFFSET 3)"
    yield "c_cr4_direct_limit", "SELECT 10 DIV id FROM range(5) LIMIT 1 OFFSET 1"
    yield "c_cr4_df_lazy", lambda s: ldf(s).offset(1).withColumn("x", F.expr("10 div a")).select(F.expr("IF(a=0,0,x)"))
    yield "c_cr4_df_drop", lambda s: ldf(s).offset(1).withColumn("x", F.expr("10 div a")).drop("x")
    yield "c_cr4_binary", "SELECT X'41'"
    yield "c_cr4_binary_df", lambda s: s.range(1).select(F.lit(b"x"))
    yield "c_cr4_arity_zero", "SELECT coalesce()"
    yield "c_cr4_agg", "SELECT sum(id) FROM range(2)"
    yield "c_cr4_generator", "SELECT explode(id) FROM range(2)"
    yield "c_cr4_window", "SELECT row_number() FROM range(2)"
    for name, (_, _, cut, _) in peers():
        yield name, cut


def peers():
    # Return the key, offset and both queries. Run both forms on Goose and both Spark masters.
    for name, (key, offset, limit, sql, df) in ties().items():
        suffix = f" LIMIT {limit}" if limit else ""
        if offset:
            suffix += f" OFFSET {offset}"
        yield_sql = sql + suffix

        def yield_df(s, f=df, o=offset, k=limit):
            frame = f(s)
            if o:
                frame = frame.offset(o)
            return frame.limit(k) if k else frame

        yield "c_cr4_tie_" + name, (key, offset, yield_sql, sql)
        yield "c_cr4_tie_df_" + name, (key, offset, yield_df if suffix else df, df)


def modulo(n):
    return lambda row: row[0] % n


def ties():
    # Keep key functions importable by the standard-library comparison script.
    def expr(sql):
        from pyspark.sql.connect import functions as F

        return F.expr(sql)

    return {
        "limit": (
            modulo(2),
            0,
            3,
            "SELECT id FROM range(10) ORDER BY id % 2",
            lambda s: s.range(10).orderBy(expr("id") % 2),
        ),
        "values": (
            modulo(2),
            0,
            2,
            "SELECT a FROM VALUES (1),(2),(3),(4),(5),(6) t(a) ORDER BY a % 2",
            lambda s: s.createDataFrame([(i,) for i in range(1, 7)], "a int").orderBy(expr("a") % 2),
        ),
        "null": (
            lambda r: None if r[0] % 2 == 0 else 1,
            0,
            None,
            "SELECT id FROM range(6) ORDER BY IF(id % 2 = 0, NULL, 1) NULLS LAST",
            lambda s: s.range(6).orderBy(expr("IF(id%2=0,NULL,1)").asc_nulls_last()),
        ),
        "both": (
            modulo(3),
            2,
            5,
            "SELECT id FROM range(20) ORDER BY id % 3",
            lambda s: s.range(20).orderBy(expr("id") % 3),
        ),
        "edges": (
            modulo(3),
            2,
            5,
            "SELECT id FROM range(9) ORDER BY id % 3",
            lambda s: s.range(9).orderBy(expr("id") % 3),
        ),
        "full": (
            modulo(3),
            0,
            None,
            "SELECT id FROM range(20) ORDER BY id % 3",
            lambda s: s.range(20).orderBy(expr("id") % 3),
        ),
        "desc": (
            lambda row: -(row[0] % 3),
            0,
            7,
            "SELECT id FROM range(20) ORDER BY id % 3 DESC",
            lambda s: s.range(20).orderBy((expr("id") % 3).desc()),
        ),
        "large": (
            modulo(7),
            0,
            12,
            "SELECT id FROM range(1000) ORDER BY id % 7",
            lambda s: s.range(1000).orderBy(expr("id") % 7),
        ),
        "double": (
            lambda row: -(row[0] % 2),
            0,
            None,
            "SELECT id FROM range(12) ORDER BY CAST(id % 2 AS DOUBLE) DESC",
            lambda s: s.range(12).orderBy((expr("id") % 2).cast("double").desc()),
        ),
        "zero": (
            lambda r: 0,
            0,
            None,
            "SELECT id FROM range(6) ORDER BY IF(id % 2 = 0, CAST('-0' AS DOUBLE), 0.0E0)",
            lambda s: s.range(6).orderBy(expr("IF(id%2=0,CAST('-0' AS DOUBLE),0.0E0)")),
        ),
        "nan": (
            lambda r: 0,
            0,
            None,
            "SELECT id FROM range(6) ORDER BY IF(id % 2 = 0, CAST('NaN' AS DOUBLE), CAST('-NaN' AS DOUBLE))",
            lambda s: s.range(6).orderBy(expr("IF(id%2=0,CAST('NaN' AS DOUBLE),CAST('-NaN' AS DOUBLE))")),
        ),
        "limit5": (
            modulo(3),
            0,
            5,
            "SELECT id FROM range(20) ORDER BY id % 3",
            lambda s: s.range(20).orderBy(expr("id") % 3),
        ),
        "nested": (
            modulo(3),
            0,
            30,
            "SELECT id FROM (SELECT id FROM range(5000) ORDER BY id % 3)",
            lambda s: s.range(5000).orderBy(expr("id") % 3).select("id"),
        ),
        "all": (
            lambda r: 0,
            0,
            None,
            f"SELECT id FROM range(3) ORDER BY (id + {M}) * 0",
            lambda s: s.range(3).orderBy(expr(f"(id + {M}) * 0")),
        ),
    }


# Explicit witnesses and controls. Prefixes are never evidence.
CSE = {
    "c_cr6_hidden_0300",
    "c_cr6_w_0056",
    "c_cr6_w_0068",
    "c_cr6_w_0080",
    "c_cr6_w_0116",
    "c_cr6_w_0203",
    "c_cr6_w_0215",
    "c_cr6_w_0227",
    "c_cr6_w_0263",
    "c_cr6_w_0938",
    "c_cr6_w_0950",
    "c_cr6_w_0962",
    "c_cr6_w_0998",
    "c_cr6_w_1085",
    "c_cr6_w_1097",
    "c_cr6_w_1109",
    "c_cr6_w_1145",
    "c_cr6_fable_o_77",
    "c_cr6_focused_0035",
    "c_cr6_opus_w_df_between_filter_local",
    "c_cr6_opus_w_df_between_guard",
    "c_cr6_opus_w_df_between_sort_local",
    "c_cr6_opus_w_local_late_filter",
    "c_cr6_opus_w_local_sort_then_filter",
    "c_cr6_w_0008",
    "c_cr6_w_0014",
    "c_cr6_w_0020",
    "c_cr6_w_0092",
    "c_cr6_w_0155",
    "c_cr6_w_0161",
    "c_cr6_w_0167",
    "c_cr6_w_0239",
    "c_cr6_w_0890",
    "c_cr6_w_0896",
    "c_cr6_w_0902",
    "c_cr6_w_0974",
    "c_cr6_w_1037",
    "c_cr6_w_1043",
    "c_cr6_w_1049",
    "c_cr6_w_1121",
    "c_cr6_width_0009",
    "c_cr6_width_0057",
    "c_cr6_width_0105",
    "c_gen_filter_0243",
    "c_gen_filter_0255",
    "c_gen_filter_0259",
    "c_gen_filter_0271",
    "c_gen_filter_0275",
    "c_gen_filter_0287",
    "c_gen_filter_0291",
    "c_gen_filter_0303",
    "c_gen_filter_0307",
    "c_gen_filter_0319",
    "c_cr4_effects_013",
    "c_cr4_effects_136",
    "c_cr4_effects_137",
    "c_cr4_effects_138",
    "c_cr4_effects_139",
    "c_cr4_effects_144",
    "c_cr4_effects_145",
    "c_cr4_effects_146",
    "c_cr4_effects_147",
    "c_cr4_effects_148",
    "c_cr4_effects_149",
    "c_cr4_effects_150",
    "c_cr4_effects_151",
    "c_cr4_effects_152",
    "c_cr4_effects_154",
    "c_cr4_effects_155",
    "c_cr4_effects_164",
    "c_cr4_effects_166",
    "c_cr4_effects_167",
    "c_cr4_effects_168",
    "c_cr4_effects_169",
    "c_cr4_effects_170",
    "c_cr4_effects_171",
    "c_cr4_opus_cse_and_df",
    "c_cr4_opus_cse_and_div",
    "c_cr4_opus_cse_and_div_filter",
    "c_cr4_opus_cse_and_filter",
    "c_cr4_opus_cse_and_filter2",
    "c_cr4_opus_cse_and_proj",
    "c_cr4_opus_cse_and_proj2",
    "c_cr4_opus_cse_and_proj_lazy_sub",
    "c_cr4_opus_cse_and_two_cols",
    "c_cr4_opus_cse_between_df",
    "c_cr4_opus_cse_between_filter_or",
    "c_cr4_opus_cse_between_proj",
    "c_cr4_opus_cse_case",
    "c_cr4_opus_cse_case_all_branches",
    "c_cr4_opus_cse_cast",
    "c_cr4_opus_cse_cast_filter",
    "c_cr4_opus_cse_coalesce",
    "c_cr4_opus_cse_coalesce_first",
    "c_cr4_opus_cse_cols_div",
    "c_cr4_opus_cse_cols_div2",
    "c_cr4_opus_cse_div_priority",
    "c_cr4_opus_cse_filter_two_conj",
    "c_cr4_opus_cse_filter_two_conj_or",
    "c_cr4_opus_cse_if_branches",
    "c_cr4_opus_cse_if_cond_first",
    "c_cr4_opus_cse_lazy_if",
    "c_cr4_opus_cse_lazy_proj",
    "c_cr4_opus_cse_lazy_proj_one",
    "c_cr4_opus_cse_legacy_off",
    "c_cr4_opus_cse_nested_and_if",
    "c_cr4_opus_cse_or_proj",
    "c_cr4_opus_cse_proj_cond_guard",
    "c_cr4_opus_cse_proj_cond_guard_one",
    "c_cr4_opus_m_two_cols",
    "c_cr4_opus_m_two_cols2",
    "c_cr4_opus_m_two_cols3",
    "c_cr4_unfused_cse_and_df",
    "c_cr4_unfused_cse_and_div",
    "c_cr4_unfused_cse_and_div_filter",
    "c_cr4_unfused_cse_and_filter",
    "c_cr4_unfused_cse_and_filter2",
    "c_cr4_unfused_cse_and_proj",
    "c_cr4_unfused_cse_and_proj2",
    "c_cr4_unfused_cse_and_proj_lazy_sub",
    "c_cr4_unfused_cse_and_two_cols",
    "c_cr4_unfused_cse_case",
    "c_cr4_unfused_cse_coalesce",
    "c_cr4_unfused_cse_cols_div",
    "c_cr4_unfused_cse_cols_div2",
    "c_cr4_unfused_cse_div_priority",
    "c_cr4_unfused_cse_if_branches",
    "c_cr4_unfused_cse_if_cond_first",
    "c_cr4_unfused_cse_or_proj",
    "c_cr5_exprs_122",
    "c_cr5_fable_k0_24",
    "c_cr5_fable_k1_17",
    "c_cr5_fable_k1_24",
    "c_cr5_fable_k12_24",
    "c_cr5_opus_filter_btw_local_off",
    "c_cr5_opus_cse_cross_proj_offset",
    "c_cr5_opus_cse_limit1",
}


def cse_probe(name):
    return name in CSE

# A single projection over the one-element range admits exactly one input
# row. Subqueries and other sources need their own proof.
def one_row(query):
    return isinstance(query, str) and re.fullmatch(
        r"SELECT (?:(?!\b(?:SELECT|FROM)\b).)+ FROM range\(1,2\)", query, re.I
    ) is not None
