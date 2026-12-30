"""Round-five differences and controls. Codex suffixes use original file line numbers."""


def cases():
    from pyspark.sql.connect import functions as F
    from review3 import configured

    yield (
        "c_cr6_shape_0081",
        "SELECT id FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id,10 DIV (id-0) BETWEEN 0 AND 8 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0085",
        "SELECT id FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id DESC,10 DIV (id-0) BETWEEN 0 AND 8 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0087",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id+1,x LIMIT 2)",
    )
    yield (
        "c_cr6_shape_0088",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id+1,x)",
    )
    yield (
        "c_cr6_shape_0089",
        "SELECT id FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id+1,10 DIV (id-0) BETWEEN 0 AND 8 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0091",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id%2,id,x LIMIT 2)",
    )
    yield (
        "c_cr6_shape_0092",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id%2,id,x)",
    )
    yield (
        "c_cr6_shape_0093",
        "SELECT id FROM (SELECT id FROM range(9) OFFSET 1) ORDER BY id%2,id,10 DIV (id-0) BETWEEN 0 AND 8 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0122",
        "SELECT id FROM VALUES (0),(1),(2),(3),(4),(5),(6),(7) t(id) WHERE id=0 ORDER BY 10 DIV (id-0),id",
    )
    yield (
        "c_cr6_shape_0124",
        "SELECT id FROM VALUES (0),(1),(2),(3),(4),(5),(6),(7) t(id) WHERE id<1 ORDER BY 10 DIV (id-0),id",
    )
    yield (
        "c_cr6_shape_0130",
        "SELECT id FROM VALUES (0),(1),(2),(3),(4),(5),(6),(7) t(id) WHERE id=0 OR id=0 ORDER BY 10 DIV (id-0),id",
    )
    yield (
        "c_cr6_shape_0518",
        "SELECT id FROM VALUES (0),(1),(2),(3),(4),(5),(6),(7) t(id) WHERE id=4 AND id>0 ORDER BY 10 DIV (id-4),id",
    )
    yield (
        "c_cr6_shape_0764",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_0765",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0766",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_0768",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id OFFSET 1) WHERE id=0 OR x>0",
    )
    yield (
        "c_cr6_shape_0769",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_0778",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_0779",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0780",
        "SELECT IF(id=0,0,x) z FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id+0 OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_0782",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id=0 OR x>0",
    )
    yield (
        "c_cr6_shape_0783",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_0932",
        "SELECT IF(id=1,0,x) z FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_0933",
        "SELECT IF(id=1,0,x) z FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0934",
        "SELECT IF(id=1,0,x) z FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_0937",
        "SELECT x FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_0946",
        "SELECT IF(id=1,0,x) z FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_0947",
        "SELECT IF(id=1,0,x) z FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_0948",
        "SELECT IF(id=1,0,x) z FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id+0 OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_0951",
        "SELECT x FROM (SELECT id,10 DIV (id-1) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_1100",
        "SELECT IF(id=2,0,x) z FROM (SELECT id,10 DIV (id-2) x FROM range(7) ORDER BY id OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_1101",
        "SELECT IF(id=2,0,x) z FROM (SELECT id,10 DIV (id-2) x FROM range(7) ORDER BY id OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_1102",
        "SELECT IF(id=2,0,x) z FROM (SELECT id,10 DIV (id-2) x FROM range(7) ORDER BY id OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_1114",
        "SELECT IF(id=2,0,x) z FROM (SELECT id,10 DIV (id-2) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_1115",
        "SELECT IF(id=2,0,x) z FROM (SELECT id,10 DIV (id-2) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_1116",
        "SELECT IF(id=2,0,x) z FROM (SELECT id,10 DIV (id-2) x FROM range(7) ORDER BY id+0 OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_1268",
        "SELECT IF(id=3,0,x) z FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_1269",
        "SELECT IF(id=3,0,x) z FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_1270",
        "SELECT IF(id=3,0,x) z FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_1273",
        "SELECT x FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_1282",
        "SELECT IF(id=3,0,x) z FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_1283",
        "SELECT IF(id=3,0,x) z FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_1284",
        "SELECT IF(id=3,0,x) z FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id+0 OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_1287",
        "SELECT x FROM (SELECT id,10 DIV (id-3) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_1436",
        "SELECT IF(id=5,0,x) z FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_1437",
        "SELECT IF(id=5,0,x) z FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_1438",
        "SELECT IF(id=5,0,x) z FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_1441",
        "SELECT x FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield (
        "c_cr6_shape_1450",
        "SELECT IF(id=5,0,x) z FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id<>1",
    )
    yield (
        "c_cr6_shape_1451",
        "SELECT IF(id=5,0,x) z FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id <> 0 LIMIT 2",
    )
    yield (
        "c_cr6_shape_1452",
        "SELECT IF(id=5,0,x) z FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id+0 OFFSET 1) ORDER BY id DESC LIMIT 2",
    )
    yield (
        "c_cr6_shape_1455",
        "SELECT x FROM (SELECT id,10 DIV (id-5) x FROM range(7) ORDER BY id+0 OFFSET 1) WHERE id=2 LIMIT 1",
    )
    yield "c_cr6_sql_0001", "SELECT offset+1 z FROM (SELECT id AS `offset` FROM range(3)) LIMIT 1"
    yield "c_cr6_sql_0133", "SELECT \u03b1+1 z FROM (SELECT id AS `\u03b1` FROM range(3)) LIMIT 1"
    yield "c_cr6_sql_0134", "SELECT \u03b1 FROM (SELECT id AS `\u03b1` FROM range(3)) ORDER BY \u03b1 DESC LIMIT 2"
    yield "c_cr6_sql_0135", "SELECT id AS \u03b1 FROM range(1)"
    yield "c_cr6_sql_0139", "SELECT \u79ef\u5206+1 z FROM (SELECT id AS `\u79ef\u5206` FROM range(3)) LIMIT 1"
    yield (
        "c_cr6_sql_0140",
        "SELECT \u79ef\u5206 FROM (SELECT id AS `\u79ef\u5206` FROM range(3)) ORDER BY \u79ef\u5206 DESC LIMIT 2",
    )
    yield "c_cr6_sql_0141", "SELECT id AS \u79ef\u5206 FROM range(1)"
    yield "c_cr6_sql_0154", "SELECT 1.1L"
    yield "c_cr6_sql_0155", "SELECT 0.1L"
    yield "c_cr6_sql_0192", "SELECT .5._x"
    yield "c_cr6_sql_0253", "SELECT 1 /*"
    yield "c_cr6_sql_0265", "SELECT id FROM range(2) OFFSET 1 ROWS"
    yield "c_cr6_sql_0266", "SELECT id FROM range(4) LIMIT 2 OFFSET 1 ROW"
    yield "c_cr6_sql_0272", "SELECT 1 AS x, 2 AS x ORDER BY x"
    yield "c_cr6_sql_0274", "SELECT CASE /*abc*/ END"
    yield "c_cr6_sql_0347", "SELECT DATE '2020'"
    yield "c_cr6_sql_0348", "SELECT TIMESTAMP '2020'"
    yield "c_cr6_sql_0349", "SELECT TIMESTAMP_NTZ '2020'"
    yield "c_cr6_sql_0350", "SELECT TIMESTAMP_LTZ '2020'"
    yield "c_cr6_sql_0351", "SELECT DATE '2020-01'"
    yield "c_cr6_sql_0352", "SELECT TIMESTAMP '2020-01'"
    yield "c_cr6_sql_0353", "SELECT TIMESTAMP_NTZ '2020-01'"
    yield "c_cr6_sql_0354", "SELECT TIMESTAMP_LTZ '2020-01'"
    yield "c_cr6_sql_0356", "SELECT TIMESTAMP '2020-1-1'"
    yield "c_cr6_sql_0357", "SELECT TIMESTAMP_NTZ '2020-1-1'"
    yield "c_cr6_sql_0358", "SELECT TIMESTAMP_LTZ '2020-1-1'"
    yield "c_cr6_sql_0362", "SELECT TIMESTAMP_LTZ '2020-01-01'"
    yield "c_cr6_sql_0366", "SELECT TIMESTAMP_LTZ '2020-01-01Z'"
    yield "c_cr6_sql_0368", "SELECT TIMESTAMP '2020-01-01 10:20:30.456789111'"
    yield "c_cr6_sql_0370", "SELECT TIMESTAMP_LTZ '2020-01-01 10:20:30.456789111'"
    yield "c_cr6_sql_0374", "SELECT TIMESTAMP_LTZ '2020-01-01+12:00'"
    yield "c_cr6_sql_0378", "SELECT TIMESTAMP_LTZ '2020-01-01 10:20:30Z'"
    yield "c_cr6_sql_0382", "SELECT TIMESTAMP_LTZ '2020-01-01 00:00:00-07:00'"
    yield "c_cr6_sql_0386", "SELECT TIMESTAMP_LTZ '2020-01-01T01:02:03+07:00'"
    yield "c_cr6_sql_0387", "SELECT DATE '2020-01-01 09:31:21 UTC'"
    yield "c_cr6_sql_0388", "SELECT TIMESTAMP '2020-01-01 09:31:21 UTC'"
    yield "c_cr6_sql_0389", "SELECT TIMESTAMP_NTZ '2020-01-01 09:31:21 UTC'"
    yield "c_cr6_sql_0390", "SELECT TIMESTAMP_LTZ '2020-01-01 09:31:21 UTC'"
    yield "c_cr6_sql_0391", "SELECT DATE '2020-01-01 01:02:03 America/Los_Angeles'"
    yield "c_cr6_sql_0392", "SELECT TIMESTAMP '2020-01-01 01:02:03 America/Los_Angeles'"
    yield "c_cr6_sql_0393", "SELECT TIMESTAMP_NTZ '2020-01-01 01:02:03 America/Los_Angeles'"
    yield "c_cr6_sql_0394", "SELECT TIMESTAMP_LTZ '2020-01-01 01:02:03 America/Los_Angeles'"
    yield "c_cr6_sql_0396", "SELECT TIMESTAMP '1999-12-31T23:59:59.9999999Z'"
    yield "c_cr6_sql_0398", "SELECT TIMESTAMP_LTZ '1999-12-31T23:59:59.9999999Z'"
    yield "c_cr6_sql_0402", "SELECT TIMESTAMP_LTZ '2020-02-30'"
    yield "c_cr6_sql_0404", "SELECT TIMESTAMP ' 2020-01-01 '"
    yield "c_cr6_sql_0405", "SELECT TIMESTAMP_NTZ ' 2020-01-01 '"
    yield "c_cr6_sql_0406", "SELECT TIMESTAMP_LTZ ' 2020-01-01 '"
    yield "c_cr6_sql_0410", "SELECT TIMESTAMP_LTZ '2020-01-01xyz'"
    yield "c_cr6_w_0049", "SELECT (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12) z FROM range(5)"
    yield "c_cr6_w_0050", "SELECT id FROM range(5) WHERE (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)"
    yield (
        "c_cr6_w_0051",
        "SELECT id FROM range(5) ORDER BY (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield "c_cr6_w_0055", "SELECT (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)) z FROM range(5)"
    yield (
        "c_cr6_w_0056",
        "SELECT id FROM range(5) WHERE (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12))",
    )
    yield (
        "c_cr6_w_0057",
        "SELECT id FROM range(5) ORDER BY (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)),id LIMIT 2",
    )
    yield "c_cr6_w_0061", "SELECT (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true z FROM range(5)"
    yield "c_cr6_w_0062", "SELECT id FROM range(5) WHERE (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true"
    yield (
        "c_cr6_w_0063",
        "SELECT id FROM range(5) ORDER BY (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true,id LIMIT 2",
    )
    yield "c_cr6_w_0067", "SELECT (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true) z FROM range(5)"
    yield (
        "c_cr6_w_0068",
        "SELECT id FROM range(5) WHERE (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true)",
    )
    yield (
        "c_cr6_w_0069",
        "SELECT id FROM range(5) ORDER BY (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0073",
        "SELECT (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true z FROM range(5)",
    )
    yield (
        "c_cr6_w_0074",
        "SELECT id FROM range(5) WHERE (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true",
    )
    yield (
        "c_cr6_w_0075",
        "SELECT id FROM range(5) ORDER BY (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0079",
        "SELECT (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true) z FROM range(5)",
    )
    yield (
        "c_cr6_w_0080",
        "SELECT id FROM range(5) WHERE (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true)",
    )
    yield (
        "c_cr6_w_0081",
        "SELECT id FROM range(5) ORDER BY (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0109",
        "SELECT IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4) z FROM range(5)",
    )
    yield (
        "c_cr6_w_0110",
        "SELECT id FROM range(5) WHERE IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)",
    )
    yield (
        "c_cr6_w_0111",
        "SELECT id FROM range(5) ORDER BY IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0115",
        "SELECT (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)) z FROM range(5)",
    )
    yield (
        "c_cr6_w_0116",
        "SELECT id FROM range(5) WHERE (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4))",
    )
    yield (
        "c_cr6_w_0117",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0121",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id",
    )
    yield (
        "c_cr6_w_0122",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3)",
    )
    yield (
        "c_cr6_w_0124",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0125",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) LIMIT 2",
    )
    yield (
        "c_cr6_w_0127",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0128",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) OFFSET 1",
    )
    yield (
        "c_cr6_w_0130",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0131",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0133",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0134",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0136",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0137",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0139",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0140",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0142",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0143",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0145",
        "SELECT id FROM range(5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0146",
        "SELECT id FROM range(5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield "c_cr6_w_0196", "SELECT (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12) z FROM range(5)"
    yield "c_cr6_w_0197", "SELECT id FROM range(5) WHERE (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)"
    yield (
        "c_cr6_w_0198",
        "SELECT id FROM range(5) ORDER BY (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield "c_cr6_w_0202", "SELECT (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)) z FROM range(5)"
    yield (
        "c_cr6_w_0203",
        "SELECT id FROM range(5) WHERE (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12))",
    )
    yield (
        "c_cr6_w_0204",
        "SELECT id FROM range(5) ORDER BY (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)),id LIMIT 2",
    )
    yield "c_cr6_w_0208", "SELECT (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true z FROM range(5)"
    yield "c_cr6_w_0209", "SELECT id FROM range(5) WHERE (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true"
    yield (
        "c_cr6_w_0210",
        "SELECT id FROM range(5) ORDER BY (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true,id LIMIT 2",
    )
    yield "c_cr6_w_0214", "SELECT (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true) z FROM range(5)"
    yield (
        "c_cr6_w_0215",
        "SELECT id FROM range(5) WHERE (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true)",
    )
    yield (
        "c_cr6_w_0216",
        "SELECT id FROM range(5) ORDER BY (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0220",
        "SELECT (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true z FROM range(5)",
    )
    yield (
        "c_cr6_w_0221",
        "SELECT id FROM range(5) WHERE (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true",
    )
    yield (
        "c_cr6_w_0222",
        "SELECT id FROM range(5) ORDER BY (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0226",
        "SELECT (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true) z FROM range(5)",
    )
    yield (
        "c_cr6_w_0227",
        "SELECT id FROM range(5) WHERE (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true)",
    )
    yield (
        "c_cr6_w_0228",
        "SELECT id FROM range(5) ORDER BY (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0256",
        "SELECT IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4) z FROM range(5)",
    )
    yield (
        "c_cr6_w_0257",
        "SELECT id FROM range(5) WHERE IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)",
    )
    yield (
        "c_cr6_w_0258",
        "SELECT id FROM range(5) ORDER BY IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0262",
        "SELECT (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)) z FROM range(5)",
    )
    yield (
        "c_cr6_w_0263",
        "SELECT id FROM range(5) WHERE (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4))",
    )
    yield (
        "c_cr6_w_0264",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0268",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id",
    )
    yield (
        "c_cr6_w_0269",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3)",
    )
    yield (
        "c_cr6_w_0271",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0272",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) LIMIT 2",
    )
    yield (
        "c_cr6_w_0274",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0275",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) OFFSET 1",
    )
    yield (
        "c_cr6_w_0277",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0278",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0280",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0281",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0283",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0284",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0286",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0287",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0289",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0290",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0292",
        "SELECT id FROM range(5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0293",
        "SELECT id FROM range(5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0637",
        "SELECT (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0638",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0639",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0643",
        "SELECT (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0644",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12))",
    )
    yield (
        "c_cr6_w_0645",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0649",
        "SELECT (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0650",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true",
    )
    yield (
        "c_cr6_w_0651",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0655",
        "SELECT (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0656",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true)",
    )
    yield (
        "c_cr6_w_0657",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0661",
        "SELECT (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0662",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true",
    )
    yield (
        "c_cr6_w_0663",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0667",
        "SELECT (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0668",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true)",
    )
    yield (
        "c_cr6_w_0669",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0697",
        "SELECT IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0698",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)",
    )
    yield (
        "c_cr6_w_0699",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0703",
        "SELECT (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0704",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4))",
    )
    yield (
        "c_cr6_w_0705",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0709",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id",
    )
    yield (
        "c_cr6_w_0710",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3)",
    )
    yield (
        "c_cr6_w_0712",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0713",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) LIMIT 2",
    )
    yield (
        "c_cr6_w_0715",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0716",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) OFFSET 1",
    )
    yield (
        "c_cr6_w_0718",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0719",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0721",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0722",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0724",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0725",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0727",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0728",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0730",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0731",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0733",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0734",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0784",
        "SELECT (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0785",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0786",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0790",
        "SELECT (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0791",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12))",
    )
    yield (
        "c_cr6_w_0792",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0796",
        "SELECT (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0797",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true",
    )
    yield (
        "c_cr6_w_0798",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0802",
        "SELECT (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0803",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true)",
    )
    yield (
        "c_cr6_w_0804",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0808",
        "SELECT (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0809",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true",
    )
    yield (
        "c_cr6_w_0810",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0814",
        "SELECT (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0815",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true)",
    )
    yield (
        "c_cr6_w_0816",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0844",
        "SELECT IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0845",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)",
    )
    yield (
        "c_cr6_w_0846",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0850",
        "SELECT (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)) z FROM (SELECT id FROM range(6) LIMIT 5)",
    )
    yield (
        "c_cr6_w_0851",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4))",
    )
    yield (
        "c_cr6_w_0852",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0856",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id",
    )
    yield (
        "c_cr6_w_0857",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3)",
    )
    yield (
        "c_cr6_w_0859",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0860",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) LIMIT 2",
    )
    yield (
        "c_cr6_w_0862",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0863",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) OFFSET 1",
    )
    yield (
        "c_cr6_w_0865",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0866",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0868",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0869",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0871",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0872",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0874",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_0875",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0877",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0878",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_0880",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_0881",
        "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_0931",
        "SELECT (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0932",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_0933",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0937",
        "SELECT (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0938",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12))",
    )
    yield (
        "c_cr6_w_0939",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR ((id=0) BETWEEN false AND (10 DIV (id-0) BETWEEN 0 AND 12)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0943",
        "SELECT (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0944",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true",
    )
    yield (
        "c_cr6_w_0945",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0949",
        "SELECT (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0950",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true)",
    )
    yield (
        "c_cr6_w_0951",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR ((id=0) BETWEEN (10 DIV (id-0) BETWEEN 0 AND 12) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0955",
        "SELECT (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0956",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true",
    )
    yield (
        "c_cr6_w_0957",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_0961",
        "SELECT (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0962",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true)",
    )
    yield (
        "c_cr6_w_0963",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0991",
        "SELECT IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0992",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)",
    )
    yield (
        "c_cr6_w_0993",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4),id LIMIT 2",
    )
    yield (
        "c_cr6_w_0997",
        "SELECT (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_0998",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4))",
    )
    yield (
        "c_cr6_w_0999",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (IF((10 DIV (id-0) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1003",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id",
    )
    yield (
        "c_cr6_w_1004",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3)",
    )
    yield (
        "c_cr6_w_1006",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1007",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) LIMIT 2",
    )
    yield (
        "c_cr6_w_1009",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),id OFFSET 1",
    )
    yield (
        "c_cr6_w_1010",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3) OFFSET 1",
    )
    yield (
        "c_cr6_w_1012",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_1013",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_1015",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1016",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_1018",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_1019",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (CAST(IF(id=0,'bad','2') AS INT) BETWEEN -1 AND 3),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_1021",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_1022",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_1024",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1025",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_1027",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_1028",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12),(id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_1078",
        "SELECT (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1079",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_1080",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1084",
        "SELECT (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1085",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12))",
    )
    yield (
        "c_cr6_w_1086",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR ((id=2) BETWEEN false AND (10 DIV (id-2) BETWEEN 0 AND 12)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1090",
        "SELECT (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1091",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true",
    )
    yield (
        "c_cr6_w_1092",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_1096",
        "SELECT (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1097",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true)",
    )
    yield (
        "c_cr6_w_1098",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR ((id=2) BETWEEN (10 DIV (id-2) BETWEEN 0 AND 12) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1102",
        "SELECT (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1103",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true",
    )
    yield (
        "c_cr6_w_1104",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true,id LIMIT 2",
    )
    yield (
        "c_cr6_w_1108",
        "SELECT (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1109",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true)",
    )
    yield (
        "c_cr6_w_1110",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) AND true),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1138",
        "SELECT IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1139",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)",
    )
    yield (
        "c_cr6_w_1140",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1144",
        "SELECT (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)) z FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
    )
    yield (
        "c_cr6_w_1145",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4))",
    )
    yield (
        "c_cr6_w_1146",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (IF((10 DIV (id-2) BETWEEN 0 AND 12),1,2) BETWEEN 1 AND IF((CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),3,4)),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1150",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id",
    )
    yield (
        "c_cr6_w_1151",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3)",
    )
    yield (
        "c_cr6_w_1153",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1154",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) LIMIT 2",
    )
    yield (
        "c_cr6_w_1156",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),id OFFSET 1",
    )
    yield (
        "c_cr6_w_1157",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3) OFFSET 1",
    )
    yield (
        "c_cr6_w_1159",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_1160",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_1162",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1163",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_1165",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_1166",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (CAST(IF(id=2,'bad','2') AS INT) BETWEEN -1 AND 3),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield (
        "c_cr6_w_1168",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id",
    )
    yield (
        "c_cr6_w_1169",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)",
    )
    yield (
        "c_cr6_w_1171",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id LIMIT 2",
    )
    yield (
        "c_cr6_w_1172",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) LIMIT 2",
    )
    yield (
        "c_cr6_w_1174",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY (id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),id OFFSET 1",
    )
    yield (
        "c_cr6_w_1175",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) ORDER BY id,(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12),(id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12) OFFSET 1",
    )
    yield "c_cr6_focused_0001", "SELECT (id=0) BETWEEN false AND (id+1 BETWEEN 1 AND 2) AS b FROM range(3)"
    yield "c_cr6_focused_0004", "SELECT id FROM range(3) ORDER BY id+1 BETWEEN 1 AND 2,id+2 BETWEEN 2 AND 3,id"
    yield "c_cr6_focused_0005", "SELECT id FROM range(3) ORDER BY id+1 BETWEEN 1 AND 2,id+2 BETWEEN 2 AND 2,id"
    yield "c_cr6_focused_0006", "SELECT id FROM range(3) ORDER BY id, id+1 BETWEEN 1 AND 2,id+2 BETWEEN 2 AND 2 LIMIT 1"
    yield "c_cr6_focused_0008", "SELECT id FROM range(3) WHERE (id=0) BETWEEN false AND (id+1 BETWEEN 1 AND 2)"
    yield "c_cr6_focused_0009", "SELECT id FROM VALUES (0),(1) t(id) WHERE id=0 ORDER BY 1 DIV id"
    yield (
        "c_cr6_focused_0011",
        "SELECT id FROM (SELECT id FROM range(3) OFFSET 1) ORDER BY id,1 DIV id BETWEEN 0 AND 1 LIMIT 1",
    )
    yield "c_cr6_focused_0012", "SELECT x FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id OFFSET 1) WHERE id=1"
    yield "c_cr6_focused_0014", "SELECT x FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id OFFSET 1) WHERE id>0"
    yield (
        "c_cr6_focused_0015",
        "SELECT id FROM (SELECT id FROM range(3) OFFSET 1) ORDER BY id+1,1 DIV id BETWEEN 0 AND 1 LIMIT 1",
    )
    yield (
        "c_cr6_focused_0016",
        "SELECT id FROM (SELECT id FROM range(3) OFFSET 1) ORDER BY 1 DIV id BETWEEN 0 AND 1,id LIMIT 1",
    )
    yield "c_cr6_focused_0031", "SELECT offset+1 FROM (SELECT id AS offset FROM range(3)) LIMIT 1"
    yield "c_cr6_focused_0032", "SELECT TIMESTAMP '2000-01-01 00:00:00.1234567'"
    yield "c_cr6_focused_0033", "SELECT TIMESTAMP '2000-01-01 00:00:00.123456789'"
    yield (
        "c_cr6_focused_0036",
        lambda s: s.createDataFrame([(0,), (1,)], "id LONG").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_width_0001",
        configured(
            "codegen.maxFields", "1", "SELECT (id=0) BETWEEN false AND (id+1 BETWEEN 1 AND 2) AS b FROM range(3)"
        ),
    )
    yield (
        "c_cr6_width_0002",
        configured(
            "codegen.maxFields", "1", "SELECT id FROM range(3) ORDER BY id+1 BETWEEN 1 AND 2,id+2 BETWEEN 2 AND 2,id"
        ),
    )
    yield (
        "c_cr6_width_0029",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE id<>0 AND (1 DIV (id-0) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_width_0041",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) OFFSET 1) WHERE id=0 OR (1 DIV (id-0) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_width_0045",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) OFFSET 1) WHERE id<>0 AND (1 DIV (id-0) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_width_0077",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE id<>1 AND (1 DIV (id-1) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_width_0093",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) OFFSET 1) WHERE id<>1 AND (1 DIV (id-1) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_width_0125",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) LIMIT 5) WHERE id<>2 AND (1 DIV (id-2) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_width_0141",
        configured(
            "codegen.maxFields",
            "1",
            "SELECT id FROM (SELECT id FROM range(6) OFFSET 1) WHERE id<>2 AND (1 DIV (id-2) BETWEEN 0 AND 3)",
        ),
    )
    yield (
        "c_cr6_frame_0097",
        lambda s: s.createDataFrame([(j,) for j in [0, 1, 2]], "id INT").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0098",
        lambda s: s.createDataFrame([(j,) for j in [0, 1, 2]], "id INT").filter("id<=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0102",
        lambda s: s.createDataFrame([(j,) for j in [1, 2, 0]], "id INT").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0103",
        lambda s: s.createDataFrame([(j,) for j in [1, 2, 0]], "id INT").filter("id<=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0107",
        lambda s: s.createDataFrame([(j,) for j in [None, 0, 1]], "id INT").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0108",
        lambda s: s.createDataFrame([(j,) for j in [None, 0, 1]], "id INT").filter("id<=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0112",
        lambda s: s.createDataFrame([(j,) for j in [None, None, 0]], "id INT")
        .filter("id=0")
        .orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0113",
        lambda s: s.createDataFrame([(j,) for j in [None, None, 0]], "id INT")
        .filter("id<=0")
        .orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0115",
        lambda s: s.createDataFrame([(j,) for j in [None, None, 0]], "id INT")
        .filter("id IS NOT NULL")
        .orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0127",
        lambda s: s.createDataFrame([(j,) for j in [0, 1, 2]], "id LONG").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0128",
        lambda s: s.createDataFrame([(j,) for j in [0, 1, 2]], "id LONG").filter("id<=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0132",
        lambda s: s.createDataFrame([(j,) for j in [1, 2, 0]], "id LONG").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0133",
        lambda s: s.createDataFrame([(j,) for j in [1, 2, 0]], "id LONG").filter("id<=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0137",
        lambda s: s.createDataFrame([(j,) for j in [None, 0, 1]], "id LONG").filter("id=0").orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0138",
        lambda s: s.createDataFrame([(j,) for j in [None, 0, 1]], "id LONG")
        .filter("id<=0")
        .orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0142",
        lambda s: s.createDataFrame([(j,) for j in [None, None, 0]], "id LONG")
        .filter("id=0")
        .orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0143",
        lambda s: s.createDataFrame([(j,) for j in [None, None, 0]], "id LONG")
        .filter("id<=0")
        .orderBy(F.expr("1 DIV id")),
    )
    yield (
        "c_cr6_frame_0145",
        lambda s: s.createDataFrame([(j,) for j in [None, None, 0]], "id LONG")
        .filter("id IS NOT NULL")
        .orderBy(F.expr("1 DIV id")),
    )
    predicate = "id<>0 AND 1 DIV id BETWEEN 0 AND 3"
    shared = f"SELECT id FROM (SELECT id FROM range(3) LIMIT 2) WHERE {predicate}"
    for line, width in enumerate((1, 2, 3, 96, 97, 98, 99, 100), 2):
        if width >= 96:
            extra = "".join(f" AND id+{j} BETWEEN 0 AND 200" for j in range(1, width + 1))
            yield f"c_cr6_wide_{2 * line - 1:04}", shared + extra
        if width < 100:
            cols = ",".join(["id"] + [f"id+{j} x{j}" for j in range(1, width + 1)])
            yield f"c_cr6_wide_{2 * line:04}", f"SELECT * FROM (SELECT {cols} FROM range(3) LIMIT 2) WHERE {predicate}"
    cols = ",".join(["1 DIV id AS x"] + [f"id+{j} x{j}" for j in range(1, 99)])
    yield "c_cr6_wide_0019", f"SELECT * FROM (SELECT {cols} FROM range(3) ORDER BY id OFFSET 1) WHERE x1>1"
    yield "c_cr6_wide_0022", configured("codegen.maxFields", "1", shared)
    yield "c_cr6_hidden_0001", "SELECT x FROM (SELECT id x FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0002", "SELECT x FROM (SELECT id x FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0003", "SELECT x FROM (SELECT id x FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0009", "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0010", "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0012", "SELECT x FROM (SELECT id x FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0013", "SELECT x FROM (SELECT id x FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0014", "SELECT x FROM (SELECT id x FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0020", "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM range(4)) q) ORDER BY id DESC"
    yield "c_cr6_hidden_0021", "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM range(4)) q) ORDER BY x DESC"
    yield "c_cr6_hidden_0023", "SELECT x FROM (SELECT id+1 x FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0024", "SELECT x FROM (SELECT id+1 x FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0025", "SELECT x FROM (SELECT id+1 x FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0031", "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0032", "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0034", "SELECT x FROM (SELECT id+1 x FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0035", "SELECT x FROM (SELECT id+1 x FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0036", "SELECT x FROM (SELECT id+1 x FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0042", "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM range(4)) q) ORDER BY id DESC"
    yield "c_cr6_hidden_0043", "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM range(4)) q) ORDER BY x DESC"
    yield "c_cr6_hidden_0045", "SELECT x FROM (SELECT 0 x FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0046", "SELECT x FROM (SELECT 0 x FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0047", "SELECT x FROM (SELECT 0 x FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0053", "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0054", "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0056", "SELECT x FROM (SELECT 0 x FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0057", "SELECT x FROM (SELECT 0 x FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0058", "SELECT x FROM (SELECT 0 x FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0064", "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM range(4)) q) ORDER BY id DESC"
    yield "c_cr6_hidden_0065", "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM range(4)) q) ORDER BY x DESC"
    yield "c_cr6_hidden_0067", "SELECT x FROM (SELECT id x, id+1 y FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0068", "SELECT x FROM (SELECT id x, id+1 y FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0069", "SELECT x FROM (SELECT id x, id+1 y FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0075", "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0076", "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0078", "SELECT x FROM (SELECT id x, id+1 y FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0079", "SELECT x FROM (SELECT id x, id+1 y FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0080", "SELECT x FROM (SELECT id x, id+1 y FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0086",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM range(4)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0087",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM range(4)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0089", "SELECT x FROM (SELECT id+1 x, id y FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0090", "SELECT x FROM (SELECT id+1 x, id y FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0091", "SELECT x FROM (SELECT id+1 x, id y FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0097", "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0098", "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0100", "SELECT x FROM (SELECT id+1 x, id y FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0101", "SELECT x FROM (SELECT id+1 x, id y FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0102", "SELECT x FROM (SELECT id+1 x, id y FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0108",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM range(4)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0109",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM range(4)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0111", "SELECT x FROM (SELECT 1 DIV id x FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0112", "SELECT x FROM (SELECT 1 DIV id x FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0113", "SELECT x FROM (SELECT 1 DIV id x FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0119", "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0120", "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0122", "SELECT x FROM (SELECT 1 DIV id x FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0123", "SELECT x FROM (SELECT 1 DIV id x FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0124", "SELECT x FROM (SELECT 1 DIV id x FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0130", "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM range(4)) q) ORDER BY id DESC"
    yield "c_cr6_hidden_0131", "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM range(4)) q) ORDER BY x DESC"
    yield "c_cr6_hidden_0133", "SELECT x FROM (SELECT id x,1 DIV id y FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0134", "SELECT x FROM (SELECT id x,1 DIV id y FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0135", "SELECT x FROM (SELECT id x,1 DIV id y FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0141",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM range(4))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0142",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM range(4))) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0144", "SELECT x FROM (SELECT id x,1 DIV id y FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0145", "SELECT x FROM (SELECT id x,1 DIV id y FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0146", "SELECT x FROM (SELECT id x,1 DIV id y FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0152",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM range(4)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0153",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM range(4)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0155", "SELECT x FROM (SELECT id x,id y FROM range(4)) ORDER BY id DESC"
    yield "c_cr6_hidden_0156", "SELECT x FROM (SELECT id x,id y FROM range(4)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0157", "SELECT x FROM (SELECT id x,id y FROM range(4)) ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0163", "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM range(4))) ORDER BY id DESC"
    yield "c_cr6_hidden_0164", "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM range(4))) ORDER BY x DESC"
    yield "c_cr6_hidden_0166", "SELECT x FROM (SELECT id x,id y FROM range(4)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0167", "SELECT x FROM (SELECT id x,id y FROM range(4)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0168", "SELECT x FROM (SELECT id x,id y FROM range(4)) q ORDER BY id DESC LIMIT 1"
    yield "c_cr6_hidden_0174", "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM range(4)) q) ORDER BY id DESC"
    yield "c_cr6_hidden_0175", "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM range(4)) q) ORDER BY x DESC"
    yield "c_cr6_hidden_0244", "SELECT id AS x,id AS x FROM (SELECT id FROM range(4)) q ORDER BY x DESC LIMIT 2"
    yield "c_cr6_hidden_0247", "SELECT id AS x,id AS x FROM (SELECT id FROM range(4)) q ORDER BY x+1 DESC LIMIT 2"
    yield "c_cr6_hidden_0255", "SELECT id AS x,id+1 AS x FROM (SELECT id FROM range(4)) q ORDER BY x DESC LIMIT 2"
    yield "c_cr6_hidden_0258", "SELECT id AS x,id+1 AS x FROM (SELECT id FROM range(4)) q ORDER BY x+1 DESC LIMIT 2"
    yield "c_cr6_hidden_0265", "SELECT * FROM (SELECT id+1 x FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2,x"
    yield "c_cr6_hidden_0266", "SELECT * FROM (SELECT id+1 x FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2,x"
    yield "c_cr6_hidden_0267", "SELECT * FROM (SELECT id+1 x FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0268", "SELECT * FROM (SELECT id+1 x FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0269", "SELECT * FROM (SELECT id+1 x FROM range(4)) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0270", "SELECT * FROM (SELECT id+1 x FROM range(4) LIMIT 3) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0277", "SELECT * FROM (SELECT id,id+1 x FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2,x"
    yield "c_cr6_hidden_0278", "SELECT * FROM (SELECT id,id+1 x FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2,x"
    yield "c_cr6_hidden_0279", "SELECT * FROM (SELECT id,id+1 x FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0280", "SELECT * FROM (SELECT id,id+1 x FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0281", "SELECT * FROM (SELECT id,id+1 x FROM range(4)) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0282", "SELECT * FROM (SELECT id,id+1 x FROM range(4) LIMIT 3) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0283", "SELECT * FROM (SELECT id,id+1 x FROM range(4)) WHERE id+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0284", "SELECT * FROM (SELECT id,id+1 x FROM range(4) LIMIT 3) WHERE id+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0285", "SELECT * FROM (SELECT id,id+1 x FROM range(4)) WHERE id<>0 AND (id+1 BETWEEN 0 AND 2)"
    yield (
        "c_cr6_hidden_0286",
        "SELECT * FROM (SELECT id,id+1 x FROM range(4) LIMIT 3) WHERE id<>0 AND (id+1 BETWEEN 0 AND 2)",
    )
    yield (
        "c_cr6_hidden_0287",
        "SELECT * FROM (SELECT id,id+1 x FROM range(4)) WHERE id<>0 AND (1 DIV id BETWEEN 0 AND 2)",
    )
    yield (
        "c_cr6_hidden_0288",
        "SELECT * FROM (SELECT id,id+1 x FROM range(4) LIMIT 3) WHERE id<>0 AND (1 DIV id BETWEEN 0 AND 2)",
    )
    yield "c_cr6_hidden_0289", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2,x"
    yield (
        "c_cr6_hidden_0290",
        "SELECT * FROM (SELECT id,1 DIV id x FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2,x",
    )
    yield "c_cr6_hidden_0291", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0292", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0293", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4)) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0294", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4) LIMIT 3) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0295", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4)) WHERE id+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0296", "SELECT * FROM (SELECT id,1 DIV id x FROM range(4) LIMIT 3) WHERE id+1 BETWEEN 0 AND 2"
    yield (
        "c_cr6_hidden_0297",
        "SELECT * FROM (SELECT id,1 DIV id x FROM range(4)) WHERE id<>0 AND (id+1 BETWEEN 0 AND 2)",
    )
    yield (
        "c_cr6_hidden_0298",
        "SELECT * FROM (SELECT id,1 DIV id x FROM range(4) LIMIT 3) WHERE id<>0 AND (id+1 BETWEEN 0 AND 2)",
    )
    yield (
        "c_cr6_hidden_0299",
        "SELECT * FROM (SELECT id,1 DIV id x FROM range(4)) WHERE id<>0 AND (1 DIV id BETWEEN 0 AND 2)",
    )
    yield (
        "c_cr6_hidden_0300",
        "SELECT * FROM (SELECT id,1 DIV id x FROM range(4) LIMIT 3) WHERE id<>0 AND (1 DIV id BETWEEN 0 AND 2)",
    )
    yield "c_cr6_hidden_0301", "SELECT * FROM (SELECT id x, id+1 y FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2,x"
    yield (
        "c_cr6_hidden_0302",
        "SELECT * FROM (SELECT id x, id+1 y FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2,x",
    )
    yield "c_cr6_hidden_0303", "SELECT * FROM (SELECT id x, id+1 y FROM range(4)) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0304", "SELECT * FROM (SELECT id x, id+1 y FROM range(4) LIMIT 3) ORDER BY x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0305", "SELECT * FROM (SELECT id x, id+1 y FROM range(4)) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0306", "SELECT * FROM (SELECT id x, id+1 y FROM range(4) LIMIT 3) WHERE x+1 BETWEEN 0 AND 2"
    yield "c_cr6_hidden_0313", "SELECT x FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield "c_cr6_hidden_0314", "SELECT x FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0315", "SELECT x FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0321",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0322",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0324", "SELECT x FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0325", "SELECT x FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC"
    yield (
        "c_cr6_hidden_0326",
        "SELECT x FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0332",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0333",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0335", "SELECT x FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield "c_cr6_hidden_0336", "SELECT x FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC"
    yield (
        "c_cr6_hidden_0337",
        "SELECT x FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0343",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0344",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0346", "SELECT x FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0347", "SELECT x FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC"
    yield (
        "c_cr6_hidden_0348",
        "SELECT x FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0354",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0355",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0357", "SELECT x FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield "c_cr6_hidden_0358", "SELECT x FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC"
    yield "c_cr6_hidden_0359", "SELECT x FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0365",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0366",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0368", "SELECT x FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0369", "SELECT x FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC"
    yield "c_cr6_hidden_0370", "SELECT x FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1"
    yield (
        "c_cr6_hidden_0376",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0377",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 0 x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0379", "SELECT x FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield (
        "c_cr6_hidden_0380",
        "SELECT x FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0381",
        "SELECT x FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0387",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0388",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield (
        "c_cr6_hidden_0390",
        "SELECT x FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0391",
        "SELECT x FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0392",
        "SELECT x FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0398",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0399",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x, id+1 y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0401", "SELECT x FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield (
        "c_cr6_hidden_0402",
        "SELECT x FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0403",
        "SELECT x FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0409",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0410",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield (
        "c_cr6_hidden_0412",
        "SELECT x FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0413",
        "SELECT x FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0414",
        "SELECT x FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0420",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0421",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id+1 x, id y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0423", "SELECT x FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield "c_cr6_hidden_0424", "SELECT x FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC"
    yield (
        "c_cr6_hidden_0425",
        "SELECT x FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0431",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0432",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0434", "SELECT x FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC"
    yield (
        "c_cr6_hidden_0435",
        "SELECT x FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0436",
        "SELECT x FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0442",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0443",
        "SELECT y FROM (SELECT x AS y FROM (SELECT 1 DIV id x FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield (
        "c_cr6_hidden_0445",
        "SELECT x FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0446",
        "SELECT x FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0447",
        "SELECT x FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0453",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0454",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield (
        "c_cr6_hidden_0456",
        "SELECT x FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0457",
        "SELECT x FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC",
    )
    yield (
        "c_cr6_hidden_0458",
        "SELECT x FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0464",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0465",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,1 DIV id y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0467", "SELECT x FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC"
    yield "c_cr6_hidden_0468", "SELECT x FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY x,id DESC"
    yield (
        "c_cr6_hidden_0469",
        "SELECT x FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0475",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0476",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id))) ORDER BY x DESC",
    )
    yield "c_cr6_hidden_0478", "SELECT x FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC"
    yield "c_cr6_hidden_0479", "SELECT x FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x,id DESC"
    yield (
        "c_cr6_hidden_0480",
        "SELECT x FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr6_hidden_0486",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY id DESC",
    )
    yield (
        "c_cr6_hidden_0487",
        "SELECT y FROM (SELECT x AS y FROM (SELECT id x,id y FROM VALUES (0),(1),(2),(3) t(id)) q) ORDER BY x DESC",
    )
    yield (
        "c_cr6_hidden_0556",
        "SELECT id AS x,id AS x FROM (SELECT id FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x DESC LIMIT 2",
    )
    yield (
        "c_cr6_hidden_0559",
        "SELECT id AS x,id AS x FROM (SELECT id FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x+1 DESC LIMIT 2",
    )
    yield (
        "c_cr6_hidden_0567",
        "SELECT id AS x,id+1 AS x FROM (SELECT id FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x DESC LIMIT 2",
    )
    yield (
        "c_cr6_hidden_0570",
        "SELECT id AS x,id+1 AS x FROM (SELECT id FROM VALUES (0),(1),(2),(3) t(id)) q ORDER BY x+1 DESC LIMIT 2",
    )
    yield "c_cr6_values_0111", "SELECT * FROM VALUES (TRY_CAST((IF(false,'bad','1')) AS INT)) t(a)"
    yield "c_cr6_values_0112", "SELECT * FROM VALUES (TRY_CAST((IF(false,'bad','1')) AS INT)),(NULL) t(a)"
    yield "c_cr6_values_0117", "SELECT * FROM VALUES (TRY_CAST((IF(false,'bad','1')) AS TINYINT)) t(a)"
    yield "c_cr6_values_0118", "SELECT * FROM VALUES (TRY_CAST((IF(false,'bad','1')) AS TINYINT)),(NULL) t(a)"
    yield "c_cr6_num_0985", "SELECT pmod(-0.0001,2.0) AS z"
    yield "c_cr6_num_0989", "SELECT pmod(-0.0001,12.13) AS z"
    yield "c_cr6_rem_0001", "SELECT pmod(-0.1,2.0) z"
    yield "c_cr6_rem_0004", "SELECT pmod(-0.1,2.0) z FROM range(0)"
    yield "c_cr6_rem_0005", "SELECT id FROM range(3) WHERE pmod(-0.1,2.0)>0"
    yield "c_cr6_rem_0007", "SELECT pmod(-0.1,12.0) z"
    yield "c_cr6_rem_0010", "SELECT pmod(-0.1,12.0) z FROM range(0)"
    yield "c_cr6_rem_0011", "SELECT id FROM range(3) WHERE pmod(-0.1,12.0)>0"
    yield "c_cr6_rem_0013", "SELECT pmod(-0.1,1.9) z"
    yield "c_cr6_rem_0016", "SELECT pmod(-0.1,1.9) z FROM range(0)"
    yield "c_cr6_rem_0017", "SELECT id FROM range(3) WHERE pmod(-0.1,1.9)>0"
    yield "c_cr6_rem_0019", "SELECT pmod(-0.1,102.1) z"
    yield "c_cr6_rem_0022", "SELECT pmod(-0.1,102.1) z FROM range(0)"
    yield "c_cr6_rem_0023", "SELECT id FROM range(3) WHERE pmod(-0.1,102.1)>0"
    yield "c_cr6_rem_0031", "SELECT pmod(-0.0001,2.0) z"
    yield "c_cr6_rem_0034", "SELECT pmod(-0.0001,2.0) z FROM range(0)"
    yield "c_cr6_rem_0035", "SELECT id FROM range(3) WHERE pmod(-0.0001,2.0)>0"
    yield "c_cr6_rem_0037", "SELECT pmod(-0.0001,12.0) z"
    yield "c_cr6_rem_0040", "SELECT pmod(-0.0001,12.0) z FROM range(0)"
    yield "c_cr6_rem_0041", "SELECT id FROM range(3) WHERE pmod(-0.0001,12.0)>0"
    yield "c_cr6_rem_0043", "SELECT pmod(-0.0001,1.9) z"
    yield "c_cr6_rem_0046", "SELECT pmod(-0.0001,1.9) z FROM range(0)"
    yield "c_cr6_rem_0047", "SELECT id FROM range(3) WHERE pmod(-0.0001,1.9)>0"
    yield "c_cr6_rem_0049", "SELECT pmod(-0.0001,102.1) z"
    yield "c_cr6_rem_0052", "SELECT pmod(-0.0001,102.1) z FROM range(0)"
    yield "c_cr6_rem_0053", "SELECT id FROM range(3) WHERE pmod(-0.0001,102.1)>0"
    yield "c_cr6_rem_0067", "SELECT pmod(-1.1,12.0) z"
    yield "c_cr6_rem_0070", "SELECT pmod(-1.1,12.0) z FROM range(0)"
    yield "c_cr6_rem_0071", "SELECT id FROM range(3) WHERE pmod(-1.1,12.0)>0"
    yield "c_cr6_rem_0079", "SELECT pmod(-1.1,102.1) z"
    yield "c_cr6_rem_0082", "SELECT pmod(-1.1,102.1) z FROM range(0)"
    yield "c_cr6_rem_0083", "SELECT id FROM range(3) WHERE pmod(-1.1,102.1)>0"
    yield "c_cr6_rem_0109", "SELECT pmod(-9.9,102.1) z"
    yield "c_cr6_rem_0112", "SELECT pmod(-9.9,102.1) z FROM range(0)"
    yield "c_cr6_rem_0113", "SELECT id FROM range(3) WHERE pmod(-9.9,102.1)>0"
    yield "c_cr6_rem_0121", "SELECT pmod(-0.9,2.0) z"
    yield "c_cr6_rem_0124", "SELECT pmod(-0.9,2.0) z FROM range(0)"
    yield "c_cr6_rem_0125", "SELECT id FROM range(3) WHERE pmod(-0.9,2.0)>0"
    yield "c_cr6_rem_0127", "SELECT pmod(-0.9,12.0) z"
    yield "c_cr6_rem_0130", "SELECT pmod(-0.9,12.0) z FROM range(0)"
    yield "c_cr6_rem_0131", "SELECT id FROM range(3) WHERE pmod(-0.9,12.0)>0"
    yield "c_cr6_rem_0133", "SELECT pmod(-0.9,1.9) z"
    yield "c_cr6_rem_0136", "SELECT pmod(-0.9,1.9) z FROM range(0)"
    yield "c_cr6_rem_0137", "SELECT id FROM range(3) WHERE pmod(-0.9,1.9)>0"
    yield "c_cr6_rem_0139", "SELECT pmod(-0.9,102.1) z"
    yield "c_cr6_rem_0142", "SELECT pmod(-0.9,102.1) z FROM range(0)"
    yield "c_cr6_rem_0143", "SELECT id FROM range(3) WHERE pmod(-0.9,102.1)>0"
    yield "c_cr6_rem_0151", "SELECT pmod(-0.01,2.0) z"
    yield "c_cr6_rem_0154", "SELECT pmod(-0.01,2.0) z FROM range(0)"
    yield "c_cr6_rem_0155", "SELECT id FROM range(3) WHERE pmod(-0.01,2.0)>0"
    yield "c_cr6_rem_0157", "SELECT pmod(-0.01,12.0) z"
    yield "c_cr6_rem_0160", "SELECT pmod(-0.01,12.0) z FROM range(0)"
    yield "c_cr6_rem_0161", "SELECT id FROM range(3) WHERE pmod(-0.01,12.0)>0"
    yield "c_cr6_rem_0163", "SELECT pmod(-0.01,1.9) z"
    yield "c_cr6_rem_0166", "SELECT pmod(-0.01,1.9) z FROM range(0)"
    yield "c_cr6_rem_0167", "SELECT id FROM range(3) WHERE pmod(-0.01,1.9)>0"
    yield "c_cr6_rem_0169", "SELECT pmod(-0.01,102.1) z"
    yield "c_cr6_rem_0172", "SELECT pmod(-0.01,102.1) z FROM range(0)"
    yield "c_cr6_rem_0173", "SELECT id FROM range(3) WHERE pmod(-0.01,102.1)>0"
    yield "c_cr6_rem_0181", "SELECT pmod(-0.99,2.0) z"
    yield "c_cr6_rem_0184", "SELECT pmod(-0.99,2.0) z FROM range(0)"
    yield "c_cr6_rem_0185", "SELECT id FROM range(3) WHERE pmod(-0.99,2.0)>0"
    yield "c_cr6_rem_0187", "SELECT pmod(-0.99,12.0) z"
    yield "c_cr6_rem_0190", "SELECT pmod(-0.99,12.0) z FROM range(0)"
    yield "c_cr6_rem_0191", "SELECT id FROM range(3) WHERE pmod(-0.99,12.0)>0"
    yield "c_cr6_rem_0199", "SELECT pmod(-0.99,102.1) z"
    yield "c_cr6_rem_0202", "SELECT pmod(-0.99,102.1) z FROM range(0)"
    yield "c_cr6_rem_0203", "SELECT id FROM range(3) WHERE pmod(-0.99,102.1)>0"
    yield "c_cr6_rem_0213", "SELECT pmod(x,2.0) FROM VALUES (-0.1),(0.1) t(x)"
    yield "c_cr6_rem_0218", "SELECT pmod(x,2.0) FROM (SELECT IF(id=0,-0.1,0.1) x FROM range(3))"
    yield "c_cr6_rem_0223", "SELECT pmod(x,2.0) FROM (SELECT IF(id=0,-0.1,0.1) x FROM range(3) LIMIT 2)"
    yield "c_cr6_rem_0233", "SELECT pmod(x,2.0) FROM (SELECT IF(id=0,-0.0001,0.1) x FROM range(3))"
    yield "c_cr6_rem_0238", "SELECT pmod(x,2.0) FROM (SELECT IF(id=0,-0.0001,0.1) x FROM range(3) LIMIT 2)"
    yield "c_cr6_rem_0243", "SELECT pmod(x,2.0) FROM VALUES (-0.9),(0.1) t(x)"
    yield "c_cr6_rem_0248", "SELECT pmod(x,2.0) FROM (SELECT IF(id=0,-0.9,0.1) x FROM range(3))"
    yield "c_cr6_rem_0253", "SELECT pmod(x,2.0) FROM (SELECT IF(id=0,-0.9,0.1) x FROM range(3) LIMIT 2)"
    yield "c_cr6_remint_0001", "SELECT pmod(-0.1,2) z"
    yield "c_cr6_remint_0004", "SELECT pmod(-0.1,2) z FROM range(0)"
    yield "c_cr6_remint_0005", "SELECT id FROM range(3) WHERE pmod(-0.1,2)>0"
    yield "c_cr6_remint_0007", "SELECT pmod(-0.1,12) z"
    yield "c_cr6_remint_0010", "SELECT pmod(-0.1,12) z FROM range(0)"
    yield "c_cr6_remint_0011", "SELECT id FROM range(3) WHERE pmod(-0.1,12)>0"
    yield "c_cr6_remint_0019", "SELECT pmod(-0.0001,2) z"
    yield "c_cr6_remint_0022", "SELECT pmod(-0.0001,2) z FROM range(0)"
    yield "c_cr6_remint_0023", "SELECT id FROM range(3) WHERE pmod(-0.0001,2)>0"
    yield "c_cr6_remint_0025", "SELECT pmod(-0.0001,12) z"
    yield "c_cr6_remint_0028", "SELECT pmod(-0.0001,12) z FROM range(0)"
    yield "c_cr6_remint_0029", "SELECT id FROM range(3) WHERE pmod(-0.0001,12)>0"
    yield "c_cr6_remint_0043", "SELECT pmod(-1.1,12) z"
    yield "c_cr6_remint_0046", "SELECT pmod(-1.1,12) z FROM range(0)"
    yield "c_cr6_remint_0047", "SELECT id FROM range(3) WHERE pmod(-1.1,12)>0"
    yield "c_cr6_remint_0073", "SELECT pmod(-0.9,2) z"
    yield "c_cr6_remint_0076", "SELECT pmod(-0.9,2) z FROM range(0)"
    yield "c_cr6_remint_0077", "SELECT id FROM range(3) WHERE pmod(-0.9,2)>0"
    yield "c_cr6_remint_0079", "SELECT pmod(-0.9,12) z"
    yield "c_cr6_remint_0082", "SELECT pmod(-0.9,12) z FROM range(0)"
    yield "c_cr6_remint_0083", "SELECT id FROM range(3) WHERE pmod(-0.9,12)>0"
    yield "c_cr6_remint_0091", "SELECT pmod(-0.01,2) z"
    yield "c_cr6_remint_0094", "SELECT pmod(-0.01,2) z FROM range(0)"
    yield "c_cr6_remint_0095", "SELECT id FROM range(3) WHERE pmod(-0.01,2)>0"
    yield "c_cr6_remint_0097", "SELECT pmod(-0.01,12) z"
    yield "c_cr6_remint_0100", "SELECT pmod(-0.01,12) z FROM range(0)"
    yield "c_cr6_remint_0101", "SELECT id FROM range(3) WHERE pmod(-0.01,12)>0"
    yield "c_cr6_remint_0109", "SELECT pmod(-0.99,2) z"
    yield "c_cr6_remint_0112", "SELECT pmod(-0.99,2) z FROM range(0)"
    yield "c_cr6_remint_0113", "SELECT id FROM range(3) WHERE pmod(-0.99,2)>0"
    yield "c_cr6_remint_0115", "SELECT pmod(-0.99,12) z"
    yield "c_cr6_remint_0118", "SELECT pmod(-0.99,12) z FROM range(0)"
    yield "c_cr6_remint_0119", "SELECT id FROM range(3) WHERE pmod(-0.99,12)>0"
    yield "c_cr6_remint_0129", "SELECT pmod(x,2) FROM VALUES (-0.1),(0.1) t(x)"
    yield "c_cr6_remint_0134", "SELECT pmod(x,2) FROM (SELECT IF(id=0,-0.1,0.1) x FROM range(3))"
    yield "c_cr6_remint_0139", "SELECT pmod(x,2) FROM (SELECT IF(id=0,-0.1,0.1) x FROM range(3) LIMIT 2)"
    yield "c_cr6_remint_0149", "SELECT pmod(x,2) FROM (SELECT IF(id=0,-0.0001,0.1) x FROM range(3))"
    yield "c_cr6_remint_0154", "SELECT pmod(x,2) FROM (SELECT IF(id=0,-0.0001,0.1) x FROM range(3) LIMIT 2)"
    yield "c_cr6_remint_0159", "SELECT pmod(x,2) FROM VALUES (-0.9),(0.1) t(x)"
    yield "c_cr6_remint_0164", "SELECT pmod(x,2) FROM (SELECT IF(id=0,-0.9,0.1) x FROM range(3))"
    yield "c_cr6_remint_0169", "SELECT pmod(x,2) FROM (SELECT IF(id=0,-0.9,0.1) x FROM range(3) LIMIT 2)"
    yield (
        "c_cr6_w_0008",
        "SELECT id FROM range(5) WHERE (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0014",
        "SELECT id FROM range(5) WHERE ((id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)) BETWEEN false AND true",
    )
    yield (
        "c_cr6_w_0020",
        "SELECT id FROM range(5) WHERE (id=0) OR (((id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0092",
        "SELECT id FROM range(5) WHERE (id=0) OR (((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN false AND true) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0155",
        "SELECT id FROM range(5) WHERE (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0161",
        "SELECT id FROM range(5) WHERE ((id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)) BETWEEN false AND true",
    )
    yield (
        "c_cr6_w_0167",
        "SELECT id FROM range(5) WHERE (id=2) OR (((id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0239",
        "SELECT id FROM range(5) WHERE (id=2) OR (((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN false AND true) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0890",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR ((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0896",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE ((id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)) BETWEEN false AND true",
    )
    yield (
        "c_cr6_w_0902",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR (((id=0) OR (10 DIV (id-0) BETWEEN 0 AND 12)) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_0974",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=0) OR (((10 DIV (id-0) BETWEEN 0 AND 12) BETWEEN false AND true) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_1037",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR ((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_1043",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE ((id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)) BETWEEN false AND true",
    )
    yield (
        "c_cr6_w_1049",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR (((id=2) OR (10 DIV (id-2) BETWEEN 0 AND 12)) BETWEEN false AND true)",
    )
    yield (
        "c_cr6_w_1121",
        "SELECT id FROM (SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0) WHERE (id=2) OR (((10 DIV (id-2) BETWEEN 0 AND 12) BETWEEN false AND true) BETWEEN false AND true)",
    )
    yield "c_cr6_focused_0035", "SELECT id FROM range(3) WHERE id=0 OR (1 DIV id BETWEEN 0 AND 1)"
    yield (
        "c_cr6_width_0009",
        configured("codegen.maxFields", "1", "SELECT id FROM range(5) WHERE id=0 OR (1 DIV (id-0) BETWEEN 0 AND 3)"),
    )
    yield (
        "c_cr6_width_0057",
        configured("codegen.maxFields", "1", "SELECT id FROM range(5) WHERE id=1 OR (1 DIV (id-1) BETWEEN 0 AND 3)"),
    )
    yield (
        "c_cr6_width_0105",
        configured("codegen.maxFields", "1", "SELECT id FROM range(5) WHERE id=2 OR (1 DIV (id-2) BETWEEN 0 AND 3)"),
    )
    yield "c_cr6_controls_02", "SELECT id AS x FROM range(4) ORDER BY id DESC"
    yield "c_cr6_controls_03", "SELECT x FROM (SELECT id x FROM range(4)) q ORDER BY id DESC LIMIT 2"
    yield "c_cr6_controls_04", "SELECT x FROM (SELECT id x FROM range(4)) q ORDER BY q.id DESC LIMIT 2"
    yield "c_cr6_controls_06", "SELECT * FROM VALUES (TRY_CAST(IF(false,'bad','1') AS INT)) t(a)"
    yield "c_cr6_controls_07", "SELECT * FROM VALUES (TRY_CAST('1' AS INT)) t(a)"
    yield "c_cr6_controls_16", "SELECT TIMESTAMP '2000-01-01 00:00:00.123456'"
    yield (
        "c_cr6_controls_20",
        configured(
            "codegen.maxFields",
            "2",
            "SELECT id FROM (SELECT id FROM range(3) LIMIT 2) WHERE id<>0 AND 1 DIV id BETWEEN 0 AND 3",
        ),
    )
    yield "c_cr6_opus_one_local1", "SELECT id FROM VALUES (1),(2),(3) t(id) WHERE id = 2 ORDER BY 10 DIV (id-2) LIMIT 3"
    yield "c_cr6_opus_values_sort_nolimit", "SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a = 2 ORDER BY 10 DIV (a-2)"
    yield "c_cr6_opus_values_sort_limit", "SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a = 2 ORDER BY 10 DIV (a-2) LIMIT 3"
    yield "c_cr6_opus_values_sort_gt", "SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a > 2 ORDER BY 10 DIV (a-3)"
    yield "c_cr6_opus_values_sort_desc", "SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a > 2 ORDER BY 10 DIV (a-3) DESC"
    yield (
        "c_cr6_opus_values_sort_off0",
        "SELECT a FROM (SELECT * FROM VALUES (1),(2),(3) t(a) OFFSET 0) WHERE a = 2 ORDER BY 10 DIV (a-2)",
    )
    yield (
        "c_cr6_opus_values_two_filters",
        "SELECT a FROM (SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a >= 2) WHERE a <= 2 ORDER BY 10 DIV (a-2)",
    )
    yield (
        "c_cr6_opus_values_df",
        lambda s: s.createDataFrame([(1,), (2,), (3,)], "a INT").filter("a = 2").orderBy(F.expr("10 DIV (a-2)")),
    )
    yield (
        "c_cr6_opus_w_local_late_filter",
        "SELECT a FROM (SELECT * FROM VALUES (0),(1),(2),(3) t(a) OFFSET 0) WHERE a <> 2 AND (10 DIV (a-2)) BETWEEN -100 AND 100",
    )
    yield (
        "c_cr6_opus_w_local_sort_then_filter",
        "SELECT a FROM (SELECT * FROM VALUES (0),(1),(2),(3) t(a) ORDER BY a DESC) WHERE a <> 2 AND (10 DIV (a-2)) BETWEEN -100 AND 100",
    )
    yield (
        "c_cr6_opus_w_df_between_guard",
        lambda s: s.range(5).select((F.col("id") != 2) & F.expr("10 DIV (id-2)").between(-100, 100)),
    )
    yield (
        "c_cr6_opus_w_df_between_filter_local",
        lambda s: s.createDataFrame([(0,), (1,), (2,), (3,)], "a INT").filter(
            (F.col("a") != 2) & F.expr("10 DIV (a-2)").between(-100, 100)
        ),
    )
    yield (
        "c_cr6_opus_w_df_between_sort_local",
        lambda s: s.createDataFrame([(0,), (1,), (2,), (3,)], "a INT").orderBy(
            ((F.col("a") != 2) & F.expr("10 DIV (a-2)").between(-100, 100)), "a"
        ),
    )
    yield "c_cr6_opus_m_lit_one", "SELECT x FROM (SELECT 1 AS x) ORDER BY 10 DIV (x - 1)"
    yield "c_cr6_opus_m_range1_proj", "SELECT 1 AS x FROM range(1) ORDER BY 10 DIV (x - 1)"
    yield (
        "c_cr6_opus_m_local_one_sort_lim_proj",
        "SELECT a * 2 FROM (SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a = 3 ORDER BY 10 DIV (a-3) LIMIT 5)",
    )
    yield (
        "c_cr6_opus_m_local_one_sort_offset0",
        "SELECT a FROM (SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a = 3 ORDER BY 10 DIV (a-3)) OFFSET 0",
    )
    yield (
        "c_cr6_opus_m_local_one_sort_case",
        "SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a = 3 ORDER BY CASE WHEN a > 0 THEN 10 DIV (a-3) END",
    )
    yield (
        "c_cr6_opus_m_local_one_sort_cast",
        "SELECT a FROM VALUES (1),(2),(3) t(a) WHERE a = 3 ORDER BY CAST(IF(a = 3, 'x', '1') AS INT)",
    )
    yield (
        "c_cr6_opus_m_local_one_after_sort",
        "SELECT a FROM (SELECT a FROM VALUES (1),(2),(3) t(a) ORDER BY a) WHERE a = 3 ORDER BY 10 DIV (a-3)",
    )
    yield (
        "c_cr6_opus_m_local_one_import_filter",
        lambda s: s.createDataFrame([(1,), (3,)], "a INT").filter("a = 3").orderBy(F.expr("10 DIV (a-3)")),
    )
    yield "c_cr6_opus_f_one_sort_lim", "SELECT x FROM (SELECT 1 AS x) ORDER BY 10 DIV (x - 1) LIMIT 1"
    yield "c_cr6_opus_f_r1_sort", "SELECT x FROM (SELECT 1 AS x FROM range(1)) ORDER BY 10 DIV (x - 1)"
    yield "c_cr6_opus_f_r0_sort", "SELECT x FROM (SELECT 1 AS x FROM range(0)) ORDER BY 10 DIV (x - 1)"
    yield (
        "c_cr6_opus_f_redundant_sort",
        "SELECT x FROM (SELECT x FROM (SELECT 1 AS x, id FROM range(3)) ORDER BY 10 DIV (x - 1)) ORDER BY x",
    )
    yield (
        "c_cr6_opus_f_df_lit_col_one",
        lambda s: s.range(1).select(F.lit(1).alias("x")).orderBy(F.expr("10 DIV (x - 1)")),
    )
    yield "c_cr6_opus_f_str_cast", "SELECT x FROM (SELECT 'bad' AS x FROM range(1)) ORDER BY CAST(x AS INT)"
    yield "c_cr6_opus_f_ovf", "SELECT x FROM (SELECT 9223372036854775807 AS x FROM range(1)) ORDER BY x + 1"
    yield "c_cr6_opus_t51", "SELECT 1 BETWEEN 0 AND 2 = true"
    yield (
        "c_cr6_fable_f11_327",
        "SELECT id, x FROM (SELECT x id, id x FROM (SELECT id, 10 DIV (id-1) x FROM (SELECT id FROM range(1,2)) t0) t1) t2 LIMIT 2 OFFSET 1",
    )
    yield (
        "c_cr6_fable_f22_15",
        "SELECT id, x FROM (SELECT id, IF(id=3,0,10 % (id-3)) x FROM (SELECT id FROM (SELECT id FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 id2 FROM (SELECT id FROM range(8)) t0 LIMIT 2) u0 WHERE id2 OR id>=0) t1 ORDER BY id DESC) t2 LIMIT 5) t3 WHERE id<>0 AND x<5",
    )
    yield "c_cr6_fable_s_8", "SELECT 1 x ORDER BY 10 DIV (x-1)"
    yield "c_cr6_fable_s_39", "SELECT id FROM VALUES (0),(1) t(id) WHERE id = 0 ORDER BY 10 DIV id LIMIT 3"
    yield "c_cr6_fable_s_83", "SELECT y FROM (SELECT id y, id%2 id FROM range(5)) ORDER BY id, 10 DIV (y-4) LIMIT 2"
    yield "c_cr6_fable_t_1", "SELECT 1 x ORDER BY 10 DIV (x-1) LIMIT 1"
    yield "c_cr6_fable_t_2", "SELECT 1 x ORDER BY x, 10 DIV (x-1)"
    yield "c_cr6_fable_t_3", "SELECT x FROM (SELECT 1 x) ORDER BY 10 DIV (x-1)"
    yield "c_cr6_fable_t_4", "SELECT x FROM (SELECT 1 x) t ORDER BY x+9223372036854775807"
    yield "c_cr6_fable_t_5", "SELECT x FROM (SELECT 1 x) WHERE x = 1 ORDER BY 10 DIV (x-1)"
    yield "c_cr6_fable_t_6", "SELECT x FROM (SELECT 1 x LIMIT 1) ORDER BY 10 DIV (x-1)"
    yield "c_cr6_fable_t_7", "SELECT x FROM (SELECT 1 x OFFSET 0) ORDER BY 10 DIV (x-1)"
    yield "c_cr6_fable_t_8", "SELECT 1 x, 2 y ORDER BY y, 10 DIV (x-1)"
    yield "c_cr6_fable_t_10", "SELECT 'a' x ORDER BY CAST(x AS INT)"
    yield "c_cr6_fable_t_12", "SELECT 1 x ORDER BY IF(x = 2, 1, 10 DIV (x-1))"
    yield "c_cr6_fable_t_13", "SELECT id, 0 z FROM range(1) ORDER BY 10 DIV z"
    yield "c_cr6_fable_t_35", "SELECT z FROM VALUES (1),(2) t(z) WHERE z = 1 ORDER BY 10 DIV (z-1)"
    yield "c_cr6_fable_t_36", "SELECT z FROM VALUES (1),(2) t(z) WHERE z = 1 ORDER BY 10 DIV (z-1) LIMIT 5"
    yield "c_cr6_fable_t_38", "SELECT z FROM VALUES (1),(2) t(z) WHERE z < 2 ORDER BY 10 DIV (z-1)"
    yield "c_cr6_fable_t_43", "SELECT z FROM (SELECT z FROM VALUES (1),(2) t(z) WHERE z = 1) ORDER BY 10 DIV (z-1)"
    yield "c_cr6_fable_t_44", "SELECT z FROM (SELECT z+0 z FROM VALUES (1),(2) t(z) WHERE z = 1) ORDER BY 10 DIV (z-1)"
    yield (
        "c_cr6_fable_t_46",
        "SELECT z FROM (SELECT z FROM VALUES (1),(2) t(z) OFFSET 0) WHERE z = 1 ORDER BY 10 DIV (z-1)",
    )
    yield (
        "c_cr6_fable_t_48",
        "SELECT z FROM (SELECT z FROM VALUES (1),(2) t(z) ORDER BY z) WHERE z = 1 ORDER BY 10 DIV (z-1)",
    )
    yield "c_cr6_fable_t_51", "SELECT y FROM (SELECT id y, id%2 id FROM range(5)) ORDER BY id"
    yield "c_cr6_fable_t_52", "SELECT y FROM (SELECT id y, id%2 id FROM range(5)) ORDER BY id, y"
    yield "c_cr6_fable_t_57", "SELECT id%2 id, id FROM range(5) ORDER BY id"
    yield "c_cr6_fable_t_75", "SELECT 10 DIV id d FROM range(5) ORDER BY id DESC LIMIT 5 OFFSET 5"
    yield (
        "c_cr6_fable_l1",
        lambda s: s.createDataFrame([(1,), (2,)], "z INT").filter("z = 1").orderBy(F.expr("10 DIV (z-1)")),
    )
    yield (
        "c_cr6_fable_l2",
        lambda s: s.createDataFrame([(1,), (2,)], "z INT").filter("z = 1").orderBy(F.expr("10 DIV (z-1)")).limit(3),
    )
    yield "c_cr6_fable_l8", lambda s: s.range(1).select(F.lit(1).alias("x")).orderBy(F.expr("10 DIV (x-1)"))
    yield "c_cr6_fable_l11", lambda s: s.sql("SELECT 1 x").orderBy(F.expr("10 DIV (x-1)"))
    yield "c_cr6_fable_u_4", "SELECT 10 DIV id x FROM range(3) LIMIT 2 OFFSET 3"
    yield "c_cr6_fable_u_17", "SELECT id FROM range(3) ORDER BY 10 DIV id LIMIT 2 OFFSET 3"
    yield (
        "c_cr6_fable_u_35",
        "SELECT id FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) WHERE b OR id>=0 ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_37",
        "SELECT id, b FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_39",
        "SELECT id, b FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) ORDER BY b, id",
    )
    yield (
        "c_cr6_fable_u_43",
        "SELECT id, b FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) WHERE id > 5",
    )
    yield (
        "c_cr6_fable_u_44",
        "SELECT id, b FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) WHERE b",
    )
    yield (
        "c_cr6_fable_u_45",
        "SELECT id, b FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) WHERE b ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_46",
        "SELECT id, b FROM (SELECT id, ((id-2)+9223372036854775807) BETWEEN 0 AND 5 b FROM range(8) LIMIT 2) WHERE id > 0 ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_52",
        "SELECT id, y FROM (SELECT id, x+x y FROM (SELECT id, 10 DIV (id-3) x FROM range(8)) LIMIT 2) ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_55",
        "SELECT id, y FROM (SELECT id, x+x y FROM (SELECT id, 10 DIV (id-3) x FROM range(8)) LIMIT 2) WHERE id > 5",
    )
    yield "c_cr6_fable_u_58", "SELECT id, x, x FROM (SELECT id, 10 DIV (id-3) x FROM range(8) LIMIT 2) ORDER BY id DESC"
    yield (
        "c_cr6_fable_u_59",
        "SELECT id, x a, x b FROM (SELECT id, 10 DIV (id-3) x FROM range(8) LIMIT 2) ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_60",
        "SELECT id, x+1 a, x+2 b FROM (SELECT id, 10 DIV (id-3) x FROM range(8) LIMIT 2) ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_64",
        "SELECT id, a FROM (SELECT id, x+x a FROM (SELECT id, 10 DIV (id-3) x FROM range(8)) LIMIT 2) WHERE a > 100 LIMIT 1",
    )
    yield (
        "c_cr6_fable_u_65",
        "SELECT id, a FROM (SELECT id, x+x a FROM (SELECT id, 10 DIV (id-3) x FROM range(8)) LIMIT 2) WHERE id > 100 LIMIT 1",
    )
    yield (
        "c_cr6_fable_u_77",
        "SELECT id, 10 DIV (id-3) BETWEEN 1 AND 2 b FROM (SELECT id FROM range(8) LIMIT 2) ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_80",
        "SELECT b FROM (SELECT id, 10 DIV (id-3) BETWEEN 1 AND 2 b FROM range(8) LIMIT 2) ORDER BY id DESC",
    )
    yield (
        "c_cr6_fable_u_81",
        "SELECT b FROM (SELECT id, 10 DIV (id-3) BETWEEN 1 AND 2 b FROM range(8) LIMIT 2) ORDER BY id DESC LIMIT 5",
    )
    yield "c_cr6_fable_x_14", "SELECT 1 /* open"
    yield "c_cr6_fable_x_27", "SELECT 1 << 2"
    yield "c_cr6_fable_x_28", "SELECT 1 >> 2"
    yield "c_cr6_fable_x_29", "SELECT 1 >>> 2"
    yield "c_cr6_fable_x_46", "SELECT \xe9"
    yield "c_cr6_fable_x_125", "SELECT 1 FROM"
    yield "c_cr6_fable_x_143", "SELECT 1 IS NULL IS NULL"
    yield "c_cr6_fable_x_154", "SELECT current_user"
    yield "c_cr6_fable_x_160", "SELECT rand(1)"
    yield "c_cr6_fable_x_164", "SELECT random(1)"
    yield "c_cr6_fable_o_36", "SELECT id FROM range(3) OFFSET 1 ROWS"
    yield "c_cr6_fable_o_54", "TABLE range"
    yield "c_cr6_fable_o_55", "FROM range(3) SELECT id"
    yield "c_cr6_fable_o_56", "FROM range(3)"
    yield "c_cr6_fable_o_57", "FROM range(3) |> WHERE id > 1"
    yield "c_cr6_fable_o_58", "FROM range(3) |> SELECT id+1 x |> LIMIT 1"
    yield "c_cr6_fable_o_84", "SELECT id FROM IDENTIFIER('range')(3)"
    yield "c_cr6_fable_o_11", "SELECT id FROM range(3) WHERE"
    yield "c_cr6_fable_o_77", "SELECT id FROM range(3) WHERE id = 0 OR (10 DIV id) BETWEEN 1 AND 20"
    yield (
        "c_cr6_opus_g_exact_nolim",
        "SELECT id FROM VALUES (0),(1),(2),(3),(4) t(id) WHERE id=2 ORDER BY 10 DIV (id-2)",
    )
    yield "c_cr6_opus_g_five_gt", "SELECT id FROM VALUES (0),(1),(2),(3),(4) t(id) WHERE id>3 ORDER BY 10 DIV (id-4)"
    yield "c_cr6_opus_p0", "SELECT false BETWEEN false AND false = false"
    yield "c_cr6_opus_p1", "SELECT true BETWEEN false AND false = true"
    yield "c_cr6_opus_p2", "SELECT id = 1 BETWEEN false AND true FROM range(3)"
    yield "c_cr6_opus_p3", "SELECT id BETWEEN 0 AND 1 = true FROM range(3)"
    yield "c_cr6_opus_p4", "SELECT id FROM range(4) WHERE (id > 1) BETWEEN false AND id < 3"
    yield "c_cr6_opus_p5", "SELECT (id > 1) BETWEEN false AND id < 3 FROM range(4)"
    yield "c_cr6_opus_p6", "SELECT id > 1 BETWEEN false AND true FROM range(4)"
    yield "c_cr6_opus_p7", "SELECT id FROM range(4) WHERE id > 1 BETWEEN false AND true"
    yield "c_cr6_opus_p8", "SELECT id FROM range(4) ORDER BY (id > 1) BETWEEN false AND id < 3, id"
    yield "c_cr6_opus_p9", "SELECT 1 BETWEEN 0 AND 2 <=> true"
    yield "c_cr6_opus_p10", "SELECT NULL BETWEEN 0 AND 1 IS NULL"
    yield "c_cr6_opus_p11", "SELECT 1 < 2 = true"
    yield "c_cr6_opus_p12", "SELECT NOT true = false"
    yield "c_cr6_opus_p13", "SELECT NOT id BETWEEN 1 AND 2 = true FROM range(3)"
    yield "c_cr6_control_0", "SELECT id FROM range(9223372036854775807) LIMIT 1"
    yield "c_cr6_control_1", "SELECT id FROM range(3000000000) LIMIT 1"
    yield "c_cr6_control_2", "SELECT pmod(-0.1,2.0)"
