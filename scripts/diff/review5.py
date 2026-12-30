"""Unique review differences. Codex suffixes are one-based JSONL line numbers."""

from decimal import Decimal


def cases():
    from review3 import configured
    from pyspark.sql.connect import functions as F

    yield "c_cr5_exprs_006", "SELECT id FROM range(3) WHERE id BETWEEN NULL AND 1 DIV id"
    yield "c_cr5_exprs_009", "SELECT id BETWEEN 0.0000000000000000000001 AND 1 AS z FROM range(3)"
    yield "c_cr5_exprs_010", "SELECT id FROM range(3) WHERE id BETWEEN 0.0000000000000000000001 AND 1"
    yield "c_cr5_exprs_011", "SELECT id BETWEEN 0 AND 0.9999999999999999999999 AS z FROM range(3)"
    yield "c_cr5_exprs_012", "SELECT id FROM range(3) WHERE id BETWEEN 0 AND 0.9999999999999999999999"
    yield "c_cr5_exprs_018", "SELECT id FROM range(3) WHERE id+0 BETWEEN NULL AND 1 DIV id"
    yield "c_cr5_exprs_021", "SELECT id+0 BETWEEN 0.0000000000000000000001 AND 1 AS z FROM range(3)"
    yield "c_cr5_exprs_022", "SELECT id FROM range(3) WHERE id+0 BETWEEN 0.0000000000000000000001 AND 1"
    yield "c_cr5_exprs_023", "SELECT id+0 BETWEEN 0 AND 0.9999999999999999999999 AS z FROM range(3)"
    yield "c_cr5_exprs_024", "SELECT id FROM range(3) WHERE id+0 BETWEEN 0 AND 0.9999999999999999999999"
    yield "c_cr5_exprs_030", "SELECT id FROM range(3) WHERE +id BETWEEN NULL AND 1 DIV id"
    yield "c_cr5_exprs_033", "SELECT +id BETWEEN 0.0000000000000000000001 AND 1 AS z FROM range(3)"
    yield "c_cr5_exprs_034", "SELECT id FROM range(3) WHERE +id BETWEEN 0.0000000000000000000001 AND 1"
    yield "c_cr5_exprs_035", "SELECT +id BETWEEN 0 AND 0.9999999999999999999999 AS z FROM range(3)"
    yield "c_cr5_exprs_036", "SELECT id FROM range(3) WHERE +id BETWEEN 0 AND 0.9999999999999999999999"
    yield "c_cr5_exprs_042", "SELECT id FROM range(3) WHERE 1 DIV id BETWEEN NULL AND 1 DIV id"
    yield "c_cr5_exprs_071", "SELECT IF(id=0,NULL,id) BETWEEN 0 AND 0.9999999999999999999999 AS z FROM range(3)"
    yield "c_cr5_exprs_072", "SELECT id FROM range(3) WHERE IF(id=0,NULL,id) BETWEEN 0 AND 0.9999999999999999999999"
    yield "c_cr5_exprs_073", "SELECT NULL BETWEEN 1 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_exprs_074", "SELECT id FROM range(3) WHERE NULL BETWEEN 1 AND 1 DIV id"
    yield "c_cr5_exprs_075", "SELECT NULL BETWEEN 1 AND 1 DIV 0 AS z FROM range(3)"
    yield "c_cr5_exprs_076", "SELECT id FROM range(3) WHERE NULL BETWEEN 1 AND 1 DIV 0"
    yield "c_cr5_exprs_102", "SELECT id FROM range(3) WHERE 1 BETWEEN NULL AND 1 DIV id"
    yield "c_cr5_exprs_114", "SELECT id FROM range(3) WHERE CAST(0 AS DECIMAL(38,0)) BETWEEN NULL AND 1 DIV id"
    yield (
        "c_cr5_exprs_117",
        "SELECT CAST(0 AS DECIMAL(38,0)) BETWEEN 0.0000000000000000000001 AND 1 AS z FROM range(3)",
    )
    yield (
        "c_cr5_exprs_119",
        "SELECT CAST(0 AS DECIMAL(38,0)) BETWEEN 0 AND 0.9999999999999999999999 AS z FROM range(3)",
    )
    yield "c_cr5_exprs_122", "SELECT id FROM range(3) WHERE id=0 OR (1 DIV id BETWEEN 0 AND 2)"
    yield "c_cr5_exprs_123", "SELECT id FROM range(3) ORDER BY id=0 OR (1 DIV id BETWEEN 0 AND 2),id"
    yield "c_cr5_exprs_138", "SELECT id FROM range(3) ORDER BY id<>0 AND (1 DIV id BETWEEN 0 AND 2),id"
    yield (
        "c_cr5_exprs_165",
        "SELECT id FROM range(3) ORDER BY id=0 OR (CAST(IF(id=0,'bad','1') AS INT) BETWEEN 0 AND 2),id",
    )
    yield (
        "c_cr5_exprs_180",
        "SELECT id FROM range(3) ORDER BY id<>0 AND (CAST(IF(id=0,'bad','1') AS INT) BETWEEN 0 AND 2),id",
    )
    yield "c_cr5_exprs_447", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_453", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.999999999999999999 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_459", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_460", "SELECT id BETWEEN 0.0000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_465", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.0000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_467", "SELECT id BETWEEN 0 AND 0.9999999999999999999 z FROM range(3)"
    yield "c_cr5_exprs_471", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.9999999999999999999 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_472", "SELECT id BETWEEN 1.0000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_477", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.0000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_478", "SELECT id BETWEEN 0.00000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_483", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.00000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_485", "SELECT id BETWEEN 0 AND 0.99999999999999999999 z FROM range(3)"
    yield "c_cr5_exprs_489", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.99999999999999999999 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_490", "SELECT id BETWEEN 1.00000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_495", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.00000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_496", "SELECT id BETWEEN 0.000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_501", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.000000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_503", "SELECT id BETWEEN 0 AND 0.999999999999999999999 z FROM range(3)"
    yield "c_cr5_exprs_507", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.999999999999999999999 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_508", "SELECT id BETWEEN 1.000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_513", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.000000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_514", "SELECT id BETWEEN 0.0000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_519", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.0000000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_521", "SELECT id BETWEEN 0 AND 0.9999999999999999999999 z FROM range(3)"
    yield "c_cr5_exprs_525", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.9999999999999999999999 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_526", "SELECT id BETWEEN 1.0000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_531", "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.0000000000000000000001 AND 2 z FROM range(3)"
    yield "c_cr5_exprs_532", "SELECT id BETWEEN 0.000000000000000000000000001 AND 10 z FROM range(3)"
    yield (
        "c_cr5_exprs_537",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_539", "SELECT id BETWEEN 0 AND 0.999999999999999999999999999 z FROM range(3)"
    yield (
        "c_cr5_exprs_543",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.999999999999999999999999999 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_544", "SELECT id BETWEEN 1.000000000000000000000000001 AND 10 z FROM range(3)"
    yield (
        "c_cr5_exprs_549",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_550", "SELECT id BETWEEN 0.00000000000000000000000000001 AND 10 z FROM range(3)"
    yield (
        "c_cr5_exprs_555",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.00000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_557", "SELECT id BETWEEN 0 AND 0.99999999999999999999999999999 z FROM range(3)"
    yield (
        "c_cr5_exprs_561",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.99999999999999999999999999999 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_562", "SELECT id BETWEEN 1.00000000000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_566", "SELECT 1 BETWEEN 1.00000000000000000000000000001 AND 2 z FROM range(3)"
    yield (
        "c_cr5_exprs_567",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.00000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_568", "SELECT id BETWEEN 0.0000000000000000000000000000001 AND 10 z FROM range(3)"
    yield (
        "c_cr5_exprs_573",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.0000000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_575", "SELECT id BETWEEN 0 AND 0.9999999999999999999999999999999 z FROM range(3)"
    yield (
        "c_cr5_exprs_579",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.9999999999999999999999999999999 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_580", "SELECT id BETWEEN 1.0000000000000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_584", "SELECT 1 BETWEEN 1.0000000000000000000000000000001 AND 2 z FROM range(3)"
    yield (
        "c_cr5_exprs_585",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.0000000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_586", "SELECT id BETWEEN 0.0000000000000000000000000000000000001 AND 10 z FROM range(3)"
    yield (
        "c_cr5_exprs_591",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.0000000000000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_593", "SELECT id BETWEEN 0 AND 0.9999999999999999999999999999999999999 z FROM range(3)"
    yield (
        "c_cr5_exprs_597",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.9999999999999999999999999999999999999 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_598", "SELECT id BETWEEN 1.0000000000000000000000000000000000001 AND 10 z FROM range(3)"
    yield "c_cr5_exprs_602", "SELECT 1 BETWEEN 1.0000000000000000000000000000000000001 AND 2 z FROM range(3)"
    yield (
        "c_cr5_exprs_603",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 1.0000000000000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_604", "SELECT id BETWEEN 0.00000000000000000000000000000000000001 AND 10 z FROM range(3)"
    yield (
        "c_cr5_exprs_609",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.00000000000000000000000000000000000001 AND 2 z FROM range(3)",
    )
    yield "c_cr5_exprs_611", "SELECT id BETWEEN 0 AND 0.99999999999999999999999999999999999999 z FROM range(3)"
    yield (
        "c_cr5_exprs_615",
        "SELECT CAST(1 AS DECIMAL(38,0)) BETWEEN 0.99999999999999999999999999999999999999 AND 2 z FROM range(3)",
    )
    yield (
        "c_cr5_placement_002",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1 OFFSET 1",
    )
    yield "c_cr5_placement_003", "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 3 OFFSET 1) OFFSET 1"
    yield "c_cr5_placement_103", "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 4 OFFSET 1) LIMIT 1"
    yield (
        "c_cr5_placement_141",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 4 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_142",
        "SELECT x+0 FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 4 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_143",
        "SELECT x,x FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 4 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_144",
        "SELECT IF(id=3,0,x) FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 4 OFFSET 1)) LIMIT 1",
    )
    yield "c_cr5_placement_154", "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 5 OFFSET 1) LIMIT 1"
    yield (
        "c_cr5_placement_192",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 5 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_193",
        "SELECT x+0 FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 5 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_194",
        "SELECT x,x FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 5 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_195",
        "SELECT IF(id=3,0,x) FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM range(5) LIMIT 5 OFFSET 1)) LIMIT 1",
    )
    yield "c_cr5_placement_358", "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 1 OFFSET 5) LIMIT 1"
    yield (
        "c_cr5_placement_361",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr5_placement_363",
        "SELECT x FROM (SELECT id,10 DIV (id-0) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC",
    )
    yield "c_cr5_placement_367", "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 1 OFFSET 5) LIMIT 1"
    yield (
        "c_cr5_placement_370",
        "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr5_placement_372",
        "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC",
    )
    yield "c_cr5_placement_376", "SELECT x FROM (SELECT id,10 DIV (id-3) x FROM range(5) LIMIT 1 OFFSET 5) LIMIT 1"
    yield (
        "c_cr5_placement_379",
        "SELECT x FROM (SELECT id,10 DIV (id-3) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr5_placement_381",
        "SELECT x FROM (SELECT id,10 DIV (id-3) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC",
    )
    yield "c_cr5_placement_385", "SELECT x FROM (SELECT id,10 DIV (id-4) x FROM range(5) LIMIT 1 OFFSET 5) LIMIT 1"
    yield (
        "c_cr5_placement_388",
        "SELECT x FROM (SELECT id,10 DIV (id-4) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC LIMIT 1",
    )
    yield (
        "c_cr5_placement_390",
        "SELECT x FROM (SELECT id,10 DIV (id-4) x FROM range(5) LIMIT 1 OFFSET 5) ORDER BY id DESC",
    )
    yield (
        "c_cr5_placement_445",
        "SELECT id FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM VALUES (0),(1),(2),(3),(4) t(id) LIMIT 3 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_446",
        "SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV (id-0) x FROM (SELECT id FROM VALUES (0),(1),(2),(3),(4) t(id) LIMIT 3 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_451",
        "SELECT id FROM (SELECT id,10 DIV (id-3) x FROM (SELECT id FROM VALUES (0),(1),(2),(3),(4) t(id) LIMIT 3 OFFSET 1)) LIMIT 1",
    )
    yield (
        "c_cr5_placement_456",
        "SELECT IF(id=3,0,x) FROM (SELECT id,10 DIV (id-3) x FROM (SELECT id FROM VALUES (0),(1),(2),(3),(4) t(id) LIMIT 3 OFFSET 1)) LIMIT 1",
    )
    yield "c_cr5_placement_837", "SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY id+0)"
    yield "c_cr5_placement_846", "SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY +id)"
    yield "c_cr5_placement_855", "SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY id*1)"
    yield (
        "c_cr5_placement_890",
        "SELECT id FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY id,10 DIV id) WHERE id=0 OR x>0",
    )
    yield (
        "c_cr5_placement_899",
        "SELECT id FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY id DESC,10 DIV id) WHERE id=0 OR x>0",
    )
    yield (
        "c_cr5_boolean_084",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n IS NOT NULL) AND (n IS NOT NULL))",
    )
    yield (
        "c_cr5_boolean_135",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n IS NULL) AND (n IS NULL))",
    )
    yield (
        "c_cr5_boolean_186",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n BETWEEN 1 AND 2) AND (n BETWEEN 1 AND 2))",
    )
    yield (
        "c_cr5_boolean_362",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE (IF(id=0,NULL,false)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_boolean_363",
        "SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (IF(id=0,NULL,false))",
    )
    yield (
        "c_cr5_boolean_594",
        "SELECT id FROM (SELECT id,id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n BETWEEN 1 AND 2) AND (n BETWEEN 1 AND 2))",
    )
    yield (
        "c_cr5_boolean_770",
        "SELECT id FROM (SELECT id,id n FROM range(4) LIMIT 3) WHERE (IF(id=0,NULL,false)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_boolean_771",
        "SELECT id FROM (SELECT id,id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (IF(id=0,NULL,false))",
    )
    yield (
        "c_cr5_boolean_895",
        "SELECT (n IS NOT NULL) OR NOT(n IS NOT NULL) AS z FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3)",
    )
    yield (
        "c_cr5_boolean_898",
        "SELECT NOT(n IS NOT NULL) AND (n IS NOT NULL) AS z FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3)",
    )
    yield (
        "c_cr5_boolean_899",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE (NOT(n IS NOT NULL) AND (n IS NOT NULL)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_boolean_900",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n IS NOT NULL) AND (n IS NOT NULL))",
    )
    yield (
        "c_cr5_boolean_946",
        "SELECT (n IS NULL) OR NOT(n IS NULL) AS z FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3)",
    )
    yield (
        "c_cr5_boolean_949",
        "SELECT NOT(n IS NULL) AND (n IS NULL) AS z FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3)",
    )
    yield (
        "c_cr5_boolean_950",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE (NOT(n IS NULL) AND (n IS NULL)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_boolean_951",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n IS NULL) AND (n IS NULL))",
    )
    yield (
        "c_cr5_boolean_1001",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE (NOT(n BETWEEN 1 AND 2) AND (n BETWEEN 1 AND 2)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_boolean_1002",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (NOT(n BETWEEN 1 AND 2) AND (n BETWEEN 1 AND 2))",
    )
    yield (
        "c_cr5_boolean_1178",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE (IF(id=0,NULL,false)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_boolean_1179",
        "SELECT id FROM (SELECT id,1 DIV id n FROM range(4) LIMIT 3) WHERE 1 DIV id>0 AND (IF(id=0,NULL,false))",
    )
    yield "c_cr5_boolean_1228", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND ((id<=0 AND 0<id))"
    yield "c_cr5_boolean_1232", "SELECT id FROM range(3) WHERE 1 DIV id>0 OR ((id=0 OR 0<>id))"
    yield "c_cr5_boolean_1235", "SELECT id FROM range(3) WHERE 1 DIV id>0 OR ((id>0 OR 0>=id))"
    yield "c_cr5_boolean_1279", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (pmod(1e0,2e0)=0)"
    yield "c_cr5_boolean_1285", "SELECT id FROM range(3) WHERE 1 DIV id > 0 AND (1.0%2.0=0)"
    yield "c_cr5_literals_004", "SELECT r'a''b' "
    yield "c_cr5_literals_006", "SELECT 'a' /* a */ 'b'"
    yield "c_cr5_literals_007", "SELECT 'a' -- comment\n 'b'"
    yield "c_cr5_literals_019", "SELECT '\\U00110000'"
    yield "c_cr5_literals_020", "SELECT '\\UFFFFFFFF'"
    yield "c_cr5_literals_022", "SELECT '\\uD800' '\\uDC00'"
    yield "c_cr5_literals_023", "SELECT '\\ud800\\U0000DC00'"
    yield "c_cr5_literals_034", "SELECT X'zz'"
    yield "c_cr5_literals_040", "SELECT B'11'"
    yield "c_cr5_literals_056", "SELECT 1.234567891e19"
    yield "c_cr5_literals_075", "SELECT id FROM range(4) OFFSET (2) LIMIT 1"
    yield "c_cr5_literals_076", "SELECT id FROM range(4) OFFSET -1 LIMIT 1"
    yield "c_cr5_literals_194", "SELECT CAST('-0.0' AS FLOAT) AS x"
    yield "c_cr5_literals_195", "SELECT TRY_CAST('-0.0' AS FLOAT) AS x"
    yield "c_cr5_literals_222", "SELECT CAST(' -0' AS FLOAT) AS x"
    yield "c_cr5_literals_223", "SELECT TRY_CAST(' -0' AS FLOAT) AS x"
    yield "c_cr5_literals_384", "SELECT CAST(0.99999999999999999999999999999999999999 AS SMALLINT) AS x"
    yield "c_cr5_literals_385", "SELECT TRY_CAST(0.99999999999999999999999999999999999999 AS SMALLINT) AS x"
    yield "c_cr5_literals_386", "SELECT CAST(0.99999999999999999999999999999999999999 AS INT) AS x"
    yield "c_cr5_literals_387", "SELECT TRY_CAST(0.99999999999999999999999999999999999999 AS INT) AS x"
    yield (
        "c_cr5_branches_104",
        "SELECT CASE WHEN id=1 THEN true WHEN id+9223372036854775807 BETWEEN NULL AND 0 THEN false WHEN id+9223372036854775807 BETWEEN NULL AND 0 THEN true ELSE false END z FROM range(3)",
    )
    yield (
        "c_cr5_branches_127",
        "SELECT IF(id=1,true,id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807) z FROM range(3)",
    )
    yield (
        "c_cr5_branches_128",
        "SELECT CASE WHEN id=1 THEN true WHEN id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807 THEN false WHEN id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807 THEN true ELSE false END z FROM range(3)",
    )
    yield (
        "c_cr5_branches_129",
        "SELECT CASE WHEN id=1 THEN false WHEN id=1 THEN id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807 WHEN id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807 THEN true ELSE id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807 END z FROM range(3)",
    )
    yield (
        "c_cr5_branches_131",
        "SELECT coalesce(IF(id=1,true,NULL),IF(id=2,NULL,id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807),id+9223372036854775807 BETWEEN NULL AND id+9223372036854775807,false) z FROM range(3)",
    )
    yield "c_cr5_branches_147", "SELECT id BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_148", "SELECT IF(id=0,true,id BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_151", "SELECT id BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_152", "SELECT IF(id=0,true,id BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_165", "SELECT id+1 BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_166", "SELECT IF(id=0,true,id+1 BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_169", "SELECT id+1 BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_170", "SELECT IF(id=0,true,id+1 BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_183", "SELECT id+0 BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_184", "SELECT IF(id=0,true,id+0 BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_187", "SELECT id+0 BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_188", "SELECT IF(id=0,true,id+0 BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_200", "SELECT IF(id=0,true,1 DIV id BETWEEN id+1 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_201", "SELECT 1 DIV id BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_202", "SELECT IF(id=0,true,1 DIV id BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_205", "SELECT 1 DIV id BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_206", "SELECT IF(id=0,true,1 DIV id BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield (
        "c_cr5_branches_214",
        "SELECT IF(id=0,true,1 DIV id BETWEEN 1 DIV id AND CAST(id+1 AS DOUBLE)) AS z FROM range(3)",
    )
    yield "c_cr5_branches_219", "SELECT CAST(id AS INT) BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_220", "SELECT IF(id=0,true,CAST(id AS INT) BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_223", "SELECT CAST(id AS INT) BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_224", "SELECT IF(id=0,true,CAST(id AS INT) BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_254", "SELECT IF(id=0,true,if(id=0,NULL,id) BETWEEN id+1 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_255", "SELECT if(id=0,NULL,id) BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_256", "SELECT IF(id=0,true,if(id=0,NULL,id) BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_259", "SELECT if(id=0,NULL,id) BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_260", "SELECT IF(id=0,true,if(id=0,NULL,id) BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield (
        "c_cr5_branches_268",
        "SELECT IF(id=0,true,if(id=0,NULL,id) BETWEEN 1 DIV id AND CAST(id+1 AS DOUBLE)) AS z FROM range(3)",
    )
    yield (
        "c_cr5_branches_272",
        "SELECT IF(id=0,true,CAST(NULL AS BIGINT) BETWEEN id+1 AND 1 DIV id) AS z FROM range(3)",
    )
    yield "c_cr5_branches_273", "SELECT CAST(NULL AS BIGINT) BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield (
        "c_cr5_branches_274",
        "SELECT IF(id=0,true,CAST(NULL AS BIGINT) BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)",
    )
    yield "c_cr5_branches_275", "SELECT CAST(NULL AS BIGINT) BETWEEN id+1e0 AND 1 DIV id AS z FROM range(3)"
    yield (
        "c_cr5_branches_276",
        "SELECT IF(id=0,true,CAST(NULL AS BIGINT) BETWEEN id+1e0 AND 1 DIV id) AS z FROM range(3)",
    )
    yield "c_cr5_branches_277", "SELECT CAST(NULL AS BIGINT) BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield (
        "c_cr5_branches_278",
        "SELECT IF(id=0,true,CAST(NULL AS BIGINT) BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)",
    )
    yield "c_cr5_branches_279", "SELECT CAST(NULL AS BIGINT) BETWEEN 1e0 AND 1 DIV id AS z FROM range(3)"
    yield (
        "c_cr5_branches_280",
        "SELECT IF(id=0,true,CAST(NULL AS BIGINT) BETWEEN 1e0 AND 1 DIV id) AS z FROM range(3)",
    )
    yield (
        "c_cr5_branches_286",
        "SELECT IF(id=0,true,CAST(NULL AS BIGINT) BETWEEN 1 DIV id AND CAST(id+1 AS DOUBLE)) AS z FROM range(3)",
    )
    yield "c_cr5_branches_290", "SELECT IF(id=0,true,NULL BETWEEN id+1 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_291", "SELECT NULL BETWEEN id+1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_292", "SELECT IF(id=0,true,NULL BETWEEN id+1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_293", "SELECT NULL BETWEEN id+1e0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_294", "SELECT IF(id=0,true,NULL BETWEEN id+1e0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_295", "SELECT NULL BETWEEN 1.0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_296", "SELECT IF(id=0,true,NULL BETWEEN 1.0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_297", "SELECT NULL BETWEEN 1e0 AND 1 DIV id AS z FROM range(3)"
    yield "c_cr5_branches_298", "SELECT IF(id=0,true,NULL BETWEEN 1e0 AND 1 DIV id) AS z FROM range(3)"
    yield "c_cr5_branches_303", "SELECT NULL BETWEEN 1 DIV id AND CAST(id+1 AS DOUBLE) AS z FROM range(3)"
    yield (
        "c_cr5_branches_304",
        "SELECT IF(id=0,true,NULL BETWEEN 1 DIV id AND CAST(id+1 AS DOUBLE)) AS z FROM range(3)",
    )
    yield (
        "c_cr5_branches_379",
        "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL ELSE NULL END FROM range(3)",
    )
    yield (
        "c_cr5_branches_380",
        "SELECT CASE WHEN id=2 THEN NULL WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL END FROM range(3)",
    )
    yield "c_cr5_branches_404", "SELECT CAST(-0e0 AS FLOAT)"
    yield "c_cr5_decimals_415", "SELECT CAST(0.99999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_416", "SELECT CAST(-0.99999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_417", "SELECT CAST(IF(id=0,0.99999999999999999,NULL) AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_418", "SELECT CAST(0.99999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_419", "SELECT CAST(-0.99999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_420", "SELECT CAST(IF(id=0,0.99999999999999999,NULL) AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_421", "SELECT CAST(0.99999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_422", "SELECT CAST(-0.99999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_423", "SELECT CAST(IF(id=0,0.99999999999999999,NULL) AS int) z FROM range(2)"
    yield "c_cr5_decimals_433", "SELECT CAST(0.999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_434", "SELECT CAST(-0.999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_435", "SELECT CAST(IF(id=0,0.999999999999999999,NULL) AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_436", "SELECT CAST(0.999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_437", "SELECT CAST(-0.999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_438", "SELECT CAST(IF(id=0,0.999999999999999999,NULL) AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_439", "SELECT CAST(0.999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_440", "SELECT CAST(-0.999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_441", "SELECT CAST(IF(id=0,0.999999999999999999,NULL) AS int) z FROM range(2)"
    yield "c_cr5_decimals_451", "SELECT CAST(0.9999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_452", "SELECT CAST(-0.9999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_453", "SELECT CAST(IF(id=0,0.9999999999999999999,NULL) AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_454", "SELECT CAST(0.9999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_455", "SELECT CAST(-0.9999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_456", "SELECT CAST(IF(id=0,0.9999999999999999999,NULL) AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_457", "SELECT CAST(0.9999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_458", "SELECT CAST(-0.9999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_459", "SELECT CAST(IF(id=0,0.9999999999999999999,NULL) AS int) z FROM range(2)"
    yield "c_cr5_decimals_469", "SELECT CAST(0.99999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_470", "SELECT CAST(-0.99999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_471", "SELECT CAST(IF(id=0,0.99999999999999999999,NULL) AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_472", "SELECT CAST(0.99999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_473", "SELECT CAST(-0.99999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_474", "SELECT CAST(IF(id=0,0.99999999999999999999,NULL) AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_475", "SELECT CAST(0.99999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_476", "SELECT CAST(-0.99999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_477", "SELECT CAST(IF(id=0,0.99999999999999999999,NULL) AS int) z FROM range(2)"
    yield "c_cr5_decimals_487", "SELECT CAST(0.999999999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_488", "SELECT CAST(-0.999999999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_489", "SELECT CAST(IF(id=0,0.999999999999999999999999,NULL) AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_490", "SELECT CAST(0.999999999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_491", "SELECT CAST(-0.999999999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_492", "SELECT CAST(IF(id=0,0.999999999999999999999999,NULL) AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_493", "SELECT CAST(0.999999999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_494", "SELECT CAST(-0.999999999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_495", "SELECT CAST(IF(id=0,0.999999999999999999999999,NULL) AS int) z FROM range(2)"
    yield "c_cr5_decimals_505", "SELECT CAST(0.99999999999999999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_506", "SELECT CAST(-0.99999999999999999999999999999999 AS tinyint) z FROM range(2)"
    yield (
        "c_cr5_decimals_507",
        "SELECT CAST(IF(id=0,0.99999999999999999999999999999999,NULL) AS tinyint) z FROM range(2)",
    )
    yield "c_cr5_decimals_508", "SELECT CAST(0.99999999999999999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_509", "SELECT CAST(-0.99999999999999999999999999999999 AS smallint) z FROM range(2)"
    yield (
        "c_cr5_decimals_510",
        "SELECT CAST(IF(id=0,0.99999999999999999999999999999999,NULL) AS smallint) z FROM range(2)",
    )
    yield "c_cr5_decimals_511", "SELECT CAST(0.99999999999999999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_512", "SELECT CAST(-0.99999999999999999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_513", "SELECT CAST(IF(id=0,0.99999999999999999999999999999999,NULL) AS int) z FROM range(2)"
    yield "c_cr5_decimals_523", "SELECT CAST(0.9999999999999999999999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_524", "SELECT CAST(-0.9999999999999999999999999999999999999 AS tinyint) z FROM range(2)"
    yield (
        "c_cr5_decimals_525",
        "SELECT CAST(IF(id=0,0.9999999999999999999999999999999999999,NULL) AS tinyint) z FROM range(2)",
    )
    yield "c_cr5_decimals_526", "SELECT CAST(0.9999999999999999999999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_527", "SELECT CAST(-0.9999999999999999999999999999999999999 AS smallint) z FROM range(2)"
    yield (
        "c_cr5_decimals_528",
        "SELECT CAST(IF(id=0,0.9999999999999999999999999999999999999,NULL) AS smallint) z FROM range(2)",
    )
    yield "c_cr5_decimals_529", "SELECT CAST(0.9999999999999999999999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_530", "SELECT CAST(-0.9999999999999999999999999999999999999 AS int) z FROM range(2)"
    yield (
        "c_cr5_decimals_531",
        "SELECT CAST(IF(id=0,0.9999999999999999999999999999999999999,NULL) AS int) z FROM range(2)",
    )
    yield "c_cr5_decimals_541", "SELECT CAST(0.99999999999999999999999999999999999999 AS tinyint) z FROM range(2)"
    yield "c_cr5_decimals_542", "SELECT CAST(-0.99999999999999999999999999999999999999 AS tinyint) z FROM range(2)"
    yield (
        "c_cr5_decimals_543",
        "SELECT CAST(IF(id=0,0.99999999999999999999999999999999999999,NULL) AS tinyint) z FROM range(2)",
    )
    yield "c_cr5_decimals_544", "SELECT CAST(0.99999999999999999999999999999999999999 AS smallint) z FROM range(2)"
    yield "c_cr5_decimals_545", "SELECT CAST(-0.99999999999999999999999999999999999999 AS smallint) z FROM range(2)"
    yield (
        "c_cr5_decimals_546",
        "SELECT CAST(IF(id=0,0.99999999999999999999999999999999999999,NULL) AS smallint) z FROM range(2)",
    )
    yield "c_cr5_decimals_547", "SELECT CAST(0.99999999999999999999999999999999999999 AS int) z FROM range(2)"
    yield "c_cr5_decimals_548", "SELECT CAST(-0.99999999999999999999999999999999999999 AS int) z FROM range(2)"
    yield (
        "c_cr5_decimals_549",
        "SELECT CAST(IF(id=0,0.99999999999999999999999999999999999999,NULL) AS int) z FROM range(2)",
    )
    yield "c_cr5_decimals_576", "SELECT 1.0 BETWEEN CAST(1 AS FLOAT) AND 1 z FROM range(3)"
    yield "c_cr5_checks_004", "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL END v FROM range(2)"
    yield (
        "c_cr5_checks_005",
        "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL ELSE NULL END v FROM range(2)",
    )
    yield "c_cr5_checks_006", "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL ELSE 2 END v FROM range(2)"
    yield (
        "c_cr5_checks_010",
        "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN id=1 THEN NULL WHEN true THEN NULL END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_011",
        "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN id=1 THEN NULL WHEN true THEN NULL ELSE NULL END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_012",
        "SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN id=1 THEN NULL WHEN true THEN NULL ELSE 2 END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_017",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_018",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) ELSE CAST(NULL AS INT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_019",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) ELSE NULL END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_020",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) ELSE 2 END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_025",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN id=1 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_026",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN id=1 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) ELSE CAST(NULL AS INT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_027",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN id=1 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) ELSE NULL END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_028",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS INT) WHEN id=1 THEN CAST(NULL AS INT) WHEN true THEN CAST(NULL AS INT) ELSE 2 END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_033",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_034",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) ELSE CAST(NULL AS BIGINT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_035",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) ELSE NULL END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_036",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) ELSE 2 END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_041",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN id=1 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_042",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN id=1 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) ELSE CAST(NULL AS BIGINT) END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_043",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN id=1 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) ELSE NULL END v FROM range(2)",
    )
    yield (
        "c_cr5_checks_044",
        "SELECT CASE WHEN 1 DIV id=2 THEN CAST(NULL AS BIGINT) WHEN id=1 THEN CAST(NULL AS BIGINT) WHEN true THEN CAST(NULL AS BIGINT) ELSE 2 END v FROM range(2)",
    )
    yield "c_cr5_checks_111", "SELECT id FROM range(2) WHERE (IF(id=0,NULL,false)) AND 1 DIV id>0"
    yield "c_cr5_checks_112", "SELECT id FROM range(2) WHERE 1 DIV id>0 AND (IF(id=0,NULL,false))"
    yield "c_cr5_checks_113", "SELECT (1 DIV id IS NULL) OR (1 DIV id IS NOT NULL) FROM range(2)"
    yield "c_cr5_checks_114", "SELECT id FROM range(2) WHERE (1 DIV id IS NULL) OR (1 DIV id IS NOT NULL)"
    yield "c_cr5_checks_117", "SELECT (1 DIV id IS NULL) AND (1 DIV id IS NOT NULL) FROM range(2)"
    yield "c_cr5_checks_118", "SELECT id FROM range(2) WHERE (1 DIV id IS NULL) AND (1 DIV id IS NOT NULL)"
    yield (
        "c_cr5_checks_119",
        "SELECT id FROM range(2) WHERE ((1 DIV id IS NULL) AND (1 DIV id IS NOT NULL)) AND 1 DIV id>0",
    )
    yield (
        "c_cr5_checks_120",
        "SELECT id FROM range(2) WHERE 1 DIV id>0 AND ((1 DIV id IS NULL) AND (1 DIV id IS NOT NULL))",
    )
    yield "c_cr5_checks_121", "SELECT (1 DIV id IS NULL) OR NOT(1 DIV id IS NULL) FROM range(2)"
    yield "c_cr5_checks_122", "SELECT id FROM range(2) WHERE (1 DIV id IS NULL) OR NOT(1 DIV id IS NULL)"
    yield "c_cr5_checks_125", "SELECT (1 DIV id IS NOT NULL) OR NOT(1 DIV id IS NOT NULL) FROM range(2)"
    yield "c_cr5_checks_126", "SELECT id FROM range(2) WHERE (1 DIV id IS NOT NULL) OR NOT(1 DIV id IS NOT NULL)"
    yield (
        "c_cr5_checks_136",
        "SELECT id FROM range(2) WHERE 1 DIV id>0 AND (NOT(id BETWEEN 1 AND 2) AND (id BETWEEN 1 AND 2))",
    )
    yield "c_cr5_checks_137", "SELECT id FROM range(4) ORDER BY id,1 DIV id"
    yield "c_cr5_checks_138", "SELECT id FROM range(4) ORDER BY id,1 DIV id LIMIT 1"
    yield "c_cr5_checks_139", "SELECT id FROM range(4) ORDER BY id,1 DIV id LIMIT 3"
    yield "c_cr5_checks_140", "SELECT id FROM range(4) ORDER BY id,1 DIV id LIMIT 10"
    yield "c_cr5_checks_141", "SELECT id FROM range(4) ORDER BY id,1 DIV id LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_142", "SELECT id FROM range(4) ORDER BY id DESC,1 DIV id"
    yield "c_cr5_checks_143", "SELECT id FROM range(4) ORDER BY id DESC,1 DIV id LIMIT 1"
    yield "c_cr5_checks_144", "SELECT id FROM range(4) ORDER BY id DESC,1 DIV id LIMIT 3"
    yield "c_cr5_checks_145", "SELECT id FROM range(4) ORDER BY id DESC,1 DIV id LIMIT 10"
    yield "c_cr5_checks_146", "SELECT id FROM range(4) ORDER BY id DESC,1 DIV id LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_152", "SELECT id FROM range(4) ORDER BY id+0,1 DIV id"
    yield "c_cr5_checks_153", "SELECT id FROM range(4) ORDER BY id+0,1 DIV id LIMIT 1"
    yield "c_cr5_checks_154", "SELECT id FROM range(4) ORDER BY id+0,1 DIV id LIMIT 3"
    yield "c_cr5_checks_155", "SELECT id FROM range(4) ORDER BY id+0,1 DIV id LIMIT 10"
    yield "c_cr5_checks_156", "SELECT id FROM range(4) ORDER BY id+0,1 DIV id LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_157", "SELECT id FROM range(4) ORDER BY id+1,1 DIV id"
    yield "c_cr5_checks_158", "SELECT id FROM range(4) ORDER BY id+1,1 DIV id LIMIT 1"
    yield "c_cr5_checks_159", "SELECT id FROM range(4) ORDER BY id+1,1 DIV id LIMIT 3"
    yield "c_cr5_checks_160", "SELECT id FROM range(4) ORDER BY id+1,1 DIV id LIMIT 10"
    yield "c_cr5_checks_161", "SELECT id FROM range(4) ORDER BY id+1,1 DIV id LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_167", "SELECT id FROM range(4) ORDER BY id, id+9223372036854775807"
    yield "c_cr5_checks_168", "SELECT id FROM range(4) ORDER BY id, id+9223372036854775807 LIMIT 1"
    yield "c_cr5_checks_169", "SELECT id FROM range(4) ORDER BY id, id+9223372036854775807 LIMIT 3"
    yield "c_cr5_checks_170", "SELECT id FROM range(4) ORDER BY id, id+9223372036854775807 LIMIT 10"
    yield "c_cr5_checks_171", "SELECT id FROM range(4) ORDER BY id, id+9223372036854775807 LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_172", "SELECT id FROM range(4) ORDER BY id,CAST(IF(id=0,'z','2') AS INT)"
    yield "c_cr5_checks_173", "SELECT id FROM range(4) ORDER BY id,CAST(IF(id=0,'z','2') AS INT) LIMIT 1"
    yield "c_cr5_checks_174", "SELECT id FROM range(4) ORDER BY id,CAST(IF(id=0,'z','2') AS INT) LIMIT 3"
    yield "c_cr5_checks_175", "SELECT id FROM range(4) ORDER BY id,CAST(IF(id=0,'z','2') AS INT) LIMIT 10"
    yield "c_cr5_checks_176", "SELECT id FROM range(4) ORDER BY id,CAST(IF(id=0,'z','2') AS INT) LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_184", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 4 OFFSET 1) LIMIT 1"
    yield "c_cr5_checks_185", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 5 OFFSET 1) LIMIT 1"
    yield "c_cr5_checks_186", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 6 OFFSET 1) LIMIT 1"
    yield "c_cr5_checks_187", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 2 OFFSET 1) LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_188", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1 OFFSET 1"
    yield "c_cr5_checks_194", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 4 OFFSET 1) LIMIT 2"
    yield "c_cr5_checks_195", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 5 OFFSET 1) LIMIT 2"
    yield "c_cr5_checks_196", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 6 OFFSET 1) LIMIT 2"
    yield "c_cr5_checks_197", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 2 OFFSET 1) OFFSET 1"
    yield "c_cr5_checks_198", "SELECT x FROM (SELECT id,10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) OFFSET 1"
    yield "c_cr5_checks_235", "SELECT id BETWEEN 0.0000000000000000001 AND 1 DIV id z FROM range(3)"
    yield "c_cr5_checks_236", "SELECT id BETWEEN 0.0000000000000000001 AND 1 z FROM range(3)"
    yield "c_cr5_checks_238", "SELECT +id BETWEEN 0.0000000000000000001 AND 1 DIV id z FROM range(3)"
    yield "c_cr5_checks_239", "SELECT +id BETWEEN 0.0000000000000000001 AND 1 z FROM range(3)"
    yield "c_cr5_checks_241", "SELECT 1 DIV id BETWEEN 0.0000000000000000001 AND 1 DIV id z FROM range(3)"
    yield "c_cr5_checks_244", "SELECT id BETWEEN 1.0 AND 1 DIV id z FROM range(3)"
    yield "c_cr5_checks_247", "SELECT +id BETWEEN 1.0 AND 1 DIV id z FROM range(3)"
    yield "c_cr5_checks_250", "SELECT 1 DIV id BETWEEN 1.0 AND 1 DIV id z FROM range(3)"
    yield "c_cr5_checks_271", "SELECT unary_plus(id) FROM range(3)"
    yield "c_cr5_checks_276", "SELECT unary_minus(id) FROM range(3)"
    yield "c_cr5_fable_c73", "SELECT CASE END"
    yield "c_cr5_fable_b1", "SELECT rand() BETWEEN 0 AND 1, rand(1) BETWEEN 0.2 AND 0.3 FROM range(4)"
    yield (
        "c_cr5_fable_b20",
        "SELECT id BETWEEN 1.5 AND 2, id BETWEEN 1 AND 2.5E0, id BETWEEN '1' AND 2, 1.5 BETWEEN id AND 3 FROM range(4)",
    )
    yield "c_cr5_fable_l85", "SELECT id FROM range(5) ORDER BY id ASC NULLS FIRST, 10 DIV id"
    yield "c_cr5_fable_l86", "SELECT id FROM range(5) ORDER BY id, 10 DIV id"
    yield "c_cr5_fable_l87", "SELECT id FROM range(5) ORDER BY id + 0, 10 DIV id"
    yield (
        "c_cr5_fable_l112",
        "SELECT id FROM (SELECT id FROM range(5) ORDER BY id DESC NULLS LAST) ORDER BY id DESC, 10 DIV id",
    )
    yield (
        "c_cr5_fable_l116",
        "SELECT x FROM (SELECT id x FROM range(5) ORDER BY id DESC LIMIT 5) ORDER BY x DESC, 10 DIV x",
    )
    yield (
        "c_cr5_fable_l117",
        "SELECT id FROM (SELECT id FROM range(5) ORDER BY id LIMIT 5) ORDER BY id + 0, 10 DIV id",
    )
    yield "c_cr5_fable_s1", "SELECT id FROM range(5) ORDER BY id % 3, 10 DIV (id - 2)"
    yield "c_cr5_fable_s3", "SELECT id FROM range(5) ORDER BY id DESC, 10 DIV id LIMIT 2"
    yield "c_cr5_fable_s4", "SELECT id FROM range(5) ORDER BY id, 10 DIV id LIMIT 2"
    yield "c_cr5_fable_s5", "SELECT id FROM range(5) ORDER BY id % 3, 10 DIV (id - 2) LIMIT 2"
    yield "c_cr5_fable_s14", "SELECT id FROM range(5) WHERE id = 0 ORDER BY 10 DIV id LIMIT 3"
    yield "c_cr5_fable_s15", "SELECT id FROM range(5) WHERE id < 2 ORDER BY id, 10 DIV id"
    yield "c_cr5_fable_s20", "SELECT id FROM range(5) ORDER BY id, id + 9223372036854775807"
    yield "c_cr5_fable_s21", "SELECT id FROM range(5) ORDER BY id, CAST(IF(id = 0, 'x', '1') AS INT)"
    yield "c_cr5_fable_s22", "SELECT id FROM range(5) ORDER BY -id, 10 DIV id, id"
    yield "c_cr5_fable_s23", "SELECT id, 10 DIV (id + 1) FROM range(5) ORDER BY id, 10 DIV id"
    yield "c_cr5_fable_s25", "SELECT id FROM (SELECT id FROM range(5) ORDER BY id, 10 DIV id LIMIT 3) WHERE id > 1"
    yield "c_cr5_fable_s26", "SELECT rand(1), rand(1) BETWEEN 0.2 AND 0.3 FROM range(4)"
    yield "c_cr5_fable_s27", "SELECT rand(1) BETWEEN 0.2 AND 0.3 FROM range(4)"
    yield "c_cr5_fable_s28", "SELECT rand(1) BETWEEN 0.2 AND 0.7 FROM range(4)"
    yield "c_cr5_fable_s30", "SELECT rand() BETWEEN 0 AND 1, rand(1) FROM range(4)"
    yield "c_cr5_fable_s31", "SELECT rand(1), rand(1) FROM range(4)"
    yield "c_cr5_fable_s32", "SELECT rand(2) BETWEEN 0 AND 1, rand(1) BETWEEN 0.2 AND 0.7 FROM range(4)"
    yield "c_cr5_fable_s33", "SELECT rand(1) + 1 BETWEEN 1.2 AND 1.7, rand(1) NOT BETWEEN 0.2 AND 0.7 FROM range(4)"
    yield "c_cr5_fable_s34", "SELECT 1.5 BETWEEN id AND 3 FROM range(4)"
    yield (
        "c_cr5_fable_s37",
        "SELECT 2 BETWEEN id AND 3, 2 BETWEEN 1 AND id, 1.5 BETWEEN 1 AND id, 1.5 BETWEEN 1.0 AND 3.0, 1.5 BETWEEN id AND id, 15 BETWEEN id AND 3.5 FROM range(4)",
    )
    yield (
        "c_cr5_fable_s39",
        "SELECT CAST(id AS INT) BETWEEN 0.5 AND 3, CAST(1.5 AS DECIMAL(38,1)) BETWEEN id AND 3, CAST(1.5 AS DECIMAL(38,18)) BETWEEN id AND 3 FROM range(4)",
    )
    yield (
        "c_cr5_fable_nw1",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) ORDER BY id % 3, 10 DIV (id - 2)"),
    )
    yield (
        "c_cr5_fable_nw3",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) ORDER BY id DESC, 10 DIV id LIMIT 2"),
    )
    yield (
        "c_cr5_fable_nw4",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) ORDER BY id, 10 DIV id LIMIT 2"),
    )
    yield (
        "c_cr5_fable_nw5",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) ORDER BY id % 3, 10 DIV (id - 2) LIMIT 2"),
    )
    yield (
        "c_cr5_fable_nw14",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) WHERE id = 0 ORDER BY 10 DIV id LIMIT 3"),
    )
    yield (
        "c_cr5_fable_nw15",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) WHERE id < 2 ORDER BY id, 10 DIV id"),
    )
    yield "c_cr5_fable_t22", "SELECT E'a\\n'"
    yield "c_cr5_fable_t26", "SELECT DATE 'x'"
    yield "c_cr5_fable_t34", "SELECT 1_000"
    yield "c_cr5_fable_x0", "SELECT 1a"
    yield "c_cr5_fable_x1", "SELECT 1x FROM range(1)"
    yield "c_cr5_fable_x2", "SELECT 1_000 FROM range(1)"
    yield "c_cr5_fable_x3", "SELECT 2d2"
    yield "c_cr5_fable_x4", "SELECT 1e"
    yield "c_cr5_fable_x5", "SELECT 1abc x"
    yield "c_cr5_fable_x6", "SELECT 1.5a"
    yield "c_cr5_fable_x7", "SELECT 1.a"
    yield "c_cr5_fable_x9", "SELECT 1e5x"
    yield "c_cr5_fable_x11", "SELECT 1__"
    yield "c_cr5_fable_x12", "SELECT id FROM range(3) WHERE id = 1a"
    yield "c_cr5_fable_x14", "SELECT 1id FROM (SELECT id 1id FROM range(1))"
    yield "c_cr5_fable_x15", "SELECT 1L2"
    yield "c_cr5_fable_x19", "SELECT .1e"
    yield "c_cr5_fable_x21", "SELECT 1e-x"
    yield (
        "c_cr5_fable_x24",
        "SELECT 1.5 BETWEEN id AND 3.0, 1.5 BETWEEN id AND 30, 1.5 BETWEEN CAST(id AS INT) AND 3, 15 BETWEEN id AND 3.5, 1.5E0 BETWEEN id AND 3, CAST(1 AS DECIMAL(10,0)) BETWEEN id AND 3 FROM range(4)",
    )
    yield (
        "c_cr5_fable_x27",
        "SELECT id BETWEEN 1.5 AND 3, id NOT BETWEEN 1.5 AND 3, 1.5 NOT BETWEEN id AND 3 FROM range(4)",
    )
    yield "c_cr5_fable_k0_24", "SELECT id FROM range(3) WHERE id = 0 OR (10 DIV id > 2 AND 10 DIV id < 20)"
    yield (
        "c_cr5_fable_k1_17",
        configured(
            "codegen.wholeStage", "false", "SELECT id FROM range(3) WHERE id > 0 AND 10 DIV id > 1 AND 10 DIV id < 20"
        ),
    )
    yield (
        "c_cr5_fable_k1_20",
        configured("codegen.wholeStage", "false", "SELECT id FROM range(5) ORDER BY id, 10 DIV id"),
    )
    yield (
        "c_cr5_fable_k1_24",
        configured(
            "codegen.wholeStage",
            "false",
            "SELECT id FROM range(3) WHERE id = 0 OR (10 DIV id > 2 AND 10 DIV id < 20)",
        ),
    )
    yield (
        "c_cr5_fable_k2_20",
        configured(
            "codegen.wholeStage",
            "false",
            configured("codegen.factoryMode", "NO_CODEGEN", "SELECT id FROM range(5) ORDER BY id, 10 DIV id"),
        ),
    )
    yield "c_cr5_fable_k12_20", configured("codegen.maxFields", "1", "SELECT id FROM range(5) ORDER BY id, 10 DIV id")
    yield (
        "c_cr5_fable_k12_24",
        configured(
            "codegen.maxFields", "1", "SELECT id FROM range(3) WHERE id = 0 OR (10 DIV id > 2 AND 10 DIV id < 20)"
        ),
    )
    yield (
        "c_cr5_opus_btw_sort",
        "SELECT id FROM range(3) ORDER BY id <> 2 AND (10 DIV (id-2)) BETWEEN -100 AND 100, id",
    )
    yield "c_cr5_opus_btw_rand", "SELECT rand(7) BETWEEN 0.3 AND 0.6 x FROM range(5)"
    yield "c_cr5_opus_rand_plain", "SELECT rand(7) x FROM range(5)"
    yield "c_cr5_opus_rand_btw_with_val", "SELECT rand(7) r, rand(7) BETWEEN 0.3 AND 0.6 x FROM range(5)"
    yield "c_cr5_opus_rand_btw_sub", "SELECT r, r BETWEEN 0.3 AND 0.6 FROM (SELECT rand(7) r FROM range(5))"
    yield "c_cr5_opus_rand_btw_local", "SELECT rand(7) BETWEEN 0.3 AND 0.6 x FROM VALUES (1),(2),(3),(4),(5) t(a)"
    yield (
        "c_cr5_opus_sort_btw_limit",
        "SELECT id FROM range(3) ORDER BY id <> 2 AND (10 DIV (id-2)) BETWEEN -100 AND 100, id LIMIT 1",
    )
    yield (
        "c_cr5_opus_sort_btw_desc",
        "SELECT id FROM range(3) ORDER BY id = 2 OR (10 DIV (id-2)) BETWEEN -100 AND 100 DESC, id",
    )
    yield (
        "c_cr5_opus_sort_btw_local",
        "SELECT a FROM VALUES (0),(1),(2) t(a) ORDER BY a <> 0 AND (10 DIV a) BETWEEN 1 AND 100, a",
    )
    yield (
        "c_cr5_opus_filter_btw_local",
        "SELECT a FROM VALUES (0),(1),(2) t(a) WHERE a <> 0 AND (10 DIV a) BETWEEN 1 AND 100",
    )
    yield (
        "c_cr5_opus_filter_btw_local_off",
        "SELECT a FROM (SELECT * FROM VALUES (0),(1),(2) t(a) OFFSET 0) WHERE a <> 0 AND (10 DIV a) BETWEEN 1 AND 100",
    )
    yield (
        "c_cr5_opus_proj_btw_nested",
        "SELECT id <> 2 AND ((10 DIV (id-2)) BETWEEN -100 AND 100) BETWEEN false AND true FROM range(3)",
    )
    yield (
        "c_cr5_opus_cse_cross_proj_offset",
        "SELECT id <> 2 AND 10 DIV (id-2) > -100 AND 10 DIV (id-2) < 100 FROM range(3) OFFSET 1",
    )
    yield "c_cr5_opus_cse_limit1", "SELECT id <> 0 AND 10 DIV id > 0 AND 10 DIV id < 100 FROM range(3) LIMIT 1"
    yield "c_cr5_opus_sort_range_two_keys", "SELECT id FROM range(5) ORDER BY id, 10 DIV (id-2)"
    yield "c_cr5_opus_sort_range_two_keys_desc", "SELECT id FROM range(5,0,-1) ORDER BY id DESC, 10 DIV (id-2)"
    yield "c_cr5_opus_k2_unique_first", "SELECT id FROM range(5) ORDER BY id % 5, 10 DIV (id-2)"
    yield "c_cr5_opus_k2_ties_other_group", "SELECT id FROM range(5) ORDER BY id = 2, id % 2, 10 DIV (id-2)"
    yield "c_cr5_opus_k2_desc_unique", "SELECT id FROM range(5) ORDER BY id DESC, 10 DIV (id-2)"
    yield "c_cr5_opus_k2_topk_unique", "SELECT id FROM range(5) ORDER BY id DESC, 10 DIV (id-2) LIMIT 2"
    yield "c_cr5_opus_k2_topk_unique_asc", "SELECT id FROM range(5) ORDER BY -id, 10 DIV (id-2) LIMIT 2"
    yield "c_cr5_opus_k1_topk_filter_one", "SELECT id FROM range(5) WHERE id = 2 ORDER BY 10 DIV (id-2) LIMIT 3"
    yield "c_cr5_opus_k1_sort_filter_one_desc", "SELECT id FROM range(5) WHERE id = 2 ORDER BY id DESC, 10 DIV (id-2)"
    yield "c_cr5_opus_k2_null_first", "SELECT id FROM range(4) ORDER BY IF(id=2, NULL, id), 10 DIV (id-2)"
    yield "c_cr5_opus_k2_string_prefix", "SELECT id FROM range(5) ORDER BY CAST(id AS STRING), 10 DIV (id-2)"
    yield "c_cr5_opus_k2_double", "SELECT id FROM range(5) ORDER BY CAST(id AS DOUBLE), 10 DIV (id-2)"
    yield "c_cr5_opus_k2_overflow", "SELECT id FROM range(3) ORDER BY id DESC, id + 9223372036854775806"
    yield (
        "c_cr5_opus_wl_filter_limit",
        "SELECT a FROM (SELECT * FROM VALUES (0),(1),(2) t(a) LIMIT 3) WHERE a <> 0 AND (10 DIV a) BETWEEN 1 AND 100",
    )
    yield (
        "c_cr5_opus_wl_filter_sub_proj",
        "SELECT a FROM (SELECT a, a + 1 b FROM VALUES (0),(1),(2) t(a)) WHERE a <> 0 AND (10 DIV a) BETWEEN 1 AND 100",
    )
    yield (
        "c_cr5_opus_wl_filter_or",
        "SELECT a FROM VALUES (0),(1),(2) t(a) WHERE a = 0 OR (10 DIV a) BETWEEN 1 AND 100",
    )
    yield (
        "c_cr5_opus_nested_btw1",
        "SELECT ((10 DIV (id-2)) BETWEEN -100 AND 100) BETWEEN false AND true FROM range(2)",
    )
    yield "c_cr5_opus_nested_btw2", "SELECT ((id+1) BETWEEN 0 AND 5) BETWEEN false AND true FROM range(2)"
    yield "c_cr5_opus_nested_btw5", "SELECT IF((id*2) BETWEEN 0 AND 3, 1, 0) BETWEEN 0 AND 1 FROM range(3)"
    yield "c_cr5_frames_274", lambda s: s.range(1).select(F.lit(1.234567891e19))
    yield (
        "c_cr5_fable_df19",
        lambda s: s.range(5).sort(F.col("id").desc()).sort(F.col("id").desc(), F.expr("10 div id")),
    )
    yield "c_cr5_fable_df26", lambda s: s.range(5).sort(F.col("id").asc_nulls_last()).sort("id", F.expr("10 div id"))
    yield (
        "c_cr5_opus_sort_btw_df",
        lambda s: s.range(3).orderBy(F.expr("id <> 2 AND (10 DIV (id-2)) BETWEEN -100 AND 100"), "id"),
    )
    yield "c_cr5_opus_k2_df", lambda s: s.range(5).orderBy(F.col("id").desc(), F.expr("10 div (id-2)"))
    yield (
        "c_cr5_opus_wl_filter_df",
        lambda s: s.createDataFrame([(0,), (1,), (2,)], ["a"]).filter("a <> 0 AND (10 div a) BETWEEN 1 AND 100"),
    )

    def lit(x):
        return F.lit(Decimal(x))

    for key, values in {
        "lit_dec": ("1.50", "1E-7", "0E-8"),
        "d1": ("1.50",),
        "d2": ("1E-7",),
        "d3": ("0E-8",),
        "d4": ("0.0000001",),
        "d5": ("1E+2",),
        "d6": ("-1.5", "0", "123"),
    }.items():
        yield "c_cr5_fable_" + key, lambda s, v=values: s.range(1).select(*(lit(i) for i in v))
    yield "c_cr5_fable_d7", lambda s: s.range(1).select(lit("1.5") + F.col("id"), lit("1.5") > F.col("id"))
    yield "c_cr5_fable_d8", lambda s: s.range(4).select(lit("1.5").between(F.col("id"), F.lit(3)))
