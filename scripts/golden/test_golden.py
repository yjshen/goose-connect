"""Synthetic checks, with no Spark installation or server required."""

from datetime import date, datetime, timedelta
from decimal import Decimal
import unittest
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch
import time

import runner

from extract import ANSI, blocks, config, select, single_row
from golden import (EXACT_GOLDENS, SEEDED_GOLDENS, SESSION_ZONE, TIME_ZONE, ansi_off, classify, compare_rows,
                    encode, exact, format_date, format_timestamp, hive, ordered, zone_info)


def block(query, schema="struct<>", output=""):
    return f"-- !query\n{query}\n-- !query schema\n{schema}\n-- !query output\n{output}\n\n\n"


def reference(typ, rows, query="SELECT x"):
    return {"query": query, "schema": f"struct<x:{typ}>", "expected": {"rows": rows}}


def observed(typ, values):
    return {"schema": f"struct<x:{typ}>", "fields": [["x", typ, True]], "rows": encode([[v] for v in values])}


class GoldenTest(unittest.TestCase):
    def test_wire_metadata_and_timezone(self):
        self.assertEqual(time.localtime(0)[:6], (1970, 1, 1, 0, 0, 0))
        exc = Mock()
        exc.getCondition.return_value = "DIVIDE_BY_ZERO"
        exc.getSqlState.return_value = "22012"
        rpc = exc.__context__ = Mock()
        rpc.code.return_value.name = "INTERNAL"
        rpc.details.return_value = "UNIMPLEMENTED [U-fake]: ignored"
        info = Mock(reason="org.apache.spark.SparkArithmeticException", domain="org.apache.spark",
                    metadata={"messageParameters": '{"config":"ansi"}'})
        with patch.object(runner, "wire_info", return_value=info):
            result = runner.error(exc)
            self.assertEqual(result["condition"], "DIVIDE_BY_ZERO")
            self.assertEqual(result["sql_state"], "22012")
            self.assertEqual(result["exception"], type(exc).__name__)
            self.assertEqual(result["grpc_code"], "INTERNAL")
            self.assertEqual(result["parameters"], {"config":"ansi"})
            self.assertIsNone(result["rejection_id"])
            info.metadata = {"rejectionId": "U-type"}
            self.assertEqual(runner.error(exc)["rejection_id"], "U-type")

    def test_blocks(self):
        text = (block("SELECT a,\nb", "struct<a:int,b:string>", "1\t x \n2\t")
                + block("SELECT bad", output='org.Ex\n{\n "errorClass": "BAD", "sqlState": "42001", "messageParameters": {"x":"1"}\n}')
                + block("SELECT worse", output="java.lang.ArithmeticException\nboom")
                + block("SELECT ''", "struct<x:string>")
                + block("SELECT x FROM t", "struct<x:string>"))
        rows, bad, worse, empty, none = blocks(text)
        self.assertEqual(rows, (1, "SELECT a,\nb", "struct<a:int,b:string>", {"rows": ["1\t x ", "2\t"]}))
        self.assertEqual(bad[3], {"exception": "org.Ex", "errorClass": "BAD", "sqlState": "42001", "parameters": {"x":"1"}})
        self.assertEqual(worse[3], {"exception": "java.lang.ArithmeticException", "errorClass": None, "sqlState": None, "parameters": {}})
        self.assertEqual((empty[3], none[3]), ({"rows": [""]}, {"rows": []}))
        literal = block(r"SELECT '\n', '\t'", "struct<\n:string,\t:string>", "\n\t\t")
        self.assertEqual(next(blocks(literal))[3], {"rows": ["\n\t\t"]})

    def test_selection(self):
        conf = config("nonansi/f.sql.out", "--IMPORT f.sql")
        self.assertEqual(conf, {ANSI: "false"})
        self.assertIsNone(config("f", f"--CONFIG_DIM1 {ANSI}=true\n--CONFIG_DIM1 other=1"))
        statements = ["CREATE OR REPLACE TEMP FUNCTION db.`Foo`", "SELECT DB.foo(1)",
                      "CACHE TABLE bar", "SELECT bar", "SELECT * FROM range(2), db.hidden",
                      "SELECT * FROM (SELECT * FROM other)", "WITH t AS (SELECT 1) INSERT INTO x TABLE t",
                      "/* nested /* from t */ */ SELECT 'foo', foobar -- FROM db",
                      "WITH a(x) AS (VALUES (1)), b AS (SELECT * FROM a) SELECT * FROM b",
                      "SET spark.sql.ansi.enabled=false", "SELECT 3"]
        selected = select("nonansi/f.sql.out", conf, "".join(map(block, statements)))
        self.assertEqual([c["case"] for c in selected], ["g_nonansi_f_8", "g_nonansi_f_9"])

    def test_hive(self):
        self.assertEqual(encode(Decimal("1.2300")), "1.2300")
        self.assertEqual(encode(Decimal("1E+4")), "10000")
        self.assertEqual(encode(date(2020, 1, 2)), {"date_days": 18263})
        with self.assertRaisesRegex(ValueError, "zone"):
            encode(datetime(2020, 1, 2, 0, 3, 0, 1200))
        self.assertEqual(hive(None, "int"), "NULL")
        self.assertEqual(hive([True, False, None], "array<boolean>"), "[true,false,null]")
        self.assertEqual(hive([["a,b", None], []], "array<array<string>>"), '[["a,b",null],[]]')

    def test_floats(self):
        typ = "array<float>"
        case = reference(typ, ["[0.1,NaN,Infinity,-Infinity,-0.0,null]"])
        values = [0.10000000149011612, float("nan"), float("inf"), float("-inf"), -0.0, None]
        self.assertEqual(classify(case, observed(typ, [values]), {})[0], "equal")
        values[4] = 0.0
        self.assertEqual(classify(case, observed(typ, [values]), {})[0], "mismatch")
        self.assertEqual(classify(reference("double", ["0.1"]), observed("double", values[:1]), {})[0],
                         "mismatch")

    def test_comparison(self):
        case = reference("int", ["1", "2", "1"], "SELECT 'order by' FROM (SELECT x ORDER BY x)")
        result = observed("int", [1, 1, 2])
        self.assertEqual(classify(case, result, {})[0], "equal")
        self.assertEqual(classify(case, observed("int", [1, 2]), {})[0], "mismatch")
        self.assertFalse(ordered("SELECT row_number() OVER (ORDER BY x) -- ORDER BY\n"))
        case["query"] += " ORDER /* x */ BY x"
        self.assertEqual(classify(case, result, {})[0], "mismatch")
        self.assertEqual(classify(case, observed("bigint", [1, 2, 1]), {})[0], "mismatch")
        self.assertEqual(classify(reference("variant", []), observed("variant", []), {})[0], "unsupported-type")

    def test_typed_null_tab_and_nullability(self):
        null = reference("string", ["NULL"])
        self.assertEqual(classify(null, observed("string", [None]), {})[0], "equal")
        self.assertEqual(classify(null, observed("string", ["NULL"]), {})[0], "mismatch")
        literal = reference("string", ["NULL"], "SELECT 'NULL' AS x")
        self.assertEqual(classify(literal, observed("string", ["NULL"]), {})[0], "equal")
        self.assertEqual(classify(literal, observed("string", [None]), {})[0], "mismatch")
        mixed = {"query": "SELECT CAST(NULL AS STRING) AS x, 'NULL' AS y",
                 "schema": "struct<x:string,y:string>", "expected": {"rows": ["NULL\tNULL"]}}
        pair = {"schema": mixed["schema"], "fields": [["x", "string", True], ["y", "string", True]],
                "rows": [[None, "NULL"]]}
        self.assertEqual(classify(mixed, pair, {})[0], "equal")
        self.assertEqual(classify(mixed, dict(pair, rows=[["NULL", None]]), {})[0], "mismatch")
        # A COLLATE clause keeps the literal a string.
        from golden import null_literals
        for query, found in (
            ("SELECT 'NULL' COLLATE UTF8_BINARY AS c", {0}),
            ("SELECT 'NULL' collate utf8_lcase", {0}),
            ("SELECT 'NULL' COLLATE system.builtin.UNICODE_CI c", {0}),
            ("SELECT 1, 'NULL' COLLATE `UTF8_LCASE` AS c FROM t", {1}),
            ("SELECT 'NULL' COLLATE UTF8_LCASE || 'x' AS c", set()),
            ("SELECT NULL COLLATE UTF8_LCASE AS c", set()),
            ("SELECT upper('NULL' COLLATE UTF8_LCASE)", set()),
        ):
            self.assertEqual(null_literals(query, 2 if query.startswith("SELECT 1,") else 1), found, query)
        collated = "string collate UTF8_BINARY"
        literal = {"case": "g_null", "query": "SELECT 'NULL' COLLATE UTF8_BINARY AS c",
                   "schema": f"struct<c:{collated}>", "expected": {"rows": ["NULL"]}}
        seen = lambda rows: {"schema": literal["schema"], "fields": [["c", collated, True]], "rows": rows}
        self.assertEqual(classify(literal, seen([["NULL"]]), {})[0], "equal")
        self.assertEqual(classify(literal, seen([[None]]), {})[0], "mismatch")
        tab = reference("string", ["x\ty"])
        self.assertEqual(classify(tab, observed("string", ["x\ty"]), {})[0], "equal")
        tab["fields"] = [["x","string",False]]
        self.assertEqual(classify(tab, observed("string", ["x\ty"]), {})[0], "mismatch")

    def test_peer_order(self):
        case = {"query": "SELECT x,y FROM t ORDER BY x DESC NULLS LAST", "schema": "struct<x:int,y:string>",
                "expected": {"rows": ["2\ta", "2\tb", "1\tc"]}}
        def check(rows):
            actual = {"schema": case["schema"], "fields": [["x","int",False],["y","string",True]], "rows": rows}
            return classify(case, actual, {})[0]
        self.assertEqual(check([[2,"b"],[2,"a"],[1,"c"]]), "equal")
        self.assertEqual(check([[2,"b"],[2,"b"],[1,"c"]]), "mismatch")
        self.assertEqual(check([[1,"c"],[2,"a"],[2,"b"]]), "mismatch")
        case["query"] += ", 2"
        self.assertEqual(check([[2,"b"],[2,"a"],[1,"c"]]), "mismatch")

    def test_errors_and_ansi_off_mutation(self):
        query = "SELECT 1 DIV 0"
        expected = {"exception": "org.apache.spark.SparkArithmeticException",
                    "errorClass": "DIVIDE_BY_ZERO", "sqlState": "22012", "parameters": {}}
        case = {"query": query, "expected": expected, "conf": {ANSI: "true"}}
        off = dict(reference("bigint", ["NULL"], query), file="nonansi/f.sql.out", conf={ANSI: "false"})
        oracles = ansi_off([off])
        error = {"condition": "DIVIDE_BY_ZERO", "sql_state": "22012", "grpc_code": "INTERNAL",
                 "reason": expected["exception"], "domain": "org.apache.spark", "exception": "ArithmeticException",
                 "parameters": {}}
        self.assertEqual(classify(case, error, {})[0], "equivalent-error")
        for mutation in ({"condition": None}, {"sql_state": None}, {"reason":"Other"}, {"grpc_code":"UNKNOWN"}):
            self.assertEqual(classify(case, dict(error, **mutation), {})[0], "error-class")
        # Mutate the required ANSI exception into its perfectly matching legacy result.
        null = observed("bigint", [None])
        self.assertEqual(classify(case, null, oracles)[0], "B-unverifiable")
        legacy = dict(null, query=query, conf={ANSI:"false"})
        self.assertEqual(classify(case, null, oracles, legacy)[0], "B-unverifiable")
        with self.assertRaisesRegex(ValueError, "configuration"):
            classify(case, legacy, oracles)
        witness = dict(legacy, conf={ANSI:"true"})
        self.assertEqual(classify(case, null, oracles, witness)[0], "B-verified")
        for exception in ("ExtendedAnalysisException", "ParseException"):
            bad = dict(case, expected=dict(expected, exception=exception))
            self.assertEqual(classify(bad, null, oracles, witness)[0], "mismatch")
        self.assertEqual(classify(case, observed("bigint", [0]), oracles)[0], "mismatch")
        # An oracle from another session zone cannot refute the case.
        utc_off = dict(off, conf={ANSI: "false", TIME_ZONE: "UTC"})
        self.assertEqual(classify(case, observed("bigint", [0]), ansi_off([utc_off]))[0], "B-unverifiable")
        u =dict(error, grpc_code="UNIMPLEMENTED", condition=None, sql_state=None,
                 domain="goose-connect", reason="UNIMPLEMENTED", message="UNIMPLEMENTED [U-fake]: reason")
        with self.assertRaisesRegex(ValueError, "unnumbered"):
            classify(case, u, {})
        self.assertEqual(classify(case, dict(u, rejection_id="U-type"), {}), ("plan", "U-type"))

    def test_coverage_floor_and_rejection_ratchet(self):
        compare = Path(__file__).with_name("compare")
        cases = list(map(json.loads, compare.with_name("cases.jsonl").read_text().splitlines()))
        with TemporaryDirectory() as tmp:
            actual, caps, ledger = (Path(tmp) / name for name in ("actual", "caps", "ledger"))
            ledger.write_text("")
            with actual.open("w") as out:
                for case in cases:
                    print(json.dumps({"case": case["case"], "grpc_code": "UNIMPLEMENTED",
                                      "reason": "UNIMPLEMENTED", "domain": "goose-connect",
                                      "rejection_id": "U-type"}), file=out)

            def check(*args):
                return subprocess.run([sys.executable, "-B", str(compare), str(actual), "--ledger", str(ledger),
                                       "--strict", *args], text=True, capture_output=True)

            result = check("--min-pass", "485")
            self.assertEqual(result.returncode, 1)
            self.assertIn("below --min-pass: 0 < 485", result.stdout)
            for cap, code in [({}, 1), ({"U-type": len(cases)-1}, 1), ({"U-type": len(cases)}, 0)]:
                caps.write_text(json.dumps(cap))
                result = check("--min-pass", "0", "--ratchet", str(caps))
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual("U-type: rejection cap exceeded" in result.stdout, code == 1)
            caps.write_text('{"U-type": true}')
            self.assertEqual(check("--ratchet", str(caps)).returncode, 2)
            self.assertEqual(check("--min-pass", "-1").returncode, 2)

    def test_strict_manifest_and_ledger(self):
        compare = Path(__file__).with_name("compare")
        with TemporaryDirectory() as tmp:
            actual, ledger = Path(tmp)/"actual", Path(tmp)/"ledger"
            actual.write_text('{"case":"g_array_10","schema":"struct<x:int>","fields":[["x","int",true]],"rows":[[1]]}\n')
            result = subprocess.run([sys.executable, "-B", str(compare), str(actual)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("missing ledger (mismatch)", result.stdout)
            self.assertIn(" goose=", result.stdout)
            ledger.write_text("| M-test | mismatch | test | test | test | g_array_10 |\n")
            result = subprocess.run([sys.executable, "-B", str(compare), str(actual), "--ledger", str(ledger),
                                     "--strict"], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("incomplete manifest", result.stderr)
            cases = list(map(json.loads, compare.with_name("cases.jsonl").read_text().splitlines()))
            plan = {"grpc_code":"UNIMPLEMENTED", "reason":"UNIMPLEMENTED", "domain":"goose-connect",
                    "rejection_id":"U-type"}
            with actual.open("a") as out:
                for c in cases:
                    if c["case"] != "g_array_10":
                        print(json.dumps(dict(plan, case=c["case"])), file=out)
            result = subprocess.run(result.args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("blocking mismatch", result.stdout)

    def test_seeded_golden_d8_and_complement(self):
        c_rand = {
            "case": "g_random_1", "file": "random.sql.out", "query": "SELECT rand(0)",
            "conf": {"spark.sql.ansi.enabled": "true"}, "schema": "struct<rand(0):double>",
            "expected": {"rows": ["0.7604953758285915"]},
        }
        rand0 = {"case": "g_random_1", "schema": "struct<rand(0):double>",
                 "fields": [["rand(0)", "double", False]], "rows": [[0.7604953758285915]]}
        self.assertNotIn("g_random_1", SEEDED_GOLDENS)
        self.assertIn("g_random_1", EXACT_GOLDENS)
        self.assertEqual(classify(c_rand, rand0, {}), ("equal", None))
        for bad in ({**rand0, "rows": [[0.193]]},
                    {**rand0, "rows": [["0.7604953758285915"]]},
                    {**rand0, "fields": [["rand(0)", "double", True]]},
                    {**rand0, "fields": [["rand(0)", "float", False]]},
                    {**rand0, "rows": [[0.7604953758285915], [0.7604953758285915]]}):
            self.assertEqual(classify(c_rand, bad, {}), ("mismatch", None))

        c_values = {
            "case": "g_random_61", "file": "random.sql.out",
            "query": "SELECT randstr(10, 0) AS result FROM VALUES (0), (1), (2) tab(col)",
            "conf": {"spark.sql.ansi.enabled": "true"}, "schema": "struct<result:string>",
            "expected": {"rows": ["ceV0PXaR2I", "fYxVfArnv7", "iSIv0VT2XL"]},
        }
        good = {"case": "g_random_61", "schema": "struct<result:string>",
                "fields": [["result", "string", False]],
                "rows": [["ceV0PXaR2I"], ["lBhHi56d0u"], ["CtuwSOTLiL"]]}
        self.assertEqual(classify(c_values, good, {}), ("D8", "D8-seeded-random"))
        for bad in ({**good, "rows": [["ceV0PXaR2I"], ["lBhHi56d0u"]]},
                    {**good, "rows": [["ceV0PXaR2I"], ["lBhHi56d0u"], ["CtuwSOTLi!"]]},
                    {**good, "rows": [["ceV0PXaR2I"], ["lBhHi56d0u"], ["short"]]},
                    {**good, "fields": [["result", "string", True]]}):
            self.assertEqual(classify(c_values, bad, {}), ("mismatch", None))
        c_uniform = {
            "case": "g_random_26", "file": "random.sql.out",
            "query": "SELECT uniform(10, 20, 0) AS result FROM VALUES (0), (1), (2) tab(col)",
            "conf": {"spark.sql.ansi.enabled": "true"}, "schema": "struct<result:int>",
            "expected": {"rows": ["15", "16", "17"]},
        }
        ints = {"case": "g_random_26", "schema": "struct<result:int>",
                "fields": [["result", "int", False]], "rows": [[17], [15], [10]]}
        self.assertEqual(classify(c_uniform, ints, {}), ("D8", "D8-seeded-random"))
        self.assertEqual(classify(c_uniform, {**ints, "rows": [[17], [15], [21]]}, {}), ("mismatch", None))
        self.assertEqual(classify(c_uniform, {**ints, "rows": [[17], [15], [20]]}, {}), ("mismatch", None))
        self.assertEqual(classify(c_uniform, {**ints, "rows": [[17], [15], [1.5]]}, {}), ("mismatch", None))

        err_case = {
            "case": "g_cast_1", "file": "cast.sql.out", "query": "SELECT CAST('a' AS INT)",
            "conf": {"spark.sql.ansi.enabled": "true"}, "schema": "",
            "expected": {
                "exception": "org.apache.spark.SparkNumberFormatException",
                "errorClass": "CAST_INVALID_INPUT", "sqlState": "22018",
                "parameters": {"expression": "'a'", "sourceType": '"STRING"', "targetType": '"INT"', "ansiConfig": '"spark.sql.ansi.enabled"'},
            },
        }
        err_ok = {
            "case": "g_cast_1", "grpc_code": "INTERNAL", "domain": "org.apache.spark",
            "reason": "org.apache.spark.SparkNumberFormatException",
            "exception": "NumberFormatException", "condition": "CAST_INVALID_INPUT", "sql_state": "22018",
            "parameters": {"expression": "'a'", "sourceType": '"STRING"', "targetType": '"INT"', "ansiConfig": '"spark.sql.ansi.enabled"'},
        }
        err_bad_key = {**err_ok, "parameters": {"wrong": "x"}}
        err_bad_type = {**err_ok, "parameters": {**err_ok["parameters"], "targetType": '"BIGINT"'}}
        self.assertEqual(classify(err_case, err_ok, {}), ("equivalent-error", None))
        self.assertEqual(classify(err_case, err_bad_key, {}), ("error-class", None))
        self.assertEqual(classify(err_case, err_bad_type, {}), ("error-class", None))

    def test_struct_width_and_typed_map_formatting(self):
        from decimal import Decimal
        from golden import compare_rows, encode, hive

        # Nested STRUCT with extra element must NEVER match a narrower schema.
        case = {
            "case": "g_struct_width",
            "query": "SELECT struct(1 AS a) AS x",
            "schema": "struct<x:struct<a:int>>",
            "expected": {"rows": ['{"a":1}']},
        }
        good = {"schema": "struct<x:struct<a:int>>", "fields": [["x", "struct<a:int>", False]], "rows": [[[1]]]}
        wide = {"schema": "struct<x:struct<a:int>>", "fields": [["x", "struct<a:int>", False]], "rows": [[[1, 2]]]}
        narrow = {"schema": "struct<x:struct<a:int>>", "fields": [["x", "struct<a:int>", False]], "rows": [[[]]]}
        self.assertEqual(compare_rows(case, good), "equal")
        self.assertEqual(compare_rows(case, wide), "mismatch")
        self.assertEqual(compare_rows(case, narrow), "mismatch")

        # MAP keys preserve types through encode() -> hive() matching HiveResult.scala.
        self.assertEqual(hive(encode({(1,): 2}), "map<struct<a:int>,int>"), '{{"a":1}:2}')
        self.assertEqual(hive(encode({float("nan"): 2}), "map<double,int>"), "{NaN:2}")
        self.assertEqual(hive(encode({Decimal("0.0000001"): 2}), "map<decimal(10,7),int>"), "{0.0000001:2}")

    def test_collated_string_types_formatting_and_classify(self):
        from golden import compare_rows, format_type, hive, parse_type, type_supported

        for typ in (
            "string collate UTF8_BINARY",
            "string collate UTF8_BINARY_RTRIM",
            "string collate UTF8_LCASE",
            "string collate UNICODE_CI_AI_RTRIM",
            "string collate sr_Cyrl_SRB_CI",
            "array<string collate UTF8_LCASE>",
            "map<string collate UNICODE,array<string collate UTF8_BINARY>>",
            "struct<x:string collate UTF8_LCASE_RTRIM,y:int>",
        ):
            self.assertTrue(type_supported(parse_type(typ)), typ)
            self.assertEqual(format_type(parse_type(typ)), typ)
        # Only `StringType.typeName` with a collation name is a collated string.
        for bad in ("string collate", "string collate ", "string  collate UNICODE", "string collate UTF8 LCASE",
                    "string collate UNICODE;", "STRING COLLATE UNICODE", "int collate UNICODE",
                    "varchar(3) collate UNICODE", "array<string collate>"):
            self.assertFalse(type_supported(parse_type(bad)), bad)

        # A collated string renders like any other string, quoted only when nested.
        self.assertEqual(hive("a b ", "string collate UTF8_BINARY_RTRIM"), "a b ")
        self.assertEqual(hive(["a", None], "array<string collate UTF8_LCASE>"), '["a",null]')
        self.assertEqual(hive({"map": [["k", "v"]]}, "map<string collate UNICODE,string collate UNICODE>"), '{"k":"v"}')
        self.assertEqual(hive(["a", 1], "struct<x:string collate UTF8_LCASE,y:int>"), '{"x":"a","y":1}')

        def case(typ, rows):
            return {"case": "g_collated", "query": "SELECT c", "schema": f"struct<c:{typ}>", "expected": {"rows": rows}}

        def seen(typ, rows):
            return {"schema": f"struct<c:{typ}>", "fields": [["c", typ, False]], "rows": rows}

        lcase = "string collate UTF8_LCASE"
        self.assertEqual(compare_rows(case(lcase, ["aaa"]), seen(lcase, [["aaa"]])), "equal")
        self.assertEqual(compare_rows(case(lcase, ["aaa"]), seen(lcase, [["AAA"]])), "mismatch")
        with self.assertRaisesRegex(ValueError, "non-string observation"):
            compare_rows(case(lcase, ["1"]), seen(lcase, [[1]]))
        nested = "array<string collate UNICODE>"
        self.assertEqual(compare_rows(case(nested, ['["b","a"]']), seen(nested, [[["b", "a"]]])), "equal")
        # A dropped, added or different collation is a schema mismatch, explicit UTF8_BINARY included.
        for expected, observed in (
            (lcase, "string"),
            ("string", lcase),
            (lcase, "string collate UNICODE"),
            ("string collate UTF8_BINARY", "string"),
            ("string", "string collate UTF8_BINARY"),
            (nested, "array<string>"),
        ):
            self.assertEqual(compare_rows(case(expected, ["a"]), seen(observed, [["a"]])), "mismatch", (expected, observed))

    def test_runner_observes_explicit_utf8_binary_on_the_wire(self):
        import types as module_types

        class StringType:
            def __init__(self, collation="UTF8_BINARY"):
                self.collation = collation

            def simpleString(self):
                # PySpark 4.3.0: an explicit UTF8_BINARY prints like the default STRING.
                return "string" if self.collation == "UTF8_BINARY" else f"string collate {self.collation}"

        class ArrayType:
            def __init__(self, elementType):
                self.elementType = elementType

            def simpleString(self):
                return f"array<{self.elementType.simpleString()}>"

        def wire(collation=None, element=None):
            proto = Mock()
            proto.HasField = lambda name: (name == "string") == (element is None)
            proto.string.collation = collation
            proto.element = element
            return proto

        connect_types = module_types.ModuleType("pyspark.sql.connect.types")

        def convert(proto):
            if proto.HasField("string"):
                return StringType(proto.string.collation or "UTF8_BINARY")
            # Like PySpark, nested types convert through the module attribute.
            return ArrayType(connect_types.proto_schema_to_pyspark_data_type(proto.element))

        connect_types.proto_schema_to_pyspark_data_type = convert
        sql_types = module_types.ModuleType("pyspark.sql.types")
        sql_types.StringType = StringType
        connect = module_types.ModuleType("pyspark.sql.connect")
        connect.types = connect_types
        modules = {"pyspark": module_types.ModuleType("pyspark"), "pyspark.sql": module_types.ModuleType("pyspark.sql"),
                   "pyspark.sql.connect": connect, "pyspark.sql.connect.types": connect_types,
                   "pyspark.sql.types": sql_types}
        for name in ("pyspark", "pyspark.sql", "pyspark.sql.connect"):
            modules[name].__path__ = []
        with patch.dict(sys.modules, modules):
            self.assertEqual(convert(wire("UTF8_BINARY")).simpleString(), "string")
            runner.observe_explicit_utf8_binary()
            observing = connect_types.proto_schema_to_pyspark_data_type
            runner.observe_explicit_utf8_binary()
            self.assertIs(connect_types.proto_schema_to_pyspark_data_type, observing)
            for collation, text in (("", "string"), ("UTF8_BINARY", "string collate UTF8_BINARY"),
                                    ("UTF8_LCASE", "string collate UTF8_LCASE")):
                self.assertEqual(observing(wire(collation)).simpleString(), text)
                self.assertEqual(observing(wire(element=wire(collation))).simpleString(), f"array<{text}>")
            self.assertIsInstance(observing(wire("UTF8_BINARY")), StringType)

    def test_binary_hive_formatting_and_classify(self):
        from golden import java_utf8

        # encode() accepts bytes (collect() under binaryAsBytes=true, the 4.3.0 default) and bytearray.
        self.assertEqual(encode([bytearray(b"\x00A"), b"", None]), [{"binary": "0041"}, {"binary": ""}, None])
        self.assertEqual(hive(encode(b""), "binary"), "")
        self.assertEqual(hive(encode(b"string"), "binary"), "string")
        self.assertEqual(hive(encode("\u5927\u5343".encode()), "binary"), "\u5927\u5343")
        self.assertEqual(hive(None, "binary"), "NULL")
        # HiveResult decodes via new String(bytes, UTF_8). Vectors confirmed on JDK 17 and 22;
        # the ED A0 .. vectors differ from Python's bytes.decode("utf-8", "replace").
        for data, text in ((b"\x23\x79\xac\xfe", "#y\ufffd\ufffd"),  # literals.sql.out X'2379ACFe'
                           (b"\xff", "\ufffd"), (b"\x0a\xbc", "\n\ufffd"), (b"\xc0\xaf", "\ufffd\ufffd"),
                           (b"\xe0\x80", "\ufffd\ufffd"), (b"\xe0\xa0\x41", "\ufffdA"),
                           (b"\xf0\x9f\x98\x80", "\U0001f600"), (b"\xf0\x9f\x98", "\ufffd"),
                           (b"\xf4\x90\x80\x80", "\ufffd" * 4), (b"\xf0\x90\x80\x41", "\ufffdA"),
                           (b"\xed\xa0\x80", "\ufffd"), (b"\xed\xa0", "\ufffd"), (b"\xed\xa0\x41", "\ufffdA"),
                           (b"\xe0\x80\x80", "\ufffd" * 3), (b"\xf0\x80\x80\x80", "\ufffd" * 4),
                           (b"\xf4\x8f\xbf\xbf", "\U0010ffff"), (b"A\xc2", "A\ufffd"),
                           (b"\xef\xbf\xbd", "\ufffd")):
            self.assertEqual(java_utf8(data), text, data)
        for lead in range(0xF5, 0x100):
            self.assertEqual(java_utf8(bytes([lead, 0x80, 0x80, 0x80])), "\ufffd" * 4, lead)
        # Nested binary is unquoted (no nested case in toHiveStringDefault); nested NULL is null.
        self.assertEqual(hive(encode([b"A", b"\xff", None, b""]), "array<binary>"), "[A,\ufffd,null,]")
        self.assertEqual(hive(encode([b"AB", None]), "struct<a:binary,b:binary>"), '{"a":AB,"b":null}')
        # Map entries sort like Scala Strings (UTF-16 code units): U+1F600 precedes U+E000.
        self.assertEqual(hive(encode({b"\xee\x80\x80": 2, b"\xf0\x9f\x98\x80": 1}), "map<binary,int>"),
                         "{\U0001f600:1,\ue000:2}")
        self.assertEqual(hive(encode({"\ue000": 2, "\U0001f600": 1}), "map<string,int>"),
                         '{"\U0001f600":1,"\ue000":2}')
        for bad, typ in (("abc", "binary"), ({"binary": " "}, "binary"), ({"binary": "4"}, "binary"),
                         ({"binary": "0g"}, "binary"), ({"A": 1}, "map<binary,int>"),
                         ({"[A]": 1}, "map<array<binary>,int>")):
            with self.assertRaises(ValueError, msg=bad):
                hive(bad, typ)
        self.assertEqual(hive({"map": [[{"binary": "41"}, 1]]}, "map<binary,int>"), "{A:1}")

        # Extraction keeps a single-row SELECT's binary row, even when empty or spanning LF, but
        # never collapses rows of a FROM, JOIN, pipe or generator call (backticked too). A
        # generator name used as an alias is not a call.
        text = (block("select try_to_binary('', 'base64')", "struct<x:binary>")
                + block("select try_to_binary('abc', 'Hex')", "struct<x:binary>", "\n\ufffd")
                + block("SELECT X'610A62' AS json_tuple", "struct<json_tuple:binary>", "a\nb")
                + block("select x from t", "struct<x:binary>", "a\nb")
                + block("SELECT X'61' AS x |> CROSS JOIN (VALUES (1))", "struct<x:binary>", "a\nb")
                + block("SELECT `explode_outer`(array(X'61', X'62'))", "struct<col:binary>", "a\nb")
                + "".join(block(f"SELECT {g}(array(X'61', X'62')) AS x", "struct<x:binary>", "a\nb")
                          for g in ("explode_outer", "posexplode_outer", "inline_outer", "stack")))
        self.assertEqual([b[3] for b in blocks(text)],
                         [{"rows": [""]}, {"rows": ["\n\ufffd"]}, {"rows": ["a\nb"]}]
                         + [{"rows": ["a", "b"]}] * 7)
        # Spark 4.3.0 also accepts a single-character | pipe, told from bitwise OR by the next
        # token (isOperatorPipeStart). |> is always a pipe. || is concat.
        pipes = ("SELECT X'61' AS x | TABLESAMPLE (0 ROWS)",
                 "SELECT X'61' AS a, X'62' AS b | UNPIVOT (x FOR k IN (a, b)) | SELECT x",
                 "SELECT X'61' AS x | WHERE false", "SELECT X'61' as | TABLESAMPLE (0 ROWS)",
                 "SELECT X'61' AS as |> TABLESAMPLE (0 ROWS)", "SELECT X'61' as |>")
        # AS may itself be an alias or a column, and then the next word is a clause.
        clauses = ("SELECT '' AS as WHERE false", "SELECT X'61' AS as LIMIT 0", "SELECT X'61' as FROM t",
                   "SELECT as FROM VALUES (X'61'), (X'62') AS t(as)")
        for query in pipes + clauses:
            self.assertFalse(single_row(query), query)
        for query in ("SELECT X'61' || X'62'", "SELECT (1 | 2)", "SELECT 1 | 2", "SELECT '' AS as",
                      "SELECT '' AS from, '' AS where"):
            self.assertTrue(single_row(query), query)
        # A word after AS is an alias, not a clause, and | 2 is bitwise OR: each yields one empty string.
        for query in [f"SELECT '' AS {alias}" for alias in ("qualify", "group", "minus", "from", "join")] + [
                f"SELECT '' AS {alias} ORDER BY 1" for alias in ("qualify", "group", "where")] + [
                "SELECT CASE WHEN 1 | 2 = 3 THEN '' ELSE 'z' END AS x", "SELECT array('')[0] AS qualify",
                "SELECT (SELECT '' AS limit)"]:
            self.assertTrue(single_row(query), query)
            self.assertEqual(next(blocks(block(query, "struct<x:string>")))[3], {"rows": [""]})
            case = reference("string", [""], query)
            self.assertEqual(classify(case, observed("string", [""]), {})[0], "equal", query)
            self.assertEqual(classify(case, observed("string", []), {})[0], "mismatch", query)
        query = "SELECT '' AS as WHERE false"
        self.assertEqual(next(blocks(block(query, "struct<x:string>")))[3], {"rows": []})
        self.assertEqual(classify(reference("string", [], query), observed("string", [""]), {})[0], "mismatch")

        def check(rows, values, query="SELECT x"):
            return classify(reference("binary", rows, query), observed("binary", values), {})[0]

        for query in pipes + clauses:
            for values in ([], [b""], [b"a"], [b"a", b"b"], [b"a\nb"]):
                self.assertEqual(check(["a", "b"], values, query), "unsupported-type", (query, values))
        # Observations are validated before any Hive text refusal.
        refused = reference("binary", ["a"], "SELECT x FROM t")
        self.assertEqual(classify(refused, dict(observed("binary", [None]), fields=[["x", "binary", False]]),
                                  {})[0], "mismatch")
        with self.assertRaises(ValueError):
            classify(refused, dict(observed("binary", [b"a"]), rows=[[{"binary": "61"}, 1]]), {})

        self.assertEqual(check(["string"], [bytearray(b"string")]), "equal")
        self.assertEqual(check(["#y\ufffd\ufffd"], [b"\x23\x79\xac"]), "mismatch")
        self.assertEqual(check([""], [b""]), "equal")
        self.assertEqual(check(["NULL"], [None]), "equal")
        self.assertEqual(check(["NULL"], [b"NULL"]), "mismatch")
        self.assertEqual(check(["a\nb"], [b"a\nb"]), "equal")
        # A single-row SELECT yields exactly one row, checked before any text refusal.
        for values in ([b"a", b"b"], [], [b"  ", b"  "], [b"\xff", b"\xff"]):
            self.assertEqual(check(["a\nb"], values), "mismatch", values)
        self.assertEqual(check([""], [b"  ", b"  "]), "mismatch")
        self.assertEqual(check(["\ufffd"], [b"\xff", b"\xff"]), "mismatch")
        self.assertEqual(check([""], []), "mismatch")
        # Elsewhere an LF in a value or an empty value hides the row count, so Hive text is refused.
        for query, rows in (("SELECT explode_outer(array(X'610A62'))", ["a", "b"]),
                            ("SELECT explode_outer(array(X''))", []), ("SELECT x FROM t", ["a", "b"])):
            for values in ([b"a\nb"], [b"a", b"b"], [b""], [], [b"zzz"]):
                self.assertEqual(check(rows, values, query), "unsupported-type", (query, values))
        # U+FFFD is many-to-one (any invalid sequence, or a literal EF BF BD): equal text cannot pin bytes.
        for data in (b"\x23\x79\xac\xfe", b"\x23\x79\xac\xff", b"\x23\x79\xef\xbf\xbd\xfe"):
            self.assertEqual(check(["#y\ufffd\ufffd"], [data]), "unsupported-type", data)
        self.assertEqual(check(["\ufffd"], [b"\xef\xbf\xbd"]), "unsupported-type")  # Valid UTF-8, truth FF.
        self.assertEqual(check(["\n\ufffd"], [b"\n\xbc"]), "unsupported-type")
        self.assertEqual(check(["#y\ufffd\ufffd"], [b"#z\xff\xff"]), "mismatch")
        # normalizeTestResults strips trailing \s from the output. A text that still differs after
        # stripping is a mismatch; only one that stripping makes equal is refused.
        self.assertEqual(check([""], [b"  "]), "unsupported-type")
        self.assertEqual(check(["a"], [b"a\t"]), "unsupported-type")
        self.assertEqual(check([""], [b"wrong "]), "mismatch")
        self.assertEqual(check(["a"], [b"zzz "]), "mismatch")
        # Only the last column loses trailing whitespace.
        case = {"query": "SELECT x, y", "schema": "struct<x:binary,y:int>", "expected": {"rows": ["a \t1"]}}
        pair = {"schema": case["schema"], "fields": [["x", "binary", True], ["y", "int", True]],
                "rows": encode([[b"a ", 1]])}
        self.assertEqual(classify(case, pair, {})[0], "equal")
        # A non-final binary cell spanning LF is rejoined from the extractor's split.
        case["expected"]["rows"] = ["a", "b\t1"]
        self.assertEqual(classify(case, dict(pair, rows=encode([[b"a\nb", 1]])), {})[0], "equal")
        self.assertEqual(classify(case, dict(pair, rows=encode([[b"a", 1], [b"b", 1]])), {})[0], "mismatch")
        # Nested binary is unquoted, so [a,b] may be [b"a,b"] or [b"a", b"b"]: refuse its Hive text.
        for typ, text, values in (("array<binary>", "[a,b]", [[b"a,b"]]), ("array<binary>", "[a,b]", [[b"a", b"b"]]),
                                  ("array<binary>", "[null]", [[b"null"]]),
                                  ("struct<a:binary>", '{"a":x}', [[b"x"]]),
                                  ("map<int,binary>", "{1:x}", [{1: b"x"}])):
            self.assertEqual(classify(reference(typ, [text]), observed(typ, values), {})[0], "unsupported-type", typ)
        with self.assertRaises(ValueError):
            classify(reference("binary", ["abc"]), observed("binary", ["abc"]), {})

        # A typed ANSI witness compares raw bytes at every depth, with no Hive text refusal.
        error = {"exception": "org.apache.spark.SparkRuntimeException", "errorClass": "CONVERSION_INVALID_INPUT",
                 "sqlState": "22018", "parameters": {}}
        for typ, witness, actual, verdict in (
                ("binary", [b"\xff"], [b"\xfe"], "mismatch"),
                ("binary", [b"\xff"], [b"\xff"], "B-verified"),
                ("binary", [b"a "], [b"a "], "B-verified"),
                ("binary", [b"a "], [b"a"], "mismatch"),
                ("array<binary>", [[b"\xff", None]], [[b"\xfe", None]], "mismatch"),
                ("array<binary>", [[b"a ", None]], [[b"a ", None]], "B-verified"),
                ("struct<a:binary,b:int>", [(b"\xff", 1)], [(b"\xfe", 1)], "mismatch"),
                ("map<binary,binary>", [{b"\xff": b"a ", b"k": b"v"}], [{b"k": b"v", b"\xff": b"a "}], "B-verified"),
                ("map<binary,binary>", [{b"\xff": b"a "}], [{b"\xfe": b"a "}], "mismatch"),
                ("map<string,binary>", [{"k": b"\xff"}], [{"k": b"\xfe"}], "mismatch")):
            query = "SELECT x"
            wit = dict(observed(typ, witness), query=query, conf={ANSI: "true"})
            case = {"query": query, "schema": f"struct<x:{typ}>", "expected": error, "conf": {ANSI: "true"}}
            self.assertEqual(classify(case, observed(typ, actual), {}, wit)[0], verdict, (typ, witness, actual))
        # An empty typed witness is still typed, never Hive text.
        query = "SELECT x FROM t WHERE false"
        wit = dict(observed("binary", []), query=query, conf={ANSI: "true"})
        case = {"query": query, "schema": "struct<x:binary>", "expected": error, "conf": {ANSI: "true"}}
        self.assertEqual(classify(case, observed("binary", []), {}, wit)[0], "B-verified")
        self.assertEqual(classify(case, observed("binary", [b""]), {}, wit)[0], "mismatch")
        with self.assertRaises(ValueError):  # Typed rows are never read as Hive text.
            compare_rows(dict(wit, expected={"rows": [[{"binary": "61"}]]}), observed("binary", [b"a"]))

    def test_binary_trailing_space_strict_gate(self):
        # g_try_string_functions_16 is try_to_binary('  ', 'utf8'); its Hive text golden is "".
        compare = Path(__file__).with_name("compare")
        cases = list(map(json.loads, compare.with_name("cases.jsonl").read_text().splitlines()))
        name = "g_try_string_functions_16"
        case = next(c for c in cases if c["case"] == name)
        self.assertEqual(case["expected"], {"rows": [""]})
        plan = {"grpc_code": "UNIMPLEMENTED", "reason": "UNIMPLEMENTED", "domain": "goose-connect",
                "rejection_id": "U-type"}
        typ = case["schema"][7:-1].rpartition(":")
        with TemporaryDirectory() as tmp:
            actual, caps, ledger = (Path(tmp) / f for f in ("actual", "caps", "ledger"))
            caps.write_text(json.dumps({"U-type": len(cases) - 1}))
            ledger.write_text(f"| M-golden-binary | unsupported-type | t | t | t | {name} |\n")
            # b"  " cannot be pinned; b"" passes the text but trips the stale ledger; b"wrong " is wrong.
            for value, code, issue in ((b"  ", 0, None), (b"", 1, f"{name}: stale ledger (equal)"),
                                       (b"wrong ", 1, f"{name}: blocking mismatch")):
                with actual.open("w") as out:
                    for c in cases:
                        record = dict(plan, case=c["case"])
                        if c["case"] == name:
                            record = {"case": name, "schema": case["schema"],
                                      "fields": [[typ[0], typ[2], True]], "rows": encode([[value]])}
                        print(json.dumps(record), file=out)
                result = subprocess.run([sys.executable, "-B", str(compare), str(actual), "--strict",
                                         "--min-pass", "0", "--ratchet", str(caps), "--ledger", str(ledger)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, code, (value, result.stdout[-500:], result.stderr))
                if issue:
                    self.assertIn(issue, result.stdout)

    def test_binary_ledger_row_count_strict_gate(self):
        # Each M-golden-binary case, observed as one row its text cannot pin, is refused and ledgered;
        # the same value in two rows is a blocking mismatch.
        compare = Path(__file__).with_name("compare")
        root = compare.parents[2]
        cases = {c["case"]: c for c in map(json.loads, compare.with_name("cases.jsonl").read_text().splitlines())}
        refused = {"g_literals_42": b"#y\xac\xfe", "g_nonansi_literals_42": b"#y\xac\xfe",
                   "g_try_string_functions_3": b"i\xb7\x1d", "g_try_string_functions_4": b"i\xb7",
                   "g_try_string_functions_16": b"  ", "g_try_string_functions_21": b"\xff",
                   "g_try_string_functions_29": b"\n\xbc"}
        ledger = next(line for line in (root / "docs/divergences.md").read_text().splitlines()
                      if line.startswith("| M-golden-binary |"))
        self.assertEqual(set(re.findall(r"\bg_\w+\b", ledger)), refused.keys())
        plan = {"grpc_code": "UNIMPLEMENTED", "reason": "UNIMPLEMENTED", "domain": "goose-connect",
                "rejection_id": "U-type"}
        with TemporaryDirectory() as tmp:
            actual, caps, rows = (Path(tmp) / f for f in ("actual", "caps", "ledger"))
            caps.write_text(json.dumps({"U-type": len(cases) - len(refused)}))
            rows.write_text(ledger + "\n")  # The real row, without the other ledger entries.
            for copies, code in ((1, 0), (2, 1)):
                with actual.open("w") as out:
                    for name, case in cases.items():
                        record = dict(plan, case=name)
                        if name in refused:
                            col, _, typ = case["schema"][7:-1].rpartition(":")
                            record = {"case": name, "schema": case["schema"], "fields": [[col, typ, True]],
                                      "rows": encode([[refused[name]]] * copies)}
                        print(json.dumps(record), file=out)
                result = subprocess.run([sys.executable, "-B", str(compare), str(actual), "--strict",
                                         "--min-pass", "0", "--ratchet", str(caps),
                                         "--ledger", str(rows)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, code, (copies, result.stdout[-800:], result.stderr))
                for name in refused:
                    self.assertEqual(f"{name}: blocking mismatch" in result.stdout, copies == 2, name)

    def test_temporal_interval_and_time_hive_formatting_and_classify(self):
        from golden import compare_rows, parse_type, type_supported

        # All 13 ANSI interval types, bare interval and time(0..9) are supported; time(10) is not.
        for typ in (
            "interval year",
            "interval month",
            "interval year to month",
            "interval day",
            "interval hour",
            "interval minute",
            "interval second",
            "interval day to hour",
            "interval day to minute",
            "interval day to second",
            "interval hour to minute",
            "interval hour to second",
            "interval minute to second",
            *(f"time({p})" for p in range(10)),
        ):
            self.assertTrue(type_supported(parse_type(typ)), typ)
        for bad in ("time", "time(10)", "time(-1)", "interval week", "intervals", "array<interval week>"):
            self.assertFalse(type_supported(parse_type(bad)), bad)

        # YearMonthInterval HiveResult formatting (truncates by endField like HiveResult.scala:150-154).
        self.assertEqual(hive({"ym_interval": 37}, "interval year to month"), "3-1")
        self.assertEqual(hive({"ym_interval": -10}, "interval year to month"), "-0-10")
        self.assertEqual(hive({"ym_interval": 0}, "interval year to month"), "0-0")
        self.assertEqual(hive({"ym_interval": 1000}, "interval month"), "83-4")
        self.assertEqual(hive({"ym_interval": 24}, "interval year"), "2-0")
        self.assertEqual(hive({"ym_interval": -12}, "interval year"), "-1-0")
        self.assertEqual(hive({"ym_interval": -(1 << 31)}, "interval year to month"), "-178956970-8")
        self.assertEqual(hive({"ym_interval": -2147483640}, "interval year"), "-178956970-0")
        # Unaligned raw months from Decimal->Interval casts truncate toward zero in HiveResult.
        self.assertEqual(hive({"ym_interval": -18}, "interval year"), "-1-0")
        self.assertEqual(hive({"ym_interval": -6}, "interval year"), "0-0")
        self.assertEqual(hive({"ym_interval": 25}, "interval year"), "2-0")
        self.assertEqual(hive({"ym_interval": -(1 << 31)}, "interval year"), "-178956970-0")

        # DayTimeInterval HiveResult formatting (truncates by endField like HiveResult.scala:155-161).
        self.assertEqual(hive({"dt_interval": 0}, "interval day to second"), "0 00:00:00.000000000")
        self.assertEqual(hive({"dt_interval": -10_000_000}, "interval second"), "-0 00:00:10.000000000")
        self.assertEqual(hive({"dt_interval": -1}, "interval day to second"), "-0 00:00:00.000001000")
        self.assertEqual(
            hive({"dt_interval": 13_123_456}, "interval day to second"),
            "0 00:00:13.123456000",
        )
        self.assertEqual(
            hive({"dt_interval": 4_800_000_000}, "interval hour to minute"),
            "0 01:20:00.000000000",
        )
        self.assertEqual(
            hive({"dt_interval": -4_800_000_000}, "interval hour to minute"),
            "-0 01:20:00.000000000",
        )
        self.assertEqual(
            hive({"dt_interval": -(1 << 63)}, "interval day to second"),
            "-106751991 04:00:54.775808000",
        )
        self.assertEqual(
            hive({"dt_interval": -9_223_372_036_800_000_000}, "interval day to minute"),
            "-106751991 04:00:00.000000000",
        )
        # Unaligned raw micros from Decimal->Interval casts (e.g. g_cast_157) truncate toward zero.
        self.assertEqual(
            hive({"dt_interval": 4_839_259_260}, "interval hour to minute"),
            "0 01:20:00.000000000",
        )
        self.assertEqual(
            hive({"dt_interval": -60_000_001}, "interval day to minute"),
            "-0 00:01:00.000000000",
        )
        self.assertEqual(
            hive({"dt_interval": -500_000}, "interval minute"),
            "0 00:00:00.000000000",
        )
        self.assertEqual(
            hive({"dt_interval": -(1 << 63)}, "interval day to minute"),
            "-106751991 04:00:00.000000000",
        )
        self.assertEqual(hive({"dt_interval": 1}, "interval day"), "0 00:00:00.000000000")

        # Time(0..9) HiveResult formatting (midnight, trimmed fractional seconds, nanoseconds).
        self.assertEqual(hive({"time_ns": 0}, "time(0)"), "00:00:00")
        self.assertEqual(hive({"time_ns": 0}, "time(6)"), "00:00:00")
        self.assertEqual(hive({"time_ns": 19_870_000_000}, "time(6)"), "00:00:19.87")
        self.assertEqual(hive({"time_ns": 123_456_000}, "time(6)"), "00:00:00.123456")
        self.assertEqual(hive({"time_ns": 123_456_789}, "time(9)"), "00:00:00.123456789")
        self.assertEqual(hive({"time_ns": 86_399_999_999_999}, "time(9)"), "23:59:59.999999999")

        # Full classify/compare_rows round-trip including NULL and strict schema checks.
        ym_case = reference("interval year to month", ["3-1", "-0-10", "NULL"])
        ym_obs = {
            "schema": "struct<x:interval year to month>",
            "fields": [["x", "interval year to month", True]],
            "rows": [[{"ym_interval": 37}], [{"ym_interval": -10}], [None]],
        }
        self.assertEqual(compare_rows(ym_case, ym_obs), "equal")
        self.assertEqual(
            compare_rows(reference("interval month", ["3-1"]), ym_obs),
            "mismatch",
        )

        dt_case = reference("interval day to second", ["-106751991 04:00:54.775808000", "NULL"])
        dt_obs = {
            "schema": "struct<x:interval day to second>",
            "fields": [["x", "interval day to second", True]],
            "rows": [[{"dt_interval": -(1 << 63)}], [None]],
        }
        self.assertEqual(compare_rows(dt_case, dt_obs), "equal")

        time_case = reference("time(9)", ["00:00:00", "00:00:00.123456789", "NULL"])
        time_obs = {
            "schema": "struct<x:time(9)>",
            "fields": [["x", "time(9)", True]],
            "rows": [[{"time_ns": 0}], [{"time_ns": 123_456_789}], [None]],
        }
        self.assertEqual(compare_rows(time_case, time_obs), "equal")
        self.assertEqual(
            compare_rows(reference("time(6)", ["00:00:00", "00:00:00.123456789", "NULL"]), time_obs),
            "mismatch",
        )

        # Invalid ranges / shapes raise ValueError rather than silently stringifying.
        with self.assertRaises(ValueError):
            hive({"time_ns": 86_400_000_000_000}, "time(9)")
        with self.assertRaises(ValueError):
            hive("00:00:00", "time(6)")
        with self.assertRaises(ValueError):
            hive({"ym_interval": 1 << 31}, "interval year to month")

    def test_runner_extract_mixed_temporal_and_complex_columns(self):
        import pyarrow as pa
        from golden import compare_rows

        # Lightweight synthetic schema types (ZERO pyspark import dependency).
        class TimeType:
            def __init__(self, precision):
                self.precision = precision
            def simpleString(self):
                return f"time({self.precision})"

        class IntegerType:
            def simpleString(self):
                return "int"

        class StringType:
            def simpleString(self):
                return "string"

        class DecimalType:
            def __init__(self, p, s):
                self.p, self.s = p, s
            def simpleString(self):
                return f"decimal({self.p},{self.s})"

        class ArrayType:
            def __init__(self, elementType):
                self.elementType = elementType
            def simpleString(self):
                return f"array<{self.elementType.simpleString()}>"

        class MapType:
            def __init__(self, keyType, valueType):
                self.keyType, self.valueType = keyType, valueType
            def simpleString(self):
                return f"map<{self.keyType.simpleString()},{self.valueType.simpleString()}>"

        class StructField:
            def __init__(self, name, dataType, nullable=True):
                self.name, self.dataType, self.nullable = name, dataType, nullable

        class StructType:
            def __init__(self, fields):
                self.fields = fields
            def simpleString(self):
                return "struct<" + ",".join(f"{f.name}:{f.dataType.simpleString()}" for f in self.fields) + ">"

        schema = StructType([
            StructField("t", TimeType(9), True),
            StructField("s", StructType([StructField("v", IntegerType(), True)]), True),
            StructField("m", MapType(StringType(), IntegerType()), True),
            StructField("a", ArrayType(IntegerType()), True),
            StructField("d", DecimalType(10, 2), True),
        ])
        self.assertTrue(runner._has_temporal_arrow_type(schema))
        pa_schema = pa.schema([
            pa.field("t", pa.time64("ns"), nullable=True, metadata={b"SPARK::time::precision": b"9"}),
            pa.field("s", pa.struct([pa.field("v", pa.int32(), nullable=True)]), nullable=True),
            pa.field("m", pa.map_(pa.string(), pa.int32()), nullable=True),
            pa.field("a", pa.list_(pa.int32()), nullable=True),
            pa.field("d", pa.decimal128(10, 2), nullable=True),
        ])
        t_arr = pa.array([123_456_789, None], type=pa.int64()).view(pa.time64("ns"))
        s_arr = pa.array([{"v": 42}, None], type=pa_schema.field("s").type)
        m_arr = pa.array([[("b", 2), ("a", 1)], None], type=pa_schema.field("m").type)
        a_arr = pa.array([[1, None, 3], None], type=pa_schema.field("a").type)
        d_arr = pa.array([Decimal("12.30"), None], type=pa.decimal128(10, 2))
        table = pa.Table.from_arrays([t_arr, s_arr, m_arr, a_arr, d_arr], schema=pa_schema)

        rows = runner.extract_arrow_table(table, schema)
        obs = {
            "schema": schema.simpleString(),
            "fields": [[f.name, f.dataType.simpleString(), f.nullable] for f in schema.fields],
            "rows": rows,
        }
        case = {
            "query": "SELECT t, s, m, a, d",
            "schema": schema.simpleString(),
            "expected": {
                "rows": [
                    '00:00:00.123456789\t{"v":42}\t{"a":1,"b":2}\t[1,null,3]\t12.30',
                    "NULL\tNULL\tNULL\tNULL\tNULL",
                ]
            },
        }
        self.assertEqual(compare_rows(case, obs), "equal")

    def test_datetime_hive_formatting(self):
        # Expected text is Spark 4.3.0 HiveResult output (java8API, JVM zone America/Los_Angeles).
        def days(*ymd):
            return (date(*ymd) - date(1970, 1, 1)).days

        def micros(*args):
            return (datetime(*args) - datetime(1970, 1, 1)) // timedelta(microseconds=1)

        year_zero = days(1, 1, 1) - 366  # 0000 is a leap year.
        for d, text in [(year_zero - 365 + 27, "-0001-01-28"), (year_zero, "0000-01-01"),
                        (days(2024, 7, 1), "2024-07-01"), (days(9999, 12, 31) + 1, "+10000-01-01"),
                        (days(1582, 10, 10), "1582-10-10"),
                        (2**31 - 1, "+5881580-07-11"), (-2**31, "-5877641-06-23")]:
            self.assertEqual(format_date(d), text)
        # make_date(999999, 3, 18): 400-year cycles past 1970-01-01.
        self.assertEqual(format_date(days(1999, 3, 18) + (999999 - 1999) // 400 * 146_097), "+999999-03-18")

        la = SESSION_ZONE
        second = 1_000_000
        for value, zone, text in [
            (micros(1500, 1, 1, 7, 52, 58), la, "1500-01-01 00:00:00"),  # LMT -07:52:58
            (micros(1883, 11, 18, 20), la, "1883-11-18 12:00:00"),  # First PST instant
            (micros(1, 1, 1) - 366 * 86_400 * second, la, "-0001-12-31 16:07:02"),
            (micros(2024, 3, 10, 10, 30), la, "2024-03-10 03:30:00"),  # Local 02:30 is in the gap
            (micros(2024, 11, 3, 8, 30), la, "2024-11-03 01:30:00"),  # Overlap, PDT
            (micros(2024, 11, 3, 9, 30), la, "2024-11-03 01:30:00"),  # Overlap, PST
            (micros(2020, 1, 1, 8) + 120_000, la, "2020-01-01 00:00:00.12"),
            (micros(2100, 7, 1, 7), la, "2100-07-01 00:00:00"),
            (micros(9999, 12, 31) + 86_400 * second, la, "9999-12-31 16:00:00"),
            (micros(9999, 7, 1, 7) + 10_000 // 400 * 146_097 * 86_400 * second, la, "+19999-07-01 00:00:00"),
            (2**63 - 1, "UTC", "+294247-01-10 04:00:54.775807"),
            (-2**63, "UTC", "-290308-12-21 19:59:05.224192"),
            (2**63 - 1, la, "+294247-01-09 20:00:54.775807"),
            (-2**63, la, "-290308-12-21 12:06:07.224192"),
            (0, "+01:00", "1970-01-01 01:00:00"),
            (0, "-13:33:33", "1969-12-31 10:26:27"),
            (micros(2024, 3, 10, 2, 30, 0, 1), None, "2024-03-10 02:30:00.000001"),  # NTZ: no shift
            (micros(1, 1, 1) - 366 * 86_400 * second + 500_000, None, "0000-01-01 00:00:00.5"),
            (micros(9999, 12, 31) + 86_400 * second, None, "+10000-01-01 00:00:00"),
        ]:
            self.assertEqual(format_timestamp(value, zone), text, (value, zone))

        ltz = {"timestamp_us": micros(2024, 1, 1, 8), "zone": la}
        self.assertEqual(hive(ltz, "timestamp"), "2024-01-01 00:00:00")
        self.assertEqual(hive(dict(ltz, zone="UTC"), "timestamp"), "2024-01-01 08:00:00")
        self.assertEqual(hive({"timestamp_ntz_us": micros(2024, 1, 1, 8)}, "timestamp_ntz"), "2024-01-01 08:00:00")
        self.assertEqual(hive([{"date_days": year_zero - 365}, None], "array<date>"), "[-0001-01-01,null]")
        for bad, typ in [("2024-01-01", "date"), ({"date_days": 2**31}, "date"), ({"date_days": 1.0}, "date"),
                         ({"timestamp_us": 0}, "timestamp"), ({"timestamp_ntz_us": 0}, "timestamp"),
                         ({"timestamp_us": 0, "zone": la}, "timestamp_ntz"), ({"timestamp_ntz_us": 2**63}, "timestamp_ntz"),
                         ({"timestamp_us": 0, "zone": "No/Such_Zone"}, "timestamp")]:
            with self.assertRaises((ValueError, KeyError), msg=(bad, typ)):  # ZoneInfoNotFoundError is a KeyError.
                hive(bad, typ)

        # Nested temporal values against Hive text.
        typ = "struct<a:array<date>,t:struct<v:timestamp>,m:map<timestamp_ntz,date>>"
        fields = [["a", "array<date>", True], ["t", "struct<v:timestamp>", True],
                  ["m", "map<timestamp_ntz,date>", True]]
        row = [[{"date_days": days(9999, 12, 31) + 1}],
               [{"timestamp_us": micros(2024, 3, 10, 10, 30), "zone": la}],
               {"map": [[{"timestamp_ntz_us": micros(2024, 1, 1)}, {"date_days": days(2024, 1, 1)}]]}]
        actual = {"schema": typ, "fields": fields, "rows": [row]}
        case = {"query": "SELECT a, t, m", "schema": typ,
                "expected": {"rows": ['[+10000-01-01]\t{"v":2024-03-10 03:30:00}\t{2024-01-01 00:00:00:2024-01-01}']}}
        self.assertEqual(compare_rows(case, actual), "equal")
        # An observation from another session zone never compares, even if its text matches.
        row[1][0]["zone"] = "UTC"
        with self.assertRaisesRegex(ValueError, "session zone"):
            compare_rows(case, actual)
        case["conf"] = {TIME_ZONE: "UTC"}
        case["expected"]["rows"] = [case["expected"]["rows"][0].replace("03:30:00", "10:30:00")]
        self.assertEqual(compare_rows(case, actual), "equal")
        # g_cast_67: the UTC-midnight instant observed with zone UTC is not the LA answer.
        case = {"query": "SELECT CAST('2022-01-01' AS timestamp)", "conf": {ANSI: "true"},
                "schema": "struct<x:timestamp>", "expected": {"rows": ["2022-01-01 00:00:00"]}}
        fields = [["x", "timestamp", True]]
        for value in ({"timestamp_us": 1640995200000000, "zone": "UTC"}, {"timestamp_us": 1641024000000000, "zone": "UTC"}):
            with self.assertRaisesRegex(ValueError, "session zone"):
                compare_rows(case, {"schema": "struct<x:timestamp>", "fields": fields, "rows": [[value]]})
        self.assertEqual(compare_rows(case, {"schema": "struct<x:timestamp>", "fields": fields, "rows": [
            [{"timestamp_us": 1641024000000000, "zone": la}]]}), "equal")

        # Map keys with raw types need typed pairs: legacy text keys lose the instant.
        for typ, key, text in [("map<timestamp,int>", {"timestamp_us": micros(2024, 11, 3, 8, 30), "zone": la},
                                "2024-11-03 01:30:00"),
                               ("map<date,int>", {"date_days": days(2024, 1, 1)}, "2024-01-01")]:
            fields = [["m", typ, True]]
            case = {"query": "SELECT m", "schema": f"struct<m:{typ}>", "expected": {"rows": [f"{{{text}:1}}"]}}
            obs = {"schema": case["schema"], "fields": fields, "rows": [[{"map": [[key, 1]]}]]}
            self.assertEqual(compare_rows(case, obs), "equal")
            with self.assertRaisesRegex(ValueError, "expected map object"):
                compare_rows(case, dict(obs, rows=[[{text: 1}]]))
            with self.assertRaisesRegex(ValueError, "expected map object"):
                exact({text: 1}, typ)

        # Typed witnesses compare epoch values, not zone-dependent text: both sides of the
        # fall-back overlap render as 2024-11-03 01:30:00 in Los Angeles.
        query = "SELECT make_timestamp(2024, 11, 3, 1, 30, 0)"
        case = {"query": query, "conf": {ANSI: "true"}, "expected": {
            "exception": "org.apache.spark.SparkDateTimeException", "errorClass": "X", "sqlState": "22023"}}
        pdt, pst = ({"timestamp_us": micros(2024, 11, 3, h, 30), "zone": la} for h in (8, 9))
        self.assertEqual(hive(pdt, "timestamp"), hive(pst, "timestamp"))
        self.assertNotEqual(exact(pdt, "timestamp"), exact(pst, "timestamp"))
        self.assertEqual(exact([{"date_days": -1}], "array<date>"), (-1,))
        fields = [["x", "timestamp", True]]
        witness = {"query": query, "conf": {ANSI: "true"}, "schema": "struct<x:timestamp>", "fields": fields,
                   "rows": [[pdt]]}
        for value, kind in [(pdt, "B-verified"), (pst, "mismatch")]:
            actual = {"schema": "struct<x:timestamp>", "fields": fields, "rows": [[value]]}
            self.assertEqual(classify(case, actual, {}, witness)[0], kind)
        # A witness recorded in another session zone cannot verify the case.
        utc = dict(witness, rows=[[dict(pdt, zone="UTC")]])
        with self.assertRaisesRegex(ValueError, "session zone"):
            classify(case, {"schema": "struct<x:timestamp>", "fields": fields, "rows": [[pdt]]}, {}, utc)
        # Even when every cell is NULL and no value carries a zone.
        null_ts = {"schema": "struct<x:timestamp>", "fields": fields, "rows": [[None]]}
        utc_null = dict(witness, conf={ANSI: "true", TIME_ZONE: "UTC"}, rows=[[None]])
        with self.assertRaisesRegex(ValueError, "session zone"):
            classify(case, null_ts, {}, utc_null)
        self.assertEqual(classify(case, null_ts, {}, dict(utc_null, conf={ANSI: "true"}))[0], "B-verified")

    def test_zone_info_matches_spark_get_zone_id(self):
        def offset(name, at=0):
            return format_timestamp(at, name)

        la_summer = 1_719_835_200_000_000  # 2024-07-01T12:00Z
        for name, text in [("Z", "1970-01-01 00:00:00"), ("UTC", "1970-01-01 00:00:00"),
                           ("UT", "1970-01-01 00:00:00"), ("GMT+08:00", "1970-01-01 08:00:00"),
                           ("UTC-8", "1969-12-31 16:00:00"), ("UT+01:30", "1970-01-01 01:30:00"),
                           ("+8:3", "1970-01-01 08:03:00"), ("+08:3", "1970-01-01 08:03:00"),
                           ("+8", "1970-01-01 08:00:00"), ("+0100", "1970-01-01 01:00:00"),
                           ("-123456", "1969-12-31 11:25:04"), ("+18:00", "1970-01-01 18:00:00")]:
            self.assertEqual(offset(name), text, name)
        self.assertEqual(offset("PST", la_summer), "2024-07-01 05:00:00")  # PDT via America/Los_Angeles
        self.assertEqual(offset("JST", la_summer), "2024-07-01 21:00:00")
        # Java keeps EST/MST/HST fixed; tzdata's Panama/Phoenix/Honolulu have LMT in 1880.
        old = -2_840_140_800_000_000  # 1880-01-01T00:00Z
        for name, text in [("EST", "1879-12-31 19:00:00"), ("MST", "1879-12-31 17:00:00"),
                           ("HST", "1879-12-31 14:00:00")]:
            self.assertEqual(offset(name, old), text, name)
        for bad in ("+19:00", "+01:60", "+12:34:60", "+18:00:01", "+1:2:3", "+12:345", "+1234:56",
                    "UTC+", "z", "america/los_angeles", "PST8",
                    "+\uff10\uff18:\uff13\uff10", "+\u0660\u0668:\u0660\u0660", "+\uff18:30", "UTC+\u0668"):
            with self.assertRaises(ValueError, msg=bad):
                zone_info(bad)

    def test_calendar_interval_arrow_and_hive_text(self):
        import pyarrow as pa
        from golden import parse_type, type_supported

        self.assertTrue(type_supported(parse_type("interval")))
        hour = 3_600_000_000
        for value, text in [
            ((0, 0, 0), "0 seconds"),
            ((14, 0, 0), "1 years 2 months"),
            ((-14, 0, 0), "-1 years -2 months"),
            ((11, 0, 0), "11 months"),
            ((-(1 << 31), 0, 0), "-178956970 years -8 months"),
            ((0, -3, 0), "-3 days"),
            ((0, 1, -25 * hour), "1 days -25 hours"),
            ((1, -2, 3 * hour), "1 months -2 days 3 hours"),
            ((0, 0, 100 * hour + 61 * 60_000_000 + 61_500_000), "101 hours 2 minutes 1.5 seconds"),
            ((0, 0, 1), "0.000001 seconds"),
            ((0, 0, -500_000), "-0.5 seconds"),
            ((0, 0, -61_000_001), "-1 minutes -1.000001 seconds"),
            ((0, 0, 7_000_000), "7 seconds"),
            ((0, 0, (1 << 63) - 1), "2562047788 hours 54.775807 seconds"),
            ((0, 0, -(1 << 63)), "-2562047788 hours -54.775808 seconds"),
            ((14, 25, 4 * hour + 5 * 60_000_000 + 6_007_008), "1 years 2 months 25 days 4 hours 5 minutes 6.007008 seconds"),
        ]:
            self.assertEqual(hive({"calendar_interval": list(value)}, "interval"), text)
        for bad in ("1 days", {"calendar_interval": [0, 0]}, {"calendar_interval": [1 << 31, 0, 0]},
                    {"calendar_interval": [0, 0, 1 << 63]}, {"calendar_interval": [0, 0.0, 0]},
                    {"dt_interval": 0}, {"calendar_interval": [0, 0, 0], "zone": "UTC"}):
            with self.assertRaises(ValueError, msg=bad):
                hive(bad, "interval")

        def spark_type(kind, **attrs):
            return type(kind, (), attrs)()

        schema = spark_type("StructType", fields=[
            spark_type("StructField", name="i", dataType=spark_type("CalendarIntervalType"), nullable=True)])
        self.assertTrue(runner._has_temporal_arrow_type(schema))
        mdn = pa.month_day_nano_interval()
        table = pa.table({"i": pa.array([(14, -3, 1_500_000_000), (0, 0, 0), None, (-1, 2, -1000)], mdn)})
        rows = runner.extract_arrow_table(table, schema)
        self.assertEqual(rows, [[{"calendar_interval": [14, -3, 1_500_000]}], [{"calendar_interval": [0, 0, 0]}],
                                [None], [{"calendar_interval": [-1, 2, -1]}]])
        obs = {"schema": "struct<x:interval>", "fields": [["x", "interval", True]], "rows": rows}
        texts = ["1 years 2 months -3 days 1.5 seconds", "0 seconds", "NULL", "-1 months 2 days -0.000001 seconds"]
        self.assertEqual(compare_rows(reference("interval", texts), obs), "equal")
        self.assertEqual(compare_rows(reference("interval", ["1 years"] + texts[1:]), obs), "mismatch")
        # Spark only writes whole microseconds, and never another Arrow type.
        with self.assertRaisesRegex(ValueError, "whole microseconds"):
            runner.extract_arrow_table(pa.table({"i": pa.array([(0, 0, 1)], mdn)}), schema)
        for arrow in (pa.array([b"0123456789abcdef"], pa.binary()), pa.array([1], pa.duration("us"))):
            with self.assertRaisesRegex(ValueError, "expected Arrow Interval"):
                runner.extract_arrow_table(pa.table({"i": arrow}), schema)

    def test_runner_datetime_arrow_and_session_zone(self):
        import pyarrow as pa

        def spark_type(kind, **attrs):
            return type(kind, (), attrs)()

        field = lambda name, dt: spark_type("StructField", name=name, dataType=dt, nullable=True)
        schema = spark_type("StructType", fields=[
            field("d", spark_type("DateType")),
            field("t", spark_type("TimestampType")),
            field("n", spark_type("TimestampNTZType")),
            field("a", spark_type("ArrayType", elementType=spark_type("DateType"))),
            field("m", spark_type("MapType", keyType=spark_type("TimestampNTZType"),
                                  valueType=spark_type("TimestampType"))),
        ])
        self.assertTrue(runner._has_temporal_arrow_type(schema))
        ltz = pa.timestamp("us", tz=SESSION_ZONE)
        # Years outside 1..9999 would fail in Python datetime.
        low, high = -2**31, 2**63 - 1
        table = pa.table({
            "d": pa.array([low, None], pa.int32()).view(pa.date32()),
            "t": pa.array([high, None], pa.int64()).view(ltz),
            "n": pa.array([-2**63, None], pa.int64()).view(pa.timestamp("us")),
            "a": pa.array([[low, None], None], pa.list_(pa.int32())).cast(pa.list_(pa.date32())),
            "m": pa.array([[(0, 1)], None], pa.map_(pa.int64(), pa.int64())).cast(pa.map_(pa.timestamp("us"), ltz)),
        })
        rows = runner.extract_arrow_table(table, schema, SESSION_ZONE)
        self.assertEqual(rows, [
            [{"date_days": low}, {"timestamp_us": high, "zone": SESSION_ZONE}, {"timestamp_ntz_us": -2**63},
             [{"date_days": low}, None], {"map": [[{"timestamp_ntz_us": 0}, {"timestamp_us": 1, "zone": SESSION_ZONE}]]}],
            [None] * 5,
        ])
        self.assertEqual(hive(rows[0][0], "date"), "-5877641-06-23")
        self.assertEqual(runner.extract_arrow_table(table, schema), rows)
        with self.assertRaisesRegex(ValueError, "session zone"):
            runner.extract_arrow_table(table, schema, "UTC")
        for name, arrow in [("t", pa.timestamp("us")), ("n", ltz), ("t", pa.timestamp("ms", tz="UTC")), ("d", pa.int32())]:
            with self.assertRaisesRegex(ValueError, "expected Arrow"):
                runner.extract_arrow_table(table.set_column(table.schema.get_field_index(name), name,
                                                            table[name].cast(arrow, safe=False)), schema)

        # Every session runs in Los Angeles unless the case itself configures the zone.
        sessions = []

        class Session:
            def __init__(self):
                self.conf, self.settings = Mock(), {}
                self.conf.set.side_effect = self.settings.__setitem__
                sessions.append(self)

            def sql(self, query):
                schema = MagicMock(fields=[])  # Not temporal: rows come from collect().
                schema.simpleString.return_value = "struct<>"
                return Mock(schema=schema, collect=lambda: [])

            def stop(self):
                pass

        builder = Mock()
        builder.remote.return_value.create.side_effect = Session
        fake = Mock(SparkSession=Mock(builder=builder), PySparkException=type("PySparkException", (Exception,), {}))
        modules = dict.fromkeys(["pyspark", "pyspark.errors", "pyspark.sql", "pyspark.sql.connect",
                                 "pyspark.sql.connect.session", "pyspark.sql.conversion", "pyspark.sql.pandas",
                                 "pyspark.sql.pandas.types"], fake)
        with patch.dict(sys.modules, modules):
            runner.run("sc://localhost:1", {"query": "SELECT 1", "conf": {ANSI: "true"}})
            runner.run("sc://localhost:1", {"query": "SELECT 1", "conf": {ANSI: "false", TIME_ZONE: "UTC"}})
            # A collated result is read from one execution, whose schema must be the analyzed one.
            class Schema:
                fields = []
                __iter__ = lambda self: iter(self.fields)

                def __init__(self, typ, nullable=False):
                    self.typ, self.nullable = typ, nullable

                def simpleString(self):
                    return f"struct<c:{self.typ}>"

                # PySpark's own equality: an explicit UTF8_BINARY string equals a plain one
                # from the plain side only.
                def __eq__(self, other):
                    return self.nullable == other.nullable and (
                        self.typ == other.typ or self.typ == "string" and other.typ == "string collate UTF8_BINARY")

            def collated(analyzed, executed, frames):
                def sql(self, query):
                    frame = Mock(schema=Schema(analyzed), collect=Mock(side_effect=AssertionError("a second execution")))
                    frame._to_table.return_value = (table, executed and Schema(*executed))
                    frames.append(frame)
                    return frame
                return sql

            case = {"query": "SELECT 'a' COLLATE UTF8_LCASE AS c", "conf": {}}
            lcase, binary = "string collate UTF8_LCASE", "string collate UTF8_BINARY"
            table = Mock()
            fake.ArrowTableToRowsConversion.convert.return_value = [["a"]]
            for typ in (lcase, binary):
                frames = []
                with patch.object(Session, "sql", collated(typ, (typ,), frames)):
                    self.assertEqual(runner.run("sc://localhost:1", case)["rows"], [["a"]])
                frames[0]._to_table.assert_called_once_with()
                self.assertIs(fake.ArrowTableToRowsConversion.convert.call_args.args[0], table)
            for analyzed, executed in ((lcase, ("string",)), (lcase, (binary,)), (binary, ("string",)), (lcase, None),
                                       (lcase, (lcase, True))):
                with patch.object(Session, "sql", collated(analyzed, executed, [])):
                    with self.assertRaisesRegex(ValueError, "ExecutePlan schema"):
                        runner.run("sc://localhost:1", case)
            del sessions[2:]
        nanos = {runner.NANOS_FLAG: "true"}
        self.assertEqual([s.settings for s in sessions],
                         [{TIME_ZONE: SESSION_ZONE, ANSI: "true", **nanos}, {TIME_ZONE: "UTC", ANSI: "false", **nanos}])


if __name__ == "__main__":
    unittest.main()
