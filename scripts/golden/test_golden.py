"""Synthetic checks, with no Spark installation or server required."""

from datetime import date, datetime
from decimal import Decimal
import unittest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import time

import runner

from extract import ANSI, blocks, config, select
from golden import ansi_off, classify, encode, hive, ordered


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
        self.assertEqual(encode(date(2020, 1, 2)), "2020-01-02")
        self.assertEqual(encode(datetime(2020, 1, 2, 0, 3, 0, 1200)), "2020-01-02 00:03:00.0012")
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
        self.assertEqual(classify(reference("binary", []), observed("binary", []), {})[0], "unsupported-type")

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
        u = dict(error, grpc_code="UNIMPLEMENTED", condition=None, sql_state=None,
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
        good = {"case": "g_random_1", "schema": "struct<rand(0):double>",
                "fields": [["rand(0)", "double", False]], "rows": [[0.193]]}
        bad = {**good, "rows": [[1.5]]}
        bad_null = {**good, "fields": [["rand(0)", "double", True]]}
        self.assertEqual(classify(c_rand, good, {}), ("D8", "D8-seeded-random"))
        self.assertEqual(classify(c_rand, bad, {}), ("mismatch", None))
        self.assertEqual(classify(c_rand, bad_null, {}), ("mismatch", None))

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


if __name__ == "__main__":
    unittest.main()
