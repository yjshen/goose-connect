"""Function-breadth differential cases, ported from Spark 4.3.0 expression suites.

usage: funcs.py run TARGET OUT [names...]    record observations (JSONL)
       funcs.py compare SPARK.jsonl GOOSE.jsonl
Each case is SQL text, or a builder taking the session and returning a DataFrame.
CONF maps a case name to session settings applied before it runs.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from funcs_cases import CASES as PORTED, CONF  # noqa: E402

SUFFIX = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(BD|[LSYDF])\b", re.I)
TYPES = {"l": "BIGINT", "s": "SMALLINT", "y": "TINYINT", "d": "DOUBLE", "f": "FLOAT"}


def desuffix(sql):
    """Spell typed numeric literals as casts outside quotes. Spark folds both
    forms to the same literal; the SQL parser rejects suffixes (U-suffix)."""
    parts = sql.split("'")
    for i in range(0, len(parts), 2):
        parts[i] = SUFFIX.sub(
            lambda m: m[0] if m[2].lower() == "bd" else f"CAST({m[1]} AS {TYPES[m[2].lower()]})", parts[i]
        )
    return "'".join(parts)


CASES = {k: desuffix(v) if isinstance(v, str) else v for k, v in PORTED.items()}

LEGACY = {"spark.sql.ansi.enabled": "false"}


def observe(target, name, case):
    from pyspark.errors import PySparkException
    from pyspark.sql.connect.session import SparkSession
    import runner

    s = SparkSession.builder.remote(target).create()
    try:
        s.client._stub.ExecutePlan = runner.checked(s.client._stub.ExecutePlan)
        runner.cases.out = "<none>"
        for k, v in CONF.get(name, {}).items():
            s.conf.set(k, v)
        try:
            df = s.sql(case) if isinstance(case, str) else case(s)
            schema = [(f.name, f.dataType.simpleString(), f.nullable) for f in df.schema.fields]
            return {"result": runner.encode({"schema": schema, "rows": [tuple(r) for r in df.collect()]})}
        except PySparkException as exc:
            return runner.error(exc)
    finally:
        s.stop()


def run(target, out, names):
    target = target.replace("sc://127.0.0.1:", "sc://localhost:", 1)
    unknown = set(names) - CASES.keys()
    if unknown:
        sys.exit(f"unknown cases: {sorted(unknown)}")
    with open(out, "w") as f:
        for name in names or sorted(CASES):
            record = {"case": name, **observe(target, name, CASES[name])}
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=f, flush=True)


def load(path):
    with open(path) as f:
        return {r["case"]: r for r in map(json.loads, f)}


def classify(spark, goose):
    if goose.get("error") == "UNIMPLEMENTED":
        m = re.match(r"UNIMPLEMENTED \[(U-[a-z0-9-]+)\]", goose["message"])
        return ("rejected", m[1]) if m else ("unnumbered", goose["message"][:80])
    if "error" in spark and "error" in goose:
        return ("equivalent-error", None) if spark["error"] == goose["error"] else ("error-class", None)
    # Text comparison keeps -0.0 distinct from 0.0.
    if json.dumps(spark, sort_keys=True) == json.dumps(goose, sort_keys=True):
        return "equal", None
    return "mismatch", None


def compare(spark_path, goose_path):
    spark, goose = load(spark_path), load(goose_path)
    if spark.keys() != goose.keys():
        sys.exit(f"case sets differ: {sorted(spark.keys() ^ goose.keys())}")
    counts = {}
    for name in sorted(spark):
        kind, detail = classify(spark[name], goose[name])
        counts[kind] = counts.get(kind, 0) + 1
        if kind != "equal" and kind != "equivalent-error":
            print(f"{kind:16} {name} {detail or ''}")
            if kind in ("mismatch", "error-class", "unnumbered"):
                print(f"    spark: {json.dumps(spark[name])[:400]}")
                print(f"    goose: {json.dumps(goose[name])[:400]}")
    print(json.dumps(counts, sort_keys=True))
    return counts


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
