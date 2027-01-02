"""Record Spark Connect observations, failing on harness and transport errors."""

from contextlib import ExitStack
from datetime import date, timedelta
from decimal import Decimal
import json
import math
import os
import re
import sys
import time
from tempfile import TemporaryDirectory

os.environ["TZ"] = "UTC"
time.tzset()

from pyspark.errors import PySparkException
import cases
import review
import review4
import probes


def checked(execute):
    def stream(*args, **kwargs):
        responses = iter(execute(*args, **kwargs))
        for response in responses:
            if response.HasField("result_complete"):
                # PySpark stops reading as soon as it sees the marker.
                if next(responses, None) is not None:
                    raise RuntimeError("Response after ResultComplete")
                yield response
                return
            yield response
        # A Spark reference server can split a result across multiple streams.
        if os.environ.get("DIFF_SPARK") != "1":
            raise RuntimeError("Missing ResultComplete")

    return stream


def encode(x):
    if isinstance(x, (tuple, list)):
        return [encode(v) for v in x]
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, float) and not math.isfinite(x):
        return {"float": str(x)}
    if isinstance(x, (date, timedelta, Decimal)):
        return str(x)
    if isinstance(x, (bytes, bytearray)):
        return {"binary": x.hex()}
    return x


def error(exc):
    rpc = exc.__context__
    condition = exc.getCondition()
    message = exc.getMessage().split("JVM stacktrace:")[0].strip()
    if not condition and hasattr(rpc, "details"):
        message = rpc.details()
        code = rpc.code().name
        if code in ("UNAVAILABLE", "CANCELLED", "UNAUTHENTICATED", "DEADLINE_EXCEEDED"):
            raise exc
        match = re.match(r"\[([A-Z_][A-Z_0-9.]*)\]", message)
        condition = match[1] if match else code
    # Omit session-specific context and transient Catalyst expression IDs.
    message = re.sub(r"#\d+L?", "#", message.replace(cases.out, "<case>"))
    record = {"error": condition or type(exc).__name__, "message": message}
    sqlstate = exc.getSqlState() if hasattr(exc, "getSqlState") else None
    if isinstance(sqlstate, str) and sqlstate:
        record["sqlstate"] = sqlstate
    if record["error"] == "UNIMPLEMENTED" and hasattr(rpc, "trailing_metadata"):
        record["phase"] = dict(rpc.trailing_metadata() or ()).get("goose-phase")
    return record


NANOS_FLAG = "spark.sql.timestampNanosTypes.enabled"


def run(target, name, case):
    from pyspark.sql.connect.session import SparkSession

    with ExitStack() as stack:

        def connect():
            s = SparkSession.builder.remote(target).create()
            stack.callback(s.stop)
            # The reference servers run with SPARK_TESTING=1, which enables this preview.
            s.conf.set(NANOS_FLAG, "true")
            client = s.client
            client._stub.ExecutePlan = checked(client._stub.ExecutePlan)
            return s

        cases.out = stack.enter_context(TemporaryDirectory(prefix="connect-diff-"))
        cases.spark = connect()
        if os.environ.get("DIFF_NO_ANSI"):
            cases.spark.conf.set("spark.sql.ansi.enabled", "false")
            if cases.spark.conf.get("spark.sql.ansi.enabled") != "false":
                raise RuntimeError(f"{name}: failed to disable ANSI")
        if os.environ.get("DIFF_NO_CSE"):
            if cases.spark.conf.get("spark.sql.ansi.enabled") != "true":
                raise RuntimeError(f"{name}: ANSI disabled for control run")
            setting = "spark.sql.subexpressionElimination.enabled"
            cases.spark.conf.set(setting, "false")
            if cases.spark.conf.get(setting) != "false":
                raise RuntimeError(f"{name}: failed to disable CSE")
        cases.summaries.clear()
        cases.sql = cases.spark.sql
        cases.new_session = connect
        try:
            value = cases.rows(cases.sql(case)) if isinstance(case, str) else case()
            if cases.summaries:
                value = [cases.summaries, value]
            return {"result": encode(value), "ordered": name not in cases.UNORDERED}
        except PySparkException as exc:
            return error(exc)


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: run TARGET OUT [cases...]")
    target, out, *names = sys.argv[1:]
    # PySpark selects local channel credentials only for the literal host localhost.
    target = target.replace("sc://127.0.0.1:", "sc://localhost:", 1)
    checks = {k: v for k, v in vars(cases).items() if k.startswith("c_")}
    checks.update(cases.json_cases())
    if checks.keys() & cases.SQL.keys():
        sys.exit("Duplicate SQL and Python case names")
    checks.update(cases.SQL)
    single_row = {}
    for key, probe in review.cases():
        if key in checks:
            sys.exit(f"Duplicate review probe {key}")
        query = getattr(probe, "query", probe)
        if review4.cse_probe(key) and review4.one_row(query):
            single_row[key] = query
        checks[key] = probe if isinstance(probe, str) else lambda f=probe: cases.rows(f(cases.spark))
    for key, reason in probes.REASONS.items():
        probe = probes.REJECTIONS[reason]
        checks[key] = probe if isinstance(probe, str) else lambda f=probe: cases.rows(f(cases.spark))
    checks.update({key: sql for key, (sql, _) in probes.CONTROLS.items()})
    if missing := review4.CSE - checks.keys():
        sys.exit(f"Missing declared CSE probes: {sorted(missing)}")
    if len(names) != len(set(names)) or set(names) - checks.keys():
        sys.exit(f"Duplicate or unknown cases: {names}")
    if os.environ.get("DIFF_NO_CSE"):
        if names or os.environ.get("DIFF_SPARK") != "1":
            sys.exit("DIFF_NO_CSE requires a full Spark reference run")
        names = sorted(n for n in checks if review4.cse_probe(n))
    peers = dict(review4.peers())
    with open(out, "w") as f:
        for name in names or sorted(checks):
            print(name, file=sys.stderr, flush=True)
            record = {"case": name, **run(target, name, checks[name])}
            if os.environ.get("DIFF_NO_CSE"):
                record["ansi"] = True
            if name in single_row:
                record["single_row"] = single_row[name]
            if name in peers and "result" in record:
                full = peers[name][3]
                if peers[name][2] != full:
                    uncut = full if isinstance(full, str) else lambda: cases.rows(full(cases.spark))
                    record["uncut"] = run(target, name, uncut)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    main()
