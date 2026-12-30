"""Collect typed Spark Connect observations in isolated sessions."""

import argparse
import json
import os
import re
import sys
import time

os.environ["TZ"] = "UTC"
time.tzset()

from extract import CASES
from golden import encode


def wire_info(rpc):
    from google.rpc.error_details_pb2 import ErrorInfo
    from grpc_status import rpc_status

    status = rpc_status.from_call(rpc) if rpc is not None else None
    info = ErrorInfo()
    if status:
        for detail in status.details:
            if detail.Is(ErrorInfo.DESCRIPTOR):
                detail.Unpack(info)
                break
    return info


def error(exc):
    rpc = exc.__context__
    code = rpc.code().name if hasattr(rpc, "code") else None
    if code in {"UNAVAILABLE", "CANCELLED", "UNAUTHENTICATED", "DEADLINE_EXCEEDED"}:
        raise exc
    info = wire_info(rpc if code else None)
    return {"condition": exc.getCondition(), "sql_state": exc.getSqlState(),
            "exception": type(exc).__name__, "grpc_code": code,
            "reason": info.reason, "domain": info.domain,
            "rejection_id": info.metadata.get("rejectionId"),
            "parameters": json.loads(info.metadata.get("messageParameters", "{}")),
            "message": rpc.details() if code else exc.getMessage()}


def run(target, case):
    from pyspark.errors import PySparkException
    from pyspark.sql.connect.session import SparkSession

    session = SparkSession.builder.remote(target).create()
    try:
        for key, value in case["conf"].items():
            session.conf.set(key, value)
        try:
            frame = session.sql(case["query"])
            rows = frame.collect()
            schema = frame.schema
        except PySparkException as exc:
            return error(exc)
        # Spark's simpleString does not escape delimiters in expression names.
        return {"schema": schema.simpleString(), "fields": [[f.name, f.dataType.simpleString(), f.nullable] for f in schema],
                "rows": encode(rows)}
    finally:
        session.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("out")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if not re.fullmatch(r"sc://localhost:\d+", args.target):
        parser.error("expected sc://localhost:<port> for local channel credentials")
    with CASES.open(encoding="utf-8") as source:
        cases = {c["case"]: c for c in map(json.loads, source)}
    if len(args.names) != len(set(args.names)) or set(args.names) - cases.keys():
        parser.error("duplicate or unknown case names")
    with open(args.out, "w", encoding="utf-8") as out:
        for name in args.names or cases:
            print(name, file=sys.stderr, flush=True)
            case = cases[name]
            record = {"case": name, "query": case["query"], "conf": case["conf"], **run(args.target, case)}
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
