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


def _spark_type_kind(dt):
    return type(dt).__name__


def _has_temporal_arrow_type(dt):
    kind = _spark_type_kind(dt)
    if kind in ("YearMonthIntervalType", "DayTimeIntervalType", "TimeType"):
        return True
    if kind == "ArrayType":
        return _has_temporal_arrow_type(dt.elementType)
    if kind == "MapType":
        return _has_temporal_arrow_type(dt.keyType) or _has_temporal_arrow_type(dt.valueType)
    if kind == "StructType":
        return any(_has_temporal_arrow_type(f.dataType) for f in dt.fields)
    return False


def _validate_and_physical_field(pa_field, spark_type):
    """Validate Arrow wire contract recursively and return the zero-copy physical PyArrow field."""
    import pyarrow as pa

    kind = _spark_type_kind(spark_type)
    if kind == "YearMonthIntervalType":
        if pa_field.type.id != 21:
            raise ValueError(
                f"expected Arrow Interval(YearMonth) (type id 21) for {pa_field.name}, "
                f"got {pa_field.type} (id={pa_field.type.id})"
            )
        return pa.field(pa_field.name, pa.int32(), nullable=pa_field.nullable)

    if kind == "DayTimeIntervalType":
        if not (pa.types.is_duration(pa_field.type) and pa_field.type.unit == "us"):
            raise ValueError(
                f"expected Arrow Duration(Microsecond) for {pa_field.name}, got {pa_field.type}"
            )
        return pa.field(pa_field.name, pa.int64(), nullable=pa_field.nullable)

    if kind == "TimeType":
        if not (pa.types.is_time64(pa_field.type) and pa_field.type.unit == "ns"):
            raise ValueError(
                f"expected Arrow Time64(Nanosecond) for {pa_field.name}, got {pa_field.type}"
            )
        meta = pa_field.metadata or {}
        expected_prec = str(spark_type.precision).encode("ascii")
        actual_prec = meta.get(b"SPARK::time::precision")
        if actual_prec != expected_prec:
            raise ValueError(
                f"expected SPARK::time::precision={expected_prec!r} for {pa_field.name}, got {actual_prec!r}"
            )
        return pa.field(pa_field.name, pa.int64(), nullable=pa_field.nullable)

    if kind == "ArrayType":
        if not (pa.types.is_list(pa_field.type) or pa.types.is_large_list(pa_field.type)):
            raise ValueError(f"expected Arrow List for {pa_field.name}, got {pa_field.type}")
        elem = _validate_and_physical_field(pa_field.type.value_field, spark_type.elementType)
        list_ty = pa.large_list(elem) if pa.types.is_large_list(pa_field.type) else pa.list_(elem)
        return pa.field(pa_field.name, list_ty, nullable=pa_field.nullable)

    if kind == "StructType":
        if not pa.types.is_struct(pa_field.type) or pa_field.type.num_fields != len(spark_type.fields):
            raise ValueError(f"expected Arrow Struct({len(spark_type.fields)}) for {pa_field.name}, got {pa_field.type}")
        children = [
            _validate_and_physical_field(pa_field.type.field(i), sf.dataType)
            for i, sf in enumerate(spark_type.fields)
        ]
        return pa.field(pa_field.name, pa.struct(children), nullable=pa_field.nullable)

    if kind == "MapType":
        if not pa.types.is_map(pa_field.type):
            raise ValueError(f"expected Arrow Map for {pa_field.name}, got {pa_field.type}")
        kf = _validate_and_physical_field(pa_field.type.key_field, spark_type.keyType)
        vf = _validate_and_physical_field(pa_field.type.item_field, spark_type.valueType)
        return pa.field(pa_field.name, pa.map_(kf.type, vf), nullable=pa_field.nullable)

    return pa.field(pa_field.name, pa_field.type, nullable=pa_field.nullable)


def _decode_arrow_array(arr, spark_type):
    """Convert a physical PyArrow Array into golden-JSON values guided by Spark DataType."""
    import pyarrow as pa

    kind = _spark_type_kind(spark_type)
    if kind == "YearMonthIntervalType":
        return [None if v is None else {"ym_interval": v} for v in arr.to_pylist()]
    if kind == "DayTimeIntervalType":
        return [None if v is None else {"dt_interval": v} for v in arr.to_pylist()]
    if kind == "TimeType":
        return [None if v is None else {"time_ns": v} for v in arr.to_pylist()]
    if kind == "StructType":
        child_cols = [
            _decode_arrow_array(arr.field(i), sf.dataType)
            for i, sf in enumerate(spark_type.fields)
        ]
        n = len(arr)
        is_null = arr.is_null().to_pylist()
        return [
            None if is_null[r] else [child_cols[c][r] for c in range(len(child_cols))]
            for r in range(n)
        ]
    if kind == "ArrayType":
        offsets = arr.offsets.to_pylist()
        values = _decode_arrow_array(arr.values, spark_type.elementType)
        is_null = arr.is_null().to_pylist()
        return [
            None if is_null[r] else values[offsets[r] : offsets[r + 1]]
            for r in range(len(arr))
        ]
    if kind == "MapType":
        offsets = arr.offsets.to_pylist()
        keys = _decode_arrow_array(arr.keys, spark_type.keyType)
        items = _decode_arrow_array(arr.items, spark_type.valueType)
        is_null = arr.is_null().to_pylist()
        return [
            None
            if is_null[r]
            else {"map": [[keys[k], items[k]] for k in range(offsets[r], offsets[r + 1])]}
            for r in range(len(arr))
        ]
    vals = arr.to_pylist()
    if pa.types.is_timestamp(arr.type) and arr.type.tz is not None:
        vals = [v.replace(tzinfo=None) if v is not None else None for v in vals]
    return [encode(v) for v in vals]


def extract_arrow_table(table, schema):
    import pyarrow as pa

    if len(table.schema) != len(schema.fields):
        raise ValueError(
            f"Arrow table width {len(table.schema)} != Spark schema width {len(schema.fields)}"
        )
    phys_fields = [
        _validate_and_physical_field(table.schema.field(i), f.dataType)
        for i, f in enumerate(schema.fields)
    ]
    phys_struct_type = pa.struct(phys_fields)
    rows = []
    for batch in table.to_batches():
        if batch.num_rows == 0:
            continue
        # Zero-copy C++ view bypasses PyArrow's missing Python wrapper for month_interval (id=21).
        phys_struct = batch.to_struct_array().view(phys_struct_type)
        cols = [
            _decode_arrow_array(phys_struct.field(c), f.dataType)
            for c, f in enumerate(schema.fields)
        ]
        for r in range(batch.num_rows):
            rows.append([cols[c][r] for c in range(len(cols))])
    return rows


def run(target, case):
    from pyspark.errors import PySparkException
    from pyspark.sql.connect.session import SparkSession

    session = SparkSession.builder.remote(target).create()
    try:
        for key, value in case["conf"].items():
            session.conf.set(key, value)
        try:
            frame = session.sql(case["query"])
            schema = frame.schema
            if _has_temporal_arrow_type(schema):
                table, exec_schema = frame._to_table()
                if exec_schema is None:
                    raise ValueError(
                        f"ExecutePlan response missing schema for temporal result {schema.simpleString()}"
                    )
                if exec_schema != schema:
                    raise ValueError(
                        f"AnalyzePlan schema {schema.simpleString()} != ExecutePlan schema {exec_schema.simpleString()}"
                    )
                rows = extract_arrow_table(table, schema)
            else:
                rows = encode(frame.collect())
        except PySparkException as exc:
            return error(exc)
        # Spark's simpleString does not escape delimiters in expression names.
        return {"schema": schema.simpleString(), "fields": [[f.name, f.dataType.simpleString(), f.nullable] for f in schema],
                "rows": rows}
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
