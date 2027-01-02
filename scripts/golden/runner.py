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
from golden import SESSION_ZONE, TIME_ZONE, encode

NANOS_FLAG = "spark.sql.timestampNanosTypes.enabled"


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
    if kind in ("YearMonthIntervalType", "DayTimeIntervalType", "CalendarIntervalType", "TimeType",
                "DateType", "TimestampType", "TimestampNTZType"):
        return True
    if kind == "ArrayType":
        return _has_temporal_arrow_type(dt.elementType)
    if kind == "MapType":
        return _has_temporal_arrow_type(dt.keyType) or _has_temporal_arrow_type(dt.valueType)
    if kind == "StructType":
        return any(_has_temporal_arrow_type(f.dataType) for f in dt.fields)
    return False


def _validate_and_physical_field(pa_field, spark_type, zones):
    """Validate Arrow wire contract recursively and return the zero-copy physical PyArrow field.

    Adds the Arrow time zone of every TIMESTAMP field to zones.
    """
    import pyarrow as pa

    kind = _spark_type_kind(spark_type)
    if kind == "DateType":
        if not pa.types.is_date32(pa_field.type):
            raise ValueError(f"expected Arrow Date32 for {pa_field.name}, got {pa_field.type}")
        return pa.field(pa_field.name, pa.int32(), nullable=pa_field.nullable)

    if kind in ("TimestampType", "TimestampNTZType"):
        ntz = kind == "TimestampNTZType"
        if not (pa.types.is_timestamp(pa_field.type) and pa_field.type.unit == "us"
                and (pa_field.type.tz is None) == ntz):
            raise ValueError(
                f"expected Arrow Timestamp(Microsecond, {'no zone' if ntz else 'zone'}) "
                f"for {pa_field.name}, got {pa_field.type}"
            )
        if not ntz:
            zones.add(pa_field.type.tz)
        return pa.field(pa_field.name, pa.int64(), nullable=pa_field.nullable)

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

    if kind == "CalendarIntervalType":
        if pa_field.type != pa.month_day_nano_interval():
            raise ValueError(
                f"expected Arrow Interval(MonthDayNano) for {pa_field.name}, got {pa_field.type}"
            )
        return pa_field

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
        elem = _validate_and_physical_field(pa_field.type.value_field, spark_type.elementType, zones)
        list_ty = pa.large_list(elem) if pa.types.is_large_list(pa_field.type) else pa.list_(elem)
        return pa.field(pa_field.name, list_ty, nullable=pa_field.nullable)

    if kind == "StructType":
        if not pa.types.is_struct(pa_field.type) or pa_field.type.num_fields != len(spark_type.fields):
            raise ValueError(f"expected Arrow Struct({len(spark_type.fields)}) for {pa_field.name}, got {pa_field.type}")
        children = [
            _validate_and_physical_field(pa_field.type.field(i), sf.dataType, zones)
            for i, sf in enumerate(spark_type.fields)
        ]
        return pa.field(pa_field.name, pa.struct(children), nullable=pa_field.nullable)

    if kind == "MapType":
        if not pa.types.is_map(pa_field.type):
            raise ValueError(f"expected Arrow Map for {pa_field.name}, got {pa_field.type}")
        kf = _validate_and_physical_field(pa_field.type.key_field, spark_type.keyType, zones)
        vf = _validate_and_physical_field(pa_field.type.item_field, spark_type.valueType, zones)
        return pa.field(pa_field.name, pa.map_(kf.type, vf), nullable=pa_field.nullable)

    return pa.field(pa_field.name, pa_field.type, nullable=pa_field.nullable)


def _decode_arrow_array(arr, spark_type, zone):
    """Convert a physical PyArrow Array into golden-JSON values guided by Spark DataType."""
    kind = _spark_type_kind(spark_type)
    # Raw epoch values: Python dates only span years 1..9999.
    if kind == "DateType":
        return [None if v is None else {"date_days": v} for v in arr.to_pylist()]
    if kind == "TimestampType":
        return [None if v is None else {"timestamp_us": v, "zone": zone} for v in arr.to_pylist()]
    if kind == "TimestampNTZType":
        return [None if v is None else {"timestamp_ntz_us": v} for v in arr.to_pylist()]
    if kind == "YearMonthIntervalType":
        return [None if v is None else {"ym_interval": v} for v in arr.to_pylist()]
    if kind == "DayTimeIntervalType":
        return [None if v is None else {"dt_interval": v} for v in arr.to_pylist()]
    if kind == "CalendarIntervalType":
        return [None if v is None else calendar_interval(*v) for v in arr.to_pylist()]
    if kind == "TimeType":
        return [None if v is None else {"time_ns": v} for v in arr.to_pylist()]
    if kind == "StructType":
        child_cols = [
            _decode_arrow_array(arr.field(i), sf.dataType, zone)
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
        values = _decode_arrow_array(arr.values, spark_type.elementType, zone)
        is_null = arr.is_null().to_pylist()
        return [
            None if is_null[r] else values[offsets[r] : offsets[r + 1]]
            for r in range(len(arr))
        ]
    if kind == "MapType":
        offsets = arr.offsets.to_pylist()
        keys = _decode_arrow_array(arr.keys, spark_type.keyType, zone)
        items = _decode_arrow_array(arr.items, spark_type.valueType, zone)
        is_null = arr.is_null().to_pylist()
        return [
            None
            if is_null[r]
            else {"map": [[keys[k], items[k]] for k in range(offsets[r], offsets[r + 1])]}
            for r in range(len(arr))
        ]
    return [encode(v) for v in arr.to_pylist()]


def calendar_interval(months, days, nanos):
    """An Arrow MonthDayNano triple as Spark's (months, days, microseconds)."""
    if nanos % 1000:
        raise ValueError(f"Arrow interval nanoseconds {nanos} are not whole microseconds")
    return {"calendar_interval": [months, days, nanos // 1000]}


def extract_arrow_table(table, schema, zone=None):
    """Decode a result table. A given session zone must match every Arrow TIMESTAMP zone."""
    import pyarrow as pa

    if len(table.schema) != len(schema.fields):
        raise ValueError(
            f"Arrow table width {len(table.schema)} != Spark schema width {len(schema.fields)}"
        )
    zones = set()
    phys_fields = [
        _validate_and_physical_field(table.schema.field(i), f.dataType, zones)
        for i, f in enumerate(schema.fields)
    ]
    if len(zones) > 1 or zone is not None and zones - {zone}:
        raise ValueError(f"Arrow TIMESTAMP zones {sorted(zones)} != session zone {zone}")
    zone = next(iter(zones), zone)
    phys_struct_type = pa.struct(phys_fields)
    rows = []
    for batch in table.to_batches():
        if batch.num_rows == 0:
            continue
        # Zero-copy C++ view bypasses PyArrow's missing Python wrapper for month_interval (id=21).
        phys_struct = batch.to_struct_array().view(phys_struct_type)
        cols = [
            _decode_arrow_array(phys_struct.field(c), f.dataType, zone)
            for c, f in enumerate(schema.fields)
        ]
        for r in range(batch.num_rows):
            rows.append([cols[c][r] for c in range(len(cols))])
    return rows


def observe_explicit_utf8_binary():
    """Keep an explicitly collated UTF8_BINARY string apart from the default STRING.

    Spark Connect names the collation of an explicit `STRING COLLATE UTF8_BINARY` on the
    wire and leaves it empty for the default, and Spark's goldens print the former as
    `string collate UTF8_BINARY`. PySpark's StringType erases the difference, so the
    schema converter is wrapped to keep it.
    """
    from pyspark.sql.connect import types
    from pyspark.sql.types import StringType

    class ExplicitUtf8Binary(StringType):
        def simpleString(self):
            return "string collate UTF8_BINARY"

    convert = types.proto_schema_to_pyspark_data_type
    if getattr(convert, "observes_collation", False):
        return

    def observing(schema):
        if schema.HasField("string") and schema.string.collation == "UTF8_BINARY":
            return ExplicitUtf8Binary()
        return convert(schema)

    observing.observes_collation = True
    types.proto_schema_to_pyspark_data_type = observing


def collect_collated(frame, schema):
    """The rows of a collated result, from the one execution whose schema is checked.

    A collation travels only in the schema, so ExecutePlan must send the very schema that
    AnalyzePlan did: names, types with their collations, and nullability. `collect()` would
    run the plan a second time, unchecked.
    """
    from pyspark.sql.conversion import ArrowTableToRowsConversion
    from pyspark.sql.pandas.types import from_arrow_schema

    table, exec_schema = frame._to_table()
    # Equality reads an explicit UTF8_BINARY string as the default one from the plain side
    # (see `observe_explicit_utf8_binary`), so the rendered types are compared as well.
    if (exec_schema is None or exec_schema != schema or schema != exec_schema
            or exec_schema.simpleString() != schema.simpleString()):
        raise ValueError(
            f"AnalyzePlan schema {schema.simpleString()} != ExecutePlan schema "
            f"{exec_schema and exec_schema.simpleString()} (or their nullability differs)"
        )
    # The rest is `DataFrame.collect`, which also has the Arrow types verified.
    from_arrow_schema(table.schema, prefer_timestamp_ntz=True)
    return ArrowTableToRowsConversion.convert(table, exec_schema, binary_as_bytes=frame._get_binary_as_bytes())


def run(target, case):
    from pyspark.errors import PySparkException
    from pyspark.sql.connect.session import SparkSession

    session = SparkSession.builder.remote(target).create()
    # SQLQueryTestSuite runs with the JVM default zone America/Los_Angeles.
    # The goldens were generated with nanosecond timestamp types enabled (Spark test default).
    conf = {TIME_ZONE: SESSION_ZONE, NANOS_FLAG: "true", **case["conf"]}
    try:
        for key, value in conf.items():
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
                rows = extract_arrow_table(table, schema, conf[TIME_ZONE])
            else:
                rows = encode(collect_collated(frame, schema) if "string collate " in schema.simpleString()
                              else frame.collect())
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
    observe_explicit_utf8_binary()
    with open(args.out, "w", encoding="utf-8") as out:
        for name in args.names or cases:
            print(name, file=sys.stderr, flush=True)
            case = cases[name]
            record = {"case": name, "query": case["query"], "conf": case["conf"], **run(args.target, case)}
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
