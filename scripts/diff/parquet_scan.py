"""Shared-filesystem Parquet probes and live Spark 4.3.0 comparisons."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def rejection(s, reason):
    import cases
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(cases.out)
    file = root / "part.parquet"
    if reason == "source-uri":
        return s.read.parquet("unsupported://example/part")
    if reason == "format":
        return s.read.format("orc").load(str(root))
    if reason == "scan-glob":
        return s.read.parquet(str(root / "{a,b}"))
    if reason == "scan-empty-schema":
        return s.read.schema("struct<>").parquet(str(root))
    if reason in ("hive-partition", "scan-subdir"):
        (root / ("k=v" if reason == "hive-partition" else "child")).mkdir()
    if reason == "parquet-summary":
        (root / "_metadata").touch()
    if reason == "scan-files":
        for i in range(128):
            (root / str(i)).write_bytes(b"x")
    if reason == "scan-path":
        file = root / "literal?.parquet"
    table = pa.table({"a": [1, 2]})
    if reason == "case-collision":
        table = pa.table({"a": [1], "A": [2]})
    if reason == "parquet-type":
        table = pa.table({"a": [[1]]})
    if reason == "parquet-legacy-datetime":
        table = table.replace_schema_metadata({b"org.apache.spark.legacyINT96": b""})
    if reason == "parquet-schema-merge":
        pq.write_table(pa.table({"b": [1]}), root / "other")
    pq.write_table(table, file, use_dictionary=False)
    if reason == "scan-runtime":
        # Keep the footer intact and damage only the first page header.
        offset = pq.read_metadata(file).row_group(0).column(0).data_page_offset
        with file.open("r+b") as stream:
            stream.seek(offset)
            stream.write(bytes(4))
    if reason == "parquet-conf":
        s.conf.set("spark.sql.parquet.binaryAsString", "true")
    reader = s.read
    if reason == "parquet-schema-cast":
        reader = reader.schema("a string")
    if reason == "parquet-option":
        reader = reader.option("mergeSchema", "true")
    if reason == "scan-raise-anchor":
        reader = reader.schema("missing int")
    df = reader.parquet(str(root))
    expr = {"draw-scan": "rand()", "seed-source": "rand(7)", "scan-raise-anchor": "1 DIV 0"}.get(reason)
    return df.selectExpr(expr) if expr else df


def canonical(value):
    # Values are scalar Parquet cells or rows of those cells. Python numeric
    # equality collapses bool/int and signed zeros, and NaNs are not reflexive.
    if isinstance(value, (list, tuple)):
        return tuple(map(canonical, value))
    if isinstance(value, float):
        return ("float", value.hex())
    if isinstance(value, (bytes, bytearray)):
        return ("binary", bytes(value))
    return (type(value).__name__, value)


def bag(rows):
    return Counter(map(canonical, rows))


def sort_key(row):
    # The ordered Spark prefix is the oracle for NULL placement and NaN order.
    # Opposite zeros tie for ordering. The row comparison still checks the sign.
    key = row[0]
    return canonical(0.0 if isinstance(key, float) and key == 0.0 else key)


def check_limit(full, actual, limit, ordered_reference=None):
    if len(actual) != min(limit, len(full)) or bag(actual) - bag(full):
        raise AssertionError("LIMIT changed cardinality or introduced rows")
    if ordered_reference is not None and list(map(sort_key, actual)) != list(map(sort_key, ordered_reference)):
        raise AssertionError("ORDER BY k LIMIT selected the wrong key prefix")


def schema_fields(schema):
    return [(f.name, f.dataType, f.nullable) for f in schema]


def check_frames(left, right):
    if schema_fields(left.schema) != schema_fields(right.schema) or bag(left.collect()) != bag(right.collect()):
        raise AssertionError(f"Parquet schema or row mismatch for {left.columns}")


def check_show(left, right, count):
    # Compare the raw Connect result, including padding and the final newline.
    for n in (0, 1, count):
        for truncate in (True, False, 5):
            for vertical in (False, True):
                expected = left._show_string(n, truncate, vertical)
                actual = right._show_string(n, truncate, vertical)
                if actual != expected:
                    raise AssertionError(
                        f"_show_string({n}, {truncate}, {vertical}): {actual!r} != {expected!r}"
                    )


def expect_error(action, condition):
    from pyspark.errors import PySparkException

    try:
        action()
    except PySparkException as exc:
        if exc.getCondition() != condition:
            raise
    else:
        raise AssertionError(f"Expected {condition}")


def compare(spark, goose, root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if spark.version != "4.3.0":
        raise AssertionError(f"Expected Spark 4.3.0, got {spark.version}")
    for i, rows in enumerate([[(2, 40, "y"), (1, 30, None), (1, 20, "x")], [(2, 10, "z"), (1, 20, "x")]]):
        k, v, text = zip(*rows)
        pq.write_table(pa.table({"k": pa.array(k, pa.int32()), "v": pa.array(v, pa.int32()), "s": text}),
                       root / f"part {i}.parquet")
    (root / "_SUCCESS").touch()
    (root / "zero").touch()
    ref, actual = [s.read.parquet(str(root)) for s in (spark, goose)]
    full = ref.collect()
    for left, right in [
        (ref, actual),
        (ref.selectExpr("1"), actual.selectExpr("1")),
        (ref.filter("v > 20"), actual.filter("v > 20")),
        tuple(df.where("10 DIV k > 0").where("v > 0") for df in (ref, actual)),
        (ref.selectExpr("IF(k < 0, 1 DIV 0, 7)"), actual.selectExpr("IF(k < 0, 1 DIV 0, 7)")),
        tuple(s.read.schema("V int, missing string, K int").parquet(str(root / "part ?.*"))
              for s in (spark, goose)),
    ]:
        check_frames(left, right)
    for n in [0, 1, 2, 4, 10]:
        check_limit(full, actual.limit(n).collect(), n)
        check_limit(full, actual.orderBy("k").limit(n).collect(), n, ref.orderBy("k").limit(n).collect())

    first = str(root / "part 0.parquet")
    for paths in [(first, first), (str(root), first), (str(root / "part*"), first)]:
        check_frames(*(s.read.parquet(*paths) for s in (spark, goose)))

    # Add new fixtures only after all lazy reads of the original root finish.
    mixed, zeros = root / "mixed", root / "zeros"
    mixed.mkdir()
    zeros.mkdir()
    (mixed / "00-zero").touch()
    (zeros / "00-zero").touch()
    (zeros / "01-zero").touch()
    one = pa.table({"k": pa.array([1], pa.int32())})
    pq.write_table(one, mixed / "01-data")
    hidden = root / "_hidden.parquet"
    pq.write_table(one, hidden)
    for path in [mixed, zeros, hidden]:
        check_frames(*(s.read.schema("k int").parquet(str(path)) for s in (spark, goose)))
        if path == mixed:
            check_frames(*(s.read.parquet(str(path)) for s in (spark, goose)))
        else:
            for session in (spark, goose):
                expect_error(lambda: session.read.parquet(str(path)).collect(), "UNABLE_TO_INFER_SCHEMA")

    empty = root / "empty.parquet"
    pq.write_table(one.slice(0, 0), empty)
    for path in [empty, mixed]:
        left, right = [s.read.parquet(str(path)) for s in (spark, goose)]
        if path == mixed:
            expect_error(lambda: left.selectExpr("1 DIV 0").collect(), "DIVIDE_BY_ZERO")
            expect_error(lambda: right.selectExpr("1 DIV 0").collect(), "DIVIDE_BY_ZERO")
            left, right = left.where("k < 0"), right.where("k < 0")
        check_frames(left.selectExpr("IF(k < 0, 1 DIV 0, 7)"), right.selectExpr("IF(k < 0, 1 DIV 0, 7)"))
        check_frames(left.selectExpr("1 DIV k"), right.selectExpr("1 DIV k"))
        # Documented Rule E exception to eager Spark ConstantFolding.
        expect_error(lambda: left.selectExpr("1 DIV 0").collect(), "DIVIDE_BY_ZERO")
        if right.selectExpr("1 DIV 0").collect():
            raise AssertionError("Empty projection returned data")

    # Hadoop cancels the component before expanding '*' or following 'link'.
    (mixed / "sub").mkdir()
    (root / "link").symlink_to(mixed / "sub", target_is_directory=True)
    pq.write_table(one, mixed / "part 1.parquet")
    for component in ("*", "link", "absent"):
        path = root / component / ".." / "part 1.parquet"
        check_frames(*(s.read.parquet(str(path)) for s in (spark, goose)))

    values = [262144.125, 131072.125, 131072.625, 131072.375, -0.0, 1.4e-45, 1.17549435e-38,
              3.4028235e38, 1e-4, 11111111111.0, float("nan"), float("inf"), -float("inf")]
    preview = root / "preview.parquet"
    pq.write_table(pa.table({"id": range(len(values)), "f": pa.array(values, pa.float32())}), preview)
    left, right = [s.read.parquet(str(preview)).orderBy("id") for s in (spark, goose)]
    check_show(left, right, len(values))


if __name__ == "__main__":
    from pyspark.sql.connect.session import SparkSession

    if len(sys.argv) != 3:
        sys.exit("Usage: parquet_scan.py SPARK_URI GOOSE_URI")
    with ExitStack() as stack:
        sessions = []
        for uri in sys.argv[1:]:
            session = SparkSession.builder.remote(uri).create()
            stack.callback(session.stop)
            sessions.append(session)
        compare(*sessions, Path(stack.enter_context(TemporaryDirectory())))
        print("Parquet comparisons passed")
