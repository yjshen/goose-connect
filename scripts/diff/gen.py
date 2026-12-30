"""Standing placement matrix. No external probe files or server state required."""

from collections import Counter
from itertools import product
from random import Random

SEED = 43004
SOURCES = (
    "range(5)",
    "VALUES (0),(1),(2),(3),(4) t(id)",
    "(SELECT id FROM range(6) LIMIT 5)",
    "(SELECT * FROM VALUES (0),(1),(2),(3),(4) t(id) OFFSET 0)",
)


def expressions(i):
    yield f"10 DIV (id-{i})"
    yield f"CAST(IF(id={i},'bad','1') AS INT)"
    yield f"(id-{i})+9223372036854775807"
    yield f"10 % (id-{i})"


def matrix():
    for src, i in product(SOURCES, range(5)):
        for e in expressions(i):
            for scalar in (
                e,
                f"IF(id={i},0,{e})",
                f"coalesce(IF(id={i},0,NULL),{e},7)",
                f"CASE WHEN id<{i} THEN 1 WHEN id={i} THEN 2 ELSE {e} END",
                f"CASE WHEN {e}=1 THEN NULL WHEN true THEN NULL ELSE 2 END",
                f"({e}) BETWEEN -1 AND 1",
                f"id BETWEEN {i} AND ({e})",
                f"IF(({e}) BETWEEN 0 AND 5,1,0) BETWEEN 0 AND 1",
                f"(({e}) BETWEEN -2 AND 2) BETWEEN false AND true",
            ):
                yield "project", f"SELECT {scalar} AS x FROM {src}"
            for pred in (
                f"id<>{i} AND ({e})>0",
                f"id={i} OR ({e})>0",
                f"id<>{i} AND ({e}) BETWEEN 0 AND 10",
                f"id BETWEEN NULL AND ({e})",
            ):
                yield "filter", f"SELECT id FROM {src} WHERE {pred}"
            for key, suffix in product(
                (f"({e}), id", f"id DESC, ({e})", f"id%3, ({e}), id", f"id={i} OR ({e}) BETWEEN -2 AND 2, id"),
                ("", " LIMIT 2"),
            ):
                yield "sort", f"SELECT id FROM {src} ORDER BY {key}{suffix}"
            yield "sort", f"SELECT id FROM {src} WHERE id={i} ORDER BY {e} LIMIT 3"
    for src, i, inner, outer in product(
        SOURCES[:2],
        range(5),
        ("LIMIT 3", "OFFSET 1", "LIMIT 3 OFFSET 1", "LIMIT 4 OFFSET 1", "LIMIT 1 OFFSET 5"),
        ("LIMIT 1", "OFFSET 1", "LIMIT 1 OFFSET 1", "LIMIT 2"),
    ):
        expr = f"id, 10 DIV (id-{i}) x"
        for child in (f"SELECT {expr} FROM {src} {inner}", f"SELECT {expr} FROM (SELECT id FROM {src} {inner})"):
            for output in ("x", f"IF(id={i},0,x)"):
                yield "chain", f"SELECT {output} FROM ({child}) {outer}"
    for src, pred, i in product(
        SOURCES,
        (
            "id<=0 AND 0<id",
            "NOT(id BETWEEN 1 AND 2) AND id BETWEEN 1 AND 2",
            "IF(id=0,NULL,false)",
            "(id+0)*0=1",
            "id*1<>id",
            "id+1<>1+id",
            "(id+9223372036854775807)*0=1",
            "pmod(1e0,2e0)=0",
            "1.0%2.0=0",
            "(1 DIV id IS NULL) AND (1 DIV id IS NOT NULL)",
        ),
        range(3),
    ):
        for first, last in ((pred, f"1 DIV (id-{i})>0"), (f"1 DIV (id-{i})>0", pred)):
            yield "boolean", f"SELECT id FROM {src} WHERE ({first}) AND ({last})"
    for x, sign, ty, cast in product(
        (
            "0.99999999999999999",
            "1.9999999999999999999",
            "127.99999999999999999",
            "0.0000000000000000001",
            "2147483647.99999999999999999",
        ),
        ("", "-"),
        ("TINYINT", "SMALLINT", "INT", "BIGINT"),
        ("CAST", "TRY_CAST"),
    ):
        yield "decimal", f"SELECT {cast}({sign}{x} AS {ty}) AS d"
    for x, y in product(
        ("1.5", "0.0000000000000000001", "0.9999999999999999999", "3.0", "1e0", "NULL"),
        ("id", "CAST(id AS INT)", "1", "2.0", "1 DIV id"),
    ):
        for expr in (f"id BETWEEN {x} AND {y}", f"{x} BETWEEN {y} AND 3", f"id NOT BETWEEN {y} AND {x}"):
            yield "between", f"SELECT {expr} AS b FROM range(4)"
    rng = Random(SEED)
    for suffix in ("a", "id", "_000", "L2", "e5x", "e", "d2", ".5a", ".a", "_", "e0", "BD", "L"):
        for n in rng.sample(range(1, 1000), 6):
            yield "lexer", f"SELECT {n}{suffix}"
    for expr in (
        ".1e",
        "1id",
        "1.2.3",
        "1..2",
        "1e+",
        "0x1F",
        "1$abc",
        "1@x",
        "r'a''b'",
        "'a'/**/'b'",
        r"'\uD800' /*x*/ '\uDC00'",
        "1.234567891e19",
        "-0e0",
        "CAST(-0e0 AS FLOAT)",
    ):
        yield "lexer", "SELECT " + expr
    yield from limit_chains()
    for src, key in product(
        ("range(12)", "range(12,0,-1)", "(SELECT id FROM range(13) LIMIT 12)"),
        ("id", "id DESC", "id%3, id", "id%3"),
    ):
        yield "sort", f"SELECT id FROM {src} ORDER BY {key}, 10 DIV (id-3) LIMIT 4"
    for q in (
        "SELECT id FROM range(10) ORDER BY id, id+1 LIMIT 2",
        "SELECT id FROM range(10) WHERE id=0 ORDER BY id, 10 DIV id LIMIT 2",
        "SELECT x FROM (SELECT id AS x FROM range(10)) ORDER BY x DESC, 10 DIV x LIMIT 2",
        "SELECT id FROM range(10) ORDER BY id, id+(1 DIV 0) LIMIT 2",
        "SELECT id FROM range(10) ORDER BY id, (10 DIV id) BETWEEN 0 AND 5 LIMIT 2",
        "SELECT id FROM range(10) ORDER BY id DESC, 10 DIV id LIMIT 10",
        "SELECT id FROM VALUES (1),(1),(2) t(id) ORDER BY id, 10 DIV (id-1) LIMIT 2",
        "SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(10) ORDER BY id, id+1)",
    ):
        yield "sort", q


def limit_chains():
    yield "chain", "SELECT x FROM (SELECT id + 1 x FROM range(10) LIMIT 5) LIMIT 2"
    for src, i in product(("range(10)", SOURCES[1]), (0, 1, 2, 4)):
        child = f"SELECT id, 10 DIV (id-{i}) x FROM {src} LIMIT 4"
        for middle in ("", " WHERE id>0", " WHERE x<0", " WHERE id<>1 AND x<0"):
            cut = f"SELECT id, x+1 y FROM ({child}){middle} LIMIT 2"
            yield "chain", cut
            yield "chain", f"SELECT y FROM ({cut}) WHERE id>0"
            yield "chain", f"SELECT IF(id={i},0,y) FROM ({cut}) LIMIT 1"
        yield "chain", f"SELECT x FROM ({child}) LIMIT 0"
        yield "chain", f"SELECT x FROM ({child}) LIMIT 2 OFFSET 1"
    for q in (
        "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE id=0 OR 10 DIV (id-1)>0 LIMIT 1",
        "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE 10 DIV (id-1)>0 LIMIT 1",
        "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(9,0,-1) LIMIT 8) WHERE x>0 LIMIT 3",
        "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 2 OFFSET 1",
        "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 3",
        "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 2",
        "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) ORDER BY id LIMIT 5) LIMIT 2",
        "SELECT x FROM (SELECT id, 10 DIV (id-2) x FROM range(10) LIMIT 5) LIMIT 2",
        "SELECT x FROM (SELECT id, 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE id>0 LIMIT 1",
        "SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) WHERE x>1 LIMIT 2",
        "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE 10 DIV id>0 LIMIT 1 OFFSET 1",
    ):
        yield "chain", q
    # A generated Range checks downstream counters on entry to a batch
    # and on resumption after emitting a row. The final consumer matters.
    for src, i, tail in product(
        ("range(2000)", "range(0,-2000,-1)"),
        (999, 1000),
        ("WHERE id<>2 AND id<>-2", "WHERE id<>1 AND id<>-1", "ORDER BY id DESC", "ORDER BY id DESC LIMIT 1"),
    ):
        bad = i if src == "range(2000)" else -i
        child = f"SELECT id,10 DIV (id-({bad})) x FROM {src} LIMIT 1500"
        yield "chain", f"SELECT id FROM (SELECT id FROM ({child}) WHERE x<1 LIMIT 3) {tail}"
    for i, cap in product((1, 3, 6), (1, 3, 4)):
        child = f"SELECT id,10 DIV (id-{i}) x FROM range(10) LIMIT 7"
        cut = f"SELECT id,x FROM ({child}) WHERE x<0 LIMIT {cap}"
        yield "chain", f"SELECT x FROM ({cut}) WHERE x<-4 LIMIT 1"
        yield "chain", f"SELECT IF(id={i},0,x) FROM ({cut}) WHERE id>0 LIMIT 2"
        yield "chain", f"SELECT id FROM ({cut}) ORDER BY id DESC"


def frames():
    from pyspark.sql.connect import functions as F
    from review import wrap

    # Includes Codex frames 197-248, keeping the original attribute's plan ID.
    for wide, slot, out in product(
        (False, True), ("id", "ID", "x.id", "x.ID", "*"), ("x.id", "y.id", "x.*", "y.*", "id", "ID")
    ):

        def project(s, wide=wide, slot=slot, out=out):
            d = s.range(2)
            if wide:
                d = d.selectExpr("id", "id+1 a")
            d = d.alias("x")
            return d.alias("y").select(d[slot]).select(out)

        yield "planid", project

    for local, i in product((False, True), range(5)):

        def base(s, local=local):
            return s.createDataFrame([(j,) for j in range(5)], "id INT") if local else s.range(5)

        for e in expressions(i):
            yield "df", lambda s, b=base, x=e: b(s).orderBy("id", F.expr(x))
            yield "df", lambda s, b=base, x=e: b(s).select(F.expr(x).between(0, 10))
            yield "df", lambda s, b=base, x=e: b(s).offset(1).selectExpr(x).limit(2)
            yield "df", lambda s, b=base, x=e, n=i: b(s).filter(f"id <> {n} AND ({x}) BETWEEN 0 AND 10")

    for local in (False, True):

        def source(s, local=local):
            return s.createDataFrame([(j,) for j in range(10)], "id LONG") if local else s.range(10)

        def limited(s, b=source):
            return b(s).selectExpr("id + 1 x").limit(5)

        yield "df", lambda s, b=limited: b(s).limit(2)
        yield "df", wrap(lambda s, b=limited: b(s).head(2))
        yield "df", wrap(lambda s, b=limited: b(s).take(2))
        yield "df", wrap(lambda s, b=limited: b(s).first())
        yield "df", lambda s, b=limited: b(s).filter("x > 1").limit(2).filter("x < 3")
        yield "df", lambda s, b=limited: b(s).limit(7).selectExpr("x+1 y").limit(3).limit(1)
        yield "df", lambda s, b=source: b(s).orderBy("id", F.expr("10 DIV id")).limit(2)
        for i in (0, 2, 4, 6):

            def child(s, b=source, i=i):
                return b(s).selectExpr("id", f"10 DIV (id-{i}) x").limit(5)

            yield "df", lambda s, b=child: b(s).limit(2)
            yield "df", lambda s, b=child: b(s).filter("x < 0").limit(2)
            yield "df", lambda s, b=child: b(s).filter("id > 0").limit(3).filter("x < 0").limit(1)
            yield "df", lambda s, b=child: b(s).limit(3).limit(2).orderBy("id")


def cardinality():
    for src, key, tail in product(
        ("", " FROM range(0)", " FROM range(1)", " FROM VALUES (1) t(id)"),
        ("10 DIV (x-1)", "x+9223372036854775807", "CAST(IF(x=1,'bad','1') AS INT)"),
        ("", " LIMIT 1", " OFFSET 0"),
    ):
        yield "singleton", f"SELECT x FROM (SELECT 1 x{src}) ORDER BY {key}{tail}"
    values = "VALUES (0),(1),(2) t(id)"
    for barrier, pred, tail in product(
        ("", " OFFSET 0", " ORDER BY id"), ("id=0", "id<0", "id<2", "id>=0"), ("", " LIMIT 2")
    ):
        for key in ("1 DIV id", "CAST(IF(id=0,'bad','2') AS INT)"):
            yield "localrows", f"SELECT id FROM (SELECT * FROM {values}{barrier}) WHERE {pred} ORDER BY {key}{tail}"
    for src, offset, cap in product(("range(3)", values), range(2, 5), ("", " LIMIT 2")):
        for head in (f"1 DIV id FROM {src}", f"id FROM {src} ORDER BY 1 DIV id", f"1 DIV id FROM {src} ORDER BY id DESC"):
            yield "offsetrows", f"SELECT {head}{cap} OFFSET {offset}"
    for i, expr, outer in product(
        (0, 1, 3, 7),
        ("x, x", "x+x", "x", "x BETWEEN -10 AND 10"),
        (" ORDER BY id DESC", " WHERE id>4", " WHERE id<2", ""),
    ):
        yield "multiref", f"SELECT id, {expr} FROM (SELECT id, 10 DIV (id-{i}) x FROM range(8) LIMIT 2){outer}"
    for src, operand in product(("range(4)", values, "(SELECT id+1 id FROM range(4))"), ("id+1", "1 DIV id", "id*2")):
        b = f"({operand} BETWEEN 0 AND 2)"
        for expr in (f"(id=0) BETWEEN false AND {b}", f"{b} BETWEEN false AND (id+2 BETWEEN 2 AND 3)"):
            yield "shared", f"SELECT id,{expr} FROM {src}"
            yield "shared", f"SELECT id FROM {src} ORDER BY {expr},id+1 BETWEEN 1 AND 2,id"
    for src, projection, order in product(
        ("range(3)", values), ("id x", "id+1 x", "id x,id%2 id"), ("id", "q.id", "x", "id%2,x", "q.x+1")
    ):
        yield "scope", f"SELECT x FROM (SELECT {projection} FROM {src}) q ORDER BY {order}"
    for source, key in product(("range(5)", values), ("id", "-id", "id+1", "id*2", "CAST(id AS INT)", "CAST(id AS DOUBLE)")):
        yield "unique", f"SELECT id FROM {source} ORDER BY {key}, 10 DIV id LIMIT 2"
    for pred in ("CAST(id AS INT)=0", "id+1=1", "id=2.5", "id=NULL"):
        yield "unique", f"SELECT id FROM range(5) WHERE {pred} ORDER BY 10 DIV id LIMIT 2"
    for inner, outer in product(("LIMIT 3", "OFFSET 1", "LIMIT 3 OFFSET 1"), ("OFFSET 1", "OFFSET 2")):
        yield "page", f"SELECT x FROM (SELECT id+1 x FROM range(10) {inner}) {outer}"
    yield "page", lambda s: s.range(10).selectExpr("id+1 x").limit(5).offset(1).limit(2)
    yield "page", lambda s: s.range(20).limit(10).offset(5)
    yield "page", lambda s: s.range(10).orderBy("id").limit(3).offset(1).selectExpr("10 DIV id y")


def cases(existing=()):
    seen = set(existing)
    counts = Counter()
    for family, q in (*matrix(), *frames(), *cardinality()):
        if isinstance(q, str):
            if q in seen:
                continue
            seen.add(q)
        counts[family] += 1
        yield f"c_gen_{family}_{counts[family]:04}", q


if __name__ == "__main__":
    import review

    print(Counter(k.split("_")[2] for k, _ in review.cases() if k.startswith("c_gen_")))
