"""Extract self-contained reads from the Spark 4.3.0 SQLQueryTestSuite goldens."""

from collections import Counter
import json
from pathlib import Path
import re
import subprocess

SPARK = "/Volumes/WorkSSD/code/spark"
TAG = "v4.3.0"
ROOT = "sql/core/src/test/resources/sql-tests/"
CASES = Path(__file__).with_name("cases.jsonl")
ANSI = "spark.sql.ansi.enabled"
# Row-generating functions in Spark v4.3.0 FunctionRegistry (expressions and table generators).
GENERATORS = {
    "explode", "explode_outer", "posexplode", "posexplode_outer", "inline", "inline_outer",
    "stack", "json_tuple", "collations", "sql_keywords", "variant_explode", "variant_explode_outer",
}
EXCLUDED = {
    "udf", "udaf", "udtf", "postgreSQL", "typeCoercion", "timestampNTZ",
    "subquery", "scripting", "variant",
}
FIXTURES = {
    "testdata", "arraydata", "mapdata", "uppercasedata", "lowercasedata",
    "aggtest", "onek", "tenk1",
}
READ = {"select", "values", "with", "from", "table"}


def git(*args):
    return subprocess.check_output(["git", "-C", SPARK, *args]).decode("utf-8")


def config(file, source):
    value = "false" if file.startswith("nonansi/") else "true"
    dimensions = {}
    for key, settings in re.findall(r"(?im)^[ \t]*--(SET|CONFIG_DIM\w*)\b(.*)$", source):
        for assignment in settings.split(","):
            name, _, setting = assignment.partition("=")
            setting = setting.strip().lower()
            if name.strip() != ANSI or setting not in ("true", "false"):
                return None
            if key.upper() == "SET":
                value = setting
            else:
                dimensions.setdefault(key.upper(), setting)
    if len(dimensions) > 1:  # Multiple axes overriding the same key are ambiguous.
        return None
    return {ANSI: next(iter(dimensions.values()), value)}


def blocks(text):
    for ordinal, block in enumerate(re.split(r"(?m)^-- !query\n", text)[1:], 1):
        query, schema, output = re.split(r"(?m)^-- !query (?:schema|output)\n", block)
        query, schema, output = query.strip(), schema.strip(), output.rstrip("\n")
        if not query or not schema.startswith("struct<") or not schema.endswith(">"):
            raise ValueError(f"Malformed query block {ordinal}")
        if schema == "struct<>" and output:
            exc, _, detail = output.partition("\n")
            info = json.loads(detail) if detail.lstrip().startswith("{") else {}
            expected = {"exception": exc, "errorClass": info.get("errorClass"),
                        "sqlState": info.get("sqlState"),
                        "parameters": info.get("messageParameters", info.get("parameters", {}))}
        else:
            rows = output.split("\n") if output else []
            # HiveResult does not escape embedded LF or distinguish an empty
            # string or binary from no rows. Preserve a scalar SELECT's literal
            # output. Binary bytes are never escaped, so LF may appear anywhere.
            if (schema.endswith(":string>") and (not output or "\n" in schema)
                    or schema.endswith(":binary>")) and single_row(query):
                rows = [output]
            expected = {"rows": rows}
        yield ordinal, query, schema, expected


# Keep quoted identifiers distinct from keywords. String contents cannot introduce
# relations, commands, parentheses or ORDER BY. Block comments may be nested.
TOKEN = re.compile(
    r"""--[^\n]*|/\*|[rR]'[^']*'|[rR]"[^"]*"|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*" """
    r"|`(?:``|[^`])*`|[\w$]+|\|[|>]|\S", re.S | re.X,  # SqlBaseLexer: || concat, |> and | pipes.
)
COMMENT = re.compile(r"/\*|\*/")


def tokens(sql, *, keep_strings=False):
    pos = 0
    while match := TOKEN.search(sql, pos):
        word = match[0]
        pos = match.end()
        if word == "/*":
            depth = 1
            for marker in COMMENT.finditer(sql, pos):
                depth += 1 if marker[0] == "/*" else -1
                if not depth:
                    pos = marker.end()
                    break
            else:
                yield ";"  # Exclude incomplete comments as unsafe to tokenize.
                return
        elif not word.startswith("--"):
            if word.endswith(("'", '"')):
                yield word if keep_strings else "''"
            else:
                yield word.lower()


def identifier(word):
    return word.strip("`").replace("``", "`")


# Clauses that can make a FROM-less SELECT yield other than exactly one row.
MULTI_ROW = {"from", "join", "where", "group", "having", "qualify", "limit", "offset",
             "union", "except", "minus", "intersect"}


# SqlBaseParser.isOperatorPipeStart(): a | followed by one of these is a pipe, else bitwise OR.
PIPE_START = {"select", "extend", "set", "drop", "as", "where", "pivot", "unpivot", "tablesample",
              "inner", "cross", "left", "right", "full", "natural", "semi", "anti", "asof", "join",
              "union", "except", "minus", "intersect", "order", "cluster", "distribute", "sort",
              "limit", "offset", "aggregate", "window", "lateral", "bin"}


def single_row(query):
    """A FROM-less SELECT with no filter, grouping, set operation, pipe or generator call
    yields exactly one row. A generator name counts only in call position.

    With default keyword behavior every keyword is a legal alias, so the word after an AS
    keyword is skipped only when it is a name and the end of the query, a comma, a closing
    parenthesis or an ORDER/SORT/DISTRIBUTE/CLUSTER BY follows it: no clause can end there.
    An AS keyword follows an expression, and is not itself an alias or a column.
    """
    words = list(tokens(query))
    if words[:1] != ["select"]:
        return False
    depth, alias = 0, False
    for prev, word, nxt, nxt2 in zip([None] + words, words, words[1:] + [None], words[2:] + [None, None]):
        depth += (word == "(") - (word == ")")
        keyword = (word == "as" and not alias and prev not in ("select", "distinct", "all")
                   and (prev in (")", "]", "''") or re.match(r"[\w$`]", prev)))
        if alias and re.match(r"[\w$`]", word) and (
                nxt in (None, ",", ")") or nxt in ("order", "sort", "distribute", "cluster") and nxt2 == "by"):
            alias = False
            continue
        alias = keyword
        if (word in MULTI_ROW or nxt == "(" and identifier(word) in GENERATORS
                or not depth and (word == "|>" or word == "|" and nxt in PIPE_START)):
            return False
    return True


def created(words):
    if words[0] not in ("create", "replace", "cache"):
        return None
    for i, word in enumerate(words):
        if word in ("view", "table", "function"):
            i += 1
            if words[i:i + 3] == ["if", "not", "exists"]:
                i += 3
            while words[i + 1:i + 2] == ["."]:
                i += 2
            if i < len(words):
                return identifier(words[i])
    return None


def cte_ends(words, end):
    """Allow only prior CTEs of a top-level, non-recursive WITH list."""
    ctes = {}
    i = 1
    while i < len(words) and words[0] == "with":
        name = words[i]
        i += 1
        if i in end:  # Optional column aliases.
            i = end[i] + 1
        if words[i:i + 1] != ["as"] or i + 1 not in end:
            break
        i = end[i + 1] + 1
        ctes[name] = i
        if words[i:i + 1] != [","]:
            break
        i += 1
    return ctes


def standalone(words, names):
    if not words or words[0] not in READ or any(identifier(w) in names for w in words):
        return False
    if set(words) & {";", "insert", "update", "delete", "merge", "create", "drop",
                     "overwrite", "truncate", "into", "identifier", "execute", "call"}:
        return False
    if "transform" in words and "using" in words:  # External script execution.
        return False
    stack, end = [], {}
    for i, word in enumerate(words):
        if word == "(":
            stack.append(i)
        elif word == ")":
            if not stack:
                return False
            end[stack.pop()] = i
    if stack:
        return False

    ctes = cte_ends(words, end)
    # Check comma joins at the same depth as FROM, but allow VALUES tuples.
    sources = [False]
    tuple_commas = set()
    for i, word in enumerate(words):
        if word == "(":
            sources.append(False)
        elif word == ")":
            sources.pop()
        elif word in ("from", "join", "table") or (
            word == "," and sources[-1] and i not in tuple_commas
        ):
            source = words[i + 1:i + 3]
            if not source:
                return False
            if source[0] == "(":
                if len(source) < 2 or source[1] not in READ:
                    return False
            elif source == ["values", "("]:
                j = end[i + 2] + 1
                while words[j:j + 2] == [",", "("]:
                    tuple_commas.add(j)
                    j = end[j + 1] + 1
            elif source == ["range", "("]:
                pass  # The only permitted table-valued function.
            elif source[0] not in ctes or ctes[source[0]] > i or source[1:] in (["."], ["("]):
                return False
            sources[-1] = True
        elif word in ("where", "group", "order", "having", "limit", "union", "select"):
            sources[-1] = False
    return True


def select(file, conf, text):
    names = FIXTURES.copy()
    stem = re.sub(r"\W", "_", file.removesuffix(".sql.out"))
    for ordinal, query, schema, expected in blocks(text):
        words = list(tokens(query))
        if not words:
            continue
        if words[0] in ("set", "reset", "use", "declare"):
            break  # Subsequent blocks may rely on session state.
        name = created(words)
        if name == "identifier":
            break  # Cannot recover a dynamically created name.
        if name:
            names.add(name)
        if standalone(words, names):
            yield {"case": f"g_{stem}_{ordinal}", "file": file, "conf": conf,
                   "query": query, "schema": schema, "expected": expected}


def main():
    paths = git("ls-tree", "-r", "--name-only", TAG, ROOT).splitlines()
    files = [p.removeprefix(ROOT + "results/") for p in paths
             if p.startswith(ROOT + "results/") and p.endswith(".sql.out")]
    cases = {}
    counts = Counter()
    for file in sorted(files):
        if EXCLUDED.intersection(Path(file).parts[:-1]):
            continue
        source = git("show", f"{TAG}:{ROOT}inputs/{file[:-4]}")
        conf = config(file, source)
        if conf is None:
            continue
        output = git("show", f"{TAG}:{ROOT}results/{file}")
        selected = list(select(file, conf, output))
        directory = str(Path(file).parent)
        counts[directory] += len(selected)
        print(f"{file} {len(selected)}")
        for record in selected:
            name = record["case"]
            if name in cases:
                raise ValueError(f"Duplicate case: {name}")
            cases[name] = record
    if not cases:
        raise ValueError(f"No cases found for {TAG}")
    with CASES.open("w", encoding="utf-8") as out:
        for record in cases.values():
            print(json.dumps(record, separators=(",", ":")), file=out)
    for directory, total in sorted(counts.items()):
        print(f"{directory}/ {total}")
    selected_files = {c["file"] for c in cases.values()}
    print(f"Selected {len(cases)} cases from {len(selected_files)} files")


if __name__ == "__main__":
    main()
