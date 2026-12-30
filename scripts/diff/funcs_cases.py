"""Spark v4.3.0 expression and SQL tests for funcs.py. Spark supplies the oracle."""

CASES = {}
CONF = {}
LEGACY = {"spark.sql.ansi.enabled": "false"}


def _add(name, case, conf=None):
    key = "f_" + name
    if key in CASES:
        raise ValueError(f"Duplicate case: {key}")
    CASES[key] = case
    if conf:
        CONF[key] = conf


def _both(name, case):
    _add(name, case)
    _add(name + "_legacy", case, LEGACY)


def _column(expr, *values):
    rows = ", ".join(f"({value})" for value in values)
    return f"SELECT {expr} FROM VALUES {rows} AS t(x)"


def _frame(rows, schema, *expressions):
    def build(session):
        return session.createDataFrame(rows, schema).selectExpr(*expressions)

    return build


# StringExpressionsSuite: Substring. Keep constant positions as well as row inputs.
for _pos, _lengths in [(0, [2, 7, 100, 0]), (1, [2, 7, 100]), (2, [2, 6, 100]), (100, [4])]:
    _exprs = ", ".join(f"substring(x, {_pos}, {n})" for n in _lengths)
    _add(f"substring_pos{_pos}", _column(_exprs, "'example'", "NULL"))
for _fn in ("substring", "substr"):
    _add(f"{_fn}_two_args", _column(f"{_fn}(x, 0), {_fn}(x, 1), {_fn}(x, 2)", "'example'", "NULL"))
    _add(f"{_fn}_nonnull", _column(f"{_fn}(x, 0, 2)", "'example'"))
    _add(
        f"{_fn}_row_bounds",
        f"SELECT {_fn}(s, p, n) FROM VALUES ('example', -1207959552, -1207959552), "
        "('example', -3, 2), ('example', -8, 2), ('example', 2, -1), ('', 1, 2), "
        "('A\U0001f600B', 2, 1), ('a\u00e9b', -2, 1), ('e\u0301x', 1, 2), "
        "('example', NULL, 4), ('example', 100, NULL), (NULL, 100, 4) AS t(s, p, n)",
    )
    _add(
        f"{_fn}_unicode",
        f"SELECT {_fn}(s, p) FROM VALUES ('A\U0001f600B', 2), ('a\u00e9b', -2), "
        "('e\u0301x', 2), ('example', NULL), (NULL, 1) AS t(s, p)",
    )
_add("substring_null_bounds", _column("substring(x, NULL, 2), substring(x, 0, NULL)", "'example'"))
_add("substring_max_length", "SELECT substring('example', p, 2147483647) FROM VALUES (0), (1), (2) AS t(p)")

# StringExpressionsSuite: Substring, binary offsets and SPARK-58708.
for _side, _positions in [("positive", [0, 1, 2, 3, 4, 8]), ("negative", [-1, -2, -3, -4, -5, -8])]:
    _add("substring_binary_" + _side, _column("substring(X'01020304', x, 2)", *_positions))
for _slug, _pos, _length in [
    ("underflow", -1207959552, -1207959552),
    ("min_length", -2147483647, -2147483648),
    ("min_position", -2147483648, 2),
    ("max_length", 1, 2147483647),
    ("both_limits", -2147483648, 2147483647),
]:
    _add("substring_binary_" + _slug, _column(f"substring(x, {_pos}, {_length})", "X'01020304'", "NULL"))

# string-functions.sql and nonansi/string-functions.sql: comma and FROM/FOR syntax.
for _fn in ("substr", "substring"):
    for _syntax, _args in [
        ("comma", [", 5", ", -3", ", 5, 1"]),
        ("from", [" FROM 5", " FROM -3", " FROM 5 FOR 1"]),
    ]:
        _both(f"{_fn}_spark_sql_{_syntax}", "SELECT " + ", ".join(f"{_fn}('Spark SQL'{a})" for a in _args))
_both("substr_base64_format", "SELECT substr('base64whynot', 0, 6)")

# postgreSQL/strings.sql: SQL syntax and the four long strings in toasttest.
_add("substring_digits", "SELECT substring('1234567890' FROM 3), substring('1234567890' FROM 4 FOR 3)")
_toast = ["repeat('1234567890', 10000)"] * 4
_add("substr_long", _column("substr(x, 99995), substr(x, 99995, 10)", *_toast))

# group-by-all-mosha.sql, scalar-subquery-select.sql, join-asof-semantics.sql,
# sql-session-variables.sql and cte-recursion.sql: isolate the scalar projections.
_add("substring_words", _column("substring(x, 2, 3)", "'hello world'", "'oh no'", "'test'"))
_add("substring_initial", _column("substring(x, 1, 1)", "'ab'", "'abc'", "'bc'"))
_add("substr_symbols", _column("substr(x, 1, 1)", "'AAPL'", "'MSFT'", "'GOOG'"))
_add("substr_variable", _column("substr('12345', x, 1)", 1))
_prefixes = [repr("abcdefghi"[:n]) for n in range(1, 10)]
_add("substr_recursive_suffix", _column("substr(x, -1)", *_prefixes))

# StringExpressionsSuite: concat_ws. The separator is the suite's two Unicode characters.
_sep = "\u54c8\u54c8"
_add("concat_ws_null_only", "SELECT concat_ws(CAST(NULL AS STRING))")
_add("concat_ws_null_separator", "SELECT concat_ws(CAST(NULL AS STRING), 'a', 'b')")
_add("concat_ws_empty_only", "SELECT concat_ws('')")
_add("concat_ws_single", f"SELECT concat_ws('{_sep}', 'ab')")
_add("concat_ws_pair", f"SELECT concat_ws('{_sep}', 'a', 'b')")
_add("concat_ws_skip_null", f"SELECT concat_ws('{_sep}', 'a', CAST(NULL AS STRING), 'b')")
_add("concat_ws_skip_many", f"SELECT concat_ws('{_sep}', NULL, 'a', NULL, 'b', 'c')")
_add(
    "concat_ws_rows",
    f"SELECT concat_ws(sep, a, b, c) FROM VALUES ('{_sep}', 'a', NULL, 'b'), "
    "(',', NULL, NULL, NULL), ('', 'a', '', 'b'), ('|', '', 'b', ''), "
    "(NULL, 'a', 'b', 'c') AS t(sep, a, b, c)",
)
_add("concat_ws_sep_column", _column("concat_ws(x)", "''", "'-'", "NULL"))
# The source accepts numeric arrays only. Preserve the suite's array shapes and
# NULL positions, using Spark's implicit string conversion for the elements.
_add("concat_ws_array", _frame([([1],), ([1, 2],), (None,)], "a array<int>", f"concat_ws('{_sep}', a)"))
_add(
    "concat_ws_arrays",
    _frame(
        [([1, None, 2], b) for b in ([None, 4], [], [None])],
        "a array<int>, b array<int>",
        f"concat_ws('{_sep}', a, NULL, 'c', b)",
    ),
)

# string-functions.sql, postgreSQL/text.sql, group-by-alias.sql, order-by-alias.sql, selectExcept.sql.
_both("concat_ws_no_args", "SELECT concat_ws()")
_add("concat_ws_one", "SELECT concat_ws('#', 'one')")
_add(
    "concat_ws_mixed", "SELECT concat_ws('#', 1, 2, 3, 'hello', true, false, to_date('20100309', 'yyyyMMdd'))"
)
_add("concat_ws_numbers", "SELECT concat_ws(',', 10, 20, NULL, 30)")
_add("concat_ws_empty", "SELECT concat_ws('', 10, 20, NULL, 30)")
_add("concat_ws_null_numbers", "SELECT concat_ws(NULL, 10, 20, NULL, 30) IS NULL")
_add(
    "concat_ws_int_columns",
    "SELECT concat_ws(' ', a, b) FROM VALUES (1, 1), (1, 2), (2, 1), (2, 2), "
    "(3, 1), (3, 2), (NULL, 1), (3, NULL), (NULL, NULL) AS t(a, b)",
)
_add("concat_ws_star", "SELECT concat_ws(',', *) FROM VALUES (1, 2, NULL, 4, 5) AS t(a, b, c, d, e)")

# charvarchar.sql: supply the padded CHAR values read back from char_tbl4.
_chars = (
    " FROM VALUES (NULL, NULL, NULL, NULL), (NULL, NULL, 'S', NULL), "
    "('N      ', 'N       ', 'N ', 'N'), ('Ne     ', 'Ne      ', 'Sp', 'Ne'), "
    "('Net    ', 'Net     ', 'Spa  ', 'Net  '), ('NetE   ', 'NetE    ', 'Spar', 'NetE'), "
    "('NetEa  ', 'NetEa   ', 'Spark ', 'NetEa '), ('NetEas ', 'NetEas  ', 'Spark', 'NetEas '), "
    "('NetEase', 'NetEase ', 'Spark-', 'NetEase') AS t(c7, c8, v, s)"
)
_add(
    "substring_padded", "SELECT substring(c7, 2), substring(c8, 2), substring(v, 3), substring(s, 2)" + _chars
)
_add(
    "concat_ws_padded",
    "SELECT concat_ws('|', c7, c8), concat_ws('|', c7, v), concat_ws('|', c7, s), concat_ws('|', v, s)"
    + _chars,
)

# collations-string-functions.sql and collations-aliases.sql: t1's two collated columns.
_collated = (
    " FROM VALUES "
    + ", ".join(
        f"('{binary}', '{lcase}' COLLATE UTF8_LCASE)"
        for binary, lcase in [
            ("Spark", "SQL"),
            ("aaAaAAaA", "aaAaAAaA"),
            ("aaAaAAaA", "aaAaaAaA"),
            ("aaAaAAaA", "aaAaaAaAaaAaaAaAaaAaaAaA"),
            ("bbAbAAbA", "a"),
            ("\u0130o", "\u0130o"),
            ("\u0130o", "\u0130o "),
            ("\u0130o ", "\u0130o"),
            ("\u0130o", "i\u0307o"),
            ("efd2", "efd2"),
            ("Hello, world! Nice day.", "Hello, world! Nice day."),
            ("Something else. Nothing here.", "Something else. Nothing here."),
            ("kitten", "sitTing"),
            ("abc", "abc"),
            ("abcdcba", "aBcDCbA"),
        ]
    )
    + " AS t(utf8_binary, utf8_lcase)"
)
_add("substr_collated", "SELECT substr(utf8_binary, 2, 2), substr(utf8_lcase, 2, 2)" + _collated)
_add(
    "substr_recollated",
    "SELECT substr(utf8_binary COLLATE UTF8_LCASE, 2, 2), substr(utf8_lcase COLLATE UTF8_BINARY, 2, 2)"
    + _collated,
)
for _slug, _args in [
    ("lcase", "' ', utf8_lcase, utf8_lcase"),
    ("mixed", "' ', utf8_binary, utf8_lcase"),
    ("conflict", "' ' COLLATE UTF8_BINARY, utf8_binary, 'SQL' COLLATE UTF8_LCASE"),
    ("explicit", "' ' COLLATE UTF8_LCASE, utf8_binary, 'SQL' COLLATE UTF8_LCASE"),
]:
    _add("concat_ws_collation_" + _slug, f"SELECT concat_ws({_args})" + _collated)
_add(
    "concat_ws_collation_literal",
    "SELECT concat_ws(',', utf8_lcase, 'word'), concat_ws(',', utf8_binary, 'word')" + _collated,
)
_add(
    "concat_ws_collation_override",
    "SELECT concat_ws(',', utf8_lcase, 'word' COLLATE UTF8_BINARY), "
    "concat_ws(',', utf8_binary, 'word' COLLATE UTF8_LCASE)" + _collated,
)


# MathExpressionsSuite: round/bround/floor/ceil (Round only). Each scale must be foldable.
def _round_scales(value, scales):
    return ", ".join(f"round({value}, {scale})" for scale in scales)


for _type, _pi in [
    ("double", "3.141592653589793D"),
    ("smallint", "31415S"),
    ("int", "314159265"),
    ("bigint", "31415926535897932L"),
    ("float", "3.1415F"),
]:
    _add(f"round_{_type}_negative", _column(_round_scales("x", range(-6, 0)), _pi, "NULL"))
    _add(f"round_{_type}_positive", _column(_round_scales("x", range(7)), _pi, "NULL"))
_add("round_decimal_pi", _column(_round_scales("x", range(11)), "3.1415927", "NULL"))
for _type in (
    "tinyint",
    "smallint",
    "int",
    "bigint",
    "float",
    "double",
    "decimal(10,0)",
    "decimal(20,5)",
    "decimal(38,18)",
):
    _slug = _type.replace("(", "_").replace(",", "_").rstrip(")")
    _add("round_null_" + _slug, _column("round(x, 2), round(x, CAST(NULL AS INT))", f"CAST(NULL AS {_type})"))
_add("round_half", _column("round(x, 0)", "2.5D", "3.5D", "-2.5D", "-3.5D", "NULL"))
_add("round_tenths", _column("round(x, 1)", "-0.35D", "0.35D", "NULL"))
_add("round_int_half", _column("round(x, -1)", -35, 35, "NULL"))
_add("round_decimal_half", _column("round(x, -1)", "45.00", "-45.00", "NULL"))
_add("round_default_double", _column("round(x)", "2.5D", "-2.5D", "-0.0D", "NULL"))
_add("round_default_long", "SELECT round(id) FROM range(3)")
_add("round_null_scale", _column("round(x, CAST(NULL AS INT))", "2.5D", "NULL"))
_add("round_dynamic_scale", "SELECT round(x, n) FROM VALUES (3.14D, 1), (2.5D, 0) AS t(x, n)")
_add("round_nonfinite", _column("round(CAST(x AS DOUBLE), 2)", "'NaN'", "'Infinity'", "'-Infinity'"))

# MathExpressionsSuite: SPARK-42045. math.sql and nonansi/math.sql also cover
# negative overflow (the INT input in math.sql is -MaxValue, not MinValue).
for _type, _sample, _maximum, _negative in [
    ("tinyint", "25Y", "127Y", "-128Y"),
    ("smallint", "525S", "32767S", "-32768S"),
    ("int", "525", "2147483647", "-2147483647"),
    ("bigint", "525L", "9223372036854775807L", "-9223372036854775808L"),
]:
    _both(f"round_{_type}_scales", "SELECT " + _round_scales(_sample, [1, 0, -1, -2, -3]))
    _both(f"round_{_type}_overflow", _column("round(x, -1)", _maximum, "NULL"))
    _both(f"round_{_type}_underflow", f"SELECT round({_negative}, -1)")

# ArithmeticExpressionSuite: Abs, including IntegralLiteralTestUtils' values
# immediately outside the next smaller signed type. SPARK-34742 tests all four minima.
for _type, _values in [
    ("tinyint", ["0Y", "1Y", "-1Y"]),
    ("smallint", ["0S", "1S", "-1S", "128S", "-129S"]),
    ("int", ["0", "1", "-1", "32768", "-32769"]),
    ("bigint", ["0L", "1L", "-1L", "2147483648L", "-2147483649L"]),
    ("float", ["0F", "1F", "-1F", "-0.0F"]),
    ("double", ["0D", "1D", "-1D", "-0.0D"]),
    ("decimal", [f"CAST({n} AS DECIMAL(10,0))" for n in (0, 1, -1)]),
]:
    _both("abs_" + _type, _column("abs(x)", *_values, "NULL"))
for _type, _minimum in [
    ("tinyint", "-128Y"),
    ("smallint", "-32768S"),
    ("int", "-2147483648"),
    ("bigint", "-9223372036854775808L"),
]:
    _both(f"abs_{_type}_min", _column("abs(x)", _minimum, "NULL"))

# operators.sql, typeCoercion/native/promoteStrings.sql and interval.sql.
_add("abs_fraction", "SELECT abs(-3.13), abs('-2.19')")
_add("abs_string", "SELECT abs('1')")
_both("abs_bad_string", _column("abs(x)", "'1'", "'bad'", "NULL"))
# Serialize the year-month interval in SQL since Python has no month-based timedelta.
_both("abs_year", "SELECT CAST(abs(INTERVAL '-10' YEAR) AS STRING)")
_both("abs_day", "SELECT abs(INTERVAL -'1 02:03:04.123' DAY TO SECOND)")

# postgreSQL/int2.sql, int4.sql and int8.sql.
_add("abs_pg_small", _column("abs(x)", "0S", "1234S", "-1234S", "32767S", "-32767S"))
_add("abs_pg_int", _column("abs(x)", 0, 123456, -123456, 2147483647, -2147483647))
_add(
    "abs_pg_long",
    _column("abs(x)", "456L", "4567890123456789L", "123L", "4567890123456789L", "-4567890123456789L"),
)

# pivot.sql, sql-udf.sql, join-nearest-by.sql and join-asof-semantics.sql.
_add("abs_earnings", _column("abs(x)", 10000, 20000, 5000, 48000, 30000))
_add("abs_udf_input", "SELECT abs(-5)")
_scores = ", ".join(f"({u}.0, {p}.0)" for u in (10, 20, 30) for p in (11, 22, 5, 10, 20, 30))
_add("abs_score_distance", f"SELECT abs(a - b) FROM VALUES {_scores} AS t(a, b)")
_seconds = [f"{a - b}L" for a in (5, 11, 12, -1) for b in (0, 7, 10, 8)]
_add("abs_time_distance", _column("abs(x)", *_seconds, "36672000L", "36675000L"))

# MathExpressionsSuite: log and binary log. Multiply as doubles before printing
# the SQL literals, preserving values such as 3 * 0.1 exactly as in Scala.
_positive = [f"{i * 0.1}D" for i in range(1, 21)]
_nonpositive = [f"{i * 0.1}D" for i in range(-5, 1)]
for _fn in ("ln", "log"):
    _add(f"{_fn}_positive", _column(f"{_fn}(x)", *_positive, "NULL"))
    _add(f"{_fn}_nonpositive", _column(f"{_fn}(x)", *_nonpositive, "NULL"))
    _add(f"{_fn}_range", f"SELECT {_fn}(id) FROM range(5)")
    _add(f"{_fn}_nonfinite", _column(f"{_fn}(CAST(x AS DOUBLE))", "'NaN'", "'Infinity'", "'-Infinity'"))
_pairs = ", ".join(f"({i * 0.1}D, {i * 0.2}D)" for i in range(1, 21))
_add("log_forward", f"SELECT log(a, b) FROM VALUES {_pairs} AS t(a, b)")
_add("log_reverse", f"SELECT log(b, a) FROM VALUES {_pairs} AS t(a, b)")
_add(
    "log_domain",
    "SELECT log(a, b) FROM VALUES (NULL, 1D), (1D, NULL), (-1D, 1D), (1D, -1D), "
    "(0D, 2D), (2D, 0D), (1D, 1D), (1D, 0.5D), (1D, 2D) AS t(a, b)",
)
_add("log_integer_base", _column("log(2, x)", 1, 2, 4, 8, 0, -1, "NULL"))

# postgreSQL/numeric.sql: direct LN and LOG calls (retain the decimal precisions).
_add("ln_pg_exponents", "SELECT ln(1.2345678e-28), ln(5.80397490724e5), ln(9.342536355e34)")
_add("ln_pg_fractions", "SELECT ln(0.0456789), ln(0.99949452), ln(1.00049687395), ln(1234.567890123456789)")
_add("log_pg_fractions", "SELECT log(3.4634998359873254962349856073435545), log(590489.45235237)")
_add("log_pg_ten", "SELECT log(9.999999999999999999), log(10.00000000000000000), log(10.00000000000000001)")
_add("log_pg_base_below_one", "SELECT log(0.99923, 4.58934e34)")
_add("log_pg_base_above_one", "SELECT log(1.000016, 8.452010e18)")

# postgreSQL/float8.sql and numeric.sql: project the original table inputs from VALUES.
_large = "1.2345678901234e+200"
_small = "1.2345678901234e-200"
_add("round_pg_float8", _column("round(x)", "0D", "1004.30D", "-34.84D", _large, _small))
_add("ln_pg_float8", _column("ln(x)", "1004.30D", _large, _small))
_add(
    "round_pg_decimal",
    _column(
        "round(CAST(x AS DECIMAL(38,18)))",
        "-5.5",
        "-5.499999",
        "9.5",
        "9.4999999",
        "0.0",
        "0.0000001",
        "-0.000001",
    ),
)
_numbers = [
    "0",
    "0",
    "-34338492.215397047",
    "4.31",
    "7799461.4119",
    "16397.038491",
    "93901.57763026",
    "-83028485",
    "74881",
    "-24926804.045047420",
]
_val = "CAST(x AS DECIMAL(38,10))"
_add("abs_pg_decimal", _column(f"abs({_val})", *_numbers))
_add("ln_pg_decimal", _column(f"ln(abs({_val}))", *_numbers[2:]))
_add("log_pg_decimal", _column(f"log(CAST('10' AS DECIMAL(38,18)), abs({_val}))", *_numbers[2:]))
_add("round_pg_scale200", _column(f"round({_val}, 200), ln(abs(round({_val}, 200)))", *_numbers[2:]))
# Reproduce both arguments to Round: arithmetic on num_data's DECIMAL(38,10)
# columns and the full-precision expression stored in num_exp_* at scale 10.
for _slug, _op, _scale in [("add", "+", 10), ("sub", "-", 40), ("mul", "*", 30), ("div", "/", 80)]:
    _rows = ", ".join(f"({a}, {b})" for a in _numbers for b in _numbers if _op != "/" or b != "0")
    _add(
        "round_pg_" + _slug,
        f"SELECT round(CAST(a AS DECIMAL(38,10)) {_op} CAST(b AS DECIMAL(38,10)), {_scale}), "
        f"round(CAST(a {_op} b AS DECIMAL(38,10)), {_scale}) FROM VALUES {_rows} AS t(a, b)",
    )

# percentiles.sql: a scalar Round cannot take WITHIN GROUP.
for _slug, _over in [("within_group", ""), ("window", " OVER (PARTITION BY k)")]:
    _add(
        "round_" + _slug,
        f"SELECT round(v, 0) WITHIN GROUP (ORDER BY v){_over} "
        "FROM VALUES (0, 0), (0, 10), (0, 20), (0, 30), (0, 40), (1, 10), (1, 20), "
        "(2, 10), (2, 20), (2, 25), (2, 30), (3, 60), (4, NULL) AS t(k, v)",
    )

# DateExpressionsSuite: date_add, including IntegralLiteralTestUtils' INT offsets.
for _type, _day in [("tinyint", "1Y"), ("smallint", "1S"), ("int", "1")]:
    _add(f"date_add_leap_{_type}", _column(f"date_add(x, {_day})", "DATE '2016-02-28'", "NULL"))
_add(
    "date_add_offsets",
    "SELECT date_add(d, n) FROM VALUES (DATE '2016-02-28', -365), (DATE '2016-02-28', 32768), "
    "(DATE '2016-02-28', -32769), (DATE '2016-02-28', NULL), (NULL, 1), (NULL, NULL), "
    "(DATE '2016-07-30', 1), (DATE '1970-01-01', -1) AS t(d, n)",
)
_add("date_add_parsed", _column("date_add(to_date(x, 'yyyyMMdd'), 1)", "'20160228'", "'20161231'", "NULL"))
_both("date_add_bigint_column", "SELECT date_add(DATE '2016-07-30', id) FROM range(3)")
_add("date_add_cast_id", "SELECT date_add(DATE '2016-07-30', CAST(id AS INT)) FROM range(3)")

# date.sql and nonansi/date.sql: date and day coercion, including the two date_view columns.
for _slug, _args in [
    ("date", "DATE '2011-11-11', 1"),
    ("string", "'2011-11-11', 1"),
    ("byte", "'2011-11-11', 1Y"),
    ("short", "'2011-11-11', 1S"),
    ("long", "'2011-11-11', 1L"),
    ("decimal", "'2011-11-11', 1.0"),
    ("double", "'2011-11-11', 1E1"),
    ("string_days", "'2011-11-11', '1'"),
    ("invalid_days", "'2011-11-11', '1.2'"),
    ("ltz", "TIMESTAMP_LTZ '2011-11-11 12:12:12', 1"),
    ("ntz", "TIMESTAMP_NTZ '2011-11-11 12:12:12', 1"),
]:
    _both("date_add_" + _slug, f"SELECT date_add({_args})")
_both("date_add_nulls", "SELECT date_add(NULL, 1), date_add(DATE '2011-11-11', NULL)")
_both("date_add_day_column", _column("date_add('2011-11-11', x)", "'1'", "NULL"))
_both("date_add_date_column", _column("date_add(x, 1)", "'2011-11-11'", "NULL"))

# date.sql: the three-argument date_add syntax resolves to timestamp arithmetic.
_both(
    "date_add_timestamp_units",
    "SELECT date_add(MILLISECOND, -1, TIMESTAMP '2022-02-25 01:02:03.456'), "
    "date_add(MONTH, -1, TIMESTAMP '2022-02-25 01:02:03')",
)
_both(
    "date_add_date_units",
    "SELECT date_add(MINUTE, -100, DATE '2022-02-25'), date_add(DAY, 367, DATE '2022-02-25'), "
    "date_add(YEAR, 1, DATE '2022-02-25')",
)
_both("date_add_quoted_unit", "SELECT date_add('QUARTER', 5, DATE '2022-02-25')")

# DateExpressionsSuite: Consistent error handling for datetime formatting and parsing
# functions (ParseToDate). Uppercase and lowercase letters can fail differently.
for _pattern in "YWwEuFqQecAnNp":
    _case = "upper" if _pattern.isupper() else "lower"
    _add(f"to_date_invalid_{_case}_{_pattern.lower()}", f"SELECT to_date('1', '{_pattern}')")

# date.sql, datetime-parsing-invalid.sql and their nonansi imports.
_both("to_date_iso", "SELECT to_date(NULL), to_date('2016-12-31'), to_date('2016-12-31', 'yyyy-MM-dd')")
_both("to_date_day_only", "SELECT to_date('16', 'dd')")
_both("to_date_missing_year", "SELECT to_date('02-29', 'MM-dd')")
_both("to_date_narrow_month", "SELECT to_date('26/October/2015', 'dd/MMMMM/yyyy')")
_both("to_date_wrong_separator", "SELECT to_date('2020-01-27T20:06:11.847', 'yyyy-MM-dd HH:mm:ss.SSS')")
_both("to_date_unparseable", "SELECT to_date('Unparseable', 'yyyy-MM-dd HH:mm:ss.SSS')")
_both("to_date_invalid_row", _column("to_date(x, 'yyyy-MM-dd')", "'2020-02-29'", "'2019-02-29'", "NULL"))
_both("to_date_invalid_cast", _column("to_date(x)", "'2016-12-31'", "'bad'", "NULL"))
_add("to_date_iso_rows", _column("to_date(x, 'yyyy-MM-dd')", "'2016-12-31'", "'2000-02-29'", "NULL"))
_add(
    "to_date_timestamp_rows",
    _column("to_date(x, 'yyyy-MM-dd HH:mm:ss.SSS')", "'2020-01-27 20:06:11.847'", "NULL"),
)
_add(
    "to_date_format_column",
    "SELECT to_date(s, fmt) FROM VALUES ('2016-12-31', 'yyyy-MM-dd'), ('20100309', 'yyyyMMdd'), "
    "('26/October/2015', 'dd/MMMM/yyyy'), ('16', 'dd'), (NULL, 'dd'), ('16', NULL) AS t(s, fmt)",
)
_add("to_date_null_pattern", _column("to_date(x, CAST(NULL AS STRING))", "'2016-12-31'", "NULL"))

# postgreSQL/text.sql, group-by-filter.sql and predicate-functions.sql.
_add("to_date_compact", _column("to_date(x, 'yyyyMMdd')", "'20100309'", "'20160229'", "NULL"))
_add(
    "to_date_cast_rows",
    _column(
        "to_date(x)",
        "'2001-01-01 00:00:00'",
        "'2003-01-01'",
        "'2009-07-30 04:17:52'",
        "'2017-03-01'",
        "'2022-03-01'",
        "'2022-12-31'",
        "NULL",
    ),
)

# date.sql, timestamp.sql and SPARK-22333. Empty ranges expose type and nullability
# without returning any clock readings. Compare repeated expressions in a single query.
for _fn in ("current_date", "current_timestamp"):
    _both(f"{_fn}_equal", f"SELECT {_fn}() = {_fn}()")
    _both(f"{_fn}_bare", f"SELECT {_fn} = {_fn}")
    _add(f"{_fn}_schema", f"SELECT {_fn}() FROM range(0)")
    _add(f"{_fn}_nonnull", f"SELECT {_fn}() IS NOT NULL FROM range(3)")
_both(
    "current_date_bare_call",
    "SELECT current_date = current_date(), current_timestamp = current_timestamp(), a, b "
    "FROM VALUES (1, 2), (2, 3) AS t(a, b)",
)
_add("current_date_filter", "SELECT id FROM range(3) WHERE current_date() > DATE '2020-01-01'")
_add("current_timestamp_filter", "SELECT id FROM range(3) WHERE current_timestamp() = current_timestamp()")
_add("current_timestamp_date", "SELECT CAST(current_timestamp() AS DATE) = current_date()")

# cast.sql: SPARK-57618 and SPARK-57660 anchor TIME casts to the query date.
for _zone in ("ntz", "ltz"):
    _both(
        f"current_date_time_{_zone}",
        f"SELECT CAST(CAST(TIME '12:34:56' AS TIMESTAMP_{_zone}) AS DATE) = current_date(), "
        f"CAST(CAST(TIME '12:34:56.789012345' AS TIMESTAMP_{_zone}(9)) AS DATE) = current_date()",
    )

# inline-table.sql and timestamp-ltz-nanos.sql: query-wide stability and default type.
_add("current_timestamp_inline_bare", "SELECT a FROM VALUES ('one', current_timestamp) AS t(a, b)")
_add(
    "current_timestamp_inline",
    "SELECT count(DISTINCT ct) FROM VALUES (current_timestamp()), (current_timestamp()) AS t(ct)",
)
_add(
    "current_timestamp_inline_columns",
    "SELECT a FROM VALUES (1, current_timestamp()), (2, current_timestamp()) AS t(a, b)",
)
_add("current_timestamp_type", "SELECT typeof(current_timestamp())")

# CollectionExpressionsSuite: elementAt (array cases common to linear and hash lookup).
# Keep the array as a DataFrame column even when the index is a literal.
_ints = [1, 2, 3]
_add(
    "element_at_positive",
    _frame([(_ints,), (None,)], "a array<int>", "element_at(a, 1)", "element_at(a, 2)", "element_at(a, 3)"),
)
_add(
    "element_at_negative",
    _frame(
        [(_ints,), (None,)], "a array<int>", "element_at(a, -3)", "element_at(a, -2)", "element_at(a, -1)"
    ),
)
_both(
    "element_at_variable",
    _frame(
        [(_ints, i) for i in (1, 2, 3, -3, -2, -1, None)] + [(None, 2), ([None, 2], 1), ([], None)],
        "a array<int>, i int",
        "element_at(a, i)",
    ),
)
_add(
    "element_at_bigint",
    _frame(
        [([None], 1), ([2147483648, -2147483649], -1), (None, 1)],
        "a array<bigint>, i int",
        "element_at(a, i)",
    ),
)
_add(
    "element_at_double",
    _frame(
        [([None, 2.5],), ([1.5, None],), (None,)],
        "a array<double>",
        "element_at(a, 1)",
        "element_at(a, 2)",
        "element_at(a, -2)",
        "element_at(a, -1)",
    ),
)
_add("element_at_double_index", _frame([(_ints,)], "a array<int>", "element_at(a, 1.1D)"))
_add("element_at_bigint_index", _frame([(_ints, 1)], "a array<int>, i bigint", "element_at(a, i)"))

# CollectionExpressionsSuite: SPARK-33386 and SPARK-57335, array.sql and nonansi/array.sql.
# Zero is invalid in both modes. Other out-of-bounds indices return NULL in legacy mode.
for _slug, _idx in [
    ("zero", 0),
    ("past_end", 4),
    ("before_start", -4),
    ("five", 5),
    ("minus_five", -5),
    ("min_int", -2147483648),
]:
    _both("element_at_" + _slug, _frame([(_ints,)], "a array<int>", f"element_at(a, {_idx})"))
for _slug, _arr, _idx in [
    ("zero", _ints, 0),
    ("min_int", _ints, -2147483648),
    ("empty", [], 1),
    ("negative", _ints, -5),
]:
    _both(
        "element_at_row_" + _slug,
        _frame([(_ints, 1), (_arr, _idx)], "a array<int>, i int", "element_at(a, i)"),
    )
_both(
    "element_at_null_array",
    _frame([(None, 0), (None, -5), (None, 1)], "a array<int>, i int", "element_at(a, i)"),
)


# CollectionExpressionsSuite: correctly handles ElementAt nullability for arrays.
# An input column has a single containsNull flag, unlike CreateArray's per-slot metadata.
def _required_array(rows, contains_null, *exprs):
    def build(session):
        from pyspark.sql.types import ArrayType, IntegerType, StructField, StructType

        schema = StructType(
            [
                StructField("a", ArrayType(IntegerType(), containsNull=contains_null), nullable=False),
                StructField("i", IntegerType(), nullable=False),
            ]
        )
        return session.createDataFrame(rows, schema).selectExpr(*exprs)

    return build


for _slug, _contains_null, _values in [("required", False, [1, 2]), ("nullable", True, [1, None])]:
    _both(
        "element_at_" + _slug,
        _required_array(
            [(_values, 1), (_values, -1)],
            _contains_null,
            "element_at(a, 1)",
            "element_at(a, -2)",
            "element_at(a, 2)",
            "element_at(a, -1)",
            "element_at(a, 2 - 1)",
            "element_at(a, i)",
        ),
    )
    # Empty inputs let the harness record nullability even for invalid indices.
    _both(
        f"element_at_{_slug}_schema",
        _required_array([], _contains_null, "element_at(a, 0)", "element_at(a, 4)", "element_at(a, -4)"),
    )

# CollectionExpressionsSuite: SPARK-40066 and map.sql. Include hits, misses and NULLs.
_both(
    "element_at_map",
    _frame(
        [({1: "a", 2: "b"}, 5), ({1: "a", 2: "b"}, 1), ({1: None}, 1), ({}, 1), (None, 1)],
        "m map<int,string>, k int",
        "element_at(m, k)",
    ),
)

# CollectionExpressionsSuite: Array and Map Size - legacy / Array and Map Size.
_size_flag = "spark.sql.legacy.sizeOfNull"
_arrays = _frame([(_ints,), ([],), ([1, 2],), (None,), ([1, None, 3],)], "a array<int>", "size(a)")
_add("size_default", _arrays)
for _flag in ("true", "false"):
    _add("size_ansi_sizeofnull_" + _flag, _arrays, {"spark.sql.ansi.enabled": "true", _size_flag: _flag})
    _add("size_legacy_sizeofnull_" + _flag, _arrays, {**LEGACY, _size_flag: _flag})
_maps = _frame([({"a": "a", "b": "b"},), ({},), ({"a": "a"},), (None,)], "m map<string,string>", "size(m)")
_add("size_map", _maps, {_size_flag: "false"})
_add("size_map_legacy", _maps, {**LEGACY, _size_flag: "true"})
_add("size_required", _required_array([(_ints, 1), ([], 1)], False, "size(a)"))
_add("size_wrong_type", _frame([("str",)], "s string", "size(s)"))

# array.sql primitive_arrays, group-by-all-mosha.sql and higher-order-functions.sql.
for _type, _pair in [("int", [2, 1]), ("bigint", [2, 1]), ("double", [2.0, 1.0])]:
    _both("size_" + _type, _frame([(_pair,), ([],), (None,), ([None],)], f"a array<{_type}>", "size(a)"))
_group_keys = [[1, 20, 300], [4000, 50000, 600000], [7000000, 80000000, 900000000]]
_inner = [[12, 99], [123, 42], [1], [6, 96, 65], [-1, -2], [17]]
_add("size_group_keys", _frame([(a,) for a in _group_keys], "a array<int>", "size(a)"))
_add("size_inner", _frame([(a,) for a in _inner], "a array<int>", "size(a)"))

# postgreSQL/with.sql: materialize the recursive tree paths in node order.
_paths = [
    [],
    [2],
    [3],
    [2, 4],
    [2, 5],
    [2, 6],
    [3, 7],
    [3, 8],
    [2, 4, 9],
    [2, 4, 10],
    [3, 7, 11],
    [3, 7, 12],
    [3, 7, 13],
    [2, 4, 9, 14],
    [3, 7, 11, 15],
    [3, 7, 11, 16],
]
_add("size_paths", _frame([(p,) for p in _paths], "path array<int>", "size(path)"))
