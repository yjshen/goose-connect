//! Higher-order function analysis: lambda parsing, lexical binding, type checks and the
//! Spark 4.3.0 diagnostics, up to the `U-hof-eval` evaluation boundary.
//!
//! Expected messages were recorded from Spark 4.3.0; the live test at the end re-checks
//! them (exception class, condition, SQLSTATE and parameters) against a local PySpark.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::backend::{Discovery, Evidence};
use crate::logical::Snapshot;
use crate::lower_plan::{CompiledPlan, compile_embedded};
use crate::pb::{self, expression};
use crate::sources::{self, EvidenceMap};

fn compile(plan: crate::ir::Plan, settings: &[(&str, &str)]) -> Result<CompiledPlan, tonic::Status> {
    let mut conf = crate::default_conf();
    for (k, v) in settings {
        conf.insert((*k).into(), (*v).into());
    }
    let snap = Snapshot { settings: conf, now: 1_700_000_000_000_000 };
    let mut evidence = EvidenceMap::new();
    for (key, req) in sources::collect(&plan, &snap.settings) {
        let ev = match req.discovery {
            Ok(Discovery::None) => Ok(Evidence::None),
            Ok(_) => Err(crate::unsupported("source", "not a local relation")),
            Err(e) => Err(e),
        };
        evidence.insert(key, ev);
    }
    let read = crate::analyze::analyze(plan, &snap, &evidence)?;
    compile_embedded(read, &AtomicBool::new(false))
}

fn sql_error(sql: &str, settings: &[(&str, &str)]) -> String {
    let plan = match crate::from_sql::parse_query(sql) {
        Ok(plan) => plan,
        Err(e) => return e.message().to_owned(),
    };
    match compile(plan, settings) {
        Ok(_) => panic!("`{sql}` compiled, but higher-order functions cannot be evaluated yet"),
        Err(e) => e.message().to_owned(),
    }
}

#[track_caller]
fn assert_error(sql: &str, expected: &str) {
    let actual = sql_error(sql, &[]);
    assert!(actual.contains(expected), "`{sql}`\n expected: {expected}\n   actual: {actual}");
}

#[track_caller]
fn assert_deferred(sql: &str) {
    assert_error(sql, "UNIMPLEMENTED [U-hof-eval]");
}

#[test]
fn recorded_spark_cases_fail_in_analysis_or_at_the_evaluation_boundary() {
    let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/golden/cases.jsonl");
    let (mut errors, mut deferred) = (0, 0);
    for line in std::fs::read_to_string(cases).expect("golden cases").lines() {
        let case: serde_json::Value = serde_json::from_str(line).expect("case");
        if !case["case"].as_str().unwrap().starts_with("g_nonansi_higher_order_functions_") {
            continue;
        }
        let exception = case["expected"]["exception"].as_str().unwrap_or_default();
        let actual = sql_error(case["query"].as_str().unwrap(), &[("spark.sql.ansi.enabled", "false")]);
        if exception.ends_with("AnalysisException") {
            let condition = format!("[{}]", case["expected"]["errorClass"].as_str().unwrap());
            assert!(actual.starts_with(&condition), "{}: {actual}", case["case"]);
            errors += 1;
        } else {
            // Results and runtime errors both need evaluation.
            assert!(actual.contains("[U-hof-eval]"), "{}: {actual}", case["case"]);
            deferred += 1;
        }
    }
    assert_eq!((errors, deferred), (26, 34));
}

#[test]
fn lambda_outside_a_higher_order_function() {
    let class = |c: &str| format!("However, its class is org.apache.spark.sql.catalyst.expressions.{c}, which");
    assert_error("SELECT upper(x -> x)", &class("Upper"));
    assert_error("SELECT ceil(x -> x)", &class("CeilExpressionBuilder$"));
    assert_error("SELECT sum(x -> x)", &class("aggregate.AggregateExpression"));
    assert_error("SELECT count(x -> x) FROM range(2)", &class("aggregate.AggregateExpression"));
    assert_error(
        "SELECT transform(x -> x, array(1))",
        "[INVALID_LAMBDA_FUNCTION_CALL.PARAMETER_DOES_NOT_ACCEPT_LAMBDA_FUNCTION]",
    );
    // An aggregate name applied to a lambda is the same error next to a real aggregate.
    assert_error("SELECT count(*), sum(x -> x) FROM range(2)", &class("aggregate.AggregateExpression"));
    assert_error("SELECT id, sum(x -> x) FROM range(2) GROUP BY id", &class("aggregate.AggregateExpression"));
    // Unproven shapes are refused, never guessed.
    assert_error("SELECT upper(x -> x, 1, 2, 3)", "UNIMPLEMENTED [U-sql-expr]");
    assert_error("SELECT nosuchfn(x -> x)", "UNIMPLEMENTED [U-sql-expr]");
    assert_error("SELECT transform(array(1), x -> y -> x)", "UNIMPLEMENTED [U-sql-expr]");
}

#[test]
fn arity_and_collection_argument_checks() {
    assert_error(
        "SELECT transform(array(1), x -> x, 3)",
        "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `transform` requires 2 parameters but the actual number is 3.",
    );
    assert_error("SELECT aggregate(array(1), 0)", "The `aggregate` requires [3, 4] parameters but the actual number is 2.");
    assert_error("SELECT reduce(array(1), 0, (a, x) -> a, a -> a, 1)", "The `reduce` requires [3, 4] parameters");
    // The collection check precedes name resolution in the lambda body, which stays unbound.
    assert_error(
        "SELECT transform(1, x -> nosuch)",
        "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] Cannot resolve \"transform(1, lambdafunction(nosuch, x))\" due to data type mismatch: The first parameter requires the \"ARRAY\" type, however \"1\" has the type \"INT\".",
    );
    assert_error("SELECT filter(map(1, 2), x -> true)", "The first parameter requires the \"ARRAY\" type");
    assert_error("SELECT map_filter(array(1), (k, v) -> true)", "The first parameter requires the \"MAP\" type");
    assert_error("SELECT zip_with(array(1), 2, (x, y) -> x)", "The second parameter requires the \"ARRAY\" type");
    assert_error("SELECT map_zip_with(map(1, 2), array(1), (k, a, b) -> k)", "The second parameter requires the \"MAP\" type");
    // An untyped NULL collection is only accepted next to hidden lambdas.
    assert_error("SELECT transform(null, x -> x)", "however \"NULL\" has the type \"VOID\"");
    assert_deferred("SELECT transform(null, 1)");
    assert_deferred("SELECT aggregate(null, 0, 1, 2)");
    // The default comparator and the identity `finish` are lambdas Spark adds itself.
    assert_error(
        "SELECT array_sort(NULL)",
        "Cannot resolve \"array_sort(NULL, lambdafunction((IF(((left IS NULL) AND (right IS NULL)), 0, (IF((left IS NULL), 1, (IF((right IS NULL), -1, (IF((left < right), -1, (IF((left > right), 1, 0)))))))))), left, right))\" due to data type mismatch: The first parameter requires the \"ARRAY\" type, however \"NULL\" has the type \"VOID\".",
    );
    assert_error(
        "SELECT aggregate(NULL, 0, 1)",
        "Cannot resolve \"aggregate(NULL, 0, 1, lambdafunction(id, id))\" due to data type mismatch: The first parameter requires the \"ARRAY\" type, however \"NULL\" has the type \"VOID\".",
    );
    assert_error(
        "SELECT aggregate(NULL, 0, (a, x) -> a)",
        "Cannot resolve \"aggregate(NULL, 0, lambdafunction(a, a, x), lambdafunction(id, id))\" due to data type mismatch: The first parameter requires the \"ARRAY\" type, however \"NULL\" has the type \"VOID\".",
    );
    // The text of an unbound lambda is only printed for shapes proven against Spark.
    assert_error(
        "SELECT transform(1, X -> X + T.Id = 2 AND NOT X < 3) FROM range(1) T",
        "Cannot resolve \"transform(1, lambdafunction((((X + T.Id) = 2) AND (NOT (X < 3))), X))\"",
    );
    for body in ["x IS NOT NULL", "x IS NULL", "isnull(x)", "UPPER(x)", "x BETWEEN 1 AND 2", "x != 1", "`a.b`"] {
        assert_error(&format!("SELECT filter(1, x -> {body})"), "UNIMPLEMENTED [U-sql-expr]");
    }
    // Spark rebalances a chain of one connective and prints other literals its own way.
    for body in ["x AND x AND x AND x", "x OR x OR x", "TIMESTAMP '2020-01-01 00:00:00'", "DATE '2020-01-01'", "1.5"] {
        assert_error(&format!("SELECT transform(1, x -> {body})"), "UNIMPLEMENTED [U-sql-expr]");
    }
    assert_error("SELECT transform(1, x -> x AND x OR x)", "lambdafunction(((x AND x) OR x), x)");
    assert_error(
        "SELECT map_zip_with(map(1, 2), map(true, 2), (k, a, b) -> k)",
        "[DATATYPE_MISMATCH.MAP_ZIP_WITH_DIFF_TYPES]",
    );
    assert_deferred("SELECT map_zip_with(map(1, 2), map(1L, 3), (k, a, b) -> a + b)");
    // A struct key field is nullable when it is in either map, whichever comes first.
    let keys = ["named_struct('a', 1)", "named_struct('a', CAST(NULL AS INT))"];
    for (l, r) in [(keys[0], keys[1]), (keys[1], keys[0])] {
        assert_error(
            &format!("SELECT filter(array(1), x -> map_zip_with(map({l}, 1), map({r}, 2), (k, a, b) -> k))"),
            "has the type \"MAP<STRUCT<a: INT>, STRUCT<a: INT>>\".",
        );
    }
}

#[test]
fn lambda_parameter_checks() {
    // Spark reports the lambda's own parameter count as "expects".
    assert_error(
        "SELECT transform(array(1), (x, y, z) -> x)",
        "[INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH] Invalid lambda function call. A higher order function expects 3 arguments, but got 1.",
    );
    assert_error("SELECT exists(array(1), (x, y) -> true)", "expects 2 arguments, but got 1.");
    assert_error("SELECT aggregate(array(1), 0, x -> x)", "expects 1 arguments, but got 2.");
    assert_error("SELECT aggregate(array(1), 0, (a, x) -> a, (a, b) -> a)", "expects 2 arguments, but got 1.");
    assert_error("SELECT map_zip_with(map(1, 2), map(1, 2), (k, v) -> k)", "expects 2 arguments, but got 3.");
    // Parameter errors come before anything in the body is looked at.
    assert_error("SELECT transform(array(1), (x, x) -> sum(x))", "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]");
    assert_error("SELECT transform(array(1), (x, y, z) -> sum(x))", "expects 3 arguments, but got 1.");
    // Spark folds names with Java's rules and quotes them; neither is modeled.
    assert_error("SELECT transform(array(1), (`\u{c4}`, `\u{e4}`) -> 0)", "UNIMPLEMENTED [U-case-collision]");
    assert_error("SELECT transform(array(1), `\u{212a}` -> k)", "UNIMPLEMENTED [U-case-collision]");
    assert_error("SELECT transform(array(1), `a.b` -> 1)", "UNIMPLEMENTED [U-sql-expr]");
    assert_error("SELECT transform(array(1), (`a``b`, `A``b`) -> 1)", "UNIMPLEMENTED [U-sql-expr]");
    assert_deferred("SELECT transform(array(1), `K` -> k)");
    assert_error(
        "SELECT transform(array(1), (x, X) -> x)",
        "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES] Invalid lambda function call. The lambda function has duplicate arguments `x`, `x`. Please, consider to rename the argument names or set \"spark.sql.caseSensitive\" to \"true\".",
    );
    // Every lambda is validated before any body is resolved.
    assert_error("SELECT aggregate(array(1), 0, (a, x) -> nosuch, (a, b) -> a)", "NUM_ARGS_MISMATCH");
}

#[test]
fn lambda_result_type_checks() {
    assert_error(
        "SELECT filter(array(1), x -> x + 1)",
        "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] Cannot resolve \"filter(array(1), lambdafunction((namedlambdavariable() + 1), namedlambdavariable()))\" due to data type mismatch: The second parameter requires the \"BOOLEAN\" type, however \"lambdafunction((namedlambdavariable() + 1), namedlambdavariable())\" has the type \"INT\".",
    );
    for sql in [
        "SELECT exists(array(1), x -> 'a')",
        "SELECT forall(array(1), x -> x)",
        "SELECT map_filter(map(1, 2), (k, v) -> k)",
    ] {
        assert_error(sql, "The second parameter requires the \"BOOLEAN\" type");
    }
    assert_deferred("SELECT filter(array(1), x -> null)");
    // The merge function must return exactly the type of `zero`; nothing is widened.
    assert_error(
        "SELECT aggregate(array(1), 0, (a, x) -> a + 1L)",
        "The third parameter requires the \"INT\" type, however \"lambdafunction((namedlambdavariable() + 1), namedlambdavariable(), namedlambdavariable())\" has the type \"BIGINT\".",
    );
    assert_deferred("SELECT aggregate(array(1), 0, (a, x) -> null)");
    assert_error(
        "SELECT array_sort(array(1), (a, b) -> true)",
        "[DATATYPE_MISMATCH.UNEXPECTED_RETURN_TYPE] Cannot resolve \"array_sort(array(1), lambdafunction(true, namedlambdavariable(), namedlambdavariable()))\" due to data type mismatch: The `lambdafunction` requires return \"INT\" type, but the actual is \"BOOLEAN\" type.",
    );
    assert_error("SELECT array_sort(array(1), (a, b) -> null)", "but the actual is \"VOID\" type.");
    assert_error(
        "SELECT array_sort(array(map(1, 2)))",
        "[DATATYPE_MISMATCH.INVALID_ORDERING_TYPE] Cannot resolve \"(namedlambdavariable() < namedlambdavariable())\"",
    );
    assert_error(
        "SELECT transform_keys(map(1, 2), (k, v) -> map(k, v))",
        "[DATATYPE_MISMATCH.INVALID_MAP_KEY_TYPE]",
    );
}

#[test]
fn lexical_scoping() {
    // Parameters shadow columns and outer parameters, case-insensitively.
    assert_deferred("SELECT transform(array(1), X -> x)");
    assert_deferred("SELECT transform(array(1), arr -> arr + 1) FROM (SELECT array('a') AS arr)");
    assert_deferred("SELECT transform(array(1), x -> transform(array(2), y -> x + y))");
    assert_error(
        "SELECT transform(array(named_struct('f', 1)), x -> transform(array(2), x -> x.f))",
        "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"namedlambdavariable()\".",
    );
    // Spark reads a field of an array without structs as an element access by a string.
    assert_error("SELECT transform(array(array(1)), x -> x.f)", "UNIMPLEMENTED [U-field-extract]");
    assert_error("SELECT transform(array(named_struct('f', array(1))), x -> x.f.g)", "UNIMPLEMENTED [U-field-extract]");
    assert_error("SELECT transform(array(1), x -> array(x).f)", "UNIMPLEMENTED [U-field-extract]");
    assert_error("SELECT transform(array(1), x -> a.f) FROM (SELECT array(1) AS a)", "UNIMPLEMENTED [U-field-extract]");
    assert_error(
        "SELECT filter(array(map('f', 1)), x -> x.f)",
        "however \"lambdafunction(namedlambdavariable()[f], namedlambdavariable())\" has the type \"INT\".",
    );
    // `x.f` is a field of the parameter; other names are captured columns.
    assert_deferred("SELECT transform(array(named_struct('f', 1)), x -> x.f)");
    assert_error("SELECT transform(array(named_struct('f', 1)), x -> x.g)", "[FIELD_NOT_FOUND]");
    assert_deferred("SELECT transform(array(1), x -> x + id) FROM range(2)");
    assert_deferred("SELECT transform(array(1), x -> x + t.id) FROM range(2) t");
    assert_deferred("SELECT id, transform(array(id), x -> x + id) FROM range(3) GROUP BY id");
    assert_error("SELECT transform(array(1), x -> nosuch)", "[UNRESOLVED_COLUMN.WITHOUT_SUGGESTION]");
    assert_error("SELECT transform(array(1), x -> x) FROM range(1) WHERE x > 0", "[UNRESOLVED_COLUMN");
    // A hidden lambda has no nameable parameters: its expression binds in the outer scope.
    assert_deferred("SELECT transform(array(1), id) FROM range(2)");
    assert_error(
        "SELECT exists(array(1, 2, 3), 1)",
        "however \"lambdafunction(1, namedlambdavariable())\" has the type \"INT\".",
    );
}

#[test]
fn subqueries_and_aggregates_inside_higher_order_functions() {
    let category = "[UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.HIGHER_ORDER_FUNCTION]";
    assert_error("SELECT transform(array(1), x -> (SELECT 1))", category);
    // Spark reports the subquery before looking at the names inside it.
    assert_error("SELECT transform(array(1), x -> x + (SELECT nosuch))", category);
    assert_error("SELECT transform(array(1), x -> sum(x))", "UNIMPLEMENTED [U-hof-eval]");
    // Which error Spark reports for a subquery next to an invalid argument is not modeled.
    for sql in [
        "SELECT upper(nosuch, x -> (SELECT 1))",
        "SELECT transform(array(upper(1, 2)), x -> (SELECT 1))",
        "SELECT transform(nosuch, x -> (SELECT 1))",
    ] {
        assert_error(sql, "UNIMPLEMENTED [U-sql-expr]");
    }
    assert_error("SELECT transform(array(1), x -> (SELECT 1), 3)", "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION]");
    assert_error("SELECT exists((SELECT array(1)), x -> x > 0)", category);
    assert_error(
        "SELECT transform(array(1), x -> id) FROM range(2) GROUP BY id % 2",
        "UNIMPLEMENTED [U-aggregate-call]",
    );
}

#[test]
fn exists_and_all_keep_their_keyword_meaning_outside_lambdas() {
    assert_deferred("SELECT exists(array(1), x -> x > 0)");
    assert_deferred("SELECT NOT exists(array(1), x -> x > 0)");
    assert_deferred("SELECT `exists`(array(1), x -> x > 0)");
    assert_deferred("SELECT exists(array(1), x -> x > 0) AND EXISTS (SELECT 1)");
    // A parenthesized first argument is not a subquery, and `exists()` is a call.
    assert_deferred("SELECT exists((array(1)), x -> x > 0)");
    assert_deferred("SELECT NOT exists((array(1)), x -> x > 0)");
    assert_error("SELECT exists()", "The `exists` requires 2 parameters but the actual number is 0.");
    assert_error("SELECT exists((1))", "The `exists` requires 2 parameters but the actual number is 1.");
    // `ALL` stays a quantifier where Spark's grammar reads one, also below a parameter `all`.
    assert_deferred("SELECT transform(array(1), all -> abs(ALL 1))");
    assert_deferred("SELECT transform(array(1), all -> all + abs(ALL all) + abs(all) + abs(all * 2))");
    assert_error(
        "SELECT filter(array(5), all -> abs(all - 1))",
        "however \"lambdafunction(abs(-1), namedlambdavariable())\" has the type \"INT\".",
    );
    assert_error(
        "SELECT transform(array(1), all -> (SELECT 1 UNION ALL SELECT 2))",
        "[UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.HIGHER_ORDER_FUNCTION]",
    );
    assert_error(
        "SELECT transform(array(1), (x, all) -> (SELECT ALL 1))",
        "[UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.HIGHER_ORDER_FUNCTION]",
    );
    assert_deferred("SELECT transform(array(1), all -> all * all)");
    assert_deferred("SELECT transform(array(1), (all, i) -> all + i), count(ALL id) FROM range(2)");
    for sql in [
        "SELECT EXISTS (SELECT 1)",
        "SELECT NOT EXISTS (SELECT 1)",
        "SELECT EXISTS ((SELECT 1))",
        "SELECT EXISTS (((SELECT 1)))",
        "SELECT EXISTS ((SELECT 1) UNION (SELECT 2))",
        "SELECT EXISTS (VALUES (1))",
        "SELECT id FROM range(2) t WHERE EXISTS (WITH c AS (SELECT 1) SELECT * FROM c)",
        "SELECT ALL id FROM range(2) UNION ALL SELECT count(ALL id) FROM range(2)",
    ] {
        compile(crate::from_sql::parse_query(sql).expect(sql), &[]).expect(sql);
    }
    // Spark writes a single parameter without parentheses.
    assert_error("SELECT transform(array(1), (x) -> x)", "PARSE_SYNTAX_ERROR");
}

#[test]
fn later_analysis_errors_win_over_the_evaluation_boundary() {
    // A higher-order call is never foldable, even over literals.
    assert_error(
        "SELECT schema_of_json(transform(array('1'), x -> x)[0])",
        "[DATATYPE_MISMATCH.NON_FOLDABLE_INPUT] Cannot resolve \"schema_of_json(transform(array(1), lambdafunction(namedlambdavariable(), namedlambdavariable()))[0])\"",
    );
    assert_error("SELECT transform(array(1), x -> x), nosuch", "[UNRESOLVED_COLUMN");
    assert_error("SELECT transform(array(1), x -> x) FROM range(1) WHERE nosuch > 0", "[UNRESOLVED_COLUMN");
    // Spark checks the collection arguments of every call of an operator before its other
    // expressions: an error ahead of a call the binder has not reached is not proven.
    let array = "The first parameter requires the \"ARRAY\" type, however \"1\" has the type \"INT\".";
    assert_error("SELECT transform(1, x -> x), nosuch", array);
    for sql in [
        "SELECT nosuch, transform(1, x -> x)",
        "SELECT abs(nosuch) + transform(1, x -> x)",
        "SELECT transform(nosuch, x -> transform(1, y -> y))",
        "SELECT filter(array(1), x -> x), nosuch, transform(1, y -> y)",
        "SELECT 1 FROM range(1) WHERE nosuch > 0 AND exists(1, x -> x)",
    ] {
        assert_error(sql, "UNIMPLEMENTED [U-hof-eval]: order of the analysis errors");
    }
}

#[test]
fn binding_errors_precede_the_type_checks_of_other_calls() {
    let predicate = "The second parameter requires the \"BOOLEAN\" type";
    // Spark binds every lambda of the query before `CheckAnalysis` checks any call.
    for (later, expected) in [
        ("transform(array(1), (a, a) -> a)", "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]"),
        ("transform(array(1), (a, b, c) -> a)", "[INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH]"),
        ("upper(x -> x)", "[INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION]"),
        ("transform(array(1), x -> (SELECT 1))", "[UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.HIGHER_ORDER_FUNCTION]"),
        ("transform(array(1), x -> x, 3)", "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION]"),
        // The collection arguments of every call are checked first as well.
        ("transform(1, x -> x)", "The first parameter requires the \"ARRAY\" type"),
        // Otherwise the first failed check is reported.
        ("nosuch", predicate),
        ("transform(array(1), x -> nosuch)", predicate),
        ("filter(array(1), x -> 'a')", predicate),
        ("array_sort(array(1), (a, b) -> true)", predicate),
        ("transform(array(1), x -> x)", predicate),
    ] {
        assert_error(&format!("SELECT filter(array(1), x -> x), {later}"), expected);
    }
    assert_error(
        "SELECT transform(array(1), x -> filter(array(1), y -> y)), transform(array(1), (a, a) -> a)",
        "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]",
    );
    assert_error(
        "SELECT array_sort(array(1), (a, b) -> true), filter(array(1), x -> x)",
        "[DATATYPE_MISMATCH.UNEXPECTED_RETURN_TYPE]",
    );
    // A refusal elsewhere in the query stands: its Spark outcome is unknown.
    assert_error("SELECT filter(array(1), x -> x), upper(1, 2)", "UNIMPLEMENTED [U-argument-count]");
    // Errors Spark raises while it resolves the plan precede every check of a call.
    assert_error(
        "SELECT transform(1, x -> x), transform(array(1), (a, a) -> a)",
        "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]",
    );
    assert_error(
        "SELECT filter(array(1), x -> x), transform(array(named_struct('f', 1)), x -> x.g)",
        "[FIELD_NOT_FOUND]",
    );
    assert_error("SELECT filter(array(1), x -> x), id FROM range(1) a, range(1) b", "[AMBIGUOUS_REFERENCE]");
    // A lambda in a collection slot is reported with the collection checks, after them.
    let slot = "[INVALID_LAMBDA_FUNCTION_CALL.PARAMETER_DOES_NOT_ACCEPT_LAMBDA_FUNCTION]";
    assert_error("SELECT transform(y -> y, array(1))", slot);
    assert_error("SELECT transform(y -> y, array(1)), nosuch", slot);
    assert_error(
        "SELECT transform(y -> y, array(1)), transform(array(1), (a, a) -> a)",
        "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]",
    );
    assert_error(
        "SELECT transform(1, x -> x), transform(y -> y, array(1))",
        "The first parameter requires the \"ARRAY\" type, however \"1\" has the type \"INT\".",
    );
    // A call with a failed collection argument stays unresolved: it is reported ahead of
    // the checks of the expressions around it.
    let array = "The first parameter requires the \"ARRAY\" type, however \"1\" has the type \"INT\".";
    assert_error("SELECT transform(transform(1, x -> x), y -> y)", array);
    assert_error("SELECT abs(transform(1, x -> x)), nosuch", array);
    assert_error("SELECT filter(array(transform(1, x -> x)), y -> y)", array);
    // Orders that are not proven are refused: an error of an expression that may read an
    // unresolved call, and checks that fail in two operators.
    for sql in [
        "SELECT transform(array(transform(1, x -> x)), (a, a) -> a)",
        "SELECT transform(1, x -> x).f",
        "SELECT transform(array(a), (p, p) -> p) FROM (SELECT transform(1, x -> x) AS a)",
        "SELECT transform(1, y -> y) FROM range(1) WHERE size(filter(array(1), x -> x)) > 0",
        "SELECT nosuch FROM (SELECT filter(array(1), x -> x))",
        "SELECT transform(y -> y, array(1)) FROM range(1) WHERE size(filter(array(1), x -> x)) > 0",
        // HAVING and ORDER BY are operators above the aggregate.
        "SELECT filter(array(1), x -> x), count(*) FROM range(1) ORDER BY transform(1, y -> y)",
        "SELECT filter(array(1), x -> x), count(*) FROM range(1) HAVING exists(1, y -> y)",
    ] {
        assert_error(sql, "UNIMPLEMENTED [U-hof-eval]: order of the analysis errors");
    }
}

#[test]
fn errors_ahead_of_calls_the_binder_has_not_reached() {
    let refused = "UNIMPLEMENTED [U-hof-eval]: order of the analysis errors";
    let column = "[UNRESOLVED_COLUMN.";
    let array = "The first parameter requires the \"ARRAY\" type, however \"1\" has the type \"INT\".";
    // An error of an operator with a call the binder has not reached: `CheckAnalysis` checks
    // the collection arguments of that call first, in every operator that binds expressions.
    for sql in [
        "SELECT (SELECT nosuch + size(transform(1, x -> x)))",
        "SELECT id FROM range(2) t WHERE EXISTS (SELECT nosuch + size(transform(1, x -> x)))",
        "SELECT count(*) FROM range(2) HAVING (SELECT nosuch + size(transform(1, x -> x))) > 0",
        "SELECT 1 FROM range(1) a JOIN range(1) b ON (SELECT nosuch + size(transform(1, x -> x))) > 0",
        "WITH c AS (SELECT nosuch + size(transform(1, x -> x)) AS v) SELECT v FROM c",
        "SELECT (SELECT nosuch) FROM range(1) WHERE exists(1, x -> x)",
        "SELECT 1 FROM (SELECT 1 AS p) a JOIN (SELECT 2 AS q) b ON nosuch > 0 AND exists(1, x -> x)",
        "SELECT * FROM (SELECT 1 AS p) a JOIN (SELECT 2 AS q) b ON nosuch = 1 AND exists(1, x -> x)",
        "SELECT col1 FROM VALUES (nosuch, transform(1, x -> x))",
        // A call bound twice is reached once: the one after it is still ahead.
        "SELECT exists(array(1), x -> true), nosuch, transform(1, y -> y) GROUP BY 1, 1",
        // The checks of an aggregate come after the collection checks too.
        "SELECT id, count(*), transform(1, x -> x) FROM range(1)",
        "SELECT transform(1, x -> x) FROM range(1) GROUP BY 5",
        "SELECT sum(sum(id)), transform(1, x -> x) FROM range(1)",
        "SELECT count(*) FROM range(1) HAVING exists(1, x -> x) ORDER BY nosuch",
    ] {
        assert_error(sql, refused);
    }
    // Spark resolves the whole plan before it checks any operator: a call the binder has
    // not reached, anywhere in the plan, whose syntax may fail there is reported first.
    for sql in [
        "SELECT transform(array(1), (a, a) -> a) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(array(1), (a, b, c) -> a) FROM range(1) WHERE nosuch > 0",
        "SELECT upper(x -> x) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(c, x -> (SELECT 1)) FROM (SELECT array(1) AS c) t WHERE nosuch > 0",
        "SELECT transform(array(named_struct('f', 1)), x -> x.g) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(array(1), x -> upper(x, 1, 2)) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(array(1), x -> transform(array(x), y -> y)) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(array(1), x -> x, 3) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(DISTINCT array(1), x -> x) FROM range(1) WHERE nosuch > 0",
        "SELECT id FROM range(1) WHERE nosuch > 0 ORDER BY transform(array(1), (a, a) -> a)",
        "SELECT count(*) FROM range(1) WHERE nosuch > 0 HAVING exists(array(1), (p, p) -> p)",
        "SELECT upper(x -> x) FROM (SELECT nosuch) t",
        "SELECT upper(x -> x) FROM range(1) a JOIN (SELECT nosuch) b",
        "SELECT 1 FROM (SELECT nosuch) a JOIN range(1) b ON upper(x -> x) = 'a'",
        "WITH c AS (SELECT nosuch) SELECT upper(x -> x) FROM c",
        "SELECT (SELECT upper(x -> x)) FROM range(1) WHERE nosuch > 0",
        "SELECT 1 FROM range(1) WHERE nosuch > 0 UNION ALL SELECT size(transform(array(1), (a, a) -> a))",
        // Also behind a collection check that was already deferred, or one the binder
        // stopped in.
        "SELECT transform(1, x -> x), upper(y -> y) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(1, x -> x) FROM range(1) ORDER BY upper(y -> y)",
        "SELECT transform(nosuch, x -> upper(y -> y))",
        // A call the binder left at a check error, with a part that may fail while Spark
        // resolves it not looked at yet.
        "SELECT transform(array(1), x -> nosuch + x.f)",
        "SELECT transform(array(1), x -> upper(nosuch))",
        "SELECT transform(upper(nosuch), x -> x.f)",
        // A collection argument with a call is such a part too.
        "SELECT transform(upper(1, 2, 3), x -> x) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(map(1, 2, 3), x -> x) FROM range(1) WHERE nosuch > 0",
        "SELECT transform(named_struct('a'), x -> x) FROM range(1) WHERE nosuch > 0",
        // Spark checks the SELECT list in order and the grouping keys after it; the binder
        // binds the keys first.
        "SELECT nosuch, filter(array(1), x -> x) GROUP BY 2",
        "SELECT filter(array(1), x -> x), nosuch GROUP BY 1",
        "SELECT nosuch, 1 GROUP BY filter(array(1), x -> x)",
        "SELECT filter(array(1), x -> 'a'), 1 GROUP BY filter(array(1), x -> x)",
        // Also behind a key with an aggregate of its own, in a subquery.
        "SELECT nosuch, filter(array(1), x -> x) GROUP BY (SELECT count(*)), 2",
        "SELECT nosuch, 1 GROUP BY (SELECT count(*) FROM range(1)), filter(array(1), x -> x)",
        "SELECT nosuch, (SELECT count(*) FROM range(1)), filter(array(1), x -> x) GROUP BY 2, 3",
        // And when the key fails a check at once.
        "SELECT nosuch, transform(array(1, true), x -> x) GROUP BY 2",
        // Spark resolves the calls in the body of a lambda it has not bound.
        "SELECT transform(nosuch, x -> upper(1, 2, 3))",
        // A column of an argument the binder has not reached may be ambiguous.
        "SELECT zip_with(array(1, true), array(id), (x, y) -> x) FROM range(1) a, range(1) b",
        // Also where one relation repeats a column name.
        "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM (SELECT 1 AS a, 2 AS a) t",
        "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM (SELECT 1 AS a, 2 AS A) t",
        "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM (VALUES (1, 2)) t(a, a)",
        "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM (SELECT max(id) AS a, min(id) AS a FROM range(1)) t",
        // A cast keeps the name of its column, and a star or a generator may repeat one.
        "SELECT zip_with(array(1, true), array(id), (x, y) -> x) FROM (SELECT id, CAST(id AS INT) FROM range(1)) t",
        "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM (SELECT *, 2 AS a FROM (SELECT 1 AS a) s) t",
        // A name in a lambda body that is not a parameter is a column.
        "SELECT transform(array(1), x -> array(array(1, true), array(id))) FROM range(1) a, range(1) b",
        // Spark resolves the calls in the body of a lambda in a collection slot.
        "SELECT transform(x -> upper(1, 2, 3), array(1))",
        // A GROUP BY ALL key behind another SELECT item, and a key that is no SELECT item.
        "SELECT sum(nosuch), transform(array(1, true), x -> x) FROM range(1) GROUP BY ALL",
        "SELECT transform(array(1), x -> x), nosuch GROUP BY 1, 3",
    ] {
        assert_error(sql, refused);
    }
    // The binder goes on past an unresolved column in the SELECT list, so a later item's
    // lambda resolution error is reached and wins, as in Spark.
    assert_error(
        "SELECT transform(1, x -> x), nosuch, upper(y -> y)",
        "[INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION]",
    );
    // A lateral view, whose aliases may repeat a column name, is refused as a whole.
    assert_error(
        "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM (SELECT 1 AS a) s LATERAL VIEW explode(array(2)) g AS a",
        "UNIMPLEMENTED [U-lateral-view]",
    );
    // A call the binder has not reached, in another branch than the error, over a star or a
    // generated name that may repeat a column name, and an alias the whole plan states twice.
    for sql in [
        "SELECT nosuch UNION ALL SELECT transform(array(a), x -> x) FROM (SELECT *, 2 AS a FROM (SELECT 1 AS a) s) t",
        "SELECT nosuch UNION ALL SELECT transform(array(a), x -> x) FROM (SELECT 'a', 1 AS a) t",
        "SELECT 1 AS a, 2 AS a, zip_with(array(1, true), array(a), (x, y) -> x)",
    ] {
        assert_error(sql, refused);
    }
    // Column suggestions that are not proven to be Spark's: candidates of the same name,
    // and the hidden qualifier of an unaliased subquery.
    for sql in [
        "SELECT transform(array(1), x -> x) FROM range(1) a JOIN range(1) b ON nosuch > 0",
        "SELECT transform(array(1), x -> x) FROM range(1) a, range(1) b WHERE nosuch > 0",
        "SELECT transform(array(1), x -> x) FROM (SELECT 1 AS p) JOIN range(1) ON nosuch > 0",
        "SELECT transform(array(1), x -> x), t.nosuch FROM range(1)",
        "SELECT transform(array(1), x -> x), nosuch FROM (SELECT id, ID FROM range(1)) t",
        "SELECT count(*), transform(array(1), x -> x) FROM range(1) HAVING nosuch > 0",
        "SELECT count(*), transform(1, x -> x) FROM range(1) ORDER BY nosuch",
        "SELECT id FROM range(1) t WHERE EXISTS (SELECT transform(array(1), x -> x) FROM range(1) u WHERE nosuch > 0)",
    ] {
        assert_error(sql, "UNIMPLEMENTED [U-hof-eval]: column suggestions");
    }
    // A call that can only fail in `CheckAnalysis` leaves the error of an operator below
    // it, or of a clause checked before its own, as Spark reports it.
    for (sql, expected) in [
        ("SELECT transform(array(1), x -> x) FROM range(1) WHERE x > 0", column),
        ("SELECT nosuch FROM range(1) ORDER BY transform(array(1), x -> x)", column),
        ("SELECT nosuch FROM range(1) ORDER BY transform(1, x -> x)", column),
        ("SELECT nosuch, count(*) FROM range(1) HAVING exists(array(1), y -> y > 0)", column),
        ("SELECT nosuch, count(*) FROM range(1) ORDER BY transform(array(1), y -> y)", column),
        (
            "SELECT count(*) FROM range(1) HAVING nosuch > 0 ORDER BY transform(1, y -> y)",
            "[UNRESOLVED_COLUMN.WITH_SUGGESTION] A column, variable, or function parameter with name `nosuch` cannot be resolved. Did you mean one of the following? [`count(1)`].",
        ),
        ("SELECT id FROM range(1) GROUP BY id HAVING nosuch > 0 ORDER BY transform(1, y -> y)", column),
        ("SELECT 1 FROM (SELECT nosuch) a JOIN range(1) b ON exists(1, x -> x)", column),
        (
            "SELECT transform(array(1), x -> x) FROM (SELECT 1 AS p) a JOIN (SELECT 2 AS q) b ON nosuch > 0",
            "Did you mean one of the following? [`a`.`p`, `b`.`q`].",
        ),
        ("SELECT transform(array(1), x -> x), nosuc FROM VALUES (1, 2) t(zzz, nosuch)", "[`nosuch`, `zzz`]"),
        ("SELECT transform(array(1), x -> x), t.nosuch FROM range(1) t", "[`t`.`id`]"),
        ("SELECT transform(array(), x -> x) FROM range(1) WHERE nosuch > 0", column),
        ("SELECT transform(array(nosuch), x -> x.f)", column),
        ("SELECT transform(nosuch, x -> x.f)", column),
        ("SELECT transform(nosuch, x -> x)", column),
        ("SELECT zip_with(array(1, true), array(id), (x, y) -> x) FROM range(1)", "[DATATYPE_MISMATCH.DATA_DIFF_TYPES]"),
        ("SELECT transform(array(1, true), x -> x), nosuch GROUP BY 1", "[DATATYPE_MISMATCH.DATA_DIFF_TYPES]"),
        ("SELECT transform(array(1), x -> CASE WHEN x > 0 THEN 'a' ELSE nosuch END)", column),
        ("SELECT filter(array(1), x -> x) GROUP BY 1", "The second parameter requires the \"BOOLEAN\" type"),
        ("SELECT nosuch, (SELECT transform(1, x -> x))", column),
        // A call equal to its grouping key is bound once, as the key.
        ("SELECT transform(array(id), x -> x), nosuch FROM range(2) GROUP BY transform(array(id), x -> x)", column),
        ("SELECT transform(array(id), x -> x), nosuch FROM range(2) GROUP BY ALL", column),
        // The collection check of an aggregate query comes before its grouping checks.
        ("SELECT transform(1, x -> x), id, count(*) FROM range(1)", array),
        ("SELECT filter(array(1), x -> x), sum(id), id FROM range(1)", "The second parameter requires the \"BOOLEAN\" type"),
        // The error of the one call with a resolution hazard is the error of the query.
        ("SELECT (SELECT upper(x -> x))", "[INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION]"),
        ("SELECT (SELECT transform(array(1), (a, a) -> a))", "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]"),
        // A GROUP BY ALL key is a copy of its SELECT item, subqueries included.
        ("SELECT (SELECT upper(x -> x)) GROUP BY ALL", "[INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION]"),
        ("SELECT nosuch FROM range(1) WHERE exists(array(1), (p, p) -> p)", "[INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH]"),
        ("SELECT nosuch FROM range(1) a JOIN range(1) b ON exists(array(1), (p, p) -> p)", "[INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH]"),
    ] {
        assert_error(sql, expected);
    }
}

#[test]
fn a_local_relation_may_repeat_a_column_name() {
    use crate::ir::{DataType, Field, Node, Plan};
    let sql = "SELECT zip_with(array(1, true), array(a), (x, y) -> x) FROM range(1)";
    let error = |names: [&str; 2]| {
        let mut plan = crate::from_sql::parse_query(sql).expect("parse");
        let Node::Project { input, .. } = &mut plan.node else { panic!("not a projection") };
        let field = |name: &str| Field { name: name.into(), ty: DataType::Int, nullable: true };
        let schema = Some(names.into_iter().map(field).collect());
        *input = Some(Plan::boxed(Node::LocalRelation { data: None, schema }));
        compile(plan, &[]).map(|_| ()).expect_err("analysis error").message().to_owned()
    };
    assert!(error(["a", "b"]).contains("[DATATYPE_MISMATCH.DATA_DIFF_TYPES]"), "{}", error(["a", "b"]));
    assert!(error(["a", "A"]).contains("UNIMPLEMENTED [U-hof-eval]"), "{}", error(["a", "A"]));
}

/// The Spark exception class an analysis error is sent with.
fn error_class(sql: &str) -> String {
    let plan = crate::from_sql::parse_query(sql).expect("parse");
    let status = compile(plan, &[]).map(|_| ()).expect_err("analysis error");
    crate::errors::decode_error_info(&status).0
}

#[test]
fn field_errors_are_raised_while_spark_resolves_the_plan() {
    // `ExtractValue` fails in the resolution batch: a plain `AnalysisException`, without
    // the plan `CheckAnalysis` attaches.
    for (sql, expected) in [
        (
            "SELECT transform(array(named_struct('f', 1, 'f', 2)), x -> x.f)",
            "[AMBIGUOUS_REFERENCE_TO_FIELDS] Ambiguous reference to the field `f`. It appears 2 times in the schema.",
        ),
        ("SELECT named_struct('f', 1, 'f', 2).f", "[AMBIGUOUS_REFERENCE_TO_FIELDS] Ambiguous reference to the field `f`."),
        ("SELECT s.f FROM VALUES (named_struct('f', 1, 'f', 2)) AS t(s)", "[AMBIGUOUS_REFERENCE_TO_FIELDS]"),
        ("SELECT array(named_struct('f', 1, 'f', 2)).f", "[AMBIGUOUS_REFERENCE_TO_FIELDS]"),
        ("SELECT transform(array(named_struct('f', 1)), x -> x.g)", "[FIELD_NOT_FOUND] No such struct field `g` in `f`."),
        ("SELECT id.f FROM range(1)", "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"id\"."),
        ("SELECT id['f'] FROM range(1)", "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"id\"."),
        (
            "SELECT s.a.b FROM VALUES (named_struct('a', 1)) AS t(s)",
            "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"s.a\". Need a complex type [STRUCT, ARRAY, MAP] but got \"INT\".",
        ),
        (
            "SELECT transform(array(1), x -> x['f'])",
            "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"namedlambdavariable()\".",
        ),
        (
            "SELECT transform(array(named_struct('a', 1)), x -> x.a.b)",
            "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"namedlambdavariable().a\".",
        ),
        // The base is printed as Spark prints any expression.
        ("SELECT CAST(id AS INT)['f'] FROM range(1)", "Can't extract a value from \"CAST(id AS INT)\"."),
        ("SELECT (id + 1)['f'] FROM range(1)", "Can't extract a value from \"(id + 1)\"."),
        ("SELECT abs(id)['f'] FROM range(1)", "Can't extract a value from \"abs(id)\"."),
        ("SELECT 'a'[0]", "Can't extract a value from \"a\". Need a complex type [STRUCT, ARRAY, MAP] but got \"STRING\"."),
        (
            "SELECT transform(array(1), x -> (x + 1)['f'])",
            "Can't extract a value from \"(namedlambdavariable() + 1)\".",
        ),
        // A struct field is named by a string literal.
        (
            "SELECT transform(array(named_struct('a', 1)), x -> x[0])",
            "[INVALID_EXTRACT_FIELD_TYPE] Field name should be a non-null string literal, but it's \"0\".",
        ),
        ("SELECT named_struct('a', 1)[0]", "[INVALID_EXTRACT_FIELD_TYPE]"),
        ("SELECT s[0] FROM VALUES (named_struct('a', 1)) AS t(s)", "[INVALID_EXTRACT_FIELD_TYPE]"),
    ] {
        assert_error(sql, expected);
        assert_eq!(error_class(sql), "org.apache.spark.sql.AnalysisException", "{sql}");
    }
    // An error of this kind precedes the check of another call.
    assert_error(
        "SELECT filter(array(1), x -> x), transform(array(named_struct('f', 1, 'f', 2)), x -> x.f)",
        "[AMBIGUOUS_REFERENCE_TO_FIELDS]",
    );
    // Spark reports a field of an array that holds no struct as an index of the wrong
    // type, naming the array: that text is not proven, with `[]` as with a dot.
    for sql in [
        "SELECT array(1).f",
        "SELECT array(1)['f']",
        "SELECT transform(array(array(1)), x -> x.f)",
        "SELECT transform(array(array(1)), x -> x['f'])",
    ] {
        assert_error(sql, "UNIMPLEMENTED [U-field-extract]");
    }
}

#[test]
fn higher_order_calls_in_aggregate_queries() {
    // A call matches its own grouping key, whatever the lambda parameters are called.
    for (item, key) in [
        ("transform(array(id), x -> x)", "transform(array(id), x -> x)"),
        ("transform(array(id), y -> y)", "transform(array(id), x -> x)"),
        ("exists(array(id), x -> x > 0)", "exists(array(id), y -> y > 0)"),
        ("transform(array(1), x -> x + id)", "transform(array(1), X -> x + ID)"),
        (
            "transform(array(id), x -> transform(array(x), y -> y + x))",
            "transform(array(id), a -> transform(array(a), b -> b + a))",
        ),
    ] {
        assert_deferred(&format!("SELECT {item} FROM range(2) GROUP BY {key}"));
    }
    // Keys that differ, or that are only equal after Spark's canonicalization, do not match.
    for (item, key) in [
        ("transform(array(id), x -> x + 1)", "transform(array(id), x -> x)"),
        ("exists(array(id), x -> 0 < x)", "exists(array(id), y -> y > 0)"),
        (
            "transform(array(id), x -> transform(array(x), y -> y + x))",
            "transform(array(id), a -> transform(array(a), b -> a + a))",
        ),
    ] {
        assert_error(&format!("SELECT {item} FROM range(2) GROUP BY {key}"), "UNIMPLEMENTED [U-aggregate-call]");
    }
    // A field of a map parameter is a string key: `x.a` and `x.A` are different keys.
    let by_key = |item: &str, key: &str| {
        let call = |field: &str| format!("transform(array(map('a', id, 'A', id)), x -> x.{field})");
        format!("SELECT {} FROM range(2) GROUP BY {}", call(item), call(key))
    };
    assert_deferred(&by_key("a", "a"));
    assert_error(&by_key("A", "a"), "UNIMPLEMENTED [U-aggregate-call]");
    // The call is as volatile and as fallible as its arguments and lambda bodies.
    assert_error(
        "SELECT count(transform(array(1), x -> rand())) FROM range(2)",
        "[AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION] Non-deterministic expression \"count(transform(array(1), lambdafunction(rand(), namedlambdavariable())))\"",
    );
    assert_error(
        "SELECT count(transform(array(rand()), x -> x)) FROM range(2)",
        "[AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION]",
    );
    assert_deferred("SELECT count(transform(array(1), x -> x)) FROM range(2)");
    assert_deferred("SELECT first(transform(array(id), x -> x)) FROM range(2)");
    assert_error("SELECT first(transform(array(id), x -> 1 DIV x)) FROM range(2)", "UNIMPLEMENTED [U-first-last]");
    assert_error("SELECT first(transform(array(1 DIV id), x -> x)) FROM range(2)", "UNIMPLEMENTED [U-first-last]");
    // A lambda body in a post-window ORDER BY key is not searched for missing columns.
    let windowed = |key: &str| format!("SELECT a, sum(a) OVER () AS w FROM VALUES (1, 2) t(a, b) GROUP BY a ORDER BY {key}");
    assert_error(&windowed("sum(a)"), "[UNSUPPORTED_EXPR_FOR_OPERATOR]");
    assert_error(&windowed("sum(aggregate(array(a), 0, (acc, x) -> acc + nosuch))"), "UNIMPLEMENTED [U-window-call]");
}

#[test]
fn deep_lambda_nesting_is_bounded() {
    // Requests are analyzed on threads with the stack size `main` configures.
    std::thread::Builder::new().stack_size(64 << 20).spawn(deep_lambdas).unwrap().join().unwrap();
}

fn deep_lambdas() {
    let nested = |levels: usize| {
        let mut sql = "x + 1".to_owned();
        for _ in 0..levels {
            sql = format!("aggregate(transform(array(x), x -> {sql}), 0, (acc, x) -> acc + x)");
        }
        format!("SELECT transform(array(1), x -> {sql})")
    };
    assert_deferred(&nested(4));
    // Past the parser's nesting limit the query is refused rather than overflowing the stack.
    let refused = |sql: &str| {
        let error = crate::from_sql::parse_query(sql).expect_err("nesting limit");
        assert_eq!(
            crate::read::numbered(error).message(),
            "UNIMPLEMENTED [U-sql-syntax]: syntax outside the verified Spark grammar"
        );
    };
    refused(&nested(40));
    // The parser builds operator and accessor chains without nesting, but a lambda body
    // is analyzed recursively: a long chain there is refused as well.
    let chain = |link: &str, links: usize| format!("SELECT transform(array(1), x -> x{})", link.repeat(links));
    assert_deferred(&chain(" + 1", 60));
    assert_deferred(&chain("[0]", 1).replace("array(1)", "array(array(1))"));
    refused(&chain(" + 1", 10_000));
    refused(&chain("[0]", 10_000));
    refused(&chain(" + 1 * 2", 10_000));
    // Parentheses do not reset the count: 80 additions, half of them in a nested chain.
    let half = " + 1".repeat(40);
    refused(&format!("SELECT transform(array(1), x -> (x{half}){half})"));
    refused(&format!("SELECT transform(array(1), x -> x{half} + (x{half}))"));
    refused(&format!("SELECT transform(array(array(1)), x -> (x{half}){})", "[0]".repeat(40)));
    assert_deferred(&format!("SELECT transform(array(1), x -> (x{0}) + (x{0}))", " + 1".repeat(20)));
    // The chains of an expression string in a Connect lambda count in the same way.
    let connect = |links: usize| {
        let body = text(&format!("id{}", " + 1".repeat(links)));
        proto_plan(func("transform", vec![func("array", vec![int(1)]), lambda(&[&["x_0"]], body)]))
    };
    let error = compile(connect(60).expect("short chain"), &[]).map(|_| ()).expect_err("evaluation boundary");
    assert!(error.message().contains("[U-hof-eval]"), "{}", error.message());
    assert_eq!(
        crate::read::numbered(connect(10_000).map(|_| ()).expect_err("nesting limit")).message(),
        "UNIMPLEMENTED [U-sql-syntax]: syntax outside the verified Spark grammar"
    );
}

fn expr(e: expression::ExprType) -> pb::Expression {
    pb::Expression { expr_type: Some(e), ..Default::default() }
}

fn int(v: i32) -> pb::Expression {
    expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::Integer(v)),
        ..Default::default()
    }))
}

fn func(name: &str, arguments: Vec<pb::Expression>) -> pb::Expression {
    expr(expression::ExprType::UnresolvedFunction(expression::UnresolvedFunction {
        function_name: name.into(),
        arguments,
        ..Default::default()
    }))
}

fn string(v: &str) -> pb::Expression {
    expr(expression::ExprType::Literal(expression::Literal {
        literal_type: Some(expression::literal::LiteralType::String(v.into())),
        ..Default::default()
    }))
}

// `Column.getField(name)`, and `Column[name]`.
fn get_field(child: pb::Expression, name: &str) -> pb::Expression {
    expr(expression::ExprType::UnresolvedExtractValue(Box::new(expression::UnresolvedExtractValue {
        child: Some(Box::new(child)),
        extraction: Some(Box::new(string(name))),
    })))
}

fn text(sql: &str) -> pb::Expression {
    expr(expression::ExprType::ExpressionString(expression::ExpressionString { expression: sql.into() }))
}

fn var(parts: &[&str]) -> expression::UnresolvedNamedLambdaVariable {
    expression::UnresolvedNamedLambdaVariable { name_parts: parts.iter().map(|p| (*p).into()).collect() }
}

fn var_ref(parts: &[&str]) -> pb::Expression {
    expr(expression::ExprType::UnresolvedNamedLambdaVariable(var(parts)))
}

fn attr(name: &str) -> pb::Expression {
    expr(expression::ExprType::UnresolvedAttribute(expression::UnresolvedAttribute {
        unparsed_identifier: name.into(),
        ..Default::default()
    }))
}

// `df["name"]`: an attribute bound to the plan of its DataFrame.
fn df_attr(name: &str) -> pb::Expression {
    plan_attr(name, RANGE_PLAN_ID)
}

fn plan_attr(name: &str, plan_id: i64) -> pb::Expression {
    expr(expression::ExprType::UnresolvedAttribute(expression::UnresolvedAttribute {
        unparsed_identifier: name.into(),
        plan_id: Some(plan_id),
        ..Default::default()
    }))
}

fn lambda(arguments: &[&[&str]], body: pb::Expression) -> pb::Expression {
    expr(expression::ExprType::LambdaFunction(Box::new(expression::LambdaFunction {
        function: Some(Box::new(body)),
        arguments: arguments.iter().map(|a| var(a)).collect(),
    })))
}

const RANGE_PLAN_ID: i64 = 7;

fn proto_plan(expression: pb::Expression) -> Result<crate::ir::Plan, tonic::Status> {
    let range = pb::Relation {
        common: Some(pb::RelationCommon { plan_id: Some(RANGE_PLAN_ID), ..Default::default() }),
        rel_type: Some(pb::relation::RelType::Range(pb::Range { start: Some(0), end: 2, step: 1, num_partitions: None })),
    };
    let project = pb::Relation {
        rel_type: Some(pb::relation::RelType::Project(Box::new(pb::Project {
            input: Some(Box::new(range)),
            expressions: vec![expression],
        }))),
        ..Default::default()
    };
    crate::from_proto::plan_with_default(&project, "parquet")
}

fn proto_error(expression: pb::Expression) -> String {
    let plan = match proto_plan(expression) {
        Ok(plan) => plan,
        Err(e) => return e.message().to_owned(),
    };
    compile(plan, &[]).map(|_| ()).expect_err("higher-order functions cannot be evaluated yet").message().to_owned()
}

/// The `ErrorInfo` a malformed plan is rejected with, as Spark Connect 4.3.0 sends it:
/// (condition, message parameters as JSON).
#[track_caller]
fn assert_invalid_plan(expression: pb::Expression, condition: &str, parameters: &str, message: &str) {
    let status = proto_plan(expression).map(|_| ()).expect_err("malformed plan");
    assert_eq!(status.code(), tonic::Code::Internal);
    assert_eq!(
        status.message(),
        format!("[CONNECT_INVALID_PLAN.{condition}] The Spark Connect plan is invalid. {message}")
    );
    let (reason, domain, metadata) = crate::errors::decode_error_info(&status);
    assert_eq!(reason, "org.apache.spark.sql.connect.common.InvalidPlanInput");
    assert_eq!(domain, "org.apache.spark");
    let metadata: Vec<(&str, &str)> = metadata.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(
        metadata,
        [
            (
                "classes",
                r#"["org.apache.spark.sql.connect.common.InvalidPlanInput","java.lang.Exception","java.lang.Throwable","java.lang.Object"]"#
            ),
            ("errorClass", format!("CONNECT_INVALID_PLAN.{condition}").as_str()),
            ("messageParameters", parameters),
            ("sqlState", "56K00"),
        ]
    );
}

#[test]
fn connect_lambda_functions() {
    let array = || func("array", vec![int(1), attr("id")]);
    let transform = |f: pb::Expression| func("transform", vec![array(), f]);
    let check = |e: pb::Expression, expected: &str| {
        let actual = proto_error(e);
        assert!(actual.contains(expected), "expected: {expected}\n   actual: {actual}");
    };

    // PySpark names the parameters `x_0`, `y_1`, ... and refers to them as lambda variables.
    let body = func("+", vec![var_ref(&["x_0"]), attr("id")]);
    check(transform(lambda(&[&["x_0"]], body.clone())), "[U-hof-eval]");
    check(
        func("filter", vec![array(), lambda(&[&["x_0"]], body.clone())]),
        "The second parameter requires the \"BOOLEAN\" type, however \"lambdafunction((namedlambdavariable() + id), namedlambdavariable())\" has the type \"BIGINT\".",
    );
    check(func("upper", vec![lambda(&[&["x_0"]], var_ref(&["x_0"]))]), "expressions.Upper, which");
    // An attribute never names a lambda parameter, and an unmatched variable is a column.
    check(transform(lambda(&[&["x_0"]], attr("x_0"))), "[UNRESOLVED_COLUMN");
    check(transform(lambda(&[&["x_0"]], var_ref(&["id"]))), "[U-hof-eval]");
    check(transform(lambda(&[&["x_0"]], var_ref(&["y_1"]))), "[UNRESOLVED_COLUMN");
    check(transform(lambda(&[&["x"], &["y"], &["z"]], var_ref(&["x"]))), "expects 3 arguments, but got 1.");

    // An expression string in a lambda body is parsed as outside one, names included.
    check(transform(lambda(&[&["x_0"]], text("id + 1"))), "[U-hof-eval]");
    check(transform(lambda(&[&["x_0"]], text("x_0 + 1"))), "[UNRESOLVED_COLUMN");
    // Spark prints an operator of an unresolved Connect lambda as a call: that text is not
    // proven, so an argument error that would print it is refused.
    let invalid = |body: pb::Expression| func("transform", vec![int(1), lambda(&[&["x_0"]], body)]);
    check(
        invalid(var_ref(&["x_0"])),
        "Cannot resolve \"transform(1, lambdafunction(x_0, x_0))\" due to data type mismatch: The first parameter requires the \"ARRAY\" type",
    );
    check(invalid(func("+", vec![var_ref(&["x_0"]), int(1)])), "UNIMPLEMENTED [U-sql-expr]");
    check(invalid(text("id + 1")), "UNIMPLEMENTED [U-sql-expr]");

    // A DataFrame column captured by a lambda keeps its plan, also under a parameter of
    // the same name: the predicate below is the BIGINT column, not the BOOLEAN parameter.
    check(transform(lambda(&[&["x_0"]], func("+", vec![var_ref(&["x_0"]), df_attr("id")]))), "[U-hof-eval]");
    let booleans = func("array", vec![func(">", vec![attr("id"), int(0)])]);
    check(
        func("filter", vec![booleans.clone(), lambda(&[&["id"]], df_attr("id"))]),
        "The second parameter requires the \"BOOLEAN\" type, however \"lambdafunction(id, namedlambdavariable())\" has the type \"BIGINT\".",
    );
    check(func("filter", vec![booleans.clone(), lambda(&[&["id"]], var_ref(&["id"]))]), "[U-hof-eval]");
    // The plan id is what resolves the column: one of no plan in the query resolves nothing.
    // Spark raises that error while it resolves the plan or from `CheckAnalysis`, depending
    // on the plan, so in a lambda body its order is not proven.
    let stray = || plan_attr("id", RANGE_PLAN_ID + 1);
    check(func("filter", vec![booleans, lambda(&[&["id"]], stray())]), "[U-hof-eval]: order of the analysis errors");
    check(func("abs", vec![stray()]), "[CANNOT_RESOLVE_DATAFRAME_COLUMN]");

    // Malformed messages, rejected like Spark Connect's planner does: the argument count,
    // then the body, then the argument names.
    let no_body = |arguments: Vec<expression::UnresolvedNamedLambdaVariable>| {
        transform(expr(expression::ExprType::LambdaFunction(Box::new(expression::LambdaFunction {
            function: None,
            arguments,
        }))))
    };
    let count = "LAMBDA_FUNCTION_ARGUMENT_COUNT_INVALID";
    let name_part = "UNRESOLVED_NAMED_LAMBDA_VARIABLE_REQUIRES_NAME_PART";
    let not_set = "INVALID_ONE_OF_FIELD_NOT_SET";
    let not_set_parameters = r#"{"fullName":"spark.connect.Expression","name":"EXPRTYPE_NOT_SET"}"#;
    let not_set_message = "This oneOf field in spark.connect.Expression is not set: EXPRTYPE_NOT_SET";
    let name_part_message = "UnresolvedNamedLambdaVariable requires at least one name part!";
    assert_invalid_plan(
        transform(lambda(&[], int(1))),
        count,
        r#"{"got":"0"}"#,
        "LambdaFunction requires 1 ~ 3 arguments, but got 0 ones!",
    );
    let four: [&[&str]; 4] = [&["a"], &["b"], &["c"], &["d"]];
    assert_invalid_plan(
        transform(lambda(&four, int(1))),
        count,
        r#"{"got":"4"}"#,
        "LambdaFunction requires 1 ~ 3 arguments, but got 4 ones!",
    );
    assert_invalid_plan(no_body(vec![]), count, r#"{"got":"0"}"#, "LambdaFunction requires 1 ~ 3 arguments, but got 0 ones!");
    assert_invalid_plan(no_body(vec![var(&["x"])]), not_set, not_set_parameters, not_set_message);
    assert_invalid_plan(no_body(vec![var(&[])]), not_set, not_set_parameters, not_set_message);
    // An expression without a type is rejected wherever it is nested in the body.
    let untyped = || func("abs", vec![pb::Expression::default()]);
    assert_invalid_plan(transform(lambda(&[&["x"]], untyped())), not_set, not_set_parameters, not_set_message);
    let nested = lambda(&[&["y"]], func("+", vec![var_ref(&["y"]), untyped()]));
    assert_invalid_plan(
        transform(lambda(&[&["x"]], func("transform", vec![array(), nested]))),
        not_set,
        not_set_parameters,
        not_set_message,
    );
    assert_invalid_plan(transform(lambda(&[&[]], int(1))), name_part, "{}", name_part_message);
    assert_invalid_plan(transform(lambda(&[&["x"], &[]], int(1))), name_part, "{}", name_part_message);
    assert_invalid_plan(transform(lambda(&[&["x"]], var_ref(&[]))), name_part, "{}", name_part_message);
    assert_invalid_plan(var_ref(&[]), name_part, "{}", name_part_message);
    check(transform(lambda(&[&["a", "b"]], int(1))), "[U-proto-option]");
    // So is an untyped partitioning expression.
    let range = pb::Relation {
        rel_type: Some(pb::relation::RelType::Range(pb::Range { start: Some(0), end: 2, step: 1, num_partitions: None })),
        ..Default::default()
    };
    let repartition = pb::Relation {
        rel_type: Some(pb::relation::RelType::RepartitionByExpression(Box::new(pb::RepartitionByExpression {
            input: Some(Box::new(range)),
            partition_exprs: vec![pb::Expression::default()],
            ..Default::default()
        }))),
        ..Default::default()
    };
    let status = crate::from_proto::plan_with_default(&repartition, "parquet").map(|_| ()).expect_err("malformed plan");
    assert!(status.message().starts_with("[CONNECT_INVALID_PLAN.INVALID_ONE_OF_FIELD_NOT_SET]"), "{}", status.message());
    // Spark converts the expressions in order: the first one it rejects is reported.
    let repartition_by = |partition_exprs: Vec<pb::Expression>| {
        let range = pb::Relation {
            rel_type: Some(pb::relation::RelType::Range(pb::Range { start: Some(0), end: 2, step: 1, num_partitions: None })),
            ..Default::default()
        };
        let relation = pb::Relation {
            rel_type: Some(pb::relation::RelType::RepartitionByExpression(Box::new(pb::RepartitionByExpression {
                input: Some(Box::new(range)),
                partition_exprs,
                ..Default::default()
            }))),
            ..Default::default()
        };
        let status = crate::from_proto::plan_with_default(&relation, "parquet").map(|_| ()).expect_err("rejected plan");
        crate::read::numbered(status).message().to_owned()
    };
    let not_set_error = "[CONNECT_INVALID_PLAN.INVALID_ONE_OF_FIELD_NOT_SET]";
    assert!(repartition_by(vec![pb::Expression::default(), int(1)]).starts_with(not_set_error));
    assert!(repartition_by(vec![attr("id"), pb::Expression::default(), int(1)]).starts_with(not_set_error));
    assert!(repartition_by(vec![int(1), pb::Expression::default()]).starts_with("UNIMPLEMENTED [U-repartition-expr]"));
    assert!(repartition_by(vec![attr("id"), int(1)]).starts_with("UNIMPLEMENTED [U-repartition-expr]"));
    // A lambda is not a relation-level expression.
    check(lambda(&[&["x"]], var_ref(&["x"])), "UNIMPLEMENTED [U-sql-expr]");
}

#[test]
fn connect_field_extraction() {
    let check = |e: pb::Expression, expected: &str| {
        let actual = proto_error(e);
        assert!(actual.contains(expected), "expected: {expected}\n   actual: {actual}");
    };
    let in_lambda = |array: pb::Expression| {
        func("transform", vec![array, lambda(&[&["x_0"]], get_field(var_ref(&["x_0"]), "f"))])
    };
    let ints = || func("array", vec![int(1), attr("id")]);
    let pair = |names: [&str; 2]| func("named_struct", vec![string(names[0]), int(1), string(names[1]), int(2)]);
    // `getField` arrives as an `UnresolvedExtractValue`, bound like `[]`. On an array that
    // holds no struct Spark reports an index of the wrong type, naming the array: that
    // text is not proven, inside a lambda or outside one.
    let refused = "UNIMPLEMENTED [U-field-extract]: field of an array that holds no struct";
    check(in_lambda(func("array", vec![ints()])), refused);
    check(get_field(ints(), "f"), refused);
    check(get_field(func("array", vec![ints()]), "f"), refused);
    // Every other base fails as it does in SQL.
    check(
        in_lambda(ints()),
        "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"namedlambdavariable()\". Need a complex type [STRUCT, ARRAY, MAP] but got \"BIGINT\".",
    );
    check(get_field(attr("id"), "f"), "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from \"id\".");
    check(in_lambda(func("array", vec![pair(["f", "f"])])), "[AMBIGUOUS_REFERENCE_TO_FIELDS]");
    check(get_field(pair(["f", "f"]), "f"), "[AMBIGUOUS_REFERENCE_TO_FIELDS]");
    check(in_lambda(func("array", vec![pair(["a", "b"])])), "[FIELD_NOT_FOUND] No such struct field `f` in `a`, `b`.");
    check(in_lambda(func("array", vec![pair(["f", "g"])])), "[U-hof-eval]");
}

// ---------------------------------------------------------------------------
// Live side-by-side stock Apache Spark 4.3.0 parity
// ---------------------------------------------------------------------------

const PARITY_SCRIPT: &str = r#"
import re
import sys
sys.path.insert(0, sys.argv[2])
import runner
from pyspark.sql import SparkSession as LocalSpark, functions as LF
from pyspark.sql.connect import functions as CF
from pyspark.sql.connect.session import SparkSession as ConnectSpark

local = LocalSpark.builder.master("local[1]").config("spark.ui.enabled", "false").getOrCreate()
remote = ConnectSpark.builder.remote(sys.argv[1]).create()


ACTIONS = {
    "schema": lambda df: df.schema,
    "columns": lambda df: df.columns,
    "collect": lambda df: df.collect(),
}


def outcome(build, action, is_local):
    # Spark accepts a valid call; Goose must refuse exactly those at the evaluation boundary.
    try:
        ACTIONS[action](build())
        return ("accepted",) if is_local else ("evaluated",)
    except Exception as exc:
        if is_local:
            cls = exc._origin.getClass().getName()
        elif "[U-hof-eval]" in str(exc):
            return ("accepted",)
        else:
            cls = runner.wire_info(exc.__context__).reason
        # PySpark numbers its lambda variables (`x_0`, `y_1`, ...) per process.
        params = {k: re.sub(r"\b([xyz])_\d+\b", r"\1", v) for k, v in exc.getMessageParameters().items()}
        return ("error", cls, exc.getCondition(), exc.getSqlState(), params)


def check(label, on_local, on_remote):
    expected = outcome(on_local, "schema", True)
    # Each action runs on a DataFrame of its own: none may succeed where another refuses.
    for action in ACTIONS:
        actual = outcome(on_remote, action, False)
        assert expected == actual, f"Mismatch on {label} ({action}):\n  local ={expected}\n  remote={actual}"
    assert expected[0] == "accepted" or expected[2], f"Unclassified Spark error on {label}: {expected}"
    return expected[0]


API = {
    "transform": lambda F, df: df.select(F.transform(F.array("id"), lambda x: x + F.col("id"))),
    "transform with index": lambda F, df: df.select(F.transform(F.array("id"), lambda x, i: x + i)),
    "nested": lambda F, df: df.select(
        F.transform(F.array("id"), lambda x: F.aggregate(F.array(x), F.lit(0).cast("long"), lambda a, y: a + y + x))),
    "finish": lambda F, df: df.select(F.aggregate(F.array("id"), F.lit(0), lambda a, x: a, lambda a: a * 2)),
    "field": lambda F, df: df.select(F.transform(F.array(F.struct(F.col("id").alias("f"))), lambda x: x.f)),
    "map": lambda F, df: df.select(F.map_zip_with(
        F.create_map("id", "id"), F.create_map(F.lit(1), F.lit("a")), lambda k, a, b: F.concat(b, a))),
    "non-boolean filter": lambda F, df: df.select(F.filter(F.array("id"), lambda x: x + 1)),
    "merge type": lambda F, df: df.select(F.aggregate(F.array("id"), F.lit(0), lambda a, x: a + x)),
    "comparator type": lambda F, df: df.select(F.array_sort(F.array("id"), lambda a, b: a < b)),
    "map key type": lambda F, df: df.select(F.transform_keys(F.create_map("id", "id"), lambda k, v: F.create_map(k, v))),
    "key types": lambda F, df: df.select(F.map_zip_with(
        F.create_map("id", "id"), F.create_map(F.lit(True), F.lit(1)), lambda k, a, b: a)),
    "collection type": lambda F, df: df.select(F.transform(F.col("id"), lambda x: x)),
    "unresolved": lambda F, df: df.select(F.transform(F.array("id"), lambda x: F.col("nosuch"))),
    "ambiguous field": lambda F, df: df.select(F.transform(
        F.array(F.struct(F.col("id").alias("f"), F.col("id").alias("f"))), lambda x: x.getField("f"))),
    "ambiguous field outside a lambda": lambda F, df: df.select(
        F.struct(F.col("id").alias("f"), F.col("id").alias("f")).getField("f")),
    "missing field": lambda F, df: df.select(
        F.transform(F.array(F.struct(F.col("id").alias("f"))), lambda x: x.getField("g"))),
    "field of a scalar": lambda F, df: df.select(F.transform(F.array("id"), lambda x: x.getField("f"))),
    "field of a scalar outside a lambda": lambda F, df: df.select(F.col("id").getField("f")),
}

counts = {"accepted": 0, "error": 0}
try:
    for query in sys.argv[3].splitlines():
        if not query.strip():
            continue
        if query.startswith("@conf "):
            key, value = query[6:].split("=", 1)
            local.conf.set(key, value)
            remote.conf.set(key, value)
            continue
        counts[check(query, lambda: local.sql(query), lambda: remote.sql(query))] += 1
    for label, build in API.items():
        counts[check(label, lambda: build(LF, local.range(2)), lambda: build(CF, remote.range(2)))] += 1
    assert counts["accepted"] > 55 and counts["error"] > 120, counts
    print(f"LIVE_PYSPARK_PARITY_OK: {counts}")
finally:
    local.stop()
    remote.stop()
"#;

// One query per line; `@conf key=value` applies to both sessions from that line on.
const PARITY_QUERIES: &str = r#"
SELECT upper(x -> x)
SELECT ceil(x -> x)
SELECT sum(x -> x)
SELECT count(x -> x) FROM range(2)
SELECT transform(x -> x, array(1))
SELECT transform(x -> x, 1)
SELECT transform(x -> x)
SELECT aggregate(array(1), x -> x, (a, b) -> a)
SELECT transform(array(1), x -> x, 3)
SELECT transform(array(1))
SELECT aggregate(array(1), 0)
SELECT reduce(array(1), 0, (a, x) -> a + x, a -> a, 1)
SELECT array_sort(array(1), (a, b) -> 1, 2)
SELECT transform(1, x -> x + 1)
SELECT transform(1, x -> nosuch)
SELECT filter(map(1, 2), x -> true)
SELECT map_filter(array(1), (k, v) -> true)
SELECT transform_keys(1, (k, v) -> k)
SELECT transform_values(array(1), (k, v) -> k)
SELECT zip_with(array(1), 2, (x, y) -> x)
SELECT zip_with(1, array(2), (x, y) -> x)
SELECT map_zip_with(map(1, 2), array(1), (k, a, b) -> k)
SELECT aggregate(1, 0, (a, x) -> a)
SELECT aggregate(1, 0, (a, x) -> a, a -> a)
SELECT array_sort(1, (a, b) -> 1)
SELECT transform(null, x -> x)
SELECT exists(null, 1)
SELECT transform(null, 1)
SELECT transform(array(1), (x, y, z) -> x)
SELECT filter(array(1), (x, y, z) -> true)
SELECT exists(array(1), (x, y) -> true)
SELECT forall(array(1), (x, y) -> true)
SELECT aggregate(array(1), 0, x -> x)
SELECT aggregate(array(1), 0, (a, x) -> a, (a, b) -> a)
SELECT aggregate(array(1), 0, (a, x) -> nosuch, (a, b) -> a)
SELECT transform_values(map(1, 2), v -> v)
SELECT transform_keys(map(1, 2), (k, v, z) -> v)
SELECT map_filter(map(1, 2), k -> true)
SELECT zip_with(array(1), array(2), x -> x)
SELECT map_zip_with(map(1, 2), map(1, 2), (k, v) -> k)
SELECT array_sort(array(1), x -> 1)
SELECT transform(array(1), (x, X) -> x)
SELECT zip_with(array(1), array(2), (a, a) -> a)
SELECT map_zip_with(map(1, 2), map(1, 2), (k, v, K) -> k)
SELECT filter(array(1), x -> x + 1)
SELECT exists(array(1), x -> 'a')
SELECT forall(array(1), x -> x)
SELECT map_filter(map(1, 2), (k, v) -> k)
SELECT exists(array(1, 2, 3), 1)
SELECT filter(array(1, 2, 3), struct('valid', true))
SELECT aggregate(array(1), 0, (a, x) -> a + 1L)
SELECT aggregate(array(1), 0, (a, x) -> 'a')
SELECT aggregate(array(1, 2, 3), map(), map('result', 999))
SELECT reduce(array(1, 2, 3), array(), array('result'))
SELECT array_sort(array(1), (a, b) -> true)
SELECT array_sort(array(1), (a, b) -> 1L)
SELECT array_sort(array(1), (a, b) -> null)
SELECT array_sort(array(3, 1, 2), map('compare', 0))
SELECT array_sort(array(map(1, 2)))
SELECT transform_keys(map(1, 2), (k, v) -> map(k, v))
SELECT transform_keys(map('a', 1, 'b', 2), map('new', 'key'))
SELECT map_zip_with(map(1, 2), map(true, 2), (k, a, b) -> k)
SELECT map_zip_with(map(1, 2), map('a', 2), (k, a, b) -> k)
SELECT transform(array(1), x -> (SELECT 1))
SELECT transform(array(1), x -> x + (SELECT nosuch))
SELECT transform(array(1), x -> nosuch)
SELECT transform(array(1), x -> x.f)
SELECT transform(array(1), x -> transform(array(2), x -> x.f))
SELECT transform(array(named_struct('f', 1)), x -> transform(array(2), x -> x.f))
SELECT transform(array(1), x -> x) FROM range(1) WHERE x > 0
SELECT transform(array(1), x -> CASE WHEN x > 0 THEN 'a' ELSE nosuch END)
SELECT schema_of_json(transform(array('1'), x -> x)[0])
SELECT transform(array(1), x -> x), nosuch
SELECT transform(array(1, 2), x -> x + 1)
SELECT transform(array(1, 2), (x, i) -> x + i)
SELECT filter(array(1, 2), x -> x > 1)
SELECT filter(array(1, 2), (x, i) -> i > 0)
SELECT filter(array(1), x -> null)
SELECT exists(array(1), x -> x > 0)
SELECT exists(array(1), x -> x > 0) AND EXISTS (SELECT 1)
SELECT NOT exists(array(1), x -> x > 0)
SELECT `exists`(array(1), x -> x > 0)
SELECT exists(array(1), true)
SELECT forall(array(1), x -> x > 0)
SELECT aggregate(array(1, 2), 0, (acc, x) -> acc + x)
SELECT reduce(array(1, 2), 0, (acc, x) -> acc + x, acc -> acc * 10)
SELECT aggregate(array(1), 0, (a, x) -> null)
SELECT aggregate(array(1, 2, 3), 0, 100)
SELECT aggregate(array(1, 2, 3), struct('init', 0), struct('final', 999))
SELECT zip_with(array(1), array('a'), (x, y) -> concat(y, x))
SELECT transform_keys(map(1, 2), (k, v) -> k + v)
SELECT transform_values(map(1, 2), (k, v) -> k + v)
SELECT map_filter(map(1, 2), (k, v) -> k > v)
SELECT map_zip_with(map(1, 2), map(1L, 3), (k, a, b) -> a + b)
SELECT map_zip_with(map(1, 2), map(1.5D, 2), (k, a, b) -> k)
SELECT array_sort(array(2, 1), (a, b) -> a - b)
SELECT array_sort(array(2, 1))
SELECT array_sort(array(3, 1, 2), 1)
SELECT transform(array(1), all -> all * all)
SELECT transform(array(1), (all, i) -> all + i), count(ALL id) FROM range(2)
SELECT transform(array(1), x -> transform(array(2), y -> x + y))
SELECT transform(array(1), x -> transform(array(2), x -> x))
SELECT transform(array(named_struct('f', 1)), x -> x.f)
SELECT transform(array(1), x -> x + id) FROM range(2)
SELECT transform(array(1), x -> x + t.id) FROM range(2) t
SELECT transform(array(1), X -> x)
SELECT transform(array(1), arr -> arr + 1) FROM (SELECT array('a') AS arr)
SELECT transform(arr, x -> x + 1) FROM (SELECT array(1) AS arr)
SELECT transform(array(1), 2)
SELECT transform(array(1), id) FROM range(2)
SELECT id, transform(array(id), x -> x + id) FROM range(3) GROUP BY id
SELECT transform(array(sum(id)), x -> x) FROM range(2)
SELECT sum(aggregate(array(id), 0L, (a, x) -> a + x)) FROM range(2)
SELECT count(*) FROM range(2) HAVING exists(array(1), x -> x > 0)
SELECT id FROM range(2) WHERE exists(array(id), x -> x > 0) ORDER BY transform(array(id), x -> x)[0]
SELECT transform(array(1), x -> date_add(DAY, x, DATE'2020-01-01'))
SELECT transform(array(1), x -> struct(x, x))
SELECT transform(array(1), x -> CAST(x AS STRING))
SELECT transform(array(id), x -> x) FROM range(2) GROUP BY transform(array(id), x -> x)
SELECT transform(array(id), y -> y) FROM range(2) GROUP BY transform(array(id), x -> x)
SELECT exists(array(id), x -> x > 0) FROM range(2) GROUP BY exists(array(id), y -> y > 0)
SELECT transform(array(1), x -> x + id) FROM range(2) GROUP BY transform(array(1), X -> x + ID)
SELECT transform(array(id), x -> transform(array(x), y -> y + x)) FROM range(2) GROUP BY transform(array(id), a -> transform(array(a), b -> b + a))
SELECT count(transform(array(1), x -> rand())) FROM range(2)
SELECT count(transform(array(rand()), x -> x)) FROM range(2)
SELECT count(transform(array(1), x -> x)) FROM range(2)
SELECT first(transform(array(id), x -> x)) FROM range(2)
SELECT exists((array(1)), x -> x > 0)
SELECT NOT exists((array(1)), x -> x > 0)
SELECT exists()
SELECT exists((1))
SELECT exists((SELECT array(1)), x -> x > 0)
SELECT transform(array(1), all -> abs(ALL 1))
SELECT transform(array(1), all -> all + abs(ALL all) + abs(all) + abs(all * 2))
SELECT filter(array(5), all -> abs(all - 1))
SELECT transform(array(1), all -> (SELECT 1 UNION ALL SELECT 2))
SELECT transform(array(1), (x, all) -> (SELECT ALL 1))
SELECT transform(array(1), (x, x) -> sum(x))
SELECT transform(array(1), (x, y, z) -> sum(x))
SELECT filter(array(1), x -> x), transform(array(1), (a, a) -> a)
SELECT filter(array(1), x -> x), transform(array(1), (a, b, c) -> a)
SELECT filter(array(1), x -> x), upper(x -> x)
SELECT filter(array(1), x -> x), transform(array(1), x -> (SELECT 1))
SELECT filter(array(1), x -> x), transform(array(1), x -> x, 3)
SELECT filter(array(1), x -> x), transform(1, x -> x)
SELECT filter(array(1), x -> x), nosuch
SELECT filter(array(1), x -> x), transform(array(1), x -> nosuch)
SELECT filter(array(1), x -> x), filter(array(1), x -> 'a')
SELECT filter(array(1), x -> x), array_sort(array(1), (a, b) -> true)
SELECT array_sort(array(1), (a, b) -> true), filter(array(1), x -> x)
SELECT transform(array(1), x -> filter(array(1), y -> y)), transform(array(1), (a, a) -> a)
SELECT transform(array(1), x -> (SELECT 1), 3)
SELECT count(*), sum(x -> x) FROM range(2)
SELECT id, sum(x -> x) FROM range(2) GROUP BY id
SELECT array_sort(NULL)
SELECT aggregate(NULL, 0, 1)
SELECT aggregate(NULL, 0, (a, x) -> a)
SELECT aggregate(NULL, 0, 1, 2)
SELECT filter(array(1), x -> map_zip_with(map(named_struct('a', 1), 1), map(named_struct('a', CAST(NULL AS INT)), 2), (k, l, r) -> k))
SELECT filter(array(1), x -> map_zip_with(map(named_struct('a', CAST(NULL AS INT)), 2), map(named_struct('a', 1), 1), (k, l, r) -> k))
SELECT transform(array(1), `K` -> k)
SELECT transform(1, X -> X + T.Id = 2 AND NOT X < 3) FROM range(1) T
SELECT transform(1, x -> x + 1 = 2 AND NOT x < 3 OR x % 2 >= 1)
SELECT transform(1, x -> CAST(x AS DECIMAL(10, 2)))
SELECT transform(1, x -> 'a')
SELECT transform(1, x -> y -> x)
SELECT transform(1, (x, x) -> x)
SELECT filter(array(map('f', 1)), x -> x.f)
SELECT transform(array(map('f', 1)), x -> x.f)
SELECT transform(1, x -> x), transform(array(1), (a, a) -> a)
SELECT transform(1, x -> x), transform(array(1), (a, b, c) -> a)
SELECT transform(1, x -> x), upper(x -> x)
SELECT filter(array(1), x -> x), id FROM range(1) a, range(1) b
SELECT transform(transform(1, x -> x), y -> y)
SELECT abs(transform(1, x -> x)), nosuch
SELECT filter(array(transform(1, x -> x)), y -> y)
SELECT transform(1, x -> x AND x OR x)
SELECT transform(y -> y, array(1)), transform(array(1), (a, a) -> a)
SELECT transform(1, x -> x), transform(y -> y, array(1))
SELECT transform(y -> y, array(1)), nosuch
SELECT transform(array(named_struct('f', 1)), x -> x.g)
SELECT filter(array(1), x -> x), transform(array(named_struct('f', 1)), x -> x.g)
SELECT s.g FROM VALUES (named_struct('f', 1)) AS t(s)
SELECT transform(array(map('a', id, 'A', id)), x -> x.a) FROM range(2) GROUP BY transform(array(map('a', id, 'A', id)), x -> x.a)
SELECT transform(array(named_struct('f', 1, 'f', 2)), x -> x.f)
SELECT named_struct('f', 1, 'f', 2).f
SELECT s.f FROM VALUES (named_struct('f', 1, 'f', 2)) AS t(s)
SELECT array(named_struct('f', 1, 'f', 2)).f
SELECT filter(array(1), x -> x), transform(array(named_struct('f', 1, 'f', 2)), x -> x.f)
SELECT id.f FROM range(1)
SELECT id['f'] FROM range(1)
SELECT s.a.b FROM VALUES (named_struct('a', 1)) AS t(s)
SELECT transform(array(1), x -> x['f'])
SELECT transform(array(named_struct('a', 1)), x -> x.a.b)
SELECT transform(1, x -> x), id, count(*) FROM range(1)
SELECT filter(array(1), x -> x), sum(id), id FROM range(1)
SELECT nosuch FROM range(1) ORDER BY transform(array(1), x -> x)
SELECT nosuch FROM range(1) ORDER BY transform(1, x -> x)
SELECT nosuch, count(*) FROM range(1) HAVING exists(array(1), y -> y > 0)
SELECT nosuch, count(*) FROM range(1) ORDER BY transform(array(1), y -> y)
SELECT id FROM range(1) GROUP BY id HAVING nosuch > 0 ORDER BY transform(1, y -> y)
SELECT 1 FROM (SELECT nosuch) a JOIN range(1) b ON exists(1, x -> x)
SELECT nosuch, (SELECT transform(1, x -> x))
SELECT transform(array(id), x -> x), nosuch FROM range(2) GROUP BY transform(array(id), x -> x)
SELECT transform(array(id), x -> x), nosuch FROM range(2) GROUP BY ALL
SELECT (SELECT upper(x -> x))
SELECT (SELECT transform(array(1), (a, a) -> a))
SELECT nosuch FROM range(1) WHERE exists(array(1), (p, p) -> p)
SELECT nosuch FROM range(1) a JOIN range(1) b ON exists(array(1), (p, p) -> p)
SELECT count(*) FROM range(1) HAVING nosuch > 0 ORDER BY transform(1, y -> y)
SELECT transform(array(1), x -> x) FROM (SELECT 1 AS p) a JOIN (SELECT 2 AS q) b ON nosuch > 0
SELECT transform(array(1), x -> x), nosuc FROM VALUES (1, 2) t(zzz, nosuch)
SELECT transform(array(1), x -> x), t.nosuch FROM range(1) t
SELECT transform(array(1), x -> x), nosuch FROM (SELECT 1 AS a, 2 AS b, 3 AS c, 4 AS d, 5 AS e, 6 AS f) t
SELECT transform(array(), x -> x) FROM range(1) WHERE nosuch > 0
SELECT transform(array(nosuch), x -> x.f)
SELECT transform(nosuch, x -> x.f)
SELECT transform(nosuch, x -> x)
SELECT filter(array(1), x -> x) GROUP BY 1
SELECT (SELECT upper(x -> x)) GROUP BY ALL
SELECT transform(array(named_struct('a', 1)), x -> x[0])
SELECT named_struct('a', 1)[0]
SELECT s[0] FROM VALUES (named_struct('a', 1)) AS t(s)
SELECT CAST(id AS INT)['f'] FROM range(1)
SELECT (id + 1)['f'] FROM range(1)
SELECT abs(id)['f'] FROM range(1)
SELECT 'a'[0]
SELECT transform(array(1), x -> (x + 1)['f'])
@conf spark.sql.ansi.enabled=false
SELECT map_zip_with(map(1, 2), map('a', 2), (k, a, b) -> k)
SELECT map_zip_with(map(1, 2), map(true, 2), (k, a, b) -> k)
SELECT filter(array(1), x -> null)
SELECT filter(array(1), x -> 1)
SELECT aggregate(array(1), 0, (a, x) -> a + 1L)
SELECT transform(array(1), all -> all * all)
"#;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hof_analysis_live_pyspark_4_3_0_parity_e2e() {
    use crate::pb::spark_connect_service_server::SparkConnectServiceServer;

    let python = std::env::var("GOOSE_PYSPARK_PYTHON")
        .unwrap_or_else(|_| "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into());
    if !Path::new(&python).exists() {
        if std::env::var("GOOSE_REQUIRE_PYSPARK").as_deref() == Ok("1") {
            panic!("GOOSE_REQUIRE_PYSPARK=1 but PySpark python not found at {python}");
        }
        return;
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let server = Arc::new(tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(SparkConnectServiceServer::new(crate::tests::test_server()))
            .serve_with_incoming_shutdown(incoming, async {
                // A dropped sender also means shutdown.
                let _ = rx.await;
            })
            .await
            .expect("serve");
    }));

    let output = std::process::Command::new(&python)
        .env("TZ", "UTC")
        .env_remove("SPARK_CONNECT_MODE_ENABLED")
        .env_remove("SPARK_REMOTE")
        .arg("-c")
        .arg(PARITY_SCRIPT)
        .arg(format!("sc://127.0.0.1:{}", addr.port()))
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/golden"))
        .arg(PARITY_QUERIES)
        .output()
        .expect("spawn python parity test");
    tx.send(()).expect("server is running");
    drop(server);

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("LIVE_PYSPARK_PARITY_OK"),
        "live PySpark 4.3.0 parity failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
