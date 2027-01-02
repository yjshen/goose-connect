//! Spark 4.3.0 collations: names, the collated string type on the wire, `collate` /
//! `collation` / casts, `CollationTypeCoercion`, evaluation under UTF8_BINARY and
//! UTF8_BINARY_RTRIM (`spark.collation_key@1`), and the `U-collation` boundary around
//! everything else.
//!
//! Expected values were produced by stock Apache Spark 4.3.0 (PySpark); the last test replays
//! them side by side when PySpark is available.

use std::path::Path;

use arrow_array::cast::AsArray;
use arrow_schema::DataType as ArrowType;
use goose_function::FunctionId;
use goose_ir::{ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use tonic::{Code, Status};

use crate::ir::{Collation, DataType as T};
use crate::pb::{self, data_type as dt, expression as pe};
use crate::spark_kernels::{CollationKeyPayload, KERNEL_VERSION, KeyCollation, SPARK_NAMESPACE, rtrim_space, spark_udf_registry};

/// Runs `sql` over Connect: the column names, and the rows with cells rendered as text.
fn connect(sql: &str) -> Result<(Vec<String>, Vec<Vec<String>>), Status> {
    let batches = crate::read::tests::run(sql, &[])?;
    let names = batches[0].schema().fields().iter().map(|f| f.name().clone()).collect();
    Ok((names, cells(sql, &batches)))
}

/// The rows of `batches`, with cells rendered as text.
fn cells(sql: &str, batches: &[arrow_array::RecordBatch]) -> Vec<Vec<String>> {
    let mut rows = vec![];
    for b in batches {
        for r in 0..b.num_rows() {
            rows.push(
                b.columns()
                    .iter()
                    .map(|col| match col.data_type() {
                        _ if col.is_null(r) => "NULL".to_string(),
                        ArrowType::Utf8 => col.as_string::<i32>().value(r).to_string(),
                        ArrowType::Boolean => col.as_boolean().value(r).to_string(),
                        ArrowType::Int64 => col.as_primitive::<arrow_array::types::Int64Type>().value(r).to_string(),
                        // Only the label of a nested result is asserted.
                        ArrowType::List(_) => "<list>".to_string(),
                        other => panic!("{sql}: unexpected arrow type {other:?}"),
                    })
                    .collect(),
            );
        }
    }
    rows
}

/// The cells of the single row of `SELECT <exprs>`.
#[track_caller]
fn row(exprs: &str) -> Vec<String> {
    connect(&format!("SELECT {exprs}")).unwrap_or_else(|e| panic!("{exprs}: {e}")).1.remove(0)
}

/// The single column of `sql`.
#[track_caller]
fn column(sql: &str) -> Vec<String> {
    connect(sql).unwrap_or_else(|e| panic!("{sql}: {e}")).1.into_iter().map(|mut r| r.remove(0)).collect()
}

#[track_caller]
fn label(expr: &str) -> String {
    connect(&format!("SELECT {expr}")).unwrap_or_else(|e| panic!("{expr}: {e}")).0.remove(0)
}

#[track_caller]
fn error(sql: &str) -> Status {
    match connect(sql) {
        Ok(v) => panic!("{sql}: expected an error, got {v:?}"),
        // Frontend errors get their wire details at the RPC boundary.
        Err(status) if status.details().is_empty() => crate::read::numbered(status),
        Err(status) => status,
    }
}

#[track_caller]
fn refused(sql: &str) {
    let e = error(sql);
    assert_eq!(e.code(), Code::Unimplemented, "{sql}: {e}");
    assert!(e.message().starts_with("UNIMPLEMENTED [U-collation]"), "{sql}: {e}");
}

#[track_caller]
fn condition(sql: &str, expected: &str) {
    let e = error(sql);
    assert!(e.message().starts_with(&format!("[{expected}]")), "{sql}: {e}");
}

// ---------------------------------------------------------------------------
// 1. Names
// ---------------------------------------------------------------------------

#[test]
fn collation_names_resolve_like_collation_factory() {
    let parts = |s: &str| s.split('.').map(String::from).collect::<Vec<_>>();
    let name = |s: &str| Collation::resolve(&parts(s)).map(Collation::name).map_err(|e| e.message().to_string());
    for (written, canonical) in [
        ("utf8_binary", "UTF8_BINARY"),
        ("uTf8_BiNaRy_RtRiM", "UTF8_BINARY_RTRIM"),
        ("UTF8_LCASE", "UTF8_LCASE"),
        ("utf8_lcase_rtrim", "UTF8_LCASE_RTRIM"),
        ("unicode", "UNICODE"),
        ("UNICODE_ci", "UNICODE_CI"),
        ("unicode_ai", "UNICODE_AI"),
        ("unicode_ai_ci", "UNICODE_CI_AI"),
        ("unicode_rtrim_ci", "UNICODE_CI_RTRIM"),
        ("unicode_cs_as", "UNICODE"),
        ("unicode_ci_ai_rtrim", "UNICODE_CI_AI_RTRIM"),
        // Java's `split` drops trailing empty specifiers.
        ("UNICODE__", "UNICODE"),
        ("UNICODE_CI_", "UNICODE_CI"),
        ("system.builtin.utf8_lcase", "UTF8_LCASE"),
        ("sYstEm.bUiltIn.UNICODE_CI", "UNICODE_CI"),
    ] {
        assert_eq!(name(written).as_deref(), Ok(canonical), "{written}");
    }
    // `COLLATION_INVALID_NAME` names the last part and the closest UTF8 collations.
    for (written, invalid, proposals) in [
        ("UTF8_BS", "UTF8_BS", "UTF8_LCASE"),
        ("UTF8_BIN", "UTF8_BIN", "UTF8_BINARY"),
        ("UTF8_LCAS", "UTF8_LCAS", "UTF8_LCASE"),
        ("UTF8_", "UTF8_", "UTF8_LCASE"),
        ("UTF8_BINARY_LCASE", "UTF8_BINARY_LCASE", "UTF8_BINARY"),
        ("UTF8_BINARY_RTRIM_RTRIM", "UTF8_BINARY_RTRIM_RTRIM", "UTF8_BINARY_RTRIM"),
        ("UTF8_X_RTRIM", "UTF8_X_RTRIM", "UTF8_LCASE_RTRIM"),
        ("system.builtin2.UTF8_BINARY", "UTF8_BINARY", "UTF8_BINARY"),
        ("system.UTF8_BINARY", "UTF8_BINARY", "UTF8_BINARY"),
        ("builtin.UTF8_LCASE", "UTF8_LCASE", "UTF8_LCASE"),
    ] {
        let message = name(written).unwrap_err();
        assert!(message.starts_with("[COLLATION_INVALID_NAME]"), "{written}: {message}");
        assert!(message.contains(&format!("The value {invalid} does not")), "{written}: {message}");
        assert!(message.ends_with(&format!("[{proposals}].")), "{written}: {message}");
    }
    // Suggestions from the ICU locale list, and every ICU locale but UNICODE, are refused.
    for written in ["utf8_bs", "unicode_", "unicode_ci_ci", "en", "en_US", "sr_Latn_AI", "a.b.c.d", "", "UTF8_\u{e9}"] {
        let message = name(written).unwrap_err();
        assert!(message.starts_with("UNIMPLEMENTED [U-collation]"), "{written}: {message}");
    }
}

#[test]
fn collated_types_keep_their_collation_on_every_surface() {
    let lcase = T::CollatedString(Collation::Utf8Lcase);
    let nested = T::Array(Box::new(T::CollatedString(Collation::Unicode { ci: true, ai: false, rtrim: true })), true);
    assert_eq!(crate::types::spark_simple_type(&lcase), "string collate UTF8_LCASE");
    assert_eq!(crate::types::spark_sql_type(&lcase), "STRING COLLATE UTF8_LCASE");
    assert_eq!(crate::types::spark_simple_type(&nested), "array<string collate UNICODE_CI_RTRIM>");
    assert_eq!(crate::ir::parse_ddl("string collate utf8_lcase").unwrap(), lcase);
    assert_eq!(crate::ir::parse_ddl("array<string collate system.builtin.unicode_rtrim_ci>").unwrap(), nested);
    // Spark Connect names the collation of an explicit string, UTF8_BINARY included, and
    // leaves the default STRING unnamed.
    for (ty, wire) in [
        (T::String, ""),
        (T::CollatedString(Collation::Utf8Binary), "UTF8_BINARY"),
        (lcase.clone(), "UTF8_LCASE"),
    ] {
        let proto = crate::spark_type_from_ir(&ty);
        let Some(crate::pb::data_type::Kind::String(s)) = &proto.kind else { panic!("{proto:?}") };
        assert_eq!(s.collation, wire);
    }
    let proto = |collation: &str| crate::pb::DataType {
        kind: Some(crate::pb::data_type::Kind::String(crate::pb::data_type::String {
            collation: collation.into(),
            type_variation_reference: 0,
        })),
    };
    // Spark `DataTypeProtoConverter`: only an empty name is the default STRING. PySpark names
    // UTF8_BINARY for every `StringType()`, and Spark answers with the explicit type.
    assert_eq!(crate::from_proto::data_type(&proto("")).unwrap(), T::String);
    assert_eq!(crate::from_proto::data_type(&proto("UTF8_BINARY")).unwrap(), T::CollatedString(Collation::Utf8Binary));
    assert_eq!(crate::from_proto::data_type(&proto("utf8_binary")).unwrap(), T::CollatedString(Collation::Utf8Binary));
    for ty in [
        T::Array(Box::new(T::CollatedString(Collation::Utf8Binary)), true),
        T::Map(Box::new(T::CollatedString(Collation::Utf8Binary)), Box::new(T::String), true),
        T::Struct(vec![
            crate::ir::Field { name: "x".into(), ty: T::CollatedString(Collation::Utf8Binary), nullable: true },
            crate::ir::Field { name: "y".into(), ty: T::String, nullable: true },
        ]),
    ] {
        assert_eq!(crate::from_proto::data_type(&crate::spark_type_from_ir(&ty)).unwrap(), ty);
    }
    assert_eq!(crate::from_proto::data_type(&proto("utf8_lcase")).unwrap(), lcase);
    assert_eq!(crate::from_proto::data_type(&proto("UTF8_BINARY_RTRIM")).unwrap(), T::CollatedString(Collation::Utf8BinaryRtrim));
    assert_eq!(crate::from_proto::data_type(&proto("unicode_ci")).unwrap(), T::CollatedString(Collation::Unicode { ci: true, ai: false, rtrim: false }));
    assert!(crate::from_proto::data_type(&proto("de_CI")).unwrap_err().message().contains("[U-collation]"));
    assert!(crate::from_proto::data_type(&proto("UTF8_BS")).unwrap_err().message().contains("COLLATION_INVALID_NAME"));
}

// ---------------------------------------------------------------------------
// 2. The collation key kernel
// ---------------------------------------------------------------------------

#[test]
fn rtrim_key_drops_trailing_spaces_only() {
    for (s, key) in [("a  ", "a"), ("  a", "  a"), ("a\t", "a\t"), ("a \n", "a \n"), ("a\u{a0}", "a\u{a0}"), ("a\u{3000} ", "a\u{3000}"), ("   ", ""), ("", ""), ("a b ", "a b")] {
        assert_eq!(rtrim_space(s), key, "{s:?}");
    }
}

#[test]
fn collation_key_kernel_restores_only_its_exact_contract() {
    let reg = spark_udf_registry();
    let payload = CollationKeyPayload { collation: KeyCollation::Utf8BinaryRtrim }.encode().unwrap();
    assert_eq!(payload, br#"{"collation":"UTF8_BINARY_RTRIM"}"#);
    let base = ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, "collation_key", KERNEL_VERSION),
        payload,
        argument_types: vec![GooseType::Utf8],
        return_type: GooseType::Utf8,
        volatility: Volatility::Immutable,
        fallibility: Fallibility::Infallible,
        nullable: false,
        null_handling: NullHandling::Strict,
    };
    assert!(reg.restore(&base, "test").is_ok());
    let rejects = |label: &str, m: ExternalScalarRef| {
        assert!(reg.restore(&m, "test").is_err(), "{label} must be rejected");
    };
    rejects("argument type", ExternalScalarRef { argument_types: vec![GooseType::Binary], ..base.clone() });
    rejects("arity", ExternalScalarRef { argument_types: vec![GooseType::Utf8; 2], ..base.clone() });
    rejects("no arguments", ExternalScalarRef { argument_types: vec![], ..base.clone() });
    rejects("return type", ExternalScalarRef { return_type: GooseType::Binary, ..base.clone() });
    rejects("nullable", ExternalScalarRef { nullable: true, ..base.clone() });
    rejects("fallibility", ExternalScalarRef { fallibility: Fallibility::Fallible, ..base.clone() });
    rejects("volatility", ExternalScalarRef { volatility: Volatility::Volatile, ..base.clone() });
    rejects("empty payload", ExternalScalarRef { payload: vec![], ..base.clone() });
    rejects("missing field", ExternalScalarRef { payload: b"{}".to_vec(), ..base.clone() });
    rejects("positional payload", ExternalScalarRef { payload: br#"["UTF8_BINARY_RTRIM"]"#.to_vec(), ..base.clone() });
    for collation in ["UTF8_BINARY", "UTF8_LCASE", "UTF8_LCASE_RTRIM", "UNICODE", "utf8_binary_rtrim"] {
        let payload = format!(r#"{{"collation":"{collation}"}}"#).into_bytes();
        rejects(collation, ExternalScalarRef { payload, ..base.clone() });
    }
    rejects("collation as a map", ExternalScalarRef { payload: br#"{"collation":{"UTF8_BINARY_RTRIM":null}}"#.to_vec(), ..base.clone() });
    rejects("collation as null", ExternalScalarRef { payload: br#"{"collation":null}"#.to_vec(), ..base.clone() });
    rejects("null handling", ExternalScalarRef { null_handling: NullHandling::CalledOnNullInput, ..base.clone() });
    rejects(
        "unknown field",
        ExternalScalarRef { payload: br#"{"collation":"UTF8_BINARY_RTRIM","trim":" "}"#.to_vec(), ..base.clone() },
    );
}

// ---------------------------------------------------------------------------
// 3. collate, collation, typeof and casts
// ---------------------------------------------------------------------------

#[test]
fn collate_tags_the_type_and_keeps_the_value() {
    assert_eq!(
        row("'aaa' collate utf8_binary, 'aaa' collate uNicOde_Ci, collate('a b ', 'utf8_lcase_rtrim'), collate('a', concat('utf8_', 'lcase'))"),
        ["aaa", "aaa", "a b ", "a"]
    );
    assert_eq!(
        row("typeof('a' collate utf8_binary), typeof('a' collate UTF8_LCASE), typeof(collate('a', 'unicode_ai_ci')), typeof('a')"),
        ["string collate UTF8_BINARY", "string collate UTF8_LCASE", "string collate UNICODE_CI_AI", "string"]
    );
    assert_eq!(
        row("collation('a'), collation('a' collate utf8_binary_rtrim), collation('a' collate unicode_ci), collation(null), collation(cast('a' as string collate utf8_lcase))"),
        [
            "SYSTEM.BUILTIN.UTF8_BINARY",
            "SYSTEM.BUILTIN.UTF8_BINARY_RTRIM",
            "SYSTEM.BUILTIN.UNICODE_CI",
            "SYSTEM.BUILTIN.UTF8_BINARY",
            "SYSTEM.BUILTIN.UTF8_LCASE"
        ]
    );
    // The label keeps the last name part as it was written.
    for (expr, expected) in [
        ("'a' collate utf8_lcase", "collate(a, utf8_lcase)"),
        ("'a' collate `UTF8_LCASE`", "collate(a, UTF8_LCASE)"),
        ("'a' collate sYstEm.bUiltIn.utf8_lCAse", "collate(a, utf8_lCAse)"),
        ("collate('a', 'system.builtin.Unicode')", "collate(a, Unicode)"),
        ("collation('a' collate unicode)", "collation(collate(a, unicode))"),
        ("cast('a' as string collate utf8_lcase)", "CAST(a AS STRING COLLATE UTF8_LCASE)"),
        ("try_cast('a' as string collate system.builtin.unicode)", "TRY_CAST(a AS STRING COLLATE UNICODE)"),
        ("'a' :: string collate utf8_lcase", "CAST(a AS STRING COLLATE UTF8_LCASE)"),
        ("cast('a' collate utf8_lcase as string)", "CAST(collate(a, utf8_lcase) AS STRING)"),
    ] {
        assert_eq!(label(expr), expected, "{expr}");
    }
}

#[test]
fn casts_to_and_from_collated_strings() {
    assert_eq!(
        row("cast('a' as string collate utf8_lcase), try_cast('b' as string collate unicode), cast(1 as string collate utf8_lcase), cast(true as string collate unicode), cast(null as string collate utf8_lcase)"),
        ["a", "b", "1", "true", "NULL"]
    );
    assert_eq!(
        row("typeof(cast(1 as string collate utf8_lcase)), typeof(cast('a' collate utf8_lcase as string)), typeof(cast('a' collate utf8_lcase as string collate unicode)), typeof('a'::string collate utf8_binary)"),
        ["string collate UTF8_LCASE", "string", "string collate UNICODE", "string collate UTF8_BINARY"]
    );
    // A long `::` chain is parsed without copying the operand at every step.
    let chain = format!("SELECT '1'{}", "::string collate utf8_lcase::string".repeat(5_000));
    assert!(error(&chain).message().starts_with("UNIMPLEMENTED [U-sql-syntax]"));
    refused("SELECT cast('1' collate utf8_lcase as int)");
    refused("SELECT cast(array('a') as array<string collate utf8_lcase>)");
    refused("SELECT cast('a' as char(3) collate utf8_lcase)");
    refused("SELECT cast('a' as int collate utf8_lcase)");
}

#[test]
fn collate_builder_diagnostics() {
    for (sql, expected) in [
        ("SELECT 'aaa' collate UTF8_BS", "COLLATION_INVALID_NAME"),
        ("SELECT 'a' COLLATE system.builtin2.UTF8_BINARY", "COLLATION_INVALID_NAME"),
        ("SELECT collate('aaa', 'a', 'b')", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION"),
        ("SELECT collate('aaa')", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION"),
        ("SELECT collate()", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION"),
        ("SELECT collate('abc', 123)", "UNEXPECTED_INPUT_TYPE"),
        ("SELECT collate('abc', cast(null as string))", "DATATYPE_MISMATCH.UNEXPECTED_NULL"),
        ("SELECT collate(col1, col1) FROM VALUES ('utf8_binary')", "NON_FOLDABLE_ARGUMENT"),
        ("SELECT collate(1, 'UTF8_BINARY')", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
        ("SELECT collation(1)", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
        ("SELECT collation(array('a'))", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
    ] {
        condition(sql, expected);
    }
    let e = error("SELECT collate(1, 'system.builtin.UTF8_BINARY')");
    assert!(e.message().contains("\"collate(1, UTF8_BINARY)\""), "{e}");
    let e = error("SELECT 'a' COLLATE builtin.UTF8_LCASE");
    assert!(e.message().contains("The value UTF8_LCASE does not") && e.message().ends_with("[UTF8_LCASE]."), "{e}");
    // The name is checked before the operand's type.
    condition("SELECT collate(1, 'UTF8_BS')", "COLLATION_INVALID_NAME");
    // `AttributeNameParser`: an unquoted dot starts no name part, ends none and follows none.
    for name in [".UTF8_BINARY", "SYSTEM..UTF8_BINARY", "SYSTEM.BUILTIN.", "UTF8_BINARY.", "`UTF8_BINARY`.", "`a`b", "`a"] {
        let e = error(&format!("SELECT collate('a', '{name}')"));
        assert!(e.message().starts_with(&format!("[INVALID_ATTRIBUTE_NAME_SYNTAX] Syntax error in the attribute name: {name}.")), "{name}: {e}");
    }
    assert_eq!(row("typeof(collate('a', '`SYSTEM`.`BUILTIN`.`UTF8_LCASE`'))"), ["string collate UTF8_LCASE"]);
    refused("SELECT collate('a', '')");
    refused("SELECT 'a' collate en_US");
    refused("SELECT collate('a', 'utf8_bs')");
    refused("SELECT collate('a', 'a b')");
    refused("SELECT collate(null, 'utf8_lcase')");
}

// ---------------------------------------------------------------------------
// 4. Collation type coercion
// ---------------------------------------------------------------------------

#[test]
fn coercion_labels_and_result_types() {
    for (expr, expected) in [
        ("'a' collate utf8_binary = 'a'", "(collate(a, utf8_binary) = a)"),
        ("'a ' collate utf8_binary_rtrim = 'a'", "(collate(a , utf8_binary_rtrim) = 'a' collate UTF8_BINARY_RTRIM)"),
        ("'a' = 'a ' collate utf8_binary_rtrim", "('a' collate UTF8_BINARY_RTRIM = collate(a , utf8_binary_rtrim))"),
        ("'a' collate utf8_binary_rtrim != 'b'", "(NOT (collate(a, utf8_binary_rtrim) = 'b' collate UTF8_BINARY_RTRIM))"),
        (
            "'a' collate utf8_binary_rtrim in ('b', 'a  ')",
            "(collate(a, utf8_binary_rtrim) IN ('b' collate UTF8_BINARY_RTRIM, 'a  ' collate UTF8_BINARY_RTRIM))",
        ),
        ("'a' collate utf8_binary_rtrim between 'a  ' and 'a   '", "between(collate(a, utf8_binary_rtrim), a  , a   )"),
        ("concat('a' collate utf8_lcase, 'it''s', 'b\\\\c')", "concat(collate(a, utf8_lcase), 'it\\'s' collate UTF8_LCASE, 'b\\\\c' collate UTF8_LCASE)"),
        ("array('a' collate unicode, 'b')[1]", "array(collate(a, unicode), 'b' collate UNICODE)[1]"),
        ("array(array('a' collate unicode), array('b'))", "array(array(collate(a, unicode)), array(b))"),
        ("reverse('abc' collate utf8_lcase)", "reverse(collate(abc, utf8_lcase))"),
        // `::` takes a COLLATE into a string target type; after any other postfix operator,
        // or a parenthesis, COLLATE is the operator.
        ("'a' || 'b'::string collate utf8_lcase", "concat('a' collate UTF8_LCASE, CAST(b AS STRING COLLATE UTF8_LCASE))"),
        ("'a'::string::string collate utf8_lcase::string", "CAST(CAST(CAST(a AS STRING) AS STRING COLLATE UTF8_LCASE) AS STRING)"),
        ("'a'::string collate utf8_lcase collate unicode", "collate(CAST(a AS STRING COLLATE UTF8_LCASE), unicode)"),
        ("(1::string) collate utf8_lcase", "collate(CAST(1 AS STRING), utf8_lcase)"),
        ("array('a')[0] collate utf8_lcase", "collate(array(a)[0], utf8_lcase)"),
        ("map('a', 'x')['a'] collate utf8_lcase", "collate(map(a, x)[a], utf8_lcase)"),
        ("named_struct('a', 'x').a collate utf8_lcase", "collate(named_struct(a, x).a, utf8_lcase)"),
        // A field written as a column is named in full, and a qualified column is not.
        ("s.a collate utf8_lcase FROM (SELECT named_struct('a', 'x') AS s)", "collate(s.a, utf8_lcase)"),
        ("t.s.n.b collate utf8_lcase FROM (SELECT named_struct('n', named_struct('b', 'y')) AS s) t", "collate(s.n.b, utf8_lcase)"),
        ("m.k collate utf8_lcase FROM (SELECT map('k', 'v') AS m)", "collate(m[k], utf8_lcase)"),
        ("collation(s.a) FROM (SELECT named_struct('a', 'x') AS s)", "collation(s.a)"),
        ("t.x collate utf8_lcase FROM (SELECT 'z' AS x) t", "collate(x, utf8_lcase)"),
    ] {
        assert_eq!(label(expr), expected, "{expr}");
    }
    assert_eq!(
        row("typeof(concat('a' collate utf8_lcase, 'b')), typeof(reverse('ab' collate unicode)), typeof(array('a' collate unicode, 'b')), typeof(array('a' collate unicode, 'b')[0]), typeof(array(array('a' collate unicode), array('b'))), typeof(concat(array('a' collate utf8_lcase)))"),
        [
            "string collate UTF8_LCASE",
            "string collate UNICODE",
            "array<string collate UNICODE>",
            "string collate UNICODE",
            "array<array<string collate UNICODE>>",
            "array<string collate UTF8_LCASE>"
        ]
    );
    assert_eq!(row("concat('a' collate utf8_lcase, 'b', 'c' collate utf8_lcase), reverse('abc' collate unicode_ci), reverse(reverse('ab' collate unicode))"), ["abc", "cba", "ab"]);
    // An explicit collation wins over any other strength; a result keeps its strength.
    assert_eq!(row("typeof(concat(concat('a' collate utf8_lcase, 'b'), c)) FROM (SELECT collate(col1, 'unicode') AS c FROM VALUES ('x'))"), ["string collate UTF8_LCASE"]);
}

#[test]
fn coercion_diagnostics() {
    for sql in [
        "SELECT 'a' collate utf8_binary = 'a' collate utf8_binary_rtrim",
        "SELECT COLLATE('a', 'UTF8_BINARY') = COLLATE('a', 'UNICODE')",
        "SELECT array('A', 'a' COLLATE UNICODE) == array('b' COLLATE UNICODE_CI)",
        "SELECT concat('a' collate utf8_lcase, 'b' collate unicode)",
        "SELECT map('a' COLLATE UTF8_LCASE, 'b', 'c' COLLATE UNICODE, 'c')",
        "SELECT 'a' collate utf8_lcase in ('b' collate unicode)",
        // Calls that are refused still report an explicit mismatch first.
        "SELECT contains('a' collate utf8_lcase, 'b' collate unicode)",
        "SELECT startswith('a' collate utf8_lcase, 'b' collate unicode)",
        "SELECT endswith('a' collate utf8_lcase, 'b' collate unicode)",
        "SELECT array_join(array('a', 'b' collate utf8_lcase), ', ' collate unicode)",
    ] {
        condition(sql, "COLLATION_MISMATCH.EXPLICIT");
    }
    let e = error("SELECT array('A', 'a' COLLATE UNICODE) == array('b' COLLATE UNICODE_CI_RTRIM)");
    assert!(e.message().contains("[\"STRING COLLATE UNICODE\", \"STRING COLLATE UNICODE_CI_RTRIM\"]"), "{e}");
    // Two columns are both implicit: a comparison cannot pick a collation.
    let columns = "FROM (SELECT collate(col1, 'utf8_binary_rtrim') AS c, col1 AS d, collate(col1, 'unicode') AS u FROM VALUES ('a'))";
    for (expr, named) in [("c = d", "(c = d)"), ("c < u", "(c < u)"), ("c IN (d, 'x')", "(c IN (d, x))"), ("u <=> c", "(u <=> c)")] {
        let e = error(&format!("SELECT {expr} {columns}"));
        assert!(e.message().starts_with("[INDETERMINATE_COLLATION_IN_EXPRESSION]"), "{expr}: {e}");
        assert!(e.message().contains(&format!("\"{named}\"")), "{expr}: {e}");
    }
    // `!=` is `NOT (l = r)`, and Spark names the equality.
    for expr in ["c != d", "c <> d", "NOT (c = d)"] {
        let e = error(&format!("SELECT {expr} {columns}"));
        assert!(e.message().starts_with("[INDETERMINATE_COLLATION_IN_EXPRESSION] Data type of \"(c = d)\""), "{expr}: {e}");
    }
    // A grouping expression is bound as its slot and keeps the strength it was written with.
    let grouped = "FROM VALUES ('a') GROUP BY col1 collate utf8_binary";
    let mismatch = "(col1 collate utf8_binary) = ('a ' collate utf8_binary_rtrim)";
    for sql in [
        format!("SELECT {mismatch} {grouped}"),
        format!("SELECT count(*) {grouped} HAVING {mismatch}"),
        format!("SELECT count(*) {grouped} ORDER BY {mismatch}"),
    ] {
        let e = error(&sql);
        assert!(e.message().starts_with("[COLLATION_MISMATCH.EXPLICIT]"), "{sql}: {e}");
        assert!(e.message().contains("[\"STRING COLLATE UTF8_BINARY\", \"STRING COLLATE UTF8_BINARY_RTRIM\"]"), "{sql}: {e}");
    }
    // The number of arguments is checked before the collations are.
    for (sql, function, expected, actual) in [
        ("SELECT contains('a' COLLATE UTF8_LCASE, 'b' COLLATE UNICODE, 'extra')", "contains", "2", 3),
        ("SELECT startswith('a' COLLATE UTF8_LCASE, 'b' COLLATE UNICODE, 'extra')", "startswith", "2", 3),
        ("SELECT endswith('a' COLLATE UTF8_LCASE)", "endswith", "2", 1),
        ("SELECT array_join(array('a' collate utf8_lcase), ',' collate unicode, 'x', 'y')", "array_join", "[2, 3]", 4),
        ("SELECT array_join(array('a' collate utf8_lcase))", "array_join", "[2, 3]", 1),
    ] {
        let e = error(sql);
        assert!(
            e.message().starts_with(&format!(
                "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `{function}` requires {expected} parameters but the actual number is {actual}."
            )),
            "{sql}: {e}"
        );
    }
    condition("SELECT array_join(array('a' collate utf8_lcase), ',' collate unicode, 'x')", "COLLATION_MISMATCH.EXPLICIT");
    // A struct field is named by a string literal, which a `collate` call is not.
    for (sql, extraction) in [
        ("SELECT named_struct('k', 1)[collate('k', 'UTF8_LCASE')]", "collate(k, UTF8_LCASE)"),
        ("SELECT named_struct('k', 1)['k' collate utf8_binary]", "collate(k, utf8_binary)"),
    ] {
        let e = error(sql);
        assert!(e.message().starts_with("[INVALID_EXTRACT_FIELD_TYPE]") && e.message().contains(&format!("\"{extraction}\"")), "{sql}: {e}");
    }
    condition("SELECT 'a'::int collate utf8_lcase", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE");
    // The names of an inline table are its own, whatever a subquery above or below binds.
    let e = error("SELECT * FROM (SELECT (SELECT 'x' FROM VALUES ('a' collate utf8_lcase), ('b' collate unicode) AS q(inner1)) FROM VALUES (1)) AS T(c1)");
    assert!(e.message().starts_with("[INVALID_INLINE_TABLE.INCOMPATIBLE_TYPES_IN_INLINE_TABLE]") && e.message().contains("`inner1`"), "{e}");
    condition("SELECT map('a' COLLATE UTF8_LCASE, 'b', 'c')", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION");
    condition("SELECT * FROM VALUES ('a' COLLATE UTF8_LCASE), ('b' COLLATE UNICODE) AS T(c1)", "INVALID_INLINE_TABLE.INCOMPATIBLE_TYPES_IN_INLINE_TABLE");
    let e = error("SELECT * FROM VALUES ('a' COLLATE UTF8_LCASE), ('b' COLLATE UNICODE)");
    assert!(e.message().contains("`col1`"), "{e}");
    let e = error("SELECT col1 collate utf8_lcase FROM VALUES ('a') EXCEPT SELECT col1 collate unicode_ci FROM VALUES ('a')");
    assert!(e.message().starts_with("[INCOMPATIBLE_COLUMN_TYPE] EXCEPT"), "{e}");
    assert!(e.message().contains("\"STRING COLLATE UNICODE_CI\" type which is not compatible with \"STRING COLLATE UTF8_LCASE\""), "{e}");
    condition("SELECT col1 collate utf8_lcase FROM VALUES ('a') UNION ALL SELECT col1 collate unicode FROM VALUES ('a')", "INCOMPATIBLE_COLUMN_TYPE");
}

// ---------------------------------------------------------------------------
// 5. Evaluation under UTF8_BINARY and UTF8_BINARY_RTRIM
// ---------------------------------------------------------------------------

#[test]
fn binary_collation_compares_bytes() {
    assert_eq!(
        row("'aaa' collate utf8_binary = 'AAA' collate utf8_binary, 'aaa' collate utf8_binary = 'aaa', 'AAA' collate utf8_binary < 'aaa' collate utf8_binary, 'aaa' collate utf8_binary < 'BBB', 'a ' collate utf8_binary = 'a', 'a' collate utf8_binary <=> null, 'a' collate utf8_binary > null"),
        ["false", "true", "true", "false", "false", "false", "NULL"]
    );
    assert_eq!(
        row("'b' collate utf8_binary in ('a', 'b'), 'b' collate utf8_binary between 'a' and 'c', 'B' collate utf8_binary between 'a' and 'c', array('a' collate utf8_binary) = array('a'), 'a' collate utf8_binary != 'a'"),
        ["true", "true", "false", "true", "false"]
    );
}

#[test]
fn rtrim_collation_ignores_trailing_spaces_only() {
    assert_eq!(
        row("'a ' collate utf8_binary_rtrim = 'a', 'a' = 'a  ' collate utf8_binary_rtrim, 'a ' collate utf8_binary_rtrim != 'a', 'a' collate utf8_binary_rtrim = 'A', 'a\t' collate utf8_binary_rtrim = 'a', ' a' collate utf8_binary_rtrim = 'a', '  ' collate utf8_binary_rtrim = ''"),
        ["true", "true", "false", "false", "false", "false", "true"]
    );
    assert_eq!(
        row("'a' collate utf8_binary_rtrim < 'a ' collate utf8_binary_rtrim, 'a ' collate utf8_binary_rtrim <= 'a', 'a' collate utf8_binary_rtrim < 'a\t', 'a  ' collate utf8_binary_rtrim >= 'a    ', 'a   ' collate utf8_binary_rtrim < 'b'"),
        ["false", "true", "true", "true", "true"]
    );
    assert_eq!(
        row("'a ' collate utf8_binary_rtrim in ('b', 'a  '), 'a ' collate utf8_binary_rtrim in ('b', 'c '), 'a ' collate utf8_binary_rtrim between 'a  ' and 'a   ', 'a' collate utf8_binary_rtrim <=> null, null = 'a' collate utf8_binary_rtrim, cast(null as string collate utf8_binary_rtrim) <=> null"),
        ["true", "false", "true", "false", "NULL", "true"]
    );
    let rtrim = "(SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('a'), ('a  '), ('b '), ('a\t'), (NULL))";
    assert_eq!(column(&format!("SELECT c = 'a    ' FROM {rtrim}")), ["true", "true", "false", "false", "NULL"]);
    assert_eq!(column(&format!("SELECT c <> 'a    ' FROM {rtrim}")), ["false", "false", "true", "true", "NULL"]);
    assert_eq!(column(&format!("SELECT c FROM {rtrim} WHERE c = 'a' OR c > 'a\t '")), ["a", "a  ", "b "]);
    // A join on the comparison keeps the values of both sides.
    assert_eq!(
        connect(&format!("SELECT l.c, r.c FROM {rtrim} l JOIN (SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b   ')) r ON l.c = r.c")).unwrap().1,
        [["b ", "b   "]]
    );
}

#[test]
fn order_group_and_union_under_binary_collations() {
    let binary = "(SELECT collate(col1, 'utf8_binary') AS c FROM VALUES ('b'), ('a'), ('B'), ('b'), (NULL))";
    assert_eq!(column(&format!("SELECT c FROM {binary} ORDER BY c")), ["NULL", "B", "a", "b", "b"]);
    assert_eq!(column(&format!("SELECT c FROM {binary} ORDER BY c DESC")), ["b", "b", "a", "B", "NULL"]);
    assert_eq!(connect(&format!("SELECT c, count(*) FROM {binary} GROUP BY c ORDER BY c")).unwrap().1, [["NULL", "1"].map(String::from), ["B", "1"].map(String::from), ["a", "1"].map(String::from), ["b", "2"].map(String::from)]);
    assert_eq!(column(&format!("SELECT DISTINCT c FROM {binary} ORDER BY c")), ["NULL", "B", "a", "b"]);
    assert_eq!(row(&format!("typeof(c) FROM {binary} GROUP BY c ORDER BY c LIMIT 1")), ["string collate UTF8_BINARY"]);
    // A grouped `collate` call is still an explicit collation where it is compared.
    let grouped = "FROM VALUES ('a'), ('b') GROUP BY col1 collate utf8_binary";
    assert_eq!(column(&format!("SELECT (col1 collate utf8_binary) = 'a' {grouped} ORDER BY 1")), ["false", "true"]);
    assert_eq!(column(&format!("SELECT count(*) {grouped} HAVING (col1 collate utf8_binary) = 'a'")), ["1"]);
    let sized = "FROM VALUES ('a'), ('a'), ('b') GROUP BY col1 collate utf8_binary";
    assert_eq!(column(&format!("SELECT count(*) {sized} ORDER BY (col1 collate utf8_binary) = 'a'")), ["1", "2"]);
    assert_eq!(column(&format!("SELECT count(*) {sized} ORDER BY (col1 collate utf8_binary) = 'a' DESC")), ["2", "1"]);
    // `collation` binds in an aggregate too, over a key, an aggregate or a constant.
    assert_eq!(
        connect("SELECT collation(col1), count(*), collation(col1 collate utf8_binary_rtrim), collation(max(col1)), collation('x') FROM VALUES ('a'), ('a') GROUP BY col1").unwrap(),
        (
            ["collation(col1)", "count(1)", "collation(collate(col1, utf8_binary_rtrim))", "collation(max(col1))", "collation(x)"].map(String::from).to_vec(),
            vec![["SYSTEM.BUILTIN.UTF8_BINARY", "2", "SYSTEM.BUILTIN.UTF8_BINARY_RTRIM", "SYSTEM.BUILTIN.UTF8_BINARY", "SYSTEM.BUILTIN.UTF8_BINARY"].map(String::from).to_vec()]
        )
    );
    assert_eq!(row("count(*), collation('x') FROM VALUES ('a')"), ["1", "SYSTEM.BUILTIN.UTF8_BINARY"]);
    assert_eq!(
        column("SELECT collation(col1) FROM VALUES ('a'), ('b') GROUP BY col1 HAVING collation(col1) = 'SYSTEM.BUILTIN.UTF8_BINARY' ORDER BY collation(col1), col1"),
        ["SYSTEM.BUILTIN.UTF8_BINARY", "SYSTEM.BUILTIN.UTF8_BINARY"]
    );
    assert_eq!(column("SELECT col1 = 'a ' collate utf8_binary_rtrim FROM VALUES ('a') GROUP BY col1"), ["true"]);
    // UTF8_BINARY_RTRIM orders by the trimmed value; only the order of distinct keys is fixed.
    let rtrim = "(SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b '), ('a  '), ('B'), ('c'), (NULL))";
    assert_eq!(column(&format!("SELECT c FROM {rtrim} ORDER BY c")), ["NULL", "B", "a  ", "b ", "c"]);
    assert_eq!(column(&format!("SELECT c FROM {rtrim} ORDER BY 1 DESC")), ["c", "b ", "a  ", "B", "NULL"]);
    assert_eq!(column("SELECT col1 FROM VALUES ('b '), ('a  '), ('b'), ('a') ORDER BY col1 collate utf8_binary_rtrim, col1 DESC"), ["a  ", "a", "b ", "b"]);
    // UNION ALL of equal collated types needs no collation semantics.
    assert_eq!(
        column("SELECT col1 collate utf8_lcase FROM VALUES ('aaa'), ('AAA') UNION ALL SELECT col1 collate utf8_lcase FROM VALUES ('aaa')"),
        ["aaa", "AAA", "aaa"]
    );
    assert_eq!(column("SELECT * FROM VALUES ('a' collate utf8_lcase), ('B' collate utf8_lcase)"), ["a", "B"]);
}

// ---------------------------------------------------------------------------
// 6. The fail-closed boundary
// ---------------------------------------------------------------------------

#[test]
fn everything_unproven_is_refused() {
    let lcase = "(SELECT collate(col1, 'utf8_lcase') AS c, col1 AS d FROM VALUES ('a'), ('A'))";
    let rtrim = "(SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('a'), ('a '))";
    let binary = "(SELECT collate(col1, 'utf8_binary') AS c FROM VALUES ('a'), ('b'))";
    for sql in [
        // Comparison, ordering, hashing and search under UTF8_LCASE or ICU.
        "SELECT 'a' collate utf8_lcase = 'A'".to_string(),
        "SELECT 'a' collate unicode < 'A'".into(),
        "SELECT 'a' collate unicode_ci = 'A' collate unicode_ci".into(),
        "SELECT 'a' collate utf8_lcase_rtrim = 'A '".into(),
        "SELECT 'a' collate utf8_lcase in ('A')".into(),
        "SELECT 'b' collate unicode between 'a' and 'c'".into(),
        "SELECT array('a' collate utf8_lcase) = array('A' collate utf8_lcase)".into(),
        "SELECT array('a ' collate utf8_binary_rtrim) = array('a')".into(),
        "SELECT (SELECT 'a' collate utf8_lcase) = 'A'".into(),
        format!("SELECT c FROM {lcase} ORDER BY c"),
        format!("SELECT d FROM {lcase} ORDER BY d collate unicode"),
        format!("SELECT c, count(*) FROM {lcase} GROUP BY c"),
        format!("SELECT DISTINCT c FROM {lcase}"),
        format!("SELECT c FROM {lcase} UNION SELECT c FROM {lcase}"),
        format!("SELECT c FROM {lcase} INTERSECT SELECT c FROM {lcase}"),
        format!("SELECT c FROM {lcase} EXCEPT ALL SELECT c FROM {lcase}"),
        format!("SELECT * FROM {lcase} l JOIN {lcase} r ON l.c = r.c"),
        // Spark keeps the first value of each UTF8_BINARY_RTRIM group.
        format!("SELECT c, count(*) FROM {rtrim} GROUP BY c"),
        format!("SELECT DISTINCT c FROM {rtrim}"),
        format!("SELECT * FROM {rtrim} l JOIN {rtrim} r USING (c)"),
        // Aggregates, windows and every function without a proven collation contract.
        format!("SELECT max(c) FROM {binary}"),
        format!("SELECT count(c), count(DISTINCT c) FROM {binary}"),
        format!("SELECT first_value(c) OVER (ORDER BY c) FROM {binary}"),
        format!("SELECT row_number() OVER (PARTITION BY c ORDER BY c) FROM {binary}"),
        "SELECT upper('a' collate utf8_lcase)".into(),
        "SELECT length('a' collate utf8_binary)".into(),
        "SELECT 'a' collate utf8_lcase like 'A'".into(),
        "SELECT coalesce('a' collate utf8_lcase, 'b')".into(),
        "SELECT if(true, 'a' collate utf8_lcase, 'b')".into(),
        "SELECT CASE WHEN true THEN 'a' collate utf8_lcase ELSE 'b' END".into(),
        "SELECT nullif('a' collate utf8_binary, 'a')".into(),
        "SELECT hash('a' collate utf8_lcase)".into(),
        "SELECT md5('a' collate utf8_binary)".into(),
        "SELECT transform(array('a' collate utf8_lcase), x -> x)".into(),
        "SELECT explode(array('a' collate utf8_lcase))".into(),
        // Maps and structs that hold a collated string.
        "SELECT map('a' collate utf8_binary, 1)".into(),
        "SELECT map('a' COLLATE UTF8_LCASE, 'b', 'c', 'c')".into(),
        "SELECT struct('a' collate utf8_lcase)".into(),
        "SELECT named_struct('x', 'a' collate utf8_lcase)".into(),
        // Results whose string type is an artifact or indeterminate.
        "SELECT concat('a' collate utf8_binary, 'b')".into(),
        "SELECT array('a', 'b' collate utf8_binary)".into(),
        format!("SELECT concat(c, d) FROM {lcase}"),
        format!("SELECT c = upper(d) FROM {lcase}"),
        format!("SELECT c = cast(d AS STRING) FROM {lcase}"),
        "SELECT concat(cast('a' as string collate unicode), 'x' collate utf8_lcase)".into(),
        // Set operation and inline table columns of different string types.
        "SELECT col1 collate utf8_lcase FROM VALUES ('a') UNION ALL SELECT col1 FROM VALUES ('b')".into(),
        "SELECT col1 collate utf8_binary FROM VALUES ('a') UNION ALL SELECT col1 FROM VALUES ('b')".into(),
        "SELECT * FROM VALUES ('a' collate utf8_lcase), ('b')".into(),
        // A grouping expression whose strength Spark derives from a form that is not ported.
        "SELECT cast(1 as string collate utf8_binary) = cast('1 ' as string collate utf8_binary_rtrim) FROM VALUES ('a') GROUP BY cast(1 as string collate utf8_binary)".into(),
        // Spark evaluates or diagnoses these with the collated types; none is stripped first.
        "SELECT map('k', 1)[collate('k', 'UTF8_LCASE')]".into(),
        "SELECT array(1, 2)[collate('k', 'UTF8_LCASE')]".into(),
        "SELECT array('a' collate utf8_lcase)['0']".into(),
        "SELECT array(named_struct('k', 1))[collate('k', 'UTF8_LCASE')]".into(),
        "SELECT named_struct('k' COLLATE UTF8_LCASE, 1)".into(),
        "SELECT named_struct('k' COLLATE UTF8_BINARY, 1)".into(),
        "SELECT from_json('{}', 'MAP<STRING COLLATE UTF8_LCASE, INT>')".into(),
        "SELECT from_json('{\"A\":1}', 'MAP<STRING COLLATE UTF8_BINARY, INT>')".into(),
        "SELECT from_json('{\"a\":\"x\"}', 'a STRING COLLATE UTF8_LCASE')".into(),
        "SELECT concat(array('a' collate utf8_lcase), 'b')".into(),
        "SELECT concat('b', array('a' collate utf8_lcase))".into(),
        "SELECT concat(array('a'), 'b' collate utf8_lcase)".into(),
        "SELECT 'a'::char(3) collate utf8_lcase".into(),
        format!("SELECT * FROM {rtrim} l NATURAL JOIN {rtrim} r"),
    ] {
        refused(&sql);
    }
}

// ---------------------------------------------------------------------------
// 7. Connect protobuf: the declared collation of a type, a literal and a typed NULL
// ---------------------------------------------------------------------------

fn string_type(collation: &str) -> pb::DataType {
    pb::DataType {
        kind: Some(dt::Kind::String(dt::String { collation: collation.into(), type_variation_reference: 0 })),
    }
}

fn proto_expr(e: pe::ExprType) -> pb::Expression {
    pb::Expression { expr_type: Some(e), ..Default::default() }
}

/// A string literal that declares `data_type`.
fn proto_lit(value: &str, data_type: Option<pb::DataType>) -> pb::Expression {
    proto_expr(pe::ExprType::Literal(pe::Literal {
        literal_type: Some(pe::literal::LiteralType::String(value.into())),
        data_type,
    }))
}

fn proto_null(ty: pb::DataType) -> pb::Expression {
    proto_expr(pe::ExprType::Literal(pe::Literal {
        literal_type: Some(pe::literal::LiteralType::Null(ty)),
        data_type: None,
    }))
}

fn proto_call(name: &str, arguments: Vec<pb::Expression>) -> pb::Expression {
    proto_expr(pe::ExprType::UnresolvedFunction(pe::UnresolvedFunction {
        function_name: name.into(),
        arguments,
        ..Default::default()
    }))
}

fn proto_cast(expr: pb::Expression, ty: pb::DataType, mode: pe::cast::EvalMode) -> pb::Expression {
    proto_expr(pe::ExprType::Cast(Box::new(pe::Cast {
        expr: Some(Box::new(expr)),
        eval_mode: mode as i32,
        cast_to_type: Some(pe::cast::CastToType::Type(ty)),
    })))
}

fn proto_column(name: &str) -> pb::Expression {
    proto_expr(pe::ExprType::UnresolvedAttribute(pe::UnresolvedAttribute {
        unparsed_identifier: name.into(),
        ..Default::default()
    }))
}

/// `SELECT <exprs> FROM range(1)` through the AnalyzePlan and ExecutePlan RPCs: the fields
/// of the schema as `name: type`, which both must report alike, and the row.
fn wire(exprs: Vec<pb::Expression>) -> Result<(Vec<String>, Vec<String>), Status> {
    wire_relation(pb::relation::RelType::Project(Box::new(pb::Project { input: Some(Box::new(range())), expressions: exprs })))
}

/// The single row `SELECT id FROM range(1)`.
fn range() -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Range(pb::Range { start: Some(0), end: 1, step: 1, num_partitions: None })),
        ..Default::default()
    }
}

/// `wire` over `range()` grouped by `id`.
fn wire_grouped(exprs: Vec<pb::Expression>) -> Result<(Vec<String>, Vec<String>), Status> {
    wire_relation(pb::relation::RelType::Aggregate(Box::new(pb::Aggregate {
        input: Some(Box::new(range())),
        group_type: pb::aggregate::GroupType::Groupby as i32,
        grouping_expressions: vec![proto_column("id")],
        aggregate_expressions: exprs,
        ..Default::default()
    })))
}

fn wire_relation(rel_type: pb::relation::RelType) -> Result<(Vec<String>, Vec<String>), Status> {
    use crate::pb::analyze_plan_request as areq;
    use crate::pb::spark_connect_service_server::SparkConnectService;
    use tokio_stream::StreamExt;

    let project = pb::Relation { rel_type: Some(rel_type), ..Default::default() };
    let plan = || Some(pb::Plan { op_type: Some(pb::plan::OpType::Root(project.clone())) });
    let server = crate::tests::test_server();
    crate::tests::block_on(async {
        let analyzed = server
            .analyze_plan(tonic::Request::new(pb::AnalyzePlanRequest {
                session_id: "collation".into(),
                analyze: Some(areq::Analyze::Schema(areq::Schema { plan: plan() })),
                ..Default::default()
            }))
            .await?
            .into_inner();
        let Some(pb::analyze_plan_response::Result::Schema(analyzed)) = analyzed.result else {
            panic!("AnalyzePlan without a schema");
        };
        let mut stream = server
            .execute_plan(tonic::Request::new(pb::ExecutePlanRequest {
                session_id: "collation".into(),
                plan: plan(),
                ..Default::default()
            }))
            .await?
            .into_inner();
        let (mut executed, mut batches) = (None, vec![]);
        while let Some(message) = stream.next().await {
            let message = message?;
            if message.schema.is_some() {
                executed = message.schema;
            }
            if let Some(pb::execute_plan_response::ResponseType::ArrowBatch(batch)) = message.response_type {
                for b in arrow_ipc::reader::StreamReader::try_new(std::io::Cursor::new(batch.data), None).expect("IPC") {
                    batches.push(b.expect("batch"));
                }
            }
        }
        assert_eq!(executed, analyzed.schema, "the AnalyzePlan and ExecutePlan schemas differ");
        let Some(pb::DataType { kind: Some(dt::Kind::Struct(schema)) }) = &executed else { panic!("{executed:?}") };
        let fields = schema
            .fields
            .iter()
            .map(|f| {
                let ty = crate::from_proto::data_type(f.data_type.as_ref().expect("field type")).expect("type");
                format!("{}: {}", f.name, crate::types::spark_simple_type(&ty))
            })
            .collect();
        Ok((fields, cells("protobuf plan", &batches).remove(0)))
    })
}

#[track_caller]
fn wire_error(exprs: Vec<pb::Expression>) -> Status {
    match wire(exprs) {
        Ok(v) => panic!("expected an error, got {v:?}"),
        Err(status) if status.details().is_empty() => crate::read::numbered(status),
        Err(status) => status,
    }
}

// Expected values are those of a stock Spark 4.3.0 Connect server for the same messages.
#[test]
fn connect_string_types_keep_an_explicit_utf8_binary() {
    use pe::cast::EvalMode;
    // PySpark sends `StringType()` as UTF8_BINARY, and Spark answers with the explicit type.
    let binary = || string_type("UTF8_BINARY");
    let a = || proto_lit("a", None);
    assert_eq!(
        wire(vec![
            proto_cast(a(), binary(), EvalMode::Unspecified),
            proto_cast(a(), binary(), EvalMode::Try),
            proto_cast(proto_column("id"), binary(), EvalMode::Unspecified),
            proto_cast(a(), string_type(""), EvalMode::Unspecified),
            proto_cast(a(), string_type("UTF8_LCASE"), EvalMode::Unspecified),
            proto_call("typeof", vec![proto_cast(a(), binary(), EvalMode::Unspecified)]),
        ])
        .unwrap(),
        (
            vec![
                "CAST(a AS STRING COLLATE UTF8_BINARY): string collate UTF8_BINARY".to_string(),
                "TRY_CAST(a AS STRING COLLATE UTF8_BINARY): string collate UTF8_BINARY".into(),
                "id: string collate UTF8_BINARY".into(),
                "CAST(a AS STRING): string".into(),
                "CAST(a AS STRING COLLATE UTF8_LCASE): string collate UTF8_LCASE".into(),
                "typeof(CAST(a AS STRING COLLATE UTF8_BINARY)): string".into(),
            ],
            ["a", "a", "0", "a", "a", "string collate UTF8_BINARY"].map(String::from).to_vec()
        )
    );
    // Typed NULLs.
    assert_eq!(
        wire(vec![
            proto_null(binary()),
            proto_call("typeof", vec![proto_null(binary())]),
            proto_null(string_type("")),
            proto_call("typeof", vec![proto_null(string_type(""))]),
            proto_call("<=>", vec![proto_null(string_type("UTF8_BINARY_RTRIM")), proto_null(string_type("UTF8_BINARY_RTRIM"))]),
        ])
        .unwrap(),
        (
            vec![
                "NULL: string collate UTF8_BINARY".to_string(),
                "typeof(NULL): string".into(),
                "NULL: string".into(),
                "typeof(NULL): string".into(),
                "(NULL <=> NULL): boolean".into(),
            ],
            ["NULL", "string collate UTF8_BINARY", "NULL", "string", "true"].map(String::from).to_vec()
        )
    );
    // A typed NULL and a literal both have default strength: no collation wins.
    for collation in ["UTF8_BINARY_RTRIM", "UTF8_LCASE"] {
        let e = wire_error(vec![proto_call("==", vec![proto_null(string_type(collation)), a()])]);
        assert!(e.message().starts_with("[INDETERMINATE_COLLATION_IN_EXPRESSION] Data type of \"(NULL = a)\""), "{collation}: {e}");
    }
    // The nested forms of an explicit type are kept as well; casting to them is not ported.
    let array = pb::DataType {
        kind: Some(dt::Kind::Array(Box::new(dt::Array {
            element_type: Some(Box::new(binary())),
            contains_null: true,
            type_variation_reference: 0,
        }))),
    };
    assert_eq!(wire(vec![proto_call("typeof", vec![proto_null(array.clone())])]).unwrap().1, ["array<string collate UTF8_BINARY>"]);
    let e = wire_error(vec![proto_cast(proto_call("array", vec![a()]), array, EvalMode::Unspecified)]);
    assert!(e.message().starts_with("UNIMPLEMENTED [U-collation]"), "{e}");
}

#[test]
fn connect_string_literals_keep_their_declared_collation() {
    let lit = |value: &str, collation: &str| proto_lit(value, Some(string_type(collation)));
    for (collation, name, ty, full) in [
        ("UTF8_BINARY", "a ", "string collate UTF8_BINARY", "SYSTEM.BUILTIN.UTF8_BINARY"),
        ("UTF8_BINARY_RTRIM", "'a ' collate UTF8_BINARY_RTRIM", "string collate UTF8_BINARY_RTRIM", "SYSTEM.BUILTIN.UTF8_BINARY_RTRIM"),
        ("UTF8_LCASE", "'a ' collate UTF8_LCASE", "string collate UTF8_LCASE", "SYSTEM.BUILTIN.UTF8_LCASE"),
        ("utf8_lcase", "'a ' collate UTF8_LCASE", "string collate UTF8_LCASE", "SYSTEM.BUILTIN.UTF8_LCASE"),
        ("UNICODE", "'a ' collate UNICODE", "string collate UNICODE", "SYSTEM.BUILTIN.UNICODE"),
        ("", "a ", "string", "SYSTEM.BUILTIN.UTF8_BINARY"),
    ] {
        let (fields, row) = wire(vec![
            lit("a ", collation),
            proto_call("typeof", vec![lit("a ", collation)]),
            proto_call("collation", vec![lit("a ", collation)]),
        ])
        .unwrap_or_else(|e| panic!("{collation}: {e}"));
        assert_eq!(fields[0], format!("{name}: {ty}"), "{collation}");
        assert_eq!(row, ["a ", ty, full], "{collation}");
    }
    assert_eq!(wire(vec![lit("it's", "UNICODE")]).unwrap().0, ["'it\\'s' collate UNICODE: string collate UNICODE"]);
    // Two literals of one collation compare under it.
    let same = |collation: &str| wire(vec![proto_call("==", vec![lit("a ", collation), lit("a", collation)])]);
    assert_eq!(
        same("UTF8_BINARY_RTRIM").unwrap(),
        (vec!["('a ' collate UTF8_BINARY_RTRIM = 'a' collate UTF8_BINARY_RTRIM): boolean".to_string()], vec!["true".to_string()])
    );
    assert_eq!(same("UTF8_BINARY").unwrap(), (vec!["(a  = a): boolean".to_string()], vec!["false".to_string()]));
    assert_eq!(
        wire(vec![proto_call("==", vec![lit("a ", "UTF8_BINARY"), proto_lit("a", None)])]).unwrap(),
        (vec!["(a  = a): boolean".to_string()], vec!["false".to_string()])
    );
    // A literal has default strength, like a plain one: two collations are indeterminate.
    for (other, named) in [
        (proto_lit("a", None), "('a ' collate UTF8_BINARY_RTRIM = a)"),
        (lit("a", "UTF8_LCASE"), "('a ' collate UTF8_BINARY_RTRIM = 'a' collate UTF8_LCASE)"),
    ] {
        let e = wire_error(vec![proto_call("==", vec![lit("a ", "UTF8_BINARY_RTRIM"), other])]);
        assert!(e.message().starts_with(&format!("[INDETERMINATE_COLLATION_IN_EXPRESSION] Data type of \"{named}\"")), "{e}");
    }
    // Everything unproven over a collated literal is refused, never answered as a plain string.
    for exprs in [
        vec![proto_call("==", vec![lit("a", "UTF8_LCASE"), lit("A", "UTF8_LCASE")])],
        vec![proto_call("==", vec![lit("a", "UNICODE"), lit("a", "UNICODE")])],
        // Spark retypes the literal under the explicit collation and relabels it.
        vec![proto_call("==", vec![lit("a ", "UTF8_BINARY_RTRIM"), proto_call("collate", vec![proto_lit("a", None), proto_lit("UTF8_LCASE", None)])])],
        vec![proto_call("concat", vec![lit("a", "UTF8_LCASE"), proto_lit("b", None)])],
        vec![proto_call("concat", vec![lit("a", "UTF8_BINARY"), proto_lit("b", None)])],
        vec![proto_call("upper", vec![lit("a", "UTF8_BINARY")])],
        vec![proto_call("length", vec![lit("a", "UTF8_BINARY_RTRIM")])],
        // An ICU locale other than UNICODE.
        vec![lit("a", "de_CI")],
    ] {
        let e = wire_error(exprs.clone());
        assert_eq!(e.code(), Code::Unimplemented, "{exprs:?}: {e}");
        assert!(e.message().starts_with("UNIMPLEMENTED [U-collation]"), "{exprs:?}: {e}");
    }
    let e = wire_error(vec![lit("a", "UTF8_BS")]);
    assert!(e.message().starts_with("[COLLATION_INVALID_NAME] The value UTF8_BS does not") && e.message().ends_with("[UTF8_LCASE]."), "{e}");
    // `LiteralValueProtoConverter.getProtoDataType`: a string literal takes a string type only.
    let integer = pb::DataType { kind: Some(dt::Kind::Integer(Default::default())) };
    let e = wire_error(vec![proto_lit("a", Some(integer))]);
    assert!(
        e.message().starts_with("[CONNECT_INVALID_PLAN.INCOMPATIBLE_LITERAL_DATA_TYPE]")
            && e.message().ends_with("Incompatible data type INTEGER for literal STRING"),
        "{e}"
    );
    let e = wire_error(vec![proto_lit("a", Some(pb::DataType { kind: None }))]);
    assert!(e.message().contains("Incompatible data type KIND_NOT_SET for literal STRING"), "{e}");
    // ... and a string type only a string literal, whatever its collation.
    for collation in ["", "UTF8_BINARY_RTRIM"] {
        let e = wire_error(vec![proto_expr(pe::ExprType::Literal(pe::Literal {
            literal_type: Some(pe::literal::LiteralType::Integer(7)),
            data_type: Some(string_type(collation)),
        }))]);
        assert!(e.message().ends_with("Incompatible data type STRING for literal INTEGER"), "{e}");
        assert_eq!(
            crate::errors::decode_error_class_and_state(e),
            ("CONNECT_INVALID_PLAN.INCOMPATIBLE_LITERAL_DATA_TYPE".to_string(), "56K00".to_string())
        );
    }
    // A typed literal binds in an aggregate like anywhere else.
    assert_eq!(
        wire_grouped(vec![
            proto_call("==", vec![lit("a ", "UTF8_BINARY_RTRIM"), lit("a", "UTF8_BINARY_RTRIM")]),
            proto_call("==", vec![lit("a ", "UTF8_BINARY"), proto_lit("a", None)]),
            proto_call("collation", vec![lit("a", "UTF8_LCASE")]),
            proto_call("COLLATE", vec![proto_lit("a", None), proto_lit("UTF8_LCASE", None)]),
        ])
        .unwrap(),
        (
            vec![
                "id: bigint".to_string(),
                "('a ' collate UTF8_BINARY_RTRIM = 'a' collate UTF8_BINARY_RTRIM): boolean".to_string(),
                "(a  = a): boolean".to_string(),
                "collation('a' collate UTF8_LCASE): string".to_string(),
                "collate(a, UTF8_LCASE): string collate UTF8_LCASE".to_string(),
            ],
            ["0", "true", "false", "SYSTEM.BUILTIN.UTF8_LCASE", "a"].map(String::from).to_vec()
        )
    );
}

// The internal calls a typed literal and a collation key are read as are no Spark routines.
#[test]
fn internal_calls_are_not_user_routines() {
    let unresolved = |e: Status, name: &str| {
        assert!(e.message().contains(&format!("Cannot resolve routine `{name}` on search path")), "{e}");
        assert_eq!(
            crate::errors::decode_error_class_and_state(e),
            ("UNRESOLVED_ROUTINE".to_string(), "42883".to_string())
        );
    };
    for (call, name) in [
        ("`$collated_literal`('a', 'UTF8_BINARY')", "$collated_literal"),
        ("`$COLLATED_LITERAL`('a', 'UTF8_LCASE')", "$COLLATED_LITERAL"),
        ("`$collation_key`('a' collate utf8_binary_rtrim)", "$collation_key"),
        ("count(`$collated_literal`('a', 'UTF8_BINARY')) FROM VALUES (1) GROUP BY col1", "$collated_literal"),
    ] {
        unresolved(error(&format!("SELECT {call}")), name);
    }
    let a = || proto_lit("a", None);
    for (name, args) in [
        ("$collated_literal", vec![a(), proto_lit("UTF8_BINARY", None)]),
        ("$Collated_Literal", vec![a(), proto_lit("UTF8_LCASE", None)]),
        ("$collation_key", vec![proto_lit("a", Some(string_type("UTF8_BINARY_RTRIM")))]),
    ] {
        unresolved(wire_error(vec![proto_call(name, args.clone())]), name);
        let called = proto_expr(pe::ExprType::CallFunction(pb::CallFunction { function_name: name.into(), arguments: args }));
        unresolved(wire_error(vec![called]), name);
    }
}

// ---------------------------------------------------------------------------
// 8. Live side-by-side stock Apache Spark 4.3.0 parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn collation_live_pyspark_4_3_0_parity() {
    use crate::pb::spark_connect_service_server::SparkConnectServiceServer;
    use std::process::Command;

    let python = std::env::var("GOOSE_PYSPARK_PYTHON")
        .unwrap_or_else(|_| "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into());
    if !Path::new(&python).exists() {
        if std::env::var("GOOSE_REQUIRE_PYSPARK").as_deref() == Ok("1") {
            panic!("GOOSE_REQUIRE_PYSPARK=1 but PySpark python not found at {python}");
        }
        return;
    }

    let server = crate::tests::test_server();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let srv_handle = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(SparkConnectServiceServer::new(server))
            .serve_with_incoming_shutdown(incoming, async {
                // A dropped sender also means shutdown.
                let _ = rx.await;
            })
            .await
            .expect("serve");
    });

    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/golden");
    let script = r#"
import sys
sys.path.insert(0, sys.argv[2])
import runner
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession
from pyspark.sql import functions as ClassicFunctions
from pyspark.sql.connect import functions as ConnectFunctions

RTRIM = "(SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('a'), ('a  '), ('b '), ('a\t'), (NULL))"
BINARY = "(SELECT collate(col1, 'utf8_binary') AS c FROM VALUES ('b'), ('a'), ('B'), ('b'), (NULL))"
LCASE = "(SELECT collate(col1, 'utf8_lcase') AS c, col1 AS d FROM VALUES ('a'), ('A'))"
NESTED = "(SELECT named_struct('a', 'x', 'n', named_struct('b', 'y')) AS s, map('k', 'v') AS m, 'z' AS x) t"

# Schema (name, type with its collation, nullability) and every value must match.
value_queries = [
    "SELECT 'a' collate utf8_binary, 'a' collate UTF8_LCASE, 'a' collate unicode_ci_ai, 'a' collate `UNICODE_RTRIM`",
    "SELECT 'a' collate uTf8_BiNaRy_rtrim, 'a' collate unicode_rtrim_ci, 'a' collate UNICODE__, 'a' collate unicode_cs_as",
    "SELECT collate('a', 'system.builtin.utf8_lcase'), collate('a', concat('utf8_', 'lcase')), 'a' collate sYstEm.bUiltIn.utf8_lCAse",
    "SELECT collate(cast(null as string), 'utf8_lcase'), collate(c, 'unicode') FROM " + LCASE,
    "SELECT collation('a'), collation('a' collate utf8_binary_rtrim), collation('a' collate unicode_ci), collation(null), collation(c) FROM " + LCASE,
    "SELECT typeof('a' collate utf8_binary), typeof(array('a' collate utf8_lcase)), typeof('a' collate unicode_ai), typeof(c) FROM " + RTRIM,
    "SELECT cast('a' as string collate utf8_lcase), try_cast('a' as string collate utf8_lcase), 'a'::string collate unicode",
    "SELECT cast(1 as string collate utf8_lcase), cast(null as string collate utf8_lcase), cast(true as string collate UTF8_BINARY)",
    "SELECT cast('a' collate utf8_lcase as string), cast('a' collate utf8_lcase as string collate unicode), cast(c as string collate utf8_lcase) FROM " + RTRIM,
    "SELECT cast('a' as string collate system.builtin.utf8_lcase), cast(date'2020-01-02' as string collate unicode)",
    "SELECT 'a' collate utf8_binary = 'a', 'a' collate utf8_binary < 'b' collate utf8_binary, 'a' collate utf8_binary <=> null, 'a ' collate utf8_binary = 'a'",
    "SELECT 'b' collate utf8_binary in ('a', 'b'), 'B' collate utf8_binary between 'a' and 'c', array('a' collate utf8_binary) = array('a')",
    "SELECT 'a ' collate utf8_binary_rtrim = 'a', 'a' = 'a  ' collate utf8_binary_rtrim, 'a ' collate utf8_binary_rtrim != 'a'",
    "SELECT 'a ' collate utf8_binary_rtrim in ('b', 'a  '), 'a ' collate utf8_binary_rtrim between 'a  ' and 'a   '",
    "SELECT 'a' collate utf8_binary_rtrim < 'a ' collate utf8_binary_rtrim, 'a\t' collate utf8_binary_rtrim = 'a', ' a' collate utf8_binary_rtrim = 'a'",
    "SELECT 'a' collate utf8_binary_rtrim <=> null, null = 'a' collate utf8_binary_rtrim, 'a' collate utf8_binary_rtrim >= 'a    ', '  ' collate utf8_binary_rtrim = ''",
    "SELECT c, c = 'a    ', c <=> 'a', c < 'a\t', c in ('b', 'x'), c between 'a' and 'a ' FROM " + RTRIM,
    "SELECT c FROM " + RTRIM + " WHERE c = 'a' OR c > 'a\t '",
    "SELECT l.c, r.c FROM " + RTRIM + " l JOIN (SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b   ')) r ON l.c = r.c",
    "SELECT concat('a' collate utf8_lcase, 'b'), concat('a' collate utf8_lcase, 'it''s', 'b\\\\c'), reverse('ab' collate unicode)",
    "SELECT concat('a' collate utf8_binary, 'b' collate utf8_binary), 'a' collate utf8_lcase || 'b' || 'c' collate utf8_lcase",
    "SELECT concat(c, 'x'), concat(c, 'x' collate unicode), reverse(c), concat(reverse(c), c) FROM " + LCASE,
    "SELECT array('a' collate utf8_lcase, 'b'), array('a' collate unicode, 'b')[0], array(array('a' collate unicode), array('b'))",
    "SELECT concat(array('a' collate utf8_lcase, 'b' collate utf8_lcase)), reverse(array('a' collate utf8_lcase, 'b' collate utf8_lcase))",
    "SELECT isnull('a' collate utf8_lcase), 'a' collate utf8_lcase is not null, c is null FROM " + RTRIM,
    "SELECT c FROM " + BINARY + " ORDER BY c",
    "SELECT c FROM " + BINARY + " ORDER BY c DESC NULLS LAST",
    "SELECT c, count(*) FROM " + BINARY + " GROUP BY c ORDER BY c",
    "SELECT DISTINCT c FROM " + BINARY + " ORDER BY 1",
    "SELECT c FROM (SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b '), ('a  '), ('B'), ('c'), (NULL)) ORDER BY c",
    "SELECT c FROM (SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b '), ('a  '), ('B'), ('c'), (NULL)) ORDER BY 1 DESC",
    "SELECT col1 FROM VALUES ('b '), ('a  '), ('b'), ('a') ORDER BY col1 collate utf8_binary_rtrim, col1 DESC",
    "SELECT col1 collate utf8_lcase FROM VALUES ('aaa'), ('AAA') UNION ALL SELECT col1 collate utf8_lcase FROM VALUES ('aaa')",
    "SELECT * FROM VALUES ('a' collate utf8_lcase), ('B' collate utf8_lcase) AS t(x)",
    "SELECT (col1 collate utf8_binary) = 'a' FROM VALUES ('a'), ('b') GROUP BY col1 collate utf8_binary ORDER BY 1",
    "SELECT count(*) FROM VALUES ('a'), ('b') GROUP BY col1 collate utf8_binary HAVING (col1 collate utf8_binary) = 'a'",
    "SELECT col1 = 'a ' collate utf8_binary_rtrim FROM VALUES ('a') GROUP BY col1",
    "SELECT 'a' collate utf8_binary_rtrim <> 'a ', c <> 'a  ', NOT (c = 'b') FROM " + RTRIM,
    "SELECT 'a' || 'b'::string collate utf8_lcase, 'a'::string::string collate utf8_lcase::string, (1::string) collate utf8_lcase",
    "SELECT typeof('a'::string collate utf8_lcase collate unicode), arr[0] collate utf8_lcase FROM (SELECT array('a') arr)",
    "SELECT collate('a', '`SYSTEM`.`BUILTIN`.`UTF8_LCASE`')",
    "SELECT s.a COLLATE utf8_lcase FROM (SELECT named_struct('a', 'x') AS s)",
    "SELECT t.s.a COLLATE utf8_lcase, s.n.b COLLATE utf8_lcase, m.k COLLATE utf8_lcase, t.x COLLATE utf8_lcase FROM " + NESTED,
    "SELECT collate(s.a, 'utf8_lcase'), collation(s.a), s.a collate utf8_binary_rtrim = 'x ', named_struct('a', 'x').a COLLATE utf8_lcase FROM " + NESTED,
    "SELECT collation(col1) FROM VALUES ('a') GROUP BY col1",
    "SELECT collation(col1), count(*), collation(col1 collate utf8_binary_rtrim), collation(max(col1)), collation('x') FROM VALUES ('a'), ('a') GROUP BY col1",
    "SELECT count(*), collation('x') FROM VALUES ('a')",
    "SELECT collation(col1) FROM VALUES ('a'), ('b') GROUP BY col1 HAVING collation(col1) = 'SYSTEM.BUILTIN.UTF8_BINARY' ORDER BY collation(col1), col1",
    "SELECT count(*) FROM VALUES ('a'), ('a'), ('b') GROUP BY col1 collate utf8_binary ORDER BY (col1 collate utf8_binary) = 'a'",
    "SELECT count(*) FROM VALUES ('a'), ('a'), ('b') GROUP BY col1 collate utf8_binary ORDER BY (col1 collate utf8_binary) = 'a' DESC",
    "SELECT COLLATE('a', 'utf8_lcase'), COLLATE(col1, 'utf8_binary') = 'a' FROM VALUES ('a') GROUP BY COLLATE(col1, 'utf8_binary')",
]

# Condition, SQLSTATE and message parameters must match.
error_queries = [
    "SELECT 'aaa' collate UTF8_BS",
    "SELECT collate('a', 'UTF8_BINARY_LCASE')",
    "SELECT collate('a', 'UTF8_BINARY_RTRIM_RTRIM')",
    "SELECT 'a' COLLATE system.builtin2.UTF8_BINARY",
    "SELECT 'a' COLLATE builtin.UTF8_LCASE",
    "SELECT collate(1, 'UTF8_BS')",
    "SELECT collate('aaa', 'a', 'b')",
    "SELECT collate('aaa')",
    "SELECT collate()",
    "SELECT collate('abc', 123)",
    "SELECT collate('abc', cast(null as string))",
    "SELECT collate(col1, col1) FROM VALUES ('utf8_binary')",
    "SELECT collate(1, 'system.builtin.UTF8_BINARY')",
    "SELECT collation(1)",
    "SELECT collation(array('a'))",
    "SELECT 'a' collate utf8_binary = 'a' collate utf8_binary_rtrim",
    "SELECT COLLATE('a', 'UTF8_BINARY') = COLLATE('a', 'UNICODE')",
    "SELECT array('A', 'a' COLLATE UNICODE) == array('b' COLLATE UNICODE_CI_RTRIM)",
    "SELECT concat('a' collate utf8_lcase, 'b' collate unicode)",
    "SELECT 'a' collate utf8_lcase in ('b' collate unicode)",
    "SELECT map('a' COLLATE UTF8_LCASE, 'b', 'c' COLLATE UNICODE, 'c')",
    "SELECT map('a' COLLATE UTF8_LCASE, 'b', 'c')",
    "SELECT c = d FROM " + LCASE,
    "SELECT c < u FROM (SELECT collate(col1, 'utf8_binary_rtrim') AS c, collate(col1, 'unicode') AS u FROM VALUES ('a'))",
    "SELECT c IN (d, 'x') FROM " + LCASE,
    "SELECT * FROM VALUES ('a' COLLATE UTF8_LCASE), ('b' COLLATE UNICODE) AS T(c1)",
    "SELECT * FROM VALUES ('a' COLLATE UTF8_LCASE), ('b' COLLATE UNICODE)",
    "SELECT col1 collate utf8_lcase FROM VALUES ('a') EXCEPT SELECT col1 collate unicode_ci FROM VALUES ('a')",
    "SELECT col1 collate utf8_lcase FROM VALUES ('a') UNION ALL SELECT col1 collate unicode FROM VALUES ('a')",
    "SELECT col1 collate utf8_binary_rtrim FROM VALUES ('a') INTERSECT SELECT col1 collate utf8_binary FROM VALUES ('a')",
    "SELECT (col1 collate utf8_binary) = ('a ' collate utf8_binary_rtrim) FROM VALUES ('a') GROUP BY col1 collate utf8_binary",
    "SELECT count(*) FROM VALUES ('a') GROUP BY col1 collate utf8_binary HAVING (col1 collate utf8_binary) = ('a ' collate utf8_binary_rtrim)",
    "SELECT count(*) FROM VALUES ('a') GROUP BY col1 collate utf8_binary ORDER BY (col1 collate utf8_binary) = ('a ' collate utf8_binary_rtrim)",
    "SELECT c != d FROM " + LCASE,
    "SELECT c <> d FROM " + LCASE,
    "SELECT NOT (c = d) FROM " + LCASE,
    "SELECT contains('a' COLLATE UTF8_LCASE, 'b' COLLATE UNICODE, 'extra')",
    "SELECT startswith('a' COLLATE UTF8_LCASE, 'b' COLLATE UNICODE, 'extra')",
    "SELECT endswith('a' COLLATE UTF8_LCASE)",
    "SELECT contains('a' COLLATE UTF8_LCASE, 'b' COLLATE UNICODE)",
    "SELECT array_join(array('a' collate utf8_lcase), ',' collate unicode, 'x', 'y')",
    "SELECT array_join(array('a' collate utf8_lcase))",
    "SELECT array_join(array('a' collate utf8_lcase), ',' collate unicode, 'x')",
    "SELECT named_struct('k', 1)[collate('k', 'UTF8_LCASE')]",
    "SELECT named_struct('k', 1)[COLLATE('k', 'UTF8_LCASE')]",
    "SELECT collate(s.a, 'utf8_lcase') FROM (SELECT named_struct('a', 1) AS s)",
    "SELECT `$collated_literal`('a', 'UTF8_BINARY')",
    "SELECT `$COLLATED_LITERAL`('a', 'UTF8_LCASE')",
    "SELECT `$collation_key`('a' collate utf8_binary_rtrim)",
    "SELECT named_struct('k', 1)['k' collate utf8_binary]",
    "SELECT collate('a', '.UTF8_BINARY')",
    "SELECT collate('a', 'SYSTEM..UTF8_BINARY')",
    "SELECT collate('a', 'SYSTEM.BUILTIN.')",
    "SELECT collate('a', '`a`b')",
    "SELECT 'a'::int collate utf8_lcase",
    "SELECT * FROM (SELECT (SELECT 'x' FROM VALUES ('a' collate utf8_lcase), ('b' collate unicode) AS q(inner1)) FROM VALUES (1)) AS T(c1)",
]

# Spark answers these; goose-connect must refuse them as U-collation, never answer.
refused_queries = [
    "SELECT 'a' collate utf8_lcase = 'A'",
    "SELECT 'a' collate unicode_ci = 'A'",
    "SELECT 'a' collate en_US",
    "SELECT collate('a', 'utf8_bs')",
    "SELECT array('a ' collate utf8_binary_rtrim) = array('a')",
    "SELECT c FROM " + LCASE + " ORDER BY c",
    "SELECT c, count(*) FROM " + LCASE + " GROUP BY c",
    "SELECT c, count(*) FROM " + RTRIM + " GROUP BY c",
    "SELECT DISTINCT c FROM " + RTRIM,
    "SELECT max(c) FROM " + BINARY,
    "SELECT upper('a' collate utf8_lcase)",
    "SELECT coalesce('a' collate utf8_lcase, 'b')",
    "SELECT map('a' collate utf8_binary, 1)",
    "SELECT named_struct('x', 'a' collate utf8_lcase)",
    "SELECT concat('a' collate utf8_binary, 'b')",
    "SELECT array('a', 'b' collate utf8_binary)",
    "SELECT concat(c, d) FROM " + LCASE,
    "SELECT col1 collate utf8_binary FROM VALUES ('a') UNION ALL SELECT col1 FROM VALUES ('b')",
    "SELECT cast(1 as string collate utf8_binary) = cast('1 ' as string collate utf8_binary_rtrim) FROM VALUES ('a') GROUP BY cast(1 as string collate utf8_binary)",
    "SELECT named_struct('k' COLLATE UTF8_LCASE, 1)",
    "SELECT from_json('{}', 'MAP<STRING COLLATE UTF8_LCASE, INT>')",
    "SELECT concat('a' collate utf8_lcase, 1)",
    "SELECT * FROM " + RTRIM + " l NATURAL JOIN " + RTRIM + " r",
]

# The DataFrame API over UTF8_BINARY_RTRIM columns; `F` is the functions module of the session.
API_RTRIM = "SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b '), ('a  '), ('B'), ('a'), ('c')"
API_OTHER = "SELECT collate(col1, 'utf8_binary_rtrim') AS c FROM VALUES ('b   '), ('d')"
api_values = {
    "Column ==": lambda s, F: s.sql(API_RTRIM).select("c", (F.col("c") == "a ").alias("eq"), (F.col("c") != F.lit("b")).alias("ne")),
    "filter": lambda s, F: s.sql(API_RTRIM).filter(F.col("c") == F.lit("b")),
    "orderBy": lambda s, F: s.sql(API_OTHER).union(s.sql(API_OTHER.replace("'d'", "'D '"))).orderBy(F.col("c").desc()),
    "sort": lambda s, F: s.sql(API_OTHER).sort("c"),
    "join on a condition": lambda s, F: s.sql(API_RTRIM).alias("l").join(s.sql(API_OTHER).alias("r"), F.col("l.c") == F.col("r.c")).select("l.c", "r.c"),
}
api_refused = {
    "dropDuplicates": lambda s, F: s.sql(API_RTRIM).dropDuplicates(),
    "distinct": lambda s, F: s.sql(API_RTRIM).distinct(),
    "join(on=...)": lambda s, F: s.sql(API_RTRIM).join(s.sql(API_OTHER), on="c"),
}

def spark_error_info(query):
    try:
        spark.sql(query).collect()
    except Exception as exc:
        # A SparkException reaches classic PySpark as a bare Py4JJavaError.
        j = getattr(exc, "_origin", None) or getattr(exc, "java_exception", None)
        for _ in range(8):
            if j is None:
                break
            if hasattr(j, "getCondition") and j.getCondition():
                return {"condition": j.getCondition(), "sql_state": j.getSqlState(),
                        "parameters": dict(j.getMessageParameters())}
            j = j.getCause()
        raise AssertionError(f"Stock Spark 4.3.0 error without a condition for: {query}: {exc}")
    raise AssertionError(f"Stock Spark 4.3.0 unexpectedly succeeded for: {query}")

def goose_error_info(query, frame=None):
    try:
        (frame(session, ConnectFunctions) if frame else session.sql(query)).collect()
    except Exception as exc:
        info = runner.error(exc)
        info["parameters"] = dict(exc.getMessageParameters() or {})
        return info
    raise AssertionError(f"Goose unexpectedly succeeded for: {query}")

def check_values(q, frame=None):
    o_df = frame(spark, ClassicFunctions) if frame else spark.sql(q)
    # The JVM schema: PySpark prints an explicit UTF8_BINARY string as plain `string`.
    exp_fields = [(f.name(), f.dataType().simpleString(), f.nullable()) for f in o_df._jdf.schema().fields()]
    exp_rows = [tuple(r) for r in o_df.collect()]
    g_df = frame(session, ConnectFunctions) if frame else session.sql(q)
    got_fields = [(f.name, f.dataType.simpleString(), f.nullable) for f in g_df.schema.fields]
    assert got_fields == exp_fields, f"schema mismatch for {q}\n  got={got_fields}\n  exp={exp_fields}"
    got_rows = [tuple(r) for r in g_df.collect()]
    assert got_rows == exp_rows, f"values mismatch for {q}\n  got={got_rows}\n  exp={exp_rows}"

spark = (
    ClassicSparkSession.builder.master("local[1]")
    .appName("goose-collation-oracle")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("OFF")
runner.observe_explicit_utf8_binary()
session = ConnectSparkSession.builder.remote(sys.argv[1]).getOrCreate()

try:
    for q in value_queries:
        check_values(q)
    for q in error_queries:
        s_err, g_err = spark_error_info(q), goose_error_info(q)
        for key in ("condition", "sql_state", "parameters"):
            assert g_err[key] == s_err[key], f"{q} {key}: goose={g_err} spark={s_err}"
    for q in refused_queries:
        g_err = goose_error_info(q)
        assert g_err["rejection_id"] == "U-collation", f"{q}: goose={g_err}"
    for name, frame in api_values.items():
        check_values(name, frame)
    for name, frame in api_refused.items():
        assert frame(spark, ClassicFunctions).collect(), name
        g_err = goose_error_info(name, frame)
        assert g_err["rejection_id"] == "U-collation", f"{name}: goose={g_err}"
finally:
    session.stop()
    spark.stop()
"#;

    let remote_url = format!("sc://127.0.0.1:{}", addr.port());
    let output = tokio::task::spawn_blocking(move || {
        Command::new(&python)
            .env("TZ", "UTC")
            .args(["-c", script, &remote_url, golden_dir.to_str().unwrap()])
            .output()
            .expect("spawn python")
    })
    .await
    .expect("join python");

    // The server may already be gone; shutdown is then a no-op.
    let _ = tx.send(());
    srv_handle.await.expect("join server");

    assert!(
        output.status.success(),
        "PySpark collation parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
