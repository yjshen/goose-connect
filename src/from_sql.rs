//! Spark SQL text -> IR, via sqlparser-rs's SparkSqlDialect.

use std::cell::RefCell;

use sqlparser::ast as sql;
use sqlparser::dialect::{Dialect, SparkSqlDialect};
use sqlparser::keywords::Keyword as K;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Whitespace};
use tonic::Status;

use crate::errors::{
    SparkExceptionKind::{Analysis, Arithmetic, Parse, PlainAnalysis, SparkIllegalArgument},
    frontend, plain_arithmetic_status,
};
use crate::ir::{self, DataType, Expr, JoinKind, Literal, Node, Plan, SetOpKind, SortOrder, Statement};
use crate::ir::{FrameBound, WindowFrame, WindowSpec};

// SparkSqlDialect (sqlparser 0.64.0, pinned by Cargo.lock) plus Spark's
// optional CROSS JOIN constraint: Spark 4.3.0 accepts CROSS JOIN ... ON and
// ... USING (Step 0 probe). Every SparkSqlDialect override is delegated, and
// `dialect()` reports SparkSqlDialect so every `dialect_of!` check agrees.
#[derive(Debug)]
struct Spark;

fn collatable_type(parser: &mut Parser) -> Result<sql::DataType, sqlparser::parser::ParserError> {
    let data_type = parser.parse_data_type()?;
    if parser.parse_keyword(K::COLLATE) {
        return Ok(sql::DataType::Collate(Box::new(data_type), parser.parse_object_name(false)?));
    }
    Ok(data_type)
}

macro_rules! delegate {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        $(fn $name(&self, $($arg: $ty),*) -> $ret { SparkSqlDialect.$name($($arg),*) })*
    };
}

impl Dialect for Spark {
    fn dialect(&self) -> std::any::TypeId {
        std::any::TypeId::of::<SparkSqlDialect>()
    }

    delegate! {
        is_delimited_identifier_start(ch: char) -> bool;
        supports_string_literal_column_alias(explicit: bool) -> bool;
        supports_string_literal_table_alias(explicit: bool) -> bool;
        supports_comparison_in_between_low_bound() -> bool;
        identifier_quote_style(identifier: &str) -> Option<char>;
        is_identifier_start(ch: char) -> bool;
        is_identifier_part(ch: char) -> bool;
        supports_filter_during_aggregation() -> bool;
        supports_group_by_expr() -> bool;
        supports_group_by_with_modifier() -> bool;
        supports_lambda_functions() -> bool;
        supports_select_wildcard_except() -> bool;
        supports_struct_literal() -> bool;
        supports_nested_comments() -> bool;
        supports_create_table_using() -> bool;
        supports_long_type_as_bigint() -> bool;
        supports_values_as_table_factor() -> bool;
        supports_bang_not_operator() -> bool;
        supports_select_item_multi_column_alias() -> bool;
        supports_cte_without_as() -> bool;
        supports_map_literal_with_angle_brackets() -> bool;
        supports_pipe_operator() -> bool;
    }

    fn get_next_precedence(
        &self,
        parser: &Parser,
    ) -> Option<Result<u8, sqlparser::parser::ParserError>> {
        match parser.peek_token_ref().token {
            // Spark binds <<, >>, >>> looser than +/- (30) and tighter than & (23).
            Token::ShiftLeft | Token::ShiftRight => Some(Ok(25)),
            // A COLLATE after a postfix operator, `x :: STRING COLLATE <name>` above all:
            // sqlparser's own infix rule takes it once it has a precedence. See `expr_at`.
            Token::Word(ref w) if w.keyword == K::COLLATE => {
                Some(Ok(SparkSqlDialect.prec_value(sqlparser::dialect::Precedence::DoubleColon)))
            }
            _ => SparkSqlDialect.get_next_precedence(parser),
        }
    }

    // Spark's `dataType` rule takes `STRING COLLATE <name>`, which sqlparser reads only in a
    // struct field: CAST and TRY_CAST parse their target type here.
    fn parse_prefix(&self, parser: &mut Parser) -> Option<Result<sql::Expr, sqlparser::parser::ParserError>> {
        let kind = match &parser.peek_token_ref().token {
            Token::Word(w) if w.keyword == K::CAST => sql::CastKind::Cast,
            Token::Word(w) if w.keyword == K::TRY_CAST => sql::CastKind::TryCast,
            _ => return None,
        };
        if parser.peek_nth_token_ref(1).token != Token::LParen {
            return None;
        }
        Some((|| {
            parser.next_token();
            parser.expect_token(&Token::LParen)?;
            let expr = parser.parse_expr()?;
            parser.expect_keyword_is(K::AS)?;
            let data_type = collatable_type(parser)?;
            let format = parser.parse_optional_cast_format()?;
            parser.expect_token(&Token::RParen)?;
            Ok(sql::Expr::Cast { kind, expr: Box::new(expr), data_type, format })
        })())
    }

    fn parse_infix(
        &self,
        parser: &mut Parser,
        expr: &sql::Expr,
        precedence: u8,
    ) -> Option<Result<sql::Expr, sqlparser::parser::ParserError>> {
        match parser.peek_token_ref().token {
            Token::ShiftLeft => Some((|| {
                parser.next_token();
                let right = parser.parse_subexpr(25)?;
                Ok(sql::Expr::BinaryOp {
                    left: Box::new(expr.clone()),
                    op: sql::BinaryOperator::PGBitwiseShiftLeft,
                    right: Box::new(right),
                })
            })()),
            Token::ShiftRight => Some((|| {
                let is_unsigned = {
                    let t0 = parser.peek_token_ref();
                    let t1 = parser.peek_nth_token_ref(1);
                    t1.token == Token::Gt && t0.span.end == t1.span.start
                };
                parser.next_token();
                let op = if is_unsigned {
                    parser.next_token();
                    sql::BinaryOperator::Custom(">>>".into())
                } else {
                    sql::BinaryOperator::PGBitwiseShiftRight
                };
                let right = parser.parse_subexpr(25)?;
                Ok(sql::Expr::BinaryOp {
                    left: Box::new(expr.clone()),
                    op,
                    right: Box::new(right),
                })
            })()),
            _ => SparkSqlDialect.parse_infix(parser, expr, precedence),
        }
    }

    fn supports_cross_join_constraint(&self) -> bool {
        true
    }

    fn supports_interval_options(&self) -> bool {
        true
    }

    fn supports_data_type_collation(&self) -> bool {
        true
    }

    fn require_interval_qualifier(&self) -> bool {
        false
    }
}

fn syntax(e: impl std::fmt::Display) -> Status {
    Status::invalid_argument(format!("[PARSE_SYNTAX_ERROR] {e}"))
}

fn unsup(what: &str) -> Status {
    crate::unsupported("sql-clause", format!("sql {what}"))
}

// Catch syntax that SparkSqlDialect rejects or drops before it reaches the AST.
// Returns `true` if the token stream contained a SQL `INTERVAL` literal introduction.
fn check_tokens(p: &Parser) -> Result<bool, Status> {
    let mut previous: Option<&sqlparser::tokenizer::TokenWithSpan> = None;
    let mut after_call = false;
    let mut depth = 0usize;
    let mut offset_depth = None;
    let mut offset_clause = None;
    let mut has_interval = false;
    // 1 after a set operator, 2 after its ALL or DISTINCT quantifier.
    let mut set_quantifier = 0u8;
    let mut set_by: Option<(String, usize)> = None;
    // 1 after NATURAL, 2 after NATURAL CROSS.
    let mut natural_cross = 0u8;
    // 1 after IS, 2 after IS NOT, 3 after IS [NOT] NULL.
    let mut is_null_seq = 0u8;
    // 1 after IN, 2 after IN (.
    let mut in_empty_seq = 0u8;
    // Tracks whether whitespace appeared since the previous non-whitespace token,
    // plus the token before `previous` (for `.e3` detection).
    let mut saw_ws = false;
    let mut prev_prev: Option<&sqlparser::tokenizer::TokenWithSpan> = None;
    // Track angle-bracket nesting inside complex DDL/CAST types like `ARRAY<ARRAY<INT> >`
    // so spaced closing `> >` is not misdiagnosed as a malformed shift operator.
    let mut type_angle_depth: usize = 0;
    let mut expect_type_angle = false;
    for i in 0.. {
        let b = p.token_at(i);
        match &b.token {
            Token::Whitespace(Whitespace::MultiLineComment(text)) if text.starts_with('+') => {
                return Err(crate::unsupported("sql-hint", "SQL optimizer hint"));
            }
            Token::EOF => break,
            Token::Whitespace(_) => {
                saw_ws = true;
                continue;
            }
            _ => {}
        }
        let had_ws = std::mem::replace(&mut saw_ws, false);
        // Empty IN predicate: `x IN ()` / `x NOT IN ()`.
        if in_empty_seq == 2 && matches!(b.token, Token::RParen) {
            return Err(frontend(Parse, "INVALID_SQL_SYNTAX.EMPTY_IN_PREDICATE", []));
        }
        in_empty_seq = match (&b.token, in_empty_seq) {
            (Token::Word(w), _) if w.quote_style.is_none() && w.keyword == K::IN => 1,
            (Token::LParen, 1) => 2,
            _ => 0,
        };
        let in_type_angle = type_angle_depth > 0;
        // Malformed shift sequences (`> >`, `< <`, `> >>`, `<<<`, `>>>>`), `.e3`, and `GEO '...'`.
        if let Some(prev) = previous {
            match (&prev.token, had_ws, &b.token) {
                (Token::Gt, true, Token::Gt) if !in_type_angle => {
                    return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'>'".into(), String::new()]));
                }
                (Token::Lt, true, Token::Lt) if !in_type_angle => {
                    return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'<'".into(), String::new()]));
                }
                (Token::Gt, true, Token::ShiftRight) if !in_type_angle => {
                    return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'>>'".into(), String::new()]));
                }
                (Token::ShiftLeft, false, Token::Lt) if !in_type_angle => {
                    return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'<'".into(), String::new()]));
                }
                (Token::ShiftRight, false, Token::ShiftRight) if !in_type_angle => {
                    return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'>'".into(), String::new()]));
                }
                (Token::Period, false, Token::Word(w))
                    if w.quote_style.is_none()
                        && w.value.len() >= 2
                        && matches!(w.value.as_bytes()[0], b'e' | b'E')
                        && w.value[1..].bytes().all(|c| c.is_ascii_digit())
                        && !matches!(
                            prev_prev.map(|t| &t.token),
                            Some(Token::Word(pw))
                                if pw.quote_style.is_some()
                                    || !matches!(
                                        pw.keyword,
                                        K::SELECT
                                            | K::WHERE
                                            | K::HAVING
                                            | K::QUALIFY
                                            | K::AND
                                            | K::OR
                                            | K::NOT
                                            | K::ON
                                            | K::AS
                                            | K::BY
                                            | K::IN
                                            | K::IS
                                            | K::CASE
                                            | K::WHEN
                                            | K::THEN
                                            | K::ELSE
                                            | K::BETWEEN
                                            | K::LIKE
                                            | K::ILIKE
                                            | K::RLIKE
                                            | K::REGEXP
                                            | K::DIV
                                            | K::DISTINCT
                                            | K::ALL
                                            | K::RETURN
                                            | K::SET
                                    )
                        )
                        && !matches!(
                            prev_prev.map(|t| &t.token),
                            Some(Token::RParen | Token::RBracket | Token::Number(..))
                        ) =>
                {
                    return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'.'".into(), String::new()]));
                }
                (Token::Word(w), _, Token::SingleQuotedString(_))
                    if w.quote_style.is_none() && w.value.eq_ignore_ascii_case("GEO") =>
                {
                    return Err(frontend(
                        Parse,
                        "UNSUPPORTED_TYPED_LITERAL",
                        [
                            "\"GEO\"".into(),
                            "\"DATE\", \"TIMESTAMP_NTZ\", \"TIMESTAMP_LTZ\", \"TIMESTAMP\", \"INTERVAL\", \"X\", \"TIME\"".into(),
                        ],
                    ));
                }
                _ => {}
            }
        }
        match &b.token {
            Token::Word(w)
                if w.quote_style.is_none()
                    && (w.value.eq_ignore_ascii_case("ARRAY")
                        || w.value.eq_ignore_ascii_case("MAP")
                        || w.value.eq_ignore_ascii_case("STRUCT")) =>
            {
                expect_type_angle = true;
            }
            Token::Lt if expect_type_angle || type_angle_depth > 0 => {
                type_angle_depth += 1;
                expect_type_angle = false;
            }
            Token::Gt if type_angle_depth > 0 => {
                type_angle_depth -= 1;
                expect_type_angle = false;
            }
            Token::ShiftRight if type_angle_depth > 0 => {
                type_angle_depth = type_angle_depth.saturating_sub(2);
                expect_type_angle = false;
            }
            _ => {
                expect_type_angle = false;
            }
        }
        if is_null_seq == 3 && matches!(b.token, Token::DoubleColon) {
            return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", ["'::'".into(), String::new()]));
        }
        // Spark's `TIMESTAMP[(p)] WITH LOCAL TIME ZONE` type; the SQL parser has no such form.
        if let (Some(Token::Word(with)), Token::Word(local)) = (previous.map(|t| &t.token), &b.token)
            && with.quote_style.is_none()
            && with.keyword == K::WITH
            && local.quote_style.is_none()
            && local.value.eq_ignore_ascii_case("LOCAL")
        {
            let mut words = (i + 1..).map(|j| p.token_at(j)).filter(|t| !matches!(t.token, Token::Whitespace(_)));
            let mut next_is = |kw: &str| {
                matches!(words.next().map(|t| &t.token), Some(Token::Word(w)) if w.quote_style.is_none() && w.value.eq_ignore_ascii_case(kw))
            };
            if next_is("TIME") && next_is("ZONE") {
                return Err(crate::unsupported("sql-syntax", "TIMESTAMP WITH LOCAL TIME ZONE type"));
            }
        }
        is_null_seq = match &b.token {
            Token::Word(w) if w.quote_style.is_none() => match (is_null_seq, w.keyword) {
                (_, K::IS) => 1,
                (1, K::NOT) => 2,
                (1 | 2, K::NULL) => 3,
                _ => 0,
            },
            _ => 0,
        };
        // OFFSET can also be an unquoted column name.
        prev_prev = previous;
        let prior = previous.replace(b);
        // Spark's grammar has no BY NAME set quantifier; its parser fails at BY.
        if let Token::Word(w) = &b.token
            && w.quote_style.is_none()
        {
            if let Some((by, by_depth)) = set_by.take()
                && w.keyword == K::NAME
            {
                let hint = if by_depth > 0 { ": missing ')'".into() } else { String::new() };
                return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", [format!("'{by}'"), hint]));
            }
            let as_ident = match prior.map(|t| &t.token) {
                Some(Token::Period) => true,
                Some(Token::Word(pw)) => pw.quote_style.is_none() && pw.keyword == K::AS,
                _ => false,
            };
            // A relation name like `FROM natural CROSS JOIN ...` must not be
            // mistaken for the `NATURAL CROSS JOIN` join modifier.
            let after_table_intro = match prior.map(|t| &t.token) {
                None | Some(Token::Comma | Token::LParen) => true,
                Some(Token::Word(pw)) => {
                    pw.quote_style.is_none()
                        && matches!(
                            pw.keyword,
                            K::FROM | K::JOIN | K::SELECT | K::WHERE | K::ON | K::AND | K::OR | K::AS
                        )
                }
                _ => false,
            };
            if natural_cross == 2 && w.keyword == K::JOIN {
                return Err(frontend(
                    Parse,
                    "INCOMPATIBLE_JOIN_TYPES",
                    ["NATURAL".into(), "CROSS".into()],
                ));
            }
            natural_cross = match w.keyword {
                K::NATURAL if !as_ident && !after_table_intro => 1,
                K::CROSS if natural_cross == 1 => 2,
                _ => 0,
            };
            if set_quantifier > 0 && w.keyword == K::BY {
                set_by = Some((w.value.clone(), depth));
                set_quantifier = 0;
            } else {
                set_quantifier = match w.keyword {
                    K::UNION | K::INTERSECT | K::EXCEPT | K::MINUS if !as_ident => 1,
                    K::ALL | K::DISTINCT if set_quantifier == 1 => 2,
                    _ => 0,
                };
            }
        } else {
            set_quantifier = 0;
            set_by = None;
            natural_cross = 0;
        }
        if let Some(proven) = offset_clause
            && matches!(b.token, Token::Number(..) | Token::LParen | Token::Minus | Token::Plus)
        {
            offset_depth = Some((depth, proven));
        }
        // Only a completed expression or relation can precede the clause.
        // In particular SELECT offset+1 and q.offset-1 are identifiers.
        offset_clause = match (&b.token, prior.map(|t| &t.token)) {
            (Token::Word(w), Some(prev)) if w.keyword == K::OFFSET => match prev {
                Token::RParen | Token::Number(..) | Token::SingleQuotedString(_) => Some(true),
                Token::Word(w)
                    if matches!(w.keyword, K::SELECT | K::AS | K::BY | K::WHERE | K::AND | K::OR) =>
                {
                    None
                }
                // A keyword can introduce an expression containing a column
                // called offset. Do not claim a Spark parser error here.
                Token::Word(_) => Some(false),
                _ => None,
            },
            _ => None,
        };
        match &b.token {
            Token::LParen => depth += 1,
            Token::RParen => {
                if matches!(offset_depth, Some((d, _)) if d == depth) {
                    offset_depth = None;
                }
                depth = depth.saturating_sub(1);
            }
            Token::Word(w) if w.keyword == K::LIMIT => match offset_depth {
                Some((d, true)) if d == depth => return Err(syntax("LIMIT must precede OFFSET")),
                Some((d, false)) if d == depth => return Err(syntax("ambiguous OFFSET before LIMIT")),
                _ => {}
            },
            _ => {}
        }
        let Some(a) = prior else { continue };
        match (&a.token, &b.token) {
            (
                Token::Word(w),
                Token::SingleQuotedString(_)
                | Token::DoubleQuotedString(_)
                | Token::Number(..)
                | Token::Minus
                | Token::Plus,
            ) if w.keyword == K::INTERVAL => has_interval = true,
            (Token::Word(x), Token::Word(y)) => match (x.keyword, y.keyword) {
                (K::LIMIT, K::ALL) => return Err(crate::unsupported("limit-all", "sql LIMIT ALL")),
                (K::IGNORE, K::NULLS) if !after_call => {
                    return Err(crate::unsupported("ignore-nulls", "sql IGNORE NULLS inside arguments"));
                }
                _ => {}
            },
            _ => {}
        }
        after_call = matches!(a.token, Token::RParen);
    }
    Ok(has_interval)
}

fn keyword<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    let (first, rest) = s.split_once(char::is_whitespace).unwrap_or((s, ""));
    first.eq_ignore_ascii_case(word).then(|| rest.trim_start())
}

// SET takes raw text after the first '='. In particular, quotes belong to the value.
fn command(s: &str) -> Result<Option<Statement>, Status> {
    if let Some(rest) = keyword(s, "SET") {
        if rest.is_empty() || rest.eq_ignore_ascii_case("-v") {
            return Err(unsup("SET listing"));
        }
        if keyword(rest, "VAR").is_some() || keyword(rest, "VARIABLE").is_some() {
            return Err(unsup("SET VARIABLE"));
        }
        let (key, value) = match rest.split_once('=') {
            Some((k, v)) => (k.trim(), Some(v.trim().to_owned())),
            None => (rest, None),
        };
        if key.is_empty() || key.contains(char::is_whitespace) || rest.contains(';') {
            return Err(syntax("invalid SET statement"));
        }
        return Ok(Some(Statement::Set { key: key.into(), value }));
    }
    if let Some(rest) = keyword(s, "RESET") {
        if rest.contains([';', '=']) || rest.contains(char::is_whitespace) {
            return Err(syntax("invalid RESET key"));
        }
        return Ok(Some(Statement::Reset { key: (!rest.is_empty()).then(|| rest.into()) }));
    }
    if keyword(s, "CLEAR").is_some_and(|s| s.eq_ignore_ascii_case("CACHE")) {
        return Ok(Some(Statement::ClearCache));
    }
    if let Some(rest) = keyword(s, "CACHE")
        && let Some(rest) = keyword(keyword(rest, "LAZY").unwrap_or(rest), "TABLE")
    {
        let mut p = Parser::new(&Spark).try_with_sql(rest).map_err(syntax)?;
        check_tokens(&p)?;
        let name = object_name(&p.parse_object_name(false).map_err(syntax)?)?;
        if p.peek_token_ref().token == Token::EOF {
            return Ok(Some(Statement::CacheTable { name }));
        }
        // Let the statement parser handle CACHE TABLE ... AS <query>.
    }
    if let Some(rest) = keyword(s, "UNCACHE").and_then(|s| keyword(s, "TABLE")) {
        let after_if = keyword(rest, "IF").and_then(|s| keyword(s, "EXISTS"));
        let mut p = Parser::new(&Spark).try_with_sql(after_if.unwrap_or(rest)).map_err(syntax)?;
        check_tokens(&p)?;
        let name = p.parse_multipart_identifier().map_err(syntax)?.into_iter().map(|i| i.value).collect();
        return Ok(Some(Statement::UncacheTable { name, if_exists: after_if.is_some() }));
    }
    Ok(None)
}

thread_local! {
    static LIT_PREFIX: RefCell<String> = const { RefCell::new(String::new()) };
}

struct LitPrefixGuard {
    prev: String,
}

impl LitPrefixGuard {
    fn set(prefix: String) -> Self {
        let prev = LIT_PREFIX.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), prefix));
        Self { prev }
    }
}

impl Drop for LitPrefixGuard {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.prev);
        LIT_PREFIX.with(|cell| *cell.borrow_mut() = prev);
    }
}

/// Whether the tokens after `EXISTS (`, from non-whitespace position `start`, begin a query
/// rather than the argument list of the `exists` function.
fn exists_query(tokens: &[sqlparser::tokenizer::TokenWithSpan], non_ws: &[usize], start: usize) -> bool {
    use sqlparser::keywords::Keyword as K;
    let tok = |k: usize| non_ws.get(k).map(|&j| &tokens[j].token);
    let mut k = start;
    while tok(k) == Some(&Token::LParen) {
        k += 1;
    }
    match tok(k) {
        Some(Token::Word(w))
            if w.quote_style.is_none()
                && matches!(w.keyword, K::SELECT | K::WITH | K::VALUES | K::FROM | K::TABLE) => {}
        // An unterminated input is left to the parser.
        None => return true,
        Some(_) => return false,
    }
    if k == start {
        return true;
    }
    // `((SELECT ...) ...`: a parenthesized query, unless a `,` after its closing parenthesis
    // makes it the first argument, a scalar subquery.
    let mut depth = 0usize;
    for j in start.. {
        match tok(j) {
            Some(Token::LParen) => depth += 1,
            Some(Token::RParen) => {
                depth -= 1;
                if depth == 0 {
                    return tok(j + 1) != Some(&Token::Comma);
                }
            }
            None => break,
            _ => {}
        }
    }
    true
}

/// Whether the `ALL` at non-whitespace position `m`, inside the body of a lambda whose
/// parameter is named `all`, is still Spark's quantifier: after a set operator, `SELECT` or
/// `LIKE`, and in `f(ALL expr)`, where Spark's grammar prefers the quantifier whenever an
/// expression can follow.
fn all_quantifier(tokens: &[sqlparser::tokenizer::TokenWithSpan], non_ws: &[usize], m: usize) -> bool {
    use sqlparser::keywords::Keyword as K;
    let tok = |k: Option<usize>| k.and_then(|k| non_ws.get(k)).map(|&j| &tokens[j].token);
    let keyword = |t: Option<&Token>| match t {
        Some(Token::Word(w)) if w.quote_style.is_none() => Some(w.keyword),
        _ => None,
    };
    let (before, opener) = (tok(m.checked_sub(1)), tok(m.checked_sub(2)));
    if matches!(
        keyword(before),
        Some(K::UNION | K::INTERSECT | K::EXCEPT | K::MINUS | K::SELECT | K::LIKE | K::ILIKE)
    ) {
        return true;
    }
    let call = before == Some(&Token::LParen)
        && matches!(opener, Some(Token::Word(_)))
        && !matches!(keyword(opener), Some(K::IN | K::AND | K::OR | K::NOT | K::WHEN | K::THEN | K::ELSE));
    let next = tok(Some(m + 1));
    let continues_name = match next {
        None => true,
        Some(Token::Word(_)) => matches!(
            keyword(next),
            Some(K::IS | K::AND | K::OR | K::IN | K::LIKE | K::ILIKE | K::RLIKE | K::REGEXP | K::BETWEEN | K::DIV)
        ),
        Some(Token::Number(..) | Token::SingleQuotedString(_) | Token::DoubleQuotedString(_)) => false,
        Some(Token::LParen | Token::Minus | Token::Plus | Token::Tilde | Token::ExclamationMark) => false,
        // Any other punctuation is an operator or delimiter after a name.
        Some(_) => true,
    };
    call && !continues_name
}

fn is_interval_multi_unit(tok: &Token) -> Option<&str> {
    let Token::Word(w) = tok else { return None };
    if w.quote_style.is_some() {
        return None;
    }
    let s = w.value.as_str();
    match s.to_ascii_lowercase().as_str() {
        "nanosecond" | "nanoseconds" | "microsecond" | "microseconds" | "millisecond"
        | "milliseconds" | "second" | "seconds" | "minute" | "minutes" | "hour" | "hours"
        | "day" | "days" | "week" | "weeks" | "month" | "months" | "year" | "years" => Some(s),
        _ => None,
    }
}

fn is_interval_from_to_unit(tok: &Token) -> Option<&str> {
    let Token::Word(w) = tok else { return None };
    if w.quote_style.is_some() {
        return None;
    }
    let s = w.value.as_str();
    match s.to_ascii_lowercase().as_str() {
        "second" | "minute" | "hour" | "day" | "month" | "year" => Some(s),
        _ => None,
    }
}

fn is_kw_to(tok: &Token) -> bool {
    matches!(tok, Token::Word(w) if w.quote_style.is_none() && w.keyword == K::TO)
}

#[derive(Clone, Debug)]
enum RawIntervalVal {
    Str { neg: bool, raw: String, had_sign: bool, coalesced: bool },
    Num { raw: String, had_sign: bool, has_exp: bool },
}

fn span_text(
    src: &str,
    start: sqlparser::tokenizer::Location,
    end: sqlparser::tokenizer::Location,
) -> Option<&str> {
    let loc_to_byte = |loc: sqlparser::tokenizer::Location| -> Option<usize> {
        if loc.line == 0 || loc.column == 0 {
            return None;
        }
        let mut line = 1u64;
        let mut col = 1u64;
        for (byte_idx, ch) in src.char_indices() {
            if line == loc.line && col == loc.column {
                return Some(byte_idx);
            }
            if ch == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
        }
        if line == loc.line && col == loc.column {
            Some(src.len())
        } else {
            None
        }
    };
    let s = loc_to_byte(start)?;
    let e = loc_to_byte(end)?;
    src.get(s..e)
}

fn parse_raw_interval_value(
    tokens: &[sqlparser::tokenizer::TokenWithSpan],
    non_ws: &[usize],
    pos: usize,
) -> Option<(RawIntervalVal, usize)> {
    let tok0 = &tokens[*non_ws.get(pos)?].token;
    match tok0 {
        Token::SingleQuotedString(s) | Token::DoubleQuotedString(s) => {
            let mut raw = s.clone();
            let mut next = pos + 1;
            let mut coalesced = false;
            while let Some(&ti) = non_ws.get(next) {
                match &tokens[ti].token {
                    Token::SingleQuotedString(s2) | Token::DoubleQuotedString(s2) => {
                        raw.push_str(s2);
                        next += 1;
                        coalesced = true;
                    }
                    _ => break,
                }
            }
            Some((
                RawIntervalVal::Str { neg: false, raw, had_sign: false, coalesced },
                next,
            ))
        }
        Token::Number(n, false) => Some((
            RawIntervalVal::Num {
                has_exp: n.contains(['e', 'E']),
                raw: n.clone(),
                had_sign: false,
            },
            pos + 1,
        )),
        Token::Plus | Token::Minus => {
            let is_neg = matches!(tok0, Token::Minus);
            let tok1 = &tokens[*non_ws.get(pos + 1)?].token;
            match tok1 {
                Token::SingleQuotedString(s) | Token::DoubleQuotedString(s) => {
                    let mut raw = s.clone();
                    let mut next = pos + 2;
                    let mut coalesced = false;
                    while let Some(&ti) = non_ws.get(next) {
                        match &tokens[ti].token {
                            Token::SingleQuotedString(s2) | Token::DoubleQuotedString(s2) => {
                                raw.push_str(s2);
                                next += 1;
                                coalesced = true;
                            }
                            _ => break,
                        }
                    }
                    Some((
                        RawIntervalVal::Str { neg: is_neg, raw, had_sign: true, coalesced },
                        next,
                    ))
                }
                Token::Number(n, false) => {
                    // Spark's `intervalValue` grammar only accepts INTEGER_VALUE | DECIMAL_VALUE
                    // (no scientific notation). Rejecting signed exponents here lets legal binary
                    // expressions like `SELECT interval + 1E1 SECOND FROM t(interval)` and
                    // `SELECT INTERVAL 1 DAY + 1E1 SECOND` parse normally as addition.
                    if n.contains(['e', 'E']) {
                        return None;
                    }
                    let raw = if is_neg { format!("-{n}") } else { format!("+{n}") };
                    Some((
                        RawIntervalVal::Num {
                            has_exp: false,
                            raw,
                            had_sign: true,
                        },
                        pos + 2,
                    ))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn interval_err_unit_to_unit(err: crate::spark_kernels::IntervalParseErr) -> Status {
    use crate::spark_kernels::IntervalParseErr as E;
    match err {
        E::SparkIllegalArgument { condition, params } => frontend(Parse, condition, params),
        E::IllegalArgument(msg) => frontend(Parse, "_LEGACY_ERROR_TEMP_0063", [msg]),
        E::Overflow => {
            frontend(Arithmetic, "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION", [])
        }
        E::PlainArithmetic(msg) => plain_arithmetic_status(msg),
    }
}

fn interval_err_multi_unit(err: crate::spark_kernels::IntervalParseErr) -> Status {
    use crate::spark_kernels::IntervalParseErr as E;
    match err {
        E::SparkIllegalArgument { condition, params } => {
            frontend(SparkIllegalArgument, condition, params)
        }
        E::IllegalArgument(msg) => frontend(Parse, "_LEGACY_ERROR_TEMP_0062", [msg]),
        E::Overflow => {
            frontend(Arithmetic, "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION", [])
        }
        E::PlainArithmetic(msg) => plain_arithmetic_status(msg),
    }
}

fn construct_multi_units_literal(
    cal: crate::spark_kernels::CalendarInterval,
    units: &[&str],
    raw_source: impl FnOnce() -> String,
) -> Result<Literal, Status> {
    use ir::{DayTimeField as DT, YearMonthField as YM};
    let mut ym_min: Option<YM> = None;
    let mut ym_max: Option<YM> = None;
    let mut dt_min: Option<DT> = None;
    let mut dt_max: Option<DT> = None;
    for &unit in units {
        match unit {
            "year" => {
                ym_min = Some(ym_min.map_or(YM::Year, |v| v.min(YM::Year)));
                ym_max = Some(ym_max.map_or(YM::Year, |v| v.max(YM::Year)));
            }
            "month" => {
                ym_min = Some(ym_min.map_or(YM::Month, |v| v.min(YM::Month)));
                ym_max = Some(ym_max.map_or(YM::Month, |v| v.max(YM::Month)));
            }
            "week" | "day" => {
                dt_min = Some(dt_min.map_or(DT::Day, |v| v.min(DT::Day)));
                dt_max = Some(dt_max.map_or(DT::Day, |v| v.max(DT::Day)));
            }
            "hour" => {
                dt_min = Some(dt_min.map_or(DT::Hour, |v| v.min(DT::Hour)));
                dt_max = Some(dt_max.map_or(DT::Hour, |v| v.max(DT::Hour)));
            }
            "minute" => {
                dt_min = Some(dt_min.map_or(DT::Minute, |v| v.min(DT::Minute)));
                dt_max = Some(dt_max.map_or(DT::Minute, |v| v.max(DT::Minute)));
            }
            "second" | "millisecond" | "microsecond" => {
                dt_min = Some(dt_min.map_or(DT::Second, |v| v.min(DT::Second)));
                dt_max = Some(dt_max.map_or(DT::Second, |v| v.max(DT::Second)));
            }
            _ => {}
        }
    }
    if let (Some(ys), Some(ye)) = (ym_min, ym_max) {
        if dt_min.is_some() || cal.days != 0 || cal.micros != 0 {
            return Err(frontend(Parse, "_LEGACY_ERROR_TEMP_0029", [raw_source()]));
        }
        Ok(Literal::YearMonthInterval { months: cal.months, start: ys, end: ye })
    } else if let (Some(ds), Some(de)) = (dt_min, dt_max) {
        if cal.months != 0 {
            return Err(frontend(Parse, "_LEGACY_ERROR_TEMP_0029", [raw_source()]));
        }
        let micros = crate::spark_kernels::get_duration_micros(cal)
            .map_err(interval_err_multi_unit)?;
        Ok(Literal::DayTimeInterval { micros, start: ds, end: de })
    } else {
        Err(frontend(Parse, "INVALID_TYPED_LITERAL", ["\"INTERVAL\"".into(), raw_source()]))
    }
}

struct ColonToFollow {
    word: String,
    span: sqlparser::tokenizer::Span,
    at_end: bool,
}

fn rewrite_interval_tokens(
    normalized: &str,
    tokens: Vec<sqlparser::tokenizer::TokenWithSpan>,
    lit_prefix: &str,
) -> Result<(Vec<sqlparser::tokenizer::TokenWithSpan>, Vec<ColonToFollow>), Status> {
    use sqlparser::tokenizer::{TokenWithSpan, Word};

    let non_ws: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (!matches!(t.token, Token::Whitespace(_))).then_some(i))
        .collect();

    // Quick path when no unquoted INTERVAL keyword appears.
    if !non_ws.iter().any(|&idx| {
        matches!(
            &tokens[idx].token,
            Token::Word(w) if w.quote_style.is_none() && w.keyword == K::INTERVAL
        )
    }) {
        return Ok((tokens, Vec::new()));
    }

    let mut replacements: Vec<(usize, usize, Literal)> = Vec::new();
    let mut quote_interval_calls: Vec<usize> = Vec::new();
    let mut colon_to_follows: Vec<ColonToFollow> = Vec::new();
    let mut pos = 0usize;
    while pos < non_ws.len() {
        let idx = non_ws[pos];
        let is_interval = matches!(
            &tokens[idx].token,
            Token::Word(w) if w.quote_style.is_none() && w.keyword == K::INTERVAL
        );
        if !is_interval {
            pos += 1;
            continue;
        }
        // Skip data-type or field-access positions (`AS INTERVAL`, `:: INTERVAL`, `t.interval`).
        let is_field_access = pos > 0 && matches!(tokens[non_ws[pos - 1]].token, Token::Period);
        let is_as_cast = pos > 0
            && matches!(
                &tokens[non_ws[pos - 1]].token,
                Token::Word(w) if w.quote_style.is_none() && w.keyword == K::AS
            );
        let is_colon_cast = pos > 0 && matches!(tokens[non_ws[pos - 1]].token, Token::DoubleColon);
        if is_as_cast || is_colon_cast {
            // Spark SqlBaseParser.g4:1609-1611 & DataTypeAstBuilder.scala:456-479:
            // `fromYearMonth=(YEAR|MONTH) TO to=MONTH` and
            // `fromDayTime=(DAY|HOUR|MINUTE|SECOND) TO to=(HOUR|MINUTE|SECOND)`
            // parse in grammar and reject `end <= start` with UNSUPPORTED_FROM_TO_EXPRESSION.
            // Other `<from> TO ...` forms are grammar-invalid (`PARSE_SYNTAX_ERROR`, 42601),
            // except postfix `'1'::INTERVAL DAY TO` where `TO` is a column alias.
            if let Some(from_tok) = non_ws
                .get(pos + 1)
                .and_then(|&ti| is_interval_from_to_unit(&tokens[ti].token))
                && let Some(&to_kw_idx) = non_ws.get(pos + 2)
                && is_kw_to(&tokens[to_kw_idx].token)
            {
                let to_kw_raw = match &tokens[to_kw_idx].token {
                    Token::Word(w) => w.value.as_str(),
                    _ => "TO",
                };
                if let Some(to_tok) = non_ws
                    .get(pos + 3)
                    .and_then(|&ti| is_interval_from_to_unit(&tokens[ti].token))
                {
                    let from_low = from_tok.to_ascii_lowercase();
                    let to_low = to_tok.to_ascii_lowercase();
                    let valid_from_to = matches!(
                        (from_low.as_str(), to_low.as_str()),
                        ("year", "month")
                            | ("day", "hour" | "minute" | "second")
                            | ("hour", "minute" | "second")
                            | ("minute", "second")
                    );
                    let unsupported_from_to = matches!(
                        (from_low.as_str(), to_low.as_str()),
                        ("month", "month")
                            | ("hour", "hour")
                            | ("minute", "hour" | "minute")
                            | ("second", "hour" | "minute" | "second")
                    );
                    if unsupported_from_to {
                        return Err(frontend(
                            Parse,
                            "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
                            [String::new(), from_low, to_low],
                        ));
                    }
                    if !valid_from_to {
                        if is_colon_cast {
                            let at_end = pos + 4 == non_ws.len();
                            let hint = if at_end {
                                format!(": extra input '{to_tok}'")
                            } else {
                                String::new()
                            };
                            return Err(frontend(
                                Parse,
                                "PARSE_SYNTAX_ERROR",
                                [format!("'{to_tok}'"), hint],
                            ));
                        }
                        return Err(frontend(
                            Parse,
                            "PARSE_SYNTAX_ERROR",
                            [format!("'{to_kw_raw}'"), ": missing ')'".into()],
                        ));
                    }
                } else if is_as_cast {
                    // `CAST('1' AS INTERVAL DAY TO)` -> error="'TO'", hint=": extra input 'TO'"
                    // `CAST('1' AS INTERVAL DAY TO WEEK)` -> error="'TO'", hint=": missing ')'"
                    let next_is_rparen = non_ws
                        .get(pos + 3)
                        .is_some_and(|&ti| matches!(tokens[ti].token, Token::RParen));
                    let hint = if next_is_rparen {
                        format!(": extra input '{to_kw_raw}'")
                    } else {
                        ": missing ')'".into()
                    };
                    return Err(frontend(
                        Parse,
                        "PARSE_SYNTAX_ERROR",
                        [format!("'{to_kw_raw}'"), hint],
                    ));
                } else {
                    // Postfix `::INTERVAL <from> TO` where `TO` is NOT followed by one of the
                    // 6 standard interval unit words: `TO` is a non-reserved column alias
                    // (e.g. `SELECT '1'::INTERVAL DAY TO`, `SELECT '1'::INTERVAL MONTH TO WINDOW ...`,
                    // `SELECT '1'::INTERVAL SECOND TO MINUS SELECT ...`). Quote `TO` so sqlparser's
                    // `parse_data_type` stops after `<from>` and parses `TO` as the column alias.
                    // Record any unquoted following word so that ONLY if sqlparser later fails on
                    // that exact token (e.g. `'1'::INTERVAL DAY TO WEEK`), we emit Spark's
                    // structured `PARSE_SYNTAX_ERROR` (`42601`) without any keyword whitelist.
                    quote_interval_calls.push(to_kw_idx);
                    if let Some(&next_idx) = non_ws.get(pos + 3)
                        && let Token::Word(w) = &tokens[next_idx].token
                        && w.quote_style.is_none()
                    {
                        colon_to_follows.push(ColonToFollow {
                            word: w.value.clone(),
                            span: tokens[next_idx].span,
                            at_end: pos + 4 == non_ws.len(),
                        });
                    }
                }
            }
            pos += 1;
            continue;
        }
        if is_field_access {
            pos += 1;
            continue;
        }
        // Spark parses `INTERVAL (...)` as a routine call (`UNRESOLVED_ROUTINE`), not an interval literal.
        if non_ws
            .get(pos + 1)
            .is_some_and(|&ti| matches!(tokens[ti].token, Token::LParen))
        {
            quote_interval_calls.push(idx);
            pos += 1;
            continue;
        }

        let Some((val0, q)) = parse_raw_interval_value(&tokens, &non_ws, pos + 1) else {
            // If `INTERVAL` is followed by a binary operator (e.g. `interval + 1E1 SECOND`
            // where `interval` is a column reference), quote it so sqlparser does not
            // greedily enter `parse_interval()`.
            if non_ws.get(pos + 1).is_some_and(|&ti| {
                matches!(tokens[ti].token, Token::Plus | Token::Minus)
            }) {
                quote_interval_calls.push(idx);
            }
            pos += 1;
            continue;
        };

        let is_from_to_at = |p: usize| -> Option<(&str, &str)> {
            let from = is_interval_from_to_unit(&tokens[*non_ws.get(p)?].token)?;
            if !is_kw_to(&tokens[*non_ws.get(p + 1)?].token) {
                return None;
            }
            let to = is_interval_from_to_unit(&tokens[*non_ws.get(p + 2)?].token)?;
            Some((from, to))
        };

        // Case 1: Unit-to-unit (`INTERVAL <val> <from> TO <to>`).
        if let Some((from_raw, to_raw)) = is_from_to_at(q) {
            let end_pos = q + 3;
            // Check Spark `errorCapturingUnitToUnitInterval`: trailing unitToUnit or multiUnits.
            if let Some((_, next_q)) = parse_raw_interval_value(&tokens, &non_ws, end_pos)
                && (is_from_to_at(next_q).is_some()
                    || non_ws
                        .get(next_q)
                        .and_then(|&ti| is_interval_multi_unit(&tokens[ti].token))
                        .is_some())
            {
                return Err(frontend(Parse, "_LEGACY_ERROR_TEMP_0024", []));
            }
            if let RawIntervalVal::Num { raw, has_exp: true, .. } = &val0 {
                let tok_str = raw.trim_start_matches(['+', '-']);
                return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", [format!("'{tok_str}'"), String::new()]));
            }
            let RawIntervalVal::Str { neg, raw, .. } = val0 else {
                return Err(frontend(Parse, "_LEGACY_ERROR_TEMP_0027", []));
            };
            let effective = if neg {
                if let Some(rest) = raw.strip_prefix('-') {
                    rest.to_owned()
                } else {
                    format!("-{raw}")
                }
            } else {
                raw
            };
            let from_low = from_raw.to_ascii_lowercase();
            let to_low = to_raw.to_ascii_lowercase();
            use ir::{DayTimeField as DT, YearMonthField as YM};
            let lit = match (from_low.as_str(), to_low.as_str()) {
                ("year", "month") => {
                    let months = crate::spark_kernels::cast_string_to_ym_interval(
                        &effective,
                        crate::spark_kernels::KernelYmField::Year,
                        crate::spark_kernels::KernelYmField::Month,
                    )
                    .map_err(interval_err_unit_to_unit)?;
                    Literal::YearMonthInterval { months, start: YM::Year, end: YM::Month }
                }
                ("day", "hour")
                | ("day", "minute")
                | ("day", "second")
                | ("hour", "minute")
                | ("hour", "second")
                | ("minute", "second") => {
                    use crate::spark_kernels::KernelDtField as KDT;
                    let (sf, ksf) = match from_low.as_str() {
                        "day" => (DT::Day, KDT::Day),
                        "hour" => (DT::Hour, KDT::Hour),
                        "minute" => (DT::Minute, KDT::Minute),
                        _ => unreachable!(),
                    };
                    let (ef, kef) = match to_low.as_str() {
                        "hour" => (DT::Hour, KDT::Hour),
                        "minute" => (DT::Minute, KDT::Minute),
                        "second" => (DT::Second, KDT::Second),
                        _ => unreachable!(),
                    };
                    let micros =
                        crate::spark_kernels::cast_string_to_dt_interval(&effective, ksf, kef)
                            .map_err(interval_err_unit_to_unit)?;
                    Literal::DayTimeInterval { micros, start: sf, end: ef }
                }
                _ => {
                    return Err(frontend(
                        Parse,
                        "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
                        [effective, from_low, to_low],
                    ));
                }
            };
            replacements.push((non_ws[pos], non_ws[end_pos - 1], lit));
            pos = end_pos;
            continue;
        }

        // Case 2: Multi-unit (`INTERVAL (<val> <unit>)+`).
        if let Some(u0) = non_ws
            .get(q)
            .and_then(|&ti| is_interval_multi_unit(&tokens[ti].token))
        {
            let mut pairs: Vec<(RawIntervalVal, String)> = vec![(val0, u0.to_owned())];
            let mut cursor = q + 1;
            while let Some((v, next_q)) = parse_raw_interval_value(&tokens, &non_ws, cursor) {
                if is_from_to_at(next_q).is_some() {
                    return Err(frontend(Parse, "_LEGACY_ERROR_TEMP_0024", []));
                }
                if let Some(u) = non_ws
                    .get(next_q)
                    .and_then(|&ti| is_interval_multi_unit(&tokens[ti].token))
                {
                    pairs.push((v, u.to_owned()));
                    cursor = next_q + 1;
                } else {
                    break;
                }
            }
            let mut concat = String::new();
            for (v, u) in &pairs {
                let val_str = match v {
                    RawIntervalVal::Str { neg, raw, .. } => {
                        if raw.chars().any(char::is_alphabetic) {
                            return Err(frontend(Parse, "_LEGACY_ERROR_TEMP_0026", [raw.clone()]));
                        }
                        if *neg {
                            if let Some(rest) = raw.strip_prefix('-') {
                                rest.to_owned()
                            } else {
                                format!("-{raw}")
                            }
                        } else {
                            raw.clone()
                        }
                    }
                    RawIntervalVal::Num { raw, has_exp, .. } => {
                        if *has_exp {
                            let tok_str = raw.trim_start_matches(['+', '-']);
                            return Err(frontend(
                                Parse,
                                "PARSE_SYNTAX_ERROR",
                                [format!("'{tok_str}'"), String::new()],
                            ));
                        }
                        raw.clone()
                    }
                };
                concat.push(' ');
                concat.push_str(&val_str);
                concat.push(' ');
                concat.push_str(u);
            }
            let (cal, parsed_units) = crate::spark_kernels::string_to_interval_with_units(&concat)
                .map_err(interval_err_multi_unit)?;
            let start_loc = tokens[non_ws[pos]].span.start;
            let end_loc = tokens[non_ws[cursor - 1]].span.end;
            let lit = construct_multi_units_literal(cal, &parsed_units, || {
                span_text(normalized, start_loc, end_loc)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("interval{concat}"))
            })?;
            replacements.push((non_ws[pos], non_ws[cursor - 1], lit));
            pos = cursor;
            continue;
        }

        // Case 3: Typed string constructor (`INTERVAL '<str>'` with no trailing unit).
        // Spark `SqlBaseParser.g4:1531,1997-2000` uses `singleStringLitWithoutMarker`,
        // which rejects adjacent string literal concatenation (e.g. `INTERVAL '1' ' day'`).
        // Both values and unit names come from `string_to_interval_with_units` on the same
        // `trim_all_ascii` input so trailing control chars (like DEL 0x7F) can never drop a unit.
        if let RawIntervalVal::Str { neg: false, raw, had_sign: false, coalesced: false } = val0 {
            let (cal, parsed_units) =
                crate::spark_kernels::string_to_interval_with_units(&raw).map_err(|_| {
                    frontend(
                        Parse,
                        "INVALID_TYPED_LITERAL",
                        ["\"INTERVAL\"".into(), format!("'{raw}'")],
                    )
                })?;
            let start_loc = tokens[non_ws[pos]].span.start;
            let end_loc = tokens[non_ws[q - 1]].span.end;
            let lit = construct_multi_units_literal(cal, &parsed_units, || {
                span_text(normalized, start_loc, end_loc)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("interval '{raw}'"))
            })?;
            replacements.push((non_ws[pos], non_ws[q - 1], lit));
            pos = q;
            continue;
        }

        // Case 4: Malformed interval syntax (`INTERVAL 1 fake_unit`, `INTERVAL '1' ' day'`).
        match val0 {
            RawIntervalVal::Num { raw, had_sign: false, has_exp: true } => {
                return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", [format!("'{raw}'"), String::new()]));
            }
            RawIntervalVal::Num { had_sign: false, .. }
            | RawIntervalVal::Str { had_sign: false, coalesced: true, .. } => {
                let near = non_ws
                    .get(q)
                    .map(|&ti| format!("'{}'", tokens[ti].token))
                    .unwrap_or_else(|| "end of input".into());
                return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", [near, String::new()]));
            }
            _ => {
                // `interval - 1`, `interval + '1'`, `interval - '1'` without a following unit
                // are column references named `interval` with binary `+`/`-` (Spark SqlBaseParser.g4:1556-1579).
                quote_interval_calls.push(idx);
                pos += 1;
            }
        }
    }

    if replacements.is_empty() && quote_interval_calls.is_empty() {
        return Ok((tokens, colon_to_follows));
    }

    let mut tokens = tokens;
    for idx in quote_interval_calls {
        if let Token::Word(w) = &mut tokens[idx].token {
            w.quote_style = Some('`');
            w.keyword = K::NoKeyword;
        }
    }
    if replacements.is_empty() {
        return Ok((tokens, colon_to_follows));
    }

    let mut out = Vec::with_capacity(tokens.len() + replacements.len() * 4);
    let mut rep_idx = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if rep_idx < replacements.len() && i == replacements[rep_idx].0 {
            let (start_i, end_i, ref lit) = replacements[rep_idx];
            let span = tokens[start_i].span;
            let (fn_name, arg_str) = match lit {
                Literal::YearMonthInterval { months, start, end } => (
                    format!("{lit_prefix}ym$"),
                    format!("{months},{},{}", *start as u8, *end as u8),
                ),
                Literal::DayTimeInterval { micros, start, end } => (
                    format!("{lit_prefix}dt$"),
                    format!("{micros},{},{}", *start as u8, *end as u8),
                ),
                _ => unreachable!(),
            };
            out.push(TokenWithSpan::new(
                Token::Word(Word {
                    value: fn_name,
                    quote_style: Some('`'),
                    keyword: K::NoKeyword,
                }),
                span,
            ));
            out.push(TokenWithSpan::new(Token::LParen, span));
            out.push(TokenWithSpan::new(Token::SingleQuotedString(arg_str), span));
            out.push(TokenWithSpan::new(Token::RParen, span));
            i = end_i + 1;
            rep_idx += 1;
        } else {
            out.push(tokens[i].clone());
            i += 1;
        }
    }
    Ok((out, colon_to_follows))
}

fn map_colon_to_parse_err(
    p: &Parser<'_>,
    follows: &[ColonToFollow],
    err: sqlparser::parser::ParserError,
) -> Status {
    let peek_span = p.peek_token_ref().span;
    if let Some(m) = follows.iter().find(|m| m.span == peek_span) {
        let hint = if m.at_end { format!(": extra input '{}'", m.word) } else { String::new() };
        return frontend(Parse, "PARSE_SYNTAX_ERROR", [format!("'{}'", m.word), hint]);
    }
    syntax(err)
}

fn spark_parser(
    normalized: &str,
    lit_prefix: &str,
) -> Result<(Parser<'static>, Vec<ColonToFollow>), Status> {
    let mut tokens = sqlparser::tokenizer::Tokenizer::new(&Spark, normalized)
        .tokenize_with_location()
        .map_err(syntax)?;
    // Disambiguate `all.col` / `all .col` (table alias `all` followed by `.`) from the
    // `ALL` keyword/quantifier anywhere in a query (`SELECT all.e3`, `SELECT 1, all.e3`,
    // `SELECT all .e3`, etc.).
    let non_ws: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (!matches!(t.token, Token::Whitespace(_))).then_some(i))
        .collect();
    for win in non_ws.windows(2) {
        let [i0, i1] = [win[0], win[1]];
        let is_all = matches!(
            &tokens[i0].token,
            Token::Word(w) if w.quote_style.is_none() && w.keyword == K::ALL
        );
        let is_dot = matches!(tokens[i1].token, Token::Period);
        if is_all && is_dot
            && let Token::Word(w) = &mut tokens[i0].token
        {
            w.quote_style = Some('`');
            w.keyword = K::NoKeyword;
        }
    }
    let word = |t: &Token, k: K| matches!(t, Token::Word(w) if w.quote_style.is_none() && w.keyword == k);
    let unkeyword = |t: &mut Token, quote: Option<char>| {
        if let Token::Word(w) = t {
            w.quote_style = quote;
            w.keyword = K::NoKeyword;
        }
    };
    let at = |tokens: &[sqlparser::tokenizer::TokenWithSpan], k: usize| non_ws.get(k).map(|&j| tokens[j].token.clone());
    for (n, &i) in non_ws.iter().enumerate() {
        // `exists(array, x -> ...)` is a function call unless the parentheses hold a query.
        if word(&tokens[i].token, K::EXISTS)
            && at(&tokens, n + 1) == Some(Token::LParen)
            && !exists_query(&tokens, &non_ws, n + 2)
        {
            unkeyword(&mut tokens[i].token, None);
        }
        // `all -> all * all`: a lambda parameter named `all` is an identifier throughout
        // the lambda, which ends at the first `,` or `)` outside its own parentheses.
        if tokens[i].token != Token::Arrow || n == 0 {
            continue;
        }
        let mut first = n - 1;
        if at(&tokens, first) == Some(Token::RParen) {
            while first > 0 && at(&tokens, first) != Some(Token::LParen) {
                first -= 1;
            }
        }
        if !non_ws[first..n].iter().any(|&j| word(&tokens[j].token, K::ALL)) {
            continue;
        }
        let mut depth = 0usize;
        for (m, &j) in non_ws.iter().enumerate().skip(first) {
            let body = j > i;
            match &tokens[j].token {
                Token::LParen | Token::LBracket if body => depth += 1,
                Token::Comma if body && depth == 0 => break,
                Token::RParen | Token::RBracket if body => match depth.checked_sub(1) {
                    Some(d) => depth = d,
                    None => break,
                },
                t if word(t, K::ALL) && !(body && all_quantifier(&tokens, &non_ws, m)) => {
                    unkeyword(&mut tokens[j].token, Some('`'));
                }
                _ => {}
            }
        }
    }
    let (tokens, colon_to_follows) = rewrite_interval_tokens(normalized, tokens, lit_prefix)?;
    Ok((Parser::new(&Spark).with_tokens_with_locations(tokens), colon_to_follows))
}

pub fn parse_statement(sql: &str) -> Result<Statement, Status> {
    use sql::{ObjectType as O, Statement as S};

    let sql = sql.trim_start().trim_end_matches(|c: char| c == ';' || c.is_whitespace());
    if let Some(stmt) = command(sql)? {
        return Ok(stmt);
    }
    let (normalized, lit_prefix) = spark_strings(sql)?;
    let (mut p, colon_to_follows) = spark_parser(&normalized, &lit_prefix)?;
    let _lit_guard = LitPrefixGuard::set(lit_prefix);
    let _has_interval = check_tokens(&p)?;
    while p.consume_token(&Token::SemiColon) {}
    // sqlparser consumes GLOBAL but does not retain it on CreateView.
    let prefix = p.peek_tokens_ref::<4>().map(|t| match &t.token {
        Token::Word(w) => w.keyword,
        _ => K::NoKeyword,
    });
    // TABLE takes a catalog identifier. The read slice cannot establish
    // existence through its table-valued function registry.
    if prefix[0] == K::TABLE {
        return Err(crate::unsupported("source", "TABLE requires catalog lookup"));
    }
    let global = matches!(prefix, [K::CREATE, K::GLOBAL, ..] | [K::CREATE, K::OR, K::REPLACE, K::GLOBAL]);
    // The Spark dialect doesn't accept TEMPORARY here. The IR has one
    // DropFunction/DropView variant for both forms, so parse the usual tail.
    let stmt = if matches!(prefix, [K::DROP, K::TEMPORARY, K::FUNCTION, _]) {
        p.expect_keywords(&[K::DROP, K::TEMPORARY]).map_err(syntax)?;
        p.parse_drop()
    } else {
        p.parse_statement()
    };
    let stmt = stmt.map_err(|e| map_colon_to_parse_err(&p, &colon_to_follows, e))?;
    while p.consume_token(&Token::SemiColon) {}
    p.expect_token(&Token::EOF).map_err(|e| map_colon_to_parse_err(&p, &colon_to_follows, e))?;
    Ok(match &stmt {
        S::Query(q) => Statement::Query(query(q)?),
        S::CreateTable(t) if t.query.is_some() => {
            return Err(crate::unsupported("ctas", "CREATE TABLE AS SELECT"));
        }
        S::CreateView(v) if v.temporary => {
            if !v.columns.is_empty() {
                return Err(unsup("temporary view column list"));
            }
            if v.if_not_exists && v.or_replace {
                return Err(frontend(
                    Parse,
                    "CREATE_VIEW_WITH_IF_NOT_EXISTS_AND_REPLACE",
                    [v.name.to_string()],
                ));
            }
            if v.if_not_exists {
                return Err(crate::unsupported("sql-syntax", "CREATE TEMPORARY VIEW IF NOT EXISTS"));
            }
            Statement::CreateTempView {
                name: object_name(&v.name)?,
                global,
                replace: v.or_replace,
                if_not_exists: false,
                query: query(&v.query)?,
            }
        }
        S::Drop { object_type, if_exists, names, .. } if names.len() == 1 => {
            let name = object_name(&names[0])?;
            let if_exists = *if_exists;
            match object_type {
                O::View => Statement::DropView { name, if_exists },
                O::Table => Statement::DropTable { name, if_exists },
                O::Database | O::Schema => Statement::DropDatabase { name, if_exists },
                _ => return Err(crate::unsupported("drop", format!("DROP {object_type}"))),
            }
        }
        S::DropFunction(f) if f.func_desc.len() == 1 => {
            Statement::DropFunction { name: object_name(&f.func_desc[0].name)?, if_exists: f.if_exists }
        }
        _ => return Err(crate::unsupported("statement", "unmodeled SQL statement")),
    })
}

pub fn parse_query(sql: &str) -> Result<Plan, Status> {
    match parse_statement(sql)? {
        Statement::Query(p) => Ok(p),
        _ => Err(crate::unsupported("command", "SQL command supplied as a read relation")),
    }
}

#[allow(dead_code, reason = "Connect expression parsing is not wired up yet")]
pub fn parse_expr(sql: &str) -> Result<Expr, Status> {
    let (normalized, lit_prefix) = spark_strings(sql)?;
    let (mut p, colon_to_follows) = spark_parser(&normalized, &lit_prefix)?;
    let _lit_guard = LitPrefixGuard::set(lit_prefix);
    let _has_interval = check_tokens(&p)?;
    let item = p.parse_select_item().map_err(|e| map_colon_to_parse_err(&p, &colon_to_follows, e))?;
    p.expect_token(&Token::EOF).map_err(|e| map_colon_to_parse_err(&p, &colon_to_follows, e))?;
    select_item(&item, &[])
}

fn object_name(name: &sql::ObjectName) -> Result<Vec<String>, Status> {
    name.0
        .iter()
        .map(|p| p.as_ident().map(|i| i.value.clone()).ok_or_else(|| unsup("dynamic name")))
        .collect()
}

fn single_name(name: &sql::ObjectName) -> Result<String, Status> {
    match name.0.as_slice() {
        [sql::ObjectNamePart::Identifier(i)] => Ok(i.value.clone()),
        _ => Err(unsup("qualified name")),
    }
}

// --- queries -------------------------------------------------------------------------

fn query(q: &sql::Query) -> Result<Plan, Status> {
    if q.with.as_ref().is_some_and(|w| w.recursive) {
        return Err(unsup("WITH RECURSIVE"));
    }
    if q.fetch.is_some()
        || !q.locks.is_empty()
        || q.for_clause.is_some()
        || q.settings.is_some()
        || q.format_clause.is_some()
        || !q.pipe_operators.is_empty()
    {
        return Err(unsup("query modifier"));
    }
    let mut plan = set_expr(&q.body)?;
    if let Some(order) = &q.order_by {
        let sql::OrderByKind::Expressions(keys) = &order.kind else {
            return Err(unsup("ORDER BY ALL"));
        };
        let mut order = Vec::new();
        for key in keys {
            let item = sort_order(key, 0)?;
            order.push(item);
        }
        plan = Plan::new(Node::Sort { input: Box::new(plan), order, global: true, sql_ordinals: true });
    }
    if let Some(clause) = &q.limit_clause {
        let sql::LimitClause::LimitOffset { limit, offset, limit_by } = clause else {
            return Err(unsup("LIMIT offset, count"));
        };
        // queryOrganization (SqlBaseParser.g4:816-824) ends at the
        // offset expression. ANSI's trailing ROW/ROWS is not in this rule.
        if offset.as_ref().is_some_and(|o| o.rows != sql::OffsetRows::None) {
            return Err(syntax("ROW or ROWS after OFFSET"));
        }
        if !limit_by.is_empty() {
            return Err(unsup("LIMIT BY"));
        }
        plan = Plan::new(Node::Limit {
            input: Box::new(plan),
            limit: limit.as_ref().map(|e| limit_value(e, "LIMIT")).transpose()?,
            offset: offset.as_ref().map(|o| limit_value(&o.value, "OFFSET")).transpose()?,
        });
    }
    if let Some(with) = &q.with {
        let mut ctes = Vec::new();
        let mut names = std::collections::HashSet::new();
        for cte in &with.cte_tables {
            if !names.insert(cte.alias.name.value.to_lowercase()) {
                return Err(frontend(Parse, "DUPLICATED_CTE_NAMES", [cte.alias.name.value.clone()]));
            }
            if cte.from.is_some() || cte.materialized.is_some() {
                return Err(unsup("CTE modifier"));
            }
            let mut body = query(&cte.query)?;
            if !cte.alias.columns.is_empty() {
                body = alias(body, &cte.alias)?;
            }
            ctes.push((cte.alias.name.value.clone(), body));
        }
        plan = Plan::new(Node::WithCtes { input: Box::new(plan), ctes });
    }
    Ok(plan)
}

fn limit_value(e: &sql::Expr, name: &str) -> Result<i64, Status> {
    match expr(e)? {
        Expr::Literal(Literal::Int(n)) => Ok(n.into()),
        Expr::Literal(Literal::Long(v)) => Err(frontend(
            Analysis,
            "INVALID_LIMIT_LIKE_EXPRESSION.DATA_TYPE",
            [format!("{v}L"), name.into(), r#""BIGINT""#.into()],
        )),
        _ => Err(crate::unsupported("limit-expr", "sql non-integer LIMIT or OFFSET")),
    }
}

fn set_expr(mut body: &sql::SetExpr) -> Result<Plan, Status> {
    use sql::{SetExpr as S, SetOperator as O, SetQuantifier as Q};

    // sqlparser builds left-deep UNION chains without using the call stack.
    let mut ops = Vec::new();
    while let S::SetOperation { left, op, set_quantifier, right } = body {
        ops.push((op, set_quantifier, right));
        body = left;
    }
    let mut plan = match body {
        S::Select(s) => select(s)?,
        S::Query(q) => query(q)?,
        S::Values(v) => {
            let rows =
                v.rows.iter().map(|r| r.content.iter().map(expr).collect()).collect::<Result<_, _>>()?;
            Plan::new(Node::Values(rows))
        }
        _ => return Err(unsup("query body")),
    };
    for (op, quantifier, right) in ops.into_iter().rev() {
        plan = Plan::new(Node::SetOp {
            left: Box::new(plan),
            right: Box::new(set_expr(right)?),
            op: match op {
                O::Union => SetOpKind::Union,
                O::Intersect => SetOpKind::Intersect,
                O::Except | O::Minus => SetOpKind::Except,
            },
            all: match quantifier {
                Q::All => true,
                Q::None | Q::Distinct => false,
                // check_tokens rejects BY NAME before parsing.
                _ => return Err(unsup("set quantifier")),
            },
            by_name: false,
            allow_missing: false,
        });
    }
    Ok(plan)
}

fn select(s: &sql::Select) -> Result<Plan, Status> {
    let mut windows = Vec::new();
    for sql::NamedWindowDefinition(name, definition) in &s.named_window {
        let sql::NamedWindowExpr::WindowSpec(spec) = definition else {
            return Err(unsup("WINDOW reference in WINDOW definition"));
        };
        let key = name.value.to_ascii_lowercase();
        if windows.iter().any(|(n, _)| *n == key) {
            return Err(syntax(format!("duplicate window {name}")));
        }
        windows.push((key, window_spec(spec, 0)?));
    }
    if !s.cluster_by.is_empty() || !s.distribute_by.is_empty() || !s.sort_by.is_empty() {
        return Err(unsup("CLUSTER BY, DISTRIBUTE BY or SORT BY"));
    }
    if s.top.is_some()
        || s.into.is_some()
        || s.exclude.is_some()
        || s.prewhere.is_some()
        || !s.connect_by.is_empty()
    {
        return Err(unsup("SELECT modifier"));
    }
    // AstBuilder.visitFromClause folds `a, b JOIN c` as (a CROSS JOIN b) JOIN c:
    // each comma relation joins the prefix before its own JOIN clauses apply.
    let mut input = None;
    for table in &s.from {
        input = Some(Box::new(table_with_joins(table, input)?));
    }
    // AstBuilder visits the select list after FROM but before LATERAL VIEW and WHERE,
    // so parse errors surface in that order.
    let exprs = s.projection.iter().map(|item| select_item(item, &windows)).collect::<Result<Vec<_>, _>>()?;
    // WHERE or HAVING without FROM still has one input row.
    let one_row = || Plan::boxed(Node::Empty { one_row: true });
    for view in &s.lateral_views {
        input = Some(Plan::boxed(Node::LateralView {
            input: input.unwrap_or_else(one_row),
            generator: expr(&view.lateral_view)?,
            qualifier: single_name(&view.lateral_view_name)?,
            aliases: view.lateral_col_alias.iter().map(|a| a.value.clone()).collect(),
            outer: view.outer,
        }));
    }
    if let Some(cond) = &s.selection {
        input = Some(Plan::boxed(Node::Filter {
            input: input.unwrap_or_else(one_row),
            cond: expr_at(cond, 0, &windows)?,
        }));
    }

    let (group_by, group_by_all) = match &s.group_by {
        sql::GroupByExpr::All(_) => (Vec::new(), true),
        sql::GroupByExpr::Expressions(keys, mods) => {
            if let Some(modifier) = mods.first() {
                return Err(unsup(&format!("GROUP BY {modifier}")));
            }
            (keys.clone(), false)
        }
    };
    let mut plan = if !group_by_all && group_by.is_empty() && s.having.is_none() {
        Plan::new(Node::Project { input, exprs })
    } else {
        let group = group_by.iter().map(expr).collect::<Result<_, _>>()?;
        Plan::new(Node::Aggregate {
            input: input.unwrap_or_else(one_row),
            group,
            aggs: exprs,
            keep_group: false,
            having: s.having.as_ref().map(|e| expr_at(e, 0, &windows)).transpose()?,
            group_by_all,
        })
    };
    if let Some(qualify) = &s.qualify {
        plan = Plan::new(Node::Qualify {
            input: Box::new(plan),
            cond: expr_at(qualify, 0, &windows)?,
        });
    }
    match s.distinct {
        None | Some(sql::Distinct::All) => Ok(plan),
        Some(sql::Distinct::Distinct) => {
            Ok(Plan::new(Node::Distinct { input: Box::new(plan), columns: vec![] }))
        }
        Some(sql::Distinct::On(_)) => Err(unsup("DISTINCT ON")),
    }
}

fn table_with_joins(t: &sql::TableWithJoins, prefix: Option<Box<Plan>>) -> Result<Plan, Status> {
    use sql::{JoinConstraint as C, JoinOperator as J};

    let relation = table_factor(&t.relation)?;
    let mut left = match prefix {
        None => relation,
        Some(left) => Plan::new(Node::Join {
            left,
            right: Box::new(relation),
            kind: JoinKind::Cross,
            on: None,
            using: vec![],
            natural: false,
        }),
    };
    for join in &t.joins {
        if join.global {
            return Err(unsup("GLOBAL JOIN"));
        }
        let (kind, constraint) = match &join.join_operator {
            J::Join(c) | J::Inner(c) => (JoinKind::Inner, c),
            J::Left(c) | J::LeftOuter(c) => (JoinKind::LeftOuter, c),
            J::Right(c) | J::RightOuter(c) => (JoinKind::RightOuter, c),
            J::FullOuter(c) => (JoinKind::FullOuter, c),
            J::CrossJoin(c) => (JoinKind::Cross, c),
            J::Semi(c) | J::LeftSemi(c) => (JoinKind::LeftSemi, c),
            J::Anti(c) | J::LeftAnti(c) => (JoinKind::LeftAnti, c),
            _ => return Err(unsup("join type")),
        };
        let (on, using, natural) = match constraint {
            C::On(e) => (Some(expr(e)?), vec![], false),
            C::Using(names) => (None, names.iter().map(single_name).collect::<Result<_, _>>()?, false),
            C::Natural => {
                if kind == JoinKind::Cross {
                    return Err(frontend(
                        Parse,
                        "INCOMPATIBLE_JOIN_TYPES",
                        ["NATURAL".into(), "CROSS".into()],
                    ));
                }
                (None, vec![], true)
            }
            C::None => (None, vec![], false),
            C::UsingAlias(..) => return Err(unsup("USING alias")),
        };
        left = Plan::new(Node::Join {
            left: Box::new(left),
            right: Box::new(table_factor(&join.relation)?),
            kind,
            on,
            using,
            natural,
        });
    }
    Ok(left)
}

fn table_factor(t: &sql::TableFactor) -> Result<Plan, Status> {
    use sql::TableFactor as F;
    let (plan, a) = match t {
        F::Table { sample: Some(_), .. } | F::Derived { sample: Some(_), .. } => {
            return Err(crate::unsupported("sample", "sql TABLESAMPLE"));
        }
        F::Table {
            name,
            args,
            alias,
            with_hints,
            version,
            with_ordinality,
            partitions,
            json_path,
            index_directives,
            inheritance,
            ..
        } => {
            if !with_hints.is_empty()
                || version.is_some()
                || *with_ordinality
                || !partitions.is_empty()
                || json_path.is_some()
                || !index_directives.is_empty()
                || inheritance.is_some()
            {
                return Err(unsup("table modifier"));
            }
            let node = match args {
                None => {
                    if let [
                        sql::ObjectNamePart::Identifier(fmt),
                        sql::ObjectNamePart::Identifier(path),
                    ] = name.0.as_slice()
                        && fmt.value.eq_ignore_ascii_case("parquet")
                        && path.quote_style == Some('`')
                    {
                        Node::Files(std::sync::Arc::new(crate::ir::RawScan {
                            format: "parquet",
                            paths: vec![path.value.clone()],
                            options: std::collections::BTreeMap::new(),
                            schema: None,
                        }))
                    } else {
                        Node::Table { name: object_name(name)? }
                    }
                }
                Some(a) if a.settings.is_none() => Node::TableFunction {
                    name: single_name(name)?.to_ascii_lowercase(),
                    args: arguments(&a.args, 0, &[])?,
                },
                Some(_) => return Err(unsup("table function settings")),
            };
            (Plan::new(node), alias)
        }
        // AstBuilder.visitAliasedQuery names an unaliased subquery, so its
        // inner qualifiers never leak to the enclosing scope.
        F::Derived { lateral: false, subquery, alias: None, .. } => {
            return Ok(Plan::new(Node::Alias {
                input: Box::new(query(subquery)?),
                name: "__auto_generated_subquery_name".into(),
                columns: vec![],
            }));
        }
        F::Derived { lateral: false, subquery, alias, .. } => (query(subquery)?, alias),
        F::NestedJoin { table_with_joins: nested, alias } => (table_with_joins(nested, None)?, alias),
        F::Pivot { .. } | F::Unpivot { .. } => return Err(unsup("PIVOT or UNPIVOT")),
        F::Derived { lateral: true, .. } | F::Function { lateral: true, .. } => return Err(unsup("LATERAL")),
        _ => return Err(unsup("table factor")),
    };
    match a {
        Some(a) => alias(plan, a),
        None => Ok(plan),
    }
}

fn alias(input: Plan, a: &sql::TableAlias) -> Result<Plan, Status> {
    if a.at.is_some() || a.columns.iter().any(|c| c.data_type.is_some()) {
        return Err(unsup("table alias with typed columns or AT"));
    }
    Ok(Plan::new(Node::Alias {
        input: Box::new(input),
        name: a.name.value.clone(),
        columns: a.columns.iter().map(|c| c.name.value.clone()).collect(),
    }))
}

// --- expressions ---------------------------------------------------------------------

// The lambda function whose body the expression being converted belongs to.
#[derive(Clone, Copy, PartialEq)]
enum Body {
    None,
    /// An expression string in a Connect lambda: its names are columns.
    Connect,
    Sql,
}

thread_local! {
    static LAMBDA_BODY: std::cell::Cell<Body> = const { std::cell::Cell::new(Body::None) };
}

// Restores the flag when the body is done, including on unwind.
struct LambdaBodyGuard(Body);

impl LambdaBodyGuard {
    fn enter(body: Body) -> Self {
        Self(LAMBDA_BODY.replace(body))
    }
}

/// An expression string inside the body of a Connect lambda function.
pub fn parse_expr_in_lambda(sql: &str) -> Result<Expr, Status> {
    let _scope = LambdaBodyGuard::enter(Body::Connect);
    parse_expr(sql)
}

impl Drop for LambdaBodyGuard {
    fn drop(&mut self) {
        LAMBDA_BODY.set(self.0);
    }
}

// An operator or accessor chain is parsed and converted iteratively, but the analyzer
// walks a lambda body recursively: there each link counts as a level of nesting.
// Returns the depth of the innermost link, which every operand is converted below, so
// that parentheses around a part of the chain do not start the count again.
fn chain_in_lambda(depth: usize, links: usize) -> Result<usize, Status> {
    if LAMBDA_BODY.get() == Body::None {
        return Ok(depth);
    }
    if depth + links >= 64 {
        return Err(syntax("expression nesting limit exceeded"));
    }
    Ok(depth + links)
}

// Like Spark's `AstBuilder`, every name inside a lambda body is a potential lambda
// variable; the binder falls back to a column when no parameter matches.
fn column(name: Vec<String>) -> Expr {
    if LAMBDA_BODY.get() == Body::Sql { Expr::LambdaVar(name) } else { Expr::Column { name, plan_id: None } }
}

fn star(target: Option<&sql::ObjectName>) -> Result<Expr, Status> {
    Ok(Expr::Star { target: target.map(object_name).transpose()?, plan_id: None })
}

type Windows = [(String, WindowSpec)];

fn select_item(item: &sql::SelectItem, windows: &Windows) -> Result<Expr, Status> {
    use sql::{SelectItem as I, SelectItemQualifiedWildcardKind as W};
    let expr = |e| expr_at(e, 0, windows);
    match item {
        I::UnnamedExpr(e) => expr(e),
        I::ExprWithAlias { expr: e, alias } => {
            Ok(Expr::Alias { expr: Box::new(expr(e)?), name: alias.value.clone() })
        }
        I::ExprWithAliases { expr: e, aliases } => Ok(Expr::MultiAlias {
            expr: Box::new(expr(e)?),
            names: aliases.iter().map(|a| a.value.clone()).collect(),
        }),
        I::Wildcard(opts) | I::QualifiedWildcard(_, opts) if *opts != Default::default() => {
            Err(crate::unsupported("wildcard-modifier", "sql * EXCEPT or wildcard modifier"))
        }
        I::Wildcard(_) => star(None),
        I::QualifiedWildcard(W::ObjectName(name), _) => star(Some(name)),
        I::QualifiedWildcard(W::Expr(_), _) => Err(unsup("expression wildcard")),
    }
}

fn call(name: &str, args: Vec<Expr>) -> Expr {
    Expr::Function { name: name.into(), args, distinct: false, filter: None }
}

fn negate(e: Expr, negated: bool) -> Expr {
    if negated { call("not", vec![e]) } else { e }
}

fn arguments(args: &[sql::FunctionArg], depth: usize, windows: &Windows) -> Result<Vec<Expr>, Status> {
    use sql::{FunctionArg as A, FunctionArgExpr as E};
    args.iter()
        .map(|a| match a {
            A::Unnamed(E::Expr(e)) => expr_at(e, depth, windows),
            A::Unnamed(E::Wildcard) => star(None),
            A::Unnamed(E::QualifiedWildcard(name)) => star(Some(name)),
            A::Unnamed(E::WildcardWithOptions(_)) => Err(unsup("wildcard modifier")),
            A::Named { name, arg: E::Expr(e), operator: sql::FunctionArgOperator::RightArrow } => {
                Ok(Expr::NamedArg {
                    name: name.value.clone(),
                    value: Box::new(expr_at(e, depth, windows)?),
                })
            }
            _ => Err(crate::unsupported("named-arg", "named function argument")),
        })
        .collect()
}

fn sort_order(key: &sql::OrderByExpr, depth: usize) -> Result<SortOrder, Status> {
    if key.with_fill.is_some() || matches!(key.options.sort, Some(sql::OrderBySort::Using(_))) {
        return Err(unsup("ORDER BY modifier"));
    }
    Ok(SortOrder {
        expr: expr_at(&key.expr, depth, &[])?,
        desc: key.options.sort == Some(sql::OrderBySort::Desc),
        nulls_first: key.options.nulls_first,
    })
}

fn window_spec(s: &sql::WindowSpec, depth: usize) -> Result<WindowSpec, Status> {
    if s.window_name.is_some() {
        return Err(unsup("inherited window specification"));
    }
    Ok(WindowSpec {
        partition: s.partition_by.iter().map(|e| expr_at(e, depth, &[])).collect::<Result<_, _>>()?,
        order: s.order_by.iter().map(|key| sort_order(key, depth)).collect::<Result<_, _>>()?,
        frame: s.window_frame.as_ref().map(|f| window_frame(f, depth)).transpose()?,
    })
}

fn window_frame(f: &sql::WindowFrame, depth: usize) -> Result<WindowFrame, Status> {
    use sql::{WindowFrameBound as B, WindowFrameUnits as U};
    let range = match f.units {
        U::Groups => return Err(unsup("GROUPS window frame")),
        U::Range => true,
        U::Rows => false,
    };
    let bound = |b: &B, lower: bool| -> Result<FrameBound, Status> {
        Ok(match b {
            B::CurrentRow => FrameBound::CurrentRow,
            B::Preceding(None) if lower => FrameBound::Unbounded,
            B::Following(None) if !lower => FrameBound::Unbounded,
            B::Preceding(Some(e)) => FrameBound::offset(expr_at(e, depth, &[])?, true)?,
            B::Following(Some(e)) => FrameBound::offset(expr_at(e, depth, &[])?, false)?,
            _ => {
                let lo = f.start_bound.to_string();
                let hi = f.end_bound.as_ref().unwrap_or(&B::CurrentRow).to_string();
                return Err(frontend(
                    Analysis,
                    "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_INVALID_BOUND",
                    [format!("{} BETWEEN {lo} AND {hi}", f.units), hi, lo],
                ));
            }
        })
    };
    Ok(WindowFrame {
        range,
        lower: bound(&f.start_bound, true)?,
        upper: bound(f.end_bound.as_ref().unwrap_or(&B::CurrentRow), false)?,
    })
}

fn function(f: &sql::Function, depth: usize, windows: &Windows) -> Result<Expr, Status> {
    use sql::FunctionArguments as Args;
    if !f.within_group.is_empty() {
        return Err(unsup("WITHIN GROUP"));
    }
    if !matches!(f.parameters, Args::None) {
        return Err(unsup("function parameters"));
    }
    let (mut args, distinct) = match &f.args {
        Args::None => (vec![], false),
        Args::Subquery(_) => return Err(unsup("function subquery")),
        Args::List(list) if list.clauses.is_empty() => (
            arguments(&list.args, depth, windows)?,
            list.duplicate_treatment == Some(sql::DuplicateTreatment::Distinct),
        ),
        Args::List(_) => return Err(unsup("function argument clause")),
    };
    let name = single_name(&f.name)?;
    crate::analyze::check_routine(&name)?;
    let name = name.to_ascii_lowercase();
    if name == "interval" {
        return Err(frontend(
            PlainAnalysis,
            "UNRESOLVED_ROUTINE",
            ["`interval`".into(), "[`system`.`builtin`, `system`.`session`, `spark_catalog`.`default`]".into()],
        ));
    }
    if matches!(
        name.as_str(),
        "unary_plus" | "unary_minus" | "isunknown" | "isnotunknown" | "$isunknown" | "$isnotunknown"
    ) {
        return Err(frontend(
            Analysis,
            "UNRESOLVED_ROUTINE",
            [name, "[`system`.`builtin`, `system`.`session`, `spark_catalog`.`default`]".into()],
        ));
    }
    if let Some(treatment) = f.null_treatment
        && f.over.is_none()
    {
        if !matches!(name.as_str(), "first" | "last" | "first_value" | "last_value" | "any_value")
            || args.len() != 1
        {
            return Err(unsup("IGNORE or RESPECT NULLS on this aggregate"));
        }
        args.push(Expr::Literal(Literal::Boolean(treatment == sql::NullTreatment::IgnoreNulls)));
    }
    let filter = f.filter.as_ref().map(|e| expr_at(e, depth, windows).map(Box::new)).transpose()?;
    let function = Expr::Function { name, args, distinct, filter };
    let spec = match &f.over {
        None => return Ok(function),
        Some(sql::WindowType::WindowSpec(s)) => window_spec(s, depth)?,
        Some(sql::WindowType::NamedWindow(id)) => windows
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(&id.value))
            .ok_or_else(|| {
                frontend(
                    Analysis,
                    "MISSING_WINDOW_SPECIFICATION",
                    [id.to_string(), "https://spark.apache.org/docs/4.3.0".into()],
                )
            })?
            .1
            .clone(),
    };
    Ok(Expr::Window {
        function: Box::new(function),
        spec: Box::new(spec),
        ignore_nulls: f.null_treatment.map(|t| t == sql::NullTreatment::IgnoreNulls),
    })
}

fn binary(op: &sql::BinaryOperator) -> Result<&'static str, Status> {
    use sql::BinaryOperator as B;
    Ok(match op {
        B::Plus => "+",
        B::Minus => "-",
        B::Multiply => "*",
        B::Divide => "/",
        B::Modulo => "%",
        B::MyIntegerDivide => "div",
        B::Eq => "==",
        B::NotEq => "!=",
        B::Lt => "<",
        B::LtEq => "<=",
        B::Gt => ">",
        B::GtEq => ">=",
        B::Spaceship => "<=>",
        B::And => "and",
        B::Or => "or",
        B::StringConcat => "concat",
        B::PGBitwiseShiftLeft => "<<",
        B::PGBitwiseShiftRight => ">>",
        B::Custom(s) if s == ">>>" => ">>>",
        B::BitwiseAnd => "&",
        B::BitwiseOr => "|",
        B::BitwiseXor => "^",
        _ => return Err(crate::unsupported("binary-operator", format!("sql binary operator {op}"))),
    })
}

fn cast_target_type(data_type: &sql::DataType) -> Result<DataType, Status> {
    match data_type {
        sql::DataType::DoublePrecision => Ok(DataType::Double),
        sql::DataType::Bool => Ok(DataType::Boolean),
        sql::DataType::Timestamp(None, sql::TimezoneInfo::WithoutTimeZone) => {
            Ok(DataType::TimestampNtz)
        }
        sql::DataType::Timestamp(None, sql::TimezoneInfo::WithTimeZone) => Ok(DataType::Timestamp),
        // Spark's grammar collates only STRING, CHAR and VARCHAR; its syntax error for any
        // other type is not ported.
        sql::DataType::Collate(base, _) if !matches!(**base, sql::DataType::String(None)) => {
            Err(crate::unsupported("collation", "COLLATE on a type other than STRING"))
        }
        _ => ir::parse_ddl(&data_type.to_string()),
    }
}

fn expr(e: &sql::Expr) -> Result<Expr, Status> {
    expr_at(e, 0, &[])
}

fn expr_at(e: &sql::Expr, depth: usize, windows: &Windows) -> Result<Expr, Status> {
    use sql::{Expr as E, UnaryOperator as U};

    // Postfix chains such as repeated :: casts can exceed sqlparser's own
    // recursion limit because the parser builds them iteratively.
    if depth >= 64 {
        return Err(syntax("expression nesting limit exceeded"));
    }
    let expr = |e: &sql::Expr| expr_at(e, depth + 1, windows);
    Ok(match e {
        E::Identifier(i) if i.quote_style.is_none() && i.value.eq_ignore_ascii_case("current_user") => {
            return Err(crate::unsupported("function-name", "CURRENT_USER literal function"));
        }
        E::Identifier(i) => column(vec![i.value.clone()]),
        E::CompoundIdentifier(parts) => column(parts.iter().map(|i| i.value.clone()).collect()),
        E::Wildcard(_) => star(None)?,
        E::QualifiedWildcard(name, _) => star(Some(name))?,
        E::Value(v) => Expr::Literal(literal(&v.value)?),
        E::TypedString(s) => Expr::Literal(typed_literal(s)?),
        E::Nested(inner) => expr(inner)?,
        E::Array(a) => call("array", a.elem.iter().map(expr).collect::<Result<_, _>>()?),
        E::CompoundFieldAccess { root, access_chain } => {
            let depth = chain_in_lambda(depth, access_chain.len())?;
            let expr = |e: &sql::Expr| expr_at(e, depth + 1, windows);
            let mut value = expr(root)?;
            for access in access_chain {
                match access {
                    sql::AccessExpr::Subscript(sql::Subscript::Index { index }) => {
                        value = call("[]", vec![value, expr(index)?]);
                    }
                    sql::AccessExpr::Dot(sql::Expr::Identifier(ident)) => {
                        value = call("$dot", vec![value, Expr::Literal(Literal::String(ident.value.clone()))]);
                    }
                    _ => return Err(unsup("field access or slice")),
                }
            }
            value
        }
        E::BinaryOp { .. } => {
            // Walk left-associative chains iteratively without regrouping them.
            let mut head = e;
            let mut tail = Vec::new();
            while let E::BinaryOp { left, op, right } = head {
                tail.push((binary(op)?, right));
                head = left;
            }
            let depth = chain_in_lambda(depth, tail.len())?;
            let expr = |e: &sql::Expr| expr_at(e, depth + 1, windows);
            // Spark's valueExpression includes comparisons. sqlparser
            // puts them outside BETWEEN at equal precedence. Regroup only
            // the unparenthesized head, never across a Boolean connective.
            let mut value = if let E::Between { expr: x, low, high, negated } = head {
                let mut upper = expr(high)?;
                while matches!(tail.last(), Some(("==" | "!=" | "<" | "<=" | ">" | ">=" | "<=>", _))) {
                    let (name, right) = tail.pop().unwrap();
                    upper = call(name, vec![upper, expr(right)?]);
                }
                negate(call("between", vec![expr(x)?, expr(low)?, upper]), *negated)
            } else {
                expr(head)?
            };
            for (name, right) in tail.into_iter().rev() {
                value = call(name, vec![value, expr(right)?]);
            }
            value
        }
        E::UnaryOp { op, expr: child } => match op {
            U::Plus => call("unary_plus", vec![expr(child)?]),
            U::Minus => {
                // Spark's grammar folds `-` into a signed numeric literal (`primaryExpression`)
                // ahead of postfix `::` casts (`-10L :: interval second` => `CAST(-10L AS ...)`),
                // while parenthesized `-(10L :: ...)` and `-col :: ...` stay `unary_minus`.
                fn negate_numeric_or_colon_cast(
                    node: &sql::Expr,
                    depth: usize,
                ) -> Result<Option<Expr>, Status> {
                    if depth >= 64 {
                        return Err(syntax("expression nesting limit exceeded"));
                    }
                    if let Some((tag, raw)) = extract_suffixed_lit(node) {
                        return Ok(Some(Expr::Literal(parse_suffixed_literal(
                            tag,
                            &format!("-{raw}"),
                        )?)));
                    }
                    if let E::Value(v) = node {
                        if let sql::Value::Number(n, false) = &v.value {
                            return Ok(Some(Expr::Literal(number(&format!("-{n}"))?)));
                        }
                        if let sql::Value::Number(n, true) = &v.value {
                            return Ok(Some(Expr::Literal(parse_suffixed_literal(
                                "l",
                                &format!("-{n}"),
                            )?)));
                        }
                    }
                    if let E::Cast {
                        kind: sql::CastKind::DoubleColon,
                        expr: inner,
                        data_type,
                        format: None,
                    } = node
                    {
                        // visitCastByColon checks the target type before the operand.
                        let to = cast_target_type(data_type)?;
                        let Some(neg_inner) = negate_numeric_or_colon_cast(inner, depth + 1)? else {
                            return Ok(None);
                        };
                        return Ok(Some(Expr::Cast {
                            expr: Box::new(neg_inner),
                            to,
                            mode: ir::EvalMode::Unspecified,
                            keep_name: false,
                        }));
                    }
                    Ok(None)
                }
                if let Some(folded) = negate_numeric_or_colon_cast(child, depth + 1)? {
                    folded
                } else {
                    call("unary_minus", vec![expr(child)?])
                }
            }
            U::Not | U::BangNot => call("not", vec![expr(child)?]),
            U::BitwiseNot => call("~", vec![expr(child)?]),
            _ => return Err(unsup(&format!("unary operator {op}"))),
        },
        // booleanExpression allows exactly one trailing predicate.
        // Nested represents explicit parentheses and starts a new one.
        E::IsNull(x) | E::IsNotNull(x) | E::Between { expr: x, .. }
            if matches!(&**x, E::IsNull(_) | E::IsNotNull(_) | E::Between { .. } | E::In { .. }) =>
        {
            return Err(syntax("chained SQL predicates"));
        }
        E::IsNull(x) => call("isnull", vec![expr(x)?]),
        E::IsNotNull(x) => call("isnotnull", vec![expr(x)?]),
        E::IsTrue(x) => call("<=>", vec![expr(x)?, Expr::Literal(Literal::Boolean(true))]),
        E::IsNotTrue(x) => {
            call("not", vec![call("<=>", vec![expr(x)?, Expr::Literal(Literal::Boolean(true))])])
        }
        E::IsFalse(x) => call("<=>", vec![expr(x)?, Expr::Literal(Literal::Boolean(false))]),
        E::IsNotFalse(x) => {
            call("not", vec![call("<=>", vec![expr(x)?, Expr::Literal(Literal::Boolean(false))])])
        }
        E::IsUnknown(x) => call("$isunknown", vec![expr(x)?]),
        E::IsNotUnknown(x) => call("$isnotunknown", vec![expr(x)?]),
        E::IsDistinctFrom(x, y) | E::IsNotDistinctFrom(x, y) => {
            negate(call("<=>", vec![expr(x)?, expr(y)?]), matches!(e, E::IsDistinctFrom(..)))
        }
        E::In { expr: x, target, negated, .. } => {
            match target {
                sql::InTarget::List(items) => {
                    let mut args = vec![expr(x)?];
                    for item in items {
                        args.push(expr(item)?);
                    }
                    negate(call("in", args), *negated)
                }
                sql::InTarget::Subquery(q) => {
                    if matches!(x.as_ref(), sql::Expr::Tuple(_)) {
                        return Err(crate::unsupported("in-subquery", "multi-column IN subquery"));
                    }
                    Expr::InSubquery {
                        expr: Box::new(expr(x)?),
                        subquery: Box::new(query(q)?),
                        negated: *negated,
                    }
                }
                _ => return Err(unsup("IN target")),
            }
        }
        E::Between { expr: x, low, high, negated } => {
            negate(call("between", vec![expr(x)?, expr(low)?, expr(high)?]), *negated)
        }
        E::Like { expr: x, pattern, negated, any, escape_char } => {
            if *any {
                return Err(unsup("LIKE ANY"));
            }
            let mut args = vec![expr(x)?, expr(pattern)?];
            if let Some(esc) = escape_char {
                args.push(parse_sql_like_escape(esc)?);
            }
            negate(call("like", args), *negated)
        }
        E::ILike { expr: x, pattern, negated, any, escape_char } => {
            if *any {
                return Err(unsup("ILIKE ANY"));
            }
            let mut args = vec![expr(x)?, expr(pattern)?];
            if let Some(esc) = escape_char {
                args.push(parse_sql_like_escape(esc)?);
            }
            negate(call("ilike", args), *negated)
        }
        E::RLike { expr: x, pattern, negated, .. } => {
            negate(call("rlike", vec![expr(x)?, expr(pattern)?]), *negated)
        }
        E::Position { expr: sub, r#in } => call("locate", vec![expr(sub)?, expr(r#in)?]),
        E::Case { operand, conditions, else_result, .. } => {
            // Spark 4.3 CaseKeyWhen expands the key into each EqualTo.
            // Each syntactic copy gets its own occurrence during binding.
            let base = operand.as_deref().map(expr).transpose()?;
            let mut args = Vec::new();
            for branch in conditions {
                let cond = expr(&branch.condition)?;
                args.push(match &base {
                    Some(x) => call("==", vec![x.clone(), cond]),
                    None => cond,
                });
                args.push(expr(&branch.result)?);
            }
            if let Some(other) = else_result {
                args.push(expr(other)?);
            }
            call("when", args)
        }
        // Spark `visitCollate`: the name goes to `collate` as the multipart identifier it is.
        E::Collate { expr: x, collation } => {
            // Spark's `::` takes the COLLATE into a string target type; sqlparser reads the
            // collation of a cast, and parentheses around the cast stay an `E::Nested`.
            if let E::Cast { kind: sql::CastKind::DoubleColon, expr: inner, data_type, format: None } = &**x
                && matches!(
                    data_type,
                    sql::DataType::String(_)
                        | sql::DataType::Char(_)
                        | sql::DataType::Character(_)
                        | sql::DataType::Varchar(_)
                )
            {
                let target = sql::DataType::Collate(Box::new(data_type.clone()), collation.clone());
                return Ok(Expr::Cast {
                    expr: Box::new(expr(inner)?),
                    to: cast_target_type(&target)?,
                    mode: ir::EvalMode::Unspecified,
                    keep_name: false,
                });
            }
            let parts = collation
                .0
                .iter()
                .map(|p| p.as_ident().map(|i| format!("`{}`", i.value.replace('`', "``"))))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| unsup("collation name"))?;
            call("collate", vec![expr(x)?, Expr::Literal(Literal::String(parts.join(".")))])
        }
        E::Cast { kind, expr: x, data_type, format } => {
            if format.is_some() || *kind == sql::CastKind::SafeCast {
                return Err(unsup("CAST modifier"));
            }
            let to = cast_target_type(data_type)?;
            Expr::Cast {
                expr: Box::new(expr(x)?),
                to,
                mode: if *kind == sql::CastKind::TryCast {
                    ir::EvalMode::Try
                } else {
                    ir::EvalMode::Unspecified
                },
                keep_name: false,
            }
        }
        E::Function(f) => {
            if let Some(lit) = extract_interval_lit(e)? {
                Expr::Literal(lit)
            } else if let Some((tag, raw)) = extract_suffixed_lit(e) {
                Expr::Literal(parse_suffixed_literal(tag, raw)?)
            } else {
                function(f, depth + 1, windows)?
            }
        }
        // sqlparser gives these ordinary Spark calls their own AST nodes.
        E::Ceil { expr: x, field } | E::Floor { expr: x, field } => {
            let mut args = vec![expr(x)?];
            match field {
                sql::CeilFloorKind::DateTimeField(sql::DateTimeField::NoDateTime) => {}
                sql::CeilFloorKind::Scale(v) => args.push(Expr::Literal(literal(&v.value)?)),
                _ => return Err(unsup("CEIL or FLOOR with time unit")),
            }
            call(if matches!(e, E::Ceil { .. }) { "ceil" } else { "floor" }, args)
        }
        E::Substring { expr: x, substring_from: Some(start), substring_for, shorthand, special } => {
            let mut args = vec![expr(x)?, expr(start)?];
            if let Some(len) = substring_for {
                args.push(expr(len)?);
            }
            // Spark's parser builds Substring directly for the FROM form, which
            // then prints as substring even when spelled SUBSTR.
            call(if *shorthand && *special { "substr" } else { "substring" }, args)
        }
        E::Trim { expr: x, trim_where, trim_what, trim_characters: None } => {
            let func = match trim_where {
                Some(sql::TrimWhereField::Leading) => "ltrim",
                Some(sql::TrimWhereField::Trailing) => "rtrim",
                Some(sql::TrimWhereField::Both) | None => "trim",
            };
            let args = match trim_what {
                Some(what) => vec![expr(what)?, expr(x)?],
                None => vec![expr(x)?],
            };
            call(func, args)
        }
        E::Struct { values, fields } if fields.is_empty() => {
            let mut args = Vec::with_capacity(values.len());
            for v in values {
                match v {
                    sql::Expr::Named { expr: inner, name } => {
                        args.push(Expr::Alias {
                            expr: Box::new(expr(inner)?),
                            name: name.value.clone(),
                        });
                    }
                    other => args.push(expr(other)?),
                }
            }
            call("struct", args)
        }
        E::Lambda(l) => {
            // Spark writes one parameter bare and two or more in parentheses.
            let bare = matches!(l.params, sql::OneOrManyWithParens::One(_));
            if l.syntax != sql::LambdaSyntax::Arrow
                || bare != (l.params.len() == 1)
                || l.params.iter().any(|p| p.data_type.is_some())
            {
                return Err(syntax("unsupported lambda function syntax"));
            }
            let _scope = LambdaBodyGuard::enter(Body::Sql);
            Expr::Lambda {
                connect: false,
                params: l.params.iter().map(|p| p.name.value.clone()).collect(),
                body: Box::new(expr(&l.body)?),
            }
        }
        E::Exists { subquery, negated } => Expr::Exists {
            subquery: Box::new(query(subquery)?),
            negated: *negated,
        },
        E::Subquery(q) => Expr::ScalarSubquery(Box::new(query(q)?)),
        E::GroupingSets(_) => return Err(unsup("GROUPING SETS")),
        E::Cube(_) => return Err(unsup("CUBE")),
        E::Rollup(_) => return Err(unsup("ROLLUP")),
        E::Extract { field, expr: x, syntax: sql::ExtractSyntax::From } => {
            call("$extract", vec![Expr::Literal(Literal::String(field.to_string())), expr(x)?])
        }
        E::Interval(iv) => Expr::Interval(parse_interval_lit(iv)?),
        _ => return Err(crate::unsupported("sql-expr", "sql expression")),
    })
}

// --- literals ------------------------------------------------------------------------

/// Exact decimal magnitude check against `max_sig * 10^(max_exp - (max_sig.len() - 1))`,
/// matching Spark's `BigDecimal(raw)` comparison against `Float.MaxValue` / `Double.MaxValue`
/// without IEEE-754 rounding before the range check.
fn decimal_abs_within_max(raw: &str, max_sig: &str, max_exp: i64) -> Result<bool, Status> {
    let unsigned = raw
        .strip_prefix('-')
        .or_else(|| raw.strip_prefix('+'))
        .unwrap_or(raw);
    let (mantissa, exp_opt) = match unsigned.find(['e', 'E']) {
        Some(idx) => (&unsigned[..idx], Some(&unsigned[idx + 1..])),
        None => (unsigned, None),
    };
    let (whole, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut digits = String::with_capacity(whole.len() + frac.len());
    digits.push_str(whole);
    digits.push_str(frac);
    let Some(first_nz) = digits.bytes().position(|b| b != b'0') else {
        return Ok(true); // Exact zero is always in range.
    };
    let exp: i128 = match exp_opt {
        None => 0,
        Some(es) => match es.parse::<i64>() {
            Ok(v) => i128::from(v),
            Err(_) => {
                // Huge exponent: negative underflows to 0 (in range), positive overflows.
                return Ok(es.starts_with('-'));
            }
        },
    };
    let norm_exp = exp + (whole.len() as i128) - 1 - (first_nz as i128);
    let norm_sig = digits[first_nz..].trim_end_matches('0');
    Ok(match norm_exp.cmp(&i128::from(max_exp)) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => norm_sig <= max_sig,
    })
}

const MAX_FLOAT_SIG: &str = "34028234663852886";
const MAX_FLOAT_EXP: i64 = 38;
const MAX_DOUBLE_SIG: &str = "17976931348623157";
const MAX_DOUBLE_EXP: i64 = 308;

const MAX_INTERVAL_DAYS: i64 = 106_751_991; // i64::MAX / 86_400_000_000 (Spark DayTimeIntervalType)

fn parse_signed_i64(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = match s.as_bytes()[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mag: i128 = rest.parse().ok()?;
    let val = if neg { -mag } else { mag };
    i64::try_from(val).ok()
}

fn parse_year_month_range(s: &str) -> Option<i32> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = match s.as_bytes()[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let (ys, ms) = rest.split_once('-')?;
    if ys.is_empty()
        || ms.is_empty()
        || !ys.bytes().all(|b| b.is_ascii_digit())
        || !ms.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let years: i64 = ys.parse().ok()?;
    let months: i64 = ms.parse().ok()?;
    if months > 11 {
        return None;
    }
    let total = years.checked_mul(12)?.checked_add(months)?;
    let signed = if neg { total.checked_neg()? } else { total };
    i32::try_from(signed).ok()
}

/// Validates SQL `LIKE ... ESCAPE <stringLit>` per Spark `AstBuilder.scala:3899-3905`:
/// the escape string must have UTF-16 code-unit length 1 (`String.length == 1`).
fn parse_sql_like_escape(esc: &sql::Expr) -> Result<Expr, Status> {
    let e = expr(esc)?;
    match &e {
        Expr::Literal(Literal::String(s)) => {
            if s.encode_utf16().count() != 1 {
                let mut quoted = String::with_capacity(s.len() + 2);
                quoted.push('\'');
                for ch in s.chars() {
                    if ch == '\\' || ch == '\'' {
                        quoted.push('\\');
                    }
                    quoted.push(ch);
                }
                quoted.push('\'');
                return Err(frontend(Parse, "INVALID_ESC", [quoted]));
            }
            Ok(e)
        }
        _ => Err(syntax("ESCAPE requires a string literal")),
    }
}

fn parse_interval_lit(iv: &sql::Interval) -> Result<ir::IntervalKind, Status> {
    use ir::{IntervalKind, YearMonthUnit};
    use sql::DateTimeField as D;
    use std::borrow::Cow;

    let reject = || crate::unsupported("type", "sql INTERVAL");
    if iv.leading_precision.is_some() || iv.fractional_seconds_precision.is_some() {
        return Err(reject());
    }
    enum RawVal<'a> {
        Str(Cow<'a, str>),
        Int(i64),
    }
    let raw = match iv.value.as_ref() {
        sql::Expr::Value(v) => match &v.value {
            sql::Value::SingleQuotedString(s) | sql::Value::DoubleQuotedString(s) => {
                RawVal::Str(Cow::Borrowed(s))
            }
            sql::Value::Number(n, false) => RawVal::Int(parse_signed_i64(n).ok_or_else(reject)?),
            _ => return Err(reject()),
        },
        sql::Expr::UnaryOp { op, expr }
            if matches!(op, sql::UnaryOperator::Minus | sql::UnaryOperator::Plus) =>
        {
            match expr.as_ref() {
                sql::Expr::Value(v) => match &v.value {
                    sql::Value::Number(n, false) => {
                        let signed = if *op == sql::UnaryOperator::Minus {
                            format!("-{n}")
                        } else {
                            n.clone()
                        };
                        RawVal::Int(parse_signed_i64(&signed).ok_or_else(reject)?)
                    }
                    sql::Value::SingleQuotedString(s) | sql::Value::DoubleQuotedString(s) => {
                        if *op == sql::UnaryOperator::Minus {
                            // Spark AstBuilder.scala:5044-5049: negate string interval body.
                            let trimmed = s.trim();
                            let flipped = if let Some(rest) = trimmed.strip_prefix('-') {
                                rest.to_owned()
                            } else {
                                format!("-{trimmed}")
                            };
                            RawVal::Str(Cow::Owned(flipped))
                        } else {
                            RawVal::Str(Cow::Borrowed(s))
                        }
                    }
                    _ => return Err(reject()),
                },
                _ => return Err(reject()),
            }
        }
        _ => return Err(reject()),
    };
    let as_i64 = || match &raw {
        RawVal::Int(v) => Some(*v),
        RawVal::Str(s) => parse_signed_i64(s),
    };
    match (iv.leading_field.as_ref(), iv.last_field.as_ref()) {
        (Some(D::Year | D::Years), None) => {
            let years = as_i64().ok_or_else(reject)?;
            let months = years
                .checked_mul(12)
                .and_then(|m| i32::try_from(m).ok())
                .ok_or_else(reject)?;
            Ok(IntervalKind::YearMonth { months, unit: YearMonthUnit::Year })
        }
        (Some(D::Month | D::Months), None) => {
            let months = as_i64().and_then(|m| i32::try_from(m).ok()).ok_or_else(reject)?;
            Ok(IntervalKind::YearMonth { months, unit: YearMonthUnit::Month })
        }
        (Some(D::Year), Some(D::Month)) => {
            let RawVal::Str(s) = &raw else { return Err(reject()) };
            let months = parse_year_month_range(s).ok_or_else(reject)?;
            Ok(IntervalKind::YearMonth { months, unit: YearMonthUnit::YearToMonth })
        }
        (Some(D::Day | D::Days), None) => {
            let days = as_i64().ok_or_else(reject)?;
            if days.unsigned_abs() > MAX_INTERVAL_DAYS as u64 {
                return Err(reject());
            }
            Ok(IntervalKind::Days(days as i32))
        }
        (Some(D::Week(None) | D::Weeks), None) => {
            let weeks = as_i64().ok_or_else(reject)?;
            let days = weeks.checked_mul(7).ok_or_else(reject)?;
            if days.unsigned_abs() > MAX_INTERVAL_DAYS as u64 {
                return Err(reject());
            }
            Ok(IntervalKind::Days(days as i32))
        }
        _ => Err(reject()),
    }
}

fn number(s: &str) -> Result<Literal, Status> {
    if s.contains(['e', 'E']) {
        if !decimal_abs_within_max(s, MAX_DOUBLE_SIG, MAX_DOUBLE_EXP)? {
            return Err(frontend(
                Parse,
                "INVALID_NUMERIC_LITERAL_RANGE",
                [
                    s.into(),
                    "double".into(),
                    "-1.7976931348623157E+308".into(),
                    "1.7976931348623157E+308".into(),
                ],
            ));
        }
        let value: f64 = s.parse().map_err(syntax)?;
        if !value.is_finite() {
            return Err(frontend(
                Parse,
                "INVALID_NUMERIC_LITERAL_RANGE",
                [
                    s.into(),
                    "double".into(),
                    "-1.7976931348623157E+308".into(),
                    "1.7976931348623157E+308".into(),
                ],
            ));
        }
        return Ok(Literal::Double(value));
    }
    if !s.contains('.')
        && let Ok(n) = s.parse::<i64>()
    {
        return Ok(match i32::try_from(n) {
            Ok(i) => Literal::Int(i),
            Err(_) => Literal::Long(n),
        });
    }
    let (whole, fraction) = s.split_once('.').unwrap_or((s, ""));
    let digits = whole.trim_start_matches('-').trim_start_matches('0').len();
    let scale = fraction.len();
    let precision = (digits + scale).max(1);
    if precision > 38 {
        return Err(frontend(
            Arithmetic,
            "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION",
            [precision.to_string(), "38".into()],
        ));
    }
    let value = s.replace('.', "").parse().map_err(syntax)?;
    Ok(Literal::Decimal { value, precision: precision as u8, scale: scale as i8 })
}

fn extract_interval_lit(e: &sql::Expr) -> Result<Option<Literal>, Status> {
    let sql::Expr::Function(f) = e else { return Ok(None) };
    if f.over.is_some()
        || f.filter.is_some()
        || f.null_treatment.is_some()
        || !f.within_group.is_empty()
    {
        return Ok(None);
    }
    let [ident] = f.name.0.as_slice() else { return Ok(None) };
    let Some(ident) = ident.as_ident() else { return Ok(None) };
    if ident.quote_style != Some('`') {
        return Ok(None);
    }
    let kind = LIT_PREFIX.with(|cell| {
        let prefix = cell.borrow();
        if prefix.is_empty() {
            return None;
        }
        match ident.value.strip_prefix(prefix.as_str())? {
            "ym$" => Some(true),
            "dt$" => Some(false),
            _ => None,
        }
    });
    let Some(is_ym) = kind else { return Ok(None) };
    let sql::FunctionArguments::List(list) = &f.args else { return Ok(None) };
    let [sql::FunctionArg::Unnamed(sql::FunctionArgExpr::Expr(sql::Expr::Value(v)))] =
        list.args.as_slice()
    else {
        return Ok(None);
    };
    let sql::Value::SingleQuotedString(raw) = &v.value else { return Ok(None) };
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(Status::internal("corrupt interval literal sentinel"));
    }
    if is_ym {
        let months: i32 = parts[0].parse().map_err(|_| Status::internal("corrupt ym months"))?;
        let s: i32 = parts[1].parse().map_err(|_| Status::internal("corrupt ym start"))?;
        let e: i32 = parts[2].parse().map_err(|_| Status::internal("corrupt ym end"))?;
        let start = ir::YearMonthField::from_proto(s)
            .ok_or_else(|| Status::internal("corrupt ym start"))?;
        let end = ir::YearMonthField::from_proto(e)
            .ok_or_else(|| Status::internal("corrupt ym end"))?;
        Ok(Some(Literal::YearMonthInterval { months, start, end }))
    } else {
        let micros: i64 = parts[0].parse().map_err(|_| Status::internal("corrupt dt micros"))?;
        let s: i32 = parts[1].parse().map_err(|_| Status::internal("corrupt dt start"))?;
        let e: i32 = parts[2].parse().map_err(|_| Status::internal("corrupt dt end"))?;
        let start = ir::DayTimeField::from_proto(s)
            .ok_or_else(|| Status::internal("corrupt dt start"))?;
        let end =
            ir::DayTimeField::from_proto(e).ok_or_else(|| Status::internal("corrupt dt end"))?;
        Ok(Some(Literal::DayTimeInterval { micros, start, end }))
    }
}

fn extract_suffixed_lit(e: &sql::Expr) -> Option<(&'static str, &str)> {
    let sql::Expr::Function(f) = e else { return None };
    if f.over.is_some() || f.filter.is_some() || f.null_treatment.is_some() || !f.within_group.is_empty() {
        return None;
    }
    let [ident] = f.name.0.as_slice() else { return None };
    let ident = ident.as_ident()?;
    if ident.quote_style != Some('`') {
        return None;
    }
    let tag = LIT_PREFIX.with(|cell| {
        let prefix = cell.borrow();
        if prefix.is_empty() {
            return None;
        }
        let suffix = ident.value.strip_prefix(prefix.as_str())?;
        Some(match suffix {
            "y$" => "y",
            "s$" => "s",
            "l$" => "l",
            "f$" => "f",
            "d$" => "d",
            "bd$" => "bd",
            _ => return None,
        })
    })?;
    let sql::FunctionArguments::List(list) = &f.args else { return None };
    let [sql::FunctionArg::Unnamed(sql::FunctionArgExpr::Expr(sql::Expr::Value(v)))] =
        list.args.as_slice()
    else {
        return None;
    };
    let sql::Value::SingleQuotedString(raw) = &v.value else { return None };
    Some((tag, raw.as_str()))
}

fn parse_suffixed_literal(tag: &str, raw: &str) -> Result<Literal, Status> {
    match tag {
        "y" => raw.parse::<i8>().map(Literal::Byte).map_err(|_| {
            frontend(
                Parse,
                "INVALID_NUMERIC_LITERAL_RANGE",
                [raw.into(), "tinyint".into(), i8::MIN.to_string(), i8::MAX.to_string()],
            )
        }),
        "s" => raw.parse::<i16>().map(Literal::Short).map_err(|_| {
            frontend(
                Parse,
                "INVALID_NUMERIC_LITERAL_RANGE",
                [raw.into(), "smallint".into(), i16::MIN.to_string(), i16::MAX.to_string()],
            )
        }),
        "l" => raw.parse::<i64>().map(Literal::Long).map_err(|_| {
            frontend(
                Parse,
                "INVALID_NUMERIC_LITERAL_RANGE",
                [raw.into(), "bigint".into(), i64::MIN.to_string(), i64::MAX.to_string()],
            )
        }),
        "f" => {
            if !decimal_abs_within_max(raw, MAX_FLOAT_SIG, MAX_FLOAT_EXP)? {
                return Err(frontend(
                    Parse,
                    "INVALID_NUMERIC_LITERAL_RANGE",
                    [
                        raw.into(),
                        "float".into(),
                        "-3.4028234663852886E+38".into(),
                        "3.4028234663852886E+38".into(),
                    ],
                ));
            }
            let v32: f32 = raw.parse().map_err(syntax)?;
            if !v32.is_finite() {
                return Err(frontend(
                    Parse,
                    "INVALID_NUMERIC_LITERAL_RANGE",
                    [
                        raw.into(),
                        "float".into(),
                        "-3.4028234663852886E+38".into(),
                        "3.4028234663852886E+38".into(),
                    ],
                ));
            }
            Ok(Literal::Float(v32))
        }
        "d" => {
            if !decimal_abs_within_max(raw, MAX_DOUBLE_SIG, MAX_DOUBLE_EXP)? {
                return Err(frontend(
                    Parse,
                    "INVALID_NUMERIC_LITERAL_RANGE",
                    [
                        raw.into(),
                        "double".into(),
                        "-1.7976931348623157E+308".into(),
                        "1.7976931348623157E+308".into(),
                    ],
                ));
            }
            let v64: f64 = raw.parse().map_err(syntax)?;
            if !v64.is_finite() {
                return Err(frontend(
                    Parse,
                    "INVALID_NUMERIC_LITERAL_RANGE",
                    [
                        raw.into(),
                        "double".into(),
                        "-1.7976931348623157E+308".into(),
                        "1.7976931348623157E+308".into(),
                    ],
                ));
            }
            Ok(Literal::Double(v64))
        }
        "bd" => parse_bigdecimal_literal(raw),
        _ => Err(syntax("unknown numeric suffix")),
    }
}

/// Parses a Spark `BIGDECIMAL_LITERAL` (`...BD`), matching Java `BigDecimal` +
/// Spark `Decimal.apply(java.math.BigDecimal)` precision, scale, and `ParseException`.
fn parse_bigdecimal_literal(raw: &str) -> Result<Literal, Status> {
    let (mantissa, exp) = match raw.find(['e', 'E']) {
        Some(idx) => {
            let exp: i64 = raw[idx + 1..].parse().map_err(|_| {
                frontend(
                    Parse,
                    "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION",
                    [raw.into(), "38".into()],
                )
            })?;
            (&raw[..idx], exp)
        }
        None => (raw, 0i64),
    };
    let (neg, unsigned_m) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, mantissa),
    };
    let (whole, frac) = unsigned_m.split_once('.').unwrap_or((unsigned_m, ""));
    let mut digits = String::with_capacity(whole.len() + frac.len());
    digits.push_str(whole);
    digits.push_str(frac);
    let trimmed = digits.trim_start_matches('0');
    let is_zero = trimmed.is_empty();
    let bd_precision: i64 = if is_zero { 1 } else { trimmed.len() as i64 };
    let bd_scale: i64 = (frac.len() as i64).saturating_sub(exp);

    let (precision, scale, trail_zeros): (i64, i64, u32) = if bd_scale < 0 {
        let tz = bd_scale.unsigned_abs();
        let p = bd_precision.saturating_add(i64::try_from(tz).unwrap_or(i64::MAX));
        (p, 0, u32::try_from(tz).unwrap_or(u32::MAX))
    } else {
        (bd_precision.max(bd_scale), bd_scale, 0)
    };
    if precision > 38 || scale > 38 {
        return Err(frontend(
            Parse,
            "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION",
            [precision.to_string(), "38".into()],
        ));
    }
    let mut value: i128 = if is_zero {
        0
    } else {
        trimmed.parse::<i128>().map_err(syntax)?
    };
    if trail_zeros > 0 && value != 0 {
        let mul = 10i128.checked_pow(trail_zeros).ok_or_else(|| {
            frontend(
                Parse,
                "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION",
                [precision.to_string(), "38".into()],
            )
        })?;
        value = value.checked_mul(mul).ok_or_else(|| {
            frontend(
                Parse,
                "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION",
                [precision.to_string(), "38".into()],
            )
        })?;
    }
    if neg && value != 0 {
        value = -value;
    }
    Ok(Literal::Decimal { value, precision: precision as u8, scale: scale as i8 })
}

// SqlBaseLexer.g4:631-697. IDENTIFIER can start with a digit. An
// equal-length number wins, but a longer identifier wins over any suffix.
// A dotted decimal is legal only at an isValidDecimal boundary.
fn numeric_token(
    first: char,
    it: &mut std::iter::Peekable<std::str::Chars<'_>>,
    lit_prefix: &str,
) -> Result<String, Status> {
    let mut token = first.to_string();
    while let Some(c) = it.next_if(char::is_ascii_digit) {
        token.push(c);
    }
    if first != '.' && it.next_if_eq(&'.').is_some() {
        token.push('.');
        while let Some(c) = it.next_if(char::is_ascii_digit) {
            token.push(c);
        }
    }
    let mut exponent = it.clone();
    if let Some(e @ ('e' | 'E')) = exponent.next() {
        let sign = exponent.next_if(|c| matches!(c, '+' | '-'));
        if exponent.peek().is_some_and(char::is_ascii_digit) {
            token.push(e);
            token.extend(sign);
            while let Some(c) = exponent.next_if(char::is_ascii_digit) {
                token.push(c);
            }
            *it = exponent;
        }
    }
    let mut tail = String::new();
    while let Some(c) = it.next_if(|c| c.is_alphanumeric() || *c == '_') {
        tail.push(c);
    }
    let integer = !token.contains(['.', 'e', 'E']);
    match tail.to_ascii_uppercase().as_str() {
        "" if token.starts_with('.')
            && it.peek() == Some(&'.')
            && it.clone().nth(1).is_some_and(|c| c.is_ascii_alphabetic() || c == '_') =>
        {
            Err(frontend(Analysis, "INVALID_EXTRACT_BASE_FIELD_TYPE", [token, "DECIMAL".into()]))
        }
        "" => Ok(token),
        "Y" if integer => Ok(format!("`{lit_prefix}y$`('{token}')")),
        "S" if integer => Ok(format!("`{lit_prefix}s$`('{token}')")),
        "L" if integer => Ok(format!("`{lit_prefix}l$`('{token}')")),
        "L" if token.contains('.') => Err(syntax("fractional long suffix")),
        "F" => Ok(format!("`{lit_prefix}f$`('{token}')")),
        "D" => Ok(format!("`{lit_prefix}d$`('{token}')")),
        "BD" => Ok(format!("`{lit_prefix}bd$`('{token}')")),
        _ if !tail.is_ascii() || token.contains(['+', '-']) => {
            Err(crate::unsupported("sql-token", "ambiguous numeric token boundary"))
        }
        _ if token.starts_with('.') => Err(syntax("unexpected dot before identifier")),
        _ if token.contains('.') => {
            Err(frontend(Analysis, "INVALID_EXTRACT_BASE_FIELD_TYPE", [token, "DECIMAL".into()]))
        }
        _ => Ok(format!("`{token}{tail}`")),
    }
}

// SparkParserUtils builds Java UTF-16 strings. Delay UTF-8 encoding until
// all adjacent string tokens have been joined, including across comments.
fn spark_strings(sql: &str) -> Result<(String, String), Status> {
    fn flush(out: &mut String, pending: &mut Option<Vec<u16>>) {
        if let Some(units) = pending.take() {
            out.push('\'');
            for ch in char::decode_utf16(units) {
                // The JVM UTF-8 encoder replaces each unpaired surrogate with '?'.
                let c = ch.unwrap_or('?');
                if c == '\'' {
                    out.push(c);
                }
                out.push(c);
            }
            out.push('\'');
        }
    }

    // Choose a sentinel prefix guaranteed absent from the raw user SQL so no
    // user-written backtick identifier can collide with rewritten numeric suffixes.
    let mut nonce = 0u32;
    let lit_prefix = loop {
        let cand = format!("__spark_lit{nonce}_");
        if !sql.contains(&cand) {
            break cand;
        }
        nonce += 1;
    };

    let mut out = String::with_capacity(sql.len());
    let mut it = sql.chars().peekable();
    let mut pending = None;
    let mut after_interval = false;
    // A `TIMESTAMP_LTZ` (`true`) or `TIMESTAMPTZ` word written at this offset of `out`, which
    // makes a typed literal if a string follows, comments and whitespace aside.
    let mut typed_kw: Option<(usize, bool)> = None;
    // A typed literal keyword waiting for its string (`Some(false)`), or whose string is the
    // pending one (`Some(true)`): Spark's typed literal takes a single string, no concatenation.
    let mut typed_str: Option<bool> = None;
    // A `TIMESTAMPTZ` literal's string was read: Spark's parser reports a second adjacent
    // string as `PARSE_SYNTAX_ERROR` before the AST builder rejects the type.
    let mut unsupported_typed = false;
    let unsupported_typed_literal = || {
        frontend(
            Parse,
            "UNSUPPORTED_TYPED_LITERAL",
            [
                "\"TIMESTAMPTZ\"".into(),
                "\"DATE\", \"TIMESTAMP_NTZ\", \"TIMESTAMP_LTZ\", \"TIMESTAMP\", \"INTERVAL\", \"X\", \"TIME\"".into(),
            ],
        )
    };
    while let Some(c) = it.next() {
        if c.is_whitespace() {
            if pending.is_none() {
                out.push(' ');
            }
            continue;
        }
        if c == '-' && it.next_if_eq(&'-').is_some() {
            while let Some(ch) = it.next() {
                if ch == '\\' && it.next_if_eq(&'\n').is_some() {
                    continue;
                }
                if matches!(ch, '\r' | '\n') {
                    break;
                }
            }
            out.push(' ');
            continue;
        }
        if c == '/' && it.next_if_eq(&'*').is_some() {
            if it.peek() == Some(&'+') {
                return Err(crate::unsupported("sql-hint", "SQL optimizer hint"));
            }
            let mut depth = 1;
            while let Some(ch) = it.next() {
                if ch == '/' && it.next_if_eq(&'*').is_some() {
                    depth += 1;
                } else if ch == '*' && it.next_if_eq(&'/').is_some() {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            if depth != 0 {
                return Err(frontend(Parse, "UNCLOSED_BRACKETED_COMMENT", []));
            }
            out.push(' ');
            continue;
        }
        let raw = matches!(c, 'r' | 'R') && matches!(it.peek(), Some('\'' | '"'));
        if raw || matches!(c, '\'' | '"') {
            // sqlparser has no TIMESTAMP_LTZ literal: spell it TIMESTAMPTZ, which Spark itself
            // rejects, so typed literals can still report `"TIMESTAMP_LTZ"`.
            match typed_kw.take() {
                Some((at, true)) => out.replace_range(at..at + "TIMESTAMP_LTZ".len(), "TIMESTAMPTZ"),
                Some((_, false)) => unsupported_typed = true,
                None => {}
            }
            if after_interval && pending.is_some() {
                flush(&mut out, &mut pending);
                out.push(' ');
            }
            let extra = typed_str == Some(true);
            typed_str = typed_str.map(|_| true);
            let delim = if raw { it.next().unwrap() } else { c };
            let mut token = String::from(c);
            if raw {
                token.push(delim);
            }
            let mut value = String::new();
            loop {
                let Some(ch) = it.next() else { return Err(syntax("unterminated literal")) };
                token.push(ch);
                if ch == delim {
                    if !raw && it.peek() == Some(&delim) {
                        token.push(delim);
                    }
                    if raw || it.next_if_eq(&delim).is_none() {
                        break;
                    }
                } else if !raw && ch == '\\' {
                    value.push(ch);
                    let escaped = it.next().ok_or_else(|| syntax("incomplete escape"))?;
                    token.push(escaped);
                    value.push(escaped);
                    continue;
                }
                value.push(ch);
            }
            if extra {
                return Err(frontend(
                    Parse,
                    "PARSE_SYNTAX_ERROR",
                    [format!("'{token}'"), format!(": extra input '{token}'")],
                ));
            }
            let units = pending.get_or_insert_with(Vec::new);
            if raw {
                units.extend(value.encode_utf16());
            } else {
                string_literal(&value, units)?;
            }
            continue;
        }
        if unsupported_typed {
            return Err(unsupported_typed_literal());
        }
        if pending.is_some() {
            flush(&mut out, &mut pending);
            out.push(' ');
        }
        after_interval = false;
        typed_kw = None;
        typed_str = None;
        if c == '`' {
            out.push(c);
            loop {
                let Some(ch) = it.next() else { return Err(syntax("unterminated identifier")) };
                out.push(ch);
                if ch == c {
                    if it.next_if_eq(&c).is_none() {
                        break;
                    }
                    out.push(c);
                }
            }
        } else if c.is_ascii_digit() || c == '.' && it.peek().is_some_and(char::is_ascii_digit) {
            out.push_str(&numeric_token(c, &mut it, &lit_prefix)?);
        } else if c.is_alphabetic() || c == '_' {
            let mut word = c.to_string();
            while let Some(ch) = it.next_if(|x| x.is_alphanumeric() || *x == '_') {
                word.push(ch);
            }
            if !word.is_ascii() {
                return Err(frontend(Parse, "INVALID_IDENTIFIER", [word]));
            }
            if word.eq_ignore_ascii_case("timestamp_ltz") {
                typed_kw = Some((out.len(), true));
            } else if word.eq_ignore_ascii_case("timestamptz") {
                typed_kw = Some((out.len(), false));
            }
            if ["date", "timestamp", "timestamp_ntz", "timestamp_ltz", "timestamptz", "time", "x"]
                .iter()
                .any(|k| word.eq_ignore_ascii_case(k))
            {
                typed_str = Some(false);
            }
            // Bare CASE END is an identifier and its alias. Leave
            // resolution (including any input columns) to the analyzer.
            if word.eq_ignore_ascii_case("case") {
                let mut rest = it.clone();
                while rest.next_if(|c| c.is_whitespace()).is_some() {}
                let next: String = rest.by_ref().take(3).collect();
                if next.eq_ignore_ascii_case("end")
                    && !rest.peek().is_some_and(|x| x.is_alphanumeric() || *x == '_')
                {
                    word = format!("`{word}` AS `{next}`");
                    it = rest;
                }
            }
            if word.eq_ignore_ascii_case("interval") {
                after_interval = true;
            }
            if matches!(it.peek(), Some('\"' | '\'')) {
                match word.to_ascii_uppercase().as_str() {
                    "B" | "E" | "N" => {
                        return Err(frontend(
                            Parse,
                            "UNSUPPORTED_TYPED_LITERAL",
                            [word, "DATE, TIMESTAMP, TIMESTAMP_NTZ, TIMESTAMP_LTZ, INTERVAL, X".into()],
                        ));
                    }
                    "X" => {}
                    _ => word.push(' '),
                }
            }
            out.push_str(&word);
        } else if ".,;()[]{}=<>!+-*/%~&|^:?".contains(c) {
            out.push(c);
        } else {
            return Err(crate::unsupported("sql-token", format!("unverified SQL token {c:?}")));
        }
    }
    if unsupported_typed {
        return Err(unsupported_typed_literal());
    }
    flush(&mut out, &mut pending);
    Ok((out, lit_prefix))
}

fn string_literal(text: &str, out: &mut Vec<u16>) -> Result<(), Status> {
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.extend_from_slice(c.encode_utf16(&mut [0; 2]));
            continue;
        }
        let Some(c) = chars.next() else { return Err(syntax("incomplete string escape")) };
        let decoded = match c {
            'u' | 'U' => {
                let count = if c == 'u' { 4 } else { 8 };
                let digits: String = chars.clone().take(count).collect();
                if digits.len() != count || !digits.bytes().all(|x| x.is_ascii_hexdigit()) {
                    out.push(c as u16);
                    continue;
                }
                chars.by_ref().take(count).for_each(drop);
                let code = u32::from_str_radix(&digits, 16).map_err(syntax)?;
                if code < 0x10000 {
                    out.push(code as u16);
                } else {
                    // SparkParserUtils.scala:138-146 truncates both Java chars.
                    out.push(((code - 0x10000) / 0x400 + 0xd800) as u16);
                    out.push(((code - 0x10000) % 0x400 + 0xdc00) as u16);
                }
                continue;
            }
            '0'..='1' if chars.clone().take(2).filter(|x| x.is_digit(8)).count() == 2 => {
                let digits = std::iter::once(c).chain(chars.by_ref().take(2)).collect::<String>();
                u8::from_str_radix(&digits, 8).map_err(syntax)? as char
            }
            '0' => '\0',
            'b' => '\x08',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'Z' => '\x1a',
            '%' | '_' => {
                out.push(b'\\' as u16);
                c
            }
            other => other,
        };
        out.extend_from_slice(decoded.encode_utf16(&mut [0; 2]));
    }
    Ok(())
}

fn literal(value: &sql::Value) -> Result<Literal, Status> {
    use sql::Value as V;
    Ok(match value {
        V::Number(n, false) => number(n)?,
        V::Number(n, true) => Literal::Long(n.parse().map_err(syntax)?),
        V::Null => Literal::Null(DataType::Null),
        V::Boolean(b) => Literal::Boolean(*b),
        V::SingleQuotedString(s) | V::DoubleQuotedString(s) => Literal::String(s.clone()),
        V::HexStringLiteral(hex) => {
            if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(frontend(Parse, "INVALID_TYPED_LITERAL", ["X".into(), hex.clone()]));
            }
            // Spark pads an odd number of hex digits on the left.
            let padded = if hex.len() % 2 == 1 { format!("0{hex}") } else { hex.clone() };
            let bytes = (0..padded.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&padded[i..i + 2], 16))
                .collect::<Result<_, _>>()
                .map_err(syntax)?;
            Literal::Binary(bytes)
        }
        V::Placeholder(_) => return Err(crate::unsupported("sql-parameters", "SQL parameter marker")),
        _ => return Err(unsup("literal")),
    })
}

fn typed_literal(s: &sql::TypedString) -> Result<Literal, Status> {
    use sql::DataType as T;

    let text = match &s.value.value {
        sql::Value::SingleQuotedString(v) | sql::Value::DoubleQuotedString(v) => v.as_str(),
        _ => return Err(syntax("expected a string literal")),
    };
    match &s.data_type {
        T::Time(None, sql::TimezoneInfo::None) => {
            let frac_digits = crate::spark_kernels::fractional_seconds_digits(text);
            if frac_digits > 9 {
                return Err(frontend(
                    Parse,
                    "INVALID_TIME_LITERAL_PRECISION",
                    [crate::spark_kernels::spark_sql_string_param(text)],
                ));
            }
            let Some(nanos) = crate::spark_kernels::parse_spark_time_str(text) else {
                return Err(frontend(
                    Parse,
                    "INVALID_TYPED_LITERAL",
                    [
                        "\"TIME\"".into(),
                        crate::spark_kernels::spark_sql_string_param(text),
                    ],
                ));
            };
            let precision = if frac_digits > 6 { frac_digits as u8 } else { 6 };
            return Ok(Literal::Time { nanos, precision });
        }
        T::Time(_, _) => {
            return Err(syntax("TIME typed literal does not accept precision or time zone"));
        }
        // SqlBaseParser `literalType` takes no precision: Spark reads the type as a function
        // name and stops at the string.
        T::Timestamp(Some(_), _) | T::TimestampNtz(Some(_)) => {
            let token = match &s.value.value {
                sql::Value::SingleQuotedString(v) => format!("'{v}'"),
                _ => format!("\"{text}\""),
            };
            // An escape makes the written token differ from the value, and it is not kept.
            if text.contains(['\'', '"', '\\']) {
                return Err(crate::unsupported("sql-syntax", "typed timestamp literal with a precision"));
            }
            return Err(frontend(Parse, "PARSE_SYNTAX_ERROR", [format!("'{token}'"), format!(": extra input '{token}'")]));
        }
        _ => {}
    }
    let invalid = || {
        frontend(
            Parse,
            "INVALID_TYPED_LITERAL",
            [
                match s.data_type {
                    T::Timestamp(_, sql::TimezoneInfo::Tz) => "\"TIMESTAMP_LTZ\"".to_owned(),
                    ref t => format!("\"{}\"", t.to_string().to_uppercase()),
                },
                crate::spark_kernels::spark_sql_string_param(text),
            ],
        )
    };
    // `convertSpecialDate` / `convertSpecialTimestamp` read a leading `epoch`, `now`, `today`,
    // `yesterday` or `tomorrow` word, optionally followed by a zone, before the usual parse.
    if matches!(s.data_type, T::Date | T::Timestamp(..) | T::TimestampNtz(_))
        && crate::spark_kernels::is_special_datetime_word(text)
    {
        return Err(crate::unsupported("literal", "special date or timestamp value in typed literal"));
    }
    // `SparkDateTimeUtils.stringToDate`, with extended years and missing fields.
    if matches!(s.data_type, T::Date) {
        return crate::spark_kernels::parse_spark_date_str(text).map(Literal::Date).ok_or_else(invalid);
    }
    let ntz = match s.data_type {
        T::Timestamp(..) => false,
        T::TimestampNtz(_) => true,
        _ => return Err(unsup(&format!("{} literal", s.data_type))),
    };
    let trimmed = crate::spark_kernels::java_trim(text);
    // AstBuilder.scala:4536-4555: 7 to 9 fractional digits make a nanosecond literal of that
    // precision, which the analyzer turns back into the microsecond one when
    // `spark.sql.timestampNanosTypes.enabled` is off. More digits raise
    // `INVALID_TIMESTAMP_LITERAL_PRECISION` with the preview on and truncate with it off; the
    // parser cannot tell which.
    let digits = crate::spark_kernels::fractional_seconds_digits(text);
    if digits > 9 {
        return Err(crate::unsupported("timestamp-precision", "timestamp literal with more than 9 fractional digits"));
    }
    let nanos_precision = (digits > 6).then_some(digits as u8);
    if trimmed.split_whitespace().count() > 2 {
        return Err(crate::unsupported("literal-zone", "named zone in timestamp literal"));
    }
    // Spark validates the zone with `ZoneId.of` even where `TIMESTAMP_NTZ` then drops it.
    if crate::spark_kernels::names_unverified_zone(text) {
        return Err(crate::unsupported("literal-zone", "timestamp literal zone ID unverified against the JDK"));
    }
    typed_timestamp_literal(text, ntz, nanos_precision).and_then(|l| l.ok_or_else(invalid))
}

/// `stringToTimestamp` (`ntz = false`) or `stringToTimestampWithoutTimeZone` for a typed
/// literal. `None` is an invalid literal. A literal without a zone stays a wall-clock time for
/// the analyzer, which knows the session zone.
fn typed_timestamp_literal(text: &str, ntz: bool, nanos_precision: Option<u8>) -> Result<Option<Literal>, Status> {
    use crate::spark_kernels::{SparkZone, ZoneConvError, days_from_civil, days_in_month_civil};
    const MICROS_PER_DAY: i128 = 86_400_000_000;
    const MAX_OFFSET_MICROS: i128 = 18 * 3_600_000_000;
    let Some(p) = crate::spark_kernels::parse_spark_ts_segments(text) else {
        return Ok(None);
    };
    if p.just_time {
        if ntz {
            return Ok(None);
        }
        return Err(crate::unsupported("literal", "time-only timestamp literal needs the current date"));
    }
    if !(1..=12).contains(&p.month)
        || p.day < 1
        || p.day > days_in_month_civil(p.year, p.month)
        || p.hour > 23
        || p.min > 59
        || p.sec > 59
    {
        return Ok(None);
    }
    let wall = i128::from(days_from_civil(p.year, p.month, p.day)) * MICROS_PER_DAY
        + i128::from(p.hour) * 3_600_000_000
        + i128::from(p.min) * 60_000_000
        + i128::from(p.sec) * 1_000_000
        + i128::from(p.micro);
    // Nanoseconds within the micro; the digit count is the precision, so nothing is dropped.
    let nanos = |us: i64| i128::from(us) * 1000 + i128::from(p.nanos_within_micro);
    let zone = if ntz { None } else { p.zone };
    match zone {
        None => match i64::try_from(wall) {
            Ok(us) => Ok(Some(match (nanos_precision, ntz) {
                (None, true) => Literal::TimestampNtz(us),
                (None, false) => Literal::LocalTimestamp(us),
                (Some(precision), true) => Literal::TimestampNanos { nanos: nanos(us), precision, ntz: true },
                (Some(precision), false) => Literal::LocalTimestampNanos { nanos: nanos(us), precision },
            })),
            Err(_) if ntz => Ok(None),
            // Beyond the range by more than any offset: no session zone brings it back.
            Err(_) if wall - MAX_OFFSET_MICROS > i128::from(i64::MAX) || wall + MAX_OFFSET_MICROS < i128::from(i64::MIN) => {
                Ok(None)
            }
            Err(_) => Err(crate::unsupported("literal", "timestamp literal whose local time is outside the microsecond range")),
        },
        Some(SparkZone::Iana(_)) => Err(crate::unsupported("literal-zone", "named zone in timestamp literal")),
        Some(z @ SparkZone::Fixed(_)) => {
            match z.local_to_utc_micros_checked(p.year, p.month, p.day, p.hour, p.min, p.sec, p.micro) {
                Ok(us) => Ok(Some(match nanos_precision {
                    None => Literal::Timestamp(us),
                    Some(precision) => Literal::TimestampNanos { nanos: nanos(us), precision, ntz: false },
                })),
                Err(ZoneConvError::Overflow | ZoneConvError::UnsupportedIanaRange) => Ok(None),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonic::Code;

    fn col(s: &str) -> Expr {
        Expr::Column { name: ir::split_name(s).unwrap(), plan_id: None }
    }

    fn int(v: i32) -> Expr {
        Expr::Literal(Literal::Int(v))
    }

    fn named(e: Expr, name: &str) -> Expr {
        Expr::Alias { expr: Box::new(e), name: name.into() }
    }

    fn table(s: &str) -> Plan {
        Plan::new(Node::Table { name: ir::split_name(s).unwrap() })
    }

    fn project(input: Option<Plan>, exprs: Vec<Expr>) -> Plan {
        Plan::new(Node::Project { input: input.map(Box::new), exprs })
    }

    fn all() -> Expr {
        Expr::Star { target: None, plan_id: None }
    }

    #[test]
    fn select_order_limit() {
        let filter =
            Plan::new(Node::Filter { input: Box::new(table("t")), cond: call(">", vec![col("a"), int(1)]) });
        let plus = named(call("+", vec![col("b"), int(1)]), "c");
        let select = project(Some(filter), vec![col("a"), plus]);
        let sort = Plan::boxed(Node::Sort {
            global: true,
            sql_ordinals: true,
            input: Box::new(select),
            order: vec![SortOrder { expr: int(2), desc: true, nulls_first: None }],
        });
        assert_eq!(
            parse_query("SELECT a, b + 1 AS c FROM t WHERE a > 1 ORDER BY 2 DESC LIMIT 3").unwrap(),
            Plan::new(Node::Limit { input: sort, limit: Some(3), offset: None })
        );
        assert_eq!(
            parse_query("SELECT DISTINCT a FROM t ORDER BY 1 NULLS LAST, b LIMIT 4 OFFSET 1").unwrap(),
            Plan::new(Node::Limit {
                input: Plan::boxed(Node::Sort {
                    global: true,
                    sql_ordinals: true,
                    input: Plan::boxed(Node::Distinct {
                        input: Box::new(project(Some(table("t")), vec![col("a")])),
                        columns: vec![]
                    }),
                    order: vec![
                        SortOrder { expr: int(1), desc: false, nulls_first: Some(false) },
                        SortOrder { expr: col("b"), desc: false, nulls_first: None },
                    ],
                }),
                limit: Some(4),
                offset: Some(1),
            })
        );
    }

    #[test]
    fn windows() {
        let inline = "PARTITION BY k ORDER BY t DESC NULLS FIRST ROWS BETWEEN 2 PRECEDING AND CURRENT ROW";
        let named = parse_query(
            "SELECT 1 + sum(v) OVER w, first_value(v) IGNORE NULLS OVER w
            FROM t WINDOW w AS (PARTITION BY k ORDER BY t DESC NULLS FIRST ROWS 2 PRECEDING)",
        )
        .unwrap();
        assert_eq!(
            named,
            parse_query(&format!(
                "SELECT 1 + sum(v) OVER ({inline}), first_value(v) IGNORE NULLS OVER ({inline}) FROM t"
            ))
            .unwrap()
        );
        let Expr::Window { spec, .. } = parse_expr(&format!("sum(v) OVER ({inline})")).unwrap() else {
            panic!()
        };
        assert_eq!(spec.partition, vec![col("k")]);
        assert_eq!(spec.order, vec![SortOrder { expr: col("t"), desc: true, nulls_first: Some(true) }]);
        assert_eq!(
            spec.frame,
            Some(WindowFrame {
                range: false,
                lower: FrameBound::Offset { value: -2, scale: 0, preceding: true, ty: crate::ir::FrameOffsetType::Int },
                upper: FrameBound::CurrentRow,
            })
        );
        assert!(
            parse_query("SELECT sum(v) OVER missing FROM t")
                .unwrap_err()
                .message()
                .contains("MISSING_WINDOW_SPECIFICATION")
        );
        assert!(parse_query("SELECT sum(v) OVER w FROM t WINDOW w AS (), w AS ()").is_err());
    }

    #[test]
    fn group_and_having() {
        let count = call("count", vec![all()]);
        let expected = Plan::new(Node::Aggregate {
            input: Box::new(table("t")),
            group: vec![int(1)],
            aggs: vec![col("k"), count.clone()],
            keep_group: false,
            having: Some(call(">", vec![count.clone(), int(1)])),
            group_by_all: false,
        });
        assert_eq!(
            parse_query("SELECT k, count(*) FROM t GROUP BY 1 HAVING count(*) > 1").unwrap(),
            expected
        );
        assert_eq!(
            parse_query("SELECT k AS x FROM t GROUP BY 1").unwrap(),
            Plan::new(Node::Aggregate {
                input: Box::new(table("t")),
                group: vec![int(1)],
                aggs: vec![named(col("k"), "x")],
                keep_group: false,
                having: None,
                group_by_all: false,
            })
        );
        assert_eq!(
            parse_query("SELECT count(*) HAVING true").unwrap(),
            Plan::new(Node::Aggregate {
                input: Plan::boxed(Node::Empty { one_row: true }),
                group: vec![],
                aggs: vec![count],
                keep_group: false,
                having: Some(Expr::Literal(Literal::Boolean(true))),
                group_by_all: false,
            })
        );
    }

    #[test]
    fn ctes_and_set_ops() {
        let one = project(None, vec![int(1)]);
        assert_eq!(
            parse_query("WITH t AS (SELECT 1), u(k) AS (SELECT * FROM t) SELECT k FROM u").unwrap(),
            Plan::new(Node::WithCtes {
                input: Box::new(project(Some(table("u")), vec![col("k")])),
                ctes: vec![
                    ("t".into(), one.clone()),
                    (
                        "u".into(),
                        Plan::new(Node::Alias {
                            input: Box::new(project(Some(table("t")), vec![all()])),
                            name: "u".into(),
                            columns: vec!["k".into()],
                        })
                    ),
                ],
            })
        );
        for (op, kind, all) in [
            ("UNION", SetOpKind::Union, false),
            ("UNION ALL", SetOpKind::Union, true),
            ("INTERSECT ALL", SetOpKind::Intersect, true),
            ("EXCEPT DISTINCT", SetOpKind::Except, false),
            ("MINUS", SetOpKind::Except, false),
        ] {
            assert_eq!(
                parse_query(&format!("SELECT 1 {op} SELECT 2")).unwrap(),
                Plan::new(Node::SetOp {
                    left: Box::new(one.clone()),
                    right: Box::new(project(None, vec![int(2)])),
                    op: kind,
                    all,
                    by_name: false,
                    allow_missing: false,
                })
            );
        }
        // Spark 4.3.0 SQL has no BY NAME quantifier; the parser fails at BY.
        for (sql, token, hint) in [
            ("SELECT 1 a UNION BY NAME SELECT 1 a", "'BY'", ""),
            ("SELECT 1 a UNION ALL bY NAME SELECT 1 a", "'bY'", ""),
            ("SELECT 1 a UNION DISTINCT BY NAME SELECT 1 a", "'BY'", ""),
            ("SELECT * FROM (SELECT 1 a MINUS BY NAME SELECT 1 a)", "'BY'", ": missing ')'"),
            ("SELECT 1 a INTERSECT ALL BY NAME SELECT 1 a", "'BY'", ""),
        ] {
            let err = parse_query(sql).unwrap_err();
            let cause = std::error::Error::source(&err).unwrap();
            let cause = cause.downcast_ref::<crate::errors::SparkError>().unwrap();
            assert_eq!(cause.condition, "PARSE_SYNTAX_ERROR", "{sql}");
            assert_eq!(
                cause.params,
                [
                    (std::borrow::Cow::Borrowed("error"), token.to_string()),
                    (std::borrow::Cow::Borrowed("hint"), hint.to_string()),
                ],
                "{sql}"
            );
        }
        parse_query("SELECT `union` FROM (SELECT 1 AS `union`) t ORDER BY `union`").unwrap();
        parse_query("SELECT t.union by FROM (SELECT 1 AS `union`) t").unwrap();
        parse_query("SELECT union by FROM (SELECT 1 AS `union`) t").unwrap();
    }

    #[test]
    fn joins() {
        let using = Plan::new(Node::Join {
            left: Box::new(table("a")),
            right: Box::new(table("db.b")),
            kind: JoinKind::LeftOuter,
            on: None,
            using: vec!["k".into(), "x".into()],
            natural: false,
        });
        let cross = Plan::new(Node::Join {
            left: Box::new(using),
            right: Box::new(table("c")),
            kind: JoinKind::Cross,
            on: None,
            using: vec![],
            natural: false,
        });
        assert_eq!(
            parse_query("SELECT a.* FROM a LEFT JOIN db.b USING (k, x), c").unwrap(),
            project(Some(cross), vec![Expr::Star { target: Some(vec!["a".into()]), plan_id: None }])
        );
        let nested = Plan::new(Node::Join {
            left: Box::new(table("b")),
            right: Box::new(table("c")),
            kind: JoinKind::Inner,
            on: None,
            using: vec![],
            natural: true,
        });
        let semi = Plan::new(Node::Join {
            left: Box::new(table("a")),
            right: Box::new(nested),
            kind: JoinKind::LeftSemi,
            on: Some(call("==", vec![col("a.k"), col("b.k")])),
            using: vec![],
            natural: false,
        });
        assert_eq!(
            parse_query("SELECT * FROM a LEFT SEMI JOIN (b NATURAL JOIN c) ON a.k = b.k").unwrap(),
            project(Some(semi), vec![all()])
        );
        let err = parse_query("SELECT * FROM a NATURAL CROSS JOIN b").unwrap_err();
        assert!(err.message().contains("INCOMPATIBLE_JOIN_TYPES"), "{err}");
        // Table named `natural` before CROSS JOIN is a valid relation, not NATURAL CROSS JOIN.
        parse_query("SELECT * FROM natural CROSS JOIN range(1)").unwrap();
    }

    #[test]
    fn spark_dialect_wrapper_matches_upstream_on_non_join_queries() {
        use sqlparser::dialect::SparkSqlDialect;
        use sqlparser::parser::Parser;
        for sql in [
            "SELECT 1 + 2 AS `a`, 'x' || 'y' FROM t WHERE a DIV 2 = 1",
            "SELECT CASE WHEN x IS NULL THEN 0 ELSE x END FROM t GROUP BY 1 HAVING COUNT(*) > 1 ORDER BY 1 DESC LIMIT 5 OFFSET 1",
            "SELECT [1, 2][0], CAST(1.5 AS DECIMAL(10, 2)), TRY_CAST('1' AS INT)",
            "SELECT a FROM t1 UNION ALL SELECT a FROM t2",
        ] {
            let ours = Parser::parse_sql(&Spark, sql).unwrap();
            let upstream = Parser::parse_sql(&SparkSqlDialect {}, sql).unwrap();
            assert_eq!(ours, upstream, "{sql}");
        }
    }

    #[test]
    fn arrays() {
        assert_eq!(
            parse_expr("[1,2][0]").unwrap(),
            call("[]", vec![call("array", vec![int(1), int(2)]), int(0)])
        );
        assert!(
            matches!(parse_expr("posexplode(a) AS (i, x)").unwrap(), Expr::MultiAlias { names, .. } if names == ["i", "x"])
        );
        assert_eq!(
            parse_query("SELECT * FROM t LATERAL VIEW OUTER explode(a) v AS x").unwrap(),
            project(
                Some(Plan::new(Node::LateralView {
                    input: Box::new(table("t")),
                    generator: call("explode", vec![col("a")]),
                    qualifier: "v".into(),
                    aliases: vec!["x".into()],
                    outer: true,
                })),
                vec![all()]
            )
        );
    }

    #[test]
    fn range_and_values() {
        let range = Plan::new(Node::TableFunction { name: "range".into(), args: vec![int(5)] });
        assert_eq!(parse_query("SELECT * FROM range(5)").unwrap(), project(Some(range), vec![all()]));
        let values = Plan::new(Node::Values(vec![
            vec![int(1), Expr::Literal(Literal::String("a".into()))],
            vec![int(2), Expr::Literal(Literal::String("b".into()))],
        ]));
        assert_eq!(parse_query("VALUES (1, 'a'), (2, 'b')").unwrap(), values);
        let aliased = Plan::new(Node::Alias {
            input: Box::new(values),
            name: "v".into(),
            columns: vec!["n".into(), "s".into()],
        });
        assert_eq!(
            parse_query("SELECT n FROM VALUES (1, 'a'), (2, 'b') AS v(n, s)").unwrap(),
            project(Some(aliased), vec![col("n")])
        );
    }

    #[test]
    fn literals() {
        use Literal as L;
        for (s, expected) in [
            ("1", L::Int(1)),
            ("-2147483648", L::Int(i32::MIN)),
            ("2147483648", L::Long(2147483648)),
            ("-9223372036854775808", L::Long(i64::MIN)),
            ("9223372036854775808", L::Decimal { value: 9223372036854775808, precision: 19, scale: 0 }),
            ("1.50", L::Decimal { value: 150, precision: 3, scale: 2 }),
            ("0.5", L::Decimal { value: 5, precision: 1, scale: 1 }),
            ("-0.0010", L::Decimal { value: -10, precision: 4, scale: 4 }),
            ("1.5e2", L::Double(150.0)),
            ("\"a\"", L::String("a".into())),
            ("true", L::Boolean(true)),
            ("NULL", L::Null(DataType::Null)),
            ("DATE '1969-12-31'", L::Date(-1)),
            ("TIMESTAMP '1970-01-01 00:00:01.123456'", L::LocalTimestamp(1_123_456)),
            ("TIMESTAMP_NTZ '1969-12-31 23:59:59.999999'", L::TimestampNtz(-1)),
            // Spark's extended years and missing fields (`SparkDateTimeUtils.stringToDate`).
            ("DATE '0015'", L::Date(-714_049)),
            ("DATE '-0001-1-28'", L::Date(-719_866)),
            ("DATE '0000-01-01'", L::Date(-719_528)),
            ("DATE '+10000-01-01'", L::Date(2_932_897)),
            ("DATE '999999-03-18'", L::Date(364_522_683)),
            ("DATE '-5877641-06-23'", L::Date(i32::MIN)),
            ("DATE '+5881580-07-11'", L::Date(i32::MAX)),
            ("TIMESTAMP '-000001'", L::LocalTimestamp(-62_198_755_200_000_000)),
            ("TIMESTAMP '1970-01-01T00:00:00+05:30'", L::Timestamp(-19_800_000_000)),
            ("TIMESTAMP '+99999-03-18T12:03:17Z'", L::Timestamp(3_093_503_054_597_000_000)),
            ("TIMESTAMP_NTZ '-290308-12-21 19:59:05.224192'", L::TimestampNtz(i64::MIN)),
            ("TIMESTAMP_NTZ '+294247-01-10 04:00:54.775807'", L::TimestampNtz(i64::MAX)),
            ("TIMESTAMP_NTZ '2021-01-01 00:00:00+05:30'", L::TimestampNtz(1_609_459_200_000_000)),
            ("X''", L::Binary(vec![])),
            ("X'1'", L::Binary(vec![1])),
            ("X'0A'", L::Binary(vec![10])),
            ("1L", L::Long(1)),
            ("-9223372036854775808L", L::Long(i64::MIN)),
            ("127Y", L::Byte(127)),
            ("-128Y", L::Byte(-128)),
            ("32767S", L::Short(32767)),
            ("-32768S", L::Short(-32768)),
            ("1.5F", L::Float(1.5)),
            ("-.10f", L::Float(-0.1)),
            ("1.5D", L::Double(1.5)),
            ("5e36BD", L::Decimal { value: 5 * 10i128.pow(36), precision: 37, scale: 0 }),
            ("123.0E-28BD", L::Decimal { value: 1230, precision: 29, scale: 29 }),
        ] {
            assert_eq!(parse_expr(s).unwrap(), Expr::Literal(expected), "{s}");
        }
        for bad in ["128Y", "32768S", "9223372036854775808L", "-3.4028235E39f", "1E309D"] {
            assert!(
                parse_expr(bad).unwrap_err().message().contains("INVALID_NUMERIC_LITERAL_RANGE"),
                "{bad}"
            );
        }
        assert!(
            parse_expr("1.20E-38BD")
                .unwrap_err()
                .message()
                .contains("DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION")
        );
        assert!(
            parse_expr("X'XuZ'")
                .unwrap_err()
                .message()
                .contains("INVALID_TYPED_LITERAL")
        );
    }

    #[test]
    fn spark_quoted_tokens_and_clause_order() {
        for (text, expected) in [
            (r#"'a\'b' "c\"d""#, "a'bc\"d"),
            (r#"r'a\nb' '\t'"#, "a\\nb\t"),
            (r"'\uD83D\uDE03'", "\u{1f603}"),
            (r"'\ubad'", "ubad"),
            (r"'\uD804'", "?"),
            (r"'\uD800' /* join */ '\U0000DC00'", "\u{10000}"),
            (r"'\U00110000'", "??"),
            ("r'a''b'", "ab"),
            ("'a' -- hidden\n 'b'", "ab"),
            (r"'\\' /* ' */", "\\"),
        ] {
            assert_eq!(parse_expr(text).unwrap(), Expr::Literal(Literal::String(expected.into())));
        }
        for id in ["1a", "1_000", "1e5x", "1id", "1L2", "2d2"] {
            assert_eq!(spark_strings(id).unwrap().0, format!("`{id}`"));
        }
        assert!(parse_query("SELECT CASE END").is_ok());
        assert!(parse_query("SELECT offset FROM range(3) LIMIT 1").is_ok());
        assert_eq!(spark_strings("1e-4").unwrap().0, "1e-4");
        assert!(parse_expr("1.5a").unwrap_err().message().contains("INVALID_EXTRACT_BASE_FIELD_TYPE"));
        assert!(parse_expr(".1e").unwrap_err().message().contains("PARSE_SYNTAX_ERROR"));
        assert!(parse_expr("1$abc").unwrap_err().message().contains("U-sql-token"));
        assert!(
            parse_query("SELECT 1 OFFSET (2) LIMIT 1").unwrap_err().message().contains("PARSE_SYNTAX_ERROR")
        );
        assert!(
            parse_query("SELECT 1 OFFSET 2 LIMIT 1").unwrap_err().message().contains("PARSE_SYNTAX_ERROR")
        );
        assert!(parse_query("SELECT 'OFFSET 2 LIMIT 1', 1 AS `a'b` -- '\"").is_ok());
        assert!(
            parse_expr(&"9".repeat(39))
                .unwrap_err()
                .message()
                .contains("DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION")
        );
    }

    #[test]
    fn long_operator_chains() {
        let sql = "a - ".repeat(160) + "1";
        let e = parse_expr(&sql).unwrap();
        assert!(
            matches!(e, Expr::Function { name, args, .. } if name == "-" && args.last() == Some(&int(1)))
        );
        let casts = format!("a{}", "::int".repeat(160));
        assert_eq!(parse_expr(&casts).unwrap_err().code(), Code::InvalidArgument);
        let union = "SELECT 1 UNION ALL ".repeat(1200) + "SELECT 2 ORDER BY 1";
        assert!(matches!(parse_query(&union).unwrap().node, Node::Sort { .. }));
    }

    #[test]
    fn expressions() {
        assert_eq!(
            parse_expr("max(DISTINCT a) FILTER (WHERE a>1)").unwrap(),
            Expr::Function {
                name: "max".into(),
                args: vec![col("a")],
                distinct: true,
                filter: Some(Box::new(call(">", vec![col("a"), int(1)]))),
            }
        );
        assert_eq!(parse_expr("a + 1 as b").unwrap(), named(call("+", vec![col("a"), int(1)]), "b"));
        assert_eq!(parse_expr("Db.T.`A.B`").unwrap(), col("Db.T.`A.B`"));
        assert_eq!(parse_expr("10 Y").unwrap(), named(int(10), "Y"));
        assert_eq!(
            parse_expr("CASE WHEN a THEN 1 ELSE 2 END").unwrap(),
            call("when", vec![col("a"), int(1), int(2)])
        );
        assert_eq!(
            parse_expr("CASE a WHEN 1 THEN 2 END").unwrap(),
            call("when", vec![call("==", vec![col("a"), int(1)]), int(2)])
        );
        assert_eq!(parse_expr("a BETWEEN 1 AND 2").unwrap(), call("between", vec![col("a"), int(1), int(2)]));
        for (s, is_try) in [
            ("CAST(a AS decimal(10,2))", false),
            ("a::decimal(10,2)", false),
            ("TRY_CAST(a AS decimal(10,2))", true),
        ] {
            assert_eq!(
                parse_expr(s).unwrap(),
                Expr::Cast {
                    expr: Box::new(col("a")),
                    to: DataType::Decimal(10, 2),
                    mode: if is_try { ir::EvalMode::Try } else { ir::EvalMode::Unspecified },
                    keep_name: false
                }
            );
        }
        assert_eq!(
            parse_expr("SUM(DISTINCT a)").unwrap(),
            Expr::Function { name: "sum".into(), args: vec![col("a")], distinct: true, filter: None }
        );
        for (op, fun) in [
            ("DIV", "div"),
            ("==", "=="),
            ("<>", "!="),
            ("<=>", "<=>"),
            ("||", "concat"),
            ("REGEXP", "rlike"),
            ("RLIKE", "rlike"),
            ("ILIKE", "ilike"),
            ("IS NOT DISTINCT FROM", "<=>"),
        ] {
            assert_eq!(
                parse_expr(&format!("a {op} b")).unwrap(),
                call(fun, vec![col("a"), col("b")]),
                "{op}"
            );
        }
    }

    #[test]
    fn commands() {
        assert_eq!(
            parse_statement("SET a.b=c").unwrap(),
            Statement::Set { key: "a.b".into(), value: Some("c".into()) }
        );
        assert_eq!(
            parse_statement(" sEt a.b = 'c=d' ; ").unwrap(),
            Statement::Set { key: "a.b".into(), value: Some("'c=d'".into()) }
        );
        assert_eq!(parse_statement("SET a.b").unwrap(), Statement::Set { key: "a.b".into(), value: None });
        assert_eq!(parse_statement("RESET").unwrap(), Statement::Reset { key: None });
        assert_eq!(parse_statement("RESET a.b;").unwrap(), Statement::Reset { key: Some("a.b".into()) });
        assert_eq!(parse_statement("CLEAR   CACHE;").unwrap(), Statement::ClearCache);
        assert_eq!(
            parse_statement("CACHE lazy TABLE db.`a.b`;").unwrap(),
            Statement::CacheTable { name: vec!["db".into(), "a.b".into()] }
        );
        assert_eq!(
            parse_statement("UNCACHE TABLE IF EXISTS x").unwrap(),
            Statement::UncacheTable { name: vec!["x".into()], if_exists: true }
        );
        assert_eq!(
            parse_statement("CREATE OR REPLACE TEMP VIEW v AS SELECT 1").unwrap(),
            Statement::CreateTempView {
                name: vec!["v".into()],
                global: false,
                replace: true,
                if_not_exists: false,
                query: project(None, vec![int(1)]),
            }
        );
        assert_eq!(
            parse_statement("CREATE TEMPORARY VIEW global AS SELECT 1").unwrap(),
            Statement::CreateTempView {
                name: vec!["global".into()],
                global: false,
                replace: false,
                if_not_exists: false,
                query: project(None, vec![int(1)]),
            }
        );
        assert!(parse_statement("CREATE TEMPORARY VIEW IF NOT EXISTS global AS SELECT 1").is_err());
        assert!(
            parse_statement("CREATE OR REPLACE TEMP VIEW IF NOT EXISTS v AS SELECT 1")
                .unwrap_err()
                .message()
                .contains("CREATE_VIEW_WITH_IF_NOT_EXISTS_AND_REPLACE")
        );
        assert!(parse_statement("DROP TEMPORARY VIEW v").is_err());
        assert_eq!(
            parse_statement("DROP TEMPORARY FUNCTION IF EXISTS db.f").unwrap(),
            Statement::DropFunction { name: ir::split_name("db.f").unwrap(), if_exists: true }
        );
        assert_eq!(
            parse_statement("DROP TABLE IF EXISTS x").unwrap(),
            Statement::DropTable { name: vec!["x".into()], if_exists: true }
        );
        assert_eq!(
            parse_statement("DROP FUNCTION db.f").unwrap(),
            Statement::DropFunction { name: ir::split_name("db.f").unwrap(), if_exists: false }
        );
        for (sql, id) in [
            ("CREATE TABLE t USING parquet AS SELECT CAST(1.9 AS INT) a", "ctas"),
            ("CREATE TABLE x (a INT)", "statement"),
            ("CREATE VIEW v AS SELECT 1", "statement"),
            ("CREATE VIEW v AS SELECT INTERVAL '1' HOUR", "statement"),
            ("CACHE TABLE t AS SELECT 1", "statement"),
            ("DROP INDEX x", "drop"),
            ("SELECT /*+ REPARTITION(2) */ 1", "sql-hint"),
            ("/*+ COALESCE(1) */ SELECT 1", "sql-hint"),
            ("CREATE TEMP VIEW v AS SELECT /*+ BROADCAST(t) */ * FROM t", "sql-hint"),
        ] {
            let e = parse_statement(sql).unwrap_err();
            assert_eq!(e.code(), tonic::Code::Unimplemented, "{sql}: {e}");
            assert!(e.message().contains(&format!("[U-{id}]")), "{sql}: {e}");
        }
        assert!(parse_expr("1 /*+ hint */").unwrap_err().message().contains("[U-sql-hint]"));
        parse_query("SELECT /* ordinary */ '/*+ text */', 1 AS `/*+ id */` -- /*+ ignored */").unwrap();
    }

    #[test]
    fn spark_predicate_precedence_and_pagination() {
        assert_eq!(
            parse_expr("a BETWEEN b AND c = d").unwrap(),
            parse_expr("a BETWEEN b AND (c = d)").unwrap()
        );
        assert_eq!(
            parse_expr("a BETWEEN b AND c <=> d").unwrap(),
            parse_expr("a BETWEEN b AND (c <=> d)").unwrap()
        );
        assert_ne!(
            parse_expr("(a BETWEEN b AND c) = d").unwrap(),
            parse_expr("a BETWEEN b AND c = d").unwrap()
        );
        for s in [
            "SELECT 1 IS NULL IS NULL",
            "SELECT NULL BETWEEN 0 AND 1 IS NULL",
            "SELECT id FROM range(2) OFFSET 1 ROWS",
        ] {
            assert!(parse_query(s).unwrap_err().message().contains("PARSE_SYNTAX_ERROR"));
        }
        parse_query("SELECT (1 IS NULL) IS NULL").unwrap();
        parse_query("SELECT offset+1 FROM (SELECT id AS offset FROM range(2)) LIMIT 1").unwrap();
    }

    #[test]
    fn named_function_arguments_parse_to_named_arg() {
        let plan = parse_query("SELECT mask('Abc', lowerChar => 'q')").unwrap();
        assert!(matches!(plan.node, Node::Project { .. }));
    }

    #[test]
    fn errors() {
        for s in ["", "SELECT * FROM", "SELECT 1; SELECT 2"] {
            let err = parse_statement(s).unwrap_err();
            assert_eq!(err.code(), Code::InvalidArgument, "{s}: {err}");
            assert!(err.message().starts_with("[PARSE_SYNTAX_ERROR]"), "{s}: {err}");
        }
        for s in
            ["a +", "a AS b c", "a,b", "a;", "DATE '2023-02-29'", "123456789012345678901234567890123456789"]
        {
            assert_eq!(parse_expr(s).unwrap_err().code(), Code::InvalidArgument, "{s}");
        }
    }

    #[test]
    fn unsupported() {
        for s in [
            "SET",
            "SET -v",
            "SET VAR a=1",
            "SET VARIABLE a=1",
            "CREATE TEMP VIEW v(a) AS SELECT 1",
            "WITH RECURSIVE t AS (SELECT 1) SELECT * FROM t",
            "WITH t(c INT) AS (SELECT 1) SELECT * FROM t",
            "SELECT 1 LIMIT ALL",
            "SELECT a FROM t GROUP BY ROLLUP(a)",
            "SELECT a FROM t GROUP BY CUBE(a)",
            "SELECT a FROM t GROUP BY GROUPING SETS ((a),())",
            "SELECT * EXCEPT (a) FROM t",
            "SELECT * FROM t SORT BY a",
            "SELECT * FROM t DISTRIBUTE BY a",
            "SELECT * FROM t CLUSTER BY a",
            "SELECT * FROM t TABLESAMPLE (10 PERCENT)",
            "SELECT sum(a) OVER w FROM t WINDOW w AS (ORDER BY a GROUPS CURRENT ROW)",
            "SELECT * FROM t PIVOT (sum(a) FOR k IN (1, 2))",
            "SELECT a FROM t LIMIT k",
        ] {
            let err = parse_statement(s).unwrap_err();
            assert_eq!(err.code(), Code::Unimplemented, "{s}: {err}");
            assert!(err.message().contains("sql "), "{s}: {err}");
        }
        for s in [
            "first(a IGNORE NULLS)",
            "x LIKE ANY ('a', 'b')",
            "(a, b) IN (SELECT a, b FROM t)",
            "sum(a) OVER (ORDER BY a GROUPS CURRENT ROW)",
            "max(a) IGNORE NULLS",
            "percentile(0.5) WITHIN GROUP (ORDER BY a)",
        ] {
            let err = parse_expr(s).unwrap_err();
            assert_eq!(err.code(), Code::Unimplemented, "{s}: {err}");
        }
    }
}
