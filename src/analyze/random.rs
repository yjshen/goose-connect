//! Spark 4.3.0 `rand` / `random` / `randn` / `uniform` / `randstr` analysis
//! (`randomExpressions.scala`): arity, then every input type in order, then
//! foldability in order, then constant evaluation of the foldable arguments.
use super::{facts, simplify};
use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind, analysis, plain_analysis};
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{self, Func, Params};
use crate::spark_kernels::{MAX_RANDSTR_LEN, uniform_range_proof, uniform_type};
use crate::{types, unsupported};
use std::collections::HashMap;
use tonic::Status;

pub(super) fn is_random(name: &str) -> bool {
    matches!(name, "rand" | "random" | "randn" | "uniform" | "randstr")
}

/// Spark `Expression.foldable` of a bound argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fold {
    Yes,
    No,
    /// A constant-only call Goose cannot fold; Connect does not know Spark's answer, so it
    /// never fabricates an analysis error for it.
    Unknown,
}

fn spark_fold(e: &Expr) -> Fold {
    if e.spark_foldable() {
        Fold::Yes
    } else if e.spark_fold() != scalar::SparkFold::Plain || e.row_dependent() {
        Fold::No
    } else {
        Fold::Unknown
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Seed,
    Endpoint,
    Length,
}

const ORDINALS: [&str; 3] = ["first", "second", "third"];

/// Binds a random function and returns its Spark column name, which shows the NULL
/// literal that replaces a NullType seed or endpoint.
///
/// With `deferred`, a `rand` / `randn` seed error, which Spark raises only in CheckAnalysis,
/// is stored there if it is the first: `FunctionResolution` checks an aggregate's FILTER
/// before CheckAnalysis runs. Arity and input type errors leave the aggregate unresolved,
/// so they are raised at once.
pub(super) fn bind(
    name: &str,
    mut a: Vec<Expr>,
    mut arg_names: Vec<String>,
    ctx: &Ctx,
    budget: &mut Budget,
    deferred: Option<&mut Option<Status>>,
) -> Result<(String, Expr)> {
    let (func, roles, expected): (_, &[(Role, &str)], _) = match name {
        "rand" | "random" => (Func::Rand, &[(Role::Seed, "seed")], "[0, 1]"),
        "randn" => (Func::Randn, &[(Role::Seed, "seed")], "[0, 1]"),
        "uniform" => (Func::Uniform, &[(Role::Endpoint, "min"), (Role::Endpoint, "max"), (Role::Seed, "seed")], "[2, 3]"),
        "randstr" => (Func::RandStr, &[(Role::Length, "length"), (Role::Seed, "seed")], "[1, 2]"),
        _ => return Err(Status::internal(format!("not a random function: {name}"))),
    };
    let required = roles.iter().filter(|(r, _)| *r != Role::Seed).count();
    if a.len() < required || a.len() > roles.len() {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                format!("`{name}`"),
                expected.into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    }
    // `random` is an alias: Spark shows the expression as `rand`.
    let shown = if name == "random" { "rand" } else { name };
    // `TypeCoercionHelper`: a NullType seed or endpoint becomes a typed NULL literal before
    // the type and foldability checks, so their `sqlExpr` shows `NULL`. A NullType length
    // instead gets `RandStr`'s implicit `Cast`.
    for (i, x) in a.iter_mut().enumerate() {
        if x.ty == T::Null && roles[i].0 != Role::Length {
            *x = Expr::null(if roles[i].0 == Role::Seed { T::Int } else { T::Double });
            arg_names[i] = "NULL".into();
        }
    }
    let label = format!("{shown}({})", arg_names.join(", "));
    // `ExpectsInputTypes`: report the first mismatching input.
    for (i, x) in a.iter().enumerate() {
        let (ok, required_type) = match roles[i].0 {
            Role::Seed => (matches!(x.ty, T::Int | T::Long | T::Null), r#"("INT" or "BIGINT")"#),
            Role::Endpoint => (types::is_numeric(&x.ty) || x.ty == T::Null, r#""NUMERIC""#),
            // Implicitly cast to INT: any numeric or string input.
            Role::Length => (types::is_numeric(&x.ty) || matches!(x.ty, T::String | T::Null), r#""INT""#),
        };
        if !ok {
            return Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                [
                    format!(r#""{label}""#),
                    ORDINALS[i].into(),
                    required_type.into(),
                    format!(r#""{}""#, arg_names[i]),
                    format!(r#""{}""#, types::spark_sql_type(&x.ty)),
                ],
            ));
        }
    }
    match check_and_bind(name, func, roles, a, &arg_names, &label, ctx, budget) {
        // `rand` / `randn` check only their seed's type in `checkInputDataTypes`; CheckAnalysis
        // checks its foldability later. An unseeded draw stands in; it is never lowered.
        Err(e) if matches!(func, Func::Rand | Func::Randn) && let Some(slot) = deferred => {
            slot.get_or_insert(e);
            let mut x = Func::Rand.definition().bind_with(vec![], Params::default(), ctx)?;
            if let Kind::Call(b, _) = &mut x.kind {
                std::sync::Arc::make_mut(b).occurrence_id = Some(budget.occurrence()?);
            }
            Ok((label, x))
        }
        result => result.map(|x| (label, x)),
    }
}

/// The checks after the input types, in Spark's order, then the bound call.
#[allow(clippy::too_many_arguments)]
fn check_and_bind(
    name: &str,
    func: Func,
    roles: &[(Role, &str)],
    a: Vec<Expr>,
    arg_names: &[String],
    label: &str,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Expr> {
    let sql_expr = format!(r#""{label}""#);
    // Foldability in argument order: `NON_FOLDABLE_INPUT` for `uniform` / `randstr`,
    // CheckAnalysis' `SEED_EXPRESSION_IS_UNFOLDABLE` for `rand` / `randn`.
    for (i, x) in a.iter().enumerate() {
        match spark_fold(x) {
            Fold::Yes => {}
            Fold::Unknown => {
                return Err(unsupported("constant-fold", format!("{name} argument {} foldability", i + 1)));
            }
            Fold::No if matches!(func, Func::Rand | Func::Randn) => {
                return Err(analysis(
                    "SEED_EXPRESSION_IS_UNFOLDABLE",
                    [format!(r#""{}""#, arg_names[i]), sql_expr],
                ));
            }
            Fold::No => {
                return Err(analysis(
                    "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
                    [
                        sql_expr,
                        format!("`{}`", roles[i].1),
                        if func == Func::Uniform { "integer or floating-point" } else { "integer" }.into(),
                        format!(r#""{}""#, arg_names[i]),
                    ],
                ));
            }
        }
    }
    let mut values = Vec::with_capacity(a.len());
    for x in a {
        let literal = matches!(x.kind, Kind::Lit(_));
        check_fallible_parts(&x, name, budget)?;
        let x = fold(x, budget)?;
        match x.kind {
            Kind::Lit(l) => values.push((l, x.ty, literal)),
            _ => return Err(unsupported("constant-fold", format!("{name} constant argument"))),
        }
    }
    let mut params = Params::default();
    let seed_at = roles.len() - 1;
    if func == Func::RandStr {
        let (l, _, literal) = &values[0];
        let length = randstr_length(l, *literal, &sql_expr, ctx.mode == Mode::Ansi)?;
        params.literals.push((0, L::Int(length)));
    }
    if let Some((seed, _, _)) = values.get(seed_at) {
        params.seed = Some(match seed {
            L::Int(v) => i64::from(*v),
            L::Long(v) => *v,
            // `seedExpression.eval().asInstanceOf[Int]` unboxes NULL to 0.
            L::Null(_) => 0,
            _ => return Err(unsupported("constant-fold", format!("{name} seed value"))),
        });
    }
    if func == Func::Uniform {
        // A NULL endpoint keeps its type for `Uniform.dataType`.
        let endpoint = |(l, t, _): &(L, T, bool)| if let L::Null(_) = l { L::Null(t.clone()) } else { l.clone() };
        let (min, max) = (endpoint(&values[0]), endpoint(&values[1]));
        // Spark replaces a NULL-endpoint call with a NULL literal only after analysis, so the
        // draw stays nondeterministic for the aggregate and filter checks; lowering emits the NULL.
        if !matches!(min, L::Null(_)) && !matches!(max, L::Null(_)) {
            let kernel_ty = scalar::uniform_shape(&min)
                .zip(scalar::uniform_shape(&max))
                .and_then(|(min, max)| uniform_type(&min, &max).ok())
                .ok_or_else(|| Status::internal("uniform endpoint types"))?;
            let (Some(lo), Some(hi)) = (scalar::uniform_number(&min), scalar::uniform_number(&max)) else {
                return Err(unsupported("constant-fold", "uniform endpoint value"));
            };
            let (lo, hi) = (lo.to_f64().map_err(Status::internal)?, hi.to_f64().map_err(Status::internal)?);
            if let Err(why) = uniform_range_proof(lo, hi, &kernel_ty, ctx.mode == Mode::Ansi) {
                return Err(unsupported("random-guard", why));
            }
        }
        params.literals = vec![(0, min), (1, max)];
    }
    let mut x = func.definition().bind_with(vec![], params, ctx)?;
    if let Kind::Call(b, _) = &mut x.kind {
        std::sync::Arc::make_mut(b).occurrence_id = Some(budget.occurrence()?);
    }
    Ok(x)
}

fn fold(x: Expr, budget: &mut Budget) -> Result<Expr> {
    let x = simplify::simplify(x, false, &HashMap::new(), &mut facts::Columns::new(), budget)?;
    simplify::fold_integral_cast(x)
}

/// Spark evaluates a foldable argument during analysis, which can reach a fallible part that
/// `simplify` drops unevaluated (`IF(1 DIV 0 = 0, 1, 1)`, whose branches are equal). Every
/// fallible part must fold on its own, or the argument fails closed. Its own error is not
/// reported: Spark may never evaluate that part (`IF(true, 1, 1 DIV 0)`).
fn check_fallible_parts(x: &Expr, name: &str, budget: &mut Budget) -> Result<()> {
    if failing_parts(x, budget)? > 0 {
        return Err(unsupported("constant-fold", format!("{name} argument with a fallible part")));
    }
    Ok(())
}

/// The fallible calls in `x` that do not fold to a literal on their own: each one can fail
/// where Spark evaluates `x`.
pub(super) fn failing_parts(x: &Expr, budget: &mut Budget) -> Result<usize> {
    let mut n = 0;
    let mut stack = vec![x];
    while let Some(e) = stack.pop() {
        match &e.kind {
            Kind::Call(b, a) => {
                if b.fallible && !matches!(fold(e.clone(), budget).map(|x| x.kind), Ok(Kind::Lit(_))) {
                    n += 1;
                }
                stack.extend(a);
            }
            Kind::With(_, value, body) => stack.extend([&**value, &**body]),
            Kind::Guard(_, _, x) => stack.push(x),
            _ => {}
        }
    }
    Ok(n)
}

/// `UTF8String.toInt`: trimmed, optionally signed decimal digits. `allow_decimal` (legacy)
/// truncates a well-formed fraction; ANSI `toIntExact` rejects it.
fn utf8_to_int(s: &str, allow_decimal: bool) -> Option<i32> {
    let t = s.trim_matches(|c: char| c.is_ascii_control() || c == ' ');
    let (negative, body) = match t.as_bytes().first()? {
        b'-' => (true, &t[1..]),
        b'+' => (false, &t[1..]),
        _ => (false, t),
    };
    if body.is_empty() && t.len() == 1 {
        return None;
    }
    let (int, frac) = match body.split_once('.') {
        Some((i, f)) if allow_decimal => (i, f),
        _ => (body, ""),
    };
    let digits = |d: &str| d.bytes().all(|b| b.is_ascii_digit());
    if !digits(int) || !digits(frac) {
        return None;
    }
    let mut magnitude: i64 = 0;
    for b in int.bytes() {
        magnitude = magnitude * 10 + i64::from(b - b'0');
        if magnitude > 1 << 31 {
            return None;
        }
    }
    i32::try_from(if negative { -magnitude } else { magnitude }).ok()
}

/// `RandStr.checkInputDataTypes`: `length.eval()` through the implicit `Cast(_, INT)`,
/// then `VALUE_OUT_OF_RANGE` for a negative length. NULL is 0. Connect's size budget applies
/// only to a length Spark accepts.
fn randstr_length(l: &L, literal: bool, sql_expr: &str, ansi: bool) -> Result<i32> {
    // `CastUtils.doubleToIntExact`: floor/ceil bounds, then truncate (NaN fails).
    let integral = |v: f64| (v.floor() <= f64::from(i32::MAX) && v.ceil() >= f64::from(i32::MIN)).then(|| v as i32);
    // ANSI `Cast(_, INT)` overflow, with the value rendered as `QueryErrorsBase.toSQLValue`.
    let overflow = |value: String, source: String| {
        SparkErrorSite::new("CAST_OVERFLOW", SparkExceptionKind::Arithmetic)
            .error(vec![value, source, r#""INT""#.into(), ANSI.into()])
            .into_status()
    };
    let special = |v: f64| {
        if v.is_nan() {
            Some("NaN")
        } else if v.is_infinite() {
            Some(if v > 0.0 { "Infinity" } else { "-Infinity" })
        } else {
            None
        }
    };
    let n = match l {
        L::Null(_) => 0,
        L::Byte(v) => i32::from(*v),
        L::Short(v) => i32::from(*v),
        L::Int(v) => *v,
        L::Long(v) => match i32::try_from(*v) {
            Ok(n) => n,
            Err(_) if ansi => {
                return Err(overflow(format!("{v}L"), r#""BIGINT""#.into()));
            }
            // Legacy `Cast(BIGINT, INT)` wraps like Java `(int)`.
            Err(_) => *v as i32,
        },
        L::Float(v) => match integral(f64::from(*v)) {
            Some(n) => n,
            None if ansi => {
                let v = special(f64::from(*v)).map_or_else(|| crate::spark_kernels::float32_name(*v), str::to_owned);
                return Err(overflow(v, r#""FLOAT""#.into()));
            }
            // Legacy Java `(int)` saturates and maps NaN to 0, exactly as Rust `as`.
            None => *v as i32,
        },
        L::Double(v) => match integral(*v) {
            Some(n) => n,
            None if ansi => {
                let value = match special(*v) {
                    Some(s) => s.to_owned(),
                    None => format!("{}D", crate::scalar::literal_sql(l)?),
                };
                return Err(overflow(value, r#""DOUBLE""#.into()));
            }
            None => *v as i32,
        },
        L::Decimal { value, precision, scale } if *scale >= 0 => {
            let pow = 10i128.checked_pow(*scale as u32).ok_or_else(|| Status::internal("decimal scale"))?;
            if !ansi {
                // Legacy `Decimal.toInt` is `toLong.toInt`: exact truncation, then wrap.
                (value / pow) as i32
            } else {
                // ANSI `Decimal.roundToInt` truncates a compact (unscaled long) value exactly
                // and a `BigDecimal`-backed one, such as every SQL literal, through `toDouble`.
                // A computed value's representation is unknown where the two disagree.
                if !literal && *precision >= 16 && *scale >= 7 {
                    return Err(unsupported("constant-fold", "randstr length rounds by decimal representation"));
                }
                let double = format!("{value}e-{scale}").parse::<f64>().map_err(|e| Status::internal(e.to_string()))?;
                match integral(double) {
                    Some(n) => n,
                    None => {
                        let source = format!(r#""DECIMAL({precision},{scale})""#);
                        return Err(overflow(format!("{}BD", crate::scalar::literal_sql(l)?), source));
                    }
                }
            }
        }
        L::String(s) => match utf8_to_int(s, !ansi) {
            Some(n) => n,
            // Legacy yields NULL, which is length 0.
            None if !ansi => 0,
            None => {
                let quoted = format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"));
                return Err(SparkErrorSite::new("CAST_INVALID_INPUT", SparkExceptionKind::NumberFormat)
                    .error(vec![quoted, r#""STRING""#.into(), r#""INT""#.into(), ANSI.into()])
                    .into_status());
            }
        },
        _ => return Err(unsupported("constant-fold", "randstr length value")),
    };
    if n < 0 {
        return Err(analysis(
            "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE",
            [sql_expr.to_owned(), "`length`".into(), "[0, 2147483647]".into(), n.to_string()],
        ));
    }
    if n as u32 > MAX_RANDSTR_LEN {
        return Err(unsupported("randstr-size", format!("randstr length above {MAX_RANDSTR_LEN}")));
    }
    Ok(n)
}
