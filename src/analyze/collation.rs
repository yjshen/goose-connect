//! Spark 4.3.0 collations in the analyzer: `CollationTypeCoercion`, the `collate` and
//! `collation` builders, and the plan-level boundary.
//!
//! A collated string is a plain Utf8 value whose type carries the collation, so every
//! reader of one has to be admitted here. Comparisons run on the value itself
//! (`UTF8_BINARY`) or on its `spark.collation_key@1` key (`UTF8_BINARY_RTRIM`); every other
//! collation is a type tag only, and anything that would compare, order, hash or search
//! under it is refused with `U-collation`.

use super::*;
use crate::ir::Collation;

fn refuse(what: impl std::fmt::Display) -> Status {
    unsupported("collation", format!("collated string in {what}"))
}

/// `CollationStrength`, plus `Weak` for a default-collated operand this port cannot rank:
/// it is never explicit, so it only ever loses to an explicit collation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Strength {
    Explicit,
    Implicit,
    Default,
    Weak,
}

/// The collation context of an operand: the one string type its strings share. `None` is
/// Spark's indeterminate collation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Context {
    collation: Option<Collation>,
    strength: Strength,
}

impl Context {
    // `CollationStrength.priority`; an indeterminate collation ranks right after explicit.
    fn priority(self) -> u8 {
        match (self.collation, self.strength) {
            (_, Strength::Explicit) => 0,
            (None, _) => 1,
            (_, Strength::Implicit) => 2,
            _ => 3,
        }
    }

    fn letter(self) -> Result<&'static str> {
        match self.strength {
            Strength::Explicit => Ok("E"),
            Strength::Implicit => Ok("I"),
            Strength::Default => Ok("D"),
            Strength::Weak => Err(refuse("an expression of unknown collation strength")),
        }
    }
}

/// The collation of the strings in `t`: `None` without strings. Only a string or arrays of
/// one have a single context; a map or struct needs the structural merge, which is refused.
fn string_collation(t: &T) -> Result<Option<Collation>> {
    fn has_string(t: &T) -> bool {
        match t {
            T::String | T::CollatedString(_) => true,
            T::Array(e, _) => has_string(e),
            T::Map(k, v, _) => has_string(k) || has_string(v),
            T::Struct(fields) => fields.iter().any(|f| has_string(&f.ty)),
            _ => false,
        }
    }
    match t {
        T::String => Ok(Some(Collation::Utf8Binary)),
        T::CollatedString(c) => Ok(Some(*c)),
        T::Array(e, _) => string_collation(e),
        T::Map(..) | T::Struct(_) if has_string(t) => Err(refuse("a map or struct operand")),
        _ => Ok(None),
    }
}

/// `t` with every string collated as `c`.
fn with_collation(t: &T, c: Collation) -> T {
    match t {
        T::String | T::CollatedString(_) => T::CollatedString(c),
        T::Array(e, n) => T::Array(Box::new(with_collation(e, c)), *n),
        other => other.clone(),
    }
}

/// `findCollationContext` for one operand. A collated value is always a `collate` call (which
/// records its strength), a cast, a column or a typed NULL; a default string is ranked only
/// when its source form is a literal or a column. A reference is a column only when it was
/// written as one: GROUP BY binds a whole grouping expression as a reference to its slot,
/// and Spark still ranks the expression that was written.
fn context(ir: &E, x: &Expr) -> Result<Option<Context>> {
    let Some(collation) = string_collation(&x.ty)? else { return Ok(None) };
    let strength = if types::contains_collation(&x.ty) {
        match &x.kind {
            Kind::Call(b, _) if b.def.id == Func::Collate => {
                match b.params.options.first().map(|(_, v)| v.as_str()) {
                    Some("E") => Strength::Explicit,
                    Some("I") => Strength::Implicit,
                    Some("D") => Strength::Default,
                    _ => return Err(Status::internal("collate call without a strength")),
                }
            }
            Kind::Call(b, _) if b.def.id == Func::Cast => Strength::Implicit,
            Kind::ScalarSubquery { .. } => Strength::Implicit,
            Kind::Ref(_) | Kind::OuterRef { .. } => match ir {
                E::Column { .. } | E::LambdaVar(_) => Strength::Implicit,
                E::Function { name, .. } if name.eq_ignore_ascii_case("collate") => Strength::Explicit,
                _ => return Err(refuse("a grouping expression of unknown collation strength")),
            },
            Kind::Lit(_) => Strength::Default,
            _ => return Err(refuse("an expression of unknown collation strength")),
        }
    } else {
        match (ir, &x.kind) {
            (E::Literal(_), Kind::Lit(_)) => Strength::Default,
            (E::Column { .. }, Kind::Ref(_) | Kind::OuterRef { .. }) => Strength::Implicit,
            _ => Strength::Weak,
        }
    };
    Ok(Some(Context { collation: Some(collation), strength }))
}

// `getWinningStringType`.
fn merge(l: Context, r: Context) -> Result<Context> {
    if l.strength == Strength::Weak || r.strength == Strength::Weak {
        let (weak, other) = if l.strength == Strength::Weak { (l, r) } else { (r, l) };
        return match other.strength {
            Strength::Explicit => Ok(other),
            _ if other.collation == weak.collation => Ok(weak),
            _ => Err(refuse("an expression of unknown collation strength")),
        };
    }
    match l.priority().cmp(&r.priority()) {
        std::cmp::Ordering::Less => Ok(l),
        std::cmp::Ordering::Greater => Ok(r),
        _ if l.collation == r.collation => Ok(l),
        _ => match (l.strength, l.collation, r.collation) {
            (Strength::Explicit, Some(a), Some(b)) => Err(plain_analysis(
                "COLLATION_MISMATCH.EXPLICIT",
                [format!("\"STRING COLLATE {}\", \"STRING COLLATE {}\"", a.name(), b.name())],
            )),
            _ => Ok(Context { collation: None, strength: Strength::Implicit }),
        },
    }
}

// `findLeastCommonStringType`: the operands fold left to right.
fn winner(contexts: impl IntoIterator<Item = Context>) -> Result<Option<Context>> {
    let mut it = contexts.into_iter();
    let Some(first) = it.next() else { return Ok(None) };
    it.try_fold(first, merge).map(Some)
}

/// `x` as the default `STRING` type of the same shape.
fn strip(x: Expr, ctx: &Ctx) -> Result<Expr> {
    if !types::contains_collation(&x.ty) {
        return Ok(x);
    }
    let plain = types::strip_collation(&x.ty);
    match x.kind {
        // The value under a `collate` call, so that a caller sees the call it retyped.
        Kind::Call(b, mut args) if b.def.id == Func::Collate && args[0].ty == plain => Ok(args.remove(0)),
        kind => scalar::collate(Expr { kind, ..x }, plain, "D", ctx),
    }
}

/// What `coerce` leaves for the caller to do once the call has its label and is bound.
pub(super) enum Coerced {
    Unchanged,
    /// The operands were bound as default strings; the result takes this collation back.
    Retag(Collation, &'static str),
    /// A comparison of operands whose collation Spark cannot determine. `Some` is the
    /// comparison Spark names when it is not the call itself.
    Indeterminate(Option<String>),
}

impl Coerced {
    pub(super) fn check(&self, label: &str) -> Result<()> {
        match self {
            Self::Indeterminate(named) => Err(plain_analysis(
                "INDETERMINATE_COLLATION_IN_EXPRESSION",
                [format!("\"{}\"", named.as_deref().unwrap_or(label))],
            )),
            _ => Ok(()),
        }
    }

    pub(super) fn apply(self, x: Expr, ctx: &Ctx) -> Result<Expr> {
        let Self::Retag(collation, strength) = self else { return Ok(x) };
        let target = with_collation(&x.ty, collation);
        if target == x.ty { Ok(x) } else { scalar::collate(x, target, strength, ctx) }
    }
}

enum Class {
    // `collateToSingleType` callers that only compare their operands.
    Compare,
    Between,
    // `collateToSingleType` callers whose result holds the operands' strings.
    Pass,
    // One string operand, returned as it is.
    Single,
}

/// The collation step of every scalar call, between binding its operands and the call
/// itself: `Some` ends the call, with the bound `collate` or `collation` or with an error,
/// and `coerced` otherwise says what `expand_marked` has left to do. Out of line and with a
/// pointer-sized result, because the caller's frame is paid once per nesting level of an
/// expression.
#[inline(never)]
pub(super) fn prepare(
    name: &str,
    ir: &[E],
    args: &mut [Expr],
    names: &mut [String],
    coerced: &mut Coerced,
    ctx: &Ctx,
) -> Option<Box<Result<(String, Expr)>>> {
    if matches!(name, "collate" | "collation")
        && let (Some(e), Some(x)) = (ir.first(), args.first())
        && let Some(sql) = field_sql(e, x)
    {
        names[0] = sql;
    }
    match builtin(name, args, names, ctx) {
        Ok(None) => {}
        Ok(Some(bound)) => return Some(Box::new(Ok(bound))),
        Err(e) => return Some(Box::new(Err(e))),
    }
    match coerce(name, ir, args, names, ctx) {
        Ok(c) => {
            *coerced = c;
            None
        }
        Err(e) => Some(Box::new(Err(e))),
    }
}

/// Spark's name of a nested field written as a column, which is otherwise named by its last
/// part alone: `s.a` for a struct field and `m[k]` for a map value. `None` is any other
/// operand.
fn field_sql(ir: &E, x: &Expr) -> Option<String> {
    let E::Column { name, .. } = ir else { return None };
    // The steps of the bound extraction, outermost first.
    let (mut steps, mut at) = (vec![], x);
    while let Kind::Call(b, args) = &at.kind {
        let step = match (b.def.id, args.as_slice()) {
            (Func::StructExtract | Func::ArrayStructExtract, [_]) => {
                format!(".{}", b.params.options.iter().find(|(k, _)| k == "name")?.1)
            }
            (Func::Subscript, [_, Expr { kind: Kind::Lit(L::String(key)), .. }]) => format!("[{key}]"),
            _ => return None,
        };
        steps.push(step);
        at = &args[0];
    }
    if steps.is_empty() || !matches!(at.kind, Kind::Ref(_) | Kind::OuterRef { .. }) {
        return None;
    }
    // Every step took one part of the name, and the column is the part before them.
    let column = name.len().checked_sub(steps.len() + 1)?;
    Some(std::iter::once(name[column].clone()).chain(steps.into_iter().rev()).collect())
}

/// Whether `builtin` binds `name`, which the function table then does not list. Out of line
/// like `prepare`.
#[inline(never)]
pub(super) fn unlisted(name: &str) -> bool {
    matches!(name, "collation" | TYPED_LITERAL)
}

/// The names of this module's internal calls are no Spark routines: a frontend refuses a
/// user's call to one the way Spark's function lookup does.
pub(crate) fn check_routine(name: &str) -> Result<()> {
    if name.eq_ignore_ascii_case(TYPED_LITERAL) || name.eq_ignore_ascii_case(Func::CollationKey.definition().name) {
        return Err(crate::errors::frontend(
            crate::errors::SparkExceptionKind::PlainAnalysis,
            "UNRESOLVED_ROUTINE",
            [format!("`{name}`"), "[`system`.`builtin`, `system`.`session`, `spark_catalog`.`default`]".into()],
        ));
    }
    Ok(())
}

/// Unboxes the result of `prepare` straight into the caller's return slot.
#[inline(never)]
pub(super) fn finished(done: Box<Result<(String, Expr)>>) -> Result<(String, Expr)> {
    *done
}

/// Applies `CollationTypeCoercion` to a call that has a collated operand. The operands
/// leave as default strings (or collation keys), `names` takes Spark's label of a retyped
/// literal, and the returned `Coerced` says what is left to do.
fn coerce(name: &str, ir: &[E], args: &mut [Expr], names: &mut [String], ctx: &Ctx) -> Result<Coerced> {
    if !args.iter().any(|x| types::contains_collation(&x.ty)) {
        return Ok(Coerced::Unchanged);
    }
    let class = match name {
        "=" | "==" | "<=>" | "<" | "<=" | ">" | ">=" | "!=" | "<>" | "in" => Class::Compare,
        "between" if args.len() == 3 => Class::Between,
        // Spark reports a mix of arrays and strings with the types coercion gave them.
        "concat" if args.iter().any(|x| types::is_complex(&x.ty)) && !args.iter().all(|x| types::is_complex(&x.ty)) => {
            return Err(refuse("concat of arrays and strings"));
        }
        "concat" | "array" => Class::Pass,
        "reverse" => Class::Single,
        "[]" => match args {
            // `ExtractValue` takes a struct field only as a non-null string literal, which
            // a `collate` call is not.
            [base, index] if types::contains_collation(&index.ty) => {
                return Err(match (&base.ty, &ir[1]) {
                    (T::Struct(_), E::Function { name, .. }) if name.eq_ignore_ascii_case("collate") => {
                        plain_analysis("INVALID_EXTRACT_FIELD_TYPE", [format!("\"{}\"", names[1])])
                    }
                    _ => refuse("an element access by a collated string"),
                });
            }
            [base, index] if matches!(base.ty, T::Array(..)) && types::is_integral(&index.ty) => Class::Single,
            _ => return Err(refuse("an element access other than an array element by an integer")),
        },
        "isnull" | "isnotnull" | "typeof" => return Ok(Coerced::Unchanged),
        "map" if args.len() % 2 == 0 => {
            // Spark coerces keys and values apart, so an explicit mismatch is reported first.
            for offset in [0, 1] {
                let side = (offset..args.len()).step_by(2);
                winner(side.map(|i| context(&ir[i], &args[i])).collect::<Result<Vec<_>>>()?.into_iter().flatten())?;
            }
            return Err(refuse("map"));
        }
        // The arity error of an odd `map` comes first; its binder raises it.
        "map" => {
            for x in args.iter_mut() {
                *x = strip(std::mem::replace(x, Expr::null(T::Null)), ctx)?;
            }
            return Ok(Coerced::Unchanged);
        }
        // Refused calls whose explicit mismatch Spark reports before anything else, once
        // the builder has accepted the number of arguments.
        "contains" | "startswith" | "endswith" | "array_join" => {
            let expected = if name == "array_join" { "[2, 3]" } else { "2" };
            if !matches!((name, args.len()), ("array_join", 2 | 3) | (_, 2)) {
                return Err(plain_analysis(
                    "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                    [
                        format!("`{name}`"),
                        expected.into(),
                        args.len().to_string(),
                        "https://spark.apache.org/docs/latest".into(),
                    ],
                ));
            }
            winner(ir.iter().zip(args.iter()).map(|(e, x)| context(e, x)).collect::<Result<Vec<_>>>()?.into_iter().flatten())?;
            return Err(refuse(name));
        }
        _ => return Err(refuse(name)),
    };
    let contexts = ir.iter().zip(args.iter()).map(|(e, x)| context(e, x)).collect::<Result<Vec<_>>>()?;
    // Spark first casts a string beside a number, date or other type to that type (or the
    // reverse); those casts of a collated string are not ported.
    if !matches!(class, Class::Single)
        && contexts.iter().zip(args.iter()).any(|(c, x)| c.is_none() && x.ty != T::Null)
    {
        return Err(refuse(format_args!("{name} with an operand that is not a string")));
    }
    let strings = || contexts.iter().flatten().copied();
    let won = match class {
        // Spark rewrites BETWEEN to two comparisons, each coerced on its own.
        Class::Between => {
            let pair = |i: usize| winner(contexts[0].into_iter().chain(contexts[i]));
            let (low, high) = (pair(1)?, pair(2)?);
            if low.map(|c| c.collation) != high.map(|c| c.collation) {
                return Err(refuse("BETWEEN bounds of different collations"));
            }
            low
        }
        Class::Single if strings().count() != 1 => return Err(refuse(name)),
        _ => winner(strings())?,
    };
    let Some(won) = won else { return Err(refuse(name)) };
    let Some(collation) = won.collation else {
        // `checkIndeterminateCollation`, for the comparisons whose Spark node is the call
        // itself. `!=` is parsed as `NOT (l = r)` and reports the equality; BETWEEN reports
        // the comparison it is rewritten to, which is not ported.
        return match name {
            "=" | "==" | "<=>" | "<" | "<=" | ">" | ">=" | "in" => Ok(Coerced::Indeterminate(None)),
            "!=" | "<>" => Ok(Coerced::Indeterminate(Some(format!("({} = {})", names[0], names[1])))),
            _ => Err(refuse("an expression of indeterminate collation")),
        };
    };
    // Spark coerces only when a non-default collation takes part; an explicit UTF8_BINARY
    // is the same type as the default, and which of the two instances a result reports is
    // an artifact.
    let coerced = strings().any(|c| c.collation != Some(Collation::Utf8Binary));
    let result = matches!(class, Class::Pass | Class::Single);
    if result
        && collation == Collation::Utf8Binary
        && args.iter().any(|x| string_collation(&x.ty).is_ok_and(|c| c.is_some()) && !types::contains_collation(&x.ty))
    {
        return Err(refuse("a mix of default and explicit UTF8_BINARY strings"));
    }
    let scalar_strings = args.iter().all(|x| !types::is_complex(&x.ty));
    let key = match (&class, collation) {
        (_, Collation::Utf8Binary) | (Class::Pass | Class::Single, _) => false,
        (Class::Compare | Class::Between, Collation::Utf8BinaryRtrim) if scalar_strings => true,
        _ => return Err(refuse(format_args!("{name} under {}", collation.name()))),
    };
    for (i, x) in args.iter_mut().enumerate() {
        let Some(own) = contexts[i] else { continue };
        if coerced && own.collation != Some(collation) {
            match (&ir[i], &x.kind) {
                // `changeType` retypes a literal in place, and Spark prints the collation
                // of any string literal that is not UTF8_BINARY. BETWEEN keeps the labels
                // of its unresolved form.
                (E::Literal(L::String(s)), Kind::Lit(_)) => {
                    if collation != Collation::Utf8Binary && !matches!(class, Class::Between) {
                        let quoted = s.replace('\\', "\\\\").replace('\'', "\\'");
                        names[i] = format!("'{quoted}' collate {}", collation.name());
                    }
                }
                // ... and a user cast, whose label then names the new type.
                (E::Cast { .. }, _) => return Err(refuse("a cast retyped by collation coercion")),
                // ... and a Connect literal of a declared collation, relabelled like the first.
                (E::Function { name, .. }, _) if name == TYPED_LITERAL => {
                    return Err(refuse("a collated literal retyped by collation coercion"));
                }
                // Anything else gets a hidden cast.
                _ => {}
            }
        }
        let plain = strip(std::mem::replace(x, Expr::null(T::Null)), ctx)?;
        *x = if key {
            let rtrim = scalar::collate(plain, T::CollatedString(collation), "D", ctx)?;
            Func::CollationKey.bind(vec![rtrim], ctx)?
        } else {
            plain
        };
    }
    if result { Ok(Coerced::Retag(collation, won.letter()?)) } else { Ok(Coerced::Unchanged) }
}

/// The IR call `from_proto` reads a Connect string literal of a declared collation as: the
/// value and the collation name. Spark types such a literal with default strength.
pub(crate) const TYPED_LITERAL: &str = "$collated_literal";

/// The `collate` and `collation` functions, which bind here and not through `expand`.
fn builtin(name: &str, args: &[Expr], names: &[String], ctx: &Ctx) -> Result<Option<(String, Expr)>> {
    match name {
        "collate" => collate(args, names, ctx).map(Some),
        TYPED_LITERAL => {
            let [Expr { kind: Kind::Lit(L::String(value)), .. }, Expr { kind: Kind::Lit(L::String(collation)), .. }] = args
            else {
                return Err(Status::invalid_argument("invalid collated string literal"));
            };
            let collation = Collation::by_name(collation)?;
            // `Literal.sql` prints the collation of any string that is not UTF8_BINARY.
            let label = match collation {
                Collation::Utf8Binary => names[0].clone(),
                _ => format!("'{}' collate {}", value.replace('\\', "\\\\").replace('\'', "\\'"), collation.name()),
            };
            let x = scalar::collate(args[0].clone(), T::CollatedString(collation), "D", ctx)?;
            Ok(Some((label, x)))
        }
        "collation" if args.len() == 1 => {
            let label = format!("collation({})", names[0]);
            let collation = match &args[0].ty {
                T::String | T::Null => Collation::Utf8Binary,
                T::CollatedString(c) => *c,
                other => {
                    return Err(analysis(
                        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                        [
                            format!("\"{label}\""),
                            "first".into(),
                            "\"STRING\"".into(),
                            format!("\"{}\"", names[0]),
                            format!("\"{}\"", types::spark_sql_type(other)),
                        ],
                    ));
                }
            };
            Ok(Some((label, Expr::lit(L::String(format!("SYSTEM.BUILTIN.{}", collation.name())))?)))
        }
        _ => Ok(None),
    }
}

// `CollateExpressionBuilder.build`, then `Collate.checkInputDataTypes`.
fn collate(args: &[Expr], names: &[String], ctx: &Ctx) -> Result<(String, Expr)> {
    let [child, collation] = args else {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                "`collate`".into(),
                "2".into(),
                args.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    };
    if !matches!(collation.ty, T::String | T::CollatedString(_)) {
        return Err(plain_analysis(
            "UNEXPECTED_INPUT_TYPE",
            [
                "first".into(),
                "`collate`".into(),
                "\"STRING\"".into(),
                format!("\"{}\"", names[1]),
                format!("\"{}\"", types::spark_sql_type(&collation.ty)),
            ],
        ));
    }
    let written = match scalar::eval_foldable_str(collation) {
        _ if !collation.foldable() => None,
        Some(Some(s)) => Some(s),
        Some(None) => {
            return Err(plain_analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_NULL",
                [format!("\"{}\"", names[1]), "`collation`".into()],
            ));
        }
        // Foldable, but this port has no value for it.
        None => return Err(refuse("a collation name that is not a literal")),
    };
    let Some(written) = written else {
        return Err(plain_analysis(
            "NON_FOLDABLE_ARGUMENT",
            ["`collate`".into(), "`collationName`".into(), "\"STRING\"".into()],
        ));
    };
    // `AttributeNameParser.parseAttributeName`: backticks pair up around whole parts, and
    // an unquoted dot neither starts nor ends the name nor follows another one.
    let syntax = || plain_analysis("INVALID_ATTRIBUTE_NAME_SYNTAX", [written.clone()]);
    let (mut quoted, mut dot) = (false, true);
    for ch in written.chars() {
        match ch {
            '`' => quoted = !quoted,
            '.' if !quoted && dot => return Err(syntax()),
            _ => {}
        }
        dot = ch == '.' && !quoted;
    }
    if dot && !written.is_empty() {
        return Err(syntax());
    }
    let parts = ir::split_name(&written).map_err(|_| syntax())?;
    let resolved = Collation::resolve(&parts)?;
    let label = format!("collate({}, {})", names[0], parts.last().map_or("", String::as_str));
    match &child.ty {
        T::String | T::CollatedString(_) => {
            let x = scalar::collate(child.clone(), T::CollatedString(resolved), "E", ctx)?;
            Ok((label, x))
        }
        // Spark casts an untyped NULL to the collated type; that cast is not proven here.
        T::Null => Err(refuse("collate of an untyped NULL")),
        other => Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!("\"{label}\""),
                "first".into(),
                "\"STRING\"".into(),
                format!("\"{}\"", names[0]),
                format!("\"{}\"", types::spark_sql_type(other)),
            ],
        )),
    }
}

/// The type of an inline table column, whose cells are never coerced to one collation.
pub(super) fn inline_table_type(cells: &[&T], column: &str) -> Result<Option<T>> {
    if !cells.iter().any(|t| types::contains_collation(t)) {
        return Ok(None);
    }
    let first = cells[0];
    if cells.iter().all(|t| *t == first) {
        return Ok(Some(first.clone()));
    }
    if cells.iter().all(|t| matches!(t, T::CollatedString(_))) {
        return Err(plain_analysis(
            "INVALID_INLINE_TABLE.INCOMPATIBLE_TYPES_IN_INLINE_TABLE",
            [format!("`{column}`")],
        ));
    }
    Err(refuse("inline table cells of different types"))
}

/// The type of a set operation column with a collated side: Spark widens neither side.
pub(super) fn set_column_type(op: &str, i: usize, l: &T, r: &T) -> Result<Option<T>> {
    if !types::contains_collation(l) && !types::contains_collation(r) {
        return Ok(None);
    }
    if l == r {
        return Ok(Some(l.clone()));
    }
    if matches!((l, r), (T::CollatedString(_), T::CollatedString(_))) {
        return Err(incompatible_set_col(op, i, l, r));
    }
    Err(refuse("set operation columns of different types"))
}

/// Refuses a key that `what` would compare, order or hash under a collation.
pub(super) fn check_key(t: &T, what: &str) -> Result<()> {
    if binary(t) { Ok(()) } else { Err(refuse(what)) }
}

/// The value ORDER BY sorts by for a key `x`: `None` is `x` itself.
pub(super) fn sort_key(x: Expr, ctx: &Ctx) -> Result<Option<Expr>> {
    match &x.ty {
        T::CollatedString(Collation::Utf8BinaryRtrim) => Func::CollationKey.bind(vec![x], ctx).map(Some),
        t => check_key(t, "ORDER BY").map(|()| None),
    }
}

// Native Utf8 equality, order and hashing are exactly UTF8_BINARY.
fn binary(t: &T) -> bool {
    match t {
        T::CollatedString(c) => *c == Collation::Utf8Binary,
        T::Array(e, _) => binary(e),
        T::Map(k, v, _) => binary(k) && binary(v),
        T::Struct(fields) => fields.iter().all(|f| binary(&f.ty)),
        _ => true,
    }
}

fn check_expr(e: &Expr) -> Result<()> {
    match &e.kind {
        Kind::Call(_, args) => args.iter().try_for_each(check_expr),
        Kind::With(_, value, body) => {
            check_expr(value)?;
            check_expr(body)
        }
        Kind::Guard(_, _, body) => check_expr(body),
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => check_plan(subquery),
        Kind::InSubquery { expr, subquery, .. } => {
            if types::contains_collation(&expr.ty) || subquery.output.iter().any(|a| types::contains_collation(&a.ty))
            {
                return Err(refuse("an IN subquery"));
            }
            check_expr(expr)?;
            check_plan(subquery)
        }
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => Ok(()),
    }
}

/// The plan-level boundary: an operator that compares, orders or hashes a column admits a
/// collated one only under UTF8_BINARY, and aggregates and windows admit none. Scalar calls
/// are judged where they bind (`prepare` and the gate in `FuncDef::bind_checked`).
pub(super) fn check_plan(stage: &Stage) -> Result<()> {
    use std::collections::HashSet;
    // The ids of this stage's columns that need a collation-aware operator.
    let mut ids: HashSet<Id> = HashSet::new();
    let note = |attrs: &[Attr], ids: &mut HashSet<Id>| {
        ids.extend(attrs.iter().filter(|a| !binary(&a.ty)).map(|a| a.id));
    };
    match &stage.input {
        Input::Leaf(Leaf::Values { columns, rows, .. }) => {
            for row in rows {
                for (id, e) in columns.iter().zip(row) {
                    check_expr(e)?;
                    if !binary(&e.ty) {
                        ids.insert(*id);
                    }
                }
            }
        }
        Input::Leaf(Leaf::Empty(columns)) => {
            ids.extend(columns.iter().filter(|(_, ty)| !binary(ty)).map(|(id, _)| *id));
        }
        Input::Leaf(Leaf::CteRef { columns, .. }) => note(columns, &mut ids),
        // No scan or import produces a collated string: `types::from_arrow` never does,
        // and a LocalRelation schema that names a collation is refused where it is parsed.
        Input::Leaf(Leaf::Range { .. } | Leaf::One | Leaf::Scan(_) | Leaf::Local { .. }) => {}
        Input::Set { left, right, columns, .. } => {
            check_plan(left)?;
            check_plan(right)?;
            note(columns, &mut ids);
        }
        Input::Join { left, right, on, filter, columns, .. } => {
            check_plan(left)?;
            check_plan(right)?;
            if on.iter().any(|c| !binary(&c.ty)) {
                return Err(refuse("a join key"));
            }
            if let Some(filter) = filter {
                check_expr(filter)?;
            }
            note(columns, &mut ids);
        }
        Input::WithCtes { ctes, body, columns, .. } => {
            for cte in ctes {
                check_plan(&cte.plan)?;
            }
            check_plan(body)?;
            note(columns, &mut ids);
        }
    }
    let sorted = |keys: &[SortKey], ids: &HashSet<Id>| {
        if keys.iter().any(|k| ids.contains(&k.id)) { Err(refuse("ORDER BY")) } else { Ok(()) }
    };
    for op in &stage.ops {
        op.exprs().into_iter().try_for_each(check_expr)?;
        match op {
            Op::Let(Binding::Project(items)) => {
                ids.extend(items.iter().filter(|(_, e)| !binary(&e.ty)).map(|(id, _)| *id));
            }
            Op::Let(Binding::Slot { id, expr, .. }) => {
                if !binary(&expr.ty) {
                    ids.insert(*id);
                }
            }
            Op::Aggregate { keys, calls } => {
                if keys.iter().any(|(_, e)| !binary(&e.ty)) {
                    return Err(refuse("GROUP BY or DISTINCT"));
                }
                if calls.iter().any(|(_, c)| {
                    types::contains_collation(&c.ty)
                        || c.arg.as_ref().is_some_and(|x| types::contains_collation(&x.ty))
                }) {
                    return Err(refuse("an aggregate"));
                }
            }
            Op::Window { partition, order, calls } => {
                if partition.iter().chain(order.iter().map(|k| &k.expr)).any(|e| types::contains_collation(&e.ty))
                    || calls.iter().any(|(_, c)| {
                        types::contains_collation(&c.ty) || c.args.iter().any(|x| types::contains_collation(&x.ty))
                    })
                {
                    return Err(refuse("a window"));
                }
            }
            Op::Filter(_) => {}
            Op::Sort(keys) => sorted(keys, &ids)?,
            Op::Limit { order, .. } => sorted(order, &ids)?,
        }
    }
    sorted(&stage.order, &ids)
}
