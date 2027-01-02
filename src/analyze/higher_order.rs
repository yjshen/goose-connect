//! Higher-order functions: lexical lambda binding, type inference and Spark 4.3.0 analysis
//! diagnostics (`ResolveLambdaVariables`, `LambdaBinder`, `higherOrderFunctions.scala`).
//!
//! Evaluation is not implemented. A call that passes every check becomes a typed,
//! non-foldable placeholder, so the rest of the query is still analyzed as Spark would, and
//! `analyze` then refuses the query with `U-hof-eval`.
use super::*;

const DOCROOT: &str = "https://spark.apache.org/docs/latest";
const VAR: &str = "namedlambdavariable()";

// The Spark class (below `org.apache.spark.sql.catalyst.expressions`) that each built-in
// other than a higher-order function resolves to, with the argument counts its builder
// accepted. Recorded from Spark 4.3.0 by calling every built-in with lambda arguments.
const NON_HOF_CLASSES: &str = include_str!("non_hof_classes.tsv");

pub(super) fn is_higher_order(name: &str) -> bool {
    signature(name).is_some()
}

/// (collection kinds, function slots, accepted argument counts as Spark prints them).
fn signature(name: &str) -> Option<(&'static [Coll], std::ops::RangeInclusive<usize>, &'static str)> {
    use Coll::*;
    Some(match name {
        "transform" | "filter" | "exists" | "forall" => (&[Array], 2..=2, "2"),
        "transform_keys" | "transform_values" | "map_filter" => (&[Map], 2..=2, "2"),
        "zip_with" => (&[Array, Array], 3..=3, "3"),
        "map_zip_with" => (&[Map, Map], 3..=3, "3"),
        "aggregate" | "reduce" => (&[Array, Any], 3..=4, "[3, 4]"),
        "array_sort" => (&[Array], 1..=2, "[1, 2]"),
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Coll {
    Array,
    Map,
    /// The `zero` of `aggregate`.
    Any,
}

/// A function argument after `LambdaBinder`: its Spark SQL text, type and nullability.
struct Bound {
    sql: String,
    ty: T,
    nullable: bool,
}

fn quoted(s: &str) -> String {
    format!("\"{s}\"")
}

fn sql_type(t: &T) -> String {
    quoted(&types::spark_sql_type(t))
}

fn ordinal(index: usize) -> &'static str {
    ["first", "second", "third", "fourth"][index]
}

fn subquery_in_lambda() -> Status {
    plain_analysis("UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.HIGHER_ORDER_FUNCTION", [])
}

fn input_mismatch(call: &str, index: usize, required: String, input: &str, ty: &T) -> Status {
    analysis(
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        [quoted(call), ordinal(index).into(), required, quoted(input), sql_type(ty)],
    )
}

/// The identity of a call in the plan being analyzed: the address of its name, which stays
/// put while the plan around it is taken apart. A copy of a call is another call, unless
/// `Checks` is told what it is a copy of. An address only names a call while that call is
/// alive: the copies of a subquery are forgotten with it, but a call the binder drops
/// without binding it, or a GROUP BY ALL key once its aggregate is bound, leaves an address
/// a later copy may be given. No query is known to bind such a copy.
pub(super) fn call_id(name: &str) -> usize {
    name.as_ptr() as usize
}

fn is_call(name: &str, args: &[E]) -> bool {
    is_higher_order(&name.to_ascii_lowercase()) || args.iter().any(|a| matches!(a, E::Lambda { .. }))
}

/// The calls `bind_higher_order` binds in the expressions of one operator.
fn calls<'a>(exprs: impl IntoIterator<Item = &'a E>) -> Vec<usize> {
    let ids = std::cell::RefCell::new(vec![]);
    for e in exprs {
        any(e, &|e| {
            if let E::Function { name, args, .. } = e
                && is_call(name, args)
            {
                ids.borrow_mut().push(call_id(name));
            }
            false
        });
    }
    ids.into_inner()
}

// The parameter counts `bindInternal` accepts in a function slot.
fn lambda_params(name: &str, slot: usize) -> std::ops::RangeInclusive<usize> {
    match (name, slot) {
        ("transform" | "filter", _) => 1..=2,
        ("exists" | "forall", _) | ("aggregate" | "reduce", 1) => 1..=1,
        ("map_zip_with", _) => 3..=3,
        _ => 2..=2,
    }
}

// An argument Spark resolves without an error of its own: parameters, columns, literals,
// casts, operators, CASE, and the constructors that take any number of arguments.
// `columns` is whether a column name is known to be unambiguous; a name that is none of
// `params`, the parameters of the enclosing lambda, is a column. With `unbound`, `e` is the
// body of a lambda Spark has not bound, where it resolves the calls and none of the names.
fn plain_body(e: &E, columns: bool, unbound: bool, params: &[String]) -> bool {
    match e {
        E::LambdaVar(name) => {
            let param = |p: &String| p.eq_ignore_ascii_case(&name[0]);
            unbound || name.len() == 1 && (columns || params.iter().any(param))
        }
        E::Column { name, plan_id: None } => unbound || columns && name.len() == 1,
        E::Literal(_) => true,
        E::Cast { expr, .. } => plain_body(expr, columns, unbound, params),
        E::Function { name, args, distinct: false, filter: None } => {
            let known = match (name.to_ascii_lowercase().as_str(), args.len()) {
                ("+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "=" | "==" | "and" | "or", 2)
                | ("not", 1)
                | ("array", _) => true,
                ("map" | "named_struct", n) => n % 2 == 0,
                ("when", n) => n >= 2,
                _ => false,
            };
            known && args.iter().all(|a| plain_body(a, columns, unbound, params))
        }
        _ => false,
    }
}

/// Whether Spark may raise an error while it resolves this call (`name` in lower case),
/// judged from its syntax alone: a lambda outside a higher-order function, a wrong
/// argument or parameter count, a repeated parameter, a subquery, or an argument with a
/// field access, a call or a lambda of its own, or with a column where `columns` are not
/// known to be unambiguous. Only a call that is none of these is known to reach
/// `CheckAnalysis`.
fn hazard(name: &str, args: &[E], columns: bool) -> bool {
    let Some((colls, arity, _)) = signature(name) else { return true };
    if !arity.contains(&args.len()) || args.iter().any(has_subquery) {
        return true;
    }
    let (collections, functions) = args.split_at(colls.len());
    collections.iter().any(|a| !plain_body(a, columns, false, &[]))
        || functions.iter().enumerate().any(|(slot, f)| match f {
            E::Lambda { params, body, .. } => {
                let names: Vec<String> = params.iter().map(|p| p.to_ascii_lowercase()).collect();
                !lambda_params(name, slot).contains(&params.len())
                    || !params.iter().all(|p| plain_name(p))
                    || (1..names.len()).any(|i| names[..i].contains(&names[i]))
                    || !plain_body(body, columns, false, params)
            }
            other => !plain_body(other, columns, false, &[]),
        })
}

/// Every call of `plans` and `exprs`, subquery plans included, in a fixed order: its
/// identity and whether it has a resolution hazard. A lambda outside every call is a hazard
/// of its own; one inside a function argument is part of the hazard of that call. Also
/// whether a column name may be ambiguous, which Spark reports while it resolves the plan:
/// there is a join, or an operator may give two of its output columns the same name
/// (`SELECT 1 AS a, 2 AS a`). An inline table names its columns apart; only its alias
/// (`t(a, a)`) can repeat one. The names of a star, of a generator and of an expression
/// without a stated name are not known here, and count as repeated next to another. The
/// binder also compares the names of every scope it binds an expression in
/// (`Checks::enter`).
// Each call with its hazard where column names are unambiguous, and where they may not be.
type Calls = Vec<(usize, bool, bool)>;

fn all_calls<'a>(mut plans: Vec<&'a ir::Plan>, exprs: &[&'a E]) -> (Calls, bool) {
    fn walk<'a>(e: &'a E, inside: bool, out: &mut Calls, plans: &mut Vec<&'a ir::Plan>) {
        match e {
            E::Literal(_) | E::Interval(_) | E::Column { .. } | E::Star { .. } | E::LambdaVar(_) => {}
            E::Alias { expr, .. }
            | E::MultiAlias { expr, .. }
            | E::Cast { expr, .. }
            | E::NamedArg { value: expr, .. } => walk(expr, inside, out, plans),
            E::Function { name, args, distinct, filter } => {
                if is_call(name, args) {
                    let lower = name.to_ascii_lowercase();
                    let hazard = |columns| *distinct || filter.is_some() || hazard(&lower, args, columns);
                    out.push((call_id(name), hazard(true), hazard(false)));
                }
                for a in args {
                    match a {
                        E::Lambda { body, .. } => walk(body, true, out, plans),
                        _ => walk(a, inside, out, plans),
                    }
                }
                if let Some(f) = filter {
                    walk(f, inside, out, plans);
                }
            }
            E::Window { function, spec, .. } => {
                walk(function, inside, out, plans);
                for a in spec.partition.iter().chain(spec.order.iter().map(|o| &o.expr)) {
                    walk(a, inside, out, plans);
                }
            }
            E::ScalarSubquery(p) | E::Exists { subquery: p, .. } => plans.push(p),
            E::InSubquery { expr, subquery, .. } => {
                walk(expr, inside, out, plans);
                plans.push(subquery);
            }
            E::Lambda { body, .. } => {
                if !inside {
                    out.push((std::ptr::from_ref::<E>(body) as usize, true, true));
                }
                walk(body, inside, out, plans);
            }
        }
    }
    // The names an expression gives its output columns, where it states them.
    fn names(e: &E) -> Vec<&str> {
        match e {
            E::Alias { name, .. } => vec![name],
            E::MultiAlias { names, .. } => names.iter().map(String::as_str).collect(),
            E::Column { name, .. } => name.last().map(String::as_str).into_iter().collect(),
            // A SQL cast of a column is projected under the name of the column too.
            E::Cast { expr, .. } => names(expr),
            _ => vec![],
        }
    }
    // Whether two output columns of `items` may have the same name. Nothing reads the names
    // `unread` items generate, so only the names they state count.
    fn clash<'e>(items: impl IntoIterator<Item = &'e E>, unread: bool) -> bool {
        let (mut named, mut unnamed, mut star, mut count) = (vec![], 0, false, 0);
        for e in items {
            let stated = names(e);
            count += 1;
            star |= matches!(e, E::Star { .. });
            unnamed += usize::from(stated.is_empty());
            named.extend(stated);
        }
        !unread && (star || unnamed > 0) && count > 1 || repeated(named)
    }
    let (mut out, mut ambiguous_cols) = (vec![], false);
    for e in exprs {
        walk(e, false, &mut out, &mut plans);
    }
    // No operator reads the output names of the projection that is the whole plan, but its
    // own items may read an alias it states.
    let root = plans.first().copied();
    // A work list: a chain of unary nodes may be deeper than the stack.
    while let Some(p) = plans.pop() {
        let mut exprs: Vec<&E> = vec![];
        match &p.node {
            Node::LocalRelation { schema, .. } => {
                // Without a schema the names are those of the data.
                ambiguous_cols |=
                    schema.as_ref().is_none_or(|fields| repeated(fields.iter().map(|f| f.name.as_str())));
            }
            Node::Range { .. }
            | Node::Table { .. }
            | Node::Files(_)
            | Node::Empty { .. } => {}
            Node::TableFunction { args, .. } => exprs.extend(args),
            Node::Values(rows) => exprs.extend(rows.iter().flatten()),
            Node::Project { input, exprs: items } => {
                ambiguous_cols |= clash(items, root.is_some_and(|r| std::ptr::eq(r, p)));
                plans.extend(input.as_deref());
                exprs.extend(items);
            }
            Node::LateralView { input, generator, aliases, .. } => {
                ambiguous_cols |= !aliases.is_empty();
                plans.push(input);
                exprs.push(generator);
            }
            Node::WithColumns { input, exprs: items } => {
                ambiguous_cols |= clash(items, false);
                plans.push(input);
                exprs.extend(items);
            }
            Node::RepartitionByColumn { input, columns: items } | Node::Drop { input, exprs: items, .. } => {
                plans.push(input);
                exprs.extend(items);
            }
            Node::Filter { input, cond } | Node::Qualify { input, cond } => {
                plans.push(input);
                exprs.push(cond);
            }
            Node::Alias { input, columns: renamed, .. } | Node::ToDf { input, names: renamed } => {
                ambiguous_cols |= repeated(renamed.iter().map(String::as_str));
                plans.push(input);
            }
            Node::Rename { input, pairs } => {
                ambiguous_cols |= repeated(pairs.iter().map(|(_, to)| to.as_str()));
                plans.push(input);
            }
            Node::Limit { input, .. } | Node::Distinct { input, .. } | Node::View { input, .. } => plans.push(input),
            Node::Sort { input, order, .. } => {
                plans.push(input);
                exprs.extend(order.iter().map(|o| &o.expr));
            }
            Node::Aggregate { input, group, aggs, keep_group, having, .. } => {
                let keys = group.iter().filter(|_| *keep_group);
                ambiguous_cols |= clash(keys.chain(aggs), false);
                plans.push(input);
                exprs.extend(group.iter().chain(aggs).chain(having));
            }
            Node::Join { left, right, on, .. } => {
                ambiguous_cols = true;
                plans.extend([&**left, &**right]);
                exprs.extend(on);
            }
            Node::SetOp { left, right, .. } => plans.extend([&**left, &**right]),
            Node::WithCtes { input, ctes } => {
                plans.push(input);
                plans.extend(ctes.iter().map(|(_, p)| p));
            }
        }
        for e in exprs {
            walk(e, false, &mut out, &mut plans);
        }
    }
    (out, ambiguous_cols)
}

fn repeated<'n>(names: impl IntoIterator<Item = &'n str>) -> bool {
    let mut seen = std::collections::HashSet::new();
    names.into_iter().any(|n| !seen.insert(n.to_lowercase()))
}

// Does not cross into subquery plans, but does enter nested lambdas.
fn any(e: &E, test: &impl Fn(&E) -> bool) -> bool {
    if test(e) {
        return true;
    }
    match e {
        E::Alias { expr, .. }
        | E::MultiAlias { expr, .. }
        | E::Cast { expr, .. }
        | E::InSubquery { expr, .. }
        | E::NamedArg { value: expr, .. }
        | E::Lambda { body: expr, .. } => any(expr, test),
        E::Function { args, filter, .. } => args.iter().chain(filter.as_deref()).any(|a| any(a, test)),
        E::Window { function, spec, .. } => {
            any(function, test)
                || spec.partition.iter().chain(spec.order.iter().map(|o| &o.expr)).any(|a| any(a, test))
        }
        _ => false,
    }
}

fn has_subquery(e: &E) -> bool {
    any(e, &|e| matches!(e, E::ScalarSubquery(_) | E::Exists { .. } | E::InSubquery { .. }))
}

// A name Spark prints as written, without quoting.
fn plain_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

// The text of a lambda Spark never bound, as its `sql` prints unresolved names. Only
// shapes whose text was checked against Spark 4.3.0 are printed, and the caller refuses
// every other one (`None`). A named call is among those: the parser lowers `IS NULL` and
// `BETWEEN` to calls and drops the letter case Spark keeps. An operator of a Connect lambda
// is another: there it is an `UnresolvedFunction`, printed as a call (`operators` is false).
fn unbound_sql(e: &E, operators: bool) -> Option<String> {
    Some(match e {
        E::Column { name, .. } | E::LambdaVar(name) if name.iter().all(|p| plain_name(p)) => name.join("."),
        E::Literal(l @ (L::Null(T::Null) | L::Boolean(_) | L::Int(_) | L::Long(_) | L::String(_))) => {
            scalar::literal_sql(l).ok()?
        }
        E::Cast { expr, to, mode: ir::EvalMode::Unspecified, .. } => {
            format!("CAST({} AS {})", unbound_sql(expr, operators)?, types::spark_sql_type(to))
        }
        E::Lambda { params, body, connect } if params.iter().all(|p| plain_name(p)) => {
            format!("lambdafunction({}, {})", unbound_sql(body, operators && !connect)?, params.join(", "))
        }
        E::Function { name, args, distinct: false, filter: None } if operators => {
            // Spark rebalances a chain of one connective.
            let chained = args.iter().any(|a| matches!(a, E::Function { name: n, .. } if n == name));
            let args: Vec<_> = args.iter().map(|a| unbound_sql(a, true)).collect::<Option<_>>()?;
            match (name.as_str(), args.as_slice()) {
                ("+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "=", [l, r]) => {
                    format!("({l} {name} {r})")
                }
                ("==", [l, r]) => format!("({l} = {r})"),
                ("and" | "or", [l, r]) if !chained => format!("({l} {} {r})", name.to_uppercase()),
                ("not", [x]) => format!("(NOT {x})"),
                _ => return None,
            }
        }
        _ => return None,
    })
}

// `ArraySort.comparator` over two operands.
fn comparator(l: &str, r: &str) -> String {
    format!(
        "(IF((({l} IS NULL) AND ({r} IS NULL)), 0, (IF(({l} IS NULL), 1, (IF(({r} IS NULL), -1, \
         (IF(({l} < {r}), -1, (IF(({l} > {r}), 1, 0))))))))))"
    )
}

fn lambda_sql(body: &str, vars: usize) -> String {
    format!("lambdafunction({body}{})", format!(", {VAR}").repeat(vars))
}

// `Cast.forceNullable` is false for these widenings, so `MapZipWithTypeCoercion` casts both
// maps to the wider key type.
fn plain_numeric(t: &T) -> bool {
    matches!(t, T::Byte | T::Short | T::Int | T::Long | T::Float | T::Double)
}

/// The common key type of `map_zip_with`, or `None` where Spark reports
/// `MAP_ZIP_WITH_DIFF_TYPES`. Pairs whose coercion is not proven are refused.
fn zip_key_type(l: &T, r: &T, ansi: bool) -> Result<Option<T>> {
    if types::same_type_ignore_nullability(l, r) {
        // A field is nullable in the common type when it is in either key type.
        return types::merge_same_type_nullability(l, r)
            .map(Some)
            .ok_or_else(|| unsupported("hof-eval", "map_zip_with key type coercion"));
    }
    if plain_numeric(l) && plain_numeric(r) {
        return scalar::find_tightest_common_type(l, r, ansi)
            .map(Some)
            .ok_or_else(|| unsupported("hof-eval", "map_zip_with key type coercion"));
    }
    let atomic = |t: &T| {
        plain_numeric(t) || matches!(t, T::Boolean | T::String | T::Date | T::Timestamp | T::TimestampNtz)
    };
    let no_wider = |a: &T, b: &T| {
        // No wider type exists for BOOLEAN and another atomic type. With ANSI on, a STRING
        // key only widens to the other type, a cast that can yield NULL keys.
        atomic(b) && (*a == T::Boolean || ansi && *a == T::String && *b != T::Boolean)
    };
    if no_wider(l, r) || no_wider(r, l) {
        return Ok(None);
    }
    Err(unsupported("hof-eval", "map_zip_with key type coercion"))
}

// A bound lambda body without its own parameters: the placeholder of the call keeps the
// body for its volatility, fallibility and captured columns, and nothing evaluates it.
fn without_params(e: Expr, params: &[Id]) -> Expr {
    let Expr { kind, ty, nullable } = e;
    let kind = match kind {
        Kind::Ref(id) if params.contains(&id) => return Expr::null(ty),
        Kind::Guard(id, _, x) if params.contains(&id) => return without_params(*x, params),
        Kind::Call(b, args) => Kind::Call(b, args.into_iter().map(|a| without_params(a, params)).collect()),
        Kind::With(id, value, body) => Kind::With(
            id,
            Box::new(without_params(*value, params)),
            Box::new(without_params(*body, params)),
        ),
        Kind::Guard(id, test, x) => Kind::Guard(id, test, Box::new(without_params(*x, params))),
        other => other,
    };
    Expr { kind, ty, nullable }
}

/// A check of a higher-order call that Spark only runs in `CheckAnalysis`, after the whole
/// plan is resolved.
#[derive(Clone)]
struct Deferred {
    error: Status,
    /// A collection argument failed its check, so Spark leaves the call unresolved.
    argument: bool,
    operator: usize,
    /// The call is a grouping key, bound ahead of the SELECT list Spark checks first.
    key: bool,
}

/// The state that decides which error of a query with a higher-order call is reported.
/// Spark resolves the whole plan first, raising resolution errors on the way;
/// `CheckAnalysis` then visits the operators bottom up and, in each, checks the collection
/// arguments of every higher-order call before anything else. The binder stops at its first
/// error instead, so that error only stands where no call it has not reached could change
/// the answer; every order that is not proven is refused.
#[derive(Clone, Default)]
pub(super) struct Checks {
    deferred: Option<Deferred>,
    /// Changes whenever the binder moves on to another operator.
    operator: usize,
    depth: usize,
    /// The expression being bound holds a call Spark leaves unresolved.
    unresolved: bool,
    /// The last expression that failed: its operator, whether it held an unresolved call,
    /// and its error message.
    failed: Option<(usize, bool, String)>,
    /// Two operators failed a check; the order the binder visits operators in is not proven
    /// to be Spark's.
    unproven: bool,
    /// Every call of the plan by `call_id`, and whether it has a resolution hazard: where
    /// column names are unambiguous, and where they may not be.
    calls: HashMap<usize, (bool, bool)>,
    /// The calls the binder reached. A set: a call bound twice is reached once.
    visited: std::collections::HashSet<usize>,
    /// The reached calls the binder left with nothing in them it has not looked at.
    finished: std::collections::HashSet<usize>,
    /// The plan has a join or may repeat an output column name, or a scope the binder bound
    /// an expression in does: a column name may be ambiguous.
    ambiguous_cols: bool,
    /// The binder is in the grouping keys of an aggregate.
    pub(super) keys: bool,
    /// The calls of the operator being bound.
    current: Vec<usize>,
    /// The call each copy the binder made stands for.
    copies: HashMap<usize, usize>,
}

// Errors Spark raises while it resolves the plan.
const RESOLUTION: [&str; 10] = [
    "[INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH]",
    "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]",
    "[INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION]",
    "[UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.",
    "[WRONG_NUM_ARGS.",
    "[FIELD_NOT_FOUND]",
    "[AMBIGUOUS_REFERENCE]",
    "[AMBIGUOUS_REFERENCE_TO_FIELDS]",
    "[INVALID_EXTRACT_BASE_FIELD_TYPE]",
    "[INVALID_EXTRACT_FIELD_TYPE]",
];
// Errors `CheckAnalysis` is known to raise after the checks of the higher-order calls of
// the same operator. An error in neither list is in no proven order with those checks.
const CHECK: [&str; 3] = ["[UNRESOLVED_COLUMN.", "[DATATYPE_MISMATCH.", "[MISSING_GROUP_BY]"];

// A refusal, an error that is not Spark's, or one Spark raises while it resolves the plan.
fn settled(e: &Status) -> bool {
    let message = e.message();
    !message.starts_with('[') || RESOLUTION.iter().any(|p| message.starts_with(p))
}

fn unproven_order() -> Status {
    unsupported("hof-eval", "order of the analysis errors next to a higher-order function")
}

impl Checks {
    /// Records the calls of the plan about to be analyzed.
    pub(super) fn register(&mut self, plan: &ir::Plan) {
        let (calls, ambiguous_cols) = all_calls(vec![plan], &[]);
        let calls = calls.into_iter().map(|(id, unique, ambiguous)| (id, (unique, ambiguous)));
        (self.calls, self.ambiguous_cols) = (calls.collect(), ambiguous_cols);
    }

    // The call of the registered plan that `id` is, or is a copy of.
    fn original(&self, id: usize) -> usize {
        self.copies.get(&id).copied().unwrap_or(id)
    }

    fn copy(&mut self, calls: Vec<usize>, copies: Vec<usize>) {
        for (call, copy) in calls.into_iter().zip(copies) {
            let call = self.original(call);
            self.copies.insert(copy, call);
        }
    }

    /// `copy` is analyzed in place of the subquery `plan`. Returns the calls of `copy`, to
    /// `forget` once it is analyzed.
    pub(super) fn copied_plan(&mut self, plan: &ir::Plan, copy: &ir::Plan) -> Vec<usize> {
        if self.calls.is_empty() {
            return vec![];
        }
        let ids = |p| all_calls(vec![p], &[]).0.into_iter().map(|(id, ..)| id).collect::<Vec<_>>();
        let copies = ids(copy);
        self.copy(ids(plan), copies.clone());
        copies
    }

    /// The copies `copies` are gone: their addresses may name other calls from now on.
    pub(super) fn forget(&mut self, copies: Vec<usize>) {
        for copy in copies {
            self.copies.remove(&copy);
        }
    }

    /// `copy` is bound in place of the expression `e`, subqueries included.
    pub(super) fn copied(&mut self, e: &E, copy: &E) {
        if !self.calls.is_empty() {
            let ids = |e| all_calls(vec![], &[e]).0.into_iter().map(|(id, ..)| id).collect();
            self.copy(ids(e), ids(copy));
        }
    }

    /// The analyzed plan has a higher-order call or a lambda.
    pub(super) fn any(&self) -> bool {
        !self.calls.is_empty()
    }

    /// The binder moves on to another operator, whose expressions are `exprs`.
    pub(super) fn begin<'a>(&mut self, exprs: impl IntoIterator<Item = &'a E>) {
        self.operator += 1;
        self.current = calls(exprs).into_iter().map(|id| self.original(id)).collect();
    }

    fn reached(&mut self, id: usize) {
        let call = self.original(id);
        self.visited.insert(call);
    }

    fn finished(&mut self, id: usize) {
        let call = self.original(id);
        self.finished.insert(call);
    }

    /// The binder reached every call of `e`: an expression equal to one it has bound.
    pub(super) fn reach(&mut self, e: &E) {
        for id in calls([e]) {
            self.reached(id);
            self.finished(id);
        }
    }

    /// Enters a stage: its operators are not those of the enclosing expression.
    pub(super) fn enter_stage(&mut self) -> Vec<usize> {
        self.operator += 1;
        std::mem::take(&mut self.current)
    }

    /// Leaves a stage that ended in `result`, back to the operator with the calls `outer`.
    pub(super) fn leave_stage<V>(&mut self, result: Result<V>, outer: Vec<usize>) -> Result<V> {
        // Before the calls of the failed operator are forgotten.
        let result = result.map_err(|e| self.ahead(e));
        self.operator += 1;
        self.current = outer;
        result
    }

    /// An expression is about to be bound in `scope`.
    pub(super) fn enter(&mut self, scope: &[Attr]) {
        if self.any() && !self.ambiguous_cols {
            self.ambiguous_cols = repeated(scope.iter().map(|a| a.name.as_str()));
        }
        self.depth += 1;
    }

    pub(super) fn leave(&mut self, error: Option<&Status>) {
        self.depth -= 1;
        if self.depth == 0 {
            if let Some(e) = error {
                self.failed = Some((self.operator, self.unresolved, e.message().to_owned()));
            }
            self.unresolved = false;
        }
    }

    fn defer(&mut self, error: Status, argument: bool) {
        let (operator, key) = (self.operator, self.keys);
        match &self.deferred {
            None => self.deferred = Some(Deferred { error, argument, operator, key }),
            // Spark checks the SELECT list before the keys, and a key may be either.
            Some(first) if first.operator != operator || first.key => self.unproven = true,
            // The argument checks of an operator come before its other checks.
            Some(first) if argument && !first.argument => {
                self.deferred = Some(Deferred { error, argument, operator, key });
            }
            Some(_) => {}
        }
        self.unresolved |= argument;
    }

    /// The error `e` the operator being bound failed with, unless `CheckAnalysis` may report
    /// another one first: it checks the collection arguments of every higher-order call of
    /// an operator before anything else, and the binder stopped ahead of such a call. Only
    /// an error Spark raises while it resolves the plan is known to come before those checks.
    fn ahead(&self, e: Status) -> Status {
        // An argument check that was already deferred is the first of its operator.
        let first = self.deferred.as_ref().is_some_and(|d| d.argument);
        if !settled(&e) && !first && self.current.iter().any(|c| !self.visited.contains(c)) {
            return unproven_order();
        }
        e
    }

    /// The error `e` of a grouping key. Spark checks the SELECT list before the keys, which
    /// the binder binds first: a check error of a key only stands where the key is the
    /// `first` SELECT item.
    pub(super) fn key_error(&self, e: Status, first: bool) -> Status {
        if self.any() && !settled(&e) && !first { unproven_order() } else { e }
    }

    /// The outcome of the analysis that ended in `staged`.
    pub(super) fn finish<V>(&mut self, staged: Result<V>) -> Result<V> {
        let deferred = self.deferred.take();
        match &staged {
            Ok(_) if deferred.is_none() => return staged,
            // The Spark outcome of a refused query is unknown.
            Err(e) if !e.message().starts_with('[') => return staged,
            _ => {}
        }
        // Spark resolves every operator before it checks any: a call the binder has not
        // reached, or has left at a check error with the rest of it unseen, may fail there
        // first, wherever it is in the plan.
        let ambiguous_cols = self.ambiguous_cols;
        let hazard = |(unique, ambiguous): &(bool, bool)| if ambiguous_cols { *ambiguous } else { *unique };
        if self.calls.iter().any(|(id, h)| hazard(h) && !self.finished.contains(id)) {
            return Err(unproven_order());
        }
        match deferred {
            Some(deferred) => Err(self.report(deferred, staged.err())),
            None => staged,
        }
    }

    /// The error of a query with a deferred check, whose analysis otherwise ended in
    /// `failure`. Every order that is not proven against Spark is refused.
    fn report(&self, deferred: Deferred, failure: Option<Status>) -> Status {
        let Some(e) = failure else {
            return if self.unproven { unproven_order() } else { deferred.error };
        };
        let message = e.message();
        let starts = |prefixes: &[&str]| prefixes.iter().any(|p| message.starts_with(p));
        // Where the failed expression was bound, when the failure is its own error.
        let site = self.failed.as_ref().filter(|(_, _, m)| m == message);
        let same_operator = site.is_some_and(|(operator, ..)| *operator == deferred.operator);
        if self.unproven {
            unproven_order()
        } else if starts(&RESOLUTION) {
            // An unresolved call has no type: an error of an expression that may read it
            // is not one Spark is known to raise.
            let apart = same_operator && site.is_some_and(|(_, unresolved, _)| !unresolved);
            if !deferred.argument || apart { e } else { unproven_order() }
        } else if starts(&CHECK) && same_operator && !deferred.key {
            deferred.error
        } else {
            unproven_order()
        }
    }
}

impl Binder<'_> {
    /// `ResolveLambdaVariables` for one name: the innermost lambda parameter called
    /// `parts[0]`, then nested fields; otherwise an ordinary column.
    #[inline(never)]
    pub(super) fn bind_lambda_var(
        &mut self,
        parts: &[String],
        group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        check_names(parts)?;
        let var = parts.first().and_then(|first| {
            self.lambda_frames.iter().rev().flatten().find(|a| a.name.eq_ignore_ascii_case(first))
        });
        let Some(var) = var else {
            return self.bind_expr(&E::Column { name: parts.to_vec(), plan_id: None }, group);
        };
        let (mut sql, mut x) = (VAR.to_string(), var.reference());
        for field in &parts[1..] {
            if x.ty == T::Null {
                return Err(unsupported("field-extract", "nested field access"));
            }
            if !types::is_complex(&x.ty) {
                return Err(plain_analysis("INVALID_EXTRACT_BASE_FIELD_TYPE", [quoted(&sql), sql_type(&x.ty)]));
            }
            let map = matches!(x.ty, T::Map(..));
            x = extract_field(x, &sql, field, &self.rules.ctx).map_err(aggregate::lambda_stage)?;
            sql = if map { format!("{sql}[{field}]") } else { format!("{sql}.{field}") };
        }
        Ok((sql, x))
    }

    /// A call whose collection arguments failed their check. Spark leaves it unresolved and
    /// reports it from `CheckAnalysis`, so analysis goes on over an untyped stand-in.
    fn unresolved_call(&mut self, error: Status, call: String) -> (String, Expr) {
        self.hof.defer(error, true);
        (call, Expr::null(T::Null))
    }

    /// A call to a higher-order function, or any call with a lambda argument; `id` is its
    /// `call_id`.
    #[inline(never)]
    pub(super) fn bind_higher_order(
        &mut self,
        id: usize,
        name: &str,
        args: &[E],
        group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        self.hof.reached(id);
        let mut unseen = false;
        let bound = self.bind_call(name, args, group, &mut unseen);
        if !unseen {
            self.hof.finished(id);
        }
        bound
    }

    /// `unseen` is set when the binder stops at a check error with part of the call not
    /// looked at: an error Spark raises while it resolves that part would come first.
    fn bind_call(
        &mut self,
        name: &str,
        args: &[E],
        mut group: Option<&mut aggregate::Grouping>,
        unseen: &mut bool,
    ) -> Result<(String, Expr)> {
        let is_lambda = |e: &E| matches!(e, E::Lambda { .. });
        let lambda_subquery = args.iter().any(|a| is_lambda(a) && has_subquery(a));
        // Spark resolves the other arguments in the enclosing scope before it looks the
        // function up; an expression in a function slot is one of them.
        let mut bound = Vec::with_capacity(args.len());
        let mut failure = None;
        // Spark binds no lambda of a call it leaves unresolved: it only resolves the calls
        // of its body.
        let unbound = |a: &E| match a {
            E::Lambda { body, .. } => plain_body(body, true, true, &[]),
            _ => true,
        };
        for a in args {
            if is_lambda(a) {
                bound.push(None);
                continue;
            }
            match self.scoped_expr(a, group.as_deref_mut()) {
                Ok((sql, x)) => bound.push(Some((sql, x))),
                Err(e) => {
                    // A column of an argument not bound yet may be ambiguous.
                    let columns = !self.hof.ambiguous_cols;
                    let plain = |a: &E| unbound(a) && (is_lambda(a) || plain_body(a, columns, false, &[]));
                    *unseen = !settled(&e) && !args.iter().all(plain);
                    failure = Some(e);
                    break;
                }
            }
        }
        // Spark reports the subquery, the argument count or the failed argument first,
        // depending on the rule that reaches each; that order is not modeled.
        if lambda_subquery && failure.is_some() {
            return Err(unsupported("sql-expr", "subquery in a lambda function of a call with an invalid argument"));
        }
        let Some((colls, arity, expected)) = signature(name) else {
            if let Some(e) = failure {
                return Err(e);
            }
            if lambda_subquery {
                return Err(unsupported("subquery", "subquery in a lambda function"));
            }
            return Err(non_higher_order(name, args.len()));
        };
        let arity_ok = arity.contains(&args.len());
        // The subquery check runs on every lambda Spark has not bound yet, so only the
        // builder's argument count error can come first.
        if lambda_subquery && arity_ok {
            return Err(subquery_in_lambda());
        }
        if let Some(e) = failure {
            return Err(e);
        }
        if !arity_ok {
            return Err(plain_analysis(
                "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                [format!("`{name}`"), expected.into(), args.len().to_string(), DOCROOT.into()],
            ));
        }
        // `CheckAnalysis` reports a lambda in a collection slot in the pass that checks the
        // collection arguments.
        if args[..colls.len()].iter().any(is_lambda) {
            // Every other argument is bound; a call in the body of a lambda is not.
            *unseen = !args.iter().all(unbound);
            let error = analysis("INVALID_LAMBDA_FUNCTION_CALL.PARAMETER_DOES_NOT_ACCEPT_LAMBDA_FUNCTION", []);
            return Ok(self.unresolved_call(error, name.to_owned()));
        }
        // `checkArgumentDataTypes`, with every lambda still unbound.
        // The identity `finish` of a three-argument `aggregate` and the default comparator of
        // `array_sort` are such lambdas too.
        let explicit = args.iter().any(is_lambda)
            || matches!((name, args.len()), ("aggregate" | "reduce", 3) | ("array_sort", 1));
        let unbound = |bound: &[Option<(String, Expr)>]| {
            let mut parts: Vec<String> = args
                .iter()
                .zip(bound)
                .map(|(a, b)| b.as_ref().map_or_else(|| unbound_sql(a, true), |(sql, _)| Some(sql.clone())))
                .collect::<Option<_>>()
                .ok_or_else(|| unsupported("sql-expr", "text of an unresolved lambda function"))?;
            match (name, args.len()) {
                ("aggregate" | "reduce", 3) => parts.push("lambdafunction(id, id)".into()),
                ("array_sort", 1) => {
                    parts.push(format!("lambdafunction({}, left, right)", comparator("left", "right")));
                }
                _ => {}
            }
            Ok::<_, Status>(format!("{name}({})", parts.join(", ")))
        };
        // (element or key type, value type, element or value nullability) per collection.
        let mut shapes = Vec::with_capacity(colls.len());
        for (i, coll) in colls.iter().enumerate() {
            let (sql, x) = bound[i].as_ref().expect("bound argument");
            shapes.push(match (coll, &x.ty) {
                (Coll::Any, _) => (x.ty.clone(), T::Null, true),
                (Coll::Array, T::Array(elem, contains_null)) => ((**elem).clone(), T::Null, *contains_null),
                (Coll::Map, T::Map(k, v, contains_null)) => ((**k).clone(), (**v).clone(), *contains_null),
                // Without a lambda the call's children are resolved, and the implicit cast
                // of `ExpectsInputTypes` gives NULL the default array or map type.
                (_, T::Null) if !explicit => (T::Null, T::Null, true),
                _ => {
                    let required = if *coll == Coll::Array { "ARRAY" } else { "MAP" };
                    let call = unbound(&bound)?;
                    return Ok(self.unresolved_call(input_mismatch(&call, i, quoted(required), sql, &x.ty), call));
                }
            });
        }
        let ansi = self.rules.ctx.mode == Mode::Ansi;
        let zip_key = if name == "map_zip_with" {
            let Some(key) = zip_key_type(&shapes[0].0, &shapes[1].0, ansi)? else {
                let call = unbound(&bound)?;
                let error = analysis(
                    "DATATYPE_MISMATCH.MAP_ZIP_WITH_DIFF_TYPES",
                    [quoted(&call), "`map_zip_with`".into(), sql_type(&shapes[0].0), sql_type(&shapes[1].0)],
                );
                return Ok(self.unresolved_call(error, call));
            };
            if !types::is_orderable_type(&key) {
                let call = unbound(&bound)?;
                let error = analysis(
                    "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
                    [quoted(&call), "`map_zip_with`".into(), sql_type(&key)],
                );
                return Ok(self.unresolved_call(error, call));
            }
            Some(key)
        } else {
            None
        };
        if bound.iter().flatten().any(|(_, x)| x.has_subquery()) {
            return Err(subquery_in_lambda());
        }

        // `bindInternal`: the variables each function slot receives.
        let (elem, value, contains_null) = shapes[0].clone();
        let two_params =
            matches!(args.get(colls.len()), Some(E::Lambda { params, .. }) if params.len() == 2);
        let slots: Vec<Vec<(T, bool)>> = match name {
            "transform" | "filter" if two_params => vec![vec![(elem, contains_null), (T::Int, false)]],
            "transform" | "filter" | "exists" | "forall" => vec![vec![(elem, contains_null)]],
            "array_sort" => vec![vec![(elem.clone(), contains_null), (elem, contains_null)]],
            "transform_keys" | "transform_values" | "map_filter" => {
                vec![vec![(elem, false), (value.clone(), contains_null)]]
            }
            "zip_with" => vec![vec![(elem, true), (shapes[1].0.clone(), true)]],
            "map_zip_with" => vec![vec![
                (zip_key.clone().expect("checked key type"), false),
                (value.clone(), true),
                (shapes[1].1.clone(), true),
            ]],
            // `aggregate`: the accumulator has the type of `zero` and may always be NULL.
            _ => {
                let acc = (types::as_nullable(&shapes[1].0), true);
                vec![vec![acc.clone(), (elem, contains_null)], vec![acc]]
            }
        };
        // `LambdaBinder` validates every explicit lambda before any body is resolved.
        for (slot, vars) in slots.iter().enumerate() {
            let Some(E::Lambda { params, .. }) = args.get(colls.len() + slot) else { continue };
            if params.len() != vars.len() {
                return Err(plain_analysis(
                    "INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH",
                    [params.len().to_string(), vars.len().to_string()],
                ));
            }
            // Spark lowercases names with Java's rules and quotes them in its messages.
            check_names(params)?;
            if params.iter().any(|p| p.contains(['`', '.'])) {
                return Err(unsupported("sql-expr", "lambda parameter name with a backtick or a dot"));
            }
            let names: Vec<String> = params.iter().map(|p| p.to_ascii_lowercase()).collect();
            if (1..names.len()).any(|i| names[..i].contains(&names[i])) {
                let names: Vec<String> = names.iter().map(|p| format!("`{p}`")).collect();
                return Err(plain_analysis(
                    "INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES",
                    [names.join(", "), quoted("spark.sql.caseSensitive")],
                ));
            }
        }
        let aggregates = |e: &E| match e {
            E::Window { .. } => true,
            E::Function { name, .. } => aggregate::is_aggregate(name),
            _ => false,
        };
        if args.iter().any(|a| is_lambda(a) && any(a, &aggregates)) {
            return Err(unsupported("hof-eval", "aggregate or window function in a lambda function"));
        }

        let mut functions = Vec::with_capacity(slots.len());
        let mut bodies = Vec::with_capacity(slots.len());
        for (slot, vars) in slots.iter().enumerate() {
            let at = colls.len() + slot;
            let (sql, ty, nullable) = match args.get(at) {
                Some(E::Lambda { params, body, .. }) => {
                    let frame = params
                        .iter()
                        .zip(vars)
                        .map(|(p, (ty, nullable))| self.attr(p.clone(), ty.clone(), *nullable))
                        .collect::<Result<Vec<_>>>()?;
                    let ids: Vec<Id> = frame.iter().map(|a| a.id).collect();
                    self.lambda_frames.push(frame);
                    let body = self.scoped_expr(body, group.as_deref_mut());
                    self.lambda_frames.pop();
                    let (sql, x) = body.inspect_err(|e| *unseen = !settled(e))?;
                    let (ty, nullable) = (x.ty.clone(), x.nullable);
                    bodies.push(without_params(x, &ids));
                    (sql, ty, nullable)
                }
                // A hidden lambda: its `col0`, `col1`, ... cannot be named, so the
                // expression was already resolved in the enclosing scope.
                Some(_) => {
                    let (sql, x) = bound[at].take().expect("bound argument");
                    let (ty, nullable) = (x.ty.clone(), x.nullable);
                    bodies.push(x);
                    (sql, ty, nullable)
                }
                // The default comparator of `array_sort(array)`.
                None if name == "array_sort" => {
                    if !types::is_orderable_type(&vars[0].0) {
                        let error = analysis(
                            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
                            [quoted(&format!("({VAR} < {VAR})")), "`<`".into(), sql_type(&vars[0].0)],
                        );
                        self.hof.defer(error, false);
                    }
                    (comparator(VAR, VAR), T::Int, false)
                }
                // The identity `finish` of `aggregate(array, zero, merge)`.
                None => (VAR.into(), vars[0].0.clone(), vars[0].1),
            };
            functions.push(Bound { sql: lambda_sql(&sql, vars.len()), ty, nullable });
        }

        // `checkInputDataTypes` of the bound call. A NULL lambda body is implicitly cast to
        // the type its slot requires; no other body type is.
        let inputs: Vec<&Expr> = bound[..colls.len()].iter().map(|b| &b.as_ref().expect("bound argument").1).collect();
        let call = {
            let sqls = bound[..colls.len()].iter().flatten().map(|(sql, _)| sql.as_str());
            let parts: Vec<&str> = sqls.chain(functions.iter().map(|f| f.sql.as_str())).collect();
            format!("{name}({})", parts.join(", "))
        };
        // Spark runs these checks in `CheckAnalysis` (see `Checks`). The result type of the
        // call does not depend on the failed check, so analysis goes on and `analyze` picks
        // the error to report.
        let f = &functions[0];
        let mismatch = match name {
            "filter" | "exists" | "forall" | "map_filter" if !matches!(f.ty, T::Boolean | T::Null) => {
                Some(input_mismatch(&call, 1, quoted("BOOLEAN"), &f.sql, &f.ty))
            }
            "array_sort" if f.ty != T::Int => Some(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_RETURN_TYPE",
                [quoted(&call), "`lambdafunction`".into(), quoted("INT"), sql_type(&f.ty)],
            )),
            "transform_keys" if types::contains_map(&f.ty) => {
                Some(analysis("DATATYPE_MISMATCH.INVALID_MAP_KEY_TYPE", [quoted(&call), sql_type(&f.ty)]))
            }
            "aggregate" | "reduce"
                if f.ty != T::Null && !types::same_type_ignore_names(&inputs[1].ty, &f.ty) =>
            {
                Some(input_mismatch(&call, 2, sql_type(&inputs[1].ty), &f.sql, &f.ty))
            }
            _ => None,
        };
        if let Some(e) = mismatch {
            self.hof.defer(e, false);
        }

        // NULL stands for the default array or map type (see above).
        let collection = match (&inputs[0].ty, colls[0]) {
            (T::Null, Coll::Array) => T::Array(Box::new(T::Null), true),
            (T::Null, _) => T::Map(Box::new(T::Null), Box::new(T::Null), true),
            (ty, _) => ty.clone(),
        };
        let either = inputs.iter().any(|x| x.nullable);
        let boxed = |t: &T| Box::new(t.clone());
        let (ty, nullable) = match name {
            "transform" | "zip_with" => (T::Array(boxed(&f.ty), f.nullable), either),
            "filter" | "map_filter" | "array_sort" => (collection, either),
            // `exists` follows three-valued logic by default, like `forall`.
            "exists" | "forall" => (T::Boolean, either || f.nullable),
            "transform_keys" => (T::Map(boxed(&f.ty), Box::new(value), contains_null), either),
            "transform_values" => (T::Map(boxed(&shapes[0].0), boxed(&f.ty), f.nullable), either),
            "map_zip_with" => {
                (T::Map(Box::new(zip_key.expect("checked key type")), boxed(&f.ty), f.nullable), either)
            }
            // `aggregate` ignores the nullability of `zero`.
            _ => (functions[1].ty.clone(), inputs[0].nullable || functions[1].nullable),
        };
        self.hof_pending = true;
        let inputs = inputs.into_iter().cloned().chain(bodies).collect();
        let x = scalar::higher_order_placeholder(ty, nullable, inputs, &self.rules.ctx)?;
        let fold = spark_fold(name, args.len(), false, &x.ty);
        Ok((call, apply_spark_fold(x, fold, &self.rules.ctx)?))
    }
}

fn non_higher_order(name: &str, argc: usize) -> Status {
    let class = NON_HOF_CLASSES.lines().find_map(|line| {
        let mut fields = line.split('\t');
        let hit = fields.next()? == name && fields.next()?.contains(char::from_digit(argc as u32, 10)?);
        hit.then(|| fields.next()).flatten()
    });
    match class {
        Some(class) => plain_analysis(
            "INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION",
            [format!("org.apache.spark.sql.catalyst.expressions.{class}")],
        ),
        None => unsupported("sql-expr", "lambda function outside a higher-order function"),
    }
}
